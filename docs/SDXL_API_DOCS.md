# SDXL 1024×1024 双机 NPU 生图服务与管理控制台 API 文档

本服务基于两台 Snapdragon 8 Gen 3（`pineapple`，Hexagon HTP v75）盒子组成**双机异步 tik-tok 流水线**，对外提供常驻 `1024×1024` 文生图 API、自包含中文 Web 管理控制台、双机状态监控与模型热切换能力。

- **管理控制台（Web UI）**：`http://192.168.124.16:18080/`（别名 `/ui`、`/admin`，零外部 CDN 依赖）
- **交互式 Swagger 文档**：`http://192.168.124.16:18080/docs`
- **OpenAPI 3.0.3 Schema**：`http://192.168.124.16:18080/openapi.json`
- **API Base URL**：`http://192.168.124.16:18080`
- **24h Feed 生成工坊 & 手机 App 文档**：[SDXL_FEED_AND_APP.md](file:///d:/aidatabox/SDXL_FEED_AND_APP.md)（`http://192.168.124.16:18090/`）

---

## 1. 双机架构与工作原理

```mermaid
flowchart LR
    Client["客户端 / 浏览器"] -->|HTTP :18080| Proxy["Box .16: sdxl-proxy.service\n(管理页 + 双锁异步代理)"]
    Proxy -->|"clip_lock\nPOST /encode_prompt"| Clip["Box .15: sdxl-clip.service (:18082)\nCPU-only MNN CLIP-L + CLIP-G"]
    Proxy -->|"npu_lock\nPOST /generate + precomputed_cond"| NPU["Box .16: sdxl-npu.service (:18081)\n常驻 NO_CLIP QNN HTP0\nUNet + 1024px VAE"]
    Gemma["Box .15: embeddinggemma2 (:18080)\nHTP0 多模态 Embedding"] -. 共存, 零 HTP 冲突 .- Clip
```

核心优化：
1. **职责拆分**：Box `.15` 的 CPU 负责 CLIP-L + CLIP-G 文本编码（不占 HTP0，与同机 `embeddinggemma2` 零冲突）；Box `.16` 以 `LOCALDREAM_SDXL_NO_CLIP=1`（无 `--lowram`）将 UNet、1024px VAE 解码器与 **1024px VAE 编码器（65 MB）** 全部**常驻 HTP0**（共享 920 MiB spill-fill 缓冲），彻底消除每张图重载权重开销，并原生解锁 `aspect_ratio`、`img2img` 与 `inpaint`。
2. **Tik-Tok 并行流水线**：`sdxl-proxy.service` 使用相互独立的 `clip_lock` 与 `npu_lock`。当 `.16` 正在去噪 + VAE 解码第 N 张图时，`.15` 并行编码第 N+1 张图的 Prompt，后续请求的 CLIP 耗时被 **100% 掩盖**。
3. **热切换模型**：两个模型的 CLIP/Tokenizer 权重完全一致，只需修改 `.16:/data/sdxl_qnn/active_model` 并重启 `sdxl-npu.service` 即可切换（约 7–20 秒）。

---

## 2. 已部署模型与实测性能

| 模型 ID | 显示名称 | 分辨率 | 权重大小 | 能力 | 推荐默认参数 | 单张实测 | 稳态 `MemAvailable` |
|---|---|---:|---:|---|---|---:|---:|
| `dmd2_sdxl_4step_1024` | DMD2 SDXL 4-Step (1024px Fast) | `1024×1024` | UNet `2524.7 MB` / VAE Dec `110.1 MB` / Enc `65.0 MB` | 文生图 / `aspect_ratio` / `img2img` / `inpaint` | `steps=4, cfg=1.0, scheduler="lcm", negative_prompt=""` | `4.97 s`（批量 **`4.32 s/张`**） | `2280–2315 MB` |
| `intorealismUltra_v10` | IntoRealism Ultra v10 (1024px Photoreal) | `1024×1024` | UNet `2538.7 MB` / VAE Dec `110.1 MB` / Enc `65.0 MB` | 文生图 / `aspect_ratio` / `img2img` / `inpaint` | `steps=8, cfg=1.5, scheduler="euler_a", negative_prompt="blurry, low quality, deformed, watermark"` | `11.65 s`（NPU `10.26 s`） | `2304 MB` |
| `dmd2_sdxl_4step_768x1344`（当前激活） | DMD2 SDXL 4-Step (Native 9:16 768×1344) | `768×1344` | UNet `2520.0 MB` / VAE Dec `169.0 MB` | 原生竖屏文生图（`txt2img only`） | `steps=4, cfg=1.0, scheduler="lcm", negative_prompt=""` | **`4.69–4.78 s`**（NPU **`4.58 s`**） | **`2477–2514 MB`** |
| `intorealismUltra_v10_768x1344` | IntoRealism Ultra v10 (Native 9:16 768×1344) | `768×1344` | UNet `2519.8 MB` / VAE Dec `169.0 MB`（共享） | 原生竖屏文生图（`txt2img only`） | `steps=8, cfg=1.5, scheduler="euler_a", negative_prompt="blurry, low quality, deformed, watermark"` | `13.63 s`（NPU `12.52 s`） | `2478 MB` |

> 对比单机 `--lowram` 模式：`dmd2_sdxl_4step_1024` 从 `16.7 s` 降到 `4.32 s/张`（**3.9× 提速**）；`intorealismUltra_v10` 从 `22.0 s` 降到 `11.65 s`（**1.9× 提速**）。热切换实测：`1024px` 双模型间 **`7.73–7.83 s`**；`768×1344` 双模型间 **`7.22–9.73 s`**。原生 `768×1344` 模型不含 `VAEEncoder`，传入 `image`/`mask` 会明确返回 `HTTP 400`，传入 `aspect_ratio` 会自动忽略并直出 `768×1344`。

### 2.0 原生 `768×1344` 导出与运行关键说明（踩坑记录）

1. **`LOCALDREAM_SDXL_SPILL_FILL_BYTES=1140850688`（1088 MiB）**：`768×1344` FP16 VAE Decoder 所需 shared spill-fill 为 `1091829760` 字节（1041.25 MiB），大于 `local-dream` 默认 `964689920`（920 MiB）；已在两个模型的 `model_size.env` 中配置，`start_sdxl.sh` 切换前自动 `unset` 防止影响 `1024px` 模型。
2. **禁用非 1024 原生模型的 VAE Tiling**：`PipelineSdxl.hpp` 已修补 `vaeTilingSupported()`，当 `LOCALDREAM_SDXL_W` 或 `LOCALDREAM_SDXL_H != 1024` 时直接单次全幅解码 `768×1344`（避免误触发 2-tile 拼缝报错）。
3. **ONNX `CleanAttnProcessor` 必须保留 `spatial_norm` / `group_norm`**：规避 PyTorch `baddbmm` 零常量膨胀（使 `vae_decoder_768x1344.onnx` 从 `1.2G` 降至 `188.9 MiB`），同时保留 SDXL VAE `mid_block.attentions.0` 的 `GroupNorm(32, 512)`，与 PyTorch 数值误差 `0.000000`。
4. **QAIRT 2.53.40 UNet W8A16 量化三要素（缺一不可）**：`--bias_bitwidth 32 --use_per_channel_quantization --use_native_input_files`（漏传会压毁 bias、退化为整张量量化并误读 `int32` `timestamp`）。另外使用 `qnn-net-run` 验证含 `int32` 输入的模型时同样必须带 `--use_native_input_files`。

### 2.1 多比例（`aspect_ratio`）、图生图与局部重绘实测

| 模式 | 模型 | 输出尺寸 | `clip_s` | `npu_s` | `timing_s` | 说明 |
|---|---|---|---:|---:|---:|---|
| `aspect_ratio="16:9"`（首次） | `dmd2_sdxl_4step_1024` | `1024×576` | `1.018 s` | `4.969 s` | `5.991 s` | 首次编码黑边底图并缓存 latent |
| `aspect_ratio="16:9"`（复用缓存） | `dmd2_sdxl_4step_1024` | `1024×576` | `0.708 s` | **`4.118 s`** | **`4.830 s`** | 命中 VAE encoder 缓存，比 1:1 略快 |
| `aspect_ratio="9:16"`（首次） | `dmd2_sdxl_4step_1024` | `576×1024` | `0.696 s` | `4.908 s` | `5.608 s` | 竖屏裁切输出，无黑边 |
| `aspect_ratio="16:9"` | `intorealismUltra_v10` | `1024×576` | `0.790 s` | `11.222 s` | `12.016 s` | 8-step CFG=1.5 构图清晰 |
| `img2img`（`denoise=0.6`） | `dmd2_sdxl_4step_1024` | `1024×1024` | `0.707 s` | **`4.294 s`** | `5.005 s` | 忠实保留构图与主体姿态 |
| `inpaint`（`denoise=0.85`） | `dmd2_sdxl_4step_1024` | `1024×1024` | `0.726 s` | `5.397 s` | `6.126 s` | 蒙版外像素保持原图，建议使用羽化/软边蒙版 |

---

## 3. Web 管理控制台功能

访问 `http://192.168.124.16:18080/`（纯原生 HTML/CSS/JS，离线内网可用）：
- **双机系统状态**（5s 自动刷新，可手动开关）：
  - Box `.16`：内存可用/总量进度条、`/data` 磁盘、Swap、最高温度、负载、`sdxl-npu`/`sdxl-proxy` 状态、累计请求/成功、均耗时（CLIP/NPU）、切模型/故障重启计数、手动「重启 NPU 后端」。
  - Box `.15`：`sdxl-clip:18082` 探测延迟、`embeddinggemma2:18080` 健康状态、可用内存与阈值、请求数与重启数。
- **模型权重与热切换**：展示两套模型的本地权重状态与默认参数，一键切换并自动把推荐参数填入生图面板。
- **在线生图测试**：支持「文生图」「批量」「图生图 / 局部重绘」三合一，画幅比例下拉框（`1:1`、`16:9`、`9:16`、`4:3`、`3:4`、`3:2`、`2:3`）、底图上传或一键「用当前预览图作为底图」、HTML5 交互式白色画笔蒙版涂抹（可调笔刷与 `denoise_strength`）、预设 Prompt、Seed 随机/固定、PNG/JPEG 选择、实际输出尺寸与耗时徽章、原图下载及 12 张内存历史对比。

---

## 4. API 接口参考

所有生成接口在请求体中省略 `steps` / `cfg` / `scheduler` / `negative_prompt` 时，**自动使用当前激活模型的推荐默认值**。未传 `aspect_ratio`（或 `"1:1"`）时输出 `1024×1024`；传入非 1:1 `aspect_ratio` 时通过 `local-dream` 内置 `aspect_pad_inpaint` 自动居中生成并裁切输出实际尺寸（如 `16:9 → 1024×576`、`9:16 → 576×1024`、`4:3 → 1024×768`、`3:4 → 768×1024`）。

### 4.1 通用生成参数（`GenerateRequest`）

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|---|---|---|---|---|
| `prompt` | `string` | 是 | — | 正向提示词（建议英文） |
| `negative_prompt` | `string` | 否 | 随当前模型 | 反向提示词；`cfg=1.0` 时自动跳过负向 CLIP 编码 |
| `aspect_ratio` | `string` | 否 | `"1:1"` | 可选 `"W:H"` 比例（如 `"16:9"`、`"9:16"`、`"4:3"`、`"3:4"`、`"3:2"`、`"2:3"`）；底层按长边 1024、短边 8 对齐裁切 |
| `image` | `string` | 否 | — | 图生图 / 局部重绘底图（Base64 PNG/JPEG，支持 `data:image/...;base64,` 前缀） |
| `mask` | `string` | 否 | — | 局部重绘蒙版（Base64 PNG/JPEG，**白色=重绘 / 黑色=保留**；必须同时提供 `image`，否则返回 `400`） |
| `denoise_strength` | `number` | 否 | 传 `image` 时 `0.6` | 重绘强度（`0.0–1.0`），数值越大变化越强 |
| `steps` | `integer` | 否 | 随当前模型 | 去噪步数（`1–50`） |
| `cfg` | `number` | 否 | 随当前模型 | Guidance Scale（`1.0–15.0`） |
| `scheduler` | `string` | 否 | 随当前模型 | 可选：`lcm`、`euler_a`、`euler`、`dpm` |
| `seed` | `integer` | 否 | 随机 | 随机种子 |
| `output_format` | `string` | 否 | `"png"` | 可选：`"png"`、`"jpeg"` |

### 4.2 端点清单

#### `POST /v1/images/generations` — 单张文生图（OpenAI 兼容 JSON）
返回 `200 OK`：
```json
{
  "created": 1798020361,
  "model": "dmd2_sdxl_4step_1024",
  "seed": 777,
  "width": 1024,
  "height": 1024,
  "output_format": "png",
  "clip_s": 0.123,
  "npu_s": 4.185,
  "timing_s": 4.313,
  "data": [
    { "b64_json": "<base64 image bytes>" }
  ]
}
```

#### `POST /v1/images/batch` — 显式流水线批量生成
支持传 `prompts` 字符串数组或 `items` 对象数组（可单独覆盖每条 `seed`/`steps`/`cfg`/`scheduler`/`negative_prompt`）：
```json
{
  "prompts": [
    "a photorealistic red panda in snowy pines, golden hour",
    "cyberpunk neon street in tokyo rain, reflective puddles"
  ],
  "output_format": "png"
}
```
返回 `200 OK`：
```json
{
  "created": 1798020400,
  "model": "dmd2_sdxl_4step_1024",
  "count": 2,
  "total_s": 9.45,
  "avg_s_per_image": 4.725,
  "data": [
    {
      "index": 0,
      "prompt": "...",
      "seed": 449140153,
      "model": "dmd2_sdxl_4step_1024",
      "width": 1024,
      "height": 1024,
      "output_format": "png",
      "clip_s": 1.045,
      "npu_s": 4.199,
      "timing_s": 5.244,
      "elapsed_s": 5.248,
      "b64_json": "<base64>"
    }
  ]
}
```
> 字段说明：`timing_s` 为单张实际处理耗时（`clip_s + npu_s`，不含排队等待）；`elapsed_s` 为该条从开始编码到出图的总经过时间；**持续吞吐以 `avg_s_per_image` 为准**。

#### `POST /generate/image` — 直接返回二进制图片
响应 `Content-Type` 为 `image/png` 或 `image/jpeg`，附带响应头：
- `X-Seed`：实际使用的 seed
- `X-Model`：实际生成使用的模型 ID
- `X-Width`：实际输出宽度（例如 `1024` 或 `576`）
- `X-Height`：实际输出高度（例如 `1024` 或 `576`）
- `X-Clip-Time-S`：`.15` CLIP 编码耗时（秒）
- `X-Npu-Time-S`：`.16` NPU 推理 + 图片编码耗时（秒）
- `X-Gen-Time-S`：本请求总耗时（秒）

#### `POST /generate` — SSE 流式透传
完成 `.15` CLIP 编码后透传 `stable_diffusion_core` 的 `text/event-stream` 进度与完成事件。

#### `GET /api/models` — 查询可用模型与当前激活模型
返回 `{ "active_model": "...", "switching": false, "models": [ { "id", "name", "description", "resolution", "available", "supports_img2img", "unet_mb", "vae_mb", "vae_enc_mb", "defaults" } ] }`。

#### `POST /api/models/switch` — 热切换模型
请求体：
```json
{ "model": "intorealismUltra_v10" }
```
返回 `200 OK`：
```json
{
  "ok": true,
  "active_model": "intorealismUltra_v10",
  "previous_model": "dmd2_sdxl_4step_1024",
  "switch_s": 7.17,
  "mem_available_mb": 2589,
  "defaults": {
    "steps": 8,
    "cfg": 1.5,
    "scheduler": "euler_a",
    "negative_prompt": "blurry, low quality, deformed, watermark"
  }
}
```
> 切换期间会持有 `npu_lock`，正在排队或后续到达的生图请求会自动等待新模型就绪。若切换失败会自动回滚 `/data/sdxl_qnn/active_model` 并返回 `500`。

#### `GET /api/system/status` — 双机实时遥测
返回 `box16`（主机名、uptime、loadavg、温度、内存/阈值、Swap、`/data` 磁盘、服务状态、统计信息）与 `box15`（`clip_ok`、`clip_latency_ms`、`gemma_ok`、`gemma_health`）。

#### `GET /health`、`GET /proxy/stats`、`POST /proxy/restart`
- `GET /health`：同时检查 `.16:18081` 与 `.15:18082`，全部健康返回 `200`，否则 `503`。
- `GET /proxy/stats`：返回累计请求、成功数、`clip_errors`、`restarts`、`model_switches`、`last_batch_avg_s`、`avg_clip_s`、`avg_npu_s`、`avg_total_s`、`mem_available_mb`。
- `POST /proxy/restart`：手动重启 `sdxl-npu.service`（计入 `restarts`）。

#### 内部接口（Box `.15`）：`POST http://192.168.124.15:18082/encode_prompt`
仅供 `.16` 代理或调试调用：传入 `{prompt, negative_prompt, cfg, width, height}`，返回 Base64 编码的 `hidden_b64` / `pooled_b64` 及 `seq_len` / `hidden_dim` / `pooled_dim` / `skip_negative` / `clip_ms`。

#### 常见 HTTP 状态码
| 状态码 | 含义 |
|---|---|
| `200` | 成功 |
| `400` | JSON 解析失败、缺少 `prompt`、未知模型 ID 或缺少权重文件 |
| `404` | 未知路径 |
| `500` | 模型切换或后端重启失败 |
| `502` | `.15` CLIP 节点不可达或 `.16` NPU 推理重试后仍失败 |
| `503` | `/health` 检测到 `.16` NPU 或 `.15` CLIP 异常 |

---

## 5. 调用示例

### 5.1 `curl` 示例

```bash
# 直接保存二进制图片并打印耗时响应头
curl -sS -D - -o out.png \
  -X POST http://192.168.124.16:18080/generate/image \
  -H "Content-Type: application/json" \
  -d '{"prompt":"a photorealistic red panda in snowy pines, golden hour","output_format":"png"}'

# 热切换到 IntoRealism Ultra v10
curl -sS -X POST http://192.168.124.16:18080/api/models/switch \
  -H "Content-Type: application/json" \
  -d '{"model":"intorealismUltra_v10"}'

# 查看双机状态
curl -sS http://192.168.124.16:18080/api/system/status | python3 -m json.tool
```

### 5.2 Python 示例（单张 + 批量流水线 + 并发 + 切模型）

```python
import base64
import concurrent.futures
import json
import urllib.request

BASE = "http://192.168.124.16:18080"

def post_json(path, body, timeout=180):
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))

# 1. 单张生成（自动使用当前激活模型默认参数）
res = post_json("/v1/images/generations", {
    "prompt": "cinematic neon alley in tokyo rain, reflective puddles, 35mm",
    "seed": 42,
    "output_format": "png",
})
with open("single.png", "wb") as f:
    f.write(base64.b64decode(res["data"][0]["b64_json"]))
print(f"{res['model']}: clip={res['clip_s']}s npu={res['npu_s']}s total={res['timing_s']}s")

# 2. 推荐：批量流水线（自动重叠 .15 CLIP 与 .16 NPU）
batch = post_json("/v1/images/batch", {
    "prompts": [
        "golden retriever on wooden pier, misty alpine lake, sunrise",
        "sourdough bread loaf on rustic linen tablecloth, food photography",
        "japanese bamboo forest path with stone lanterns, morning fog",
    ],
    "output_format": "png",
})
for item in batch["data"]:
    with open(f"batch_{item['index']}.png", "wb") as f:
        f.write(base64.b64decode(item["b64_json"]))
print(f"Batch avg: {batch['avg_s_per_image']} s/img (total {batch['total_s']}s)")

# 3. 多线程并发调用 /v1/images/generations 同样会触发双锁异步重叠
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    futs = [pool.submit(post_json, "/v1/images/generations", {"prompt": p}) for p in [
        "modern minimalist living room, warm sunlight",
        "red sports car on wet mountain switchback road",
    ]]
    for fut in futs:
        r = fut.result()
        print(f"Concurrent done: clip={r['clip_s']}s npu={r['npu_s']}s total={r['timing_s']}s")

# 4. 16:9 横屏生成（返回 1024x576）
ar_res = post_json("/v1/images/generations", {
    "prompt": "panoramic mountain valley at sunset with winding river",
    "aspect_ratio": "16:9",
    "output_format": "png",
})
print(f"AR output: {ar_res['width']}x{ar_res['height']}, total={ar_res['timing_s']}s")

# 5. 图生图 / 局部重绘（white=重绘, black=保留）
with open("single.png", "rb") as f:
    src_b64 = base64.b64encode(f.read()).decode("ascii")
i2i = post_json("/v1/images/generations", {
    "prompt": "oil painting style, impressionist brush strokes",
    "image": src_b64,
    "denoise_strength": 0.6,
    # 可选："mask": mask_b64,
    "output_format": "png",
})
with open("i2i.png", "wb") as f:
    f.write(base64.b64decode(i2i["data"][0]["b64_json"]))

# 6. 热切换模型
sw = post_json("/api/models/switch", {"model": "intorealismUltra_v10"})
print("Switched:", sw)
```

---

## 6. 运维、内存守卫与回滚

### 6.1 持久化 `systemd` 服务与内存阈值

| 节点 | 服务名 | 端口 | 自启状态 | 内存守卫阈值 |
|---|---|---|---|---|
| Box `.16` | `sdxl-npu.service` | `127.0.0.1:18081` | `enabled` / `active` | 由 proxy 监控 |
| Box `.16` | `sdxl-proxy.service` | `0.0.0.0:18080` | `enabled` / `active` | `MEM_THRESHOLD_MB=1500`（稳态可用约 `2450–2590 MB`） |
| Box `.15` | `sdxl-clip.service` | `0.0.0.0:18082` | `enabled` / `active` | 纯 CPU MNN（无 HTP0 占用） |
| Box `.15` | `embeddinggemma2-llama.service` | `127.0.0.1:18081` | `enabled` / `active` | 由 proxy 监控 |
| Box `.15` | `embeddinggemma2-proxy.service` | `0.0.0.0:18080` | `enabled` / `active` | `MEM_THRESHOLD_MB=1200`（稳态可用约 `2070 MB`） |

### 6.2 常用排查命令

```bash
# 查看 Box .16 日志与状态
systemctl status sdxl-npu.service sdxl-proxy.service
journalctl -u sdxl-npu.service -n 50 --no-pager
journalctl -u sdxl-proxy.service -n 50 --no-pager

# 查看 Box .15 日志与状态
systemctl status sdxl-clip.service embeddinggemma2-llama.service embeddinggemma2-proxy.service
journalctl -u sdxl-clip.service -n 50 --no-pager
```

### 6.3 关键路径与回滚说明（Box `.16`）
- `/data/sdxl_qnn/active_model`：当前持久化激活模型 ID（重启后保持不变）
- `/data/sdxl_qnn/start_sdxl.sh`：动态读取 `active_model` 启动常驻 `NO_CLIP` 后端
- `/data/sdxl_qnn/sdxl_proxy.py`：双机异步代理与管理 API
- `/data/sdxl_qnn/console.html`：自包含 Web 管理控制台
- 回滚到早期单机 `--lowram` 版本（如需要）：
  ```sh
  cp /data/sdxl_qnn/start_sdxl.sh.bak_lowram /data/sdxl_qnn/start_sdxl.sh
  cp /data/sdxl_qnn/sdxl_proxy.py.bak_lowram /data/sdxl_qnn/sdxl_proxy.py
  cp /etc/systemd/system/sdxl-proxy.service.bak_lowram /etc/systemd/system/sdxl-proxy.service
  cp /data/sdxl_qnn/bin/stable_diffusion_core.bak_lowram /data/sdxl_qnn/bin/stable_diffusion_core
  systemctl daemon-reload && systemctl restart sdxl-npu.service sdxl-proxy.service
  ```
- Box `.15` 阈值回滚备份：`/etc/systemd/system/embeddinggemma2-proxy.service.bak_2000`
