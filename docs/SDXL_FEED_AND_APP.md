# SDXL 24h Feed 生成工坊 & Animit Remote 手机 App 文档

本文档说明部署在 Box `.16` 上的 **24h 持续生成服务（`sdxl-feed.service`）** 以及改造自 `hyarto/animit`（`remote-generate` 分支）的配套 Android App **`Animit Remote`**。

- **24h Feed Web 工坊（任务配置 / OpenAI 扩容 / HF 归档 / 精选图库）**：`http://192.168.124.16:18090/`
- **SDXL NPU 基础控制台**：`http://192.168.124.16:18080/`（见 [SDXL_API_DOCS.md](file:///d:/aidatabox/SDXL_API_DOCS.md)）
- **Android APK（独立包名 `com.hyarto.animit.remote`，`v1.1.0`，45 KB）**：[animit-remote.apk](file:///d:/aidatabox/animit-remote.apk)（局域网直链：`http://192.168.124.16:18090/download/animit-remote.apk`）
- **源码分支**：https://github.com/hyarto/animit/tree/remote-generate

---

## 1. 整体架构

```mermaid
flowchart LR
    Studio["Box .16 :18090\nsdxl-feed.service\n(2 并发 Worker + 归档线程)"] -->|"POST /v1/images/generations"| Proxy["Box .16 :18080\nSDXL 双机 tik-tok 代理\n(.15 CLIP + .16 NPU)"]
    Studio -->|"无损 PNG"| Staging["/data/sdxl_feed/png_staging/"]
    Staging -->|"满 N 张 / M MB\n打包 .tar + metadata.jsonl"| HF["HuggingFace 公开数据集\n(LFS Batch API, 传完删本地 PNG)"]
    Studio -->|"img2webp (NEON, q=82)\n~0.17s / 张"| Prod["/data/sdxl_feed/product/\n2 GiB 环形 WebP 缓冲 (~2.2 万张)"]
    App["手机 Animit Remote\n(Wi-Fi 进局域网自动同步)"] -->|"GET /api/feed/manifest\nGET /media/webp/*\nPOST /api/items/:id/mark"| Studio
```

实测关键指标：
- **WebP 压缩**：交叉编译的静态 NEON `img2webp`（`q=82`）将 `2.2 MiB` `1024×1024` PNG 压至 **`64.9 KB`**（`35×` 压缩率，耗时 **`0.17 s`**）；原生 `768×1344`（`9:16`）实测 **`38.4 KB`**（随场景复杂度约 `35–95 KB`）。**2 GiB 缓冲约可存放 2.2 万~5 万张竖屏高清图**。
- **生成速度**：双线程并发请求 `.16:18080`，完全复用 `.15` CLIP / `.16` NPU 双锁异步重叠；**Remote Feed 现已硬绑定原生 `768×1344`（`9:16`）**，`dmd2_sdxl_4step_768x1344` 稳态约 **`4.6–4.8 s/张`**（`npu≈4.58s`）。
- **零依赖存储**：`.16` 的精简 Python 3.10 不含 `sqlite3`，服务端采用内存态 + 原子写入 JSON（`/data/sdxl_feed/data/{tasks,items,shards}.json`），断电不损坏状态。

---

## 2. 服务端使用流程（`http://192.168.124.16:18090/`）

1. **配置外部 OpenAI 兼容 API**（右侧「外部 API 与 HuggingFace 归档设置」）：
   - 填写 `base_url`（如 `https://api.openai.com/v1`）、`api_key`、`model`（如 `gpt-4o-mini`），点「保存配置」。
   - 密钥仅写入 `.16:/data/sdxl_feed/config.json`（权限 `600`），接口返回自动脱敏。
2. **创建并扩容任务（Agent 一句话拆解工坊）**（左侧「任务与 Agent 一句话拆解工坊」）：
   - 只需输入一句自然语言愿望（如 `我想看腿`、`雨夜赛博街头少女`），点击「✨ Agent 自动拆解并生成词库」。
   - 后端使用纯文本行式协议（零强制 JSON，`max_tokens=6000` 兼容 `Qwen3.8-Flash-Next` 等推理模型）自动生成 `TASK_NAME`、中文 `RATIONALE`、`PREFIX` / `SUFFIX` 以及 **5–7 个严格正交、互不冲突的维度**（例如将站姿/坐姿统一合并至 `[pose]`，将裸腿/袜类/材质统一合并至 `[legwear]`）。
   - **固定原生竖屏**：Remote Feed 已**硬绑定原生 `768×1344`（`9:16`）**，模型下拉框仅保留 `dmd2_sdxl_4step_768x1344` 与 `intorealismUltra_v10_768x1344`；LLM 不再自由选择画幅比例，发往 `:18080` 的请求不再携带 `aspect_ratio`。
   - 可点击「🎲 换一批」实时预览 5 条随机组合 Prompt，确认无语义冲突后点「保存为新任务并激活」。
   - 当前激活任务：`id=3` **`腿部摄影企划`**（7 个正交维度 × 14 条 = 98 条词条，约 **1.05 亿** 种组合，固定 `dmd2_sdxl_4step_768x1344` + `9:16`；Worker 默认**暂停**，点右上角「启动 24h 生成」即可开跑）。
3. **配置 HuggingFace 公开数据集自动归档**：
   - 填写有写权限的 `HF Token` 与 `Repo ID`（例如 `yourname/my-sdxl-feed`），点「测试 HF 连通」。
   - 达到「分片最小张数」（默认 `100`）或「分片上限 MB」（默认 `300 MB`）时自动将 PNG + `metadata.jsonl` 打包为 `.tar`，通过 LFS Batch API 上传到公开数据集的 `shards/` 目录，**成功后立即释放本地 PNG 与临时 `.tar`**。
   - 未配置 HF 前，本地 PNG 暂存超过 `local_png_max_gb`（默认 `10 GB`）会自动清理最旧 PNG，防止打满 `/data`（当前剩余约 `35 GB`）。

---

## 3. 服务端 API 一览（`:18090`）

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/` | 中文管理工坊 Web UI |
| `GET` | `/api/ping` | 快速探活与同步摘要（`latest_seq`、`product_count`、`product_bytes`、`running`、`active_task`） |
| `GET` | `/api/status` | 完整仪表盘状态（速率、缓冲、HF 归档、磁盘、最近分片） |
| `GET` / `PUT` | `/api/config` | 读写配置（密钥脱敏返回，留空/带 `***` 不覆盖） |
| `GET` / `POST` / `PUT` / `DELETE` | `/api/tasks`、`/api/tasks/{id}` | 任务增删改查 |
| `POST` | `/api/tasks/{id}/activate` | 切换当前 24h 生成任务 |
| `POST` | `/api/expand` | Agent 一句话正交拆解（纯文本输出，固定画幅 `9:16`） |
| `POST` | `/api/tasks/preview_prompts` | 基于当前词库随机抽样预览 N 条组合 Prompt（固定 `9:16`） |
| `POST` | `/api/worker/start` / `/api/worker/stop` | 启动 / 暂停 24h 双线程生成 |
| `POST` | `/api/hf/test` / `/api/hf/flush` | 测试 HF 连通 / 立即强制打包上传当前暂存 PNG |
| `GET` | `/api/feed/manifest?after_seq=0&limit=5000&order=desc` | 返回 Product WebP 列表与 HF 分片坐标 |
| `GET` | `/media/webp/{name}`、`/media/png/{name}` | 读取图片文件 |
| `POST` | `/api/items/{id}/mark` | 标记/取消喜欢 `{"marked": true}` |
| `GET` | `/api/marks`、`/api/marks/export.jsonl` | 查询或导出全部 Mark 记录（含 `hf_repo` / `hf_shard` / `hf_member`） |

---

## 4. `Animit Remote` Android App

- **安装包**：[animit-remote.apk](file:///d:/aidatabox/animit-remote.apk)（纯 Java、无 NDK / 无端侧模型，Android 10+ 任意手机可装，使用仓库统一调试签名 `keystore/animit-debug.keystore`，可与原版 `com.hyarto.animit` 共存）。
- **安装命令**：
  ```powershell
  D:\platform-tools\adb.exe install -r d:\aidatabox\animit-remote.apk
  ```
- **核心功能**：
  1. **局域网 Wi-Fi 自动同步**：通过 `ConnectivityManager.NetworkCallback` 与前台 30s 定时探测 `http://192.168.124.16:18090/api/ping`（可在设置中改地址），自动并发下载最新 WebP 并维护 **2 GiB** 本地滚动缓存（自动淘汰最旧未 Mark 文件）。
  2. **无限刷 Feed（`v1.1.0` 已看不重现 + 倒排追加）**：保留原版 Animit 深色粉紫渐变美学、`Shimmer` 骨架屏、`AspectImageView` 自适应比例、`x1 / x2 / x3` 双指捏合缩放网格与双击爱心爆裂动画。
     - **看过的不再展示**：滑动浏览或点开大图自动记录至本地 `seen_ids.json`（不打断当前滑动，方便上划补 ♥）；下次打开或点顶部 **`✓ 清已看`** 即只展示未看过的新图（`♥ Marked` 视图始终保留全部收藏，设置抽屉提供 **`Reset Seen History`** 重置按钮）。
     - **最旧未看在前 & 新增追加尾部**：默认按 `seq` 升序（`Oldest`）排列且同步时优先下载最旧未看图；刷图期间后台新增的图片**一律追加到列表末尾**，绝不跳动或顶掉当前阅读位置；2 GiB 缓存淘汰时优先清理**已看未收藏**的旧图。
  3. **离线 Mark + HF 原图溯源**：任意离线状态下点 ♥ 会写入本地 `pending_marks.json`，回到局域网自动同步给 `.16`；全屏预览支持下拉春弹关闭、保存到系统相册（`Pictures/AnimitRemote`），并展示 `HF Archive` 分片路径（点击即可复制，用于回 HF 拉取无损 PNG 原图）。
  4. **远程控制**：设置抽屉内可查看本地 2 GB 缓存进度条、清空未 Mark 缓存、一键启停 `.16` 的 24h Worker 或在手机浏览器打开 `:18090` 工坊。
