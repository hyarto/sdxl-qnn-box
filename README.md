# sdxl-qnn-box

Dual-box Snapdragon 8 Gen 3 (`pineapple`, Hexagon HTP v75, 7.1 GB RAM, Yocto Linux) **SDXL QNN NPU Inference**, **24h Continuous Feed Studio**, **Offloaded WebP q=95 HuggingFace WebDataset Archiver**, **EmbeddingGemma-2 NPU Proxy**, and **ONNX → QAIRT/QNN Conversion Toolchain**.

> Companion Android LAN Feed Client (`Animit Remote` v1.1.1, 8 GiB local rolling cache): see [`hyarto/animit` (`remote-generate` branch)](https://github.com/hyarto/animit/tree/remote-generate).

---

## Architecture Overview

```text
                       ┌───────────────────────────────────────────────────────────┐
                       │  Box .15 (Snapdragon 8 Gen 3, 7.1 GB RAM)                 │
                       │  • sdxl-clip.service (:18082) — CPU CLIP-L + CLIP-G       │
                       │  • sdxl-vae.service (:18083) — W8A16 QNN HTP0 VAE Decoder │
                       │      104 MiB, ~1.21s/img, 44.2 dB held-out PSNR           │
                       │  • sdxl-archiver.service (:18095, Nice=10)                │
                       │      Pulls PNGs from .16 → NEON img2webp (q=95, ~200 KB)  │
                       │      → WebDataset .tar (<stem>.webp + .txt + .json)       │
                       │      → HF Hub LFS Multipart Upload (~3.4 GB/day)          │
                       │  • embeddinggemma2-llama (:18081) + proxy (:18080)        │
                       └───────────────▲─────────────────────────┬─────────────────┘
                                       │ CLIP / 258 KB latent    │ PNG / shard_committed
                       ┌───────────────┴─────────────────────────▼─────────────────┐
                       │  Box .16 (Snapdragon 8 Gen 3, 7.1 GB RAM)                 │
                       │  • sdxl-npu.service (:18081) — Resident QNN HTP0 UNet     │
                       │      4 hot-switchable models:                             │
                       │      - dmd2_sdxl_4step_768x1344   (NO_VAE, ~3.24s/img!)   │
                       │      - intorealismUltra_v10_768x1344 (NO_VAE, 9:16)       │
                       │      - dmd2_sdxl_4step_1024       (1:1 + local VAE + i2i) │
                       │      - intorealismUltra_v10       (1:1 + local VAE + i2i) │
                       │  • sdxl-proxy.service (:18080) — 3-Stage Async Proxy & UI │
                       │  • sdxl-feed.service (:18090) — 24h Feed Studio           │
                       │      Agentic LLM prompt expander + WebP q=82 (8 GiB ring) │
                       │      + LAN feed API & APK hosting for Animit Remote       │
                       └───────────────────────────────────────────────────────────┘
```

---

## Directory Layout

| Path | Description |
|---|---|
| `box16-sdxl-qnn/` | Box `.16` QNN HTP0 startup script (`start_sdxl.sh`), tik-tok async proxy + 4-model hot-switching Web Console (`sdxl_proxy.py`, `console.html`), `model_size_768x1344.env`, and `systemd/` units (`sdxl-npu.service`, `sdxl-proxy.service`). |
| `box16-feed-studio/` | Box `.16` 24h Continuous Feed Studio (`feed_server.py`, `feed_console.html`, pure-stdlib `hf_uploader.py`, `config.example.json`, `sdxl-feed.service`). Supports Agentic plaintext prompt expansion, 8 GiB WebP `q=82` ring buffer, and remote archiver offloading. |
| `box15-clip-and-archiver/` | Box `.15` services: CPU CLIP encoder (`sdxl-clip/`), offloaded W8A16 VAE decoder (`sdxl-vae/`), offloaded WebP `q=95` compressor & HF WebDataset archiver (`sdxl-archiver/`), EmbeddingGemma-2 NPU proxy (`embeddinggemma2/`), and all 5 `systemd/` units. |
| `conversion/onnx_export/` | GPU ONNX export scripts (including `export_768x1344_gpu.py` with `CleanAttnProcessor` preserving `group_norm`/`spatial_norm` for VAE mid-block attention and calibration data export). |
| `conversion/qnn_compile/` | QAIRT 2.53 (`qnn-onnx-converter` + `qnn-context-binary-generator`) scripts for Hexagon HTP v75 W8A16 UNet & W8A16 VAE Decoder (`--bias_bitwidth 32 --use_per_channel_quantization`). |
| `patches/` | `local-dream-sdxl-dualbox-and-768x1344.patch` (full C++ diff adding `CLIP_ONLY`, `NO_CLIP`, `NO_VAE`, `VAE_ONLY`, `/encode_prompt`, `/decode_latent`, custom `LOCALDREAM_SDXL_W/H`, `SPILL_FILL_BYTES`, and disabling 2-tile VAE blend when W/H != 1024) and `img2webp.c`. |
| `docs/` | Operational runbooks & API docs: `BOX_INITIAL_SETUP.md`, `SDXL_API_DOCS.md`, `SDXL_FEED_AND_APP.md`. |

---

## Key Engineering Notes (Hard-Won Pitfalls)

1. **Native `768×1344` QNN HTP v75 Requirements**:
   - `LOCALDREAM_SDXL_SPILL_FILL_BYTES=1140850688` (1088 MiB) is required for the `768×1344` VAE Decoder graph (`1041.25 MiB` needed vs `920 MiB` default).
   - `PipelineSdxl.hpp`: disable VAE 2-tile blending when `LOCALDREAM_SDXL_W/H != 1024` (avoids array dimension mismatch crash).
   - `CleanAttnProcessor` during ONNX export MUST retain `spatial_norm` and `group_norm` (SDXL VAE `mid_block.attentions.0` has `GroupNorm(32, 512)`).
   - QAIRT W8A16 UNet quantization MUST pass all three flags: `--bias_bitwidth 32 --use_per_channel_quantization --use_native_input_files`.
2. **HuggingFace LFS Multipart & WebDataset Format**:
   - HF LFS Batch API returns **5-digit zero-padded part keys** (`"00001"`, `"00002"`, ...) in `actions.upload.header` and requires `Accept`/`Content-Type: application/vnd.git-lfs+json` with verbatim S3 `ETag`s on `complete_multipart`.
   - WebDataset `.tar` shards store `<stem>.webp` + `<stem>.txt` + `<stem>.json` (with `attrs_json` flattened as a JSON string for invariant PyArrow schema across tasks, and NO standalone `metadata.jsonl` file).
3. **Zero Secrets in Repo**:
   - All runtime credentials (HuggingFace token, OpenAI-compatible API key) live only in `config.json` (`chmod 600`) on the boxes and are gitignored.
