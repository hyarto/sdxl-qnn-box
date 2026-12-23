#!/usr/bin/env python3
"""
Dual-Box Async Tik-Tok SDXL 1024x1024 Proxy + Management Console.
- CLIP node (.15:18082): Resident CPU-only MNN CLIP-L + CLIP-G (clip_lock)
- NPU node  (.16:18081): Resident NO_CLIP QNN HTP0 SDXL UNet + 1024px VAE Dec/Enc (npu_lock)
- Supports hot model switching (dmd2_sdxl_4step_1024 <-> intorealismUltra_v10),
  aspect_ratio (aspect_pad_inpaint), img2img, and mask inpainting.
- Self-contained web console at /, /ui, /admin.
"""
import base64
import json
import os
import queue
import random
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LISTEN_HOST = os.environ.get("PROXY_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("PROXY_PORT", "18080"))
BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:18081")
BACKEND_SVC = os.environ.get("BACKEND_SVC", "sdxl-npu.service")
CLIP_URL = os.environ.get("CLIP_URL", "http://192.168.124.15:18082")
VAE_URL = os.environ.get("VAE_URL", "http://192.168.124.15:18083")
GEMMA_URL = os.environ.get("GEMMA_URL", "http://192.168.124.15:18080")
MEM_THRESHOLD_MB = int(os.environ.get("MEM_THRESHOLD_MB", "1500"))
REQ_TIMEOUT_S = int(os.environ.get("REQ_TIMEOUT_S", "300"))
CLIP_TIMEOUT_S = int(os.environ.get("CLIP_TIMEOUT_S", "60"))
VAE_TIMEOUT_S = int(os.environ.get("VAE_TIMEOUT_S", "60"))

BASE_DIR = "/data/sdxl_qnn"
MODELS_DIR = os.path.join(BASE_DIR, "models")
ACTIVE_MODEL_FILE = os.path.join(BASE_DIR, "active_model")
CONSOLE_HTML_PATH = os.path.join(BASE_DIR, "console.html")
DEFAULT_MODEL_ID = "dmd2_sdxl_4step_1024"

MODELS = {
    "dmd2_sdxl_4step_1024": {
        "id": "dmd2_sdxl_4step_1024",
        "name": "DMD2 SDXL 4-Step (1024px Fast)",
        "description": "Distilled 4-step CFG=1.0 LCM SDXL (QAIRT 2.53 UNet + QNN 2.28 VAE Dec/Enc). Supports aspect_ratio, img2img & inpaint (~4.3s/img pipelined).",
        "resolution": "1024x1024",
        "width": 1024,
        "height": 1024,
        "dir": os.path.join(MODELS_DIR, "dmd2_sdxl_4step_1024"),
        "defaults": {
            "steps": 4,
            "cfg": 1.0,
            "scheduler": "lcm",
            "negative_prompt": "",
        },
    },
    "intorealismUltra_v10": {
        "id": "intorealismUltra_v10",
        "name": "IntoRealism Ultra v10 (1024px Photoreal)",
        "description": "8-step CFG=1.5 Euler-A photorealistic SDXL (QNN 2.28 UNet + VAE Dec/Enc). Supports aspect_ratio, img2img & inpaint.",
        "resolution": "1024x1024",
        "width": 1024,
        "height": 1024,
        "dir": os.path.join(MODELS_DIR, "intorealismUltra_v10"),
        "defaults": {
            "steps": 8,
            "cfg": 1.5,
            "scheduler": "euler_a",
            "negative_prompt": "blurry, low quality, deformed, watermark",
        },
    },
    "dmd2_sdxl_4step_768x1344": {
        "id": "dmd2_sdxl_4step_768x1344",
        "name": "DMD2 SDXL 4-Step (Native 9:16 768×1344)",
        "description": "Native portrait 768×1344 (1MP SDXL) distilled 4-step CFG=1.0 LCM (QAIRT 2.53 W8A16 UNet + FP16 VAE Decoder). txt2img only.",
        "resolution": "768x1344",
        "width": 768,
        "height": 1344,
        "dir": os.path.join(MODELS_DIR, "dmd2_sdxl_4step_768x1344"),
        "defaults": {
            "steps": 4,
            "cfg": 1.0,
            "scheduler": "lcm",
            "negative_prompt": "",
        },
    },
    "intorealismUltra_v10_768x1344": {
        "id": "intorealismUltra_v10_768x1344",
        "name": "IntoRealism Ultra v10 (Native 9:16 768×1344)",
        "description": "Native portrait 768×1344 (1MP SDXL) 8-step CFG=1.5 Euler-A photorealistic (QAIRT 2.53 W8A16 UNet + FP16 VAE Decoder). txt2img only.",
        "resolution": "768x1344",
        "width": 768,
        "height": 1344,
        "dir": os.path.join(MODELS_DIR, "intorealismUltra_v10_768x1344"),
        "defaults": {
            "steps": 8,
            "cfg": 1.5,
            "scheduler": "euler_a",
            "negative_prompt": "blurry, low quality, deformed, watermark",
        },
    },
}

clip_lock = threading.Lock()
npu_lock = threading.Lock()
vae_lock = threading.Lock()
state_lock = threading.Lock()


def strip_data_url(s: str) -> str:
    s = str(s or "").strip()
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    return "".join(s.split())


def read_active_model_id() -> str:
    try:
        with open(ACTIVE_MODEL_FILE, "r", encoding="utf-8") as f:
            mid = f.read().strip()
        if mid in MODELS and os.path.isfile(os.path.join(MODELS[mid]["dir"], "unet.bin")):
            return mid
    except Exception:
        pass
    return DEFAULT_MODEL_ID


def write_active_model_id(model_id: str):
    tmp = ACTIVE_MODEL_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(model_id + "\n")
    os.replace(tmp, ACTIVE_MODEL_FILE)


def model_file_mb(model_dir: str, fname: str) -> float | None:
    p = os.path.join(model_dir, fname)
    try:
        return round(os.path.getsize(p) / (1024.0 * 1024.0), 1)
    except Exception:
        return None


def list_models_info() -> list[dict]:
    items = []
    for mid, meta in MODELS.items():
        unet_p = os.path.join(meta["dir"], "unet.bin")
        vae_p = os.path.join(meta["dir"], "vae_decoder.bin")
        vae_enc_p = os.path.join(meta["dir"], "vae_encoder.bin")
        has_enc = os.path.isfile(vae_enc_p)
        items.append({
            "id": mid,
            "name": meta["name"],
            "description": meta["description"],
            "resolution": meta["resolution"],
            "width": meta["width"],
            "height": meta["height"],
            "available": os.path.isfile(unet_p) and os.path.isfile(vae_p),
            "supports_img2img": has_enc,
            "unet_mb": model_file_mb(meta["dir"], "unet.bin"),
            "vae_mb": model_file_mb(meta["dir"], "vae_decoder.bin"),
            "vae_enc_mb": model_file_mb(meta["dir"], "vae_encoder.bin") if has_enc else None,
            "defaults": dict(meta["defaults"]),
        })
    return items


_INIT_MODEL = read_active_model_id()
state = {
    "active_model": _INIT_MODEL,
    "switching": False,
    "resolution": MODELS.get(_INIT_MODEL, MODELS[DEFAULT_MODEL_ID])["resolution"],
    "clip_node": CLIP_URL,
    "npu_node": BACKEND_URL,
    "vae_node": VAE_URL,
    "requests": 0,
    "succeeded": 0,
    "clip_errors": 0,
    "vae_errors": 0,
    "restarts": 0,
    "model_switches": 0,
    "total_clip_s": 0.0,
    "total_npu_s": 0.0,
    "total_vae_s": 0.0,
    "total_gen_s": 0.0,
    "last_clip_s": None,
    "last_npu_s": None,
    "last_vae_s": None,
    "last_gen_s": None,
    "last_batch_avg_s": None,
    "last_restart_ts": None,
    "last_restart_reason": None,
    "last_switch_s": None,
}


def current_model_id() -> str:
    with state_lock:
        return state["active_model"]


def current_model_meta() -> dict:
    mid = current_model_id()
    return MODELS.get(mid, MODELS[DEFAULT_MODEL_ID])


def model_supports_img2img(mid: str) -> bool:
    meta = MODELS.get(mid, MODELS[DEFAULT_MODEL_ID])
    return os.path.isfile(os.path.join(meta["dir"], "vae_encoder.bin"))


def current_model_defaults() -> dict:
    return dict(current_model_meta()["defaults"])


OPENAPI_SPEC = {
    "openapi": "3.0.3",
    "info": {
        "title": "SDXL Dual-Box Tik-Tok NPU Image Generation Service",
        "version": "2.3.0",
        "description": (
            "Dual-box Snapdragon 8 Gen 3 SDXL pipeline with hot model switching (1024×1024 & native 768×1344 portrait), `aspect_ratio`, `img2img`, `inpaint`, and web console (`/`):\n"
            "- **Box `.15:18082`**: Resident CPU-only MNN CLIP-L + CLIP-G encoder (`clip_lock`).\n"
            "- **Box `.16:18081`**: Resident `NO_CLIP` QNN HTP0 UNet + VAE Decoder (+ VAE Encoder on 1024px models) (`npu_lock`).\n\n"
            "Models:\n"
            "- `dmd2_sdxl_4step_1024` (1024×1024, `steps=4, cfg=1.0, scheduler=\"lcm\"`, i2i/inpaint)\n"
            "- `intorealismUltra_v10` (1024×1024, `steps=8, cfg=1.5, scheduler=\"euler_a\"`, i2i/inpaint)\n"
            "- `dmd2_sdxl_4step_768x1344` (native 9:16 768×1344, `steps=4, cfg=1.0, scheduler=\"lcm\"`, txt2img only)\n"
            "- `intorealismUltra_v10_768x1344` (native 9:16 768×1344, `steps=8, cfg=1.5, scheduler=\"euler_a\"`, txt2img only)"
        ),
    },
    "paths": {
        "/": {"get": {"summary": "Self-contained Web Management Console & Image Playground", "responses": {"200": {"description": "HTML"}}}},
        "/ui": {"get": {"summary": "Alias for Web Management Console", "responses": {"200": {"description": "HTML"}}}},
        "/admin": {"get": {"summary": "Alias for Web Management Console", "responses": {"200": {"description": "HTML"}}}},
        "/v1/images/generations": {
            "post": {
                "summary": "Generate a 1024px image (txt2img, aspect_ratio crop-pad, img2img, or mask inpaint)",
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/GenerateRequest"},
                            "example": {"prompt": "a photorealistic red panda in snowy pines, golden hour, 8k", "aspect_ratio": "16:9", "output_format": "png"},
                        }
                    },
                },
                "responses": {"200": {"description": "Base64 image JSON with actual width/height, clip_s/npu_s/timing_s, model"}},
            }
        },
        "/v1/images/batch": {
            "post": {
                "summary": "Pipelined multi-prompt batch generation across .15 (CLIP) and .16 (NPU)",
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "prompts": {"type": "array", "items": {"type": "string"}},
                                    "items": {"type": "array", "items": {"$ref": "#/components/schemas/GenerateRequest"}},
                                    "aspect_ratio": {"type": "string", "example": "16:9"},
                                    "steps": {"type": "integer"},
                                    "cfg": {"type": "number"},
                                    "scheduler": {"type": "string"},
                                    "negative_prompt": {"type": "string"},
                                    "denoise_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                                    "output_format": {"type": "string", "default": "png"},
                                },
                            }
                        }
                    },
                },
                "responses": {"200": {"description": "Batch images with per-item timings, actual width/height, and avg_s_per_image"}},
            }
        },
        "/generate/image": {
            "post": {
                "summary": "Generate an image and return raw image/png or image/jpeg bytes",
                "requestBody": {"required": True, "content": {"application/json": {"schema": {"$ref": "#/components/schemas/GenerateRequest"}}}},
                "responses": {"200": {"description": "Binary image (headers: X-Seed, X-Model, X-Width, X-Height, X-Clip-Time-S, X-Npu-Time-S, X-Gen-Time-S)"}},
            }
        },
        "/generate": {
            "post": {
                "summary": "Raw SSE stream passthrough to stable_diffusion_core after .15 CLIP encoding",
                "requestBody": {"required": True, "content": {"application/json": {"schema": {"$ref": "#/components/schemas/GenerateRequest"}}}},
                "responses": {"200": {"description": "text/event-stream"}},
            }
        },
        "/api/models": {"get": {"summary": "List available SDXL models, weights sizes, supports_img2img, defaults, and active model", "responses": {"200": {"description": "Models catalog JSON"}}}},
        "/api/models/switch": {
            "post": {
                "summary": "Hot-switch the active resident model on .16 (restarts sdxl-npu.service)",
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"type": "object", "required": ["model"], "properties": {"model": {"type": "string", "enum": list(MODELS.keys())}}}}},
                },
                "responses": {"200": {"description": "Switch result JSON"}, "400": {"description": "Invalid model"}, "500": {"description": "Switch failed"}},
            }
        },
        "/api/system/status": {"get": {"summary": "Live dual-box telemetry for .16 (NPU/Proxy) and .15 (CLIP/EmbeddingGemma-2)", "responses": {"200": {"description": "System telemetry JSON"}}}},
        "/health": {"get": {"summary": "Health of NPU (.16), CLIP (.15), active model, and timing stats", "responses": {"200": {"description": "Healthy"}, "503": {"description": "Degraded"}}}},
        "/proxy/stats": {"get": {"summary": "Detailed runtime statistics", "responses": {"200": {"description": "Stats JSON"}}}},
        "/proxy/restart": {"post": {"summary": "Manually restart sdxl-npu.service", "responses": {"200": {"description": "Restarted"}}}},
    },
    "components": {
        "schemas": {
            "GenerateRequest": {
                "type": "object",
                "required": ["prompt"],
                "properties": {
                    "prompt": {"type": "string"},
                    "negative_prompt": {"type": "string", "description": "Defaults to active model's negative_prompt"},
                    "aspect_ratio": {"type": "string", "description": "Optional W:H ratio via aspect_pad_inpaint, e.g. 16:9, 9:16, 4:3, 3:4, 3:2, 2:3 (omit or 1:1 for 1024x1024)"},
                    "image": {"type": "string", "description": "Optional base64 PNG/JPEG source image for img2img/inpaint (data URL prefix allowed)"},
                    "mask": {"type": "string", "description": "Optional base64 PNG/JPEG mask (white=inpaint, black=keep); requires image"},
                    "denoise_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "Defaults to 0.6 when image is provided"},
                    "steps": {"type": "integer", "minimum": 1, "maximum": 50, "description": "Defaults to active model's steps"},
                    "cfg": {"type": "number", "minimum": 1.0, "maximum": 15.0, "description": "Defaults to active model's cfg"},
                    "scheduler": {"type": "string", "enum": ["lcm", "euler_a", "dpm", "euler"], "description": "Defaults to active model's scheduler"},
                    "seed": {"type": "integer", "description": "Random if omitted"},
                    "output_format": {"type": "string", "default": "png", "enum": ["png", "jpeg"]},
                },
            }
        }
    },
}

DOCS_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>SDXL 1024px Dual-Box Service — OpenAPI Docs</title>
  <link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5/swagger-ui.css">
  <style>
    body { margin: 0; background: #fafafa; }
    .top { background: #0f172a; color: #e2e8f0; padding: 10px 20px; font-family: system-ui, sans-serif; font-size: 13px; display: flex; gap: 16px; align-items: center; }
    .top a { color: #38bdf8; text-decoration: none; }
  </style>
</head>
<body>
  <div class="top"><strong>SDXL Dual-Box API Docs</strong><a href="/">← Management Console</a><a href="/openapi.json">openapi.json</a></div>
  <div id="swagger-ui"></div>
  <script src="https://unpkg.com/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
  <script>
    window.onload = function() {
      if (window.SwaggerUIBundle) {
        SwaggerUIBundle({url: '/openapi.json', dom_id: '#swagger-ui', presets: [SwaggerUIBundle.presets.apis], layout: 'BaseLayout'});
      } else {
        document.getElementById('swagger-ui').innerHTML = '<pre style="padding:24px">Swagger UI CDN unreachable; raw schema at <a href="/openapi.json">/openapi.json</a></pre>';
      }
    };
  </script>
</body>
</html>
"""


def get_meminfo() -> dict:
    info = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1]) // 1024
    except Exception:
        pass
    total = info.get("MemTotal", 0)
    avail = info.get("MemAvailable", 9999)
    swap_total = info.get("SwapTotal", 0)
    swap_free = info.get("SwapFree", 0)
    return {
        "total_mb": total,
        "available_mb": avail,
        "used_mb": max(0, total - avail),
        "swap_total_mb": swap_total,
        "swap_used_mb": max(0, swap_total - swap_free),
    }


def get_mem_available_mb() -> int:
    return get_meminfo()["available_mb"]


def get_uptime_s() -> float:
    try:
        with open("/proc/uptime", "r", encoding="utf-8") as f:
            return round(float(f.read().split()[0]), 1)
    except Exception:
        return 0.0


def get_loadavg() -> list[float]:
    try:
        with open("/proc/loadavg", "r", encoding="utf-8") as f:
            parts = f.read().split()
            return [float(parts[0]), float(parts[1]), float(parts[2])]
    except Exception:
        return [0.0, 0.0, 0.0]


def get_max_temp_c() -> float | None:
    best = None
    tz_root = "/sys/class/thermal"
    try:
        for entry in os.listdir(tz_root):
            if not entry.startswith("thermal_zone"):
                continue
            tp = os.path.join(tz_root, entry, "temp")
            try:
                with open(tp, "r", encoding="utf-8") as f:
                    raw = int(f.read().strip())
                c = raw / 1000.0 if abs(raw) > 200 else float(raw)
                if 0.0 < c < 130.0:
                    best = c if best is None else max(best, c)
            except Exception:
                continue
    except Exception:
        pass
    return round(best, 1) if best is not None else None


def get_disk_gb(path: str = "/data") -> dict:
    try:
        u = shutil.disk_usage(path)
        g = 1024.0 ** 3
        return {"total_gb": round(u.total / g, 1), "used_gb": round(u.used / g, 1), "free_gb": round(u.free / g, 1)}
    except Exception:
        return {"total_gb": 0.0, "used_gb": 0.0, "free_gb": 0.0}


def svc_status(name: str) -> str:
    try:
        r = subprocess.run(["systemctl", "is-active", name], capture_output=True, text=True, timeout=2)
        return r.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def url_health(base_url: str, timeout=2.0) -> tuple[bool, float | None]:
    t0 = time.time()
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=timeout) as r:
            ms = (time.time() - t0) * 1000.0
            return r.status == 200, round(ms, 1)
    except Exception:
        return False, None


def fetch_json(url: str, timeout=2.0) -> tuple[bool, dict | None, float | None]:
    t0 = time.time()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            ms = (time.time() - t0) * 1000.0
            return r.status == 200, json.loads(r.read().decode("utf-8")), round(ms, 1)
    except Exception:
        return False, None, None


def restart_backend(reason: str, is_switch: bool = False) -> tuple[bool, float]:
    t0 = time.time()
    print(f"[sdxl-proxy] restarting {BACKEND_SVC}: {reason} (switch={is_switch})", flush=True)
    if not is_switch:
        with state_lock:
            state["restarts"] += 1
            state["last_restart_ts"] = time.time()
            state["last_restart_reason"] = reason
    try:
        subprocess.run(["systemctl", "restart", BACKEND_SVC], check=False, timeout=25)
    except Exception as e:
        print(f"[sdxl-proxy] systemctl restart error: {e}", flush=True)
    for _ in range(70):
        ok, _ = url_health(BACKEND_URL, timeout=1.5)
        if ok:
            dt = round(time.time() - t0, 2)
            print(f"[sdxl-proxy] backend ready in {dt}s, mem={get_mem_available_mb()}MB", flush=True)
            return True, dt
        time.sleep(0.5)
    dt = round(time.time() - t0, 2)
    print(f"[sdxl-proxy] backend failed to recover within {dt}s", flush=True)
    return False, dt


def ensure_backend_ready():
    mem_mb = get_mem_available_mb()
    if mem_mb < MEM_THRESHOLD_MB:
        restart_backend(f"MemAvailable={mem_mb}MB < {MEM_THRESHOLD_MB}MB")
        return
    ok, _ = url_health(BACKEND_URL, timeout=2.0)
    if not ok:
        restart_backend("backend health check failed")


def build_base_request(user_req: dict, defaults: dict | None = None) -> tuple[dict, str, int]:
    d = defaults if defaults is not None else current_model_defaults()
    prompt = str(user_req.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("Missing required field 'prompt'")
    fmt = str(user_req.get("output_format", d.get("output_format", "png"))).lower()
    if fmt not in ("png", "jpeg"):
        fmt = "png"
    seed = user_req.get("seed")
    if seed is None or seed == "":
        seed = random.randint(1, 2**31 - 1)
    else:
        seed = int(seed)
    steps_raw = user_req.get("steps")
    cfg_raw = user_req.get("cfg")
    sched_raw = user_req.get("scheduler")
    neg_raw = user_req.get("negative_prompt")
    payload = {
        "prompt": prompt,
        "negative_prompt": str(d.get("negative_prompt", "") if neg_raw is None else neg_raw),
        "steps": int(d.get("steps", 4) if steps_raw is None or steps_raw == "" else steps_raw),
        "cfg": float(d.get("cfg", 1.0) if cfg_raw is None or cfg_raw == "" else cfg_raw),
        "scheduler": str(d.get("scheduler", "lcm") if sched_raw is None or sched_raw == "" else sched_raw),
        "seed": seed,
        "output_format": fmt,
    }

    ar_raw = user_req.get("aspect_ratio", d.get("aspect_ratio"))
    meta = current_model_meta()
    supports_i2i = os.path.isfile(os.path.join(meta["dir"], "vae_encoder.bin"))

    img_raw = user_req.get("image")
    mask_raw = user_req.get("mask")
    has_image = img_raw is not None and str(img_raw).strip() != ""
    has_mask = mask_raw is not None and str(mask_raw).strip() != ""
    if has_mask and not has_image:
        raise ValueError("'mask' requires 'image'")
    if (has_image or has_mask) and not supports_i2i:
        raise ValueError(
            f"Model '{meta['id']}' ({meta['resolution']}) is native txt2img-only (no VAEEncoder); "
            "switch to a 1024x1024 model for img2img/inpaint."
        )

    if supports_i2i and ar_raw is not None:
        ar = str(ar_raw).strip()
        if ar and ar != "1:1":
            payload["aspect_ratio"] = ar

    if has_image:
        payload["image"] = strip_data_url(img_raw)
        ds_raw = user_req.get("denoise_strength", d.get("denoise_strength"))
        ds = 0.6 if ds_raw is None or ds_raw == "" else float(ds_raw)
        payload["denoise_strength"] = max(0.0, min(1.0, ds))
    elif user_req.get("denoise_strength") not in (None, ""):
        ds = float(user_req.get("denoise_strength"))
        payload["denoise_strength"] = max(0.0, min(1.0, ds))

    if has_mask:
        payload["mask"] = strip_data_url(mask_raw)

    return payload, fmt, seed


def call_clip_encode(payload: dict) -> tuple[dict, float]:
    meta = current_model_meta()
    clip_body = json.dumps({
        "prompt": payload["prompt"],
        "negative_prompt": payload["negative_prompt"],
        "cfg": payload["cfg"],
        "width": int(meta["width"]),
        "height": int(meta["height"]),
    }).encode("utf-8")
    last_err = None
    for attempt in range(2):
        t0 = time.time()
        try:
            with clip_lock:
                req = urllib.request.Request(
                    f"{CLIP_URL}/encode_prompt",
                    data=clip_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=CLIP_TIMEOUT_S) as resp:
                    cond = json.loads(resp.read().decode("utf-8"))
            return cond, time.time() - t0
        except Exception as e:
            last_err = e
            with state_lock:
                state["clip_errors"] += 1
            if attempt == 0:
                time.sleep(0.5)
    raise RuntimeError(f"CLIP node ({CLIP_URL}) error: {last_err}")


def call_vae_decode(latent_b64: str, width: int, height: int, fmt: str) -> tuple[str, float]:
    vae_body = json.dumps({
        "latent_b64": latent_b64,
        "width": int(width),
        "height": int(height),
        "output_format": fmt or "png",
    }).encode("utf-8")
    last_err = None
    for attempt in range(2):
        t0 = time.time()
        try:
            with vae_lock:
                req = urllib.request.Request(
                    f"{VAE_URL}/decode_latent",
                    data=vae_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=VAE_TIMEOUT_S) as resp:
                    out = json.loads(resp.read().decode("utf-8"))
            img_b64 = out.get("image")
            if not img_b64:
                raise RuntimeError("VAE node returned no image")
            return img_b64, time.time() - t0
        except Exception as e:
            last_err = e
            with state_lock:
                state["vae_errors"] += 1
            if attempt == 0:
                time.sleep(0.5)
    raise RuntimeError(f"VAE node ({VAE_URL}) error: {last_err}")


def call_backend_generate(payload: dict) -> tuple[bytes, str | None, str | None, int, int, dict]:
    raw_req = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BACKEND_URL}/generate",
        data=raw_req,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=REQ_TIMEOUT_S) as resp:
        raw = resp.read()
    text = raw.decode("utf-8", errors="replace")
    img_b64 = None
    latent_b64 = None
    complete_obj = {}
    err_msg = None
    meta = current_model_meta()
    out_w = int(meta["width"])
    out_h = int(meta["height"])
    for line in text.splitlines():
        if line.startswith("data:"):
            line = line[5:].strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if obj.get("type") == "error":
            err_msg = obj.get("message", "unknown backend error")
        elif obj.get("type") == "complete" or "image" in obj or "latent_b64" in obj:
            complete_obj = obj
            img_b64 = obj.get("image") or obj.get("data")
            latent_b64 = obj.get("latent_b64")
            if obj.get("width"):
                out_w = int(obj["width"])
            if obj.get("height"):
                out_h = int(obj["height"])
    if err_msg:
        raise RuntimeError(f"backend generation error: {err_msg}")
    if not img_b64 and not latent_b64:
        raise RuntimeError(f"backend returned no image or latent (len={len(raw)})")
    return raw, img_b64, latent_b64, out_w, out_h, complete_obj


def run_npu_stage(payload: dict, cond: dict) -> tuple[bytes, str, float, float, str, int, int]:
    full_payload = {**payload, "precomputed_cond": cond}
    raw_sse = b""
    img_b64 = None
    latent_b64 = None
    complete_obj = {}
    out_w = 0
    out_h = 0
    npu_s = 0.0
    used_model = ""
    with npu_lock:
        ensure_backend_ready()
        used_model = current_model_id()
        last_err = None
        for attempt in range(2):
            t0 = time.time()
            try:
                raw_sse, img_b64, latent_b64, out_w, out_h, complete_obj = call_backend_generate(full_payload)
                npu_s = time.time() - t0
                last_err = None
                break
            except Exception as e:
                last_err = str(e)
                if attempt == 0:
                    restart_backend(f"error during /generate: {e}")
                    continue
        if last_err is not None:
            raise RuntimeError(f"sdxl NPU backend failure: {last_err}")

    # Release npu_lock BEFORE Stage 3 remote VAE decode so the next request's UNet overlaps with VAE!
    vae_s = 0.0
    if latent_b64 and not img_b64:
        img_b64, vae_s = call_vae_decode(latent_b64, out_w, out_h, payload.get("output_format", "png"))
        evt = dict(complete_obj)
        evt.pop("latent_b64", None)
        evt["image"] = img_b64
        raw_sse = f"event: complete\ndata: {json.dumps(evt, ensure_ascii=False)}\n\n".encode("utf-8")
    return raw_sse, img_b64, npu_s, vae_s, used_model, out_w, out_h


def record_success(clip_s: float, npu_s: float, active_s: float, vae_s: float = 0.0):
    with state_lock:
        state["succeeded"] += 1
        state["total_clip_s"] += clip_s
        state["total_npu_s"] += npu_s
        state["total_vae_s"] += vae_s
        state["total_gen_s"] += active_s
        state["last_clip_s"] = round(clip_s, 3)
        state["last_npu_s"] = round(npu_s, 3)
        state["last_vae_s"] = round(vae_s, 3)
        state["last_gen_s"] = round(active_s, 3)


def stats_snapshot() -> dict:
    with state_lock:
        snap = dict(state)
    n = snap["succeeded"]
    snap["model"] = snap["active_model"]
    snap["avg_clip_s"] = round(snap["total_clip_s"] / n, 3) if n else None
    snap["avg_npu_s"] = round(snap["total_npu_s"] / n, 3) if n else None
    snap["avg_vae_s"] = round(snap["total_vae_s"] / n, 3) if n else None
    snap["avg_total_s"] = round(snap["total_gen_s"] / n, 3) if n else None
    snap["mem_available_mb"] = get_mem_available_mb()
    snap["mem_threshold_mb"] = MEM_THRESHOLD_MB
    return snap


def build_system_status() -> dict:
    mem = get_meminfo()
    disk = get_disk_gb("/data")
    npu_ok, npu_ms = url_health(BACKEND_URL, timeout=1.5)
    clip_ok, clip_ms = url_health(CLIP_URL, timeout=1.5)
    vae_ok, vae_ms = url_health(VAE_URL, timeout=1.5)
    gemma_ok, gemma_data, gemma_ms = fetch_json(f"{GEMMA_URL}/health", timeout=2.0)
    snap = stats_snapshot()
    return {
        "timestamp": int(time.time()),
        "box16": {
            "hostname": socket.gethostname(),
            "ip": "192.168.124.16",
            "uptime_s": get_uptime_s(),
            "loadavg": get_loadavg(),
            "max_temp_c": get_max_temp_c(),
            "mem": {
                "total_mb": mem["total_mb"],
                "available_mb": mem["available_mb"],
                "used_mb": mem["used_mb"],
                "threshold_mb": MEM_THRESHOLD_MB,
            },
            "swap": {"total_mb": mem["swap_total_mb"], "used_mb": mem["swap_used_mb"]},
            "disk_data": disk,
            "services": {
                "sdxl_npu": svc_status("sdxl-npu.service"),
                "sdxl_proxy": svc_status("sdxl-proxy.service"),
            },
            "npu_ok": npu_ok,
            "npu_latency_ms": npu_ms,
            "active_model": snap["active_model"],
            "switching": snap["switching"],
            "stats": snap,
        },
        "box15": {
            "ip": "192.168.124.15",
            "clip_url": CLIP_URL,
            "clip_ok": clip_ok,
            "clip_latency_ms": clip_ms,
            "vae_url": VAE_URL,
            "vae_ok": vae_ok,
            "vae_latency_ms": vae_ms,
            "gemma_url": GEMMA_URL,
            "gemma_ok": gemma_ok,
            "gemma_latency_ms": gemma_ms,
            "gemma_health": gemma_data,
        },
    }


def switch_model(target_id: str) -> tuple[int, dict]:
    target_id = str(target_id or "").strip()
    if target_id not in MODELS:
        return 400, {"ok": False, "error": f"Unknown model '{target_id}'. Available: {list(MODELS.keys())}"}
    meta = MODELS[target_id]
    unet_p = os.path.join(meta["dir"], "unet.bin")
    vae_p = os.path.join(meta["dir"], "vae_decoder.bin")
    if not (os.path.isfile(unet_p) and os.path.isfile(vae_p)):
        return 400, {"ok": False, "error": f"Model weights missing for '{target_id}'"}

    with npu_lock:
        with state_lock:
            state["switching"] = True
        try:
            prev_model = read_active_model_id()
            write_active_model_id(target_id)
            ok, dt = restart_backend(f"switch model {prev_model} -> {target_id}", is_switch=True)
            if not ok:
                write_active_model_id(prev_model)
                return 500, {
                    "ok": False,
                    "error": f"Failed to start sdxl-npu.service with '{target_id}' within {dt}s",
                    "active_model": prev_model,
                    "switch_s": dt,
                    "mem_available_mb": get_mem_available_mb(),
                }
            with state_lock:
                state["active_model"] = target_id
                state["resolution"] = meta["resolution"]
                state["model_switches"] += 1
                state["last_switch_s"] = dt
            return 200, {
                "ok": True,
                "active_model": target_id,
                "previous_model": prev_model,
                "resolution": meta["resolution"],
                "width": meta["width"],
                "height": meta["height"],
                "supports_img2img": os.path.isfile(os.path.join(meta["dir"], "vae_encoder.bin")),
                "switch_s": dt,
                "mem_available_mb": get_mem_available_mb(),
                "defaults": dict(meta["defaults"]),
            }
        finally:
            with state_lock:
                state["switching"] = False


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_bytes(self, code: int, ctype: str, body: bytes, extra_headers=None):
        self.send_response(code)
        self._cors_headers()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj: dict):
        self._send_bytes(code, "application/json", json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path_only = self.path.split("?")[0]
        if path_only in ("/", "/ui", "/admin", "/ui/", "/admin/"):
            try:
                with open(CONSOLE_HTML_PATH, "rb") as f:
                    html = f.read()
                self._send_bytes(200, "text/html; charset=utf-8", html)
            except Exception as e:
                self._send_bytes(500, "text/plain; charset=utf-8", f"console.html missing: {e}".encode("utf-8"))
            return
        if path_only == "/openapi.json":
            self._send_json(200, OPENAPI_SPEC)
            return
        if path_only in ("/docs", "/docs/"):
            self._send_bytes(200, "text/html; charset=utf-8", DOCS_HTML.encode("utf-8"))
            return
        if path_only == "/api/models":
            with state_lock:
                active = state["active_model"]
                switching = state["switching"]
            self._send_json(200, {"active_model": active, "switching": switching, "models": list_models_info()})
            return
        if path_only == "/api/system/status":
            self._send_json(200, build_system_status())
            return
        if path_only == "/health":
            npu_ok, _ = url_health(BACKEND_URL, timeout=2.0)
            clip_ok, _ = url_health(CLIP_URL, timeout=2.0)
            vae_ok, _ = url_health(VAE_URL, timeout=2.0)
            ok = npu_ok and clip_ok
            snap = stats_snapshot()
            self._send_json(200 if ok else 503, {
                "status": "ok" if ok else "degraded",
                "backend": "ok" if npu_ok else "down",
                "clip_backend": "ok" if clip_ok else "down",
                "vae_backend": "ok" if vae_ok else "down",
                **snap,
            })
            return
        if path_only == "/proxy/stats":
            self._send_json(200, stats_snapshot())
            return
        self._send_json(404, {"error": {"message": f"Not found: {path_only}"}})

    def _handle_batch(self, user_req: dict):
        base_d = current_model_defaults()
        defaults = {
            "steps": base_d["steps"] if user_req.get("steps") in (None, "") else user_req.get("steps"),
            "cfg": base_d["cfg"] if user_req.get("cfg") in (None, "") else user_req.get("cfg"),
            "scheduler": base_d["scheduler"] if user_req.get("scheduler") in (None, "") else user_req.get("scheduler"),
            "negative_prompt": base_d["negative_prompt"] if user_req.get("negative_prompt") is None else user_req.get("negative_prompt"),
            "aspect_ratio": user_req.get("aspect_ratio"),
            "denoise_strength": user_req.get("denoise_strength"),
            "output_format": user_req.get("output_format", "png"),
        }
        raw_items = user_req.get("items")
        if raw_items is None:
            prompts = user_req.get("prompts") or []
            raw_items = [{"prompt": p} for p in prompts if str(p).strip()]
        if not raw_items:
            self._send_json(400, {"error": {"message": "Provide non-empty 'prompts' or 'items'"}})
            return
        parsed = []
        for idx, it in enumerate(raw_items):
            payload, fmt, seed = build_base_request(it, defaults)
            parsed.append((idx, payload, fmt, seed))

        with state_lock:
            state["requests"] += len(parsed)

        t_batch0 = time.time()
        q: queue.Queue = queue.Queue(maxsize=2)
        producer_err = []

        def clip_producer():
            try:
                for idx, payload, fmt, seed in parsed:
                    t_item0 = time.time()
                    cond, clip_s = call_clip_encode(payload)
                    q.put((idx, payload, fmt, seed, cond, clip_s, t_item0))
            except Exception as e:
                producer_err.append(e)
            finally:
                q.put(None)

        th = threading.Thread(target=clip_producer, daemon=True)
        th.start()

        results = []
        used_model = current_model_id()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                idx, payload, fmt, seed, cond, clip_s, t_item0 = item
                _, img_b64, npu_s, vae_s, used_model, out_w, out_h = run_npu_stage(payload, cond)
                active_s = clip_s + npu_s + vae_s
                elapsed_s = time.time() - t_item0
                record_success(clip_s, npu_s, active_s, vae_s)
                results.append({
                    "index": idx,
                    "prompt": payload["prompt"],
                    "seed": seed,
                    "model": used_model,
                    "width": out_w,
                    "height": out_h,
                    "output_format": fmt,
                    "clip_s": round(clip_s, 3),
                    "npu_s": round(npu_s, 3),
                    "vae_s": round(vae_s, 3),
                    "timing_s": round(active_s, 3),
                    "elapsed_s": round(elapsed_s, 3),
                    "b64_json": img_b64,
                })
        except Exception as e:
            th.join(timeout=5)
            self._send_json(502, {"error": {"message": str(e), "type": "proxy_error"}})
            return

        th.join(timeout=5)
        if producer_err:
            self._send_json(502, {"error": {"message": str(producer_err[0]), "type": "clip_error"}})
            return

        total_batch_s = time.time() - t_batch0
        batch_avg_s = round(total_batch_s / len(results), 3)
        with state_lock:
            state["last_batch_avg_s"] = batch_avg_s
        self._send_json(200, {
            "created": int(time.time()),
            "model": used_model,
            "count": len(results),
            "total_s": round(total_batch_s, 3),
            "avg_s_per_image": batch_avg_s,
            "data": results,
        })

    def do_POST(self):
        path_only = self.path.split("?")[0]
        if path_only == "/proxy/restart":
            with npu_lock:
                ok, dt = restart_backend("manual /proxy/restart")
            self._send_json(200 if ok else 500, {"restarted": ok, "restart_s": dt})
            return

        clen = int(self.headers.get("Content-Length", "0"))
        raw_in = self.rfile.read(clen) if clen > 0 else b"{}"
        try:
            user_req = json.loads(raw_in.decode("utf-8"))
        except Exception as e:
            self._send_json(400, {"error": {"message": f"Invalid JSON: {e}", "type": "invalid_request_error"}})
            return

        if path_only == "/api/models/switch":
            code, body = switch_model(user_req.get("model", ""))
            self._send_json(code, body)
            return

        if path_only == "/v1/images/batch":
            try:
                self._handle_batch(user_req)
            except Exception as e:
                self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
            return

        if path_only not in ("/v1/images/generations", "/generate/image", "/generate"):
            self._send_json(404, {"error": {"message": f"Not found: {path_only}"}})
            return

        try:
            payload, fmt, seed = build_base_request(user_req)
        except Exception as e:
            self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
            return

        with state_lock:
            state["requests"] += 1

        t_req0 = time.time()
        try:
            cond, clip_s = call_clip_encode(payload)
            raw_sse, img_b64, npu_s, vae_s, used_model, out_w, out_h = run_npu_stage(payload, cond)
        except Exception as e:
            self._send_json(502, {"error": {"message": str(e), "type": "proxy_error"}})
            return

        total_s = time.time() - t_req0
        record_success(clip_s, npu_s, total_s, vae_s)

        if path_only == "/generate":
            self._send_bytes(200, "text/event-stream", raw_sse)
        elif path_only == "/generate/image":
            img_bytes = base64.b64decode(img_b64)
            ctype = "image/jpeg" if fmt == "jpeg" else "image/png"
            self._send_bytes(200, ctype, img_bytes, extra_headers={
                "X-Seed": seed,
                "X-Model": used_model,
                "X-Width": out_w,
                "X-Height": out_h,
                "X-Clip-Time-S": f"{clip_s:.3f}",
                "X-Npu-Time-S": f"{npu_s:.3f}",
                "X-Vae-Time-S": f"{vae_s:.3f}",
                "X-Gen-Time-S": f"{total_s:.3f}",
            })
        else:
            self._send_json(200, {
                "created": int(time.time()),
                "model": used_model,
                "seed": seed,
                "width": out_w,
                "height": out_h,
                "output_format": fmt,
                "clip_s": round(clip_s, 3),
                "npu_s": round(npu_s, 3),
                "vae_s": round(vae_s, 3),
                "timing_s": round(total_s, 3),
                "data": [{"b64_json": img_b64}],
            })


if __name__ == "__main__":
    print(
        f"[sdxl-proxy] console+tik-tok on {LISTEN_HOST}:{LISTEN_PORT} | model={current_model_id()} | CLIP={CLIP_URL} | NPU={BACKEND_URL} (mem guard < {MEM_THRESHOLD_MB}MB)",
        flush=True,
    )
    with npu_lock:
        ensure_backend_ready()
    srv = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), ProxyHandler)
    srv.serve_forever()
