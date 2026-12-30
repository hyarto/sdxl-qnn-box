#!/usr/bin/env python3
"""
Qwen-Image-2.1 Dual-Box Tik-Tok Proxy & Batched TE Coordinator (:18080 on Box .16).
- Compatible with sdxl-feed (:18090) and OpenAI /v1/images/generations.
- Micro-batches incoming prompts onto local Box .16 Dual-HTP0 Qwen3-VL-8B (:18082/v1/encode_batch, ~0.79s/prompt at B=4).
- Injects FP16 text embeddings into Box .17 Dedicated Triple-HTP0 DiT (:18081/v1/inject_cond).
- Dispatches DiT rendering to Box .17 (:18081/v1/images/generations) with zero TE reload and 100% NPU overlap.
"""
import base64
import json
import os
import random
import struct
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from te_guard import check_te_items_finite, clamp_prompt_for_te, clamp_te_items_tokens, heal_te_services
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LISTEN_HOST = os.environ.get("PROXY_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("PROXY_PORT", "18080"))
TE_URL = os.environ.get("TE_URL", "http://127.0.0.1:18082").rstrip("/")
DIT_URL = os.environ.get("DIT_URL", "http://192.168.124.17:18081").rstrip("/")
BATCH_MAX = int(os.environ.get("TE_BATCH_MAX", "4"))
BATCH_WINDOW_S = float(os.environ.get("TE_BATCH_WINDOW_S", "0.15"))
DIT_MAX_COND_TOKENS = int(os.environ.get("DIT_MAX_COND_TOKENS", "160"))
GPU22_URL = os.environ.get("GPU22_URL", "http://192.168.124.22:18210").rstrip("/")
CONSOLE_HTML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "console.html")

_backends_cache = {"ts": 0.0, "data": {}}
_backends_lock = threading.Lock()


def _probe_url(url: str, timeout: float = 1.8) -> tuple[bool, dict | None]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            raw = r.read().decode("utf-8", errors="ignore")
            try:
                return True, json.loads(raw)
            except Exception:
                return True, None
    except Exception:
        return False, None


def get_backends_status() -> dict:
    now = time.time()
    with _backends_lock:
        if now - _backends_cache["ts"] < 3.0 and _backends_cache["data"]:
            return _backends_cache["data"]
    out = {}
    def _run(key, url):
        ok, payload = _probe_url(url)
        out[key] = (ok, payload)
    ts = [
        threading.Thread(target=_run, args=("te", f"{TE_URL}/v1/models")),
        threading.Thread(target=_run, args=("dit", f"{DIT_URL}/v1/models")),
        threading.Thread(target=_run, args=("gpu22", f"{GPU22_URL}/health")),
    ]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=2.2)
    te_ok, _ = out.get("te", (False, None))
    dit_ok, _ = out.get("dit", (False, None))
    g_ok, g_data = out.get("gpu22", (False, None))
    g_info = {"reachable": bool(g_ok), "url": GPU22_URL}
    if g_ok and isinstance(g_data, dict):
        g_info.update({
            "model_loaded": bool(g_data.get("model_loaded")),
            "worker_state": g_data.get("worker_state"),
            "queued_jobs": g_data.get("queued_jobs", 0),
            "gpu_memory": g_data.get("gpu_memory"),
        })
    res = {
        "te": {"ok": bool(te_ok), "url": TE_URL},
        "dit": {"ok": bool(dit_ok), "url": DIT_URL},
        "gpu22": g_info,
    }
    with _backends_lock:
        _backends_cache["ts"] = time.time()
        _backends_cache["data"] = res
    return res

PRESETS = {
    "qwen_image_2_1_turbo_5step_512x896": {
        "name": "Qwen-Image-2.1-Turbo 7B (5-Step 512x896, Recommended)",
        "width": 512, "height": 896, "steps": 5, "cfg": 1.0,
        "sigmas": [1.0, 0.95418, 0.89508, 0.704534, 0.414568, 0.0],
    },
    "qwen_image_2_1_turbo_4step_512x896": {
        "name": "Qwen-Image-2.1-Turbo 7B (4-Step Turbo 512x896)",
        "width": 512, "height": 896, "steps": 4, "cfg": 1.0,
        "sigmas": [1.0, 0.926626, 0.704534, 0.414568, 0.0],
    },
    "qwen_image_2_1_turbo_6step_512x896": {
        "name": "Qwen-Image-2.1-Turbo 7B (6-Step HQ 512x896)",
        "width": 512, "height": 896, "steps": 6, "cfg": 1.0,
        "sigmas": [1.0, 0.966, 0.926626, 0.865, 0.704534, 0.414568, 0.0],
    },
    "qwen_image_2_1_turbo_5step_768x1344": {
        "name": "Qwen-Image-2.1-Turbo 7B (5-Step 1MP 768x1344)",
        "width": 768, "height": 1344, "steps": 5, "cfg": 1.0,
        "sigmas": [1.0, 0.95418, 0.89508, 0.704534, 0.414568, 0.0],
    },
}
# Legacy aliases from sdxl-feed tasks so existing tasks switch seamlessly to Qwen-Image-2.1!
MODEL_ALIASES = {
    "dmd2_sdxl_4step_768x1344": "qwen_image_2_1_turbo_5step_512x896",
    "intorealismUltra_v10_768x1344": "qwen_image_2_1_turbo_5step_512x896",
    "dmd2_sdxl_4step_1024": "qwen_image_2_1_turbo_5step_512x896",
}

active_model_lock = threading.Lock()
active_model_id = "qwen_image_2_1_turbo_5step_512x896"
dit_lock = threading.Lock()

stats_lock = threading.Lock()
stats = {
    "generated": 0,
    "non_native_adapted": 0,
    "cond_tokens_clamped": 0,
    "te_batches": 0,
    "te_prompts": 0,
    "last_te_ms": 0,
    "last_dit_s": 0.0,
    "last_error": None,
}


def get_native_render_size() -> tuple[int, int]:
    """Return Box .17's locked native DiT (width, height) from the active preset.

    Box .17 runs sd-server with SD_KEEP_COMPUTE_WORKSPACE=1 on Triple-HTP0 RPC.
    Sending any other (width, height) corrupts the HTP0 compute workspace for all
    subsequent renders until qwen-dit-server restarts.
    """
    with active_model_lock:
        p = PRESETS[active_model_id]
    return int(p["width"]), int(p["height"])


def crop_and_resize_png_bytes(png_bytes: bytes, req_w: int, req_h: int) -> tuple[bytes, dict]:
    """Center-crop PNG to target aspect ratio and Lanczos-scale to (req_w, req_h) via GStreamer."""
    if len(png_bytes) < 24 or png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("input image is not a valid PNG")
    src_w, src_h = struct.unpack(">II", png_bytes[16:24])
    if src_w == req_w and src_h == req_h:
        return png_bytes, {"src": f"{src_w}x{src_h}", "crop": f"{src_w}x{src_h}", "dst": f"{req_w}x{req_h}", "ms": 0}

    src_ar = src_w / src_h
    dst_ar = req_w / req_h
    if src_ar > dst_ar:
        crop_h = src_h
        crop_w = max(1, min(src_w, int(round(src_h * dst_ar))))
    else:
        crop_w = src_w
        crop_h = max(1, min(src_h, int(round(src_w / dst_ar))))
    left = (src_w - crop_w) // 2
    right = src_w - crop_w - left
    top = (src_h - crop_h) // 2
    bottom = src_h - crop_h - top

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="qwen_crop_") as td:
        inp = os.path.join(td, "in.png")
        outp = os.path.join(td, "out.png")
        with open(inp, "wb") as f:
            f.write(png_bytes)
        cmd = [
            "gst-launch-1.0", "-q",
            "filesrc", f"location={inp}", "!", "pngdec", "!",
            "videocrop", f"top={top}", f"bottom={bottom}", f"left={left}", f"right={right}", "!",
            "videoscale", "method=3", "!",
            f"video/x-raw,width={req_w},height={req_h}", "!",
            "pngenc", "compression-level=3", "!",
            "filesink", f"location={outp}",
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=20)
        if res.returncode != 0 or not os.path.isfile(outp):
            err = res.stderr.decode("utf-8", errors="ignore")[:240]
            raise RuntimeError(f"gst crop/resize failed (rc={res.returncode}): {err}")
        with open(outp, "rb") as f:
            out_bytes = f.read()

    if len(out_bytes) < 24 or out_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("gst crop/resize produced invalid PNG")
    out_w, out_h = struct.unpack(">II", out_bytes[16:24])
    if (out_w, out_h) != (req_w, req_h):
        raise RuntimeError(f"gst output size mismatch: got {out_w}x{out_h}, expected {req_w}x{req_h}")
    dt_ms = int((time.time() - t0) * 1000)
    return out_bytes, {
        "src": f"{src_w}x{src_h}",
        "crop": f"{crop_w}x{crop_h}",
        "dst": f"{req_w}x{req_h}",
        "ms": dt_ms,
    }


def post_json(url: str, payload: dict, timeout: float = 180.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class TEMicroBatcher:
    """Collects concurrent prompt encoding requests and sends 1 batched Dual-HTP0 pass."""
    def __init__(self):
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._queue = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def encode_and_inject(self, prompt: str, width: int, height: int) -> dict:
        ev = threading.Event()
        slot = {"prompt": prompt, "width": width, "height": height, "ev": ev, "res": None, "err": None}
        with self._cv:
            self._queue.append(slot)
            self._cv.notify_all()
        ev.wait()
        if slot["err"] is not None:
            raise slot["err"]
        return slot["res"]

    def _run(self):
        while True:
            with self._cv:
                while not self._queue:
                    self._cv.wait()
                # Brief micro-batch coalesce window if queue < BATCH_MAX
                deadline = time.time() + BATCH_WINDOW_S
                while len(self._queue) < BATCH_MAX:
                    rem = deadline - time.time()
                    if rem <= 0:
                        break
                    self._cv.wait(timeout=rem)
                # Group by (width, height) matching first item
                w0, h0 = self._queue[0]["width"], self._queue[0]["height"]
                batch = []
                rest = []
                for item in self._queue:
                    if len(batch) < BATCH_MAX and item["width"] == w0 and item["height"] == h0:
                        batch.append(item)
                    else:
                        rest.append(item)
                self._queue = rest

            try:
                prompts = [b["prompt"] for b in batch]
                t0 = time.time()
                enc = post_json(f"{TE_URL}/v1/encode_batch", {
                    "prompts": prompts, "width": w0, "height": h0, "return_data": True
                }, timeout=120.0)
                items = enc["items"]
                ok_fin, fin_msg = check_te_items_finite(items)
                if not ok_fin:
                    print(f"[qwen-proxy] TE CORRUPTED ({fin_msg}), healing & retrying once...", flush=True)
                    heal_te_services(f"qwen_proxy: {fin_msg}", TE_URL)
                    enc = post_json(f"{TE_URL}/v1/encode_batch", {
                        "prompts": prompts, "width": w0, "height": h0, "return_data": True
                    }, timeout=120.0)
                    items = enc["items"]
                    ok_fin2, fin_msg2 = check_te_items_finite(items)
                    if not ok_fin2:
                        raise RuntimeError(f"TE still corrupted after heal: {fin_msg2}")
                te_ms = int(enc.get("ms", (time.time() - t0) * 1000))
                orig_lens = [
                    (it.get("shape")[1] if isinstance(it.get("shape"), list) and len(it.get("shape")) == 2 else 0)
                    for it in items
                ]
                items, clamped_info = clamp_te_items_tokens(items, DIT_MAX_COND_TOKENS)
                if clamped_info:
                    print(
                        f"[qwen-proxy] clamped TE cond tokens {clamped_info} to protect .17 workspace (PAD={DIT_MAX_COND_TOKENS})",
                        flush=True,
                    )
                # Inject entire batch into .17 DiT in 1 HTTP call!
                post_json(f"{DIT_URL}/v1/inject_cond", {"items": items}, timeout=30.0)
                with stats_lock:
                    stats["te_batches"] += 1
                    stats["te_prompts"] += len(batch)
                    stats["cond_tokens_clamped"] += len(clamped_info)
                    stats["last_te_ms"] = te_ms
                for b, it, orig_tok in zip(batch, items, orig_lens):
                    sh = it.get("shape")
                    final_tok = sh[1] if isinstance(sh, list) and len(sh) == 2 else orig_tok
                    b["res"] = {
                        "te_ms": te_ms,
                        "batch_size": len(batch),
                        "shape": sh,
                        "orig_tokens": orig_tok,
                        "cond_tokens": final_tok,
                    }
                    b["ev"].set()
            except Exception as e:
                with stats_lock:
                    stats["last_error"] = f"TE/inject error: {e}"
                for b in batch:
                    b["err"] = e
                    b["ev"].set()


batcher = TEMicroBatcher()


def resolve_preset(model_name: str | None) -> tuple[str, dict]:
    with active_model_lock:
        cur = active_model_id
    m = (model_name or "").strip()
    if m in MODEL_ALIASES:
        m = MODEL_ALIASES[m]
    if m in PRESETS:
        return m, PRESETS[m]
    return cur, PRESETS[cur]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code: int, obj: dict):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            if os.path.isfile(CONSOLE_HTML_PATH):
                with open(CONSOLE_HTML_PATH, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_json(404, {"error": "console.html not found"})
            return
        elif path == "/api/backends":
            self._send_json(200, get_backends_status())
            return
        elif path in ("/health", "/api/health", "/api/status"):
            with active_model_lock:
                am = active_model_id
            native_w, native_h = get_native_render_size()
            with stats_lock:
                st = dict(stats)
            self._send_json(200, {
                "ok": True, "engine": "qwen-image-2.1-turbo-dualbox",
                "active_model": am, "native_render_size": f"{native_w}x{native_h}",
                "max_cond_tokens": DIT_MAX_COND_TOKENS,
                "te_url": TE_URL, "dit_url": DIT_URL, "stats": st,
            })
        elif path in ("/api/models", "/v1/models"):
            with active_model_lock:
                am = active_model_id
            self._send_json(200, {
                "active_model": am,
                "models": [{"id": k, **v} for k, v in PRESETS.items()],
                "data": [{"id": k, "object": "model", "owned_by": "qwen-image-2.1"} for k in PRESETS],
            })
        else:
            self._send_json(404, {"error": f"not found: {self.path}"})

    def do_POST(self):
        if self.path == "/api/models/switch":
            try:
                body = self._read_json()
                req_m = str(body.get("model", "")).strip()
                mapped = MODEL_ALIASES.get(req_m, req_m)
                if mapped not in PRESETS:
                    mapped = "qwen_image_2_1_turbo_5step_512x896"
                with active_model_lock:
                    global active_model_id
                    active_model_id = mapped
                self._send_json(200, {"ok": True, "active_model": mapped})
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return

        if self.path in ("/v1/images/generations", "/api/generate"):
            try:
                body = self._read_json()
                prompt = clamp_prompt_for_te(str(body.get("prompt", "")).strip())
                if not prompt:
                    self._send_json(400, {"error": "prompt required"})
                    return
                model_id, preset = resolve_preset(body.get("model"))
                req_w = int(body.get("width") or preset["width"])
                req_h = int(body.get("height") or preset["height"])
                if "size" in body and "x" in str(body["size"]):
                    parts = str(body["size"]).lower().split("x")
                    req_w, req_h = int(parts[0]), int(parts[1])
                if not (64 <= req_w <= 2048 and 64 <= req_h <= 2048):
                    self._send_json(400, {"error": f"invalid size {req_w}x{req_h} (must be 64..2048)"})
                    return

                # Always render on .17 at the locked native preset resolution so
                # SD_KEEP_COMPUTE_WORKSPACE=1 HTP0 graph shape never reallocates/corrupts.
                render_w, render_h = get_native_render_size()
                need_adapt = (req_w != render_w or req_h != render_h)

                steps = int(preset["steps"])
                sigmas = list(preset["sigmas"])
                seed = body.get("seed")
                if seed is None or int(seed) < 0:
                    seed = random.randint(1, 2**31 - 1)
                else:
                    seed = int(seed)

                # Step 1: Micro-batched Qwen3-VL-8B Dual-HTP0 encoding on .16 + FP16 injection to .17
                te_info = batcher.encode_and_inject(prompt, render_w, render_h)

                # Step 2: Serialized Triple-HTP0 DiT + TAEQI2.1 render on .17 (0.1ms TE hit!)
                extra = json.dumps({
                    "seed": seed,
                    "sample_params": {
                        "sample_steps": steps,
                        "custom_sigmas": sigmas,
                        "guidance": {"txt_cfg": 1.0},
                    },
                })
                dit_payload = {
                    "prompt": f"{prompt}<sd_cpp_extra_args>{extra}</sd_cpp_extra_args>",
                    "size": f"{render_w}x{render_h}",
                    "response_format": "b64_json",
                }
                t_dit = time.time()
                with dit_lock:
                    dit_resp = post_json(f"{DIT_URL}/v1/images/generations", dit_payload, timeout=240.0)
                dit_s = time.time() - t_dit

                # Step 3: If caller asked for a non-native resolution, center-crop + Lanczos resize
                postproc_info = None
                if need_adapt and isinstance(dit_resp.get("data"), list):
                    for item in dit_resp["data"]:
                        b64_in = item.get("b64_json")
                        if not b64_in:
                            continue
                        png_out, postproc_info = crop_and_resize_png_bytes(
                            base64.b64decode(b64_in), req_w, req_h
                        )
                        item["b64_json"] = base64.b64encode(png_out).decode("ascii")

                with stats_lock:
                    stats["generated"] += 1
                    if need_adapt:
                        stats["non_native_adapted"] += 1
                    stats["last_dit_s"] = round(dit_s, 2)
                    stats["last_error"] = None

                client_ip = self.client_address[0] if self.client_address else "?"
                orig_tok = te_info.get("orig_tokens", 0)
                cond_tok = te_info.get("cond_tokens", orig_tok)
                tok_str = f"{orig_tok}->{cond_tok}" if orig_tok != cond_tok else f"{cond_tok}"
                if need_adapt:
                    p_ms = postproc_info["ms"] if postproc_info else 0
                    crop_s = postproc_info["crop"] if postproc_info else "?"
                    print(
                        f"[qwen-proxy] {client_ip} req={req_w}x{req_h} -> native={render_w}x{render_h} "
                        f"crop={crop_s} resize={p_ms}ms tok={tok_str} te={te_info['te_ms']}ms(B={te_info['batch_size']}) "
                        f"dit={dit_s:.2f}s",
                        flush=True,
                    )
                else:
                    print(
                        f"[qwen-proxy] {client_ip} req={req_w}x{req_h} (native) "
                        f"tok={tok_str} te={te_info['te_ms']}ms(B={te_info['batch_size']}) dit={dit_s:.2f}s",
                        flush=True,
                    )

                dit_resp["width"] = req_w
                dit_resp["height"] = req_h
                dit_resp["render_width"] = render_w
                dit_resp["render_height"] = render_h
                dit_resp["adapted"] = need_adapt
                dit_resp["seed"] = seed
                dit_resp["model"] = model_id
                dit_resp["timings"] = {
                    "te_ms": te_info["te_ms"],
                    "te_batch_size": te_info["batch_size"],
                    "dit_s": round(dit_s, 2),
                    "postproc_ms": postproc_info["ms"] if postproc_info else 0,
                }
                self._send_json(200, dit_resp)
            except Exception as e:
                with stats_lock:
                    stats["last_error"] = str(e)
                print(f"[qwen-proxy] ERROR: {e}", flush=True)
                self._send_json(500, {"error": str(e)})
            return

        self._send_json(404, {"error": f"not found: {self.path}"})


if __name__ == "__main__":
    print(f"[qwen-proxy] listening on {LISTEN_HOST}:{LISTEN_PORT} (TE={TE_URL} B={BATCH_MAX}, DiT={DIT_URL})", flush=True)
    srv = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), Handler)
    srv.serve_forever()
