"""Asynchronous 2x Super-Resolution post-processing worker (Box #5 .18 :18085).

Every newly generated image from .16/.17 NPU workers or .22 GPU collector is submitted to
``enqueue_or_random_drop()``. When Box #5 .18 has capacity (queue < ``max_queue``), the
frame enters the 2x SR queue. When the queue is full, an unbiased 50/50 reservoir choice
picks which frame stays for factory 2x SR and IMMEDIATELY publishes the overflow frame
directly as raw (un-SR'd) to the feed & HF staging — ZERO generated images are dropped,
feed throughput stays at full 100%, and users can still 2x-SR any raw frame on demand when
marking in Animit Remote v1.6.0+.
"""
from collections import deque
import os
import random
import threading
import time
import urllib.request
import uuid

from . import state

_sr_lock = threading.Lock()
_sr_cond = threading.Condition(_sr_lock)
_sr_priority_queue: deque[dict] = deque()
_sr_queue: deque[dict] = deque()


def enqueue_priority_sr(payload: dict) -> int:
    """VIP priority lane for Story Theater panels: ALWAYS runs ahead of feed queue, never dropped."""
    with _sr_cond:
        _sr_priority_queue.append(payload)
        plen = len(_sr_priority_queue)
        state.sr_state["priority_queue_len"] = plen
        state.sr_state["enqueued"] += 1
        _sr_cond.notify()
        return plen


def publish_item(
    payload: dict,
    img_bytes: bytes,
    out_w: int,
    out_h: int,
    model_used: str,
    cfg: dict | None = None,
) -> tuple[int, str, int]:
    """Encode WebP, stage PNG for HF archive, insert into DB, and record gen_times."""
    if cfg is None:
        cfg = state.load_config()
    item_id = uuid.uuid4().hex[:12]
    tmp_png = os.path.join(state.PNG_DIR, f".tmp_{item_id}.png")
    tmp_webp = os.path.join(state.PRODUCT_DIR, f".tmp_{item_id}.webp")
    with open(tmp_png, "wb") as f:
        f.write(img_bytes)
    webp_sz = state.encode_webp(tmp_png, tmp_webp, quality=int(cfg["product"].get("webp_quality", 82)))

    now = time.time()
    with state.store_lock:
        seq = state.alloc_seq_unlocked()
        fname_base = f"{seq:08d}_{item_id}"
        png_rel = os.path.join("png_staging", f"{fname_base}.png")
        webp_rel = os.path.join("product", f"{fname_base}.webp")
        os.replace(tmp_png, os.path.join(state.BASE_DIR, png_rel))
        os.replace(tmp_webp, os.path.join(state.BASE_DIR, webp_rel))
        rec = {
            "id": item_id,
            "seq": seq,
            "task_id": payload["task_id"],
            "created_at": now,
            "prompt": payload["prompt"],
            "attrs": payload["attrs"],
            "aspect_ratio": payload.get("aspect_ratio", state.FIXED_ASPECT_RATIO),
            "width": out_w,
            "height": out_h,
            "seed": int(payload.get("seed", 0)),
            "model": model_used,
            "webp_relpath": webp_rel,
            "webp_bytes": webp_sz,
            "png_relpath": png_rel,
            "png_bytes": len(img_bytes),
            "archive_state": "pending",
            "critic_status": "pending" if cfg.get("critic", {}).get("enabled") else "unscored",
            "critic_rejected": False,
            "critic": None,
            "hf_repo": "",
            "hf_shard": "",
            "hf_member": "",
            "marked": False,
            "marked_at": None,
        }
        state.items_db.insert_item(rec)

    state.enforce_product_ring_buffer(int(cfg["product"].get("max_bytes", 16 * 1024 * 1024 * 1024)))
    state.prune_png_staging_if_needed(float(cfg["hf"].get("local_png_max_gb", 10.0)))
    state.critic_event.set()
    state.archive_event.set()

    with state.runtime_lock:
        state.runtime_state["last_error"] = None
        state.runtime_state["last_gen_ts"] = now
        state.runtime_state["last_prompt"] = payload["prompt"]
        state.runtime_state["last_item_id"] = item_id
        state.runtime_state["gen_times"].append(now)
        state.runtime_state["session_generated"] += 1

    return seq, item_id, webp_sz


def enqueue_or_random_drop(payload: dict) -> str:
    """Enqueue a raw generated image for 2x SR, or passthrough raw when queue is full.

    Nothing is discarded: when the SR queue is full, an unbiased 50/50 reservoir choice
    keeps the SR queue fresh and immediately publishes the non-selected frame as raw.
    Returns one of: ``"enqueued"``, ``"replaced"``, ``"passthrough"``.
    """
    cfg = state.load_config()
    scfg = cfg.get("sr") or {}
    max_q = max(1, int(scfg.get("max_queue", 8)))

    bypass_payload = None
    with _sr_cond:
        if len(_sr_queue) < max_q:
            _sr_queue.append(payload)
            state.sr_state["enqueued"] += 1
            state.sr_state["queue_len"] = len(_sr_queue)
            state.sr_state["max_queue"] = max_q
            _sr_cond.notify()
            return "enqueued"

        # Queue is full -> unbiased 50/50 reservoir choice; overflow is published raw (never dropped!)
        state.sr_state["bypassed_raw"] = state.sr_state.get("bypassed_raw", 0) + 1
        state.sr_state["max_queue"] = max_q
        if random.random() < 0.5:
            state.sr_state["queue_len"] = len(_sr_queue)
            bypass_payload = payload
            action = "passthrough"
        else:
            evict_idx = random.randrange(len(_sr_queue))
            bypass_payload = _sr_queue[evict_idx]
            del _sr_queue[evict_idx]
            _sr_queue.append(payload)
            state.sr_state["enqueued"] += 1
            state.sr_state["queue_len"] = len(_sr_queue)
            _sr_cond.notify()
            action = "replaced"

    if bypass_payload is not None:
        raw_w = int(bypass_payload.get("width", 544))
        raw_h = int(bypass_payload.get("height", 960))
        raw_model = str(bypass_payload.get("model", ""))
        src_tag = str(bypass_payload.get("source", "gen"))
        seq, _, webp_sz = publish_item(
            bypass_payload, bypass_payload["png_raw"], raw_w, raw_h, raw_model, cfg=cfg
        )
        print(
            f"[sdxl-feed] raw-passthrough({src_tag}) #{seq} {raw_w}x{raw_h} "
            f"webp={webp_sz/1024:.1f}KB png={len(bypass_payload['png_raw'])/1048576:.2f}MB "
            f"sr_q={state.sr_state['queue_len']}/{max_q} raw={state.sr_state['bypassed_raw']}",
            flush=True,
        )
    return action


def _call_sr_service(endpoint: str, png_raw: bytes, timeout_s: float) -> tuple[bytes, dict]:
    req = urllib.request.Request(
        endpoint,
        data=png_raw,
        headers={"Content-Type": "application/octet-stream"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        out_png = resp.read()
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
    if len(out_png) < 10_000 or out_png[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"invalid SR PNG response ({len(out_png)} bytes)")
    return out_png, hdrs


def _parse_out_size(hdrs: dict, fallback_w: int, fallback_h: int) -> tuple[int, int]:
    s = str(hdrs.get("x-out-size", "")).lower()
    if "x" in s:
        try:
            a, b = s.split("x", 1)
            return int(a), int(b)
        except Exception:
            pass
    return fallback_w * 2, fallback_h * 2


def sr_worker_loop():
    print("[sdxl-feed] sr_worker loop started (VIP priority + passthrough-on-full mode)", flush=True)
    while True:
        is_priority = False
        with _sr_cond:
            while not _sr_priority_queue and not _sr_queue:
                state.sr_state["queue_len"] = 0
                state.sr_state["priority_queue_len"] = 0
                _sr_cond.wait(timeout=2.0)
            if _sr_priority_queue:
                payload = _sr_priority_queue.popleft()
                is_priority = True
            else:
                payload = _sr_queue.popleft()
            q_rem = len(_sr_queue)
            p_rem = len(_sr_priority_queue)
            state.sr_state["queue_len"] = q_rem
            state.sr_state["priority_queue_len"] = p_rem

        cfg = state.load_config()
        scfg = cfg.get("sr") or {}
        in_w = int(payload.get("width", 544))
        in_h = int(payload.get("height", 960))
        src_tag = str(payload.get("source", "gen"))
        on_done = payload.get("on_done")

        if not is_priority and not scfg.get("enabled", True):
            publish_item(payload, payload["png_raw"], in_w, in_h, str(payload.get("model", "")), cfg=cfg)
            continue

        endpoint = str(scfg.get("endpoint") or "http://192.168.124.18:18085/upscale?format=png").strip()
        timeout_s = float(scfg.get("timeout_s", 60.0))
        state.sr_state["enabled"] = bool(scfg.get("enabled", True))

        try:
            t0 = time.time()
            try:
                sr_png, hdrs = _call_sr_service(endpoint, payload["png_raw"], timeout_s=timeout_s)
            except Exception:
                if is_priority:
                    time.sleep(2.0)
                    sr_png, hdrs = _call_sr_service(endpoint, payload["png_raw"], timeout_s=timeout_s)
                else:
                    raise
            wall_ms = round((time.time() - t0) * 1000.0, 1)
            out_w, out_h = _parse_out_size(hdrs, in_w, in_h)
            npu_ms = hdrs.get("x-npu-ms", "?")
            temp_c = hdrs.get("x-max-temp-c", "?")
            cool_ms = hdrs.get("x-cool-ms", "0")

            now = time.time()
            with state.runtime_lock:
                state.sr_state["completed"] += 1
                if is_priority:
                    state.sr_state["priority_completed"] = state.sr_state.get("priority_completed", 0) + 1
                state.sr_state["last_sr_ms"] = wall_ms
                state.sr_state["last_npu_ms"] = npu_ms
                state.sr_state["last_out_size"] = f"{out_w}x{out_h}"
                state.sr_state["last_temp_c"] = temp_c
                state.sr_state["last_ok_ts"] = now
                state.sr_state["last_error"] = None
                state.sr_times.append(now)

            if callable(on_done):
                on_done(sr_png, out_w, out_h, {
                    "sr_applied": True,
                    "wall_ms": wall_ms,
                    "npu_ms": npu_ms,
                    "temp_c": temp_c,
                    "cool_ms": cool_ms,
                })
                print(
                    f"[sdxl-feed] sr-VIP({src_tag}) {in_w}x{in_h}->{out_w}x{out_h} "
                    f"npu={npu_ms}ms cool={cool_ms}ms wall={wall_ms:.0f}ms temp={temp_c}C vip_q={p_rem} feed_q={q_rem}",
                    flush=True,
                )
            else:
                model_used = str(payload.get("model", ""))
                if not model_used.endswith("+kf_sr2x"):
                    model_used = f"{model_used}+kf_sr2x"

                seq, _, webp_sz = publish_item(payload, sr_png, out_w, out_h, model_used, cfg=cfg)
                print(
                    f"[sdxl-feed] sr({src_tag}) #{seq} {in_w}x{in_h}->{out_w}x{out_h} "
                    f"npu={npu_ms}ms cool={cool_ms}ms wall={wall_ms:.0f}ms temp={temp_c}C "
                    f"q={q_rem} raw={state.sr_state.get('bypassed_raw', 0)} "
                    f"webp={webp_sz/1024:.1f}KB png={len(sr_png)/1048576:.2f}MB",
                    flush=True,
                )
        except Exception as e:
            with state.runtime_lock:
                state.sr_state["errors"] += 1
                state.sr_state["last_error"] = str(e)
                if not is_priority:
                    state.sr_state["bypassed_raw"] = state.sr_state.get("bypassed_raw", 0) + 1
            print(f"[sdxl-feed] sr({'VIP:' if is_priority else ''}{src_tag}) err: {e} -> fallback raw", flush=True)
            try:
                if callable(on_done):
                    on_done(payload["png_raw"], in_w, in_h, {
                        "sr_applied": False,
                        "error": str(e),
                    })
                else:
                    publish_item(payload, payload["png_raw"], in_w, in_h, str(payload.get("model", "")), cfg=cfg)
            except Exception as e2:
                print(f"[sdxl-feed] sr({src_tag}) fallback err: {e2}", flush=True)
            time.sleep(2.0)
