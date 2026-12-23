#!/usr/bin/env python3
"""
24h Continuous SDXL Feed Generation Studio (sdxl-feed.service on :18090).
- Pure Python 3.10 stdlib (NO sqlite3 needed for Yocto Python!) + standalone NEON img2webp binary.
- Persists state via atomic JSON + append-only JSONL under /data/sdxl_feed/data/.
- Calls local Box .16 SDXL Dual-Box Proxy (http://127.0.0.1:18080) with 2 concurrent
  worker threads so .15 CLIP and .16 NPU stay 100% tik-tok overlapped (~4.3s/img).
- Saves full lossless PNGs to png_staging/ and compressed WebP (~65-120 KB) to product/ (8 GiB ring buffer).
- Optional external OpenAI-compatible API expands a short theme into hundreds of attribute combinations.
- Optional HuggingFace public dataset archiver packs PNG shards + metadata.jsonl into .tar and uploads via LFS,
  then releases local PNG storage.
"""
import base64
import io
import json
import os
import random
import re
import shutil
import subprocess
import tarfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import hf_uploader

LISTEN_HOST = os.environ.get("FEED_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("FEED_PORT", "18090"))
SDXL_API = os.environ.get("SDXL_API", "http://127.0.0.1:18080")

BASE_DIR = "/data/sdxl_feed"
DATA_DIR = os.path.join(BASE_DIR, "data")
PRODUCT_DIR = os.path.join(BASE_DIR, "product")
PNG_DIR = os.path.join(BASE_DIR, "png_staging")
SHARDS_TMP_DIR = os.path.join(BASE_DIR, "shards_tmp")
IMG2WEBP_BIN = os.path.join(BASE_DIR, "bin", "img2webp")
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
CONSOLE_HTML_PATH = os.path.join(BASE_DIR, "feed_console.html")
APK_PATH = os.path.join(BASE_DIR, "animit-remote.apk")

TASKS_PATH = os.path.join(DATA_DIR, "tasks.json")
ITEMS_PATH = os.path.join(DATA_DIR, "items.json")
SHARDS_PATH = os.path.join(DATA_DIR, "shards.json")

FEED_MODELS = ("dmd2_sdxl_4step_768x1344", "intorealismUltra_v10_768x1344")
FIXED_ASPECT_RATIO = "9:16"


def normalize_feed_model(m: str) -> str:
    ms = str(m or "").strip().lower()
    if ms.startswith("intorealism"):
        return "intorealismUltra_v10_768x1344"
    return "dmd2_sdxl_4step_768x1344"

for d in (DATA_DIR, PRODUCT_DIR, PNG_DIR, SHARDS_TMP_DIR):
    os.makedirs(d, exist_ok=True)

DEFAULT_CONFIG = {
    "openai": {"base_url": "", "api_key": "", "model": "gpt-4o-mini"},
    "hf": {
        "token": "",
        "repo_id": "",
        "endpoint": "https://huggingface.co",
        "shard_min_images": 500,
        "shard_max_mb": 250,
        "local_png_max_gb": 10.0,
        "enabled": True,
        "remote_archiver_url": "",
    },
    "product": {"max_bytes": 8 * 1024 * 1024 * 1024, "webp_quality": 82},
    "worker": {"running": False, "concurrency": 2, "cooldown_s": 0.1},
}

DEMO_TASK = {
    "name": "Fashion Legwear Demo",
    "seed_theme": "editorial street fashion legs & footwear",
    "prompt_prefix": "photorealistic editorial street fashion photograph, natural daylight, sharp focus, 50mm lens",
    "prompt_suffix": "high detail fabric texture, natural skin tone, realistic shadows, film color grading",
    "negative_prompt": "",
    "aspect_ratios": [FIXED_ASPECT_RATIO],
    "model": "dmd2_sdxl_4step_768x1344",
    "steps": 4,
    "cfg": 1.0,
    "scheduler": "lcm",
    "dimensions": [
        {
            "key": "pose", "label": "Pose",
            "values": [
                "walking mid-stride along a crosswalk",
                "sitting casually on stone cafe steps with legs crossed",
                "standing leaning lightly against a brick wall",
                "stepping up concrete outdoor stairs",
                "seated on a minimalist wooden bench, side angle",
                "standing relaxed with one foot slightly forward",
                "walking through a sunlit colonnade, three-quarter view",
                "perched on a metal bicycle pedal waiting at a curb",
            ],
        },
        {
            "key": "legwear", "label": "Legwear",
            "values": [
                "bare legs, no socks",
                "white crew socks slightly scrunched",
                "sheer black knee-high socks",
                "opaque matte black thigh-high stockings",
                "sheer skin-tone pantyhose",
                "ribbed charcoal calf socks",
                "sheer black polka-dot tights",
                "cream lace-trimmed ankle socks",
            ],
        },
        {
            "key": "material", "label": "Sock/Tights Material",
            "values": [
                "matte combed cotton",
                "sheer 15-denier nylon",
                "fine ribbed knit wool blend",
                "silky semi-sheer microfiber",
                "textured cable-knit cotton",
                "subtle satin-sheen stretch nylon",
                "breathable athletic mesh knit",
            ],
        },
        {
            "key": "footwear", "label": "Footwear",
            "values": [
                "polished black leather penny loafers",
                "clean white canvas low-top sneakers",
                "brown suede ankle boots with low heel",
                "glossy burgundy Mary Jane flats",
                "matte black leather Chelsea boots",
                "minimalist beige leather slingback heels",
                "retro suede running sneakers",
                "chunky black derby shoes",
            ],
        },
        {
            "key": "outfit", "label": "Skirt / Shorts",
            "values": [
                "navy pleated tennis mini skirt",
                "tailored charcoal wool shorts",
                "high-waisted light wash denim shorts",
                "cream linen A-line mini skirt",
                "black faux-leather wrap skirt",
                "olive khaki utility shorts",
                "plaid tweed mini skirt",
            ],
        },
        {
            "key": "background", "label": "Background",
            "values": [
                "sunlit Tokyo side street with concrete tiles",
                "European cobblestone alley outside a bakery",
                "quiet modern museum courtyard",
                "autumn park footpath with fallen gingko leaves",
                "bright subway entrance stairs",
                "coastal boardwalk with wooden planks",
            ],
        },
        {
            "key": "framing", "label": "Camera Framing",
            "values": [
                "low-angle waist-down fashion shot",
                "full-body candid street photograph",
                "knees-down close-up editorial shot",
                "three-quarter length street style framing",
                "diagonal side-profile lower body shot",
            ],
        },
    ],
}

config_lock = threading.Lock()
store_lock = threading.Lock()
runtime_lock = threading.Lock()
archive_event = threading.Event()
worker_stop_event = threading.Event()

tasks_mem: list[dict] = []
items_mem: list[dict] = []
items_by_id: dict[str, dict] = {}
shards_mem: list[dict] = []
next_task_id = 1
next_item_seq = 1
next_shard_id = 1

worker_threads: list[threading.Thread] = []
runtime_state = {
    "running": False,
    "last_error": None,
    "last_archive_error": None,
    "last_archive_fail_ts": 0.0,
    "last_gen_ts": None,
    "last_prompt": None,
    "last_item_id": None,
    "gen_times": deque(maxlen=120),
    "session_generated": 0,
    "archiving": False,
}


def atomic_write_json(path: str, data, mode=None):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, path)


def deep_merge(base: dict, patch: dict) -> dict:
    out = json.loads(json.dumps(base))
    for k, v in (patch or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config() -> dict:
    with config_lock:
        if not os.path.isfile(CONFIG_PATH):
            cfg = json.loads(json.dumps(DEFAULT_CONFIG))
            atomic_write_json(CONFIG_PATH, cfg, mode=0o600)
            return cfg
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return deep_merge(DEFAULT_CONFIG, data)
        except Exception:
            return json.loads(json.dumps(DEFAULT_CONFIG))


def save_config(cfg: dict):
    with config_lock:
        atomic_write_json(CONFIG_PATH, cfg, mode=0o600)


def mask_secret(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return ""
    return "***" if len(s) <= 8 else (s[:4] + "***" + s[-4:])


def is_masked(s: str) -> bool:
    return "***" in (s or "")


def get_public_config() -> dict:
    cfg = load_config()
    pub = json.loads(json.dumps(cfg))
    pub["openai"]["has_api_key"] = bool(cfg["openai"].get("api_key"))
    pub["openai"]["api_key"] = mask_secret(cfg["openai"].get("api_key", ""))
    pub["hf"]["has_token"] = bool(cfg["hf"].get("token"))
    pub["hf"]["token"] = mask_secret(cfg["hf"].get("token", ""))
    return pub


def _calc_combos(dims: list) -> int:
    if not dims:
        return 0
    c = 1
    for d in dims:
        vals = d.get("values") or []
        if vals:
            c *= len(vals)
    return c


def task_public(t: dict) -> dict:
    out = dict(t)
    dims = t.get("dimensions") or []
    out["model"] = normalize_feed_model(t.get("model"))
    out["aspect_ratios"] = [FIXED_ASPECT_RATIO]
    out["total_combinations"] = _calc_combos(dims)
    out["dimensions_text"] = format_dimensions_plaintext(dims)
    out["active"] = bool(t.get("active", False))
    return out


def item_public(it: dict) -> dict:
    wp = it.get("webp_relpath") or ""
    pp = it.get("png_relpath") or ""
    return {
        "id": it["id"],
        "seq": it["seq"],
        "task_id": it["task_id"],
        "created_at": it["created_at"],
        "prompt": it["prompt"],
        "attrs": it.get("attrs") or {},
        "aspect_ratio": it["aspect_ratio"],
        "width": it["width"],
        "height": it["height"],
        "seed": it["seed"],
        "model": it["model"],
        "webp_name": os.path.basename(wp) if wp else "",
        "webp_url": f"/media/webp/{os.path.basename(wp)}" if wp else "",
        "webp_bytes": int(it.get("webp_bytes") or 0),
        "png_available": bool(pp),
        "png_url": f"/media/png/{os.path.basename(pp)}" if pp else "",
        "archive_state": it.get("archive_state", "pending"),
        "hf_repo": it.get("hf_repo") or "",
        "hf_shard": it.get("hf_shard") or "",
        "hf_member": it.get("hf_member") or "",
        "marked": bool(it.get("marked", False)),
        "marked_at": it.get("marked_at"),
    }


def _save_tasks_unlocked():
    atomic_write_json(TASKS_PATH, tasks_mem)


def _save_items_unlocked():
    atomic_write_json(ITEMS_PATH, items_mem)


def _save_shards_unlocked():
    atomic_write_json(SHARDS_PATH, shards_mem)


def init_store():
    global tasks_mem, items_mem, items_by_id, shards_mem, next_task_id, next_item_seq, next_shard_id
    with store_lock:
        if os.path.isfile(TASKS_PATH):
            try:
                with open(TASKS_PATH, "r", encoding="utf-8") as f:
                    tasks_mem = json.load(f)
            except Exception:
                tasks_mem = []
        if not tasks_mem:
            t = dict(DEMO_TASK)
            t["id"] = 1
            t["active"] = True
            t["created_at"] = time.time()
            tasks_mem = [t]
            _save_tasks_unlocked()
        next_task_id = max((int(t.get("id", 0)) for t in tasks_mem), default=0) + 1

        if os.path.isfile(ITEMS_PATH):
            try:
                with open(ITEMS_PATH, "r", encoding="utf-8") as f:
                    items_mem = json.load(f)
            except Exception:
                items_mem = []
        items_by_id = {it["id"]: it for it in items_mem}
        next_item_seq = max((int(it.get("seq", 0)) for it in items_mem), default=0) + 1

        if os.path.isfile(SHARDS_PATH):
            try:
                with open(SHARDS_PATH, "r", encoding="utf-8") as f:
                    shards_mem = json.load(f)
            except Exception:
                shards_mem = []
        next_shard_id = max((int(s.get("id", 0)) for s in shards_mem), default=0) + 1


def get_active_task() -> dict | None:
    with store_lock:
        for t in reversed(tasks_mem):
            if t.get("active"):
                return json.loads(json.dumps(t))
        return json.loads(json.dumps(tasks_mem[0])) if tasks_mem else None


def sample_prompt(task: dict) -> tuple[str, dict, str]:
    dims = task.get("dimensions") or []
    attrs = {}
    parts = []
    if task.get("prompt_prefix"):
        parts.append(task["prompt_prefix"].strip())
    for dim in dims:
        vals = [str(v).strip() for v in (dim.get("values") or []) if str(v).strip()]
        if not vals:
            continue
        choice = random.choice(vals)
        key = str(dim.get("key") or dim.get("label") or "attr")
        attrs[key] = choice
        parts.append(choice)
    if task.get("prompt_suffix"):
        parts.append(task["prompt_suffix"].strip())
    prompt = ", ".join(parts) if parts else (task.get("seed_theme") or "editorial photography")
    return prompt, attrs, FIXED_ASPECT_RATIO


def http_json(url: str, method="GET", body=None, headers=None, timeout=60):
    hdrs = {"User-Agent": "sdxl-feed/1.0"}
    if headers:
        hdrs.update(headers)
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def ensure_sdxl_model(target_model: str):
    if not target_model:
        return
    _, info = http_json(f"{SDXL_API}/api/models", timeout=5)
    if info.get("active_model") == target_model:
        return
    print(f"[sdxl-feed] switching .16 model {info.get('active_model')} -> {target_model}", flush=True)
    http_json(f"{SDXL_API}/api/models/switch", method="POST", body={"model": target_model}, timeout=90)


def encode_webp(png_path: str, webp_path: str, quality: int = 82) -> int:
    r = subprocess.run([IMG2WEBP_BIN, png_path, webp_path, str(int(quality))], capture_output=True, text=True, timeout=30)
    if r.returncode != 0 or not os.path.isfile(webp_path):
        raise RuntimeError(f"img2webp failed rc={r.returncode}: {r.stderr.strip()}")
    return os.path.getsize(webp_path)


def enforce_product_ring_buffer(max_bytes: int):
    with store_lock:
        total = sum(int(it.get("webp_bytes") or 0) for it in items_mem if it.get("webp_relpath"))
        if total <= max_bytes:
            return
        pruned = 0
        for it in items_mem:
            if total <= max_bytes:
                break
            wp = it.get("webp_relpath") or ""
            if not wp:
                continue
            p = os.path.join(BASE_DIR, wp)
            try:
                if os.path.isfile(p):
                    os.remove(p)
            except Exception:
                pass
            total -= int(it.get("webp_bytes") or 0)
            it["webp_relpath"] = ""
            it["webp_bytes"] = 0
            pruned += 1
        if pruned:
            _save_items_unlocked()
            print(f"[sdxl-feed] ring buffer pruned {pruned} old WebPs (now {total/1048576:.1f} MiB)", flush=True)


def _model_switch_guard(task_model: str, lock: threading.Lock, last_checked: list):
    if time.time() - last_checked[0] < 15.0:
        return
    with lock:
        if time.time() - last_checked[0] < 15.0:
            return
        ensure_sdxl_model(task_model)
        last_checked[0] = time.time()


def worker_loop(worker_idx: int, switch_lock: threading.Lock, last_checked: list):
    global next_item_seq
    print(f"[sdxl-feed] worker-{worker_idx} started", flush=True)
    while not worker_stop_event.is_set():
        cfg = load_config()
        task = get_active_task()
        if not task:
            with runtime_lock:
                runtime_state["last_error"] = "No active task"
            time.sleep(2.0)
            continue
        try:
            task_model = normalize_feed_model(task.get("model"))
            _model_switch_guard(task_model, switch_lock, last_checked)
            prompt, attrs, _ = sample_prompt(task)
            ar = FIXED_ASPECT_RATIO
            gen_body = {
                "prompt": prompt,
                "negative_prompt": task.get("negative_prompt", ""),
                "output_format": "png",
            }
            if task.get("steps") is not None:
                gen_body["steps"] = int(task["steps"])
            if task.get("cfg") is not None:
                gen_body["cfg"] = float(task["cfg"])
            if task.get("scheduler"):
                gen_body["scheduler"] = str(task["scheduler"])

            _, res = http_json(f"{SDXL_API}/v1/images/generations", method="POST", body=gen_body, timeout=240)
            if worker_stop_event.is_set():
                break

            png_raw = base64.b64decode(res["data"][0]["b64_json"])
            out_w = int(res.get("width", 1024))
            out_h = int(res.get("height", 1024))
            seed = int(res.get("seed", 0))
            model_used = str(res.get("model", task["model"]))
            item_id = uuid.uuid4().hex[:12]

            tmp_png = os.path.join(PNG_DIR, f".tmp_{item_id}.png")
            tmp_webp = os.path.join(PRODUCT_DIR, f".tmp_{item_id}.webp")
            with open(tmp_png, "wb") as f:
                f.write(png_raw)
            webp_sz = encode_webp(tmp_png, tmp_webp, quality=int(cfg["product"].get("webp_quality", 82)))

            with store_lock:
                seq = next_item_seq
                next_item_seq += 1
                fname_base = f"{seq:08d}_{item_id}"
                png_rel = os.path.join("png_staging", f"{fname_base}.png")
                webp_rel = os.path.join("product", f"{fname_base}.webp")
                os.replace(tmp_png, os.path.join(BASE_DIR, png_rel))
                os.replace(tmp_webp, os.path.join(BASE_DIR, webp_rel))
                rec = {
                    "id": item_id, "seq": seq, "task_id": task["id"],
                    "created_at": time.time(), "prompt": prompt, "attrs": attrs,
                    "aspect_ratio": ar, "width": out_w, "height": out_h,
                    "seed": seed, "model": model_used,
                    "webp_relpath": webp_rel, "webp_bytes": webp_sz,
                    "png_relpath": png_rel, "png_bytes": len(png_raw),
                    "archive_state": "pending",
                    "hf_repo": "", "hf_shard": "", "hf_member": "",
                    "marked": False, "marked_at": None,
                }
                items_mem.append(rec)
                items_by_id[item_id] = rec
                _save_items_unlocked()

            enforce_product_ring_buffer(int(cfg["product"].get("max_bytes", 8 * 1024 * 1024 * 1024)))
            archive_event.set()

            with runtime_lock:
                runtime_state["last_error"] = None
                runtime_state["last_gen_ts"] = time.time()
                runtime_state["last_prompt"] = prompt
                runtime_state["last_item_id"] = item_id
                runtime_state["gen_times"].append(time.time())
                runtime_state["session_generated"] += 1
            print(f"[sdxl-feed] w{worker_idx} #{seq} {out_w}x{out_h} webp={webp_sz/1024:.1f}KB png={len(png_raw)/1048576:.2f}MB", flush=True)
        except Exception as e:
            with runtime_lock:
                runtime_state["last_error"] = str(e)
            print(f"[sdxl-feed] w{worker_idx} err: {e}", flush=True)
            time.sleep(3.0)

        cd = float(cfg["worker"].get("cooldown_s", 0.1))
        if cd > 0 and not worker_stop_event.is_set():
            time.sleep(cd)
    print(f"[sdxl-feed] worker-{worker_idx} stopped", flush=True)


def start_workers() -> bool:
    global worker_threads
    with runtime_lock:
        if any(t.is_alive() for t in worker_threads):
            runtime_state["running"] = True
            return False
        worker_stop_event.clear()
        cfg = load_config()
        conc = max(1, min(2, int(cfg["worker"].get("concurrency", 2))))
        switch_lock = threading.Lock()
        last_checked = [0.0]
        worker_threads = []
        for i in range(conc):
            t = threading.Thread(target=worker_loop, args=(i + 1, switch_lock, last_checked), daemon=True)
            t.start()
            worker_threads.append(t)
        runtime_state["running"] = True
        cfg["worker"]["running"] = True
        save_config(cfg)
        return True


def stop_workers():
    with runtime_lock:
        worker_stop_event.set()
        runtime_state["running"] = False
        cfg = load_config()
        cfg["worker"]["running"] = False
        save_config(cfg)


def _prune_png_staging_if_needed(max_gb: float):
    max_bytes = int(max_gb * (1024 ** 3))
    with store_lock:
        total = sum(int(it.get("png_bytes") or 0) for it in items_mem if it.get("archive_state") == "pending" and it.get("png_relpath"))
        if total <= max_bytes:
            return
        purged = 0
        for it in items_mem:
            if total <= max_bytes:
                break
            if it.get("archive_state") != "pending" or not it.get("png_relpath"):
                continue
            p = os.path.join(BASE_DIR, it["png_relpath"])
            try:
                if os.path.isfile(p):
                    os.remove(p)
            except Exception:
                pass
            total -= int(it.get("png_bytes") or 0)
            it["png_relpath"] = ""
            it["png_bytes"] = 0
            it["archive_state"] = "purged"
            purged += 1
        if purged:
            _save_items_unlocked()
            print(f"[sdxl-feed] png_staging cap hit: purged {purged} oldest PNGs", flush=True)


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", (s or "task").lower()).strip("_")[:28] or "task"


def _remote_json(url: str, method: str = "GET", body=None, timeout: float = 3.0):
    data = None
    hdrs = {"User-Agent": "sdxl-feed/1.0"}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def run_archive_cycle(force: bool = False) -> dict:
    global next_shard_id
    cfg = load_config()
    hf = cfg["hf"]
    max_gb = float(hf.get("local_png_max_gb", 10.0))
    remote_url = (hf.get("remote_archiver_url") or "").strip().rstrip("/")

    if remote_url:
        if force:
            try:
                return _remote_json(f"{remote_url}/api/flush", method="POST", body={}, timeout=600.0)
            except Exception as e:
                return {"ok": False, "error": f"Remote archiver flush failed: {e}"}
        _prune_png_staging_if_needed(max_gb)
        return {"ok": True, "skipped": True, "reason": f"Delegated to remote archiver {remote_url}"}

    if not (hf.get("enabled") and hf.get("token") and hf.get("repo_id")):
        _prune_png_staging_if_needed(max_gb)
        return {"ok": False, "skipped": True, "reason": "HF token or repo_id not configured"}

    with runtime_lock:
        if runtime_state["archiving"]:
            return {"ok": False, "skipped": True, "reason": "Archive already running"}
        if not force and (time.time() - float(runtime_state.get("last_archive_fail_ts") or 0.0)) < 120.0:
            return {"ok": False, "skipped": True, "reason": "Archive backoff after recent error"}
        runtime_state["archiving"] = True

    tar_path = None
    try:
        with store_lock:
            all_pending = [
                json.loads(json.dumps(it))
                for it in items_mem
                if it.get("archive_state") == "pending" and it.get("png_relpath")
            ]
            task_names = {t["id"]: t["name"] for t in tasks_mem}

        if not all_pending:
            return {"ok": True, "skipped": True, "reason": "No pending PNGs"}

        all_total_bytes = sum(int(it.get("png_bytes") or 0) for it in all_pending)
        min_imgs = int(hf.get("shard_min_images", 100))
        max_mb_bytes = int(float(hf.get("shard_max_mb", 300)) * 1024 * 1024)
        if not force and len(all_pending) < min_imgs and all_total_bytes < max_mb_bytes:
            _prune_png_staging_if_needed(max_gb)
            return {"ok": True, "skipped": True, "reason": f"Pending {len(all_pending)} imgs / {all_total_bytes/1048576:.1f} MiB below threshold"}

        pending = []
        batch_bytes = 0
        for it in all_pending:
            sz = int(it.get("png_bytes") or 0)
            if pending and (batch_bytes + sz > max_mb_bytes or len(pending) >= 500):
                break
            pending.append(it)
            batch_bytes += sz

        seq0, seq1 = pending[0]["seq"], pending[-1]["seq"]
        t_id = pending[0]["task_id"]
        ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        shard_name = f"{_slug(task_names.get(t_id, 'feed'))}_{ts}_{seq0:08d}-{seq1:08d}.tar"
        repo_path = f"shards/{shard_name}"
        tar_path = os.path.join(SHARDS_TMP_DIR, shard_name)

        valid = []
        with tarfile.open(tar_path, "w") as tf:
            mtime = int(time.time())
            for it in pending:
                png_full = os.path.join(BASE_DIR, it["png_relpath"])
                if not os.path.isfile(png_full):
                    continue
                stem = f"{it['seq']:08d}_{it['id']}"
                member = f"{stem}.png"
                prompt_text = str(it.get("prompt") or "").strip()
                tf.add(png_full, arcname=member)

                txt_bytes = prompt_text.encode("utf-8")
                ti_txt = tarfile.TarInfo(f"{stem}.txt")
                ti_txt.size = len(txt_bytes)
                ti_txt.mtime = mtime
                tf.addfile(ti_txt, io.BytesIO(txt_bytes))

                meta_obj = {
                    "id": str(it.get("id") or ""),
                    "seq": int(it.get("seq") or 0),
                    "task_id": int(it.get("task_id") or 0),
                    "file_name": member,
                    "prompt": prompt_text,
                    "aspect_ratio": str(it.get("aspect_ratio") or ""),
                    "width": int(it.get("width") or 0),
                    "height": int(it.get("height") or 0),
                    "seed": int(it.get("seed") or 0),
                    "model": str(it.get("model") or ""),
                    "created_at": float(it.get("created_at") or 0.0),
                    "attrs_json": json.dumps(it.get("attrs") or {}, ensure_ascii=False),
                }
                meta_bytes = json.dumps(meta_obj, ensure_ascii=False).encode("utf-8")
                ti_json = tarfile.TarInfo(f"{stem}.json")
                ti_json.size = len(meta_bytes)
                ti_json.mtime = mtime
                tf.addfile(ti_json, io.BytesIO(meta_bytes))

                valid.append((it["id"], it["png_relpath"], member))
            if not valid:
                return {"ok": True, "skipped": True, "reason": "No existing PNG files on disk"}

        tar_sz = os.path.getsize(tar_path)
        print(f"[sdxl-feed] uploading shard {repo_path} ({len(valid)} imgs, {tar_sz/1048576:.1f} MiB)...", flush=True)
        res = hf_uploader.upload_tar_shard(
            token=hf["token"], repo_id=hf["repo_id"], local_tar_path=tar_path,
            repo_path=repo_path, endpoint=hf.get("endpoint", "https://huggingface.co"),
            commit_message=f"Add {shard_name} ({len(valid)} images)",
        )

        with store_lock:
            for iid, _, member in valid:
                rec = items_by_id.get(iid)
                if rec:
                    rec["archive_state"] = "archived"
                    rec["hf_repo"] = hf["repo_id"]
                    rec["hf_shard"] = repo_path
                    rec["hf_member"] = member
                    rec["png_relpath"] = ""
                    rec["png_bytes"] = 0
            shards_mem.append({
                "id": next_shard_id, "task_id": t_id, "shard_name": repo_path,
                "item_count": len(valid), "tar_bytes": tar_sz, "hf_repo": hf["repo_id"],
                "status": "uploaded", "uploaded_at": time.time(), "error": "",
            })
            if len(shards_mem) > 200:
                del shards_mem[:-200]
            next_shard_id += 1
            _save_items_unlocked()
            _save_shards_unlocked()

        for _, rel, _ in valid:
            p = os.path.join(BASE_DIR, rel)
            try:
                if os.path.isfile(p):
                    os.remove(p)
            except Exception:
                pass

        with runtime_lock:
            runtime_state["last_archive_error"] = None
            runtime_state["last_archive_fail_ts"] = 0.0
        return {"ok": True, "shard": repo_path, "count": len(valid), "tar_bytes": tar_sz, "hf": res}
    except Exception as e:
        err = str(e)
        print(f"[sdxl-feed] archive error: {err}\n{traceback.format_exc()}", flush=True)
        with runtime_lock:
            runtime_state["last_archive_error"] = err
            runtime_state["last_archive_fail_ts"] = time.time()
        with store_lock:
            shards_mem.append({
                "id": next_shard_id, "task_id": None, "shard_name": "failed",
                "item_count": 0, "tar_bytes": 0, "hf_repo": hf.get("repo_id", ""),
                "status": "error", "uploaded_at": time.time(), "error": err[:500],
            })
            if len(shards_mem) > 200:
                del shards_mem[:-200]
            next_shard_id += 1
            _save_shards_unlocked()
        _prune_png_staging_if_needed(max_gb)
        return {"ok": False, "error": err}
    finally:
        if tar_path and os.path.exists(tar_path):
            try:
                os.remove(tar_path)
            except Exception:
                pass
        with runtime_lock:
            runtime_state["archiving"] = False


def archiver_loop():
    while True:
        archive_event.wait(timeout=15.0)
        archive_event.clear()
        while True:
            res = run_archive_cycle(force=False)
            if res.get("ok") and not res.get("skipped"):
                time.sleep(1.0)
                continue
            break


def format_dimensions_plaintext(dims: list) -> str:
    blocks = []
    for d in (dims or []):
        label = str(d.get("label") or d.get("key") or "attr").strip()
        key = str(d.get("key") or "").strip()
        header = f"[{label}]" if not key or key.lower() == label.lower().replace(" ", "_") else f"[{key} | {label}]"
        vals = [str(v).strip() for v in (d.get("values") or []) if str(v).strip()]
        if vals:
            blocks.append(header + "\n" + "\n".join(vals))
    return "\n\n".join(blocks)


def _norm_dim_key(label: str) -> str:
    k = re.sub(r"[^a-zA-Z0-9]+", "_", (label or "attr").lower()).strip("_")
    return k[:32] or "attr"


def parse_plaintext_expansion(text: str) -> dict:
    raw = (text or "").strip()
    valid_ars = {"9:16", "3:4", "2:3", "1:1", "4:3", "16:9"}

    def _parse_ars(val) -> list[str]:
        if isinstance(val, list):
            toks = [str(x).strip() for x in val]
        else:
            toks = re.split(r"[\s,/|]+", str(val or "").strip())
        out = []
        for t in toks:
            if t in valid_ars and t not in out:
                out.append(t)
        return out

    # JSON fallback if the model ignores plaintext instructions
    if raw.startswith("{") or "```json" in raw.lower():
        try:
            m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, re.S | re.I)
            jtxt = m.group(1) if m else raw[raw.find("{") : raw.rfind("}") + 1]
            parsed = json.loads(jtxt)
            if isinstance(parsed, dict) and isinstance(parsed.get("dimensions"), list):
                dims = []
                for d in parsed["dimensions"]:
                    vals = [str(v).strip() for v in (d.get("values") or []) if str(v).strip()]
                    if vals:
                        lbl = str(d.get("label") or d.get("key") or "attr").strip()
                        dims.append({"key": _norm_dim_key(d.get("key") or lbl), "label": lbl, "values": vals})
                return {
                    "task_name": str(parsed.get("task_name", "")).strip(),
                    "aspect_ratios": _parse_ars(parsed.get("aspect_ratios")),
                    "rationale": str(parsed.get("rationale", "")).strip(),
                    "prompt_prefix": str(parsed.get("prompt_prefix", "")).strip(),
                    "prompt_suffix": str(parsed.get("prompt_suffix", "")).strip(),
                    "dimensions": dims,
                }
        except Exception:
            pass

    task_name = ""
    aspect_ratios: list[str] = []
    rationale = ""
    prefix = ""
    suffix = ""
    dims: list[dict] = []
    cur = None
    seen_cur = set()

    reserved_headers = {
        "prefix", "style_prefix", "suffix", "quality_suffix",
        "task_name", "name", "title", "aspect_ratios", "aspect_ratio", "ratios",
        "rationale", "design_note", "plan", "note", "theme", "style", "output",
    }

    def push_val(v: str):
        nonlocal cur
        if cur is None:
            cur = {"key": "elements", "label": "Elements", "values": []}
            dims.append(cur)
        v = re.sub(r"^[\-\*\u2022\u00b7]+\s*", "", v).strip()
        v = re.sub(r"^\d+[\.\)]\s*", "", v).strip()
        v = v.strip("`\"' ").strip()
        if not v or v.lower() in ("...", "none"):
            return
        # If line contains 3+ comma-separated short items, split them cleanly
        parts = [p.strip() for p in v.split(",")]
        if len(parts) >= 3 and all(0 < len(p.split()) <= 5 for p in parts if p):
            for p in parts:
                pl = p.lower()
                if p and pl not in seen_cur:
                    seen_cur.add(pl)
                    cur["values"].append(p)
        else:
            vl = v.lower()
            if vl not in seen_cur:
                seen_cur.add(vl)
                cur["values"].append(v)

    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```"):
            continue
        m_tn = re.match(r"^(?:TASK_NAME|NAME|TITLE)\s*[:：]\s*(.+)$", line, re.I)
        if m_tn:
            task_name = m_tn.group(1).strip().strip("<>\"'")
            continue
        m_ar = re.match(r"^(?:ASPECT_RATIOS?|RATIOS?)\s*[:：]\s*(.+)$", line, re.I)
        if m_ar:
            aspect_ratios = _parse_ars(m_ar.group(1))
            continue
        m_rat = re.match(r"^(?:RATIONALE|DESIGN_NOTE|PLAN|思路|拆解说明)\s*[:：]\s*(.+)$", line, re.I)
        if m_rat:
            rationale = m_rat.group(1).strip()
            continue
        mp = re.match(r"^(?:PREFIX|STYLE_PREFIX)\s*[:：]\s*(.+)$", line, re.I)
        if mp:
            prefix = mp.group(1).strip().strip("<>")
            continue
        ms = re.match(r"^(?:SUFFIX|QUALITY_SUFFIX)\s*[:：]\s*(.+)$", line, re.I)
        if ms:
            suffix = ms.group(1).strip().strip("<>")
            continue
        mh = re.match(r"^\[([^\]]+)\]\s*$", line)
        if not mh:
            mh = re.match(r"^#{1,4}\s*(.+?)\s*$", line)
        if not mh:
            mh_colon = re.match(r"^([A-Za-z][A-Za-z0-9 _/\-]{1,36})\s*[:：]\s*(.*)$", line)
            if mh_colon and _norm_dim_key(mh_colon.group(1)) not in reserved_headers and mh_colon.group(1).strip().lower() not in reserved_headers:
                hdr = mh_colon.group(1).strip()
                rest = mh_colon.group(2).strip()
                cur = {"key": _norm_dim_key(hdr), "label": hdr, "values": []}
                dims.append(cur)
                seen_cur = set()
                if rest:
                    push_val(rest)
                continue
        if mh:
            hdr_raw = mh.group(1).strip()
            if "|" in hdr_raw:
                k_part, l_part = hdr_raw.split("|", 1)
                key, label = _norm_dim_key(k_part.strip()), l_part.strip()
            else:
                key, label = _norm_dim_key(hdr_raw), hdr_raw
            cur = {"key": key, "label": label, "values": []}
            dims.append(cur)
            seen_cur = set()
            continue
        push_val(line)

    dims = [d for d in dims if d.get("values")]
    return {
        "task_name": task_name,
        "aspect_ratios": aspect_ratios,
        "rationale": rationale,
        "prompt_prefix": prefix,
        "prompt_suffix": suffix,
        "dimensions": dims,
    }


def _call_chat_stream_or_sync(url: str, api_key: str, model: str, messages: list, max_tokens: int = 2000, timeout: int = 60) -> str:
    hdrs = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "sdxl-feed/1.0",
    }
    for attempt in range(3):
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.85,
            "max_tokens": max_tokens,
            "stream": True,
        }
        try:
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
            parts = []
            with urllib.request.urlopen(req, timeout=timeout) as r:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    ds = line[5:].strip()
                    if ds == "[DONE]":
                        break
                    try:
                        obj = json.loads(ds)
                        delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                        # Intentionally skip reasoning / reasoning_content
                        if delta.get("content"):
                            parts.append(delta["content"])
                    except Exception:
                        pass
            txt = "".join(parts).strip()
            if txt:
                return txt
            # Fallback to non-streaming if stream returned empty content
            payload["stream"] = False
            req2 = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
            with urllib.request.urlopen(req2, timeout=timeout) as r2:
                resp = json.loads(r2.read().decode("utf-8"))
            txt2 = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            if txt2.strip():
                return txt2.strip()
            raise RuntimeError("Model returned empty content")
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", "replace")
            if e.code == 429 and attempt < 2:
                m_wait = re.search(r"retry in (\d+)", err_body, re.I)
                wait_s = min(20, int(m_wait.group(1)) + 1) if m_wait else 8
                print(f"[sdxl-feed] expand HTTP 429, retrying in {wait_s}s (attempt {attempt+1}/3)", flush=True)
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"LLM API HTTP {e.code}: {err_body[:300]}")
        except Exception:
            if attempt < 2:
                time.sleep(3)
                continue
            raise
    raise RuntimeError("LLM API exhausted retries")


def sample_prompts_preview(task_like: dict, count: int = 5) -> list[dict]:
    n = max(1, min(20, int(count or 5)))
    out = []
    for _ in range(n):
        prompt, attrs, ar = sample_prompt(task_like)
        out.append({"prompt": prompt, "attrs": attrs, "aspect_ratio": ar})
    return out


def expand_elements_openai(req_body: dict) -> dict:
    t0 = time.time()
    cfg = load_config()
    oa = cfg["openai"]
    base_url = (oa.get("base_url") or "").strip().rstrip("/")
    api_key = (oa.get("api_key") or "").strip()
    model = (req_body.get("model") or oa.get("model") or "Qwen3.8-Flash-Next").strip()
    if not base_url or not api_key:
        raise ValueError("Please configure OpenAI base_url and api_key in API Settings first")

    theme = str(req_body.get("theme", "")).strip()
    if not theme:
        raise ValueError("Missing 'theme'")
    style_hint = str(req_body.get("style_hint", "")).strip()
    num_dims = req_body.get("num_dimensions")
    vals_per_dim = req_body.get("values_per_dim")
    target_dims = max(5, min(7, int(num_dims))) if num_dims else None
    target_vals = max(10, min(20, int(vals_per_dim))) if vals_per_dim else None
    existing_text = str(req_body.get("existing_text") or "").strip()
    if not existing_text and req_body.get("existing_dimensions"):
        existing_text = format_dimensions_plaintext(req_body["existing_dimensions"])

    sys_prompt = (
        "You are an expert Visual Art Director & SDXL Prompt Architect.\n"
        "The user gives a single short wish in Chinese or English (for example: \"我想看腿\").\n"
        "Think carefully like an agent and independently design a complete, tasteful, high-variety editorial photography combinator.\n\n"
        "CRITICAL ORTHOGONALITY & COHERENCE RULES:\n"
        "Our generator builds prompts by picking EXACTLY ONE random phrase from EACH [dimension] independently (full Cartesian product).\n"
        "Therefore EVERY pair of dimensions MUST be strictly mutually orthogonal and physically compatible:\n"
        "1. NEVER split mutually-exclusive states into separate dimensions.\n"
        "   - BAD: separate [standing_poses] and [seated_poses] -> produces impossible \"standing while sitting\".\n"
        "   - GOOD: ONE unified [pose] dimension containing standing, walking, seated, and leaning poses.\n"
        "2. NEVER split dependent attributes that can contradict each other.\n"
        "   - BAD: [legwear] with \"bare legs, no socks\" + [sock_material] with \"ribbed wool\" -> produces \"bare legs, ribbed wool\".\n"
        "   - GOOD: fuse presence+style+material into ONE self-contained [legwear] dimension (e.g. \"bare legs with no socks\", \"sheer 15-denier black tights\", \"ribbed cream cotton crew socks\").\n"
        "3. Every random pick of 1 phrase per dimension MUST read cleanly and form a plausible, coherent photograph.\n"
        "4. Design 5-7 strictly orthogonal dimensions (e.g. for fashion/legs: [pose], [legwear], [footwear], [bottoms], [setting], [lighting], [framing]). Choose whatever dimensions naturally fit the user's wish — do NOT blindly copy fashion dimensions for non-fashion themes.\n"
        "5. Provide 10-14 concrete, vivid, visually distinct English SDXL phrases per dimension (2-8 words each).\n"
        "6. The output canvas is STRICTLY FIXED to vertical mobile portrait 9:16 (768x1344). Compose framing/pose ideas suited to vertical portrait framing, and do NOT output aspect ratio lists or write ratio numbers like '9:16' inside PREFIX or SUFFIX.\n"
        "7. Keep everything tasteful, artistic, non-explicit editorial photography.\n\n"
        "Output PLAIN TEXT ONLY (NO JSON, NO markdown code fences, NO extra preamble). Exact format:\n"
        "TASK_NAME: <concise Chinese title, 4-12 chars>\n"
        "RATIONALE: <1-2 concise Chinese sentences explaining the chosen orthogonal dimensions and how conflicts are avoided>\n"
        "PREFIX: <short English style/quality prefix>\n"
        "SUFFIX: <short English photography/color/texture suffix>\n"
        "[dimension_key]\n"
        "phrase 1\n"
        "phrase 2\n"
        "..."
    )
    user_msg = f"User wish: {theme}"
    if style_hint:
        user_msg += f"\nPreferred aesthetic: {style_hint}"
    if target_dims and target_vals:
        user_msg += f"\nAim for about {target_dims} strictly orthogonal dimensions with {target_vals} phrases each."
    else:
        user_msg += "\nDecide the best 5-7 strictly orthogonal dimensions yourself, with 10-14 concrete English phrases each. Complete every section."
    if existing_text:
        user_msg += f"\nExisting elements for reference (improve orthogonality and avoid duplicates):\n{existing_text[:2500]}"

    url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    content = _call_chat_stream_or_sync(
        url, api_key, model,
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
        max_tokens=6000,
        timeout=150,
    )
    parsed = parse_plaintext_expansion(content)
    dims = parsed["dimensions"]
    if not dims:
        raise ValueError(f"Could not parse any dimensions from model output: {content[:300]}")
    ars = [FIXED_ASPECT_RATIO]
    task_name = parsed.get("task_name") or theme[:16]
    rationale = parsed.get("rationale") or ""
    samples = sample_prompts_preview({
        "prompt_prefix": parsed["prompt_prefix"],
        "prompt_suffix": parsed["prompt_suffix"],
        "dimensions": dims,
        "aspect_ratios": ars,
        "seed_theme": theme,
    }, count=5)
    return {
        "task_name": task_name,
        "aspect_ratios": ars,
        "rationale": rationale,
        "prompt_prefix": parsed["prompt_prefix"],
        "prompt_suffix": parsed["prompt_suffix"],
        "dimensions": dims,
        "plaintext": format_dimensions_plaintext(dims),
        "total_combinations": _calc_combos(dims),
        "sample_prompts": samples,
        "model_used": model,
        "elapsed_s": round(time.time() - t0, 2),
    }


def get_summary_stats() -> dict:
    cfg = load_config()
    with store_lock:
        prod_items = [it for it in items_mem if it.get("webp_relpath")]
        prod_bytes = sum(int(it.get("webp_bytes") or 0) for it in prod_items)
        min_seq = min((int(it["seq"]) for it in prod_items), default=0)
        max_seq = max((int(it["seq"]) for it in prod_items), default=0)
        latest_seq = max((int(it["seq"]) for it in items_mem), default=0)
        png_items = [it for it in items_mem if it.get("archive_state") == "pending" and it.get("png_relpath")]
        png_bytes = sum(int(it.get("png_bytes") or 0) for it in png_items)
        archived_cnt = sum(1 for it in items_mem if it.get("archive_state") == "archived")
        purged_cnt = sum(1 for it in items_mem if it.get("archive_state") == "purged")
        marked_cnt = sum(1 for it in items_mem if it.get("marked"))
        total_cnt = len(items_mem)
        shards = list(reversed(shards_mem[-10:]))
        active_task = None
        for t in reversed(tasks_mem):
            if t.get("active"):
                active_task = task_public(t)
                break
        if active_task is None and tasks_mem:
            active_task = task_public(tasks_mem[0])

    with runtime_lock:
        now = time.time()
        recent = [t for t in runtime_state["gen_times"] if now - t <= 300.0]
        imgs_per_min = round(len(recent) / 5.0, 2) if recent else 0.0
        snap_rt = {
            "running": runtime_state["running"],
            "archiving": runtime_state["archiving"],
            "last_error": runtime_state["last_error"],
            "last_archive_error": runtime_state["last_archive_error"],
            "last_gen_ts": runtime_state["last_gen_ts"],
            "last_prompt": runtime_state["last_prompt"],
            "last_item_id": runtime_state["last_item_id"],
            "session_generated": runtime_state["session_generated"],
            "imgs_per_min": imgs_per_min,
        }

    u = shutil.disk_usage("/data")
    g = 1024.0 ** 3
    remote_url = (cfg["hf"].get("remote_archiver_url") or "").strip().rstrip("/")
    remote_archiver = None
    pending_cnt = len(png_items)
    pending_bytes = png_bytes
    if remote_url:
        try:
            remote_archiver = _remote_json(f"{remote_url}/api/status", method="GET", timeout=1.5)
            pending_cnt += int(remote_archiver.get("staged_count") or 0)
            pending_bytes += int(remote_archiver.get("staged_bytes") or 0)
            if remote_archiver.get("archiving"):
                snap_rt["archiving"] = True
        except Exception as e:
            remote_archiver = {"ok": False, "url": remote_url, "error": str(e)}
    return {
        "latest_seq": latest_seq,
        "total_items": total_cnt,
        "product_count": len(prod_items),
        "product_bytes": prod_bytes,
        "product_max_bytes": cfg["product"]["max_bytes"],
        "min_seq": min_seq,
        "max_seq": max_seq,
        "png_pending_count": pending_cnt,
        "png_pending_bytes": pending_bytes,
        "local_png_pending_count": len(png_items),
        "local_png_pending_bytes": png_bytes,
        "remote_archiver": remote_archiver,
        "local_png_max_gb": cfg["hf"]["local_png_max_gb"],
        "archived_count": archived_cnt,
        "purged_count": purged_cnt,
        "marked_count": marked_cnt,
        "hf_configured": bool(cfg["hf"].get("token") and cfg["hf"].get("repo_id")),
        "openai_configured": bool(cfg["openai"].get("base_url") and cfg["openai"].get("api_key")),
        "active_task": active_task,
        "active_model": active_task["model"] if active_task else "",
        "disk_data": {"total_gb": round(u.total / g, 1), "used_gb": round(u.used / g, 1), "free_gb": round(u.free / g, 1)},
        "recent_shards": shards,
        **snap_rt,
    }


class FeedHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send(self, code: int, ctype: str, body: bytes, extra=None):
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if extra:
            for k, v in extra.items():
                self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _read_json(self) -> dict:
        clen = int(self.headers.get("Content-Length", "0"))
        if clen <= 0:
            return {}
        return json.loads(self.rfile.read(clen).decode("utf-8"))

    def _serve_file(self, folder: str, filename: str, ctype: str):
        safe = os.path.basename(urllib.parse.unquote(filename))
        full = os.path.join(folder, safe)
        if not os.path.isfile(full):
            self._json(404, {"error": "File not found"})
            return
        sz = os.path.getsize(full)
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(sz))
        self.send_header("Cache-Control", "public, max-age=86400")
        self.end_headers()
        with open(full, "rb") as f:
            shutil.copyfileobj(f, self.wfile, length=65536)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/ui", "/index.html"):
            try:
                with open(CONSOLE_HTML_PATH, "rb") as f:
                    self._send(200, "text/html; charset=utf-8", f.read())
            except Exception as e:
                self._send(500, "text/plain", str(e).encode("utf-8"))
            return

        if path == "/api/ping":
            st = get_summary_stats()
            self._json(200, {
                "ok": True,
                "latest_seq": st["latest_seq"],
                "min_seq": st["min_seq"],
                "product_count": st["product_count"],
                "product_bytes": st["product_bytes"],
                "product_max_bytes": st["product_max_bytes"],
                "running": st["running"],
                "active_task": st["active_task"]["name"] if st["active_task"] else "",
                "active_model": st["active_model"],
            })
            return

        if path == "/api/status":
            self._json(200, get_summary_stats())
            return

        if path == "/api/config":
            self._json(200, get_public_config())
            return

        if path == "/api/tasks":
            with store_lock:
                ts = sorted([task_public(t) for t in tasks_mem], key=lambda x: (not x["active"], -x["id"]))
            self._json(200, {"tasks": ts})
            return

        if path == "/api/feed/manifest":
            after_seq = int((qs.get("after_seq") or ["0"])[0])
            limit = max(1, min(10000, int((qs.get("limit") or ["5000"])[0])))
            desc = (qs.get("order") or ["desc"])[0].lower() == "desc"
            include_pruned = (qs.get("include_pruned") or ["0"])[0] == "1"
            with store_lock:
                pool = [it for it in items_mem if int(it["seq"]) > after_seq and (include_pruned or it.get("webp_relpath"))]
                pool_bytes = sum(int(it.get("webp_bytes") or 0) for it in items_mem if it.get("webp_relpath"))
                latest_seq = max((int(it["seq"]) for it in items_mem if it.get("webp_relpath")), default=0)
                if desc:
                    pool = list(reversed(pool))
                rows = [item_public(it) for it in pool[:limit]]
            self._json(200, {"latest_seq": latest_seq, "product_bytes": pool_bytes, "count": len(rows), "items": rows})
            return

        if path == "/api/marks":
            limit = max(1, min(5000, int((qs.get("limit") or ["500"])[0])))
            with store_lock:
                ms = [it for it in items_mem if it.get("marked")]
                ms.sort(key=lambda x: (float(x.get("marked_at") or 0), int(x["seq"])), reverse=True)
                rows = [item_public(it) for it in ms[:limit]]
            self._json(200, {"count": len(rows), "items": rows})
            return

        if path == "/api/marks/export.jsonl":
            with store_lock:
                lines = [json.dumps(item_public(it), ensure_ascii=False) for it in items_mem if it.get("marked")]
            self._send(
                200, "application/x-ndjson; charset=utf-8",
                ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8"),
                extra={"Content-Disposition": 'attachment; filename="marks.jsonl"'},
            )
            return

        if path == "/download/animit-remote.apk":
            if not os.path.isfile(APK_PATH):
                self._json(404, {"error": "APK not found on server"})
                return
            with open(APK_PATH, "rb") as f:
                apk_bytes = f.read()
            self._send(
                200,
                "application/vnd.android.package-archive",
                apk_bytes,
                extra={"Content-Disposition": 'attachment; filename="animit-remote.apk"'},
            )
            return

        if path.startswith("/media/webp/"):
            self._serve_file(PRODUCT_DIR, path[len("/media/webp/"):], "image/webp")
            return

        if path.startswith("/media/png/"):
            self._serve_file(PNG_DIR, path[len("/media/png/"):], "image/png")
            return

        if path == "/api/internal/pending_pngs":
            limit = max(1, min(100, int((qs.get("limit") or ["32"])[0])))
            with store_lock:
                task_names = {t["id"]: t["name"] for t in tasks_mem}
                rows = []
                for it in items_mem:
                    if len(rows) >= limit:
                        break
                    if it.get("archive_state") != "pending" or not it.get("png_relpath"):
                        continue
                    full_p = os.path.join(BASE_DIR, it["png_relpath"])
                    if not os.path.isfile(full_p):
                        continue
                    rows.append({
                        "id": it["id"],
                        "seq": it["seq"],
                        "task_id": it["task_id"],
                        "task_name": task_names.get(it["task_id"], "feed"),
                        "prompt": it.get("prompt") or "",
                        "attrs": it.get("attrs") or {},
                        "aspect_ratio": it.get("aspect_ratio") or "",
                        "width": it.get("width") or 0,
                        "height": it.get("height") or 0,
                        "seed": it.get("seed") or 0,
                        "model": it.get("model") or "",
                        "created_at": it.get("created_at") or 0.0,
                        "png_bytes": int(it.get("png_bytes") or os.path.getsize(full_p)),
                        "png_url": "/media/png/" + os.path.basename(it["png_relpath"]),
                    })
            self._json(200, {"count": len(rows), "items": rows})
            return

        self._json(404, {"error": f"Not found: {path}"})

    def do_PUT(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json()
        except Exception as e:
            self._json(400, {"error": f"Invalid JSON: {e}"})
            return

        if path == "/api/config":
            cur = load_config()
            if isinstance(body.get("openai"), dict):
                oa = body["openai"]
                if "base_url" in oa:
                    cur["openai"]["base_url"] = str(oa["base_url"]).strip()
                if "model" in oa:
                    cur["openai"]["model"] = str(oa["model"]).strip()
                if oa.get("clear_api_key"):
                    cur["openai"]["api_key"] = ""
                elif "api_key" in oa and str(oa["api_key"]).strip() and not is_masked(oa["api_key"]):
                    cur["openai"]["api_key"] = str(oa["api_key"]).strip()
            if isinstance(body.get("hf"), dict):
                hf = body["hf"]
                for k in ("repo_id", "endpoint"):
                    if k in hf:
                        cur["hf"][k] = str(hf[k]).strip()
                if "shard_min_images" in hf:
                    cur["hf"]["shard_min_images"] = max(1, int(hf["shard_min_images"]))
                if "shard_max_mb" in hf:
                    cur["hf"]["shard_max_mb"] = max(10, int(hf["shard_max_mb"]))
                if "local_png_max_gb" in hf:
                    cur["hf"]["local_png_max_gb"] = max(0.5, float(hf["local_png_max_gb"]))
                if "enabled" in hf:
                    cur["hf"]["enabled"] = bool(hf["enabled"])
                if "remote_archiver_url" in hf:
                    cur["hf"]["remote_archiver_url"] = str(hf["remote_archiver_url"]).strip()
                if hf.get("clear_token"):
                    cur["hf"]["token"] = ""
                elif "token" in hf and str(hf["token"]).strip() and not is_masked(hf["token"]):
                    cur["hf"]["token"] = str(hf["token"]).strip()
            if isinstance(body.get("product"), dict):
                pr = body["product"]
                if "max_bytes" in pr:
                    cur["product"]["max_bytes"] = max(50 * 1024 * 1024, int(pr["max_bytes"]))
                if "webp_quality" in pr:
                    cur["product"]["webp_quality"] = max(20, min(98, int(pr["webp_quality"])))
            if isinstance(body.get("worker"), dict):
                wk = body["worker"]
                if "concurrency" in wk:
                    cur["worker"]["concurrency"] = max(1, min(2, int(wk["concurrency"])))
                if "cooldown_s" in wk:
                    cur["worker"]["cooldown_s"] = max(0.0, float(wk["cooldown_s"]))
            save_config(cur)
            remote_url = (cur["hf"].get("remote_archiver_url") or "").strip().rstrip("/")
            if remote_url and isinstance(body.get("hf"), dict):
                try:
                    _remote_json(f"{remote_url}/api/config", method="PUT", body={"hf": cur["hf"]}, timeout=3.0)
                except Exception:
                    pass
            self._json(200, get_public_config())
            return

        if path.startswith("/api/tasks/"):
            tid = int(path.split("/")[3])
            with store_lock:
                t = next((x for x in tasks_mem if int(x["id"]) == tid), None)
                if not t:
                    self._json(404, {"error": "Task not found"})
                    return
                for k in ("name", "seed_theme", "rationale", "prompt_prefix", "prompt_suffix", "negative_prompt", "scheduler"):
                    if k in body:
                        t[k] = str(body[k])
                if "model" in body:
                    t["model"] = normalize_feed_model(body["model"])
                t["aspect_ratios"] = [FIXED_ASPECT_RATIO]
                if "dimensions_text" in body and str(body["dimensions_text"]).strip():
                    t["dimensions"] = parse_plaintext_expansion(str(body["dimensions_text"]))["dimensions"]
                elif "dimensions" in body and isinstance(body["dimensions"], list):
                    t["dimensions"] = body["dimensions"]
                if "steps" in body:
                    t["steps"] = body["steps"]
                if "cfg" in body:
                    t["cfg"] = body["cfg"]
                _save_tasks_unlocked()
                self._json(200, task_public(t))
            return

        self._json(404, {"error": f"Not found: {path}"})

    def do_POST(self):
        global next_task_id, next_shard_id
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json()
        except Exception as e:
            self._json(400, {"error": f"Invalid JSON: {e}"})
            return

        if path == "/api/internal/png_offloaded":
            ids = [str(x) for x in (body.get("ids") or []) if x]
            to_delete = []
            updated = 0
            with store_lock:
                for iid in ids:
                    rec = items_by_id.get(iid)
                    if not rec:
                        continue
                    rel = rec.get("png_relpath") or ""
                    if rel:
                        to_delete.append(os.path.join(BASE_DIR, rel))
                    if rec.get("archive_state") == "pending":
                        rec["archive_state"] = "staged_remote"
                    rec["png_relpath"] = ""
                    rec["png_bytes"] = 0
                    updated += 1
                if updated:
                    _save_items_unlocked()
            for p in to_delete:
                try:
                    if os.path.isfile(p):
                        os.remove(p)
                except Exception:
                    pass
            self._json(200, {"ok": True, "updated": updated})
            return

        if path == "/api/internal/shard_committed":
            shard_name = str(body.get("shard_name") or "")
            hf_repo = str(body.get("hf_repo") or "")
            tar_bytes = int(body.get("tar_bytes") or 0)
            t_id = body.get("task_id")
            committed_items = body.get("items") or []
            to_delete = []
            with store_lock:
                for ci in committed_items:
                    iid = str(ci.get("id") or "")
                    member = str(ci.get("member") or "")
                    rec = items_by_id.get(iid)
                    if not rec:
                        continue
                    rel = rec.get("png_relpath") or ""
                    if rel:
                        to_delete.append(os.path.join(BASE_DIR, rel))
                    rec["archive_state"] = "archived"
                    rec["hf_repo"] = hf_repo
                    rec["hf_shard"] = shard_name
                    rec["hf_member"] = member
                    rec["png_relpath"] = ""
                    rec["png_bytes"] = 0
                shards_mem.append({
                    "id": next_shard_id,
                    "task_id": t_id,
                    "shard_name": shard_name,
                    "item_count": len(committed_items),
                    "tar_bytes": tar_bytes,
                    "hf_repo": hf_repo,
                    "status": "uploaded",
                    "uploaded_at": time.time(),
                    "error": "",
                })
                if len(shards_mem) > 200:
                    del shards_mem[:-200]
                next_shard_id += 1
                _save_items_unlocked()
                _save_shards_unlocked()
            for p in to_delete:
                try:
                    if os.path.isfile(p):
                        os.remove(p)
                except Exception:
                    pass
            with runtime_lock:
                runtime_state["last_archive_error"] = None
                runtime_state["last_archive_fail_ts"] = 0.0
            self._json(200, {"ok": True, "count": len(committed_items)})
            return

        if path == "/api/internal/shard_error":
            err = str(body.get("error") or "remote archiver error")[:500]
            hf_repo = str(body.get("hf_repo") or "")
            with runtime_lock:
                runtime_state["last_archive_error"] = err
                runtime_state["last_archive_fail_ts"] = time.time()
            with store_lock:
                shards_mem.append({
                    "id": next_shard_id,
                    "task_id": None,
                    "shard_name": "failed",
                    "item_count": 0,
                    "tar_bytes": 0,
                    "hf_repo": hf_repo,
                    "status": "error",
                    "uploaded_at": time.time(),
                    "error": err,
                })
                if len(shards_mem) > 200:
                    del shards_mem[:-200]
                next_shard_id += 1
                _save_shards_unlocked()
            self._json(200, {"ok": True})
            return

        if path == "/api/worker/start":
            start_workers()
            self._json(200, {"ok": True, "running": True})
            return

        if path == "/api/worker/stop":
            stop_workers()
            self._json(200, {"ok": True, "running": False})
            return

        if path == "/api/expand":
            try:
                self._json(200, expand_elements_openai(body))
            except Exception as e:
                self._json(400, {"error": str(e)})
            return

        if path == "/api/tasks/preview_prompts":
            try:
                dims = body.get("dimensions")
                if body.get("dimensions_text"):
                    dims = parse_plaintext_expansion(str(body["dimensions_text"]))["dimensions"]
                dims = dims or []
                count = int(body.get("count", 5))
                samples = sample_prompts_preview({
                    "prompt_prefix": str(body.get("prompt_prefix", "")),
                    "prompt_suffix": str(body.get("prompt_suffix", "")),
                    "dimensions": dims,
                    "aspect_ratios": [FIXED_ASPECT_RATIO],
                    "seed_theme": str(body.get("seed_theme", "")),
                }, count=count)
                self._json(200, {"prompts": samples, "aspect_ratio": FIXED_ASPECT_RATIO, "total_combinations": _calc_combos(dims)})
            except Exception as e:
                self._json(400, {"error": str(e)})
            return

        if path == "/api/hf/test":
            cfg = load_config()
            hf = cfg["hf"]
            tok = body.get("token") or ""
            if not tok or is_masked(tok):
                tok = hf.get("token", "")
            repo = body.get("repo_id") or hf.get("repo_id", "")
            ep = body.get("endpoint") or hf.get("endpoint", "https://huggingface.co")
            self._json(200, hf_uploader.test_connection(tok, repo, ep))
            return

        if path == "/api/hf/flush":
            res = run_archive_cycle(force=True)
            self._json(200 if res.get("ok") else 400, res)
            return

        if path == "/api/tasks":
            activate = bool(body.get("active", True))
            with store_lock:
                if activate:
                    for x in tasks_mem:
                        x["active"] = False
                t = {
                    "id": next_task_id,
                    "name": str(body.get("name", "")).strip() or "New Feed Task",
                    "seed_theme": str(body.get("seed_theme", "")),
                    "rationale": str(body.get("rationale", "")),
                    "prompt_prefix": str(body.get("prompt_prefix", "")),
                    "prompt_suffix": str(body.get("prompt_suffix", "")),
                    "negative_prompt": str(body.get("negative_prompt", "")),
                    "aspect_ratios": [FIXED_ASPECT_RATIO],
                    "model": normalize_feed_model(body.get("model")),
                    "steps": body.get("steps"),
                    "cfg": body.get("cfg"),
                    "scheduler": body.get("scheduler"),
                    "dimensions": (
                        parse_plaintext_expansion(str(body["dimensions_text"]))["dimensions"]
                        if body.get("dimensions_text")
                        else (body.get("dimensions") or [])
                    ),
                    "active": activate,
                    "created_at": time.time(),
                }
                next_task_id += 1
                tasks_mem.append(t)
                _save_tasks_unlocked()
                self._json(200, task_public(t))
            return

        if re.match(r"^/api/tasks/\d+/activate$", path):
            tid = int(path.split("/")[3])
            with store_lock:
                t = next((x for x in tasks_mem if int(x["id"]) == tid), None)
                if not t:
                    self._json(404, {"error": "Task not found"})
                    return
                for x in tasks_mem:
                    x["active"] = (int(x["id"]) == tid)
                _save_tasks_unlocked()
                self._json(200, task_public(t))
            return

        if re.match(r"^/api/items/[^/]+/mark$", path):
            item_id = path.split("/")[3]
            marked = bool(body.get("marked", True))
            with store_lock:
                rec = items_by_id.get(item_id)
                if not rec:
                    self._json(404, {"error": "Item not found"})
                    return
                rec["marked"] = marked
                rec["marked_at"] = time.time() if marked else None
                _save_items_unlocked()
                self._json(200, item_public(rec))
            return

        self._json(404, {"error": f"Not found: {path}"})

    def do_DELETE(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if re.match(r"^/api/tasks/\d+$", path):
            tid = int(path.split("/")[3])
            with runtime_lock:
                is_running = runtime_state["running"]
            with store_lock:
                target = next((x for x in tasks_mem if int(x["id"]) == tid), None)
                if not target:
                    self._json(404, {"error": "任务不存在"})
                    return
                if len(tasks_mem) <= 1:
                    self._json(400, {"error": "至少保留一个任务"})
                    return
                was_active = bool(target.get("active"))
                if was_active and is_running:
                    self._json(400, {"error": "任务正在运行中，请先暂停或切换其他任务后再删除"})
                    return
                tasks_mem[:] = [x for x in tasks_mem if int(x["id"]) != tid]
                if was_active and tasks_mem:
                    max(tasks_mem, key=lambda x: int(x["id"]))["active"] = True
                _save_tasks_unlocked()
            self._json(200, {"ok": True, "deleted_id": tid})
            return
        self._json(404, {"error": f"Not found: {path}"})


if __name__ == "__main__":
    init_store()
    # Clean up stale temp tars left by any interrupted previous run
    try:
        for fn in os.listdir(SHARDS_TMP_DIR):
            if fn.endswith(".tar"):
                try:
                    os.remove(os.path.join(SHARDS_TMP_DIR, fn))
                except Exception:
                    pass
    except Exception:
        pass
    cfg = load_config()
    threading.Thread(target=archiver_loop, daemon=True).start()
    if cfg["worker"].get("running", False):
        start_workers()
    print(f"[sdxl-feed] listening on {LISTEN_HOST}:{LISTEN_PORT} | SDXL_API={SDXL_API}", flush=True)
    srv = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), FeedHandler)
    srv.serve_forever()
