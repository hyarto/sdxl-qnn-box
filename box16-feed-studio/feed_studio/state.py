"""Shared configuration, paths, locks, persistence, and core helpers."""
import json
import os
import subprocess
import threading
import time
import urllib.request
from collections import deque

import feed_db

LISTEN_HOST = os.environ.get("FEED_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("FEED_PORT", "18090"))

SDXL_API = os.environ.get("SDXL_API", "http://127.0.0.1:18080")
TE_BATCH_API = os.environ.get("TE_BATCH_API", "http://127.0.0.1:18082").rstrip("/")
GPU22_API = os.environ.get("GPU22_API", "http://192.168.124.22:18210").rstrip("/")
GPU22_BATCH = int(os.environ.get("GPU22_BATCH", "8"))
GPU22_WIDTH = int(os.environ.get("GPU22_WIDTH", "544"))
GPU22_HEIGHT = int(os.environ.get("GPU22_HEIGHT", "960"))
GPU22_STEPS = int(os.environ.get("GPU22_STEPS", "8"))
GPU22_PREQUEUE = int(os.environ.get("GPU22_PREQUEUE", "2"))

BASE_DIR = os.environ.get("FEED_BASE_DIR", "/data/sdxl_feed")
DATA_DIR = os.path.join(BASE_DIR, "data")
PRODUCT_DIR = os.path.join(BASE_DIR, "product")
PNG_DIR = os.path.join(BASE_DIR, "png_staging")
SHARDS_TMP_DIR = os.path.join(BASE_DIR, "shards_tmp")
STORIES_DIR = os.path.join(BASE_DIR, "stories")
IMG2WEBP_BIN = os.path.join(BASE_DIR, "bin", "img2webp")
IMG2JPG_BIN = os.path.join(BASE_DIR, "bin", "img2jpg")
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
CONSOLE_HTML_PATH = os.path.join(BASE_DIR, "feed_console.html")
STORY_HTML_PATH = os.path.join(BASE_DIR, "story_theater.html")
APK_PATH = os.path.join(BASE_DIR, "animit-remote.apk")

TASKS_PATH = os.path.join(DATA_DIR, "tasks.json")
ITEMS_PATH = os.path.join(DATA_DIR, "items.json")
DB_PATH = os.path.join(DATA_DIR, "feed.sqlite3")
SHARDS_PATH = os.path.join(DATA_DIR, "shards.json")
STORIES_PATH = os.path.join(DATA_DIR, "stories.json")

FEED_MODELS = (
    "qwen_image_2_1_turbo_5step_512x896",
    "qwen_image_2_1_turbo_4step_512x896",
    "qwen_image_2_1_turbo_6step_512x896",
    "qwen_image_2_1_turbo_5step_768x1344",
)
FIXED_ASPECT_RATIO = "9:16"


def normalize_feed_model(m: str) -> str:
    ms = str(m or "").strip()
    return ms if ms in FEED_MODELS else "qwen_image_2_1_turbo_5step_512x896"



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
    "product": {"max_bytes": 16 * 1024 * 1024 * 1024, "webp_quality": 82},
    "worker": {"running": False, "concurrency": 2, "cooldown_s": 0.1},
    "critic": {
        "enabled": True,
        "endpoint": "http://192.168.124.9:18080/v1/chat/completions",
        "reject_fused_c": 0.175,
        "reject_aes_a": 0.15,
        "keeper_min_score": 0.50,
        "feed_only_keepers": True,
        "auto_drop_reject": True,
        "skip_hf_reject": True,
        "hold_until_scored": True,
        "cooldown_s": 0.25,
    },
    "preference": {
        "enabled": False,
        "explore_ratio": 0.20,
        "strength": 1.5,
    },
    "sr": {
        "enabled": True,
        "endpoint": "http://192.168.124.18:18085/upscale?format=png",
        "max_queue": 8,
        "timeout_s": 60.0,
    },
    "story": {
        "llm_base_url": "",
        "llm_api_key": "",
        "llm_model": "",
        "min_llm_interval_s": 16.0,
        "default_panels": 4,
        "sr_priority": True,
        "webp_quality": 90,
        "max_episodes": 120,
        "tts_enabled": True,
        "tts_url": "http://192.168.124.15:18090",
        "tts_voice": "lyra",
        "tts_language": "english",
        "tts_temperature": 0.85,
        "local_raw_keep": 25,
        "hf_archive_enabled": True,
        "hf_repo_id": "kelinslovk/lyra-salon-archive",
        "hf_token": "",
    },
}

DEMO_TASK = {
    "name": "Fashion Legwear Demo",
    "seed_theme": "editorial street fashion legs & footwear",
    "prompt_prefix": "photorealistic editorial street fashion photograph, natural daylight, sharp focus, 50mm lens",
    "prompt_suffix": "high detail fabric texture, natural skin tone, realistic shadows, film color grading",
    "negative_prompt": "",
    "aspect_ratios": [FIXED_ASPECT_RATIO],
    "model": "qwen_image_2_1_turbo_5step_512x896",
    "steps": 5,
    "cfg": 1.0,
    "scheduler": "euler",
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

config_lock = threading.Lock()
store_lock = threading.Lock()
runtime_lock = threading.Lock()
archive_event = threading.Event()
critic_event = threading.Event()
worker_stop_event = threading.Event()
gpu22_drain_event = threading.Event()
gpu22_pending_lock = threading.Lock()
gpu22_pending_jobs = deque()

tasks_mem: list[dict] = []
items_db: feed_db.FeedDB | None = None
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
    "gen_times": deque(maxlen=300),
    "session_generated": 0,
    "archiving": False,
}

sr_times = deque(maxlen=300)

sr_state = {
    "enabled": True,
    "queue_len": 0,
    "priority_queue_len": 0,
    "max_queue": 8,
    "enqueued": 0,
    "completed": 0,
    "priority_completed": 0,
    "dropped_random": 0,
    "bypassed_raw": 0,
    "errors": 0,
    "last_sr_ms": 0.0,
    "last_npu_ms": "",
    "last_out_size": "",
    "last_temp_c": "",
    "last_ok_ts": 0.0,
    "last_error": None,
}

gpu22_state = {
    "enabled": True,
    "active": False,
    "loaded": False,
    "reachable": False,
    "draining": False,
    "prequeue_target": GPU22_PREQUEUE,
    "in_flight_batches": 0,
    "session_generated": 0,
    "last_batch_s": 0.0,
    "last_s_per_img": 0.0,
    "last_te_s": 0.0,
    "last_ok_ts": 0.0,
    "last_error": None,
}

critic_state = {
    "online": None,
    "last_ok_ts": 0.0,
    "last_fail_ts": 0.0,
    "last_error": None,
    "last_scored_seq": 0,
    "last_latency_ms": 0.0,
    "session_scored": 0,
    "session_rejected": 0,
    "session_keepers": 0,
}


def ensure_dirs():
    for d in (DATA_DIR, PRODUCT_DIR, PNG_DIR, SHARDS_TMP_DIR, STORIES_DIR):
        os.makedirs(d, exist_ok=True)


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
    sc = pub.setdefault("story", {})
    raw_story = cfg.get("story") or {}
    sc["has_llm_api_key"] = bool(raw_story.get("llm_api_key"))
    sc["llm_api_key"] = mask_secret(raw_story.get("llm_api_key", ""))
    sc["has_hf_token"] = bool(raw_story.get("hf_token"))
    sc["hf_token"] = mask_secret(raw_story.get("hf_token", ""))
    return pub


def calc_combos(dims: list) -> int:
    if not dims:
        return 0
    c = 1
    for d in dims:
        vals = d.get("values") or []
        if vals:
            c *= len(vals)
    return c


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


def task_public(t: dict) -> dict:
    out = dict(t)
    dims = t.get("dimensions") or []
    out["model"] = normalize_feed_model(t.get("model"))
    out["aspect_ratios"] = [FIXED_ASPECT_RATIO]
    out["total_combinations"] = calc_combos(dims)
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
        "critic_status": it.get("critic_status", "unscored"),
        "critic_rejected": bool(it.get("critic_rejected", False)),
        "critic": it.get("critic"),
    }


def save_tasks_unlocked():
    atomic_write_json(TASKS_PATH, tasks_mem)


def save_shards_unlocked():
    atomic_write_json(SHARDS_PATH, shards_mem)


def alloc_seq_unlocked() -> int:
    global next_item_seq
    s = next_item_seq
    next_item_seq += 1
    return s


def alloc_task_id_unlocked() -> int:
    global next_task_id
    tid = next_task_id
    next_task_id += 1
    return tid


def alloc_shard_id_unlocked() -> int:
    global next_shard_id
    sid = next_shard_id
    next_shard_id += 1
    return sid


def init_store():
    global tasks_mem, items_db, shards_mem, next_task_id, next_item_seq, next_shard_id
    ensure_dirs()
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
            save_tasks_unlocked()
        next_task_id = max((int(t.get("id", 0)) for t in tasks_mem), default=0) + 1

        items_db = feed_db.FeedDB(DB_PATH)
        if items_db.count_items() == 0 and os.path.isfile(ITEMS_PATH):
            n_mig = items_db.migrate_from_json(ITEMS_PATH)
            if n_mig > 0:
                bak = ITEMS_PATH + ".bak_migrated"
                try:
                    os.replace(ITEMS_PATH, bak)
                except Exception:
                    pass
        next_item_seq = items_db.next_seq()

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


def remote_json(url: str, method: str = "GET", body=None, timeout: float = 3.0):
    data = None
    hdrs = {"User-Agent": "sdxl-feed/1.0"}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def encode_webp(png_path: str, webp_path: str, quality: int = 82) -> int:
    r = subprocess.run([IMG2WEBP_BIN, png_path, webp_path, str(int(quality))], capture_output=True, text=True, timeout=30)
    if r.returncode != 0 or not os.path.isfile(webp_path):
        raise RuntimeError(f"img2webp failed rc={r.returncode}: {r.stderr.strip()}")
    return os.path.getsize(webp_path)


def encode_mp3(wav_path: str, mp3_path: str, bitrate_kbps: int = 96) -> int:
    """Encode 24 kHz mono WAV to compact MP3 using GStreamer LAME on Box .16 (pure stdlib)."""
    r = subprocess.run(
        [
            "gst-launch-1.0", "-q",
            "filesrc", f"location={wav_path}", "!",
            "wavparse", "!", "audioconvert", "!",
            "lamemp3enc", "target=bitrate", f"bitrate={int(bitrate_kbps)}", "cbr=false", "!",
            "filesink", f"location={mp3_path}",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if r.returncode != 0 or not os.path.isfile(mp3_path) or os.path.getsize(mp3_path) < 128:
        raise RuntimeError(f"gst lamemp3enc failed rc={r.returncode}: {r.stderr.strip()[:200]}")
    return os.path.getsize(mp3_path)


def enforce_product_ring_buffer(max_bytes: int):
    pruned, total, to_remove = items_db.enforce_product_ring_buffer(max_bytes)
    for wp in to_remove:
        p = os.path.join(BASE_DIR, wp)
        try:
            if os.path.isfile(p):
                os.remove(p)
        except Exception:
            pass
    if pruned:
        print(f"[sdxl-feed] ring buffer pruned {pruned} old WebPs (now {total/1048576:.1f} MiB)", flush=True)


def prune_png_staging_if_needed(max_gb: float):
    max_bytes = int(max_gb * (1024 ** 3))
    purged, to_remove = items_db.prune_png_staging_if_needed(max_bytes)
    for rel in to_remove:
        p = os.path.join(BASE_DIR, rel)
        try:
            if os.path.isfile(p):
                os.remove(p)
        except Exception:
            pass
    if purged:
        print(f"[sdxl-feed] png_staging cap hit: purged {purged} oldest PNGs", flush=True)
