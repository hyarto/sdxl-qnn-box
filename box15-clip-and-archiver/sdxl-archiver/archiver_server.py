#!/usr/bin/env python3
"""
Box .15 Offloaded WebP q=95 Compressor & HuggingFace WebDataset Archiver (sdxl-archiver.service on :18095).
- Pure Python 3.10 stdlib + standalone NEON img2webp + hf_uploader.py.
- Polls Box .16 (/api/internal/pending_pngs), downloads lossless PNGs over gigabit LAN,
  encodes WebP q=95 (~200 KB/img, ~10x smaller than PNG), notifies .16 (/api/internal/png_offloaded)
  so .16 immediately frees its local png_staging/.
- Batches staged WebP q=95 images into standard HuggingFace WebDataset .tar shards
  (<stem>.webp + <stem>.txt + <stem>.json, NO standalone metadata.jsonl), uploads via HF LFS multipart,
  reports back to .16 (/api/internal/shard_committed), and cleans up staged WebPs.
"""
import io
import json
import os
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import hf_uploader

LISTEN_HOST = os.environ.get("ARCHIVER_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("ARCHIVER_PORT", "18095"))

BASE_DIR = "/data/sdxl_archiver"
DATA_DIR = os.path.join(BASE_DIR, "data")
STAGING_DIR = os.path.join(BASE_DIR, "staging")
SHARDS_TMP_DIR = os.path.join(BASE_DIR, "shards_tmp")
IMG2WEBP_BIN = os.path.join(BASE_DIR, "bin", "img2webp")
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
STAGED_PATH = os.path.join(DATA_DIR, "staged.json")

for d in (DATA_DIR, STAGING_DIR, SHARDS_TMP_DIR):
    os.makedirs(d, exist_ok=True)

DEFAULT_CONFIG = {
    "source_url": "http://192.168.124.16:18090",
    "webp_quality": 95,
    "poll_interval_s": 3.0,
    "hf": {
        "token": "",
        "repo_id": "",
        "lyra_repo_id": "kelinslovk/lyra-salon-archive",
        "endpoint": "https://huggingface.co",
        "shard_min_images": 500,
        "shard_max_mb": 250,
        "local_staging_max_gb": 15.0,
        "enabled": True,
    },
}

config_lock = threading.Lock()
store_lock = threading.Lock()
runtime_lock = threading.Lock()
upload_event = threading.Event()

staged_mem: list[dict] = []
staged_by_id: dict[str, dict] = {}

runtime_state = {
    "archiving": False,
    "last_error": None,
    "last_archive_error": None,
    "last_archive_fail_ts": 0.0,
    "total_compressed": 0,
    "total_uploaded_shards": 0,
    "total_uploaded_imgs": 0,
    "last_pull_ts": None,
    "last_upload_ts": None,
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


def _save_staged_unlocked():
    atomic_write_json(STAGED_PATH, staged_mem)


def init_store():
    global staged_mem, staged_by_id
    with store_lock:
        staged_mem = []
        staged_by_id = {}
        if os.path.isfile(STAGED_PATH):
            try:
                raw = json.load(open(STAGED_PATH, "r", encoding="utf-8"))
                if isinstance(raw, list):
                    for it in raw:
                        rel = it.get("webp_relpath") or ""
                        if rel and os.path.isfile(os.path.join(BASE_DIR, rel)):
                            staged_mem.append(it)
                            staged_by_id[str(it["id"])] = it
            except Exception as e:
                print(f"[sdxl-archiver] load staged.json err: {e}", flush=True)
        staged_mem.sort(key=lambda x: int(x.get("seq") or 0))
        _save_staged_unlocked()
    print(f"[sdxl-archiver] loaded {len(staged_mem)} staged WebP95 items", flush=True)


def _http_json(url: str, method: str = "GET", body=None, timeout: float = 15.0):
    data = None
    hdrs = {"User-Agent": "sdxl-archiver/1.0"}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _download_file(url: str, dst_path: str, timeout: float = 30.0):
    req = urllib.request.Request(url, headers={"User-Agent": "sdxl-archiver/1.0"}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dst_path, "wb") as f:
        shutil.copyfileobj(r, f, length=65536)


def _encode_webp(png_path: str, webp_path: str, quality: int = 95) -> int:
    r = subprocess.run(
        [IMG2WEBP_BIN, png_path, webp_path, str(quality)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if r.returncode != 0 or not os.path.isfile(webp_path):
        raise RuntimeError(f"img2webp failed rc={r.returncode}: {r.stderr.strip()[:200]}")
    return os.path.getsize(webp_path)


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", (s or "task").lower()).strip("_")[:28] or "task"


def _prune_staging_if_needed(max_gb: float):
    max_bytes = int(max_gb * (1024 ** 3))
    with store_lock:
        total = sum(int(it.get("webp_bytes") or 0) for it in staged_mem)
        if total <= max_bytes:
            return
        removed = 0
        kept = []
        for it in staged_mem:
            if total > max_bytes:
                p = os.path.join(BASE_DIR, it.get("webp_relpath") or "")
                try:
                    if os.path.isfile(p):
                        os.remove(p)
                except Exception:
                    pass
                total -= int(it.get("webp_bytes") or 0)
                staged_by_id.pop(str(it["id"]), None)
                removed += 1
            else:
                kept.append(it)
        if removed:
            staged_mem[:] = kept
            _save_staged_unlocked()
            print(f"[sdxl-archiver] staging cap hit: purged {removed} oldest WebP95s", flush=True)


def _notify_source_offloaded(source_url: str, ids: list[str]):
    if not ids:
        return
    try:
        _http_json(f"{source_url}/api/internal/png_offloaded", method="POST", body={"ids": ids}, timeout=15.0)
    except Exception as e:
        print(f"[sdxl-archiver] notify png_offloaded err ({len(ids)} ids): {e}", flush=True)


def pull_and_compress_loop():
    print("[sdxl-archiver] pull_and_compress_loop started", flush=True)
    while True:
        cfg = load_config()
        source_url = (cfg.get("source_url") or "http://192.168.124.16:18090").rstrip("/")
        quality = max(50, min(100, int(cfg.get("webp_quality", 95))))
        poll_s = max(0.5, float(cfg.get("poll_interval_s", 3.0)))
        got_full_batch = False
        try:
            resp = _http_json(f"{source_url}/api/internal/pending_pngs?limit=16", method="GET", timeout=10.0)
            items = resp.get("items") or []
            got_full_batch = len(items) >= 16
            offloaded_ids = []
            newly_staged = 0

            for it in items:
                iid = str(it.get("id") or "")
                if not iid:
                    continue
                with store_lock:
                    already = iid in staged_by_id
                if already:
                    offloaded_ids.append(iid)
                    continue

                png_url = it.get("png_url") or ""
                if not png_url:
                    continue
                full_url = png_url if png_url.startswith("http") else (source_url + png_url)
                seq = int(it.get("seq") or 0)
                stem = f"{seq:08d}_{iid}"
                tmp_png = os.path.join(SHARDS_TMP_DIR, f"in_{stem}.png")
                tmp_webp = os.path.join(SHARDS_TMP_DIR, f"out_{stem}.webp")
                webp_rel = os.path.join("staging", f"{stem}.webp")
                webp_dst = os.path.join(BASE_DIR, webp_rel)

                try:
                    t0 = time.time()
                    _download_file(full_url, tmp_png, timeout=30.0)
                    png_sz = os.path.getsize(tmp_png)
                    webp_sz = _encode_webp(tmp_png, tmp_webp, quality=quality)
                    os.replace(tmp_webp, webp_dst)
                    dt_ms = (time.time() - t0) * 1000.0
                    rec = {
                        "id": iid,
                        "seq": seq,
                        "task_id": int(it.get("task_id") or 0),
                        "task_name": str(it.get("task_name") or "feed"),
                        "prompt": str(it.get("prompt") or "").strip(),
                        "attrs": it.get("attrs") or {},
                        "aspect_ratio": str(it.get("aspect_ratio") or ""),
                        "width": int(it.get("width") or 0),
                        "height": int(it.get("height") or 0),
                        "seed": int(it.get("seed") or 0),
                        "model": str(it.get("model") or ""),
                        "created_at": float(it.get("created_at") or time.time()),
                        "webp_relpath": webp_rel,
                        "webp_bytes": webp_sz,
                        "orig_png_bytes": png_sz,
                        "critic": it.get("critic") if isinstance(it.get("critic"), dict) else None,
                    }
                    with store_lock:
                        if iid not in staged_by_id:
                            staged_mem.append(rec)
                            staged_by_id[iid] = rec
                            _save_staged_unlocked()
                    with runtime_lock:
                        runtime_state["total_compressed"] += 1
                        runtime_state["last_pull_ts"] = time.time()
                        runtime_state["last_error"] = None
                    offloaded_ids.append(iid)
                    newly_staged += 1
                    if newly_staged == 1 or runtime_state["total_compressed"] % 20 == 0:
                        print(
                            f"[sdxl-archiver] #{seq} png={png_sz/1024:.0f}KB -> webp{quality}={webp_sz/1024:.1f}KB ({dt_ms:.0f}ms)",
                            flush=True,
                        )
                    if len(offloaded_ids) >= 4:
                        _notify_source_offloaded(source_url, offloaded_ids)
                        offloaded_ids = []
                except Exception as e:
                    print(f"[sdxl-archiver] pull/compress #{seq} err: {e}", flush=True)
                    with runtime_lock:
                        runtime_state["last_error"] = str(e)
                finally:
                    for p in (tmp_png, tmp_webp):
                        if os.path.exists(p):
                            try:
                                os.remove(p)
                            except Exception:
                                pass

            if offloaded_ids:
                _notify_source_offloaded(source_url, offloaded_ids)
            if newly_staged > 0:
                upload_event.set()
        except Exception as e:
            with runtime_lock:
                runtime_state["last_error"] = f"poll: {e}"
            time.sleep(5.0)
            continue

        if not got_full_batch:
            time.sleep(poll_s)


def run_upload_cycle(force: bool = False) -> dict:
    cfg = load_config()
    hf = cfg["hf"]
    source_url = (cfg.get("source_url") or "http://192.168.124.16:18090").rstrip("/")
    quality = int(cfg.get("webp_quality", 95))
    max_gb = float(hf.get("local_staging_max_gb", 15.0))

    if not (hf.get("enabled") and hf.get("token") and hf.get("repo_id")):
        _prune_staging_if_needed(max_gb)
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
            all_staged = [json.loads(json.dumps(it)) for it in staged_mem]
        if not all_staged:
            return {"ok": True, "skipped": True, "reason": "No staged WebP95 images"}

        min_imgs = int(hf.get("shard_min_images", 500))
        max_mb_bytes = int(float(hf.get("shard_max_mb", 250)) * 1024 * 1024)
        lyra_repo = (hf.get("lyra_repo_id") or "").strip()

        # Route Lyra portrait tasks to dedicated Lyra Salon archive repo (portraits/), others to main repo (shards/)
        buckets: dict[tuple[str, str], list[dict]] = {}
        for it in all_staged:
            tname_low = str(it.get("task_name") or "").lower()
            if lyra_repo and "lyra" in tname_low:
                key = (lyra_repo, "portraits")
            else:
                key = (hf["repo_id"], "shards")
            buckets.setdefault(key, []).append(it)

        chosen_key = None
        chosen_list = None
        for key, items_list in buckets.items():
            b_bytes = sum(int(it.get("webp_bytes") or 0) for it in items_list)
            if force or len(items_list) >= min_imgs or b_bytes >= max_mb_bytes:
                chosen_key = key
                chosen_list = items_list
                break

        if not chosen_list:
            all_total_bytes = sum(int(it.get("webp_bytes") or 0) for it in all_staged)
            _prune_staging_if_needed(max_gb)
            return {
                "ok": True,
                "skipped": True,
                "reason": f"Staged {len(all_staged)} imgs / {all_total_bytes/1048576:.1f} MiB below threshold ({min_imgs} imgs / {max_mb_bytes/1048576:.0f} MiB)",
            }

        target_repo, repo_prefix = chosen_key
        batch = []
        batch_bytes = 0
        for it in chosen_list:
            sz = int(it.get("webp_bytes") or 0)
            if batch and (batch_bytes + sz > max_mb_bytes or len(batch) >= 2000):
                break
            batch.append(it)
            batch_bytes += sz

        seq0, seq1 = int(batch[0]["seq"]), int(batch[-1]["seq"])
        t_id = int(batch[0].get("task_id") or 0)
        t_name = batch[0].get("task_name") or "feed"
        ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        shard_name = f"{_slug(t_name)}_{ts}_{seq0:08d}-{seq1:08d}_scored_webp{quality}.tar"
        repo_path = f"{repo_prefix}/{shard_name}"
        tar_path = os.path.join(SHARDS_TMP_DIR, shard_name)

        valid = []
        with tarfile.open(tar_path, "w") as tf:
            mtime = int(time.time())
            for it in batch:
                webp_full = os.path.join(BASE_DIR, it["webp_relpath"])
                if not os.path.isfile(webp_full):
                    continue
                stem = f"{int(it['seq']):08d}_{it['id']}"
                member = f"{stem}.webp"
                prompt_text = str(it.get("prompt") or "").strip()
                tf.add(webp_full, arcname=member)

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
                    "critic_grade": str((it.get("critic") or {}).get("grade") or ""),
                    "critic_keep_score": round(float(it["critic"]["keep_score"]), 4) if isinstance(it.get("critic"), dict) and it["critic"].get("keep_score") is not None else None,
                    "critic_fused_c": round(float(it["critic"]["fused_c"]), 4) if isinstance(it.get("critic"), dict) and it["critic"].get("fused_c") is not None else None,
                    "critic_anat_a": round(float(it["critic"]["p_anat_a"]), 4) if isinstance(it.get("critic"), dict) and it["critic"].get("p_anat_a") is not None else None,
                    "critic_anat_b": round(float(it["critic"]["p_anat_b"]), 4) if isinstance(it.get("critic"), dict) and it["critic"].get("p_anat_b") is not None else None,
                    "critic_anat_c": round(float(it["critic"]["p_anat_c"]), 4) if isinstance(it.get("critic"), dict) and it["critic"].get("p_anat_c") is not None else None,
                    "critic_aes_a": round(float(it["critic"]["p_aes_a"]), 4) if isinstance(it.get("critic"), dict) and it["critic"].get("p_aes_a") is not None else None,
                    "critic_sho3": round(float(it["critic"]["p_sho3"]), 4) if isinstance(it.get("critic"), dict) and it["critic"].get("p_sho3") is not None else None,
                    "critic_leg3": round(float(it["critic"]["p_leg3"]), 4) if isinstance(it.get("critic"), dict) and it["critic"].get("p_leg3") is not None else None,
                }
                meta_bytes = json.dumps(meta_obj, ensure_ascii=False).encode("utf-8")
                ti_json = tarfile.TarInfo(f"{stem}.json")
                ti_json.size = len(meta_bytes)
                ti_json.mtime = mtime
                tf.addfile(ti_json, io.BytesIO(meta_bytes))

                valid.append((str(it["id"]), it["webp_relpath"], member))

        if not valid:
            return {"ok": True, "skipped": True, "reason": "No existing staged WebP files on disk"}

        tar_sz = os.path.getsize(tar_path)
        print(f"[sdxl-archiver] uploading {target_repo}/{repo_path} ({len(valid)} WebP{quality} imgs, {tar_sz/1048576:.1f} MiB)...", flush=True)
        res = hf_uploader.upload_tar_shard(
            token=hf["token"],
            repo_id=target_repo,
            local_tar_path=tar_path,
            repo_path=repo_path,
            endpoint=hf.get("endpoint", "https://huggingface.co"),
            commit_message=f"Add {shard_name} ({len(valid)} WebP q={quality} images)",
        )

        # Report commit back to .16 (with retries)
        commit_payload = {
            "task_id": t_id,
            "shard_name": repo_path,
            "tar_bytes": tar_sz,
            "hf_repo": target_repo,
            "items": [{"id": iid, "member": member} for iid, _, member in valid],
        }
        for attempt in range(3):
            try:
                _http_json(f"{source_url}/api/internal/shard_committed", method="POST", body=commit_payload, timeout=20.0)
                break
            except Exception as ce:
                print(f"[sdxl-archiver] notify shard_committed attempt {attempt+1} err: {ce}", flush=True)
                time.sleep(2.0)

        done_ids = {iid for iid, _, _ in valid}
        with store_lock:
            staged_mem[:] = [it for it in staged_mem if str(it["id"]) not in done_ids]
            for iid in done_ids:
                staged_by_id.pop(iid, None)
            _save_staged_unlocked()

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
            runtime_state["total_uploaded_shards"] += 1
            runtime_state["total_uploaded_imgs"] += len(valid)
            runtime_state["last_upload_ts"] = time.time()

        print(f"[sdxl-archiver] committed {repo_path} ({len(valid)} imgs, {tar_sz/1048576:.1f} MiB)", flush=True)
        return {"ok": True, "shard": repo_path, "count": len(valid), "tar_bytes": tar_sz, "hf": res}
    except Exception as e:
        err = str(e)
        print(f"[sdxl-archiver] upload error: {err}\n{traceback.format_exc()}", flush=True)
        with runtime_lock:
            runtime_state["last_archive_error"] = err
            runtime_state["last_archive_fail_ts"] = time.time()
        try:
            _http_json(
                f"{source_url}/api/internal/shard_error",
                method="POST",
                body={"error": err[:500], "hf_repo": hf.get("repo_id", "")},
                timeout=10.0,
            )
        except Exception:
            pass
        _prune_staging_if_needed(max_gb)
        return {"ok": False, "error": err}
    finally:
        if tar_path and os.path.exists(tar_path):
            try:
                os.remove(tar_path)
            except Exception:
                pass
        with runtime_lock:
            runtime_state["archiving"] = False


def upload_loop():
    while True:
        upload_event.wait(timeout=15.0)
        upload_event.clear()
        while True:
            res = run_upload_cycle(force=False)
            if res.get("ok") and not res.get("skipped"):
                time.sleep(1.0)
                continue
            break


def _mem_available_mb() -> int:
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return -1


def get_status() -> dict:
    cfg = load_config()
    with store_lock:
        cnt = len(staged_mem)
        sz = sum(int(it.get("webp_bytes") or 0) for it in staged_mem)
    with runtime_lock:
        rt = dict(runtime_state)
    u = shutil.disk_usage("/data")
    g = 1024.0 ** 3
    return {
        "ok": True,
        "node": "192.168.124.15:18095",
        "webp_quality": int(cfg.get("webp_quality", 95)),
        "staged_count": cnt,
        "staged_bytes": sz,
        "shard_min_images": int(cfg["hf"].get("shard_min_images", 500)),
        "shard_max_mb": int(cfg["hf"].get("shard_max_mb", 250)),
        "hf_repo_id": cfg["hf"].get("repo_id", ""),
        "lyra_repo_id": cfg["hf"].get("lyra_repo_id", ""),
        "hf_enabled": bool(cfg["hf"].get("enabled", True)),
        "disk_free_gb": round(u.free / g, 1),
        "mem_available_mb": _mem_available_mb(),
        **rt,
    }


class ArchiverHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _json(self, code: int, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        clen = int(self.headers.get("Content-Length", "0"))
        if clen <= 0:
            return {}
        return json.loads(self.rfile.read(clen).decode("utf-8"))

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ("/api/ping", "/api/status", "/health"):
            self._json(200, get_status())
            return
        self._json(404, {"error": f"Not found: {path}"})

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/api/flush":
            res = run_upload_cycle(force=True)
            self._json(200 if res.get("ok") else 400, res)
            return
        self._json(404, {"error": f"Not found: {path}"})

    def do_PUT(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/api/config":
            try:
                body = self._read_json()
            except Exception as e:
                self._json(400, {"error": str(e)})
                return
            cur = load_config()
            if "webp_quality" in body:
                cur["webp_quality"] = max(50, min(100, int(body["webp_quality"])))
            if "source_url" in body:
                cur["source_url"] = str(body["source_url"]).strip()
            if isinstance(body.get("hf"), dict):
                hf = body["hf"]
                for k in ("repo_id", "lyra_repo_id", "endpoint"):
                    if k in hf:
                        cur["hf"][k] = str(hf[k]).strip()
                if "token" in hf and str(hf["token"]).strip() and "***" not in str(hf["token"]):
                    cur["hf"]["token"] = str(hf["token"]).strip()
                if "shard_min_images" in hf:
                    cur["hf"]["shard_min_images"] = max(1, int(hf["shard_min_images"]))
                if "shard_max_mb" in hf:
                    cur["hf"]["shard_max_mb"] = max(10, int(hf["shard_max_mb"]))
                if "local_staging_max_gb" in hf:
                    cur["hf"]["local_staging_max_gb"] = max(1.0, float(hf["local_staging_max_gb"]))
                if "enabled" in hf:
                    cur["hf"]["enabled"] = bool(hf["enabled"])
            save_config(cur)
            self._json(200, {"ok": True, "status": get_status()})
            return
        self._json(404, {"error": f"Not found: {path}"})


if __name__ == "__main__":
    # Clean stale temp files on startup
    try:
        for fn in os.listdir(SHARDS_TMP_DIR):
            p = os.path.join(SHARDS_TMP_DIR, fn)
            if os.path.isfile(p):
                try:
                    os.remove(p)
                except Exception:
                    pass
    except Exception:
        pass
    init_store()
    threading.Thread(target=pull_and_compress_loop, daemon=True).start()
    threading.Thread(target=upload_loop, daemon=True).start()
    print(f"[sdxl-archiver] listening on {LISTEN_HOST}:{LISTEN_PORT}", flush=True)
    srv = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), ArchiverHandler)
    srv.serve_forever()
