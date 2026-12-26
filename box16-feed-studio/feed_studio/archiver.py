"""HuggingFace WebDataset shard archiver (local upload + remote Box .15 delegation)."""
import io
import json
import os
import re
import tarfile
import time
import traceback

import hf_uploader
from . import state


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", (s or "task").lower()).strip("_")[:28] or "task"


def run_archive_cycle(force: bool = False) -> dict:
    cfg = state.load_config()
    hf = cfg["hf"]
    max_gb = float(hf.get("local_png_max_gb", 10.0))
    remote_url = (hf.get("remote_archiver_url") or "").strip().rstrip("/")

    if remote_url:
        if force:
            try:
                return state.remote_json(f"{remote_url}/api/flush", method="POST", body={}, timeout=600.0)
            except Exception as e:
                return {"ok": False, "error": f"Remote archiver flush failed: {e}"}
        state.prune_png_staging_if_needed(max_gb)
        return {"ok": True, "skipped": True, "reason": f"Delegated to remote archiver {remote_url}"}

    if not (hf.get("enabled") and hf.get("token") and hf.get("repo_id")):
        state.prune_png_staging_if_needed(max_gb)
        return {"ok": False, "skipped": True, "reason": "HF token or repo_id not configured"}

    with state.runtime_lock:
        if state.runtime_state["archiving"]:
            return {"ok": False, "skipped": True, "reason": "Archive already running"}
        if not force and (time.time() - float(state.runtime_state.get("last_archive_fail_ts") or 0.0)) < 120.0:
            return {"ok": False, "skipped": True, "reason": "Archive backoff after recent error"}
        state.runtime_state["archiving"] = True

    tar_path = None
    try:
        all_pending = state.items_db.list_pending_pngs(limit=2000)
        with state.store_lock:
            task_names = {t["id"]: t["name"] for t in state.tasks_mem}

        if not all_pending:
            return {"ok": True, "skipped": True, "reason": "No pending PNGs"}

        all_total_bytes = sum(int(it.get("png_bytes") or 0) for it in all_pending)
        min_imgs = int(hf.get("shard_min_images", 100))
        max_mb_bytes = int(float(hf.get("shard_max_mb", 300)) * 1024 * 1024)
        if not force and len(all_pending) < min_imgs and all_total_bytes < max_mb_bytes:
            state.prune_png_staging_if_needed(max_gb)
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
        tar_path = os.path.join(state.SHARDS_TMP_DIR, shard_name)

        valid = []
        with tarfile.open(tar_path, "w") as tf:
            mtime = int(time.time())
            for it in pending:
                png_full = os.path.join(state.BASE_DIR, it["png_relpath"])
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

                cr = it.get("critic") if isinstance(it.get("critic"), dict) else {}
                def _cf(k):
                    v = cr.get(k)
                    return round(float(v), 4) if v is not None else None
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
                    "critic_grade": str(cr.get("grade") or ""),
                    "critic_keep_score": _cf("keep_score"),
                    "critic_fused_c": _cf("fused_c"),
                    "critic_anat_a": _cf("p_anat_a"),
                    "critic_anat_b": _cf("p_anat_b"),
                    "critic_anat_c": _cf("p_anat_c"),
                    "critic_aes_a": _cf("p_aes_a"),
                    "critic_sho3": _cf("p_sho3"),
                    "critic_leg3": _cf("p_leg3"),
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

        state.items_db.commit_shard_items(
            [{"id": iid, "member": member} for iid, _, member in valid],
            hf_repo=hf["repo_id"],
            shard_name=repo_path,
        )
        with state.store_lock:
            state.shards_mem.append({
                "id": state.alloc_shard_id_unlocked(), "task_id": t_id, "shard_name": repo_path,
                "item_count": len(valid), "tar_bytes": tar_sz, "hf_repo": hf["repo_id"],
                "status": "uploaded", "uploaded_at": time.time(), "error": "",
            })
            if len(state.shards_mem) > 200:
                del state.shards_mem[:-200]
            state.save_shards_unlocked()

        for _, rel, _ in valid:
            p = os.path.join(state.BASE_DIR, rel)
            try:
                if os.path.isfile(p):
                    os.remove(p)
            except Exception:
                pass

        with state.runtime_lock:
            state.runtime_state["last_archive_error"] = None
            state.runtime_state["last_archive_fail_ts"] = 0.0
        return {"ok": True, "shard": repo_path, "count": len(valid), "tar_bytes": tar_sz, "hf": res}
    except Exception as e:
        err = str(e)
        print(f"[sdxl-feed] archive error: {err}\n{traceback.format_exc()}", flush=True)
        with state.runtime_lock:
            state.runtime_state["last_archive_error"] = err
            state.runtime_state["last_archive_fail_ts"] = time.time()
        with state.store_lock:
            state.shards_mem.append({
                "id": state.alloc_shard_id_unlocked(), "task_id": None, "shard_name": "failed",
                "item_count": 0, "tar_bytes": 0, "hf_repo": hf.get("repo_id", ""),
                "status": "error", "uploaded_at": time.time(), "error": err[:500],
            })
            if len(state.shards_mem) > 200:
                del state.shards_mem[:-200]
            state.save_shards_unlocked()
        state.prune_png_staging_if_needed(max_gb)
        return {"ok": False, "error": err}
    finally:
        if tar_path and os.path.exists(tar_path):
            try:
                os.remove(tar_path)
            except Exception:
                pass
        with state.runtime_lock:
            state.runtime_state["archiving"] = False


def archiver_loop():
    while True:
        state.archive_event.wait(timeout=15.0)
        state.archive_event.clear()
        while True:
            res = run_archive_cycle(force=False)
            if res.get("ok") and not res.get("skipped"):
                time.sleep(1.0)
                continue
            break
