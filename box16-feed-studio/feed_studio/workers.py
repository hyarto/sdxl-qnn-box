"""Generation workers: local .16/.17 NPU workers and .22 GPU batched pre-queue producer/collector."""
import base64
import io
import json
import os
import random
import struct as _struct
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import uuid

sys.path.insert(0, "/data/qwen_image_21")
try:
    from te_guard import check_te_items_finite, clamp_prompt_for_te, heal_te_services
except ImportError:
    def check_te_items_finite(items): return True, "ok"
    def clamp_prompt_for_te(p, max_chars=640): return p
    def heal_te_services(reason, te_url=""): return False

from . import prompt_agent, sr_worker, state


def ensure_sdxl_model(target_model: str):
    if not target_model:
        return
    _, info = state.http_json(f"{state.SDXL_API}/api/models", timeout=5)
    if info.get("active_model") == target_model:
        return
    print(f"[sdxl-feed] switching .16 model {info.get('active_model')} -> {target_model}", flush=True)
    state.http_json(f"{state.SDXL_API}/api/models/switch", method="POST", body={"model": target_model}, timeout=90)


def _model_switch_guard(task_model: str, lock: threading.Lock, last_checked: list):
    if time.time() - last_checked[0] < 15.0:
        return
    with lock:
        if time.time() - last_checked[0] < 15.0:
            return
        ensure_sdxl_model(task_model)
        last_checked[0] = time.time()


def worker_loop(worker_idx: int, switch_lock: threading.Lock, last_checked: list):
    print(f"[sdxl-feed] worker-{worker_idx} started", flush=True)
    while not state.worker_stop_event.is_set():
        cfg = state.load_config()
        task = state.get_active_task()
        if not task:
            with state.runtime_lock:
                state.runtime_state["last_error"] = "No active task"
            time.sleep(2.0)
            continue
        try:
            task_model = state.normalize_feed_model(task.get("model"))
            _model_switch_guard(task_model, switch_lock, last_checked)
            prompt, attrs, _ = prompt_agent.sample_prompt(task)
            ar = state.FIXED_ASPECT_RATIO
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

            _, res = state.http_json(f"{state.SDXL_API}/v1/images/generations", method="POST", body=gen_body, timeout=240)
            if state.worker_stop_event.is_set():
                break

            png_raw = base64.b64decode(res["data"][0]["b64_json"])
            out_w = int(res.get("width", 1024))
            out_h = int(res.get("height", 1024))
            seed = int(res.get("seed", 0))
            model_used = str(res.get("model", task["model"]))

            if (cfg.get("sr") or {}).get("enabled", False):
                act = sr_worker.enqueue_or_random_drop({
                    "source": f"w{worker_idx}",
                    "png_raw": png_raw,
                    "task_id": task["id"],
                    "prompt": prompt,
                    "attrs": attrs,
                    "aspect_ratio": ar,
                    "width": out_w,
                    "height": out_h,
                    "seed": seed,
                    "model": model_used,
                })
                print(f"[sdxl-feed] w{worker_idx} raw {out_w}x{out_h} -> sr({act}) q={state.sr_state['queue_len']} raw={state.sr_state.get('bypassed_raw', 0)}", flush=True)
                continue

            item_id = uuid.uuid4().hex[:12]

            tmp_png = os.path.join(state.PNG_DIR, f".tmp_{item_id}.png")
            tmp_webp = os.path.join(state.PRODUCT_DIR, f".tmp_{item_id}.webp")
            with open(tmp_png, "wb") as f:
                f.write(png_raw)
            webp_sz = state.encode_webp(tmp_png, tmp_webp, quality=int(cfg["product"].get("webp_quality", 82)))

            with state.store_lock:
                seq = state.alloc_seq_unlocked()
                fname_base = f"{seq:08d}_{item_id}"
                png_rel = os.path.join("png_staging", f"{fname_base}.png")
                webp_rel = os.path.join("product", f"{fname_base}.webp")
                os.replace(tmp_png, os.path.join(state.BASE_DIR, png_rel))
                os.replace(tmp_webp, os.path.join(state.BASE_DIR, webp_rel))
                rec = {
                    "id": item_id, "seq": seq, "task_id": task["id"],
                    "created_at": time.time(), "prompt": prompt, "attrs": attrs,
                    "aspect_ratio": ar, "width": out_w, "height": out_h,
                    "seed": seed, "model": model_used,
                    "webp_relpath": webp_rel, "webp_bytes": webp_sz,
                    "png_relpath": png_rel, "png_bytes": len(png_raw),
                    "archive_state": "pending",
                    "critic_status": "pending" if cfg.get("critic", {}).get("enabled") else "unscored",
                    "critic_rejected": False,
                    "critic": None,
                    "hf_repo": "", "hf_shard": "", "hf_member": "",
                    "marked": False, "marked_at": None,
                }
                state.items_db.insert_item(rec)

            state.enforce_product_ring_buffer(int(cfg["product"].get("max_bytes", 16 * 1024 * 1024 * 1024)))
            state.critic_event.set()
            state.archive_event.set()

            with state.runtime_lock:
                state.runtime_state["last_error"] = None
                state.runtime_state["last_gen_ts"] = time.time()
                state.runtime_state["last_prompt"] = prompt
                state.runtime_state["last_item_id"] = item_id
                state.runtime_state["gen_times"].append(time.time())
                state.runtime_state["session_generated"] += 1
            print(f"[sdxl-feed] w{worker_idx} #{seq} {out_w}x{out_h} webp={webp_sz/1024:.1f}KB png={len(png_raw)/1048576:.2f}MB", flush=True)
        except Exception as e:
            with state.runtime_lock:
                state.runtime_state["last_error"] = str(e)
            print(f"[sdxl-feed] w{worker_idx} err: {e}", flush=True)
            time.sleep(3.0)

        cd = float(cfg["worker"].get("cooldown_s", 0.1))
        if cd > 0 and not state.worker_stop_event.is_set():
            time.sleep(cd)
    print(f"[sdxl-feed] worker-{worker_idx} stopped", flush=True)


def _build_bucketed_safetensors(items: list[dict]) -> tuple[bytes, int]:
    """Pack B FP16 [4096, L_i] items into a bucketed [B, L_bucket, 4096] F16 + [B, L_bucket] U8 safetensors."""
    raw_list = []
    lens = []
    hidden = 4096
    for it in items:
        d0, d1 = int(it["shape"][0]), int(it["shape"][1])
        hidden = d0
        raw = base64.b64decode(it["data_b64"])
        assert len(raw) == d0 * d1 * 2, f"embed size mismatch {len(raw)} vs {d0}x{d1}x2"
        raw_list.append(raw)
        lens.append(d1)
    max_l = max(lens)
    if max_l <= 64:
        L = 64
    elif max_l <= 128:
        L = 128
    else:
        L = ((max_l + 63) // 64) * 64
    B = len(items)
    row_bytes = hidden * 2
    emb_chunks = []
    mask_bytes = bytearray(B * L)
    for i, (raw, l_i) in enumerate(zip(raw_list, lens)):
        emb_chunks.append(raw)
        if l_i < L:
            emb_chunks.append(bytes((L - l_i) * row_bytes))
        for t in range(l_i):
            mask_bytes[i * L + t] = 1
    emb_blob = b"".join(emb_chunks)
    mask_blob = bytes(mask_bytes)
    hdr_obj = {
        "embeds": {"dtype": "F16", "shape": [B, L, hidden], "data_offsets": [0, len(emb_blob)]},
        "mask": {"dtype": "U8", "shape": [B, L], "data_offsets": [len(emb_blob), len(emb_blob) + len(mask_blob)]},
    }
    hdr = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr) % 8)) % 8
    if pad:
        hdr += b" " * pad
    return _struct.pack("<Q", len(hdr)) + hdr + emb_blob + mask_blob, L


def _post_multipart(url: str, fields: dict, file_field: str, filename: str, file_bytes: bytes, timeout: float = 60.0) -> dict:
    boundary = "----QwenFeedBoundary" + uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8"))
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; filename=\"{filename}\"\r\n"
        f"Content-Type: application/octet-stream\r\n\r\n".encode("utf-8")
    )
    parts.append(file_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "Content-Length": str(len(body))},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _gpu22_health() -> tuple[bool, bool, int, str]:
    """Return (reachable, model_loaded, queued_jobs, worker_state) for .22 GPU DiT."""
    try:
        req = urllib.request.Request(f"{state.GPU22_API}/health", headers={"User-Agent": "sdxl-feed/1.0"})
        with urllib.request.urlopen(req, timeout=6.0) as r:
            h = json.loads(r.read().decode("utf-8"))
        return (
            True,
            bool(h.get("model_loaded", False)),
            int(h.get("queued_jobs", 0)),
            str(h.get("worker_state", "idle")),
        )
    except Exception:
        return False, False, 0, "offline"


def gpu22_producer_loop():
    """Pre-encodes B=8 batches on .16 TE and keeps up to state.GPU22_PREQUEUE batches queued on .22 GPU."""
    while not state.worker_stop_event.is_set():
        draining = state.gpu22_drain_event.is_set()
        reachable, loaded, queued_jobs, wstate = _gpu22_health()
        with state.gpu22_pending_lock:
            inflight = len(state.gpu22_pending_jobs)
        with state.runtime_lock:
            state.gpu22_state["reachable"] = reachable
            state.gpu22_state["loaded"] = loaded
            state.gpu22_state["draining"] = draining
            state.gpu22_state["in_flight_batches"] = inflight
            if not reachable or not loaded or draining:
                state.gpu22_state["active"] = False
                if not loaded:
                    state.gpu22_state["last_error"] = None

        if draining:
            state.worker_stop_event.wait(0.5)
            continue
        if not reachable or not loaded:
            state.worker_stop_event.wait(3.0)
            continue

        # Keep up to state.GPU22_PREQUEUE queued batches on .22 (1 running + state.GPU22_PREQUEUE queued = 100% GPU saturation!)
        if queued_jobs >= state.GPU22_PREQUEUE or inflight >= state.GPU22_PREQUEUE + 1:
            with state.runtime_lock:
                state.gpu22_state["active"] = True
            state.worker_stop_event.wait(0.7)
            continue

        task = state.get_active_task()
        if not task:
            state.worker_stop_event.wait(2.0)
            continue

        with state.runtime_lock:
            state.gpu22_state["active"] = True

        try:
            bs = max(1, state.GPU22_BATCH)
            sampled = [prompt_agent.sample_prompt(task) for _ in range(bs)]
            prompts = [clamp_prompt_for_te(s[0]) for s in sampled]
            attrs_list = [s[1] for s in sampled]
            base_seed = random.randint(1, 2**31 - 100)
            seeds = [base_seed + i for i in range(bs)]

            t_te = time.time()
            _, enc = state.http_json(
                f"{state.TE_BATCH_API}/v1/encode_batch",
                method="POST",
                body={"prompts": prompts, "width": state.GPU22_WIDTH, "height": state.GPU22_HEIGHT, "return_data": True},
                timeout=120.0,
            )
            te_s = time.time() - t_te
            if state.worker_stop_event.is_set() or state.gpu22_drain_event.is_set():
                continue

            # Re-verify .22 is still loaded & queue still has room right before submitting
            r2, l2, q2, _ = _gpu22_health()
            if not r2 or not l2 or state.gpu22_drain_event.is_set():
                continue

            ok_fin, fin_msg = check_te_items_finite(enc.get("items") or [])
            if not ok_fin:
                print(f"[sdxl-feed] gpu22 TE CORRUPTED ({fin_msg}) -> auto-healing TE and skipping poisoned batch", flush=True)
                with state.runtime_lock:
                    state.gpu22_state["last_error"] = f"TE corrupted ({fin_msg}), auto-healed"
                heal_te_services(f"sdxl_feed: {fin_msg}", state.TE_BATCH_API)
                continue
            st_bytes, L_bucket = _build_bucketed_safetensors(enc["items"])
            sub = _post_multipart(
                f"{state.GPU22_API}/jobs",
                fields={
                    "width": str(state.GPU22_WIDTH),
                    "height": str(state.GPU22_HEIGHT),
                    "steps": str(state.GPU22_STEPS),
                    "seeds": ",".join(str(x) for x in seeds),
                    "output_format": "tae_png",
                },
                file_field="embeds",
                filename="embeds.safetensors",
                file_bytes=st_bytes,
                timeout=60.0,
            )
            jid = sub["job_id"]
            with state.gpu22_pending_lock:
                state.gpu22_pending_jobs.append({
                    "jid": jid,
                    "task_id": task["id"],
                    "prompts": prompts,
                    "attrs_list": attrs_list,
                    "seeds": seeds,
                    "te_s": te_s,
                    "L_bucket": L_bucket,
                    "submitted_at": time.time(),
                })
                inflight = len(state.gpu22_pending_jobs)
            with state.runtime_lock:
                state.gpu22_state["in_flight_batches"] = inflight
                state.gpu22_state["last_te_s"] = round(te_s, 2)
                state.gpu22_state["last_error"] = None
            print(f"[sdxl-feed] gpu22 queued job {jid} (B={bs}, L={L_bucket}, te={te_s:.2f}s, q_before={q2}, inflight={inflight})", flush=True)
        except Exception as e:
            _, still_loaded, _, _ = _gpu22_health()
            with state.runtime_lock:
                state.gpu22_state["loaded"] = still_loaded
                state.gpu22_state["last_error"] = str(e) if (still_loaded and not state.gpu22_drain_event.is_set()) else None
            if still_loaded and not state.gpu22_drain_event.is_set():
                print(f"[sdxl-feed] gpu22 producer err: {e}", flush=True)
            state.worker_stop_event.wait(3.0)


def gpu22_collector_loop():
    """Harvests completed .22 GPU B=8 batches into Feed + Critic + Archiver without blocking the producer."""
    while not state.worker_stop_event.is_set():
        with state.gpu22_pending_lock:
            entry = state.gpu22_pending_jobs[0] if state.gpu22_pending_jobs else None
        if not entry:
            state.worker_stop_event.wait(0.4)
            continue

        jid = entry["jid"]
        try:
            _, job_info = state.http_json(f"{state.GPU22_API}/jobs/{jid}", timeout=10.0)
        except urllib.error.HTTPError as he:
            if he.code == 404:
                with state.gpu22_pending_lock:
                    if state.gpu22_pending_jobs and state.gpu22_pending_jobs[0]["jid"] == jid:
                        state.gpu22_pending_jobs.popleft()
                continue
            state.worker_stop_event.wait(1.0)
            continue
        except Exception:
            state.worker_stop_event.wait(1.0)
            continue

        st = job_info.get("status")
        if st in ("queued", "running"):
            state.worker_stop_event.wait(0.6)
            continue

        # Pop entry once terminal (done / cancelled / failed)
        with state.gpu22_pending_lock:
            if state.gpu22_pending_jobs and state.gpu22_pending_jobs[0]["jid"] == jid:
                state.gpu22_pending_jobs.popleft()
            inflight = len(state.gpu22_pending_jobs)
        with state.runtime_lock:
            state.gpu22_state["in_flight_batches"] = inflight

        if st != "done":
            try:
                urllib.request.urlopen(urllib.request.Request(f"{state.GPU22_API}/jobs/{jid}", method="DELETE"), timeout=5).read()
            except Exception:
                pass
            if st == "failed":
                err_msg = job_info.get("error") or "failed"
                _, still_loaded, _, _ = _gpu22_health()
                if still_loaded and not state.gpu22_drain_event.is_set():
                    with state.runtime_lock:
                        state.gpu22_state["last_error"] = err_msg
                    print(f"[sdxl-feed] gpu22 job {jid} failed: {err_msg}", flush=True)
            else:
                print(f"[sdxl-feed] gpu22 job {jid} {st} (cleaned up)", flush=True)
            continue

        try:
            with urllib.request.urlopen(f"{state.GPU22_API}/jobs/{jid}/result", timeout=60.0) as r:
                tar_bytes = r.read()
            try:
                urllib.request.urlopen(urllib.request.Request(f"{state.GPU22_API}/jobs/{jid}", method="DELETE"), timeout=5).read()
            except Exception:
                pass

            cfg = state.load_config()
            png_map = {}
            with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
                for m in tf.getmembers():
                    if m.isfile() and m.name.lower().endswith(".png"):
                        bn = os.path.basename(m.name)
                        stem = os.path.splitext(bn)[0]
                        if stem.isdigit():
                            png_map[int(stem)] = tf.extractfile(m).read()

            prompts = entry["prompts"]
            attrs_list = entry["attrs_list"]
            seeds = entry["seeds"]
            bs = len(prompts)

            if (cfg.get("sr") or {}).get("enabled", False):
                idxs = list(range(bs))
                random.shuffle(idxs)
                enq = rep = drp = 0
                for idx in idxs:
                    png_raw = png_map.get(idx)
                    if not png_raw:
                        continue
                    act = sr_worker.enqueue_or_random_drop({
                        "source": "gpu22",
                        "png_raw": png_raw,
                        "task_id": entry["task_id"],
                        "prompt": prompts[idx],
                        "attrs": attrs_list[idx],
                        "aspect_ratio": state.FIXED_ASPECT_RATIO,
                        "width": state.GPU22_WIDTH,
                        "height": state.GPU22_HEIGHT,
                        "seed": seeds[idx],
                        "model": f"qwen_image_2_1_turbo_gpu22_{state.GPU22_WIDTH}x{state.GPU22_HEIGHT}",
                    })
                    if act == "enqueued":
                        enq += 1
                    elif act == "replaced":
                        rep += 1
                    else:
                        drp += 1
                tim = job_info.get("timings") or {}
                dit_total = float(tim.get("total_s") or (time.time() - entry["submitted_at"]))
                s_per = float(tim.get("s_per_item_e2e") or (dit_total / max(bs, 1)))
                with state.runtime_lock:
                    state.gpu22_state["session_generated"] += bs
                    state.gpu22_state["last_batch_s"] = round(dit_total, 2)
                    state.gpu22_state["last_s_per_img"] = round(s_per, 2)
                    state.gpu22_state["last_ok_ts"] = time.time()
                    state.gpu22_state["last_error"] = None
                print(
                    f"[sdxl-feed] gpu22 harvested {jid} x{bs} -> sr(enq={enq},rep={rep},drop={drp}) "
                    f"q={state.sr_state['queue_len']} total_raw={state.sr_state.get('bypassed_raw', 0)} gpu={dit_total:.2f}s",
                    flush=True,
                )
                continue

            new_recs = []
            for idx in range(bs):
                png_raw = png_map.get(idx)
                if not png_raw:
                    continue
                item_id = uuid.uuid4().hex[:12]
                tmp_png = os.path.join(state.PNG_DIR, f".tmp_{item_id}.png")
                tmp_webp = os.path.join(state.PRODUCT_DIR, f".tmp_{item_id}.webp")
                with open(tmp_png, "wb") as f:
                    f.write(png_raw)
                webp_sz = state.encode_webp(tmp_png, tmp_webp, quality=int(cfg["product"].get("webp_quality", 82)))

                with state.store_lock:
                    seq = state.alloc_seq_unlocked()
                fname_base = f"{seq:08d}_{item_id}"
                png_rel = os.path.join("png_staging", f"{fname_base}.png")
                webp_rel = os.path.join("product", f"{fname_base}.webp")
                os.replace(tmp_png, os.path.join(state.BASE_DIR, png_rel))
                os.replace(tmp_webp, os.path.join(state.BASE_DIR, webp_rel))
                new_recs.append({
                    "id": item_id, "seq": seq, "task_id": entry["task_id"],
                    "created_at": time.time(), "prompt": prompts[idx], "attrs": attrs_list[idx],
                    "aspect_ratio": state.FIXED_ASPECT_RATIO, "width": state.GPU22_WIDTH, "height": state.GPU22_HEIGHT,
                    "seed": seeds[idx], "model": f"qwen_image_2_1_turbo_gpu22_{state.GPU22_WIDTH}x{state.GPU22_HEIGHT}",
                    "webp_relpath": webp_rel, "webp_bytes": webp_sz,
                    "png_relpath": png_rel, "png_bytes": len(png_raw),
                    "archive_state": "pending",
                    "critic_status": "pending" if cfg.get("critic", {}).get("enabled") else "unscored",
                    "critic_rejected": False,
                    "critic": None,
                    "hf_repo": "", "hf_shard": "", "hf_member": "",
                    "marked": False, "marked_at": None,
                })
            ingested = len(new_recs)
            if new_recs:
                state.items_db.insert_items_batch(new_recs)
                state.enforce_product_ring_buffer(int(cfg["product"].get("max_bytes", 16 * 1024 * 1024 * 1024)))
                state.critic_event.set()
                state.archive_event.set()

            tim = job_info.get("timings") or {}
            dit_total = float(tim.get("total_s") or (time.time() - entry["submitted_at"]))
            s_per = float(tim.get("s_per_item_e2e") or (dit_total / max(ingested, 1)))
            with state.runtime_lock:
                state.gpu22_state["session_generated"] += ingested
                state.gpu22_state["last_batch_s"] = round(dit_total, 2)
                state.gpu22_state["last_s_per_img"] = round(s_per, 2)
                state.gpu22_state["last_ok_ts"] = time.time()
                state.gpu22_state["last_error"] = None
                state.runtime_state["last_gen_ts"] = time.time()
                state.runtime_state["last_prompt"] = prompts[-1]
                for _ in range(ingested):
                    state.runtime_state["gen_times"].append(time.time())
                state.runtime_state["session_generated"] += ingested
            print(
                f"[sdxl-feed] gpu22 harvested {jid} x{ingested} (L={entry['L_bucket']}): gpu={dit_total:.2f}s ({s_per:.2f}s/img, te={entry['te_s']:.2f}s)",
                flush=True,
            )
        except Exception as e:
            print(f"[sdxl-feed] gpu22 harvest err on {jid}: {e}", flush=True)
            state.worker_stop_event.wait(1.0)

def start_workers() -> bool:
    with state.runtime_lock:
        if any(t.is_alive() for t in state.worker_threads):
            state.runtime_state["running"] = True
            return False
        state.worker_stop_event.clear()
        cfg = state.load_config()
        conc = max(1, min(2, int(cfg["worker"].get("concurrency", 2))))
        switch_lock = threading.Lock()
        last_checked = [0.0]
        state.worker_threads = []
        for i in range(conc):
            t = threading.Thread(target=worker_loop, args=(i + 1, switch_lock, last_checked), daemon=True)
            t.start()
            state.worker_threads.append(t)
        state.gpu22_drain_event.clear()
        t_g22_p = threading.Thread(target=gpu22_producer_loop, daemon=True)
        t_g22_c = threading.Thread(target=gpu22_collector_loop, daemon=True)
        t_g22_p.start()
        t_g22_c.start()
        state.worker_threads.extend([t_g22_p, t_g22_c])
        state.runtime_state["running"] = True
        cfg["worker"]["running"] = True
        state.save_config(cfg)
        return True


def stop_workers():
    with state.runtime_lock:
        state.worker_stop_event.set()
        state.runtime_state["running"] = False
        cfg = state.load_config()
        cfg["worker"]["running"] = False
        state.save_config(cfg)
