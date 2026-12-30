"""HTTP API handler and status metrics for Feed Studio (:18090)."""
import json
import os
import re
import shutil
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler

import hf_uploader
from . import archiver, prompt_agent, state, story_engine, wishlist_store, workers


def get_summary_stats() -> dict:
    cfg = state.load_config()
    ccfg_live = cfg.get("critic") or {}
    keep_th_live = float(ccfg_live.get("keeper_min_score", 0.50))
    only_keepers_live = bool(ccfg_live.get("feed_only_keepers", True))
    now_s = time.time()
    m = state.items_db.get_summary_metrics(keep_th_live, only_keepers_live, now_s)
    prod_cnt = m["prod_cnt"]
    prod_bytes = m["prod_bytes"]
    min_seq = m["min_seq"]
    max_seq = m["max_seq"]
    latest_seq = m["latest_seq"]
    png_cnt = m["png_cnt"]
    png_bytes = m["png_bytes"]
    archived_cnt = m["archived_cnt"]
    purged_cnt = m["purged_cnt"]
    marked_cnt = m["marked_cnt"]
    critic_scored_cnt = m["critic_scored_cnt"]
    critic_rejected_cnt = m["critic_rejected_cnt"]
    critic_keeper_cnt = m["critic_keeper_cnt"]
    critic_pending_cnt = m["critic_pending_cnt"]
    n24 = m["n24"]
    rej24 = m["rej24"]
    keep24 = m["keep24"]
    ok24 = m["ok24"]
    avg_keep24 = m["avg_keep24"]
    eligible_prod_cnt = m["eligible_prod_cnt"]
    total_cnt = m["total_cnt"]
    with state.store_lock:
        shards = list(reversed(state.shards_mem[-10:]))
        active_task = None
        for t in reversed(state.tasks_mem):
            if t.get("active"):
                active_task = state.task_public(t)
                break
        if active_task is None and state.tasks_mem:
            active_task = state.task_public(state.tasks_mem[0])

    with state.runtime_lock:
        now = time.time()
        recent = [t for t in state.runtime_state["gen_times"] if now - t <= 300.0]
        imgs_per_min = round(len(recent) / 5.0, 2) if recent else 0.0
        snap_rt = {
            "running": state.runtime_state["running"],
            "archiving": state.runtime_state["archiving"],
            "last_error": state.runtime_state["last_error"],
            "last_archive_error": state.runtime_state["last_archive_error"],
            "last_gen_ts": state.runtime_state["last_gen_ts"],
            "last_prompt": state.runtime_state["last_prompt"],
            "last_item_id": state.runtime_state["last_item_id"],
            "session_generated": state.runtime_state["session_generated"],
            "imgs_per_min": imgs_per_min,
            "critic_runtime": dict(state.critic_state),
        }

    u = shutil.disk_usage("/data")
    g = 1024.0 ** 3
    remote_url = (cfg["hf"].get("remote_archiver_url") or "").strip().rstrip("/")
    remote_archiver = None
    pending_cnt = png_cnt
    pending_bytes = png_bytes
    if remote_url:
        try:
            remote_archiver = state.remote_json(f"{remote_url}/api/status", method="GET", timeout=1.5)
            pending_cnt += int(remote_archiver.get("staged_count") or 0)
            pending_bytes += int(remote_archiver.get("staged_bytes") or 0)
            if remote_archiver.get("archiving"):
                snap_rt["archiving"] = True
        except Exception as e:
            remote_archiver = {"ok": False, "url": remote_url, "error": str(e)}
    return {
        "latest_seq": latest_seq,
        "total_items": total_cnt,
        "product_count": prod_cnt,
        "product_bytes": prod_bytes,
        "product_max_bytes": cfg["product"]["max_bytes"],
        "min_seq": min_seq,
        "max_seq": max_seq,
        "png_pending_count": pending_cnt,
        "png_pending_bytes": pending_bytes,
        "local_png_pending_count": png_cnt,
        "local_png_pending_bytes": png_bytes,
        "remote_archiver": remote_archiver,
        "local_png_max_gb": cfg["hf"]["local_png_max_gb"],
        "archived_count": archived_cnt,
        "purged_count": purged_cnt,
        "marked_count": marked_cnt,
        "critic": {
            "enabled": bool(ccfg_live.get("enabled", False)),
            "endpoint": ccfg_live.get("endpoint", ""),
            "feed_only_keepers": only_keepers_live,
            "auto_drop_reject": bool(ccfg_live.get("auto_drop_reject", True)),
            "skip_hf_reject": bool(ccfg_live.get("skip_hf_reject", True)),
            "keeper_min_score": keep_th_live,
            "reject_fused_c": float(ccfg_live.get("reject_fused_c", 0.175)),
            "scored_count": critic_scored_cnt,
            "rejected_count": critic_rejected_cnt,
            "keeper_count": critic_keeper_cnt,
            "pending_count": critic_pending_cnt,
            "eligible_product_count": eligible_prod_cnt,
            "scored_24h": n24,
            "keeper_24h": keep24,
            "ok_24h": ok24,
            "reject_24h": rej24,
            "keeper_rate_24h": round(100.0 * keep24 / n24, 1) if n24 else 0.0,
            "reject_rate_24h": round(100.0 * rej24 / n24, 1) if n24 else 0.0,
            "avg_keep_24h": avg_keep24,
            **snap_rt["critic_runtime"],
        },
        "gpu22": dict(state.gpu22_state),
        "sr": {**state.sr_state, "sr_per_min": round(len([t for t in state.sr_times if now - t <= 300.0]) / 5.0, 2)},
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
                with open(state.CONSOLE_HTML_PATH, "rb") as f:
                    self._send(200, "text/html; charset=utf-8", f.read())
            except Exception as e:
                self._send(500, "text/plain", str(e).encode("utf-8"))
            return

        if path in ("/stories", "/theater"):
            try:
                with open(state.STORY_HTML_PATH, "rb") as f:
                    self._send(200, "text/html; charset=utf-8", f.read())
            except Exception as e:
                self._send(500, "text/plain", str(e).encode("utf-8"))
            return

        if path == "/api/stories/status":
            self._json(200, story_engine.get_story_status())
            return

        if path == "/api/stories/search":
            q = (qs.get("q") or [""])[0]
            limit = max(1, min(100, int((qs.get("limit") or ["10"])[0])))
            kind = (qs.get("kind") or [""])[0]
            preset = (qs.get("preset") or [""])[0]
            include_error = (qs.get("include_error") or ["0"])[0] == "1"
            threshold = float((qs.get("threshold") or ["0.45"])[0])
            self._json(200, story_engine.search_episodes(
                q, limit=limit, kind=kind, preset=preset, include_error=include_error, threshold=threshold,
            ))
            return

        if path == "/api/stories/topics":
            limit = max(1, min(500, int((qs.get("limit") or ["200"])[0])))
            kind = (qs.get("kind") or [""])[0]
            preset = (qs.get("preset") or [""])[0]
            include_error = (qs.get("include_error") or ["0"])[0] == "1"
            self._json(200, story_engine.list_topics(limit=limit, kind=kind, preset=preset, include_error=include_error))
            return

        if path == "/api/stories/wishlist":
            series_id = (qs.get("series") or [""])[0]
            status_f = (qs.get("status") or [""])[0]
            season_f = int((qs.get("season") or ["0"])[0] or "0")
            self._json(200, wishlist_store.get_wishlist(series_id=series_id, status=status_f, season=season_f))
            return

        if path == "/api/stories/corpus.jsonl":
            cpath = os.path.join(state.STORIES_DIR, "director_corpus.jsonl")
            if not os.path.isfile(cpath):
                self._send(200, "application/x-ndjson; charset=utf-8", b"")
                return
            with open(cpath, "rb") as f:
                data = f.read()
            self._send(
                200, "application/x-ndjson; charset=utf-8", data,
                extra={"Content-Disposition": 'attachment; filename="director_corpus.jsonl"'},
            )
            return

        if path == "/api/stories":
            limit = max(1, min(500, int((qs.get("limit") or ["50"])[0])))
            self._json(200, {
                "episodes": story_engine.list_episodes(limit=limit),
                "status": story_engine.get_story_status(),
            })
            return

        if re.match(r"^/api/stories/[a-zA-Z0-9_-]+/bundle\.zip$", path):
            ep_id = path.split("/")[3]
            bpath = story_engine.ensure_episode_bundle(ep_id)
            if not bpath or not os.path.isfile(bpath):
                self._json(404, {"error": "Episode bundle not available"})
                return
            sz = os.path.getsize(bpath)
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(sz))
            self.send_header("Content-Disposition", f'attachment; filename="{ep_id}.zip"')
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            with open(bpath, "rb") as f:
                shutil.copyfileobj(f, self.wfile, length=65536)
            return

        if re.match(r"^/api/stories/wishlist/[a-zA-Z0-9_-]+$", path):
            wid = path.split("/")[4]
            res = wishlist_store.delete_wish(wid)
            if not res:
                self._json(404, {"error": "Wish not found"})
                return
            self._json(200, res)
            return

        if re.match(r"^/api/stories/[a-zA-Z0-9_-]+$", path):
            ep_id = path.split("/")[3]
            ep = story_engine.get_episode(ep_id)
            if not ep:
                self._json(404, {"error": "Episode not found"})
                return
            self._json(200, ep)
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
            self._json(200, state.get_public_config())
            return

        if path == "/api/tasks":
            with state.store_lock:
                ts = sorted([state.task_public(t) for t in state.tasks_mem], key=lambda x: (not x["active"], -x["id"]))
            self._json(200, {"tasks": ts})
            return

        if path == "/api/feed/manifest":
            after_seq = int((qs.get("after_seq") or ["0"])[0])
            limit = max(1, min(10000, int((qs.get("limit") or ["5000"])[0])))
            desc = (qs.get("order") or ["desc"])[0].lower() == "desc"
            include_pruned = (qs.get("include_pruned") or ["0"])[0] == "1"
            include_rejected = (qs.get("include_rejected") or ["0"])[0] == "1"
            all_grades = (qs.get("all_grades") or ["0"])[0] == "1"
            only_keepers_param = qs.get("only_keepers")
            min_keep_param = qs.get("min_keep")
            cfg = state.load_config()
            ccfg = cfg.get("critic") or {}
            keep_th = float(min_keep_param[0]) if min_keep_param else float(ccfg.get("keeper_min_score", 0.50))
            if only_keepers_param is not None:
                only_keepers = only_keepers_param[0] == "1"
            else:
                only_keepers = bool(ccfg.get("enabled") and ccfg.get("feed_only_keepers", True)) and (not all_grades)
            now = time.time()
            with state.runtime_lock:
                critic_healthy = (state.critic_state["online"] is not False) or (now - state.critic_state["last_fail_ts"] > 30.0)
            hold_fresh = bool(
                ccfg.get("enabled")
                and ccfg.get("hold_until_scored", True)
                and critic_healthy
                and (ccfg.get("auto_drop_reject", True) or only_keepers)
            )
            eligible_latest_seq, pool_bytes, matched = state.items_db.get_feed_manifest(
                after_seq=after_seq,
                limit=limit,
                desc=desc,
                include_pruned=include_pruned,
                include_rejected=include_rejected,
                only_keepers=only_keepers,
                min_keep_explicit=(min_keep_param is not None),
                keep_th=keep_th,
                hold_fresh=hold_fresh,
                now_s=now,
            )
            rows = [state.item_public(it) for it in matched]
            self._json(200, {
                "latest_seq": eligible_latest_seq,
                "product_bytes": pool_bytes,
                "only_keepers": only_keepers,
                "keeper_min_score": keep_th,
                "count": len(rows),
                "items": rows,
            })
            return

        if path == "/api/critic/status":
            st = get_summary_stats()
            self._json(200, {"config": state.load_config().get("critic"), "stats": st.get("critic")})
            return

        if path == "/api/preference/stats":
            snap = prompt_agent._get_preference_counts(force=True)
            top = {}
            for k, m in (snap.get("global") or {}).items():
                top[k] = sorted(m.items(), key=lambda x: -x[1])[:8]
            self._json(200, {
                "config": state.load_config().get("preference", state.DEFAULT_CONFIG["preference"]),
                "total_marks": snap.get("total_marks", 0),
                "top_attrs": top,
            })
            return

        if path == "/api/marks":
            limit = max(1, min(5000, int((qs.get("limit") or ["500"])[0])))
            rows = [state.item_public(it) for it in state.items_db.get_marks(limit=limit)]
            self._json(200, {"count": len(rows), "items": rows})
            return

        if path == "/api/marks/export.jsonl":
            lines = [json.dumps(state.item_public(it), ensure_ascii=False) for it in state.items_db.get_all_marks()]
            self._send(
                200, "application/x-ndjson; charset=utf-8",
                ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8"),
                extra={"Content-Disposition": 'attachment; filename="marks.jsonl"'},
            )
            return

        if path == "/download/animit-remote.apk":
            if not os.path.isfile(state.APK_PATH):
                self._json(404, {"error": "APK not found on server"})
                return
            sz = os.path.getsize(state.APK_PATH)
            self.send_response(200)
            self.send_header("Content-Type", "application/vnd.android.package-archive")
            self.send_header("Content-Length", str(sz))
            self.send_header("Content-Disposition", 'attachment; filename="animit-remote.apk"')
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with open(state.APK_PATH, "rb") as f:
                while True:
                    chunk = f.read(262144)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            return

        if path.startswith("/media/webp/"):
            self._serve_file(state.PRODUCT_DIR, path[len("/media/webp/"):], "image/webp")
            return

        if path.startswith("/media/png/"):
            self._serve_file(state.PNG_DIR, path[len("/media/png/"):], "image/png")
            return

        if path.startswith("/media/stories/"):
            rel = path[len("/media/stories/"):].strip("/")
            parts = rel.split("/")
            if len(parts) == 2 and re.match(r"^[a-zA-Z0-9_-]+$", parts[0]):
                ep_dir = os.path.join(state.STORIES_DIR, parts[0])
                fn_low = parts[1].lower()
                if fn_low.endswith(".webp"):
                    ctype = "image/webp"
                elif fn_low.endswith(".mp3"):
                    ctype = "audio/mpeg"
                elif fn_low.endswith(".wav"):
                    ctype = "audio/wav"
                elif fn_low.endswith(".json"):
                    ctype = "application/json; charset=utf-8"
                elif fn_low.endswith(".zip"):
                    ctype = "application/zip"
                else:
                    ctype = "image/png"
                self._serve_file(ep_dir, parts[1], ctype)
                return
            self._json(404, {"error": "Story media not found"})
            return

        if path == "/api/internal/pending_pngs":
            limit = max(1, min(100, int((qs.get("limit") or ["32"])[0])))
            cfg = state.load_config()
            ccfg = cfg.get("critic") or {}
            now = time.time()
            with state.runtime_lock:
                critic_ok = bool(ccfg.get("enabled") and (state.critic_state["online"] is not False))
            with state.store_lock:
                task_names = {t["id"]: t["name"] for t in state.tasks_mem}
            cands = state.items_db.list_pending_pngs(limit=limit * 2, critic_ok=critic_ok, now_s=now)
            rows = []
            for it in cands:
                if len(rows) >= limit:
                    break
                full_p = os.path.join(state.BASE_DIR, it["png_relpath"])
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
                    "critic_status": it.get("critic_status", "unscored"),
                    "critic": it.get("critic"),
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
            cur = state.load_config()
            if isinstance(body.get("openai"), dict):
                oa = body["openai"]
                if "base_url" in oa:
                    cur["openai"]["base_url"] = str(oa["base_url"]).strip()
                if "model" in oa:
                    cur["openai"]["model"] = str(oa["model"]).strip()
                if oa.get("clear_api_key"):
                    cur["openai"]["api_key"] = ""
                elif "api_key" in oa and str(oa["api_key"]).strip() and not state.is_masked(oa["api_key"]):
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
                elif "token" in hf and str(hf["token"]).strip() and not state.is_masked(hf["token"]):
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
            if isinstance(body.get("critic"), dict):
                cr = body["critic"]
                cur.setdefault("critic", dict(state.DEFAULT_CONFIG["critic"]))
                for k in ("enabled", "feed_only_keepers", "auto_drop_reject", "skip_hf_reject", "hold_until_scored"):
                    if k in cr:
                        cur["critic"][k] = bool(cr[k])
                if "endpoint" in cr:
                    cur["critic"]["endpoint"] = str(cr["endpoint"]).strip()
                if "reject_fused_c" in cr:
                    cur["critic"]["reject_fused_c"] = max(0.01, min(0.99, float(cr["reject_fused_c"])))
                if "reject_aes_a" in cr:
                    cur["critic"]["reject_aes_a"] = max(0.0, min(0.95, float(cr["reject_aes_a"])))
                if "keeper_min_score" in cr:
                    cur["critic"]["keeper_min_score"] = max(0.05, min(0.99, float(cr["keeper_min_score"])))
                if "cooldown_s" in cr:
                    cur["critic"]["cooldown_s"] = max(0.0, float(cr["cooldown_s"]))
                state.critic_event.set()
            if isinstance(body.get("preference"), dict):
                pf = body["preference"]
                cur.setdefault("preference", dict(state.DEFAULT_CONFIG["preference"]))
                if "enabled" in pf:
                    cur["preference"]["enabled"] = bool(pf["enabled"])
                if "explore_ratio" in pf:
                    cur["preference"]["explore_ratio"] = max(0.0, min(1.0, float(pf["explore_ratio"])))
                if "strength" in pf:
                    cur["preference"]["strength"] = max(0.1, min(10.0, float(pf["strength"])))
            if isinstance(body.get("story"), dict):
                st_cfg = body["story"]
                cur.setdefault("story", dict(state.DEFAULT_CONFIG["story"]))
                for k in ("llm_base_url", "llm_model"):
                    if k in st_cfg:
                        cur["story"][k] = str(st_cfg[k]).strip()
                if st_cfg.get("clear_llm_api_key"):
                    cur["story"]["llm_api_key"] = ""
                elif "llm_api_key" in st_cfg and str(st_cfg["llm_api_key"]).strip() and not state.is_masked(st_cfg["llm_api_key"]):
                    cur["story"]["llm_api_key"] = str(st_cfg["llm_api_key"]).strip()
                if "min_llm_interval_s" in st_cfg:
                    cur["story"]["min_llm_interval_s"] = max(0.0, min(120.0, float(st_cfg["min_llm_interval_s"])))
                if "default_panels" in st_cfg:
                    cur["story"]["default_panels"] = max(3, min(8, int(st_cfg["default_panels"])))
                if "sr_priority" in st_cfg:
                    cur["story"]["sr_priority"] = bool(st_cfg["sr_priority"])
                if "webp_quality" in st_cfg:
                    cur["story"]["webp_quality"] = max(50, min(98, int(st_cfg["webp_quality"])))
                if "max_episodes" in st_cfg:
                    cur["story"]["max_episodes"] = max(10, min(500, int(st_cfg["max_episodes"])))
                if "tts_enabled" in st_cfg:
                    cur["story"]["tts_enabled"] = bool(st_cfg["tts_enabled"])
                for k in ("tts_url", "tts_voice", "tts_language", "hf_repo_id"):
                    if k in st_cfg:
                        cur["story"][k] = str(st_cfg[k]).strip()
                if "tts_temperature" in st_cfg:
                    cur["story"]["tts_temperature"] = max(0.1, min(1.5, float(st_cfg["tts_temperature"])))
                if "local_raw_keep" in st_cfg:
                    cur["story"]["local_raw_keep"] = max(0, min(200, int(st_cfg["local_raw_keep"])))
                if "hf_archive_enabled" in st_cfg:
                    cur["story"]["hf_archive_enabled"] = bool(st_cfg["hf_archive_enabled"])
                if st_cfg.get("clear_hf_token"):
                    cur["story"]["hf_token"] = ""
                elif "hf_token" in st_cfg and str(st_cfg["hf_token"]).strip() and not state.is_masked(st_cfg["hf_token"]):
                    cur["story"]["hf_token"] = str(st_cfg["hf_token"]).strip()
            state.save_config(cur)
            remote_url = (cur["hf"].get("remote_archiver_url") or "").strip().rstrip("/")
            if remote_url and isinstance(body.get("hf"), dict):
                try:
                    state.remote_json(f"{remote_url}/api/config", method="PUT", body={"hf": cur["hf"]}, timeout=3.0)
                except Exception:
                    pass
            self._json(200, state.get_public_config())
            return

        if path.startswith("/api/tasks/"):
            tid = int(path.split("/")[3])
            with state.store_lock:
                t = next((x for x in state.tasks_mem if int(x["id"]) == tid), None)
                if not t:
                    self._json(404, {"error": "Task not found"})
                    return
                for k in ("name", "seed_theme", "rationale", "prompt_prefix", "prompt_suffix", "negative_prompt", "scheduler"):
                    if k in body:
                        t[k] = str(body[k])
                if "model" in body:
                    t["model"] = state.normalize_feed_model(body["model"])
                t["aspect_ratios"] = [state.FIXED_ASPECT_RATIO]
                if "dimensions_text" in body and str(body["dimensions_text"]).strip():
                    t["dimensions"] = prompt_agent.parse_plaintext_expansion(str(body["dimensions_text"]))["dimensions"]
                elif "dimensions" in body and isinstance(body["dimensions"], list):
                    t["dimensions"] = body["dimensions"]
                if "steps" in body:
                    t["steps"] = body["steps"]
                if "cfg" in body:
                    t["cfg"] = body["cfg"]
                state.save_tasks_unlocked()
                self._json(200, state.task_public(t))
            return

        self._json(404, {"error": f"Not found: {path}"})

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path == "/api/stories/submit_ini":
            ctype = (self.headers.get("Content-Type") or "").lower()
            clen = int(self.headers.get("Content-Length", "0"))
            raw_bytes = self.rfile.read(clen) if clen > 0 else b""
            try:
                if "application/json" in ctype:
                    body_ini = json.loads(raw_bytes.decode("utf-8")) if raw_bytes else {}
                    ini_text = str(body_ini.get("ini") or body_ini.get("script") or "")
                    reject_dup = bool(body_ini.get("reject_duplicate", False))
                    dup_th = float(body_ini.get("duplicate_threshold", 0.45))
                    max_p = int(body_ini.get("max_panels_per_ep", 6))
                    dry_run = bool(body_ini.get("dry_run", False))
                else:
                    qs_p = urllib.parse.parse_qs(parsed.query)
                    ini_text = raw_bytes.decode("utf-8")
                    reject_dup = (qs_p.get("reject_duplicate") or ["0"])[0] == "1"
                    dup_th = float((qs_p.get("duplicate_threshold") or ["0.45"])[0])
                    max_p = int((qs_p.get("max_panels_per_ep") or ["6"])[0])
                    dry_run = (qs_p.get("dry_run") or ["0"])[0] == "1"
                res = story_engine.submit_director_ini(
                    ini_text,
                    reject_duplicate=reject_dup,
                    duplicate_threshold=dup_th,
                    max_panels_per_ep=max_p,
                    dry_run=dry_run,
                )
                self._json(200, res)
            except story_engine.DuplicateTopicError as e:
                self._json(409, {"error": str(e), **e.check})
            except Exception as e:
                self._json(400, {"error": str(e)})
            return
        try:
            body = self._read_json()
        except Exception as e:
            self._json(400, {"error": f"Invalid JSON: {e}"})
            return

        if path == "/api/gpu22/drain":
            drain = bool(body.get("drain", True))
            if drain:
                state.gpu22_drain_event.set()
            else:
                state.gpu22_drain_event.clear()
            with state.runtime_lock:
                state.gpu22_state["draining"] = drain
            self._json(200, {"ok": True, "draining": drain})
            return

        if path == "/api/internal/png_offloaded":
            ids = [str(x) for x in (body.get("ids") or []) if x]
            updated, rels = state.items_db.mark_pngs_offloaded(ids)
            to_delete = [os.path.join(state.BASE_DIR, rel) for rel in rels]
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
            rels = state.items_db.commit_shard_items(committed_items, hf_repo=hf_repo, shard_name=shard_name)
            to_delete = [os.path.join(state.BASE_DIR, rel) for rel in rels]
            with state.store_lock:
                state.shards_mem.append({
                    "id": state.alloc_shard_id_unlocked(),
                    "task_id": t_id,
                    "shard_name": shard_name,
                    "item_count": len(committed_items),
                    "tar_bytes": tar_bytes,
                    "hf_repo": hf_repo,
                    "status": "uploaded",
                    "uploaded_at": time.time(),
                    "error": "",
                })
                if len(state.shards_mem) > 200:
                    del state.shards_mem[:-200]
                state.save_shards_unlocked()
            for p in to_delete:
                try:
                    if os.path.isfile(p):
                        os.remove(p)
                except Exception:
                    pass
            with state.runtime_lock:
                state.runtime_state["last_archive_error"] = None
                state.runtime_state["last_archive_fail_ts"] = 0.0
            self._json(200, {"ok": True, "count": len(committed_items)})
            return

        if path == "/api/internal/shard_error":
            err = str(body.get("error") or "remote archiver error")[:500]
            hf_repo = str(body.get("hf_repo") or "")
            with state.runtime_lock:
                state.runtime_state["last_archive_error"] = err
                state.runtime_state["last_archive_fail_ts"] = time.time()
            with state.store_lock:
                state.shards_mem.append({
                    "id": state.alloc_shard_id_unlocked(),
                    "task_id": None,
                    "shard_name": "failed",
                    "item_count": 0,
                    "tar_bytes": 0,
                    "hf_repo": hf_repo,
                    "status": "error",
                    "uploaded_at": time.time(),
                    "error": err,
                })
                if len(state.shards_mem) > 200:
                    del state.shards_mem[:-200]
                state.save_shards_unlocked()
            self._json(200, {"ok": True})
            return

        if path == "/api/worker/start":
            workers.start_workers()
            self._json(200, {"ok": True, "running": True})
            return

        if path == "/api/worker/stop":
            workers.stop_workers()
            self._json(200, {"ok": True, "running": False})
            return

        if path == "/api/expand":
            try:
                self._json(200, prompt_agent.expand_elements_openai(body))
            except Exception as e:
                self._json(400, {"error": str(e)})
            return

        if path == "/api/refine":
            try:
                self._json(200, prompt_agent.refine_elements_openai(body))
            except Exception as e:
                self._json(400, {"error": str(e)})
            return

        if path == "/api/tasks/preview_prompts":
            try:
                dims = body.get("dimensions")
                if body.get("dimensions_text"):
                    dims = prompt_agent.parse_plaintext_expansion(str(body["dimensions_text"]))["dimensions"]
                dims = dims or []
                count = int(body.get("count", 5))
                samples = prompt_agent.sample_prompts_preview({
                    "prompt_prefix": str(body.get("prompt_prefix", "")),
                    "prompt_suffix": str(body.get("prompt_suffix", "")),
                    "dimensions": dims,
                    "aspect_ratios": [state.FIXED_ASPECT_RATIO],
                    "seed_theme": str(body.get("seed_theme", "")),
                }, count=count)
                self._json(200, {"prompts": samples, "aspect_ratio": state.FIXED_ASPECT_RATIO, "total_combinations": state.calc_combos(dims)})
            except Exception as e:
                self._json(400, {"error": str(e)})
            return

        if path == "/api/hf/test":
            cfg = state.load_config()
            hf = cfg["hf"]
            tok = body.get("token") or ""
            if not tok or state.is_masked(tok):
                tok = hf.get("token", "")
            repo = body.get("repo_id") or hf.get("repo_id", "")
            ep = body.get("endpoint") or hf.get("endpoint", "https://huggingface.co")
            self._json(200, hf_uploader.test_connection(tok, repo, ep))
            return

        if path == "/api/hf/flush":
            res = archiver.run_archive_cycle(force=True)
            self._json(200 if res.get("ok") else 400, res)
            return

        if path == "/api/tasks":
            activate = bool(body.get("active", True))
            with state.store_lock:
                if activate:
                    for x in state.tasks_mem:
                        x["active"] = False
                t = {
                    "id": state.alloc_task_id_unlocked(),
                    "name": str(body.get("name", "")).strip() or "New Feed Task",
                    "seed_theme": str(body.get("seed_theme", "")),
                    "rationale": str(body.get("rationale", "")),
                    "prompt_prefix": str(body.get("prompt_prefix", "")),
                    "prompt_suffix": str(body.get("prompt_suffix", "")),
                    "negative_prompt": str(body.get("negative_prompt", "")),
                    "aspect_ratios": [state.FIXED_ASPECT_RATIO],
                    "model": state.normalize_feed_model(body.get("model")),
                    "steps": body.get("steps"),
                    "cfg": body.get("cfg"),
                    "scheduler": body.get("scheduler"),
                    "dimensions": (
                        prompt_agent.parse_plaintext_expansion(str(body["dimensions_text"]))["dimensions"]
                        if body.get("dimensions_text")
                        else (body.get("dimensions") or [])
                    ),
                    "active": activate,
                    "created_at": time.time(),
                }
                state.tasks_mem.append(t)
                state.save_tasks_unlocked()
                self._json(200, state.task_public(t))
            return

        if re.match(r"^/api/tasks/\d+/activate$", path):
            tid = int(path.split("/")[3])
            with state.store_lock:
                t = next((x for x in state.tasks_mem if int(x["id"]) == tid), None)
                if not t:
                    self._json(404, {"error": "Task not found"})
                    return
                for x in state.tasks_mem:
                    x["active"] = (int(x["id"]) == tid)
                state.save_tasks_unlocked()
                self._json(200, state.task_public(t))
            return

        if path == "/api/stories/create":
            try:
                ep = story_engine.create_episode_request(body)
                self._json(200, ep)
            except Exception as e:
                self._json(400, {"error": str(e)})
            return

        if path == "/api/stories/check_duplicate":
            try:
                self._json(200, story_engine.check_topic_duplicate(body))
            except Exception as e:
                self._json(400, {"error": str(e)})
            return

        if path == "/api/stories/submit_script":
            try:
                ep = story_engine.submit_direct_script(body)
                self._json(200, ep)
            except story_engine.DuplicateTopicError as e:
                self._json(409, {"error": str(e), **e.check})
            except Exception as e:
                self._json(400, {"error": str(e)})
            return

        if path == "/api/stories/archive_all":
            try:
                self._json(200, story_engine.archive_all_ready_episodes())
            except Exception as e:
                self._json(500, {"error": str(e)})
            return

        if path == "/api/stories/import_disk":
            try:
                self._json(200, story_engine.import_disk_episodes())
            except Exception as e:
                self._json(500, {"error": str(e)})
            return

        if path == "/api/stories/wishlist/add":
            try:
                self._json(200, wishlist_store.add_wish(body))
            except Exception as e:
                self._json(400, {"error": str(e)})
            return

        if path == "/api/stories/wishlist/series":
            try:
                self._json(200, wishlist_store.create_series(body))
            except Exception as e:
                self._json(400, {"error": str(e)})
            return

        if path == "/api/stories/wishlist/sync":
            try:
                self._json(200, wishlist_store.merge_wishlist(body))
            except Exception as e:
                self._json(400, {"error": str(e)})
            return

        if re.match(r"^/api/stories/wishlist/[a-zA-Z0-9_-]+/status$", path):
            wid = path.split("/")[4]
            try:
                res = wishlist_store.update_wish_status(wid, body)
                if not res:
                    self._json(404, {"error": "Wish not found"})
                    return
                self._json(200, res)
            except Exception as e:
                self._json(400, {"error": str(e)})
            return

        if re.match(r"^/api/stories/wishlist/[a-zA-Z0-9_-]+/delete$", path):
            wid = path.split("/")[4]
            res = wishlist_store.delete_wish(wid)
            if not res:
                self._json(404, {"error": "Wish not found"})
                return
            self._json(200, res)
            return

        if re.match(r"^/api/stories/[a-zA-Z0-9_-]+/synthesize_tts$", path):
            ep_id = path.split("/")[3]
            try:
                res = story_engine.synthesize_episode_audio(
                    ep_id,
                    speeches_override=body.get("speeches"),
                    force=bool(body.get("force", False)),
                )
                self._json(200, res)
            except ValueError as e:
                self._json(404, {"error": str(e)})
            except Exception as e:
                self._json(500, {"error": str(e)})
            return

        if re.match(r"^/api/stories/[a-zA-Z0-9_-]+/archive$", path):
            ep_id = path.split("/")[3]
            try:
                res = story_engine.archive_episode_to_hf(ep_id, force=bool(body.get("force", True)))
                self._json(200 if res.get("ok") else 400, res)
            except Exception as e:
                self._json(500, {"error": str(e)})
            return

        if re.match(r"^/api/stories/[a-zA-Z0-9_-]+/star$", path):
            ep_id = path.split("/")[3]
            ep = story_engine.set_episode_starred(ep_id, bool(body.get("starred", True)))
            if not ep:
                self._json(404, {"error": "Episode not found"})
                return
            self._json(200, ep)
            return

        if re.match(r"^/api/items/[^/]+/mark$", path):
            item_id = path.split("/")[3]
            marked = bool(body.get("marked", True))
            rec = state.items_db.set_marked(item_id, marked)
            if not rec:
                self._json(404, {"error": "Item not found"})
                return
            self._json(200, state.item_public(rec))
            return

        self._json(404, {"error": f"Not found: {path}"})

    def do_DELETE(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if re.match(r"^/api/tasks/\d+$", path):
            tid = int(path.split("/")[3])
            with state.runtime_lock:
                is_running = state.runtime_state["running"]
            with state.store_lock:
                target = next((x for x in state.tasks_mem if int(x["id"]) == tid), None)
                if not target:
                    self._json(404, {"error": "任务不存在"})
                    return
                if len(state.tasks_mem) <= 1:
                    self._json(400, {"error": "至少保留一个任务"})
                    return
                was_active = bool(target.get("active"))
                if was_active and is_running:
                    self._json(400, {"error": "任务正在运行中，请先暂停或切换其他任务后再删除"})
                    return
                state.tasks_mem[:] = [x for x in state.tasks_mem if int(x["id"]) != tid]
                if was_active and state.tasks_mem:
                    max(state.tasks_mem, key=lambda x: int(x["id"]))["active"] = True
                state.save_tasks_unlocked()
            self._json(200, {"ok": True, "deleted_id": tid})
            return
        if re.match(r"^/api/stories/[a-zA-Z0-9_-]+/bundle\.zip$", path):
            ep_id = path.split("/")[3]
            bpath = story_engine.ensure_episode_bundle(ep_id)
            if not bpath or not os.path.isfile(bpath):
                self._json(404, {"error": "Episode bundle not available"})
                return
            sz = os.path.getsize(bpath)
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(sz))
            self.send_header("Content-Disposition", f'attachment; filename="{ep_id}.zip"')
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            with open(bpath, "rb") as f:
                shutil.copyfileobj(f, self.wfile, length=65536)
            return

        if re.match(r"^/api/stories/wishlist/[a-zA-Z0-9_-]+$", path):
            wid = path.split("/")[4]
            res = wishlist_store.delete_wish(wid)
            if not res:
                self._json(404, {"error": "Wish not found"})
                return
            self._json(200, res)
            return

        if re.match(r"^/api/stories/[a-zA-Z0-9_-]+$", path):
            ep_id = path.split("/")[3]
            if not story_engine.delete_episode(ep_id):
                self._json(404, {"error": "Episode not found"})
                return
            self._json(200, {"ok": True, "deleted_id": ep_id})
            return
        self._json(404, {"error": f"Not found: {path}"})
