#!/usr/bin/env python3
"""
4-Box Snapdragon 8 Gen 3 Cluster Status Dashboard Hub (cluster-dashboard.service on .16:18099).
Pure Python 3 stdlib ThreadingHTTPServer, dual-resolution ring buffers (3s hi-res + 1m 24h),
periodic atomic persistence, and REST API + embedded dark-mode dashboard UI.
"""
import json
import os
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LISTEN_HOST = os.environ.get("DASH_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("DASH_PORT", "18099"))
BASE_DIR = "/data/cluster_monitor"
HTML_PATH = os.path.join(BASE_DIR, "dashboard.html")
HISTORY_PATH = os.path.join(BASE_DIR, "history.json")

os.makedirs(BASE_DIR, exist_ok=True)

KNOWN_NODES = [
    {"node_id": "box-9",  "node_name": "Box #1 (.9)",  "node_role": "Harbor Tri-VLM + EmbedGemma2",            "ip": "192.168.124.9",  "color": "#38bdf8"},
    {"node_id": "box-15", "node_name": "Box #2 (.15)", "node_role": "March-7th TTS + Emotion + Archiver", "ip": "192.168.124.15", "color": "#a78bfa"},
    {"node_id": "box-16", "node_name": "Box #3 (.16)", "node_role": "Qwen3-VL Batch TE + 24h Feed + Hub",   "ip": "192.168.124.16", "color": "#f472b6"},
    {"node_id": "box-17", "node_name": "Box #4 (.17)", "node_role": "Qwen-Image-2.1 7B DiT (12GB RAM)",    "ip": "192.168.124.17", "color": "#34d399"},
]
PALETTE = ["#38bdf8", "#a78bfa", "#f472b6", "#34d399", "#fbbf24", "#fb7185"]

SAMPLE_KEYS = ("cpu", "npu", "gpu", "ram", "temp_npu", "temp_cpu", "temp_gpu", "net_rx", "net_tx")

lock = threading.Lock()
nodes_state: dict[str, dict] = {}
feed_critic_cache = {"ts": 0.0, "data": None}
GPU22_URL = os.environ.get("GPU22_URL", "http://192.168.124.22:18210").rstrip("/")
gpu22_lock = threading.Lock()
gpu22_cache = {
    "ts": 0.0,
    "fail_streak": 0,
    "data": {
        "url": GPU22_URL,
        "reachable": False,
        "loaded": False,
        "worker_state": "init",
        "queued_jobs": 0,
        "running_job": None,
        "gpu_memory": None,
        "config": None,
        "load_seconds": None,
        "feed_consumer": None,
    },
}


def _poll_gpu22_once() -> dict:
    ok = False
    h = None
    ms = None
    err = None
    try:
        with urllib.request.urlopen(f"{GPU22_URL}/health", timeout=6.0) as r:
            h = json.loads(r.read().decode("utf-8"))
        ok = True
        # Only query /model/status when idle (it acquires engine lock during running batches!)
        if h.get("worker_state") != "running":
            try:
                with urllib.request.urlopen(f"{GPU22_URL}/model/status", timeout=3.0) as r:
                    ms = json.loads(r.read().decode("utf-8"))
            except Exception:
                ms = None
    except Exception as e:
        err = str(e)

    fc = None
    try:
        with urllib.request.urlopen("http://127.0.0.1:18090/api/status", timeout=2.0) as r:
            fst = json.loads(r.read().decode("utf-8"))
        fc = fst.get("gpu22")
    except Exception:
        pass

    with gpu22_lock:
        cur = dict(gpu22_cache["data"])
        if fc is not None:
            cur["feed_consumer"] = fc
        if ok:
            gpu22_cache["fail_streak"] = 0
            cur["reachable"] = True
            cur["loaded"] = bool(h.get("model_loaded", (ms or {}).get("loaded", False)))
            cur["worker_state"] = h.get("worker_state", "idle")
            cur["queued_jobs"] = int(h.get("queued_jobs", 0))
            cur["running_job"] = h.get("running_job")
            cur["gpu_memory"] = h.get("gpu_memory") or (ms or {}).get("gpu_memory")
            if ms is not None:
                cur["config"] = ms.get("config")
                cur["load_seconds"] = ms.get("load_seconds")
            elif not cur["loaded"]:
                cur["config"] = None
            cur.pop("error", None)
        else:
            gpu22_cache["fail_streak"] += 1
            if gpu22_cache["fail_streak"] >= 3:
                cur["reachable"] = False
                cur["loaded"] = False
                cur["worker_state"] = "offline"
                cur["error"] = err
        gpu22_cache["data"] = cur
        gpu22_cache["ts"] = time.time()
        return dict(cur)


def gpu22_poll_loop():
    while True:
        try:
            _poll_gpu22_once()
        except Exception:
            pass
        time.sleep(2.5)


def get_gpu22_cached(force: bool = False) -> dict:
    if force:
        return _poll_gpu22_once()
    with gpu22_lock:
        return dict(gpu22_cache["data"])


def get_feed_critic_cached() -> dict | None:
    now = time.time()
    if now - feed_critic_cache["ts"] < 5.0:
        return feed_critic_cache["data"]
    try:
        with urllib.request.urlopen("http://127.0.0.1:18090/api/status", timeout=1.2) as r:
            st = json.loads(r.read().decode("utf-8"))
        cr = st.get("critic") or {}
        data = {
            "scored_24h": cr.get("scored_24h", 0),
            "keeper_24h": cr.get("keeper_24h", 0),
            "ok_24h": cr.get("ok_24h", 0),
            "reject_24h": cr.get("reject_24h", 0),
            "keeper_rate_24h": cr.get("keeper_rate_24h", 0.0),
            "reject_rate_24h": cr.get("reject_rate_24h", 0.0),
            "avg_keep_24h": cr.get("avg_keep_24h", 0.0),
            "keeper_min_score": cr.get("keeper_min_score", 0.50),
            "feed_only_keepers": cr.get("feed_only_keepers", True),
            "imgs_per_min": st.get("imgs_per_min", 0.0),
            "online": cr.get("online"),
        }
        feed_critic_cache["data"] = data
        feed_critic_cache["ts"] = now
        return data
    except Exception:
        feed_critic_cache["ts"] = now
        return feed_critic_cache["data"]


def _new_node_entry(meta: dict, color: str) -> dict:
    return {
        "node_id": meta["node_id"],
        "node_name": meta.get("node_name") or meta["node_id"],
        "node_role": meta.get("node_role") or "8 Gen 3 Node",
        "ip": meta.get("ip") or "",
        "color": color,
        "last_seen": 0.0,
        "latest": None,
        "hi": deque(maxlen=720),    # ~36 min at 3s
        "lo": deque(maxlen=1440),   # 24h at 1-min buckets
        "cur_min": None,            # active 1-min accumulator
    }


def init_nodes():
    with lock:
        for i, m in enumerate(KNOWN_NODES):
            nodes_state[m["node_id"]] = _new_node_entry(m, m.get("color") or PALETTE[i % len(PALETTE)])
        if os.path.isfile(HISTORY_PATH):
            try:
                saved = json.load(open(HISTORY_PATH, "r", encoding="utf-8"))
                for nid, blob in (saved.get("nodes") or {}).items():
                    if nid not in nodes_state:
                        color = PALETTE[len(nodes_state) % len(PALETTE)]
                        nodes_state[nid] = _new_node_entry({
                            "node_id": nid,
                            "node_name": blob.get("node_name", nid),
                            "node_role": blob.get("node_role", "8 Gen 3 Node"),
                            "ip": blob.get("ip", ""),
                        }, color)
                    st = nodes_state[nid]
                    for pt in (blob.get("lo") or [])[-1440:]:
                        st["lo"].append(pt)
                    for pt in (blob.get("hi") or [])[-720:]:
                        st["hi"].append(pt)
            except Exception as e:
                print(f"[cluster-dash] history load warning: {e}", flush=True)


def save_history():
    with lock:
        dump = {"saved_at": time.time(), "nodes": {}}
        for nid, st in nodes_state.items():
            dump["nodes"][nid] = {
                "node_name": st["node_name"],
                "node_role": st["node_role"],
                "ip": st["ip"],
                "lo": list(st["lo"]),
                "hi": list(st["hi"])[-240:],  # last ~12 min hi-res
            }
    tmp = HISTORY_PATH + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(dump, f, separators=(",", ":"))
        os.replace(tmp, HISTORY_PATH)
    except Exception as e:
        print(f"[cluster-dash] history save warning: {e}", flush=True)


def persistence_loop():
    while True:
        time.sleep(60.0)
        save_history()


def _finalize_bucket(bucket: dict) -> dict:
    n = max(1, bucket["n"])
    out = {"ts": bucket["minute"] * 60 + 30}
    for k in SAMPLE_KEYS:
        cnt = bucket["cnt"].get(k, 0)
        out[k] = round(bucket["sum"][k] / cnt, 1) if cnt > 0 else None
    return out


def ingest_sample(payload: dict):
    nid = str(payload.get("node_id") or "").strip()
    if not nid:
        raise ValueError("node_id is required")
    now = time.time()
    pt = {
        "ts": round(now, 1),
        "cpu": payload.get("cpu_pct"),
        "npu": payload.get("npu_pct"),
        "gpu": payload.get("gpu_pct"),
        "ram": payload.get("ram_pct"),
        "temp_npu": payload.get("temp_npu_c"),
        "temp_cpu": payload.get("temp_cpu_c"),
        "temp_gpu": payload.get("temp_gpu_c"),
        "net_rx": payload.get("net_rx_kbps"),
        "net_tx": payload.get("net_tx_kbps"),
    }
    minute_idx = int(now // 60)

    with lock:
        if nid not in nodes_state:
            color = PALETTE[len(nodes_state) % len(PALETTE)]
            nodes_state[nid] = _new_node_entry(payload, color)
        st = nodes_state[nid]
        if payload.get("node_name"):
            st["node_name"] = str(payload["node_name"])
        if payload.get("node_role"):
            st["node_role"] = str(payload["node_role"])
        if payload.get("ip"):
            st["ip"] = str(payload["ip"])
        st["last_seen"] = now
        st["latest"] = payload
        st["hi"].append(pt)

        cur = st["cur_min"]
        if cur is not None and cur["minute"] != minute_idx:
            st["lo"].append(_finalize_bucket(cur))
            cur = None
        if cur is None:
            cur = {"minute": minute_idx, "n": 0, "sum": {k: 0.0 for k in SAMPLE_KEYS}, "cnt": {k: 0 for k in SAMPLE_KEYS}}
            st["cur_min"] = cur
        cur["n"] += 1
        for k in SAMPLE_KEYS:
            v = pt.get(k)
            if v is not None:
                cur["sum"][k] += float(v)
                cur["cnt"][k] += 1


def _downsample(pts: list[dict], max_pts: int) -> list[dict]:
    if len(pts) <= max_pts:
        return pts
    step = len(pts) / float(max_pts)
    out = []
    for i in range(max_pts):
        a = int(i * step)
        b = max(a + 1, int((i + 1) * step))
        chunk = pts[a:b]
        if not chunk:
            continue
        row = {"ts": chunk[-1]["ts"]}
        for k in SAMPLE_KEYS:
            vals = [p[k] for p in chunk if p.get(k) is not None]
            row[k] = round(sum(vals) / len(vals), 1) if vals else None
        out.append(row)
    return out


def _calc_stats(pts: list[dict]) -> dict:
    def avg_max(key):
        vals = [float(p[key]) for p in pts if p.get(key) is not None]
        if not vals:
            return None, None
        return round(sum(vals) / len(vals), 1), round(max(vals), 1)

    avg_cpu, max_cpu = avg_max("cpu")
    avg_npu, max_npu = avg_max("npu")
    avg_gpu, max_gpu = avg_max("gpu")
    avg_ram, max_ram = avg_max("ram")
    avg_tnpu, max_tnpu = avg_max("temp_npu")
    avg_tcpu, max_tcpu = avg_max("temp_cpu")
    avg_tgpu, max_tgpu = avg_max("temp_gpu")
    avg_rx, _ = avg_max("net_rx")
    avg_tx, _ = avg_max("net_tx")
    return {
        "samples": len(pts),
        "avg_cpu": avg_cpu, "max_cpu": max_cpu,
        "avg_npu": avg_npu, "max_npu": max_npu,
        "avg_gpu": avg_gpu, "max_gpu": max_gpu,
        "avg_ram": avg_ram, "max_ram": max_ram,
        "avg_temp_npu": avg_tnpu, "max_temp_npu": max_tnpu,
        "avg_temp_cpu": avg_tcpu, "max_temp_cpu": max_tcpu,
        "avg_temp_gpu": avg_tgpu, "max_temp_gpu": max_tgpu,
        "avg_net_rx": avg_rx, "avg_net_tx": avg_tx,
    }


def build_cluster_snapshot(window: str) -> dict:
    now = time.time()
    win_map = {
        "5m":  (300,   "hi", 120),
        "30m": (1800,  "hi", 180),
        "6h":  (21600, "lo", 200),
        "24h": (86400, "lo", 240),
    }
    span_s, src_key, max_pts = win_map.get(window, win_map["5m"])
    cutoff = now - span_s

    known_order = {m["node_id"]: i for i, m in enumerate(KNOWN_NODES)}
    nodes_out = []

    with lock:
        ordered_ids = sorted(nodes_state.keys(), key=lambda k: (known_order.get(k, 999), k))
        for nid in ordered_ids:
            st = nodes_state[nid]
            online = (now - st["last_seen"]) < 15.0 and st["latest"] is not None
            if src_key == "hi":
                raw_pts = [p for p in st["hi"] if p["ts"] >= cutoff]
            else:
                raw_pts = [p for p in st["lo"] if p["ts"] >= cutoff]
                if st["cur_min"] is not None:
                    cur_pt = _finalize_bucket(st["cur_min"])
                    if cur_pt["ts"] >= cutoff:
                        raw_pts.append(cur_pt)
                if not raw_pts:
                    raw_pts = [p for p in st["hi"] if p["ts"] >= cutoff]

            stats = _calc_stats(raw_pts)
            series = _downsample(raw_pts, max_pts)
            nodes_out.append({
                "node_id": st["node_id"],
                "node_name": st["node_name"],
                "node_role": st["node_role"],
                "ip": st["ip"],
                "color": st["color"],
                "online": online,
                "last_seen": st["last_seen"],
                "age_s": round(now - st["last_seen"], 1) if st["last_seen"] > 0 else None,
                "latest": st["latest"],
                "stats": stats,
                "series": series,
            })

    online_nodes = [n for n in nodes_out if n["online"]]

    def _mean(vals):
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 1) if vals else 0.0

    total_ram_used = round(sum((n["latest"].get("ram_used_mb") or 0.0) for n in online_nodes), 1)
    total_ram_total = round(sum((n["latest"].get("ram_total_mb") or 0.0) for n in online_nodes), 1)
    total_disk_used = round(sum((n["latest"].get("disk_data_used_gb") or 0.0) for n in online_nodes), 2)
    total_disk_total = round(sum((n["latest"].get("disk_data_total_gb") or 0.0) for n in online_nodes), 2)

    hottest_val = None
    hottest_node = ""
    for n in online_nodes:
        t = n["latest"].get("temp_max_c")
        if t is not None and (hottest_val is None or t > hottest_val):
            hottest_val = t
            hottest_node = n["node_name"]

    cluster = {
        "now": now,
        "window": window if window in win_map else "5m",
        "online_nodes": len(online_nodes),
        "total_nodes": len(nodes_out),
        "cur_avg_cpu": _mean([n["latest"].get("cpu_pct") for n in online_nodes]),
        "cur_avg_npu": _mean([n["latest"].get("npu_pct") for n in online_nodes]),
        "cur_avg_gpu": _mean([n["latest"].get("gpu_pct") for n in online_nodes]),
        "win_avg_cpu": _mean([n["stats"].get("avg_cpu") for n in online_nodes]),
        "win_avg_npu": _mean([n["stats"].get("avg_npu") for n in online_nodes]),
        "win_avg_gpu": _mean([n["stats"].get("avg_gpu") for n in online_nodes]),
        "win_avg_ram": _mean([n["stats"].get("avg_ram") for n in online_nodes]),
        "win_avg_temp_npu": _mean([n["stats"].get("avg_temp_npu") for n in online_nodes]),
        "total_ram_used_mb": total_ram_used,
        "total_ram_total_mb": total_ram_total,
        "ram_pct": round(total_ram_used / total_ram_total * 100.0, 1) if total_ram_total > 0 else 0.0,
        "total_disk_used_gb": total_disk_used,
        "total_disk_total_gb": total_disk_total,
        "disk_pct": round(total_disk_used / total_disk_total * 100.0, 1) if total_disk_total > 0 else 0.0,
        "hottest_temp_c": hottest_val,
        "hottest_node": hottest_node,
        "feed_critic": get_feed_critic_cached(),
        "gpu22": get_gpu22_cached(),
    }
    return {"cluster": cluster, "nodes": nodes_out}


class DashHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, ctype: str, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            if not os.path.isfile(HTML_PATH):
                self._send(500, "text/plain", b"dashboard.html missing")
                return
            with open(HTML_PATH, "rb") as f:
                self._send(200, "text/html; charset=utf-8", f.read())
            return

        if path == "/api/health":
            with lock:
                now = time.time()
                summary = {nid: round(now - st["last_seen"], 1) if st["last_seen"] > 0 else None for nid, st in nodes_state.items()}
            self._json(200, {"ok": True, "node_ages_s": summary})
            return

        if path == "/api/cluster":
            win = (qs.get("window") or ["5m"])[0]
            self._json(200, build_cluster_snapshot(win))
            return

        self._json(404, {"error": f"Not found: {path}"})

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/gpu22/load":
            try:
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(min(length, 64 * 1024)) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                req_body = {
                    "variant": payload.get("variant", "sdnq_int8"),
                    "resident": int(payload.get("resident", 8)),
                    "ahead": int(payload.get("ahead", 2)),
                    "compile": bool(payload.get("compile", True)),
                    "max_batch": int(payload.get("max_batch", 8)),
                    "tae_variant": payload.get("tae_variant", "taeqi2_1"),
                    "tae_device": payload.get("tae_device", "gpu"),
                    "cpu_threads": int(payload.get("cpu_threads", 8)),
                }
                req = urllib.request.Request(
                    f"{GPU22_URL}/model/load",
                    data=json.dumps(req_body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=60) as r:
                    res = json.loads(r.read().decode("utf-8"))
                # Clear drain flag on local Feed so GPU22 producer immediately resumes
                try:
                    urllib.request.urlopen(urllib.request.Request(
                        "http://127.0.0.1:18090/api/gpu22/drain",
                        data=b'{"drain":false}',
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    ), timeout=3).read()
                except Exception:
                    pass
                self._json(200, {"ok": True, "result": res, "gpu22": get_gpu22_cached(force=True)})
            except Exception as e:
                self._json(502, {"ok": False, "error": str(e), "gpu22": get_gpu22_cached(force=True)})
            return

        if parsed.path == "/api/gpu22/unload":
            t_start = time.time()
            cancelled_ids = []
            try:
                # 1. Tell local Feed producer to stop queuing any new batches immediately
                try:
                    urllib.request.urlopen(urllib.request.Request(
                        "http://127.0.0.1:18090/api/gpu22/drain",
                        data=b'{"drain":true}',
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    ), timeout=3).read()
                except Exception:
                    pass

                # 2. Cancel all queued (not running) jobs on .22, and wait for the running job to finish
                deadline = time.time() + 90.0
                res = None
                while time.time() < deadline:
                    try:
                        with urllib.request.urlopen(f"{GPU22_URL}/queue", timeout=3) as qr:
                            q = json.loads(qr.read().decode("utf-8"))
                        for qj in (q.get("queued_jobs") or []):
                            jid = qj.get("job_id")
                            if jid:
                                try:
                                    urllib.request.urlopen(urllib.request.Request(
                                        f"{GPU22_URL}/jobs/{jid}", method="DELETE"
                                    ), timeout=5).read()
                                    if jid not in cancelled_ids:
                                        cancelled_ids.append(jid)
                                except Exception:
                                    pass
                        if q.get("running_job") is not None or q.get("worker_state") == "running":
                            time.sleep(0.5)
                            continue
                    except Exception:
                        pass

                    # 3. Worker is idle -> call /model/unload (retry on 409 race)
                    try:
                        req = urllib.request.Request(
                            f"{GPU22_URL}/model/unload",
                            data=b"{}",
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=30) as r:
                            res = json.loads(r.read().decode("utf-8"))
                        break
                    except urllib.error.HTTPError as he:
                        if he.code == 409:
                            time.sleep(0.5)
                            continue
                        raise

                if res is None:
                    raise RuntimeError("unload timed out waiting for running job to finish")

                self._json(200, {
                    "ok": True,
                    "cancelled_queued": cancelled_ids,
                    "waited_s": round(time.time() - t_start, 2),
                    "result": res,
                    "gpu22": get_gpu22_cached(force=True),
                })
            except Exception as e:
                self._json(502, {"ok": False, "cancelled_queued": cancelled_ids, "error": str(e), "gpu22": get_gpu22_cached(force=True)})
            finally:
                # Safe to clear drain once unloaded (producer sees model_loaded=false and stays silent)
                try:
                    urllib.request.urlopen(urllib.request.Request(
                        "http://127.0.0.1:18090/api/gpu22/drain",
                        data=b'{"drain":false}',
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    ), timeout=3).read()
                except Exception:
                    pass
            return

        if parsed.path == "/api/ingest":
            try:
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(min(length, 256 * 1024))
                payload = json.loads(raw.decode("utf-8"))
                ingest_sample(payload)
                self._json(200, {"ok": True})
            except Exception as e:
                self._json(400, {"ok": False, "error": str(e)})
            return
        self._json(404, {"error": f"Not found: {parsed.path}"})


if __name__ == "__main__":
    init_nodes()
    threading.Thread(target=persistence_loop, daemon=True).start()
    threading.Thread(target=gpu22_poll_loop, daemon=True).start()
    print(f"[cluster-dash] listening on {LISTEN_HOST}:{LISTEN_PORT}", flush=True)
    srv = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), DashHandler)
    srv.serve_forever()
