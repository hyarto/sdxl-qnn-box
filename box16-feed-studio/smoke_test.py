#!/usr/bin/env python3
"""Non-destructive API contract smoke test for Box .16 Feed Studio (:18090).

Safe to run against production both BEFORE and AFTER refactoring:
- Never modifies config, never starts/stops workers, never deletes tasks, never triggers HF uploads.
- Verifies status codes, JSON schemas, media serving, CORS headers, and error codes.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def http_req(base: str, method: str, path: str, body=None, timeout: float = 15.0):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"User-Agent": "feed-smoke-test/1.0"}
    if body is not None:
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, headers=hdrs, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            ms = (time.perf_counter() - t0) * 1000.0
            return r.status, dict(r.headers), raw, ms
    except urllib.error.HTTPError as e:
        raw = e.read()
        ms = (time.perf_counter() - t0) * 1000.0
        return e.code, dict(e.headers), raw, ms


def run_smoke(base: str) -> int:
    base = base.rstrip("/")
    passed = 0
    failed = 0

    def check(name: str, fn):
        nonlocal passed, failed
        try:
            detail = fn()
            passed += 1
            print(f"[PASS] {name:34s} | {detail}")
        except Exception as e:
            failed += 1
            print(f"[FAIL] {name:34s} | {type(e).__name__}: {e}")

    # 1. HTML Console
    def t_ui():
        code, hdrs, raw, ms = http_req(base, "GET", "/")
        assert code == 200, f"HTTP {code}"
        txt = raw.decode("utf-8", errors="ignore")
        assert "btnAutoDrop" in txt and "feed-grid" in txt, "Missing expected UI markers"
        return f"200 ({len(raw)}B, {ms:.0f}ms)"
    check("GET / (console HTML)", t_ui)

    # 2. /api/ping
    def t_ping():
        code, hdrs, raw, ms = http_req(base, "GET", "/api/ping")
        assert code == 200, f"HTTP {code}"
        d = json.loads(raw)
        for k in ("ok", "latest_seq", "product_count", "product_bytes", "running", "active_model"):
            assert k in d, f"missing key {k}"
        assert d["ok"] is True
        return f"seq={d['latest_seq']} prod={d['product_count']} running={d['running']} ({ms:.0f}ms)"
    check("GET /api/ping", t_ping)

    # 3. /api/status
    status_snap = {}
    def t_status():
        nonlocal status_snap
        code, hdrs, raw, ms = http_req(base, "GET", "/api/status")
        assert code == 200, f"HTTP {code}"
        d = json.loads(raw)
        for k in ("latest_seq", "product_count", "critic", "gpu22", "disk_data", "active_task", "running"):
            assert k in d, f"missing key {k}"
        cr = d["critic"]
        for ck in ("enabled", "auto_drop_reject", "feed_only_keepers", "reject_fused_c", "keeper_min_score", "scored_24h"):
            assert ck in cr, f"missing critic.{ck}"
        status_snap = d
        return f"rate={d.get('imgs_per_min')}/m critic_drop={cr['auto_drop_reject']} g22_active={d['gpu22'].get('active')} ({ms:.0f}ms)"
    check("GET /api/status", t_status)

    # 4. /api/config (secret masking check!)
    def t_config():
        code, hdrs, raw, ms = http_req(base, "GET", "/api/config")
        assert code == 200, f"HTTP {code}"
        d = json.loads(raw)
        for k in ("openai", "hf", "product", "worker", "critic", "preference"):
            assert k in d, f"missing key {k}"
        if d["hf"].get("has_token"):
            assert "***" in d["hf"]["token"], "HF token not masked!"
        if d["openai"].get("has_api_key"):
            assert "***" in d["openai"]["api_key"], "OpenAI key not masked!"
        return f"keys_masked=True auto_drop={d['critic'].get('auto_drop_reject')} ({ms:.0f}ms)"
    check("GET /api/config (masked)", t_config)

    # 5. /api/tasks
    active_task = None
    def t_tasks():
        nonlocal active_task
        code, hdrs, raw, ms = http_req(base, "GET", "/api/tasks")
        assert code == 200, f"HTTP {code}"
        d = json.loads(raw)
        assert isinstance(d.get("tasks"), list) and len(d["tasks"]) >= 1
        active_task = next((t for t in d["tasks"] if t.get("active")), d["tasks"][0])
        for k in ("id", "name", "dimensions", "dimensions_text", "total_combinations"):
            assert k in active_task, f"missing task key {k}"
        return f"count={len(d['tasks'])} active='#{active_task['id']} {active_task['name']}' ({ms:.0f}ms)"
    check("GET /api/tasks", t_tasks)

    # 6. /api/feed/manifest (default, only_keepers=1, all_grades=1)
    first_webp_url = None
    def t_manifest():
        nonlocal first_webp_url
        code, hdrs, raw, ms = http_req(base, "GET", "/api/feed/manifest?limit=5&all_grades=1")
        assert code == 200, f"HTTP {code}"
        d = json.loads(raw)
        for k in ("latest_seq", "product_bytes", "only_keepers", "count", "items"):
            assert k in d, f"missing key {k}"
        if d["items"]:
            it = d["items"][0]
            for ik in ("id", "seq", "prompt", "webp_url", "critic_status", "marked"):
                assert ik in it, f"missing item key {ik}"
            first_webp_url = it.get("webp_url")
        code2, _, raw2, _ = http_req(base, "GET", "/api/feed/manifest?limit=5&only_keepers=1")
        assert code2 == 200
        d2 = json.loads(raw2)
        assert d2["only_keepers"] is True
        return f"all_cnt={d['count']} keepers_cnt={d2['count']} latest_seq={d['latest_seq']} ({ms:.0f}ms)"
    check("GET /api/feed/manifest", t_manifest)

    # 7. /media/webp/...
    def t_webp():
        assert first_webp_url, "No webp_url returned in manifest"
        code, hdrs, raw, ms = http_req(base, "GET", first_webp_url)
        assert code == 200, f"HTTP {code}"
        assert raw[:4] == b"RIFF" and raw[8:12] == b"WEBP", "Not a valid WebP header"
        return f"200 RIFF/WEBP ({len(raw)}B, {ms:.0f}ms)"
    check("GET /media/webp/<latest>", t_webp)

    # 8. /api/critic/status
    def t_critic():
        code, hdrs, raw, ms = http_req(base, "GET", "/api/critic/status")
        assert code == 200, f"HTTP {code}"
        d = json.loads(raw)
        assert "config" in d and "stats" in d
        return f"online={d['stats'].get('online')} last_seq={d['stats'].get('last_scored_seq')} ({ms:.0f}ms)"
    check("GET /api/critic/status", t_critic)

    # 9. /api/preference/stats
    def t_pref():
        code, hdrs, raw, ms = http_req(base, "GET", "/api/preference/stats")
        assert code == 200, f"HTTP {code}"
        d = json.loads(raw)
        assert "config" in d and "total_marks" in d and "top_attrs" in d
        return f"total_marks={d['total_marks']} ({ms:.0f}ms)"
    check("GET /api/preference/stats", t_pref)

    # 10. /api/marks & export.jsonl
    def t_marks():
        code, _, raw, ms = http_req(base, "GET", "/api/marks?limit=5")
        assert code == 200, f"HTTP {code}"
        d = json.loads(raw)
        assert "count" in d and "items" in d
        code2, _, raw2, _ = http_req(base, "GET", "/api/marks/export.jsonl")
        assert code2 == 200, f"export HTTP {code2}"
        return f"marks={d['count']} export={len(raw2)}B ({ms:.0f}ms)"
    check("GET /api/marks + export.jsonl", t_marks)

    # 11. /api/internal/pending_pngs
    def t_pending():
        code, _, raw, ms = http_req(base, "GET", "/api/internal/pending_pngs?limit=5")
        assert code == 200, f"HTTP {code}"
        d = json.loads(raw)
        assert "count" in d and "items" in d
        return f"pending_sample={d['count']} ({ms:.0f}ms)"
    check("GET /api/internal/pending_pngs", t_pending)

    # 12. POST /api/tasks/preview_prompts (pure read-only computation)
    def t_preview():
        payload = {
            "prompt_prefix": "editorial photo",
            "dimensions_text": "[pose]\nstanding\nwalking\n\n[light]\nsunlight\ngolden hour",
            "count": 3,
        }
        code, _, raw, ms = http_req(base, "POST", "/api/tasks/preview_prompts", body=payload)
        assert code == 200, f"HTTP {code}"
        d = json.loads(raw)
        assert len(d.get("prompts") or []) == 3 and d.get("total_combinations") == 4
        return f"prompts=3 combos={d['total_combinations']} ({ms:.0f}ms)"
    check("POST /api/tasks/preview_prompts", t_preview)

    # 13. Negative cases: 404 unknown route + CORS OPTIONS
    def t_neg():
        code, hdrs, _, _ = http_req(base, "GET", "/api/does_not_exist_12345")
        assert code == 404, f"expected 404 got {code}"
        code2, hdrs2, _, _ = http_req(base, "OPTIONS", "/api/status")
        assert code2 == 204, f"expected 204 got {code2}"
        assert hdrs2.get("Access-Control-Allow-Origin") == "*"
        return "404=OK OPTIONS/CORS=204"
    check("404 + OPTIONS CORS", t_neg)

    # 14. Story Theater UI & APIs
    def t_stories():
        code, _, raw, ms = http_req(base, "GET", "/stories")
        assert code == 200 and b"story_theater" not in raw or b"Story Theater" in raw
        code2, _, raw2, ms2 = http_req(base, "GET", "/api/stories/status")
        assert code2 == 200, f"HTTP {code2}"
        st = json.loads(raw2)
        assert st.get("ok") is True and st.get("worker_started") is True
        code3, _, raw3, _ = http_req(base, "GET", "/api/stories?limit=5")
        assert code3 == 200
        ls = json.loads(raw3)
        assert isinstance(ls.get("episodes"), list)
        return f"html={len(raw)}B worker=True llm={st.get('effective_llm_model')} eps={len(ls['episodes'])} ({ms2:.0f}ms)"
    check("GET /stories + /api/stories", t_stories)

    # 15. Story BM25 Search, Topics Catalog & Duplicate Detection
    def t_story_search():
        import urllib.parse
        code, _, raw, ms = http_req(base, "GET", "/api/stories/topics?limit=50")
        assert code == 200, f"topics HTTP {code}"
        tp = json.loads(raw)
        assert tp.get("ok") is True and isinstance(tp.get("topics"), list)
        q = urllib.parse.quote("博尔赫斯 地图 遗忘")
        code2, _, raw2, ms2 = http_req(base, "GET", f"/api/stories/search?q={q}&limit=5")
        assert code2 == 200, f"search HTTP {code2}"
        sr = json.loads(raw2)
        assert sr.get("ok") is True and sr.get("count", 0) >= 1, f"expected Borges match, got {sr}"
        top = sr["matches"][0]
        assert top["bm25_score"] > 0 and top["similarity"] >= 0.45, f"weak match: {top}"
        code3, _, raw3, _ = http_req(base, "POST", "/api/stories/check_duplicate", body={
            "title": "博尔赫斯与1:1帝国地图",
            "theme": "博尔赫斯 富内斯 神经网络压缩 遗忘",
        })
        assert code3 == 200, f"check_dup HTTP {code3}"
        cd = json.loads(raw3)
        assert cd.get("duplicate") is True, f"expected duplicate=True: {cd}"
        code4, _, raw4, _ = http_req(base, "POST", "/api/stories/check_duplicate", body={
            "title": "量子隧穿与恒星核聚变",
            "theme": "太阳核心质子如何靠量子力学穿越库仑势垒",
        })
        assert code4 == 200
        cd2 = json.loads(raw4)
        assert cd2.get("duplicate") is False, f"unexpected false positive: {cd2}"
        return f"topics={tp['count']} top_sim={top['similarity']} dup=True fresh=False ({ms2:.1f}ms)"
    check("Story BM25 search + dedup API", t_story_search)

    # 16. Story Bundle ZIP download check
    def t_story_bundle():
        code, _, raw, _ = http_req(base, "GET", "/api/stories?limit=10")
        assert code == 200
        eps = json.loads(raw).get("episodes") or []
        ready_ep = next((e for e in eps if e.get("bundle_url")), None)
        assert ready_ep is not None, "no ready episode with bundle_url"
        code2, hdrs2, raw2, ms2 = http_req(base, "GET", ready_ep["bundle_url"])
        assert code2 == 200, f"bundle HTTP {code2}"
        assert raw2[:4] == b"PK\x03\x04", "Not a valid ZIP header"
        return f"200 ZIP ({len(raw2)/1024:.0f}KB, {ms2:.0f}ms)"
    check("GET /api/stories/<id>/bundle.zip", t_story_bundle)

    # 17. POST /api/stories/submit_ini (dry_run multi-chapter + closeup anchor + BM25 check)
    def t_submit_ini():
        sample_ini = (
            "SERIES: 测试长剧本\n"
            "PRESET: lyra_philosophy\n"
            "KIND: essay\n"
            "AUTHOR: Lyra 亲笔\n"
            "ANCHOR: 23yo woman Lyra, cream sweater, pleated skirt, sheer tights, brown loafers\n"
            "ANCHOR_CLOSEUP: 23yo woman Lyra, cream sweater, round glasses\n\n"
            "[CHAPTER 1]\n"
            "TITLE: 量子隧穿与恒星火种\n"
            "THEME: 量子隧穿效应如何让太阳核心在经典物理不可能的温度下点燃核聚变\n"
            "TAKEAWAY: 太阳之所以发光，靠的不是蛮力翻山，而是粒子借不确定性穿墙而过。\n\n"
            "[PANEL 1]\n"
            "FRAMING: 35mm vertical full-body shot\n"
            "ACTION: standing by sunlit desk\n"
            "MOOD: playful\n"
            "DIALOGUE: 如果只按牛顿力学算，太阳核心温度根本不够点燃核聚变。\n"
            "SPEECH: Under classical physics alone, the core of the Sun is actually too cool to ignite fusion.\n\n"
            "[PANEL 2]\n"
            "SHOT: closeup\n"
            "FRAMING: 85mm shoulder-up close-up portrait\n"
            "ACTION: adjusting round glasses with a bright smile\n"
            "MOOD: warm\n"
            "DIALOGUE: 救场的正是量子隧穿——质子不是翻过势垒，而是直接穿墙。\n"
            "SPEECH: Quantum tunneling saves the day: protons do not climb the barrier, they slip straight through it.\n"
        )
        code, _, raw, ms = http_req(base, "POST", "/api/stories/submit_ini", body={
            "ini": sample_ini, "dry_run": True, "reject_duplicate": True,
        })
        assert code == 200, f"submit_ini dry_run HTTP {code}: {raw[:200]}"
        d = json.loads(raw)
        assert d.get("ok") is True and d.get("episode_count") == 1 and d.get("total_panels") == 2
        p2_prompt = d["episodes"][0]["panels"][1]["prompt"]
        assert "loafers" not in p2_prompt and "round glasses" in p2_prompt, f"closeup anchor failed: {p2_prompt}"
        assert d["duplicate_check"]["duplicate"] is False
        return f"dry_run=1ep/2p closeup_anchor=OK dup=False ({ms:.1f}ms)"
    check("POST /api/stories/submit_ini", t_submit_ini)

    # 18. GET /api/stories/wishlist
    def t_wishlist():
        code, _, raw, ms = http_req(base, "GET", "/api/stories/wishlist")
        assert code == 200, f"wishlist HTTP {code}: {raw[:200]}"
        d = json.loads(raw)
        assert d.get("ok") is True and isinstance(d.get("series"), list) and isinstance(d.get("items"), list)
        return f"series={len(d['series'])} total={d.get('total')} done={d.get('done')} queued={d.get('queued')} ({ms:.1f}ms)"
    check("GET /api/stories/wishlist", t_wishlist)

    print(f"\nSUMMARY: {passed} passed, {failed} failed (target={base})")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://192.168.124.16:18090")
    args = ap.parse_args()
    sys.exit(run_smoke(args.url))
