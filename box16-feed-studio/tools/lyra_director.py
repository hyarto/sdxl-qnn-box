#!/usr/bin/env python3
"""Lyra Quick Director CLI (lyra_director.py) — zero-dependency INI screenplay runner, wishlist & archiver.

Usage:
  python lyra_director.py topics                              # List all covered topics on Box .16
  python lyra_director.py search "博尔赫斯 地图"               # Live BM25 + CJK bigram search
  python lyra_director.py wish list [--series heidegger]      # Browse salon wishlist & progress
  python lyra_director.py wish next --series heidegger -n 3   # Show next queued episodes to film
  python lyra_director.py wish add --series salon_inbox --title "..." --angle "..."
  python lyra_director.py check  draft.story.ini              # Lint + multi-chapter preview + BM25 dedup
  python lyra_director.py shoot  draft.story.ini --wait --wish HDG-01,HDG-02,HDG-03
  python lyra_director.py template series -o ep.story.ini
  python lyra_director.py sync-corpus                         # Pull Box .16 director_corpus.jsonl locally
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_SERVER = os.environ.get("LYRA_STORY_SERVER", "http://192.168.124.16:18090").rstrip("/")
HERE = os.path.dirname(os.path.abspath(__file__))
ARCHIVE_DIR = os.path.join(HERE, "scripts")
CORPUS_PATH = os.path.join(HERE, "director_corpus.jsonl")
WISHLIST_PATH = os.path.join(HERE, "wishlist.json")
WISHLIST_MD_PATH = os.path.join(HERE, "WISHLIST.md")

TEMPLATES = {
    "essay": """# Lyra Thinking Salon Director Script (.story.ini)
TITLE: <4-14字中文标题>
PRESET: lyra_philosophy
KIND: essay
AUTHOR: Lyra 亲笔
THEME: <一句话说明本集核心哲学/文学/科学命题>
SUMMARY: <1-2句中文梗概，显示在剧场书架卡片上>
TAKEAWAY: <1-2句「今日一念」，末格金框展示>
ANCHOR: 23yo East Asian woman Lyra, warm amber eyes, wavy midnight-blue hair with mint-teal tips, small gold lyre hairpin, thin gold round glasses, cream cable-knit sweater over white collared shirt, charcoal pleated mini skirt, sheer black tights, glossy brown loafers
ANCHOR_CLOSEUP: 23yo East Asian woman Lyra, warm amber eyes, wavy midnight-blue hair with mint-teal tips, small gold lyre hairpin, thin gold round glasses, cream cable-knit sweater over white collared shirt
CHOICE1: <延伸讨论分支 1>
CHOICE2: <延伸讨论分支 2>

[PANEL 1]
FRAMING: 35mm candid vertical full-body shot
ACTION: standing in a sunlit independent bookstore aisle holding an open paperback, warm playful smile
SPEAKER: Lyra
MOOD: playful
DIALOGUE: <开场抛砖引玉的中文台词，1-3句>
SPEECH: <Natural spoken English matching Panel 1, concise 1-2 sentences, no markdown.>

[PANEL 2]
FRAMING: 50mm vertical three-quarter seated shot
ACTION: seated at a sunlit oak table with ceramic coffee cup, legs neatly crossed in sheer tights and loafers, leaning slightly forward
SPEAKER: Lyra
MOOD: warm
DIALOGUE: <展开核心洞见与类比的中文台词>
SPEECH: <Natural spoken English matching Panel 2.>

[PANEL 3]
SHOT: closeup
FRAMING: 85mm intimate shoulder-up close-up portrait
ACTION: fingers lightly adjusting thin gold round glasses, curious bright amber eyes, soft warm bokeh behind
SPEAKER: Lyra
MOOD: tender
DIALOGUE: <最打动人的转折或哲学细节>
SPEECH: <Natural spoken English matching Panel 3.>

[PANEL 4]
FRAMING: 50mm candid full-body vertical shot
ACTION: standing by warm doorway bathed in golden light, holding the book to her chest, smiling gently back over shoulder
SPEAKER: Lyra
MOOD: firm
DIALOGUE: <收束落地并留给读者余味的尾声>
SPEECH: <Natural spoken English closing line.>
""",
    "story": """# Lyra Atmospheric Story Script (.story.ini)
TITLE: <情景小剧场标题>
PRESET: lyra_jirai
KIND: story
AUTHOR: Lyra 亲笔
THEME: <场景 + 穿搭 + 互动氛围>
SUMMARY: <1-2句剧情简介>
TAKEAWAY: <可选的一句随感小记>
ANCHOR: 23yo East Asian woman Lyra, warm amber eyes, wavy dark navy hair with mint-teal tips, gold lyre hairpin, Jirai-kei ruffled dark-navy sailor blouse with black velvet bow and lace choker, high-waist pleated mini skirt, lace-trimmed knee socks, chunky platform Mary Jane shoes
ANCHOR_CLOSEUP: 23yo East Asian woman Lyra, warm amber eyes, wavy dark navy hair with mint-teal tips, gold lyre hairpin, Jirai-kei ruffled dark-navy sailor blouse with velvet bow and lace choker
CHOICE1: <分支 1>
CHOICE2: <分支 2>

[PANEL 1]
FRAMING: 35mm candid vertical full-body shot
ACTION: waiting under glowing café awning on a rainy neon street holding a clear umbrella, bright amused smile
SPEAKER: Lyra
MOOD: playful
DIALOGUE: <开场台词>
SPEECH: <Natural spoken English line 1.>

[PANEL 2]
FRAMING: 50mm vertical seated knee-up shot
ACTION: seated in a warm window booth stirring iced latte, pleated skirt and lace knee socks visible beside table
SPEAKER: Lyra
MOOD: warm
DIALOGUE: <互动台词>
SPEECH: <Natural spoken English line 2.>
""",
    "series": """# Super-Long Multi-Chapter Director Script (.story.ini)
# Supports [CHAPTER N] with per-chapter outfit/location changes OR continuous [PANEL 1..20] auto-chunking!
SERIES: <长篇系列总标题>
PRESET: lyra_philosophy
KIND: essay
AUTHOR: Lyra 亲笔
ANCHOR: 23yo East Asian woman Lyra, warm amber eyes, wavy midnight-blue hair with mint-teal tips, small gold lyre hairpin, thin gold round glasses, tailored charcoal blazer over white shirt, pleated mini skirt, sheer charcoal tights, brown leather loafers
ANCHOR_CLOSEUP: 23yo East Asian woman Lyra, warm amber eyes, wavy midnight-blue hair with mint-teal tips, small gold lyre hairpin, thin gold round glasses, tailored charcoal blazer over white shirt

[CHAPTER 1]
TITLE: 上篇 · <第一话标题>
THEME: <第一话核心选题>
SUMMARY: <第一话梗概>
TAKEAWAY: <第一话今日一念>
CHOICE1: 进入下篇
CHOICE2: 换个轻松话题

[PANEL 1]
FRAMING: 35mm candid vertical full-body shot
ACTION: standing beside tall bookshelves holding an open volume, warm golden afternoon light
SPEAKER: Lyra
MOOD: playful
DIALOGUE: <第一话第 1 镜中文>
SPEECH: <Chapter 1 panel 1 natural English.>

[PANEL 2]
SHOT: closeup
FRAMING: 85mm intimate shoulder-up close-up portrait
ACTION: tapping glasses lightly with a thoughtful smile
SPEAKER: Lyra
MOOD: warm
DIALOGUE: <第一话第 2 镜中文>
SPEECH: <Chapter 1 panel 2 natural English.>

[CHAPTER 2]
TITLE: 下篇 · <第二话标题>
# Optional outfit/location change for Chapter 2:
ANCHOR: 23yo East Asian woman Lyra, warm amber eyes, wavy midnight-blue hair with mint-teal tips, gold lyre hairpin, silver headphones around neck, navy V-neck knit vest over white blouse, pleated mini skirt, white ribbed knee socks, platform loafers, rainy night engineering study with warm desk lamp
ANCHOR_CLOSEUP: 23yo East Asian woman Lyra, warm amber eyes, wavy midnight-blue hair with mint-teal tips, gold lyre hairpin, silver headphones around neck, navy V-neck knit vest over white blouse, warm desk lamp
THEME: <第二话核心选题>
SUMMARY: <第二话梗概>
TAKEAWAY: <第二话今日一念>
CHOICE1: <续拍分支 1>
CHOICE2: <续拍分支 2>

[PANEL 1]
FRAMING: 50mm vertical seated three-quarter shot
ACTION: seated at late-night wooden desk with warm lamp and glowing blue hardware modules behind
SPEAKER: Lyra
MOOD: tender
DIALOGUE: <第二话第 1 镜中文>
SPEECH: <Chapter 2 panel 1 natural English.>

[PANEL 2]
FRAMING: 35mm candid vertical full-body shot
ACTION: leaning back against bookshelf holding a warm mug, relaxed triumphant grin
SPEAKER: Lyra
MOOD: firm
DIALOGUE: <第二话第 2 镜中文>
SPEECH: <Chapter 2 panel 2 natural English.>
""",
}


def _http_json(url: str, method: str = "GET", body=None, timeout: float = 30.0) -> tuple[int, dict]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    hdrs = {"User-Agent": "lyra-director/1.0", "Accept": "application/json"}
    if body is not None:
        hdrs["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"error": raw}


def _slug(s: str) -> str:
    ascii_part = re.sub(r"[^a-zA-Z0-9]+", "_", (s or "")).strip("_").lower()
    if ascii_part:
        return ascii_part[:36]
    # Keep safe Chinese/alnum slug if title is pure CJK
    cjk = re.sub(r"[^\w\u4e00-\u9fff]+", "_", (s or "episode")).strip("_")
    return cjk[:24] or "episode"


def _archive_local_script(src_path: str, ini_text: str, resp: dict):
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    eps = resp.get("episodes") or []
    first_title = eps[0].get("title", "episode") if eps else "episode"
    ep_ids = [e.get("id", "") for e in eps]
    day = time.strftime("%Y-%m-%d")
    base = f"{day}_{ep_ids[0] if ep_ids else 'ep'}_{_slug(first_title)}.story.ini"
    dst = os.path.join(ARCHIVE_DIR, base)
    abs_src = os.path.abspath(src_path)
    if os.path.dirname(abs_src) != os.path.abspath(ARCHIVE_DIR):
        with open(dst, "w", encoding="utf-8", newline="\n") as f:
            f.write(ini_text.strip() + "\n")
    else:
        dst = abs_src

    rec = {
        "ts": time.time(),
        "date": day,
        "script_file": os.path.relpath(dst, HERE).replace("\\", "/"),
        "episode_ids": ep_ids,
        "episode_count": resp.get("episode_count", len(eps)),
        "total_panels": resp.get("total_panels", 0),
        "titles": [e.get("title", "") for e in eps],
        "raw_ini": ini_text.strip(),
    }
    with open(CORPUS_PATH, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return dst


def cmd_topics(args):
    url = f"{args.server}/api/stories/topics?limit={args.limit}"
    if args.kind:
        url += f"&kind={urllib.parse.quote(args.kind)}"
    code, d = _http_json(url)
    if code != 200:
        print(f"ERROR HTTP {code}: {d}", file=sys.stderr)
        return 1
    topics = d.get("topics") or []
    print(f"=== Covered Topics ({len(topics)}) @ {args.server} ===")
    for i, t in enumerate(topics, start=1):
        star = "★ " if t.get("starred") else ""
        brief = (t.get("takeaway") or t.get("summary") or t.get("theme") or "")[:72]
        print(f"{i:3d}. [{t['id']}] {star}《{t['title']}》 ({t.get('kind')}/{t.get('author')})")
        if brief:
            print(f"     {brief}")
    return 0


def cmd_search(args):
    q = " ".join(args.query).strip()
    url = f"{args.server}/api/stories/search?q={urllib.parse.quote(q)}&limit={args.limit}"
    code, d = _http_json(url)
    if code != 200:
        print(f"ERROR HTTP {code}: {d}", file=sys.stderr)
        return 1
    matches = d.get("matches") or []
    print(f"=== BM25 Search: '{q}' ({len(matches)}/{d.get('total_corpus', 0)} matched) ===")
    if not matches:
        print("  (0 hits — topic looks completely fresh!)")
        return 0
    for m in matches:
        flag = " [⚠ LIKELY DUP]" if m.get("is_likely_duplicate") else ""
        terms = ", ".join(m.get("matched_terms") or [])
        print(f"  - [{m['id']}] 《{m['title']}》 sim={m['similarity']:.2f} bm25={m['bm25_score']:.2f}{flag}")
        if terms:
            print(f"    matched: {terms}")
    return 0


def cmd_check(args):
    ini_text = open(args.file, "r", encoding="utf-8").read()
    code, d = _http_json(
        f"{args.server}/api/stories/submit_ini",
        method="POST",
        body={
            "ini": ini_text,
            "dry_run": True,
            "max_panels_per_ep": args.chunk,
            "duplicate_threshold": args.threshold,
        },
    )
    if code != 200:
        print(f"CHECK FAILED (HTTP {code}): {d.get('error') or d}", file=sys.stderr)
        return 1
    dup = d.get("duplicate_check") or {}
    print(f"=== INI Pre-Flight Check: {args.file} ===")
    print(f"  Episodes: {d['episode_count']} | Total panels: {d['total_panels']} | Max/ep: {args.chunk}")
    dup_flag = "⚠ DUPLICATE DETECTED" if dup.get("duplicate") else "✅ FRESH TOPIC"
    print(f"  BM25 Dedup: {dup_flag} (max_similarity={dup.get('max_similarity', 0.0):.3f}, threshold={args.threshold})")
    for m in (dup.get("matches") or [])[:3]:
        print(f"    nearest: [{m['id']}] 《{m['title']}》 sim={m['similarity']:.2f} terms={m.get('matched_terms', [])[:6]}")
    for i, ep in enumerate(d.get("episodes") or [], start=1):
        print(f"\n  Episode {i}: 《{ep['title']}》 ({len(ep['panels'])} panels, preset={ep['preset']}, author={ep['author']})")
        for p in ep["panels"]:
            cu = " [CLOSEUP-ANCHOR]" if p.get("is_closeup") else ""
            print(f"    P{p['idx']} [{p['mood']}] ({len(p['prompt'])}ch){cu}: {p['dialogue'][:48]}")
            if p.get("speech"):
                print(f"       EN: {p['speech'][:72]}")
    warns = d.get("warnings") or []
    if warns:
        print("\n  Warnings:")
        for w in warns:
            print(f"    ⚠ {w}")
    return 2 if (dup.get("duplicate") and not args.allow_dup) else 0


def cmd_shoot(args):
    ini_text = open(args.file, "r", encoding="utf-8").read()
    code, d = _http_json(
        f"{args.server}/api/stories/submit_ini",
        method="POST",
        body={
            "ini": ini_text,
            "dry_run": False,
            "reject_duplicate": not args.force,
            "duplicate_threshold": args.threshold,
            "max_panels_per_ep": args.chunk,
        },
        timeout=45.0,
    )
    if code == 409:
        print(f"BLOCKED BY BM25 DEDUP (HTTP 409): {d.get('error')}", file=sys.stderr)
        for m in (d.get("matches") or [])[:3]:
            print(f"  - [{m['id']}] 《{m['title']}》 sim={m['similarity']:.2f}", file=sys.stderr)
        print("Re-run with --force to override if intentional.", file=sys.stderr)
        return 2
    if code != 200:
        print(f"SUBMIT FAILED (HTTP {code}): {d.get('error') or d}", file=sys.stderr)
        return 1

    archived_path = _archive_local_script(args.file, ini_text, d)
    eps = d.get("episodes") or []
    print(f"✅ Submitted {d['episode_count']} episode(s) / {d['total_panels']} panels!")
    print(f"📁 Local script archived: {archived_path}")
    for e in eps:
        print(f"   - {e['id']} | 《{e['title']}》 | status={e['status']}")

    if getattr(args, "wish", ""):
        wish_ids = [w.strip() for w in args.wish.split(",") if w.strip()]
        rel_script = os.path.relpath(archived_path, HERE).replace("\\", "/")
        _mark_wishes_from_episodes(wish_ids, eps, rel_script, server=args.server)

    if not args.wait:
        return 0

    print("\n⏳ Waiting for VIP 0.75B SR + Box .15 Lyra TTS + Bundle + HF archive...")
    ep_ids = [e["id"] for e in eps]
    t0 = time.time()
    while time.time() - t0 < args.timeout:
        all_done = True
        lines = []
        for eid in ep_ids:
            _, info = _http_json(f"{args.server}/api/stories/{eid}", timeout=15.0)
            st = info.get("status")
            if st not in ("ready", "error"):
                all_done = False
            lines.append(
                f"{eid}: {st} img={info.get('ready_panels')}/{info.get('panel_count')} "
                f"aud={info.get('audio_panels')}/{info.get('panel_count')} hf={info.get('hf_archived')} ({info.get('stage_detail', '')})"
            )
        print(f"  [{time.time()-t0:5.1f}s] " + " | ".join(lines), flush=True)
        if all_done:
            break
        time.sleep(5)
    return 0


def cmd_template(args):
    txt = TEMPLATES[args.kind]
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8", newline="\n") as f:
            f.write(txt)
        print(f"Wrote {args.kind} template -> {args.output}")
    else:
        print(txt)
    return 0


def cmd_sync_corpus(args):
    url = f"{args.server}/api/stories/corpus.jsonl"
    req = urllib.request.Request(url, headers={"User-Agent": "lyra-director/1.0"})
    with urllib.request.urlopen(req, timeout=30.0) as r:
        remote_lines = [ln for ln in r.read().decode("utf-8").splitlines() if ln.strip()]
    seen = set()
    existing = []
    if os.path.isfile(CORPUS_PATH):
        for ln in open(CORPUS_PATH, "r", encoding="utf-8"):
            if not ln.strip():
                continue
            existing.append(ln.strip())
            try:
                seen.add(tuple(json.loads(ln).get("episode_ids") or []))
            except Exception:
                pass
    added = 0
    for ln in remote_lines:
        try:
            key = tuple(json.loads(ln).get("episode_ids") or [])
        except Exception:
            key = None
        if key and key in seen:
            continue
        existing.append(ln)
        if key:
            seen.add(key)
        added += 1
    with open(CORPUS_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(existing) + ("\n" if existing else ""))
    print(f"Synced corpus -> {CORPUS_PATH} (+{added} new, total={len(existing)})")
    return 0


# --------------------------------------------------------- Wishlist Manager

def _load_wishlist() -> dict:
    if not os.path.isfile(WISHLIST_PATH):
        return {
            "version": 1,
            "updated_at": time.strftime("%Y-%m-%d"),
            "series": [
                {
                    "id": "salon_inbox",
                    "title": "莱拉沙龙自由愿望箱",
                    "subtitle": "开放式选题愿望池",
                    "preset": "lyra_random",
                    "status": "active",
                    "target_count": 0,
                    "notes": "",
                }
            ],
            "items": [],
        }
    with open(WISHLIST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _render_wishlist_md(data: dict) -> str:
    items = data.get("items") or []
    series_list = data.get("series") or []
    total = len(items)
    done_cnt = sum(1 for x in items if x.get("status") == "done")
    queued_cnt = sum(1 for x in items if x.get("status") == "queued")
    filming_cnt = sum(1 for x in items if x.get("status") == "filming")

    lines = [
        "# 🎬 莱拉思想沙龙 · 愿望清单与大课表（Wishlist）",
        "",
        f"> 最后更新：`{data.get('updated_at', time.strftime('%Y-%m-%d'))}` ｜ "
        f"总计 **{total}** 集 ｜ 已拍成 **{done_cnt}** 集 ｜ 拍片中 **{filming_cnt}** 集 ｜ 待拍 **{queued_cnt}** 集",
        ">",
        "> 管理命令：`python d:\\aidatabox\\lyra_scripts\\lyra_director.py wish list / next / add / done`",
        "",
    ]

    series_by_id = {s["id"]: s for s in series_list}
    ordered_sids = [s["id"] for s in series_list]
    for it in items:
        sid = it.get("series_id") or "salon_inbox"
        if sid not in ordered_sids:
            ordered_sids.append(sid)

    for sid in ordered_sids:
        s = series_by_id.get(sid) or {"id": sid, "title": sid, "subtitle": "", "notes": ""}
        s_items = [x for x in items if (x.get("series_id") or "salon_inbox") == sid]
        s_done = sum(1 for x in s_items if x.get("status") == "done")
        lines.append(f"## {s.get('title', sid)} (`{sid}`) — {s_done}/{len(s_items)}")
        if s.get("subtitle"):
            lines.append(f"*{s['subtitle']}*")
        if s.get("notes"):
            lines.append(f"- 说明：{s['notes']}")
        lines.append("")
        if not s_items:
            lines.append("_暂无待拍条目——随时把灵感丢进来吧！_")
            lines.append("")
            continue

        # Group by season if present
        seasons = {}
        for it in s_items:
            sec_key = (it.get("season") or 0, it.get("season_title") or "")
            seasons.setdefault(sec_key, []).append(it)
        for (sec_no, sec_title), grp in sorted(seasons.items(), key=lambda kv: kv[0][0]):
            if sec_title:
                g_done = sum(1 for x in grp if x.get("status") == "done")
                lines.append(f"### {sec_title}（{g_done}/{len(grp)}）")
                lines.append("")
            lines.append("| 状态 | 编号 | 标题 | 核心概念 / 德语原词 | 切入点 |")
            lines.append("|:---:|:---:|---|---|---|")
            for it in sorted(grp, key=lambda x: (x.get("ep_no") or 9999, x.get("priority") or 9, x.get("id", ""))):
                st = it.get("status", "queued")
                badge = "✅" if st == "done" else ("🎬" if st == "filming" else ("⏭️" if st == "skipped" else "⬜"))
                ep_note = f" (`{it['episode_id']}`)" if it.get("episode_id") else ""
                title = (it.get("title") or "").replace("|", "\\|")
                term = (it.get("german_term") or it.get("keywords") or "—").replace("|", "\\|")
                angle = (it.get("angle") or "").replace("|", "\\|")
                lines.append(f"| {badge} | `{it.get('id', '')}` | **《{title}》**{ep_note} | {term} | {angle} |")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _save_wishlist(data: dict):
    data["updated_at"] = time.strftime("%Y-%m-%d")
    with open(WISHLIST_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    md = _render_wishlist_md(data)
    with open(WISHLIST_MD_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(md)


def _mark_wishes_from_episodes(wish_ids: list[str], eps: list[dict], script_file: str, server: str = ""):
    data = _load_wishlist()
    by_id = {it.get("id"): it for it in (data.get("items") or [])}
    today = time.strftime("%Y-%m-%d")
    changed = 0
    for idx, wid in enumerate(wish_ids):
        it = by_id.get(wid)
        if not it:
            print(f"⚠ Wishlist item not found: {wid}", file=sys.stderr)
            continue
        ep_id = eps[idx]["id"] if idx < len(eps) else (eps[0]["id"] if eps else None)
        it["status"] = "done"
        it["episode_id"] = ep_id
        it["script_file"] = script_file
        it["done_at"] = today
        changed += 1
        print(f"📌 Wishlist marked DONE: {wid} 《{it.get('title')}》 -> {ep_id}")
        if server:
            try:
                _http_json(
                    f"{server}/api/stories/wishlist/{urllib.parse.quote(wid)}/status",
                    method="POST",
                    body={"status": "done", "episode_id": ep_id, "script_file": script_file},
                    timeout=10.0,
                )
            except Exception:
                pass
    if changed:
        _save_wishlist(data)


def _sync_wishlist_with_server(server: str) -> dict:
    local = _load_wishlist()
    code, res = _http_json(f"{server}/api/stories/wishlist/sync", method="POST", body=local, timeout=15.0)
    if code != 200 or not res.get("ok"):
        raise RuntimeError(f"Wishlist sync failed HTTP {code}: {res}")
    merged = {
        "version": 1,
        "updated_at": res.get("updated_at") or time.strftime("%Y-%m-%d"),
        "series": res.get("series") or local.get("series") or [],
        "items": res.get("items") or local.get("items") or [],
    }
    _save_wishlist(merged)
    return res


def cmd_wish(args):
    data = _load_wishlist()
    items = data.get("items") or []
    action = args.wish_action

    if action == "render":
        _save_wishlist(data)
        print(f"Rendered {WISHLIST_MD_PATH} ({len(items)} items)")
        return 0

    if action == "sync":
        res = _sync_wishlist_with_server(args.server)
        print(
            f"✅ Two-way Wishlist sync @ {args.server}: total={res.get('total')} "
            f"done={res.get('done')} queued={res.get('queued')} "
            f"(server +{res.get('added', 0)} new, ~{res.get('updated', 0)} updated)"
        )
        return 0

    if action == "list":
        filtered = []
        for it in items:
            if args.series and it.get("series_id") != args.series:
                continue
            if args.season and (it.get("season") or 0) != args.season:
                continue
            if args.status != "all" and it.get("status", "queued") != args.status:
                continue
            filtered.append(it)
        done_c = sum(1 for x in filtered if x.get("status") == "done")
        print(f"=== Lyra Salon Wishlist ({len(filtered)} shown, {done_c} done) ===")
        for it in filtered:
            st = it.get("status", "queued")
            icon = "✅" if st == "done" else ("🎬" if st == "filming" else "⬜")
            ep_s = f" -> {it['episode_id']}" if it.get("episode_id") else ""
            term = f" | {it['german_term']}" if it.get("german_term") else ""
            print(f"  {icon} [{it['id']}] ({it.get('series_id')}) 《{it['title']}》{term}{ep_s}")
        return 0

    if action == "next":
        queued = [
            it for it in items
            if it.get("status", "queued") == "queued"
            and (not args.series or it.get("series_id") == args.series)
        ]
        queued.sort(key=lambda x: (x.get("priority") or 9, x.get("season") or 99, x.get("ep_no") or 9999))
        pick = queued[: args.count]
        print(f"=== Next {len(pick)} Queued Wish(es) (of {len(queued)} remaining) ===")
        for it in pick:
            print(f"\n[{it['id']}] 《{it['title']}》 ({it.get('season_title') or it.get('series_id')})")
            if it.get("german_term"):
                print(f"  概念: {it['german_term']}")
            if it.get("angle"):
                print(f"  切入: {it['angle']}")
            if it.get("visual_vibe"):
                print(f"  场景穿搭: {it['visual_vibe']}")
        return 0

    if action == "add":
        sid = args.series or "salon_inbox"
        series_ids = {s["id"] for s in (data.get("series") or [])}
        if sid not in series_ids:
            data.setdefault("series", []).append({
                "id": sid,
                "title": sid,
                "subtitle": "",
                "preset": "lyra_philosophy",
                "status": "active",
                "target_count": 0,
                "notes": "",
            })
        prefix = re.sub(r"[^A-Za-z0-9]", "", sid)[:4].upper() or "WISH"
        existing_ids = {it.get("id", "") for it in items}
        n = sum(1 for it in items if it.get("series_id") == sid) + 1
        wid = args.id or f"{prefix}-{n:02d}"
        while wid in existing_ids:
            n += 1
            wid = f"{prefix}-{n:02d}"
        item = {
            "id": wid,
            "series_id": sid,
            "season": args.season or 0,
            "season_title": args.season_title or "",
            "ep_no": n,
            "title": args.title,
            "german_term": args.term or "",
            "angle": args.angle or "",
            "visual_vibe": args.vibe or "",
            "priority": args.priority,
            "status": "queued",
            "episode_id": None,
            "script_file": None,
            "added_at": time.strftime("%Y-%m-%d"),
            "done_at": None,
        }
        items.append(item)
        data["items"] = items
        _save_wishlist(data)
        try:
            _sync_wishlist_with_server(args.server)
        except Exception:
            pass
        print(f"✅ Added wish [{wid}] ({sid}) 《{args.title}》 -> updated {WISHLIST_MD_PATH}")
        return 0

    if action == "done":
        found = None
        for it in items:
            if it.get("id") == args.wish_id:
                found = it
                break
        if not found:
            print(f"ERROR: wish id not found: {args.wish_id}", file=sys.stderr)
            return 1
        found["status"] = "done"
        if args.ep:
            found["episode_id"] = args.ep
        if args.script:
            found["script_file"] = args.script
        found["done_at"] = time.strftime("%Y-%m-%d")
        _save_wishlist(data)
        print(f"✅ Marked [{args.wish_id}] 《{found['title']}》 as DONE ({found.get('episode_id') or '-'})")
        return 0

    if action == "new-series":
        series_list = data.setdefault("series", [])
        if any(s["id"] == args.id for s in series_list):
            print(f"Series already exists: {args.id}", file=sys.stderr)
            return 1
        series_list.append({
            "id": args.id,
            "title": args.title,
            "subtitle": args.subtitle or "",
            "preset": args.preset,
            "status": "active",
            "target_count": args.target,
            "notes": args.notes or "",
        })
        _save_wishlist(data)
        print(f"✅ Created wishlist series `{args.id}`: 《{args.title}》")
        return 0

    return 1


def main():
    ap = argparse.ArgumentParser(description="Lyra Quick Director CLI (.story.ini -> Box .16 Story Theater)")
    ap.add_argument("--server", default=DEFAULT_SERVER, help=f"Feed Studio URL (default: {DEFAULT_SERVER})")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_top = sub.add_parser("topics", help="List all covered topics from Box .16")
    p_top.add_argument("--limit", type=int, default=100)
    p_top.add_argument("--kind", default="", choices=["", "essay", "story"])
    p_top.set_defaults(fn=cmd_topics)

    p_sea = sub.add_parser("search", help="BM25 + CJK bigram search across past episodes")
    p_sea.add_argument("query", nargs="+")
    p_sea.add_argument("--limit", type=int, default=8)
    p_sea.set_defaults(fn=cmd_search)

    p_chk = sub.add_parser("check", help="Dry-run lint + multi-chapter split preview + BM25 dedup")
    p_chk.add_argument("file")
    p_chk.add_argument("--chunk", type=int, default=6)
    p_chk.add_argument("--threshold", type=float, default=0.45)
    p_chk.add_argument("--allow-dup", action="store_true")
    p_chk.set_defaults(fn=cmd_check)

    p_sh = sub.add_parser("shoot", help="Submit .story.ini to Box .16 and archive locally")
    p_sh.add_argument("file")
    p_sh.add_argument("--chunk", type=int, default=6, help="Max panels per episode when auto-splitting long scripts")
    p_sh.add_argument("--threshold", type=float, default=0.45, help="BM25 duplicate rejection threshold")
    p_sh.add_argument("--force", action="store_true", help="Override duplicate warning")
    p_sh.add_argument("--wait", action="store_true", help="Wait and stream progress until all episodes finish")
    p_sh.add_argument("--timeout", type=int, default=900)
    p_sh.add_argument("--wish", default="", help="Comma-separated wishlist IDs to auto-mark done (e.g. HDG-01,HDG-02,HDG-03)")
    p_sh.set_defaults(fn=cmd_shoot)

    p_w = sub.add_parser("wish", help="Manage the Lyra Salon Wishlist (wishlist.json + WISHLIST.md)")
    wsub = p_w.add_subparsers(dest="wish_action", required=True)
    p_wl = wsub.add_parser("list", help="List wishlist items")
    p_wl.add_argument("--series", default="")
    p_wl.add_argument("--season", type=int, default=0)
    p_wl.add_argument("--status", default="all", choices=["all", "queued", "filming", "done", "skipped"])
    p_wl.set_defaults(fn=cmd_wish)

    p_wn = wsub.add_parser("next", help="Show next queued items to script & shoot")
    p_wn.add_argument("--series", default="")
    p_wn.add_argument("-n", "--count", type=int, default=3)
    p_wn.set_defaults(fn=cmd_wish)

    p_wa = wsub.add_parser("add", help="Add a new wish item")
    p_wa.add_argument("--series", default="salon_inbox")
    p_wa.add_argument("--id", default="")
    p_wa.add_argument("--title", required=True)
    p_wa.add_argument("--term", default="")
    p_wa.add_argument("--angle", default="")
    p_wa.add_argument("--vibe", default="")
    p_wa.add_argument("--season", type=int, default=0)
    p_wa.add_argument("--season-title", dest="season_title", default="")
    p_wa.add_argument("--priority", type=int, default=2)
    p_wa.set_defaults(fn=cmd_wish)

    p_wd = wsub.add_parser("done", help="Mark a wish item as filmed")
    p_wd.add_argument("wish_id")
    p_wd.add_argument("--ep", default="")
    p_wd.add_argument("--script", default="")
    p_wd.set_defaults(fn=cmd_wish)

    p_ws = wsub.add_parser("new-series", help="Create a new series in wishlist")
    p_ws.add_argument("--id", required=True)
    p_ws.add_argument("--title", required=True)
    p_ws.add_argument("--subtitle", default="")
    p_ws.add_argument("--preset", default="lyra_philosophy")
    p_ws.add_argument("--target", type=int, default=0)
    p_ws.add_argument("--notes", default="")
    p_ws.set_defaults(fn=cmd_wish)

    p_wr = wsub.add_parser("render", help="Regenerate WISHLIST.md from wishlist.json")
    p_wr.set_defaults(fn=cmd_wish)

    p_wsy = wsub.add_parser("sync", help="Two-way sync local wishlist.json <-> Box .16 server")
    p_wsy.set_defaults(fn=cmd_wish)

    p_tpl = sub.add_parser("template", help="Generate a blank .story.ini template")
    p_tpl.add_argument("kind", nargs="?", default="essay", choices=["essay", "story", "series"])
    p_tpl.add_argument("-o", "--output", default="")
    p_tpl.set_defaults(fn=cmd_template)

    p_syn = sub.add_parser("sync-corpus", help="Pull Box .16 director_corpus.jsonl into local corpus")
    p_syn.set_defaults(fn=cmd_sync_corpus)

    args = ap.parse_args()
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
