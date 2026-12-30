"""Thread-safe JSON persistence for the Lyra Salon Wishlist on Box .16.

Stores canonical wishlist at `<STORIES_DIR>/wishlist.json` using atomic replace.
Supports multi-series syllabi (e.g. 48-episode Heidegger seminar) + open inbox
wishes submitted from the phone app, Web UI, or `lyra_director.py`.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time

from . import state

_LOCK = threading.Lock()


def wishlist_path() -> str:
    os.makedirs(state.STORIES_DIR, exist_ok=True)
    return os.path.join(state.STORIES_DIR, "wishlist.json")


def _default_doc() -> dict:
    return {
        "version": 1,
        "updated_at": time.strftime("%Y-%m-%d"),
        "series": [
            {
                "id": "heidegger",
                "title": "莱拉的海德格尔精讲",
                "subtitle": "6季48讲：从《存在与时间》的坏锤子，到艺术、技术座架、AI时代与黑森林的诗意栖居",
                "preset": "lyra_philosophy",
                "status": "active",
                "target_count": 48,
                "notes": "",
            },
            {
                "id": "salon_inbox",
                "title": "莱拉沙龙自由愿望箱",
                "subtitle": "随时往里塞任何哲学、文学、科学、电影、数学、计算机史或情景剧灵感",
                "preset": "lyra_random",
                "status": "active",
                "target_count": 0,
                "notes": "",
            },
        ],
        "items": [],
    }


def _load_unlocked() -> dict:
    path = wishlist_path()
    if not os.path.isfile(path):
        return _default_doc()
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        if not isinstance(d, dict):
            return _default_doc()
        d.setdefault("version", 1)
        d.setdefault("series", [])
        d.setdefault("items", [])
        return d
    except Exception:
        return _default_doc()


def _save_unlocked(doc: dict) -> None:
    doc["updated_at"] = time.strftime("%Y-%m-%d")
    path = wishlist_path()
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _slug(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", (s or "").strip()).strip("_").lower()
    return s[:32] or f"series_{int(time.time()) % 100000}"


def _summary_counts(items: list[dict]) -> dict:
    done = sum(1 for x in items if x.get("status") == "done")
    filming = sum(1 for x in items if x.get("status") == "filming")
    queued = sum(1 for x in items if x.get("status", "queued") == "queued")
    return {"total": len(items), "done": done, "filming": filming, "queued": queued}


def get_wishlist(series_id: str = "", status: str = "", season: int = 0) -> dict:
    with _LOCK:
        doc = _load_unlocked()
        all_items = list(doc.get("items") or [])
        series_list = list(doc.get("series") or [])

    # Annotate per-series counts
    per_series = {}
    for it in all_items:
        sid = it.get("series_id") or "salon_inbox"
        st = it.get("status", "queued")
        c = per_series.setdefault(sid, {"total": 0, "done": 0, "queued": 0, "filming": 0})
        c["total"] += 1
        if st in c:
            c[st] += 1

    enriched_series = []
    for s in series_list:
        s2 = dict(s)
        c = per_series.get(s.get("id", ""), {"total": 0, "done": 0, "queued": 0, "filming": 0})
        s2.update(c)
        enriched_series.append(s2)

    filtered = []
    for it in all_items:
        if series_id and (it.get("series_id") or "salon_inbox") != series_id:
            continue
        if season and int(it.get("season") or 0) != season:
            continue
        if status and status != "all" and it.get("status", "queued") != status:
            continue
        filtered.append(it)

    counts = _summary_counts(all_items)
    return {
        "ok": True,
        "updated_at": doc.get("updated_at", ""),
        **counts,
        "filtered_count": len(filtered),
        "series": enriched_series,
        "items": filtered,
    }


def add_wish(body: dict) -> dict:
    title = (body.get("title") or "").strip()
    if not title:
        raise ValueError("title is required")
    if len(title) > 120:
        title = title[:120]

    series_id = (body.get("series_id") or "salon_inbox").strip() or "salon_inbox"
    series_title = (body.get("series_title") or "").strip()
    german_term = (body.get("german_term") or body.get("term") or body.get("keywords") or "").strip()[:160]
    angle = (body.get("angle") or body.get("notes") or "").strip()[:500]
    visual_vibe = (body.get("visual_vibe") or body.get("vibe") or "").strip()[:240]
    season = int(body.get("season") or 0)
    season_title = (body.get("season_title") or "").strip()[:120]
    priority = max(1, min(5, int(body.get("priority") or 1)))
    source = (body.get("source") or "phone").strip()[:32]

    with _LOCK:
        doc = _load_unlocked()
        series_list = doc.setdefault("series", [])
        if not any(s.get("id") == series_id for s in series_list):
            sid_clean = _slug(series_id)
            series_id = sid_clean
            if not any(s.get("id") == series_id for s in series_list):
                series_list.append({
                    "id": series_id,
                    "title": series_title or series_id,
                    "subtitle": (body.get("series_subtitle") or "").strip()[:160],
                    "preset": (body.get("preset") or "lyra_philosophy").strip() or "lyra_philosophy",
                    "status": "active",
                    "target_count": 0,
                    "notes": "",
                })

        items = doc.setdefault("items", [])
        existing_ids = {str(x.get("id", "")) for x in items}
        prefix_map = {"heidegger": "HDG", "salon_inbox": "WISH"}
        prefix = prefix_map.get(series_id) or (re.sub(r"[^A-Za-z0-9]", "", series_id)[:4].upper() or "WISH")
        same_series_cnt = sum(1 for x in items if (x.get("series_id") or "salon_inbox") == series_id)
        ep_no = same_series_cnt + 1
        wid = (body.get("id") or "").strip() or f"{prefix}-{ep_no:02d}"
        while wid in existing_ids:
            ep_no += 1
            wid = f"{prefix}-{ep_no:02d}"

        item = {
            "id": wid,
            "series_id": series_id,
            "season": season,
            "season_title": season_title,
            "ep_no": ep_no,
            "title": title,
            "german_term": german_term,
            "angle": angle,
            "visual_vibe": visual_vibe,
            "priority": priority,
            "status": "queued",
            "episode_id": None,
            "script_file": None,
            "source": source,
            "added_at": time.strftime("%Y-%m-%d"),
            "done_at": None,
        }
        items.append(item)
        _save_unlocked(doc)
        counts = _summary_counts(items)
    return {"ok": True, "item": item, **counts}


def create_series(body: dict) -> dict:
    title = (body.get("title") or "").strip()
    if not title:
        raise ValueError("title is required")
    sid = _slug(body.get("id") or title)
    preset = (body.get("preset") or "lyra_philosophy").strip() or "lyra_philosophy"
    subtitle = (body.get("subtitle") or "").strip()[:200]
    notes = (body.get("notes") or "").strip()[:300]
    target = max(0, int(body.get("target_count") or 0))
    with _LOCK:
        doc = _load_unlocked()
        series_list = doc.setdefault("series", [])
        for s in series_list:
            if s.get("id") == sid:
                s["title"] = title
                if subtitle:
                    s["subtitle"] = subtitle
                if notes:
                    s["notes"] = notes
                _save_unlocked(doc)
                return {"ok": True, "series": s, "created": False}
        s = {
            "id": sid,
            "title": title,
            "subtitle": subtitle,
            "preset": preset,
            "status": "active",
            "target_count": target,
            "notes": notes,
        }
        series_list.append(s)
        _save_unlocked(doc)
    return {"ok": True, "series": s, "created": True}


def update_wish_status(wish_id: str, body: dict) -> dict | None:
    wid = (wish_id or "").strip()
    with _LOCK:
        doc = _load_unlocked()
        items = doc.get("items") or []
        target = None
        for it in items:
            if it.get("id") == wid:
                target = it
                break
        if not target:
            return None
        if "status" in body:
            st = str(body["status"]).strip()
            if st not in ("queued", "filming", "done", "skipped"):
                raise ValueError(f"invalid status: {st}")
            target["status"] = st
            if st == "done" and not target.get("done_at"):
                target["done_at"] = time.strftime("%Y-%m-%d")
        if "episode_id" in body:
            target["episode_id"] = body["episode_id"] or None
        if "script_file" in body:
            target["script_file"] = body["script_file"] or None
        if "priority" in body:
            target["priority"] = max(1, min(5, int(body["priority"])))
        if "title" in body and str(body["title"]).strip():
            target["title"] = str(body["title"]).strip()[:120]
        if "angle" in body:
            target["angle"] = str(body["angle"]).strip()[:500]
        if "german_term" in body:
            target["german_term"] = str(body["german_term"]).strip()[:160]
        _save_unlocked(doc)
        counts = _summary_counts(items)
    return {"ok": True, "item": dict(target), **counts}


def delete_wish(wish_id: str) -> dict | None:
    wid = (wish_id or "").strip()
    with _LOCK:
        doc = _load_unlocked()
        items = doc.get("items") or []
        kept = [x for x in items if x.get("id") != wid]
        if len(kept) == len(items):
            return None
        doc["items"] = kept
        _save_unlocked(doc)
        counts = _summary_counts(kept)
    return {"ok": True, "deleted": wid, **counts}


def merge_wishlist(incoming: dict) -> dict:
    """Two-way safe merge between client/CLI wishlist.json and Box .16 canonical store.

    Preserves server-only items (e.g. wishes added from the phone) while upgrading
    status to `done` if either side recorded an episode_id, and adding any new
    series/items from the incoming syllabus.
    """
    if not isinstance(incoming, dict):
        raise ValueError("payload must be a JSON object")
    in_series = incoming.get("series") or []
    in_items = incoming.get("items") or []

    status_rank = {"queued": 0, "skipped": 1, "filming": 2, "done": 3}

    with _LOCK:
        doc = _load_unlocked()
        cur_series = {s["id"]: dict(s) for s in (doc.get("series") or []) if s.get("id")}
        series_order = [s["id"] for s in (doc.get("series") or []) if s.get("id")]
        for s in in_series:
            sid = s.get("id")
            if not sid:
                continue
            if sid not in cur_series:
                cur_series[sid] = dict(s)
                series_order.append(sid)
            else:
                # Prefer richer metadata from incoming syllabus if non-empty
                for k in ("title", "subtitle", "preset", "notes", "target_count"):
                    if s.get(k):
                        cur_series[sid][k] = s[k]

        cur_items = {it["id"]: dict(it) for it in (doc.get("items") or []) if it.get("id")}
        item_order = [it["id"] for it in (doc.get("items") or []) if it.get("id")]
        added = 0
        updated = 0
        for it in in_items:
            iid = it.get("id")
            if not iid:
                continue
            if iid not in cur_items:
                cur_items[iid] = dict(it)
                item_order.append(iid)
                added += 1
            else:
                cur = cur_items[iid]
                r_cur = status_rank.get(cur.get("status", "queued"), 0)
                r_in = status_rank.get(it.get("status", "queued"), 0)
                if r_in > r_cur or (it.get("episode_id") and not cur.get("episode_id")):
                    cur["status"] = it.get("status", cur.get("status", "queued"))
                    if it.get("episode_id"):
                        cur["episode_id"] = it["episode_id"]
                    if it.get("script_file"):
                        cur["script_file"] = it["script_file"]
                    if it.get("done_at"):
                        cur["done_at"] = it["done_at"]
                    updated += 1
                # Fill missing descriptive fields without overwriting edits
                for k in ("german_term", "angle", "visual_vibe", "season", "season_title", "ep_no"):
                    if not cur.get(k) and it.get(k):
                        cur[k] = it[k]

        doc["series"] = [cur_series[sid] for sid in series_order]
        doc["items"] = [cur_items[iid] for iid in item_order]
        _save_unlocked(doc)
        counts = _summary_counts(doc["items"])
        return {
            "ok": True,
            "added": added,
            "updated": updated,
            **counts,
            "updated_at": doc["updated_at"],
            "series": doc["series"],
            "items": doc["items"],
        }
