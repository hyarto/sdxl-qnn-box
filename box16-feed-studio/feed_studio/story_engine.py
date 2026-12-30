"""Experimental Story Theater (情景小剧场) engine for Feed Studio.

Generates coherent multi-panel visual mini-episodes (4-6 panels):
1. Calls OpenAI-compatible LLM (AMD Cloud default / OpenRouter override, with rate-limit guard)
   to write a locked visual anchor + panel storyboard + Chinese dialogue + 2 sequel choices.
2. Renders all panels in ONE coherent batch on .22 GPU (or falls back to .17 NPU proxy).
3. Sends EVERY panel into Box #5 .18 0.75B SR via ``sr_worker.enqueue_priority_sr`` (VIP lane,
   never evicted or raw-passthrough'd) and stores WebP panels persistently under ``stories/``.
"""
from collections import Counter, deque
import base64
import io
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile

import hf_uploader

sys.path.insert(0, "/data/qwen_image_21")
try:
    from te_guard import check_te_items_finite, clamp_prompt_for_te, heal_te_services
except ImportError:
    def check_te_items_finite(items): return True, "ok"
    def clamp_prompt_for_te(p, max_chars=640): return p
    def heal_te_services(reason, te_url=""): return False

from . import prompt_agent, sr_worker, state, workers


STORY_PRESETS = {
    "lyra_philosophy": {
        "label": "🏛️ 哲学随想",
        "kind": "essay",
        "theme": "用温柔机智的日常对话讲透一个真正有启发性的哲学命题（如博尔赫斯地图与疆域、忒修斯之船、存在先于本质、海德格尔向死而生、维特根斯坦语言边界等，选一个切入点讲深讲透，绝不鸡汤）",
        "anchor_hint": (
            "23yo East Asian woman named Lyra, warm amber-hazel eyes, wavy midnight-blue hair "
            "with subtle mint-teal tips and parted bangs, delicate gold lyre hairpin, thin gold-rimmed "
            "round glasses, tailored charcoal blazer or cream cable-knit sweater over white collared shirt, "
            "pleated mini skirt, sheer charcoal tights and glossy leather loafers, quiet independent "
            "bookstore aisle or sunlit wooden café table with open paperback books and warm afternoon light"
        ),
    },
    "lyra_literature": {
        "label": "📖 文学切片",
        "kind": "essay",
        "theme": "分享一段精妙的文学意象、经典作家创作秘闻或被忽略的诗歌细节（卡尔维诺、契诃夫、博尔赫斯、川端康成、张爱玲、唐宋词等），把文学质感拉回当下生活",
        "anchor_hint": (
            "23yo East Asian woman named Lyra, warm amber-hazel eyes, wavy dark navy hair with "
            "mint-teal tips (or loose low bun with soft wisps), gold lyre hairpin, vintage tweed cropped "
            "jacket or cream cardigan over ruffled white blouse with navy ribbon bow, pleated midi/mini skirt, "
            "ribbed knee socks and retro Mary Janes, sunlit glasshouse café or rainy evening window seat "
            "with open hardcover novel and warm ceramic tea cup"
        ),
    },
    "lyra_curiosity": {
        "label": "🔬 硬核冷知识",
        "kind": "essay",
        "theme": "教我一个多数人不知道却超有意思的硬核跨学科冷知识（信息论与熵、光学错觉、大脑记忆机制、数学悖论、声学物理、进化生物学或计算机史），用直观比喻讲到拍案叫绝",
        "anchor_hint": (
            "23yo East Asian woman named Lyra, warm amber-hazel eyes, wavy midnight-blue hair with "
            "subtle mint-teal tips, gold lyre hairpin, thin gold-rimmed round glasses, silver over-ear "
            "headphones around neck, preppy navy V-neck knit vest over white blouse and navy bow, "
            "pleated skirt, white ribbed knee socks and platform loafers, cozy late-night engineering "
            "study with warm desk lamp, notebooks, and wooden shelves with softly glowing blue LED modules"
        ),
    },
    "lyra_cinema": {
        "label": "🎞️ 电影与美学",
        "kind": "essay",
        "theme": "聊一个让审美瞬间开窍的电影镜头语言、色彩心理学、胶片光学或建筑空间设计秘密（王家卫、是枝裕和、维伦纽瓦、包豪斯或日本物哀美学）",
        "anchor_hint": (
            "23yo East Asian woman named Lyra, warm amber-hazel eyes, wavy dark navy hair with "
            "mint-teal underdye, caramel wool beret with gold lyre hairpin peeking out, camel trench coat "
            "over fitted charcoal turtleneck, dark pleated mini skirt, sheer black tights and patent ankle "
            "boots, warm vinyl record shop or rainy evening neon street with cinematic wet reflections"
        ),
    },
    "lyra_cozy": {
        "label": "🌙 星夜书房",
        "kind": "story",
        "theme": "深夜雨窗书房里，Lyra 陪你一起调试模型与硬件，顺便端来热咖啡轻声调侃互动",
        "anchor_hint": (
            "23yo East Asian woman named Lyra, warm amber-hazel eyes, wavy midnight-blue hair "
            "with subtle mint-teal tips and parted bangs, delicate gold lyre hairpin on side, "
            "silver over-ear headphones around neck, cream cable-knit sweater or navy preppy knit vest "
            "over white collared shirt, pleated mini skirt, ribbed knee socks and leather loafers, "
            "cozy rainy night engineering study with warm desk lamp and wooden shelves with blue LED modules"
        ),
    },
    "lyra_jirai": {
        "label": "🎀 地雷系约会",
        "kind": "story",
        "theme": "微雨夜晚和换上暗黑甜酷地雷系穿搭的 Lyra 约会散步、咖啡馆靠窗小坐与近距离互动",
        "anchor_hint": (
            "23yo East Asian woman named Lyra, warm amber-hazel eyes, wavy dark navy hair with "
            "mint-teal peek-a-boo tips (or twin low pigtails with black satin ribbons), gold lyre hairpin, "
            "Jirai-kei ruffled black-and-white or dark-navy sailor blouse with velvet bow and lace choker, "
            "high-waist pleated mini skirt, lace-trimmed knee socks or sheer black tights with chunky "
            "platform Mary Jane shoes, rainy evening neon café street and warm window booth"
        ),
    },
    "lyra_sunlit": {
        "label": "☀️ 阳光衣橱",
        "kind": "story",
        "theme": "阳光斜射的午后工作室或玻璃花房，Lyra 兴致勃勃试穿新衣橱穿搭并拉你点评拍照",
        "anchor_hint": (
            "23yo East Asian woman named Lyra, warm amber-hazel eyes, wavy midnight-blue hair with "
            "gold lyre hairpin and thin gold-rimmed round glasses, stylish outfit (choose one cohesive look: "
            "camel trench coat, French tweed cropped jacket, modern dark-indigo qipao-collar top, or cream "
            "cardigan over white blouse with pleated skirt), sheer tights or ribbed knee socks with glossy "
            "Mary Janes or loafers, sunlit botanical glasshouse café or oak desk studio"
        ),
    },
    "lyra_random": {
        "label": "🎲 思想盲盒",
        "kind": "essay",
        "theme": "随机挑一个反直觉的哲学/文学/科学小切口，搭配一套惊艳的新穿搭与鞋袜，做一集既好看又长见识的 Lyra 微剧场",
        "anchor_hint": (
            "23yo East Asian woman named Lyra, warm amber-hazel eyes, wavy shoulder-length hair "
            "(dark navy with mint tips, silver-ice, caramel-gold, or sakura-peach), signature small gold "
            "lyre hairpin, distinct fashionable outfit with pleated mini skirt and clearly described "
            "legwear & footwear (knee socks / thigh-high socks / sheer tights + Mary Janes / boots / loafers), "
            "evocative atmospheric location"
        ),
    },
}

_story_lock = threading.Lock()
_story_cond = threading.Condition(_story_lock)
_story_queue: deque[str] = deque()
_episodes: list[dict] = []

_llm_rate_lock = threading.Lock()
_llm_last_call_ts = 0.0
_tts_lock = threading.Lock()
_hf_story_lock = threading.Lock()

story_runtime = {
    "worker_started": False,
    "active_episode_id": None,
    "queue_len": 0,
    "total_created": 0,
    "last_error": None,
    "last_llm_model": "",
}


def init_story_store():
    global _episodes
    os.makedirs(state.STORIES_DIR, exist_ok=True)
    with _story_lock:
        if os.path.isfile(state.STORIES_PATH):
            try:
                with open(state.STORIES_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    _episodes = data
            except Exception as e:
                print(f"[story] failed loading stories.json: {e}", flush=True)
                _episodes = []
        # Resume queued or mid-flight episodes cleanly across restarts in chronological order
        resume_eps = []
        changed = False
        for ep in _episodes:
            if ep.get("status") in ("queued", "scripting", "encoding", "rendering", "sr"):
                if ep.get("status") != "queued":
                    ep["status"] = "queued"
                    ep["error"] = ""
                    ep["stage_detail"] = "服务重启自动续排中…"
                    changed = True
                resume_eps.append(ep)
        resume_eps.sort(key=lambda x: float(x.get("created_at") or 0))
        _story_queue.clear()
        for ep in resume_eps:
            _story_queue.append(ep["id"])
        story_runtime["queue_len"] = len(_story_queue)
        if resume_eps:
            print(f"[story] resumed {len(resume_eps)} queued/in-flight episode(s) on startup", flush=True)
        if changed:
            _save_stories_unlocked()


def _save_stories_unlocked():
    state.atomic_write_json(state.STORIES_PATH, _episodes)


def _find_episode_unlocked(ep_id: str) -> dict | None:
    for ep in _episodes:
        if ep.get("id") == ep_id:
            return ep
    return None


def _episode_summary_view(ep: dict) -> dict:
    panels = ep.get("panels") or []
    ready_cnt = sum(1 for p in panels if p.get("status") == "ready")
    sr_cnt = sum(1 for p in panels if p.get("sr_applied"))
    audio_cnt = sum(1 for p in panels if p.get("audio_url"))
    cover_url = ""
    for p in panels:
        if p.get("image_url"):
            cover_url = p["image_url"]
            break
    ep_dir = os.path.join(state.STORIES_DIR, ep["id"])
    raw_dir = os.path.join(ep_dir, "raw")
    has_raw = os.path.isdir(raw_dir) and bool(os.listdir(raw_dir))
    return {
        "id": ep["id"],
        "title": ep.get("title") or "制作中…",
        "preset": ep.get("preset") or "custom",
        "kind": ep.get("kind") or "story",
        "author": ep.get("author") or ep.get("llm_model") or "",
        "theme": ep.get("theme") or "",
        "summary": ep.get("summary") or "",
        "takeaway": ep.get("takeaway") or "",
        "visual_anchor": ep.get("visual_anchor") or "",
        "status": ep.get("status") or "queued",
        "stage_detail": ep.get("stage_detail") or "",
        "error": ep.get("error") or "",
        "panel_count": int(ep.get("panel_count") or len(panels) or 4),
        "ready_panels": ready_cnt,
        "sr_panels": sr_cnt,
        "audio_panels": audio_cnt,
        "has_audio": audio_cnt > 0,
        "cover_url": cover_url,
        "bundle_url": f"/api/stories/{ep['id']}/bundle.zip" if ready_cnt > 0 else "",
        "bundle_bytes": int(ep.get("bundle_bytes") or 0),
        "hf_archived": bool(ep.get("hf_archived", False)),
        "hf_repo": ep.get("hf_repo") or "",
        "hf_path": ep.get("hf_path") or "",
        "has_raw": has_raw,
        "choices": ep.get("choices") or [],
        "parent_id": ep.get("parent_id") or "",
        "choice_taken": ep.get("choice_taken") or "",
        "episode_num": int(ep.get("episode_num") or 1),
        "starred": bool(ep.get("starred", False)),
        "backend": ep.get("backend") or "",
        "llm_model": ep.get("llm_model") or "",
        "timings": ep.get("timings") or {},
        "created_at": ep.get("created_at") or 0,
        "updated_at": ep.get("updated_at") or 0,
    }


def list_episodes(limit: int = 50) -> list[dict]:
    with _story_lock:
        rows = sorted(_episodes, key=lambda x: float(x.get("created_at") or 0), reverse=True)
        return [_episode_summary_view(ep) for ep in rows[: max(1, min(500, int(limit)))]]


def import_disk_episodes() -> dict:
    """Import any restored ep_*/episode.json folders on disk that are not yet in _episodes."""
    cfg = state.load_config()
    repo_id = ((cfg.get("story") or {}).get("hf_repo_id") or "kelinslovk/lyra-salon-archive").strip()
    imported_ids: list[str] = []
    skipped = 0
    if not os.path.isdir(state.STORIES_DIR):
        return {"ok": True, "imported": 0, "skipped": 0, "total": len(_episodes)}

    with _story_lock:
        existing_ids = {e.get("id") for e in _episodes}

    candidates = []
    for name in sorted(os.listdir(state.STORIES_DIR)):
        if not name.startswith("ep_") or name in existing_ids:
            continue
        ep_dir = os.path.join(state.STORIES_DIR, name)
        meta_path = os.path.join(ep_dir, "episode.json")
        if not os.path.isfile(meta_path):
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                ep = json.load(f)
            if not isinstance(ep, dict) or ep.get("id") != name:
                skipped += 1
                continue
            panels = ep.get("panels") or []
            ready_img = 0
            for idx, p in enumerate(panels, start=1):
                wfn = f"panel_{idx:02d}.webp"
                if os.path.isfile(os.path.join(ep_dir, wfn)):
                    p["image_url"] = f"/media/stories/{name}/{wfn}"
                    p["image_file"] = wfn
                    p["status"] = "ready"
                    ready_img += 1
                afn = f"panel_{idx:02d}.mp3"
                if os.path.isfile(os.path.join(ep_dir, afn)):
                    p["audio_url"] = f"/media/stories/{name}/{afn}"
                    p["audio_file"] = afn
                    p["audio_status"] = "ready"
            if ready_img == 0:
                skipped += 1
                continue
            created_at = float(ep.get("created_at") or os.path.getmtime(meta_path))
            ym = time.strftime("%Y-%m", time.gmtime(created_at))
            ep["status"] = "ready"
            ep["error"] = ""
            ep["panel_count"] = len(panels)
            if not (ep.get("stage_detail") or "").startswith("成片完成"):
                ep["stage_detail"] = f"已从云端归档恢复（{ready_img} 镜）"
            ep["hf_archived"] = True
            ep["hf_repo"] = ep.get("hf_repo") or repo_id
            ep["hf_path"] = ep.get("hf_path") or f"stories/{ym}/{name}.tar"
            candidates.append(ep)
        except Exception as e:
            print(f"[story] import_disk skip {name}: {e}", flush=True)
            skipped += 1

    if candidates:
        with _story_lock:
            existing_ids = {e.get("id") for e in _episodes}
            for ep in candidates:
                if ep["id"] not in existing_ids:
                    _episodes.append(ep)
                    existing_ids.add(ep["id"])
                    imported_ids.append(ep["id"])
            _episodes.sort(key=lambda x: float(x.get("created_at") or 0))
            _save_stories_unlocked()
        for eid in imported_ids:
            try:
                build_episode_bundle(eid)
            except Exception as be:
                print(f"[story] import_disk bundle err {eid}: {be}", flush=True)

    with _story_lock:
        total = len(_episodes)
    return {"ok": True, "imported": len(imported_ids), "skipped": skipped, "total": total}


def get_episode(ep_id: str) -> dict | None:
    with _story_lock:
        ep = _find_episode_unlocked(ep_id)
        if not ep:
            return None
        out = json.loads(json.dumps(ep))
        out.update(_episode_summary_view(ep))
        out["panels"] = json.loads(json.dumps(ep.get("panels") or []))
        return out


def set_episode_starred(ep_id: str, starred: bool) -> dict | None:
    with _story_lock:
        ep = _find_episode_unlocked(ep_id)
        if not ep:
            return None
        ep["starred"] = bool(starred)
        ep["updated_at"] = time.time()
        _save_stories_unlocked()
        return _episode_summary_view(ep)


def delete_episode(ep_id: str) -> bool:
    ep_dir = os.path.join(state.STORIES_DIR, ep_id)
    with _story_lock:
        idx = next((i for i, e in enumerate(_episodes) if e.get("id") == ep_id), None)
        if idx is None:
            return False
        del _episodes[idx]
        _save_stories_unlocked()
    try:
        if os.path.isdir(ep_dir):
            shutil.rmtree(ep_dir, ignore_errors=True)
    except Exception:
        pass
    return True


def _prune_old_episodes():
    cfg = state.load_config()
    max_eps = max(10, int((cfg.get("story") or {}).get("max_episodes", 120)))
    to_rm_dirs = []
    with _story_lock:
        if len(_episodes) <= max_eps:
            return
        # Remove oldest non-starred terminal episodes
        ordered = sorted(_episodes, key=lambda x: float(x.get("created_at") or 0))
        keep = []
        excess = len(_episodes) - max_eps
        for ep in ordered:
            if excess > 0 and not ep.get("starred") and ep.get("status") in ("ready", "error"):
                to_rm_dirs.append(os.path.join(state.STORIES_DIR, ep["id"]))
                excess -= 1
            else:
                keep.append(ep)
        _episodes[:] = keep
        _save_stories_unlocked()
    for d in to_rm_dirs:
        try:
            if os.path.isdir(d):
                shutil.rmtree(d, ignore_errors=True)
        except Exception:
            pass


def get_story_status() -> dict:
    with _story_lock:
        qlen = len(_story_queue)
        total = len(_episodes)
        ready = sum(1 for e in _episodes if e.get("status") == "ready")
        active_id = story_runtime.get("active_episode_id")
        active_ep = _find_episode_unlocked(active_id) if active_id else None
        active_view = _episode_summary_view(active_ep) if active_ep else None
    cfg = state.load_config()
    scfg = cfg.get("story") or {}
    oa = cfg.get("openai") or {}
    eff_base = (scfg.get("llm_base_url") or oa.get("base_url") or "").strip()
    eff_model = (scfg.get("llm_model") or oa.get("model") or "").strip()
    return {
        "ok": True,
        "worker_started": bool(story_runtime["worker_started"]),
        "queue_len": qlen,
        "total_episodes": total,
        "ready_episodes": ready,
        "active_episode": active_view,
        "last_error": story_runtime.get("last_error"),
        "effective_llm_base": eff_base,
        "effective_llm_model": eff_model,
        "min_llm_interval_s": float(scfg.get("min_llm_interval_s", 16.0)),
        "sr_priority_queue_len": int(state.sr_state.get("priority_queue_len", 0)),
        "sr_priority_completed": int(state.sr_state.get("priority_completed", 0)),
        "tts_enabled": bool(scfg.get("tts_enabled", True)),
        "tts_url": str(scfg.get("tts_url") or "http://192.168.124.15:18090"),
        "tts_voice": str(scfg.get("tts_voice") or "lyra"),
        "hf_archive_enabled": bool(scfg.get("hf_archive_enabled", True)),
        "hf_repo_id": str(scfg.get("hf_repo_id") or "kelinslovk/lyra-salon-archive"),
        "presets": [
            {"id": k, "label": v["label"], "kind": v.get("kind", "story"), "theme": v["theme"]}
            for k, v in STORY_PRESETS.items()
        ],
    }


def create_episode_request(body: dict) -> dict:
    cfg = state.load_config()
    scfg = cfg.get("story") or {}
    preset = str(body.get("preset") or "lyra_philosophy").strip()
    if preset not in STORY_PRESETS and preset != "custom":
        preset = "lyra_philosophy"
    kind = str(body.get("kind") or (STORY_PRESETS.get(preset) or {}).get("kind") or "essay").strip()
    theme = str(body.get("theme") or "").strip()
    if not theme and preset in STORY_PRESETS:
        theme = STORY_PRESETS[preset]["theme"]
    if not theme:
        theme = STORY_PRESETS["lyra_philosophy"]["theme"]

    panel_count = max(3, min(8, int(body.get("panels") or scfg.get("default_panels", 4))))
    parent_id = str(body.get("continue_from") or "").strip()
    choice_text = str(body.get("choice_text") or "").strip()

    parent_ctx = None
    ep_num = 1
    if parent_id:
        with _story_lock:
            pep = _find_episode_unlocked(parent_id)
            if pep:
                ep_num = int(pep.get("episode_num") or 1) + 1
                if not body.get("preset") and pep.get("preset"):
                    preset = pep["preset"]
                parent_ctx = {
                    "title": pep.get("title") or "",
                    "summary": pep.get("summary") or "",
                    "visual_anchor": pep.get("visual_anchor") or "",
                    "last_dialogue": ((pep.get("panels") or [{}])[-1]).get("dialogue") or "",
                }

    ep_id = f"ep_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    now = time.time()
    ep = {
        "id": ep_id,
        "title": f"第 {ep_num} 话 · 剧本筹备中…",
        "preset": preset,
        "kind": kind,
        "author": "",
        "theme": theme,
        "summary": "",
        "takeaway": "",
        "visual_anchor": "",
        "status": "queued",
        "stage_detail": "已加入小剧场排期队列",
        "error": "",
        "panel_count": panel_count,
        "panels": [],
        "choices": [],
        "parent_id": parent_id,
        "parent_ctx": parent_ctx,
        "choice_taken": choice_text,
        "episode_num": ep_num,
        "starred": False,
        "backend": "",
        "llm_model": "",
        "timings": {},
        "created_at": now,
        "updated_at": now,
    }

    with _story_cond:
        _episodes.append(ep)
        _story_queue.append(ep_id)
        story_runtime["queue_len"] = len(_story_queue)
        story_runtime["total_created"] += 1
        _save_stories_unlocked()
        _story_cond.notify()

    _prune_old_episodes()
    return _episode_summary_view(ep)


def submit_direct_script(body: dict) -> dict:
    """Direct authorship endpoint (e.g. Lyra writing bespoke visual essays/stories directly).

    Skips external LLM scripting and dispatches straight to .16 TE -> .22 GPU -> .18 VIP SR.
    """
    raw_panels = body.get("panels") or []
    if not isinstance(raw_panels, list) or not (2 <= len(raw_panels) <= 8):
        raise ValueError("panels must be a list of 2..8 items")
    title = str(body.get("title") or "Lyra 亲笔微剧场").strip()[:40]
    summary = str(body.get("summary") or "").strip()[:280]
    takeaway = str(body.get("takeaway") or "").strip()[:320]
    anchor = str(body.get("visual_anchor") or "").strip()
    author = str(body.get("author") or "Lyra 亲笔").strip()[:32]
    preset = str(body.get("preset") or "lyra_philosophy").strip()
    kind = str(body.get("kind") or "essay").strip()
    ep_num = max(1, int(body.get("episode_num") or 1))
    parent_id = str(body.get("continue_from") or body.get("parent_id") or "").strip()
    choice_text = str(body.get("choice_text") or "").strip()

    valid_moods = {"warm", "playful", "tender", "dry", "firm"}
    norm_panels = []
    for i, rp in enumerate(raw_panels, start=1):
        framing = str(rp.get("framing") or "50mm vertical portrait").strip().rstrip(",")
        action = str(rp.get("action") or "").strip().rstrip(",")
        explicit_prompt = str(rp.get("prompt") or "").strip()
        if explicit_prompt:
            full_prompt = clamp_prompt_for_te(explicit_prompt, max_chars=640)
        else:
            full_prompt = clamp_prompt_for_te(
                f"Candid 35mm photo, {framing}, {anchor}, {action}".strip(", "), max_chars=640
            )
        mood = str(rp.get("mood") or "warm").strip().lower()
        if mood not in valid_moods:
            mood = "warm"
        norm_panels.append({
            "idx": i,
            "framing": framing,
            "action": action,
            "prompt": full_prompt,
            "speaker": str(rp.get("speaker") or "Lyra").strip()[:24],
            "dialogue": str(rp.get("dialogue") or "").strip()[:200],
            "speech": str(rp.get("speech") or "").strip()[:320],
            "mood": mood,
            "status": "pending",
            "image_url": "",
            "width": 0,
            "height": 0,
            "webp_bytes": 0,
            "sr_applied": False,
            "sr_npu_ms": "",
            "sr_wall_ms": 0.0,
            "audio_status": "pending",
            "audio_url": "",
            "audio_bytes": 0,
            "audio_dur_s": 0.0,
        })

    choices = [str(c).strip()[:48] for c in (body.get("choices") or []) if str(c).strip()][:2]
    if len(choices) < 2:
        choices = ["顺着这个想法再往深处聊一点", "换个场景继续今晚的沙龙"]

    dup_check = check_topic_duplicate({
        "title": title,
        "theme": str(body.get("theme") or ""),
        "summary": summary,
        "takeaway": takeaway,
        "threshold": float(body.get("duplicate_threshold", 0.45)),
        "limit": 3,
    })
    if bool(body.get("reject_duplicate", False)) and dup_check.get("duplicate"):
        top = (dup_check.get("matches") or [{}])[0]
        raise DuplicateTopicError(
            f"选题疑似与既有剧集《{top.get('title', '')}》重复 (similarity={dup_check.get('max_similarity')})",
            dup_check,
        )

    ep_id = f"ep_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    now = time.time()
    ep = {
        "id": ep_id,
        "title": title,
        "preset": preset,
        "kind": kind,
        "author": author,
        "theme": str(body.get("theme") or summary or title).strip(),
        "summary": summary,
        "takeaway": takeaway,
        "visual_anchor": anchor,
        "status": "queued",
        "stage_detail": f"已收到「{author}」剧本（{len(norm_panels)} 镜），排队渲染中…",
        "error": "",
        "panel_count": len(norm_panels),
        "panels": norm_panels,
        "choices": choices,
        "parent_id": parent_id,
        "parent_ctx": None,
        "choice_taken": choice_text,
        "episode_num": ep_num,
        "starred": bool(body.get("starred", False)),
        "backend": "",
        "llm_model": author,
        "pre_scripted": True,
        "timings": {"llm_s": 0.0},
        "created_at": now,
        "updated_at": now,
    }

    with _story_cond:
        _episodes.append(ep)
        _story_queue.append(ep_id)
        story_runtime["queue_len"] = len(_story_queue)
        story_runtime["total_created"] += 1
        _save_stories_unlocked()
        _story_cond.notify()

    _prune_old_episodes()
    out = _episode_summary_view(ep)
    out["duplicate_check"] = {
        "duplicate": bool(dup_check.get("duplicate")),
        "max_similarity": dup_check.get("max_similarity", 0.0),
        "top_matches": [
            {"id": m["id"], "title": m["title"], "similarity": m["similarity"], "matched_terms": m.get("matched_terms", [])}
            for m in (dup_check.get("matches") or [])[:3]
        ],
    }
    return out


# --------------------------------------------------------- BM25 + CJK Bigram Search & Dedup
_CJK_UNIGRAM_STOP = set(
    "的一是在不了有和人这中为上个我以要他她它时来用们到地于出就分对成会可也"
    "能下过说而方后多定所民得之进着等自起把性好应开还因由其些然前又么但第向"
    "此只没很最已并提只知将别先回任据给即保治每至示且究越织非连深难近半办响"
    "约般何除太准极选存亲按易置始却育适属满照细该吗呢吧啊嘛呀从向与及或"
)
_EN_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "into", "over", "your",
    "about", "have", "what", "when", "where", "which", "they", "them", "been",
    "were", "will", "would", "could", "should", "onto", "upon", "than",
    "then", "there", "here", "just", "very", "more", "most", "some", "such",
    "lyra", "photo", "candid", "35mm", "vertical", "shot",
}
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_WORD_RE = re.compile(r"[a-z0-9_]{2,}")


class DuplicateTopicError(ValueError):
    def __init__(self, message: str, check: dict):
        super().__init__(message)
        self.check = check


def _tokenize_mixed(text: str) -> tuple[list[str], set[str]]:
    """Tokenize mixed Chinese + English text into BM25 terms and high-signal distinctive terms.

    - CJK contiguous runs -> all 2-grams (high precision) + filtered 1-grams (recall).
    - ASCII/alphanumeric -> lowercased words len >= 2 minus stopwords.
    Returns (all_tokens_for_bm25, distinctive_terms_set).
    """
    s = (text or "").strip().lower()
    if not s:
        return [], set()
    tokens: list[str] = []
    distinctive: set[str] = set()

    for m in _ASCII_WORD_RE.finditer(s):
        w = m.group(0)
        if w in _EN_STOP or w.isdigit():
            continue
        tokens.append(w)
        distinctive.add(w)

    for m in _CJK_RUN_RE.finditer(s):
        run = m.group(0)
        n = len(run)
        if n == 1:
            if run not in _CJK_UNIGRAM_STOP:
                tokens.append(run)
                distinctive.add(run)
            continue
        for i in range(n - 1):
            bg = run[i : i + 2]
            tokens.append(bg)
            distinctive.add(bg)
        for ch in run:
            if ch not in _CJK_UNIGRAM_STOP:
                tokens.append(ch)
    return tokens, distinctive


def _episode_field_tokens(ep: dict) -> tuple[Counter, set[str], str, int]:
    """Field-weighted term frequency counter for Okapi BM25F-lite."""
    title = str(ep.get("title") or "")
    theme = str(ep.get("theme") or "")
    takeaway = str(ep.get("takeaway") or "")
    summary = str(ep.get("summary") or "")
    dialogues = " ".join(str(p.get("dialogue") or "") for p in (ep.get("panels") or []))
    anchor = str(ep.get("visual_anchor") or "")

    tf: Counter = Counter()
    all_dist: set[str] = set()
    # Weighted fields: title (4x), theme (3x), takeaway (3x), summary (2x), dialogue (1x), anchor (1x)
    for field_text, weight in (
        (title, 4),
        (theme, 3),
        (takeaway, 3),
        (summary, 2),
        (dialogues, 1),
        (anchor, 1),
    ):
        toks, dist = _tokenize_mixed(field_text)
        if toks:
            for t in toks:
                tf[t] += weight
        if dist:
            all_dist.update(dist)

    core_text = f"{title} {theme} {takeaway} {summary}".lower()
    doc_len = sum(tf.values())
    return tf, all_dist, core_text, doc_len


def search_episodes(
    query: str,
    limit: int = 10,
    kind: str = "",
    preset: str = "",
    include_error: bool = False,
    threshold: float = 0.45,
    exclude_id: str = "",
) -> dict:
    """Pure-stdlib hybrid Okapi BM25 + CJK bigram overlap search across all Story Theater episodes."""
    q = (query or "").strip()
    limit = max(1, min(100, int(limit)))
    kind_f = (kind or "").strip().lower()
    preset_f = (preset or "").strip()

    with _story_lock:
        corpus = [json.loads(json.dumps(ep)) for ep in _episodes]

    filtered: list[dict] = []
    for ep in corpus:
        if exclude_id and ep.get("id") == exclude_id:
            continue
        if not include_error and ep.get("status") == "error":
            continue
        if kind_f and str(ep.get("kind") or "").lower() != kind_f:
            continue
        if preset_f and str(ep.get("preset") or "") != preset_f:
            continue
        filtered.append(ep)

    if not q:
        ordered = sorted(filtered, key=lambda x: float(x.get("created_at") or 0), reverse=True)[:limit]
        matches = []
        for ep in ordered:
            v = _episode_summary_view(ep)
            v.update({"bm25_score": 0.0, "similarity": 0.0, "query_coverage": 0.0, "is_likely_duplicate": False, "matched_terms": []})
            matches.append(v)
        return {"ok": True, "query": "", "total_corpus": len(filtered), "count": len(matches), "matches": matches}

    q_tokens, q_dist = _tokenize_mixed(q)
    if not q_tokens:
        return {"ok": True, "query": q, "total_corpus": len(filtered), "count": 0, "matches": []}

    q_tf = Counter(q_tokens)
    q_phrases = [p.strip().lower() for p in re.split(r"[\s,，、。；;：:/|]+", q) if len(p.strip()) >= 2]

    docs = []
    df: Counter = Counter()
    total_len = 0
    for ep in filtered:
        tf, dist, core_text, dlen = _episode_field_tokens(ep)
        docs.append((ep, tf, dist, core_text, dlen))
        total_len += dlen
        for term in tf.keys():
            df[term] += 1

    n_docs = len(docs)
    avgdl = (total_len / n_docs) if n_docs > 0 else 1.0
    k1 = 1.5
    b = 0.75

    scored = []
    for ep, tf, dist, core_text, dlen in docs:
        bm25 = 0.0
        matched_set = []
        seen_m = set()
        for term, qf in q_tf.items():
            f_td = tf.get(term, 0)
            if f_td <= 0:
                continue
            # Smoothed BM25+ IDF (always > 0 even when n_docs == 1)
            idf = math.log(1.0 + (n_docs - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))
            denom = f_td + k1 * (1.0 - b + b * (dlen / max(1.0, avgdl)))
            tw = 1.35 if len(term) >= 2 else 0.45
            bm25 += idf * ((f_td * (k1 + 1.0)) / denom) * tw * (1.0 + 0.25 * math.log1p(qf - 1))
            if term not in seen_m and (len(term) >= 2 or len(q_dist) == 0):
                seen_m.add(term)
                matched_set.append(term)

        dist_hits = (q_dist & dist) if q_dist else set()
        coverage = (len(dist_hits) / len(q_dist)) if q_dist else 0.0
        phrase_hits = [ph for ph in q_phrases if ph in core_text]
        phrase_bonus = min(0.28, 0.14 * len(phrase_hits))

        if bm25 <= 0.0 and not phrase_hits:
            continue

        bm25_norm = bm25 / (bm25 + 6.0)
        similarity = min(1.0, round(0.55 * coverage + 0.45 * bm25_norm + phrase_bonus, 4))
        preview_terms = list(dict.fromkeys(phrase_hits + matched_set))[:10]

        v = _episode_summary_view(ep)
        v.update({
            "bm25_score": round(bm25, 3),
            "similarity": similarity,
            "query_coverage": round(coverage, 4),
            "is_likely_duplicate": similarity >= threshold,
            "matched_terms": preview_terms,
        })
        scored.append(v)

    scored.sort(key=lambda x: (x["similarity"], x["bm25_score"], x["created_at"]), reverse=True)
    top = scored[:limit]
    return {
        "ok": True,
        "query": q,
        "total_corpus": n_docs,
        "count": len(top),
        "matches": top,
    }


def list_topics(limit: int = 200, kind: str = "", preset: str = "", include_error: bool = False) -> dict:
    """Compact topic catalog of all past episodes for instant human/agent deduplication."""
    limit = max(1, min(500, int(limit)))
    kind_f = (kind or "").strip().lower()
    preset_f = (preset or "").strip()
    with _story_lock:
        rows = sorted(_episodes, key=lambda x: float(x.get("created_at") or 0), reverse=True)
        out = []
        for ep in rows:
            if not include_error and ep.get("status") == "error":
                continue
            if kind_f and str(ep.get("kind") or "").lower() != kind_f:
                continue
            if preset_f and str(ep.get("preset") or "") != preset_f:
                continue
            out.append({
                "id": ep["id"],
                "title": ep.get("title") or "",
                "preset": ep.get("preset") or "",
                "kind": ep.get("kind") or "story",
                "author": ep.get("author") or ep.get("llm_model") or "",
                "theme": ep.get("theme") or "",
                "summary": ep.get("summary") or "",
                "takeaway": ep.get("takeaway") or "",
                "starred": bool(ep.get("starred", False)),
                "status": ep.get("status") or "",
                "created_at": ep.get("created_at") or 0,
            })
            if len(out) >= limit:
                break
    return {"ok": True, "count": len(out), "topics": out}


def check_topic_duplicate(body: dict) -> dict:
    """Pre-flight duplicate detector for a candidate topic/script pitch."""
    parts = [
        str(body.get("query") or "").strip(),
        str(body.get("title") or "").strip(),
        str(body.get("theme") or "").strip(),
        str(body.get("summary") or "").strip(),
        str(body.get("takeaway") or "").strip(),
    ]
    combined = " ".join(p for p in parts if p).strip()
    threshold = max(0.15, min(0.95, float(body.get("threshold", 0.45))))
    limit = max(1, min(20, int(body.get("limit", 5))))
    exclude_id = str(body.get("exclude_id") or "").strip()
    if not combined:
        return {"ok": True, "duplicate": False, "threshold": threshold, "max_similarity": 0.0, "matches": []}
    res = search_episodes(combined, limit=limit, include_error=False, threshold=threshold, exclude_id=exclude_id)
    matches = res["matches"]
    max_sim = max((m["similarity"] for m in matches), default=0.0)
    return {
        "ok": True,
        "duplicate": max_sim >= threshold,
        "threshold": threshold,
        "max_similarity": round(max_sim, 4),
        "total_corpus": res["total_corpus"],
        "matches": matches,
    }


def _build_antirepeat_context(theme: str, parent_id: str = "", max_items: int = 28) -> str:
    """Build a compact anti-repetition history block for the LLM Story Director."""
    recent = list_topics(limit=max_items)["topics"]
    if parent_id:
        recent = [t for t in recent if t["id"] != parent_id]
    if not recent:
        return ""
    lines = []
    seen = set()
    if theme and not parent_id:
        near = search_episodes(theme, limit=5, exclude_id=parent_id).get("matches") or []
        for m in near:
            if m["id"] in seen:
                continue
            seen.add(m["id"])
            brief = (m.get("takeaway") or m.get("summary") or m.get("theme") or "")[:60]
            lines.append(f"- 《{m['title']}》：{brief}")
    for t in recent:
        if t["id"] in seen:
            continue
        seen.add(t["id"])
        brief = (t.get("takeaway") or t.get("summary") or t.get("theme") or "")[:55]
        lines.append(f"- 《{t['title']}》：{brief}")
        if len(lines) >= max_items:
            break
    if not lines:
        return ""
    return (
        "ALREADY COVERED EPISODES (STRICTLY DO NOT REPEAT these thinkers, books, paradoxes, titles, or core ideas — "
        "pick a completely fresh angle/subject):\n" + "\n".join(lines)
    )


def _resolve_llm_config() -> tuple[str, str, str, float]:
    cfg = state.load_config()
    scfg = cfg.get("story") or {}
    oa = cfg.get("openai") or {}
    base_url = (scfg.get("llm_base_url") or oa.get("base_url") or "").strip().rstrip("/")
    api_key = (scfg.get("llm_api_key") or oa.get("api_key") or "").strip()
    model = (scfg.get("llm_model") or oa.get("model") or "Qwen3.8-Flash-Next").strip()
    min_interval = max(0.0, float(scfg.get("min_llm_interval_s", 16.0)))
    if not base_url or not api_key:
        raise ValueError("请先配置可用的 OpenAI 兼容 LLM（AMD 云或 OpenRouter）")
    return base_url, api_key, model, min_interval


def _repair_llm_json(s: str) -> str:
    """Fix common LLM JSON glitches: trailing commas and unescaped interior double quotes."""
    s = re.sub(r",\s*([}\]])", r"\1", s)
    fixed_lines = []
    # For single-line `"key": "value...",` lines, escape any interior unescaped `"`
    kv_re = re.compile(r'^(\s*"[^"]+"\s*:\s*")(.*)("(?:\s*,?\s*))$')
    for line in s.splitlines():
        m = kv_re.match(line)
        if m:
            val = m.group(2)
            # Replace unescaped `"` inside value with Chinese quote or escaped quote
            val_fixed = re.sub(r'(?<!\\)"', '\\"', val)
            fixed_lines.append(m.group(1) + val_fixed + m.group(3))
        else:
            fixed_lines.append(line)
    return "\n".join(fixed_lines)


def _extract_json_object(text: str) -> dict:
    raw = (text or "").strip()
    # Strip <think>...</think> blocks if reasoning model emitted them
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S | re.I).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, re.S | re.I)
    cand = m.group(1) if m else (raw[raw.find("{") : raw.rfind("}") + 1] if "{" in raw and "}" in raw else "")
    if not cand:
        raise ValueError(f"LLM did not return valid JSON: {raw[:240]}")
    try:
        return json.loads(cand)
    except json.JSONDecodeError:
        repaired = _repair_llm_json(cand)
        try:
            return json.loads(repaired)
        except json.JSONDecodeError as e2:
            print(f"[story] JSON parse failed even after repair ({e2}); raw head:\n{cand[:800]}", flush=True)
            raise ValueError(f"LLM JSON parse error ({e2})")


def _parse_storyboard_text(text: str) -> dict:
    """Parse INI-style plaintext storyboard (with automatic JSON fallback)."""
    raw = (text or "").strip()
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S | re.I).strip()

    # Check if model actually output INI-style [PANEL N] blocks first
    has_ini_panels = bool(re.search(r"^\s*\[?\s*(?:PANEL|SHOT|镜|分镜)\s*#?\d+", raw, re.I | re.M))
    if not has_ini_panels and ("{" in raw and "}" in raw):
        return _extract_json_object(raw)

    title = ""
    summary = ""
    takeaway = ""
    anchor = ""
    choices: list[str] = []
    panels: list[dict] = []
    cur: dict | None = None
    last_field: str | None = None

    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```") or line in ("---", "==="):
            continue
        # Strip leading markdown bold/bullets like "- **FRAMING:** ..."
        clean = re.sub(r"^[\-\*\u2022]+\s*", "", line)
        clean = re.sub(r"^\*\*([^*]+)\*\*\s*([:：])", r"\1\2", clean)

        m_panel = re.match(r"^(?:\[|#{1,4}\s*|\*\*)?\s*(?:PANEL|SHOT|镜|分镜)\s*#?(\d+)\s*(?:\]|\*\*|[:：].*)?$", clean, re.I)
        if m_panel:
            cur = {"idx": int(m_panel.group(1)), "framing": "", "action": "", "speaker": "Lyra", "mood": "warm", "dialogue": "", "speech": ""}
            panels.append(cur)
            last_field = None
            continue

        m_kv = re.match(r"^([A-Za-z0-9_\u4e00-\u9fff]+)\s*[:：]\s*(.*)$", clean)
        if m_kv:
            key = m_kv.group(1).strip().lower()
            val = m_kv.group(2).strip().strip("`")
            if cur is None:
                if key in ("title", "标题", "剧名"):
                    title = val; last_field = "title"; continue
                if key in ("summary", "synopsis", "梗概", "简介"):
                    summary = val; last_field = "summary"; continue
                if key in ("takeaway", "insight", "note", "一念", "延伸", "延伸思考", "笔记", "冷知识"):
                    takeaway = val; last_field = "takeaway"; continue
                if key in ("anchor", "visual_anchor", "visual", "视觉锚点", "锚点"):
                    anchor = val; last_field = "anchor"; continue
                if key in ("choice", "choice1", "choice2", "choice_1", "choice_2", "分支", "分支1", "分支2", "选项1", "选项2"):
                    if val:
                        choices.append(val)
                    last_field = "choice"; continue
            else:
                if key in ("framing", "camera", "shot", "景别", "机位", "构图"):
                    cur["framing"] = val; last_field = "framing"; continue
                if key in ("action", "pose", "visual", "prompt", "动作", "画面"):
                    cur["action"] = val; last_field = "action"; continue
                if key in ("speaker", "role", "角色", "说话人"):
                    cur["speaker"] = val; last_field = "speaker"; continue
                if key in ("mood", "emotion", "情绪"):
                    cur["mood"] = val; last_field = "mood"; continue
                if key in ("dialogue", "line", "text", "台词", "对白", "旁白"):
                    cur["dialogue"] = val; last_field = "dialogue"; continue
                if key in ("speech", "voice", "en", "english", "voice_en", "spoken", "语音", "英文", "配音"):
                    cur["speech"] = val; last_field = "speech"; continue
                if key in ("choice", "choice1", "choice2", "choice_1", "choice_2", "分支", "分支1", "分支2", "选项1", "选项2"):
                    if val:
                        choices.append(val)
                    last_field = "choice"; continue
        else:
            # Continuation line for multi-line anchor/dialogue/action
            if cur is None and last_field == "anchor":
                anchor = (anchor + " " + clean).strip()
            elif cur is None and last_field == "summary":
                summary = (summary + " " + clean).strip()
            elif cur is None and last_field == "takeaway":
                takeaway = (takeaway + " " + clean).strip()
            elif cur is not None and last_field in ("dialogue", "speech", "action", "framing"):
                sep = "" if last_field == "dialogue" else " "
                cur[last_field] = (cur[last_field] + sep + clean).strip()

    if len(panels) < 2 and ("{" in raw and "}" in raw):
        return _extract_json_object(raw)
    if len(panels) < 2:
        print(f"[story] INI storyboard parse got {len(panels)} panels; raw head:\n{raw[:800]}", flush=True)
        raise ValueError(f"LLM storyboard returned fewer than 2 panels ({len(panels)})")

    return {
        "title": title,
        "summary": summary,
        "takeaway": takeaway,
        "visual_anchor": anchor,
        "panels": panels,
        "choices": choices,
    }


def _split_balanced_panels(panels: list[dict], max_per_ep: int) -> list[list[dict]]:
    """Split a long panel list into balanced episodes of <= max_per_ep panels (avoiding 1-panel tails)."""
    n = len(panels)
    max_per_ep = max(2, min(8, int(max_per_ep)))
    if n <= max_per_ep:
        return [panels]
    n_eps = math.ceil(n / max_per_ep)
    base, rem = divmod(n, n_eps)
    out = []
    pos = 0
    for i in range(n_eps):
        sz = base + (1 if i < rem else 0)
        out.append(panels[pos : pos + sz])
        pos += sz
    return out


def parse_director_ini(ini_text: str, max_panels_per_ep: int = 6) -> list[dict]:
    """Parse a full Lyra Director Script (.story.ini), supporting single-episode, multi-chapter [CHAPTER N],
    ANCHOR_CLOSEUP auto-switching, and automatic balanced splitting of super-long scripts (> max_panels_per_ep).
    """
    raw = (ini_text or "").strip()
    if not raw:
        raise ValueError("INI director script is empty")

    globals_meta = {
        "series": "",
        "title": "",
        "preset": "lyra_philosophy",
        "kind": "essay",
        "author": "Lyra 亲笔",
        "theme": "",
        "summary": "",
        "takeaway": "",
        "anchor": "",
        "anchor_closeup": "",
        "choices": [],
    }
    chapters: list[dict] = []
    cur_ch: dict | None = None
    cur_panel: dict | None = None
    last_field: str | None = None

    def _new_chapter(num: int) -> dict:
        return {
            "chapter_num": num,
            "title": "",
            "preset": "",
            "kind": "",
            "author": "",
            "theme": "",
            "summary": "",
            "takeaway": "",
            "anchor": "",
            "anchor_closeup": "",
            "choices": [],
            "panels": [],
        }

    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```") or line in ("---", "==="):
            continue
        if line.startswith(";") or (line.startswith("#") and not re.match(r"^#{1,4}\s*(?:PANEL|CHAPTER|SHOT|镜|分镜|章|话)", line, re.I)):
            continue
        clean = re.sub(r"^[\-\*\u2022]+\s*", "", line)
        clean = re.sub(r"^\*\*([^*]+)\*\*\s*([:：])", r"\1\2", clean)

        m_ch = re.match(r"^(?:\[|#{1,4}\s*|\*\*)?\s*(?:CHAPTER|EPISODE|PART|章|话)\s*#?(\d+)\s*(?:\]|\*\*|[:：].*)?$", clean, re.I)
        if m_ch:
            cur_ch = _new_chapter(int(m_ch.group(1)))
            chapters.append(cur_ch)
            cur_panel = None
            last_field = None
            continue

        m_panel = re.match(r"^(?:\[|#{1,4}\s*|\*\*)?\s*(?:PANEL|SHOT|镜|分镜)\s*#?(\d+)\s*(?:\]|\*\*|[:：].*)?$", clean, re.I)
        if m_panel:
            if cur_ch is None:
                cur_ch = _new_chapter(1)
                chapters.append(cur_ch)
            cur_panel = {
                "idx": int(m_panel.group(1)),
                "shot_type": "",
                "framing": "",
                "action": "",
                "prompt": "",
                "speaker": "Lyra",
                "mood": "warm",
                "dialogue": "",
                "speech": "",
            }
            cur_ch["panels"].append(cur_panel)
            last_field = None
            continue

        m_kv = re.match(r"^([A-Za-z0-9_\u4e00-\u9fff]+)\s*[:：]\s*(.*)$", clean)
        if m_kv:
            key = m_kv.group(1).strip().lower()
            val = m_kv.group(2).strip().strip("`")
            if cur_panel is not None:
                if key in ("shot", "shot_type", "景别类型"):
                    if val.lower() in ("closeup", "close-up", "close_up", "headshot", "portrait_tight", "full", "wide", "fullbody", "medium"):
                        cur_panel["shot_type"] = "closeup" if val.lower() in ("closeup", "close-up", "close_up", "headshot", "portrait_tight") else val.lower()
                    else:
                        cur_panel["framing"] = val
                    last_field = "framing"; continue
                if key in ("framing", "camera", "景别", "机位", "构图"):
                    cur_panel["framing"] = val; last_field = "framing"; continue
                if key in ("action", "pose", "visual", "动作", "画面"):
                    cur_panel["action"] = val; last_field = "action"; continue
                if key in ("prompt", "full_prompt", "生图词"):
                    cur_panel["prompt"] = val; last_field = "prompt"; continue
                if key in ("speaker", "role", "角色", "说话人"):
                    cur_panel["speaker"] = val; last_field = "speaker"; continue
                if key in ("mood", "emotion", "情绪"):
                    cur_panel["mood"] = val; last_field = "mood"; continue
                if key in ("dialogue", "line", "text", "台词", "对白", "旁白"):
                    cur_panel["dialogue"] = val; last_field = "dialogue"; continue
                if key in ("speech", "voice", "en", "english", "voice_en", "spoken", "语音", "英文", "配音"):
                    cur_panel["speech"] = val; last_field = "speech"; continue
                if key in ("choice", "choice1", "choice2", "choice_1", "choice_2", "分支", "分支1", "分支2"):
                    if val and cur_ch is not None:
                        cur_ch["choices"].append(val)
                    last_field = "choice"; continue
            else:
                tgt = cur_ch if cur_ch is not None else globals_meta
                if key in ("series", "系列"):
                    globals_meta["series"] = val; last_field = "series"; continue
                if key in ("title", "标题", "剧名"):
                    tgt["title"] = val; last_field = "title"; continue
                if key in ("preset", "预设", "栏目"):
                    tgt["preset"] = val; last_field = "preset"; continue
                if key in ("kind", "类型", "mode"):
                    tgt["kind"] = val; last_field = "kind"; continue
                if key in ("author", "作者", "导演"):
                    tgt["author"] = val; last_field = "author"; continue
                if key in ("theme", "主题", "选题"):
                    tgt["theme"] = val; last_field = "theme"; continue
                if key in ("summary", "synopsis", "梗概", "简介"):
                    tgt["summary"] = val; last_field = "summary"; continue
                if key in ("takeaway", "insight", "note", "一念", "延伸", "延伸思考", "笔记"):
                    tgt["takeaway"] = val; last_field = "takeaway"; continue
                if key in ("anchor", "visual_anchor", "anchor_full", "视觉锚点", "锚点"):
                    tgt["anchor"] = val; last_field = "anchor"; continue
                if key in ("anchor_closeup", "closeup_anchor", "anchor_head", "特写锚点"):
                    tgt["anchor_closeup"] = val; last_field = "anchor_closeup"; continue
                if key in ("choice", "choice1", "choice2", "choice_1", "choice_2", "分支", "分支1", "分支2"):
                    if val:
                        tgt["choices"].append(val)
                    last_field = "choice"; continue
        else:
            if cur_panel is not None and last_field in ("dialogue", "speech", "action", "framing", "prompt"):
                sep = "" if last_field == "dialogue" else " "
                cur_panel[last_field] = (cur_panel[last_field] + sep + clean).strip()
            elif cur_panel is None and last_field in ("anchor", "anchor_closeup", "summary", "takeaway", "theme"):
                tgt = cur_ch if cur_ch is not None else globals_meta
                sep = "" if last_field in ("summary", "takeaway", "theme") else " "
                tgt[last_field] = (tgt[last_field] + sep + clean).strip()

    if not chapters:
        raise ValueError("No [PANEL N] blocks found in INI script")

    episodes_out: list[dict] = []
    ep_counter = 0
    for ch in chapters:
        raw_panels = ch["panels"]
        if len(raw_panels) < 2:
            raise ValueError(f"Chapter {ch['chapter_num']} has fewer than 2 panels ({len(raw_panels)})")
        base_title = ch["title"] or globals_meta["title"] or globals_meta["series"] or "Lyra 亲笔微剧场"
        preset = ch["preset"] or globals_meta["preset"] or "lyra_philosophy"
        kind = ch["kind"] or globals_meta["kind"] or "essay"
        author = ch["author"] or globals_meta["author"] or "Lyra 亲笔"
        theme = ch["theme"] or globals_meta["theme"] or base_title
        summary = ch["summary"] or globals_meta["summary"] or ""
        takeaway = ch["takeaway"] or globals_meta["takeaway"] or ""
        anchor_full = ch["anchor"] or globals_meta["anchor"] or ""
        anchor_close = ch["anchor_closeup"] or globals_meta["anchor_closeup"] or ""
        choices = ch["choices"] or globals_meta["choices"] or []

        chunks = _split_balanced_panels(raw_panels, max_panels_per_ep)
        for ci, chunk in enumerate(chunks):
            ep_counter += 1
            ep_title = base_title if len(chunks) == 1 else f"{base_title} ({ci+1}/{len(chunks)})"
            ep_panels = []
            for pi, rp in enumerate(chunk, start=1):
                framing = (rp.get("framing") or "50mm vertical portrait").strip().rstrip(",")
                action = (rp.get("action") or "").strip().rstrip(",")
                shot_type = (rp.get("shot_type") or "").strip().lower()
                is_closeup = (
                    shot_type == "closeup"
                    or any(k in framing.lower() for k in ("close-up", "closeup", "headshot", "shoulder-up"))
                )
                use_anchor = anchor_close if (is_closeup and anchor_close) else anchor_full
                explicit_prompt = (rp.get("prompt") or "").strip()
                if explicit_prompt:
                    full_prompt = clamp_prompt_for_te(explicit_prompt, max_chars=640)
                else:
                    full_prompt = clamp_prompt_for_te(
                        f"Candid 35mm photo, {framing}, {use_anchor}, {action}".strip(", "), max_chars=640
                    )
                ep_panels.append({
                    "idx": pi,
                    "framing": framing,
                    "action": action,
                    "prompt": full_prompt,
                    "speaker": rp.get("speaker") or "Lyra",
                    "mood": rp.get("mood") or "warm",
                    "dialogue": rp.get("dialogue") or "",
                    "speech": rp.get("speech") or "",
                    "is_closeup": is_closeup,
                })
            ep_choices = choices if (ci == len(chunks) - 1) else [f"继续下一部分：{base_title} ({ci+2}/{len(chunks)})", "换个话题进入新沙龙"]
            episodes_out.append({
                "episode_num": ep_counter,
                "series": globals_meta["series"],
                "title": ep_title,
                "preset": preset,
                "kind": kind,
                "author": author,
                "theme": theme,
                "summary": summary,
                "takeaway": takeaway if (ci == len(chunks) - 1) else "",
                "visual_anchor": anchor_full,
                "anchor_closeup": anchor_close,
                "panels": ep_panels,
                "choices": ep_choices,
            })
    return episodes_out


def _append_director_corpus(record: dict):
    """Persist structured (INI -> parsed episodes) director script pair to stories/director_corpus.jsonl."""
    corpus_path = os.path.join(state.STORIES_DIR, "director_corpus.jsonl")
    os.makedirs(state.STORIES_DIR, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _story_lock:
        with open(corpus_path, "a", encoding="utf-8") as f:
            f.write(line)


def submit_director_ini(
    ini_text: str,
    reject_duplicate: bool = False,
    duplicate_threshold: float = 0.45,
    max_panels_per_ep: int = 6,
    dry_run: bool = False,
) -> dict:
    """Parse raw .story.ini -> lint & BM25 dedup -> submit 1 or multiple chained episodes -> archive director.ini & corpus."""
    parsed_eps = parse_director_ini(ini_text, max_panels_per_ep=max_panels_per_ep)

    # Run pre-flight dedup across all chapters/chunks combined
    first = parsed_eps[0]
    combined_titles = " ".join(e["title"] for e in parsed_eps)
    combined_themes = " ".join(e["theme"] for e in parsed_eps)
    combined_takeaways = " ".join(e["takeaway"] for e in parsed_eps if e.get("takeaway"))
    dup_check = check_topic_duplicate({
        "title": combined_titles,
        "theme": combined_themes,
        "summary": first.get("summary") or "",
        "takeaway": combined_takeaways,
        "threshold": duplicate_threshold,
        "limit": 3,
    })

    warnings: list[str] = []
    for ei, ep_spec in enumerate(parsed_eps, start=1):
        for p in ep_spec["panels"]:
            if len(p["prompt"]) > 600:
                warnings.append(f"ep{ei}.p{p['idx']}: prompt near 160-token budget ({len(p['prompt'])} chars)")
            if not (p.get("dialogue") or "").strip():
                warnings.append(f"ep{ei}.p{p['idx']}: missing Chinese DIALOGUE")
            if _needs_english_speech(p):
                warnings.append(f"ep{ei}.p{p['idx']}: SPEECH missing/non-English (will auto-translate)")

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "episode_count": len(parsed_eps),
            "total_panels": sum(len(e["panels"]) for e in parsed_eps),
            "warnings": warnings,
            "duplicate_check": dup_check,
            "episodes": parsed_eps,
        }

    if reject_duplicate and dup_check.get("duplicate"):
        top = (dup_check.get("matches") or [{}])[0]
        raise DuplicateTopicError(
            f"选题疑似与既有剧集《{top.get('title', '')}》重复 (similarity={dup_check.get('max_similarity')})",
            dup_check,
        )

    created_eps = []
    parent_id = ""
    for ep_spec in parsed_eps:
        body = dict(ep_spec)
        body["reject_duplicate"] = False
        if parent_id:
            body["parent_id"] = parent_id
        created = submit_direct_script(body)
        ep_id = created["id"]
        ep_dir = os.path.join(state.STORIES_DIR, ep_id)
        os.makedirs(ep_dir, exist_ok=True)
        with open(os.path.join(ep_dir, "director.ini"), "w", encoding="utf-8") as f:
            f.write(ini_text.strip() + "\n")
        created_eps.append(created)
        parent_id = ep_id

    _append_director_corpus({
        "ts": time.time(),
        "episode_ids": [e["id"] for e in created_eps],
        "series": first.get("series") or "",
        "author": first.get("author") or "Lyra 亲笔",
        "preset": first.get("preset") or "",
        "kind": first.get("kind") or "essay",
        "episode_count": len(created_eps),
        "total_panels": sum(len(e["panels"]) for e in parsed_eps),
        "raw_ini": ini_text.strip(),
        "parsed": parsed_eps,
    })

    return {
        "ok": True,
        "dry_run": False,
        "episode_count": len(created_eps),
        "total_panels": sum(len(e["panels"]) for e in parsed_eps),
        "warnings": warnings,
        "duplicate_check": dup_check,
        "episodes": created_eps,
    }


def _generate_storyboard(ep: dict) -> tuple[dict, str, float]:
    global _llm_last_call_ts
    base_url, api_key, model, min_interval = _resolve_llm_config()

    # Respect rate limit (e.g. AMD Cloud 4 req/min -> 16s spacing)
    with _llm_rate_lock:
        wait_s = (_llm_last_call_ts + min_interval) - time.time()
        if wait_s > 0:
            _update_ep(ep["id"], stage_detail=f"遵守 LLM 速率限制，等待 {wait_s:.0f}s…")
            time.sleep(wait_s)
        _llm_last_call_ts = time.time()

    n_panels = int(ep["panel_count"])
    preset = ep.get("preset") or "lyra_philosophy"
    kind = ep.get("kind") or (STORY_PRESETS.get(preset) or {}).get("kind") or "essay"
    anchor_hint = (STORY_PRESETS.get(preset) or {}).get("anchor_hint") or ""
    parent_ctx = ep.get("parent_ctx")
    choice_taken = ep.get("choice_taken") or ""

    if kind == "essay":
        mode_guidance = (
            "MODE: INTELLECTUAL SALON / VISUAL MICRO-ESSAY (思想微剧场).\n"
            "- Across the panels, Lyra shares ONE genuinely surprising, concrete, thought-provoking idea in philosophy, "
            "literature, science, aesthetics, or history — naming real thinkers, works, or phenomena with crisp metaphors "
            "and zero empty platitudes.\n"
            "- Structure the panels like an engaging real conversation: Panel 1 hooks with an intriguing question or paradox -> "
            "middle panels unfold the insight step-by-step with a vivid analogy -> final panel lands an evocative personal reflection.\n"
            "- Include `TAKEAWAY:` (1-2 crisp Chinese sentences summarizing the core concept / book / thinker to remember).\n"
        )
    else:
        mode_guidance = (
            "MODE: ATMOSPHERIC VISUAL SHORT STORY (情景小剧场).\n"
            "- Build a charming mini narrative arc (establishing shot -> playful exchange -> interactive gesture or full-body "
            "wardrobe showcase -> warm lingering ending), optionally sneaking in one clever observation in `TAKEAWAY:`.\n"
        )

    sys_prompt = (
        "You are the Story Director & Visual Essayist for 'Lyra Story Theater' (Lyra 思维沙龙 & 情景小剧场).\n"
        "Write a coherent, atmospheric visual short episode rendered as vertical 9:16 candid 35mm photography.\n\n"
        + mode_guidance +
        "\nRULES:\n"
        "1. CHARACTER & VISUAL CONSISTENCY: Write ONE concise English `ANCHOR:` (32-48 words) that LOCKS "
        "the character's exact appearance, hair, outfit, legwear & footwear (e.g. ribbed knee socks / sheer tights / "
        "platform Mary Janes / loafers / boots), accessories, and setting + lighting so all panels look like the SAME continuous scene.\n"
        "2. SHOT PROMPTS: In each `[PANEL N]` block, `FRAMING:` is 4-8 English words (include at least 1-2 full-body or seated-knee-up "
        "vertical shots so outfit, legwear, and shoes shine!), and `ACTION:` is 10-18 English words describing ONLY that panel's "
        "specific pose, gesture, and expression (do NOT repeat the full outfit or setting).\n"
        "3. BILINGUAL DIALOGUE + SPEECH: For every panel, write BOTH:\n"
        "   - `DIALOGUE:` crisp, natural, intellectually alive Chinese (1-3 sentences, 25-85 Chinese chars) in Lyra's warm, sharp, lightly playful companion voice.\n"
        "   - `SPEECH:` natural spoken English expressing the exact same line for Lyra's English TTS voice acting (1-2 concise sentences, 14-36 English words, clean spoken prose with zero markdown, brackets, or emojis).\n"
        "   `SPEAKER:` is usually Lyra (or 旁白).\n"
        "4. MOOD: `MOOD:` MUST be one of: warm, playful, tender, dry, firm.\n"
        "5. CHOICES: Provide `CHOICE1:` and `CHOICE2:` (2 intriguing Chinese follow-up topics or scene branches, 8-24 chars each).\n"
        "6. Keep everything tasteful, non-explicit editorial photography.\n"
        "7. Output PLAIN TEXT INI-STYLE ONLY (NO JSON, NO markdown code fences, NO extra commentary). Exact format:\n"
        "TITLE: <4-14字中文剧集名>\n"
        "SUMMARY: <1-2句中文梗概>\n"
        "TAKEAWAY: <1-2句今日一念/延伸知识点>\n"
        "ANCHOR: <single-line English locked visual anchor>\n"
        "CHOICE1: <延伸讨论或续拍分支1>\n"
        "CHOICE2: <延伸讨论或续拍分支2>\n\n"
        "[PANEL 1]\n"
        "FRAMING: <4-8 English words>\n"
        "ACTION: <10-18 English words>\n"
        "SPEAKER: Lyra\n"
        "MOOD: warm\n"
        "DIALOGUE: <1-3句有温度、有思考的中文台词>\n"
        "SPEECH: <1-2 sentences of natural spoken English for TTS>\n\n"
        "[PANEL 2]\n"
        "..."
    )

    user_lines = [
        f"Episode number: 第 {ep.get('episode_num', 1)} 话",
        f"Panel count: {n_panels}",
        f"Story theme / request: {ep['theme']}",
    ]
    if anchor_hint:
        user_lines.append(f"Visual style / character anchor reference: {anchor_hint}")
    if parent_ctx:
        user_lines.append(
            f"CONTINUING FROM PREVIOUS EPISODE '{parent_ctx.get('title', '')}':\n"
            f"- Previous summary: {parent_ctx.get('summary', '')}\n"
            f"- Previous visual anchor (keep character hair/face/outfit consistent unless story explicitly changes location): {parent_ctx.get('visual_anchor', '')}\n"
            f"- Previous ending line: {parent_ctx.get('last_dialogue', '')}"
        )
    if choice_taken:
        user_lines.append(f"User selected continuation branch: {choice_taken}")
    anti_repeat = _build_antirepeat_context(ep.get("theme") or "", parent_id=ep.get("parent_id") or "")
    if anti_repeat:
        user_lines.append(anti_repeat)

    url = base_url + "/chat/completions"
    t0 = time.time()
    txt = prompt_agent._call_chat_stream_or_sync(
        url,
        api_key,
        model,
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "\n".join(user_lines)},
        ],
        max_tokens=2200,
        timeout=90,
    )
    llm_s = round(time.time() - t0, 2)
    parsed = _parse_storyboard_text(txt)
    raw_panels = parsed.get("panels") or []
    if not isinstance(raw_panels, list) or len(raw_panels) < 2:
        raise ValueError("LLM storyboard returned fewer than 2 panels")

    anchor = str(parsed.get("visual_anchor") or anchor_hint or "23yo East Asian woman, warm amber eyes").strip()
    valid_moods = {"warm", "playful", "tender", "dry", "firm"}
    norm_panels = []
    for i, rp in enumerate(raw_panels[:n_panels], start=1):
        framing = str(rp.get("framing") or "50mm vertical portrait").strip().rstrip(",")
        action = str(rp.get("action") or "smiling warmly at camera").strip().rstrip(",")
        # Put framing first so 160-token NPU fallback & GPU both keep framing + anchor intact
        full_prompt = clamp_prompt_for_te(f"Candid 35mm photo, {framing}, {anchor}, {action}", max_chars=640)
        mood = str(rp.get("mood") or "warm").strip().lower()
        if mood not in valid_moods:
            mood = "warm"
        norm_panels.append({
            "idx": i,
            "framing": framing,
            "action": action,
            "prompt": full_prompt,
            "speaker": str(rp.get("speaker") or "Lyra").strip()[:24],
            "dialogue": str(rp.get("dialogue") or "").strip()[:200],
            "speech": str(rp.get("speech") or "").strip()[:320],
            "mood": mood,
            "status": "pending",
            "image_url": "",
            "width": 0,
            "height": 0,
            "webp_bytes": 0,
            "sr_applied": False,
            "sr_npu_ms": "",
            "sr_wall_ms": 0.0,
            "audio_status": "pending",
            "audio_url": "",
            "audio_bytes": 0,
            "audio_dur_s": 0.0,
        })

    # Fallback: if small LLM omitted valid English SPEECH on any panel, run 1 tiny batch translation call
    if any(_needs_english_speech(p) for p in norm_panels):
        extra_s = _translate_missing_speeches(norm_panels, ep.get("id") or "")
        llm_s = round(llm_s + extra_s, 2)

    choices = [str(c).strip()[:40] for c in (parsed.get("choices") or []) if str(c).strip()][:2]
    if len(choices) < 2:
        choices = ["继续聊下去，换个角度拍几张", "出门去附近夜景散散步"]

    script = {
        "title": str(parsed.get("title") or f"Lyra 小剧场 #{ep.get('episode_num', 1)}").strip()[:36],
        "summary": str(parsed.get("summary") or "").strip()[:280],
        "takeaway": str(parsed.get("takeaway") or "").strip()[:320],
        "visual_anchor": anchor,
        "panels": norm_panels,
        "choices": choices,
    }
    return script, model, llm_s


def _clean_speech_for_tts(text: str) -> str:
    s = (text or "").strip()
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = re.sub(r"[*_`#~<>]", "", s)
    s = s.replace("—", ", ").replace("–", ", ")
    s = re.sub(r"\s+", " ", s).strip()
    return s[:360]


def _needs_english_speech(panel: dict) -> bool:
    sp = _clean_speech_for_tts(panel.get("speech") or "")
    if len(sp) < 8:
        return True
    ascii_letters = sum(1 for c in sp if "a" <= c.lower() <= "z")
    return (ascii_letters / max(1, len(sp))) < 0.45


def _translate_missing_speeches(panels: list[dict], ep_id: str = "") -> float:
    """Single batched fallback LLM call to translate Chinese dialogues -> natural spoken English."""
    global _llm_last_call_ts
    missing = [(i, p) for i, p in enumerate(panels) if _needs_english_speech(p) and (p.get("dialogue") or "").strip()]
    if not missing:
        return 0.0
    try:
        base_url, api_key, model, min_interval = _resolve_llm_config()
    except Exception:
        return 0.0
    with _llm_rate_lock:
        wait_s = (_llm_last_call_ts + min_interval) - time.time()
        if wait_s > 0:
            if ep_id:
                _update_ep(ep_id, stage_detail=f"补全英文配音台词，等待限流 {wait_s:.0f}s…")
            time.sleep(wait_s)
        _llm_last_call_ts = time.time()

    prompt_lines = [
        "Translate each numbered Chinese line below into natural, conversational spoken English "
        "for Lyra (warm, sharp, lightly playful voice acting). Keep each line 1-2 crisp sentences, "
        "no markdown, no quotes, no commentary. Output ONLY numbered lines in format `N: <English>`:\n"
    ]
    for i, p in missing:
        prompt_lines.append(f"{i+1}: {p['dialogue']}")

    t0 = time.time()
    try:
        txt = prompt_agent._call_chat_stream_or_sync(
            base_url + "/chat/completions",
            api_key,
            model,
            [
                {"role": "system", "content": "You write crisp, natural spoken English voice lines for TTS. Output only `N: <line>` lines."},
                {"role": "user", "content": "\n".join(prompt_lines)},
            ],
            max_tokens=900,
            timeout=60,
        )
        txt = re.sub(r"<think>.*?</think>", "", txt or "", flags=re.S | re.I).strip()
        for raw_line in txt.splitlines():
            m = re.match(r"^\s*\[?(\d+)\]?\s*[:：.\-]\s*(.+)$", raw_line.strip())
            if not m:
                continue
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(panels):
                cand = _clean_speech_for_tts(m.group(2).strip().strip('"').strip("'"))
                if len(cand) >= 6:
                    panels[idx]["speech"] = cand
    except Exception as e:
        print(f"[story] fallback speech translation failed: {e}", flush=True)
    return round(time.time() - t0, 2)


def _synthesize_panel_tts(ep_id: str, panel_idx_0: int, speech_text: str, mood: str, ep_dir: str, scfg: dict) -> dict:
    """Synthesize a single panel's voice line on Box .15 Qwen3-TTS and encode compact MP3 + keep raw WAV."""
    clean = _clean_speech_for_tts(speech_text)
    if not clean:
        return {"ok": False, "skipped": True, "reason": "empty speech"}
    tts_url = str(scfg.get("tts_url") or "http://192.168.124.15:18090").rstrip("/")
    voice = str(scfg.get("tts_voice") or "lyra").strip() or "lyra"
    lang = str(scfg.get("tts_language") or "english").strip() or "english"
    temp = float(scfg.get("tts_temperature", 0.85))
    valid_emotions = {"warm", "playful", "tender", "dry", "firm", "neutral", "observational", "somber", "tense", "angry", "fearful", "uneasy"}
    emo = (mood or "warm").strip().lower()
    if emo not in valid_emotions:
        emo = "warm"

    raw_dir = os.path.join(ep_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    wav_path = os.path.join(raw_dir, f"panel_{panel_idx_0 + 1:02d}.wav")
    mp3_name = f"panel_{panel_idx_0 + 1:02d}.mp3"
    mp3_tmp = os.path.join(ep_dir, f".tmp_{panel_idx_0 + 1:02d}.mp3")
    mp3_path = os.path.join(ep_dir, mp3_name)

    req_body = json.dumps({
        "input": clean,
        "voice": voice,
        "language": lang,
        "emotion": emo,
        "response_format": "wav",
        "temperature": temp,
    }).encode("utf-8")

    t0 = time.time()
    with _tts_lock:
        req = urllib.request.Request(
            f"{tts_url}/v1/audio/speech",
            data=req_body,
            headers={"Content-Type": "application/json", "User-Agent": "sdxl-feed/1.0"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=90.0) as r:
            wav_bytes = r.read()

    if len(wav_bytes) < 200:
        raise RuntimeError(f"TTS returned tiny payload ({len(wav_bytes)}B)")
    with open(wav_path, "wb") as f:
        f.write(wav_bytes)
    dur_s = round(max(0.1, (len(wav_bytes) - 44) / 48000.0), 2)

    served_name = mp3_name
    try:
        audio_bytes = state.encode_mp3(wav_path, mp3_tmp, bitrate_kbps=96)
        os.replace(mp3_tmp, mp3_path)
    except Exception as enc_err:
        print(f"[story] mp3 encode fallback to wav for {ep_id} p{panel_idx_0+1}: {enc_err}", flush=True)
        served_name = f"panel_{panel_idx_0 + 1:02d}.wav"
        shutil.copyfile(wav_path, os.path.join(ep_dir, served_name))
        audio_bytes = len(wav_bytes)
    finally:
        if os.path.isfile(mp3_tmp):
            try:
                os.remove(mp3_tmp)
            except Exception:
                pass

    audio_url = f"/media/stories/{ep_id}/{served_name}"
    with _story_lock:
        e = _find_episode_unlocked(ep_id)
        if e and panel_idx_0 < len(e.get("panels") or []):
            pobj = e["panels"][panel_idx_0]
            pobj["speech"] = clean
            pobj["audio_status"] = "ready"
            pobj["audio_url"] = audio_url
            pobj["audio_bytes"] = int(audio_bytes)
            pobj["audio_dur_s"] = dur_s
            e["updated_at"] = time.time()
            _save_stories_unlocked()

    return {"ok": True, "audio_url": audio_url, "audio_bytes": audio_bytes, "dur_s": dur_s, "wall_s": round(time.time() - t0, 2)}


def build_episode_bundle(ep_id: str) -> str | None:
    """Write stories/<ep_id>/episode.json and atomic ZIP_STORED bundle.zip for instant 1-shot mobile download."""
    with _story_lock:
        ep = _find_episode_unlocked(ep_id)
        if not ep:
            return None
        ep_snap = json.loads(json.dumps(ep))
        ep_snap.update(_episode_summary_view(ep))
        ep_snap["panels"] = json.loads(json.dumps(ep.get("panels") or []))

    ep_dir = os.path.join(state.STORIES_DIR, ep_id)
    if not os.path.isdir(ep_dir):
        return None

    # Attach clean relative filenames for offline bundle playback
    for p in ep_snap.get("panels") or []:
        img_u = p.get("image_url") or ""
        aud_u = p.get("audio_url") or ""
        p["image_file"] = os.path.basename(img_u) if img_u else ""
        p["audio_file"] = os.path.basename(aud_u) if aud_u else ""

    manifest_path = os.path.join(ep_dir, "episode.json")
    state.atomic_write_json(manifest_path, ep_snap)

    zip_tmp = os.path.join(ep_dir, ".bundle.zip.tmp")
    zip_dst = os.path.join(ep_dir, "bundle.zip")
    with zipfile.ZipFile(zip_tmp, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(manifest_path, arcname="episode.json")
        for p in ep_snap.get("panels") or []:
            for key in ("image_file", "audio_file"):
                fn = p.get(key) or ""
                if fn:
                    full = os.path.join(ep_dir, fn)
                    if os.path.isfile(full):
                        zf.write(full, arcname=fn)
    os.replace(zip_tmp, zip_dst)
    sz = os.path.getsize(zip_dst)
    _update_ep(ep_id, bundle_bytes=int(sz))
    return zip_dst


def ensure_episode_bundle(ep_id: str) -> str | None:
    ep_dir = os.path.join(state.STORIES_DIR, ep_id)
    zip_dst = os.path.join(ep_dir, "bundle.zip")
    if os.path.isfile(zip_dst) and os.path.getsize(zip_dst) > 128:
        return zip_dst
    return build_episode_bundle(ep_id)


def _prune_old_raw_archives():
    """Keep raw/ (lossless PNG + WAV) locally for latest N episodes; only prune older ones already archived on HF."""
    cfg = state.load_config()
    keep_n = max(0, int((cfg.get("story") or {}).get("local_raw_keep", 25)))
    with _story_lock:
        ready_eps = sorted(
            [e for e in _episodes if e.get("status") == "ready"],
            key=lambda x: float(x.get("created_at") or 0),
            reverse=True,
        )
    for idx, ep in enumerate(ready_eps):
        if idx < keep_n:
            continue
        if not ep.get("hf_archived"):
            continue
        raw_dir = os.path.join(state.STORIES_DIR, ep["id"], "raw")
        if os.path.isdir(raw_dir):
            try:
                shutil.rmtree(raw_dir, ignore_errors=True)
                print(f"[story] pruned local raw/ for HF-archived episode {ep['id']}", flush=True)
            except Exception:
                pass


_last_corpus_upload_size = -1


def _upload_episodes_index_hf(token: str, repo_id: str, endpoint: str):
    """Upload refreshed episodes_index.jsonl to the HF dataset repo (only episodes truly archived on HF)."""
    global _last_corpus_upload_size
    with _story_lock:
        rows = sorted(
            [
                e for e in _episodes
                if e.get("status") == "ready"
                and e.get("hf_archived")
                and (e.get("hf_path") or "").strip()
            ],
            key=lambda x: float(x.get("created_at") or 0),
            reverse=True,
        )
        lines = []
        for e in rows:
            lines.append(json.dumps({
                "id": e["id"],
                "title": e.get("title") or "",
                "preset": e.get("preset") or "",
                "kind": e.get("kind") or "essay",
                "author": e.get("author") or "",
                "theme": e.get("theme") or "",
                "summary": e.get("summary") or "",
                "takeaway": e.get("takeaway") or "",
                "panel_count": len(e.get("panels") or []),
                "has_audio": any(p.get("audio_url") for p in (e.get("panels") or [])),
                "hf_path": (e.get("hf_path") or "").strip(),
                "created_at": e.get("created_at") or 0,
            }, ensure_ascii=False))
    idx_tmp = os.path.join(state.SHARDS_TMP_DIR, "episodes_index.jsonl")
    with open(idx_tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    try:
        hf_uploader.upload_tar_shard(
            token=token,
            repo_id=repo_id,
            local_tar_path=idx_tmp,
            repo_path="episodes_index.jsonl",
            endpoint=endpoint,
            commit_message=f"Update episodes_index.jsonl ({len(lines)} archived episodes)",
        )
        corpus_path = os.path.join(state.STORIES_DIR, "director_corpus.jsonl")
        if os.path.isfile(corpus_path):
            csz = os.path.getsize(corpus_path)
            if csz > 10 and csz != _last_corpus_upload_size:
                hf_uploader.upload_tar_shard(
                    token=token,
                    repo_id=repo_id,
                    local_tar_path=corpus_path,
                    repo_path="director_corpus.jsonl",
                    endpoint=endpoint,
                    commit_message="Update director_corpus.jsonl",
                )
                _last_corpus_upload_size = csz
    finally:
        if os.path.isfile(idx_tmp):
            try:
                os.remove(idx_tmp)
            except Exception:
                pass


def archive_episode_to_hf(ep_id: str, force: bool = False) -> dict:
    """Archive a complete Story Theater episode (WebP + MP3 + episode.json + lossless raw PNG/WAV) to HF."""
    cfg = state.load_config()
    scfg = cfg.get("story") or {}
    hf = cfg.get("hf") or {}
    if not force and not bool(scfg.get("hf_archive_enabled", True)):
        return {"ok": False, "skipped": True, "error": "story.hf_archive_enabled is False"}
    token = (scfg.get("hf_token") or hf.get("token") or "").strip()
    repo_id = (scfg.get("hf_repo_id") or "kelinslovk/lyra-salon-archive").strip()
    endpoint = (hf.get("endpoint") or "https://huggingface.co").strip()
    if not token or not repo_id:
        return {"ok": False, "error": "HF token or story.hf_repo_id not configured"}

    ep_dir = os.path.join(state.STORIES_DIR, ep_id)
    if not os.path.isdir(ep_dir):
        return {"ok": False, "error": "Episode directory not found"}

    with _hf_story_lock:
        build_episode_bundle(ep_id)
        with _story_lock:
            ep = _find_episode_unlocked(ep_id)
            if not ep:
                return {"ok": False, "error": "Episode not found"}
            if ep.get("hf_archived") and not force:
                return {"ok": True, "skipped": True, "hf_repo": ep.get("hf_repo"), "hf_path": ep.get("hf_path")}
            created_at = float(ep.get("created_at") or time.time())
            title = ep.get("title") or ep_id

        ym = time.strftime("%Y-%m", time.gmtime(created_at))
        repo_path = f"stories/{ym}/{ep_id}.tar"
        tar_path = os.path.join(state.SHARDS_TMP_DIR, f"story_{ep_id}.tar")
        try:
            with tarfile.open(tar_path, "w") as tf:
                for fn in sorted(os.listdir(ep_dir)):
                    if fn.startswith(".") or fn == "bundle.zip":
                        continue
                    full = os.path.join(ep_dir, fn)
                    if os.path.isfile(full):
                        tf.add(full, arcname=fn)
                raw_dir = os.path.join(ep_dir, "raw")
                if os.path.isdir(raw_dir):
                    for fn in sorted(os.listdir(raw_dir)):
                        full = os.path.join(raw_dir, fn)
                        if os.path.isfile(full):
                            tf.add(full, arcname=f"raw/{fn}")

            tar_sz = os.path.getsize(tar_path)
            print(f"[story] archiving {ep_id} -> {repo_id}/{repo_path} ({tar_sz/1048576:.2f} MiB)...", flush=True)
            hf_uploader.upload_tar_shard(
                token=token,
                repo_id=repo_id,
                local_tar_path=tar_path,
                repo_path=repo_path,
                endpoint=endpoint,
                commit_message=f"Archive story {ep_id}: {title}",
            )
            _update_ep(
                ep_id,
                hf_archived=True,
                hf_repo=repo_id,
                hf_path=repo_path,
                hf_archived_at=time.time(),
            )
            try:
                _upload_episodes_index_hf(token, repo_id, endpoint)
            except Exception as ie:
                print(f"[story] index upload warning: {ie}", flush=True)
            _prune_old_raw_archives()
            return {"ok": True, "id": ep_id, "hf_repo": repo_id, "hf_path": repo_path, "tar_bytes": tar_sz}
        except Exception as e:
            print(f"[story] HF archive failed for {ep_id}: {e}", flush=True)
            return {"ok": False, "error": str(e)}
        finally:
            if os.path.isfile(tar_path):
                try:
                    os.remove(tar_path)
                except Exception:
                    pass


def _archive_episode_async(ep_id: str):
    t = threading.Thread(target=archive_episode_to_hf, args=(ep_id, False), daemon=True, name=f"story-hf-{ep_id[:10]}")
    t.start()


def archive_all_ready_episodes() -> dict:
    with _story_lock:
        targets = [e["id"] for e in _episodes if e.get("status") == "ready" and not e.get("hf_archived")]
    results = [archive_episode_to_hf(eid, force=False) for eid in targets]
    ok_cnt = sum(1 for r in results if r.get("ok"))
    return {"ok": True, "total": len(targets), "archived": ok_cnt, "results": results}


def synthesize_episode_audio(ep_id: str, speeches_override: list[str] | None = None, force: bool = False) -> dict:
    """Synthesize (or backfill) Lyra English TTS for all panels of an episode, rebuild bundle.zip, and re-archive."""
    with _story_lock:
        ep = _find_episode_unlocked(ep_id)
        if not ep:
            raise ValueError("Episode not found")
        panels_copy = json.loads(json.dumps(ep.get("panels") or []))

    if speeches_override and isinstance(speeches_override, list):
        for i, sp in enumerate(speeches_override):
            if i < len(panels_copy) and str(sp or "").strip():
                panels_copy[i]["speech"] = _clean_speech_for_tts(str(sp))
        with _story_lock:
            e = _find_episode_unlocked(ep_id)
            if e:
                for i, p in enumerate(panels_copy):
                    if i < len(e.get("panels") or []):
                        e["panels"][i]["speech"] = p.get("speech") or ""
                _save_stories_unlocked()

    if any(_needs_english_speech(p) for p in panels_copy):
        _translate_missing_speeches(panels_copy, ep_id)
        with _story_lock:
            e = _find_episode_unlocked(ep_id)
            if e:
                for i, p in enumerate(panels_copy):
                    if i < len(e.get("panels") or []):
                        e["panels"][i]["speech"] = p.get("speech") or ""
                _save_stories_unlocked()

    cfg = state.load_config()
    scfg = cfg.get("story") or {}
    ep_dir = os.path.join(state.STORIES_DIR, ep_id)
    os.makedirs(ep_dir, exist_ok=True)

    t0 = time.time()
    ok_cnt = 0
    errors = []
    for i, p in enumerate(panels_copy):
        if not force and p.get("audio_url") and os.path.isfile(os.path.join(ep_dir, os.path.basename(p["audio_url"]))):
            ok_cnt += 1
            continue
        try:
            r = _synthesize_panel_tts(ep_id, i, p.get("speech") or "", p.get("mood") or "warm", ep_dir, scfg)
            if r.get("ok"):
                ok_cnt += 1
        except Exception as e:
            errors.append(f"p{i+1}: {e}")
            with _story_lock:
                ep_live = _find_episode_unlocked(ep_id)
                if ep_live and i < len(ep_live.get("panels") or []):
                    ep_live["panels"][i]["audio_status"] = "error"
                    _save_stories_unlocked()

    build_episode_bundle(ep_id)
    tts_s = round(time.time() - t0, 2)
    return {"ok": True, "id": ep_id, "audio_panels": ok_cnt, "total_panels": len(panels_copy), "tts_s": tts_s, "errors": errors}


def _update_ep(ep_id: str, **fields):
    with _story_lock:
        ep = _find_episode_unlocked(ep_id)
        if not ep:
            return
        ep.update(fields)
        ep["updated_at"] = time.time()
        _save_stories_unlocked()


def _encode_prompts_in_chunks(prompts: list[str], width: int, height: int) -> tuple[list[dict], float]:
    """Encode N prompts in chunks of 4 on Box .16 Q4_K_S TE with te_guard finite validation."""
    t0 = time.time()
    all_items: list[dict] = []
    chunk_sz = 4
    for i in range(0, len(prompts), chunk_sz):
        sub = prompts[i : i + chunk_sz]
        _, enc = state.http_json(
            f"{state.TE_BATCH_API}/v1/encode_batch",
            method="POST",
            body={"prompts": sub, "width": width, "height": height, "return_data": True},
            timeout=120.0,
        )
        items = enc.get("items") or []
        ok_fin, fin_msg = check_te_items_finite(items)
        if not ok_fin:
            print(f"[story] TE corrupted ({fin_msg}) -> healing & retrying", flush=True)
            heal_te_services(f"story_engine: {fin_msg}", state.TE_BATCH_API)
            _, enc = state.http_json(
                f"{state.TE_BATCH_API}/v1/encode_batch",
                method="POST",
                body={"prompts": sub, "width": width, "height": height, "return_data": True},
                timeout=120.0,
            )
            items = enc.get("items") or []
            ok_fin2, fin_msg2 = check_te_items_finite(items)
            if not ok_fin2:
                raise RuntimeError(f"TE still corrupted after heal: {fin_msg2}")
        all_items.extend(items)
    return all_items, round(time.time() - t0, 2)


def _render_panels_gpu22(prompts: list[str]) -> tuple[list[bytes], int, int, float, float]:
    w, h = state.GPU22_WIDTH, state.GPU22_HEIGHT
    items, te_s = _encode_prompts_in_chunks(prompts, w, h)
    st_bytes, _ = workers._build_bucketed_safetensors(items)
    base_seed = random.randint(1, 2**31 - 100)
    seeds = [base_seed + i for i in range(len(prompts))]

    t_gpu = time.time()
    sub = workers._post_multipart(
        f"{state.GPU22_API}/jobs",
        fields={
            "width": str(w),
            "height": str(h),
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
    deadline = time.time() + 240.0
    while time.time() < deadline:
        _, info = state.http_json(f"{state.GPU22_API}/jobs/{jid}", timeout=10.0)
        st = info.get("status")
        if st == "done":
            break
        if st in ("failed", "cancelled"):
            try:
                urllib.request.urlopen(urllib.request.Request(f"{state.GPU22_API}/jobs/{jid}", method="DELETE"), timeout=5).read()
            except Exception:
                pass
            raise RuntimeError(f"gpu22 story job {jid} {st}: {info.get('error', '')}")
        time.sleep(0.8)
    else:
        raise RuntimeError(f"gpu22 story job {jid} timed out")

    with urllib.request.urlopen(f"{state.GPU22_API}/jobs/{jid}/result", timeout=60.0) as r:
        tar_bytes = r.read()
    try:
        urllib.request.urlopen(urllib.request.Request(f"{state.GPU22_API}/jobs/{jid}", method="DELETE"), timeout=5).read()
    except Exception:
        pass

    png_map = {}
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.lower().endswith(".png"):
                stem = os.path.splitext(os.path.basename(m.name))[0]
                if stem.isdigit():
                    png_map[int(stem)] = tf.extractfile(m).read()

    out_pngs = [png_map[i] for i in range(len(prompts)) if i in png_map]
    if len(out_pngs) != len(prompts):
        raise RuntimeError(f"gpu22 returned {len(out_pngs)}/{len(prompts)} PNGs")
    return out_pngs, w, h, te_s, round(time.time() - t_gpu, 2)


def _render_panels_npu17(prompts: list[str], ep_id: str) -> tuple[list[bytes], int, int, float, float]:
    out_pngs = []
    w, h = 512, 896
    t0 = time.time()
    base_seed = random.randint(1, 2**31 - 100)
    for i, p in enumerate(prompts):
        _update_ep(ep_id, stage_detail=f".17 NPU 渲染分镜 {i+1}/{len(prompts)}…")
        _, res = state.http_json(
            f"{state.SDXL_API}/v1/images/generations",
            method="POST",
            body={"prompt": p, "seed": base_seed + i, "output_format": "png"},
            timeout=240.0,
        )
        out_pngs.append(base64.b64decode(res["data"][0]["b64_json"]))
        w = int(res.get("width") or w)
        h = int(res.get("height") or h)
    return out_pngs, w, h, 0.0, round(time.time() - t0, 2)


def _run_episode(ep_id: str):
    t_all = time.time()
    with _story_lock:
        ep = _find_episode_unlocked(ep_id)
        if not ep:
            return
        ep_copy = json.loads(json.dumps(ep))

    try:
        # Stage 1: Use pre-scripted direct submission (e.g. Lyra direct) OR call LLM Director
        if ep_copy.get("pre_scripted") and ep_copy.get("panels"):
            script = {
                "title": ep_copy["title"],
                "summary": ep_copy.get("summary") or "",
                "takeaway": ep_copy.get("takeaway") or "",
                "visual_anchor": ep_copy.get("visual_anchor") or "",
                "panels": ep_copy["panels"],
                "choices": ep_copy.get("choices") or [],
            }
            llm_model = ep_copy.get("author") or "Lyra 亲笔"
            llm_s = 0.0
            _update_ep(
                ep_id,
                status="rendering",
                stage_detail=f"使用「{llm_model}」剧本（{len(script['panels'])} 镜），正在批编码并算图…",
                timings={"llm_s": 0.0},
            )
            print(f"[story] {ep_id} direct-script '{script['title']}' ({len(script['panels'])} panels, author={llm_model})", flush=True)
        else:
            _update_ep(ep_id, status="scripting", stage_detail="导演 Agent 正在编写分镜剧本与思考台词…")
            script, llm_model, llm_s = _generate_storyboard(ep_copy)
            story_runtime["last_llm_model"] = llm_model
            _update_ep(
                ep_id,
                title=script["title"],
                summary=script["summary"],
                takeaway=script.get("takeaway") or "",
                visual_anchor=script["visual_anchor"],
                panels=script["panels"],
                panel_count=len(script["panels"]),
                choices=script["choices"],
                author=llm_model,
                llm_model=llm_model,
                status="rendering",
                stage_detail=f"剧本完成（{len(script['panels'])} 镜），正在批编码并算图…",
                timings={"llm_s": llm_s},
            )
            print(f"[story] {ep_id} scripted '{script['title']}' ({len(script['panels'])} panels, llm={llm_s}s, model={llm_model})", flush=True)

        # Kick off Box .15 Lyra TTS in parallel with .22 GPU rendering + .18 VIP SR (zero extra wall time!)
        cfg = state.load_config()
        scfg = cfg.get("story") or {}
        ep_dir = os.path.join(state.STORIES_DIR, ep_id)
        os.makedirs(ep_dir, exist_ok=True)
        tts_enabled = bool(scfg.get("tts_enabled", True))
        tts_stats = {"tts_s": 0.0, "ok": 0}
        tts_thread = None
        if tts_enabled:
            def _tts_bg():
                t_tts = time.time()
                try:
                    panels_for_tts = json.loads(json.dumps(script["panels"]))
                    if any(_needs_english_speech(p) for p in panels_for_tts):
                        _translate_missing_speeches(panels_for_tts, "")
                        with _story_lock:
                            e = _find_episode_unlocked(ep_id)
                            if e:
                                for idx_p, pp in enumerate(panels_for_tts):
                                    if idx_p < len(e.get("panels") or []):
                                        e["panels"][idx_p]["speech"] = pp.get("speech") or ""
                                _save_stories_unlocked()
                    for idx_p, pp in enumerate(panels_for_tts):
                        sp = pp.get("speech") or ""
                        if not sp.strip():
                            continue
                        try:
                            r_tts = _synthesize_panel_tts(ep_id, idx_p, sp, pp.get("mood") or "warm", ep_dir, scfg)
                            if r_tts.get("ok"):
                                tts_stats["ok"] += 1
                        except Exception as pe:
                            print(f"[story] TTS panel {idx_p+1} failed for {ep_id}: {pe}", flush=True)
                except Exception as te:
                    print(f"[story] TTS background thread err for {ep_id}: {te}", flush=True)
                tts_stats["tts_s"] = round(time.time() - t_tts, 2)

            tts_thread = threading.Thread(target=_tts_bg, daemon=True, name=f"story-tts-{ep_id[:10]}")
            tts_thread.start()

        # Stage 2: Render all panels coherently (.22 GPU batch preferred, .17 NPU fallback)
        prompts = [p["prompt"] for p in script["panels"]]
        reachable, loaded, _, _ = workers._gpu22_health()
        draining = state.gpu22_drain_event.is_set()
        if reachable and loaded and not draining:
            backend = "gpu22"
            _update_ep(ep_id, backend=backend, stage_detail=f".16 Q4_K_S TE + .22 GPU 合批算图 ({len(prompts)} 镜) + .15 并行配音…")
            raw_pngs, raw_w, raw_h, te_s, render_s = _render_panels_gpu22(prompts)
        else:
            backend = "npu17"
            _update_ep(ep_id, backend=backend, stage_detail=f".22 未挂载，回退 .17 NPU 逐镜算图 ({len(prompts)} 镜)…")
            raw_pngs, raw_w, raw_h, te_s, render_s = _render_panels_npu17(prompts, ep_id)

        # Stage 3: Guaranteed VIP Priority SR on Box #5 .18 0.75B K20-100K!
        raw_dir = os.path.join(ep_dir, "raw")
        os.makedirs(raw_dir, exist_ok=True)
        webp_q = int(scfg.get("webp_quality", 90))
        use_vip_sr = bool(scfg.get("sr_priority", True))

        _update_ep(
            ep_id,
            status="sr",
            stage_detail=f"算图完成 ({render_s:.1f}s)，全部 {len(raw_pngs)} 镜已切入 .18 0.75B VIP 优先超分队列…",
            timings={"llm_s": llm_s, "te_s": te_s, "render_s": render_s},
        )

        n_total = len(raw_pngs)
        done_ev = threading.Event()
        done_lock = threading.Lock()
        done_count = [0]
        t_sr_start = time.time()

        def _make_callback(panel_idx_0: int):
            def _on_sr_done(final_png: bytes, out_w: int, out_h: int, meta: dict):
                fname = f"panel_{panel_idx_0 + 1:02d}.webp"
                raw_png_dst = os.path.join(raw_dir, f"panel_{panel_idx_0 + 1:02d}.png")
                tmp_webp = os.path.join(ep_dir, f".tmp_{panel_idx_0 + 1:02d}.webp")
                dst_webp = os.path.join(ep_dir, fname)
                try:
                    # Keep lossless SR PNG under raw/ for local raw retention & HF archival
                    with open(raw_png_dst, "wb") as f:
                        f.write(final_png)
                    webp_sz = state.encode_webp(raw_png_dst, tmp_webp, quality=webp_q)
                    os.replace(tmp_webp, dst_webp)
                finally:
                    if os.path.isfile(tmp_webp):
                        try:
                            os.remove(tmp_webp)
                        except Exception:
                            pass

                with done_lock:
                    done_count[0] += 1
                    cur_done = done_count[0]

                with _story_lock:
                    e = _find_episode_unlocked(ep_id)
                    if e and panel_idx_0 < len(e.get("panels") or []):
                        pobj = e["panels"][panel_idx_0]
                        pobj["status"] = "ready"
                        pobj["image_url"] = f"/media/stories/{ep_id}/{fname}"
                        pobj["width"] = int(out_w)
                        pobj["height"] = int(out_h)
                        pobj["webp_bytes"] = int(webp_sz)
                        pobj["sr_applied"] = bool(meta.get("sr_applied", False))
                        pobj["sr_npu_ms"] = str(meta.get("npu_ms", ""))
                        pobj["sr_wall_ms"] = float(meta.get("wall_ms", 0.0))
                        e["stage_detail"] = f".18 0.75B VIP 优先超分进度 {cur_done}/{n_total}…"
                        e["updated_at"] = time.time()
                        _save_stories_unlocked()

                if cur_done >= n_total:
                    done_ev.set()

            return _on_sr_done

        for i, png_raw in enumerate(raw_pngs):
            cb = _make_callback(i)
            if use_vip_sr:
                sr_worker.enqueue_priority_sr({
                    "source": f"story:{ep_id}:p{i+1}",
                    "png_raw": png_raw,
                    "width": raw_w,
                    "height": raw_h,
                    "on_done": cb,
                })
            else:
                cb(png_raw, raw_w, raw_h, {"sr_applied": False})

        if not done_ev.wait(timeout=max(120.0, n_total * 60.0)):
            raise RuntimeError("VIP SR timed out waiting for panels")

        if tts_thread is not None:
            tts_thread.join(timeout=120.0)

        build_episode_bundle(ep_id)
        sr_s = round(time.time() - t_sr_start, 2)
        total_s = round(time.time() - t_all, 2)
        tts_tag = f" · 🎙 {tts_stats['ok']}/{n_total} 配音" if tts_enabled else ""
        _update_ep(
            ep_id,
            status="ready",
            stage_detail=f"成片完成（{n_total} 镜 2x 超分{tts_tag} · 总耗时 {total_s:.1f}s）",
            error="",
            timings={
                "llm_s": llm_s,
                "te_s": te_s,
                "render_s": render_s,
                "sr_s": sr_s,
                "tts_s": tts_stats["tts_s"],
                "total_s": total_s,
            },
        )
        story_runtime["last_error"] = None
        if bool(scfg.get("hf_archive_enabled", True)):
            _archive_episode_async(ep_id)
        print(
            f"[story] {ep_id} READY '{script['title']}' backend={backend} "
            f"llm={llm_s}s te={te_s}s render={render_s}s sr_vip={sr_s}s tts={tts_stats['tts_s']}s total={total_s}s",
            flush=True,
        )
    except Exception as e:
        err_msg = str(e)
        story_runtime["last_error"] = err_msg
        _update_ep(ep_id, status="error", error=err_msg, stage_detail=f"制作失败: {err_msg[:120]}")
        print(f"[story] {ep_id} ERROR: {err_msg}", flush=True)


def _hf_archive_retry_loop():
    """Periodically backfill any ready episodes whose initial HF upload failed (e.g. transient proxy blip)."""
    time.sleep(90.0)
    while True:
        try:
            cfg = state.load_config()
            scfg = cfg.get("story") or {}
            if bool(scfg.get("hf_archive_enabled", True)):
                with _story_lock:
                    pending = sorted(
                        [e for e in _episodes if e.get("status") == "ready" and not e.get("hf_archived")],
                        key=lambda x: float(x.get("created_at") or 0),
                    )
                    pending_ids = [e["id"] for e in pending]
                if pending_ids:
                    print(f"[story] HF retry sweep: {len(pending_ids)} unarchived ready episode(s)", flush=True)
                for eid in pending_ids:
                    res = archive_episode_to_hf(eid, force=False)
                    if not res.get("ok"):
                        # Network/proxy likely still unreachable — abort sweep and retry later
                        break
                    time.sleep(2.0)
        except Exception as e:
            print(f"[story] HF retry sweep err: {e}", flush=True)
        time.sleep(300.0)


def story_worker_loop():
    story_runtime["worker_started"] = True
    threading.Thread(target=_hf_archive_retry_loop, daemon=True, name="story-hf-retry").start()
    print("[story] Story Theater background worker started", flush=True)
    while True:
        with _story_cond:
            while not _story_queue:
                story_runtime["active_episode_id"] = None
                story_runtime["queue_len"] = 0
                _story_cond.wait(timeout=2.0)
            ep_id = _story_queue.popleft()
            story_runtime["active_episode_id"] = ep_id
            story_runtime["queue_len"] = len(_story_queue)
        _run_episode(ep_id)
