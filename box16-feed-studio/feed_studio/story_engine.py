"""Experimental Story Theater (情景小剧场) engine for Feed Studio.

Generates coherent multi-panel visual mini-episodes (4-6 panels):
1. Calls OpenAI-compatible LLM (AMD Cloud default / OpenRouter override, with rate-limit guard)
   to write a locked visual anchor + panel storyboard + Chinese dialogue + 2 sequel choices.
2. Renders all panels in ONE coherent batch on .22 GPU (or falls back to .17 NPU proxy).
3. Sends EVERY panel into Box #5 .18 0.75B SR via ``sr_worker.enqueue_priority_sr`` (VIP lane,
   never evicted or raw-passthrough'd) and stores WebP panels persistently under ``stories/``.
"""
from collections import deque
import base64
import io
import json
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

sys.path.insert(0, "/data/qwen_image_21")
try:
    from te_guard import check_te_items_finite, clamp_prompt_for_te, heal_te_services
except ImportError:
    def check_te_items_finite(items): return True, "ok"
    def clamp_prompt_for_te(p, max_chars=480): return p
    def heal_te_services(reason, te_url=""): return False

from . import prompt_agent, sr_worker, state, workers


STORY_PRESETS = {
    "lyra_cozy": {
        "label": "🌙 星夜书房 · 调参咖啡局",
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
        "label": "🎀 地雷系约会 · 夜色私语",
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
        "label": "☀️ 阳光午后 · 衣橱试装记",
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
        "label": "🎲 Lyra 盲盒小剧场",
        "theme": "给 Lyra 随机设计一段有趣、生活化又有暧昧电影感的小情景故事，穿搭、鞋袜与场景大胆出彩",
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
        # Any episode left mid-flight before a server restart becomes interrupted
        changed = False
        for ep in _episodes:
            if ep.get("status") in ("queued", "scripting", "encoding", "rendering", "sr"):
                ep["status"] = "error"
                ep["error"] = ep.get("error") or "interrupted by service restart"
                changed = True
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
    cover_url = ""
    for p in panels:
        if p.get("image_url"):
            cover_url = p["image_url"]
            break
    return {
        "id": ep["id"],
        "title": ep.get("title") or "制作中…",
        "preset": ep.get("preset") or "custom",
        "theme": ep.get("theme") or "",
        "summary": ep.get("summary") or "",
        "visual_anchor": ep.get("visual_anchor") or "",
        "status": ep.get("status") or "queued",
        "stage_detail": ep.get("stage_detail") or "",
        "error": ep.get("error") or "",
        "panel_count": int(ep.get("panel_count") or len(panels) or 4),
        "ready_panels": ready_cnt,
        "sr_panels": sr_cnt,
        "cover_url": cover_url,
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
        return [_episode_summary_view(ep) for ep in rows[: max(1, min(200, int(limit)))]]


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
        "presets": [
            {"id": k, "label": v["label"], "theme": v["theme"]}
            for k, v in STORY_PRESETS.items()
        ],
    }


def create_episode_request(body: dict) -> dict:
    cfg = state.load_config()
    scfg = cfg.get("story") or {}
    preset = str(body.get("preset") or "lyra_cozy").strip()
    if preset not in STORY_PRESETS and preset != "custom":
        preset = "lyra_cozy"
    theme = str(body.get("theme") or "").strip()
    if not theme and preset in STORY_PRESETS:
        theme = STORY_PRESETS[preset]["theme"]
    if not theme:
        theme = STORY_PRESETS["lyra_cozy"]["theme"]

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
        "theme": theme,
        "summary": "",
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
            cur = {"idx": int(m_panel.group(1)), "framing": "", "action": "", "speaker": "Lyra", "mood": "warm", "dialogue": ""}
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
            elif cur is not None and last_field in ("dialogue", "action", "framing"):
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
        "visual_anchor": anchor,
        "panels": panels,
        "choices": choices,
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
    preset = ep.get("preset") or "lyra_cozy"
    anchor_hint = (STORY_PRESETS.get(preset) or {}).get("anchor_hint") or ""
    parent_ctx = ep.get("parent_ctx")
    choice_taken = ep.get("choice_taken") or ""

    sys_prompt = (
        "You are the Story Director & Visual Novel Scriptwriter for 'Lyra Story Theater' (情景小剧场).\n"
        "Write a coherent, atmospheric visual short episode rendered as vertical 9:16 candid 35mm photography.\n\n"
        "RULES:\n"
        "1. CHARACTER & VISUAL CONSISTENCY: Write ONE concise English `ANCHOR:` (32-48 words) that LOCKS "
        "the character's exact appearance, hair, outfit, legwear & footwear (e.g. ribbed knee socks / sheer tights / "
        "platform Mary Janes / loafers / boots), accessories, and setting + lighting so all panels look like the SAME continuous scene.\n"
        "2. PANEL PROGRESSION: Write EXACTLY the requested number of `[PANEL N]` blocks forming a real mini narrative arc "
        "(establishing shot -> reaction/conversation -> interactive gesture or full-body/seated legwear showcase -> warm lingering ending).\n"
        "3. SHOT PROMPTS: In each panel, `FRAMING:` is 4-8 English words (include at least 1-2 full-body or seated-knee-up "
        "vertical shots so outfit, legwear, and shoes shine!), and `ACTION:` is 10-18 English words describing ONLY that panel's "
        "specific pose, gesture, and expression (do NOT repeat the full outfit or setting).\n"
        "4. DIALOGUE: Write crisp, natural Chinese `DIALOGUE:` (1-2 short sentences, max 45 Chinese chars) in Lyra's warm, crisp, "
        "lightly playful, grounded companion tone. `SPEAKER:` is usually Lyra (or 旁白).\n"
        "5. MOOD: `MOOD:` MUST be one of: warm, playful, tender, dry, firm.\n"
        "6. CHOICES: Provide `CHOICE1:` and `CHOICE2:` (2 short Chinese sequel choices, 8-20 chars each).\n"
        "7. Keep everything tasteful, non-explicit editorial photography.\n"
        "8. Output PLAIN TEXT INI-STYLE ONLY (NO JSON, NO markdown code fences, NO extra commentary). Exact format:\n"
        "TITLE: <4-12字中文剧集名>\n"
        "SUMMARY: <1-2句中文剧情梗概>\n"
        "ANCHOR: <single-line English locked visual anchor>\n"
        "CHOICE1: <分支选择1>\n"
        "CHOICE2: <分支选择2>\n\n"
        "[PANEL 1]\n"
        "FRAMING: <4-8 English words>\n"
        "ACTION: <10-18 English words>\n"
        "SPEAKER: Lyra\n"
        "MOOD: warm\n"
        "DIALOGUE: <1-2句中文台词>\n\n"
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
        # Put framing first so even 96-token NPU fallback keeps framing + anchor intact
        full_prompt = clamp_prompt_for_te(f"Candid 35mm photo, {framing}, {anchor}, {action}", max_chars=460)
        mood = str(rp.get("mood") or "warm").strip().lower()
        if mood not in valid_moods:
            mood = "warm"
        norm_panels.append({
            "idx": i,
            "framing": framing,
            "action": action,
            "prompt": full_prompt,
            "speaker": str(rp.get("speaker") or "Lyra").strip()[:24],
            "dialogue": str(rp.get("dialogue") or "").strip()[:140],
            "mood": mood,
            "status": "pending",
            "image_url": "",
            "width": 0,
            "height": 0,
            "webp_bytes": 0,
            "sr_applied": False,
            "sr_npu_ms": "",
            "sr_wall_ms": 0.0,
        })

    choices = [str(c).strip()[:40] for c in (parsed.get("choices") or []) if str(c).strip()][:2]
    if len(choices) < 2:
        choices = ["继续聊下去，换个角度拍几张", "出门去附近夜景散散步"]

    script = {
        "title": str(parsed.get("title") or f"Lyra 小剧场 #{ep.get('episode_num', 1)}").strip()[:32],
        "summary": str(parsed.get("summary") or "").strip()[:240],
        "visual_anchor": anchor,
        "panels": norm_panels,
        "choices": choices,
    }
    return script, model, llm_s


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
        # Stage 1: LLM Director writes storyboard
        _update_ep(ep_id, status="scripting", stage_detail="导演 Agent 正在编写分镜剧本与台词…")
        script, llm_model, llm_s = _generate_storyboard(ep_copy)
        story_runtime["last_llm_model"] = llm_model
        _update_ep(
            ep_id,
            title=script["title"],
            summary=script["summary"],
            visual_anchor=script["visual_anchor"],
            panels=script["panels"],
            panel_count=len(script["panels"]),
            choices=script["choices"],
            llm_model=llm_model,
            status="rendering",
            stage_detail=f"剧本完成（{len(script['panels'])} 镜），正在批编码并算图…",
            timings={"llm_s": llm_s},
        )
        print(f"[story] {ep_id} scripted '{script['title']}' ({len(script['panels'])} panels, llm={llm_s}s, model={llm_model})", flush=True)

        # Stage 2: Render all panels coherently (.22 GPU batch preferred, .17 NPU fallback)
        prompts = [p["prompt"] for p in script["panels"]]
        reachable, loaded, _, _ = workers._gpu22_health()
        draining = state.gpu22_drain_event.is_set()
        if reachable and loaded and not draining:
            backend = "gpu22"
            _update_ep(ep_id, backend=backend, stage_detail=f".16 Q4_K_S TE + .22 GPU 合批算图 ({len(prompts)} 镜)…")
            raw_pngs, raw_w, raw_h, te_s, render_s = _render_panels_gpu22(prompts)
        else:
            backend = "npu17"
            _update_ep(ep_id, backend=backend, stage_detail=f".22 未挂载，回退 .17 NPU 逐镜算图 ({len(prompts)} 镜)…")
            raw_pngs, raw_w, raw_h, te_s, render_s = _render_panels_npu17(prompts, ep_id)

        # Stage 3: Guaranteed VIP Priority SR on Box #5 .18 0.75B K20-100K!
        ep_dir = os.path.join(state.STORIES_DIR, ep_id)
        os.makedirs(ep_dir, exist_ok=True)
        cfg = state.load_config()
        webp_q = int((cfg.get("story") or {}).get("webp_quality", 88))
        use_vip_sr = bool((cfg.get("story") or {}).get("sr_priority", True))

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
                tmp_png = os.path.join(ep_dir, f".tmp_{panel_idx_0 + 1:02d}.png")
                tmp_webp = os.path.join(ep_dir, f".tmp_{panel_idx_0 + 1:02d}.webp")
                dst_webp = os.path.join(ep_dir, fname)
                try:
                    with open(tmp_png, "wb") as f:
                        f.write(final_png)
                    webp_sz = state.encode_webp(tmp_png, tmp_webp, quality=webp_q)
                    os.replace(tmp_webp, dst_webp)
                finally:
                    for p in (tmp_png, tmp_webp):
                        if os.path.isfile(p):
                            try:
                                os.remove(p)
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

        sr_s = round(time.time() - t_sr_start, 2)
        total_s = round(time.time() - t_all, 2)
        _update_ep(
            ep_id,
            status="ready",
            stage_detail=f"成片完成（{n_total} 镜全员 2x 超分 · 总耗时 {total_s:.1f}s）",
            error="",
            timings={"llm_s": llm_s, "te_s": te_s, "render_s": render_s, "sr_s": sr_s, "total_s": total_s},
        )
        story_runtime["last_error"] = None
        print(
            f"[story] {ep_id} READY '{script['title']}' backend={backend} "
            f"llm={llm_s}s te={te_s}s render={render_s}s sr_vip={sr_s}s total={total_s}s",
            flush=True,
        )
    except Exception as e:
        err_msg = str(e)
        story_runtime["last_error"] = err_msg
        _update_ep(ep_id, status="error", error=err_msg, stage_detail=f"制作失败: {err_msg[:120]}")
        print(f"[story] {ep_id} ERROR: {err_msg}", flush=True)


def story_worker_loop():
    story_runtime["worker_started"] = True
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
