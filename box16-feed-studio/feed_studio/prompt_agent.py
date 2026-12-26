"""Prompt sampling (with preference weighting), plaintext dimension parsing, and OpenAI task expand/refine agent."""
import json
import random
import re
import threading
import time
import urllib.error
import urllib.request

from . import state


_pref_cache_lock = threading.Lock()
_pref_cache = {"ts": 0.0, "total_marks": 0, "global": {}, "by_task": {}}


def _get_preference_counts(force: bool = False) -> dict:
    now = time.time()
    with _pref_cache_lock:
        if not force and (now - _pref_cache["ts"]) < 60.0 and _pref_cache["ts"] > 0:
            return _pref_cache
    marks = state.items_db.get_all_marks()
    g_cnt: dict[str, dict[str, int]] = {}
    t_cnt: dict[int, dict[str, dict[str, int]]] = {}
    for it in marks:
        tid = int(it.get("task_id") or 0)
        attrs = it.get("attrs") or {}
        if not isinstance(attrs, dict):
            continue
        for k, v in attrs.items():
            ks = str(k).strip()
            vs = str(v).strip()
            if not ks or not vs:
                continue
            gd = g_cnt.setdefault(ks, {})
            gd[vs] = gd.get(vs, 0) + 1
            td = t_cnt.setdefault(tid, {}).setdefault(ks, {})
            td[vs] = td.get(vs, 0) + 1
    snap = {"ts": now, "total_marks": len(marks), "global": g_cnt, "by_task": t_cnt}
    with _pref_cache_lock:
        _pref_cache.clear()
        _pref_cache.update(snap)
        return _pref_cache


def sample_prompt(task: dict) -> tuple[str, dict, str]:
    dims = task.get("dimensions") or []
    attrs = {}
    parts = []
    if task.get("prompt_prefix"):
        parts.append(task["prompt_prefix"].strip())

    pcfg = (state.load_config().get("preference") or {})
    use_pref = bool(pcfg.get("enabled", False))
    explore = max(0.0, min(1.0, float(pcfg.get("explore_ratio", 0.20))))
    strength = max(0.1, min(10.0, float(pcfg.get("strength", 1.5))))
    pref_snap = _get_preference_counts() if use_pref else None
    tid = int(task.get("id") or 0)
    do_weighted = bool(use_pref and pref_snap and pref_snap.get("total_marks", 0) >= 5 and random.random() >= explore)

    for dim in dims:
        vals = [str(v).strip() for v in (dim.get("values") or []) if str(v).strip()]
        if not vals:
            continue
        key = str(dim.get("key") or dim.get("label") or "attr")
        if do_weighted:
            t_map = (pref_snap["by_task"].get(tid) or {}).get(key) or {}
            g_map = pref_snap["global"].get(key) or {}
            src_map = t_map if sum(t_map.values()) >= 3 else g_map
            if src_map:
                weights = [1.0 + strength * float(src_map.get(v, 0)) for v in vals]
                choice = random.choices(vals, weights=weights, k=1)[0]
            else:
                choice = random.choice(vals)
        else:
            choice = random.choice(vals)
        attrs[key] = choice
        parts.append(choice)
    if task.get("prompt_suffix"):
        parts.append(task["prompt_suffix"].strip())
    prompt = ", ".join(parts) if parts else (task.get("seed_theme") or "editorial photography")
    return prompt, attrs, state.FIXED_ASPECT_RATIO


def _norm_dim_key(label: str) -> str:
    k = re.sub(r"[^a-zA-Z0-9]+", "_", (label or "attr").lower()).strip("_")
    return k[:32] or "attr"


def parse_plaintext_expansion(text: str) -> dict:
    raw = (text or "").strip()
    valid_ars = {"9:16", "3:4", "2:3", "1:1", "4:3", "16:9"}

    def _parse_ars(val) -> list[str]:
        if isinstance(val, list):
            toks = [str(x).strip() for x in val]
        else:
            toks = re.split(r"[\s,/|]+", str(val or "").strip())
        out = []
        for t in toks:
            if t in valid_ars and t not in out:
                out.append(t)
        return out

    # JSON fallback if the model ignores plaintext instructions
    if raw.startswith("{") or "```json" in raw.lower():
        try:
            m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, re.S | re.I)
            jtxt = m.group(1) if m else raw[raw.find("{") : raw.rfind("}") + 1]
            parsed = json.loads(jtxt)
            if isinstance(parsed, dict) and isinstance(parsed.get("dimensions"), list):
                dims = []
                for d in parsed["dimensions"]:
                    vals = [str(v).strip() for v in (d.get("values") or []) if str(v).strip()]
                    if vals:
                        lbl = str(d.get("label") or d.get("key") or "attr").strip()
                        dims.append({"key": _norm_dim_key(d.get("key") or lbl), "label": lbl, "values": vals})
                return {
                    "task_name": str(parsed.get("task_name", "")).strip(),
                    "aspect_ratios": _parse_ars(parsed.get("aspect_ratios")),
                    "rationale": str(parsed.get("rationale", "")).strip(),
                    "prompt_prefix": str(parsed.get("prompt_prefix", "")).strip(),
                    "prompt_suffix": str(parsed.get("prompt_suffix", "")).strip(),
                    "dimensions": dims,
                }
        except Exception:
            pass

    task_name = ""
    aspect_ratios: list[str] = []
    rationale = ""
    changes = ""
    prefix = ""
    suffix = ""
    dims: list[dict] = []
    cur = None
    seen_cur = set()

    reserved_headers = {
        "prefix", "style_prefix", "suffix", "quality_suffix",
        "task_name", "name", "title", "aspect_ratios", "aspect_ratio", "ratios",
        "rationale", "design_note", "plan", "note", "theme", "style", "output",
        "changes", "summary", "reply", "agent_reply", "diff",
    }

    def push_val(v: str):
        nonlocal cur
        if cur is None:
            cur = {"key": "elements", "label": "Elements", "values": []}
            dims.append(cur)
        v = re.sub(r"^[\-\*\u2022\u00b7]+\s*", "", v).strip()
        v = re.sub(r"^\d+[\.\)]\s*", "", v).strip()
        v = v.strip("`\"' ").strip()
        if not v or v.lower() in ("...", "none"):
            return
        # If line contains 3+ comma-separated short items, split them cleanly
        parts = [p.strip() for p in v.split(",")]
        if len(parts) >= 3 and all(0 < len(p.split()) <= 5 for p in parts if p):
            for p in parts:
                pl = p.lower()
                if p and pl not in seen_cur:
                    seen_cur.add(pl)
                    cur["values"].append(p)
        else:
            vl = v.lower()
            if vl not in seen_cur:
                seen_cur.add(vl)
                cur["values"].append(v)

    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```"):
            continue
        m_tn = re.match(r"^(?:TASK_NAME|NAME|TITLE)\s*[:：]\s*(.+)$", line, re.I)
        if m_tn:
            task_name = m_tn.group(1).strip().strip("<>\"'")
            continue
        m_ar = re.match(r"^(?:ASPECT_RATIOS?|RATIOS?)\s*[:：]\s*(.+)$", line, re.I)
        if m_ar:
            aspect_ratios = _parse_ars(m_ar.group(1))
            continue
        m_chg = re.match(r"^(?:CHANGES|SUMMARY|REPLY|AGENT_REPLY|变更说明|修改说明)\s*[:：]\s*(.+)$", line, re.I)
        if m_chg:
            changes = m_chg.group(1).strip()
            continue
        m_rat = re.match(r"^(?:RATIONALE|DESIGN_NOTE|PLAN|思路|拆解说明)\s*[:：]\s*(.+)$", line, re.I)
        if m_rat:
            rationale = m_rat.group(1).strip()
            continue
        mp = re.match(r"^(?:PREFIX|STYLE_PREFIX)\s*[:：]\s*(.+)$", line, re.I)
        if mp:
            prefix = mp.group(1).strip().strip("<>")
            continue
        ms = re.match(r"^(?:SUFFIX|QUALITY_SUFFIX)\s*[:：]\s*(.+)$", line, re.I)
        if ms:
            suffix = ms.group(1).strip().strip("<>")
            continue
        mh = re.match(r"^\[([^\]]+)\]\s*$", line)
        if not mh:
            mh = re.match(r"^#{1,4}\s*(.+?)\s*$", line)
        if not mh:
            mh_colon = re.match(r"^([A-Za-z][A-Za-z0-9 _/\-]{1,36})\s*[:：]\s*(.*)$", line)
            if mh_colon and _norm_dim_key(mh_colon.group(1)) not in reserved_headers and mh_colon.group(1).strip().lower() not in reserved_headers:
                hdr = mh_colon.group(1).strip()
                rest = mh_colon.group(2).strip()
                cur = {"key": _norm_dim_key(hdr), "label": hdr, "values": []}
                dims.append(cur)
                seen_cur = set()
                if rest:
                    push_val(rest)
                continue
        if mh:
            hdr_raw = mh.group(1).strip()
            if "|" in hdr_raw:
                k_part, l_part = hdr_raw.split("|", 1)
                key, label = _norm_dim_key(k_part.strip()), l_part.strip()
            else:
                key, label = _norm_dim_key(hdr_raw), hdr_raw
            cur = {"key": key, "label": label, "values": []}
            dims.append(cur)
            seen_cur = set()
            continue
        push_val(line)

    dims = [d for d in dims if d.get("values")]
    return {
        "task_name": task_name,
        "aspect_ratios": aspect_ratios,
        "rationale": rationale,
        "changes": changes,
        "prompt_prefix": prefix,
        "prompt_suffix": suffix,
        "dimensions": dims,
    }


def _call_chat_stream_or_sync(url: str, api_key: str, model: str, messages: list, max_tokens: int = 2000, timeout: int = 60) -> str:
    hdrs = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "sdxl-feed/1.0",
    }
    for attempt in range(3):
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.85,
            "max_tokens": max_tokens,
            "stream": True,
        }
        try:
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
            parts = []
            with urllib.request.urlopen(req, timeout=timeout) as r:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    ds = line[5:].strip()
                    if ds == "[DONE]":
                        break
                    try:
                        obj = json.loads(ds)
                        delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                        # Intentionally skip reasoning / reasoning_content
                        if delta.get("content"):
                            parts.append(delta["content"])
                    except Exception:
                        pass
            txt = "".join(parts).strip()
            if txt:
                return txt
            # Fallback to non-streaming if stream returned empty content
            payload["stream"] = False
            req2 = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
            with urllib.request.urlopen(req2, timeout=timeout) as r2:
                resp = json.loads(r2.read().decode("utf-8"))
            txt2 = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            if txt2.strip():
                return txt2.strip()
            raise RuntimeError("Model returned empty content")
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", "replace")
            if e.code == 429 and attempt < 2:
                m_wait = re.search(r"retry in (\d+)", err_body, re.I)
                wait_s = min(20, int(m_wait.group(1)) + 1) if m_wait else 8
                print(f"[sdxl-feed] expand HTTP 429, retrying in {wait_s}s (attempt {attempt+1}/3)", flush=True)
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"LLM API HTTP {e.code}: {err_body[:300]}")
        except Exception:
            if attempt < 2:
                time.sleep(3)
                continue
            raise
    raise RuntimeError("LLM API exhausted retries")


def sample_prompts_preview(task_like: dict, count: int = 5) -> list[dict]:
    n = max(1, min(20, int(count or 5)))
    out = []
    for _ in range(n):
        prompt, attrs, ar = sample_prompt(task_like)
        out.append({"prompt": prompt, "attrs": attrs, "aspect_ratio": ar})
    return out


def expand_elements_openai(req_body: dict) -> dict:
    t0 = time.time()
    cfg = state.load_config()
    oa = cfg["openai"]
    base_url = (oa.get("base_url") or "").strip().rstrip("/")
    api_key = (oa.get("api_key") or "").strip()
    model = (req_body.get("model") or oa.get("model") or "Qwen3.8-Flash-Next").strip()
    if not base_url or not api_key:
        raise ValueError("Please configure OpenAI base_url and api_key in API Settings first")

    theme = str(req_body.get("theme", "")).strip()
    if not theme:
        raise ValueError("Missing 'theme'")
    style_hint = str(req_body.get("style_hint", "")).strip()
    num_dims = req_body.get("num_dimensions")
    vals_per_dim = req_body.get("values_per_dim")
    target_dims = max(5, min(7, int(num_dims))) if num_dims else None
    target_vals = max(10, min(20, int(vals_per_dim))) if vals_per_dim else None
    existing_text = str(req_body.get("existing_text") or "").strip()
    if not existing_text and req_body.get("existing_dimensions"):
        existing_text = state.format_dimensions_plaintext(req_body["existing_dimensions"])

    sys_prompt = (
        "You are an expert Visual Art Director & Qwen-Image Prompt Architect.\n"
        "The user gives a single short wish in Chinese or English (for example: \"我想看腿\").\n"
        "Think carefully like an agent and independently design a complete, tasteful, high-variety editorial photography combinator.\n\n"
        "CRITICAL ORTHOGONALITY & COHERENCE RULES:\n"
        "Our generator builds prompts by picking EXACTLY ONE random phrase from EACH [dimension] independently (full Cartesian product).\n"
        "Therefore EVERY pair of dimensions MUST be strictly mutually orthogonal and physically compatible:\n"
        "1. NEVER split mutually-exclusive states into separate dimensions.\n"
        "   - BAD: separate [standing_poses] and [seated_poses] -> produces impossible \"standing while sitting\".\n"
        "   - GOOD: ONE unified [pose] dimension containing standing, walking, seated, and leaning poses.\n"
        "2. NEVER split dependent attributes that can contradict each other.\n"
        "   - BAD: [legwear] with \"bare legs, no socks\" + [sock_material] with \"ribbed wool\" -> produces \"bare legs, ribbed wool\".\n"
        "   - GOOD: fuse presence+style+material into ONE self-contained [legwear] dimension (e.g. \"bare legs with no socks\", \"sheer 15-denier black tights\", \"ribbed cream cotton crew socks\").\n"
        "3. Every random pick of 1 phrase per dimension MUST read cleanly and form a plausible, coherent photograph.\n"
        "4. Design 5-7 strictly orthogonal dimensions (e.g. for fashion/legs: [pose], [legwear], [footwear], [bottoms], [setting], [lighting], [framing]). Choose whatever dimensions naturally fit the user's wish — do NOT blindly copy fashion dimensions for non-fashion themes.\n"
        "5. Provide 10-14 concrete, vivid, visually distinct English photography phrases per dimension (2-8 words each).\n"
        "6. The output canvas is STRICTLY FIXED to vertical mobile portrait (9:16 / 1:2 mixed: 512x896 on NPU & 544x960 on GPU). Compose framing/pose ideas suited to vertical portrait framing, and do NOT output aspect ratio lists or write ratio numbers like '9:16' inside PREFIX or SUFFIX.\n"
        "7. Keep everything tasteful, artistic, non-explicit editorial photography.\n\n"
        "Output PLAIN TEXT ONLY (NO JSON, NO markdown code fences, NO extra preamble). Exact format:\n"
        "TASK_NAME: <concise Chinese title, 4-12 chars>\n"
        "RATIONALE: <1-2 concise Chinese sentences explaining the chosen orthogonal dimensions and how conflicts are avoided>\n"
        "PREFIX: <short English style/quality prefix>\n"
        "SUFFIX: <short English photography/color/texture suffix>\n"
        "[dimension_key]\n"
        "phrase 1\n"
        "phrase 2\n"
        "..."
    )
    user_msg = f"User wish: {theme}"
    if style_hint:
        user_msg += f"\nPreferred aesthetic: {style_hint}"
    if target_dims and target_vals:
        user_msg += f"\nAim for about {target_dims} strictly orthogonal dimensions with {target_vals} phrases each."
    else:
        user_msg += "\nDecide the best 5-7 strictly orthogonal dimensions yourself, with 10-14 concrete English phrases each. Complete every section."
    if existing_text:
        user_msg += f"\nExisting elements for reference (improve orthogonality and avoid duplicates):\n{existing_text[:2500]}"

    url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    content = _call_chat_stream_or_sync(
        url, api_key, model,
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
        max_tokens=6000,
        timeout=150,
    )
    parsed = parse_plaintext_expansion(content)
    dims = parsed["dimensions"]
    if not dims:
        raise ValueError(f"Could not parse any dimensions from model output: {content[:300]}")
    ars = [state.FIXED_ASPECT_RATIO]
    task_name = parsed.get("task_name") or theme[:16]
    rationale = parsed.get("rationale") or ""
    samples = sample_prompts_preview({
        "prompt_prefix": parsed["prompt_prefix"],
        "prompt_suffix": parsed["prompt_suffix"],
        "dimensions": dims,
        "aspect_ratios": ars,
        "seed_theme": theme,
    }, count=5)
    return {
        "task_name": task_name,
        "aspect_ratios": ars,
        "rationale": rationale,
        "prompt_prefix": parsed["prompt_prefix"],
        "prompt_suffix": parsed["prompt_suffix"],
        "dimensions": dims,
        "plaintext": state.format_dimensions_plaintext(dims),
        "total_combinations": state.calc_combos(dims),
        "sample_prompts": samples,
        "model_used": model,
        "elapsed_s": round(time.time() - t0, 2),
    }


def refine_elements_openai(req_body: dict) -> dict:
    t0 = time.time()
    cfg = state.load_config()
    oa = cfg["openai"]
    base_url = (oa.get("base_url") or "").strip().rstrip("/")
    api_key = (oa.get("api_key") or "").strip()
    model = (req_body.get("model") or oa.get("model") or "Qwen3.8-Flash-Next").strip()
    if not base_url or not api_key:
        raise ValueError("Please configure OpenAI base_url and api_key in API Settings first")

    instruction = str(req_body.get("instruction", "")).strip()
    if not instruction:
        raise ValueError("Missing 'instruction'")

    cur_name = str(req_body.get("task_name") or "").strip()
    cur_theme = str(req_body.get("theme") or "").strip()
    cur_prefix = str(req_body.get("prompt_prefix") or "").strip()
    cur_suffix = str(req_body.get("prompt_suffix") or "").strip()
    cur_dims_text = str(req_body.get("dimensions_text") or "").strip()
    if not cur_dims_text and req_body.get("dimensions"):
        cur_dims_text = state.format_dimensions_plaintext(req_body["dimensions"])
    if not cur_dims_text:
        raise ValueError("请先生成或填写当前词库，再进行 Agent 微调")

    before_parsed = parse_plaintext_expansion(cur_dims_text)
    before_dims = before_parsed["dimensions"]
    before_keys = [d["key"] for d in before_dims]
    before_key_set = set(before_keys)
    before_vals_total = sum(len(d.get("values") or []) for d in before_dims)
    before_combos = state.calc_combos(before_dims)

    history = req_body.get("history") or []
    hist_lines = []
    for h in history[-6:]:
        hi = str(h.get("instruction") or "").strip()
        hc = str(h.get("changes") or "").strip()
        if hi:
            hist_lines.append(f"- User: {hi}")
            if hc:
                hist_lines.append(f"  Agent: {hc}")

    sys_prompt = (
        "You are an expert interactive Visual Art Director & Qwen-Image Prompt Architect.\n"
        "You are collaborating with the user over multiple turns to iteratively REFINE an existing combinatorial prompt vocabulary.\n"
        "The generator creates prompts by picking EXACTLY ONE random phrase from EACH [dimension] independently (full Cartesian product).\n\n"
        "REFINEMENT RULES:\n"
        "1. FOLLOW THE USER'S INSTRUCTION PRECISELY: split a category into multiple orthogonal sub-dimensions, merge conflicting ones, add new dimensions, expand existing dimensions with fresh items, prune unwanted styles, or adjust PREFIX/SUFFIX.\n"
        "2. PRESERVE UNCHANGED CONTENT: keep dimensions and good phrases the user did NOT ask to remove or rewrite, so their prior curation is never accidentally wiped out.\n"
        "3. MAINTAIN ORTHOGONALITY: whenever you split a dimension into 2+ dimensions, make sure EVERY random pair across the new dimensions is physically and visually compatible (no impossible combinations). If a requested split has subtle compatibility risks, phrase each sub-dimension cleanly so cross-combinations stay natural, and briefly note how you handled it in CHANGES.\n"
        "4. Up to 12 dimensions and 30 phrases per dimension are welcome when the user asks to split or expand.\n"
        "5. All phrases inside [dimension] blocks MUST be concrete, vivid, non-duplicate English photography phrases (2-10 words each), suited to vertical mobile portrait framing (512x896 / 544x960).\n"
        "6. Keep everything tasteful, artistic, non-explicit editorial photography.\n\n"
        "Output PLAIN TEXT ONLY (NO JSON, NO markdown code fences, NO extra prose outside the fields). Exact format:\n"
        "TASK_NAME: <keep existing Chinese title unless user asked to rename>\n"
        "CHANGES: <1-3 concise Chinese sentences summarizing exactly what you split, added, removed, or refined this turn>\n"
        "RATIONALE: <1-2 concise Chinese sentences summarizing the updated orthogonal structure>\n"
        "PREFIX: <English prefix>\n"
        "SUFFIX: <English suffix>\n"
        "[dimension_key]\n"
        "phrase 1\n"
        "phrase 2\n"
        "..."
    )

    state_block = (
        f"Current task state (AUTHORITATIVE — includes any manual edits by the user):\n"
        f"TASK_NAME: {cur_name or cur_theme or 'Feed Task'}\n"
        f"THEME: {cur_theme}\n"
        f"PREFIX: {cur_prefix}\n"
        f"SUFFIX: {cur_suffix}\n"
        f"{cur_dims_text}"
    )
    user_msg = state_block
    if hist_lines:
        user_msg += "\n\nRecent refinement conversation history:\n" + "\n".join(hist_lines)
    user_msg += f"\n\nNew refinement instruction from user:\n{instruction}\n\nReturn the COMPLETE updated plain-text vocabulary now."

    url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    content = _call_chat_stream_or_sync(
        url, api_key, model,
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
        max_tokens=8000,
        timeout=180,
    )
    parsed = parse_plaintext_expansion(content)
    dims = parsed["dimensions"]
    if not dims:
        raise ValueError(f"Could not parse refined dimensions from model output: {content[:300]}")

    task_name = parsed.get("task_name") or cur_name or cur_theme[:16] or "Feed Task"
    prefix = parsed.get("prompt_prefix") or cur_prefix
    suffix = parsed.get("prompt_suffix") or cur_suffix
    rationale = parsed.get("rationale") or ""
    changes = parsed.get("changes") or "已完成词库微调。"
    ars = [state.FIXED_ASPECT_RATIO]

    after_keys = [d["key"] for d in dims]
    after_key_set = set(after_keys)
    after_vals_total = sum(len(d.get("values") or []) for d in dims)
    after_combos = state.calc_combos(dims)

    samples = sample_prompts_preview({
        "prompt_prefix": prefix,
        "prompt_suffix": suffix,
        "dimensions": dims,
        "aspect_ratios": ars,
        "seed_theme": cur_theme,
    }, count=5)

    return {
        "task_name": task_name,
        "aspect_ratios": ars,
        "changes": changes,
        "rationale": rationale,
        "prompt_prefix": prefix,
        "prompt_suffix": suffix,
        "dimensions": dims,
        "plaintext": state.format_dimensions_plaintext(dims),
        "total_combinations": after_combos,
        "sample_prompts": samples,
        "diff": {
            "dims_before": len(before_dims),
            "dims_after": len(dims),
            "vals_before": before_vals_total,
            "vals_after": after_vals_total,
            "combos_before": before_combos,
            "combos_after": after_combos,
            "added_dims": [k for k in after_keys if k not in before_key_set],
            "removed_dims": [k for k in before_keys if k not in after_key_set],
        },
        "model_used": model,
        "elapsed_s": round(time.time() - t0, 2),
    }
