"""VLM quality/deformity critic worker (queries Box .9 :18080)."""
import base64
import json
import math
import os
import subprocess
import time
import urllib.request

from . import state

CRITIC_SYSTEM = (
    "You are a strict AI-generated fashion photo quality inspector. "
    "Examine lower-body anatomy (legs, ankles, feet, shoes, socks, hands) and overall photographic quality carefully. "
    "Reply with a single lowercase option letter only."
)
CRITIC_QUESTIONS = (
    ("anatomy", ["a", "b", "c"], (
        "Inspect this photo for anatomy and body/footwear defects (extra or missing legs/feet/shoes, fused/floating limbs, "
        "broken heels, twisted ankles, deformed hands, or weird skin/fabric artifacts).\n"
        "a. Clean and anatomically natural\n"
        "b. Minor flaw (slightly awkward shoe/hand/sock detail, borderline)\n"
        "c. Severe anatomy defect (extra limb/shoe, broken/floating heel, obvious AI distortion)\n"
        "Answer with a single letter (a, b, or c):"
    )),
    ("aesthetic", ["a", "b"], (
        "Rate the overall photographic quality and visual appeal of this fashion image.\n"
        "a. High-quality editorial keeper (sharp, great lighting & composition)\n"
        "b. Subpar / ordinary / reject (flawed, blurry, awkward, or unappealing)\n"
        "Answer with a single letter (a or b):"
    )),
    ("shoes_count", ["a", "b", "c", "d"], (
        "Count the total number of shoes, boots, or heels visible on the person in this photo.\n"
        "a. 0 shoes visible\n"
        "b. 1 shoe visible\n"
        "c. 2 shoes visible (normal)\n"
        "d. 3 or more shoes visible (extra shoe defect)\n"
        "Answer with a single letter (a, b, c, or d):"
    )),
    ("legs_count", ["a", "b", "c"], (
        "Count the total number of legs visible on the person in this photo.\n"
        "a. 1 leg visible\n"
        "b. 2 legs visible (normal)\n"
        "c. 3 or more legs visible (extra leg defect)\n"
        "Answer with a single letter (a, b, or c):"
    )),
)


def _critic_query_one(endpoint: str, b64_img: str, mime: str, text: str, letters: list[str]) -> dict[str, float]:
    body = {
        "model": "qwen3-vl-2b",
        "messages": [
            {"role": "system", "content": CRITIC_SYSTEM},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64_img}"}},
                    {"type": "text", "text": text},
                ],
            },
        ],
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": 20,
        "cache_prompt": True,
    }
    raw = json.dumps(body).encode("utf-8")
    last_err = None
    for attempt in range(8):
        try:
            req = urllib.request.Request(endpoint, data=raw, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=30) as resp:
                res = json.loads(resp.read().decode("utf-8"))
            break
        except Exception as e:
            last_err = e
            if attempt < 7:
                time.sleep(2.5)
    else:
        raise last_err

    choice = res["choices"][0]
    lp_map: dict[str, float] = {}
    lp_content = (choice.get("logprobs") or {}).get("content") or []
    if lp_content:
        for cand in lp_content[0].get("top_logprobs") or []:
            tok = (cand.get("token") or "").strip()
            if tok in letters and tok not in lp_map:
                lp_map[tok] = float(cand["logprob"])
        t0_tok = (lp_content[0].get("token") or "").strip()
        if t0_tok in letters and t0_tok not in lp_map:
            lp_map[t0_tok] = float(lp_content[0].get("logprob", 0.0))
    if not lp_map:
        ans = (choice["message"].get("content") or "").strip()
        for L in letters:
            lp_map[L] = 0.0 if ans == L else -20.0
    else:
        floor = min(lp_map.values()) - 10.0
        for L in letters:
            lp_map.setdefault(L, floor)
    mx = max(lp_map.values())
    exps = {L: math.exp(lp_map[L] - mx) for L in letters}
    z = sum(exps.values())
    return {L: exps[L] / z for L in letters}


def _score_png_with_critic(endpoint: str, png_path: str, ccfg: dict) -> dict:
    mime = "image/png"
    raw_bytes = None
    if os.path.isfile(state.IMG2JPG_BIN):
        try:
            raw_bytes = subprocess.check_output([state.IMG2JPG_BIN, png_path, "-", "88", "896"], timeout=10)
            if raw_bytes and raw_bytes[:2] == b"\xff\xd8":
                mime = "image/jpeg"
            else:
                raw_bytes = None
        except Exception:
            raw_bytes = None
    if raw_bytes is None:
        with open(png_path, "rb") as f:
            raw_bytes = f.read()
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    t0 = time.time()
    out_p = {}
    for qid, letters, qtxt in CRITIC_QUESTIONS:
        out_p[qid] = _critic_query_one(endpoint, b64, mime, qtxt, letters)
    dt_ms = round((time.time() - t0) * 1000.0, 1)
    pa = out_p["anatomy"]
    pq = out_p["aesthetic"]
    psh = out_p["shoes_count"]
    plg = out_p["legs_count"]
    fused_c = 1.0 - (1.0 - pa["c"]) * (1.0 - psh["d"]) * (1.0 - plg["c"])
    keep_score = pa["a"] * pq["a"] * (1.0 - psh["d"]) * (1.0 - plg["c"])
    rej_c = float(ccfg.get("reject_fused_c", 0.175))
    rej_a = float(ccfg.get("reject_aes_a", 0.15))
    keep_th = float(ccfg.get("keeper_min_score", 0.50))
    if fused_c >= rej_c or pq["a"] < rej_a:
        grade = "reject"
    elif keep_score >= keep_th:
        grade = "keeper"
    else:
        grade = "ok"
    return {
        "p_anat_a": round(pa["a"], 4),
        "p_anat_b": round(pa["b"], 4),
        "p_anat_c": round(pa["c"], 4),
        "p_aes_a": round(pq["a"], 4),
        "p_sho3": round(psh["d"], 4),
        "p_leg3": round(plg["c"], 4),
        "fused_c": round(fused_c, 4),
        "keep_score": round(keep_score, 4),
        "grade": grade,
        "latency_ms": dt_ms,
        "scored_at": time.time(),
    }


def critic_loop():
    print("[sdxl-feed] critic loop started", flush=True)
    while True:
        cfg = state.load_config()
        ccfg = cfg.get("critic") or {}
        if not ccfg.get("enabled") or not (ccfg.get("endpoint") or "").strip():
            state.critic_event.wait(timeout=5.0)
            state.critic_event.clear()
            continue

        # Pick newest unscored item that still has a local PNG on disk
        target_id = None
        target_seq = 0
        target_png = None
        for cid, cseq, cpp in state.items_db.pick_newest_unscored_candidates(limit=32):
            full_p = os.path.join(state.BASE_DIR, cpp)
            if os.path.isfile(full_p):
                target_id = cid
                target_seq = int(cseq)
                target_png = full_p
                break

        if not target_id:
            state.critic_event.wait(timeout=3.0)
            state.critic_event.clear()
            continue

        try:
            endpoint = str(ccfg["endpoint"]).strip()
            score = _score_png_with_critic(endpoint, target_png, ccfg)
            dropped, to_remove = state.items_db.update_critic(
                target_id,
                score,
                auto_drop=bool(ccfg.get("auto_drop_reject", True)),
                skip_hf=bool(ccfg.get("skip_hf_reject", True)),
            )
            for rel in to_remove:
                try:
                    os.remove(os.path.join(state.BASE_DIR, rel))
                except FileNotFoundError:
                    pass
                except Exception:
                    pass

            with state.runtime_lock:
                state.critic_state["online"] = True
                state.critic_state["last_ok_ts"] = time.time()
                state.critic_state["last_error"] = None
                state.critic_state["last_scored_seq"] = target_seq
                state.critic_state["last_latency_ms"] = score["latency_ms"]
                state.critic_state["session_scored"] += 1
                if score["grade"] == "reject":
                    state.critic_state["session_rejected"] += 1
                elif score["grade"] == "keeper":
                    state.critic_state["session_keepers"] += 1
            print(
                f"[sdxl-feed] critic #{target_seq} grade={score['grade']} fusedC={score['fused_c']:.3f} "
                f"keep={score['keep_score']:.3f} ({score['latency_ms']:.0f}ms){' [DROPPED]' if dropped else ''}",
                flush=True,
            )
            cd = float(ccfg.get("cooldown_s", 0.25))
            if cd > 0:
                time.sleep(cd)
        except Exception as e:
            with state.runtime_lock:
                state.critic_state["online"] = False
                state.critic_state["last_fail_ts"] = time.time()
                state.critic_state["last_error"] = str(e)
            print(f"[sdxl-feed] critic err on #{target_seq}: {e}", flush=True)
            time.sleep(5.0)
