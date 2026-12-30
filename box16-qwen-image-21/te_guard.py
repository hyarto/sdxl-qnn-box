"""Shared Qwen3-VL-8B TE (Dual-HTP0 :18082) safety guard & auto-healer.
- Pure stdlib (no fcntl/numpy/torch) for minimal embedded Python on Snapdragon Linux.
- Validates FP16 embeddings for NaN/Inf/all-zero before they can poison .22 or .17 DiTs.
- Clamps extreme outlier prompts so tokens stay within SD_QWEN3VL_PAD_TOKENS (preventing RPC0 workspace realloc).
- Serializes cross-process TE restart via atomic O_CREAT|O_EXCL lockfile + cooldown.
"""
import array
import base64
import json
import os
import subprocess
import time
import urllib.request

TE_URL = os.environ.get("TE_URL", os.environ.get("TE_BATCH_API", "http://127.0.0.1:18082")).rstrip("/")
LOCK_PATH = "/tmp/qwen_te_heal.lock"
COOLDOWN_PATH = "/tmp/qwen_te_heal.ts"
HEAL_COOLDOWN_S = 30.0
LOCK_STALE_S = 90.0
DEFAULT_MAX_CHARS = int(os.environ.get("TE_PROMPT_MAX_CHARS", "640"))


def clamp_prompt_for_te(prompt: str, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Trim extreme outlier prompts on comma/whitespace boundary to prevent exceeding PAD_TOKENS.

    Counts non-ASCII (e.g. CJK) characters at 2.2x weight since they tokenize more densely
    (~0.7-1.0 tok/char vs ~0.25 tok/char for English), protecting .16 TE (PAD=192) as well.
    """
    if not prompt:
        return prompt
    weight = 0.0
    cut_idx = len(prompt)
    for i, ch in enumerate(prompt):
        weight += 2.2 if ord(ch) > 127 else 1.0
        if weight > max_chars:
            cut_idx = i
            break
    if cut_idx >= len(prompt):
        return prompt
    cut = prompt[:cut_idx]
    for sep in (", ", "，", " "):
        idx = cut.rfind(sep)
        if idx >= int(len(cut) * 0.7):
            return cut[:idx].rstrip(" ,，")
    return cut


def clamp_te_items_tokens(items: list[dict], max_tokens: int) -> tuple[list[dict], list[tuple[int, int]]]:
    """Slice FP16/BF16/F32 conditioning tensors to at most max_tokens along dim 1.

    Box .17 runs sd-server with SD_KEEP_COMPUTE_WORKSPACE=1 and SD_QWEN21_PAD_TOKENS=160.
    Any conditioning tensor with shape[1] > 160 enlarges the DiT graph sequence length and
    corrupts the pinned Triple-HTP0 RPC compute workspace for all subsequent renders.
    GGML tensor layout is shape=[hidden_dim, n_tokens] with hidden_dim contiguous (innermost),
    so token t occupies bytes [t * hidden_dim * elem_bytes : (t + 1) * hidden_dim * elem_bytes].
    """
    clamped: list[tuple[int, int]] = []
    if max_tokens <= 0:
        return items, clamped
    for it in items:
        shape = it.get("shape")
        if not (isinstance(shape, list) and len(shape) == 2):
            continue
        hidden_dim, n_tok = int(shape[0]), int(shape[1])
        if n_tok <= max_tokens:
            continue
        b64 = it.get("data_b64")
        if not b64:
            continue
        dtype = str(it.get("dtype", "f16")).lower()
        elem_bytes = 4 if dtype in ("f32", "float32") else 2
        raw = base64.b64decode(b64)
        expected = hidden_dim * n_tok * elem_bytes
        if len(raw) != expected:
            continue
        new_raw = raw[: hidden_dim * max_tokens * elem_bytes]
        it["data_b64"] = base64.b64encode(new_raw).decode("ascii")
        it["shape"] = [hidden_dim, max_tokens]
        clamped.append((n_tok, max_tokens))
    return items, clamped


def check_f16_bytes_finite(raw: bytes) -> tuple[bool, str]:
    """Fast IEEE-754 float16 check: detects any NaN/Inf ((bits & 0x7C00) == 0x7C00) or all-zero buffer."""
    if not raw or (len(raw) & 1):
        return False, f"invalid_length({len(raw)})"
    arr = array.array("H")
    arr.frombytes(raw)
    n = len(arr)
    bad = 0
    nonzero = False
    for h in arr:
        if (h & 0x7C00) == 0x7C00:
            bad += 1
            if bad >= 4:
                return False, f"nan_or_inf_detected(>={bad}/{n})"
        elif (h & 0x7FFF) != 0:
            nonzero = True
    if bad > 0:
        return False, f"nan_or_inf_detected({bad}/{n})"
    if not nonzero:
        return False, f"all_zero({n})"
    return True, "ok"


def check_te_items_finite(items: list[dict]) -> tuple[bool, str]:
    if not items:
        return False, "empty_items"
    for idx, it in enumerate(items):
        b64 = it.get("data_b64")
        if not b64:
            return False, f"item[{idx}] missing data_b64"
        try:
            raw = base64.b64decode(b64)
        except Exception as e:
            return False, f"item[{idx}] b64 decode error: {e}"
        ok, msg = check_f16_bytes_finite(raw)
        if not ok:
            return False, f"item[{idx}] {msg}"
    return True, "ok"


def _probe_te_once(te_url: str = TE_URL) -> tuple[bool, str]:
    try:
        body = json.dumps({"prompts": ["a girl standing in sunlight"], "return_data": True}).encode("utf-8")
        req = urllib.request.Request(
            f"{te_url}/v1/encode_batch",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30.0) as r:
            res = json.loads(r.read().decode("utf-8"))
        return check_te_items_finite(res.get("items") or [])
    except Exception as e:
        return False, str(e)


def _acquire_lock(timeout_s: float = 60.0) -> int | None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            os.write(fd, f"{os.getpid()} {time.time()}\n".encode("ascii"))
            return fd
        except FileExistsError:
            try:
                st = os.stat(LOCK_PATH)
                if time.time() - st.st_mtime > LOCK_STALE_S:
                    os.unlink(LOCK_PATH)
                    continue
            except FileNotFoundError:
                continue
            time.sleep(0.5)
    return None


def _release_lock(fd: int | None):
    if fd is not None:
        try:
            os.close(fd)
        except Exception:
            pass
        try:
            os.unlink(LOCK_PATH)
        except Exception:
            pass


def heal_te_services(reason: str, te_url: str = TE_URL) -> bool:
    """Cross-process locked restart of qwen-te-rpc.service + qwen-te-server.service."""
    fd = _acquire_lock(timeout_s=60.0)
    try:
        now = time.time()
        last_ts = 0.0
        try:
            last_ts = float(open(COOLDOWN_PATH).read().strip())
        except Exception:
            pass
        if now - last_ts < HEAL_COOLDOWN_S:
            ok, _ = _probe_te_once(te_url)
            if ok:
                print(f"[te-guard] TE already healed {now - last_ts:.1f}s ago and probe OK", flush=True)
                return True

        print(f"[te-guard] HEALING TE due to: {reason} -> restarting qwen-te-rpc + qwen-te-server", flush=True)
        subprocess.run(["systemctl", "restart", "qwen-te-rpc.service"], check=False, timeout=20)
        time.sleep(2.0)
        subprocess.run(["systemctl", "restart", "qwen-te-server.service"], check=False, timeout=20)
        with open(COOLDOWN_PATH, "w") as tf:
            tf.write(str(time.time()))

        for attempt in range(25):
            time.sleep(1.5)
            ok, _ = _probe_te_once(te_url)
            if ok:
                print(f"[te-guard] TE healed and verified finite after {(attempt + 1) * 1.5:.1f}s", flush=True)
                return True
        print("[te-guard] WARNING: TE did not pass finite probe within timeout", flush=True)
        return False
    finally:
        _release_lock(fd)
