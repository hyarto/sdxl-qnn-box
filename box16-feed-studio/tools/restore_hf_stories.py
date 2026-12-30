#!/usr/bin/env python3
"""Fast streaming restore of pruned Story Theater episodes from HuggingFace archive.

Streams each stories/YYYY-MM/ep_*.tar from HF and stops reading immediately upon hitting
the trailing `raw/` PNG entries, downloading only ~2-3 MiB per episode instead of ~26 MiB!
"""
import concurrent.futures
import json
import os
import sys
import tarfile
import time
import urllib.request

STORIES_DIR = "/data/sdxl_feed/stories"
CONFIG_PATH = "/data/sdxl_feed/config.json"
STORIES_JSON = "/data/sdxl_feed/data/stories.json"


def load_hf_creds():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    hf = cfg.get("hf") or {}
    st = cfg.get("story") or {}
    token = (st.get("hf_token") or hf.get("token") or "").strip()
    repo = (st.get("hf_repo_id") or "kelinslovk/lyra-salon-archive").strip()
    endpoint = (hf.get("endpoint") or "https://huggingface.co").rstrip("/")
    return token, repo, endpoint


def list_hf_tars(token: str, repo: str, endpoint: str) -> list[str]:
    url = f"{endpoint}/api/datasets/{repo}/tree/main/stories?recursive=true"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
    with urllib.request.urlopen(req, timeout=30) as r:
        items = json.loads(r.read().decode("utf-8"))
    return sorted(it["path"] for it in items if it.get("type") == "file" and it["path"].endswith(".tar"))


def restore_one(repo_path: str, token: str, repo: str, endpoint: str) -> tuple[str, str]:
    ep_id = os.path.splitext(os.path.basename(repo_path))[0]
    ep_dir = os.path.join(STORIES_DIR, ep_id)
    meta_dst = os.path.join(ep_dir, "episode.json")
    if os.path.isfile(meta_dst) and os.path.isfile(os.path.join(ep_dir, "panel_01.webp")):
        return ep_id, "already_on_disk"

    os.makedirs(ep_dir, exist_ok=True)
    url = f"{endpoint}/datasets/{repo}/resolve/main/{repo_path}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
    extracted = 0
    resp = urllib.request.urlopen(req, timeout=60)
    try:
        with tarfile.open(fileobj=resp, mode="r|") as tf:
            for member in tf:
                name = member.name.lstrip("./")
                # raw/ PNGs are appended after all light webp/mp3/json files — stop stream early!
                if name.startswith("raw/") or name == "raw":
                    break
                if not member.isfile() or "/" in name or name.startswith("."):
                    continue
                src = tf.extractfile(member)
                if src is None:
                    continue
                tmp = os.path.join(ep_dir, f".tmp_{name}")
                dst = os.path.join(ep_dir, name)
                with open(tmp, "wb") as out:
                    while True:
                        buf = src.read(65536)
                        if not buf:
                            break
                        out.write(buf)
                os.replace(tmp, dst)
                extracted += 1
    finally:
        try:
            resp.close()
        except Exception:
            pass
    if not os.path.isfile(meta_dst):
        return ep_id, f"missing_meta(extracted={extracted})"
    return ep_id, f"ok({extracted} files)"


def main():
    t0 = time.time()
    token, repo, endpoint = load_hf_creds()
    with open(STORIES_JSON, "r", encoding="utf-8") as f:
        cur_eps = json.load(f)
    cur_ids = {e.get("id") for e in cur_eps}
    tars = list_hf_tars(token, repo, endpoint)
    missing = [p for p in tars if os.path.splitext(os.path.basename(p))[0] not in cur_ids]
    print(f"[restore] HF tars={len(tars)} | live={len(cur_ids)} | missing_to_restore={len(missing)}", flush=True)
    if not missing:
        return 0

    ok = 0
    errs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(restore_one, p, token, repo, endpoint): p for p in missing}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            p = futs[fut]
            try:
                eid, msg = fut.result()
                if msg.startswith("ok") or msg == "already_on_disk":
                    ok += 1
                else:
                    errs.append(f"{eid}: {msg}")
                if i % 10 == 0 or i == len(missing):
                    print(f"  [{i}/{len(missing)}] {eid} -> {msg} ({time.time()-t0:.1f}s)", flush=True)
            except Exception as e:
                errs.append(f"{p}: {e}")
                print(f"  [ERR] {p}: {e}", flush=True)

    print(f"[restore] DONE ok={ok}/{len(missing)} errs={len(errs)} in {time.time()-t0:.1f}s", flush=True)
    for err in errs[:10]:
        print(f"  ERR: {err}", flush=True)
    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main())
