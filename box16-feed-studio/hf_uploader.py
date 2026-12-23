#!/usr/bin/env python3
"""
Pure-Python (stdlib only) HuggingFace Public Dataset uploader using the Hub API + LFS Batch API.
Zero external dependencies — safe to run directly on Snapdragon 8 Gen 3 Linux boxes.
"""
import base64
import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request

CHUNK_SINGLE_LIMIT = 100 * 1024 * 1024  # 100 MiB single PUT threshold
LFS_HEADERS = {
    "Accept": "application/vnd.git-lfs+json",
    "Content-Type": "application/vnd.git-lfs+json",
}


def _req(url, method="GET", token="", headers=None, data=None, timeout=60):
    hdrs = {"User-Agent": "sdxl-feed/1.0"}
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    return urllib.request.urlopen(req, timeout=timeout)


def _norm_endpoint(endpoint: str) -> str:
    ep = (endpoint or "https://huggingface.co").strip().rstrip("/")
    if not ep:
        ep = "https://huggingface.co"
    return ep


def _sha256_and_sample(path: str):
    h = hashlib.sha256()
    size = 0
    sample = b""
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            if len(sample) < 512:
                sample += chunk[: 512 - len(sample)]
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size, base64.b64encode(sample).decode("ascii")


def test_connection(token: str, repo_id: str, endpoint: str = "https://huggingface.co") -> dict:
    ep = _norm_endpoint(endpoint)
    token = (token or "").strip()
    repo_id = (repo_id or "").strip()
    if not token:
        return {"ok": False, "error": "HF token is empty"}
    try:
        with _req(f"{ep}/api/whoami-v2", token=token, timeout=15) as r:
            who = json.loads(r.read().decode("utf-8"))
        user_name = who.get("name") or who.get("fullname") or "unknown"
    except urllib.error.HTTPError as e:
        return {"ok": False, "error": f"Auth failed: HTTP {e.code} {e.read().decode('utf-8','replace')[:200]}"}
    except Exception as e:
        return {"ok": False, "error": f"Connection error: {e}"}

    repo_exists = False
    repo_private = None
    if repo_id:
        try:
            with _req(f"{ep}/api/datasets/{repo_id}", token=token, timeout=15) as r:
                info = json.loads(r.read().decode("utf-8"))
                repo_exists = True
                repo_private = bool(info.get("private", False))
        except urllib.error.HTTPError as e:
            if e.code != 404:
                return {"ok": False, "user": user_name, "error": f"Repo check HTTP {e.code}"}
        except Exception as e:
            return {"ok": False, "user": user_name, "error": f"Repo check error: {e}"}

    return {
        "ok": True,
        "endpoint": ep,
        "user": user_name,
        "repo_id": repo_id,
        "repo_exists": repo_exists,
        "repo_private": repo_private,
    }


def ensure_public_dataset(token: str, repo_id: str, endpoint: str = "https://huggingface.co"):
    ep = _norm_endpoint(endpoint)
    repo_id = repo_id.strip()
    if "/" in repo_id:
        org, name = repo_id.split("/", 1)
    else:
        org, name = None, repo_id
    body = {"type": "dataset", "name": name, "private": False}
    if org:
        # Check whoami first; only pass organization when repo namespace differs from user
        try:
            with _req(f"{ep}/api/whoami-v2", token=token, timeout=15) as r:
                who = json.loads(r.read().decode("utf-8"))
            if who.get("name") != org:
                body["organization"] = org
        except Exception:
            pass
    try:
        with _req(
            f"{ep}/api/repos/create",
            method="POST",
            token=token,
            headers={"Content-Type": "application/json"},
            data=json.dumps(body).encode("utf-8"),
            timeout=20,
        ) as r:
            r.read()
    except urllib.error.HTTPError as e:
        if e.code == 409:
            return  # already exists
        txt = e.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"create dataset HTTP {e.code}: {txt}")


def _put_stream(url: str, headers: dict, file_path: str, start: int = 0, length: int | None = None, timeout: int = 600):
    with open(file_path, "rb") as f:
        if start:
            f.seek(start)
        data = f.read() if length is None else f.read(length)
    hdrs = {"User-Agent": "sdxl-feed/1.0"}
    if headers:
        hdrs.update(headers)
    hdrs["Content-Length"] = str(len(data))
    delays = (2, 4)
    last_err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, data=data, headers=hdrs, method="PUT")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                etag = r.headers.get("ETag") or r.headers.get("etag")
                r.read()
                return etag
        except urllib.error.HTTPError as e:
            last_err = e
            if attempt < 2 and (e.code >= 500 or e.code == 429):
                time.sleep(delays[attempt])
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            if attempt < 2:
                time.sleep(delays[attempt])
                continue
            raise
    raise last_err


def upload_tar_shard(
    token: str,
    repo_id: str,
    local_tar_path: str,
    repo_path: str,
    endpoint: str = "https://huggingface.co",
    commit_message: str | None = None,
) -> dict:
    ep = _norm_endpoint(endpoint)
    token = token.strip()
    repo_id = repo_id.strip()
    repo_path = repo_path.lstrip("/")
    if not token or not repo_id:
        raise ValueError("HF token and repo_id are required")

    ensure_public_dataset(token, repo_id, ep)
    oid, size, sample_b64 = _sha256_and_sample(local_tar_path)

    # 1. Preupload check
    pre_body = json.dumps({"files": [{"path": repo_path, "size": size, "sample": sample_b64}]}).encode("utf-8")
    with _req(
        f"{ep}/api/datasets/{repo_id}/preupload/main",
        method="POST",
        token=token,
        headers={"Content-Type": "application/json"},
        data=pre_body,
        timeout=30,
    ) as r:
        pre = json.loads(r.read().decode("utf-8"))
    files_info = pre.get("files") or []
    mode = files_info[0].get("uploadMode", "lfs") if files_info else "lfs"

    if mode == "regular" and size <= 5 * 1024 * 1024:
        with open(local_tar_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        ndjson = "\n".join([
            json.dumps({"key": "header", "value": {"summary": commit_message or f"Add {repo_path}"}}),
            json.dumps({"key": "file", "value": {"content": b64, "path": repo_path, "encoding": "base64"}}),
        ]) + "\n"
    else:
        # 2. LFS Batch API
        lfs_body = json.dumps({
            "operation": "upload",
            "transfers": ["basic", "multipart"],
            "objects": [{"oid": oid, "size": size}],
            "hash_algo": "sha256",
        }).encode("utf-8")
        with _req(
            f"{ep}/datasets/{repo_id}.git/info/lfs/objects/batch",
            method="POST",
            token=token,
            headers=LFS_HEADERS,
            data=lfs_body,
            timeout=60,
        ) as r:
            batch = json.loads(r.read().decode("utf-8"))

        obj = (batch.get("objects") or [{}])[0]
        if "error" in obj:
            raise RuntimeError(f"LFS batch error: {obj['error']}")
        actions = obj.get("actions") or {}
        upload_act = actions.get("upload")
        if upload_act:
            hdrs = upload_act.get("header") or {}
            href = upload_act["href"]
            chunk_size_str = hdrs.get("chunk_size")
            part_entries = sorted(
                [(int(k, 10), v) for k, v in hdrs.items() if k.isdigit() and len(k) > 0],
                key=lambda t: t[0],
            )
            # Multipart if server specifies chunk_size and parts (supports zero-padded keys like "00001")
            if chunk_size_str and part_entries:
                chunk_size = int(chunk_size_str)
                expected_parts = math.ceil(size / chunk_size)
                if len(part_entries) != expected_parts:
                    raise RuntimeError(
                        f"Invalid multipart response: got {len(part_entries)} parts, expected {expected_parts} "
                        f"(size={size}, chunk_size={chunk_size})"
                    )
                parts_done = []
                for pn, part_url in part_entries:
                    start = (pn - 1) * chunk_size
                    length = min(chunk_size, size - start)
                    etag = _put_stream(part_url, {}, local_tar_path, start=start, length=length, timeout=600)
                    if not etag:
                        raise RuntimeError(f"Missing ETag for multipart part {pn}")
                    parts_done.append({"partNumber": pn, "etag": etag})
                    if pn % 5 == 0 or pn == len(part_entries):
                        print(f"[hf_uploader] {repo_path}: part {pn}/{len(part_entries)} uploaded", flush=True)
                # Complete multipart (match huggingface_hub.lfs headers & verbatim ETags)
                complete_body = json.dumps({"oid": oid, "parts": parts_done}).encode("utf-8")
                req_c = urllib.request.Request(
                    href,
                    data=complete_body,
                    headers={"User-Agent": "sdxl-feed/1.0", **LFS_HEADERS},
                    method="POST",
                )
                with urllib.request.urlopen(req_c, timeout=120) as rc:
                    rc.read()
            else:
                # Single-part PUT
                _put_stream(href, hdrs, local_tar_path, start=0, length=size, timeout=900)

        verify_act = actions.get("verify")
        if verify_act:
            v_body = json.dumps({"oid": oid, "size": size}).encode("utf-8")
            req_v = urllib.request.Request(
                verify_act["href"],
                data=v_body,
                headers={**(verify_act.get("header") or {}), "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_v, timeout=60) as rv:
                rv.read()

        ndjson = "\n".join([
            json.dumps({"key": "header", "value": {"summary": commit_message or f"Add shard {repo_path}"}}),
            json.dumps({"key": "lfsFile", "value": {"path": repo_path, "algo": "sha256", "oid": oid, "size": size}}),
        ]) + "\n"

    # 3. Commit
    with _req(
        f"{ep}/api/datasets/{repo_id}/commit/main",
        method="POST",
        token=token,
        headers={"Content-Type": "application/x-ndjson"},
        data=ndjson.encode("utf-8"),
        timeout=120,
    ) as r:
        commit_resp = json.loads(r.read().decode("utf-8"))

    return {"ok": True, "repo_id": repo_id, "path": repo_path, "oid": oid, "size": size, "commit": commit_resp}
