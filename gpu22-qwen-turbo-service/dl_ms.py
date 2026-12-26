import os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://www.modelscope.cn/models/Qwen/Qwen-Image-2.1-Turbo/resolve/master"
OUT = "/home/dev/qwen_turbo/official_bf16"

BIG = [
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
]

def probe_size(url):
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "curl/8.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        cr = r.headers.get("Content-Range")
        if cr and "/" in cr:
            return int(cr.split("/")[-1]), r.geturl()
        cl = r.headers.get("Content-Length")
        return int(cl), r.geturl()

def dl_chunk(url, start, end, dst, retries=6):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "curl/8.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                pos = start
                with open(dst, "r+b") as f:
                    f.seek(pos)
                    while True:
                        buf = r.read(1024 * 1024)
                        if not buf:
                            break
                        f.write(buf)
                        pos += len(buf)
            if pos != end + 1:
                raise IOError(f"Short read {pos} != {end+1}")
            return end - start + 1
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))

def dl_big(rel, workers=12, chunk_mb=32):
    url = f"{BASE}/{rel}"
    dst = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    size, resolved_url = probe_size(url)
    print(f"START {rel}: {size/1e9:.2f} GB", flush=True)
    if os.path.exists(dst) and os.path.getsize(dst) == size and os.path.exists(dst + ".done"):
        print(f"SKIP {rel} (already done)", flush=True)
        return
    with open(dst, "wb") as f:
        f.truncate(size)
    chunk = chunk_mb * 1024 * 1024
    ranges = [(s, min(s + chunk - 1, size - 1)) for s in range(0, size, chunk)]
    t0 = time.perf_counter()
    done_bytes = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(dl_chunk, url, s, e, dst) for s, e in ranges]
        for i, fut in enumerate(futs, 1):
            done_bytes += fut.result()
            dt = time.perf_counter() - t0
            if i % 16 == 0 or i == len(futs):
                print(f"{rel}: {done_bytes/1e9:.2f}/{size/1e9:.2f} GB ({done_bytes/dt/1e6:.1f} MB/s)", flush=True)
    open(dst + ".done", "w").close()

for rel in BIG:
    dl_big(rel, workers=12, chunk_mb=32)
print("ALL_DONE", flush=True)