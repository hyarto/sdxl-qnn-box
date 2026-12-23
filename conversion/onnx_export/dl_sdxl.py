
import os, time, urllib.request, concurrent.futures

os.makedirs("/home/dev/qnnproject/work/sdxl/models", exist_ok=True)
out_path = "/home/dev/qnnproject/work/sdxl/models/intorealismUltra_v10-SDXL-qnn2.28_8gen3.zip"
url = "https://hf-mirror.com/Mr-J-369/intorealismUltra_v11-SDXL-qnn2.28/resolve/main/intorealismUltra_v10-SDXL-qnn2.28_8gen3.zip"

req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "curl/8.0"})
with urllib.request.urlopen(req, timeout=20) as r:
    total = int(r.headers["Content-Length"])
    final_url = r.geturl()
print(f"Total: {total/1024/1024:.1f} MiB -> {final_url[:80]}", flush=True)

with open(out_path, "wb") as f:
    f.truncate(total)

N = 12
chunk = (total + N - 1) // N
t0 = time.time()

def dl_part(idx):
    start = idx * chunk
    end = min(total - 1, start + chunk - 1)
    if start > end: return 0
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0", "Range": f"bytes={start}-{end}"})
            got = 0
            with urllib.request.urlopen(req, timeout=60) as r, open(out_path, "r+b") as f:
                f.seek(start)
                while True:
                    buf = r.read(512 * 1024)
                    if not buf: break
                    f.write(buf)
                    got += len(buf)
            if got == (end - start + 1):
                print(f"  part {idx:2d} done ({got/1024/1024:.1f} MiB) @ {time.time()-t0:.1f}s", flush=True)
                return got
        except Exception as e:
            print(f"  part {idx:2d} retry {attempt}: {e}", flush=True)
            time.sleep(2)
    raise RuntimeError(f"part {idx} failed")

with concurrent.futures.ThreadPoolExecutor(max_workers=N) as ex:
    res = list(ex.map(dl_part, range(N)))
dt = time.time() - t0
print(f"ALL DONE: {sum(res)/1024/1024:.1f} MiB in {dt:.1f}s ({sum(res)/1024/1024/dt:.1f} MB/s)", flush=True)

