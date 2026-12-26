import io, json, tarfile, time, urllib.request, torch
import safetensors.torch as stt
from PIL import Image

BASE = "http://127.0.0.1:18210"

def req_json(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    hdrs = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(BASE + path, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.status, json.loads(r.read().decode())

def req_raw(method, path):
    req = urllib.request.Request(BASE + path, method=method)
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.status, r.headers.get("Content-Type"), r.read()

def post_multipart(path, fields, file_field, filename, file_bytes):
    boundary = "----TurboTestBoundary987654"
    parts = []
    for k, v in fields.items():
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n".encode())
    parts.append(file_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    body = b"".join(parts)
    req = urllib.request.Request(BASE + path, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, json.loads(r.read().decode())

def wait_job(jid):
    while True:
        _, j = req_json("GET", f"/jobs/{jid}")
        if j["status"] in ("done", "failed", "cancelled"):
            return j
        time.sleep(0.5)

print("1. HEALTH:", req_json("GET", "/health"))

print("2. LOAD MODEL:", req_json("POST", "/model/load", {
    "variant": "sdnq_int8", "resident": 8, "ahead": 2, "compile": True,
    "max_batch": 8, "tae_variant": "taeqi2_1", "tae_device": "gpu"
}))

c = torch.load("/home/dev/qwen/prompt_embeds.pt", map_location="cpu")
emb1 = c["emb"]  # (1, 23, 4096) bf16

# Payload 1: INT8 per-token quantized batch=4
e4 = emb1.expand(4, -1, -1).clone()
scale = (e4.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-8) / 127.0).to(torch.float32)
e4_i8 = (e4.float() / scale).round().clamp(-127, 127).to(torch.int8)
buf_j1 = stt.save({"embeds": e4_i8, "scale": scale})

# Payload 2: Variable-length embeds_0..3 (L=16, 23, 20, 23)
buf_j2 = stt.save({
    "embeds_0": emb1[0, :16].clone(),
    "embeds_1": emb1[0, :23].clone(),
    "embeds_2": emb1[0, :20].clone(),
    "embeds_3": emb1[0, :23].clone(),
})

# Payload 3: Single batch=1
buf_j3 = stt.save({"embeds": emb1})

# Submit 4 jobs back-to-back to test queueing + cancellation
_, j1 = post_multipart("/jobs", {"width": "512", "height": "1024", "steps": "8", "seeds": "100", "output_format": "latent"}, "embeds", "e4_int8.safetensors", buf_j1)
_, j2 = post_multipart("/jobs", {"width": "512", "height": "1024", "steps": "8", "seeds": "200,201,202,203", "output_format": "tae_jpeg"}, "embeds", "varlen.safetensors", buf_j2)
_, j3 = post_multipart("/jobs", {"width": "512", "height": "1024", "steps": "8", "seeds": "300", "output_format": "tae_png"}, "embeds", "e1.safetensors", buf_j3)
_, j4 = post_multipart("/jobs", {"width": "512", "height": "1024", "steps": "8", "seeds": "400", "output_format": "latent"}, "embeds", "e1.safetensors", buf_j3)

time.sleep(0.3)
_, q = req_json("GET", "/queue")
print("3. QUEUE SNAPSHOT:", json.dumps({
    "worker_state": q["worker_state"], "queued_count": q["queued_count"],
    "running": q["running_job"]["job_id"] if q["running_job"] else None,
    "queued_ids": [(x["job_id"], x["queue_position"]) for x in q["queued_jobs"]],
}))

print("4. CANCEL J4:", req_json("DELETE", f"/jobs/{j4['job_id']}"))

r1 = wait_job(j1["job_id"])
print("5. J1 (int8 embeds -> latent b=4):", r1["status"], r1["timings"], r1["error"])
assert r1["status"] == "done"
_, mime1, data1 = req_raw("GET", f"/jobs/{j1['job_id']}/result")
sd1 = stt.load(data1)
print("   J1 latent tensor:", sd1["latents"].shape, sd1["latents"].dtype, "finite=", bool(torch.isfinite(sd1["latents"]).all()))
assert tuple(sd1["latents"].shape) == (4, 64, 64, 32) and torch.isfinite(sd1["latents"]).all()

r2 = wait_job(j2["job_id"])
print("6. J2 (varlen embeds -> tae_jpeg b=4):", r2["status"], r2["timings"], r2["error"])
assert r2["status"] == "done"
_, mime2, data2 = req_raw("GET", f"/jobs/{j2['job_id']}/result")
with tarfile.open(fileobj=io.BytesIO(data2), mode="r") as tf:
    names = tf.getnames()
print("   J2 tar members:", names, "mime:", mime2)
_, mime2i, img2_1 = req_raw("GET", f"/jobs/{j2['job_id']}/result?index=1")
im2 = Image.open(io.BytesIO(img2_1))
print("   J2 index=1 image:", mime2i, im2.size, im2.mode, len(img2_1), "bytes")
assert im2.size == (512, 1024)

r3 = wait_job(j3["job_id"])
print("7. J3 (single -> tae_png b=1):", r3["status"], r3["timings"], r3["error"])
assert r3["status"] == "done"
_, mime3, data3 = req_raw("GET", f"/jobs/{j3['job_id']}/result")
im3 = Image.open(io.BytesIO(data3))
print("   J3 png image:", mime3, im3.size, im3.mode, len(data3), "bytes")
assert im3.size == (512, 1024)

# Warm batch=8 test (2 runs: first compiles b=8, second measures true warm b=8 E2E!)
e8 = emb1.expand(8, -1, -1).clone()
buf_j5 = stt.save({"embeds": e8})
_, j5a = post_multipart("/jobs", {"width": "512", "height": "1024", "steps": "8", "seeds": "500", "output_format": "tae_jpeg"}, "embeds", "e8.safetensors", buf_j5)
r5a = wait_job(j5a["job_id"])
_, j5b = post_multipart("/jobs", {"width": "512", "height": "1024", "steps": "8", "seeds": "600", "output_format": "tae_jpeg"}, "embeds", "e8.safetensors", buf_j5)
r5b = wait_job(j5b["job_id"])
print("8. J5b WARM b=8 (512x1024 -> tae_jpeg):", r5b["status"], r5b["timings"])

# Test UNLOAD -> verify VRAM freed!
st_un = req_json("POST", "/model/unload")[1]
print("9. AFTER UNLOAD:", st_un["loaded"], st_un["gpu_memory"])
assert st_un["loaded"] is False and st_un["gpu_memory"]["allocated_mb"] < 10.0

# Reload so service is left ready-to-serve!
st_re = req_json("POST", "/model/load", {
    "variant": "sdnq_int8", "resident": 8, "ahead": 2, "compile": True,
    "max_batch": 8, "tae_variant": "taeqi2_1", "tae_device": "gpu"
})[1]
print("10. RELOADED READY:", st_re["loaded"], st_re["load_seconds"], "s", st_re["gpu_memory"])
print("ALL_E2E_PASSED")
