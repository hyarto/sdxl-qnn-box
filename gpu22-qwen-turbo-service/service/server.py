import base64
import collections
import io
import json
import os
import tarfile
import threading
import time
import torch
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from engine import ModelConfig, TurboEngine, gpu_memory_info, parse_prompt_embeds_bytes

app = FastAPI(
    title="Qwen-Image-2.1-Turbo Latent & TAE Service",
    version="1.0.0",
    description=(
        "Queued SDNQ INT8 Qwen-Image-2.1-Turbo (8-step) generation service on RTX 5060 8 GB. "
        "Accepts batched external Qwen3-VL-8B prompt embeddings (bf16 or per-token int8+scale), "
        "returns raw latents or TAEQI2.1-decoded pixels, and supports remote model load/unload."
    ),
)

engine = TurboEngine()

MAX_KEEP_RESULTS = int(os.environ.get("TURBO_MAX_KEEP_RESULTS", "64"))
RESULT_TTL_S = float(os.environ.get("TURBO_RESULT_TTL_S", "1800"))


@dataclass
class JobRecord:
    job_id: str
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    batch_size: int = 0
    completed_items: int = 0
    width: int = 960
    height: int = 544
    steps: int = 8
    seeds: list[int] = field(default_factory=lambda: [42])
    output_format: str = "latent"
    latent_layout: str = "unpacked"
    jpeg_quality: int = 92
    tae_device_override: str | None = None
    chunk_size: int | None = None
    timings: dict[str, Any] | None = None
    error: str | None = None
    embeds: Any = None
    mask: Any = None
    result_bytes: bytes | None = None
    result_media_type: str | None = None


_q_lock = threading.Lock()
_q_cond = threading.Condition(_q_lock)
_queue: collections.deque[str] = collections.deque()
_jobs: dict[str, JobRecord] = {}
_finished_order: collections.deque[str] = collections.deque()
_running_job_id: str | None = None
_worker_state: str = "idle"


def _evict_old_results_locked():
    now = time.time()
    while len(_finished_order) > MAX_KEEP_RESULTS:
        old_id = _finished_order.popleft()
        rec = _jobs.get(old_id)
        if rec and rec.status in ("done", "failed", "cancelled"):
            rec.result_bytes = None
            _jobs.pop(old_id, None)
    for jid in list(_finished_order):
        rec = _jobs.get(jid)
        if rec and rec.finished_at and (now - rec.finished_at > RESULT_TTL_S):
            rec.result_bytes = None


def _job_summary_locked(rec: JobRecord) -> dict[str, Any]:
    qpos = None
    if rec.status == "queued":
        try:
            qpos = list(_queue).index(rec.job_id) + 1
        except ValueError:
            qpos = None
    return {
        "job_id": rec.job_id,
        "status": rec.status,
        "queue_position": qpos,
        "batch_size": rec.batch_size,
        "completed_items": rec.completed_items,
        "width": rec.width,
        "height": rec.height,
        "steps": rec.steps,
        "output_format": rec.output_format,
        "created_at": rec.created_at,
        "started_at": rec.started_at,
        "finished_at": rec.finished_at,
        "has_result": rec.result_bytes is not None,
        "timings": rec.timings,
        "error": rec.error,
    }


def _worker_loop():
    global _running_job_id, _worker_state
    while True:
        with _q_cond:
            while not _queue:
                _worker_state = "idle"
                _q_cond.wait(timeout=5.0)
            jid = _queue.popleft()
            rec = _jobs.get(jid)
            if rec is None or rec.status == "cancelled":
                continue
            rec.status = "running"
            rec.started_at = time.time()
            _running_job_id = jid
            _worker_state = "running"

        def on_prog(done_n: int, total_n: int):
            with _q_lock:
                rec.completed_items = done_n

        try:
            payload, media_type, timings = engine.generate(
                prompt_embeds=rec.embeds,
                prompt_embeds_mask=rec.mask,
                width=rec.width,
                height=rec.height,
                steps=rec.steps,
                seeds=rec.seeds,
                output_format=rec.output_format,
                latent_layout=rec.latent_layout,
                jpeg_quality=rec.jpeg_quality,
                tae_device_override=rec.tae_device_override,
                chunk_size=rec.chunk_size,
                progress_cb=on_prog,
            )
            with _q_lock:
                rec.result_bytes = payload
                rec.result_media_type = media_type
                rec.timings = timings
                rec.completed_items = rec.batch_size
                rec.status = "done"
                rec.finished_at = time.time()
                rec.embeds = None
                rec.mask = None
                _finished_order.append(jid)
                _evict_old_results_locked()
        except Exception as exc:
            with _q_lock:
                rec.status = "failed"
                rec.error = f"{type(exc).__name__}: {exc}"
                rec.finished_at = time.time()
                rec.embeds = None
                rec.mask = None
                _finished_order.append(jid)
                _evict_old_results_locked()
        finally:
            with _q_lock:
                _running_job_id = None


_worker_thread = threading.Thread(target=_worker_loop, name="turbo-gpu-worker", daemon=True)
_worker_thread.start()


class LoadModelRequest(BaseModel):
    variant: Literal["sdnq_int8", "sdnq_int8_had", "sdnq_fp8"] = "sdnq_int8_had"
    resident: int = Field(8, ge=0, le=32, description="Transformer blocks kept resident on GPU (8 recommended for 512x1024)")
    ahead: int = Field(2, ge=1, le=4, description="Prefetch stream lookahead blocks")
    compile: bool = Field(True, description="Enable torch.compile per transformer block")
    max_batch: int = Field(8, ge=1, le=64, description="Auto-chunking batch size for GPU execution (8 optimal for 512x1024)")
    tae_variant: Literal["taeqi2_1", "taeqi2_1_tinier"] = "taeqi2_1"
    tae_device: Literal["gpu", "cpu", "none"] = "gpu"
    cpu_threads: int = Field(8, ge=1, le=16)


class SubmitJobJSONRequest(BaseModel):
    embeds_b64: str = Field(..., description="Base64-encoded .safetensors/.pt/.npy with 'embeds' [B,L,4096] (bf16 or int8+'scale') and optional 'mask'")
    embeds_format: Literal["safetensors", "pt", "npy"] = "safetensors"
    width: int = Field(960, ge=64, le=2048)
    height: int = Field(544, ge=64, le=2048)
    steps: int = Field(8, ge=1, le=50)
    seeds: list[int] = Field(default_factory=lambda: [42])
    output_format: Literal["latent", "tae_jpeg", "tae_png", "tae_webp", "tae_raw_rgb"] = "latent"
    latent_layout: Literal["unpacked", "packed"] = "unpacked"
    jpeg_quality: int = Field(92, ge=1, le=100)
    tae_device: Literal["gpu", "cpu"] | None = None
    chunk_size: int | None = Field(None, ge=1, le=64)


@app.get("/health")
def health():
    with _q_lock:
        qlen = len(_queue)
        running = _running_job_id
    return {
        "status": "ok",
        "model_loaded": engine.loaded,
        "worker_state": _worker_state,
        "queued_jobs": qlen,
        "running_job": running,
        "gpu_memory": gpu_memory_info(),
    }


@app.get("/model/status")
def model_status():
    return engine.status()


@app.post("/model/load")
def model_load(req: LoadModelRequest):
    try:
        cfg = ModelConfig(**req.model_dump())
        return engine.load(cfg)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


@app.post("/model/unload")
def model_unload():
    with _q_lock:
        if _running_job_id is not None:
            raise HTTPException(status_code=409, detail=f"Job {_running_job_id} is currently running; wait for completion before unloading.")
    return engine.unload()


@app.get("/queue")
def queue_status():
    with _q_lock:
        running = _job_summary_locked(_jobs[_running_job_id]) if _running_job_id and _running_job_id in _jobs else None
        queued = [_job_summary_locked(_jobs[jid]) for jid in list(_queue) if jid in _jobs]
        recent = [_job_summary_locked(_jobs[jid]) for jid in reversed(list(_finished_order)[-20:]) if jid in _jobs]
    return {
        "worker_state": _worker_state,
        "model_loaded": engine.loaded,
        "queued_count": len(queued),
        "running_job": running,
        "queued_jobs": queued,
        "recent_jobs": recent,
        "gpu_memory": gpu_memory_info(),
    }


def _enqueue_job(
    emb,
    mask,
    width: int,
    height: int,
    steps: int,
    seeds: list[int],
    output_format: str,
    latent_layout: str,
    jpeg_quality: int,
    tae_device: str | None,
    chunk_size: int | None,
) -> dict[str, Any]:
    if not engine.loaded:
        raise HTTPException(status_code=503, detail="Model not loaded. Call POST /model/load first.")
    if width % 32 != 0 or height % 32 != 0:
        raise HTTPException(status_code=400, detail="width and height must be multiples of 32")
    if emb.ndim != 3 or emb.shape[-1] != 4096:
        raise HTTPException(status_code=400, detail=f"Expected prompt_embeds shape (B, L, 4096), got {tuple(emb.shape)}")
    if not bool(torch.isfinite(emb).all()):
        raise HTTPException(status_code=400, detail="prompt_embeds contains NaN or Inf values (rejected before GPU)")
    B = int(emb.shape[0])
    if len(seeds) == 1 and B > 1:
        seeds = [seeds[0] + i for i in range(B)]
    elif len(seeds) != B:
        raise HTTPException(status_code=400, detail=f"len(seeds)={len(seeds)} must match batch size {B} (or pass 1 seed)")

    jid = uuid.uuid4().hex[:12]
    rec = JobRecord(
        job_id=jid,
        batch_size=B,
        width=width,
        height=height,
        steps=steps,
        seeds=seeds,
        output_format=output_format,
        latent_layout=latent_layout,
        jpeg_quality=jpeg_quality,
        tae_device_override=tae_device,
        chunk_size=chunk_size,
        embeds=emb,
        mask=mask,
    )
    with _q_cond:
        _jobs[jid] = rec
        _queue.append(jid)
        summary = _job_summary_locked(rec)
        _q_cond.notify()
    return summary


@app.post("/jobs")
async def submit_job_multipart(
    embeds: UploadFile = File(..., description=".safetensors, .pt, or .npy containing batched prompt embeddings"),
    width: int = Form(960),
    height: int = Form(544),
    steps: int = Form(8),
    seeds: str = Form("42", description="Single integer seed (auto-increments across batch) or comma-separated/JSON list"),
    output_format: Literal["latent", "tae_jpeg", "tae_png", "tae_webp", "tae_raw_rgb"] = Form("latent"),
    latent_layout: Literal["unpacked", "packed"] = Form("unpacked"),
    jpeg_quality: int = Form(92),
    tae_device: Literal["gpu", "cpu"] | None = Form(None),
    chunk_size: int | None = Form(None),
):
    raw = await embeds.read()
    try:
        emb, mask = parse_prompt_embeds_bytes(raw, embeds.filename or "embeds.safetensors")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid embeds payload: {exc}")

    try:
        s_str = seeds.strip()
        if s_str.startswith("["):
            seed_list = [int(x) for x in json.loads(s_str)]
        else:
            seed_list = [int(x.strip()) for x in s_str.split(",") if x.strip()]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid seeds '{seeds}': {exc}")

    return _enqueue_job(emb, mask, width, height, steps, seed_list, output_format, latent_layout, jpeg_quality, tae_device, chunk_size)


@app.post("/jobs/json")
def submit_job_json(req: SubmitJobJSONRequest):
    try:
        raw = base64.b64decode(req.embeds_b64)
        emb, mask = parse_prompt_embeds_bytes(raw, f"embeds.{req.embeds_format}")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid embeds_b64 payload: {exc}")
    return _enqueue_job(
        emb, mask, req.width, req.height, req.steps, req.seeds,
        req.output_format, req.latent_layout, req.jpeg_quality, req.tae_device, req.chunk_size,
    )


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    with _q_lock:
        rec = _jobs.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return _job_summary_locked(rec)


@app.get("/jobs/{job_id}/result")
def get_job_result(job_id: str, index: int | None = Query(None, ge=0, description="Extract single image from batched tar archive")):
    with _q_lock:
        rec = _jobs.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if rec.status in ("queued", "running"):
            raise HTTPException(status_code=202, detail=f"Job is still {rec.status}")
        if rec.status != "done":
            raise HTTPException(status_code=400, detail=f"Job status is {rec.status}: {rec.error}")
        if rec.result_bytes is None:
            raise HTTPException(status_code=410, detail="Job result expired or already evicted")
        data = rec.result_bytes
        mime = rec.result_media_type or "application/octet-stream"
        fmt = rec.output_format
        B = rec.batch_size

    if index is not None and mime == "application/x-tar":
        if index >= B:
            raise HTTPException(status_code=400, detail=f"index {index} out of range (batch_size={B})")
        ext = {"tae_jpeg": "jpg", "tae_png": "png", "tae_webp": "webp"}[fmt]
        out_mime = {"tae_jpeg": "image/jpeg", "tae_png": "image/png", "tae_webp": "image/webp"}[fmt]
        with tarfile.open(fileobj=io.BytesIO(data), mode="r") as tf:
            member = tf.extractfile(f"{index:04d}.{ext}")
            if member is None:
                raise HTTPException(status_code=404, detail=f"Image {index} not found in archive")
            return Response(content=member.read(), media_type=out_mime)

    ext_hdr = {
        "application/octet-stream": f"{job_id}.safetensors",
        "application/x-tar": f"{job_id}.tar",
        "image/jpeg": f"{job_id}.jpg",
        "image/png": f"{job_id}.png",
        "image/webp": f"{job_id}.webp",
    }.get(mime, f"{job_id}.bin")
    return Response(content=data, media_type=mime, headers={"Content-Disposition": f'inline; filename="{ext_hdr}"'})


@app.delete("/jobs/{job_id}")
def delete_or_cancel_job(job_id: str):
    with _q_lock:
        rec = _jobs.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if rec.status == "running":
            raise HTTPException(status_code=409, detail="Cannot cancel a currently running job")
        if rec.status == "queued":
            rec.status = "cancelled"
            rec.finished_at = time.time()
            rec.embeds = None
            rec.mask = None
            try:
                _queue.remove(job_id)
            except ValueError:
                pass
            return {"job_id": job_id, "action": "cancelled"}
        rec.result_bytes = None
        _jobs.pop(job_id, None)
        return {"job_id": job_id, "action": "deleted"}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("TURBO_PORT", "18210"))
    if os.environ.get("TURBO_AUTOLOAD", "0") == "1":
        engine.load(ModelConfig())
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
