import gc
import io
import json
import os
import sys
import tarfile
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import safetensors.torch as stt
import torch
import torch._dynamo as _dynamo
from PIL import Image

sys.path.insert(0, "/home/dev/qwen")
sys.path.insert(0, "/home/dev/qwen_turbo/tae")
import sdnq  # noqa: F401
from sdnq.loader import apply_sdnq_options_to_model
from diffusers import QwenImage21Pipeline
from stream import Streamer, move_except
from taesd import TAESD

TURBO_SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]

MODEL_DIRS = {
    "sdnq_int8": "/home/dev/qwen_turbo/models/turbo_sdnq_int8",
    "sdnq_int8_had": "/home/dev/qwen_turbo/models/turbo_sdnq_int8_had",
    "sdnq_fp8": "/home/dev/qwen_turbo/models/turbo_sdnq_fp8",
}

TAE_FILES = {
    "taeqi2_1": ("/home/dev/qwen_turbo/tae/taeqi2_1.safetensors", "f16"),
    "taeqi2_1_tinier": ("/home/dev/qwen_turbo/tae/taeqi2_1_tinier.safetensors", "f16_tinier"),
}


def _convert_tae_sd(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        encdec, _layers, index, *suffix = k.split(".")
        offset = 1 if encdec == "decoder" else 0
        out[".".join([encdec, str(int(index) + offset), *suffix])] = v
    return out


def gpu_memory_info() -> dict[str, float]:
    if not torch.cuda.is_available():
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "free_mb": 0.0, "total_mb": 0.0}
    free_b, total_b = torch.cuda.mem_get_info()
    return {
        "allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1),
        "free_mb": round(free_b / 2**20, 1),
        "total_mb": round(total_b / 2**20, 1),
    }


def parse_prompt_embeds_bytes(raw: bytes, filename: str = "embeds.safetensors") -> tuple[torch.Tensor, torch.Tensor | None]:
    fn = (filename or "").lower()
    if fn.endswith(".npy"):
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        t = torch.from_numpy(arr)
        if t.ndim == 2:
            t = t.unsqueeze(0)
        return t.to(torch.bfloat16).contiguous(), None

    if fn.endswith(".pt") or fn.endswith(".pth"):
        obj = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if isinstance(obj, torch.Tensor):
            t = obj.unsqueeze(0) if obj.ndim == 2 else obj
            return t.to(torch.bfloat16).contiguous(), None
        emb = obj.get("embeds", obj.get("emb"))
        mask = obj.get("mask", obj.get("prompt_embeds_mask"))
        scale = obj.get("scale")
        if emb is None:
            raise ValueError("pt file must contain 'embeds' or 'emb' tensor")
        if emb.ndim == 2:
            emb = emb.unsqueeze(0)
            if scale is not None and scale.ndim == 2:
                scale = scale.unsqueeze(0)
            if mask is not None and mask.ndim == 1:
                mask = mask.unsqueeze(0)
        if emb.dtype == torch.int8:
            if scale is None:
                raise ValueError("int8 embeds require 'scale' tensor")
            emb = emb.to(torch.float32) * scale.to(torch.float32)
        emb = emb.to(torch.bfloat16).contiguous()
        if mask is not None:
            mask = mask.to(torch.bool).contiguous()
        return emb, mask

    sd = stt.load(raw)
    if "embeds" in sd or "emb" in sd:
        emb = sd.get("embeds", sd.get("emb"))
        scale = sd.get("scale")
        mask = sd.get("mask", sd.get("prompt_embeds_mask"))
        if emb.ndim == 2:
            emb = emb.unsqueeze(0)
            if scale is not None and scale.ndim == 2:
                scale = scale.unsqueeze(0)
            if mask is not None and mask.ndim == 1:
                mask = mask.unsqueeze(0)
        if emb.dtype == torch.int8:
            if scale is None:
                raise ValueError("int8 embeds require 'scale' tensor")
            emb = emb.to(torch.float32) * scale.to(torch.float32)
        emb = emb.to(torch.bfloat16).contiguous()
        if mask is not None:
            mask = mask.to(torch.bool).contiguous()
        return emb, mask

    idx_keys = sorted(
        [(int(k.split("_")[1]), k) for k in sd.keys() if k.startswith("embeds_") and k.split("_")[1].isdigit()],
        key=lambda x: x[0],
    )
    if not idx_keys:
        raise ValueError(f"Unsupported safetensors keys: {list(sd.keys())[:10]}. Expected 'embeds' or 'embeds_0..N'.")
    items = []
    for idx, k in idx_keys:
        t = sd[k]
        if t.ndim == 3 and t.shape[0] == 1:
            t = t[0]
        if t.dtype == torch.int8:
            sk = f"scale_{idx}"
            if sk not in sd:
                raise ValueError(f"int8 '{k}' requires '{sk}'")
            s = sd[sk]
            if s.ndim == 3 and s.shape[0] == 1:
                s = s[0]
            t = t.to(torch.float32) * s.to(torch.float32)
        items.append(t.to(torch.bfloat16))
    max_len = max(t.shape[0] for t in items)
    dim = items[0].shape[-1]
    B = len(items)
    out_emb = torch.zeros((B, max_len, dim), dtype=torch.bfloat16)
    out_mask = torch.zeros((B, max_len), dtype=torch.bool)
    for i, t in enumerate(items):
        L = t.shape[0]
        out_emb[i, :L] = t
        out_mask[i, :L] = True
    if all(t.shape[0] == max_len for t in items):
        out_mask = None
    return out_emb, out_mask


@dataclass
class ModelConfig:
    variant: str = "sdnq_int8_had"
    resident: int = 8
    ahead: int = 2
    compile: bool = True
    max_batch: int = 8
    tae_variant: str = "taeqi2_1"
    tae_device: str = "gpu"
    cpu_threads: int = 8


class TurboEngine:
    def __init__(self):
        self._lock = threading.RLock()
        self.loaded: bool = False
        self.config: ModelConfig | None = None
        self.pipe: QwenImage21Pipeline | None = None
        self.streamer: Streamer | None = None
        self.tae_dec: torch.nn.Module | None = None
        self.tae_device_actual: str = "none"
        self.tae_dtype: torch.dtype = torch.bfloat16
        self.loaded_at: float | None = None
        self.load_seconds: float | None = None

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "loaded": self.loaded,
                "config": self.config.__dict__ if self.config else None,
                "tae_device_actual": self.tae_device_actual,
                "tae_dtype": str(self.tae_dtype),
                "loaded_at": self.loaded_at,
                "load_seconds": self.load_seconds,
                "gpu_memory": gpu_memory_info(),
            }

    def _load_tae_locked(self, tae_variant: str, tae_device: str, cpu_threads: int):
        if self.tae_dec is not None:
            del self.tae_dec
            self.tae_dec = None
        if tae_device == "none" or not tae_variant:
            self.tae_device_actual = "none"
            return
        if tae_variant not in TAE_FILES:
            raise ValueError(f"Unknown tae_variant '{tae_variant}'. Valid: {list(TAE_FILES)}")
        path, arch = TAE_FILES[tae_variant]
        tae = TAESD(encoder_path=None, decoder_path=None, latent_channels=64, arch_variant=arch, image_channels=4)
        tae.load_state_dict(_convert_tae_sd(stt.load_file(path)))
        if tae_device == "gpu":
            self.tae_dtype = torch.bfloat16
            self.tae_dec = tae.decoder.to(device="cuda", dtype=self.tae_dtype).eval().requires_grad_(False)
            self.tae_device_actual = "gpu"
        elif tae_device == "cpu":
            torch.set_num_threads(cpu_threads)
            self.tae_dtype = torch.float32
            self.tae_dec = tae.decoder.to(device="cpu", dtype=self.tae_dtype).eval().requires_grad_(False)
            self.tae_device_actual = "cpu"
        else:
            raise ValueError(f"Unknown tae_device '{tae_device}'. Valid: gpu, cpu, none")
        del tae

    def load(self, cfg: ModelConfig) -> dict[str, Any]:
        with self._lock:
            if self.loaded:
                self.unload()
            if cfg.variant not in MODEL_DIRS:
                raise ValueError(f"Unknown variant '{cfg.variant}'. Valid: {list(MODEL_DIRS)}")

            t0 = time.perf_counter()
            dev, dt = torch.device("cuda"), torch.bfloat16
            pipe = QwenImage21Pipeline.from_pretrained(MODEL_DIRS[cfg.variant], text_encoder=None, vae=None, torch_dtype=dt)
            tr = apply_sdnq_options_to_model(pipe.transformer, use_quantized_matmul=True)
            pipe.transformer = tr

            blocks = list(tr.transformer_blocks)
            R = max(0, min(len(blocks), int(cfg.resident)))
            move_except(tr, blocks[R:], dev)
            streamer = Streamer(blocks[R:], dev, ahead=cfg.ahead) if R < len(blocks) else None

            if cfg.compile:
                _dynamo.config.cache_size_limit = 128
                for b in blocks:
                    b.forward = torch.compile(b.forward, dynamic=False)

            pipe.set_progress_bar_config(disable=True)
            self.pipe = pipe
            self.streamer = streamer
            self._load_tae_locked(cfg.tae_variant, cfg.tae_device, cfg.cpu_threads)

            self.config = cfg
            self.loaded = True
            self.loaded_at = time.time()
            self.load_seconds = round(time.perf_counter() - t0, 2)
            return self.status()

    def unload(self) -> dict[str, Any]:
        with self._lock:
            if self.tae_dec is not None:
                del self.tae_dec
                self.tae_dec = None
            if self.streamer is not None:
                del self.streamer
                self.streamer = None
            if self.pipe is not None:
                del self.pipe
                self.pipe = None
            self.loaded = False
            self.config = None
            self.tae_device_actual = "none"
            self.loaded_at = None
            self.load_seconds = None
            try:
                _dynamo.reset()
            except Exception:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            return self.status()

    def _decode_tae(self, latents_unpacked: torch.Tensor, tae_device_override: str | None = None) -> np.ndarray:
        req_dev = tae_device_override or self.tae_device_actual
        if req_dev == "none":
            raise RuntimeError("TAE is not loaded (tae_device='none'). Reload model with tae_device='gpu' or 'cpu'.")
        if req_dev != self.tae_device_actual or self.tae_dec is None:
            self._load_tae_locked(self.config.tae_variant if self.config else "taeqi2_1", req_dev, self.config.cpu_threads if self.config else 8)

        B = latents_unpacked.shape[0]
        outs = []
        with torch.no_grad():
            if self.tae_device_actual == "gpu":
                for i in range(B):
                    z = latents_unpacked[i : i + 1].to(device="cuda", dtype=self.tae_dtype)
                    rgb = self.tae_dec(z)[:, :3].float().clamp_(0.0, 1.0)
                    u8 = (rgb * 255.0).round_().clamp_(0, 255).to(torch.uint8)[0].permute(1, 2, 0).cpu().numpy()
                    outs.append(u8)
                torch.cuda.synchronize()
            else:
                for i in range(B):
                    z = latents_unpacked[i : i + 1].to(device="cpu", dtype=torch.float32)
                    rgb = self.tae_dec(z)[:, :3].clamp_(0.0, 1.0)
                    u8 = (rgb * 255.0).round_().clamp_(0, 255).to(torch.uint8)[0].permute(1, 2, 0).numpy()
                    outs.append(u8)
        return np.stack(outs, axis=0)

    def generate(
        self,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor | None,
        width: int,
        height: int,
        steps: int,
        seeds: list[int],
        output_format: str,
        latent_layout: str = "unpacked",
        jpeg_quality: int = 92,
        tae_device_override: str | None = None,
        chunk_size: int | None = None,
        progress_cb=None,
    ) -> tuple[bytes, str, dict[str, Any]]:
        with self._lock:
            if not self.loaded or self.pipe is None or self.config is None:
                raise RuntimeError("Model is not loaded. Call POST /model/load first.")
            if not bool(torch.isfinite(prompt_embeds).all()):
                raise ValueError("prompt_embeds contains NaN or Inf values")
            if width % 32 != 0 or height % 32 != 0:
                raise ValueError("width and height must be multiples of 32")

            B = prompt_embeds.shape[0]
            if len(seeds) == 1 and B > 1:
                seeds = [seeds[0] + i for i in range(B)]
            elif len(seeds) != B:
                raise ValueError(f"len(seeds)={len(seeds)} must equal batch size {B} (or 1 to auto-increment)")

            bs_max = int(chunk_size or self.config.max_batch)
            sigmas = TURBO_SIGMAS if steps == 8 else None
            dev = torch.device("cuda")

            t_start = time.perf_counter()
            t_dit = 0.0
            packed_chunks = []

            with torch.no_grad():
                for off in range(0, B, bs_max):
                    end = min(off + bs_max, B)
                    e = prompt_embeds[off:end].to(dev, dtype=torch.bfloat16).contiguous()
                    m = None if prompt_embeds_mask is None else prompt_embeds_mask[off:end].to(dev).contiguous()
                    gens = [torch.Generator("cpu").manual_seed(int(s)) for s in seeds[off:end]]

                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    out_packed = self.pipe(
                        prompt_embeds=e,
                        prompt_embeds_mask=m,
                        height=height,
                        width=width,
                        num_inference_steps=steps,
                        sigmas=sigmas,
                        true_cfg_scale=1.0,
                        use_kv_cache=True,
                        generator=gens,
                        output_type="latent",
                    ).images
                    torch.cuda.synchronize()
                    t_dit += time.perf_counter() - t0
                    packed_chunks.append(out_packed.cpu())
                    if progress_cb is not None:
                        progress_cb(end, B)

            lat_packed = torch.cat(packed_chunks, dim=0)
            lh, lw = height // 16, width // 16
            lat_unpacked = lat_packed.view(B, lh, lw, 64).permute(0, 3, 1, 2).contiguous()

            t_tae = 0.0
            t_enc = 0.0
            meta_extra: dict[str, Any] = {}

            if output_format == "latent":
                t0 = time.perf_counter()
                tensor_out = lat_unpacked if latent_layout == "unpacked" else lat_packed
                payload = stt.save(
                    {"latents": tensor_out.to(torch.bfloat16).contiguous()},
                    metadata={
                        "width": str(width),
                        "height": str(height),
                        "steps": str(steps),
                        "layout": latent_layout,
                        "seeds": ",".join(str(s) for s in seeds),
                    },
                )
                t_enc = time.perf_counter() - t0
                media_type = "application/octet-stream"
                meta_extra["latent_shape"] = list(tensor_out.shape)
            else:
                t0 = time.perf_counter()
                rgb_u8 = self._decode_tae(lat_unpacked, tae_device_override=tae_device_override)
                t_tae = time.perf_counter() - t0

                t1 = time.perf_counter()
                if output_format == "tae_raw_rgb":
                    payload = stt.save(
                        {"rgb": torch.from_numpy(rgb_u8)},
                        metadata={"width": str(width), "height": str(height), "seeds": ",".join(str(s) for s in seeds)},
                    )
                    media_type = "application/octet-stream"
                elif output_format in ("tae_jpeg", "tae_png", "tae_webp"):
                    ext_map = {
                        "tae_jpeg": ("JPEG", "jpg", "image/jpeg", {"quality": jpeg_quality}),
                        "tae_png": ("PNG", "png", "image/png", {"compress_level": 1}),
                        "tae_webp": ("WEBP", "webp", "image/webp", {"quality": jpeg_quality}),
                    }
                    pil_fmt, ext, mime, save_kw = ext_map[output_format]
                    img_blobs = []
                    for i in range(B):
                        buf = io.BytesIO()
                        Image.fromarray(rgb_u8[i]).save(buf, format=pil_fmt, **save_kw)
                        img_blobs.append(buf.getvalue())
                    if B == 1:
                        payload = img_blobs[0]
                        media_type = mime
                    else:
                        tar_buf = io.BytesIO()
                        with tarfile.open(fileobj=tar_buf, mode="w") as tf:
                            meta_bytes = json.dumps({"count": B, "width": width, "height": height, "ext": ext, "seeds": seeds}).encode()
                            ti = tarfile.TarInfo("meta.json")
                            ti.size = len(meta_bytes)
                            tf.addfile(ti, io.BytesIO(meta_bytes))
                            for i, blob in enumerate(img_blobs):
                                ti = tarfile.TarInfo(f"{i:04d}.{ext}")
                                ti.size = len(blob)
                                tf.addfile(ti, io.BytesIO(blob))
                        payload = tar_buf.getvalue()
                        media_type = "application/x-tar"
                    meta_extra["image_ext"] = ext
                else:
                    raise ValueError(f"Unknown output_format '{output_format}'")
                t_enc = time.perf_counter() - t1

            t_total = time.perf_counter() - t_start
            timings = {
                "dit_s": round(t_dit, 4),
                "tae_s": round(t_tae, 4),
                "encode_s": round(t_enc, 4),
                "total_s": round(t_total, 4),
                "s_per_latent_dit": round(t_dit / B, 4),
                "s_per_item_e2e": round(t_total / B, 4),
                "payload_bytes": len(payload),
                "tae_device": self.tae_device_actual if output_format != "latent" else "none",
                **meta_extra,
            }
            return payload, media_type, timings
