import os
import time
import numpy as np
import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from diffusers.models.attention_processor import AttnProcessor


class CleanAttnProcessor:
    """Clean matmul attention without baddbmm's empty() zero-constant bloat."""
    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
        residual = hidden_states
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        b = query.shape[0]
        query = query.view(b, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(b, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(b, -1, attn.heads, head_dim).transpose(1, 2)

        scores = torch.matmul(query, key.transpose(-1, -2)) * attn.scale
        probs = torch.softmax(scores.float(), dim=-1).to(query.dtype)
        hidden_states = torch.matmul(probs, value)
        hidden_states = hidden_states.transpose(1, 2).reshape(b, -1, attn.heads * head_dim)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        return hidden_states / attn.rescale_output_factor


class VaeDecoderWrapper(torch.nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, latents):
        return self.vae.decode(latents, return_dict=False)[0]


class UnetWrapper(torch.nn.Module):
    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, sample, timestamp, encoder_hidden_states, text_embeds, time_ids):
        out = self.unet(
            sample.half(),
            timestamp,
            encoder_hidden_states=encoder_hidden_states.half(),
            added_cond_kwargs={"text_embeds": text_embeds.half(), "time_ids": time_ids.half()},
            return_dict=False,
        )[0]
        return out.float()


H, W = 1344, 768
LH, LW = H // 8, W // 8  # 168, 96

OUT_ROOT = "/workspace/sdxl_export/onnx_768x1344"
VAE_DIR = os.path.join(OUT_ROOT, "vae_decoder")
DMD2_DIR = os.path.join(OUT_ROOT, "dmd2_unet")
V10_DIR = os.path.join(OUT_ROOT, "v10_unet")
CALIB_DIR = os.path.join(OUT_ROOT, "calib")
for d in (VAE_DIR, DMD2_DIR, V10_DIR, CALIB_DIR):
    os.makedirs(d, exist_ok=True)

DMD2_SRC = "/workspace/models/dmd2-sdxl-4step"
V10_SRC = "/workspace/models/into-realism-ultra-v10-sdxl"

# 1. Shared VAE Decoder (FP32 ONNX -> QNN FP16)
t0 = time.time()
print("=== [1/4] Exporting shared VAE Decoder 768x1344 (FP32) ===", flush=True)
vae = AutoencoderKL.from_pretrained(V10_SRC, subfolder="vae", torch_dtype=torch.float32).to("cuda")
vae.set_attn_processor(AttnProcessor())
vae.eval()
vae_wrap = VaeDecoderWrapper(vae)
dummy_lat = torch.randn(1, 4, LH, LW, dtype=torch.float32, device="cuda")
vae_onnx = os.path.join(VAE_DIR, "vae_decoder_768x1344.onnx")
with torch.no_grad():
    torch.onnx.export(
        vae_wrap,
        (dummy_lat,),
        vae_onnx,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
print(f"Exported {vae_onnx} in {time.time() - t0:.1f}s", flush=True)
del vae, vae_wrap, dummy_lat
torch.cuda.empty_cache()

# 2. DMD2 4-step UNet (FP16 weights + FP32 IO wrapper)
def export_unet(src_dir: str, out_dir: str, fname: str, label: str):
    t1 = time.time()
    print(f"=== {label} ===", flush=True)
    unet = UNet2DConditionModel.from_pretrained(src_dir, subfolder="unet", torch_dtype=torch.float16).to("cuda")
    unet.set_attn_processor(CleanAttnProcessor())
    unet.eval()
    wrap = UnetWrapper(unet)

    sample = torch.randn(1, 4, LH, LW, dtype=torch.float32, device="cuda")
    timestamp = torch.tensor([999], dtype=torch.int32, device="cuda")
    ehs = torch.randn(1, 77, 2048, dtype=torch.float32, device="cuda")
    text_embeds = torch.randn(1, 1280, dtype=torch.float32, device="cuda")
    time_ids = torch.tensor([[H, W, 0, 0, H, W]], dtype=torch.float32, device="cuda")

    onnx_path = os.path.join(out_dir, fname)
    with torch.no_grad():
        torch.onnx.export(
            wrap,
            (sample, timestamp, ehs, text_embeds, time_ids),
            onnx_path,
            input_names=["sample", "timestamp", "encoder_hidden_states", "text_embeds", "time_ids"],
            output_names=["output"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"Exported {onnx_path} in {time.time() - t1:.1f}s", flush=True)
    del unet, wrap, sample, timestamp, ehs, text_embeds, time_ids
    torch.cuda.empty_cache()

export_unet(DMD2_SRC, DMD2_DIR, "unet_dmd2_768x1344.onnx", "[2/4] Exporting DMD2 4-step UNet 768x1344 (FP16+FP32 IO)")
export_unet(V10_SRC, V10_DIR, "unet_v10_768x1344.onnx", "[3/4] Exporting IntoRealism v10 UNet 768x1344 (FP16+FP32 IO)")

# 4. Generate 8 calibration samples for qairt-quantizer
print("=== [4/4] Generating 8 calibration samples ===", flush=True)
rng = np.random.default_rng(42)
timesteps = [999, 874, 749, 624, 499, 374, 249, 124]
lines = []
for idx, ts in enumerate(timesteps):
    p_s = os.path.join(CALIB_DIR, f"sample_{idx}.raw")
    p_t = os.path.join(CALIB_DIR, f"timestamp_{idx}.raw")
    p_e = os.path.join(CALIB_DIR, f"ehs_{idx}.raw")
    p_te = os.path.join(CALIB_DIR, f"text_embeds_{idx}.raw")
    p_ti = os.path.join(CALIB_DIR, f"time_ids_{idx}.raw")
    rng.standard_normal((1, 4, LH, LW)).astype(np.float32).tofile(p_s)
    np.array([ts], dtype=np.int32).tofile(p_t)
    (rng.standard_normal((1, 77, 2048)) * 0.5).astype(np.float32).tofile(p_e)
    (rng.standard_normal((1, 1280)) * 0.5).astype(np.float32).tofile(p_te)
    np.array([[H, W, 0, 0, H, W]], dtype=np.float32).tofile(p_ti)
    lines.append(f"sample:={p_s} timestamp:={p_t} encoder_hidden_states:={p_e} text_embeds:={p_te} time_ids:={p_ti}")
with open(os.path.join(CALIB_DIR, "input_list.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("ALL DONE in", CALIB_DIR, flush=True)

