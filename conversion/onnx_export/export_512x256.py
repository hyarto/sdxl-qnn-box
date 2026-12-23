import os, time, torch, numpy as np
from diffusers import UNet2DConditionModel, AutoencoderKL
from diffusers.models.attention_processor import AttnProcessor

MODEL_DIR = "/workspace/models/into-realism-ultra-v10-sdxl"
OUT_DIR = "/workspace/sdxl_export/onnx_512x256"
CALIB_DIR = os.path.join(OUT_DIR, "calib")
os.makedirs(CALIB_DIR, exist_ok=True)

H, W = 256, 512
LH, LW = H // 8, W // 8  # 32, 64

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
        return self.unet(
            sample,
            timestamp,
            encoder_hidden_states=encoder_hidden_states,
            added_cond_kwargs={"text_embeds": text_embeds, "time_ids": time_ids},
            return_dict=False,
        )[0]

# 1. Export VAE Decoder (FP32 ONNX -> QNN FP16)
t0 = time.time()
print("=== Loading VAE ===", flush=True)
vae = AutoencoderKL.from_pretrained(MODEL_DIR, subfolder="vae", torch_dtype=torch.float32)
vae.set_attn_processor(AttnProcessor())
vae.eval()
vae_wrap = VaeDecoderWrapper(vae)
dummy_lat = torch.randn(1, 4, LH, LW, dtype=torch.float32)
vae_onnx = os.path.join(OUT_DIR, "vae_decoder_512x256.onnx")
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
print(f"Exported VAE Decoder to {vae_onnx} in {time.time()-t0:.1f}s", flush=True)
del vae, vae_wrap

# 2. Export UNet (FP32 ONNX with external data -> QNN W8A16)
t0 = time.time()
print("=== Loading UNet ===", flush=True)
unet = UNet2DConditionModel.from_pretrained(MODEL_DIR, subfolder="unet", torch_dtype=torch.float32)
unet.set_attn_processor(AttnProcessor())
unet.eval()
unet_wrap = UnetWrapper(unet)

sample = torch.randn(1, 4, LH, LW, dtype=torch.float32)
timestamp = torch.tensor([999], dtype=torch.int32)
ehs = torch.randn(1, 77, 2048, dtype=torch.float32)
text_embeds = torch.randn(1, 1280, dtype=torch.float32)
time_ids = torch.tensor([[H, W, 0, 0, H, W]], dtype=torch.float32)

unet_dir = os.path.join(OUT_DIR, "unet")
os.makedirs(unet_dir, exist_ok=True)
unet_onnx = os.path.join(unet_dir, "unet_512x256.onnx")
print("=== Exporting UNet ONNX (512x256, latent 32x64) ===", flush=True)
with torch.no_grad():
    torch.onnx.export(
        unet_wrap,
        (sample, timestamp, ehs, text_embeds, time_ids),
        unet_onnx,
        input_names=["sample", "timestamp", "encoder_hidden_states", "text_embeds", "time_ids"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
print(f"Exported UNet to {unet_onnx} in {time.time()-t0:.1f}s", flush=True)

# 3. Generate 8 calibration samples for qairt-quantizer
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
print("Generated 8 calibration samples in", CALIB_DIR, flush=True)
