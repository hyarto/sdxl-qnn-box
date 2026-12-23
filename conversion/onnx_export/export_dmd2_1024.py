import os, time, torch, numpy as np
from diffusers import UNet2DConditionModel
from diffusers.models.attention_processor import AttnProcessor

SRC = "/home/dev/qnnproject/work/sdxl/dmd2_4step"
OUT_DIR = "/home/dev/qnnproject/work/sdxl/onnx_dmd2_1024/unet"
CALIB_DIR = "/home/dev/qnnproject/work/sdxl/onnx_dmd2_1024/calib"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CALIB_DIR, exist_ok=True)

H, W = 1024, 1024
LH, LW = H // 8, W // 8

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

t0 = time.time()
print("Loading DMD2 4-step UNet FP16...", flush=True)
unet = UNet2DConditionModel.from_pretrained(SRC, subfolder="unet", torch_dtype=torch.float16, low_cpu_mem_usage=True)
unet.set_attn_processor(AttnProcessor())
unet.eval()
wrap = UnetWrapper(unet)

sample = torch.randn(1, 4, LH, LW, dtype=torch.float32)
timestamp = torch.tensor([999], dtype=torch.int32)
ehs = torch.randn(1, 77, 2048, dtype=torch.float32)
text_embeds = torch.randn(1, 1280, dtype=torch.float32)
time_ids = torch.tensor([[H, W, 0, 0, H, W]], dtype=torch.float32)

onnx_path = os.path.join(OUT_DIR, "unet_dmd2_1024.onnx")
print("Exporting DMD2 1024x1024 UNet ONNX (FP16 weights, FP32 IO)...", flush=True)
with torch.no_grad():
    torch.onnx.export(
        wrap,
        (sample, timestamp, ehs, text_embeds, time_ids),
        onnx_path,
        input_names=["sample", "timestamp", "encoder_hidden_states", "text_embeds", "time_ids"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=False,
        dynamo=False,
    )
print(f"Exported {onnx_path} in {time.time()-t0:.1f}s", flush=True)

rng = np.random.default_rng(42)
timesteps = [999, 749, 499, 249, 999, 749, 499, 249]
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
print("Generated 8 DMD2 1024x1024 calibration samples", flush=True)
