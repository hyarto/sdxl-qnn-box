import os, time, torch
from diffusers import UNet2DConditionModel
from diffusers.models.attention_processor import AttnProcessor

SRC = "/home/dev/qnnproject/work/sdxl/src_v10"
OUT_DIR = "/home/dev/qnnproject/work/sdxl/onnx_512x256/unet"
os.makedirs(OUT_DIR, exist_ok=True)

H, W = 256, 512
LH, LW = H // 8, W // 8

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

t0 = time.time()
print("Loading UNet FP32...", flush=True)
unet = UNet2DConditionModel.from_pretrained(SRC, subfolder="unet", torch_dtype=torch.float32)
unet.set_attn_processor(AttnProcessor())
unet.eval()
wrap = UnetWrapper(unet)

sample = torch.randn(1, 4, LH, LW, dtype=torch.float32)
timestamp = torch.tensor([999], dtype=torch.int32)
ehs = torch.randn(1, 77, 2048, dtype=torch.float32)
text_embeds = torch.randn(1, 1280, dtype=torch.float32)
time_ids = torch.tensor([[H, W, 0, 0, H, W]], dtype=torch.float32)

onnx_path = os.path.join(OUT_DIR, "unet_512x256.onnx")
print("Exporting UNet ONNX (512x256)...", flush=True)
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
print(f"Exported {onnx_path} in {time.time()-t0:.1f}s", flush=True)
