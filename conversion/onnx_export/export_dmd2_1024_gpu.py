import os, time, torch
from diffusers import UNet2DConditionModel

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

SRC = "/workspace/models/dmd2-sdxl-4step"
OUT_DIR = "/workspace/sdxl_export/onnx_dmd2_1024/unet"
os.makedirs(OUT_DIR, exist_ok=True)

H, W = 1024, 1024
LH, LW = 128, 128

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
print("Loading DMD2 4-step UNet FP16 on CUDA...", flush=True)
unet = UNet2DConditionModel.from_pretrained(SRC, subfolder="unet", torch_dtype=torch.float16).to("cuda")
unet.set_attn_processor(CleanAttnProcessor())
unet.eval()
wrap = UnetWrapper(unet)

sample = torch.randn(1, 4, LH, LW, dtype=torch.float32, device="cuda")
timestamp = torch.tensor([999], dtype=torch.int32, device="cuda")
ehs = torch.randn(1, 77, 2048, dtype=torch.float32, device="cuda")
text_embeds = torch.randn(1, 1280, dtype=torch.float32, device="cuda")
time_ids = torch.tensor([[H, W, 0, 0, H, W]], dtype=torch.float32, device="cuda")

onnx_path = os.path.join(OUT_DIR, "unet_dmd2_1024.onnx")
print("Exporting clean DMD2 1024x1024 UNet ONNX...", flush=True)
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
