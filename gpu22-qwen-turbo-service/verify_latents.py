import gc, json, os, sys, time, torch
sys.path.insert(0, "/home/dev/qwen")
from diffusers import QwenImage21Pipeline
from stream import Streamer, move_except

TURBO_SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]

# Generate 1 BF16 reference latent (seed=42, batch=16 first item -> wait: Generator("cpu").manual_seed(43) on batch=16 fills [0] identically? Let's run batch=16 or batch=1; wait bench_turbo saved out[:1] from batch=16! Let's run batch=16? No, BF16 batch=16 with resident=0 uses ~1.5GB VRAM and takes ~15s!)
dev, dt = torch.device("cuda"), torch.bfloat16
os.symlink("/home/dev/qwen/model/processor", "/home/dev/qwen_turbo/official_bf16/processor") if not os.path.exists("/home/dev/qwen_turbo/official_bf16/processor") else None
c = torch.load("/home/dev/qwen/prompt_embeds.pt", map_location="cpu")
pipe = QwenImage21Pipeline.from_pretrained("/home/dev/qwen_turbo/official_bf16", text_encoder=None, vae=None, torch_dtype=dt)
tr = pipe.transformer
blocks = list(tr.transformer_blocks)
move_except(tr, blocks, dev)
st = Streamer(blocks, dev, ahead=1)
pipe.set_progress_bar_config(disable=True)

with torch.no_grad():
    e = c["emb"].to(dev).expand(16, -1, -1).contiguous()
    g = torch.Generator("cpu").manual_seed(43)
    ref = pipe(prompt_embeds=e, height=288, width=192, num_inference_steps=8, sigmas=TURBO_SIGMAS,
               true_cfg_scale=1.0, use_kv_cache=True, generator=g, output_type="latent").images[:1].float().cpu()
torch.save(ref, "/home/dev/qwen_turbo/results/lat_bf16_ref.pt")
del pipe, tr, st
gc.collect(); torch.cuda.empty_cache()

def compare(name, path):
    x = torch.load(path, map_location="cpu").float()
    diff = (x - ref)
    rmse = diff.pow(2).mean().sqrt().item()
    cos = torch.nn.functional.cosine_similarity(x.flatten().unsqueeze(0), ref.flatten().unsqueeze(0)).item()
    rel = (diff.norm() / ref.norm()).item()
    print(f"{name:22s}: cos={cos:.5f} | rel_l2={rel:.5f} | rmse={rmse:.5f} | mean={x.mean():.4f} std={x.std():.4f}", flush=True)

print(f"{'bf16_ref':22s}: cos=1.00000 | rel_l2=0.00000 | rmse=0.00000 | mean={ref.mean():.4f} std={ref.std():.4f}", flush=True)
for name, fn in [
    ("sdnq_int8_had", "lat_int8had_192x288_r4.pt"),
    ("sdnq_int8", "lat_int8_192x288_r4.pt"),
    ("sdnq_int8_fused", "lat_int8fused_192x288_r4.pt"),
    ("native_fp8", "lat_natfp8_192x288_r4.pt"),
]:
    compare(name, f"/home/dev/qwen_turbo/results/{fn}")

# Also check int8 vs int8_fused exactness
a = torch.load("/home/dev/qwen_turbo/results/lat_int8_192x288_r4.pt", map_location="cpu").float()
b = torch.load("/home/dev/qwen_turbo/results/lat_int8fused_192x288_r4.pt", map_location="cpu").float()
print(f"int8 vs int8_fused    : cos={torch.nn.functional.cosine_similarity(a.flatten().unsqueeze(0), b.flatten().unsqueeze(0)).item():.6f} | max_diff={(a-b).abs().max().item():.5f}", flush=True)