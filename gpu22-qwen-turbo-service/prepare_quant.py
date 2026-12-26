import gc, os, shutil, time, torch
from diffusers import QwenImage21Transformer2DModel
from sdnq import sdnq_post_load_quant, save_sdnq_model

SRC = "/home/dev/qwen_turbo/official_bf16"
OUT_ROOT = "/home/dev/qwen_turbo/models"

CONFIGS = [
    ("turbo_sdnq_int8", dict(weights_dtype="int8", group_size=0, use_hadamard=False, use_quantized_matmul=True, dequantize_fp32=False, add_skip_keys=True)),
    ("turbo_sdnq_int8_had", dict(weights_dtype="int8", group_size=0, use_hadamard=True, hadamard_group_size=256, use_quantized_matmul=True, dequantize_fp32=False, add_skip_keys=True)),
    ("turbo_sdnq_fp8", dict(weights_dtype="float8_e4m3fn", group_size=0, use_hadamard=False, use_quantized_matmul=True, dequantize_fp32=False, add_skip_keys=True)),
]

for name, kw in CONFIGS:
    dst = os.path.join(OUT_ROOT, name)
    tr_dst = os.path.join(dst, "transformer")
    if os.path.exists(os.path.join(tr_dst, "config.json")) and os.path.exists(os.path.join(dst, ".quant_done")):
        print(f"SKIP {name} (already done)", flush=True)
        continue
    t0 = time.perf_counter()
    print(f"=== Loading BF16 for {name} ===", flush=True)
    tr = QwenImage21Transformer2DModel.from_pretrained(SRC, subfolder="transformer", torch_dtype=torch.bfloat16)
    print(f"Loaded BF16 in {time.perf_counter()-t0:.1f}s; quantizing {kw} ...", flush=True)
    t1 = time.perf_counter()
    tr = sdnq_post_load_quant(
        tr,
        torch_dtype=torch.bfloat16,
        quantization_device=torch.device("cuda"),
        return_device=torch.device("cpu"),
        **kw,
    )
    print(f"Quantized {name} in {time.perf_counter()-t1:.1f}s; saving...", flush=True)
    os.makedirs(os.path.join(dst, "scheduler"), exist_ok=True)
    shutil.copy2(os.path.join(SRC, "model_index.json"), os.path.join(dst, "model_index.json"))
    shutil.copy2(os.path.join(SRC, "scheduler", "scheduler_config.json"), os.path.join(dst, "scheduler", "scheduler_config.json"))
    save_sdnq_model(tr, tr_dst, max_shard_size="10GB")
    open(os.path.join(dst, ".quant_done"), "w").close()
    print(f"SAVED {name} total {time.perf_counter()-t0:.1f}s", flush=True)
    del tr
    gc.collect()
    torch.cuda.empty_cache()

print("ALL_QUANT_DONE", flush=True)