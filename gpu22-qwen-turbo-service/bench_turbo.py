import argparse, gc, json, os, sys, time
import torch._dynamo as _dynamo
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/dev/qwen")
import sdnq  # noqa: F401
from sdnq.loader import apply_sdnq_options_to_model
from sdnq.layers.linear.linear_int8 import int8_matmul
from diffusers import QwenImage21Pipeline
from diffusers.models.transformers.transformer_qwenimage21 import apply_rotary_emb_qwen, dispatch_attention_fn
from stream import Streamer, move_except, block_bytes

TURBO_SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]


class NativeFP8Linear(nn.Module):
    """Rowwise dynamic-activation FP8 Linear using torch._scaled_mm on Blackwell sm_120."""
    def __init__(self, weight_nk_contig: torch.Tensor, scale_row: torch.Tensor, bias: torch.Tensor | None):
        super().__init__()
        # Store (N, K) contiguous row-major so weight.t() is always (K, N) col-major with stride (1, K)
        self.weight = nn.Parameter(weight_nk_contig.contiguous(), requires_grad=False)
        self.scale = nn.Parameter(scale_row.float().reshape(1, -1).contiguous(), requires_grad=False)
        self.bias = nn.Parameter(bias.bfloat16().contiguous(), requires_grad=False) if bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        amax = x2.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12)
        sa = amax / 448.0
        xa = (x2.float() / sa).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(xa, self.weight.t(), scale_a=sa, scale_b=self.scale, bias=self.bias, out_dtype=torch.bfloat16)
        return out.reshape(*orig_shape, out.shape[-1])


def convert_sdnq_fp8_to_native_fp8(model: nn.Module) -> int:
    replaced = 0
    for name, mod in list(model.named_modules()):
        if hasattr(mod, "sdnq_dequantizer") and hasattr(mod, "weight") and mod.weight.dtype == torch.float8_e4m3fn:
            parent_name, _, child_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            # sdnq stores weight as (K, N); transpose to (N, K) contiguous
            w_nk = mod.weight.data.t().contiguous()
            new_lin = NativeFP8Linear(w_nk, mod.scale.data, mod.bias.data if getattr(mod, "bias", None) is not None else None)
            setattr(parent, child_name, new_lin)
            replaced += 1
    return replaced


class FusedSDNQInt8MLP(nn.Module):
    """Fuses gate_layer (4096->12288) and proj (4096->12288) into one (4096->24576) INT8 GEMM."""
    def __init__(self, mlp):
        super().__init__()
        g, p = mlp.gate_layer, mlp.proj
        w_cat = torch.cat([g.weight.data.t().contiguous(), p.weight.data.t().contiguous()], dim=0).contiguous()
        s_cat = torch.cat([g.scale.data, p.scale.data], dim=-1).contiguous()
        self.w_gp = nn.Parameter(w_cat, requires_grad=False)  # (2N, K) contiguous
        self.s_gp = nn.Parameter(s_cat, requires_grad=False)  # (1, 2N)
        self.out = mlp.out

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gp = int8_matmul(hidden_states, self.w_gp.t(), self.s_gp)
        a, b = gp.chunk(2, dim=-1)
        return self.out(F.silu(a) * b)


class FusedQKVAttnProcessor:
    """Uses fused QKV INT8 matmul (attn.w_qkv, attn.s_qkv, attn.b_qkv) instead of 3 separate GEMMs."""
    _attention_backend = None
    _parallel_config = None

    def __call__(self, attn, hidden_states, attention_mask=None, rotary_emb=None,
                 layer_cache=None, kv_cache_mode=None, cache_write_slice=None,
                 segments=None, key_valid=None):
        qkv = int8_matmul(hidden_states, attn.w_qkv.t(), attn.s_qkv, bias=attn.b_qkv)
        query, key, value = qkv.chunk(3, dim=-1)

        head_dim = attn.inner_dim // attn.heads
        query = query.unflatten(-1, (-1, head_dim))
        key = key.unflatten(-1, (-1, head_dim))
        value = value.unflatten(-1, (-1, head_dim))

        query = attn.norm_q(query).to(value.dtype)
        key = attn.norm_k(key).to(value.dtype)

        if rotary_emb is not None:
            query = apply_rotary_emb_qwen(query, rotary_emb, use_real=False)
            key = apply_rotary_emb_qwen(key, rotary_emb, use_real=False)

        if layer_cache is not None:
            if kv_cache_mode == "extract" and cache_write_slice is not None:
                layer_cache.store(key[:, cache_write_slice].clone(), value[:, cache_write_slice].clone())
            elif kv_cache_mode == "cached":
                cached_k, cached_v = layer_cache.get()
                key = torch.cat([cached_k, key], dim=1)
                value = torch.cat([cached_v, value], dim=1)

        seq_len_q = query.shape[1]
        if segments is None:
            hidden_states = dispatch_attention_fn(
                query, key, value, attn_mask=attention_mask, dropout_p=0.0,
                backend=self._attention_backend, parallel_config=self._parallel_config,
            )
        else:
            prefix_len = segments[-1][1] if segments else 0
            outputs = []
            for start, end, is_text in segments:
                seg_mask = None
                if is_text:
                    seg_len = end - start
                    seg_mask = torch.cat([
                        torch.ones(seg_len, start, dtype=torch.bool, device=query.device),
                        torch.tril(torch.ones(seg_len, seg_len, dtype=torch.bool, device=query.device)),
                    ], dim=1)[None, None]
                if key_valid is not None:
                    seg_key_valid = key_valid[:, None, None, :end]
                    seg_mask = seg_key_valid if seg_mask is None else (seg_mask & seg_key_valid)
                outputs.append(dispatch_attention_fn(
                    query[:, start:end], key[:, :end], value[:, :end], attn_mask=seg_mask,
                    dropout_p=0.0, backend=None, parallel_config=self._parallel_config,
                ))
            outputs.append(dispatch_attention_fn(
                query[:, prefix_len:], key, value,
                attn_mask=None if key_valid is None else key_valid[:, None, None, :],
                dropout_p=0.0, backend=None, parallel_config=self._parallel_config,
            ))
            hidden_states = torch.cat(outputs, dim=1)
        hidden_states = hidden_states[:, :seq_len_q].flatten(2, 3).type_as(query)
        hidden_states = attn.to_out[0](hidden_states)
        return attn.to_out[1](hidden_states)


def fuse_sdnq_int8_blocks(tr: nn.Module) -> int:
    fused = 0
    proc = FusedQKVAttnProcessor()
    for blk in tr.transformer_blocks:
        mlp = blk.img_mlp
        if hasattr(mlp.gate_layer, "sdnq_dequantizer") and mlp.gate_layer.weight.dtype == torch.int8 and not mlp.gate_layer.sdnq_dequantizer.use_hadamard:
            blk.img_mlp = FusedSDNQInt8MLP(mlp)
            attn = blk.attn
            q, k, v = attn.to_q, attn.to_k, attn.to_v
            w_qkv = torch.cat([q.weight.data.t().contiguous(), k.weight.data.t().contiguous(), v.weight.data.t().contiguous()], dim=0).contiguous()
            s_qkv = torch.cat([q.scale.data, k.scale.data, v.scale.data], dim=-1).contiguous()
            if q.bias is not None:
                b_qkv = torch.cat([q.bias.data, k.bias.data, v.bias.data], dim=0).contiguous()
            else:
                b_qkv = None
            attn.w_qkv = nn.Parameter(w_qkv, requires_grad=False)
            attn.s_qkv = nn.Parameter(s_qkv, requires_grad=False)
            if b_qkv is not None:
                attn.b_qkv = nn.Parameter(b_qkv, requires_grad=False)
            else:
                attn.b_qkv = None
            del attn.to_q, attn.to_k, attn.to_v
            attn.set_processor(proc)
            fused += 1
    return fused


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["sdnq_int8", "sdnq_int8_had", "sdnq_int8_fused", "sdnq_fp8", "native_fp8"])
    ap.add_argument("--h", type=int, default=288)
    ap.add_argument("--w", type=int, default=192)
    ap.add_argument("--batches", default="1,4,8,16,32,48,64")
    ap.add_argument("--resident", type=int, default=-1, help="#blocks kept on GPU (-1 auto)")
    ap.add_argument("--reserve-gb", type=float, default=1.3)
    ap.add_argument("--ahead", type=int, default=2)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--attn", default=None)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--save-latent", action="store_true")
    a = ap.parse_args()

    model_map = {
        "sdnq_int8": "/home/dev/qwen_turbo/models/turbo_sdnq_int8",
        "sdnq_int8_fused": "/home/dev/qwen_turbo/models/turbo_sdnq_int8",
        "sdnq_int8_had": "/home/dev/qwen_turbo/models/turbo_sdnq_int8_had",
        "sdnq_fp8": "/home/dev/qwen_turbo/models/turbo_sdnq_fp8",
        "native_fp8": "/home/dev/qwen_turbo/models/turbo_sdnq_fp8",
    }
    model_dir = model_map[a.mode]
    tag = a.tag or f"{a.mode}_{a.w}x{a.h}_r{a.resident}_c{int(a.compile)}"

    dev, dt = torch.device("cuda"), torch.bfloat16
    c = torch.load("/home/dev/qwen/prompt_embeds.pt", map_location="cpu")

    pipe = QwenImage21Pipeline.from_pretrained(model_dir, text_encoder=None, vae=None, torch_dtype=dt)
    tr = pipe.transformer
    tr = apply_sdnq_options_to_model(tr, use_quantized_matmul=True)
    pipe.transformer = tr

    if a.mode == "native_fp8":
        n_rep = convert_sdnq_fp8_to_native_fp8(tr)
        print(f"Converted {n_rep} FP8 linear layers to NativeFP8Linear (torch._scaled_mm)", flush=True)
    elif a.mode == "sdnq_int8_fused":
        n_f = fuse_sdnq_int8_blocks(tr)
        print(f"Fused QKV + MLP gate+proj in {n_f} blocks", flush=True)

    blocks = list(tr.transformer_blocks)
    free, total = torch.cuda.mem_get_info()
    bb = block_bytes(blocks[0])
    tot_bytes = sum(block_bytes(b) for b in blocks)
    other = sum(t.numel() * t.element_size() for t in list(tr.parameters()) + list(tr.buffers())) - tot_bytes
    budget = free - other - a.reserve_gb * 2**30 - (a.ahead + 1) * bb
    R = a.resident if a.resident >= 0 else max(0, min(len(blocks), int(budget // bb)))
    print(f"[{tag}] blocks={len(blocks)} block={bb/2**20:.1f}MB total_tr={(tot_bytes+other)/2**30:.2f}GB free={free/2**30:.2f}GB -> resident={R}", flush=True)

    move_except(tr, blocks[R:], dev)
    st = Streamer(blocks[R:], dev, ahead=a.ahead) if R < len(blocks) else None
    print(f"gpu resident {torch.cuda.memory_allocated()/2**30:.2f}GB", flush=True)

    if a.attn:
        tr.set_attention_backend(a.attn)
    if a.compile:
        _dynamo.config.cache_size_limit = 128
        for b in blocks:
            b.forward = torch.compile(b.forward, dynamic=False)
    pipe.set_progress_bar_config(disable=True)
    tok = (a.h // 16) * (a.w // 16)

    stamps = []
    def cb(p, i, t, kw):
        torch.cuda.synchronize()
        stamps.append(time.perf_counter())
        return kw

    def run_once(b, sigmas, seed=42):
        e = c["emb"].to(dev).expand(b, -1, -1).contiguous()
        m = None if c["mask"] is None else c["mask"].to(dev).expand(b, -1).contiguous()
        g = torch.Generator("cpu").manual_seed(seed)
        stamps.clear()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        stamps.append(t0)
        out = pipe(
            prompt_embeds=e,
            prompt_embeds_mask=m,
            height=a.h,
            width=a.w,
            num_inference_steps=len(sigmas),
            sigmas=sigmas,
            true_cfg_scale=1.0,
            use_kv_cache=True,
            generator=g,
            output_type="latent",
            callback_on_step_end=cb,
        ).images
        torch.cuda.synchronize()
        return out

    os.makedirs("/home/dev/qwen_turbo/results", exist_ok=True)
    res = []
    with torch.no_grad():
        print(f"[{a.w}x{a.h}] {tok} tok/img, text={c['emb'].shape[1]}, sigmas=8-step Turbo, compile={a.compile}, attn={a.attn}", flush=True)
        for b in [int(x) for x in a.batches.split(",")]:
            try:
                run_once(b, TURBO_SIGMAS[:3], seed=0)
                run_once(b, TURBO_SIGMAS[:3], seed=1)
                torch.cuda.reset_peak_memory_stats()

                pre_list, dec_list, tot_list = [], [], []
                out = None
                for rep in range(a.repeats):
                    out = run_once(b, TURBO_SIGMAS, seed=42 + rep)
                    d = [stamps[i + 1] - stamps[i] for i in range(len(stamps) - 1)]
                    assert len(d) == 8, f"Expected 8 steps, got {len(d)}"
                    pre_list.append(d[0])
                    dec_list.append(sum(d[1:]) / 7.0)
                    tot_list.append(sum(d))

                pre = sum(pre_list) / len(pre_list)
                dec = sum(dec_list) / len(dec_list)
                tot = sum(tot_list) / len(tot_list)
                s_per_lat = tot / b
                r = dict(
                    batch=b,
                    s_per_latent=round(s_per_lat, 4),
                    img_per_s=round(b / tot, 3),
                    prefill_s=round(pre, 4),
                    cached_step_s=round(dec, 4),
                    total_s=round(tot, 4),
                    tok_per_s=round(b * tok / dec),
                    peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    finite=bool(torch.isfinite(out).all().item()),
                    lat_mean=round(float(out.float().mean().item()), 4),
                    lat_std=round(float(out.float().std().item()), 4),
                )
                print(json.dumps(r), flush=True)
                res.append(r)
                if a.save_latent and b == int(a.batches.split(",")[0]):
                    torch.save(out[:1].float().cpu(), f"/home/dev/qwen_turbo/results/lat_{tag}.pt")
            except torch.OutOfMemoryError:
                print(f"batch {b}: OOM", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
                break

    if res:
        best = min(res, key=lambda r: r["s_per_latent"])
        print("BEST", json.dumps(best), flush=True)
        out_path = f"/home/dev/qwen_turbo/results/res_{tag}.json"
        json.dump(dict(args=vars(a), resident=R, res=res), open(out_path, "w"), indent=2)


if __name__ == "__main__":
    main()