#!/usr/bin/env python3
# sushi-test: tier=tool
"""Oracle for the Step-5-Preview (`step5_vl`) port: runs upstream `<release>/inference/model.py`
(`Step5ForConditionalGeneration` + `Step5VisionEncoder`) on CPU over a tiny random model written
in the release's exact tensor names and dtypes.

Upstream `inference/kernel.py` uses Triton CUDA kernels for the DSA indexer, CSA block-8 E4M3fn
region compression, per-group top-k metadata packing, and sparse GQA attention. On macOS CPU this
script stubs the `triton` module import and patches only those CUDA-only kernel entry points with
exact pure-PyTorch CPU drop-ins reproducing every rounding barrier (BF16 norm->RoPE barrier,
BF16->E4M3fn CSA summary quantization, E4M3fn indexer Q/K activation rounding, per-KV-group
independent top-k with ascending region-id tie-break, current-region append, and causal masking),
while executing the unmodified upstream `Step5ForConditionalGeneration`, `Step5Model`,
`Step5DecoderLayer`, `Step5Attention`, `Step5MoE`, `Step5MLP`, `Step5RMSNorm`, `Step5Cache`,
`DSALayerCache`, `Step5SparseIndexer`, `build_rope_cache`, `clamped_swiglu`, and
`Step5VisionEncoder` classes directly.

Usage:
  <venv: torch, transformers, safetensors, pillow>/bin/python -I tests/dump_step5_fixtures.py \\
      --release <Step-5-Preview checkout> --out <dir> [--geometry oracle|stq] [--vision] [--with-mtp]
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import sys
import types
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

PROMPT_LEN = 48  # 6 complete block-8 regions; pos 47 has 5 history regions > topk=4 (real eviction)
DECODE_STEPS = 8  # positions 48..55 fill pending[0..7] and trigger decode CSA summary for region 6
MM_PROMPT_LEN = 20  # 4 text + 6 <im_patch> (2 crops + 4 overview) + 10 text
MM_DECODE_STEPS = 4
SEED = 0


# ---- upstream import & CPU drop-ins for CUDA-only Triton kernels ---------------------------------


def _install_triton_stub() -> None:
    """Allow importing upstream `inference/kernel.py` on hosts without Triton/CUDA."""
    if "triton" in sys.modules:
        return
    triton = types.ModuleType("triton")
    triton.jit = lambda fn=None, **kw: (fn if fn is not None else (lambda f: f))
    triton.cdiv = lambda a, b: (a + b - 1) // b
    triton.next_power_of_2 = lambda n: 1 << (max(int(n) - 1, 0)).bit_length()
    tl = types.ModuleType("triton.language")
    tl.constexpr = lambda x=None: x
    extra = types.ModuleType("triton.language.extra")
    libdevice = types.ModuleType("triton.language.extra.libdevice")
    triton.language = tl
    tl.extra = extra
    extra.libdevice = libdevice
    sys.modules["triton"] = triton
    sys.modules["triton.language"] = tl
    sys.modules["triton.language.extra"] = extra
    sys.modules["triton.language.extra.libdevice"] = libdevice


def _cpu_norm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
    weight_bias: float,
    subtract_mean: bool,
) -> torch.Tensor:
    """Exact CPU mirror of `kernel._indexer_norm_rope_kernel` (norm -> BF16 barrier -> NeoX RoPE)."""
    dtype = x.dtype
    tokens = x.shape[0]
    h = x.view(tokens, num_heads, head_dim).float()
    sum_sq = (h * h).sum(dim=-1, keepdim=True)
    if subtract_mean:
        mean = h.sum(dim=-1, keepdim=True) / head_dim
        var = sum_sq / head_dim - mean * mean
    else:
        mean = 0.0
        var = sum_sq / head_dim
    rstd = torch.rsqrt(var + eps)
    w = weight.float().view(1, 1, head_dim) + weight_bias
    normed = (h - mean) * rstd * w
    if bias is not None:
        normed = normed + bias.float().view(1, 1, head_dim)
    # BF16 barrier between normalization and RoPE (kernel.py:137,157,168).
    normed = normed.to(dtype)

    pos = positions.long()
    c = cos[pos].unsqueeze(1).float()
    s = sin[pos].unsqueeze(1).float()
    real = normed[..., :rotary_dim].float()
    imag = normed[..., rotary_dim : 2 * rotary_dim].float()
    rot0 = (real * c - imag * s).to(dtype)
    rot1 = (real * s + imag * c).to(dtype)
    out = torch.cat((rot0, rot1, normed[..., 2 * rotary_dim :]), dim=-1)
    return out.reshape(tokens, num_heads * head_dim).contiguous()


def cpu_indexer_norm_rope(
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    index_z: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    *,
    head_dim: int,
    num_q_heads: int,
    num_k_heads: int,
    rotary_dim: int,
    eps: float = 1e-6,
    q_norm_weight_bias: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        _cpu_norm_rope(
            index_q, q_norm_weight, None, cos, sin, positions,
            num_heads=num_q_heads, head_dim=head_dim, rotary_dim=rotary_dim,
            eps=eps, weight_bias=q_norm_weight_bias, subtract_mean=False,
        ),
        _cpu_norm_rope(
            index_k, k_norm_weight, k_norm_bias, cos, sin, positions,
            num_heads=num_k_heads, head_dim=head_dim, rotary_dim=rotary_dim,
            eps=eps, weight_bias=0.0, subtract_mean=True,
        ),
        index_z.contiguous(),
    )


def cpu_csa_compress_regions(
    index_k: torch.Tensor,
    index_z: torch.Tensor,
    token_start: torch.Tensor,
    token_count: torch.Tensor,
    *,
    region_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU mirror of `kernel._csa_compress_regions_kernel` (scalar max shift, BF16->E4M3fn)."""
    regions = int(token_start.numel())
    _, heads, proxy_dim = index_k.shape
    summary = torch.zeros((regions, heads, proxy_dim), device=index_k.device, dtype=torch.float32)
    mean = torch.zeros((regions, heads, proxy_dim), device=index_k.device, dtype=torch.float8_e4m3fn)
    starts = token_start.tolist()
    counts = token_count.tolist()
    for r in range(regions):
        c = int(counts[r])
        if c <= 0:
            continue
        s = int(starts[r])
        for h in range(heads):
            logits = index_z[s : s + c, h, :].float()
            values = index_k[s : s + c, h, :].float()
            shift = logits.max()
            weights = torch.exp(logits - shift)
            denom = weights.sum(dim=0)
            numer = (weights * values).sum(dim=0)
            res = torch.where(denom > 0.0, numer / denom.clamp_min(1e-20), torch.zeros_like(denom))
            summary[r, h] = res
            mean[r, h] = res.to(torch.bfloat16).to(torch.float8_e4m3fn)
    return summary, mean


def cpu_indexer_logits(
    index_q: torch.Tensor,
    weights: torch.Tensor,
    index_k: torch.Tensor,
    *,
    block_q: int = 64,
    block_k: int = 128,
) -> torch.Tensor:
    """Exact CPU mirror of `kernel.indexer_logits` (E4M3fn->BF16 rounded Q/K, per-head ReLU * w)."""
    if index_k.shape[1] != 1:
        raise ValueError(f"indexer keys are MQA; expected 1 head, got {index_k.shape[1]}")
    seq_q, groups, heads_per_group, _ = index_q.shape
    seq_k = index_k.shape[0]
    quantized_q = index_q.to(torch.float8_e4m3fn).to(torch.bfloat16).float()
    quantized_k = index_k.to(torch.float8_e4m3fn).to(torch.bfloat16).float()
    k_mat = quantized_k[:, 0, :].transpose(0, 1)
    out = torch.zeros((groups * seq_q, seq_k), device=index_q.device, dtype=torch.float32)
    for g in range(groups):
        acc = torch.zeros((seq_q, seq_k), device=index_q.device, dtype=torch.float32)
        for h in range(heads_per_group):
            scores = quantized_q[:, g, h, :] @ k_mat
            w = weights[:, g, h].float().unsqueeze(1)
            acc = acc + torch.clamp(scores, min=0.0) * w
        out[g * seq_q : (g + 1) * seq_q] = acc
    return out


def _select_topk_ascending(row_scores: torch.Tensor, visible: int, topk: int) -> list[int]:
    if visible <= 0:
        return []
    budget = min(topk, visible)
    vals = row_scores[:visible].tolist()
    ranked = sorted(range(visible), key=lambda r: (-vals[r], r))
    return sorted(ranked[:budget])


def cpu_prefill_sparse_meta(
    logits: torch.Tensor,
    q_positions: torch.Tensor,
    block_table: torch.Tensor,
    request_indices: torch.Tensor | None = None,
    *,
    topk: int,
    region_size: int = 8,
    regions_per_page: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU mirror of `kernel.prefill_sparse_meta` (top-k history + current region append)."""
    rows, seq_regions = logits.shape
    if request_indices is None:
        request_indices = torch.zeros((rows,), device=logits.device, dtype=torch.int32)
    packed = torch.full((rows, int(topk) + 1), -1, device=logits.device, dtype=torch.int32)
    counts = torch.empty((rows,), device=logits.device, dtype=torch.int32)
    shared = block_table.shape[0] == 1
    for row in range(rows):
        q_pos = int(q_positions[row])
        req = 0 if shared else int(request_indices[row])
        cur_reg = max(q_pos // region_size, 0)
        visible = min(cur_reg, seq_regions)
        chosen = _select_topk_ascending(logits[row], visible, int(topk))
        for idx, reg in enumerate(chosen):
            page = int(block_table[req, reg // regions_per_page])
            if page >= 0:
                phys = page * regions_per_page + reg % regions_per_page
                valid = max(0, min(q_pos + 1 - reg * region_size, region_size))
                packed[row, idx] = phys | (valid << 24)
        hist_count = min(cur_reg, int(topk))
        cur_page = int(block_table[req, cur_reg // regions_per_page])
        if cur_page >= 0:
            phys = cur_page * regions_per_page + cur_reg % regions_per_page
            valid = max(0, min(q_pos + 1 - cur_reg * region_size, region_size))
            packed[row, hist_count] = phys | (valid << 24)
        counts[row] = hist_count + 1
    return packed, counts


def cpu_decode_sparse_meta(
    logits: torch.Tensor,
    kv_seqlens: torch.Tensor,
    block_table: torch.Tensor,
    request_indices: torch.Tensor | None = None,
    *,
    topk: int,
    region_size: int = 8,
    regions_per_page: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU mirror of `kernel.decode_sparse_meta` (top-k history + current region append)."""
    rows, seq_regions = logits.shape
    num_reqs = int(kv_seqlens.shape[0])
    if request_indices is None:
        request_indices = torch.arange(num_reqs, device=logits.device, dtype=torch.int32).repeat(rows // num_reqs)
    packed = torch.zeros((rows, int(topk) + 1), device=logits.device, dtype=torch.int64)
    counts = torch.empty((rows,), device=logits.device, dtype=torch.int32)
    shared = block_table.shape[0] == 1
    for row in range(rows):
        req = int(request_indices[row])
        trow = 0 if shared else req
        kv_seqlen = int(kv_seqlens[req])
        valid_regions = (kv_seqlen + region_size - 1) // region_size
        hist_len = max(kv_seqlen - 1, 0) // region_size
        chosen = _select_topk_ascending(logits[row], min(hist_len, seq_regions), int(topk))
        words = []
        for reg in chosen:
            if 0 <= reg < valid_regions:
                page = int(block_table[trow, reg // regions_per_page])
                if page >= 0:
                    phys = page * regions_per_page + reg % regions_per_page
                    words.append((reg * region_size) | (phys << 32))
        words.sort()
        for idx, word in enumerate(words):
            packed[row, idx] = word
        count = len(words)
        cur_reg = max((kv_seqlen - 1) // region_size, 0)
        cur_page = int(block_table[trow, cur_reg // regions_per_page])
        cur_live = cur_reg < valid_regions and cur_page >= 0
        if cur_live:
            cur_phys = cur_page * regions_per_page + cur_reg % regions_per_page
            packed[row, count] = (cur_reg * region_size) | (cur_phys << 32)
        counts[row] = count + (1 if cur_live else 0)
    return packed, counts


def cpu_sparse_attention_prefill(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    packed_regions: torch.Tensor,
    region_counts: torch.Tensor,
    *,
    num_kv_groups: int,
    region_size: int = 8,
    softmax_scale: float | None = None,
    block_regions: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    total_q, num_heads, head_dim = query.shape
    hpg = num_heads // num_kv_groups
    scale = softmax_scale if softmax_scale is not None else head_dim**-0.5
    out = torch.zeros_like(query)
    lse = torch.full((total_q, num_heads), float("-inf"), device=query.device, dtype=torch.float32)
    for g in range(num_kv_groups):
        for q_idx in range(total_q):
            row = g * total_q + q_idx
            cnt = int(region_counts[row])
            toks = []
            for slot in range(cnt):
                meta = int(packed_regions[row, slot])
                if meta < 0:
                    continue
                valid = meta >> 24
                if valid <= 0:
                    continue
                phys = meta & ((1 << 24) - 1)
                base = phys * region_size
                toks.extend(range(base, base + valid))
            if not toks:
                continue
            idx_t = torch.tensor(toks, device=query.device, dtype=torch.long)
            qg = query[q_idx, g * hpg : (g + 1) * hpg].float()
            kg = key_cache[idx_t, g].float()
            vg = value_cache[idx_t, g].float()
            scores = (qg @ kg.T) * scale
            row_max = scores.max(dim=-1, keepdim=True).values
            probs = torch.exp(scores - row_max)
            denom = probs.sum(dim=-1, keepdim=True)
            res = (probs @ vg) / denom
            out[q_idx, g * hpg : (g + 1) * hpg] = res.to(query.dtype)
            lse[q_idx, g * hpg : (g + 1) * hpg] = (row_max + torch.log(denom)).squeeze(-1)
    return out, lse


def cpu_sparse_attention_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    packed_regions: torch.Tensor,
    region_counts: torch.Tensor,
    kv_seqlens: torch.Tensor,
    *,
    num_kv_groups: int,
    region_size: int = 8,
    softmax_scale: float | None = None,
    num_splits: int = 1,
    block_regions: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    if num_splits != 1:
        raise ValueError(f"CPU oracle only supports num_splits=1, got {num_splits}")
    num_reqs, num_heads, head_dim = query.shape
    hpg = num_heads // num_kv_groups
    scale = softmax_scale if softmax_scale is not None else head_dim**-0.5
    out = torch.zeros_like(query)
    lse = torch.full((num_reqs, num_heads), float("-inf"), device=query.device, dtype=torch.float32)
    for g in range(num_kv_groups):
        for req in range(num_reqs):
            row = g * num_reqs + req
            cnt = int(region_counts[row])
            kv_len = int(kv_seqlens[req])
            toks = []
            for slot in range(cnt):
                meta = int(packed_regions[row, slot])
                phys = (meta >> 32) & 0xFFFFFFFF
                start_tok = meta & 0xFFFFFFFF
                valid = max(0, min(kv_len - start_tok, region_size))
                if valid <= 0:
                    continue
                base = phys * region_size
                toks.extend(range(base, base + valid))
            if not toks:
                continue
            idx_t = torch.tensor(toks, device=query.device, dtype=torch.long)
            qg = query[req, g * hpg : (g + 1) * hpg].float()
            kg = key_cache[idx_t, g].float()
            vg = value_cache[idx_t, g].float()
            scores = (qg @ kg.T) * scale
            row_max = scores.max(dim=-1, keepdim=True).values
            probs = torch.exp(scores - row_max)
            denom = probs.sum(dim=-1, keepdim=True)
            res = (probs @ vg) / denom
            out[req, g * hpg : (g + 1) * hpg] = res.to(query.dtype)
            lse[req, g * hpg : (g + 1) * hpg] = (row_max + torch.log(denom)).squeeze(-1)
    return out, lse


def _cpu_fp32_sdpa_wrapper(orig_sdpa):
    """Run CPU BF16 SDPA in FP32 and cast back, matching H200 CUDA FlashAttention/cuDNN SDPA.

    PyTorch's CPU math SDPA keeps QK^T, softmax, and PV in BF16 (7-bit mantissa), introducing
    ~2.8e-3 L2 drift per sliding-attention layer versus both CUDA FlashAttention and Metal FP32
    online softmax.
    """
    def _cpu_fp32_sdpa(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: float | None = None,
        enable_gqa: bool = False,
    ) -> torch.Tensor:
        if query.device.type == "cpu" and query.dtype == torch.bfloat16:
            mask = attn_mask.float() if (attn_mask is not None and attn_mask.is_floating_point()) else attn_mask
            return orig_sdpa(
                query.float(),
                key.float(),
                value.float(),
                attn_mask=mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
            ).to(query.dtype)
        return orig_sdpa(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

    _cpu_fp32_sdpa._step5_fp32_cpu = True  # type: ignore[attr-defined]
    return _cpu_fp32_sdpa


def load_upstream(release: Path):
    """Import `<release>/inference/{kernel,model,vision_encoder}.py` and patch CUDA kernels for CPU."""
    # Pre-import transformers before temporarily stubbing `triton`, so torch._dynamo sees the real environment.
    from transformers.modeling_utils import PreTrainedModel  # noqa: F401

    if not getattr(torch.nn.functional.scaled_dot_product_attention, "_step5_fp32_cpu", False):
        torch.nn.functional.scaled_dot_product_attention = _cpu_fp32_sdpa_wrapper(
            torch.nn.functional.scaled_dot_product_attention
        )

    inf_dir = str(release / "inference")
    if inf_dir not in sys.path:
        sys.path.insert(0, inf_dir)
    stubbed = "triton" not in sys.modules
    if stubbed:
        _install_triton_stub()
    try:
        import kernel as kmod
    finally:
        if stubbed:
            for mod_name in ("triton", "triton.language", "triton.language.extra", "triton.language.extra.libdevice"):
                sys.modules.pop(mod_name, None)
    import model as mmod
    import vision_encoder as vmod

    kmod.indexer_norm_rope = cpu_indexer_norm_rope
    kmod.csa_compress_regions = cpu_csa_compress_regions
    kmod.indexer_logits = cpu_indexer_logits
    kmod.prefill_sparse_meta = cpu_prefill_sparse_meta
    kmod.decode_sparse_meta = cpu_decode_sparse_meta
    kmod.sparse_attention_prefill = cpu_sparse_attention_prefill
    kmod.sparse_attention_decode = cpu_sparse_attention_decode
    mmod.sparse_attention_prefill = cpu_sparse_attention_prefill
    mmod.sparse_attention_decode = cpu_sparse_attention_decode
    return mmod, kmod, vmod


# ---- tiny geometries & release-dtype validation --------------------------------------------------


def tiny_config(release: dict, geometry: str = "oracle", *, with_mtp: bool = False) -> dict:
    c = copy.deepcopy(release)
    n = 8
    n_mtp = 3 if with_mtp else 0
    kinds = [
        "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
        "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
    ]
    all_kinds = kinds + ["sliding_attention"] * n_mtp
    moe_layers = [3, 4, 5, 6]  # dense prefix 0..2, trailing dense layer 7
    t = c["text_config"]
    t.update(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=n,
        num_nextn_predict_layers=n_mtp,
        vocab_size=256,
        num_attention_heads=16,
        num_attention_groups=4,
        num_sliding_attention_heads=16,
        head_dim=192,
        head_dim_full_attention=192,
        head_dim_sliding_attention=192,
        num_attention_groups_full_attention=4,
        num_attention_groups_sliding_attention=4,
        layer_types=all_kinds,
        rope_theta=[10000000.0 if k == "full_attention" else 10000.0 for k in all_kinds],
        partial_rotary_factors=[1.0 / 3.0 if k == "full_attention" else 1.0 for k in all_kinds],
        sliding_window=8,
        max_seq_len=2048,
        max_position_embeddings=2048,
        moe_num_experts=8,
        moe_top_k=2,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        share_expert_dim=64,
        moe_layer_list=moe_layers,
        moe_layers_enum=",".join(str(i) for i in moe_layers),
        swiglu_limits=[7.0] * (n + n_mtp),
        swiglu_limits_shared=[7.0] * (n + n_mtp),
    )
    t["attention_other_setting"] = {
        "attention_type": "sliding_attention",
        "num_attention_heads": 16,
        "num_attention_groups": 4,
        "head_dim": 192,
        "true_head_dim": 192,
    }
    t["rope_scaling"]["original_max_position_embeddings"] = 2048
    t["sparse_config"].update(
        enabled=True,
        proxy_dim=64,
        sparse_indexer_rope_dim=32,
        sparse_indexer_num_heads=16,
        sparse_indexer_num_k_heads=1,
        num_provider_groups=4,
        region_block_size=8,
        topk=4,
    )
    c["vision_config"].update(
        width=192,
        layers=2,
        heads=2,
        mlp_ratio=2.0,
        patch_size=14,
        image_size=112,
        ls_init_value=0.1,
        hidden_act="quick_gelu",
    )
    c["image_token_id"] = 250
    c["image_token_len"] = 4  # 112/14 = 8 -> 8x8 -> 4x4 -> 2x2 = 4 overview tokens
    c["patch_token_len"] = 1  # 56/14 = 4 -> 4x4 -> 2x2 -> 1x1 = 1 token per crop

    if geometry == "stq":
        t.update(
            hidden_size=256,
            intermediate_size=512,
            moe_intermediate_size=128,
            share_expert_dim=128,
            vocab_size=512,
        )
        t["sparse_config"]["proxy_dim"] = 128
        c["image_token_id"] = 500
    return c


def pattern(name: str) -> str:
    return re.sub(r"\.\d+(?=\.|$)", ".N", name)


def release_dtypes() -> dict[str, str]:
    out = {}
    lst = Path(__file__).resolve().parents[1] / "src/step5/fixtures/step5_tensors.txt"
    for line in lst.read_text().splitlines():
        name, dtype, _ = line.split()
        out[pattern(name)] = dtype
    return out


def verify_and_save_checkpoint(
    model,
    cfg_dict: dict,
    rel: Path,
    out: Path,
    geometry: str,
    extra_state: dict[str, torch.Tensor] | None = None,
) -> int:
    """Save weights in exact release tensor names & dtypes, write index + config + tokenizer files."""
    want = release_dtypes()
    dt_map = {"BF16": torch.bfloat16, "F32": torch.float32}
    raw_items = list(model.state_dict().items())
    if extra_state:
        raw_items.extend(extra_state.items())
    state = {}
    for name, tensor in sorted(raw_items):
        pat = pattern(name)
        if pat not in want:
            sys.exit(f"release ships no tensor like {name}")
        want_dt = dt_map[want[pat]]
        if tensor.dtype != want_dt:
            sys.exit(f"{name}: model dtype {tensor.dtype} != release {want[pat]}")
        state[name] = tensor.detach().clone().contiguous()

    if geometry == "stq":
        # Every trellis-quantizable linear must be % 128 == 0 on both out and in dimensions.
        skip = (
            ".g_proj.", ".moe.gate.", ".sparse_indexer_w.", "vision_model.conv1.",
            "vision_model.vit_downsampler", "vision_model.transformer.",
        )
        for name, t in state.items():
            if t.ndim in (2, 3) and name.endswith(".weight") and not any(s in name for s in skip):
                out_dim, in_dim = t.shape[-2], t.shape[-1]
                if out_dim % 128 != 0 or in_dim % 128 != 0:
                    sys.exit(f"STQ geometry violation: {name} shape {tuple(t.shape)} not divisible by 128")

    save_file(state, str(out / "model.safetensors"), metadata={"format": "pt"})
    total = sum(t.numel() * t.element_size() for t in state.values())
    index = {"metadata": {"total_size": total}, "weight_map": {k: "model.safetensors" for k in sorted(state)}}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=1) + "\n")
    (out / "config.json").write_text(json.dumps(cfg_dict, indent=1) + "\n")
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"):
        shutil.copy(rel / f, out / f)
    return len(state)


def randomize(model, g: torch.Generator) -> None:
    """Scale weights so every mechanism is active, residual stays bounded, and SwiGLU hits the 7.0 clamp."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            shape = p.shape
            if name == "model.embed_tokens.weight":
                v = torch.randn(shape, generator=g) * 0.5
            elif name == "lm_head.weight":
                v = torch.randn(shape, generator=g) * (2.0 / shape[-1] ** 0.5)
            elif name.endswith("sparse_indexer_k_norm.weight"):
                # Standard LayerNorm weight centered at 1.0 (NOT zero-centered!).
                v = 1.0 + torch.randn(shape, generator=g) * 0.15
            elif name.endswith("sparse_indexer_k_norm.bias"):
                v = torch.randn(shape, generator=g) * 0.25
            elif name.endswith(("_norm.weight", "layernorm.weight")) or name == "model.norm.weight":
                # Step5RMSNorm weight is zero-centered (applied as 1.0 + w).
                v = torch.randn(shape, generator=g) * 0.15
            elif name.endswith("moe.router_bias"):
                v = torch.randn(shape, generator=g) * 0.25
            elif name.endswith(("moe.gate.weight", "g_proj.weight", "sparse_indexer_z.weight", "sparse_indexer_w.weight")):
                v = torch.randn(shape, generator=g) * (1.5 / shape[-1] ** 0.5)
            elif name.endswith(("o_proj.weight",)):
                v = torch.randn(shape, generator=g) * (0.5 / shape[-1] ** 0.5)
            elif name.endswith(("mlp.gate_proj.weight", "mlp.up_proj.weight", "moe.gate_proj.weight",
                                "moe.up_proj.weight", "share_expert.gate_proj.weight", "share_expert.up_proj.weight")):
                # Pre-activations at std ~3.2 reliably trigger silu(gate) > 7.0 and |up| > 7.0.
                v = torch.randn(shape, generator=g) * (3.2 / shape[-1] ** 0.5)
            elif name.endswith(("mlp.down_proj.weight", "moe.down_proj.weight", "share_expert.down_proj.weight")):
                v = torch.randn(shape, generator=g) * (0.15 / shape[-1] ** 0.5)
            elif name.startswith("vision_model.") or name.startswith("vit_large_projector."):
                if name.endswith((".ln_pre.weight", ".ln_1.weight", ".ln_2.weight")):
                    v = 1.0 + torch.randn(shape, generator=g) * 0.15
                elif name.endswith((".bias", "in_proj_bias")):
                    v = torch.randn(shape, generator=g) * 0.1
                elif name.endswith(".gamma"):
                    v = 0.1 + torch.randn(shape, generator=g) * 0.05
                elif name.endswith("positional_embedding"):
                    v = torch.randn(shape, generator=g) * 0.5
                elif name.endswith("c_fc.weight"):
                    v = torch.randn(shape, generator=g) * (1.5 / shape[-1] ** 0.5)
                else:
                    fan_in = 1
                    for d in shape[1:]:
                        fan_in *= d
                    v = torch.randn(shape, generator=g) / (fan_in ** 0.5)
            else:
                v = torch.randn(shape, generator=g) / (shape[-1] ** 0.5)
            p.copy_(v.to(p.dtype))
        # Keep ssmax_s zero as in the release checkpoint.
        for name, b in model.named_buffers():
            if name.endswith("ssmax_s"):
                b.zero_()


# ---- oracle execution, captures & margin checks --------------------------------------------------


def make_prompt_ids(g: torch.Generator, vocab_size: int, image_token_id: int) -> torch.Tensor:
    ids = torch.randint(3, min(vocab_size, image_token_id), (PROMPT_LEN,), generator=g, dtype=torch.long)
    ids[0] = 0  # bos_token_id
    ids[20:24] = ids[4:8]  # repeated span to exercise attention & DSA scoring
    return ids


def run_text_oracle(
    mmod,
    kmod,
    model,
    prompt: torch.Tensor,
    decode_steps: int,
    *,
    check_margins: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """Run prefill + greedy decode on CPU, capturing intermediates, clamp hits, and boundary margins."""
    device = torch.device("cpu")
    cfg = model.config.text_config
    num_layers = cfg.num_hidden_layers
    groups = cfg.num_attention_groups
    topk = cfg.sparse_config.topk
    reg_size = cfg.sparse_config.region_block_size

    out: dict[str, torch.Tensor] = {}
    clamp_stats = {
        "dense_gate_hits": 0, "dense_up_hits": 0,
        "routed_gate_hits": 0, "routed_up_hits": 0,
        "shared_gate_hits": 0, "shared_up_hits": 0,
    }
    margin_issues: list[str] = []
    phase = {"is_decode": False, "step": -1}
    decode_layer_outs: dict[int, list[torch.Tensor]] = {i: [] for i in range(num_layers)}
    decode_topk: dict[int, list[torch.Tensor]] = {
        i: [] for i in range(num_layers) if cfg.is_sparse_layer(i)
    }

    # Track post-SiLU clamp hits separately across dense, routed, and shared MLPs.
    orig_clamped = mmod.clamped_swiglu
    active_mlp_kind = {"kind": None}

    def tracked_swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
        if not phase["is_decode"] and active_mlp_kind["kind"] is not None:
            k = active_mlp_kind["kind"]
            clamp_stats[f"{k}_gate_hits"] += int((torch.nn.functional.silu(gate.float()) > limit).sum().item())
            clamp_stats[f"{k}_up_hits"] += int((up.float().abs() > limit).sum().item())
        return orig_clamped(gate, up, limit)

    mmod.clamped_swiglu = tracked_swiglu

    # Wrap score_regions & metadata to capture DSA top-k selections and verify boundary margins.
    orig_score_regions = kmod.score_regions
    orig_prefill_meta = kmod.prefill_metadata
    orig_decode_meta = kmod.decode_metadata
    last_scores = {}

    def tracked_score_regions(indexer, cache, index_q, weights, seq_lens, past_lens):
        sc = orig_score_regions(indexer, cache, index_q, weights, seq_lens, past_lens)
        last_scores["logits"] = sc
        last_scores["layer"] = indexer.owner.layer_idx
        return sc

    def tracked_prefill_meta(indexer, cache, index_q, weights, seq_lens, past_lens):
        packed, counts = orig_prefill_meta(indexer, cache, index_q, weights, seq_lens, past_lens)
        li = indexer.owner.layer_idx
        seq_len = int(seq_lens[0])
        # Unpack logical region IDs (identity block_table -> physical == logical).
        reg_ids = torch.where(packed >= 0, packed & ((1 << 24) - 1), torch.full_like(packed, -1))
        out[f"layer_{li}_topk_regions"] = reg_ids.view(groups, seq_len, topk + 1).to(torch.int32).clone()
        if check_margins:
            sc = last_scores["logits"]
            for g in range(groups):
                for q in range(seq_len):
                    vis = q // reg_size
                    if vis > topk:
                        vals = torch.sort(sc[g * seq_len + q, :vis], descending=True).values
                        gap = float(vals[topk - 1] - vals[topk])
                        if gap <= 5e-3:
                            margin_issues.append(f"prefill dsa l{li} g{g} q{q} gap={gap:.3e}")
        return packed, counts

    def tracked_decode_meta(indexer, cache, index_q, weights):
        packed, counts = orig_decode_meta(indexer, cache, index_q, weights)
        li = indexer.owner.layer_idx
        reg_ids = torch.full((groups, topk + 1), -1, dtype=torch.int32)
        for g in range(groups):
            cnt = int(counts[g])
            for slot in range(cnt):
                word = int(packed[g, slot])
                reg_ids[g, slot] = (word & 0xFFFFFFFF) // reg_size
        decode_topk[li].append(reg_ids)
        if check_margins:
            sc = last_scores["logits"]
            vis = max(int(cache.lengths[0]) - 1, 0) // reg_size
            if vis > topk:
                for g in range(groups):
                    vals = torch.sort(sc[g, :vis], descending=True).values
                    gap = float(vals[topk - 1] - vals[topk])
                    if gap <= 5e-3:
                        margin_issues.append(f"decode step{phase['step']} dsa l{li} g{g} gap={gap:.3e}")
        return packed, counts

    kmod.score_regions = tracked_score_regions
    kmod.prefill_metadata = tracked_prefill_meta
    kmod.decode_metadata = tracked_decode_meta
    mmod.prefill_metadata = tracked_prefill_meta
    mmod.decode_metadata = tracked_decode_meta

    handles = []
    wrapped_methods = []

    def wrap_method(obj, attr, fn):
        orig = getattr(obj, attr)
        setattr(obj, attr, fn(orig))
        wrapped_methods.append((obj, attr, orig))

    for i, layer in enumerate(model.model.layers):
        def make_layer_hook(li):
            def hook(_m, _a, o):
                if not phase["is_decode"]:
                    out[f"layer_{li}_out"] = o.detach().float().clone()
                else:
                    decode_layer_outs[li].append(o.detach().float().clone()[0])
            return hook

        def make_attn_hook(li):
            def hook(_m, _a, o):
                if not phase["is_decode"]:
                    out[f"layer_{li}_attn_out"] = o.detach().float().clone()
            return hook

        handles.append(layer.register_forward_hook(make_layer_hook(i)))
        handles.append(layer.self_attn.register_forward_hook(make_attn_hook(i)))

        def make_ff_wrap(li):
            def factory(orig):
                def wrapped(h):
                    if layer.moe is None:
                        active_mlp_kind["kind"] = "dense"
                        res = orig(h)
                        active_mlp_kind["kind"] = None
                    else:
                        res = orig(h)
                    if not phase["is_decode"]:
                        out[f"layer_{li}_mlp_out"] = res.detach().float().clone()
                    return res
                return wrapped
            return factory

        wrap_method(layer, "_feed_forward", make_ff_wrap(i))

        if layer.moe is not None:
            def make_moe_wrap():
                def factory(orig):
                    def wrapped(h):
                        active_mlp_kind["kind"] = "routed"
                        try:
                            return orig(h)
                        finally:
                            active_mlp_kind["kind"] = None
                    return wrapped
                return factory

            def make_shared_wrap():
                def factory(orig):
                    def wrapped(h):
                        active_mlp_kind["kind"] = "shared"
                        try:
                            return orig(h)
                        finally:
                            active_mlp_kind["kind"] = None
                    return wrapped
                return factory

            def make_route_wrap(li, moe_mod):
                def factory(orig):
                    def wrapped(h):
                        weights, ids = orig(h)
                        if not phase["is_decode"]:
                            out[f"layer_{li}_router_ids"] = ids.detach().to(torch.int32).clone()
                            out[f"layer_{li}_router_weights"] = weights.detach().float().clone()
                        if check_margins:
                            logits = torch.nn.functional.linear(h.float(), moe_mod.gate.weight.float())
                            scores = torch.sigmoid(logits) + moe_mod.router_bias.view(1, -1)
                            vals = torch.sort(scores, dim=-1, descending=True).values
                            k = moe_mod.top_k
                            min_gap = float((vals[:, k - 1] - vals[:, k]).min().item())
                            if min_gap <= 1e-3:
                                margin_issues.append(f"moe l{li} step={phase['step']} gap={min_gap:.3e}")
                        return weights, ids
                    return wrapped
                return factory

            wrap_method(layer.moe, "forward", make_moe_wrap())
            wrap_method(layer.share_expert, "forward", make_shared_wrap())
            wrap_method(layer.moe, "route", make_route_wrap(i, layer.moe))

    try:
        with torch.no_grad():
            cache = model.allocate_cache(batch=1, max_tokens=int(prompt.numel()) + decode_steps, device=device)
            seq_lens = torch.tensor([int(prompt.numel())], dtype=torch.int32, device=device)
            prefill = model(prompt, cache, seq_lens, is_decode=False, return_all_logits=True)
            prefill_logits = prefill.logits.float().clone()
            out["ids"] = prompt.to(torch.int32).clone()
            out["prefill_logits"] = prefill_logits

            # Capture prefill DSA E4M3fn summaries (PROMPT_LEN // 8 complete regions).
            n_prefill_regions = int(prompt.numel()) // reg_size
            for li in range(num_layers):
                if cfg.is_sparse_layer(li):
                    s = cache.layers[li].summary[:n_prefill_regions].clone()
                    out[f"layer_{li}_summary_fp8"] = s.view(torch.uint8).contiguous()
                    out[f"layer_{li}_summary_f32"] = s.float().contiguous()

            # Greedy decode steps.
            decode_ids: list[int] = []
            decode_logits: list[torch.Tensor] = []
            last_logits = prefill_logits[-1]
            ones = torch.ones((1,), dtype=torch.int32, device=device)
            phase["is_decode"] = True
            for step in range(decode_steps):
                phase["step"] = step
                top2 = torch.topk(last_logits, 2)
                if check_margins and float(top2.values[0] - top2.values[1]) <= 0.12:
                    margin_issues.append(f"argmax step={step} gap={float(top2.values[0] - top2.values[1]):.3e}")
                nxt = int(top2.indices[0].item())
                decode_ids.append(nxt)
                step_out = model(
                    torch.tensor([nxt], dtype=torch.long, device=device),
                    cache,
                    ones,
                    is_decode=True,
                    return_all_logits=True,
                )
                step_logits = step_out.logits[0].float().clone()
                decode_logits.append(step_logits)
                last_logits = step_logits

            if decode_steps > 0:
                out["decode_ids"] = torch.tensor(decode_ids, dtype=torch.int32)
                out["decode_logits"] = torch.stack(decode_logits, dim=0)
                for li in range(num_layers):
                    out[f"decode_layer_{li}_out"] = torch.stack(decode_layer_outs[li], dim=0)
                n_total_regions = (int(prompt.numel()) + decode_steps) // reg_size
                for li in range(num_layers):
                    if cfg.is_sparse_layer(li):
                        out[f"decode_layer_{li}_topk_regions"] = torch.stack(decode_topk[li], dim=0)
                        s = cache.layers[li].summary[:n_total_regions].clone()
                        out[f"decode_layer_{li}_summary_fp8"] = s.view(torch.uint8).contiguous()
    finally:
        for h in handles:
            h.remove()
        for obj, attr, orig in wrapped_methods:
            setattr(obj, attr, orig)
        mmod.clamped_swiglu = orig_clamped
        kmod.score_regions = orig_score_regions
        kmod.prefill_metadata = orig_prefill_meta
        kmod.decode_metadata = orig_decode_meta
        mmod.prefill_metadata = orig_prefill_meta
        mmod.decode_metadata = orig_decode_meta

    return out, {**clamp_stats, "margin_issues": margin_issues}


def assert_mechanisms_discriminate(mmod, kmod, model, prompt: torch.Tensor, ref: dict[str, torch.Tensor]) -> None:
    """Prove the fixture exercises post-SiLU vs pre-SiLU clamping and MoE router_bias selection."""
    orig_clamped = mmod.clamped_swiglu

    def pre_silu_clamped(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
        return (torch.nn.functional.silu(gate.float().clamp(max=limit)) * up.float().clamp(-limit, limit)).to(gate.dtype)

    try:
        mmod.clamped_swiglu = pre_silu_clamped
        alt, _ = run_text_oracle(mmod, kmod, model, prompt, decode_steps=0, check_margins=False)
    finally:
        mmod.clamped_swiglu = orig_clamped
    clamp_delta = float((alt["prefill_logits"] - ref["prefill_logits"]).abs().max().item())
    if clamp_delta <= 0.0:
        sys.exit("post-SiLU vs pre-SiLU clamped_swiglu produced zero logit delta!")
    print(f"check post-SiLU vs pre-SiLU clamped_swiglu: max logit delta = {clamp_delta:.4e}")

    # Zeroing router_bias must change at least one routed expert choice.
    saved_bias = {}
    with torch.no_grad():
        for i, layer in enumerate(model.model.layers):
            if layer.moe is not None:
                saved_bias[i] = layer.moe.router_bias.clone()
                layer.moe.router_bias.zero_()
    try:
        alt_rb, _ = run_text_oracle(mmod, kmod, model, prompt, decode_steps=0, check_margins=False)
    finally:
        with torch.no_grad():
            for i, b in saved_bias.items():
                model.model.layers[i].moe.router_bias.copy_(b)
    flips = sum(
        int((alt_rb[f"layer_{i}_router_ids"] != ref[f"layer_{i}_router_ids"]).sum().item())
        for i in saved_bias
    )
    if flips == 0:
        sys.exit("zeroing moe.router_bias changed zero routed expert picks!")
    print(f"check moe.router_bias: zeroing flipped {flips} expert picks")


# ---- MTP-3 reference & oracle (matching vllm/models/step5/nvidia/mtp.py verbatim) ----------------


class Step5MtpLayerRef(torch.nn.Module):
    """Exact CPU reference of `Step5MultiTokenPredictorLayer` + `Step5MTPSharedHead`."""

    def __init__(self, mmod, tc, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.fp32_residual_connection = tc.fp32_residual_connection
        self.enorm = mmod.Step5RMSNorm(tc.hidden_size, eps=tc.rms_norm_eps)
        self.hnorm = mmod.Step5RMSNorm(tc.hidden_size, eps=tc.rms_norm_eps)
        self.eh_proj = torch.nn.Linear(tc.hidden_size * 2, tc.hidden_size, bias=False, dtype=torch.bfloat16)
        self.mtp_block = mmod.Step5DecoderLayer(tc, layer_idx, dtype=torch.bfloat16)
        self.shared_head_norm = mmod.Step5RMSNorm(tc.hidden_size, eps=tc.rms_norm_eps)
        self.shared_head_output = torch.nn.Linear(tc.hidden_size, tc.vocab_size, bias=False, dtype=torch.bfloat16)

    def prepare(self, tc, device: torch.device) -> None:
        self.mtp_block.self_attn.pack_qkv_()
        self.mtp_block.self_attn.build_rope(
            max_position=tc.max_position_embeddings,
            device=device,
            shared_cache={},
        )

    def forward(
        self,
        mmod,
        tc,
        inputs_embeds: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if self.fp32_residual_connection:
            inputs_embeds = inputs_embeds.to(torch.bfloat16)
            previous_hidden_states = previous_hidden_states.to(torch.bfloat16)
        eh_input = torch.cat(
            [self.enorm(inputs_embeds), self.hnorm(previous_hidden_states)], dim=-1
        )
        hidden_states = self.eh_proj(eh_input)
        if self.fp32_residual_connection:
            hidden_states = hidden_states.to(torch.float32)
        seq_len = int(positions.shape[0])
        cache = types.SimpleNamespace(
            layers={
                self.layer_idx: mmod.DenseLayerCache(
                    batch=1,
                    window=tc.sliding_window,
                    num_kv_groups=tc.num_attention_groups,
                    head_dim=tc.head_dim,
                    device=hidden_states.device,
                    dtype=torch.bfloat16,
                )
            }
        )
        seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=hidden_states.device)
        past_lens = torch.zeros((1,), dtype=torch.int32, device=hidden_states.device)
        return self.mtp_block(
            hidden_states, positions, cache, seq_lens, past_lens, is_decode=False
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.fp32_residual_connection:
            hidden_states = hidden_states.to(torch.bfloat16)
        return self.shared_head_output(self.shared_head_norm(hidden_states)).float()


class Step5MtpRef(torch.nn.Module):
    """Exact CPU reference of `Step5MultiTokenPredictor` (layers `num_hidden_layers..+num_nextn`)."""

    def __init__(self, mmod, tc) -> None:
        super().__init__()
        self.start_idx = tc.num_hidden_layers
        self.num_mtp_layers = tc.num_nextn_predict_layers
        self.layers = torch.nn.ModuleList(
            Step5MtpLayerRef(mmod, tc, self.start_idx + k)
            for k in range(self.num_mtp_layers)
        )

    def prepare(self, tc, device: torch.device) -> None:
        for layer in self.layers:
            layer.prepare(tc, device)

    def checkpoint_state_dict(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k, ly in enumerate(self.layers):
            L = self.start_idx + k
            pfx = f"model.layers.{L}."
            out[pfx + "enorm.weight"] = ly.enorm.weight
            out[pfx + "hnorm.weight"] = ly.hnorm.weight
            out[pfx + "eh_proj.weight"] = ly.eh_proj.weight
            out[pfx + "transformer.shared_head.norm.weight"] = ly.shared_head_norm.weight
            out[pfx + "transformer.shared_head.output.weight"] = ly.shared_head_output.weight
            for bname, tensor in ly.mtp_block.state_dict().items():
                out[pfx + bname] = tensor
        return out

    def load_checkpoint_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        expected = set(self.checkpoint_state_dict().keys())
        mtp_keys = {
            name for name in state
            if _mtp_layer_idx(name) is not None and _mtp_layer_idx(name) >= self.start_idx
        }
        missing = sorted(expected - mtp_keys)
        unexpected = sorted(mtp_keys - expected)
        if missing or unexpected:
            sys.exit(f"MTP reload mismatch: missing={missing[:4]} unexpected={unexpected[:4]}")
        with torch.no_grad():
            for k, ly in enumerate(self.layers):
                L = self.start_idx + k
                pfx = f"model.layers.{L}."
                ly.enorm.weight.copy_(state[pfx + "enorm.weight"])
                ly.hnorm.weight.copy_(state[pfx + "hnorm.weight"])
                ly.eh_proj.weight.copy_(state[pfx + "eh_proj.weight"])
                ly.shared_head_norm.weight.copy_(state[pfx + "transformer.shared_head.norm.weight"])
                ly.shared_head_output.weight.copy_(state[pfx + "transformer.shared_head.output.weight"])
                blk_sd = {
                    name[len(pfx):]: state[name]
                    for name in mtp_keys
                    if name.startswith(pfx)
                    and name[len(pfx):] not in (
                        "enorm.weight",
                        "hnorm.weight",
                        "eh_proj.weight",
                        "transformer.shared_head.norm.weight",
                        "transformer.shared_head.output.weight",
                    )
                }
                ly.mtp_block.load_state_dict(blk_sd, strict=True)


def _mtp_layer_idx(name: str) -> int | None:
    if not name.startswith("model.layers."):
        return None
    rest = name[len("model.layers."):]
    dot = rest.find(".")
    if dot <= 0:
        return None
    try:
        return int(rest[:dot])
    except ValueError:
        return None


def randomize_mtp(mtp: Step5MtpRef, g: torch.Generator) -> None:
    """Initialize MTP weights with clean zero-centered norms, active SwiGLU clamp, and crisp head logits."""
    with torch.no_grad():
        for name, p in mtp.named_parameters():
            shape = p.shape
            if name.endswith(("enorm.weight", "hnorm.weight", "shared_head_norm.weight", "_norm.weight", "layernorm.weight")):
                v = torch.randn(shape, generator=g) * 0.15
            elif name.endswith("shared_head_output.weight"):
                v = torch.randn(shape, generator=g) * (2.5 / shape[-1] ** 0.5)
            elif name.endswith("g_proj.weight"):
                v = torch.randn(shape, generator=g) * (1.5 / shape[-1] ** 0.5)
            elif name.endswith("o_proj.weight"):
                v = torch.randn(shape, generator=g) * (0.5 / shape[-1] ** 0.5)
            elif name.endswith(("mlp.gate_proj.weight", "mlp.up_proj.weight")):
                v = torch.randn(shape, generator=g) * (3.2 / shape[-1] ** 0.5)
            elif name.endswith("mlp.down_proj.weight"):
                v = torch.randn(shape, generator=g) * (0.15 / shape[-1] ** 0.5)
            else:
                v = torch.randn(shape, generator=g) / (shape[-1] ** 0.5)
            p.copy_(v.to(p.dtype))


def _run_mtp_chain(
    mmod,
    model,
    mtp: Step5MtpRef,
    committed_ids: torch.Tensor,
    h_target_all: torch.Tensor,
    t1: int,
    *,
    check_margins: bool = True,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Run all `num_mtp_layers` sequentially over `(committed_ids, h_target_all)` predicting from `t1`."""
    tc = model.config.text_config
    embed = model.model.embed_tokens
    seq_len = int(committed_ids.shape[0])
    positions = torch.arange(seq_len, dtype=torch.int32, device=h_target_all.device)
    draft_ids: list[int] = []
    hiddens_all: list[torch.Tensor] = []
    hiddens_last: list[torch.Tensor] = []
    logits_last: list[torch.Tensor] = []
    margin_issues: list[str] = []

    prev_h = h_target_all
    tok_tail: list[int] = [t1]
    for k, ly in enumerate(mtp.layers):
        # Position p in 0..seq_len-1 pairs prev_h[p] with token (committed_ids + tok_tail)[p + k + 1].
        shift = k + 1
        full_seq = torch.cat(
            [committed_ids.long(), torch.tensor(tok_tail, dtype=torch.long, device=committed_ids.device)]
        )
        step_ids = full_seq[shift : shift + seq_len]
        assert int(step_ids.shape[0]) == seq_len
        emb = embed(step_ids).to(torch.bfloat16)
        h_k = ly(mmod, tc, emb, positions, prev_h)
        lg = ly.compute_logits(h_k[-1:])
        top2 = torch.topk(lg[0], 2)
        gap = float(top2.values[0] - top2.values[1])
        if check_margins and gap <= 0.12:
            margin_issues.append(f"mtp_k={k} seq={seq_len} gap={gap:.3e}")
        if check_margins:
            p0 = float(torch.softmax(lg[0], dim=-1)[top2.indices[0]].item())
            t0_bf16 = top2.values[0].to(torch.bfloat16)
            ulp = float((torch.nextafter(t0_bf16, torch.tensor(float("inf"), dtype=torch.bfloat16)) - t0_bf16).float().item())
            if p0 * (1.0 - p0) * ulp > 8e-3:
                margin_issues.append(f"mtp_k={k} seq={seq_len} conf_sens={p0 * (1.0 - p0) * ulp:.3e}")
        d_next = int(top2.indices[0].item())
        draft_ids.append(d_next)
        tok_tail.append(d_next)
        hiddens_all.append(h_k.detach().float().clone())
        hiddens_last.append(h_k[-1:].detach().float().clone())
        logits_last.append(lg.detach().float().clone())
        prev_h = h_k

    res: dict[str, torch.Tensor] = {
        "draft_ids": torch.tensor(draft_ids, dtype=torch.int32),
    }
    for k in range(mtp.num_mtp_layers):
        res[f"mtp_hidden_{k}"] = hiddens_last[k]
        res[f"mtp_hidden_all_{k}"] = hiddens_all[k]
        res[f"mtp_logits_{k}"] = logits_last[k]
    return res, margin_issues


def run_mtp_oracle(
    mmod,
    model,
    mtp: Step5MtpRef,
    text_ref: dict[str, torch.Tensor],
    *,
    check_margins: bool = True,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Dump exact PyTorch CPU MTP-3 oracle tensors: full prefill round 1, solo T=1 cold start, and round 2 after +2 commits."""
    tc = model.config.text_config
    last_li = tc.num_hidden_layers - 1
    prompt_ids = text_ref["ids"].long()
    h_target_all = text_ref[f"layer_{last_li}_out"].float()
    h_target = h_target_all[-1:].clone()
    decode_ids = text_ref["decode_ids"].long()
    decode_h = text_ref[f"decode_layer_{last_li}_out"].float()
    t1 = int(decode_ids[0].item())

    mtp.prepare(tc, h_target_all.device)
    issues: list[str] = []
    with torch.no_grad():
        # 1. Full prompt catch-up (P = 48, 6x sliding_window = 8) + 3-step draft.
        r1, m1 = _run_mtp_chain(mmod, model, mtp, prompt_ids, h_target_all, t1, check_margins=check_margins)
        issues.extend(m1)

        # 2. Solo T=1 cold start (pos = 0, single row h_target + t1 -> d1, d2, d3).
        solo, m_solo = _run_mtp_chain(
            mmod, model, mtp, prompt_ids[-1:], h_target, t1, check_margins=check_margins
        )
        issues.extend(f"solo_{x}" for x in m_solo)

        # 2b. Partial warm-up (P = 2) margins so heterogeneous `draftBatch` tests stay off cliffs.
        if check_margins and prompt_ids.shape[0] >= 3:
            _, m_p2 = _run_mtp_chain(
                mmod, model, mtp, prompt_ids[:2], h_target_all[:2], int(prompt_ids[2].item()), check_margins=True
            )
            issues.extend(f"p2_{x}" for x in m_p2)

        # 3. Round 2 after committing 2 verified tokens (decode_ids[0..2], decode_h[0..2]), drafting from decode_ids[2].
        r2_commit_ids = decode_ids[:2]
        r2_commit_h = decode_h[:2]
        r2_t1 = int(decode_ids[2].item())
        r2_all_ids = torch.cat([prompt_ids, r2_commit_ids], dim=0)
        r2_all_h = torch.cat([h_target_all, r2_commit_h], dim=0)
        r2, m2 = _run_mtp_chain(mmod, model, mtp, r2_all_ids, r2_all_h, r2_t1, check_margins=check_margins)
        issues.extend(f"r2_{x}" for x in m2)

    out: dict[str, torch.Tensor] = {
        "prompt_ids": prompt_ids.to(torch.int32).contiguous(),
        "h_target_all": h_target_all.contiguous(),
        "h_target": h_target.contiguous(),
        "t1": torch.tensor([t1], dtype=torch.int32),
        "draft_ids": r1["draft_ids"].contiguous(),
        "solo_draft_ids": solo["draft_ids"].contiguous(),
        "round2_commit_ids": r2_commit_ids.to(torch.int32).contiguous(),
        "round2_commit_h": r2_commit_h.contiguous(),
        "round2_t1": torch.tensor([r2_t1], dtype=torch.int32),
        "round2_draft_ids": r2["draft_ids"].contiguous(),
    }
    for k in range(mtp.num_mtp_layers):
        out[f"mtp_hidden_{k}"] = r1[f"mtp_hidden_{k}"].contiguous()
        out[f"mtp_hidden_all_{k}"] = r1[f"mtp_hidden_all_{k}"].contiguous()
        out[f"mtp_logits_{k}"] = r1[f"mtp_logits_{k}"].contiguous()
        out[f"solo_mtp_hidden_{k}"] = solo[f"mtp_hidden_{k}"].contiguous()
        out[f"solo_mtp_logits_{k}"] = solo[f"mtp_logits_{k}"].contiguous()
        out[f"round2_mtp_hidden_{k}"] = r2[f"mtp_hidden_{k}"].contiguous()
        out[f"round2_mtp_logits_{k}"] = r2[f"mtp_logits_{k}"].contiguous()
    return out, issues


# ---- vision + multimodal oracle ------------------------------------------------------------------


def load_model_from_dir(mmod, out: Path):
    cfg = mmod.config_from_dict(json.loads((out / "config.json").read_text()))
    model = mmod.Step5ForConditionalGeneration(cfg).eval()
    state = load_file(str(out / "model.safetensors"))
    n_main = cfg.text_config.num_hidden_layers
    backbone_state = {
        k: v for k, v in state.items()
        if (_mtp_layer_idx(k) is None or _mtp_layer_idx(k) < n_main)
    }
    missing, unexpected = model.load_state_dict(backbone_state, strict=True)
    if missing or unexpected:
        sys.exit(f"reload mismatch: missing={missing[:4]} unexpected={unexpected[:4]}")
    return model


def load_mtp_from_dir(mmod, out: Path) -> Step5MtpRef:
    cfg = mmod.config_from_dict(json.loads((out / "config.json").read_text()))
    mtp = Step5MtpRef(mmod, cfg.text_config).eval()
    state = load_file(str(out / "model.safetensors"))
    mtp.load_checkpoint_state_dict(state)
    return mtp


def dump_vision(mmod, kmod, out: Path) -> None:
    """Dump `oracle_vision.safetensors` from the existing checkpoint in `--out` (pack untouched)."""
    model = load_model_from_dir(mmod, out)
    cfg = model.config
    vc = cfg.vision_config
    tc = cfg.text_config
    device = torch.device("cpu")

    side_ov = vc.image_size  # 112 -> grid 8x8 -> 4 overview tokens
    side_crop = side_ov // 2  # 56 -> grid 4x4 -> 1 token per crop
    n_crops = 2
    n_img_tokens = n_crops * cfg.patch_token_len + cfg.image_token_len  # 2*1 + 4 = 6

    g = torch.Generator().manual_seed(SEED + 2025)
    # Quantize input pixels to BF16 so both Python and Metal consume exact identical pixel values.
    overview_px = torch.randn((1, 3, side_ov, side_ov), generator=g).to(torch.bfloat16)
    crop_px = torch.randn((n_crops, 3, side_crop, side_crop), generator=g).to(torch.bfloat16)

    def encode_with_stages(pixels: torch.Tensor, prefix: str, store: dict[str, torch.Tensor]) -> torch.Tensor:
        vm = model.vision_model
        handles = []
        handles.append(vm.ln_pre.register_forward_hook(lambda _m, _a, o: store.__setitem__(f"{prefix}_ln_pre_out", o.detach().float().clone())))
        for bi, blk in enumerate(vm.transformer.resblocks):
            handles.append(blk.register_forward_hook(lambda _m, _a, o, bi=bi: store.__setitem__(f"{prefix}_block_{bi}_out", o.detach().float().clone())))
        try:
            feats = vm(pixels)
        finally:
            for h in handles:
                h.remove()
        store[f"{prefix}_vision_out"] = feats.detach().float().clone()
        gh, gw = pixels.shape[-2] // vm.patch_size, pixels.shape[-1] // vm.patch_size
        grid_feats = feats.transpose(1, 2).reshape(pixels.shape[0], -1, gh, gw)
        d1 = vm.vit_downsampler1(grid_feats)
        store[f"{prefix}_down1_out"] = d1.detach().float().clone()
        d2 = vm.vit_downsampler2(d1)
        store[f"{prefix}_down2_out"] = d2.detach().float().clone()
        proj = model.vit_large_projector(d2.flatten(2).transpose(1, 2))
        store[f"{prefix}_proj_out"] = proj.detach().float().clone()
        return proj

    res: dict[str, torch.Tensor] = {
        "overview_pixels": overview_px.float().contiguous(),
        "crop_pixels": crop_px.float().contiguous(),
        "num_patches": torch.tensor([n_crops], dtype=torch.int32),
    }

    with torch.no_grad():
        ov_proj = encode_with_stages(overview_px, "overview", res)
        cr_proj = encode_with_stages(crop_px, "crop", res)
        merged = model.get_multimodal_embeddings(
            pixel_values=overview_px,
            patch_pixel_values=crop_px,
            num_patches=[n_crops],
        )
        expected_merged = torch.cat([cr_proj[0], cr_proj[1], ov_proj[0]], dim=0)
        if not torch.equal(merged, expected_merged):
            sys.exit("get_multimodal_embeddings order/values did not match [crops..., overview]")
        res["merged_image_embeds"] = merged.detach().float().clone()
        if merged.shape != (n_img_tokens, tc.hidden_size):
            sys.exit(f"unexpected merged_image_embeds shape {tuple(merged.shape)}")

        # Multimodal prompt: 4 text tokens + 6 <im_patch> placeholders + 10 text tokens = 20 tokens.
        for draw in range(200):
            gd = torch.Generator().manual_seed(SEED + 3000 + draw)
            head = torch.randint(3, min(tc.vocab_size, cfg.image_token_id), (4,), generator=gd, dtype=torch.long)
            head[0] = 0
            tail = torch.randint(3, min(tc.vocab_size, cfg.image_token_id), (MM_PROMPT_LEN - 4 - n_img_tokens,), generator=gd, dtype=torch.long)
            mm_ids = torch.cat([head, torch.full((n_img_tokens,), cfg.image_token_id, dtype=torch.long), tail])

            cache = model.allocate_cache(batch=1, max_tokens=MM_PROMPT_LEN + MM_DECODE_STEPS, device=device)
            seq_lens = torch.tensor([MM_PROMPT_LEN], dtype=torch.int32, device=device)
            router_ok = {"ok": True}
            saved_routes = []
            for layer in model.model.layers:
                if layer.moe is not None:
                    orig_r = layer.moe.route
                    def make_chk(o, moe_mod):
                        def chk(h):
                            logits = torch.nn.functional.linear(h.float(), moe_mod.gate.weight.float())
                            scores = torch.sigmoid(logits) + moe_mod.router_bias.view(1, -1)
                            vals = torch.sort(scores, dim=-1, descending=True).values
                            if float((vals[:, moe_mod.top_k - 1] - vals[:, moe_mod.top_k]).min().item()) <= 5e-4:
                                router_ok["ok"] = False
                            return o(h)
                        return chk
                    layer.moe.route = make_chk(orig_r, layer.moe)
                    saved_routes.append((layer.moe, orig_r))
            try:
                prefill = model(
                    mm_ids, cache, seq_lens, is_decode=False, return_all_logits=True,
                    pixel_values=overview_px, patch_pixel_values=crop_px, num_patches=[n_crops],
                )
                mm_prefill_logits = prefill.logits.float().clone()
                last_logits = mm_prefill_logits[-1]
                decode_ids = []
                decode_logits = []
                ones = torch.ones((1,), dtype=torch.int32, device=device)
                ok = router_ok["ok"]
                for _ in range(MM_DECODE_STEPS):
                    top2 = torch.topk(last_logits, 2)
                    if float(top2.values[0] - top2.values[1]) <= 0.12:
                        ok = False
                        break
                    nxt = int(top2.indices[0].item())
                    decode_ids.append(nxt)
                    step_out = model(
                        torch.tensor([nxt], dtype=torch.long, device=device),
                        cache, ones, is_decode=True, return_all_logits=True,
                    )
                    step_logits = step_out.logits[0].float().clone()
                    decode_logits.append(step_logits)
                    last_logits = step_logits
                ok = ok and router_ok["ok"]
            finally:
                for moe_mod, orig_r in saved_routes:
                    moe_mod.route = orig_r
            if ok:
                break
        else:
            sys.exit("no multimodal prompt draw had clean decode argmax margins")

    res["mm_ids"] = mm_ids.to(torch.int32).contiguous()
    res["mm_prefill_logits"] = mm_prefill_logits.contiguous()
    res["mm_decode_ids"] = torch.tensor(decode_ids, dtype=torch.int32)
    res["mm_decode_logits"] = torch.stack(decode_logits, dim=0).contiguous()

    save_file(
        {k: v.contiguous() for k, v in res.items()},
        str(out / "oracle_vision.safetensors"),
        metadata={
            "format": "pt",
            "overview_hw": f"{side_ov}x{side_ov}",
            "crop_hw": f"{side_crop}x{side_crop}",
            "num_crops": str(n_crops),
            "image_tokens": str(n_img_tokens),
            "mm_prompt_len": str(MM_PROMPT_LEN),
            "mm_decode_steps": str(MM_DECODE_STEPS),
            "generator": "tests/dump_step5_fixtures.py --vision",
        },
    )
    print(f"wrote {out / 'oracle_vision.safetensors'}: {len(res)} tensors, mm_decode_ids={decode_ids}")


# ---- main ----------------------------------------------------------------------------------------


def build_pack_and_text_oracle(mmod, kmod, rel: Path, out: Path, geometry: str, *, with_mtp: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tiny = tiny_config(json.loads((rel / "config.json").read_text()), geometry, with_mtp=with_mtp)
    cfg = mmod.config_from_dict(tiny)
    tc = cfg.text_config

    for seed in range(SEED, SEED + 400):
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        model = mmod.Step5ForConditionalGeneration(cfg).eval()
        randomize(model, g)
        prompt = make_prompt_ids(g, tc.vocab_size, cfg.image_token_id)
        ref, info = run_text_oracle(mmod, kmod, model, prompt, DECODE_STEPS, check_margins=True)
        clamp_ok = all(info[k] > 0 for k in (
            "dense_gate_hits", "dense_up_hits",
            "routed_gate_hits", "routed_up_hits",
            "shared_gate_hits", "shared_up_hits",
        ))
        if clamp_ok and not info["margin_issues"]:
            print(
                f"seed {seed} ({geometry}): clean margins, clamp hits: "
                f"dense=({info['dense_gate_hits']},{info['dense_up_hits']}) "
                f"routed=({info['routed_gate_hits']},{info['routed_up_hits']}) "
                f"shared=({info['shared_gate_hits']},{info['shared_up_hits']})"
            )
            break
        print(f"seed {seed} ({geometry}): retry (clamp_ok={clamp_ok}, issues={info['margin_issues'][:3]})")
    else:
        sys.exit(f"no seed in 400 satisfied clamp hits + clean margins for {geometry}")

    assert_mechanisms_discriminate(mmod, kmod, model, prompt, ref)

    mtp_ref_mod: Step5MtpRef | None = None
    mtp_oracle: dict[str, torch.Tensor] | None = None
    extra_state: dict[str, torch.Tensor] | None = None
    if with_mtp:
        for mseed in range(SEED + 700, SEED + 900):
            gm = torch.Generator().manual_seed(mseed)
            mtp_cand = Step5MtpRef(mmod, tc).eval()
            randomize_mtp(mtp_cand, gm)
            mo, m_issues = run_mtp_oracle(mmod, model, mtp_cand, ref, check_margins=True)
            if not m_issues:
                print(
                    f"mtp seed {mseed} ({geometry}): clean margins, "
                    f"draft_ids={mo['draft_ids'].tolist()}, "
                    f"solo_draft_ids={mo['solo_draft_ids'].tolist()}, "
                    f"round2_draft_ids={mo['round2_draft_ids'].tolist()}"
                )
                mtp_ref_mod = mtp_cand
                mtp_oracle = mo
                extra_state = mtp_cand.checkpoint_state_dict()
                break
            print(f"mtp seed {mseed} ({geometry}): retry (issues={m_issues[:3]})")
        else:
            sys.exit(f"no MTP seed in 200 satisfied clean argmax margins for {geometry}")

    n_tensors = verify_and_save_checkpoint(model, tiny, rel, out, geometry, extra_state=extra_state)

    # Round-trip reload from disk and assert bit-exact oracle reproducibility.
    reloaded = load_model_from_dir(mmod, out)
    again, _ = run_text_oracle(mmod, kmod, reloaded, prompt, DECODE_STEPS, check_margins=False)
    for k in ref:
        if not torch.equal(ref[k], again[k]):
            sys.exit(f"reload round-trip mismatch on oracle tensor {k}")

    save_file(
        {k: v.contiguous() for k, v in again.items()},
        str(out / "oracle.safetensors"),
        metadata={
            "format": "pt",
            "geometry": geometry,
            "prompt_len": str(PROMPT_LEN),
            "decode_steps": str(DECODE_STEPS),
            "generator": "tests/dump_step5_fixtures.py",
        },
    )

    if with_mtp:
        assert mtp_ref_mod is not None and mtp_oracle is not None
        reloaded_mtp = load_mtp_from_dir(mmod, out)
        again_mtp, _ = run_mtp_oracle(mmod, reloaded, reloaded_mtp, again, check_margins=False)
        for k in mtp_oracle:
            if not torch.equal(mtp_oracle[k], again_mtp[k]):
                sys.exit(f"reload round-trip mismatch on mtp oracle tensor {k}")
        save_file(
            {k: v.contiguous() for k, v in again_mtp.items()},
            str(out / "mtp_oracle.safetensors"),
            metadata={
                "format": "pt",
                "geometry": geometry,
                "num_mtp_layers": str(tc.num_nextn_predict_layers),
                "prompt_len": str(PROMPT_LEN),
                "generator": "tests/dump_step5_fixtures.py --with-mtp",
            },
        )
        print(
            f"wrote {out / 'mtp_oracle.safetensors'}: {len(again_mtp)} tensors, "
            f"draft_ids={again_mtp['draft_ids'].tolist()}"
        )

    print(
        f"wrote {out}: {n_tensors} weight tensors, {len(again)} oracle tensors, "
        f"decode_ids={again['decode_ids'].tolist()}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release", required=True, help="Step-5-Preview checkout containing config.json, inference/, tokenizer")
    ap.add_argument("--out", required=True, help="Output directory for the tiny checkpoint and oracle safetensors")
    ap.add_argument("--geometry", choices=("oracle", "stq"), default="oracle")
    ap.add_argument("--vision", action="store_true", help="Also dump oracle_vision.safetensors (reuses existing pack if present)")
    ap.add_argument("--with-mtp", action="store_true", help="Include 3 MTP layers (num_nextn_predict_layers=3) and dump mtp_oracle.safetensors")
    args = ap.parse_args()

    rel, out = Path(args.release), Path(args.out)
    mmod, kmod, _ = load_upstream(rel)

    if args.vision and not args.with_mtp and (out / "model.safetensors").exists() and (out / "oracle.safetensors").exists():
        dump_vision(mmod, kmod, out)
        return

    build_pack_and_text_oracle(mmod, kmod, rel, out, args.geometry, with_mtp=args.with_mtp)
    if args.vision:
        dump_vision(mmod, kmod, out)


if __name__ == "__main__":
    main()
