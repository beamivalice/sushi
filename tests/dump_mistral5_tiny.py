#!/usr/bin/env python3
# sushi-test: tier=tool
"""Writes MISTRAL5_TINY: a tiny random Mistral 5 checkpoint in the release's raw consolidated layout and names
(`params.json`, `consolidated.safetensors`, `consolidated.safetensors.index.json`).

    python3 tests/dump_mistral5_tiny.py --out "$SUSHI_MODELS_DIR/tiny-models/mistral5-tiny"

The pattern `M-*EMEM*` keeps every block kind: GDP mixers, full-sharing DSA mixers, a dense squared-ReLU FFN, latent
MoE FFNs with MXFP4 experts, and blocks without an FFN; plus the one-layer depth-3 MTP head. Projections the release
stores FP8-gridded carry their block-32 `qscale_weight`. The serving geometry is what `mistral5/arch.zig parseConfig`
accepts: one KV head of head_dim 256, three residual streams, FP32 unembedding logits, GDP with equal Q/K and V
heads at Dk 128 / Dv 64, conv width 4 and three Householders, DSA top-k 2048 with an FP8 indexer of head_dim 128,
MXFP4 experts with one shared expert, latent RMSNorm, load-balancing bias and the shortcut MoE read, and an MTP head of
one MoE layer, depth 3, at the same DSA top-k and indexer width. The width is cut to 256 and the vocabulary to 1024 so
a load takes seconds. Weights are seeded random draws; the bytes depend only on --seed and the torch version.
"""
import argparse
import json
import pathlib

import torch

BF16 = torch.bfloat16
F32 = torch.float32

QUANTIZATION = {
    "qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3", "qdynamic_act": True, "qscheme_weight": "BLOCK",
    "use_ue8m0_for_qscales": True, "block_size_out": 1, "block_size_in": 32, "quantize_kv_a": False,
    "qformat_act": "fp8_e4m3", "quantize_attn_projections": True, "quantize_indexer_q_projection": True,
}

PARAMS = {
    "dim": 256, "n_layers": 8, "head_dim": 256, "hidden_dim": 512, "n_heads": 2, "n_kv_heads": 1, "rope_theta": 10000.0,
    "norm_eps": 1e-05, "vocab_size": 1024, "tied_embeddings": False, "max_position_embeddings": 1048576, "nope": "nope",
    "dsa": {"topk": 2048, "n_heads": 2, "head_dim": 128, "rope_head_dim": 0, "match_nope": True, "ssmax_scaling": False,
            "norm_eps": 1e-06, "sharing": "off,off,full,off,off,off,off,full", "fp8_indexer": True, "fp8_kv_cache": True},
    "moe": {"num_experts": 8, "num_experts_per_tok": 2, "routed_scale": 3.16, "expert_hidden_dim": 64, "num_shared_experts": 1,
            "expert_latent_dim": 64, "expert_latent_rms_norm": True, "shortcut_moe_pos1": True, "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True, "router_bias_space": "score", "experts_fake_quant": "mxfp4"},
    "mtp": {"n_layers": 1, "depth": 3, "norm_strategy": "megatron", "is_moe": True, "nope": "nope", "shortcut_moe": True,
            "target_activation_layers": "-1",
            "dsa": {"topk": 2048, "n_heads": 2, "head_dim": 128, "rope_head_dim": 0, "match_nope": True, "ssmax_scaling": False,
                    "norm_eps": 1e-06, "sharing": None, "fp8_indexer": True, "fp8_kv_cache": False}},
    "hybrid_layer_pattern": "M-*EMEM*", "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
    "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": True,
    "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
    "residual": {"residual_discount": None, "wide_residual": {"num_residuals": 3, "wide_embedding": False, "write_init_scale": 0.01,
                                                              "retention": {"init": 0.999, "max_forget": 0.1}}},
    "quantization": QUANTIZATION,
}


def blocks_of(pattern):
    """(mixer, ffn, mixer sublayer, ffn sublayer) per block: a dense `-` FFN owns the next raw index, an `E` shares it."""
    out = []
    i = 0
    while i < len(pattern):
        mixer = "gdp" if pattern[i] == "M" else "dsa"
        nxt = pattern[i + 1] if i + 1 < len(pattern) else ""
        if nxt == "-":
            out.append((mixer, "dense", i, i + 1))
            i += 2
        elif nxt == "E":
            out.append((mixer, "moe", i, i))
            i += 2
        else:
            out.append((mixer, None, i, None))
            i += 1
    return out


def rand_fp8_weight(gen, out, inn, std):
    """A BF16 weight and its power-of-two block-32 qscale, as the release stores FP8-gridded projections."""
    w = (torch.randn(out, inn, generator=gen) * std).to(BF16)
    amax = w.to(F32).reshape(out, inn // 32, 32).abs().amax(-1)
    scale = torch.exp2(torch.ceil(torch.log2(amax.clamp_min(1e-12) / 448.0)))
    return w, scale


def rand_mxfp4(gen, out, inn):
    codes = torch.randint(0, 256, (out, inn // 2), generator=gen, dtype=torch.int32).to(torch.uint8)
    scales = torch.randint(118, 124, (out, inn // 32), generator=gen, dtype=torch.int32).to(torch.uint8)
    return codes, scales


def write_tiny(out_dir, seed):
    from safetensors import safe_open
    from safetensors.torch import save_file
    gen = torch.Generator().manual_seed(seed)
    p = PARAMS
    H, V = p["dim"], p["vocab_size"]
    g, d, m = p["gdp"], p["dsa"], p["moe"]
    R = p["residual"]["wide_residual"]["num_residuals"]
    t = {}

    def bf(*shape, std=0.05, mean=0.0):
        return (torch.randn(*shape, generator=gen) * std + mean).to(BF16)

    def qlin(name, out, inn):
        w, s = rand_fp8_weight(gen, out, inn, 0.05)
        t[name + ".weight"] = w
        t[name + ".qscale_weight"] = s

    def conn(pre):
        t[pre + "reader.read_logit"] = bf(R, std=0.5)
        t[pre + "writer.write_logit"] = bf(R, std=0.5, mean=-1.0)
        t[pre + "writer.discount.retention_logit"] = bf(R, std=0.5, mean=4.0)

    def moe(pre, latent, inter):
        t[pre + "gate.weight"] = bf(m["num_experts"], H, std=0.1)
        t[pre + "router_biases"] = (torch.randn(m["num_experts"], generator=gen) * 0.01).to(F32)
        t[pre + "routed_expert_down_proj.weight"] = bf(latent, H)
        t[pre + "routed_expert_up_proj.weight"] = bf(H, latent)
        t[pre + "routed_expert_norm.weight"] = bf(latent, std=0.1, mean=1.0)
        qlin(pre + "shared_experts.w1", inter, H)
        qlin(pre + "shared_experts.w2", H, inter)
        for e in range(m["num_experts"]):
            for wn, (o, i) in (("w1", (inter, latent)), ("w2", (latent, inter))):
                c, s = rand_mxfp4(gen, o, i)
                t[f"{pre}experts.{e}.{wn}.weight"] = c
                t[f"{pre}experts.{e}.{wn}.weight_scale"] = s

    def dsa(pre):
        nh, hd = p["n_heads"], p["head_dim"]
        qlin(pre + "attention.wq", nh * hd, H)
        qlin(pre + "attention.wk", hd, H)
        qlin(pre + "attention.wv", hd, H)
        qlin(pre + "attention.wo", H, nh * hd)
        ia = pre + "attention.indexer."
        t[ia + "q_input_norm.weight"] = bf(H, std=0.1, mean=1.0)
        t[ia + "q_input_norm.bias"] = bf(H, std=0.1)
        qlin(ia + "wq_b", d["n_heads"] * d["head_dim"], H)
        t[ia + "wk.weight"] = bf(d["head_dim"], H)
        t[ia + "k_norm.weight"] = bf(d["head_dim"], std=0.1, mean=1.0)
        t[ia + "k_norm.bias"] = bf(d["head_dim"], std=0.1)
        t[ia + "weights_proj.weight"] = bf(d["n_heads"], H, std=0.1)

    t["tok_embeddings.weight"] = bf(V, H, std=1.0)
    t["output.weight"] = bf(V, H)
    t["norm.weight"] = bf(H, std=0.1, mean=1.0)
    t["wide_residual_readout.read_logit"] = bf(R, std=0.5)
    Hh, Dk, Dv, Rr = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"]
    for (mixer, ffn, ms, fs) in blocks_of(p["hybrid_layer_pattern"]):
        mp = f"layers.{ms}."
        t[mp + "attention_norm.weight"] = bf(H, std=0.1, mean=1.0)
        conn(mp + "attention_connection.")
        if mixer == "gdp":
            a = mp + "attention."
            t[a + "wq.weight"] = bf(Hh * Dk, H)
            t[a + "wk.weight"] = bf(Hh * Rr * Dk, H)
            t[a + "wv.weight"] = bf(Hh * Rr * Dv, H)
            t[a + "wo_gate.weight"] = bf(Hh * Dv, H)
            t[a + "wo.weight"] = bf(H, Hh * Dv)
            t[a + "w_decay.weight"] = bf(Hh, H, std=0.2)
            t[a + "w_beta.weight"] = bf(Hh * Rr, H, std=0.2)
            t[a + "q_conv1d.weight"] = bf(Hh * Dk, g["conv_kernel_size"], std=0.3)
            t[a + "k_conv1d.weight"] = bf(Hh * Rr * Dk, g["conv_kernel_size"], std=0.3)
            t[a + "v_conv1d.weight"] = bf(Hh * Rr * Dv, g["conv_kernel_size"], std=0.3)
            t[a + "decay.A_log"] = bf(Hh, std=0.5)
            t[a + "decay.dt_bias"] = bf(Hh, std=0.5)
            t[a + "o_norm.weight"] = bf(Hh * Dv, std=0.1, mean=1.0)
        else:
            dsa(mp)
        if ffn is not None:
            fp = f"layers.{fs}."
            t[fp + "ffn_norm.weight"] = bf(H, std=0.1, mean=1.0)
            conn(fp + "ffn_connection.")
            if ffn == "dense":
                qlin(fp + "ffn.ffn.w1", p["hidden_dim"], H)
                qlin(fp + "ffn.ffn.w2", H, p["hidden_dim"])
            else:
                t[fp + "shortcut_moe_reader.read_logit"] = bf(R, std=0.5)
                t[fp + "shortcut_moe_pre_norm.weight"] = bf(H, std=0.1, mean=1.0)
                moe(fp, m["expert_latent_dim"], m["expert_hidden_dim"])
    qlin("mtp_linear", H, 2 * H)
    t["mtp_norm_e.weight"] = bf(H, std=0.1, mean=1.0)
    t["mtp_norm_h.weight"] = bf(H, std=0.1, mean=1.0)
    # A head output 40x the trunk's norm scale makes its drafts confident: a near-uniform random head's drafts are
    # never worth a verify row to the served width policy, so a served request would draft nothing.
    t["mtp_norm.weight"] = bf(H, std=4.0, mean=40.0)
    t["mtp_layers.0.attention_norm.weight"] = bf(H, std=0.1, mean=1.0)
    t["mtp_layers.0.ffn_norm.weight"] = bf(H, std=0.1, mean=1.0)
    t["mtp_layers.0.shortcut_moe_pre_norm.weight"] = bf(H, std=0.1, mean=1.0)
    dsa("mtp_layers.0.")
    moe("mtp_layers.0.", m["expert_latent_dim"], m["expert_hidden_dim"])

    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shard = out / "consolidated.safetensors"
    save_file({k: v.contiguous() for k, v in t.items()}, str(shard), metadata={"format": "pt"})
    with safe_open(shard, "pt") as h:
        keys = sorted(h.keys())
    index = {"metadata": {}, "weight_map": {k: shard.name for k in keys}}
    (out / "consolidated.safetensors.index.json").write_text(json.dumps(index) + "\n")
    (out / "params.json").write_text(json.dumps(p, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="fixture folder (MISTRAL5_TINY)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    write_tiny(args.out, args.seed)


if __name__ == "__main__":
    main()
