#!/bin/bash
# sushi-test: tier=host
# `sushi memory-bill <pack>`: offline dry-load memory breakdown (no MLX/GPU wake, no weight load):
# --help, missing/invalid paths & flags, conflicting flags, dense and static-bill synthetic fixture
# packs (text & --json), --kv-quant, --no-vision, refusal breakdowns (--ctx-size past window and
# tight --memory-budget-gb), and zero [mem] / MLX startup output.
# Usage: ./tests/test_memory_bill.sh
set -u
. "$(dirname "$0")/private_cache.sh"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BINARY:-$ROOT/zig-out/bin/sushi}"
PASS=0
FAIL=0

check() {
    if [ "$2" = "1" ]; then PASS=$((PASS + 1)); echo "  PASS $1"; else FAIL=$((FAIL + 1)); echo "  FAIL $1"; fi
}

[ -x "$BIN" ] || { echo "SKIP: no binary at $BIN (zig build -Doptimize=ReleaseFast)"; exit 3; }
command -v python3 >/dev/null || { echo "SKIP: python3 not found"; exit 3; }

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# Build two tiny synthetic fixtures in WORK: a dense checkpoint and an indexed static-bill MoE pack.
python3 -I - "$WORK" <<'PY'
import json, os, struct, sys

work = sys.argv[1]

def write_st(path, tensors):
    offset = 0
    hdr = {}
    chunks = []
    for name, dtype, shape, nbytes in tensors:
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
        chunks.append(b"\x00" * nbytes)
    raw = json.dumps(hdr, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for c in chunks:
            f.write(c)

# 1. Dense fixture (unindexed single shard, 32 MiB weights)
dense = os.path.join(work, "dense-tiny")
os.makedirs(dense)
with open(os.path.join(dense, "config.json"), "w") as f:
    json.dump({
        "model_type": "llama",
        "vocab_size": 1024,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "max_position_embeddings": 8192,
    }, f)
half = 16 * 1024 * 1024
write_st(os.path.join(dense, "model.safetensors"), [
    ("model.embed_tokens.weight", "BF16", [half // 2], half),
    ("lm_head.weight", "BF16", [half // 2], half),
])

# 2. Static-bill MoE fixture with vision tower (16 MiB trunk + 4 MiB vision + BF16 routed banks)
sb = os.path.join(work, "static-bill-tiny")
os.makedirs(sb)
with open(os.path.join(sb, "config.json"), "w") as f:
    json.dump({
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "dtype": "bfloat16",
            "vocab_size": 256,
            "hidden_size": 128,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "num_hidden_layers": 2,
            "full_attention_interval": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "hc_count": 4,
            "hc_lowrank": 32,
            "ple_layer_ids": [1],
            "ple_embed_dim": 128,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 100,
            "make_ngram_vocab_size_divisible_by": 8,
            "split_ngram_parts": 2,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "max_position_embeddings": 16384,
        },
        "vision_config": {
            "hidden_size": 64,
            "intermediate_size": 128,
            "out_hidden_size": 128,
            "depth": 2,
            "num_heads": 2,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
    }, f)
trunk_b = 16 * 1024 * 1024
vis_b = 4 * 1024 * 1024
gu_b = 4 * 128 * 128 * 2
dn_b = 4 * 128 * 64 * 2
shard = "model-00001-of-00001.safetensors"
write_st(os.path.join(sb, shard), [
    ("model.language_model.embed_tokens.weight", "BF16", [trunk_b // 2], trunk_b),
    ("model.language_model.layers.0.mlp.experts.gate_up_proj", "BF16", [4, 128, 128], gu_b),
    ("model.language_model.layers.0.mlp.experts.down_proj", "BF16", [4, 128, 64], dn_b),
    ("model.language_model.layers.1.mlp.experts.gate_up_proj", "BF16", [4, 128, 128], gu_b),
    ("model.language_model.layers.1.mlp.experts.down_proj", "BF16", [4, 128, 64], dn_b),
    ("model.visual.patch_embed.bias", "BF16", [vis_b // 2], vis_b),
])
with open(os.path.join(sb, "model.safetensors.index.json"), "w") as f:
    json.dump({"weight_map": {
        "model.language_model.embed_tokens.weight": shard,
        "model.language_model.layers.0.mlp.experts.gate_up_proj": shard,
        "model.language_model.layers.0.mlp.experts.down_proj": shard,
        "model.language_model.layers.1.mlp.experts.gate_up_proj": shard,
        "model.language_model.layers.1.mlp.experts.down_proj": shard,
        "model.visual.patch_embed.bias": shard,
    }}, f)

# 3. Step-5 synthetic static-bill fixture (bf16_split routed experts + vision + MTP + F32 sparse_indexer_w)
s5 = os.path.join(work, "step5-tiny")
os.makedirs(s5)
with open(os.path.join(s5, "config.json"), "w") as f:
    json.dump({
        "model_type": "step5_vl",
        "image_token_id": 1000,
        "text_config": {
            "model_type": "step5",
            "vocab_size": 1024,
            "eos_token_id": 2,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 3,
            "rms_norm_eps": 1e-5,
            "num_attention_heads": 8,
            "num_attention_groups": 2,
            "head_dim": 192,
            "sliding_window": 16,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention"],
            "rope_theta": [10000.0, 10000000.0, 10000.0],
            "partial_rotary_factors": [1.0, 0.3333333333333333, 1.0],
            "use_head_wise_attn_gate": True,
            "num_nextn_predict_layers": 1,
            "use_moe": True,
            "moe_intermediate_size": 128,
            "share_expert_dim": 128,
            "moe_num_experts": 4,
            "moe_top_k": 2,
            "moe_layer_list": [1],
            "moe_layers_enum": "1",
            "use_moe_router_bias": True,
            "swiglu_limits": [7.0, 7.0, 7.0, 7.0],
            "swiglu_limits_shared": [7.0, 7.0, 7.0, 7.0],
            "max_position_embeddings": 16384,
            "moe_router_scaling_factor": 3.0,
            "sparse_config": {
                "enabled": True,
                "proxy_dim": 64,
                "sparse_indexer_rope_dim": 32,
                "sparse_indexer_use_rope": True,
                "sparse_indexer_num_heads": 8,
                "sparse_indexer_num_k_heads": 1,
                "num_provider_groups": 2,
                "topk": 16,
                "region_block_size": 8,
                "apply_to_layer_types": ["full_attention"],
            },
        },
        "vision_config": {
            "model_type": "perception_encoder",
            "image_size": 112,
            "patch_size": 14,
            "width": 128,
            "layers": 2,
            "heads": 4,
            "mlp_inter": 256,
            "use_cls_token": False,
            "use_ln_post": False,
        },
    }, f)
s5_trunk_b = 12 * 1024 * 1024
s5_idx_f32_b = 2 * 1024 * 1024  # F32 sparse_indexer_w halved to 1 MiB BF16 on load
s5_vis_b = 3 * 1024 * 1024
s5_mtp_b = 2 * 1024 * 1024
s5_gu_b = 4 * 128 * 256 * 2
s5_dn_b = 4 * 256 * 128 * 2
s5_shard = "model-00001-of-00001.safetensors"
write_st(os.path.join(s5, s5_shard), [
    ("model.embed_tokens.weight", "BF16", [s5_trunk_b // 2], s5_trunk_b),
    ("model.layers.1.self_attn.sparse_indexer_w.weight", "F32", [s5_idx_f32_b // 4], s5_idx_f32_b),
    ("model.layers.1.self_attn.ssmax_s", "F32", [8], 32),
    ("model.layers.1.moe.gate_proj.weight", "BF16", [4, 128, 256], s5_gu_b),
    ("model.layers.1.moe.up_proj.weight", "BF16", [4, 128, 256], s5_gu_b),
    ("model.layers.1.moe.down_proj.weight", "BF16", [4, 256, 128], s5_dn_b),
    ("vision_model.conv1.weight", "BF16", [s5_vis_b // 2], s5_vis_b),
    ("model.layers.3.eh_proj.weight", "BF16", [s5_mtp_b // 2], s5_mtp_b),
])
with open(os.path.join(s5, "model.safetensors.index.json"), "w") as f:
    json.dump({"weight_map": {
        "model.embed_tokens.weight": s5_shard,
        "model.layers.1.self_attn.sparse_indexer_w.weight": s5_shard,
        "model.layers.1.self_attn.ssmax_s": s5_shard,
        "model.layers.1.moe.gate_proj.weight": s5_shard,
        "model.layers.1.moe.up_proj.weight": s5_shard,
        "model.layers.1.moe.down_proj.weight": s5_shard,
        "vision_model.conv1.weight": s5_shard,
        "model.layers.3.eh_proj.weight": s5_shard,
    }}, f)
PY

echo "=== test_memory_bill.sh ==="

# 1. --help prints usage and never wakes MLX/Metal ([mem] must not appear).
OUT="$("$BIN" memory-bill --help 2>&1)"
RC=$?
check "help exits 0" "$([ "$RC" -eq 0 ] && echo 1 || echo 0)"
check "help prints usage" "$(echo "$OUT" | grep -q 'usage: sushi memory-bill <pack>' && echo 1 || echo 0)"
check "help does not wake MLX ([mem] absent)" "$(! echo "$OUT" | grep -q '\[mem\]' && echo 1 || echo 0)"

# 2. Error handling: missing pack, nonexistent path, unknown flag, conflicting flags.
"$BIN" memory-bill >/dev/null 2>&1
check "missing pack exits non-zero" "$([ $? -ne 0 ] && echo 1 || echo 0)"

"$BIN" memory-bill "$WORK/does-not-exist" >/dev/null 2>&1
check "nonexistent pack exits non-zero" "$([ $? -ne 0 ] && echo 1 || echo 0)"

"$BIN" memory-bill "$WORK/dense-tiny" --not-a-flag >/dev/null 2>&1
check "unknown flag exits non-zero" "$([ $? -ne 0 ] && echo 1 || echo 0)"

"$BIN" memory-bill "$WORK/dense-tiny" --memory-budget-gb 20 --ssd-budget-gb 16 >/dev/null 2>&1
check "conflicting budget flags exit non-zero" "$([ $? -ne 0 ] && echo 1 || echo 0)"

"$BIN" memory-bill "$WORK/dense-tiny" --vision --no-vision >/dev/null 2>&1
check "conflicting vision flags exit non-zero" "$([ $? -ne 0 ] && echo 1 || echo 0)"

"$BIN" memory-bill "$WORK/dense-tiny" --prefill-chunk-min 2048 --prefill-chunk-max 1024 >/dev/null 2>&1
check "inverted chunk bounds exit non-zero" "$([ $? -ne 0 ] && echo 1 || echo 0)"

# 3. Dense fixture text + JSON output, zero MLX startup.
DENSE_TXT="$("$BIN" memory-bill "$WORK/dense-tiny" --ctx-size 4096 --kv-quant 8 2>"$WORK/dense.err")"
RC=$?
check "dense text exits 0" "$([ "$RC" -eq 0 ] && echo 1 || echo 0)"
check "dense text shows FITS" "$(echo "$DENSE_TXT" | grep -q 'verdict:.*FITS' && echo 1 || echo 0)"
check "dense text has clean silent stderr (no [mem] or info logs)" "$([ ! -s "$WORK/dense.err" ] && echo 1 || echo 0)"

DENSE_JSON="$("$BIN" memory-bill "$WORK/dense-tiny" --ctx-size 4096 --kv-quant 4 --json 2>/dev/null)"
RC=$?
check "dense json exits 0" "$([ "$RC" -eq 0 ] && echo 1 || echo 0)"
check "dense json validates fields" "$(python3 -I -c '
import json, sys
d = json.loads(sys.argv[1])
assert d["admission"]["fits"] is True
assert d["kv_bits"] == 4
assert d["breakdown"]["weights_resident_total_bytes"] == 32 * 1024 * 1024
assert d["admission"]["effective_context_tokens"] == 4096
assert d["admission"]["admitted_chunk_rows"] >= 512
' "$DENSE_JSON" && echo 1 || echo 0)"

# 4. Dense fixture refusal: --ctx-size past window still prints refusal breakdown and exits 1.
OVER_JSON="$("$BIN" memory-bill "$WORK/dense-tiny" --ctx-size 999999 --json 2>/dev/null)"
RC=$?
check "over-window refusal exits 1" "$([ "$RC" -eq 1 ] && echo 1 || echo 0)"
check "over-window refusal prints JSON breakdown + reason" "$(python3 -I -c '
import json, sys
d = json.loads(sys.argv[1])
assert d["admission"]["fits"] is False
assert d["admission"]["refusal_reason"]
assert d["breakdown"]["weights_resident_total_bytes"] == 32 * 1024 * 1024
' "$OVER_JSON" && echo 1 || echo 0)"

# 5. Static-bill MoE fixture: S6 margin, --vision vs --no-vision, and tight --memory-budget-gb refusal.
SB_VIS="$("$BIN" memory-bill "$WORK/static-bill-tiny" --vision --json 2>/dev/null)"
RC=$?
check "static-bill fixture (--vision) exits 0" "$([ "$RC" -eq 0 ] && echo 1 || echo 0)"
check "static-bill json verifies engine, S6 margin, and vision weights" "$(python3 -I -c '
import json, sys
d = json.loads(sys.argv[1])
assert d["engine"] == "cooler_static_bill"
assert d["admission"]["fits"] is True
assert d["vision"] is True
assert d["breakdown"]["weights_trunk_bytes"] == 16 * 1024 * 1024
assert d["breakdown"]["weights_vision_bytes"] == 4 * 1024 * 1024
assert d["breakdown"]["margin_bytes"] in (128 * 1024 * 1024, 256 * 1024 * 1024)
assert d["admission"]["admitted_chunk_rows"] >= 512
' "$SB_VIS" && echo 1 || echo 0)"

SB_NOVIS="$("$BIN" memory-bill "$WORK/static-bill-tiny" --no-vision --json 2>/dev/null)"
RC=$?
check "static-bill fixture (--no-vision) exits 0" "$([ "$RC" -eq 0 ] && echo 1 || echo 0)"
check "static-bill --no-vision zeroes vision weights" "$(python3 -I -c '
import json, sys
d = json.loads(sys.argv[1])
assert d["vision"] is False
assert d["breakdown"]["weights_vision_bytes"] == 0
' "$SB_NOVIS" && echo 1 || echo 0)"

SB_TIGHT="$("$BIN" memory-bill "$WORK/static-bill-tiny" --memory-budget-gb 0.1 --no-vision --json 2>/dev/null)"
RC=$?
check "tight --memory-budget-gb refusal exits 1" "$([ "$RC" -eq 1 ] && echo 1 || echo 0)"
check "tight --memory-budget-gb refusal reports reason and min_budget_gb" "$(python3 -I -c '
import json, sys
d = json.loads(sys.argv[1])
assert d["admission"]["fits"] is False
assert d["admission"]["refusal_reason"]
assert d["admission"]["min_budget_gb"] is not None
' "$SB_TIGHT" && echo 1 || echo 0)"

# 6. Step-5 synthetic static-bill fixture: halved F32 sparse_indexer_w, skipped ssmax_s,
#    vision/MTP toggle accounting, kv-quant shrinking per-token KV, and tight-budget refusal.
S5_FULL="$("$BIN" memory-bill "$WORK/step5-tiny" --vision --mtp --kv-quant 8 --json 2>/dev/null)"
RC=$?
check "step5 fixture (--vision --mtp --kv-quant 8) exits 0" "$([ "$RC" -eq 0 ] && echo 1 || echo 0)"
check "step5 json verifies cooler_static_bill, halved F32 sparse_indexer_w, vision, and MTP weights" "$(python3 -I -c '
import json, sys
d = json.loads(sys.argv[1])
assert d["engine"] == "cooler_static_bill", d["engine"]
assert d["admission"]["fits"] is True, d["admission"]
assert d["vision"] is True
# 12 MiB embed + 1 MiB halved F32 sparse_indexer_w (2 MiB on disk -> 1 MiB BF16); ssmax_s skipped; routed experts streamed.
assert d["breakdown"]["weights_trunk_bytes"] == 13 * 1024 * 1024, d["breakdown"]["weights_trunk_bytes"]
assert d["breakdown"]["weights_vision_bytes"] == 3 * 1024 * 1024, d["breakdown"]["weights_vision_bytes"]
assert d["breakdown"]["weights_mtp_bytes"] == 2 * 1024 * 1024, d["breakdown"]["weights_mtp_bytes"]
assert d["admission"]["admitted_chunk_rows"] >= 512
' "$S5_FULL" && echo 1 || echo 0)"

S5_STRIP="$("$BIN" memory-bill "$WORK/step5-tiny" --no-vision --no-mtp --kv-quant 4 --json 2>/dev/null)"
RC=$?
check "step5 fixture (--no-vision --no-mtp --kv-quant 4) exits 0" "$([ "$RC" -eq 0 ] && echo 1 || echo 0)"
check "step5 --no-vision --no-mtp zeroes vision/MTP weights and --kv-quant 4 shrinks kv_bytes_per_token" "$(python3 -I -c '
import json, sys
full = json.loads(sys.argv[1])
strip = json.loads(sys.argv[2])
assert strip["vision"] is False
assert strip["breakdown"]["weights_vision_bytes"] == 0, strip["breakdown"]
assert strip["breakdown"]["weights_mtp_bytes"] == 0, strip["breakdown"]
assert strip["breakdown"]["kv_bytes_per_token"] < full["breakdown"]["kv_bytes_per_token"], (strip["breakdown"], full["breakdown"])
' "$S5_FULL" "$S5_STRIP" && echo 1 || echo 0)"

S5_TIGHT="$("$BIN" memory-bill "$WORK/step5-tiny" --memory-budget-gb 0.1 --no-vision --no-mtp --json 2>/dev/null)"
RC=$?
check "step5 tight --memory-budget-gb refusal exits 1" "$([ "$RC" -eq 1 ] && echo 1 || echo 0)"
check "step5 tight --memory-budget-gb refusal reports reason and min_budget_gb" "$(python3 -I -c '
import json, sys
d = json.loads(sys.argv[1])
assert d["admission"]["fits"] is False
assert d["admission"]["refusal_reason"]
assert d["admission"]["min_budget_gb"] is not None
' "$S5_TIGHT" && echo 1 || echo 0)"

echo "PASS=$PASS FAIL=$FAIL"
[ "$FAIL" -eq 0 ]
