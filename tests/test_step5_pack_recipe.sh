#!/usr/bin/env bash
# sushi-test: tier=pack pack=default
# The Step-5-Preview STQ pack recipe end to end on the tiny BF16 source (STEP5_BF16_TINY_STQ), every command as the
# release run takes it: the BF16 teacher (`kld capture --kv-quant off`), the layer-major calibration capture, the STQ
# pair-major encode (PAIR1 K4 experts, K6 SPEC1 trunk), a stop and `--resume` back to the uninterrupted pack's exact
# bytes, `sushi repack` confirming the pack is already pair-major, dense-prefix / trailing-dense verification, and that
# pack loaded and scored against the teacher (`kld compare --kv-quant 8`). The tiny's weights are random, so no KLD
# ceiling is asserted.
set -euo pipefail
cd "$(dirname "$0")/.."
. tests/private_cache.sh
SRC=${STEP5_BF16_TINY_STQ:-${SUSHI_MODELS_DIR:-$HOME/.sushi/models}/test-fixtures/step5-bf16-tiny-stq}
[ -d "$SRC" ] || SRC=${SUSHI_MODELS_DIR:-$HOME/.sushi/models}/tiny-models/step5-bf16-tiny-stq
[ -d "$SRC" ] || { echo "SKIP: no fixture at $SRC"; exit 3; }
BIN=${SUSHI_BIN:-zig-out/bin/sushi}
RUN=$(mktemp -d)
trap 'rm -rf "$RUN"' EXIT

# Generate vocab-safe prompt and calibration window token IDs avoiding BOS/EOS/image_token_id.
python3 - "$SRC/config.json" "$RUN" <<'PY'
import json, pathlib, sys
cfg = json.loads(pathlib.Path(sys.argv[1]).read_text())
text = cfg.get("text_config", cfg)
vocab = int(text["vocab_size"])
avoid = {0, 1, 2, int(cfg.get("image_token_id", -1))}
eos = text.get("eos_token_id", [])
avoid.update(eos if isinstance(eos, list) else [eos])
pool = [i for i in range(8, min(vocab, 65536)) if i not in avoid]
assert len(pool) >= 64, f"vocab pool too small: {len(pool)}"
def seq_ids(w, n):
    return [pool[(w * 37 + i * 101) % len(pool)] for i in range(n)]
run = pathlib.Path(sys.argv[2])
with (run / "prompts.jsonl").open("w") as f:
    for w in range(4):
        f.write(json.dumps({"id": f"p{w}", "prompt_ids": seq_ids(w + 500, 40)}) + "\n")
with (run / "windows.jsonl").open("w") as f:
    for w in range(32):
        f.write(json.dumps({"id": f"w{w:02d}", "prompt_ids": seq_ids(w, 48)}) + "\n")
PY

step() { local name=$1; shift; "$@" > "$RUN/$name.log" 2>&1 || { echo "FAIL: $name"; tail -20 "$RUN/$name.log"; exit 1; }; }

CTX=$(python3 -c 'import json, sys; c = json.load(open(sys.argv[1])); t = c.get("text_config", c); print(min(8192, int(t.get("max_position_embeddings", 2048))))' "$SRC/config.json")
step teacher "$BIN" kld capture --model "$SRC" --prompts "$RUN/prompts.jsonl" --out "$RUN/teacher" --tokens 32 --top-k 10 \
    --label step5-recipe --kv-quant off --ctx-size "$CTX"
step capture "$BIN" kld capture --model "$SRC" --prompts "$RUN/windows.jsonl" --out "$RUN/cap" --tokens 1 --no-template \
    --layer-major

# Verify calib/ holds mlp-in/route only on MoE layers (skipping dense prefix and trailing dense layer).
python3 - "$SRC/config.json" "$RUN/cap/calib" <<'PY'
import json, pathlib, sys
cfg = json.loads(pathlib.Path(sys.argv[1]).read_text())
text = cfg.get("text_config", cfg)
n_layers = int(text["num_hidden_layers"])
moe = set(int(x) for x in text["moe_layers_enum"].split(",") if x.strip())
calib = pathlib.Path(sys.argv[2])
assert (calib / "trunk-head.safetensors").is_file()
assert (calib / "tokens.bin").is_file()
assert (calib / "layout.json").is_file()
for l in range(n_layers):
    assert (calib / f"trunk-{l:02d}.safetensors").is_file(), f"missing trunk-{l:02d}"
    for pat in (f"mlp-in-{l:02d}.bf16", f"route-{l:02d}.u16", f"route-w-{l:02d}.f32"):
        p = calib / pat
        if l in moe:
            assert p.is_file(), f"missing {pat} on MoE layer {l}"
        else:
            assert not p.exists(), f"unexpected {pat} on dense layer {l}"
PY

encode=("$BIN" convert exl3 --model "$SRC" --capture "$RUN/cap/calib" --out "$RUN/pack" --expert-codebook stq-pair1 \
    --experts-k 4 --trunk stq --trunk-k 5)
step encode "${encode[@]}"
(cd "$RUN/pack" && shasum -a 256 ./*.json ./*.safetensors) > "$RUN/pack.sha256"
first=$(ls "$RUN/pack" | grep '^model-layer-' | sed -n 1p)
rm "$RUN/pack/config.json" "$RUN/pack/model.safetensors.index.json" "$RUN/pack/$first" \
    "$RUN/pack/model-trunk-00.safetensors" "$RUN/pack/model-globals.safetensors"
step resume "${encode[@]}" --resume
(cd "$RUN/pack" && shasum -a 256 -c --quiet "$RUN/pack.sha256") || { echo "FAIL: the resumed pack differs"; exit 1; }

step repack "$BIN" repack "$RUN/pack"
grep -q 'is already pair-major' "$RUN/repack.log" || { echo "FAIL: the converted pack is not pair-major: a repack had work to do"; tail -5 "$RUN/repack.log"; exit 1; }

order=$(python3 - "$SRC/config.json" "$RUN/pack" <<'PY'
import glob, json, pathlib, struct, sys
cfg = json.loads(pathlib.Path(sys.argv[1]).read_text())
text = cfg.get("text_config", cfg)
n_layers = int(text["num_hidden_layers"])
moe = set(int(x) for x in text["moe_layers_enum"].split(",") if x.strip())
pack = pathlib.Path(sys.argv[2])
pack_cfg = json.loads((pack / "config.json").read_text())
assert pack_cfg["expert_quant"]["tile_order"] == "pair_major", pack_cfg["expert_quant"]
assert pack_cfg["trunk_quant"]["k"] == 6, pack_cfg["trunk_quant"]
# Verify trunk policy: q/o/dense_mlp/share_expert at K5 (n=80), lm_head & embed at K6 (n=96), k_proj & v_proj BF16.
def shard_head(path):
    raw = path.read_bytes()[:1 << 20]
    return json.loads(raw[8:8 + struct.unpack("<Q", raw[:8])[0]])
gh = shard_head(pack / "model-globals.safetensors")
assert gh["lm_head.trellis"]["shape"][2] == 96, gh["lm_head.trellis"]
assert gh["model.embed_tokens.trellis"]["shape"][2] == 96, gh["model.embed_tokens.trellis"]
t0 = shard_head(pack / "model-trunk-00.safetensors")
assert t0["model.layers.0.self_attn.q_proj.trellis"]["shape"][2] == 80, t0["model.layers.0.self_attn.q_proj.trellis"]
assert t0["model.layers.0.self_attn.o_proj.trellis"]["shape"][2] == 80, t0["model.layers.0.self_attn.o_proj.trellis"]
assert t0["model.layers.0.self_attn.k_proj.weight"]["dtype"] == "BF16", t0["model.layers.0.self_attn.k_proj.weight"]
assert t0["model.layers.0.self_attn.v_proj.weight"]["dtype"] == "BF16", t0["model.layers.0.self_attn.v_proj.weight"]
assert "model.layers.0.self_attn.k_proj.trellis" not in t0
seen = set()
layer_files = sorted(glob.glob(str(pack / "model-layer-*.safetensors")))
assert len(layer_files) == len(moe), (len(layer_files), len(moe))
for l in range(n_layers):
    lf = pack / f"model-layer-{l:02d}.safetensors"
    tf = pack / f"model-trunk-{l:02d}.safetensors"
    assert tf.is_file(), f"missing {tf}"
    if l in moe:
        assert lf.is_file(), f"missing {lf}"
        raw = lf.read_bytes()[:1 << 20]
        head = json.loads(raw[8:8 + struct.unpack("<Q", raw[:8])[0]])
        assert any(k.endswith(".trellis_pm") for k in head), lf
        assert not any(k.endswith(".trellis") for k in head), lf
        seen.add(head["__metadata__"]["tile_order"])
    else:
        assert not lf.exists(), f"unexpected expert shard on dense layer {l}"
print(",".join(sorted(seen)))
PY
)
[ "$order" = pair_major ] || { echo "FAIL: layer shards stamp tile_order '$order', want pair_major"; exit 1; }

step compare "$BIN" kld compare --model "$RUN/pack" --fixture "$RUN/teacher" --kv-quant 8 --json "$RUN/kld.json"
positions=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["positions"])' "$RUN/kld.json")
[ "$positions" = 128 ] || { echo "FAIL: compare scored $positions positions, want 128"; exit 1; }
echo "PASS: teacher, layer-major capture, STQ pair-major encode, resume byte-identity, repack, compare over $positions positions"
