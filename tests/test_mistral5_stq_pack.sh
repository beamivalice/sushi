#!/usr/bin/env bash
# sushi-test: tier=pack pack=default
# Mistral 5 STQ experts end to end on the tiny consolidated source (MISTRAL5_STQ_SRC_TINY, written by
# tests/dump_mistral5_stq_fixture.py): `bento pack-mistral5` writes the lossless pack and two STQ packs (K4 and K2,
# identity Hessians) of the same source, whose dense trunks are the same bytes. The lossless pack is the teacher
# (`kld capture`), so each STQ pack's KLD (`kld compare`) is its experts' rounding alone: above zero, below 0.05 at K4,
# and lower at K4 than at K2. The STQ shards are pair-major, with no up projection.
set -euo pipefail
cd "$(dirname "$0")/.."
. tests/private_cache.sh
SRC=${MISTRAL5_STQ_SRC_TINY:-${SUSHI_MODELS_DIR:-$HOME/.sushi/models}/tiny-models/mistral5-stq-src-tiny}
[ -d "$SRC" ] || { echo "SKIP: no fixture at $SRC"; exit 3; }
BIN=${SUSHI_BIN:-zig-out/bin/sushi}
BENTO=${BENTO_BIN:-$(dirname "$BIN")/bento}
RUN=$(mktemp -d)
trap 'rm -rf "$RUN"' EXIT
ids() { seq 0 39 | awk -v w="$1" '{ printf "%s%d", (NR > 1 ? "," : "1,"), 3 + (w * 37 + $1 * 101) % 1000 }'; }
for w in $(seq 0 3); do printf '{"id":"p%d","prompt_ids":[%s]}\n' "$w" "$(ids "$w")"; done > "$RUN/prompts.jsonl"
step() { local name=$1; shift; "$@" > "$RUN/$name.log" 2>&1 || { echo "FAIL: $name"; tail -5 "$RUN/$name.log"; exit 1; }; }

step lossless "$BENTO" pack-mistral5 --model "$SRC" --out "$RUN/mxfp4"
for k in 4 2; do step "k$k" "$BENTO" pack-mistral5 --model "$SRC" --out "$RUN/k$k" --experts stq --identity-hessian --experts-k "$k"; done
python3 - "$RUN" <<'PY' || { echo "FAIL: pack layout"; exit 1; }
import glob, json, struct, sys
run = sys.argv[1]
def headers(d):
    for f in sorted(glob.glob(d + '/consolidated-*.safetensors')):
        raw = open(f, 'rb').read(1 << 20)
        yield json.loads(raw[8:8 + struct.unpack('<Q', raw[:8])[0]])
params = json.load(open(run + '/k4/params.json'))
assert params['sushi_mistral5_pack']['expert_format'] == 'stq', params['sushi_mistral5_pack']
assert params['expert_quant']['tile_order'] == 'pair_major' and params['expert_quant']['hessian'] == 'identity'
keys = [k for h in headers(run + '/k4') for k in h if k != '__metadata__']
assert any(k.endswith('.gate_proj.g0.trellis_pm') for k in keys) and any(k.endswith('.down_proj.g0.trellis_pm') for k in keys)
assert not any('switch_mlp.up_proj' in k or k.endswith('.trellis') or (k.startswith('layers.') and '.experts.' in k) for k in keys)
assert any(k.startswith('mtp_layers.0.experts.') for k in keys)
dense = lambda d: {k: v['shape'] for h in headers(d) for k, v in h.items() if '.experts.' not in k and 'switch_mlp' not in k and not k.startswith('__')}
assert dense(run + '/k4') == dense(run + '/mxfp4')
PY
step teacher "$BIN" kld capture --model "$RUN/mxfp4" --prompts "$RUN/prompts.jsonl" --out "$RUN/teacher" --tokens 32 --no-template --no-mtp
for k in 4 2; do step "compare$k" "$BIN" kld compare --model "$RUN/k$k" --fixture "$RUN/teacher" --json "$RUN/k$k.json" --no-mtp; done
python3 - "$RUN" <<'PY' || exit 1
import json, sys
run = sys.argv[1]
k4, k2 = (json.load(open(f'{run}/k{k}.json')) for k in (4, 2))
assert k4['positions'] == 128, k4['positions']
ok = 0 < k4['mean_kld'] < 0.05 and k4['mean_kld'] < k2['mean_kld']
print(('PASS' if ok else 'FAIL') + f": STQ K4 mean KLD {k4['mean_kld']:.6f}, K2 {k2['mean_kld']:.6f} against the lossless pack over 128 positions")
sys.exit(0 if ok else 1)
PY
