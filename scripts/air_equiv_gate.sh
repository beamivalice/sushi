#!/usr/bin/env bash
# 3-stage CPU-only LLVM AIR equivalence & zero-overhead gate for Track 3 Core+Hook refactors.
#
# Stage 0 (Mutant Control):
#   Emits refactored .metal sources for PairPrepPolicy, PairSplitPrepPolicy, and SwigluClampPolicy,
#   injects a 1-op synthetic mutation inside each hook body, and asserts
#   `insight air --equiv ... --mutant --math-mode safe --fc <live_fc> --json` exits 0 (`DIFF`).
#
# Stage 1 (Zero-Overhead Refactor Proof):
#   Compares pre-refactor BASE_METALLIB vs refactored CAND_METALLIB across all 27 refactored
#   `metallib_trellis_rg` kernels via `insight air --equiv ... --fc <live_fc> --json` and asserts
#   exit 0 (`EQUIV`), identical SHA-256, 0 extra AIR instructions, 0 extra spills, identical tg_bytes.
#
# Stage 2 (Mem-Audit):
#   Runs `insight air --mem-audit` on refactored kernels in BASE_METALLIB vs CAND_METALLIB
#   and asserts 0 new defects.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${INSIGHT_BIN:-}" ]]; then
  INSIGHT_BIN="$(command -v insight 2>/dev/null || true)"
fi
BASE_METALLIB="${BASE_METALLIB:-$ROOT_DIR/zig-out/lib/sushi.metallib.base}"
CAND_METALLIB="${CAND_METALLIB:-$ROOT_DIR/zig-out/lib/sushi.metallib}"
CAND_MANIFEST="${CAND_MANIFEST:-$ROOT_DIR/zig-out/lib/sushi.metallib.manifest.json}"
GEN_METALLIB="${GEN_METALLIB:-}"

if [[ -z "$INSIGHT_BIN" || ! -x "$INSIGHT_BIN" ]]; then
  echo "error: INSIGHT_BIN not found/executable (set INSIGHT_BIN=/path/to/insight or put insight on PATH)" >&2
  exit 2
fi
if [[ ! -f "$BASE_METALLIB" ]]; then
  echo "error: BASE_METALLIB not found: $BASE_METALLIB (pass BASE_METALLIB=/path/to/pre-refactor/sushi.metallib)" >&2
  exit 2
fi
if [[ ! -f "$CAND_METALLIB" ]]; then
  echo "error: CAND_METALLIB not found: $CAND_METALLIB (run zig build -Doptimize=ReleaseFast first)" >&2
  exit 2
fi
BASE_REAL="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$BASE_METALLIB")"
CAND_REAL="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$CAND_METALLIB")"
if [[ "$BASE_REAL" == "$CAND_REAL" && "${ALLOW_SAME_METALLIB:-0}" != "1" ]]; then
  echo "error: BASE_METALLIB and CAND_METALLIB resolve to the same file ($BASE_REAL); refusing vacuous self-comparison" >&2
  exit 2
fi

if [[ -z "$GEN_METALLIB" && -f "$CAND_MANIFEST" ]]; then
  GEN_METALLIB="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("gen_metallib",""))' "$CAND_MANIFEST" 2>/dev/null || true)"
  if [[ -n "$GEN_METALLIB" && "$GEN_METALLIB" != /* ]]; then
    GEN_METALLIB="$(dirname "$CAND_MANIFEST")/$GEN_METALLIB"
  fi
fi
if [[ ! -f "$GEN_METALLIB" || ! -x "$GEN_METALLIB" ]]; then
  GEN_METALLIB="$(ls -t "$ROOT_DIR"/.zig-cache/o/*/gen-metallib 2>/dev/null | sed -n '1p' || true)"
fi
if [[ ! -f "$GEN_METALLIB" || ! -x "$GEN_METALLIB" ]]; then
  echo "error: could not locate gen-metallib binary (set GEN_METALLIB=... or run zig build -Doptimize=ReleaseFast)" >&2
  exit 2
fi

TMPDIR_GATE="$(mktemp -d "${TMPDIR:-/tmp}/sushi_air_equiv_gate.XXXXXX")"
trap 'rm -rf "$TMPDIR_GATE"' EXIT

echo "=== AIR Equivalence Gate ==="
echo "  insight:      $INSIGHT_BIN ($("$INSIGHT_BIN" version 2>/dev/null || echo unknown))"
echo "  base:         $BASE_METALLIB"
echo "  candidate:    $CAND_METALLIB"
echo "  gen-metallib: $GEN_METALLIB"
echo ""

# ---------------------------------------------------------------------------
# Stage 0: Mutant Control (all 3 Core+Hook policies)
# ---------------------------------------------------------------------------
echo "=== Stage 0: Mutant Control (Hook Liveness Proof) ==="

run_mutant_case() {
  local label="$1"
  local fn_name="$2"
  local fc_spec="$3"
  local find_str="$4"
  local repl_str="$5"

  local orig_metal="$TMPDIR_GATE/${label}_orig.metal"
  local mut_metal="$TMPDIR_GATE/${label}_mut.metal"
  local out_json="$TMPDIR_GATE/${label}_mutant.json"

  "$GEN_METALLIB" --single-kernel "$fn_name" "$orig_metal"

  python3 - "$orig_metal" "$mut_metal" "$find_str" "$repl_str" <<'PY'
import sys
src_path, dst_path, old, new = sys.argv[1:5]
data = open(src_path, "r").read()
count = data.count(old)
if count == 0:
    sys.stderr.write(f"error: mutant anchor not found in {src_path}: {old!r}\n")
    sys.exit(2)
mutated = data.replace(old, new, 1)
open(dst_path, "w").write(mutated)
PY

  "$INSIGHT_BIN" air --equiv "$orig_metal:$fn_name" "$mut_metal:$fn_name" \
    --mutant --math-mode safe --fc "$fc_spec" --json > "$out_json"

  python3 - "$label" "$out_json" <<'PY'
import json, sys
label, path = sys.argv[1:3]
r = json.load(open(path))
verdict = r.get("verdict")
equiv = r.get("equiv")
gate_pass = r.get("gate_pass")
a = r.get("a", {})
b = r.get("b", {})
sha_a = a.get("sha256", "")
sha_b = b.get("sha256", "")
inst_a = a.get("inst_count", -1)
inst_b = b.get("inst_count", -1)
if verdict != "DIFF" or equiv is not False or gate_pass is not True or not sha_a or sha_a == sha_b:
    sys.stderr.write(f"FAIL Stage 0 ({label}): expected DIFF, got {json.dumps(r)}\n")
    sys.exit(1)
print(f"  [PASS] {label:<20} verdict={verdict} sha_a={sha_a[:12]} sha_b={sha_b[:12]} inst={inst_a}->{inst_b} (delta={inst_b - inst_a:+d})")
PY
}

run_mutant_case \
  "PairPrepPolicy" \
  "sushi_k_sushi_trellis_rg_pair__u8_f16_f16_u16_u16_u32_u32__f32_f32" \
  "i0=2,i1=1,i2=2,i3=8,i4=4096,i5=1536,i6=1,i7=0,i8=0,i46=1,i47=1,b59=1,b61=1" \
  "prepared[pw] = half((s0 + s2) * psc);" \
  "prepared[pw] = half((s0 + s2) * psc + 1.0f);"

run_mutant_case \
  "PairSplitPrepPolicy" \
  "sushi_k_sushi_rg_fold_pair_split__bf16_f16_f16_u16_u16_u32_u32_bf16_u32_bf16_bf16_u32_bf16_bf16_bf16__f32_f32_bf16" \
  "i0=1,i1=2,i2=8,i3=2560,i4=1024,i5=1,i46=1,i47=1,b59=1,b61=1" \
  "prepared[pw] = half((s0 + s2) * psc);" \
  "prepared[pw] = half((s0 + s2) * psc + 1.0f);"

run_mutant_case \
  "SwigluClampPolicy" \
  "sushi_k_sushi_trellis_rg_down__f32_f32_u16_f16_f16_f16_u32_u32__f16" \
  "i0=1,i1=2,i2=1536,i3=4096,i4=1,i5=0,i6=0,i41=7,i46=1,b59=1,b61=1" \
  "return min(g, lim);" \
  "return min(g, lim) + 1.0f;"

echo ""

# ---------------------------------------------------------------------------
# Stage 1: Zero-Overhead Refactor Proof (all 27 refactored trellis_rg kernels)
# ---------------------------------------------------------------------------
echo "=== Stage 1: Zero-Overhead Refactor Proof (BASE vs CAND metallib) ==="

FC_RG_PAIR="i0=2,i1=1,i2=2,i3=8,i4=4096,i5=1536,i6=1,i7=0,i8=0,i46=1,i47=1,b59=1,b61=1"
FC_RG_DOWN="i0=1,i1=2,i2=1536,i3=4096,i4=1,i5=0,i6=0,i41=7,i46=1,b59=1,b61=1"
FC_FZ_MID="i0=1536,i1=2,i2=1536,i3=7,i41=7"
FC_FOLD_PAIR="i0=1,i1=2,i2=8,i3=2560,i4=1024,i5=1,i46=1,i47=1,b59=1,b61=1"
FC_FOLD_DOWN="i0=1,i1=2,i2=1536,i3=4096,i4=1,i41=7,i46=1,b59=1,b61=1"

KERNELS_AND_FCS=(
  "sushi_k_sushi_trellis_rg_pair__u8_f16_f16_u16_u16_u32_u32__f32_f32|$FC_RG_PAIR"
  "sushi_k_sushi_trellis_rg_down__f32_f32_u16_f16_f16_f16_u32_u32__f16|$FC_RG_DOWN"
  "sushi_k_sushi_trellis_fz_mid__f32_f32_f16_f16_f16_u32_f16_f16_f16_f16_f16_u32_u32__f16_f16|$FC_FZ_MID"
  "sushi_k_sushi_trellis_fz_mid_snax__f32_f32_f16_f16_f16_u32_f32_f32_f16_f16_f16_u32_u32__f16_f16|$FC_FZ_MID"
  "sushi_k_sushi_trellis_fz_mid_lora__f32_f32_f16_f16_f16_u32_f16_f16_f16_f16_f16_f32_f32_u8_u8_f32s_f32s_i32s_i32s_i32s_i32s_u32__f16_f16_bf16|$FC_FZ_MID"
  "sushi_k_sushi_trellis_fz_mid_lora_snax__f32_f32_f16_f16_f16_u32_f32_f32_f16_f16_f16_f32_f32_u8_u8_f32s_f32s_i32s_i32s_i32s_i32s_u32__f16_f16_bf16|$FC_FZ_MID"
  "sushi_k_sushi_rg_fold_pair__bf16_f16_f16_u16_u16_u32_u32_bf16_u32_bf16_bf16_u32_bf16_bf16_bf16__f32_f32_bf16|$FC_FOLD_PAIR"
  "sushi_k_sushi_rg_fold_pair_logit__bf16_f16_f16_u16_u16_u32_u32_bf16_u32_bf16_bf16_u32_bf16_bf16_bf16_u32_bf16_bf16__f32_f32_bf16_bf16|$FC_FOLD_PAIR"
  "sushi_k_sushi_rg_fold_pair_split__bf16_f16_f16_u16_u16_u32_u32_bf16_u32_bf16_bf16_u32_bf16_bf16_bf16__f32_f32_bf16|$FC_FOLD_PAIR"
  "sushi_k_sushi_rg_fold_pair_split_logit__bf16_f16_f16_u16_u16_u32_u32_bf16_u32_bf16_bf16_u32_bf16_bf16_bf16_u32_bf16_bf16__f32_f32_bf16_bf16|$FC_FOLD_PAIR"
  "sushi_k_sushi_rg_fold_down__f32_f32_u16_f16_f16_f16_u32_u32_bf16_u32_bf16_bf16__f16_bf16|$FC_FOLD_DOWN"
  "sushi_k_sushi_gated_fold_pair__bf16_f16_f16_u16_u16_u32_bf16_u32_bf16_bf16_u32_bf16_bf16_bf16__f32_f32_bf16|$FC_FOLD_PAIR"
  "sushi_k_sushi_gated_fold_pair_logit__bf16_f16_f16_u16_u16_u32_bf16_u32_bf16_bf16_u32_bf16_bf16_bf16_u32_bf16_bf16__f32_f32_bf16_bf16|$FC_FOLD_PAIR"
  "sushi_k_sushi_rg_fold_pair_tr_simd__bf16_f16_f16_u16_u16_u32_u32_bf16_u16_f16_f16__f32_f32_f32|$FC_FOLD_PAIR"
  "sushi_k_sushi_rg_fold_pair_logit_tr_simd__bf16_f16_f16_u16_u16_u32_u32_bf16_u16_f16_f16_u32_bf16_bf16__f32_f32_f32_bf16|$FC_FOLD_PAIR"
  "sushi_k_sushi_rg_fold_pair_split_tr_simd__bf16_f16_f16_u16_u16_u32_u32_bf16_u16_f16_f16__f32_f32_f32|$FC_FOLD_PAIR"
  "sushi_k_sushi_rg_fold_pair_split_logit_tr_simd__bf16_f16_f16_u16_u16_u32_u32_bf16_u16_f16_f16_u32_bf16_bf16__f32_f32_f32_bf16|$FC_FOLD_PAIR"
  "sushi_k_sushi_rg_fold_down_tr_simd__f32_f32_u16_f16_f16_f16_u32_u32_bf16_u16_f16_f16_f32_f16_bf16__f16_f32|$FC_FOLD_DOWN"
  "sushi_k_sushi_gated_fold_pair_tr_simd__bf16_f16_f16_u16_u16_u32_bf16_u16_f16_f16__f32_f32_f32|$FC_FOLD_PAIR"
  "sushi_k_sushi_gated_fold_pair_logit_tr_simd__bf16_f16_f16_u16_u16_u32_bf16_u16_f16_f16_u32_bf16_bf16__f32_f32_f32_bf16|$FC_FOLD_PAIR"
  "sushi_k_sushi_rg_fold_pair_tr__bf16_f16_f16_u16_u16_u32_u32_bf16_u16_f16_f16__f32_f32_f32|$FC_FOLD_PAIR"
  "sushi_k_sushi_rg_fold_pair_logit_tr__bf16_f16_f16_u16_u16_u32_u32_bf16_u16_f16_f16_u32_bf16_bf16__f32_f32_f32_bf16|$FC_FOLD_PAIR"
  "sushi_k_sushi_rg_fold_pair_split_tr__bf16_f16_f16_u16_u16_u32_u32_bf16_u16_f16_f16__f32_f32_f32|$FC_FOLD_PAIR"
  "sushi_k_sushi_rg_fold_pair_split_logit_tr__bf16_f16_f16_u16_u16_u32_u32_bf16_u16_f16_f16_u32_bf16_bf16__f32_f32_f32_bf16|$FC_FOLD_PAIR"
  "sushi_k_sushi_rg_fold_down_tr__f32_f32_u16_f16_f16_f16_u32_u32_bf16_u16_f16_f16_f32_f16_bf16__f16_f32|$FC_FOLD_DOWN"
  "sushi_k_sushi_gated_fold_pair_tr__bf16_f16_f16_u16_u16_u32_bf16_u16_f16_f16__f32_f32_f32|$FC_FOLD_PAIR"
  "sushi_k_sushi_gated_fold_pair_logit_tr__bf16_f16_f16_u16_u16_u32_bf16_u16_f16_f16_u32_bf16_bf16__f32_f32_f32_bf16|$FC_FOLD_PAIR"
)

idx=0
for entry in "${KERNELS_AND_FCS[@]}"; do
  fn="${entry%%|*}"
  fc="${entry#*|}"
  out_json="$TMPDIR_GATE/equiv_${idx}.json"
  idx=$((idx + 1))

  "$INSIGHT_BIN" air --equiv "$BASE_METALLIB:$fn" "$CAND_METALLIB:$fn" --fc "$fc" --json > "$out_json"

  python3 - "$fn" "$out_json" <<'PY'
import json, sys
fn, path = sys.argv[1:3]
r = json.load(open(path))
verdict = r.get("verdict")
equiv = r.get("equiv")
gate_pass = r.get("gate_pass")
a = r.get("a", {})
b = r.get("b", {})
sha_a = a.get("sha256", "")
sha_b = b.get("sha256", "")
inst_a = a.get("inst_count", -1)
inst_b = b.get("inst_count", -1)
tg_a = a.get("tg_bytes", -1)
tg_b = b.get("tg_bytes", -1)
sp_a = a.get("alloca_bytes", 0)
sp_b = b.get("alloca_bytes", 0)
if verdict != "EQUIV" or equiv is not True or gate_pass is not True or not sha_a or sha_a != sha_b or inst_a <= 0 or inst_a != inst_b or tg_a != tg_b or sp_b > sp_a:
    sys.stderr.write(f"FAIL Stage 1 ({fn}): {json.dumps(r)}\n")
    sys.exit(1)
short_fn = fn.split("__", 1)[0].removeprefix("sushi_k_")
print(f"  [PASS] {short_fn:<38} sha={sha_b[:12]} inst={inst_b} (+0) tg={tg_b}B spills={sp_b}B")
PY
done

echo "  Stage 1 summary: ${#KERNELS_AND_FCS[@]}/${#KERNELS_AND_FCS[@]} kernels EQUIV (identical SHA-256, 0 extra AIR insts, identical tg_bytes)"
echo ""

# ---------------------------------------------------------------------------
# Stage 2: Mem-Audit (0 new defects vs pre-refactor BASE_METALLIB)
# ---------------------------------------------------------------------------
echo "=== Stage 2: Mem-Audit (0 New Defects) ==="

audit_filter_pair() {
  local tag="$1"
  local filt="$2"
  "$INSIGHT_BIN" air --mem-audit "$BASE_METALLIB" --filter "$filt" --format json > "$TMPDIR_GATE/base_${tag}.json"
  "$INSIGHT_BIN" air --mem-audit "$CAND_METALLIB" --filter "$filt" --format json > "$TMPDIR_GATE/cand_${tag}.json"
  python3 - "$tag" "$TMPDIR_GATE/base_${tag}.json" "$TMPDIR_GATE/cand_${tag}.json" <<'PY'
import json, sys
tag, base_p, cand_p = sys.argv[1:4]
b = json.load(open(base_p))
c = json.load(open(cand_p))
METRICS = (
    "i32_offset_overflows",
    "narrow_scalar_loop_loads",
    "misaligned_vec_dev_accesses",
    "tg_raw_hazards",
    "redundant_dev_loads",
    "dead_tg_globals",
    "dead_tg_bytes",
)
def by_kernel(doc):
    out = {}
    for k in doc.get("kernels", []):
        name = k.get("kernel") or k.get("name") or ""
        if not name:
            continue
        findings = k.get("findings") or []
        rec = {m: int(k.get(m, 0)) for m in METRICS}
        rec["findings"] = len(findings)
        out[name] = rec
    return out
bk = by_kernel(b)
ck = by_kernel(c)
if not ck or not bk:
    sys.stderr.write(f"FAIL Stage 2 ({tag}): empty mem-audit match (base={len(bk)}, cand={len(ck)})\n")
    sys.exit(1)
if set(bk.keys()) != set(ck.keys()):
    missing = sorted(set(bk.keys()) - set(ck.keys()))
    extra = sorted(set(ck.keys()) - set(bk.keys()))
    sys.stderr.write(f"FAIL Stage 2 ({tag}): kernel set mismatch (missing={missing}, extra={extra})\n")
    sys.exit(1)
regressions = 0
for name, cur in sorted(ck.items()):
    prev = bk[name]
    for key in (*METRICS, "findings"):
        if cur[key] > prev[key]:
            sys.stderr.write(f"FAIL Stage 2 ({tag}): {name} {key} increased {prev[key]} -> {cur[key]}\n")
            regressions += (cur[key] - prev[key])
if regressions > 0:
    sys.exit(1)
base_tot = sum(v["findings"] for v in bk.values())
cand_tot = sum(v["findings"] for v in ck.values())
print(f"  [PASS] mem-audit({tag}): {len(ck)} kernels checked, base_findings={base_tot}, cand_findings={cand_tot}, regressions=0")
PY
}

audit_filter_pair "rg_pair" "sushi_trellis_rg_pair__"
audit_filter_pair "rg_down" "sushi_trellis_rg_down__"
audit_filter_pair "fz_mid" "sushi_trellis_fz_mid"
audit_filter_pair "rg_fold" "sushi_rg_fold_"
audit_filter_pair "gated_fold_pair" "sushi_gated_fold_pair"

echo ""
echo "=== ALL 3 STAGES PASSED ==="
