#!/bin/bash
# The loop-speed-joined build's GPU gate on the real pack and the B-200 export, at the eval's config (--loop-depth 2,
# LoopCD off, DSpark on, --ssd-budget-gb 80, --ctx-size 36864, prefix cache off), every boot under the GPU lock:
#   old1   the deployed, VALIDATED 91e18da6 bundle (OLD), one request at a time: the references
#   new1   this branch's sushi (NEW, packed with OLD's own MLX libraries and metallib, so the arms differ only in the
#          binary), one request at a time: every reply must be old1's bytes (the loop-speed gate's check), and its speed
#   new3   NEW at --max-concurrent 3 (joined rows, route speculation over them): each prompt alone, two at once and
#          three at once, greedy and seeded temperature 1: every reply must be old1's bytes and its own solo bytes;
#          the aggregate tok/s at 1, 2 and 3
#   new3j2 new3 with --dspark-join 2: two DSpark requests decode as joined plain rows instead of drafting in turn
# Exit 0 only when every comparison is byte-identical and every boot ran.
#
#   usage: gate/loop-speed-joined/run.sh [quick|full|pack]     quick (default, ~25 min): 6 requests per seq arm, the
#          rows arms greedy and seeded; full: + DSpark-off twins, a second turn, a direct request, a second seed
#          pack: only (re)build the NEW bundle, then exit
# Env (defaults in brackets): NEW_BIN [<worktree>/zig-out/bin/sushi], NEW_BUNDLE [<worktree>/zig-out/gate-bundle],
# OLD_BUNDLE [~/.local/share/sushi-loop-181-cd-dspark], PACK [${SUSHI_MODELS_DIR:-~/.sushi/models}/beamster/
# DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw], EXP [~/kforge-mlxtrainer/runs/loop-sft-r3-B/export-000200],
# OUT [~/.sushi/runs/loop-speed-joined-gate-<time>], PORT [12467], SSD [80], ARMS [old1 new1 new3 new3j2],
# LOCK [~/kforge-mlxtrainer/tree-main/tools/with_gpu_lock.sh; none: run unlocked].
set -uo pipefail
G=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$G/../.." && pwd)
plan=${1:-quick}
case $plan in quick | full | pack) ;; *) echo "usage: $0 [quick|full|pack]"; exit 2 ;; esac
NEW_BIN=${NEW_BIN:-$ROOT/zig-out/bin/sushi}
NEW_BUNDLE=${NEW_BUNDLE:-$ROOT/zig-out/gate-bundle}
OLD_BUNDLE=${OLD_BUNDLE:-$HOME/.local/share/sushi-loop-181-cd-dspark}
export PACK=${PACK:-${SUSHI_MODELS_DIR:-$HOME/.sushi/models}/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw}
export EXP=${EXP:-$HOME/kforge-mlxtrainer/runs/loop-sft-r3-B/export-000200}
export PORT=${PORT:-12467} SSD=${SSD:-80}
LOCK=${LOCK-$HOME/kforge-mlxtrainer/tree-main/tools/with_gpu_lock.sh}
read -r -a arms <<< "${ARMS:-old1 new1 new3 new3j2}"
OLD=$OLD_BUNDLE/sushi
NEW=$NEW_BUNDLE/sushi

# NEW in a bundle of its own beside OLD's MLX libraries (read, never written).
pack() {
  [ -x "$NEW_BIN" ] && [ -f "$OLD_BUNDLE/lib/libmlxc.dylib" ] || { echo "missing $NEW_BIN or $OLD_BUNDLE/lib"; return 2; }
  rm -rf "$NEW_BUNDLE"
  mkdir -p "$NEW_BUNDLE/lib"
  cp "$NEW_BIN" "$NEW"
  cp "$OLD_BUNDLE"/lib/* "$NEW_BUNDLE/lib/"
  chmod u+w "$NEW" "$NEW_BUNDLE"/lib/*
  install_name_tool -change @rpath/libmlxc.dylib @executable_path/lib/libmlxc.dylib "$NEW"
  local w
  w=$(otool -L "$NEW" | awk '/libwebp/ && !/@executable_path/ {print $1}')
  [ -n "$w" ] && install_name_tool -change "$w" @executable_path/lib/libwebp.dylib "$NEW"
  codesign --force --sign - "$NEW" || return 2
  "$NEW" --version > /dev/null || { echo "the NEW bundle does not run"; return 2; }
  echo "$(git -C "$ROOT" rev-parse HEAD 2>/dev/null) $(shasum -a 256 "$NEW_BIN" | cut -c1-16) from $NEW_BIN, lib/ of $OLD_BUNDLE" > "$NEW_BUNDLE/STAMP"
  echo "packed $NEW_BUNDLE: $(cat "$NEW_BUNDLE/STAMP")"
}
if [ "$plan" = pack ]; then pack; exit $?; fi
# A bundle older than the binary is packed again.
if [ ! -x "$NEW" ] || [ "$NEW_BIN" -nt "$NEW" ]; then pack || exit 2; fi
for f in "$OLD" "$PACK/config.json" "$EXP/loop.json"; do
  [ -e "$f" ] || { echo "missing $f"; exit 2; }
done
OUT=${OUT:-$HOME/.sushi/runs/loop-speed-joined-gate-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"
t0=$(date +%s)
{
  echo "loop-speed-joined gate ($plan) $(date '+%F %T') on $(hostname -s): arms ${arms[*]}"
  echo "OLD $OLD ($(/usr/bin/python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["commit"])' "$OLD_BUNDLE/guest.json" 2>/dev/null))"
  echo "NEW $NEW ($(cat "$NEW_BUNDLE/STAMP" 2>/dev/null))"
  echo "PACK $PACK"
  echo "EXP $EXP (--loop-depth 2, LoopCD off, DSpark on, --ssd-budget-gb $SSD, --ctx-size 36864, prefix cache off)"
} | tee -a "$OUT/RESULTS"

locked() { # tag cmd...
  local tag=$1
  shift
  if [ -n "$LOCK" ] && [ -x "$LOCK" ]; then "$LOCK" "lsjgate-$tag" -- "$@"; else "$@"; fi
}
fails=0
serve() { # tag sushi shape flags...
  local tag=$1 sushi=$2 shape=$3
  shift 3
  locked "$tag" bash "$G/serve.sh" "$OUT" "$tag" "$sushi" "$shape" "$plan" "$@" || { echo "SERVER FAILED $tag" | tee -a "$OUT/RESULTS"; fails=$((fails + 1)); return 1; }
}
check() { /usr/bin/python3 -I "$G/check.py" "$OUT" "$@" || fails=$((fails + 1)); }

for arm in "${arms[@]}"; do
  case $arm in
    old1) serve old1 "$OLD" seq ;;
    new1) serve new1 "$NEW" seq && check identity old1 new1 ;;
    new3) serve new3 "$NEW" rows --max-concurrent 3 && check rows old1 new3 ;;
    new3j2) serve new3j2 "$NEW" rows --max-concurrent 3 --dspark-join 2 && check rows old1 new3j2 ;;
    *) echo "unknown arm $arm" | tee -a "$OUT/RESULTS"; fails=$((fails + 1)) ;;
  esac
done
n_same=$(grep -c ' SAME ' "$OUT/RESULTS")
n_diff=$(grep -cE ' DIFF | MISSING |FAILED' "$OUT/RESULTS")
verdict=$([ "$fails" = 0 ] && [ "$n_diff" = 0 ] && [ "$n_same" -gt 0 ] && echo PASS || echo FAIL)
echo "$verdict: $n_same comparisons byte-identical, $n_diff different or missing, $fails failed steps; $(( ($(date +%s) - t0) / 60 )) min; $OUT/RESULTS" | tee -a "$OUT/RESULTS"
grep -E ' SPEED | AGG ' "$OUT/RESULTS"
[ "$verdict" = PASS ]
