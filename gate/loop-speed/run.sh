#!/bin/bash
# The loop-speed build's GPU gate and speed A/B on the real pack and export: OLD (the deployed, VALIDATED 91e18da6
# bundle) against NEW (this branch's ReleaseFast sushi, packed here with OLD's own MLX libraries and metallib so the
# arms differ only in the sushi binary). Each server takes the GPU lock on its own, and every arm gets the same
# requests in the same order (client.py), so every reply must be the same bytes.
#
#   usage: gate/loop-speed/run.sh [job...]      default: t2cd t3 nomtp pf      quick: t2cd
#   t2cd   the eval's launch (--loop-depth 2 --loopcd-omega 0.25 --loopcd-ref first), OLD then NEW, plan full:
#          greedy thinking x3 (DSpark on, and off per request), a restored second turn, a direct (LoopCD-off) request,
#          seeded temperature-1 x3 (on and off) and a second seed; NEW == OLD byte for byte, and the speed of each
#   t3     --loop-depth 3, plain loop (no LoopCD), OLD then NEW, plan full
#   nomtp  the eval's launch with --no-mtp (a load without DSpark), OLD then NEW, plan short
#   pf     NEW with --ssd-prefetch 65 against t2cd's NEW, plan short: the visit-ordered prefetch keeps the bytes; its speed
# Env (defaults in brackets): NEW_BIN [<worktree>/zig-out/bin/sushi], OLD_BUNDLE [~/.local/share/sushi-loop-181-cd-dspark],
# PACK [${SUSHI_MODELS_DIR:-~/.sushi/models}/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw], EXP [the r3-B
# export-000160, eval copy first], OUT [~/.sushi/runs/loop-speed-gate-<time>], PORT [12466], SSD [80],
# LOCK [~/kforge-mlxtrainer/tree-main/tools/with_gpu_lock.sh; none: run unlocked].
set -uo pipefail
G=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$G/../.." && pwd)
NEW_BIN=${NEW_BIN:-$ROOT/zig-out/bin/sushi}
OLD_BUNDLE=${OLD_BUNDLE:-$HOME/.local/share/sushi-loop-181-cd-dspark}
export PACK=${PACK:-${SUSHI_MODELS_DIR:-$HOME/.sushi/models}/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw}
if [ -z "${EXP:-}" ]; then
  for e in "$HOME/experiments/mlx-stq-trainer-cache/loop/exports/loop-sft-r3-B-000160" "$HOME/kforge-mlxtrainer/runs/loop-sft-r3-B/export-000160"; do
    [ -f "$e/loop.json" ] && { EXP=$e; break; }
  done
fi
OUT=${OUT:-$HOME/.sushi/runs/loop-speed-gate-$(date +%Y%m%d-%H%M%S)}
export PORT=${PORT:-12466} SSD=${SSD:-80}
LOCK=${LOCK-$HOME/kforge-mlxtrainer/tree-main/tools/with_gpu_lock.sh}
jobs=("$@")
[ ${#jobs[@]} -eq 0 ] && jobs=(t2cd t3 nomtp pf)
[ "${jobs[0]}" = quick ] && jobs=(t2cd)
for f in "$NEW_BIN" "$OLD_BUNDLE/sushi" "$PACK/config.json" "${EXP:-/nonexistent}/loop.json"; do
  [ -e "$f" ] || { echo "missing $f"; exit 2; }
done
mkdir -p "$OUT"
OLD=$OLD_BUNDLE/sushi
NEW=$OUT/new-bundle/sushi
t0=$(date +%s)
{
  echo "loop-speed gate $(date '+%F %T') on $(hostname -s): jobs ${jobs[*]}"
  echo "OLD $OLD ($(/usr/bin/python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["commit"])' "$OLD_BUNDLE/guest.json" 2>/dev/null))"
  echo "NEW $NEW_BIN ($(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo '?'), mtime $(stat -f %Sm "$NEW_BIN")) with OLD's lib/"
  echo "PACK $PACK"
  echo "EXP $EXP"
} | tee -a "$OUT/RESULTS"

# NEW in a bundle of its own beside OLD's MLX libraries (read, never written).
if [ ! -x "$NEW" ]; then
  mkdir -p "$OUT/new-bundle/lib"
  cp "$NEW_BIN" "$NEW"
  cp "$OLD_BUNDLE"/lib/* "$OUT/new-bundle/lib/"
  chmod u+w "$NEW" "$OUT"/new-bundle/lib/*
  install_name_tool -change @rpath/libmlxc.dylib @executable_path/lib/libmlxc.dylib "$NEW"
  w=$(otool -L "$NEW" | awk '/libwebp/ && !/@executable_path/ {print $1}')
  [ -n "$w" ] && install_name_tool -change "$w" @executable_path/lib/libwebp.dylib "$NEW"
  codesign --force --sign - "$NEW" || exit 2
  "$NEW" --version || { echo "the NEW bundle does not run"; exit 2; }
fi

locked() { # tag cmd...
  local tag=$1
  shift
  if [ -n "$LOCK" ] && [ -x "$LOCK" ]; then "$LOCK" "loopgate-$tag" -- "$@"; else "$@"; fi
}
serve() { # tag sushi plan flags...
  locked "$1" bash "$G/serve.sh" "$OUT" "$@" || { echo "SERVER FAILED $1" | tee -a "$OUT/RESULTS"; return 1; }
}
compare() { /usr/bin/python3 -I "$G/compare.py" "$OUT" "$@" || fails=$((fails + 1)); }

T2CD=(--loop "$EXP" --loop-depth 2 --loopcd-omega 0.25 --loopcd-ref first)
fails=0
for job in "${jobs[@]}"; do
  case $job in
    t2cd)
      serve t2cd-old "$OLD" full "${T2CD[@]}" && serve t2cd-new "$NEW" full "${T2CD[@]}" && compare t2cd t2cd-old t2cd-new || fails=$((fails + 1)) ;;
    t3)
      serve t3-old "$OLD" full --loop "$EXP" --loop-depth 3 && serve t3-new "$NEW" full --loop "$EXP" --loop-depth 3 && compare t3 t3-old t3-new || fails=$((fails + 1)) ;;
    nomtp)
      serve nomtp-old "$OLD" short "${T2CD[@]}" --no-mtp && serve nomtp-new "$NEW" short "${T2CD[@]}" --no-mtp && compare nomtp nomtp-old nomtp-new || fails=$((fails + 1)) ;;
    pf)
      [ -f "$OUT/t2cd-new/walls.json" ] || { echo "pf needs t2cd's NEW arm in $OUT"; fails=$((fails + 1)); continue; }
      serve pf-new "$NEW" short "${T2CD[@]}" --ssd-prefetch 65 && compare pf pf-new t2cd-new || fails=$((fails + 1)) ;;
    *) echo "unknown job $job"; fails=$((fails + 1)) ;;
  esac
done
n_same=$(grep -c ' SAME ' "$OUT/RESULTS")
n_diff=$(grep -cE ' DIFF | MISSING |FAILED' "$OUT/RESULTS")
verdict=$([ "$fails" = 0 ] && [ "$n_diff" = 0 ] && echo PASS || echo FAIL)
echo "$verdict: $n_same replies byte-identical, $n_diff different or missing, $fails failed jobs; $(( ($(date +%s) - t0) / 60 )) min; $OUT/RESULTS" | tee -a "$OUT/RESULTS"
grep ' SPEED ' "$OUT/RESULTS"
[ "$verdict" = PASS ]
