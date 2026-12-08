#!/usr/bin/env bash
# sushi-test: tier=bench
. "$(dirname "$0")/private_cache.sh"
# Greedy on/off comparison for a decode-path change. Boots the same model twice,
# once per arm of a kill switch, and diffs the temp-0 continuation.
#
#   tests/greedy_ab.sh <model-dir> <ENV_VAR> <off-value> [max_tokens] [prompt]
#
# The switch's OFF arm is the control; a byte-identical diff is the acceptance
# bar for any change that claims to preserve output.
set -euo pipefail

MODEL="${1:?usage: greedy_ab.sh <model-dir> <ENV_VAR> <off-value> [max_tokens] [prompt]}"
VAR="${2:?}"
OFFVAL="${3:?}"
MAXTOK="${4:-200}"
PROMPT="${5:-Explain how a B-tree index speeds up a database range scan, step by step.}"
PORT="${PORT:-8098}"
BIN="${BIN:-./zig-out/bin/sushi}"
OUT_OFF="${GREEDY_AB_OFF:-/tmp/greedy-off.txt}"
OUT_ON="${GREEDY_AB_ON:-/tmp/greedy-on.txt}"

ARM_PID=""
cleanup_arm() {
  if [ -n "${ARM_PID:-}" ]; then
    kill "$ARM_PID" 2>/dev/null || true
    wait "$ARM_PID" 2>/dev/null || true
    ARM_PID=""
  fi
}
trap cleanup_arm EXIT

run_arm() {
  local label="$1" val="$2" out="$3"
  local log="/tmp/greedy-ab-$PORT.log"
  rm -f "$out"
  if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN | grep -c LISTEN >/dev/null; then
    echo "port $PORT is already in use; stop that server or set PORT" >&2
    return 1
  fi
  if [ -n "$val" ]; then
    env "$VAR=$val" "$BIN" --model "$MODEL" --serve --port "$PORT" >"$log" 2>&1 &
  else
    "$BIN" --model "$MODEL" --serve --port "$PORT" >"$log" 2>&1 &
  fi
  ARM_PID=$!
  local ready=0
  for _ in $(seq 1 600); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
    kill -0 "$ARM_PID" 2>/dev/null || break
    sleep 1
  done
  if [ "$ready" -ne 1 ]; then
    cleanup_arm
    echo "greedy_ab.sh: $label arm server failed to become ready (see $log)" >&2
    return 1
  fi
  local payload rc=0
  payload="$(printf '{"model":"sushi","messages":[{"role":"user","content":%s}],"max_tokens":%d,"temperature":0}' \
    "$(printf '%s' "$PROMPT" | python3 -c 'import json,sys;print(json.dumps(sys.stdin.read()))')" "$MAXTOK")"
  curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'content-type: application/json' \
    -d "$payload" \
    | python3 -c '
import json,sys
d=json.load(sys.stdin)
c=d["choices"][0]["message"]
sys.stderr.write("  completion_tokens=%s finish=%s\n"%(d.get("usage",{}).get("completion_tokens"),d["choices"][0].get("finish_reason")))
print((c.get("reasoning_content") or "")+"\n----\n"+(c.get("content") or ""))' >"$out" || rc=$?
  cleanup_arm
  if [ "$rc" -ne 0 ]; then
    echo "greedy_ab.sh: $label arm request/parse failed (exit $rc; see $log)" >&2
    return 1
  fi
  if [ ! -s "$out" ]; then
    echo "greedy_ab.sh: $label arm produced empty output ($out; see $log)" >&2
    return 1
  fi
}

run_arm OFF "$OFFVAL" "$OUT_OFF"
run_arm ON  ""        "$OUT_ON"

if [ ! -s "$OUT_OFF" ] || [ ! -s "$OUT_ON" ]; then
  echo "greedy_ab.sh: refusing to diff empty arm output ($OUT_OFF, $OUT_ON)" >&2
  exit 1
fi

if diff -q "$OUT_OFF" "$OUT_ON" >/dev/null; then
  echo "IDENTICAL ($(wc -c <"$OUT_ON" | tr -d ' ') bytes)"
else
  echo "DIVERGED"
  diff "$OUT_OFF" "$OUT_ON" | sed -n 1,20p || true
  echo "--- first differing byte:"
  cmp "$OUT_OFF" "$OUT_ON" || true
  exit 1
fi
