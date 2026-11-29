#!/bin/bash
# One server of the loop-speed gate: boots <sushi> on the pack with <flags>, a fresh prefix-cache dir, sends the
# client's <plan>, stops the server. usage: serve.sh <out dir> <tag> <sushi> <full|short> <flags...>
set -uo pipefail
G=$(cd "$(dirname "$0")" && pwd)
out=$1 tag=$2 sushi=$3 plan=$4
shift 4
d=$out/$tag
rm -rf "$d"
mkdir -p "$d/kv"
pid=
trap '[ -n "$pid" ] && kill $pid 2>/dev/null; wait 2>/dev/null' EXIT
if curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "[$tag] port $PORT is taken"; exit 1; fi
echo "$(date '+%T') [$tag] $sushi $*"
SUSHI_PREFIX_CACHE_DIR="$d/kv" "$sushi" --serve --model "$PACK" --port "$PORT" --ssd-budget-gb "$SSD" --ctx-size 36864 "$@" --log-file "$d/serve.log" > "$d/stdout.log" 2>&1 &
pid=$!
for _ in $(seq 1 1200); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  kill -0 $pid 2>/dev/null || { echo "[$tag] server exited before /health"; tail -5 "$d/stdout.log"; exit 1; }
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || { echo "[$tag] no /health after 1200 s"; exit 1; }
echo "$(date '+%T') [$tag] ready"
/usr/bin/python3 -I "$G/client.py" --port "$PORT" --out "$d" --plan "$plan"
rc=$?
kill $pid 2>/dev/null
wait $pid 2>/dev/null
pid=
grep -h "\[dsv41\] loop:\|decode forwards\|expert prefetch" "$d/serve.log" | sed "s/^/  [$tag] /"
echo "$(date '+%T') [$tag] done rc=$rc"
exit $rc
