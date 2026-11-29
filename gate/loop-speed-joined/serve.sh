#!/bin/bash
# One server of the loop-speed-joined gate: boots <sushi> on the pack and export (depth 2, LoopCD off, DSpark on,
# prefix cache off, a private HOME), sends the client's <plan> at <shape> (seq: one request at a time; rows: each
# request alone, then waves of 2 and 3 at once), stops the server.
#   usage: serve.sh <out dir> <tag> <sushi> <seq|rows> <quick|full> <flags...>
set -uo pipefail
G=$(cd "$(dirname "$0")" && pwd)
out=$1 tag=$2 sushi=$3 shape=$4 plan=$5
shift 5
d=$out/$tag
rm -rf "$d"
mkdir -p "$d/kv" "$d/home/.sushi"
pid=
trap '[ -n "$pid" ] && kill $pid 2>/dev/null; wait 2>/dev/null' EXIT
if curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "[$tag] port $PORT is taken"; exit 1; fi
echo "$(date '+%T') [$tag] $sushi $*"
HOME="$d/home" SUSHI_PREFIX_CACHE_DIR="$d/kv" "$sushi" --serve --model "$PACK" --host 127.0.0.1 --port "$PORT" \
  --ssd-budget-gb "$SSD" --ctx-size 36864 --loop "$EXP" --loop-depth 2 --prefix-cache-mem off --prefix-cache-disk off \
  "$@" --log-file "$d/serve.log" > "$d/stdout.log" 2>&1 &
pid=$!
t0=$(date +%s)
for _ in $(seq 1 1200); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  kill -0 $pid 2>/dev/null || { echo "[$tag] server exited before /health"; tail -5 "$d/stdout.log"; exit 1; }
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || { echo "[$tag] no /health after 1200 s"; exit 1; }
echo "$(date '+%T') [$tag] ready in $(($(date +%s) - t0)) s"
/usr/bin/python3 -I "$G/client.py" --port "$PORT" --out "$d" --shape "$shape" --plan "$plan"
rc=$?
kill $pid 2>/dev/null
wait $pid 2>/dev/null
pid=
grep -ah "\[dsv41\] loop:\|decode forwards\|joined decode tick engaged\|\[concurrency\]\|expert prefetch" "$d/serve.log" | sort -u | sed "s/^/  [$tag] /"
echo "$(date '+%T') [$tag] done rc=$rc"
exit $rc
