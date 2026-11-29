#!/bin/bash
# sushi-test: tier=bench
# Joined rows under --loop on a real DeepSeek-V4.1 STQ pack and loop export: every request decoded beside others must
# be the bytes it is alone (greedy and seeded temperature 1, DSpark rounds and plain steps), and the aggregate decode
# rate is read at 1, 2 and 3 requests at once. One boot per (--loop-depth, --loopcd-omega, DSpark or --no-mtp); inside
# a boot each request runs alone first (the reference), then 2 and 3 at once. A DSpark slot joins the others' rows only
# with three decoding (`rows_company_min`); with two it drafts alone. The prefix cache is off, so a repeated prompt
# prefills cold. Prompt 2 asks no thinking where LoopCD is on, so a joined forward mixes LoopCD rows and plain ones.
#   PACK=<STQ pack dir> LOOP=<loop export dir> tests/dsv41/bench_loop_joined_rows.sh
# Env: DEPTHS ("2 3"), CD_OMEGAS ("0 0.25"), CD_REF (prev), MTP ("on off"), SSD (80), CTX (36864), MAXTOK (384),
# SEED (1234), MODES ("greedy seeded"), SUSHI_BIN (zig-out/bin/sushi), OUT (~/.sushi/runs/loop-joined-<stamp>),
# GPU_LOCK (scripts/gpu-lock.sh; the box's shared lock script). Exit 0 when every reply matched, 1 on any mismatch.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PACK=${PACK:?PACK=<DeepSeek-V4.1 STQ pack dir>}
LOOP=${LOOP:?LOOP=<loop export dir (loop.json)>}
SUSHI_BIN=${SUSHI_BIN:-$ROOT/zig-out/bin/sushi}
GPU_LOCK=${GPU_LOCK:-$ROOT/scripts/gpu-lock.sh}
DEPTHS=${DEPTHS:-2 3}
CD_OMEGAS=${CD_OMEGAS:-0 0.25}
CD_REF=${CD_REF:-prev}
SSD=${SSD:-80}
CTX=${CTX:-36864}
MAXTOK=${MAXTOK:-384}
SEED=${SEED:-1234}
MTP=${MTP:-on off}
MODES=${MODES:-greedy seeded}
OUT=${OUT:-$HOME/.sushi/runs/loop-joined-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"
[ -x "$SUSHI_BIN" ] || { echo "no $SUSHI_BIN: zig build -Doptimize=ReleaseFast"; exit 1; }
echo "[loop-joined] $SUSHI_BIN ($(git -C "$ROOT" rev-parse --short HEAD)), pack $PACK, loop $LOOP, out $OUT"

PID=""
OWNER="loop-joined-$$"
stop() {
    if [ -n "$PID" ] && kill -0 "$PID" 2> /dev/null; then
        kill -TERM "$PID"
        for _ in $(seq 1 300); do kill -0 "$PID" 2> /dev/null || break; sleep 0.2; done
        kill -KILL "$PID" 2> /dev/null
        wait "$PID" 2> /dev/null
    fi
    PID=""
    "$GPU_LOCK" release "$OWNER" > /dev/null 2>&1
}
trap 'stop' EXIT INT TERM

status=0
for T in $DEPTHS; do
    for W in $CD_OMEGAS; do
      for D in $MTP; do
        tag="T$T-cd$W-mtp$D"
        dir="$OUT/$tag"
        mkdir -p "$dir/home/.sushi" "$dir/kv"
        cd_flags=()
        [ "$W" = 0 ] || cd_flags=(--loopcd-omega "$W" --loopcd-ref "$CD_REF")
        [ "$D" = on ] || cd_flags+=(--no-mtp)
        port=$(python3 -I -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
        echo "== $tag: boot (port $port)"
        "$GPU_LOCK" acquire "$OWNER" --pid $$ --max-min 30 || exit 1
        t0=$(date +%s)
        HOME="$dir/home" SUSHI_PREFIX_CACHE_DIR="$dir/kv" taskpolicy -a "$SUSHI_BIN" --serve --model "$PACK" \
            --host 127.0.0.1 --port "$port" --log-file off --ssd-budget-gb "$SSD" --ctx-size "$CTX" \
            --loop "$LOOP" --loop-depth "$T" ${cd_flags[@]+"${cd_flags[@]}"} --max-concurrent 3 \
            --prefix-cache-mem off --prefix-cache-disk off > "$dir/serve.log" 2>&1 &
        PID=$!
        until curl -sf "http://127.0.0.1:$port/health" > /dev/null 2>&1 && grep -q 'Model ready' "$dir/serve.log"; do
            kill -0 "$PID" 2> /dev/null || { echo "FAIL $tag: the server died booting"; tail -20 "$dir/serve.log"; exit 1; }
            [ $(($(date +%s) - t0)) -lt 1800 ] || { echo "FAIL $tag: not ready after 1800 s"; exit 1; }
            sleep 1
        done
        echo "   ready in $(($(date +%s) - t0)) s: $(grep -a -m1 '\[dsv41\] loop: one decode forward joins' "$dir/serve.log" || echo 'NO joined-rows line')"
        python3 -I - "http://127.0.0.1:$port" "$dir" "$MAXTOK" "$SEED" "$D" "$MODES" "$W" <<'PY' || status=1
import json, sys, threading, time, urllib.request
url, out, maxtok, seed, mtps, modes, omega = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(), sys.argv[6].split(), float(sys.argv[7])
PROMPTS = [
"""Solve this competitive programming problem in Python 3. Read from standard input and write to standard output.

Problem: Balanced Segments. You are given an array a of n integers and an integer k. A segment [l, r] (1 <= l <= r <= n) is called balanced if the number of distinct values in a[l..r] is at most k and the maximum element of the segment minus its minimum element is at most 2k. Count the balanced segments.

Input: the first line holds t, the number of test cases (1 <= t <= 10^4). Each test case has a line with n and k (1 <= n <= 2 * 10^5, 1 <= k <= n) and a line with n integers a_1 .. a_n (1 <= a_i <= 10^9). The sum of n over all test cases does not exceed 2 * 10^5.

Output: for each test case print one integer, the number of balanced segments.

Example input:
2
5 2
1 2 2 3 7
3 1
5 5 6
Example output:
9
4

Explain your approach briefly, state its complexity, then give the full program.""",
"""Solve this competitive programming problem in Python 3. Read from standard input and write to standard output.

Problem: Lantern Grid. A city is an n x m grid. Some cells hold a lantern ('L'), some are walls ('#'), the rest are empty ('.'). A lantern lights every cell reachable from it in at most d moves (up, down, left, right), never entering a wall. You may remove at most one wall. After the removal, what is the maximum number of lit cells? A cell lit by several lanterns counts once. Lantern cells are lit.

Input: the first line holds n, m and d (1 <= n, m <= 1000, 0 <= d <= 2000). Then n lines of m characters each.

Output: one integer, the maximum number of lit cells after removing at most one wall.

Example input:
3 4 1
L.#.
.##.
...L
Example output:
7

Explain the idea first, including why it fits the limits (time limit 2 seconds), then give the complete program.""",
"""Solve this competitive programming problem in Python 3. Read from standard input and write to standard output.

Problem: Rotating Queues. There are q operations on a sequence that is initially empty. Each operation is one of:
- "push x": append x to the end of the sequence;
- "rot k": move the first k elements, in order, to the end (k is at most the current length);
- "ask i": print the i-th element of the sequence (1-indexed, i is at most the current length);
- "rev": reverse the whole sequence.

Input: the first line holds q (1 <= q <= 3 * 10^5). Each of the next q lines holds one operation. All x satisfy 1 <= x <= 10^9.

Output: for each "ask" operation, print the answer on its own line.

Example input:
7
push 3
push 5
push 9
rot 1
ask 1
rev
ask 3
Example output:
5
5

Describe a data structure that handles every operation in O(log q) or amortized O(1), then write the full program.""",
]

def body(i, mode, mtp, n=None):
    b = {"model": "sushi", "messages": [{"role": "user", "content": PROMPTS[i]}], "max_tokens": n or maxtok, "stream": False}
    if mode == "greedy":
        b["temperature"] = 0.0
    else:
        b.update({"temperature": 1.0, "top_p": 1.0, "seed": seed + i})
    # With LoopCD on, a request that does not think runs the plain loop: a joined forward then mixes both.
    if omega > 0 and i == 2:
        b["enable_thinking"] = False
    return json.dumps(b).encode()

def post(i, mode, mtp, res, n=None):
    t0 = time.time()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body(i, mode, mtp, n), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        j = json.load(r)
    t1 = time.time()
    m = j["choices"][0]["message"]
    res[i] = {"text": (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or ""), "finish": j["choices"][0].get("finish_reason"),
              "n": j["usage"]["completion_tokens"], "t0": t0, "t1": t1, "tps": (j.get("timings") or {}).get("predicted_per_second")}

def wave(ids, mode, mtp, n=None):
    res = {}
    ths = [threading.Thread(target=post, args=(i, mode, mtp, res, n)) for i in ids]
    for t in ths: t.start()
    for t in ths: t.join()
    if len(res) != len(ids): raise SystemExit("a request failed")
    return res

ok = True
rows = []
# A short wave of all three first: the joined widths' kernels compile and the expert cache fills outside the timings.
wave([0, 1, 2], modes[0], mtps[0], 24)
for mtp in mtps:
    for mode in modes:
        ref = {}
        for i in range(3): ref.update(wave([i], mode, mtp))
        wall = sum(r["t1"] - r["t0"] for r in ref.values())
        rows.append((mtp, mode, 1, sum(r["n"] for r in ref.values()) / wall, "ref", [r["tps"] for r in ref.values()]))
        for c in (2, 3):
            got = wave(list(range(c)), mode, mtp)
            span = max(r["t1"] for r in got.values()) - min(r["t0"] for r in got.values())
            same = all(got[i]["text"] == ref[i]["text"] and got[i]["finish"] == ref[i]["finish"] for i in got)
            ok &= same
            if not same:
                for i in got:
                    if got[i]["text"] != ref[i]["text"]:
                        a, b = ref[i]["text"], got[i]["text"]
                        k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
                        print(f"   MISMATCH mtp={mtp} {mode} c={c} prompt {i}: first differing char {k} of {len(a)}/{len(b)}: {a[max(0,k-40):k+40]!r} vs {b[max(0,k-40):k+40]!r}")
            rows.append((mtp, mode, c, sum(r["n"] for r in got.values()) / span, "MATCH" if same else "MISMATCH", [got[i]["tps"] for i in sorted(got)]))
        json.dump({"ref": ref}, open(f"{out}/ref-{mtp}-{mode}.json", "w"))
for mtp, mode, c, agg, verdict, per in rows:
    print(f"   mtp={mtp:3} {mode:7} c={c}: aggregate {agg:6.1f} tok/s (client wall, prefill included)  {verdict:8}  per-request decode tok/s {['%.1f' % x if x else '-' for x in per]}")
json.dump([dict(zip(("mtp", "mode", "c", "aggregate_tps", "verdict", "per_request_tps"), r)) for r in rows], open(f"{out}/summary.json", "w"), indent=1)
sys.exit(0 if ok else 1)
PY
        echo "   $(grep -a -m1 'joined decode tick engaged' "$dir/serve.log" || echo 'no joined tick ran'); $(grep -a -m1 '\[concurrency\]' "$dir/serve.log")"
        stop
      done
    done
done
[ "$status" = 0 ] && echo "[loop-joined] PASS: every reply beside others was its solo bytes" || echo "[loop-joined] FAIL: a reply beside others was not its solo bytes"
exit "$status"
