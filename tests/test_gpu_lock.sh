#!/bin/bash
# sushi-test: tier=hermetic
# test_gpu_lock.sh — the one-heavy-GPU-job lock (scripts/gpu-lock.sh).
#
# Checks, on a private lock dir:
#   1. status reports "free" when nobody holds it
#   2. acquire takes it and status names the owner
#   3. a second acquire waits while the lock is held
#   4. release by another owner (queued or not) is refused and keeps the lock
#   5. release by the holder frees it, and the waiter then gets it
#   6. waiters are served first-come-first-served, even when a later one polls faster
#   7. a waiter that died leaves the queue: status drops it and the next waiter is served
#   8. status lists the holder, then the queue in ticket order
#   9. break (coordinator only, for a dead holder) frees the lock only when it names the holder
#  10. a waiter whose environment breaks `ls` still takes its ticket behind the queue
#  11. a plain acquire records no PID and is never auto-freed; a holder whose recorded PID (acquire --pid) died is
#      freed by the next acquire and by status; a lock with no PID file stays until break clears it
#  12. run releases on success, failure and SIGTERM, passes the exit code and stdin, records the command's PID
#  13. status flags OVERDUE past --max-min, never stops the holder; bad --max-min / --pid usage exits 2
#  14. waiters behind a dead holder never hold the lock at the same time
#  15. once the lock is taken, the command waits until available memory stops rising (a previous holder's memory is
#      still coming back), at most the settle cap; with memory flat it starts at once
#  16. status names a QUIET marker and its age
#  17. `rule` prints the rule the lock enforces, and `usage` names it
#  18. an acquire cancelled while it writes its holder record leaves no lock behind
#  19. a stale second release never frees the next holder's lock
#  20. a command run under the lock takes it again (acquire, or a run inside the run) without waiting for itself; a
#      process outside an acquire --pid holder's tree still waits
#
# No GPU, no model, seconds.
#
# Usage: ./tests/test_gpu_lock.sh

set -u
cd "$(dirname "$0")/.." || exit 1

LOCK=scripts/gpu-lock.sh
PASS=0
FAIL=0
check() { if [ "$1" = 0 ]; then PASS=$((PASS + 1)); echo "PASS $2"; else FAIL=$((FAIL + 1)); echo "FAIL $2"; fi; }

[ -x "$LOCK" ] || { echo "FAIL $LOCK missing or not executable"; exit 1; }

TMP=$(mktemp -d)
BG=
trap 'for p in $BG; do kill $p 2>/dev/null; done; rm -rf "$TMP"' EXIT
export GPU_LOCK_DIR="$TMP/gpu.lock.d"
export GPU_LOCK_POLL_S=1
export GPU_LOCK_SETTLE_MAX_S=0
export GPU_LOCK_QUIET="$TMP/QUIET"

queued() { $LOCK status | sed -nE 's/^ +[0-9]+\. ([^ ]+).*/\1/p' | tr '\n' ' '; }
# Wait (max 5 s) until <owner> is in the queue, so tickets are taken in a known order.
wait_queued() {
  local i
  for i in $(seq 50); do case " $(queued)" in *" $1 "*) return 0 ;; esac; sleep 0.1; done
  return 1
}
# Wait (max <s> s) for a background pid to exit; returns its status, or 124 on timeout.
wait_exit() {
  local i
  for i in $(seq $(($2 * 10))); do kill -0 "$1" 2>/dev/null || { wait "$1"; return $?; }; sleep 0.1; done
  return 124
}

[ "$($LOCK status)" = free ]; check $? "status is free before any acquire"

$LOCK acquire alpha; check $? "acquire succeeds on a free lock"
$LOCK status | grep -q '^alpha '; check $? "status names the holder"

$LOCK acquire beta & WAITER=$!; BG="$BG $WAITER"
sleep 2
kill -0 $WAITER 2>/dev/null; check $? "a second acquire waits while the lock is held"

$LOCK release beta 2>/dev/null; [ $? != 0 ]; check $? "release by a queued non-holder is refused"
$LOCK release gamma 2>/dev/null; [ $? != 0 ]; check $? "release by a stranger is refused"
$LOCK status | grep -q '^alpha '; check $? "a refused release keeps the holder"
[ "$(queued)" = "beta " ]; check $? "a refused release keeps the queue"

$LOCK release alpha; check $? "release by the holder succeeds"
wait_exit $WAITER 5; check $? "the waiter acquires once the holder releases"
$LOCK status | grep -q '^beta '; check $? "status names the new holder"
$LOCK release beta
[ "$($LOCK status)" = free ]; check $? "status is free after the last release"

# FIFO: w1 arrives first but polls slowest; a poll race would hand the lock to w3.
: > "$TMP/order"
$LOCK acquire alpha
for w in w1:1 w2:0.5 w3:0.1; do
  name=${w%%:*}
  ( GPU_LOCK_POLL_S=${w#*:} $LOCK acquire "$name" && echo "$name" >> "$TMP/order" && sleep 0.3 \
      && $LOCK release "$name" ) &
  BG="$BG $!"
  wait_queued "$name"; check $? "$name takes a ticket"
done
$LOCK status | head -1 | grep -q '^alpha '; check $? "status shows the holder first"
[ "$(queued)" = "w1 w2 w3 " ]; check $? "status lists the queue in ticket order (got: $(queued))"
$LOCK release alpha
for i in $(seq 100); do [ "$(wc -l < "$TMP/order")" -ge 3 ] && break; sleep 0.1; done
[ "$(tr '\n' ' ' < "$TMP/order")" = "w1 w2 w3 " ]; check $? "waiters are served in arrival order (got: $(tr '\n' ' ' < "$TMP/order"))"
for i in $(seq 20); do [ "$($LOCK status)" = free ] && break; sleep 0.1; done
[ "$($LOCK status)" = free ]; check $? "status is free once the queue drains"

# A dead waiter must not block the queue.
$LOCK acquire alpha
GPU_LOCK_POLL_S=0.1 $LOCK acquire ghost & GHOST=$!; BG="$BG $GHOST"
wait_queued ghost; check $? "ghost takes a ticket"
GPU_LOCK_POLL_S=0.1 $LOCK acquire next & NEXT=$!; BG="$BG $NEXT"
wait_queued next; check $? "next queues behind ghost"
kill -9 $GHOST; wait $GHOST 2>/dev/null
[ "$(queued)" = "next " ]; check $? "status drops a dead waiter (got: $(queued))"
$LOCK release alpha
wait_exit $NEXT 5; check $? "the waiter behind a dead ticket is served"
$LOCK status | grep -q '^next '; check $? "status names the waiter served past the dead ticket"
$LOCK release next

# A dead holder is cleared by the coordinator naming it; the queue then proceeds.
$LOCK acquire dead
GPU_LOCK_POLL_S=0.1 $LOCK acquire after & AFTER=$!; BG="$BG $AFTER"
wait_queued after; check $? "a waiter queues behind the dead holder"
$LOCK break after 2>/dev/null; [ $? != 0 ]; check $? "break naming a non-holder is refused"
$LOCK status | grep -q '^dead '; check $? "a refused break keeps the holder"
$LOCK break dead; check $? "break naming the holder succeeds"
wait_exit $AFTER 5; check $? "the waiter behind a broken lock is served"
$LOCK status | grep -q '^after '; check $? "status names the waiter served after the break"
$LOCK release after

# A waiter whose `ls` lists nothing (an odd PATH or environment) still takes a ticket behind the queue.
mkdir -p "$TMP/nols"; printf '#!/bin/sh\nexit 0\n' > "$TMP/nols/ls"; chmod +x "$TMP/nols/ls"
$LOCK acquire front
GPU_LOCK_POLL_S=0.1 $LOCK acquire first & FIRST=$!; BG="$BG $FIRST"
wait_queued first; check $? "first queues behind the holder"
PATH="$TMP/nols:$PATH" GPU_LOCK_POLL_S=0.1 $LOCK acquire blind & BLIND=$!; BG="$BG $BLIND"
wait_queued blind; check $? "a waiter with a blind ls still queues"
[ "$(queued)" = "first blind " ]; check $? "the blind waiter queues behind first (got: $(queued))"
$LOCK release front
wait_exit $FIRST 5; check $? "first is served before the blind waiter"
$LOCK release first
wait_exit $BLIND 5; check $? "the blind waiter is served next"
$LOCK release blind

# Make a lock dir by hand: <owner> <pid|-> [age seconds] (owner file in the old "<owner> <time>" format).
forge() {
  mkdir "$GPU_LOCK_DIR" || return 1
  echo "$1 2026-01-01 00:00:00" > "$GPU_LOCK_DIR/owner"
  [ "$2" = - ] && return 0
  echo $(($(date +%s) - ${3:-0})) > "$GPU_LOCK_DIR/start"
  echo 15 > "$GPU_LOCK_DIR/max_min"
  echo "$2" > "$GPU_LOCK_DIR/pid"
}
dead_pid() { sleep 0 & local p=$!; wait $p; echo $p; }

# A plain acquire records no PID: its caller may exit before the job runs, so it is never auto-freed.
( $LOCK acquire plain; sleep 60 ) & HOLDER=$!; BG="$BG $HOLDER"
for i in $(seq 50); do [ "$($LOCK status | head -1 | cut -d' ' -f1)" = plain ] && break; sleep 0.1; done
$LOCK status | grep -qx '  no pid recorded'; check $? "plain acquire records no pid"
pkill -P $HOLDER sleep; kill -9 $HOLDER; wait $HOLDER 2>/dev/null
$LOCK status 2> /dev/null | grep -q '^plain '; check $? "a plain acquire is not auto-freed when its caller dies"
$LOCK break plain 2> /dev/null; check $? "break frees a plain acquire"

# acquire --pid records the job's PID and is freed when it dies.
sleep 60 & JOB=$!; BG="$BG $JOB"
$LOCK acquire pidded --pid $JOB
$LOCK status | grep -q "^  pid $JOB alive, held 0 min of 15 max\$"; check $? "acquire --pid records the given PID"
kill $JOB; wait $JOB 2>/dev/null
$LOCK status 2> "$TMP/err" | grep -qx free; check $? "status frees a lock whose --pid holder died"
grep -q 'freed the lock of pidded' "$TMP/err"; check $? "the auto-free logs the owner to stderr"

forge deadlock "$(dead_pid)"
$LOCK acquire after-dead; check $? "acquire frees a dead holder and takes the lock"
$LOCK status | grep -q '^after-dead '; check $? "status names the waiter that replaced the dead holder"
$LOCK release after-dead

forge oldfmt -
$LOCK status | head -2 | tr '\n' '|' | grep -q '^oldfmt .*|  no pid recorded|$'; check $? "status shows an old-format lock without a PID"
GPU_LOCK_POLL_S=0.1 $LOCK acquire behind-old & OLD=$!; BG="$BG $OLD"
sleep 1
kill -0 $OLD 2>/dev/null; check $? "a lock without a PID file is not auto-freed"
$LOCK status | grep -q '^oldfmt '; check $? "the old-format holder is kept"
$LOCK break oldfmt; check $? "break clears an old-format lock"
wait_exit $OLD 5; check $? "the waiter behind the broken old-format lock is served"
$LOCK release behind-old

forge live-break $$
$LOCK break live-break; check $? "break still frees a live holder that names itself"
[ "$($LOCK status)" = free ]; check $? "status is free after break"

# run
$LOCK run ok -- true; check $? "run passes exit status 0"
$LOCK run bad -- sh -c 'exit 7'; [ $? = 7 ]; check $? "run passes the command's exit code"
[ "$($LOCK status)" = free ]; check $? "run released after success and failure"
[ "$(echo hello | $LOCK run piped -- cat)" = hello ]; check $? "run passes stdin to the command"
$LOCK run nocmd -- 2>/dev/null; [ $? = 2 ]; check $? "run without a command is a usage error"
$LOCK run x --max-min 0 -- true 2>/dev/null; [ $? = 2 ]; check $? "--max-min 0 is a usage error"
$LOCK acquire x --max-min abc 2>/dev/null; [ $? = 2 ]; check $? "a non-numeric --max-min is a usage error"
$LOCK run x --pid 1 -- true 2>/dev/null; [ $? = 2 ]; check $? "run refuses --pid"

$LOCK run term -- sleep 60 & RUN=$!; BG="$BG $RUN"
for i in $(seq 50); do [ "$($LOCK status | head -1 | cut -d' ' -f1)" = term ] && break; sleep 0.1; done
for i in $(seq 50); do CMD=$(pgrep -P $RUN); [ -n "$CMD" ] && break; sleep 0.1; done
for i in $(seq 50); do $LOCK status | grep -q "^  pid $CMD alive" && break; sleep 0.1; done
$LOCK status | grep -q "^  pid $CMD alive"; check $? "run records the command's PID as the holder"
kill -TERM $RUN
wait_exit $RUN 5; [ $? = 143 ]; check $? "run exits 143 on SIGTERM"
[ "$($LOCK status)" = free ]; check $? "run released after SIGTERM"
kill -0 "$CMD" 2>/dev/null; [ $? != 0 ]; check $? "SIGTERM reached the command"

$LOCK run second-in-line -- true & BG="$BG $!"
$LOCK run first-in-line -- sleep 1 & BG="$BG $!"
wait; [ "$($LOCK status)" = free ]; check $? "run waiters drain the queue"

# OVERDUE
$LOCK acquire slow --max-min 1 --pid $$
$LOCK status | grep -q '^  pid .* of 1 max$'; check $? "status shows the declared max and no OVERDUE when fresh"
echo $(($(date +%s) - 3600)) > "$GPU_LOCK_DIR/start"
$LOCK status | grep -q 'held 60 min of 1 max OVERDUE'; check $? "status flags OVERDUE past --max-min"
$LOCK status | grep -q '^slow '; check $? "an OVERDUE live holder is not freed"
$LOCK release slow

# Waiters behind a dead holder never overlap.
forge ghosts "$(dead_pid)"
: > "$TMP/overlap"
for w in c1 c2 c3 c4; do
  ( GPU_LOCK_POLL_S=0.05 $LOCK acquire $w && { mkdir "$TMP/in" 2>/dev/null || echo $w >> "$TMP/overlap"; sleep 0.2; rmdir "$TMP/in" 2>/dev/null; $LOCK release $w; } ) &
  BG="$BG $!"
done
wait
[ ! -s "$TMP/overlap" ]; check $? "concurrent waiters behind a dead holder never overlap (got: $(cat "$TMP/overlap"))"
[ "$($LOCK status)" = free ]; check $? "status is free after the concurrent waiters"

# Settle: a fake memory reading rises by 4 GB a sample for two samples, then stays flat.
cat > "$TMP/mem.sh" <<'MEM'
#!/bin/bash
n=$(cat "$1" 2>/dev/null || echo 0); echo $((n + 1)) > "$1"
[ "$n" -lt 2 ] && echo $((60000 + n * 4096)) || echo 68192
MEM
chmod +x "$TMP/mem.sh"
GPU_LOCK_SETTLE_MAX_S=30 GPU_LOCK_SETTLE_POLL_S=0 GPU_LOCK_MEM_CMD="$TMP/mem.sh $TMP/mem.n" \
  $LOCK run settler -- sh -c "cat '$TMP/mem.n' > '$TMP/mem.at'"
[ "$(cat "$TMP/mem.at" 2>/dev/null)" -ge 3 ] 2>/dev/null; check $? "run starts its command only once memory stops rising (samples: $(cat "$TMP/mem.at" 2>/dev/null))"
echo 0 > "$TMP/flat.n"
printf '#!/bin/bash\necho 50000\n' > "$TMP/flat.sh"; chmod +x "$TMP/flat.sh"
t0=$(date +%s)
GPU_LOCK_SETTLE_MAX_S=30 GPU_LOCK_SETTLE_POLL_S=1 GPU_LOCK_MEM_CMD="$TMP/flat.sh" $LOCK run flat -- true
[ $(($(date +%s) - t0)) -le 3 ]; check $? "with memory flat, run starts within one poll"
printf '#!/bin/bash\nn=$(cat "$1"); echo $((n + 1)) > "$1"; echo $((n * 4096))\n' > "$TMP/rise.sh"; chmod +x "$TMP/rise.sh"
echo 0 > "$TMP/rise.n"
err=$(GPU_LOCK_SETTLE_MAX_S=2 GPU_LOCK_SETTLE_POLL_S=1 GPU_LOCK_MEM_CMD="$TMP/rise.sh $TMP/rise.n" $LOCK run riser -- true 2>&1)
[ $? = 0 ] && case "$err" in *"still rising"*) true ;; *) false ;; esac; check $? "memory that keeps rising starts the command at the cap, with a note"
[ "$($LOCK status)" = free ]; check $? "status is free after the settle runs"

# QUIET
touch "$GPU_LOCK_QUIET"
[ "$($LOCK status | tail -1 | cut -d'(' -f1)" = "QUIET set 0 min ago " ]; check $? "status names a QUIET marker and its age, last"
rm -f "$GPU_LOCK_QUIET"
[ "$($LOCK status)" = free ]; check $? "status is free with no QUIET marker"

# rule
R=$($LOCK rule); [ $? = 0 ]; check $? "rule exits 0"
echo "$R" | grep -q "never there to block"; check $? "rule says the lock never blocks others"
echo "$R" | grep -q "M5 Ultra"; check $? "rule names the M5 Ultra's memory sum"
$LOCK nope 2>&1 | grep -q "| rule"; check $? "usage names rule"

# Cancel: a `date` that holds the acquire while it writes its holder record, then a SIGTERM.
mkdir -p "$TMP/slowdate"
cat > "$TMP/slowdate/date" <<'DATE'
#!/bin/bash
: > "$DATE_READY"
while [ ! -e "$DATE_CONTINUE" ]; do sleep 0.01; done
exec /bin/date "$@"
DATE
chmod +x "$TMP/slowdate/date"
PATH="$TMP/slowdate:$PATH" DATE_READY="$TMP/date-ready" DATE_CONTINUE="$TMP/date-continue" \
  $LOCK acquire cancelled & CANCELLED=$!; BG="$BG $CANCELLED"
for i in $(seq 100); do [ -e "$TMP/date-ready" ] && break; sleep 0.05; done
[ -e "$TMP/date-ready" ]; check $? "the cancelled acquire reaches its holder record"
kill -TERM $CANCELLED
: > "$TMP/date-continue"
wait_exit $CANCELLED 5; [ $? != 0 ]; check $? "the cancelled acquire exits non-zero"
[ "$($LOCK status)" = free ]; check $? "a cancelled acquire leaves no lock (got: $($LOCK status | head -1))"
GPU_LOCK_POLL_S=0.1 $LOCK acquire after-cancel & AFTERC=$!; BG="$BG $AFTERC"
wait_exit $AFTERC 5; check $? "the next acquire takes the lock after a cancel"
$LOCK release after-cancel 2> /dev/null

# Stale release: a `cut` that holds the first release after it has read the holder.
mkdir -p "$TMP/slowcut"
cat > "$TMP/slowcut/cut" <<'CUT'
#!/bin/bash
value=$(/usr/bin/cut "$@") || exit $?
if [ "${RELEASE_BARRIER:-0}" = 1 ]; then
  : > "$CUT_READY"
  while [ ! -e "$CUT_CONTINUE" ]; do sleep 0.01; done
fi
printf '%s\n' "$value"
CUT
chmod +x "$TMP/slowcut/cut"
$LOCK acquire old
PATH="$TMP/slowcut:$PATH" RELEASE_BARRIER=1 CUT_READY="$TMP/cut-ready" CUT_CONTINUE="$TMP/cut-continue" \
  $LOCK release old & STALE=$!; BG="$BG $STALE"
for i in $(seq 100); do [ -e "$TMP/cut-ready" ] && break; sleep 0.05; done
[ -e "$TMP/cut-ready" ]; check $? "the first release has read the holder"
$LOCK release old 2> /dev/null & SECOND=$!; BG="$BG $SECOND"
GPU_LOCK_POLL_S=0.05 $LOCK acquire successor & SUCCESSOR=$!; BG="$BG $SUCCESSOR"
sleep 0.5
kill -0 $SECOND 2>/dev/null; check $? "a second release waits for the first to finish"
: > "$TMP/cut-continue"
wait_exit $STALE 5; check $? "the first release succeeds"
wait_exit $SECOND 5; [ $? = 1 ]; check $? "the stale second release is refused"
wait_exit $SUCCESSOR 5; check $? "the successor takes the lock"
$LOCK status | grep -q '^successor '; check $? "the stale release left the successor's lock (got: $($LOCK status | head -1))"
GPU_LOCK_POLL_S=0.1 $LOCK acquire later & LATER=$!; BG="$BG $LATER"
sleep 0.5
kill -0 $LATER 2>/dev/null; check $? "a later acquire waits behind the successor"
$LOCK release successor
wait_exit $LATER 5; check $? "the later acquire is served after the successor"
$LOCK release later

# Nested: the holder's command, or a child of it, takes the lock again.
$LOCK run outer -- bash -c "$LOCK acquire inner && $LOCK status > '$TMP/inner-status' && $LOCK release inner" \
  & NEST=$!; BG="$BG $NEST"
wait_exit $NEST 5; check $? "a command run under the lock takes it again and releases it without waiting"
grep -q '^outer ' "$TMP/inner-status" 2>/dev/null; check $? "the outer holder keeps the lock during the inner hold"
[ "$($LOCK status)" = free ]; check $? "the outer run releases the lock after the inner hold"
$LOCK run outer -- $LOCK run inner -- true & NEST=$!; BG="$BG $NEST"
wait_exit $NEST 5; check $? "a run inside a run does not wait for itself"
sleep 60 & JOB=$!; BG="$BG $JOB"
$LOCK acquire job --pid $JOB
GPU_LOCK_POLL_S=0.1 $LOCK acquire outsider & OUT=$!; BG="$BG $OUT"
sleep 0.5
kill -0 $OUT 2>/dev/null; check $? "a process outside the holder's tree still waits"
$LOCK release job
wait_exit $OUT 5; check $? "the outsider is served once the holder releases"
$LOCK release outsider
kill $JOB 2>/dev/null; wait $JOB 2>/dev/null
[ "$($LOCK status)" = free ]; check $? "status is free after the nested holds"

echo "gpu-lock: $PASS passed, $FAIL failed"
[ $FAIL = 0 ]
