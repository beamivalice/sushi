#!/bin/bash
# gpu-lock.sh — the box-exclusive lock (CLAUDE.md, Team process).
#
# When to take it is RULE below (`gpu-lock.sh rule` prints it). Acquire right before EACH run and release as soon as
# it ends; never hold the lock across a queue, or while analysing, editing, building or waiting.
#
#   gpu-lock.sh rule              print the rule: what the lock is for, and what runs beside it without it
#   gpu-lock.sh run <owner> [--max-min N] -- <cmd...>
#                                 take the lock, run <cmd>, release on any exit (signals included), exit with its
#                                 status; the recorded holder PID is the command's
#   gpu-lock.sh acquire <owner> [--pid P] [--max-min N]
#                                 take a ticket, wait for it to come up, then hold the lock as <owner>. No holder PID
#                                 is recorded unless --pid is given, so a plain acquire is never auto-freed (a caller
#                                 may exit before its job runs): only `release` or the coordinator's `break` frees it.
#   gpu-lock.sh release <owner>   release a lock <owner> holds (refused otherwise)
#   gpu-lock.sh break <holder>    COORDINATOR ONLY: free a live overdue/idle holder, or one with no recorded PID
#                                 (refused unless it names the holder)
#   gpu-lock.sh status            holder, its PID and age, OVERDUE past its declared max, then the live queue in order
#
# Once the lock is taken (`run` and `acquire`), it waits until available memory stops rising, at most
# GPU_LOCK_SETTLE_MAX_S (default 60; 0 skips): a previous holder's memory comes back seconds after its process exits,
# and a model load that checks free memory at start would fail its preflight in that gap.
# `status` also names a QUIET marker (~/.sushi/runs/QUIET) and its age: a stale one blocks every build on the box.
# A holder whose recorded PID (`run`, or `acquire --pid`) is gone is freed by the next `acquire` or `status`. A live holder past its
# --max-min (default 15) is only flagged OVERDUE; stopping it is the coordinator's call.
# A holder with a recorded PID (`run`, `acquire --pid`) may take the lock again from that process or any child of it:
# the inner acquire or run neither queues nor waits, and the inner release is a no-op. Everyone else waits.
# An acquire that exits or is signalled before it returns withdraws its ticket and any lock it took.
# Waiters are served first-come-first-served: only the lowest live ticket may take
# the lock. A ticket whose waiter process is gone is skipped and pruned.
# GPU_LOCK_DIR overrides the lock directory; every agent on the box must share it.
set -u

RULE='The GPU lock is for three things, and never there to block others:
  1. quiet: a run that needs the box to itself (it also sets ~/.sushi/runs/QUIET);
  2. timing: a bench, timing or profile whose number is recorded;
  3. a big job: one whose memory beside the box'"'"'s other jobs could run it out of memory.
Everything else runs beside whatever holds the lock, without taking it: a conversion, a tune, a KLD
reading, a logits or byte comparison, a pilot, a build, a test. Load moves none of their results, only
their speed.
M5 Ultra (256 GB): before a job starts, add its planned peak to what the box holds now; when the sum stays
30 GB under the box, it runs without the lock. A job that does not fit, or any one job of 120 GB or more
(a resident DeepSeek STQ load, a BF16 Hy4-Flash load), takes the lock and waits for it.
A long job that is not quiet, timed or big never holds the lock, so a conversion or a tune leaves it free
for a KLD beside it. A timing taken beside other work is stated as contended; a quiet run waits for the
box to empty.'

L="${GPU_LOCK_DIR:-/tmp/sushi-gpu.lock.d}"
# Absolute: the lock is a symlink, and a relative target resolves against the link's own folder.
case "$L" in /*) ;; *) L="$PWD/$L" ;; esac
Q="$L.queue"
POLL="${GPU_LOCK_POLL_S:-5}"
SETTLE_MAX="${GPU_LOCK_SETTLE_MAX_S:-60}"
SETTLE_POLL="${GPU_LOCK_SETTLE_POLL_S:-2}"
QUIET="${GPU_LOCK_QUIET:-$HOME/.sushi/runs/QUIET}"

# A ticket is a symlink $Q/<n> whose text is "<pid> <owner>": created atomically, contents
# included. A served ticket reads "done" and stays until a higher ticket prunes it, so the
# highest number is never deleted and ticket numbers only grow.
# Listed with a glob, not ls: a waiter whose ls lists nothing would number itself 1 and jump the queue.
tickets() {
  local f
  for f in "$Q"/*; do
    f=${f##*/}
    case "$f" in '' | *[!0-9]*) ;; *) echo "$f" ;; esac
  done | sort -n
}
live() {
  local v pid
  v=$(readlink "$Q/$1" 2>/dev/null) && [ "$v" != done ] || return 1
  pid=${v%% *}
  kill -0 "$pid" 2>/dev/null || ps -p "$pid" >/dev/null 2>&1
}

alive() { kill -0 "$1" 2>/dev/null || ps -p "$1" >/dev/null 2>&1; }

# The lock is a symlink to a holder dir ($L.holder.*) filled before it is published: `owner` ("<owner> <time>"),
# `start` (epoch), `max_min` and, for a holder tied to a process, `pid`. An older script's lock is a plain dir.
# Every change of holder runs in `mutate`, under a kernel lock that dies with its process, so a check and the change
# it allows never interleave with another holder's.
mutate() { GPU_LOCK_DIR="$L" /usr/bin/lockf -k -t 5 "$L.mutation" "$BASH" "$0" _mutate "$@"; }

# Removes the published lock and its holder dir; call it only inside `mutate`.
drop() {
  local d
  if [ -L "$L" ]; then
    d=$(readlink "$L")
    rm -f "$L"
    case "$d" in "$L".holder.*) rm -rf "$d" ;; esac
  else
    rm -rf "$L"
  fi
}

# A holder whose recorded PID is gone is freed; a lock without a `pid` file never is.
reap() {
  local p
  p=$(cat "$L/pid" 2>/dev/null) && [ -n "$p" ] && ! alive "$p" && mutate reap
}

# A sleep a trapped signal interrupts at once (bash runs a trap only after its foreground command ends).
nap() { sleep "$1" & wait $!; }

# True when the holder's recorded PID is this process or one of its ancestors.
nested() {
  local want p=$$ i=0
  want=$(cat "$L/pid" 2>/dev/null) && [ -n "$want" ] || return 1
  while [ "$p" -gt 1 ] && [ "$i" -lt 64 ]; do
    [ "$p" = "$want" ] && return 0
    p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
    case "$p" in '' | *[!0-9]*) return 1 ;; esac
    i=$((i + 1))
  done
  return 1
}
nest_file() { printf '%s/nested.%s' "$L" "$(printf '%s' "$1" | tr -c 'A-Za-z0-9._-' '_')"; }

# Available memory in MiB: free, inactive, speculative and purgeable pages (GPU_LOCK_MEM_CMD replaces it in tests).
avail_mb() {
  if [ -n "${GPU_LOCK_MEM_CMD:-}" ]; then $GPU_LOCK_MEM_CMD; return; fi
  vm_stat | awk '/page size of/ {ps = $8} /^Pages (free|inactive|speculative|purgeable):/ {n += $NF}
    END {printf "%d\n", n * ps / 1048576}'
}

# Waits until two readings a poll apart differ by under 512 MiB, or the cap passes.
settle() {
  local i prev cur
  [ "$SETTLE_MAX" -gt 0 ] || return 0
  prev=$(avail_mb)
  for ((i = 0; i < SETTLE_MAX / (SETTLE_POLL > 0 ? SETTLE_POLL : 1); i++)); do
    nap "$SETTLE_POLL"
    cur=$(avail_mb)
    [ $((cur - prev)) -lt 512 ] && return 0
    prev=$cur
  done
  echo "gpu-lock: available memory still rising after ${SETTLE_MAX}s; starting anyway" >&2
}

# take <owner> <pid|empty> <max-min>: sets $claim (this take's holder dir) and $n (its ticket) for `abandon`.
take() {
  local owner=$1 last t ahead
  mkdir -p "$Q" || exit 1
  claim=$(mktemp -d "$L.holder.XXXXXXXX") || exit 1
  last=$(tickets | tail -1)
  n=$((${last:-0} + 1))
  until ln -s "$$ $owner" "$Q/$n" 2>/dev/null; do n=$((n + 1)); done
  while :; do
    reap
    ahead=
    for t in $(tickets); do
      [ "$t" -lt "$n" ] || break
      if live "$t"; then ahead=$t; break; fi
      rm -f "$Q/$t"
    done
    if [ -z "$ahead" ]; then
      { echo "$owner $(date '+%Y-%m-%d %H:%M:%S')" > "$claim/owner" && date +%s > "$claim/start" &&
        echo "$3" > "$claim/max_min" && { [ -z "$2" ] || echo "$2" > "$claim/pid"; }; } || exit 1
      mutate claim "$claim" && break
    fi
    nap "$POLL"
  done
  ln -s done "$Q/.done.$$" && mv -f "$Q/.done.$$" "$Q/$n"
  settle
}

# Until the caller has the lock, any exit or signal withdraws this take: its ticket, its holder dir, its lock.
arm() {
  claim= n=
  trap abandon EXIT
  trap 'exit 129' HUP
  trap 'exit 130' INT
  trap 'exit 143' TERM
}
abandon() {
  [ -n "$claim" ] || return 0
  [ "$(readlink "$L" 2>/dev/null)" != "$claim" ] || mutate cancel "$claim"
  [ "$(readlink "$L" 2>/dev/null)" = "$claim" ] || rm -rf "$claim"
  [ -z "$n" ] || [ "$(readlink "$Q/$n" 2>/dev/null)" != "$$ $owner" ] || rm -f "$Q/$n"
}

usage() {
  echo "usage: gpu-lock.sh run <owner> [--max-min N] -- <cmd...> | acquire <owner> [--pid P] [--max-min N] | release|break <owner> | status | rule" >&2
  exit 2
}

# parse <acquire|run> args...: sets $pid and $max, and REST (the command, for run).
parse() {
  local mode=$1
  shift
  while [ $# -gt 0 ]; do
    case "$1" in
      --pid) [ "$mode" = acquire ] || usage; pid=${2:-}; shift 2 || usage ;;
      --max-min) max=${2:-}; shift 2 || usage ;;
      --) [ "$mode" = run ] || usage; shift; break ;;
      *) usage ;;
    esac
  done
  case "$pid$max" in *[!0-9]*) usage ;; esac
  [ "$max" -ge 1 ] || usage
  REST=("$@")
  [ "$mode" = acquire ] || [ ${#REST[@]} -gt 0 ] || usage
}

case "${1:-}" in
  acquire)
    owner="${2:-}"; [ -n "$owner" ] || usage
    shift 2
    pid= max=15
    parse acquire "$@"
    if nested && echo "$$ $owner" > "$(nest_file "$owner")" 2>/dev/null; then exit 0; fi
    arm
    take "$owner" "$pid" "$max"
    trap - EXIT
    ;;
  run)
    owner="${2:-}"; [ -n "$owner" ] || usage
    shift 2
    pid= max=15
    parse run "$@"
    nested && exec "${REST[@]}"
    arm
    take "$owner" "$$" "$max"
    child=
    trap 'kill -TERM "$child" 2>/dev/null' INT TERM HUP
    "${REST[@]}" <&0 &
    child=$!
    echo "$child" > "$L/pid.$$" && mv -f "$L/pid.$$" "$L/pid"
    while :; do
      wait "$child"
      rc=$?
      kill -0 "$child" 2>/dev/null || break
    done
    exit "$rc"
    ;;
  release | break)
    owner="${2:-}"; [ -n "$owner" ] || usage
    if [ "$1" = release ] && [ -e "$(nest_file "$owner")" ]; then rm -f "$(nest_file "$owner")"; exit 0; fi
    mutate "$1" "$owner" || exit 1
    ;;
  _mutate)
    case "${2:-}" in
      claim)
        # A link whose holder dir is gone (a /tmp sweep) is free. Over an older script's plain dir, ln would put the
        # link inside it, hence the readlink check.
        if [ -L "$L" ] && [ ! -e "$L" ]; then rm -f "$L"; fi
        [ ! -e "$L" ] && [ ! -L "$L" ] && ln -s "$3" "$L" 2>/dev/null && [ "$(readlink "$L")" = "$3" ]
        ;;
      cancel) [ "$(readlink "$L" 2>/dev/null)" != "$3" ] || drop ;;
      reap)
        p=$(cat "$L/pid" 2>/dev/null) && [ -n "$p" ] && ! alive "$p" || exit 1
        o=$(cat "$L/owner" 2>/dev/null)
        drop
        echo "gpu-lock: freed the lock of ${o%% *}: holder pid $p is gone" >&2
        ;;
      release | break)
        holder=$(cut -d' ' -f1 "$L/owner" 2>/dev/null)
        if [ "$holder" != "$3" ]; then
          echo "gpu-lock: $3 does not hold the lock (holder: ${holder:-none})" >&2
          exit 1
        fi
        [ "$2" = break ] && echo "gpu-lock: broke the lock held by $(cat "$L/owner")" >&2
        drop
        ;;
      *) exit 2 ;;
    esac
    ;;
  rule)
    echo "$RULE"
    ;;
  status)
    reap
    if [ -d "$L" ]; then
      cat "$L/owner" 2>/dev/null || echo "unknown (lock dir without owner)"
      p=$(cat "$L/pid" 2>/dev/null)
      if [ -n "$p" ]; then
        max=$(cat "$L/max_min" 2>/dev/null || echo 15)
        now=$(date +%s)
        mins=$(((now - $(cat "$L/start" 2>/dev/null || echo "$now")) / 60))
        flag=
        [ "$mins" -gt "$max" ] && flag=" OVERDUE"
        echo "  pid $p alive, held $mins min of $max max$flag"
      else
        echo "  no pid recorded"
      fi
    else
      echo free
    fi
    i=0
    for t in $(tickets); do
      live "$t" || continue
      v=$(readlink "$Q/$t")
      i=$((i + 1))
      echo "  $i. ${v#* } (pid ${v%% *}, ticket $t)"
    done
    if [ -e "$QUIET" ]; then
      echo "QUIET set $((($(date +%s) - $(stat -f %m "$QUIET")) / 60)) min ago ($QUIET)"
    fi
    ;;
  *) usage ;;
esac
