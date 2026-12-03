#!/bin/bash
# sushi-test: tier=hermetic
# Regression guard for tests/bench.sh (M-71): a refused second bench.sh must never clear QUIET mode,
# reset fans (`fanctl auto`), or release the GPU lock under a live benchmark; cleanup only restores
# resources this invocation actually changed, and the cleanup trap is armed strictly after lock acquire.
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT="$PWD"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
PASS=0
FAIL=0
ok() {
  if [ "$2" = "$3" ]; then PASS=$((PASS + 1)); echo "  PASS $1"
  else FAIL=$((FAIL + 1)); echo "  FAIL $1 — expected [$3], got [$2]"; fi
}
has() {
  if printf '%s' "$2" | grep -qF -- "$3"; then PASS=$((PASS + 1)); echo "  PASS $1"
  else FAIL=$((FAIL + 1)); echo "  FAIL $1 — [$3] missing from: $(printf '%s' "$2" | tail -5)"; fi
}

g() { git -c user.name=t -c user.email=t@t "$@"; }

# ---- scratch repo holding a copy of tests/bench.sh ----
REPO="$TMP/repo"
mkdir -p "$REPO/tests" "$REPO/scripts" "$REPO/.zig-toolchain" "$REPO/zig-out/bin" "$TMP/pack" "$TMP/bin"
g init -q "$REPO"
cp "$ROOT/tests/bench.sh" "$REPO/tests/bench.sh"
chmod +x "$REPO/tests/bench.sh"
echo 'seed' > "$REPO/README.md"
g -C "$REPO" add tests/bench.sh README.md
g -C "$REPO" commit -qm init

CALLS="$TMP/calls.log"

cat > "$REPO/.zig-toolchain/zig" << 'EOF'
#!/bin/bash
echo "zig $*" >> "$STUB_CALLS"
if [ -n "${STUB_ZIG_CREATE_QUIET:-}" ]; then
  mkdir -p "$(dirname "$STUB_ZIG_CREATE_QUIET")"
  touch "$STUB_ZIG_CREATE_QUIET"
fi
exit "${STUB_ZIG_RC:-0}"
EOF

cat > "$REPO/zig-out/bin/sushi" << 'EOF'
#!/bin/bash
if [ "$1" = --serve ]; then
  sleep 30
  exit 0
fi
echo "sushi $*" >> "$STUB_CALLS"
exit "${STUB_BENCH_RC:-0}"
EOF

cat > "$REPO/scripts/gpu-lock.sh" << 'EOF'
#!/bin/bash
echo "lock $*" >> "$STUB_CALLS"
if [ "$1" = acquire ] && [ "${STUB_LOCK_FAIL:-0}" = 1 ]; then
  echo "gpu-lock: refused" >&2
  exit 1
fi
exit 0
EOF

cat > "$TMP/bin/pgrep" << 'EOF'
#!/bin/bash
if [ "$1" = -x ] && [ "$2" = "${STUB_PGREP_MATCH:-}" ]; then
  echo 99999
  exit 0
fi
exit 1
EOF

cat > "$TMP/bin/pmset" << 'EOF'
#!/bin/bash
echo "${STUB_PMSET:-Now drawing from 'AC Power'}"
EOF

cat > "$TMP/bin/fanctl" << 'EOF'
#!/bin/bash
echo "fanctl $*" >> "$STUB_CALLS"
if [ "$1" = max ] && [ "${STUB_FANCTL_MAX_FAIL:-0}" = 1 ]; then
  exit 1
fi
if [ "$1" = status ]; then
  echo '{"topTemps":[{"celsius":42}]}'
fi
exit 0
EOF

cat > "$TMP/bin/taskpolicy" << 'EOF'
#!/bin/bash
[ "$1" = -a ] && shift
exec "$@"
EOF

cat > "$TMP/bin/system_profiler" << 'EOF'
#!/bin/bash
if [ "${STUB_STUDIO:-0}" = 1 ]; then
  echo "      Model Name: Mac Studio"
else
  echo "      Model Name: MacBook Pro"
fi
EOF

cat > "$TMP/bin/notifyutil" << 'EOF'
#!/bin/bash
echo "com.apple.system.thermalpressurelevel 0"
EOF

cat > "$TMP/bin/curl" << 'EOF'
#!/bin/bash
exit 0
EOF

cat > "$TMP/bin/ps" << 'EOF'
#!/bin/bash
exit 0
EOF

chmod +x "$REPO/.zig-toolchain/zig" "$REPO/zig-out/bin/sushi" "$REPO/scripts/gpu-lock.sh" \
  "$TMP/bin/pgrep" "$TMP/bin/pmset" "$TMP/bin/fanctl" "$TMP/bin/taskpolicy" \
  "$TMP/bin/system_profiler" "$TMP/bin/notifyutil" "$TMP/bin/curl" "$TMP/bin/ps"

HOME_DIR="$TMP/home"
QUIET="$HOME_DIR/.sushi/runs/QUIET"
mkdir -p "$HOME_DIR/.sushi/runs"

run_bench() {
  local vars=()
  while [ "$1" != -- ]; do vars+=("$1"); shift; done
  shift
  : > "$CALLS"
  OUT="$(env HOME="$HOME_DIR" SUSHI_PREFIX_CACHE_DIR="$TMP/cache" PATH="$TMP/bin:$PATH" STUB_CALLS="$CALLS" ${vars[@]+"${vars[@]}"} \
    bash "$REPO/tests/bench.sh" --tag test --port 18951 "$TMP/pack" "$@" 2>&1)"
  RC=$?
}

echo "── refused by running sushi process ──"
touch "$QUIET"
run_bench STUB_PGREP_MATCH=sushi --
ok "refused when another sushi runs" "$([ "$RC" -ne 0 ] && echo yes || echo no)" "yes"
has "  names the running process" "$OUT" "a sushi process is running"
ok "  leaves pre-existing QUIET untouched" "$([ -e "$QUIET" ] && echo yes || echo no)" "yes"
ok "  does not call fanctl auto" "$(grep -c '^fanctl auto' "$CALLS")" "0"
ok "  does not call gpu-lock release" "$(grep -c '^lock release' "$CALLS")" "0"

echo "── refused by non-AC power ──"
touch "$QUIET"
run_bench STUB_PMSET="Now drawing from 'Battery Power'" --
ok "refused on battery power" "$([ "$RC" -ne 0 ] && echo yes || echo no)" "yes"
ok "  leaves pre-existing QUIET untouched" "$([ -e "$QUIET" ] && echo yes || echo no)" "yes"
ok "  does not call fanctl auto" "$(grep -c '^fanctl auto' "$CALLS")" "0"

echo "── refused when GPU lock acquire fails while another bench raised QUIET ──"
rm -f "$QUIET"
run_bench STUB_ZIG_CREATE_QUIET="$QUIET" STUB_LOCK_FAIL=1 --
ok "refused when gpu-lock acquire fails" "$([ "$RC" -ne 0 ] && echo yes || echo no)" "yes"
has "  names the GPU lock failure" "$OUT" "could not take the GPU lock"
ok "  leaves live benchmark QUIET untouched" "$([ -e "$QUIET" ] && echo yes || echo no)" "yes"
ok "  does not call fanctl auto" "$(grep -c '^fanctl auto' "$CALLS")" "0"
ok "  does not call gpu-lock release" "$(grep -c '^lock release' "$CALLS")" "0"

echo "── acquired lock: Mac Studio (no fan raise -> no fanctl auto) ──"
rm -f "$QUIET"
run_bench STUB_STUDIO=1 --
ok "succeeds on Mac Studio" "$RC" "0"
ok "  clears its own QUIET on exit" "$([ -e "$QUIET" ] && echo yes || echo no)" "no"
ok "  releases its own GPU lock" "$(grep -c '^lock release bench-test' "$CALLS")" "1"
ok "  does not call fanctl auto when fans were never raised" "$(grep -c '^fanctl auto' "$CALLS")" "0"

echo "── acquired lock: fanctl max fails -> no fanctl auto on exit ──"
rm -f "$QUIET"
run_bench STUB_STUDIO=0 STUB_FANCTL_MAX_FAIL=1 --
ok "succeeds when fanctl max fails" "$RC" "0"
ok "  clears its own QUIET on exit" "$([ -e "$QUIET" ] && echo yes || echo no)" "no"
ok "  releases its own GPU lock" "$(grep -c '^lock release bench-test' "$CALLS")" "1"
ok "  does not call fanctl auto after failed fanctl max" "$(grep -c '^fanctl auto' "$CALLS")" "0"

echo "── acquired lock: fanctl max succeeds -> restores fans on exit ──"
rm -f "$QUIET"
run_bench STUB_STUDIO=0 STUB_FANCTL_MAX_FAIL=0 --
ok "succeeds on non-Studio box" "$RC" "0"
ok "  raised fans with fanctl max" "$(grep -c '^fanctl max' "$CALLS")" "1"
ok "  restored fans with fanctl auto on exit" "$(grep -c '^fanctl auto' "$CALLS")" "1"
ok "  clears its own QUIET on exit" "$([ -e "$QUIET" ] && echo yes || echo no)" "no"
ok "  releases its own GPU lock" "$(grep -c '^lock release bench-test' "$CALLS")" "1"

echo
TOTAL=$((PASS + FAIL))
if [ "$FAIL" -eq 0 ]; then echo "PASS $TOTAL/$TOTAL"; exit 0
else echo "FAIL $FAIL/$TOTAL"; exit 1; fi
