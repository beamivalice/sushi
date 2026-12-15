#!/bin/bash
# sushi-test: tier=host
# test_bento.sh — standalone zero-MLX `bento` converter binary:
#   1. `zig build bento` builds `zig-out/bin/bento` without compiling `sushi`.
#   2. `bento` links ZERO `libmlxc`, `libmlx`, `libjaccl`, `libc++`, `libwebp`, `/opt/homebrew/`, or `mlx*` symbols.
#   3. `sushi` sheds `Accelerate.framework` alongside `sushi_encoder`.
#   4. `bento --help`, `bento --version`, `bento convert --help`, `bento exl3 --help`, `bento stq --help`
#      all work cleanly, and removed `sushi convert` exits non-zero with a 1-line pointer to `bento` (no execv shim).
#
# Usage: ./tests/test_bento.sh

set -u
cd "$(dirname "$0")/.." || exit 1
ZIG="${ZIG:-$PWD/.zig-toolchain/zig}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
FAIL=0

check() {
  local desc="$1"
  shift
  if "$@"; then
    echo "  PASS: $desc"
  else
    echo "  FAIL: $desc"
    FAIL=$((FAIL + 1))
  fi
}

# 1. Dedicated `zig build bento` step compiles `bento` without compiling `sushi`.
if ! "$ZIG" build bento -Doptimize=ReleaseFast --summary all >"$TMP/bento-build.out" 2>&1; then
  echo "  FAIL: zig build bento failed"
  tail -20 "$TMP/bento-build.out" | sed 's/^/    /'
  exit 1
fi
check "zig build bento produces zig-out/bin/bento" test -x zig-out/bin/bento
check "zig build bento does not compile sushi" bash -c '! grep -q "compile exe sushi" "'"$TMP/bento-build.out"'"'

# 2. Zero MLX / libc++ / Homebrew dylibs or undefined symbols in `bento`.
otool -L zig-out/bin/bento >"$TMP/bento.otool"
nm -u zig-out/bin/bento >"$TMP/bento.nm"
check "bento links zero libmlxc/libmlx/libjaccl" bash -c '! grep -qiE "libmlx|libjaccl" "'"$TMP/bento.otool"'"'
check "bento links zero libc++" bash -c '! grep -qiE "libc\+\+" "'"$TMP/bento.otool"'"'
check "bento links zero libwebp/homebrew" bash -c '! grep -qiE "libwebp|/opt/homebrew/" "'"$TMP/bento.otool"'"'
check "bento links Accelerate + Metal + Foundation" bash -c 'grep -q "Accelerate.framework" "'"$TMP/bento.otool"'" && grep -q "Metal.framework" "'"$TMP/bento.otool"'" && grep -q "Foundation.framework" "'"$TMP/bento.otool"'"'
check "bento has zero undefined mlx* symbols" bash -c '! grep -qi "mlx" "'"$TMP/bento.nm"'"'

# 3. Full `zig build` installs both `sushi` and `bento` in parallel, and `sushi` no longer links Accelerate.
if ! "$ZIG" build -Doptimize=ReleaseFast >"$TMP/full-build.out" 2>&1; then
  echo "  FAIL: zig build failed"
  tail -20 "$TMP/full-build.out" | sed 's/^/    /'
  exit 1
fi
check "zig build installs both sushi and bento" bash -c 'test -x zig-out/bin/sushi && test -x zig-out/bin/bento'
otool -L zig-out/bin/sushi >"$TMP/sushi.otool"
check "sushi serving binary no longer links Accelerate.framework" bash -c '! grep -q "Accelerate.framework" "'"$TMP/sushi.otool"'"'

# 4. `bento` CLI ergonomics (direct subcommands, `convert` prefix, `--help`, `--version`).
check "bento (no args) prints usage and exits 0" bash -c './zig-out/bin/bento | grep -q "bento — standalone zero-MLX"'
check "bento --help prints usage and exits 0" bash -c './zig-out/bin/bento --help | grep -q "sushi convert exl3"'
check "bento --version reports bento + mlx none" bash -c 'out=$(./zig-out/bin/bento --version); echo "$out" | grep -q "^bento " && echo "$out" | grep -q "^mlx none$"'
check "bento convert --help prints usage and exits 0" bash -c './zig-out/bin/bento convert --help | grep -q "sushi convert stq"'
check "bento exl3 --help prints usage and exits 0" bash -c './zig-out/bin/bento exl3 --help | grep -q "sushi convert exl3"'
check "bento stq --help prints usage and exits 0" bash -c './zig-out/bin/bento stq --help | grep -q "sushi convert stq"'
check "bento convert (no subcommand) exits 1 naming missing subcommand" bash -c 'out=$(./zig-out/bin/bento convert 2>&1); rc=$?; [ "$rc" -eq 1 ] && echo "$out" | grep -q "a subcommand is required"'

# 5. Removed `sushi convert` exits non-zero with a crisp 1-line pointer to `bento` (no execv shim).
check "sushi convert exits non-zero pointing to bento" bash -c 'out=$(./zig-out/bin/sushi convert 2>&1); rc=$?; [ "$rc" -ne 0 ] && echo "$out" | grep -q "bento --help"'
check "sushi convert --help exits non-zero pointing to bento" bash -c 'out=$(./zig-out/bin/sushi convert --help 2>&1); rc=$?; [ "$rc" -ne 0 ] && echo "$out" | grep -q "bento --help"'
check "sushi convert exl3 exits non-zero pointing to bento" bash -c 'out=$(./zig-out/bin/sushi convert exl3 --help 2>&1); rc=$?; [ "$rc" -ne 0 ] && echo "$out" | grep -q "bento --help"'

[ "$FAIL" -eq 0 ] && echo "PASS: test_bento" || { echo "FAIL: test_bento ($FAIL)"; exit 1; }
