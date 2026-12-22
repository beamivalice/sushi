#!/bin/bash
# sushi-test: tier=hermetic
. "$(dirname "$0")/private_cache.sh"
# test_tensor_staged_nax.sh — static guard for Sushi Cooler's NAX-enabled metallib and zero-MLX linkage.
#
# Verifies, without running any GPU code:
#   1. if zig-out/bin/sushi is built: it links ZERO libmlx, libmlxc, or libc++
#   2. sushi's minos (LC_BUILD_VERSION) is >= 26.2 (unlocking M5 NAX kernels)
#   3. zig-out/lib/sushi.metallib exists and contains *_nax kernels
#   4. no lib/mlx-src, lib/mlxc-src, or scripts/build-mlx.sh remain tracked in git
#
# Usage: ./tests/test_tensor_staged_nax.sh

set -u
cd "$(dirname "$0")/.." || exit 1

PASS=0
FAIL=0

ok()   { PASS=$((PASS + 1)); echo "  PASS: $1"; }
fail() { FAIL=$((FAIL + 1)); echo "  FAIL: $1"; }

echo "== zero MLX submodules/scripts tracked =="
TRACKED_MLX="$(git ls-files lib/mlx-src lib/mlxc-src scripts/build-mlx.sh 2>/dev/null || true)"
if [ -z "$TRACKED_MLX" ]; then
  ok "no MLX submodules or build-mlx.sh tracked"
else
  fail "tracked MLX artifacts remain: $TRACKED_MLX"
fi

echo "== sushi binary linkage + min-OS + metallib (if built) =="
BIN="zig-out/bin/sushi"
if [ -f "$BIN" ]; then
  if otool -L "$BIN" | grep -Eq "(libmlx|libmlxc|libc\+\+)"; then
    fail "sushi links disallowed MLX or C++ runtime:"$'\n'"$(otool -L "$BIN" | grep -E '(libmlx|libmlxc|libc\+\+)')"
  else
    ok "sushi links zero libmlx, libmlxc, or libc++"
  fi
  BIN_MINOS=$(otool -l "$BIN" | awk '/LC_BUILD_VERSION/{f=1} f && /minos/{print $2; exit}')
  BMAJOR=${BIN_MINOS%%.*}
  BMINOR=$(echo "$BIN_MINOS" | cut -d. -f2)
  if [ -n "$BIN_MINOS" ] && { [ "$BMAJOR" -gt 26 ] || { [ "$BMAJOR" -eq 26 ] && [ "${BMINOR:-0}" -ge 2 ]; }; }; then
    ok "sushi minos is $BIN_MINOS"
  else
    fail "sushi minos is '$BIN_MINOS' — must be >= 26.2 (build.zig os_version_min)"
  fi
  SUSHI_METALLIB="zig-out/lib/sushi.metallib"
  if [ -f "$SUSHI_METALLIB" ]; then
    ok "$SUSHI_METALLIB exists"
    SUSHI_NAX_COUNT=$(strings "$SUSHI_METALLIB" | grep -c "_nax" || true)
    if [ "$SUSHI_NAX_COUNT" -gt 0 ]; then
      ok "sushi.metallib contains NAX kernels ($SUSHI_NAX_COUNT symbol hits)"
    else
      fail "sushi.metallib has ZERO *_nax kernels — check build.zig -mmacosx-version-min=26.2 and Metal Toolchain"
    fi
  else
    fail "$SUSHI_METALLIB missing (zig build must install zig-out/lib/sushi.metallib)"
  fi
else
  echo "  NOTE: $BIN not built — linkage + minos + metallib checks skipped (build with: zig build -Doptimize=ReleaseFast)"
fi

echo
echo "$PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ] || exit 1
exit 0
