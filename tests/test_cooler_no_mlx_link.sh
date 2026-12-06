#!/bin/bash
# sushi-test: tier=tool
. "$(dirname "$0")/private_cache.sh"
# test_cooler_no_mlx_link.sh — Day-1 zero-MLX link gate for `-Dmlx=false` builds.
#
# Verifies on `zig-out/bin/sushi` (or `$1` if passed):
#   1. `otool -L` links ZERO `libmlxc`, `libmlx`, or `libc++` libraries
#   2. `nm -u` has ZERO undefined `_mlx_` / `mlx_` symbols
#   3. `./zig-out/bin/sushi --version` exits 0 and reports `mlx none` and `mlx-c none`
#   4. `./zig-out/bin/sushi --guest-manifest` exits 0 with valid JSON (`"mlx": "none"`, `"mlx_c": "none"`)
#   5. `./zig-out/bin/sushi convert` refuses cleanly without MLX

set -euo pipefail
cd "$(dirname "$0")/.."

BIN="${1:-zig-out/bin/sushi}"
if [ ! -x "$BIN" ]; then
    echo "FAIL: binary not found or not executable: $BIN"
    exit 1
fi

FAIL=0

# 1. Zero MLX / libc++ dylib dependencies
otool_out="$(otool -L "$BIN")"
bad_libs="$(printf '%s\n' "$otool_out" | grep -E 'libmlxc|libmlx|libc\+\+' || true)"
if [ -n "$bad_libs" ]; then
    echo "FAIL: $BIN links forbidden MLX/libc++ libraries:"
    printf '%s\n' "$bad_libs"
    FAIL=1
fi

# 2. Zero undefined MLX C symbols
nm_out="$(nm -u "$BIN")"
bad_syms="$(printf '%s\n' "$nm_out" | grep -E '(^|[[:space:]])_?_mlx_|(^|[[:space:]])_?mlx_' || true)"
if [ -n "$bad_syms" ]; then
    echo "FAIL: $BIN has undefined MLX symbols:"
    printf '%s\n' "$bad_syms" | sed -n '1,20p'
    FAIL=1
fi

# 3. `--version` succeeds and emits `mlx none` and `mlx-c none`
ver_out="$("$BIN" --version)"
if ! grep -qx 'mlx none' <<<"$ver_out"; then
    echo "FAIL: $BIN --version missing 'mlx none':"
    printf '%s\n' "$ver_out"
    FAIL=1
fi
if ! grep -qx 'mlx-c none' <<<"$ver_out"; then
    echo "FAIL: $BIN --version missing 'mlx-c none':"
    printf '%s\n' "$ver_out"
    FAIL=1
fi

# 4. `--guest-manifest` succeeds and emits valid JSON with mlx=none and mlx_c=none
manifest_out="$("$BIN" --guest-manifest)"
if ! python3 -c '
import json, sys
doc = json.loads(sys.argv[1])
mlx = doc.get("mlx")
mlx_c = doc.get("mlx_c")
assert mlx == "none", f"expected mlx=none, got {mlx!r}"
assert mlx_c == "none", f"expected mlx_c=none, got {mlx_c!r}"
assert "model_types" in doc and isinstance(doc["model_types"], list)
' "$manifest_out"; then
    echo "FAIL: $BIN --guest-manifest invalid:"
    printf '%s\n' "$manifest_out"
    FAIL=1
fi

# 5. `convert` refuses cleanly under `-Dmlx=false` without waking Metal
convert_out=""
if convert_out="$("$BIN" convert 2>&1)"; then
    echo "FAIL: $BIN convert succeeded unexpectedly under -Dmlx=false"
    FAIL=1
elif ! grep -q 'convert requires MLX' <<<"$convert_out"; then
    echo "FAIL: $BIN convert did not print clean MLX refusal:"
    printf '%s\n' "$convert_out"
    FAIL=1
elif grep -q '^\[mem\]' <<<"$convert_out"; then
    echo "FAIL: $BIN convert woke Metal/mem before refusing:"
    printf '%s\n' "$convert_out"
    FAIL=1
fi

if [ "$FAIL" -ne 0 ]; then
    exit 1
fi

echo "PASS: $BIN links zero MLX/libc++ libs, zero _mlx_ symbols, and passes --version / --guest-manifest / convert refusal"
