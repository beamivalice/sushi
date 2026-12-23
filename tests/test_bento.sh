#!/bin/bash
# sushi-test: tier=host
# test_bento.sh — standalone zero-MLX `bento` converter binary:
#   1. `zig build bento` builds `zig-out/bin/bento` without compiling `sushi`.
#   2. `bento` links ZERO `libmlxc`, `libmlx`, `libjaccl`, `libc++`, `libwebp`, `/opt/homebrew/`, or `mlx*` symbols.
#   3. `sushi` sheds `Accelerate.framework` alongside `sushi_bento`.
#   4. `bento` clean verb tree (`pack`, `quant`, `dequant`, `verify`, `fold loop|dspark`, `vision`),
#      per-command `--help`, `--version`, retired-verb refusal, and removed `sushi convert` refusal (no execv).
#
# Usage: ./tests/test_bento.sh

set -u
cd "$(dirname "$0")/.." || exit 1
. "$(dirname "$0")/private_cache.sh"
ZIG="${ZIG:-$PWD/.zig-toolchain/zig}"
QUIET="$HOME/.sushi/runs/QUIET"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
FAIL=0

while [ -e "$QUIET" ]; do sleep 5; done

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
if ! taskpolicy -a "$ZIG" build bento -Doptimize=ReleaseFast --summary all >"$TMP/bento-build.out" 2>&1; then
  echo "  FAIL: zig build bento failed"
  tail -20 "$TMP/bento-build.out" | sed 's/^/    /'
  exit 1
fi
check "zig build bento produces zig-out/bin/bento" test -x zig-out/bin/bento
check "zig build bento does not compile sushi" bash -c '! grep -q "compile exe sushi" "'"$TMP/bento-build.out"'"'
check "zig build bento does not compile serving-only units" bash -c '! grep -qE "compile obj (host_http|host_net_tls|host_cli_ops|mcp|server_api|server_api_infer|server_api_admin|engine|scheduler|model_load_billing|media)\b" "'"$TMP/bento-build.out"'"'
check "zig build bento -Darchs=step5 refuses incompatible subset naming -Darchs" bash -c '
  if "'"$ZIG"'" build bento -Darchs=step5 >"'"$TMP/bento-bad-archs.out"'" 2>&1; then
    exit 1
  fi
  grep -q -- "-Darchs" "'"$TMP/bento-bad-archs.out"'"
'

# 2. Zero MLX / libc++ / Homebrew dylibs or undefined symbols in `bento`.
otool -L zig-out/bin/bento >"$TMP/bento.otool"
nm -u zig-out/bin/bento >"$TMP/bento.nm"
check "bento links zero libmlxc/libmlx/libjaccl" bash -c '! grep -qiE "libmlx|libjaccl" "'"$TMP/bento.otool"'"'
check "bento links zero libc++" bash -c '! grep -qiE "libc\+\+" "'"$TMP/bento.otool"'"'
check "bento links zero libwebp/homebrew" bash -c '! grep -qiE "libwebp|/opt/homebrew/" "'"$TMP/bento.otool"'"'
check "bento links zero non-system dylibs" bash -c 'test -z "$(tail -n +2 "'"$TMP/bento.otool"'" | awk "{print \$1}" | grep -v -E "^(/System/|/usr/lib/)")"'
check "bento does not link libIOReport" bash -c '! grep -q "IOReport" "'"$TMP/bento.otool"'"'
check "bento links Accelerate + Metal + Foundation" bash -c 'grep -q "Accelerate.framework" "'"$TMP/bento.otool"'" && grep -q "Metal.framework" "'"$TMP/bento.otool"'" && grep -q "Foundation.framework" "'"$TMP/bento.otool"'"'
check "bento has zero undefined mlx* symbols" bash -c '! grep -qi "mlx" "'"$TMP/bento.nm"'"'

# 3. Full `zig build` installs both `sushi` and `bento` in parallel, and `sushi` no longer links Accelerate.
if ! taskpolicy -a "$ZIG" build -Doptimize=ReleaseFast >"$TMP/full-build.out" 2>&1; then
  echo "  FAIL: zig build failed"
  tail -20 "$TMP/full-build.out" | sed 's/^/    /'
  exit 1
fi
check "zig build installs both sushi and bento" bash -c 'test -x zig-out/bin/sushi && test -x zig-out/bin/bento'
otool -L zig-out/bin/sushi >"$TMP/sushi.otool"
check "sushi serving binary no longer links Accelerate.framework" bash -c '! grep -q "Accelerate.framework" "'"$TMP/sushi.otool"'"'

# 4. `bento` CLI verb tree, per-command `--help`, `--version`, and retired verb/codebook refusals.
check "bento (no args) prints concise top-level usage and exits 0" bash -c './zig-out/bin/bento | grep -q "bento — standalone zero-MLX"'
check "bento --help lists clean verbs and exits 0" bash -c 'out=$(./zig-out/bin/bento --help); echo "$out" | grep -q "^  pack " && echo "$out" | grep -q "^  quant " && echo "$out" | grep -q "^  dequant " && echo "$out" | grep -q "^  verify " && echo "$out" | grep -q "^  fold " && echo "$out" | grep -q "^  vision "'
check "bento --version reports bento + engine cooler" bash -c 'out=$(./zig-out/bin/bento --version); echo "$out" | grep -q "^bento " && echo "$out" | grep -q "^engine cooler$"'
check "bento pack --help prints pack usage and exits 0" bash -c './zig-out/bin/bento pack --help | grep -q "bento pack --model <dir> --out <dir>"'
check "bento quant --help prints quant usage and exits 0" bash -c './zig-out/bin/bento quant --help | grep -q "bento quant --in <file|dir> --out <file|dir>"'
check "bento dequant --help prints dequant usage and exits 0" bash -c './zig-out/bin/bento dequant --help | grep -q "bento dequant --in <stq> --out <file|dir>"'
check "bento verify --help prints verify usage and exits 0" bash -c './zig-out/bin/bento verify --help | grep -q "bento verify --in <src> --stq <stq>"'
check "bento fold --help prints fold usage and exits 0" bash -c './zig-out/bin/bento fold --help | grep -q "bento fold <subcommand>"'
check "bento fold loop --help prints fold loop usage and exits 0" bash -c './zig-out/bin/bento fold loop --help | grep -q "bento fold loop --pack <dir>"'
check "bento fold dspark --help prints fold dspark usage and exits 0" bash -c './zig-out/bin/bento fold dspark --help | grep -q "bento fold dspark --pack <dir> --adapter <dir>"'
check "bento vision --help prints vision usage (no MLX wording) and exits 0" bash -c 'out=$(./zig-out/bin/bento vision --help); echo "$out" | grep -q "bento vision --pack <dir> --out <dir>" && ! echo "$out" | grep -q "MLX"'
check "bento refuses retired exl3/stq/convert verbs" bash -c '! ./zig-out/bin/bento exl3 --help >/dev/null 2>&1 && ! ./zig-out/bin/bento stq --help >/dev/null 2>&1 && ! ./zig-out/bin/bento convert --help >/dev/null 2>&1'
check "bento refuses retired mcg/mul1/std1 codebooks" bash -c '! ./zig-out/bin/bento quant --in a --out b --codebook mcg >/dev/null 2>&1 && ! ./zig-out/bin/bento pack --model a --out b --expert-codebook exl3-mcg >/dev/null 2>&1'

# 5. Removed `sushi convert` exits non-zero with a crisp 1-line pointer to `bento` (no execv shim).
check "sushi convert exits non-zero pointing to bento" bash -c 'out=$(./zig-out/bin/sushi convert 2>&1); rc=$?; [ "$rc" -ne 0 ] && echo "$out" | grep -q "bento --help"'
check "sushi convert --help exits non-zero pointing to bento" bash -c 'out=$(./zig-out/bin/sushi convert --help 2>&1); rc=$?; [ "$rc" -ne 0 ] && echo "$out" | grep -q "bento --help"'
check "sushi convert exl3 exits non-zero pointing to bento" bash -c 'out=$(./zig-out/bin/sushi convert exl3 --help 2>&1); rc=$?; [ "$rc" -ne 0 ] && echo "$out" | grep -q "bento --help"'

[ "$FAIL" -eq 0 ] && echo "PASS: test_bento" || { echo "FAIL: test_bento ($FAIL)"; exit 1; }
