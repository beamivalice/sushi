#!/bin/bash
# sushi-test: tier=host
. "$(dirname "$0")/private_cache.sh"
# test_serving_deps.sh — the served binary's runtime dependency and refusal contract.
#
# Sushi 2.0 serves on Sushi Cooler (pure Zig + Metal, zero MLX, zero libc++).
# A stray `linkSystemLibrary(...)` re-links silently and can make the binary
# unlaunchable without a staged dylib no served path ever calls.
#
# Checks:
#   1. zig-out/bin/sushi exists (build it first)
#   2. otool -L lists no non-system dylib (zero libwebp/libsharpyuv/Homebrew)
#   3. zero libmlx, libmlxc, or libc++ linkage in sushi (and bento/sushibar if built)
#   4. an unknown or removed flag is REJECTED BY NAME, never silently eaten — a script
#      that passes one must fail loudly, not serve under different settings (the
#      flag-eater rule, docs/server-lifecycle.md)
#   5. a checkpoint in an unsupported file format is refused by name before load
#
# No model, no server, seconds.
#
# Usage: ./tests/test_serving_deps.sh

set -u
cd "$(dirname "$0")/.." || exit 1

BIN="zig-out/bin/sushi"
PASS=0
FAIL=0

ok()   { PASS=$((PASS + 1)); echo "  PASS: $1"; }
fail() { FAIL=$((FAIL + 1)); echo "  FAIL: $1"; }

echo "== binary =="
if [ -x "$BIN" ]; then
  ok "$BIN exists"
else
  echo "  FAIL: $BIN missing — run: ./.zig-toolchain/zig build -Doptimize=ReleaseFast"
  exit 1
fi

echo "== linked libraries =="
LINKED=$(otool -L "$BIN" | tail -n +2)
echo "$LINKED" | sed 's/^/    /'

STRAY=$(echo "$LINKED" | awk '{print $1}' | grep -v -E '^(/System/|/usr/lib/)')
if [ -n "$STRAY" ]; then
  fail "unexpected non-system dylib(s): $(echo "$STRAY" | tr '\n' ' ')"
else
  ok "no non-system dylib linked"
fi

if echo "$LINKED" | grep -qiE 'libwebp|libsharpyuv|/opt/homebrew/'; then
  fail "libwebp, libsharpyuv, or /opt/homebrew/ path is linked"
else
  ok "zero libwebp, libsharpyuv, or /opt/homebrew/ linkage"
fi

if echo "$LINKED" | grep -q "IOReport"; then
  fail "libIOReport is linked: it is an undocumented library, bound at run time by energy.zig so a macOS without it still runs"
else
  ok "libIOReport is not linked (bound at run time)"
fi

if echo "$LINKED" | grep -q "Accelerate.framework"; then
  fail "Accelerate.framework is linked into $BIN (serving binary must shed Accelerate alongside bento)"
else
  ok "zero Accelerate.framework linkage in $BIN"
fi

if echo "$LINKED" | grep -qiE "libmlx|libmlxc|libc\+\+"; then
  fail "disallowed MLX or libc++ dylib linked into $BIN:"$'\n'"$(echo "$LINKED" | grep -iE 'libmlx|libmlxc|libc\+\+')"
else
  ok "zero libmlx, libmlxc, and libc++ linkage in $BIN"
fi

check_extra_artifact() {
  local art="$1"
  local kind="$2"
  local allow_accelerate="$3"
  local art_linked
  art_linked=$(otool -L "$art" | tail -n +2)
  local art_stray
  if [ "$kind" = "dylib" ]; then
    art_stray=$(echo "$art_linked" | tail -n +2 | awk '{print $1}' | grep -v -E '^(/System/|/usr/lib/)')
  else
    art_stray=$(echo "$art_linked" | awk '{print $1}' | grep -v -E '^(/System/|/usr/lib/)')
  fi
  if [ -n "$art_stray" ]; then
    fail "unexpected non-system dylib(s) in $art: $(echo "$art_stray" | tr '\n' ' ')"
  else
    ok "no non-system dylib linked in $art"
  fi
  if echo "$art_linked" | grep -qiE 'libwebp|libsharpyuv|/opt/homebrew/'; then
    fail "libwebp, libsharpyuv, or /opt/homebrew/ path linked in $art"
  else
    ok "zero libwebp, libsharpyuv, or /opt/homebrew/ linkage in $art"
  fi
  if echo "$art_linked" | grep -q "IOReport"; then
    fail "libIOReport is linked in $art"
  else
    ok "libIOReport is not linked in $art"
  fi
  if [ "$allow_accelerate" = "no" ]; then
    if echo "$art_linked" | grep -q "Accelerate.framework"; then
      fail "Accelerate.framework is linked in $art"
    else
      ok "zero Accelerate.framework linkage in $art"
    fi
  fi
  if echo "$art_linked" | grep -qiE "libmlx|libmlxc|libc\+\+"; then
    fail "disallowed MLX or libc++ dylib linked into $art"
  else
    ok "zero libmlx, libmlxc, and libc++ linkage in $art"
  fi
}

for extra_bin in zig-out/bin/bento zig-out/bin/sushibar; do
  if [ -x "$extra_bin" ]; then
    allow_acc="yes"
    [ "$extra_bin" = "zig-out/bin/sushibar" ] && allow_acc="no"
    check_extra_artifact "$extra_bin" bin "$allow_acc"
  fi
done

if [ -f zig-out/lib/libsushi_engine.dylib ]; then
  check_extra_artifact zig-out/lib/libsushi_engine.dylib dylib no
fi

echo "== unknown flags rejected by name =="
check_flag() {
  # "$@" is the flag as a launch script would pass it.
  OUT=$("$BIN" "$@" 2>&1)
  RC=$?
  if [ "$RC" -eq 0 ]; then
    fail "$1 exited 0 — the flag was silently eaten"
  elif echo "$OUT" | grep -q -- "$1"; then
    ok "$1 refused by name"
  else
    fail "$1 exited $RC but never named itself: $(echo "$OUT" | head -1)"
  fi
}
check_flag --no-such-flag 8
check_flag --qwen-mlx-engine
check_flag --ds41-mlx-engine
# Full table of removed launch flags is tested in-process in src/cli_flags.zig (`tryParseLaunchArgs`).

echo "== unsupported checkpoint format refused by name =="
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
printf 'GGUF' > "$TMP/model.gguf"
OUT=$("$BIN" --model "$TMP/model.gguf" 2>&1)
RC=$?
if [ "$RC" -ne 0 ] && echo "$OUT" | grep -q "unsupported model format"; then
  ok "unsupported format refused by name (exit $RC)"
else
  fail "unsupported format not refused by name (exit $RC): $(echo "$OUT" | tail -1)"
fi

echo
echo "PASS: $PASS  FAIL: $FAIL"
[ "$FAIL" -eq 0 ]
