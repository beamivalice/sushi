#!/usr/bin/env bash
# Compile the local checkout (including uncommitted changes) to zig-out/bin/sushi, zig-out/bin/sushibar, and
# zig-out/bin/bento; zig build compiles all three in parallel.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

if [ ! -x .zig-toolchain/zig ]; then
  echo "compile.sh: missing Zig toolchain; run ./scripts/fetch-zig.sh first" >&2
  exit 1
fi

# Warm up the Metal toolchain mount once so parallel `xcrun -sdk macosx metal`
# build steps do not race in xcodebuild/DVTDownloads on a cold boot.
if ! xcrun -sdk macosx metal --version >/dev/null 2>&1; then
  echo "compile.sh: Metal compiler unavailable — run: xcodebuild -downloadComponent MetalToolchain" >&2
  exit 1
fi

now_ms() {
  perl -MTime::HiRes=clock_gettime,CLOCK_MONOTONIC -e 'printf "%d\n", clock_gettime(CLOCK_MONOTONIC) * 1000'
}

start_ms="$(now_ms)"
.zig-toolchain/zig build -Doptimize=ReleaseFast --prefix "$REPO_ROOT/zig-out" "$@"
elapsed_cs=$(( ($(now_ms) - start_ms + 5) / 10 ))
printf 'Built %s/zig-out/bin/{sushi,sushibar,bento} in %d.%02ds\n' \
  "$REPO_ROOT" $((elapsed_cs / 100)) $((elapsed_cs % 100))
