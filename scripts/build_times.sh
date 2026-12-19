#!/usr/bin/env bash
# Reproducible clean & 1-line incremental build timing harness for Sushi.
#
# Measures (with `-Dunits=true` default on macOS, or `-- -Dunits=false` for single-unit baseline):
#   1. `zig build check` (-fno-emit-bin semantic check)
#   2. Full ReleaseFast build (`zig build -Doptimize=ReleaseFast`, i.e. `./compile.sh`)
#   3. Optional `zig build engine-dylib -Doptimize=ReleaseFast -Darchs=qwen4,dsv41`
#   4. 1-line comment-touch incremental rebuilds (with guaranteed restore via trap)
#
# Usage:
#   ./scripts/build_times.sh --check-only [--clean] [-- <extra zig build args>]
#   ./scripts/build_times.sh [--clean] [--wave3-incr] [--engine-dylib] [-- <extra zig build args>]
#   ./scripts/build_times.sh --help
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ZIG="$REPO_ROOT/.zig-toolchain/zig"
if [ ! -x "$ZIG" ]; then
  echo "build_times.sh: missing $ZIG; run ./scripts/fetch-zig.sh first" >&2
  exit 1
fi

usage() {
  cat <<'EOF'
Usage: ./scripts/build_times.sh [options] [-- <extra zig build args>]

Options:
  --check-only        Run only `zig build check` (and optional --incr check)
  --skip-check        Skip `zig build check`
  --clean             Use a fresh isolated temp --cache-dir for cold timings
  --in-place-clean    Delete .zig-cache before measuring (mutates repo cache!)
  --engine-dylib      Also time `zig build engine-dylib -Doptimize=ReleaseFast -Darchs=qwen4,dsv41`
  --wave3-incr        Measure all 5 Wave 3 single-unit incremental probes:
                        src/http_routes.zig (host.o)
                        src/scheduler.zig (engine.o)
                        src/qwen4/qwen4_forward.zig (qwen4.o)
                        src/tensor/matmul.zig (cooler.o)
                        src/bento/arch/qwen4.zig (bento.o)
  --incr <file>       Measure 1-line incremental rebuild after touching <file>
                      (repeatable; default when not --check-only: src/http_routes.zig)
  --no-incr           Skip incremental rebuild timing
  --skip-release      Skip ReleaseFast full build timing
  --help              Show this help

Examples:
  ./scripts/build_times.sh --check-only
  ./scripts/build_times.sh --clean --wave3-incr --engine-dylib
  ./scripts/build_times.sh --clean --skip-check --no-incr -- -Dunits=false
EOF
}

CHECK_ONLY=0
SKIP_CHECK=0
CLEAN_ISOLATED=0
CLEAN_IN_PLACE=0
SKIP_RELEASE=0
DO_ENGINE_DYLIB=0
NO_INCR=0
INCR_FILES=()
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --check-only) CHECK_ONLY=1; SKIP_RELEASE=1; shift ;;
    --skip-check) SKIP_CHECK=1; shift ;;
    --clean) CLEAN_ISOLATED=1; shift ;;
    --in-place-clean) CLEAN_IN_PLACE=1; shift ;;
    --skip-release) SKIP_RELEASE=1; shift ;;
    --engine-dylib) DO_ENGINE_DYLIB=1; shift ;;
    --wave3-incr)
      INCR_FILES+=(
        "src/http_routes.zig"
        "src/scheduler.zig"
        "src/qwen4/qwen4_forward.zig"
        "src/tensor/matmul.zig"
        "src/bento/arch/qwen4.zig"
      )
      shift ;;
    --no-incr) NO_INCR=1; shift ;;
    --incr)
      [ $# -ge 2 ] || { echo "build_times.sh: --incr requires a file path" >&2; exit 2; }
      INCR_FILES+=("$2"); shift 2 ;;
    --help|-h) usage; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) echo "build_times.sh: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ "$NO_INCR" -eq 0 ] && [ "${#INCR_FILES[@]}" -eq 0 ] && [ "$CHECK_ONLY" -eq 0 ]; then
  INCR_FILES=("src/http_routes.zig")
fi

TMP_DIR=""
TOUCHED_FILE=""
BACKUP_FILE=""

cleanup() {
  if [ -n "$TOUCHED_FILE" ] && [ -n "$BACKUP_FILE" ] && [ -f "$BACKUP_FILE" ]; then
    cp "$BACKUP_FILE" "$TOUCHED_FILE"
    rm -f "$BACKUP_FILE"
  fi
  if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
    rm -rf "$TMP_DIR"
  fi
}
trap cleanup EXIT INT TERM

CACHE_ARGS=()
if [ "$CLEAN_ISOLATED" -eq 1 ]; then
  TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sushi-build-times.XXXXXX")"
  CACHE_ARGS=(--cache-dir "$TMP_DIR/zig-cache")
elif [ "$CLEAN_IN_PLACE" -eq 1 ]; then
  rm -rf "$REPO_ROOT/.zig-cache"
fi

now_ms() {
  perl -MTime::HiRes=clock_gettime,CLOCK_MONOTONIC -e 'printf "%d\n", clock_gettime(CLOCK_MONOTONIC) * 1000'
}

fmt_ms() {
  local ms="$1"
  local cs=$(( (ms + 5) / 10 ))
  printf '%d.%02ds' $((cs / 100)) $((cs % 100))
}

RESULTS=()

run_timed() {
  local label="$1"
  shift
  local t0 t1 elapsed
  t0="$(now_ms)"
  "$@"
  t1="$(now_ms)"
  elapsed=$((t1 - t0))
  RESULTS+=("$(printf '%-48s %10s' "$label" "$(fmt_ms "$elapsed")")")
}

touch_one_line() {
  local file="$1"
  [ -f "$file" ] || { echo "build_times.sh: file not found: $file" >&2; exit 2; }
  BACKUP_FILE="$(mktemp "${TMPDIR:-/tmp}/sushi-incr-bak.XXXXXX")"
  cp "$file" "$BACKUP_FILE"
  TOUCHED_FILE="$file"
  printf '\n// build_times.sh incremental probe %s\n' "$(now_ms)" >> "$file"
}

restore_one_line() {
  if [ -n "$TOUCHED_FILE" ] && [ -n "$BACKUP_FILE" ] && [ -f "$BACKUP_FILE" ]; then
    cp "$BACKUP_FILE" "$TOUCHED_FILE"
    rm -f "$BACKUP_FILE"
    TOUCHED_FILE=""
    BACKUP_FILE=""
  fi
}

GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
GIT_BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
ZIG_VER="$("$ZIG" version)"

echo "=== Sushi Build Timing Run ==="
echo "Branch: $GIT_BRANCH ($GIT_SHA) | Zig: $ZIG_VER | Extra: ${EXTRA_ARGS[*]:-(default)}"
if [ "$CLEAN_ISOLATED" -eq 1 ]; then
  echo "Cache : isolated clean ($TMP_DIR/zig-cache)"
elif [ "$CLEAN_IN_PLACE" -eq 1 ]; then
  echo "Cache : in-place clean (.zig-cache wiped)"
else
  echo "Cache : warm (.zig-cache)"
fi
echo

# 1. `zig build check`
if [ "$SKIP_CHECK" -eq 0 ]; then
  run_timed "zig build check" "$ZIG" build check ${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"} ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
fi

# 2. ReleaseFast full build (`sushi`, `sushibar`, `bento`, `sushi.metallib`)
if [ "$SKIP_RELEASE" -eq 0 ]; then
  run_timed "zig build -Doptimize=ReleaseFast" \
    "$ZIG" build -Doptimize=ReleaseFast --prefix "$REPO_ROOT/zig-out" ${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"} ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
fi

# 3. Optional `engine-dylib` build
if [ "$DO_ENGINE_DYLIB" -eq 1 ]; then
  run_timed "zig build engine-dylib (-Darchs=q,d,h)" \
    "$ZIG" build engine-dylib -Doptimize=ReleaseFast -Darchs=qwen4,dsv41 -p "$REPO_ROOT/zig-out/engine" ${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"} ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
fi

# 4. 1-line incremental rebuilds
if [ "$NO_INCR" -eq 0 ] && [ "${#INCR_FILES[@]}" -gt 0 ]; then
  for f in "${INCR_FILES[@]}"; do
    touch_one_line "$f"
    if [ "$CHECK_ONLY" -eq 1 ]; then
      run_timed "incr check ($f)" "$ZIG" build check ${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"} ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
    else
      run_timed "incr ReleaseFast ($f)" \
        "$ZIG" build -Doptimize=ReleaseFast --prefix "$REPO_ROOT/zig-out" ${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"} ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
    fi
    restore_one_line
  done
fi

echo
echo "=== Summary ==="
printf '%-48s %10s\n' "Step" "Wall Time"
printf '%-48s %10s\n' "------------------------------------------------" "----------"
for line in "${RESULTS[@]}"; do
  echo "$line"
done
