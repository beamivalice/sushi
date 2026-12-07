#!/bin/bash
# sushi-test: tier=hermetic
set -eu
launcher="$(cd "$(dirname "$0")/.." && pwd)/run_qwen_flash.sh"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
model_root="$scratch/home/.sushi/models/beamster"
mkdir -p "$scratch/bin" "$model_root/Qwen3.8-Flash-Next-Sushi-STQ-4bpw" "$model_root/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw" "$model_root/Qwen4-35B-A3B-Sushi-STQ-4bpw/loop"
: > "$model_root/Qwen4-35B-A3B-Sushi-STQ-4bpw/loop/loop_adapter_mlx.json"
: > "$model_root/Qwen4-35B-A3B-Sushi-STQ-4bpw/loop/loop_adapter_mlx.safetensors"
cat > "$scratch/bin/sushi" <<'STUB'
#!/bin/bash
case "$*" in
    --version) echo "sushi $TEST_VERSION" ;;
    'serve --help')
        printf '  %s <n>  Maximum prefill size\n' "$TEST_PREFILL"
        test "${TEST_VECTOR:-0}" = 0 || echo '  --control-vector <file> Load directions'
        test "${TEST_LOOP:-0}" = 0 || { echo '  --loop-depth <T> Passes'; echo '  --no-loop Disable loop'; }
        ;;
    *) printf '%s\n' "$@" > "$TEST_ARGV" ;;
esac
STUB
printf '#!/bin/sh\necho 99000\n' > "$scratch/bin/sysctl"
printf '#!/bin/sh\nshift\nexec "$@"\n' > "$scratch/bin/taskpolicy"
chmod +x "$scratch/bin/"*
export TEST_ARGV="$scratch/argv"
launch() {
    env HOME="$scratch/home" PATH="$scratch/bin:$PATH" bash "$launcher" "$@" --official --localhost --256k > "$scratch/log" 2>&1
}
expect_refusal() {
    if launch "$@"; then echo "launcher accepted incompatible binary: $*" >&2; exit 1; fi
    test ! -f "$TEST_ARGV"
}
export TEST_VERSION=1.5.0-dev1 TEST_PREFILL=--prefill-chunk
expect_refusal stq-4 --perf
grep -q '1.7.0' "$scratch/log"
export TEST_VERSION=1.7.0
launch stq-4 --cool
grep -Fxq -- '--prefill-chunk' "$TEST_ARGV"
rm "$TEST_ARGV"
expect_refusal stq-4-uncensored --perf
grep -q -- '--control-vector' "$scratch/log"
export TEST_VERSION=1.9.0 TEST_PREFILL=--prefill-chunk-max TEST_VECTOR=1
launch 2.75-v2-uncensored --perf
grep -Fxq -- '--prefill-chunk-max' "$TEST_ARGV"
grep -Fxq -- '--control-vector' "$TEST_ARGV"
rm "$TEST_ARGV"
expect_refusal 35b --perf
grep -q '1.9.1' "$scratch/log"
export TEST_VERSION=1.9.3-dev1 TEST_LOOP=1
launch 35b --perf --loop=3
grep -Fxq -- '--loop-depth' "$TEST_ARGV"
grep -Fxq -- '3' "$TEST_ARGV"
rm "$TEST_ARGV"
launch 35b --perf --no-loop
grep -Fxq -- '--no-loop' "$TEST_ARGV"
if grep -Fxq -- '--loop-depth' "$TEST_ARGV"; then echo "unexpected --loop-depth with --no-loop" >&2; exit 1; fi
rm "$TEST_ARGV"
custom_loop="$scratch/custom-loop"
mkdir -p "$custom_loop"
: > "$custom_loop/loop_adapter_mlx.json"
: > "$custom_loop/loop_adapter_mlx.safetensors"
launch 35b --perf --loop="$custom_loop"
grep -Fxq -- "$custom_loop" "$TEST_ARGV"
grep -Fxq -- '2' "$TEST_ARGV"
rm "$TEST_ARGV"
expect_refusal 35b --perf --loop="$scratch/missing-loop"
expect_refusal 35b --perf --loop-depth=abc

# Preset *-t3 implies --loop-depth 3, and split-bundle (loop.json + entry.safetensors) is accepted.
loop_35b_root="$scratch/home/.sushi/models/sliderforthewin/Looped-Qwen4-35B-A3B"
mkdir -p "$loop_35b_root/mlx/default_t3" "$loop_35b_root/sushi/default_t3"
: > "$loop_35b_root/mlx/default_t3/loop_adapter_mlx.json"
: > "$loop_35b_root/mlx/default_t3/loop_adapter_mlx.safetensors"
: > "$loop_35b_root/sushi/default_t3/loop.json"
: > "$loop_35b_root/sushi/default_t3/entry.safetensors"
launch 35b --perf --loop=mlx-t3
grep -Fxq -- "$loop_35b_root/mlx/default_t3" "$TEST_ARGV"
grep -Fxq -- '3' "$TEST_ARGV"
rm "$TEST_ARGV"
launch 35b --perf --loop=sushi-t3
grep -Fxq -- "$loop_35b_root/sushi/default_t3" "$TEST_ARGV"
grep -Fxq -- '3' "$TEST_ARGV"
rm "$TEST_ARGV"

# Explicit --loop=<dir> must be refused (not silently ignored) on binaries lacking --loop-depth.
TEST_LOOP=0 expect_refusal 35b --perf --loop="$custom_loop"

# Numeric CLI positional choices 1..5 match the interactive menu.
launch 1 --perf --no-loop
grep -Fxq -- "$model_root/Qwen3.8-Flash-Next-Sushi-STQ-4bpw" "$TEST_ARGV"
if grep -Fxq -- '--control-vector' "$TEST_ARGV"; then echo "unexpected --control-vector for choice 1" >&2; exit 1; fi
rm "$TEST_ARGV"
launch 2 --perf --no-loop
grep -Fxq -- "$model_root/Qwen3.8-Flash-Next-Sushi-STQ-4bpw" "$TEST_ARGV"
grep -Fxq -- '--control-vector' "$TEST_ARGV"
rm "$TEST_ARGV"
launch 3 --perf --no-loop
grep -Fxq -- "$model_root/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw" "$TEST_ARGV"
if grep -Fxq -- '--control-vector' "$TEST_ARGV"; then echo "unexpected --control-vector for choice 3" >&2; exit 1; fi
rm "$TEST_ARGV"
launch 4 --perf --no-loop
grep -Fxq -- "$model_root/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw" "$TEST_ARGV"
grep -Fxq -- '--control-vector' "$TEST_ARGV"
rm "$TEST_ARGV"
launch 5 --perf --no-loop
grep -Fxq -- "$model_root/Qwen4-35B-A3B-Sushi-STQ-4bpw" "$TEST_ARGV"
rm "$TEST_ARGV"
