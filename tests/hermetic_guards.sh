#!/bin/bash
# sushi-test: tier=tool
# The hermetic guards, as one list: every landing runs it, and tests/gate.sh runs it on the commit a release cuts.
# A skip is a failure here: test_release_workflow_gates needs PyYAML (python3 -m pip install pyyaml).
set -uo pipefail
cd "$(dirname "$0")/.."
if [ -n "${SUSHI_GATE_PYTHON:-}" ]; then
  export PATH="$(dirname "$SUSHI_GATE_PYTHON"):$PATH"
fi

fail=0
note() { echo "FAIL $1" >&2; fail=1; }
for t in test_release test_gate test_release_workflow_gates test_brewfile_covers_build_tools test_build_mlx_pins \
         test_private_cache test_gpu_lock test_run test_doc_links test_bench_lock_refusal test_greedy_ab \
         test_test_count_guard test_test_keys test_build_test_filter test_test_bins; do
  bash "tests/$t.sh" || note "tests/$t.sh failed (exit $?)"
done
python3 tests/test_suite_guards.py || note "tests/test_suite_guards.py failed"
python3 tests/test_shell_guards.py || note "tests/test_shell_guards.py failed"
bash tests/run.sh --check || note "tests/run.sh --check failed"
TEST_STEP=test-host bash tests/test_test_runner_quiet.sh || note "tests/test_test_runner_quiet.sh failed"
exit $fail
