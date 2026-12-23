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
for t in test_release test_gate test_release_workflow_gates test_brewfile_covers_build_tools \
         test_private_cache test_gpu_lock test_run test_doc_links test_bench_lock_refusal test_greedy_ab \
         test_test_count_guard test_test_keys test_build_test_filter; do
  bash "tests/$t.sh" || note "tests/$t.sh failed (exit $?)"
done
python3 tests/test_shell_guards.py || note "tests/test_shell_guards.py failed"
python3 scripts/unit_globals.py --self-test || note "scripts/unit_globals.py --self-test failed"
python3 scripts/unit_closure.py --self-test || note "scripts/unit_closure.py --self-test failed"
python3 scripts/unit_closure.py --enforce shared_cells,sushibar,gen-metallib,metallib_resolve,cooler,trellis,text_chat,kv_cache_io,expert_io_tp,qwen4,qwen4_forward,qwen4_attn,dsv41,dsv41_forward,dsv41_kld_aux,step5,step5_forward,mistral5,mistral5_forward,bento,bento_tune,bento_codecs,bento_qwen4,bento_dsv41,bento_step5,bento_mistral5,engram,media,server_api_infer,server_api_admin,scheduler,model_load_billing,trunk_kld,host_http,host_net_tls,host_cli_ops,mcp > /dev/null || note "scripts/unit_closure.py failed"
if [ "${SUSHI_CHECK_UNIT_TEXT:-0}" = "1" ]; then
  python3 scripts/unit_text_budget.py --max-mib 1.35 zig-out/units || note "scripts/unit_text_budget.py failed"
fi
bash tests/run.sh --check || note "tests/run.sh --check failed"
TEST_STEP=test-host bash tests/test_test_runner_quiet.sh || note "tests/test_test_runner_quiet.sh failed"
exit $fail
