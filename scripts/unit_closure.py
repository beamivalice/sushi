#!/usr/bin/env python3
"""Static Zig @import closure and SCC analyzer for Sushi's planned -Dunits build.

Zig keys compilation cache invalidation on every source file reachable through
`@import(...)` (including inline `test` blocks). Under `-Dunits`, each unit must
stay within its allowed import closure so single-unit edits recompile only that
unit instead of pulling the monolithic graph.

Enforced units (23):
  shared_cells, sushibar, gen-metallib, cooler, trellis, text_chat, engram, media,
  qwen4_forward, qwen4, dsv41_forward, dsv41, mistral5,
  bento_core, bento_codecs, bento_qwen4, bento_dsv41,
  bento_mistral5, bento_cli, engine, server_api, host (+ metallib_resolve)

Usage:
  python3 scripts/unit_closure.py --report [unit ...]
  python3 scripts/unit_closure.py --strict [unit ...]
  python3 scripts/unit_closure.py --summary [unit ...]
  python3 scripts/unit_closure.py --strict --except host,engine
"""

import argparse
import os
import re
import sys

# Matches @import("...") after line-comment stripping.
IMP_RE = re.compile(r'@import\(\s*"([^"]+)"\s*\)')

# Named Zig build modules mapped to their src/ entrypoints when resolving edges.
NAMED_MODULES = {
    "sushi_trellis": "src/trellis/client.zig",
    "sushi_trellis_sources": "src/trellis/sources/root.zig",
    "sushi_trellis_spec": "src/trellis_spec.zig",
    "sushi_device": "src/device.zig",
    "sushi_mxfp8": "src/bento/codecs/mxfp8.zig",
    "sushi_bento": "src/bento/root.zig",
    "bento_host": "src/bento_host.zig",
    "webp": "src/webp/unit.zig",
}

# Leaf utilities safe to share across units.
COMMON_LEAVES = (
    "src/io_util.zig",
    "src/shared_cell.zig",
    "src/test_seam_cells.zig",
    "src/err_name.zig",
    "src/device.zig",
    "src/chip.zig",
    "src/log.zig",
    "src/wired_pin.zig",
    "src/fill_marks.zig",
    "src/xxh3.zig",
    "src/default_port.zig",
    "src/byte_budget.zig",
    "src/transient_peak.zig",
    "src/uncached_read.zig",
    "src/folder_identity.zig",
    "src/metal_abi.zig",
    "src/metal_compose.zig",
    "src/metal_minify.zig",
    "src/macro_prefill_math.zig",
    "src/trellis_spec.zig",
    "src/engine_digest_abi.zig",
    "src/version_abi.zig",
    "src/metallib_resolve_abi.zig",
    "src/metallib_path.zig",
    "src/unit_split.zig",
    "src/unit_call.zig",
    "src/trunk_kld_abi.zig",
    "src/cli_error.zig",
    "src/http_head.zig",
    "src/test_expect.zig",
    "src/tensor/types.zig",
    "src/tensor_types.zig",
    "src/metal_types.zig",
    "src/kv_offload/types.zig",
    "src/expert_bias/preset.zig",
    "src/expert_bias/math.zig",
    "src/expert_bias/contract.zig",
    "src/expert_bias/bias_auto.zig",
    "src/expert_bias/controller.zig",
)

ALL_ARCH_FOLDERS = ("qwen4", "dsv41", "mistral5", "hy4flash")
ARCH_PREFIXES = tuple(f"src/{a}/" for a in ALL_ARCH_FOLDERS)
ARCH_KERNEL_PREFIXES = tuple(f"src/kernels/{a}/" for a in ALL_ARCH_FOLDERS)

HOST_ONLY_PREFIXES = (
    "src/mcp/",
    "src/webui/",
    "src/sushibar/",
    "src/sushibar_main.zig",
    "src/http",
    "src/server.zig",
    "src/server_state.zig",
    "src/cli",
    "src/chat_completions.zig",
    "src/completions.zig",
    "src/responses",
    "src/anthropic.zig",
    "src/gemini",
    "src/models_api.zig",
    "src/settings_api.zig",
    "src/ws.zig",
    "src/webui.zig",
    "src/launch.zig",
    "src/update.zig",
    "src/downloads.zig",
    "src/repl_",
    "src/workspace_fs.zig",
    "src/web_tools.zig",
    "src/zcode_launch.zig",
)


def _matches_any(path, rules):
    for r in rules:
        if r.endswith("/"):
            if path.startswith(r):
                return True
        elif path == r or (r.endswith("_") and path.startswith(r)):
            return True
        elif path.startswith(r) and not r.endswith(".zig"):
            return True
    return False


def _allow_shared_cells(path):
    return path in COMMON_LEAVES or path in (
        "src/shared_cells_unit.zig",
        "src/kv_offload/types.zig",
        "src/billing/ledger.zig",
        "src/cache_stats.zig",
        "src/expert_stats.zig",
        "src/load_clock.zig",
        "src/setting_source.zig",
        "src/ssd_io_governor.zig",
        "src/status.zig",
        "src/forward_refusal.zig",
        "src/arch/vtable_cell.zig",
        "src/arch/meta.zig",
        "src/runtime_cells.zig",
        "src/kernel_cells.zig",
        "src/kv_quant_config.zig",
        "src/prefix_policy.zig",
        "src/loop_spec.zig",
        "src/lora_spec.zig",
        "src/flag_value.zig",
        "src/expert_cache_bias.zig",
        "src/mtp_lookup.zig",
    )


def _allow_sushibar(path):
    return (
        path in COMMON_LEAVES
        or path == "src/sushibar_main.zig"
        or path.startswith("src/sushibar/")
        or path in (
            "src/download_progress.zig",
            "src/text/json_text.zig",
            "src/text/utf8_seq.zig",
            "src/text/tag_lead.zig",
            "src/version.zig",
        )
    )


def _allow_gen_metallib(path):
    if path in COMMON_LEAVES:
        return True
    if path in (
        "src/metallib_gen_main.zig",
        "src/metallib_catalog.zig",
        "src/arch/meta.zig",
        "src/arch/metallib_registry.zig",
        "src/metal.zig",
        "src/metal_keys.zig",
        "src/tensor/chains.zig",
        "src/timeline_trace.zig",
    ):
        return True
    if path.startswith(("src/tensor/metallib", "src/tensor/kernel", "src/kernels/", "src/trellis/sources/")):
        return True
    if re.match(r"^src/[^/]+/(metallib|msl|.*_msl|kernel_contracts)\.zig$", path):
        return True
    return False


def _allow_metallib_resolve(path):
    if _allow_gen_metallib(path):
        return True
    return path in (
        "src/metallib_resolve_unit.zig",
        "src/metallib_resolve_root.zig",
    )


def _allow_cooler(path):
    if path in COMMON_LEAVES:
        return True
    if path in (
        "src/metal.zig",
        "src/metal_def.zig",
        "src/kernels/msl/metal_def.zig",
        "src/kernels/msl/loop_ops.zig",
        "src/timeline_trace.zig",
        "src/tensor.zig",
        "src/tensor_pages.zig",
        "src/tensor_util.zig",
        "src/cooler_unit.zig",
        "src/cooler_call.zig",
        "src/cooler_cells.zig",
        "src/kv_offload/types.zig",
        "src/pipeline_manifest.zig",
        "src/cooler_pipelines.zig",
        "src/cooler_side.zig",
        "src/arch/meta.zig",
    ):
        return True
    if path.startswith("src/tensor/"):
        return True
    return False


def _allow_trellis(path):
    if path in COMMON_LEAVES:
        return True
    if path.startswith(("src/trellis/", "src/tensor/")):
        return True
    if path in (
        "src/metal.zig",
        "src/timeline_trace.zig",
        "src/tensor.zig",
        "src/cooler_call.zig",
        "src/trellis_unit_host.zig",
        "src/kv_offload/types.zig",
        "src/pipeline_manifest.zig",
        "src/cooler_pipelines.zig",
        "src/cooler_side.zig",
        "src/arch/meta.zig",
    ):
        return True
    return False


ENGRAM_IMPL_FILES = (
    "src/engram.zig",
    "src/engram_store.zig",
    "src/engram_exports.zig",
    "src/engram_backend.zig",
    "src/engram_unit.zig",
)

MEDIA_IMPL_FILES = (
    "src/request_media.zig",
    "src/vision.zig",
    "src/vision_queue.zig",
    "src/media_exports.zig",
    "src/media_backend.zig",
    "src/media_unit.zig",
)

TEXT_CHAT_IMPL_FILES = (
    "src/chat.zig",
    "src/reply.zig",
    "src/reply_stream.zig",
    "src/reply_tags.zig",
    "src/think_tags.zig",
    "src/tool_syntax.zig",
    "src/tool_calls.zig",
    "src/tool_schema.zig",
    "src/tool_reading.zig",
    "src/tool_progress.zig",
    "src/stop_sequences.zig",
    "src/reasoning_protocol.zig",
    "src/arch/chat_registry.zig",
    "src/text_chat_exports.zig",
    "src/text_chat_backend.zig",
    "src/text_chat_unit.zig",
)

TEXT_CHAT_SHARED_TEXT_LEAVES = (
    "src/text/tokenizer_types.zig",
    "src/text/tag_lead.zig",
    "src/text/json_text.zig",
    "src/text/utf8_seq.zig",
)


def _is_text_chat_impl(path):
    if path in TEXT_CHAT_IMPL_FILES:
        return True
    if path.startswith("src/template/") and path != "src/template/origin.zig":
        return True
    if path.startswith("src/tool_calls/"):
        return True
    if path.startswith("src/text/") and path not in TEXT_CHAT_SHARED_TEXT_LEAVES:
        return True
    if re.match(r"^src/[^/]+/[^/]+_chat\.zig$", path):
        return True
    return False


def _allow_text_chat(path):
    if path in COMMON_LEAVES:
        return True
    if _is_text_chat_impl(path):
        return True
    if path in (
        "src/text_chat.zig",
        "src/text_chat_abi.zig",
        "src/text_chat_call.zig",
        "src/chat_types.zig",
        "src/chat_json_test.zig",
        "src/effort.zig",
        "src/effort_types.zig",
        "src/cache_stats.zig",
        "src/prefix_policy.zig",
        "src/template/origin.zig",
        "src/arch/meta.zig",
        "src/arch/chat.zig",
        "src/arch/chat_vtable.zig",
    ) or path in TEXT_CHAT_SHARED_TEXT_LEAVES or re.match(r"^src/[^/]+/[^/]+_fixtures\.zig$", path):
        return True
    # Pure-CPU invariant: forbid GPU, Metal, Cooler, Trellis, MLX, scheduler, server, model, bento, engram, media.
    return False

KV_CACHE_IO_IMPL_FILES = (
    "src/kv_disk_cache.zig",
    "src/kv_disk_persist.zig",
    "src/kv_disk_restore.zig",
    "src/kv_disk_index.zig",
    "src/kv_disk_fs.zig",
    "src/kv_disk_writer.zig",
    "src/prefix/store.zig",
    "src/prefix_vfs.zig",
    "src/prefix_vfs_tensors.zig",
    "src/disk_placement.zig",
    "src/prefix_cache.zig",
    "src/prefix_cache_commit.zig",
    "src/prefix_cache_evict.zig",
    "src/prefix_cache_index.zig",
    "src/restore_dump.zig",
    "src/kv_offload/mod.zig",
    "src/kv_offload/pool.zig",
    "src/kv_offload/store.zig",
    "src/kv_offload/io_engine.zig",
    "src/kv_offload/window.zig",
    "src/kv_offload/warmup.zig",
    "src/kv_cache_io_exports.zig",
    "src/kv_cache_io_backend.zig",
    "src/kv_cache_io_unit.zig",
)

EXPERT_IO_TP_IMPL_FILES = (
    "src/expert_io.zig",
    "src/expert_store.zig",
    "src/expert_plan.zig",
    "src/expert_stream.zig",
    "src/expert_stream/bias_auto.zig",
    "src/expert_stream/borrow.zig",
    "src/expert_stream/bulk.zig",
    "src/expert_stream/cache.zig",
    "src/expert_stream/decode_overlap.zig",
    "src/expert_stream/metrics.zig",
    "src/expert_stream/prefetch.zig",
    "src/expert_stream/prefetch_ctl.zig",
    "src/expert_stream/prepare.zig",
    "src/expert_stream/slabs.zig",
    "src/expert_stream/spec.zig",
    "src/expert_stream/store.zig",
    "src/expert_stream/txn.zig",
    "src/tp.zig",
    "src/tp/rpc.zig",
    "src/tp/follower_gateway.zig",
    "src/tp/leader_gateway.zig",
    "src/tp/jaccl.zig",
    "src/tp/jaccl/common.zig",
    "src/tp/jaccl/mesh.zig",
    "src/tp/jaccl/mesh_fixed.zig",
    "src/tp/jaccl/reduce.zig",
    "src/tp/jaccl/ring.zig",
    "src/tp/jaccl/side_channel.zig",
    "src/tp/jaccl/transport.zig",
    "src/tp/jaccl/wide.zig",
    "src/tp/jaccl/wide_pool.zig",
    "src/expert_io_tp_exports.zig",
    "src/expert_io_tp_backend.zig",
    "src/expert_io_tp_unit.zig",
)

SERVER_API_INFER_IMPL_FILES = (
    "src/responses_api.zig",
    "src/chat_completions.zig",
    "src/completions.zig",
    "src/anthropic.zig",
    "src/gemini_api.zig",
    "src/generation_stream.zig",
    "src/stream_pump.zig",
    "src/reply_pump.zig",
    "src/request_ingress.zig",
    "src/server_api_infer_exports.zig",
    "src/server_api_infer_backend.zig",
    "src/server_api_infer_unit.zig",
)

SERVER_API_ADMIN_IMPL_FILES = (
    "src/settings_api.zig",
    "src/models_api.zig",
    "src/webui.zig",
    "src/prefix_cache_admin.zig",
    "src/server_admin_handlers.zig",
    "src/server_api_admin_exports.zig",
    "src/server_api_admin_backend.zig",
    "src/server_api_admin_unit.zig",
)

SERVER_API_IMPL_FILES = SERVER_API_INFER_IMPL_FILES + SERVER_API_ADMIN_IMPL_FILES

HOST_NET_TLS_IMPL_FILES = (
    "src/update.zig",
    "src/pack_update.zig",
    "src/loop_download.zig",
    "src/http_client_bridge.zig",
    "src/host_net_tls_exports.zig",
    "src/host_net_tls_backend.zig",
    "src/host_net_tls_unit.zig",
)

HOST_CLI_OPS_IMPL_FILES = (
    "src/cli.zig",
    "src/repl_tools.zig",
    "src/repl_input.zig",
    "src/web_tools.zig",
    "src/downloads.zig",
    "src/bench.zig",
    "src/bench_box.zig",
    "src/energy.zig",
    "src/gpu_clock.zig",
    "src/launch.zig",
    "src/zcode_launch.zig",
    "src/opencode_persist.zig",
    "src/repack.zig",
    "src/repack_stamp.zig",
    "src/cli_ops_exports.zig",
    "src/cli_ops_backend.zig",
    "src/host_cli_ops_unit.zig",
)

MCP_IMPL_FILES = (
    "src/mcp_exports.zig",
    "src/mcp_backend.zig",
    "src/mcp_unit.zig",
)

HOST_HTTP_IMPL_FILES = (
    "src/main.zig",
    "src/engine_dylib.zig",
    "src/cli_dispatch.zig",
    "src/cli_flags.zig",
    "src/cli_serve.zig",
    "src/cli_offline.zig",
    "src/server.zig",
    "src/host_http_unit.zig",
)

SERVER_API_FORBIDDEN_HOST_PREFIXES = (
    "src/mcp/",
    "src/sushibar/",
    "src/sushibar_main.zig",
    "src/server.zig",
    "src/cli",
    "src/main",
    "src/launch.zig",
    "src/update.zig",
    "src/pack_update.zig",
    "src/loop_download.zig",
    "src/http_client_bridge.zig",
    "src/downloads.zig",
    "src/repl_",
    "src/workspace_fs.zig",
    "src/web_tools.zig",
    "src/zcode_launch.zig",
    "src/host_net_tls_exports.zig",
    "src/host_net_tls_backend.zig",
    "src/host_net_tls_unit.zig",
    "src/host_http_unit.zig",
    "src/host_cli_ops_unit.zig",
    "src/mcp_exports.zig",
    "src/mcp_backend.zig",
    "src/mcp_unit.zig",
)

SERVER_API_FORBIDDEN_ENGINE_FILES = (
    "src/scheduler.zig",
    "src/scheduler/inference_loop.zig",
    "src/scheduler/decode_tick.zig",
    "src/scheduler/model_lifecycle.zig",
    "src/scheduler/queue_ops.zig",
    "src/scheduler/test_harness.zig",
    "src/model_load.zig",
    "src/model_load/weights.zig",
    "src/model_load/streaming.zig",
    "src/model_load/warmup.zig",
    "src/model_load/cooler_lifecycle.zig",
    "src/model_load/prefix_attach.zig",
)


def _is_webp_impl(path):
    return path.startswith("src/webp/")


QWEN4_ATTN_FILES = {
    "src/qwen4/attn_unit.zig",
    "src/qwen4/attn_exports.zig",
    "src/qwen4/attn_host_policy_exports.zig",
    "src/qwen4/qwen4_attn.zig",
    "src/qwen4/qwen4_attn_kernels.zig",
    "src/qwen4/qwen4_disk_qsa.zig",
    "src/qwen4/qwen4_lora.zig",
    "src/qwen4/qwen4_lora_rt.zig",
    "src/qwen4/qwen4_qsa.zig",
    "src/qwen4/qwen4_qsa_attn.zig",
    "src/qwen4/qwen4_qsa_gather.zig",
    "src/qwen4/qwen4_qsa_select.zig",
    "src/qwen4_attn_unit.zig",
}

QWEN4_FORWARD_FILES = {
    "src/qwen4/forward_unit.zig",
    "src/qwen4/forward_exports.zig",
    "src/qwen4/forward_host_policy_exports.zig",
    "src/qwen4/qwen4_forward.zig",
    "src/qwen4/qwen4_moe.zig",
    "src/qwen4/qwen4_mtp.zig",
    "src/qwen4/qwen4_mtp_batch.zig",
    "src/qwen4/qwen4_hc.zig",
    "src/qwen4/qwen4_macro.zig",
    "src/qwen4/qwen4_hc_pick.zig",
    "src/qwen4/qwen4_gdn.zig",
    "src/qwen4/gdn_decode.zig",
    "src/qwen4_forward_unit.zig",
}

QWEN4_UPPER_FILES = {
    "src/qwen4/unit.zig",
    "src/qwen4/arch.zig",
    "src/qwen4/qwen4_bill.zig",
    "src/qwen4/qwen4_chat.zig",
    "src/qwen4/qwen4_contract.zig",
    "src/qwen4/qwen4_cooler.zig",
    "src/qwen4/qwen4_cost_profile.zig",
    "src/qwen4/qwen4_drafter.zig",
    "src/qwen4/qwen4_encode_plan.zig",
    "src/qwen4/qwen4_flags.zig",
    "src/qwen4/qwen4_kld.zig",
    "src/qwen4/qwen4_load.zig",
    "src/qwen4/qwen4_media.zig",
    "src/qwen4/qwen4_plan.zig",
    "src/qwen4/qwen4_prefix.zig",
    "src/qwen4/qwen4_sample_plan.zig",
    "src/qwen4/qwen4_sched.zig",
    "src/qwen4/qwen_vision.zig",
    "src/qwen4_unit.zig",
}

DSV41_KLD_AUX_FILES = {
    "src/dsv41/kld_aux_unit.zig",
    "src/dsv41/kld_aux_exports.zig",
    "src/dsv41/kld_capture.zig",
    "src/dsv41/dsv41_plan.zig",
    "src/dsv41/dsv41_encode_plan.zig",
    "src/dsv41/dsv41_macro.zig",
    "src/dsv41/dsv41_snapshot.zig",
    "src/dsv41_kld_aux_unit.zig",
}

DSV41_FORWARD_FILES = {
    "src/dsv41/forward_unit.zig",
    "src/dsv41/forward_exports.zig",
    "src/dsv41/forward_host_policy_exports.zig",
    "src/dsv41/dsv41_kernels.zig",
    "src/dsv41/dsv41_weights.zig",
    "src/dsv41/dsv41_mla_plan.zig",
    "src/dsv41/dsv41_mla_joined.zig",
    "src/dsv41/dsv41_mla.zig",
    "src/dsv41/dsv41_moe.zig",
    "src/dsv41/dsv41_model.zig",
    "src/dsv41/dsv41_forward.zig",
    "src/dsv41/dsv41_mode.zig",
    "src/dsv41/dsv41_projection.zig",
    "src/dsv41/dsv41_stream.zig",
    "src/dsv41/dsv41_packed_prefill.zig",
    "src/dsv41/dsv41_model_test.zig",
    "src/dsv41_forward_unit.zig",
}

DSV41_UPPER_FILES = {
    "src/dsv41/unit.zig",
    "src/dsv41/arch.zig",
    "src/dsv41/dsv41_adaptive.zig",
    "src/dsv41/dsv41_bill.zig",
    "src/dsv41/dsv41_borrow.zig",
    "src/dsv41/dsv41_chat.zig",
    "src/dsv41/dsv41_contract.zig",
    "src/dsv41/dsv41_drafter.zig",
    "src/dsv41/dsv41_dspark.zig",
    "src/dsv41/dsv41_flags.zig",
    "src/dsv41/dsv41_load.zig",
    "src/dsv41/dsv41_media.zig",
    "src/dsv41/dsv41_pipelines.zig",
    "src/dsv41/dsv41_prefix.zig",
    "src/dsv41/dsv41_sample_plan.zig",
    "src/dsv41/dsv41_sched.zig",
    "src/dsv41/dsv41_serving.zig",
    "src/dsv41/dsv41_state.zig",
    "src/dsv41/dsv41_thought_point.zig",
    "src/dsv41/dsv41_transfer.zig",
    "src/dsv41/dsv41_warm.zig",
    "src/dsv41_unit.zig",
}

MISTRAL5_FORWARD_FILES = {
    "src/mistral5/forward_unit.zig",
    "src/mistral5/forward_exports.zig",
    "src/mistral5/forward_host_policy_exports.zig",
    "src/mistral5/mistral5_mlp.zig",
    "src/mistral5/mistral5_mxfp4_nax.zig",
    "src/mistral5/mistral5_pair1_msl.zig",
    "src/mistral5/mistral5_pair1_moe.zig",
    "src/mistral5/mistral5_lossless_kernels.zig",
    "src/mistral5/mistral5_wide_res.zig",
    "src/mistral5/mistral5_gdp_prefill.zig",
    "src/mistral5/mistral5_gdp.zig",
    "src/mistral5/mistral5_gdp_trace.zig",
    "src/mistral5/mistral5_moe.zig",
    "src/mistral5/mistral5_weights.zig",
    "src/mistral5/mistral5_store.zig",
    "src/mistral5/mistral5_stream.zig",
    "src/mistral5/mistral5_attn.zig",
    "src/mistral5/mistral5_index.zig",
    "src/mistral5/mistral5_forward.zig",
    "src/mistral5/mistral5_macro.zig",
    "src/mistral5/mistral5_shortlist.zig",
    "src/mistral5/mistral5_mtp.zig",
    "src/mistral5/mistral5_offload.zig",
    "src/mistral5/mistral5_model.zig",
    "src/mistral5/mistral5_load.zig",
    "src/mistral5/mistral5_lora_rt.zig",
    "src/mistral5/mistral5_calib_capture.zig",
    "src/mistral5_forward_unit.zig",
}

MISTRAL5_UPPER_FILES = {
    "src/mistral5/unit.zig",
    "src/mistral5/arch.zig",
    "src/mistral5/mistral5_flags.zig",
    "src/mistral5/mistral5_chat.zig",
    "src/mistral5/mistral5_media.zig",
    "src/mistral5/mistral5_vision.zig",
    "src/mistral5/mistral5_drafter.zig",
    "src/mistral5/mistral5_sched.zig",
    "src/mistral5/mistral5_prefix.zig",
    "src/mistral5/mistral5_contract.zig",
    "src/mistral5/mistral5_tp.zig",
    "src/mistral5_unit.zig",
}

HY4FLASH_FORWARD_FILES = {
    "src/hy4flash/forward_unit.zig",
    "src/hy4flash/forward_exports.zig",
    "src/hy4flash/forward_host_policy_exports.zig",
    "src/hy4flash/hy4_forward.zig",
    "src/hy4flash/hy4_weights.zig",
    "src/hy4flash/hy4_moe.zig",
    "src/hy4flash/hy4_vision.zig",
    "src/hy4flash/hy4_stq.zig",
    "src/hy4flash/hy4_latent.zig",
    "src/hy4flash/hy4_front.zig",
    "src/hy4flash/hy4_attn.zig",
    "src/hy4flash/hy4_absorb.zig",
    "src/hy4flash/hy4_absorb_nax_msl.zig",
    "src/hy4flash/hy4_index.zig",
    "src/hy4flash/hy4_rope.zig",
    "src/hy4flash/hy4_hc.zig",
    "src/hy4flash/hy4_engram_gate.zig",
    "src/hy4flash/hy4_chain.zig",
    "src/hy4flash/hy4_norm.zig",
    "src/hy4flash/hy4_route.zig",
    "src/hy4flash/hy4_row.zig",
    "src/hy4flash/msl.zig",
    "src/hy4flash/hy4_dfly_msl.zig",
    "src/hy4flash_forward_unit.zig",
}

HY4FLASH_AUX_FILES = {
    "src/hy4flash/aux_unit.zig",
    "src/hy4flash/aux_exports.zig",
    "src/hy4flash/hy4_kld_capture.zig",
    "src/hy4flash/hy4_layer_major.zig",
    "src/hy4flash_aux_unit.zig",
}

HY4FLASH_UPPER_FILES = {
    "src/hy4flash/unit.zig",
    "src/hy4flash/arch.zig",
    "src/hy4flash/hy4_model.zig",
    "src/hy4flash/hy4_kv.zig",
    "src/hy4flash/hy4_joined.zig",
    "src/hy4flash/hy4_warm.zig",
    "src/hy4flash/hy4_dfly.zig",
    "src/hy4flash/hy4_encode_plan.zig",
    "src/hy4flash/hy4_flags.zig",
    "src/hy4flash/hy4_chat.zig",
    "src/hy4flash/hy4_ledger.zig",
    "src/hy4flash/hy4_load.zig",
    "src/hy4flash/hy4_state.zig",
    "src/hy4flash/hy4_sched.zig",
    "src/hy4flash/hy4_prefix.zig",
    "src/hy4flash/hy4_plan.zig",
    "src/hy4flash/hy4_macro.zig",
    "src/hy4flash/hy4_sample_plan.zig",
    "src/hy4flash/hy4_drafter.zig",
    "src/hy4flash/hy4_media.zig",
    "src/hy4flash/hy4_contract.zig",
    "src/hy4flash_unit.zig",
}


def _make_arch_allow(arch, forbidden_own=()):
    other_arches = tuple(f"src/{a}/" for a in ALL_ARCH_FOLDERS if a != arch)
    other_kernels = tuple(f"src/kernels/{a}/" for a in ALL_ARCH_FOLDERS if a != arch)

    def _allow(path):
        if path in COMMON_LEAVES:
            return True
        if path in forbidden_own:
            return False
        if path == "src/arch/registry.zig":
            return False
        if path in ENGRAM_IMPL_FILES or path in MEDIA_IMPL_FILES or path in KV_CACHE_IO_IMPL_FILES or path in EXPERT_IO_TP_IMPL_FILES or _is_text_chat_impl(path) or _is_webp_impl(path):
            return False
        if path.startswith(other_arches) or path.startswith(other_kernels):
            return False
        if _matches_any(path, HOST_ONLY_PREFIXES):
            return False
        if path == "src/scheduler.zig" or path.startswith("src/scheduler/"):
            return False
        return True

    return _allow


BENTO_ARCH_FAMILIES = ("qwen4", "dsv41", "mistral5", "hy4")
BENTO_ARCH_CLI_ALLOW = {
    "src/bento/arch/qwen4_types.zig",
    "src/bento/arch/qwen4_sigs.zig",
    "src/bento/arch/qwen4_call.zig",
    "src/bento/arch/dsv41_types.zig",
    "src/bento/arch/dsv41_sigs.zig",
    "src/bento/arch/dsv41_call.zig",
    "src/bento/arch/mistral5_types.zig",
    "src/bento/arch/mistral5_sigs.zig",
    "src/bento/arch/mistral5_call.zig",
    "src/bento/arch/mistral5_stq_plan.zig",
    "src/bento/arch/hy4_types.zig",
    "src/bento/arch/hy4_sigs.zig",
    "src/bento/arch/hy4_call.zig",
}


def _allow_bento(path):
    if path in COMMON_LEAVES:
        return True
    if path == "src/arch/registry.zig" or _is_text_chat_impl(path):
        return False
    if _matches_any(path, HOST_ONLY_PREFIXES):
        return False
    if path == "src/scheduler.zig" or path.startswith("src/scheduler/"):
        return False
    if path in KV_CACHE_IO_IMPL_FILES or path in EXPERT_IO_TP_IMPL_FILES:
        return False
    # Trainer implementation lives in `bento_tune.o` (CLI only parses `tune_types` + `tune_dp` flag validation).
    if path.startswith("src/bento/tune/") and path not in (
        "src/bento/tune/tune_types.zig",
        "src/bento/tune/tune_dp.zig",
    ):
        return False
    # Per-arch converter/packer implementations live in `bento_<arch>.o`.
    if path.startswith("src/bento/arch/") and path not in BENTO_ARCH_CLI_ALLOW:
        return False
    if path in (
        "src/bento/tune_unit.zig",
        "src/bento/codecs_unit.zig",
        "src/bento/arch_qwen4_unit.zig",
        "src/bento/arch_dsv41_unit.zig",
        "src/bento/arch_mistral5_unit.zig",
        "src/bento/arch_hy4_unit.zig",
    ):
        return False
    return True


def _allow_bento_tune(path):
    if path in COMMON_LEAVES:
        return True
    if path == "src/arch/registry.zig" or _is_text_chat_impl(path):
        return False
    if _matches_any(path, HOST_ONLY_PREFIXES):
        return False
    if path == "src/scheduler.zig" or path.startswith("src/scheduler/"):
        return False
    if path in KV_CACHE_IO_IMPL_FILES or path in EXPERT_IO_TP_IMPL_FILES:
        return False
    # `bento_tune.o` may only depend on `src/bento/core/` + `src/bento/tune/` inside `src/bento/`.
    if path.startswith(("src/bento/codecs/", "src/bento/pipeline/", "src/bento/arch/")):
        return False
    return True


def _allow_bento_codecs(path):
    if path in COMMON_LEAVES:
        return True
    if path == "src/arch/registry.zig" or _is_text_chat_impl(path):
        return False
    if _matches_any(path, HOST_ONLY_PREFIXES):
        return False
    if path == "src/scheduler.zig" or path.startswith("src/scheduler/"):
        return False
    if path in KV_CACHE_IO_IMPL_FILES or path in EXPERT_IO_TP_IMPL_FILES:
        return False
    # `bento_codecs.o` may only depend on `src/bento/core/` + `src/bento/codecs/` inside `src/bento/`.
    if path.startswith(("src/bento/pipeline/", "src/bento/arch/", "src/bento/tune/")) or path in (
        "src/bento/cli.zig",
        "src/bento/unit.zig",
        "src/bento/tune_unit.zig",
        "src/bento/arch_qwen4_unit.zig",
        "src/bento/arch_dsv41_unit.zig",
        "src/bento/arch_mistral5_unit.zig",
        "src/bento/arch_hy4_unit.zig",
    ):
        return False
    return True


def _make_bento_arch_allow(arch):
    other_unit_roots = {
        "src/bento/cli.zig",
        "src/bento/unit.zig",
        "src/bento/tune_unit.zig",
        "src/bento/codecs_unit.zig",
    } | {f"src/bento/arch_{a}_unit.zig" for a in BENTO_ARCH_FAMILIES if a != arch}

    def _allow(path):
        if path in COMMON_LEAVES:
            return True
        if path == "src/arch/registry.zig" or _is_text_chat_impl(path):
            return False
        if _matches_any(path, HOST_ONLY_PREFIXES):
            return False
        if path == "src/scheduler.zig" or path.startswith("src/scheduler/"):
            return False
        if path in KV_CACHE_IO_IMPL_FILES or path in EXPERT_IO_TP_IMPL_FILES or _is_text_chat_impl(path):
            return False
        if path.startswith("src/bento/tune/") or path in other_unit_roots:
            return False
        if path.startswith("src/bento/arch/"):
            base = path[len("src/bento/arch/"):]
            if not (base == f"{arch}.zig" or base.startswith(f"{arch}_")):
                return False
        return True

    return _allow


def _allow_kv_cache_io(path):
    if path in COMMON_LEAVES:
        return True
    if path in ENGRAM_IMPL_FILES or path in MEDIA_IMPL_FILES or path in EXPERT_IO_TP_IMPL_FILES or path in SERVER_API_IMPL_FILES or path in HOST_NET_TLS_IMPL_FILES or path in SCHEDULER_IMPL_FILES or path in MLB_IMPL_FILES or path in TRUNK_KLD_IMPL_FILES or _is_text_chat_impl(path) or _is_webp_impl(path):
        return False
    if path in ("src/arch/registry.zig", "src/arch/vtable.zig", "src/arch/prefix_aux.zig", "src/model.zig", "src/trunk.zig", "src/runtime_state.zig"):
        return False
    if path.startswith(("src/trellis/", "src/text/", "src/template/", "src/tool_calls/", "src/bento/")):
        return False
    if path.startswith(ARCH_PREFIXES) or path.startswith(ARCH_KERNEL_PREFIXES):
        return False
    if _matches_any(path, HOST_ONLY_PREFIXES):
        return False
    if path == "src/scheduler.zig" or path.startswith("src/scheduler/"):
        return False
    return True


def _allow_expert_io_tp(path):
    if path in COMMON_LEAVES:
        return True
    if path in ENGRAM_IMPL_FILES or path in MEDIA_IMPL_FILES or path in KV_CACHE_IO_IMPL_FILES or path in SERVER_API_IMPL_FILES or path in HOST_NET_TLS_IMPL_FILES or path in SCHEDULER_IMPL_FILES or path in MLB_IMPL_FILES or path in TRUNK_KLD_IMPL_FILES or _is_text_chat_impl(path) or _is_webp_impl(path):
        return False
    if path in ("src/arch/registry.zig", "src/arch/vtable.zig", "src/arch/config.zig", "src/model.zig", "src/model_settings.zig", "src/trunk.zig"):
        return False
    if path.startswith(("src/text/", "src/template/", "src/tool_calls/", "src/bento/")):
        return False
    if path.startswith(ARCH_PREFIXES) or path.startswith(ARCH_KERNEL_PREFIXES):
        return False
    if _matches_any(path, HOST_ONLY_PREFIXES):
        return False
    if path == "src/scheduler.zig" or path.startswith("src/scheduler/"):
        return False
    return True


def _allow_engram(path):
    if path in COMMON_LEAVES:
        return True
    if path in MEDIA_IMPL_FILES or path in KV_CACHE_IO_IMPL_FILES or path in EXPERT_IO_TP_IMPL_FILES or _is_text_chat_impl(path) or path == "src/vision_common.zig" or _is_webp_impl(path):
        return False
    if path == "src/arch/registry.zig" or _is_text_chat_impl(path):
        return False
    if path.startswith(ARCH_PREFIXES) or path.startswith(ARCH_KERNEL_PREFIXES):
        return False
    if _matches_any(path, HOST_ONLY_PREFIXES):
        return False
    if path == "src/scheduler.zig" or path.startswith("src/scheduler/"):
        return False
    return True


def _allow_media(path):
    if path in COMMON_LEAVES:
        return True
    if path in ENGRAM_IMPL_FILES or path in KV_CACHE_IO_IMPL_FILES or path in EXPERT_IO_TP_IMPL_FILES or _is_text_chat_impl(path):
        return False
    if path == "src/arch/registry.zig" or _is_text_chat_impl(path):
        return False
    if path.startswith(ARCH_PREFIXES) or path.startswith(ARCH_KERNEL_PREFIXES):
        return False
    if _matches_any(path, HOST_ONLY_PREFIXES):
        return False
    if path == "src/scheduler.zig" or path.startswith("src/scheduler/"):
        return False
    return True


def _allow_server_api_infer(path):
    if path in COMMON_LEAVES:
        return True
    if (
        path in ENGRAM_IMPL_FILES
        or path in MEDIA_IMPL_FILES
        or path in KV_CACHE_IO_IMPL_FILES
        or path in EXPERT_IO_TP_IMPL_FILES
        or path in SERVER_API_ADMIN_IMPL_FILES
        or path in HOST_NET_TLS_IMPL_FILES
        or _is_text_chat_impl(path)
        or path == "src/vision_common.zig"
        or _is_webp_impl(path)
    ):
        return False
    if path == "src/arch/registry.zig":
        return False
    if path.startswith(ARCH_PREFIXES) or path.startswith(ARCH_KERNEL_PREFIXES):
        return False
    if _matches_any(path, SERVER_API_FORBIDDEN_HOST_PREFIXES):
        return False
    if path in SERVER_API_FORBIDDEN_ENGINE_FILES:
        return False
    return True


def _allow_server_api_admin(path):
    if path in COMMON_LEAVES:
        return True
    if (
        path in ENGRAM_IMPL_FILES
        or path in MEDIA_IMPL_FILES
        or path in KV_CACHE_IO_IMPL_FILES
        or path in EXPERT_IO_TP_IMPL_FILES
        or path in SERVER_API_INFER_IMPL_FILES
        or path in HOST_NET_TLS_IMPL_FILES
        or _is_text_chat_impl(path)
        or path == "src/vision_common.zig"
        or _is_webp_impl(path)
    ):
        return False
    if path == "src/arch/registry.zig":
        return False
    if path.startswith(ARCH_PREFIXES) or path.startswith(ARCH_KERNEL_PREFIXES):
        return False
    if _matches_any(path, SERVER_API_FORBIDDEN_HOST_PREFIXES):
        return False
    if path in SERVER_API_FORBIDDEN_ENGINE_FILES:
        return False
    return True


SCHEDULER_IMPL_FILES = (
    "src/scheduler.zig",
    "src/scheduler/inference_loop.zig",
    "src/scheduler/decode_tick.zig",
    "src/scheduler/queue_ops.zig",
    "src/scheduler/test_harness.zig",
    "src/prefix_cache_ops.zig",
    "src/slot_admission.zig",
    "src/mtp_tick.zig",
    "src/sleep_inhibit.zig",
    "src/adaptive_serving.zig",
    "src/cache_rdma.zig",
    "src/offline_runner.zig",
    "src/cooler_warm.zig",
    "src/scheduler_unit.zig",
    "src/scheduler_exports.zig",
    "src/scheduler_backend.zig",
)

TRUNK_KLD_FORBIDDEN_SCHED_FILES = (
    "src/prefill_job.zig",
    "src/slot_outcome.zig",
    "src/mtp_round.zig",
    "src/mtp_policy.zig",
    "src/mtp_acceptance.zig",
    "src/restore_tape_emit.zig",
)

MLB_IMPL_FILES = (
    "src/model_load.zig",
    "src/model_load/settings.zig",
    "src/model_load/streaming.zig",
    "src/model_load/weights.zig",
    "src/model_load/prefix_attach.zig",
    "src/model_load/cooler_lifecycle.zig",
    "src/model_load/warmup.zig",
    "src/scheduler/model_lifecycle.zig",
    "src/billing/root.zig",
    "src/billing/static_bill.zig",
    "src/billing/warm.zig",
    "src/memory_bill.zig",
    "src/arch/memory_bill.zig",
    "src/model_load_billing_unit.zig",
    "src/model_load_billing_exports.zig",
    "src/model_load_billing_backend.zig",
)

TRUNK_KLD_IMPL_FILES = (
    "src/kld.zig",
    "src/kld_fixture.zig",
    "src/kld_calib.zig",
    "src/kld_layer_major.zig",
    "src/kld_capture_util.zig",
    "src/trunk_kld_unit.zig",
    "src/trunk_kld_exports.zig",
    "src/trunk_kld_backend.zig",
)


def _allow_scheduler(path):
    if path in COMMON_LEAVES:
        return True
    if path in ENGRAM_IMPL_FILES or path in MEDIA_IMPL_FILES or path in KV_CACHE_IO_IMPL_FILES or path in EXPERT_IO_TP_IMPL_FILES or path in SERVER_API_IMPL_FILES or path in HOST_NET_TLS_IMPL_FILES or _is_text_chat_impl(path) or path == "src/vision_common.zig" or _is_webp_impl(path):
        return False
    if path == "src/arch/registry.zig":
        return False
    if path in MLB_IMPL_FILES or path in TRUNK_KLD_IMPL_FILES:
        return False
    if path.startswith(ARCH_PREFIXES) or path.startswith(ARCH_KERNEL_PREFIXES):
        return False
    if _matches_any(path, HOST_ONLY_PREFIXES):
        return False
    return True


def _allow_model_load_billing(path):
    if path in COMMON_LEAVES:
        return True
    if path in ENGRAM_IMPL_FILES or path in MEDIA_IMPL_FILES or path in KV_CACHE_IO_IMPL_FILES or path in EXPERT_IO_TP_IMPL_FILES or path in SERVER_API_IMPL_FILES or path in HOST_NET_TLS_IMPL_FILES or _is_text_chat_impl(path) or path == "src/vision_common.zig" or _is_webp_impl(path):
        return False
    if path == "src/arch/registry.zig":
        return False
    if path in SCHEDULER_IMPL_FILES or path in TRUNK_KLD_IMPL_FILES:
        return False
    if path.startswith(ARCH_PREFIXES) or path.startswith(ARCH_KERNEL_PREFIXES):
        return False
    if _matches_any(path, HOST_ONLY_PREFIXES):
        return False
    return True


def _allow_trunk_kld(path):
    if path in COMMON_LEAVES:
        return True
    if path in ENGRAM_IMPL_FILES or path in MEDIA_IMPL_FILES or path in KV_CACHE_IO_IMPL_FILES or path in EXPERT_IO_TP_IMPL_FILES or path in SERVER_API_IMPL_FILES or path in HOST_NET_TLS_IMPL_FILES or _is_text_chat_impl(path) or path == "src/vision_common.zig" or _is_webp_impl(path):
        return False
    if path == "src/arch/registry.zig":
        return False
    if path in SCHEDULER_IMPL_FILES or path in TRUNK_KLD_FORBIDDEN_SCHED_FILES or path in MLB_IMPL_FILES:
        return False
    if path in ("src/model_registry.zig", "src/model_discovery.zig") or path.startswith("src/scheduler/"):
        return False
    if path.startswith("src/billing/") and path != "src/billing/ledger.zig":
        return False
    if path.startswith(ARCH_PREFIXES) or path.startswith(ARCH_KERNEL_PREFIXES):
        return False
    if _matches_any(path, HOST_ONLY_PREFIXES):
        return False
    return True


def _allow_host_http(path):
    if path in COMMON_LEAVES:
        return True
    if (
        path in ENGRAM_IMPL_FILES
        or path in MEDIA_IMPL_FILES
        or path in KV_CACHE_IO_IMPL_FILES
        or path in EXPERT_IO_TP_IMPL_FILES
        or path in SERVER_API_IMPL_FILES
        or path in HOST_NET_TLS_IMPL_FILES
        or path in HOST_CLI_OPS_IMPL_FILES
        or path in MCP_IMPL_FILES
        or path.startswith("src/mcp/")
        or _is_text_chat_impl(path)
        or path == "src/vision_common.zig"
        or _is_webp_impl(path)
    ):
        return False
    if path == "src/arch/registry.zig":
        return False
    if path.startswith(ARCH_PREFIXES) or path.startswith(ARCH_KERNEL_PREFIXES):
        return False
    if path.startswith("src/bento/"):
        return False
    return True


def _allow_host_net_tls(path):
    if path in COMMON_LEAVES:
        return True
    if (
        path in ENGRAM_IMPL_FILES
        or path in MEDIA_IMPL_FILES
        or path in KV_CACHE_IO_IMPL_FILES
        or path in EXPERT_IO_TP_IMPL_FILES
        or path in SERVER_API_IMPL_FILES
        or path in HOST_HTTP_IMPL_FILES
        or path in HOST_CLI_OPS_IMPL_FILES
        or path in MCP_IMPL_FILES
        or path.startswith("src/mcp/")
        or path in SERVER_API_FORBIDDEN_ENGINE_FILES
        or _is_text_chat_impl(path)
        or path == "src/vision_common.zig"
        or _is_webp_impl(path)
    ):
        return False
    if path == "src/arch/registry.zig":
        return False
    if path.startswith(ARCH_PREFIXES) or path.startswith(ARCH_KERNEL_PREFIXES):
        return False
    if path.startswith("src/bento/"):
        return False
    return True


def _allow_host_cli_ops(path):
    if path in COMMON_LEAVES:
        return True
    if (
        path in ENGRAM_IMPL_FILES
        or path in MEDIA_IMPL_FILES
        or path in KV_CACHE_IO_IMPL_FILES
        or path in EXPERT_IO_TP_IMPL_FILES
        or path in SERVER_API_IMPL_FILES
        or path in HOST_HTTP_IMPL_FILES
        or path in HOST_NET_TLS_IMPL_FILES
        or path in MCP_IMPL_FILES
        or path.startswith("src/mcp/")
        or path in SERVER_API_FORBIDDEN_ENGINE_FILES
        or _is_text_chat_impl(path)
        or path == "src/vision_common.zig"
        or _is_webp_impl(path)
    ):
        return False
    if path == "src/arch/registry.zig":
        return False
    if path.startswith(ARCH_PREFIXES) or path.startswith(ARCH_KERNEL_PREFIXES):
        return False
    if path.startswith("src/bento/"):
        return False
    return True


def _allow_mcp(path):
    if path in COMMON_LEAVES:
        return True
    if (
        path in ENGRAM_IMPL_FILES
        or path in MEDIA_IMPL_FILES
        or path in KV_CACHE_IO_IMPL_FILES
        or path in EXPERT_IO_TP_IMPL_FILES
        or path in SERVER_API_IMPL_FILES
        or path in HOST_HTTP_IMPL_FILES
        or path in HOST_NET_TLS_IMPL_FILES
        or path in HOST_CLI_OPS_IMPL_FILES
        or path in SERVER_API_FORBIDDEN_ENGINE_FILES
        or _is_text_chat_impl(path)
        or path == "src/vision_common.zig"
        or _is_webp_impl(path)
    ):
        return False
    if path == "src/arch/registry.zig":
        return False
    if path.startswith(ARCH_PREFIXES) or path.startswith(ARCH_KERNEL_PREFIXES):
        return False
    if path.startswith(("src/tensor/", "src/trellis/", "src/bento/", "src/tp/", "src/kv_offload/", "src/billing/", "src/scheduler/")):
        return False
    if path in ("src/metal.zig", "src/tensor.zig", "src/model.zig", "src/model_registry.zig", "src/model_handle.zig", "src/scheduler.zig"):
        return False
    return True


UNITS = {
    "shared_cells": {
        "root": "src/shared_cells_unit.zig",
        "allow": _allow_shared_cells,
        "max_files": 36,
        "max_scc": 1,
        "target_note": "<= 36 files (leaf Shared cells + err_name lookup, 0 tensor/model/arch)",
    },
    "sushibar": {
        "root": "src/sushibar_main.zig",
        "allow": _allow_sushibar,
        "max_files": 23,
        "max_scc": 1,
        "target_note": "<= 23 files (Wave 2A+2B + presets_view.zig)",
    },
    "gen-metallib": {
        "root": "src/metallib_gen_main.zig",
        "allow": _allow_gen_metallib,
        "max_files": 78,
        "target_note": "<= 78 files (zero-host MSL + metal_abi + metal_compose + kernel_contracts + trellis/sources)",
    },
    "metallib_resolve": {
        "root": "src/metallib_resolve_unit.zig",
        "allow": _allow_metallib_resolve,
        "max_files": 86,
        "target_note": "<= 86 files (zero-host metallib resolver unit)",
    },
    "cooler": {
        "root": "src/cooler_unit.zig",
        "allow": _allow_cooler,
        "target_note": "tensor/ + metal + timeline (Wave 2B)",
    },
    "trellis": {
        "root": "src/trellis/unit.zig",
        "allow": _allow_trellis,
        "tensor_host": "src/trellis_unit_host.zig",
        "target_note": "trellis/ + cooler ABI (Wave 2B)",
    },
    "text_chat": {
        "root": "src/text_chat_unit.zig",
        "allow": _allow_text_chat,
        "target_note": "pure-CPU text, template, tokenizer, grammar, tool-call, and chat unit (Wave B2b-2a)",
    },
    "kv_cache_io": {
        "root": "src/kv_cache_io_unit.zig",
        "allow": _allow_kv_cache_io,
        "target_note": "isolated KV/prefix/SSD/offload unit (Wave B2b-2b)",
    },
    "expert_io_tp": {
        "root": "src/expert_io_tp_unit.zig",
        "allow": _allow_expert_io_tp,
        "target_note": "isolated expert I/O, streaming, planning & JACCL TP unit (Wave B2b-2b)",
    },
    "qwen4": {
        "root": "src/qwen4/unit.zig",
        "allow": _make_arch_allow("qwen4", QWEN4_FORWARD_FILES | QWEN4_ATTN_FILES),
        "tensor_host": "src/trellis_unit_host.zig",
        "target_note": "isolated arch model/serving unit (Wave C1a/C3c)",
    },
    "qwen4_forward": {
        "root": "src/qwen4/forward_unit.zig",
        "allow": _make_arch_allow("qwen4", QWEN4_UPPER_FILES | QWEN4_ATTN_FILES),
        "tensor_host": "src/trellis_unit_host.zig",
        "target_note": "isolated arch trunk/GDN/HC/MTP/MoE compute unit (Wave C3c)",
    },
    "qwen4_attn": {
        "root": "src/qwen4/attn_unit.zig",
        "allow": _make_arch_allow("qwen4", QWEN4_UPPER_FILES | QWEN4_FORWARD_FILES),
        "tensor_host": "src/trellis_unit_host.zig",
        "target_note": "isolated arch attention + QSA compute unit (Wave C3c)",
    },
    "dsv41": {
        "root": "src/dsv41/unit.zig",
        "allow": _make_arch_allow("dsv41", DSV41_FORWARD_FILES | DSV41_KLD_AUX_FILES),
        "tensor_host": "src/trellis_unit_host.zig",
        "target_note": "isolated arch model/serving unit (Wave C1a/C3c)",
    },
    "dsv41_forward": {
        "root": "src/dsv41/forward_unit.zig",
        "allow": _make_arch_allow("dsv41", DSV41_UPPER_FILES | DSV41_KLD_AUX_FILES),
        "tensor_host": "src/trellis_unit_host.zig",
        "target_note": "isolated arch forward compute unit (Wave C1a/C3c)",
    },
    "dsv41_kld_aux": {
        "root": "src/dsv41/kld_aux_unit.zig",
        "allow": _make_arch_allow("dsv41", DSV41_UPPER_FILES | DSV41_FORWARD_FILES),
        "tensor_host": "src/trellis_unit_host.zig",
        "target_note": "isolated arch KLD capture + plan + macro/snapshot unit (Wave C3c)",
    },
    "mistral5": {
        "root": "src/mistral5/unit.zig",
        "allow": _make_arch_allow("mistral5", MISTRAL5_FORWARD_FILES),
        "tensor_host": "src/trellis_unit_host.zig",
        "target_note": "isolated arch model/serving unit (Wave C3b)",
    },
    "mistral5_forward": {
        "root": "src/mistral5/forward_unit.zig",
        "allow": _make_arch_allow("mistral5", MISTRAL5_UPPER_FILES),
        "tensor_host": "src/trellis_unit_host.zig",
        "target_note": "isolated arch forward compute unit (Wave C3b)",
    },
    "hy4flash": {
        "root": "src/hy4flash/unit.zig",
        "allow": _make_arch_allow("hy4flash", HY4FLASH_FORWARD_FILES | HY4FLASH_AUX_FILES),
        "tensor_host": "src/trellis_unit_host.zig",
        "target_note": "isolated arch model/serving unit (Hy4.1-Flash)",
    },
    "hy4flash_forward": {
        "root": "src/hy4flash/forward_unit.zig",
        "allow": _make_arch_allow("hy4flash", HY4FLASH_UPPER_FILES | HY4FLASH_AUX_FILES),
        "tensor_host": "src/trellis_unit_host.zig",
        "target_note": "isolated arch forward compute unit (Hy4.1-Flash)",
    },
    "hy4flash_aux": {
        "root": "src/hy4flash/aux_unit.zig",
        "allow": _make_arch_allow("hy4flash", HY4FLASH_FORWARD_FILES),
        "tensor_host": "src/trellis_unit_host.zig",
        "target_note": "isolated arch KLD capture + layer-major calibration unit (Hy4.1-Flash)",
    },
    "bento": {
        "root": "src/bento/unit.zig",
        "allow": _allow_bento,
        "tensor_host": "src/bento_unit_host_cli.zig",
        "target_note": "isolated bento conversion/pack unit",
    },
    "bento_tune": {
        "root": "src/bento/tune_unit.zig",
        "allow": _allow_bento_tune,
        "tensor_host": "src/bento_unit_host_tune.zig",
        "target_note": "isolated bento tune/trainer unit",
    },
    "bento_codecs": {
        "root": "src/bento/codecs_unit.zig",
        "allow": _allow_bento_codecs,
        "tensor_host": "src/bento_unit_host_core.zig",
        "target_note": "isolated bento GPU/quant codecs unit",
    },
    "bento_qwen4": {
        "root": "src/bento/arch_qwen4_unit.zig",
        "allow": _make_bento_arch_allow("qwen4"),
        "tensor_host": "src/bento_unit_host_qwen4.zig",
        "target_note": "isolated bento Qwen4 converter unit",
    },
    "bento_dsv41": {
        "root": "src/bento/arch_dsv41_unit.zig",
        "allow": _make_bento_arch_allow("dsv41"),
        "tensor_host": "src/bento_unit_host_dsv41.zig",
        "target_note": "isolated bento DeepSeek-V4.1 converter unit",
    },
    "bento_mistral5": {
        "root": "src/bento/arch_mistral5_unit.zig",
        "allow": _make_bento_arch_allow("mistral5"),
        "tensor_host": "src/bento_unit_host_mistral5.zig",
        "target_note": "isolated bento Mistral-5 converter unit",
    },
    "bento_hy4": {
        "root": "src/bento/arch_hy4_unit.zig",
        "allow": _make_bento_arch_allow("hy4"),
        "tensor_host": "src/bento_unit_host_hy4.zig",
        "target_note": "isolated bento Hy4.1-Flash converter unit",
    },
    "engram": {
        "root": "src/engram_unit.zig",
        "allow": _allow_engram,
        "target_note": "isolated engram + engram_store unit (Wave 3A)",
    },
    "media": {
        "root": "src/media_unit.zig",
        "allow": _allow_media,
        "target_note": "isolated media + vision + vision_queue unit (Wave 3B)",
    },
    "server_api_infer": {
        "root": "src/server_api_infer_unit.zig",
        "allow": _allow_server_api_infer,
        "target_note": "isolated HTTP inference API handlers unit (Wave C3a)",
    },
    "server_api_admin": {
        "root": "src/server_api_admin_unit.zig",
        "allow": _allow_server_api_admin,
        "target_note": "isolated HTTP admin/WebUI/diagnostic API handlers unit (Wave C3a)",
    },
    "scheduler": {
        "root": "src/scheduler_unit.zig",
        "allow": _allow_scheduler,
        "target_note": "scheduler, generate, sampler, MTP/spec, adaptive, offline runner unit (Wave C2b)",
    },
    "model_load_billing": {
        "root": "src/model_load_billing_unit.zig",
        "allow": _allow_model_load_billing,
        "target_note": "model_load, model_lifecycle, billing, memory_bill unit (Wave C2b)",
    },
    "trunk_kld": {
        "root": "src/trunk_kld_unit.zig",
        "allow": _allow_trunk_kld,
        "target_note": "trunk, model_weights, safetensors, imatrix, KLD unit (Wave C2b)",
    },
    "host_http": {
        "root": "src/host_http_unit.zig",
        "allow": _allow_host_http,
        "target_note": "host HTTP/server/dispatch unit — zero TLS (Wave C3a)",
    },
    "host_net_tls": {
        "root": "src/host_net_tls_unit.zig",
        "allow": _allow_host_net_tls,
        "target_note": "sole outbound HTTP/TLS, updater, and loop-download unit (Wave C3a)",
    },
    "host_cli_ops": {
        "root": "src/host_cli_ops_unit.zig",
        "allow": _allow_host_cli_ops,
        "target_note": "host CLI/REPL/bench/downloads/launch/repack unit (Wave C2a)",
    },
    "mcp": {
        "root": "src/mcp_unit.zig",
        "allow": _allow_mcp,
        "target_note": "pure-CPU MCP stdio/HTTP/board/worker unit (Wave C2a)",
    },
}

UNIT_ORDER = (
    "shared_cells",
    "sushibar",
    "gen-metallib",
    "metallib_resolve",
    "cooler",
    "trellis",
    "text_chat",
    "kv_cache_io",
    "expert_io_tp",
    "qwen4",
    "qwen4_forward",
    "qwen4_attn",
    "dsv41",
    "dsv41_forward",
    "dsv41_kld_aux",
    "mistral5",
    "mistral5_forward",
    "hy4flash",
    "hy4flash_forward",
    "hy4flash_aux",
    "bento",
    "bento_tune",
    "bento_codecs",
    "bento_qwen4",
    "bento_dsv41",
    "bento_mistral5",
    "bento_hy4",
    "engram",
    "media",
    "server_api_infer",
    "server_api_admin",
    "scheduler",
    "model_load_billing",
    "trunk_kld",
    "host_http",
    "host_net_tls",
    "host_cli_ops",
    "mcp",
)


def strip_line_comments(src):
    """Strip Zig `//` comments and `\\\\` multiline strings while preserving line count and tracking char/string literals."""
    out = []
    for line in src.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("\\\\") or stripped.startswith("//"):
            out.append("")
            continue
        in_str = False
        in_char = False
        esc = False
        cut = len(line)
        for i, ch in enumerate(line):
            if esc:
                esc = False
                continue
            if ch == "\\" and (in_str or in_char):
                esc = True
                continue
            if in_char:
                if ch == "'":
                    in_char = False
                continue
            if in_str:
                if ch == '"':
                    in_str = False
                continue
            if ch == "'":
                in_char = True
                continue
            if ch == '"':
                in_str = True
                continue
            if ch == "/" and i + 1 < len(line) and line[i + 1] == "/":
                cut = i
                break
        out.append(line[:cut])
    return "\n".join(out)


def extract_imports_from_source(src):
    """Extract `(spec, line_no)` pairs for real `@import("...")` expressions outside comments and string/char literals."""
    cleaned = strip_line_comments(src)
    specs = []
    n = len(cleaned)
    i = 0
    line = 1
    in_str = False
    in_char = False
    esc = False
    while i < n:
        ch = cleaned[i]
        if ch == "\n":
            line += 1
            in_str = False
            in_char = False
            esc = False
            i += 1
            continue
        if esc:
            esc = False
            i += 1
            continue
        if ch == "\\" and (in_str or in_char):
            esc = True
            i += 1
            continue
        if in_char:
            if ch == "'":
                in_char = False
            i += 1
            continue
        if in_str:
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == "'":
            in_char = True
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "@" and cleaned.startswith("@import", i):
            m = IMP_RE.match(cleaned, i)
            if m:
                specs.append((m.group(1), line))
                line += cleaned.count("\n", i, m.end())
                i = m.end()
                continue
        i += 1
    return specs


_raw_imports_cache = {}


def _raw_file_imports(path):
    if path in _raw_imports_cache:
        return _raw_imports_cache[path]
    try:
        raw = open(path, encoding="utf-8", errors="ignore").read()
    except OSError:
        _raw_imports_cache[path] = []
        return []
    specs = extract_imports_from_source(raw)
    _raw_imports_cache[path] = specs
    return specs


def file_imports(path, tensor_host=None):
    edges = []
    for spec, line in _raw_file_imports(path):
        if spec.endswith(".zig"):
            target = os.path.normpath(os.path.join(os.path.dirname(path), spec))
            if target.startswith("src/") and os.path.exists(target):
                edges.append((target, line))
        elif spec == "tensor_host" and tensor_host is not None:
            if os.path.exists(tensor_host):
                edges.append((tensor_host, line))
        elif spec in NAMED_MODULES:
            target = NAMED_MODULES[spec]
            if os.path.exists(target):
                edges.append((target, line))
    return edges


def all_src_zig_files():
    files = []
    for root, dirs, names in os.walk("src"):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(names):
            if name.endswith(".zig"):
                files.append(os.path.normpath(os.path.join(root, name)))
    return files


def tarjan_sccs(nodes, adj):
    """Iterative Tarjan SCC over directed graph `(nodes, adj)`."""
    index = {}
    lowlink = {}
    on_stack = set()
    stack = []
    sccs = []
    next_index = 0

    for start in nodes:
        if start in index:
            continue
        call_stack = [(start, iter(adj.get(start, ())))]
        index[start] = lowlink[start] = next_index
        next_index += 1
        stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, it = call_stack[-1]
            try:
                w = next(it)
                if w not in index:
                    index[w] = lowlink[w] = next_index
                    next_index += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, iter(adj.get(w, ()))))
                elif w in on_stack:
                    if index[w] < lowlink[v]:
                        lowlink[v] = index[w]
            except StopIteration:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == index[v]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)
    return sccs


def analyze_unit(name):
    cfg = UNITS[name]
    root = cfg["root"]
    allow = cfg["allow"]
    tensor_host = cfg.get("tensor_host")
    if not os.path.exists(root):
        return {
            "name": name,
            "root": root,
            "missing": True,
            "reachable": set(),
            "allowed_seen": set(),
            "leaks": [],
            "max_scc": 0,
        }

    # 1. Full transitive closure (actual Zig compiler file-watch set today).
    full_seen = {root}
    full_adj = {}
    stack = [root]
    while stack:
        p = stack.pop()
        targets = []
        for t, _line in file_imports(p, tensor_host=tensor_host):
            targets.append(t)
            if t not in full_seen:
                full_seen.add(t)
                stack.append(t)
        full_adj[p] = targets

    sccs = tarjan_sccs(sorted(full_seen), full_adj)
    max_scc = max((len(c) for c in sccs), default=0)

    # 2. Boundary leak scan: walk only inside allowed files and record every edge leaving.
    allowed_seen = {root}
    leaks = []
    stack = [root]
    while stack:
        p = stack.pop()
        for t, line in file_imports(p, tensor_host=tensor_host):
            if not allow(t):
                leaks.append((p, line, t))
                continue
            if t not in allowed_seen:
                allowed_seen.add(t)
                stack.append(t)

    leaks.sort()
    return {
        "name": name,
        "root": root,
        "missing": False,
        "reachable": full_seen,
        "allowed_seen": allowed_seen,
        "leaks": leaks,
        "max_scc": max_scc,
    }


def _bento_layer(path):
    """Classify a `src/bento/**/*.zig` file into (layer, arch_family_or_none)."""
    rel = path[len("src/bento/"):]
    if "/" not in rel:
        return ("top", None)
    sub, base = rel.split("/", 1)
    if sub == "arch":
        for fam in ("qwen4", "dsv41", "mistral5", "hy4"):
            if base == f"{fam}.zig" or base.startswith(f"{fam}_"):
                return ("arch", fam)
        return ("arch", base)
    return (sub, None)


def check_bento_dag():
    """Verify `src/bento/**/*.zig` forms an acyclic layered DAG with zero upward or cross-arch edges."""
    bento_files = [p for p in all_src_zig_files() if p.startswith("src/bento/")]
    bento_set = set(bento_files)
    adj = {}
    violations = []
    allowed_targets = {
        "core": {"core"},
        "codecs": {"core", "codecs"},
        "pipeline": {"core", "codecs", "pipeline"},
        "arch": {"core", "codecs", "pipeline", "arch"},
        "tune": {"core", "tune"},
        "top": {"top", "core", "codecs", "pipeline", "arch", "tune"},
    }
    for p in bento_files:
        src_layer, src_fam = _bento_layer(p)
        targets = []
        for t, line in file_imports(p):
            if t not in bento_set:
                continue
            targets.append(t)
            dst_layer, dst_fam = _bento_layer(t)
            if dst_layer not in allowed_targets.get(src_layer, set()):
                violations.append(f"{p}:{line}: upward/forbidden edge ({src_layer} -> {dst_layer}) -> {t}")
            elif src_layer == "arch" and dst_layer == "arch" and src_fam != dst_fam:
                violations.append(f"{p}:{line}: cross-arch edge ({src_fam} -> {dst_fam}) -> {t}")
        adj[p] = targets
    sccs = [sorted(c) for c in tarjan_sccs(bento_files, adj) if len(c) > 1]
    return bento_files, sccs, violations


RAW_TP_FOLLOW_RE = re.compile(r"\b[A-Za-z0-9_]*tp[A-Za-z0-9_]*\.follow\s*\(")
RAW_TP_LEAD_RE = re.compile(r"\b[A-Za-z0-9_]*tp[A-Za-z0-9_]*\.(?:lead|leadMsg|leadFinishGroup|leadDropReq)\s*\(")


def _find_regex_calls(src, pattern):
    """Return 1-based line numbers of real code matches outside comments and string/char literals."""
    cleaned = strip_line_comments(src)
    hits = []
    for line_no, line in enumerate(cleaned.splitlines(), 1):
        # Zig multiline string literals (`\\...`) cannot contain code calls.
        if line.lstrip().startswith("\\\\"):
            continue
        if pattern.search(_mask_strings_and_chars(line)):
            hits.append(line_no)
    return hits


def find_raw_tp_follow_calls(src):
    """Return 1-based line numbers of real `tp.follow(` calls outside comments and string/char literals."""
    return _find_regex_calls(src, RAW_TP_FOLLOW_RE)


def find_raw_tp_lead_calls(src):
    """Return 1-based line numbers of real `tp.lead(` / `tp.leadMsg(` calls outside comments and string/char literals."""
    return _find_regex_calls(src, RAW_TP_LEAD_RE)


SLICE_PLAN_FORBIDDEN_ARCH_TOKENS = (
    "wq_b",
    "wo_a",
    "wo_b",
    "switch_mlp",
    "shared_experts",
    "attn_sink",
    "markov_head",
    "trellis_pm",
    "head.trellis",
    "head.svh",
    "head.weight",
)

TP_ARCH_TOKEN_LITERAL_RE = re.compile(r"\bTpArchToken\s*\{")
TP_ARCH_TOKEN_SEAL_ASSIGN_RE = re.compile(r"\._seal(?:ed)?\s*=")
TP_ARCH_TOKEN_DECL_RE = re.compile(r"\bpub\s+const\s+tp_arch_token\b[^;]*;", re.DOTALL)


def _mask_strings_and_chars(line):
    buf = []
    in_str = False
    in_char = False
    esc = False
    for ch in line:
        if esc:
            esc = False
            buf.append(" ")
            continue
        if ch == "\\" and (in_str or in_char):
            esc = True
            buf.append(" ")
            continue
        if in_char:
            if ch == "'":
                in_char = False
            buf.append(" ")
            continue
        if in_str:
            if ch == '"':
                in_str = False
            buf.append(" ")
            continue
        if ch == "'":
            in_char = True
            buf.append(" ")
            continue
        if ch == '"':
            in_str = True
            buf.append(" ")
            continue
        buf.append(ch)
    return "".join(buf)


def find_slice_plan_arch_leaks(src):
    """Return `(line_no, token)` for any hardcoded DS4.1 tensor name in `src/tp/slice_plan.zig`."""
    hits = []
    for line_no, line in enumerate(src.splitlines(), 1):
        for tok in SLICE_PLAN_FORBIDDEN_ARCH_TOKENS:
            if tok in line:
                hits.append((line_no, tok))
    return hits


def find_tp_arch_token_forgeries(path, src):
    """Detect direct `TpArchToken` construction or un-bound `tp_arch_token` declarations outside `src/tp/contract.zig`."""
    if path == "src/tp/contract.zig":
        return []
    cleaned = strip_line_comments(src)
    violations = []
    masked_lines = []
    for line_no, line in enumerate(cleaned.splitlines(), 1):
        if line.lstrip().startswith("\\\\"):
            masked_lines.append("")
            continue
        masked = _mask_strings_and_chars(line)
        masked_lines.append(masked)
        if TP_ARCH_TOKEN_LITERAL_RE.search(masked) or TP_ARCH_TOKEN_SEAL_ASSIGN_RE.search(masked):
            violations.append(
                f"{path}:{line_no}: forbidden direct `TpArchToken` construction — mint exclusively via `tp.contract.bindModel(TpModelSpec)`"
            )
    masked_full = "\n".join(masked_lines)
    for m in TP_ARCH_TOKEN_DECL_RE.finditer(masked_full):
        if "bindModel(" not in m.group(0):
            line_no = masked_full.count("\n", 0, m.start()) + 1
            violations.append(
                f"{path}:{line_no}: `pub const tp_arch_token` must be initialized via `bindModel(...)`"
            )
    return violations


def check_tp_contract_seal_integrity(contract_src, vtable_src, builder_src):
    """Verify `src/tp/contract.zig`, `src/arch/vtable.zig`, and `src/arch/vtable_builder.zig` enforce unforgeable `TpArchToken`."""
    violations = []
    contract_clean = strip_line_comments(contract_src)
    if re.search(r"\b_seal(?:ed)?\s*:\s*void\s*=\s*\{\s*\}", contract_clean):
        violations.append("src/tp/contract.zig: TpArchToken seal must not be a defaulted `void = {}`")
    if re.search(r"\b_seal(?:ed)?\s*:[^,\n}]*=", contract_clean):
        violations.append("src/tp/contract.zig: TpArchToken `_seal` field must not have a default value")
    if re.search(r"\bpub\s+const\s+(?:Seal|bound_seal)\b", contract_clean):
        violations.append("src/tp/contract.zig: `Seal` and `bound_seal` must remain private (non-pub)")
    if not re.search(r"(?m)^\s*const\s+Seal\s*=\s*opaque\s*\{\s*\}\s*;", contract_clean):
        violations.append("src/tp/contract.zig: missing non-pub `const Seal = opaque {};` seal type")
    if "pub fn bindModel(" not in contract_clean or "pub fn verifyBound(" not in contract_clean:
        violations.append("src/tp/contract.zig: missing `bindModel` or `verifyBound` gateway")

    vtable_clean = strip_line_comments(vtable_src)
    if "tp_arch_token" not in vtable_clean or "tok.isValid()" not in vtable_clean:
        violations.append("src/arch/vtable.zig: ConfigVTable must carry `tp_arch_token` and verify `tok.isValid()` on registration")

    builder_clean = strip_line_comments(builder_src)
    if "verifyBound(" not in builder_clean or "tp_arch_token" not in builder_clean:
        violations.append("src/arch/vtable_builder.zig: must verify `tp_arch_token` via `tp_contract.verifyBound(...)`")
    return violations


def check_arch_tp_gateway():
    """Enforce TP single-gateway invariants across all arch and shared TP files."""
    violations = []
    for p in all_src_zig_files():
        try:
            raw = open(p, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        if p.startswith(ARCH_PREFIXES):
            for line_no in find_raw_tp_follow_calls(raw):
                violations.append(
                    f"{p}:{line_no}: forbidden direct `tp.follow(` in arch file — connect via `tp.runFollower(FollowerContract)`"
                )
            for line_no in find_raw_tp_lead_calls(raw):
                violations.append(
                    f"{p}:{line_no}: forbidden direct `tp.lead(` in arch file — broadcast exclusively via `tp.leader.*`"
                )
        violations.extend(find_tp_arch_token_forgeries(p, raw))

    slice_plan_path = "src/tp/slice_plan.zig"
    if os.path.exists(slice_plan_path):
        raw_sp = open(slice_plan_path, encoding="utf-8", errors="ignore").read()
        for line_no, tok in find_slice_plan_arch_leaks(raw_sp):
            violations.append(
                f"{slice_plan_path}:{line_no}: forbidden arch-specific tensor name `{tok}` in model-agnostic `slice_plan.zig` — move rules to `src/<arch>/<arch>_tp_rules.zig`"
            )

    contract_path = "src/tp/contract.zig"
    vtable_path = "src/arch/vtable.zig"
    builder_path = "src/arch/vtable_builder.zig"
    if all(os.path.exists(p) for p in (contract_path, vtable_path, builder_path)):
        violations.extend(
            check_tp_contract_seal_integrity(
                open(contract_path, encoding="utf-8", errors="ignore").read(),
                open(vtable_path, encoding="utf-8", errors="ignore").read(),
                open(builder_path, encoding="utf-8", errors="ignore").read(),
            )
        )
    return violations


def run_self_test():
    # 1. Char literal '"' before // comment must not leave comment unstripped.
    assert extract_imports_from_source('const q = \'"\'; // @import("qwen4/arch.zig")\n') == []
    # 2. Char literal '"' before real @import must keep real @import.
    assert extract_imports_from_source('const q = \'"\'; const x = @import("qwen4/arch.zig"); // trailing\n') == [("qwen4/arch.zig", 1)]
    # 3. String literal mentioning @import("...") must not create phantom edges.
    assert extract_imports_from_source('const msg = "bad @import(\\"qwen4/arch.zig\\") and \'@import(\\"x.zig\\")\'";\n') == []
    # 4. Multiline @import(\n "foo.zig" \n) is extracted with correct line number.
    assert extract_imports_from_source('const a = 1;\nconst x = @import(\n    "foo.zig"\n);\n') == [("foo.zig", 2)]
    # 5. Raw `tp.follow(` and `tp.lead(` detectors catch real/aliased calls and ignore comments/strings/multiline/gateways.
    assert find_raw_tp_follow_calls('const h = try tp.follow(gpa, &body);\n') == [1]
    assert find_raw_tp_follow_calls('const h = try tp_types.follow(gpa, &body);\n') == [1]
    assert find_raw_tp_follow_calls('// try tp.follow(gpa, &body);\nconst s = "tp.follow(x)";\n    \\\\tp.follow(x)\ntry tp.runFollower(gpa, fc, false);\n') == []
    assert find_raw_tp_lead_calls('try tp.lead(.prefill, .{}, body);\n') == [1]
    assert find_raw_tp_lead_calls('try tp_types.lead(.verify, hdr, ids);\n') == [1]
    assert find_raw_tp_lead_calls('try tp.leadMsg(gpa, msg);\n') == [1]
    assert find_raw_tp_lead_calls('try tp.leadFinishGroup(gpa, entries, 0);\n') == [1]
    assert find_raw_tp_lead_calls('tp.leadDropReq(rid);\n') == [1]
    assert find_raw_tp_lead_calls('// try tp.lead(.end, .{}, &.{});\nconst s = "tp.lead(x)";\n    \\\\tp.lead(x)\ntry tp.leader.prefill(.{}, body);\ntry m5_tp.leadVerify(m, r, ids);\n') == []
    # 5b. slice_plan.zig must contain zero hardcoded DS4.1 tensor names.
    assert find_slice_plan_arch_leaks('if (eql(name, "layers.0.attn.wq_b.trellis")) return null;\n') == [(1, "wq_b")]
    assert find_slice_plan_arch_leaks('const m = "mlp.switch_mlp.";\n') == [(1, "switch_mlp")]
    assert find_slice_plan_arch_leaks('pub fn sliceForRule(self: SlicePlan, rule: Rule) !?Slice {}\n') == []
    # 5c. TpArchToken cannot be forged outside src/tp/contract.zig or weakened to a defaulted void seal.
    assert find_tp_arch_token_forgeries("src/dsv41/arch.zig", 'const f = TpArchToken{ .arch_name = "x" };\n') != []
    assert find_tp_arch_token_forgeries("src/arch/vtable.zig", 'const f = .{ ._seal = @ptrFromInt(1) };\n') != []
    assert find_tp_arch_token_forgeries("src/mistral5/arch.zig", 'pub const tp_arch_token: TpArchToken = fakeToken();\n') != []
    assert find_tp_arch_token_forgeries("src/mistral5/arch.zig", 'pub const tp_arch_token: TpArchToken =\n    fakeToken();\n') != []
    assert find_tp_arch_token_forgeries("src/mistral5/arch.zig", 'pub const tp_arch_token: tp.contract.TpArchToken = tp.contract.bindModel(TpModelSpec);\n') == []
    assert find_tp_arch_token_forgeries("src/mistral5/arch.zig", 'pub const tp_arch_token: tp.contract.TpArchToken =\n    tp.contract.bindModel(TpModelSpec);\n') == []
    assert check_tp_contract_seal_integrity("pub const TpArchToken = struct { _sealed: void = {} };", "", "") != []
    assert check_tp_contract_seal_integrity("pub const Seal = opaque {}; pub fn bindModel() {} pub fn verifyBound() {}", "tp_arch_token tok.isValid()", "verifyBound( tp_arch_token") != []
    assert check_tp_contract_seal_integrity("const Seal = opaque {}; pub const bound_seal = 1; pub fn bindModel() {} pub fn verifyBound() {}", "tp_arch_token tok.isValid()", "verifyBound( tp_arch_token") != []
    assert check_arch_tp_gateway() == []
    # 5. Boundary predicates block text_chat_impl in bento_<arch> and arch/registry.zig in engine/host_http units.
    for u in ("bento_qwen4", "bento_dsv41", "bento_mistral5", "bento_hy4"):
        assert not UNITS[u]["allow"]("src/chat.zig"), f"{u} must forbid src/chat.zig"
    for u in ("scheduler", "model_load_billing", "trunk_kld", "host_http"):
        assert not UNITS[u]["allow"]("src/arch/registry.zig"), f"{u} must forbid src/arch/registry.zig"
    assert "metallib_resolve" in UNITS and "metallib_resolve" in UNIT_ORDER
    # 6. Missing unit root must fail both --strict and --enforce (never silent exit 0).
    import contextlib, io
    orig = UNITS["metallib_resolve"]["root"]
    try:
        UNITS["metallib_resolve"]["root"] = "src/__definitely_missing_unit_root__.zig"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            assert main(["unit_closure.py", "--strict", "metallib_resolve"]) == 1
            assert main(["unit_closure.py", "--summary", "--enforce", "metallib_resolve", "metallib_resolve"]) == 1
    finally:
        UNITS["metallib_resolve"]["root"] = orig
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report", action="store_true", help="Print full closure, SCC, and cross-unit leak report (always exits 0)")
    mode.add_argument("--strict", action="store_true", help="Fail (exit 1) if any selected unit has forbidden cross-unit edges")
    mode.add_argument("--summary", action="store_true", help="Print one summary line per unit (exits 0)")
    mode.add_argument("--bento-dag", action="store_true", help="Fail (exit 1) if src/bento/**/*.zig has any cycle, upward layer edge, or cross-arch import")
    mode.add_argument("--self-test", action="store_true", help="Run built-in closure guard regression tests and exit")
    parser.add_argument("--except", dest="except_units", default="", help="Comma-separated unit names to skip")
    parser.add_argument("--enforce", dest="enforce_units", default="", help="Comma-separated unit names strictly enforced even in --report/--summary mode (0 leaks, max_files, max_scc)")
    parser.add_argument("--max-leaks", type=int, default=8, help="Max sample leak edges printed per unit in --report (default: 8)")
    parser.add_argument("units", nargs="*", help=f"Units to inspect (default: all: {', '.join(UNIT_ORDER)})")
    args = parser.parse_args(argv[1:])

    if args.self_test:
        return run_self_test()

    skipped = {u.strip() for u in args.except_units.split(",") if u.strip()}
    enforced = {u.strip() for u in args.enforce_units.split(",") if u.strip()}
    unknown_enforced = [u for u in sorted(enforced) if u not in UNITS]
    if unknown_enforced:
        print(f"unit_closure: unknown --enforce unit(s): {', '.join(unknown_enforced)}", file=sys.stderr)
        print(f"available: {', '.join(UNIT_ORDER)}", file=sys.stderr)
        return 2
    if args.units:
        unknown = [u for u in args.units if u not in UNITS]
        if unknown:
            print(f"unit_closure: unknown unit(s): {', '.join(unknown)}", file=sys.stderr)
            print(f"available: {', '.join(UNIT_ORDER)}", file=sys.stderr)
            return 2
        selected = [u for u in args.units if u not in skipped]
    else:
        selected = [u for u in UNIT_ORDER if u not in skipped]

    if args.bento_dag:
        bento_files, sccs, violations = check_bento_dag()
        print(f"bento DAG: {len(bento_files)} files, {len(sccs)} SCCs > 1, {len(violations)} layer/cross-arch violations")
        for s in sccs:
            print(f"  SCC ({len(s)}): {s}")
        for v in violations:
            print(f"  {v}")
        return 1 if (sccs or violations) else 0

    # Default mode if none specified: --report.
    is_strict = args.strict
    is_summary = args.summary
    is_report = args.report or (not is_strict and not is_summary)

    # Repo-wide SCC overview for --report.
    if is_report:
        all_files = all_src_zig_files()
        adj = {p: [t for t, _ in file_imports(p)] for p in all_files}
        total_edges = sum(len(v) for v in adj.values())
        sccs = [c for c in tarjan_sccs(all_files, adj) if len(c) > 1]
        sccs.sort(key=len, reverse=True)
        print(f"=== Sushi @import Graph Baseline ===")
        print(f"src/**/*.zig files : {len(all_files)}")
        print(f"internal edges     : {total_edges}")
        print(f"non-trivial SCCs   : {len(sccs)}")
        for i, comp in enumerate(sccs[:5], 1):
            sample = ", ".join(sorted(comp)[:4])
            more = f", ... (+{len(comp) - 4})" if len(comp) > 4 else ""
            print(f"  SCC #{i}: {len(comp):4d} files  [{sample}{more}]")
        print()
        bento_files, bento_sccs, bento_viols = check_bento_dag()
        print(f"bento DAG check    : {len(bento_files)} files, {len(bento_sccs)} SCCs > 1, {len(bento_viols)} layer violations")
        print()
        print(f"{'Unit':<14} {'Root':<28} {'Reach':>6} {'MaxSCC':>6} {'Leaks':>6}  Target")
        print("-" * 92)

    results = [analyze_unit(u) for u in selected]
    bad_units = 0
    enforce_failures = []

    for res in results:
        name = res["name"]
        cfg = UNITS[name]
        if res["missing"]:
            bad_units += 1
            if name in enforced:
                enforce_failures.append((name, [f"missing unit root: {res['root']}"], []))
            if is_summary or is_report:
                print(f"{name:<14} {res['root']:<28} {'MISS':>6} {'-':>6} {'-':>6}")
            elif is_strict:
                print(f"[{name}] missing unit root: {res['root']}")
            continue

        n_reach = len(res["reachable"])
        n_leaks = len(res["leaks"])
        max_files = cfg.get("max_files")
        max_scc_limit = cfg.get("max_scc")
        unit_errs = []
        if n_leaks > 0:
            unit_errs.append(f"{n_leaks} forbidden cross-unit leak(s)")
        if max_files is not None and n_reach > max_files:
            unit_errs.append(f"reach {n_reach} exceeds limit {max_files}")
        if max_scc_limit is not None and res["max_scc"] > max_scc_limit:
            unit_errs.append(f"max SCC {res['max_scc']} exceeds limit {max_scc_limit}")

        if unit_errs:
            bad_units += 1
            if name in enforced:
                enforce_failures.append((name, unit_errs, res["leaks"]))

        if is_summary:
            print(f"{n_leaks:4d} leaks, {n_reach:4d} files (max SCC {res['max_scc']:4d})  {name}")
        elif is_report:
            note = cfg["target_note"]
            print(f"{name:<14} {res['root']:<28} {n_reach:6d} {res['max_scc']:6d} {n_leaks:6d}  {note}")
        elif is_strict:
            for p, line, t in res["leaks"]:
                print(f"{p}:{line}: [{name}] forbidden cross-unit import -> {t}")
            if max_files is not None and n_reach > max_files:
                print(f"[{name}] reach {n_reach} exceeds limit {max_files}")
            if max_scc_limit is not None and res["max_scc"] > max_scc_limit:
                print(f"[{name}] max SCC {res['max_scc']} exceeds limit {max_scc_limit}")

    if is_report:
        print()
        for res in results:
            if res["missing"] or not res["leaks"]:
                continue
            print(f"[{res['name']}] {len(res['leaks'])} cross-unit leak(s) (showing up to {args.max_leaks}):")
            for p, line, t in res["leaks"][: args.max_leaks]:
                print(f"  {p}:{line} -> {t}")
            if len(res["leaks"]) > args.max_leaks:
                print(f"  ... (+{len(res['leaks']) - args.max_leaks} more)")

    tp_gateway_violations = check_arch_tp_gateway()
    if is_strict or enforced:
        for v in tp_gateway_violations:
            print(v, file=sys.stderr)

    if enforce_failures:
        for name, errs, leaks in enforce_failures:
            print(f"\nunit_closure: ENFORCED unit '{name}' failed: {', '.join(errs)}", file=sys.stderr)
            for p, line, t in leaks[: args.max_leaks]:
                print(f"  {p}:{line} -> {t}", file=sys.stderr)
        return 1

    if (is_strict or enforced) and tp_gateway_violations:
        print(
            f"\nunit_closure: {len(tp_gateway_violations)} TP single-gateway violation(s).",
            file=sys.stderr,
        )
        return 1

    if is_strict and bad_units:
        print(
            f"\nunit_closure: {bad_units} unit(s) violate cross-unit closure boundaries.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
