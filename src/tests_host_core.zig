// Host-tier test root (MLX-free): HTTP, request parsing, VFS, disk I/O, CLI, downloads, sushibar, and TP.
// Run with: zig build test-host (or zig build test -Dtest-step=test-host-core)

// src/exl3 reaches these through its host root.
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const tensor = @import("tensor.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const engine_backend = @import("engine_backend.zig");
pub const scheduler_backend = @import("scheduler_backend.zig");
pub const model_load_billing_backend = @import("model_load_billing_backend.zig");
pub const trunk_kld_backend = @import("trunk_kld_backend.zig");
pub const text_chat_backend = if (unit_split.call_text_chat_extern) struct {} else @import("text_chat_backend.zig");
pub const engram_backend = @import("engram_backend.zig");
pub const kv_cache_io_backend = @import("kv_cache_io_backend.zig");
pub const expert_io_tp_backend = @import("expert_io_tp_backend.zig");
pub const media_backend = @import("media_backend.zig");
pub const server_api_infer_backend = if (unit_split.call_server_api_infer_extern) struct {} else @import("server_api_infer_backend.zig");
pub const server_api_admin_backend = if (unit_split.call_server_api_admin_extern) struct {} else @import("server_api_admin_backend.zig");
pub const host_backend = if (unit_split.call_host_net_tls_extern) struct {} else @import("host_net_tls_backend.zig");
pub const cli_ops_backend = if (unit_split.call_cli_ops_extern) struct {} else @import("cli_ops_backend.zig");
pub const mcp_backend = if (unit_split.call_mcp_extern) struct {} else @import("mcp_backend.zig");
pub const arch_registry_test = @import("arch/registry.zig");
pub const tokenizer = @import("text_chat.zig").tokenizer;
pub const kld = @import("kld.zig");
pub const imatrix = @import("imatrix.zig");
pub const model_handle = @import("model_handle.zig");

comptime {
    @import("engine_digest_root.zig").exportAlways("");
    if (unit_split.call_metallib_extern)
        _ = &@import("sushi_device").state_cell.keep
    else
        @import("metallib_resolve_root.zig").exportAlways();
    if (unit_split.units_enabled) @import("test_units_host.zig").exportCpuTestHost();
    @import("arch/registry.zig").exportHostAlways();
    _ = @import("test_note.zig");
}

test {
    _ = @import("test_wait.zig");
    _ = @import("bento/core/convert_threads.zig");
    _ = @import("test_env.zig");
    _ = @import("help.zig");
    _ = @import("flag_value.zig");
    _ = @import("wired_pin.zig");
    _ = @import("fast_model.zig");
    _ = @import("loop_spec.zig");
    _ = @import("lora_spec.zig");
    _ = @import("lora_adapter.zig");
    _ = @import("loop_catalog.zig");
    _ = @import("loop_bundle.zig");
    _ = @import("cli_error.zig");
    _ = @import("metal_abi.zig");
    _ = @import("metal_compose.zig");
    _ = @import("macro_prefill_math.zig");
    _ = @import("tensor/kernel.zig");
    _ = @import("engine_abi.zig");
    _ = @import("http.zig");
    _ = @import("http_routes.zig");
    _ = @import("gemini.zig");
    _ = @import("request_arm.zig");
    _ = @import("request_model.zig");
    _ = @import("request_parse.zig");
    _ = @import("request_fields.zig");
    _ = @import("webui.zig");
    _ = @import("server_state.zig");
    _ = @import("settings_resolve.zig");
    _ = @import("settings_resolve_test.zig");
    _ = @import("log.zig");
    _ = @import("test_models.zig");
    _ = @import("test_expect.zig");
    _ = @import("kld_capture_util.zig");
    _ = @import("kld_fixture.zig");
    _ = @import("kld_fixture_teacher_test.zig");
    _ = @import("arch/opaque_box.zig");
    _ = @import("arch/chat_vtable.zig");
    _ = @import("arch/handles.zig");
    _ = @import("io_util.zig");
    _ = @import("shared_cell.zig");
    _ = @import("err_name.zig");
    _ = @import("unit_call.zig");
    _ = @import("cross_unit_abi_test.zig");
    _ = @import("folder_identity.zig");
    _ = @import("kv_disk_types.zig");
    _ = @import("kv_disk_writer.zig");
    _ = @import("disk_write_stats.zig");
    _ = @import("kv_offload/mod.zig");
    _ = @import("kv_offload/types.zig");
    _ = @import("kv_offload/pool.zig");
    _ = @import("kv_offload/store.zig");
    _ = @import("kv_offload/io_engine.zig");
    _ = @import("kv_offload/window.zig");
    _ = @import("kv_offload/warmup.zig");
    _ = @import("ssd_io_governor.zig");
    _ = @import("prefix/store_test.zig");
    _ = @import("fd_limits.zig");
    _ = @import("xxh3.zig");
    _ = @import("restore_tape.zig");
    _ = @import("cache_stats.zig");
    _ = @import("spec_stats.zig");
    _ = @import("expert_stats.zig");
    _ = @import("metrics_history.zig");
    _ = @import("request_log.zig");
    _ = @import("kv_quant_config.zig");
    _ = @import("disk_format.zig");
    _ = @import("opencode_persist.zig");
    _ = @import("boot_gate.zig");
    _ = @import("repl_input.zig");
    _ = @import("workspace_fs.zig");
    _ = @import("adaptive_host_test.zig");
    _ = @import("adaptive_config.zig");
    _ = @import("internal_mode_test.zig");
    _ = @import("cache_transfer_test.zig");
    _ = @import("tp/jaccl_test.zig");
    _ = @import("tp/contract.zig");
    _ = @import("tp/shard_spec.zig");
    _ = @import("tp/snap_mirror.zig");
    _ = @import("tp/k_grain_offset.zig");
    _ = @import("tp/slice_plan.zig");
    _ = @import("tp/codec_slice.zig");
    _ = @import("tp/flight.zig");
    _ = @import("tp/follower_gateway.zig");
    _ = @import("tp/leader_gateway.zig");
    _ = @import("tp/loopback_pair_test.zig");
    _ = @import("tp/rpc.zig");
    _ = @import("arch/tp_kit.zig");
    _ = @import("expert_bias/preset.zig");
    _ = @import("expert_bias/math.zig");
    _ = @import("expert_bias/contract.zig");
    _ = @import("expert_bias/bias_auto.zig");
    _ = @import("expert_bias/controller.zig");
}
