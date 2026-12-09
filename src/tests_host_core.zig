// Host-tier test root (MLX-free): HTTP, request parsing, VFS, disk I/O, CLI, downloads, sushibar, and TP.
// Run with: zig build test-host (or zig build test -Dtest-step=test-host-core)

// src/exl3 reaches these through its host root.
pub const mlx = @import("mlx.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const tokenizer = @import("text/tokenizer.zig");
pub const kld = @import("kld.zig");
pub const imatrix = @import("imatrix.zig");
pub const model_handle = @import("model_handle.zig");

comptime {
    _ = @import("test_note.zig");
}

test {
    _ = @import("test_wait.zig");
    _ = @import("test_env.zig");
    _ = @import("help.zig");
    _ = @import("flag_value.zig");
    _ = @import("wired_pin.zig");
    _ = @import("loop_spec.zig");
    _ = @import("loop_bundle.zig");
    _ = @import("cli_error.zig");
    _ = @import("http.zig");
    _ = @import("http_routes.zig");
    _ = @import("mcp/board_test.zig");
    _ = @import("mcp/http_client.zig");
    _ = @import("mcp/http_server_test.zig");
    _ = @import("mcp/worker_types.zig");
    _ = @import("mcp/sse_client.zig");
    _ = @import("mcp/worker_tools.zig");
    _ = @import("mcp/native_worker_test.zig");
    _ = @import("mcp/worker_pool_test.zig");
    _ = @import("mcp/stdio_test.zig");
    _ = @import("mcp/worker_log.zig");
    _ = @import("gemini.zig");
    _ = @import("request_arm.zig");
    _ = @import("request_model.zig");
    _ = @import("request_parse.zig");
    _ = @import("request_fields.zig");
    _ = @import("web_tools.zig");
    _ = @import("webui.zig");
    _ = @import("server_state.zig");
    _ = @import("settings_resolve.zig");
    _ = @import("log.zig");
    _ = @import("test_models.zig");
    _ = @import("test_expect.zig");
    _ = @import("kld_capture_util.zig");
    _ = @import("kld_fixture.zig");
    _ = @import("io_util.zig");
    _ = @import("folder_identity.zig");
    _ = @import("kv_disk_types.zig");
    _ = @import("kv_disk_writer.zig");
    _ = @import("disk_write_stats.zig");
    _ = @import("prefix_vfs_test.zig");
    _ = @import("fd_limits.zig");
    _ = @import("xxh3.zig");
    _ = @import("restore_tape.zig");
    _ = @import("cache_stats.zig");
    _ = @import("spec_stats.zig");
    _ = @import("expert_stats.zig");
    _ = @import("metrics_history.zig");
    _ = @import("request_log.zig");
    _ = @import("disk_format.zig");
    _ = @import("opencode_persist.zig");
    _ = @import("parent_watch.zig");
    _ = @import("boot_gate.zig");
    _ = @import("repl_input.zig");
    _ = @import("repl_tools.zig");
    _ = @import("workspace_fs.zig");
    _ = @import("update.zig");
    _ = @import("pack_stamp.zig");
    _ = @import("checkpoint_catalog.zig");
    _ = @import("hf_pull.zig");
    _ = @import("pack_state.zig");
    _ = @import("download_progress.zig");
    _ = @import("pack_update.zig");
    _ = @import("ws.zig");
    _ = @import("gpu_clock.zig");
    _ = @import("gpu_clock_live.zig");
    _ = @import("energy.zig");
    _ = @import("bench_box.zig");
    _ = @import("ubench_report.zig");
    _ = @import("mrope.zig");
    _ = @import("metal_minify.zig");
    _ = @import("sushibar/sushibar_logic.zig");
    _ = @import("sushibar/sushibar_proc.zig");
    _ = @import("sushibar/http_local.zig");
    _ = @import("adaptive_host_test.zig");
    _ = @import("adaptive_config.zig");
    _ = @import("internal_mode_test.zig");
    _ = @import("cache_transfer_test.zig");
    _ = @import("tp/jaccl_test.zig");
    _ = @import("tp/slice_plan.zig");
    _ = @import("tp/rpc.zig");
}
