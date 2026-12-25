// Host-tier test root (MLX-free): updater, downloads, WebSocket, sushibar, litegpu, and utilities.
// Run with: zig build test-host (or zig build test -Dtest-step=test-host-net)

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
    _ = @import("repl_tools.zig");
    _ = @import("web_tools.zig");
    _ = @import("version.zig");
    _ = @import("update.zig");
    _ = @import("pack_stamp.zig");
    _ = @import("checkpoint_catalog.zig");
    _ = @import("hf_pull.zig");
    _ = @import("pull_chunks.zig");
    _ = @import("ngram_header.zig");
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
    _ = @import("litegpu/canary.zig");
    _ = @import("litegpu/math.zig");
    _ = @import("litegpu/cli.zig");
    _ = @import("litegpu/memo.zig");
    _ = @import("vision_emb_cache.zig");
    _ = @import("cli.zig");
}
