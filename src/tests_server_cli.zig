// Test root for the `server-cli` domain (CLI, launch, downloads, repack, bench, dylib, vision queue).
// Run with: zig build test -Dtest-step=test-server

pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const tensor = @import("tensor.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const engine_backend = if (unit_split.call_scheduler_extern) struct {} else @import("engine_backend.zig");
pub const scheduler_backend = if (unit_split.call_scheduler_extern) struct {} else @import("scheduler_backend.zig");
pub const model_load_billing_backend = if (unit_split.call_model_load_billing_extern) struct {} else @import("model_load_billing_backend.zig");
pub const trunk_kld_backend = if (unit_split.call_trunk_kld_extern) struct {} else @import("trunk_kld_backend.zig");
pub const text_chat_backend = if (unit_split.call_text_chat_extern) struct {} else @import("text_chat_backend.zig");
pub const engram_backend = if (unit_split.call_engram_extern) struct {} else @import("engram_backend.zig");
pub const kv_cache_io_backend = if (unit_split.call_kv_cache_io_extern) struct {} else @import("kv_cache_io_backend.zig");
pub const expert_io_tp_backend = if (unit_split.call_expert_io_tp_extern) struct {} else @import("expert_io_tp_backend.zig");
pub const media_backend = if (unit_split.call_media_extern) struct {} else @import("media_backend.zig");
pub const server_api_infer_backend = if (unit_split.call_server_api_infer_extern) struct {} else @import("server_api_infer_backend.zig");
pub const server_api_admin_backend = if (unit_split.call_server_api_admin_extern) struct {} else @import("server_api_admin_backend.zig");
pub const host_backend = if (unit_split.call_host_net_tls_extern) struct {} else @import("host_net_tls_backend.zig");
pub const cli_ops_backend = if (unit_split.call_cli_ops_extern) struct {} else @import("cli_ops_backend.zig");
pub const mcp_backend = if (unit_split.call_mcp_extern) struct {} else @import("mcp_backend.zig");
pub const mcp_http_server_test = @import("mcp/http_server.zig");
pub const arch_registry_test = @import("arch/registry.zig");

comptime {
    @import("engine_digest_root.zig").exportAlways("");
    @import("version_abi.zig").exportProvider(@import("version_options"));
    if (unit_split.call_metallib_extern)
        _ = &@import("sushi_device").state_cell.keep
    else
        @import("metallib_resolve_root.zig").exportAlways();
    if (unit_split.units_enabled) {
        @import("test_units_host.zig").exportGpuTestHost();
        @import("test_units_host.zig").exportServerTestBridge();
        @import("arch/units_link.zig").exportFor(@import("build_options").archs);
    } else {
        @import("arch/registry.zig").exportAlways();
    }
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

test {
    _ = @import("bench.zig");
    _ = @import("byte_budget.zig");
    _ = @import("cli_test.zig");
    _ = @import("cli_dispatch.zig");
    _ = @import("cli_flags.zig");
    _ = @import("cli_serve.zig");
    _ = @import("downloads.zig");
    _ = @import("engine_dylib.zig");
    _ = @import("launch.zig");
    _ = @import("loop_download.zig");
    _ = @import("main.zig");
    _ = @import("repack.zig");
    _ = @import("request_media.zig");
    _ = @import("sleep_inhibit.zig");
    _ = @import("status.zig");
    _ = @import("vision_queue.zig");
    _ = @import("vision_queue_test.zig");
}
