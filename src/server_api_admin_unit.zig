//! HTTP admin/WebUI/diagnostic API handlers compilation unit (`server_api_admin.o`)
//! under `-Dunits=true`.
//!
//! Owns `src/settings_api.zig`, `src/models_api.zig`, `src/pack_state.zig`, `src/webui.zig`
//! (plus `webui_generated`), `src/prefix_cache_admin.zig`, `src/server_admin_handlers.zig`
//! (`/metrics`, `/metrics.json`, `/v1/cache/*`), and startup model discovery helpers.
//! Exports hidden C-ABI `sushi_server_api_admin_*` symbols consumed by `host_http.o` via
//! `src/exe.zig`. Omitted from `libsushi_engine.dylib`.
pub const sushi_unit = .server_api_admin;

const std = @import("std");
pub const std_options: std.Options = .{ .allow_stack_tracing = true };
extern fn sushi_unit_panic(msg_ptr: [*]const u8, msg_len: usize, first_trace_addr: usize, has_addr: bool) callconv(.c) noreturn;
fn unitPanic(msg: []const u8, first_trace_addr: ?usize) noreturn {
    @branchHint(.cold);
    sushi_unit_panic(msg.ptr, msg.len, first_trace_addr orelse @returnAddress(), true);
}
pub const panic = std.debug.FullPanic(unitPanic);

// What `sushi_trellis` and `module_root` read from this unit root.
pub const tensor = @import("tensor.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const server_api_admin_backend = @import("server_api_admin_backend.zig");
pub const server_api_infer_backend = struct {};
pub const host_backend = struct {};
pub const cli_ops_backend = struct {};
pub const mcp_backend = struct {};
pub const text_chat_backend = struct {};
pub const media_backend = struct {};
pub const engram_backend = struct {};
pub const kv_cache_io_backend = struct {};
pub const expert_io_tp_backend = struct {};
pub const engine_backend = struct {};
pub const scheduler_backend = struct {};
pub const model_load_billing_backend = struct {};
pub const trunk_kld_backend = struct {};
pub const arch_registry_test = struct {};

comptime {
    @import("server_api_admin_exports.zig").exportAll();
}
