//! Host CLI/REPL/bench/launch/downloads/web_tools/repack compilation unit (`host_cli_ops.o`)
//! under `-Dunits=true`.
//!
//! Compiles in parallel with `host_http.o`, `mcp.o`, `server_api.o`, `engine.o`, `text_chat.o`,
//! `engram.o`, `media.o`, `cooler.o`, `trellis.o`, per-arch `.o` units, and `bento*.o`.
//! Strictly ZERO `std.http.Client` / `std.crypto.tls` (all outbound HTTP routes through
//! `host_http_call` into `host_http.o`), and omitted from `libsushi_engine.dylib`.
pub const sushi_unit = .host_cli_ops;

const std = @import("std");
pub const std_options: std.Options = .{ .allow_stack_tracing = true };
extern fn sushi_unit_panic(msg_ptr: [*]const u8, msg_len: usize, first_trace_addr: usize, has_addr: bool) callconv(.c) noreturn;
fn unitPanic(msg: []const u8, first_trace_addr: ?usize) noreturn {
    @branchHint(.cold);
    sushi_unit_panic(msg.ptr, msg.len, first_trace_addr orelse @returnAddress(), true);
}
pub const panic = std.debug.FullPanic(unitPanic);

pub const tensor = @import("tensor.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const cli_ops_backend = @import("cli_ops_backend.zig");
pub const host_backend = struct {};
pub const mcp_backend = struct {};
pub const server_api_infer_backend = struct {};
pub const server_api_admin_backend = struct {};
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
    @import("cli_ops_exports.zig").exportAll();
}
