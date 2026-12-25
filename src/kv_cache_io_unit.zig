//! KV cache / prefix cache / SSD disk tier / KV offload compilation unit (`kv_cache_io.o`)
//! under `-Dunits=true`.
//!
//! Compiles in parallel with `shared_cells.o`, `cooler.o`, `trellis.o`, `engram.o`, `media.o`,
//! `expert_io_tp.o`, per-arch `.o` units, `engine` / `server_api_{infer,admin}.o`, `host*.o`, and `bento*.o`.
//! Owns all 21 KV/prefix/SSD/offload implementation files plus the 8 `.kv_cache_io` shared cells.
pub const sushi_unit = .kv_cache_io;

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
pub const kv_cache_io_backend = @import("kv_cache_io_backend.zig");
pub const text_chat_backend = struct {};
pub const engram_backend = struct {};
pub const engine_backend = struct {};
pub const scheduler_backend = struct {};
pub const model_load_billing_backend = struct {};
pub const trunk_kld_backend = struct {};
pub const media_backend = struct {};
pub const server_api_infer_backend = struct {};
pub const server_api_admin_backend = struct {};
pub const expert_io_tp_backend = struct {};
pub const host_backend = struct {};
pub const cli_ops_backend = struct {};
pub const mcp_backend = struct {};
pub const arch_registry_test = struct {};

const shared_cell = @import("shared_cell.zig");
const kv_cells = @import("kv_cache_io_cells.zig");

fn keepShared() callconv(.c) void {
    shared_cell.keepAll(kv_cells.cells);
}

comptime {
    shared_cell.validateRegistry(kv_cells.cells);
    for (kv_cells.cells) |Cell| {
        _ = &Cell.keep;
    }
    @export(&keepShared, .{ .name = "sushi_kv_cache_io_keep_shared", .visibility = .hidden });
    @import("kv_cache_io_exports.zig").exportAll();
}
