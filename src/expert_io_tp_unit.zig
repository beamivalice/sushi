//! Independent compile unit root for `expert_io_tp.o` (expert I/O, store, plan, streaming,
//! and Cooler-native JACCL TB5 RDMA Tensor Parallel runtime).
pub const sushi_unit = .expert_io_tp;
pub const tensor = @import("tensor.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const cooler_backend = struct {};
pub const trellis_backend = struct {};
pub const kv_cache_io_backend = struct {};
pub const text_chat_backend = struct {};
pub const expert_io_tp_backend = @import("expert_io_tp_backend.zig");
pub const engine_backend = struct {};
pub const scheduler_backend = struct {};
pub const model_load_billing_backend = struct {};
pub const trunk_kld_backend = struct {};
pub const engram_backend = struct {};
pub const media_backend = struct {};
pub const server_api_infer_backend = struct {};
pub const server_api_admin_backend = struct {};
pub const host_backend = struct {};
pub const cli_ops_backend = struct {};
pub const mcp_backend = struct {};
pub const arch_registry_test = struct {};

const shared_cell = @import("shared_cell.zig");
const cells = @import("expert_io_tp_cells.zig");
const exports = @import("expert_io_tp_exports.zig");

fn keepShared() callconv(.c) void {
    shared_cell.keepAll(cells.cells);
}

comptime {
    shared_cell.validateRegistry(cells.cells);
    for (cells.cells) |Cell| {
        _ = &Cell.keep;
    }
    @export(&keepShared, .{ .name = "sushi_expert_io_tp_keep_shared", .visibility = .hidden });
    exports.exportAll();
}
