//! Engram & EngramStore compilation unit (`engram.o`) under `-Dunits=true`.
//!
//! Compiles in parallel with `host.o`, `engine.o`, `cooler.o`, `exl3.o`, per-arch `.o` units,
//! and `bento*.o`. Owns `src/engram.zig` and `src/engram_store.zig` (RowCache, ScaleBuf,
//! ReadPool, PoolCore, BatchPool, Hash, Table, Prefetch, and SSD/mmap small-row offload),
//! exporting hidden C-ABI `sushi_engram_store_*` and `sushi_engram_*` symbols consumed by
//! all other units.
pub const sushi_unit = .engram;

const std = @import("std");
pub const std_options: std.Options = .{ .allow_stack_tracing = true };
extern fn sushi_unit_panic(msg_ptr: [*]const u8, msg_len: usize, first_trace_addr: usize, has_addr: bool) callconv(.c) noreturn;
fn unitPanic(msg: []const u8, first_trace_addr: ?usize) noreturn {
    @branchHint(.cold);
    sushi_unit_panic(msg.ptr, msg.len, first_trace_addr orelse @returnAddress(), true);
}
pub const panic = std.debug.FullPanic(unitPanic);

// What `sushi_trellis` (via `expert_io.zig`) and `module_root` read from this unit root.
pub const tensor = @import("tensor.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const engram_backend = @import("engram_backend.zig");
pub const text_chat_backend = struct {};
pub const kv_cache_io_backend = struct {};
pub const expert_io_tp_backend = struct {};
pub const engine_backend = struct {};
pub const scheduler_backend = struct {};
pub const model_load_billing_backend = struct {};
pub const trunk_kld_backend = struct {};
pub const arch_registry_test = struct {};

comptime {
    @import("engram_exports.zig").exportAll();
    if (@import("build_options").test_seams) {
        _ = &@import("engram.zig").Prefetch.starts_for_test_cell.keep;
        _ = &@import("engram_store_types.zig").test_state_cell.keep;
    }
}
