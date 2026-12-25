//! Media, Vision, and VisionQueue compilation unit (`media.o`) under `-Dunits=true`.
//!
//! Compiles in parallel with `host.o`, `engine.o`, `engram.o`, `cooler.o`, `exl3.o`,
//! per-arch `.o` units, and `bento*.o`. Owns `src/request_media.zig`, `src/vision.zig`,
//! `src/vision_queue.zig`, and `src/vision_common.zig`, exporting hidden C-ABI
//! `sushi_media_*` symbols consumed by `host.o` and `engine.o` (`webp.o` links once at root).
pub const sushi_unit = .media;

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
pub const media_backend = @import("media_backend.zig");
pub const text_chat_backend = struct {};
pub const engram_backend = struct {};
pub const kv_cache_io_backend = struct {};
pub const expert_io_tp_backend = struct {};
pub const engine_backend = struct {};
pub const scheduler_backend = struct {};
pub const model_load_billing_backend = struct {};
pub const trunk_kld_backend = struct {};
pub const arch_registry_test = struct {};

const shared_cell = @import("shared_cell.zig");
const media_state = @import("media_state.zig");

const media_cells = .{
    media_state.state_cell,
};

fn keepShared() callconv(.c) void {
    shared_cell.keepAll(media_cells);
}

comptime {
    shared_cell.validateRegistry(media_cells);
    for (media_cells) |Cell| {
        _ = &Cell.keep;
    }
    @export(&keepShared, .{ .name = "sushi_media_keep_shared", .visibility = .hidden });
    @import("media_exports.zig").exportAll();
}
