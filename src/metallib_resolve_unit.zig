//! Precompiled `sushi_metallib_resolve` object unit for `-Dunits=true`.
//!
//! Compiles in parallel with `host.o`, `engine.o`, `cooler.o`, `trellis.o`, per-arch `.o`, and
//! `bento.o`, and stays cached across edits outside shader catalogs so `sushi`, `bento`, and
//! `libsushi_engine.dylib` final link steps avoid recompiling `metallib_catalog.zig`.
pub const sushi_unit = .metallib_resolve;

const std = @import("std");
pub const std_options: std.Options = .{ .allow_stack_tracing = true };
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");

/// Single shared panic/stack-trace implementation for all `-Dunits` compile units so every unit
/// keeps `std_options.allow_stack_tracing = true` without duplicating `std.debug.Dwarf` (~113 KiB
/// of `__text`) into 29 separate `.o` files.
fn sushiUnitPanic(msg_ptr: [*]const u8, msg_len: usize, first_trace_addr: usize, has_addr: bool) callconv(.c) noreturn {
    @branchHint(.cold);
    std.debug.defaultPanic(msg_ptr[0..msg_len], if (has_addr) first_trace_addr else null);
}

comptime {
    @export(&sushiUnitPanic, .{ .name = "sushi_unit_panic", .visibility = .hidden });
    @import("metallib_resolve_root.zig").exportAlways();
}
