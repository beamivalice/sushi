//! Trellis compilation unit (`trellis.o`) under `-Dunits=true`.
//!
//! Owns `src/trellis/` (~34k LOC, ~304 kernel/cache/config globals kept unit-private) and exports
//! the C-ABI `sushi_trellis_*` surface for callers (`host.o`, `bento`, `libsushi_engine.dylib`).
//! Inside `trellis.o`, all Cooler tensor/kernel calls go through Cooler's `extern` C-ABI surface.
pub const sushi_unit = .trellis;

const shared_cell = @import("tensor_host").tensor.shared_cell;
const trellis_cells = .{
    @import("side_cache.zig").ints_cell,
    @import("side_cache.zig").hc_sigmoid_cell,
};

fn keepShared() callconv(.c) void {
    shared_cell.keepAll(trellis_cells);
}

comptime {
    shared_cell.validateRegistry(trellis_cells);
    for (trellis_cells) |Cell| {
        _ = &Cell.keep;
    }
    @export(&keepShared, .{ .name = "sushi_trellis_keep_shared", .visibility = .hidden });
    @import("exports.zig").exportAll();
}
