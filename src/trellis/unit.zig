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

fn exportTestSlotMarkers() void {
    comptime {
        const dispatch = @import("project_rows_dispatch.zig");
        const kernels = @import("expert_trellis_kernels.zig");
        for ([_]bool{ false, true }) |nax| {
            const H = struct {
                fn marker() callconv(.c) void {
                    @import("std").mem.doNotOptimizeAway(dispatch.columnVariant(nax).slots);
                }
            };
            @export(&H.marker, .{ .name = if (nax) "sushi_trellis_test_column_slots_1" else "sushi_trellis_test_column_slots_0", .visibility = .hidden });
        }
        for ([_]bool{ false, true }) |i8_act| for ([_]bool{ false, true }) |pm| {
            const H = struct {
                fn marker() callconv(.c) void {
                    @import("std").mem.doNotOptimizeAway(kernels.residentGemmVariant(i8_act, pm).slots);
                }
            };
            @export(&H.marker, .{ .name = "sushi_trellis_test_resident_gemm_slots_" ++ (if (i8_act) "1" else "0") ++ (if (pm) "1" else "0"), .visibility = .hidden });
        };
    }
}

comptime {
    shared_cell.validateRegistry(trellis_cells);
    for (trellis_cells) |Cell| {
        _ = &Cell.keep;
    }
    if (@import("build_options").test_seams) {
        _ = &@import("types.zig").test_flags_cell.keep;
        exportTestSlotMarkers();
    }
    @export(&keepShared, .{ .name = "sushi_trellis_keep_shared", .visibility = .hidden });
    @import("exports.zig").exportAll();
}
