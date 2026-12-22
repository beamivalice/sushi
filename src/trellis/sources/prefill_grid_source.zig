//! Pure Metal source template for `prefill_grid.zig`. Zero `tensor_host` imports.
const std = @import("std");
const src_f16 = @import("kernels_source_f16.zig");

fn replace(comptime source: []const u8, comptime old: []const u8, comptime value: []const u8) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    const at = comptime std.mem.indexOf(u8, source, old).?;
    return source[0..at] ++ value ++ source[at + old.len ..] ++ "";
}

pub const SOURCE = replace(
    replace(src_f16.GEMM_NAX_SOURCE, "const bool grid_yx = (WIN >= 65536);", "const bool grid_yx = true;"),
    "const uint max_win = uint(WIN & 65535);",
    "const uint max_win = uint(WIN);",
);
