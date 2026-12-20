//! One threadgroup shares four tokens of Q and K across sixteen state rows (2 rows/SIMD group).
const api = @import("../tensor/api.zig");

pub const specs = @import("msl.zig").gdp_prefill.specs;

pub fn launch(heads: c_int) api.KernelConfig {
    return .{ .grid = .{ heads * 4 * 256, 1, 1 }, .group = .{ 256, 1, 1 } };
}
