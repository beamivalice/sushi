//! Raw `@extern` FFI seam for mlx-c (`-Dmlx=true` only).
//! Every MLX C symbol in Sushi enters here (lint rule `mlx-extern`).
const std = @import("std");
const types = @import("../tensor/types.zig");

/// The tally's own reads of an array: not calls of the process it describes.
pub const untallied = struct {
    pub const ndim = @extern(*const fn (types.Array) callconv(.c) usize, .{ .name = "mlx_array_ndim" });
    pub const shape = @extern(*const fn (types.Array) callconv(.c) [*]const c_int, .{ .name = "mlx_array_shape" });
    pub const dtype = @extern(*const fn (types.Array) callconv(.c) types.DType, .{ .name = "mlx_array_dtype" });
};

/// Direct C-ABI call to mlx-c symbol `name`.
pub inline fn call(comptime name: [:0]const u8, comptime F: type, args: std.meta.ArgsTuple(F)) @typeInfo(F).@"fn".return_type.? {
    return @call(.auto, @extern(*const F, .{ .name = name }), args);
}
