//! Zero-MLX FFI stub (`-Dmlx=false`). Emits zero `@extern` symbols.
//! Any accidental call into the legacy MLX layer increments `stub_hits`, latches a diagnostic error,
//! and returns a typed failure sentinel so callers fail cleanly instead of crashing.
const std = @import("std");
const types = @import("../tensor/types.zig");
const error_latch = @import("../tensor/error_latch.zig");

/// Count of calls that unexpectedly reached an unlinked MLX symbol under `-Dmlx=false`.
/// Cooler-only paths and contract tests assert `mlx.stubHits() == 0`.
pub var stub_hits: std.atomic.Value(u64) = .init(0);

pub fn hits() u64 {
    return stub_hits.load(.monotonic);
}

pub fn resetHitsForTest() void {
    stub_hits.store(0, .monotonic);
}

const empty_c_int: [1]c_int = .{0};
const empty_usize: [1]usize = .{0};

pub const untallied = struct {
    pub fn ndim(_: types.Array) callconv(.c) usize {
        return 0;
    }
    pub fn shape(_: types.Array) callconv(.c) [*]const c_int {
        return &empty_c_int;
    }
    pub fn dtype(_: types.Array) callconv(.c) types.DType {
        return .float32;
    }
};

fn failureSentinel(comptime R: type) R {
    return switch (R) {
        void => {},
        c_int => 1,
        bool => false,
        usize => 0,
        [*:0]const u8 => "",
        [*]const c_int => &empty_c_int,
        [*]const usize => &empty_usize,
        else => switch (@typeInfo(R)) {
            .optional => null,
            .@"struct" => .{},
            .@"enum" => @enumFromInt(0),
            else => @compileError("mlx/stub.zig: add failure sentinel for return type " ++ @typeName(R)),
        },
    };
}

/// Stub replacement for `ffi.call` under `-Dmlx=false`: zero `@extern`s.
pub fn call(comptime name: [:0]const u8, comptime F: type, _: std.meta.ArgsTuple(F)) @typeInfo(F).@"fn".return_type.? {
    _ = stub_hits.fetchAdd(1, .monotonic);
    error_latch.latchError("[mlx] built without MLX: " ++ name);
    return failureSentinel(@typeInfo(F).@"fn".return_type.?);
}
