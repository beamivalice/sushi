//! Comptime no-op twin of `src/mlx/bridge.zig` selected under `-Dmlx=false`.
//! Emits zero MLX imports and zero MLX FFI calls; every legacy MLX hook compiles away.
const std = @import("std");
const builtin = @import("builtin");
const io_util = @import("../io_util.zig");
const metal = @import("../metal.zig");
const types = @import("types.zig");
const storage = @import("storage.zig");

const A = types.Array;
const V = types.VectorArray;
const VS = types.VectorString;
const DType = types.DType;
const Tensor = storage.Tensor;
const BoxPool = storage.BoxPool;
const Stats = storage.Stats;
const Error = storage.Error;

pub var calls: std.atomic.Value(u64) = .init(0);
pub var rest_breaks: std.atomic.Value(u64) = .init(0);
pub var rest_swallows: std.atomic.Value(u64) = .init(0);

pub const NameCount = struct { name: []const u8, count: u64 };

var call_names_env: ?bool = null;

pub fn callNamesTraced() bool {
    return io_util.diagEnvOnCached(&call_names_env, "SUSHI_MLX_CALLS_TRACE");
}

pub fn callsByName(_: *std.ArrayList(NameCount), _: std.mem.Allocator) !void {}
pub fn opsByName(_: *std.ArrayList(NameCount), _: std.mem.Allocator) !void {}
pub inline fn noteKernelLaunch(_: []const u8) void {}
pub inline fn noteOp(_: []const u8) void {}
pub inline fn noteWeightLend(comptime _: []const u8, _: bool) void {}

pub const MlxAtRest = struct {
    on: std.atomic.Value(bool) = .init(false),
    active: std.atomic.Value(usize) = .init(0),
    cache: std.atomic.Value(usize) = .init(0),
    peak: std.atomic.Value(usize) = .init(0),
    external: std.atomic.Value(usize) = .init(0),
};

pub var mlx_at_rest: MlxAtRest = .{};

pub inline fn isAtRest(_: *const MlxAtRest) bool {
    return false;
}

pub inline fn restAllocator(_: *MlxAtRest, _: bool, _: *const fn () void) void {}

pub inline fn wakeAllocator(_: *MlxAtRest, _: *const fn () u64) void {}

pub inline fn payOwed(_: *const fn () u64) void {}

pub inline fn owes() bool {
    return false;
}

pub inline fn noteAllocator() void {}

pub inline fn applyWiredPolicy(_: u64) ?usize {
    return null;
}

pub var no_gpu_backend_cache: ?bool = null;

fn testNoGpuEnv() bool {
    const val = std.c.getenv("SUSHI_TEST_NO_GPU") orelse return false;
    return val[0] != 0 and val[0] != '0';
}

pub fn forgetDeviceForTest() void {
    no_gpu_backend_cache = null;
}

pub fn noGpuBackend() bool {
    if (no_gpu_backend_cache == null) {
        no_gpu_backend_cache = !metal.isAvailable() or (builtin.is_test and testNoGpuEnv());
    }
    return no_gpu_backend_cache.?;
}

pub fn workingSetBytes() usize {
    return metal.recommendedMaxWorkingSet();
}

pub inline fn getShape(_: A) []const c_int {
    return &.{};
}

pub inline fn arrayDtype(_: A) DType {
    return .float32;
}

pub inline fn arraySize(_: A) usize {
    return 0;
}

pub inline fn freeArrayRc(_: A) c_int {
    return 0;
}

pub inline fn freeArray(_: A) void {}

pub inline fn setArrayRc(_: *A, _: A) c_int {
    unreachable;
}

pub inline fn evalArrayRc(_: A) c_int {
    unreachable;
}

pub inline fn dropTwin(_: *Tensor) void {}

pub inline fn isDonatable(_: A) Error!bool {
    unreachable;
}

pub inline fn importMlxArray(_: *BoxPool, _: *Stats, _: A, _: []const c_int) Error!*Tensor {
    unreachable;
}

pub inline fn lendsOnce(_: *const Tensor) bool {
    return false;
}

pub inline fn lendTensor(_: *Tensor, _: *Stats, _: *const fn (?*anyopaque) callconv(.c) void) Error!A {
    unreachable;
}

pub inline fn freeVectorArray(_: V) void {}

pub inline fn vectorArrayNewData(_: []const A) V {
    return .{};
}

pub inline fn vectorArraySize(_: V) usize {
    return 0;
}

pub inline fn vectorArrayGet(_: *A, _: V, _: usize) c_int {
    unreachable;
}

pub inline fn asyncEvalSlice(_: []const A) c_int {
    return 0;
}

pub inline fn vectorStringSize(_: VS) usize {
    return 0;
}

pub inline fn vectorStringGet(_: *[*:0]u8, _: VS, _: usize) c_int {
    unreachable;
}

pub inline fn probeMlxTf32() Error!?bool {
    return null;
}
