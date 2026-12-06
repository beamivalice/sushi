//! Acyclic MLX bridge (`-Dmlx=true` only): owns MLX call/rest tallies, MLX-at-rest allocator
//! snapshots & owed queue, zero-copy array import/lend/donation helpers, Metal buffer bridge,
//! and the NAX TF32 probe.
//!
//! Strictly acyclic: imports ONLY `ffi.zig`, `../tensor/{types,storage,error_latch}.zig`,
//! `../metal.zig`, `../io_util.zig`, `../log.zig` — NEVER imports `core.zig`, `route.zig`, or `mlx.zig`!
const std = @import("std");
const builtin = @import("builtin");
const io_util = @import("../io_util.zig");
const log = @import("../log.zig");
const metal = @import("../metal.zig");
const ffi = @import("ffi.zig");
const types = @import("../tensor/types.zig");
const storage = @import("../tensor/storage.zig");
const error_latch = @import("../tensor/error_latch.zig");

const A = types.Array;
const S = types.Stream;
const V = types.VectorArray;
const VS = types.VectorString;
const DType = types.DType;
const Tensor = storage.Tensor;
const Store = storage.Store;
const BoxPool = storage.BoxPool;
const Stats = storage.Stats;
const Error = storage.Error;
const gpa = storage.gpa;

const DeviceHandle = extern struct { ctx: ?*anyopaque = null };
const DeviceInfoHandle = extern struct { ctx: ?*anyopaque = null };

// ── Call & rest tallies ──

/// Calls into mlx-c since the process started, from any thread (the gauge sampler and request threads call MLX
/// beside the inference thread, hence atomic). A call the seam routes to the engine is not one.
pub var calls: std.atomic.Value(u64) = .init(0);

/// Calls that may have changed what MLX holds: every call but a reading of its allocator or of the device.
pub var changes: std.atomic.Value(u64) = .init(0);

/// Calls that reached mlx-c while its allocator was at rest (`engine.hold`): work of a model on MLX done outside its
/// turn, or of a model on the engine that still asks MLX. Zero in a process that keeps its turns.
pub var rest_breaks: std.atomic.Value(u64) = .init(0);

/// Settings of MLX's allocator asked while it was at rest: a model on MLX sets its own inside its turn, and a model on
/// the engine has none to set. A pool clear and cap are owed to MLX's next turn; the rest reach nothing. Zero in a
/// process that keeps its turns.
pub var rest_swallows: std.atomic.Value(u64) = .init(0);

pub const NameCount = struct { name: []const u8, count: u64 };

/// Tallies per entry point, to split a count by kind: in tests, and in a process that traces them.
pub const Tally = struct {
    pub const capacity = 1024;
    /// Counts past a full table land here, so a census reads that it missed some instead of losing them.
    pub const full = "(tally full)";
    names: [capacity][]const u8 = undefined,
    counts: [capacity]u64 = @splat(0),
    used: usize = 0,
    busy: std.atomic.Value(bool) = .init(false),

    pub fn add(self: *Tally, name: []const u8) void {
        while (self.busy.cmpxchgWeak(false, true, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
        defer self.busy.store(false, .release);
        for (self.names[0..self.used], self.counts[0..self.used]) |n, *c| {
            if (std.mem.eql(u8, n, name)) {
                c.* += 1;
                return;
            }
        }
        self.insert(name);
    }

    fn insert(self: *Tally, name: []const u8) void {
        if (self.used >= capacity - 1) {
            for (self.names[0..self.used], self.counts[0..self.used]) |n, *c| if (n.ptr == full.ptr) {
                c.* += 1;
                return;
            };
            self.names[self.used] = full;
            self.counts[self.used] = 1;
            self.used += 1;
            return;
        }
        self.names[self.used] = name;
        self.counts[self.used] = 1;
        self.used += 1;
    }

    /// `prefix ++ name` for a name known only at run time: copied for the process on its first count.
    pub fn addJoined(self: *Tally, comptime prefix: []const u8, name: []const u8) void {
        while (self.busy.cmpxchgWeak(false, true, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
        defer self.busy.store(false, .release);
        for (self.names[0..self.used], self.counts[0..self.used]) |n, *c| {
            if (n.len == prefix.len + name.len and std.mem.startsWith(u8, n, prefix) and std.mem.endsWith(u8, n, name)) {
                c.* += 1;
                return;
            }
        }
        if (self.used >= capacity - 1) return self.insert(full);
        self.insert(std.mem.concat(std.heap.page_allocator, u8, &.{ prefix, name }) catch full);
    }

    pub fn list(self: *Tally, out: *std.ArrayList(NameCount), alloc: std.mem.Allocator) !void {
        while (self.busy.cmpxchgWeak(false, true, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
        defer self.busy.store(false, .release);
        for (self.names[0..self.used], self.counts[0..self.used]) |n, c| try out.append(alloc, .{ .name = n, .count = c });
    }
};

pub var by_name: Tally = .{};
pub var ops_by_name: Tally = .{};

var call_names_env: ?bool = null;

/// `SUSHI_MLX_CALLS_TRACE`: a served process tallies its calls by entry point too, for the request log.
pub fn callNamesTraced() bool {
    return io_util.diagEnvOnCached(&call_names_env, "SUSHI_MLX_CALLS_TRACE");
}

fn readsOnly(comptime name: []const u8) bool {
    const readings = [_][]const u8{
        "mlx_get_active_memory",  "mlx_get_cache_memory",   "mlx_get_peak_memory",            "mlx_get_external_memory",
        "mlx_get_transient_peak", "mlx_metal_is_available", "mlx_version",                    "mlx_string_data",
        "mlx_get_default_device", "mlx_device_info_get",    "mlx_device_info_get_size",       "mlx_device_info_get_string",
        "mlx_device_info_free",   "mlx_device_free",        "mlx_metal_command_buffer_count",
    };
    for (readings) |r| if (std.mem.eql(u8, r, name)) return true;
    return false;
}

pub inline fn tally(comptime name: []const u8) void {
    _ = calls.fetchAdd(1, .monotonic);
    if (mlx_at_rest.on.load(.monotonic)) _ = rest_breaks.fetchAdd(1, .monotonic);
    if (comptime !readsOnly(name)) _ = changes.fetchAdd(1, .monotonic);
    if (comptime builtin.is_test) by_name.add(name) else if (callNamesTraced()) by_name.add(name);
}

/// Tallied C-ABI call into mlx-c (`ffi.call`).
pub inline fn call(comptime name: [:0]const u8, comptime F: type, args: std.meta.ArgsTuple(F)) @typeInfo(F).@"fn".return_type.? {
    tally(name);
    return ffi.call(name, F, args);
}

/// TEST-ONLY: the calls so far, per entry point.
pub fn callsByName(out: *std.ArrayList(NameCount), alloc: std.mem.Allocator) !void {
    try by_name.list(out, alloc);
}

/// TEST-ONLY: the ops the seam sent to MLX so far (`engine.mlx_ops`), per entry point.
pub fn opsByName(out: *std.ArrayList(NameCount), alloc: std.mem.Allocator) !void {
    try ops_by_name.list(out, alloc);
}

/// A custom kernel launched on MLX's side, counted under `kernel <name>`: which of a model's kernels a census reaches.
pub fn noteKernelLaunch(name: []const u8) void {
    if (comptime builtin.is_test) by_name.addJoined("kernel ", name) else if (callNamesTraced()) by_name.addJoined("kernel ", name);
}

/// Counts an op routed to MLX by name.
pub fn noteOp(name: []const u8) void {
    if (comptime builtin.is_test) ops_by_name.add(name);
}

/// Counts a wrapped mapping of the engine's taken on MLX's side under `lend <where>`.
pub inline fn noteWeightLend(comptime where: []const u8, is_mapped: bool) void {
    if (!is_mapped) return;
    if (comptime builtin.is_test) return by_name.add("lend " ++ where);
    const Said = struct {
        // One flag per op name: `where` is comptime, so each caller has its own.
        var once: bool = false;
        const op = where;
    };
    log.debug("[engine] weight lend: {s}\n", .{Said.op});
    if (Said.once) return;
    Said.once = true;
    log.warn("[engine] {s} took a weight the engine wraps onto MLX, which wires and bills it a second time for as long as it uses it; said once an op\n", .{Said.op});
}

// ── MLX's allocator at rest & owed queue ──

/// MLX's allocator as the first hold found it, its pool emptied. Nothing of MLX's is made or freed under a hold, so
/// the readings stay true to the hold's end and the seam answers with them, on any thread, without a call.
pub const MlxAtRest = struct {
    on: std.atomic.Value(bool) = .init(false),
    active: std.atomic.Value(usize) = .init(0),
    cache: std.atomic.Value(usize) = .init(0),
    peak: std.atomic.Value(usize) = .init(0),
    external: std.atomic.Value(usize) = .init(0),
};

pub var mlx_at_rest: MlxAtRest = .{};

pub inline fn isAtRest(r: *const MlxAtRest) bool {
    return r.on.load(.acquire);
}

pub inline fn atRest() ?*MlxAtRest {
    return if (mlx_at_rest.on.load(.acquire)) &mlx_at_rest else null;
}

/// A setting asked of MLX at rest: counted, and nothing else.
pub fn swallowedAtRest(comptime name: []const u8) bool {
    if (atRest() == null) return false;
    _ = rest_swallows.fetchAdd(1, .monotonic);
    if (comptime builtin.is_test) by_name.add("at rest: " ++ name);
    return true;
}

/// MLX work asked for while its allocator is at rest, done when the inference thread next turns to a model on MLX or
/// the last hold ends (`payOwed`): the free of a config of MLX's (a twin, or one a cache shared by both sides
/// evicts), the wired limit a load or an unload moved, and the pool's cap and clear.
pub const owed = struct {
    pub var configs: std.ArrayList(types.MetalKernelConfig) = .empty;
    pub var wired: bool = false;
    pub var cache_limit: ?usize = null;
    pub var clear: bool = false;
};

/// Whether MLX is owed work for its next turn.
pub fn owes() bool {
    return owed.wired or owed.cache_limit != null or owed.clear or owed.configs.items.len != 0;
}

var allocator_read_at: ?u64 = null;
var pool_emptied_at: ?u64 = null;

/// MLX's allocator read into `r`, its pool emptied first when `empty`, unless nothing has changed in MLX since the
/// last time: then what `r` holds is still true and no call is made. A process that never called MLX has nothing
/// there to read.
pub fn readAllocator(r: *MlxAtRest, empty: bool) void {
    const at = changes.load(.monotonic);
    if (allocator_read_at == at and (!empty or pool_emptied_at == at)) return;
    var now: [4]usize = @splat(0);
    if (calls.load(.monotonic) != 0) {
        if (empty) _ = call("mlx_clear_cache", fn () callconv(.c) c_int, .{});
        _ = call("mlx_get_active_memory", fn (*usize) callconv(.c) c_int, .{&now[0]});
        _ = call("mlx_get_cache_memory", fn (*usize) callconv(.c) c_int, .{&now[1]});
        _ = call("mlx_get_peak_memory", fn (*usize) callconv(.c) c_int, .{&now[2]});
        now[2] = @max(now[2], now[0]);
        _ = call("mlx_get_external_memory", fn (*usize) callconv(.c) c_int, .{&now[3]});
    }
    r.active.store(now[0], .monotonic);
    r.cache.store(now[1], .monotonic);
    r.peak.store(now[2], .monotonic);
    r.external.store(now[3], .monotonic);
    allocator_read_at = changes.load(.monotonic);
    if (empty) pool_emptied_at = allocator_read_at;
}

/// MLX's allocator goes to rest (inference thread): settles retired MLX aliases first via `settle_fn`,
/// reads allocator state (emptying pool when `empty`), and sets `r.on = true`.
pub fn restAllocator(r: *MlxAtRest, empty: bool, settle_fn: *const fn () void) void {
    settle_fn();
    readAllocator(r, empty);
    r.on.store(true, .release);
}

/// Wakes MLX's allocator from rest (`r.on = false`) and pays all owed work.
pub fn wakeAllocator(r: *MlxAtRest, mapped_total_fn: *const fn () u64) void {
    r.on.store(false, .release);
    payOwed(mapped_total_fn);
}

/// The end of a process's MLX setup, on the thread that loads: a load that is the engine's and finds MLX as it was
/// left here asks it nothing.
pub fn noteAllocator() void {
    readAllocator(&mlx_at_rest, true);
}

/// Inference thread, MLX's allocator not at rest.
pub fn payOwed(mapped_total_fn: *const fn () u64) void {
    for (owed.configs.items) |twin| _ = call("mlx_fast_metal_kernel_config_free", fn (types.MetalKernelConfig) callconv(.c) c_int, .{twin});
    owed.configs.clearRetainingCapacity();
    if (owed.cache_limit) |limit| {
        owed.cache_limit = null;
        var prev: usize = 0;
        _ = call("mlx_set_cache_limit", fn (*usize, usize) callconv(.c) c_int, .{ &prev, limit });
    }
    if (owed.clear) {
        owed.clear = false;
        _ = call("mlx_clear_cache", fn () callconv(.c) c_int, .{});
    }
    if (!owed.wired) return;
    owed.wired = false;
    _ = applyWiredPolicy(mapped_total_fn());
}

// ── Device facts & wired policy ──

pub const DeviceFacts = struct {
    working_set: usize = 0,
};

var device_facts: DeviceFacts = .{};
var device_known: std.atomic.Value(bool) = .init(false);
pub var no_gpu_backend_cache: ?bool = null;

fn testNoGpuEnv() bool {
    const val = std.c.getenv("SUSHI_TEST_NO_GPU") orelse return false;
    return val[0] != 0 and val[0] != '0';
}

pub fn forgetDeviceForTest() void {
    no_gpu_backend_cache = null;
    device_known.store(false, .release);
}

pub fn noGpuBackend() bool {
    if (no_gpu_backend_cache == null) {
        var avail: bool = false;
        _ = call("mlx_metal_is_available", fn (*bool) callconv(.c) c_int, .{&avail});
        no_gpu_backend_cache = !avail or (builtin.is_test and testNoGpuEnv());
    }
    return no_gpu_backend_cache.?;
}

pub fn deviceFacts() ?*const DeviceFacts {
    if (device_known.load(.acquire)) return &device_facts;
    var dev: DeviceHandle = .{};
    if (call("mlx_get_default_device", fn (*DeviceHandle) callconv(.c) c_int, .{&dev}) != 0) return null;
    defer _ = call("mlx_device_free", fn (DeviceHandle) callconv(.c) c_int, .{dev});
    var info: DeviceInfoHandle = .{};
    defer _ = call("mlx_device_info_free", fn (DeviceInfoHandle) callconv(.c) c_int, .{info});
    if (call("mlx_device_info_get", fn (*DeviceInfoHandle, DeviceHandle) callconv(.c) c_int, .{ &info, dev }) != 0) return null;
    var facts: DeviceFacts = .{};
    if (call("mlx_device_info_get_size", fn (*usize, DeviceInfoHandle, [*:0]const u8) callconv(.c) c_int, .{ &facts.working_set, info, "max_recommended_working_set_size" }) != 0) return null;
    device_facts = facts;
    device_known.store(true, .release);
    return &device_facts;
}

pub fn workingSetBytes() usize {
    return (deviceFacts() orelse return 0).working_set;
}

pub fn applyWiredPolicy(mapped_total: u64) ?usize {
    if (noGpuBackend()) return null;
    if (atRest() != null) {
        owed.wired = true;
        return null;
    }
    const max_rec = workingSetBytes();
    if (max_rec == 0) return null;
    const limit = max_rec -| @as(usize, @intCast(mapped_total));
    var prev: usize = 0;
    if (!swallowedAtRest("mlx_set_wired_limit")) {
        _ = call("mlx_set_wired_limit", fn (*usize, usize) callconv(.c) c_int, .{ &prev, limit });
    }
    return limit;
}

// ── MLX array metadata, zero-copy import, lend, donation, and Metal buffer bridge ──

pub fn getShape(a: A) []const c_int {
    if (a.ctx == null) return &.{};
    const n = call("mlx_array_ndim", fn (A) callconv(.c) usize, .{a});
    if (n == 0) return &.{};
    const ptr = call("mlx_array_shape", fn (A) callconv(.c) [*]const c_int, .{a});
    return ptr[0..n];
}

pub fn arrayDtype(a: A) DType {
    return call("mlx_array_dtype", fn (A) callconv(.c) DType, .{a});
}

pub fn arraySize(a: A) usize {
    return call("mlx_array_size", fn (A) callconv(.c) usize, .{a});
}

pub fn arrayStrides(a: A) [*]const usize {
    return call("mlx_array_strides", fn (A) callconv(.c) [*]const usize, .{a});
}

/// Elements from `arr`'s first to its last, as its strides lay them out.
pub fn span(arr: A) usize {
    const shape = getShape(arr);
    const strides = arrayStrides(arr);
    var last: usize = 0;
    for (shape, 0..) |d, axis| {
        if (d == 0) return 0;
        last += @as(usize, @intCast(d - 1)) * strides[axis];
    }
    return last + 1;
}

pub const MetalBridgeError = metal.Error || error{ MlxError, NotEvaluated, NotRowContiguous };

/// MLX's own Metal buffer for `arr`, bound at the first byte `arr` views; `arr` is evaluated and may be a strided view.
pub fn bufferOf(arr: A) MetalBridgeError!metal.Bound {
    var available = false;
    try error_latch.check(call("_mlx_array_is_available", fn (*bool, A) callconv(.c) c_int, .{ &available, arr }));
    if (!available) return error.NotEvaluated;
    var raw_buf: ?*anyopaque = null;
    var offset: usize = 0;
    try error_latch.check(call("_mlx_array_metal_buffer", fn (*?*anyopaque, *usize, A) callconv(.c) c_int, .{ &raw_buf, &offset, arr }));
    return .{ .buffer = .{ .raw = raw_buf orelse return error.NotEvaluated }, .offset = offset };
}

pub fn freeArrayRc(a: A) c_int {
    if (a.ctx == null) return 0;
    return call("mlx_array_free", fn (A) callconv(.c) c_int, .{a});
}

pub fn freeArray(a: A) void {
    _ = freeArrayRc(a);
}

pub fn setArrayRc(dst: *A, src: A) c_int {
    return call("mlx_array_set", fn (*A, A) callconv(.c) c_int, .{ dst, src });
}

pub fn evalArrayRc(a: A) c_int {
    return call("mlx_array_eval", fn (A) callconv(.c) c_int, .{a});
}

pub fn dropTwin(t: *Tensor) void {
    if (t.twin.ctx != null) {
        _ = freeArrayRc(t.twin);
        t.twin = .{};
    }
}

pub fn isDonatable(a: A) Error!bool {
    var only = false;
    try error_latch.check(call("_mlx_array_is_donatable", fn (*bool, A) callconv(.c) c_int, .{ &only, a }));
    return only;
}

/// Imports an already-validated non-empty MLX array into an engine tensor without copying its Metal buffer.
pub fn importMlxArray(boxes: *BoxPool, stats: *Stats, a: A, dims: []const c_int) Error!*Tensor {
    var available = false;
    try error_latch.check(call("_mlx_array_is_available", fn (*bool, A) callconv(.c) c_int, .{ &available, a }));
    if (!available) try error_latch.check(evalArrayRc(a));
    const ptr: [*]u8 = @constCast(call("mlx_array_data_uint8", fn (A) callconv(.c) ?[*]const u8, .{a}) orelse return error.NotEvaluated);
    var raw_buf_opt: ?*anyopaque = null;
    var at: usize = 0;
    try error_latch.check(call("_mlx_array_metal_buffer", fn (*?*anyopaque, *usize, A) callconv(.c) c_int, .{ &raw_buf_opt, &at, a }));
    const dtype = arrayDtype(a);
    const t = try boxes.box();
    errdefer boxes.unbox(t);
    try t.setShape(dims);
    const strides = arrayStrides(a);
    for (0..t.ndim) |axis| t.strides[axis] = strides[axis];
    t.dtype = dtype;
    t.offset = 0;
    var kept: A = .{};
    errdefer _ = freeArrayRc(kept);
    try error_latch.check(setArrayRc(&kept, a));
    const raw_buf = raw_buf_opt orelse return error.NotEvaluated;
    const store = gpa.create(Store) catch return error.OutOfMemory;
    store.* = .{ .buffer = .{ .raw = raw_buf }, .at = at, .ptr = ptr, .len = span(a) * types.itemSize(dtype), .origin = .{ .mlx = kept } };
    t.store = store;
    stats.imports += 1;
    return t;
}

/// Whether `t` reads the whole of the MLX array `a` as `a` itself does.
pub fn sameLayout(t: *const Tensor, a: A) bool {
    if (t.dtype != arrayDtype(a) or !std.mem.eql(c_int, t.dims(), getShape(a))) return false;
    const strides = arrayStrides(a);
    for (0..t.ndim) |axis| if (t.strides[axis] != strides[axis]) return false;
    return true;
}

/// Whether a lend of `t` is made for one call and freed after it. MLX bills and wires every buffer it wraps for as
/// long as it holds it: a twin kept with a weight would stand, billed and wired twice, until the unload.
pub fn lendsOnce(t: *const Tensor) bool {
    if (!t.live or t.store.origin != .mapped or t.twin.ctx != null) return false;
    // `route.lendOf` adopts a pool copy for sliced or non-contiguous views, so the resulting lend owns `t.twin`.
    if (t.offset != 0 or !t.rowContiguous()) return false;
    if (t.pending != null) {
        const mp = t.store.origin.mapped;
        if (!mp.owned or t.repeats() or t.store.refs != 1) return false;
    }
    return true;
}

/// `t` as an MLX array over the same bytes, for an op on MLX's queue: ours is waited on first. The array is `t`'s
/// and goes with it; MLX holds the bytes until its last reference to the array goes. `t` is row-contiguous at
/// offset 0. A wrapped mapping keeps no such array (`lendsOnce`): the one returned is the caller's to free once MLX
/// has taken it.
pub fn lendTensor(
    t: *Tensor,
    stats: *Stats,
    twin_gone_cb: *const fn (?*anyopaque) callconv(.c) void,
) Error!A {
    if (t.store.origin == .mlx and sameLayout(t, t.store.origin.mlx)) {
        var twin: A = .{};
        errdefer _ = freeArrayRc(twin);
        try error_latch.check(setArrayRc(&twin, t.store.origin.mlx));
        t.twin = twin;
        return twin;
    }
    t.store.refs += 1;
    _ = t.store.lent.fetchAdd(1, .monotonic);
    const arr = call(
        "mlx_array_new_data_managed_payload",
        fn (?*anyopaque, [*]const c_int, c_int, DType, ?*anyopaque, ?*const fn (?*anyopaque) callconv(.c) void) callconv(.c) A,
        .{ t.store.ptr, &t.shape, t.ndim, t.dtype, t.store, twin_gone_cb },
    );
    if (arr.ctx == null) {
        _ = t.store.lent.fetchSub(1, .monotonic);
        t.store.refs -= 1;
        return error.MlxError;
    }
    stats.lends += 1;
    if (t.store.origin == .mapped) {
        stats.mapped_lends += 1;
        return arr;
    }
    t.twin = arr;
    return arr;
}

// ── Vector helpers for mixed-side route paths ──

pub fn freeVectorArray(v: V) void {
    _ = call("mlx_vector_array_free", fn (V) callconv(.c) c_int, .{v});
}

pub fn vectorArrayNewData(items: []const A) V {
    return call("mlx_vector_array_new_data", fn ([*]const A, usize) callconv(.c) V, .{ items.ptr, items.len });
}

pub fn vectorArraySize(v: V) usize {
    return call("mlx_vector_array_size", fn (V) callconv(.c) usize, .{v});
}

pub fn vectorArrayGet(res: *A, v: V, idx: usize) c_int {
    return call("mlx_vector_array_get", fn (*A, V, usize) callconv(.c) c_int, .{ res, v, idx });
}

pub fn asyncEvalSlice(items: []const A) c_int {
    const raw_vec = vectorArrayNewData(items);
    defer freeVectorArray(raw_vec);
    return call("mlx_async_eval", fn (V) callconv(.c) c_int, .{raw_vec});
}

pub fn vectorStringSize(v: VS) usize {
    return call("mlx_vector_string_size", fn (VS) callconv(.c) usize, .{v});
}

pub fn vectorStringGet(res: *[*:0]u8, v: VS, idx: usize) c_int {
    return call("mlx_vector_string_get", fn (*[*:0]u8, VS, usize) callconv(.c) c_int, .{ res, v, idx });
}

// ── NAX TF32 probe ──

/// Whether MLX takes an f32 product on the NAX TF32 tiles, by what a 64x64 product of its own gives:
/// TF32 keeps 10 mantissa bits of an operand, so `1 + 2^-12` multiplies as `1`.
/// Bypasses `mlx.fault` (`past_fault` semantics) via direct `call`.
pub fn probeMlxTf32() Error!?bool {
    const n = 64;
    const values: [n * n]f32 = @splat(1.0 + 1.0 / 4096.0);
    const x = call("mlx_array_new_data", fn (?*const anyopaque, [*]const c_int, c_int, DType) callconv(.c) A, .{ &values, &[_]c_int{ n, n }, 2, .float32 });
    defer freeArray(x);
    const gpu_stream = if (noGpuBackend())
        call("mlx_default_cpu_stream_new", fn () callconv(.c) S, .{})
    else
        call("mlx_default_gpu_stream_new", fn () callconv(.c) S, .{});
    defer _ = call("mlx_stream_free", fn (S) callconv(.c) c_int, .{gpu_stream});
    var squared: A = .{};
    defer freeArray(squared);
    try error_latch.check(call("mlx_matmul", fn (*A, A, A, S) callconv(.c) c_int, .{ &squared, x, x, gpu_stream }));
    try error_latch.check(evalArrayRc(squared));
    const got = call("mlx_array_data_float32", fn (A) callconv(.c) ?[*]const f32, .{squared}) orelse return error.NotEvaluated;
    return got[0] == n;
}
