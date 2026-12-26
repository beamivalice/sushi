//! Native Sushi Cooler tensor API: zero-`mlx.zig`-import surface over `src/tensor/`
//! (`core`, `ops`, `kernel`, `stock`, `quantized`, `gather_mm`, `sort`, `dtype_rule`, `route`)
//! for Cooler architectures (`dsv41`, `qwen4`, `mistral5`).
//!
//! Eliminates the `mlx.zig` impersonation seam (no `mlx_vector_string`, no heap-allocated
//! `mlx_vector_array` wrappers, no `mlx_fast_metal_kernel_*` C FFI indirection, no global
//! `engine.active` intercept flags) while keeping nominal handle compatibility (`Arr`, `Stream`,
//! `Dtype`) with shared runtime boundaries (`trunk.zig`, `model_weights.zig`, `exl3/`, `kv_cache.zig`).
const std = @import("std");
const build_options = @import("build_options");
const metal = @import("../metal.zig");
const core = @import("core.zig");
const dtype_rule = @import("dtype_rule.zig");
const gather_mm = @import("gather_mm.zig");
const kernel = @import("kernel.zig");
const ops = @import("ops.zig");
const quantized = @import("quantized.zig");
const route = @import("route.zig");
const split = @import("../unit_split.zig");
const cooler_call = @import("../cooler_call.zig");
const sorting = @import("sort.zig");
const stock = @import("stock.zig");
const types = @import("types.zig");

const gpa = std.heap.c_allocator;

// ── Core types (shared leaf `src/tensor/types.zig`, zero `mlx.zig` import) ───────────────────────

pub const Arr = types.Array;
pub const Stream = types.Stream;
pub const Dtype = types.Dtype;
pub const Tensor = core.Tensor;
pub const Error = core.Error;
pub const LaunchError = kernel.LaunchError;
pub const Kernel = *kernel.Def;
pub const KernelConfig = kernel.Config;
pub const TemplateValue = kernel.TemplateValue;
pub const QuantMode = quantized.Mode;
pub const SharedEvent = metal.SharedEvent;
pub const SharedEventListener = metal.SharedEventListener;
pub const WaitOutcome = metal.WaitOutcome;
pub const ExternalEventAbort = core.ExternalEventAbort;
pub const OffloadRegistration = core.OffloadRegistration;
pub const ExternalSlab = core.ExternalSlab;
pub const MappedRelease = core.MappedRelease;

/// Direct Cooler engine surface (stream, scope, arena/pool/budget, matmul/host helpers).
pub const engine = route;
pub const core_mod = core;
pub const ops_mod = ops;
pub const kernel_mod = kernel;

pub const none: Arr = .{ .ctx = null };

// ── Device & stream helpers ──────────────────────────────────────────────────────────────────────

fn testNoGpuEnv() bool {
    const v = std.c.getenv("SUSHI_TEST_NO_GPU") orelse return false;
    return v[0] != 0 and v[0] != '0';
}

/// True when Metal GPU is unavailable (or disabled in tests via `SUSHI_TEST_NO_GPU`).
pub fn noGpuBackend() bool {
    if (build_options.test_seams and testNoGpuEnv()) return true;
    _ = metal.device() catch return true;
    return false;
}

/// Skips the test when Metal GPU is unavailable (native equivalent of `mlx.requireGpu`).
pub fn requireGpu() !void {
    if (noGpuBackend()) return error.SkipZigTest;
}

/// A non-Cooler sentinel stream for unit tests exercising non-GPU codepaths (`!streamIsGpu(s)`).
pub fn nonGpuStream() Stream {
    return .{ .ctx = null };
}

/// The Cooler Metal GPU stream.
pub fn stream() Stream {
    return core.stream();
}

/// True when `s` is the Cooler Metal GPU stream.
pub fn isStream(s: Stream) bool {
    return core.isStream(s);
}

/// On Cooler-only architectures, the GPU stream is exclusively the Cooler Metal stream.
pub fn streamIsGpu(s: Stream) bool {
    return core.isStream(s);
}

/// Enters the Cooler engine scope for stream `s`.
pub fn enter(s: Stream) route.Scope {
    return route.enter(s);
}

/// Waits for all submitted Cooler Metal GPU work to complete.
pub fn synchronize(_: Stream) Error!void {
    return core.sync();
}

// ── External shared-event sync & slab pool (KvOffload, strictly MLX-free) ────────────────────────

pub fn newSharedEvent() Error!SharedEvent {
    return core.newSharedEvent();
}

pub fn maxBufferLength() Error!usize {
    return core.maxBufferLength();
}

pub fn setKvOffloadActive(active: bool) void {
    core.setKvOffloadActive(active);
}

pub fn isKvOffloadActive() bool {
    return core.isKvOffloadActive();
}

pub fn setExternalEventAbort(cfg: ?ExternalEventAbort) void {
    core.setExternalEventAbort(cfg);
}

pub fn encodeExternalSignal(ev: SharedEvent, val: u64) Error!void {
    return core.encodeExternalSignal(ev, val);
}

pub fn flushEncoderAndWaitEvent(ev: SharedEvent, val: u64) Error!void {
    return core.flushEncoderAndWaitEvent(ev, val);
}

pub fn waitExternalEvent(ev: SharedEvent, val: u64) Error!void {
    return core.waitExternalEvent(ev, val);
}

pub fn allocExternalSlab(len: usize) Error!*ExternalSlab {
    return core.allocExternalSlab(len);
}

pub fn freeExternalSlab(slab: *ExternalSlab) void {
    core.freeExternalSlab(slab);
}

/// Batch free without per-slab sync; pair with one `synchronize` after the batch.
pub fn freeExternalSlabNoSync(slab: *ExternalSlab) void {
    core.freeExternalSlabNoSync(slab);
}

pub fn externalSlabTotal() u64 {
    return core.externalSlabTotal();
}

pub fn wrapExternalSlab(slab: *ExternalSlab, offset: usize, dims: []const c_int, dt: Dtype) Error!Arr {
    const t = try core.wrapExternalSlabTensor(slab, offset, dt, dims);
    return core.handle(t);
}

pub fn wrapMapped(ptr: [*]u8, dims: []const c_int, dt: Dtype, payload: ?*anyopaque, release_fn: MappedRelease) Error!Arr {
    const t = try core.wrapMapped(ptr, dt, dims, payload, release_fn);
    return core.handle(t);
}

pub fn wrapOwned(ptr: [*]u8, dims: []const c_int, dt: Dtype, payload: ?*anyopaque, release_fn: MappedRelease) Error!Arr {
    const t = try core.wrapOwned(ptr, dt, dims, payload, release_fn);
    return core.handle(t);
}

/// Checks a C status code returned by a shared boundary helper (e.g. `engine.matmulGrouped`).
pub fn check(status: c_int) !void {
    if (status != 0) return error.TensorError;
}

// ── Array lifecycle & metadata ───────────────────────────────────────────────────────────────────

pub fn empty() Arr {
    return .{ .ctx = null };
}

pub fn isOurs(a: Arr) bool {
    return core.isOurs(a);
}

/// Releases one reference to `a`. Handles null and non-Cooler boundary arrays safely.
pub fn free(a: Arr) void {
    if (a.ctx == null) return;
    if (core.isOurs(a)) {
        core.release(core.of(a));
    } else {
        _ = route.mlx_array_free(a);
    }
}

/// Returns a new owned handle sharing `src`'s backing tensor (importing if `src` crossed from MLX).
pub fn retain(src: Arr) Error!Arr {
    const t = try core.take(src);
    return core.handle(t);
}

/// Replaces `dst.*` with a retained handle on `src`, releasing the previous value of `dst.*`.
pub fn set(dst: *Arr, src: Arr) Error!void {
    const next = try retain(src);
    free(dst.*);
    dst.* = next;
}

pub fn getShape(a: Arr) []const c_int {
    return route.arrayShape(a);
}

pub fn ndim(a: Arr) usize {
    return route.arrayShape(a).len;
}

pub fn dtype(a: Arr) Dtype {
    return route.arrayDtype(a);
}

pub fn size(a: Arr) usize {
    return route.arraySize(a);
}

pub fn itemsize(a: Arr) usize {
    if (a.ctx == null) return 0;
    return core.itemSize(route.arrayDtype(a));
}

pub fn isAvailable(a: Arr) bool {
    if (a.ctx == null or !core.isOurs(a)) return false;
    const t = core.of(a);
    return t.pending == null and core.settled(t);
}

// ── Host creation, evaluation & readback ─────────────────────────────────────────────────────────

/// Creates a Cooler tensor copied from host memory without touching global `engine.active` flags.
pub fn newData(host_ptr: ?*const anyopaque, dims: []const c_int, dt: Dtype) Error!Arr {
    if (dims.len > core.max_dims) return error.TensorShape;
    var count: usize = core.itemSize(dt);
    for (dims) |d| {
        if (d < 0) return error.TensorShape;
        count = std.math.mul(usize, count, @intCast(d)) catch return error.TensorShape;
    }
    const bytes: []const u8 = if (count == 0) &.{} else blk: {
        const ptr = host_ptr orelse return error.TensorNull;
        break :blk @as([*]const u8, @ptrCast(ptr))[0..count];
    };
    const t = try core.fromHost(bytes, dt, dims);
    return core.handle(t);
}

pub fn newInt(val: c_int) Error!Arr {
    const v = val;
    const t = try core.fromHost(std.mem.asBytes(&v), .int32, &.{});
    return core.handle(t);
}

pub fn newFloat(val: f32) Error!Arr {
    const v = val;
    const t = try core.fromHost(std.mem.asBytes(&v), .float32, &.{});
    return core.handle(t);
}

pub fn newBool(val: bool) Error!Arr {
    const v = val;
    const t = try core.fromHost(std.mem.asBytes(&v), .bool_, &.{});
    return core.handle(t);
}

/// Evaluates `a` and syncs until its bytes are readable on the host.
pub fn eval(a: Arr) Error!void {
    if (a.ctx == null) return error.TensorNull;
    if (!core.isOurs(a)) return core.refusing("a non-Cooler array passed to tensor/api.eval", error.TensorUnsupported);
    const t = try core.ready(a);
    _ = core.hostRead(t) catch |e| switch (e) {
        error.NotRowContiguous => try core.sync(),
        else => return e,
    };
    try core.evalPoint();
}

/// Evaluates a slice of Cooler tensors and syncs once (no heap-allocated vector wrapper).
pub fn evalAll(items: []const Arr) Error!void {
    for (items) |a| {
        if (a.ctx == null) continue;
        if (!core.isOurs(a)) return core.refusing("a non-Cooler array passed to tensor/api.evalAll", error.TensorUnsupported);
        _ = try core.ready(a);
    }
    try core.sync();
    try core.evalPoint();
}

/// Settles pending slice updates on `items` and submits encoded GPU work without waiting.
pub fn asyncEval(items: []const Arr) Error!void {
    for (items) |a| {
        if (a.ctx == null) continue;
        if (!core.isOurs(a)) return core.refusing("a non-Cooler array passed to tensor/api.asyncEval", error.TensorUnsupported);
        _ = try core.ready(a);
    }
    try core.submit();
}

pub const DispatchGateResult = core.DispatchGateResult;

pub fn beginDispatchGate(args: Arr, base_offset: usize, full: []u32, max_slots: u32) Error!bool {
    const t = try core.ready(args);
    return core.beginDispatchGate(t, base_offset, full, max_slots);
}

pub fn endDispatchGate() DispatchGateResult {
    return core.endDispatchGate();
}

pub fn beginNoKick() Error!void {
    return core.beginNoKick();
}

pub fn endNoKick() void {
    core.endNoKick();
}

pub fn writeSharedWords(dst: Arr, word_offset: usize, src: []const u32) Error!void {
    const t = try core.ready(dst);
    return core.writeSharedWords(t, word_offset, src);
}

/// Host readback as typed slice over `a`'s contiguous buffer (syncs first if needed).
pub fn data(comptime T: type, a: Arr) Error![]const T {
    if (a.ctx == null) return error.TensorNull;
    if (!core.isOurs(a)) return core.refusing("a non-Cooler array passed to tensor/api.data", error.TensorUnsupported);
    const t = try core.ready(a);
    const bytes = try core.readBytes(t);
    if (bytes.len == 0) return &.{};
    if (@sizeOf(T) == 0 or bytes.len % @sizeOf(T) != 0) {
        return core.refusing("host readback element size does not divide tensor byte length", error.TensorDtype);
    }
    if (@intFromPtr(bytes.ptr) % @alignOf(T) != 0) {
        return core.refusing("host readback tensor offset is not aligned to target element type", error.TensorDtype);
    }
    const ptr: [*]const T = @ptrCast(@alignCast(bytes.ptr));
    return ptr[0 .. bytes.len / @sizeOf(T)];
}

/// `a`'s bytes as `T` for a readback that steers no shape (safe in dry recordings).
pub fn hostResult(comptime T: type, a: Arr, below: ?u32) ![]const T {
    return route.hostResult(T, a, below);
}

// ── Native Cooler tensor ops ─────────────────────────────────────────────────────────────────────

pub fn zeros(shape: []const c_int, dt: Dtype) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_zeros", @TypeOf(zeros), .{ shape, dt });
    const t = try ops.zeros(shape, dt);
    return core.handle(t);
}

pub fn zerosOnGpu(shape: []const c_int, dt: Dtype) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_zerosOnGpu", @TypeOf(zerosOnGpu), .{ shape, dt });
    const t = try ops.zerosOnGpu(shape, dt);
    return core.handle(t);
}

pub fn arange(start: f64, stop: f64, step: f64, dt: Dtype) anyerror!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_arange", @TypeOf(arange), .{ start, stop, step, dt });
    const t = try ops.arange(start, stop, step, dt);
    return core.handle(t);
}

pub fn astype(a: Arr, dt: Dtype) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_astype", @TypeOf(astype), .{ a, dt });
    const x = try core.take(a);
    defer core.release(x);
    return core.handle(try ops.astype(x, dt));
}

pub fn reshape(a: Arr, shape: []const c_int) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_reshape", @TypeOf(reshape), .{ a, shape });
    const x = try core.take(a);
    defer core.release(x);
    return core.handle(try ops.reshape(x, shape));
}

pub fn slice(a: Arr, start: []const c_int, stop: []const c_int, step: []const c_int) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_slice", @TypeOf(slice), .{ a, start, stop, step });
    const x = try core.take(a);
    defer core.release(x);
    return core.handle(try ops.slice(x, start, stop, step));
}

/// Shares `a`'s tensor handle (same semantics as `mlx_copy`).
pub fn copy(a: Arr) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_copy", @TypeOf(copy), .{a});
    return retain(a);
}

/// Allocates a fresh row-contiguous buffer with a copy of `a`'s values.
pub fn copyOwned(a: Arr) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_copyOwned", @TypeOf(copyOwned), .{a});
    const x = try core.take(a);
    defer core.release(x);
    return core.handle(try ops.contiguousCopy(x));
}

/// Copies `src` into pre-allocated Cooler tensor `dst` (same shape) in place on the GPU.
pub fn copyInto(dst: Arr, src: Arr) Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_copyInto", @TypeOf(copyInto), .{ dst, src });
    if (!core.isOurs(dst)) return core.refusing("copyInto destination is not engine-owned", error.TensorUnsupported);
    const td = try core.ready(dst);
    const ts = try core.take(src);
    defer core.release(ts);
    try ops.settle(ts);
    if (td.ndim != ts.ndim or td.size() != ts.size()) return error.TensorShape;
    try ops.copyInto(td, ts);
}

pub fn contiguous(a: Arr) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_contiguous", @TypeOf(contiguous), .{a});
    const x = try core.take(a);
    defer core.release(x);
    return core.handle(try ops.contiguous(x));
}

pub fn argmaxAxis(a: Arr, axis: c_int, keepdims: bool) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_argmaxAxis", @TypeOf(argmaxAxis), .{ a, axis, keepdims });
    const x = try core.take(a);
    defer core.release(x);
    return core.handle(try ops.argmax(x, axis, keepdims));
}

pub fn maxAxis(a: Arr, axis: c_int, keepdims: bool) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_maxAxis", @TypeOf(maxAxis), .{ a, axis, keepdims });
    const x = try core.take(a);
    defer core.release(x);
    return core.handle(try ops.reduce(.max, x, axis, keepdims));
}

pub fn sumAxis(a: Arr, axis: c_int, keepdims: bool) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_sumAxis", @TypeOf(sumAxis), .{ a, axis, keepdims });
    const x = try core.take(a);
    defer core.release(x);
    const t = try dtype_rule.as(x, dtype_rule.sumOf(x.dtype));
    defer core.release(t);
    return core.handle(try ops.reduce(.sum, t, axis, keepdims));
}

pub fn concat(parts: []const Arr, axis: c_int) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_concat", @TypeOf(concat), .{ parts, axis });
    if (parts.len == 0) return error.TensorShape;
    var stack_buf: [32]*Tensor = undefined;
    const buf = if (parts.len <= stack_buf.len) stack_buf[0..parts.len] else try gpa.alloc(*Tensor, parts.len);
    defer if (parts.len > stack_buf.len) gpa.free(buf);
    var taken: usize = 0;
    defer for (buf[0..taken]) |t| core.release(t);
    for (parts) |a| {
        buf[taken] = try core.take(a);
        taken += 1;
    }
    return core.handle(try ops.concatenate(buf[0..taken], axis));
}

pub fn argsortAxis(a: Arr, axis: c_int) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_argsortAxis", @TypeOf(argsortAxis), .{ a, axis });
    const x = try core.take(a);
    defer core.release(x);
    return core.handle(try sorting.sort(x, axis, true));
}

pub fn argpartitionAxis(a: Arr, kth: c_int, axis: c_int) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_argpartitionAxis", @TypeOf(argpartitionAxis), .{ a, kth, axis });
    const x = try core.take(a);
    defer core.release(x);
    const at = if (axis < 0) axis + @as(c_int, x.ndim) else axis;
    if (at < 0 or at >= x.ndim) return error.TensorShape;
    const k = if (kth < 0) kth + x.shape[@intCast(at)] else kth;
    if (k < 0 or k >= x.shape[@intCast(at)]) return error.TensorShape;
    return core.handle(try sorting.sort(x, at, true));
}

pub fn takeAlongAxis(a: Arr, indices: Arr, axis: c_int) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_takeAlongAxis", @TypeOf(takeAlongAxis), .{ a, indices, axis });
    const x = try core.take(a);
    defer core.release(x);
    const idx = try core.take(indices);
    defer core.release(idx);
    return core.handle(try ops.takeAlong(x, idx, axis));
}

pub fn putAlongAxis(a: Arr, indices: Arr, values: Arr, axis: c_int) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_putAlongAxis", @TypeOf(putAlongAxis), .{ a, indices, values, axis });
    const x = try core.take(a);
    defer core.release(x);
    const idx = try core.take(indices);
    defer core.release(idx);
    const v = try core.take(values);
    defer core.release(v);
    return core.handle(try ops.putAlong(x, idx, v, axis));
}

pub fn where(cond: Arr, a: Arr, b: Arr) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_where", @TypeOf(where), .{ cond, a, b });
    const c = try core.take(cond);
    defer core.release(c);
    const x = try core.take(a);
    defer core.release(x);
    const y = try core.take(b);
    defer core.release(y);
    return core.handle(try ops.where(c, x, y));
}

fn floorDivideOf(x: *Tensor, y: *Tensor) Error!*Tensor {
    return switch (x.dtype) {
        .uint8, .uint16, .uint32, .uint64 => ops.binary(.divide, x, y),
        .int8, .int16, .int32, .int64 => ops.binary(.floor_divide, x, y),
        .float32, .float16, .bfloat16 => {
            const q = try ops.binary(.divide, x, y);
            defer core.release(q);
            return ops.unary(.floor, q);
        },
        else => core.refusing("floor_divide of a dtype other than an integer or a float", error.TensorDtype),
    };
}

fn binaryOf(comptime op: ops.Binary, x: *Tensor, y: *Tensor) Error!*Tensor {
    const promoted = ops.promoteTypes(x.dtype, y.dtype);
    const to: Dtype = switch (op) {
        .divide, .logaddexp => switch (promoted) {
            .float16, .bfloat16, .float32, .float64 => promoted,
            else => .float32,
        },
        .logical_and, .logical_or => .bool_,
        else => promoted,
    };
    if (x.dtype == to and y.dtype == to) return if (op == .floor_divide) floorDivideOf(x, y) else ops.binary(op, x, y);
    const cx = try ops.astype(x, to);
    defer core.release(cx);
    const cy = try ops.astype(y, to);
    defer core.release(cy);
    return binaryOf(op, cx, cy);
}

pub fn binaryRuntime(op: ops.Binary, a: Arr, b: Arr) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_binaryRuntime", @TypeOf(binaryRuntime), .{ op, a, b });
    const x = try core.take(a);
    defer core.release(x);
    const y = try core.take(b);
    defer core.release(y);
    return switch (op) {
        inline else => |tag| core.handle(try binaryOf(tag, x, y)),
    };
}

pub fn binary(comptime op: ops.Binary, a: Arr, b: Arr) Error!Arr {
    if (comptime split.call_cooler_extern) return binaryRuntime(op, a, b);
    const x = try core.take(a);
    defer core.release(x);
    const y = try core.take(b);
    defer core.release(y);
    return core.handle(try binaryOf(op, x, y));
}

fn unaryOf(comptime op: ops.Unary, x: *Tensor) Error!*Tensor {
    switch (op) {
        .exp, .log, .sigmoid, .sqrt, .rsqrt, .erf, .tanh, .cos, .sin, .log1p => {
            const t = try dtype_rule.as(x, dtype_rule.atLeastFloat(x.dtype));
            defer core.release(t);
            return ops.unary(op, t);
        },
        .negative => if (x.dtype == .bool_) return core.refusing("negative of a bool, which MLX refuses", error.TensorDtype),
        .abs, .floor, .square, .sign, .round => {},
    }
    return ops.unary(op, x);
}

pub fn unaryRuntime(op: ops.Unary, a: Arr) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_unaryRuntime", @TypeOf(unaryRuntime), .{ op, a });
    const x = try core.take(a);
    defer core.release(x);
    return switch (op) {
        inline else => |tag| core.handle(try unaryOf(tag, x)),
    };
}

pub fn unary(comptime op: ops.Unary, a: Arr) Error!Arr {
    if (comptime split.call_cooler_extern) return unaryRuntime(op, a);
    const x = try core.take(a);
    defer core.release(x);
    return core.handle(try unaryOf(op, x));
}

pub fn fastRope(x: Arr, dims: c_int, traditional: bool, base: ?f32, scale: f32, offset: c_int, freqs: Arr) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_fastRope", @TypeOf(fastRope), .{ x, dims, traditional, base, scale, offset, freqs });
    if ((freqs.ctx != null) == (base != null)) {
        return core.refusing("one of base and freqs, never both or neither", error.TensorUnsupported);
    }
    if (dims <= 0) return error.TensorShape;
    const tx = try core.take(x);
    defer core.release(tx);
    const off_val = offset;
    const to = try core.fromHost(std.mem.asBytes(&off_val), .int32, &.{});
    defer core.release(to);
    const tf: ?*Tensor = if (freqs.ctx != null) try core.take(freqs) else null;
    defer if (tf) |f| core.release(f);
    return core.handle(try stock.rope(tx, @intCast(dims), traditional, base orelse 1.0, scale, to, tf));
}

pub fn gatherMm(a: Arr, b: Arr, lhs_indices: Arr, rhs_indices: Arr, sorted_indices: bool) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_gatherMm", @TypeOf(gatherMm), .{ a, b, lhs_indices, rhs_indices, sorted_indices });
    const ta = try core.take(a);
    defer core.release(ta);
    const tb = try core.take(b);
    defer core.release(tb);
    const tl: ?*Tensor = if (lhs_indices.ctx != null) try core.take(lhs_indices) else null;
    defer if (tl) |l| core.release(l);
    const tr: ?*Tensor = if (rhs_indices.ctx != null) try core.take(rhs_indices) else null;
    defer if (tr) |r| core.release(r);
    return core.handle(try gather_mm.gatherMm(ta, tb, tl, tr, sorted_indices));
}

pub fn quantizedMatmul(
    x: Arr,
    w: Arr,
    scales: Arr,
    biases: Arr,
    transpose_w: bool,
    group_size: ?usize,
    bits: ?usize,
    mode: QuantMode,
) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_quantizedMatmul", @TypeOf(quantizedMatmul), .{ x, w, scales, biases, transpose_w, group_size, bits, mode });
    if (!transpose_w) return core.refusing("a weight that is not transposed is not ported", error.TensorUnsupported);
    const group = group_size orelse if (mode == .affine) @as(usize, 64) else @as(usize, 32);
    const width = bits orelse switch (mode) {
        .affine, .mxfp4 => @as(usize, 4),
        .mxfp8 => @as(usize, 8),
    };
    const tx = try core.take(x);
    defer core.release(tx);
    const tw = try core.take(w);
    defer core.release(tw);
    const ts = try core.take(scales);
    defer core.release(ts);
    const tb: ?*Tensor = if (biases.ctx != null) try core.take(biases) else null;
    defer if (tb) |b| core.release(b);

    const d = if (mode == .affine)
        dtype_rule.promoteFloats(tx.dtype, ts.dtype) orelse return core.refusing("an affine product over a non-float x or scales, which MLX refuses", error.TensorDtype)
    else
        tx.dtype;
    const px = try dtype_rule.as(tx, d);
    defer core.release(px);
    const ps = if (mode == .affine) try dtype_rule.as(ts, d) else try core.share(ts);
    defer core.release(ps);
    const pb: ?*Tensor = if (tb) |b| (if (mode == .affine) try dtype_rule.as(b, d) else try core.share(b)) else null;
    defer if (pb) |b| core.release(b);

    return core.handle(try quantized.quantizedMatmul(px, tw, ps, pb, mode, group, width));
}

// ── Native custom Metal kernel API (direct `src/tensor/kernel.zig`) ──────────────────────────────

/// Registers a Cooler custom Metal kernel directly (`kernel.Def.create`) without `mlx_vector_string`.
pub fn createKernel(
    name: []const u8,
    inputs: []const []const u8,
    outputs: []const []const u8,
    source: []const u8,
    header: []const u8,
    ensure_row_contiguous: bool,
    atomic_outputs: bool,
) anyerror!Kernel {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_createKernel", @TypeOf(createKernel), .{ name, inputs, outputs, source, header, ensure_row_contiguous, atomic_outputs });
    return kernel.Def.create(name, inputs, outputs, source, header, ensure_row_contiguous, atomic_outputs);
}

pub fn destroyKernel(k: Kernel) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_destroyKernel", @TypeOf(destroyKernel), .{k});
    k.destroy();
}

pub fn newKernelConfig() !*KernelConfig {
    const c = try gpa.create(KernelConfig);
    c.* = .{};
    return c;
}

pub fn freeKernelConfig(c: *KernelConfig) void {
    gpa.destroy(c);
}

/// Launches `k` directly on Cooler (`kernel.launch`) with zero `mlx_vector_array` heap traffic.
pub fn launch(k: Kernel, inputs: []const Arr, cfg: *KernelConfig, outputs: []Arr) LaunchError!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_launch", @TypeOf(launch), .{ k, inputs, cfg, outputs });
    if (inputs.len > kernel.max_inputs or outputs.len != cfg.n_out or cfg.n_out > kernel.max_outputs) {
        return error.TensorShape;
    }
    var in_buf: [kernel.max_inputs]*Tensor = undefined;
    var taken: usize = 0;
    defer for (in_buf[0..taken]) |t| core.release(t);
    for (inputs) |a| {
        in_buf[taken] = try core.take(a);
        taken += 1;
    }
    var out_buf: [kernel.max_outputs]*Tensor = undefined;
    try kernel.launch(k, in_buf[0..taken], cfg, out_buf[0..cfg.n_out]);
    for (outputs, out_buf[0..cfg.n_out]) |*dst, t| dst.* = core.handle(t);
}

/// Convenience wrapper for single-output custom Metal kernels.
pub fn launch1(k: Kernel, inputs: []const Arr, cfg: *KernelConfig) LaunchError!Arr {
    var out: [1]Arr = .{none};
    try launch(k, inputs, cfg, &out);
    return out[0];
}

/// Convenience wrapper for two-output custom Metal kernels.
pub fn launch2(k: Kernel, inputs: []const Arr, cfg: *KernelConfig) LaunchError![2]Arr {
    var out: [2]Arr = .{ none, none };
    try launch(k, inputs, cfg, &out);
    return out;
}

/// Convenience wrapper for three-output custom Metal kernels.
pub fn launch3(k: Kernel, inputs: []const Arr, cfg: *KernelConfig) LaunchError![3]Arr {
    var out: [3]Arr = .{ none, none, none };
    try launch(k, inputs, cfg, &out);
    return out;
}

/// Launches a single-output kernel writing over `into` (`kernel.launchInto`), or fresh disjoint when `into.ctx == null`.
pub fn launchInto(k: Kernel, inputs: []const Arr, cfg: *KernelConfig, into: Arr) LaunchError!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_launchInto", @TypeOf(launchInto), .{ k, inputs, cfg, into });
    if (inputs.len > kernel.max_inputs or cfg.n_out != 1) return error.TensorShape;
    if (into.ctx != null and !core.isOurs(into)) {
        return core.refusing("the output to write over is not the engine's", error.TensorUnsupported);
    }
    var in_buf: [kernel.max_inputs]*Tensor = undefined;
    var taken: usize = 0;
    defer for (in_buf[0..taken]) |t| core.release(t);
    for (inputs) |a| {
        in_buf[taken] = try core.take(a);
        taken += 1;
    }
    var out_buf: [1]*Tensor = undefined;
    if (into.ctx == null) {
        try kernel.launchDisjoint(k, in_buf[0..taken], cfg, &out_buf);
    } else {
        const dst = try core.ready(into);
        try kernel.launchInto(k, in_buf[0..taken], cfg, &out_buf, dst);
    }
    return core.handle(out_buf[0]);
}

/// Maximum threads per threadgroup granted to `k`'s pipeline for `(inputs, cfg)`.
pub fn maxThreads(k: Kernel, inputs: []const Arr, cfg: *KernelConfig) LaunchError!usize {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_maxThreads", @TypeOf(maxThreads), .{ k, inputs, cfg });
    if (inputs.len > kernel.max_inputs or cfg.n_out > kernel.max_outputs) return error.TensorShape;
    var in_buf: [kernel.max_inputs]*Tensor = undefined;
    var taken: usize = 0;
    defer for (in_buf[0..taken]) |t| core.release(t);
    for (inputs) |a| {
        in_buf[taken] = try core.take(a);
        taken += 1;
    }
    return kernel.maxThreads(k, in_buf[0..taken], cfg);
}

/// Launches `k` writing all outputs directly into pre-allocated Cooler tensors `dsts`.
pub fn launchInPlace(k: Kernel, inputs: []const Arr, cfg: *KernelConfig, dsts: []const Arr) LaunchError!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_launchInPlace", @TypeOf(launchInPlace), .{ k, inputs, cfg, dsts });
    if (inputs.len > kernel.max_inputs or dsts.len > kernel.max_outputs) return error.TensorShape;
    var dst_buf: [kernel.max_outputs]*Tensor = undefined;
    for (dsts, 0..) |d, i| {
        if (!core.isOurs(d)) return core.refusing("the destination to write in place is not the engine's", error.TensorUnsupported);
        dst_buf[i] = try core.ready(d);
    }
    var in_buf: [kernel.max_inputs]*Tensor = undefined;
    var taken: usize = 0;
    defer for (in_buf[0..taken]) |t| core.release(t);
    for (inputs) |a| {
        in_buf[taken] = try core.take(a);
        taken += 1;
    }
    try kernel.launchInPlace(k, in_buf[0..taken], cfg, dst_buf[0..dsts.len]);
}

/// Launches `k` with its last output bound to Cooler's counter page (`kernel.launchCounted`).
pub fn launchCounted(k: Kernel, inputs: []const Arr, cfg: *KernelConfig, outputs: []Arr) LaunchError!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("api_launchCounted", @TypeOf(launchCounted), .{ k, inputs, cfg, outputs });
    if (inputs.len > kernel.max_inputs or outputs.len != cfg.n_out or cfg.n_out > kernel.max_outputs) {
        return error.TensorShape;
    }
    var in_buf: [kernel.max_inputs]*Tensor = undefined;
    var taken: usize = 0;
    defer for (in_buf[0..taken]) |t| core.release(t);
    for (inputs) |a| {
        in_buf[taken] = try core.take(a);
        taken += 1;
    }
    var out_buf: [kernel.max_outputs]*Tensor = undefined;
    try kernel.launchCounted(k, in_buf[0..taken], cfg, out_buf[0..cfg.n_out]);
    for (outputs, out_buf[0..cfg.n_out]) |*dst, t| dst.* = core.handle(t);
}

/// Zero-`mlx.zig` adapter satisfying `arch/prefix_controller.PointPrefix(Spec).deps.mlx`.
pub const prefix_compat = struct {
    pub const mlx_array = Arr;
    pub const mlx_stream = Stream;
    pub const engine = route;

    pub fn errorPending() bool {
        return route.errorPending();
    }

    pub fn dropLatchedErrorUnless(had_error: bool) void {
        route.dropLatchedErrorUnless(had_error);
    }

    pub fn memoryRefusals() u64 {
        return route.memoryRefusals();
    }

    pub fn mlx_array_new() Arr {
        return empty();
    }

    pub fn mlx_array_free(a: Arr) c_int {
        free(a);
        return 0;
    }

    pub fn mlx_array_set(dst: *Arr, src: Arr) c_int {
        return route.mlx_array_set(dst, src);
    }

    pub fn check(status: c_int) !void {
        return @import("api.zig").check(status);
    }

    pub fn mlx_array_dtype(a: Arr) Dtype {
        return route.arrayDtype(a);
    }

    pub fn getShape(a: Arr) []const c_int {
        return route.arrayShape(a);
    }

    pub fn mlx_array_size(a: Arr) usize {
        return route.arraySize(a);
    }
};
