//! Sushi Cooler's stock kernels: the compiled functions of `sushi.metallib` (built from MLX's pinned MIT Metal kernel
//! headers, see NOTICE), fetched by the names MLX gives them and dispatched with the buffers, constants and grids MLX's
//! `eval_gpu` uses, so an op here writes the bytes it writes under MLX. Ported from MLX's Metal backend (MIT, see NOTICE).

const std = @import("std");
const metal = @import("../metal.zig");
const metallib_path = @import("../metallib_path.zig");
const log = @import("../log.zig");
const core = @import("core.zig");
const ops = @import("ops.zig");
const registry = @import("pipeline_registry.zig");
const manifest = @import("../pipeline_manifest.zig");
const split = @import("../unit_split.zig");
const cooler_call = @import("../cooler_call.zig");

const Tensor = core.Tensor;
const Dtype = core.Dtype;
const Error = core.Error;
const gpa = std.heap.c_allocator;

var library: ?metal.Library = null;
var pipelines: std.StringHashMapUnmanaged(metal.Pipeline) = .empty;
/// Fast O(1) lookup table keyed by bijective `packed struct(u64)` keys (`StockKey`),
/// avoiding per-dispatch `std.fmt.bufPrint` and `StringHashMapUnmanaged` lookups on hot paths.
var fast_pipelines: std.AutoHashMapUnmanaged(u64, metal.Pipeline) = .empty;

/// Discriminant for every stock/ops/quantized/matmul pipeline family cached in `fast_pipelines`.
pub const StockKind = enum(u8) {
    rms_norm = 1,
    layer_norm = 2,
    softmax_last = 3,
    logsumexp_last = 4,
    depthwise_conv1d = 5,
    rope = 6,
    dequantize = 7,
    quantize = 8,

    ops_elem = 9,
    ops_copy_into = 10,
    ops_reduce = 11,
    ops_width_special = 12,
    ops_indexed = 13,

    q_gather_qmv = 14,
    q_gather_qmm_rhs = 15,
    q_gather_mm_offsets = 16,
    q_qmv_quad = 17,
    q_qmv = 18,
    q_qmv_wide = 19,
    q_qmm_splitk_nax = 20,
    q_qmm_splitk = 21,
    q_qmm_nax = 22,
    q_qmm = 23,

    mm_dot = 24,
    mm_gemv_wide = 25,
    mm_gemv = 26,
    mm_fused = 27,
    mm_splitk_accum = 28,
    mm_splitk = 29,
    mm_splitk_nax = 30,
};

/// Bijective `packed struct(u64)` pipeline cache keys for stock, ops, quantized, and matmul dispatches.
pub const StockKey = struct {
    comptime {
        for (std.enums.values(Dtype)) |v| {
            if (@backingInt(v) < 0 or @backingInt(v) > std.math.maxInt(u4))
                @compileError("Dtype enum value exceeds u4 in StockKey");
        }
        std.debug.assert(@bitSizeOf(Norm) == 64);
        std.debug.assert(@bitSizeOf(Quant) == 64);
        std.debug.assert(@bitSizeOf(QmvQuad) == 64);
        std.debug.assert(@bitSizeOf(GatherQmmRhs) == 64);
        std.debug.assert(@bitSizeOf(OpsElem) == 64);
        std.debug.assert(@bitSizeOf(OpsSimple) == 64);
        std.debug.assert(@bitSizeOf(GemvWide) == 64);
        std.debug.assert(@bitSizeOf(Gemv) == 64);
        std.debug.assert(@bitSizeOf(SteelTile) == 64);
    }

    pub inline fn dtypeCode(d: Dtype) u4 {
        return @intCast(@backingInt(d));
    }

    pub const Norm = packed struct(u64) {
        kind: StockKind,
        dtype: u4,
        f0: u1 = 0,
        f1: u1 = 0,
        f2: u1 = 0,
        _pad: u49 = 0,

        pub inline fn bits(self: Norm) u64 {
            return @bitCast(self);
        }
    };

    pub const Quant = packed struct(u64) {
        kind: StockKind,
        mode: u2 = 0,
        dtype: u4,
        group: u8,
        qbits: u4,
        a: u8 = 0,
        b: u8 = 0,
        f0: u1 = 0,
        f1: u1 = 0,
        _pad: u20 = 0,

        pub inline fn bits(self: Quant) u64 {
            return @bitCast(self);
        }
    };

    pub const QmvQuad = packed struct(u64) {
        kind: StockKind = .q_qmv_quad,
        mode: u2,
        dtype: u4,
        group: u8,
        qbits: u4,
        k: u32,
        batched: u1,
        _pad: u5 = 0,

        pub inline fn bits(self: QmvQuad) u64 {
            return @bitCast(self);
        }
    };

    pub const GatherQmmRhs = packed struct(u64) {
        kind: StockKind = .q_gather_qmm_rhs,
        mode: u2,
        nax: u1,
        dtype: u4,
        group: u8,
        qbits: u4,
        bm: u8,
        bn: u8,
        bk: u8,
        wm: u4,
        wn: u4,
        align_n: u1,
        align_k: u1,
        _pad: u3 = 0,

        pub inline fn bits(self: GatherQmmRhs) u64 {
            return @bitCast(self);
        }
    };

    pub const OpsElem = packed struct(u64) {
        kind: StockKind = .ops_elem,
        tag_id: u8,
        mode: u4,
        n_in: u2,
        in0: u4,
        in1: u4,
        in2: u4,
        out: u4,
        _pad: u26 = 0,

        pub inline fn bits(self: OpsElem) u64 {
            return @bitCast(self);
        }
    };

    pub const OpsSimple = packed struct(u64) {
        kind: StockKind,
        sub: u4 = 0,
        a: u8 = 0,
        b: u8 = 0,
        _pad: u36 = 0,

        pub inline fn bits(self: OpsSimple) u64 {
            return @bitCast(self);
        }
    };

    pub const GemvWide = packed struct(u64) {
        kind: StockKind,
        dtype: u4 = 0,
        lanes: u8 = 0,
        vecs: u8 = 0,
        has_batch: u1 = 0,
        _pad: u35 = 0,

        pub inline fn bits(self: GemvWide) u64 {
            return @bitCast(self);
        }
    };

    pub const Gemv = packed struct(u64) {
        kind: StockKind = .mm_gemv,
        transpose_mat: u1,
        dtype: u4,
        bm: u8,
        bn: u8,
        sm: u8,
        sn: u8,
        tm: u4,
        tn: u4,
        nc: u1,
        _pad: u10 = 0,

        pub inline fn bits(self: Gemv) u64 {
            return @bitCast(self);
        }
    };

    pub const SteelTile = packed struct(u64) {
        kind: StockKind,
        nax: u1 = 0,
        a_t: u1,
        b_t: u1,
        dtype: u4,
        bm: u9,
        bn: u9,
        bk: u10,
        wm: u4,
        wn: u4,
        f0: u1 = 0,
        f1: u1 = 0,
        f2: u1 = 0,
        f3: u1 = 0,
        _pad: u9 = 0,

        pub inline fn bits(self: SteelTile) u64 {
            return @bitCast(self);
        }
    };
};

/// Fast O(1) lookup by packed `u64` key; returns `null` on cold miss or when parallel recipe noting is active.
pub inline fn lookupFast(key: u64) ?metal.Pipeline {
    if (core.dryNoPipeline()) return core.dry_pipeline;
    if (noting != null) return null;
    if (fast_pipelines.get(key)) |p| return if (core.dryOn()) core.dry_pipeline else p;
    return null;
}

/// Inserts a resolved pipeline into `fast_pipelines` (never caches dry pipelines or recipes being noted).
pub fn putFast(key: u64, p: metal.Pipeline) void {
    if (noting != null or core.dryOn()) return;
    fast_pipelines.put(gpa, key, p) catch {};
}

/// This process's `sushi.metallib` (`metallib_path.forThisProcess`). A binary without one beside it says where it looked.
pub fn metallibPath(buf: []u8) Error![:0]const u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("stock_metallibPath", @TypeOf(metallibPath), .{buf});
    return metallib_path.forThisProcess(buf) catch {
        log.err("[engine] sushi.metallib is not beside this binary (looked for {s}): reinstall sushi\n", .{metallib_path.searched});
        return error.MetalUnavailable;
    };
}

/// A binary without its library stays without it: the first miss is logged and every later ask fails at once.
var library_missing = false;

pub fn lib(dev: *const metal.Device) Error!metal.Library {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("stock_lib", @TypeOf(lib), .{dev});
    if (library) |l| return l;
    if (library_missing) return error.MetalUnavailable;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = metallibPath(&buf) catch |e| {
        library_missing = true;
        return e;
    };
    library = try dev.load(path);
    return library.?;
}

/// While set, a stock pipeline neither made nor kept is noted as its recipe and not made: the caller makes the notes on
/// worker threads (`pipeline_cache`) and then asks again, taking each from the stock.
pub var noting: ?*Notes = null;

pub fn isNoting() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("stock_isNoting", @TypeOf(isNoting), .{});
    return noting != null;
}

pub const Notes = struct {
    arena: std.heap.ArenaAllocator = .init(std.heap.c_allocator),
    recipes: std.ArrayList(manifest.Recipe) = .empty,
    keys: std.StringHashMapUnmanaged(void) = .empty,

    pub fn deinit(n: *Notes) void {
        n.arena.deinit();
    }

    fn note(n: *Notes, r: manifest.Recipe) Error!void {
        if (pipelines.contains(r.key) or registry.inStock(r.key) or n.keys.contains(r.key)) return;
        const a = n.arena.allocator();
        const key = a.dupe(u8, r.key) catch return error.OutOfMemory;
        n.keys.put(a, key, {}) catch return error.OutOfMemory;
        n.recipes.append(a, .{
            .kind = r.kind,
            .function = a.dupe(u8, r.function) catch return error.OutOfMemory,
            .key = key,
            .flags = a.dupe(metal.Flag, r.flags) catch return error.OutOfMemory,
            .ints = a.dupe(metal.IntConstant, r.ints) catch return error.OutOfMemory,
        }) catch return error.OutOfMemory;
    }
};

/// Keeps `pipeline`, made ahead from `recipe`, for the first `kernel` or `kernelFlags` that asks for its key.
pub fn preload(recipe: manifest.Recipe, pipeline: metal.Pipeline) Error!bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("stock_preload", @TypeOf(preload), .{ recipe, pipeline });
    if (pipelines.contains(recipe.key)) return false;
    return registry.putStock(recipe, pipeline) catch error.OutOfMemory;
}

/// True when `name` is already loaded in `pipelines` or waiting in preloaded stock.
pub fn has(name: []const u8) bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("stock_has", @TypeOf(has), .{name});
    return pipelines.contains(name) or registry.inStock(name);
}

/// Strictly read-only lookup of an already-compiled or manifest-preloaded pipeline (`pipelines` or
/// `registry` stock) with zero heap allocation, zero Metal compilation, and zero recipe recording.
/// Cooler-internal (called from `kernel.cachedPipeline` inside `cooler.o` / monolith).
pub fn peekCached(key: []const u8) ?metal.Pipeline {
    if (comptime split.call_cooler_extern) return null;
    return pipelines.get(key) orelse registry.peekStock(key);
}

/// Tests only: `kernel` meets `name` next as a new process does, whatever an earlier test built. A holder of the
/// pipeline keeps it.
pub fn forget(name: []const u8) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("stock_forget", @TypeOf(forget), .{name});
    _ = pipelines.remove(name);
    fast_pipelines.clearRetainingCapacity();
    registry.forgetStock(name);
}

/// The pipeline of the stock kernel `name`, built once.
pub fn kernel(name: []const u8) Error!metal.Pipeline {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("stock_kernel", @TypeOf(kernel), .{name});
    if (core.dryNoPipeline()) return core.dry_pipeline;
    const made = try kernelMade(name);
    return if (core.dryOn()) core.dry_pipeline else made;
}

fn installPreloaded(key: []const u8, p: metal.Pipeline) Error!metal.Pipeline {
    return installPreloadedInto(&pipelines, gpa, key, p);
}

fn installPreloadedInto(map: *std.StringHashMapUnmanaged(metal.Pipeline), alloc: std.mem.Allocator, key: []const u8, p: metal.Pipeline) Error!metal.Pipeline {
    const owned = alloc.dupe(u8, key) catch return error.OutOfMemory;
    errdefer alloc.free(owned);
    map.put(alloc, owned, p) catch return error.OutOfMemory;
    core.preloadedPipeline(key, p);
    return p;
}

/// `kernel` for a caller that keeps what it is handed (`kernel.instanceOf`): the pipeline itself, never a dry one.
pub fn kernelMade(name: []const u8) Error!metal.Pipeline {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("stock_kernelMade", @TypeOf(kernelMade), .{name});
    if (pipelines.get(name)) |p| return p;
    if (noting) |n| {
        try n.note(.{ .kind = .stock, .function = name, .key = name });
        return core.dry_pipeline;
    }
    const dev = try metal.device();
    if (registry.takeStock(name)) |p| return installPreloaded(name, p);
    const owned = gpa.allocSentinel(u8, name.len, 0) catch return error.OutOfMemory;
    errdefer gpa.free(owned);
    @memcpy(owned, name);
    const t0 = core.nowNs();
    const p = try dev.pipelineOf(try lib(dev), owned);
    errdefer p.release();
    core.madePipeline(name, t0, p);
    registry.record(.{ .kind = .stock, .function = name, .key = name });
    pipelines.put(gpa, owned, p) catch return error.OutOfMemory;
    return p;
}

/// The pipeline of the stock kernel `name` specialized by `flags`, built once per `hash`, MLX's name for the pair.
pub fn kernelFlags(name: []const u8, hash: []const u8, flags: []const metal.Flag) Error!metal.Pipeline {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("stock_kernelFlags", @TypeOf(kernelFlags), .{ name, hash, flags });
    if (core.dryNoPipeline()) return core.dry_pipeline;
    const made = try kernelFlagsMade(name, hash, flags);
    return if (core.dryOn()) core.dry_pipeline else made;
}

fn kernelFlagsMade(name: []const u8, hash: []const u8, flags: []const metal.Flag) Error!metal.Pipeline {
    if (pipelines.get(hash)) |p| return p;
    if (noting) |n| {
        try n.note(.{ .kind = .stock_flags, .function = name, .key = hash, .flags = flags });
        return core.dry_pipeline;
    }
    const dev = try metal.device();
    if (registry.takeStock(hash)) |p| return installPreloaded(hash, p);
    var buf: [512]u8 = undefined;
    const function = std.fmt.bufPrintSentinel(&buf, "{s}", .{name}, 0) catch return error.TensorShape;
    const t0 = core.nowNs();
    const p = try dev.pipelineOfFlags(try lib(dev), function, flags);
    errdefer p.release();
    core.madePipeline(hash, t0, p);
    registry.record(.{ .kind = .stock_flags, .function = name, .key = hash, .flags = flags });
    const owned = gpa.dupe(u8, hash) catch return error.OutOfMemory;
    errdefer gpa.free(owned);
    pipelines.put(gpa, owned, p) catch return error.OutOfMemory;
    return p;
}

/// The pipeline of the stock kernel `name` specialized by boolean and int function constants, built once per `hash`.
pub fn kernelConstants(name: []const u8, hash: []const u8, flags: []const metal.Flag, ints: []const metal.IntConstant) Error!metal.Pipeline {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("stock_kernelConstants", @TypeOf(kernelConstants), .{ name, hash, flags, ints });
    if (core.dryNoPipeline()) return core.dry_pipeline;
    const made = try kernelConstantsMade(name, hash, flags, ints);
    return if (core.dryOn()) core.dry_pipeline else made;
}

/// `kernelConstants` for a caller that keeps what it is handed: the pipeline itself, never a dry one.
pub fn kernelConstantsMade(name: []const u8, hash: []const u8, flags: []const metal.Flag, ints: []const metal.IntConstant) Error!metal.Pipeline {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("stock_kernelConstantsMade", @TypeOf(kernelConstantsMade), .{ name, hash, flags, ints });
    if (pipelines.get(hash)) |p| return p;
    if (noting) |n| {
        try n.note(.{ .kind = .stock_flags, .function = name, .key = hash, .flags = flags, .ints = ints });
        return core.dry_pipeline;
    }
    const dev = try metal.device();
    if (registry.takeStock(hash)) |p| return installPreloaded(hash, p);
    var buf: [512]u8 = undefined;
    const function = std.fmt.bufPrintSentinel(&buf, "{s}", .{name}, 0) catch return error.TensorShape;
    const t0 = core.nowNs();
    const p = try dev.pipelineOfConstants(try lib(dev), function, flags, ints);
    errdefer p.release();
    core.madePipeline(hash, t0, p);
    registry.record(.{ .kind = .stock_flags, .function = name, .key = hash, .flags = flags, .ints = ints });
    const owned = gpa.dupe(u8, hash) catch return error.OutOfMemory;
    errdefer gpa.free(owned);
    pipelines.put(gpa, owned, p) catch return error.OutOfMemory;
    return p;
}

/// MLX's name of a dtype in a kernel name.
pub fn typeName(d: Dtype) Error![]const u8 {
    return switch (d) {
        .bool_ => "bool_",
        .uint8 => "uint8",
        .uint16 => "uint16",
        .uint32 => "uint32",
        .uint64 => "uint64",
        .int8 => "int8",
        .int16 => "int16",
        .int32 => "int32",
        .int64 => "int64",
        .float16 => "float16",
        .float32 => "float32",
        .bfloat16 => "bfloat16",
        else => error.TensorDtype,
    };
}

pub fn named(buf: []u8, comptime fmt: []const u8, args: anytype) Error![]const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch error.TensorShape;
}

const rms_reads = 4;
const rms_looped_limit = 4096;

/// `fast::RMSNorm`: `x` scaled by `w / rms(x)` over the last axis.
pub fn rmsNorm(x_in: *Tensor, w: *Tensor, eps: f32) Error!*Tensor {
    if (x_in.ndim == 0 or x_in.dtype != w.dtype) return error.TensorShape;
    if (w.ndim > 1 or (w.ndim == 1 and w.shape[0] != x_in.shape[x_in.ndim - 1])) return error.TensorShape;
    const x = try ops.contiguous(x_in);
    defer core.release(x);
    const out = try core.fresh(x.dtype, x.dims());
    errdefer core.release(out);
    if (x.size() == 0) return out;
    const axis: u32 = @intCast(x.shape[x.ndim - 1]);
    const rows = x.size() / axis;
    const looped = axis > rms_looped_limit;
    const key = (StockKey.Norm{ .kind = .rms_norm, .dtype = StockKey.dtypeCode(x.dtype), .f0 = @intFromBool(looped) }).bits();
    const k = lookupFast(key) orelse blk: {
        var buf: [64]u8 = undefined;
        const made = try kernel(try named(&buf, "rms{s}{s}", .{ if (looped) "_looped" else "", try typeName(x.dtype) }));
        putFast(key, made);
        break :blk made;
    };
    const group = if (looped) k.max_threads else 32 * ((((axis + rms_reads - 1) / rms_reads) + 31) / 32);
    if (group > k.max_threads) return error.TensorShape;
    const p = try core.pass();
    p.pipeline(k);
    core.bind(p, x, 0);
    core.bind(p, w, 1);
    core.bindOut(p, out, 2);
    p.constant(eps, 3);
    p.constant(axis, 4);
    p.constant(@as(u32, if (w.ndim == 1) @intCast(w.strides[0]) else 0), 5);
    core.dispatch(p, .{ .x = rows * group }, .{ .x = group });
    return out;
}

const ln_reads = 8;
const ln_looped_limit = 6656;

/// `LayerNorm::eval_gpu`: x, w and b in one dtype (w and b `[axis]` or 0-d, as `fast::layer_norm` passes them).
pub fn layerNorm(x_in: *Tensor, w: *Tensor, b: *Tensor, eps: f32) Error!*Tensor {
    if (x_in.ndim == 0 or x_in.dtype != w.dtype or x_in.dtype != b.dtype) return error.TensorShape;
    if (w.ndim > 1 or (w.ndim == 1 and w.shape[0] != x_in.shape[x_in.ndim - 1])) return error.TensorShape;
    if (b.ndim > 1 or (b.ndim == 1 and b.shape[0] != x_in.shape[x_in.ndim - 1])) return error.TensorShape;
    const x = try ops.contiguous(x_in);
    defer core.release(x);
    const out = try core.fresh(x.dtype, x.dims());
    errdefer core.release(out);
    if (x.size() == 0) return out;
    const axis: u32 = @intCast(x.shape[x.ndim - 1]);
    const rows = x.size() / axis;
    const looped = axis > ln_looped_limit;
    const key = (StockKey.Norm{ .kind = .layer_norm, .dtype = StockKey.dtypeCode(x.dtype), .f0 = @intFromBool(looped) }).bits();
    const k = lookupFast(key) orelse blk: {
        var buf: [64]u8 = undefined;
        const made = try kernel(try named(&buf, "layer_norm{s}{s}", .{ if (looped) "_looped" else "", try typeName(x.dtype) }));
        putFast(key, made);
        break :blk made;
    };
    const group = if (looped) k.max_threads else 32 * ((((axis + ln_reads - 1) / ln_reads) + 31) / 32);
    if (group > k.max_threads) return core.refusing("a layer norm wider than the pipeline's threadgroup", error.TensorUnsupported);
    const p = try core.pass();
    p.pipeline(k);
    core.bind(p, x, 0);
    core.bind(p, w, 1);
    core.bind(p, b, 2);
    core.bindOut(p, out, 3);
    p.constant(eps, 4);
    p.constant(axis, 5);
    p.constant(@as(u32, if (w.ndim == 1) @intCast(w.strides[0]) else 0), 6);
    p.constant(@as(u32, if (b.ndim == 1) @intCast(b.strides[0]) else 0), 7);
    core.dispatch(p, .{ .x = rows * group }, .{ .x = group });
    return out;
}

const softmax_reads = 4;
const softmax_looped_limit = 4096;

/// The `Softmax` primitive: over the last axis, in a float dtype. `precise` accumulates a 16-bit input in float.
pub fn softmaxLast(x_in: *Tensor, precise: bool) Error!*Tensor {
    if (x_in.ndim == 0) return error.TensorShape;
    const x = try ops.contiguous(x_in);
    defer core.release(x);
    const out = try core.fresh(x.dtype, x.dims());
    errdefer core.release(out);
    const axis: usize = @intCast(x.shape[x.ndim - 1]);
    if (x.size() == 0) return out;
    const rows = x.size() / axis;
    const looped = axis > softmax_looped_limit;
    const use_precise = x.dtype != .float32 and precise;
    const key = (StockKey.Norm{ .kind = .softmax_last, .dtype = StockKey.dtypeCode(x.dtype), .f0 = @intFromBool(looped), .f1 = @intFromBool(use_precise) }).bits();
    const k = lookupFast(key) orelse blk: {
        var buf: [64]u8 = undefined;
        const made = try kernel(try named(&buf, "{s}softmax_{s}{s}", .{ if (looped) "looped_" else "block_", if (use_precise) "precise_" else "", try typeName(x.dtype) }));
        putFast(key, made);
        break :blk made;
    };
    const group = if (looped) k.max_threads else 32 * ((((axis + softmax_reads - 1) / softmax_reads) + 31) / 32);
    if (group > k.max_threads) return error.TensorShape;
    const p = try core.pass();
    p.pipeline(k);
    core.bind(p, x, 0);
    core.bindOut(p, out, 1);
    p.constant(@as(c_int, @intCast(axis)), 2);
    core.dispatch(p, .{ .x = rows * group }, .{ .x = group });
    return out;
}

const logsumexp_looped_limit = 4096;

/// `LogSumExp` over the last axis (`logsumexp.cpp`): the block kernel to 4096 elements a row, the looped one past.
pub fn logsumexpLast(x_in: *Tensor, keepdims: bool) Error!*Tensor {
    switch (x_in.dtype) {
        .float32, .float16, .bfloat16 => {},
        else => return core.refusing("logsumexp of an array that is not float", error.TensorDtype),
    }
    if (x_in.ndim == 0 or x_in.size() == 0) return error.TensorShape;
    const x = try ops.contiguous(x_in);
    defer core.release(x);
    const axis: usize = @intCast(x.shape[x.ndim - 1]);
    var shape: [core.max_dims]c_int = undefined;
    @memcpy(shape[0..x.ndim], x.dims());
    shape[x.ndim - 1] = 1;
    const out = try core.fresh(x.dtype, shape[0..if (keepdims) x.ndim else x.ndim - 1]);
    errdefer core.release(out);
    const rows = x.size() / axis;
    const looped = axis > logsumexp_looped_limit;
    const key = (StockKey.Norm{ .kind = .logsumexp_last, .dtype = StockKey.dtypeCode(x.dtype), .f0 = @intFromBool(looped) }).bits();
    const k = lookupFast(key) orelse blk: {
        var buf: [64]u8 = undefined;
        const made = try kernel(try named(&buf, "{s}logsumexp_{s}", .{ if (looped) "looped_" else "block_", try typeName(x.dtype) }));
        putFast(key, made);
        break :blk made;
    };
    const group = if (looped) k.max_threads else 32 * ((((axis + softmax_reads - 1) / softmax_reads) + 31) / 32);
    if (group > k.max_threads) return error.TensorShape;
    const p = try core.pass();
    p.pipeline(k);
    core.bind(p, x, 0);
    core.bindOut(p, out, 1);
    p.constant(@as(c_int, @intCast(axis)), 2);
    core.dispatch(p, .{ .x = rows * group }, .{ .x = group });
    return out;
}

/// `get_block_dims_common` (backend/common/utils.cpp): powers of two over three axes, 1024 threads at most.
fn blockDims(d0: usize, d1: usize, d2: usize) metal.Size {
    var pows = [3]u6{ 0, 0, 0 };
    const dims = [3]usize{ d0, d1, d2 };
    var sum: usize = 0;
    outer: while (true) {
        const presum = sum;
        for (0..3) |i| {
            if (dims[i] >= (@as(usize, 1) << (pows[i] + 1))) {
                pows[i] += 1;
                sum += 1;
            }
            if (sum == 10) break :outer;
        }
        if (sum == presum) break;
    }
    return .{ .x = @as(usize, 1) << pows[0], .y = @as(usize, 1) << pows[1], .z = @as(usize, 1) << pows[2] };
}

/// `depthwise_conv_1D_gpu`, the fast path of `conv_1D_gpu` for groups = C = O at stride 1, no padding and no dilation:
/// `in [B, T, C]`, `w [C, K, 1]`, both made row-contiguous, into `[B, T - K + 1, C]`.
pub fn depthwiseConv1d(in_pre: *Tensor, w_pre: *Tensor) Error!*Tensor {
    switch (in_pre.dtype) {
        .float32, .float16, .bfloat16 => {},
        else => return core.refusing("a depthwise conv1d over a dtype other than f32, f16 and bf16", error.TensorDtype),
    }
    if (w_pre.dtype != in_pre.dtype) return core.refusing("a conv1d of two dtypes", error.TensorDtype);
    if (in_pre.ndim != 3 or w_pre.ndim != 3) return error.TensorShape;
    const in = try ops.contiguous(in_pre);
    defer core.release(in);
    const w = try ops.contiguous(w_pre);
    defer core.release(w);
    const B: usize = @intCast(in.shape[0]);
    const T: usize = @intCast(in.shape[1]);
    const C: usize = @intCast(in.shape[2]);
    const K: usize = @intCast(w.shape[1]);
    if (w.shape[0] != @as(c_int, @intCast(C)) or w.shape[2] != 1) return error.TensorShape;
    if (K == 0 or K > T) return error.TensorShape;
    const tout = T - K + 1;
    const out = try core.fresh(in.dtype, &.{ @intCast(B), @intCast(tout), @intCast(C) });
    errdefer core.release(out);
    if (out.size() == 0) return out;
    if (in.size() > std.math.maxInt(i32)) return core.refusing("a conv1d input past int32 elements", error.TensorUnsupported);
    const key = (StockKey.Norm{ .kind = .depthwise_conv1d, .dtype = StockKey.dtypeCode(in.dtype) }).bits();
    const k = lookupFast(key) orelse blk: {
        var buf: [64]u8 = undefined;
        const made = try kernel(try named(&buf, "depthwise_conv_1d_{s}", .{try typeName(in.dtype)}));
        putFast(key, made);
        break :blk made;
    };
    const strides = [4]i32{ @intCast(in.strides[0]), @intCast(in.strides[1]), @intCast(in.strides[2]), @intCast(in.strides[1]) };
    const p = try core.pass();
    p.pipeline(k);
    core.bind(p, in, 0);
    core.bind(p, w, 1);
    core.bindOut(p, out, 2);
    p.bytes(std.mem.sliceAsBytes(&strides), 3);
    p.constant(@as(c_int, @intCast(K)), 4);
    core.dispatch(p, .{ .x = C, .y = tout, .z = B }, blockDims(C, tout, B));
    return out;
}

const rope_per_thread = 4;

/// `fast::RoPE` forward (rope.cpp): `dims` of the last axis rotated, at `offset` (a scalar or one a row of axis 0), by
/// `base` or by `freqs`. A row-contiguous input is read as is; any other layout, and a partial rotation's untouched
/// dims, are a copy into the output that the kernel rotates in place, as MLX's donated cases.
pub fn rope(x: *Tensor, dims: usize, traditional: bool, base: f32, scale: f32, offset_in: *Tensor, freqs_in: ?*Tensor) Error!*Tensor {
    switch (x.dtype) {
        .float32, .float16, .bfloat16 => {},
        else => return core.refusing("rope over a dtype other than f32, f16 and bf16", error.TensorDtype),
    }
    const nd: usize = x.ndim;
    if (nd < 3) return error.TensorShape;
    const lead: usize = @intCast(x.shape[0]);
    const seq: usize = @intCast(x.shape[nd - 2]);
    const width: usize = @intCast(x.shape[nd - 1]);
    var heads: usize = 1;
    for (1..nd - 2) |i| heads *= @intCast(x.shape[i]);
    if (dims == 0 or dims % 2 != 0 or dims > width) return error.TensorShape;
    if (offset_in.ndim > 1 or (offset_in.size() != 1 and offset_in.size() != lead)) return error.TensorShape;
    const offset = switch (offset_in.dtype) {
        .int32, .uint32 => try core.share(offset_in),
        .int8, .int16, .int64, .uint8, .uint16, .uint64 => try ops.astype(offset_in, .int32),
        else => return core.refusing("rope with an offset that is not an integer", error.TensorDtype),
    };
    defer core.release(offset);
    if (x.size() > std.math.maxInt(i32)) return core.refusing("a rope input past int32 elements", error.TensorUnsupported);
    const single = x.rowContiguous() and seq == 1 and offset.size() == 1;
    const donated = dims < width or !x.rowContiguous();
    const out = if (donated) try ops.contiguousCopy(x) else try core.fresh(x.dtype, x.dims());
    errdefer core.release(out);
    if (out.size() == 0) return out;
    const src = if (donated) out else x;
    const mat: i64 = @intCast(seq * width);
    const strides = [3]i64{ mat, @intCast(src.strides[nd - 2]), @intCast(src.strides[nd - 1]) };
    const out_strides = [3]i64{ mat, @intCast(out.strides[nd - 2]), @intCast(out.strides[nd - 1]) };
    const key = (StockKey.Norm{
        .kind = .rope,
        .dtype = StockKey.dtypeCode(x.dtype),
        .f0 = @intFromBool(single),
        .f1 = @intFromBool(freqs_in != null),
        .f2 = @intFromBool(traditional),
    }).bits();
    const k = lookupFast(key) orelse blk: {
        var buf: [64]u8 = undefined;
        const name = try named(&buf, "rope_{s}{s}{s}", .{ if (single) "single_" else "", if (freqs_in != null) "freqs_" else "", try typeName(x.dtype) });
        var hbuf: [96]u8 = undefined;
        const hash = try named(&hbuf, "{s}_{s}", .{ name, if (traditional) "traditional_" else "" });
        const made = try kernelFlags(name, hash, &.{ .{ .index = 1, .value = true }, .{ .index = 2, .value = traditional }, .{ .index = 3, .value = false } });
        putFast(key, made);
        break :blk made;
    };
    const freqs = if (freqs_in) |f| try ops.astype(f, .float32) else null;
    defer if (freqs) |f| core.release(f);
    const p = try core.pass();
    p.pipeline(k);
    core.bind(p, src, 0);
    core.bindOut(p, out, 1);
    core.bind(p, offset, 2);
    p.constant(scale, 3);
    var grid: metal.Size = undefined;
    if (single) {
        p.constant(out_strides[0], 4);
        grid = .{ .x = dims / 2, .y = lead * heads, .z = 1 };
    } else {
        p.bytes(std.mem.sliceAsBytes(&strides), 4);
        p.bytes(std.mem.sliceAsBytes(&out_strides), 5);
        p.constant(@as(i64, if (offset.ndim > 0) @intCast(offset.strides[0]) else 0), 6);
        p.constant(@as(c_int, @intCast(heads)), 7);
        grid = .{ .x = dims / 2, .y = seq, .z = lead * ((heads + rope_per_thread - 1) / rope_per_thread) };
    }
    if (freqs) |f| {
        core.bind(p, f, 10);
        p.constant(@as(i64, @intCast(f.strides[0])), 11);
    } else p.constant(std.math.log2(base), 10);
    core.dispatch(p, grid, blockDims(grid.x, grid.y, grid.z));
    return out;
}

/// Depthwise conv1d with a dilated kernel: `in [N, T, C]`, `w [C, K, 1]`, stride 1, no padding,
/// stepping by `in.strides[1] * dilation` in `depthwise_conv_1d` (used by Qwen's PLE conv1d).
pub fn dilatedDepthwiseConv1d(in_pre: *Tensor, w_pre: *Tensor, dilation: usize) Error!*Tensor {
    switch (in_pre.dtype) {
        .float32, .float16, .bfloat16 => {},
        else => return core.refusing("a dilated depthwise conv1d over a dtype other than f32, f16 and bf16", error.TensorDtype),
    }
    if (w_pre.dtype != in_pre.dtype) return core.refusing("a conv1d of two dtypes", error.TensorDtype);
    if (in_pre.ndim != 3 or w_pre.ndim != 3 or dilation == 0) return error.TensorShape;
    const in = try ops.contiguous(in_pre);
    defer core.release(in);
    const w = try ops.contiguous(w_pre);
    defer core.release(w);
    const n: usize = @intCast(in.shape[0]);
    const t: usize = @intCast(in.shape[1]);
    const c: usize = @intCast(in.shape[2]);
    const k: usize = @intCast(w.shape[1]);
    if (w.shape[0] != @as(c_int, @intCast(c)) or w.shape[2] != 1) return error.TensorShape;
    if (k == 0) return error.TensorShape;
    const span_tail = std.math.mul(usize, dilation, k - 1) catch return error.TensorShape;
    const span = std.math.add(usize, span_tail, 1) catch return error.TensorShape;
    if (span > t) return error.TensorShape;
    const tout = t - span + 1;
    const out = try core.fresh(in.dtype, &.{ @intCast(n), @intCast(tout), @intCast(c) });
    errdefer core.release(out);
    if (out.size() == 0) return out;
    if (in.size() > std.math.maxInt(i32) or n * tout > std.math.maxInt(i32)) return core.refusing("a conv1d past int32 elements", error.TensorUnsupported);
    const step = std.math.mul(usize, in.strides[1], dilation) catch return error.TensorShape;
    if (step > std.math.maxInt(i32)) return core.refusing("a conv1d dilation stride past int32", error.TensorUnsupported);
    const key = (StockKey.Norm{ .kind = .depthwise_conv1d, .dtype = StockKey.dtypeCode(in.dtype) }).bits();
    const kern = lookupFast(key) orelse blk: {
        var buf: [64]u8 = undefined;
        const made = try kernel(try named(&buf, "depthwise_conv_1d_{s}", .{try typeName(in.dtype)}));
        putFast(key, made);
        break :blk made;
    };
    const strides = [4]i32{ @intCast(in.strides[0]), @intCast(in.strides[1]), @intCast(in.strides[2]), @intCast(step) };
    const p = try core.pass();
    p.pipeline(kern);
    core.bind(p, in, 0);
    core.bind(p, w, 1);
    core.bindOut(p, out, 2);
    p.bytes(std.mem.sliceAsBytes(&strides), 3);
    p.constant(@as(c_int, @intCast(k)), 4);
    core.dispatch(p, .{ .x = c, .y = tout, .z = n }, blockDims(c, tout, n));
    return out;
}

pub const QuantMode = enum { affine, mxfp4, mxfp8 };

/// Function-constant slot indices shared by `src/tensor/metallib/{affine,fp}_fc*.h`.
pub const affine_fc_group: usize = 0;
pub const affine_fc_bits: usize = 1;
pub const affine_fc_aligned: usize = 2;
pub const affine_fc_nv: usize = 3;
pub const affine_fc_d: usize = 4;
pub const fp_fc_batched: usize = 5;
pub const affine_fc_align_n: usize = 201;
pub const affine_fc_align_k: usize = 202;

pub fn validAffineParams(group: usize, bits: usize) bool {
    return (group == 32 or group == 64 or group == 128) and ((bits >= 2 and bits <= 6) or bits == 8);
}

/// The C type MLX's quantized kernels are instantiated on.
pub fn cType(d: Dtype) Error![]const u8 {
    return switch (d) {
        .float32 => "float",
        .float16 => "float16_t",
        .bfloat16 => "bfloat16_t",
        else => error.TensorDtype,
    };
}

/// `dequantize`: packed codes `w` (uint32) with a scale, and for `affine` a bias, per group of `group` outputs.
/// Affine computes in the scales' dtype and casts to `out_type`; the float modes write `out_type`.
pub fn dequantize(w_in: *Tensor, scales_in: *Tensor, biases_in: ?*Tensor, group: usize, bits: usize, mode: QuantMode, global: ?*Tensor, out_type: Dtype) Error!*Tensor {
    if (global != null) return core.refusing("dequantize with global_scale (nvfp4) is not ported", error.TensorUnsupported);
    if (w_in.dtype != .uint32 or w_in.ndim < 2 or scales_in.ndim != w_in.ndim or group == 0) return error.TensorShape;
    if (mode == .affine and !validAffineParams(group, bits))
        return core.refusing("affine dequantize takes group 32, 64 or 128 and bits 2 to 6 or 8", error.TensorUnsupported);
    if (!(bits >= 2 and bits <= 6 or bits == 8)) return core.refusing("dequantize bits other than 2 to 6 and 8", error.TensorUnsupported);
    var shape: [core.max_dims]c_int = undefined;
    @memcpy(shape[0..w_in.ndim], w_in.dims());
    const last = w_in.ndim - 1;
    for (0..last) |i| if (scales_in.shape[i] != shape[i]) return error.TensorShape;
    shape[last] = @intCast(@as(usize, @intCast(shape[last])) * 32 / bits);
    if (@as(usize, @intCast(shape[last])) != @as(usize, @intCast(scales_in.shape[last])) * group) return error.TensorShape;
    const w = try ops.contiguous(w_in);
    defer core.release(w);
    const scales = try ops.contiguous(scales_in);
    defer core.release(scales);
    const kernel_type = if (mode == .affine) scales.dtype else out_type;
    const fast_key: ?u64 = if (group <= std.math.maxInt(u8) and bits <= std.math.maxInt(u4))
        (StockKey.Quant{
            .kind = .dequantize,
            .mode = @backingInt(mode),
            .dtype = StockKey.dtypeCode(kernel_type),
            .group = @intCast(group),
            .qbits = @intCast(bits),
        }).bits()
    else
        null;
    const k = (if (fast_key) |fk| lookupFast(fk) else null) orelse blk: {
        const ct = try cType(kernel_type);
        var fn_buf: [64]u8 = undefined;
        var buf: [96]u8 = undefined;
        const made = if (mode == .affine)
            try kernelConstants(
                try named(&fn_buf, "affine_dequantize_fc_{s}", .{ct}),
                try named(&buf, "affine_dequantize_{s}_gs_{d}_b_{d}", .{ ct, group, bits }),
                &.{},
                &.{
                    .{ .index = affine_fc_group, .value = @intCast(group) },
                    .{ .index = affine_fc_bits, .value = @intCast(bits) },
                },
            )
        else
            try kernelConstants(
                try named(&fn_buf, "fp_dequantize_fc_{s}", .{ct}),
                try named(&buf, "{s}_dequantize_{s}_gs_{d}_b_{d}_hgs_false", .{ @tagName(mode), ct, group, bits }),
                &.{},
                &.{.{ .index = affine_fc_bits, .value = @intCast(bits) }},
            );
        if (fast_key) |fk| putFast(fk, made);
        break :blk made;
    };
    const out = try core.fresh(kernel_type, shape[0..w_in.ndim]);
    errdefer core.release(out);
    const packs: usize = if (bits == 3 or bits == 5) 8 else if (bits == 6) 4 else 8 / bits;
    const threads = out.size() / packs;
    if (threads == 0) return out;
    if (threads > std.math.maxInt(u32)) return error.TensorShape;
    // A copy is a dispatch of its own: it is made before this one's binds.
    var biases: ?*Tensor = null;
    defer if (biases) |b| core.release(b);
    if (mode == .affine) {
        const given = biases_in orelse return error.TensorShape;
        if (given.dtype != scales.dtype) return core.refusing("dequantize with biases whose dtype is not the scales'", error.TensorDtype);
        biases = try ops.contiguous(given);
    }
    const p = try core.pass();
    p.pipeline(k);
    core.bind(p, w, 0);
    core.bind(p, scales, 1);
    if (biases) |b| core.bind(p, b, 2);
    core.bindOut(p, out, 3);
    core.dispatch(p, .{ .x = threads }, .{ .x = @min(k.max_threads, threads) });
    if (kernel_type == out_type) return out;
    const cast = try ops.astype(out, out_type);
    core.release(out);
    return cast;
}

/// `quantize` in affine mode (`quantize_impl`): the packed codes of `w` (uint32) and, per group of `group` values
/// along the last axis, a scale and a bias in `w`'s dtype. The caller releases the three.
pub fn quantize(w_in: *Tensor, group: usize, bits: usize) Error![3]*Tensor {
    if (w_in.ndim == 0) return error.TensorShape;
    if (group != 32 and group != 64 and group != 128) return core.refusing("an affine group size other than 32, 64 and 128", error.TensorUnsupported);
    if (bits < 2 or bits > 8 or bits == 7) return core.refusing("affine bits other than 2 to 6 and 8", error.TensorUnsupported);
    const last = w_in.ndim - 1;
    const width: usize = @intCast(w_in.shape[last]);
    if (width == 0 or width % group != 0 or (width * bits) % 32 != 0) return error.TensorShape;
    const w = try ops.contiguous(w_in);
    defer core.release(w);
    const key = (StockKey.Quant{
        .kind = .quantize,
        .dtype = StockKey.dtypeCode(w.dtype),
        .group = @intCast(group),
        .qbits = @intCast(bits),
    }).bits();
    const k = lookupFast(key) orelse blk: {
        const ct = try cType(w.dtype);
        var fn_buf: [64]u8 = undefined;
        var buf: [96]u8 = undefined;
        const made = try kernelConstants(
            try named(&fn_buf, "affine_quantize_fc_{s}", .{ct}),
            try named(&buf, "affine_quantize_{s}_gs_{d}_b_{d}", .{ ct, group, bits }),
            &.{},
            &.{
                .{ .index = affine_fc_group, .value = @intCast(group) },
                .{ .index = affine_fc_bits, .value = @intCast(bits) },
            },
        );
        putFast(key, made);
        break :blk made;
    };
    var shape: [core.max_dims]c_int = undefined;
    @memcpy(shape[0..w.ndim], w.dims());
    shape[last] = @intCast(width * bits / 32);
    const codes = try core.fresh(.uint32, shape[0..w.ndim]);
    errdefer core.release(codes);
    shape[last] = @intCast(width / group);
    const scales = try core.fresh(w.dtype, shape[0..w.ndim]);
    errdefer core.release(scales);
    const biases = try core.fresh(w.dtype, shape[0..w.ndim]);
    errdefer core.release(biases);
    // A thread reduces `group / 32` values; the 32 threads of a SIMD group share a group's extremes.
    const threads = w.size() / (group / 32);
    if (threads == 0) return .{ codes, scales, biases };
    if (threads > std.math.maxInt(u32)) return error.TensorShape;
    const p = try core.pass();
    p.pipeline(k);
    core.bind(p, w, 0);
    core.bindOut(p, codes, 1);
    core.bindOut(p, scales, 2);
    core.bindOut(p, biases, 3);
    core.dispatch(p, .{ .x = threads }, .{ .x = @min(k.max_threads, threads) });
    return .{ codes, scales, biases };
}

/// MLX's unary ops, now folded into the shared elementwise unit (`ops_all`).
pub fn erf(x: *Tensor) Error!*Tensor {
    return ops.unary(.erf, x);
}
pub fn tanh(x: *Tensor) Error!*Tensor {
    return ops.unary(.tanh, x);
}
pub fn cos(x: *Tensor) Error!*Tensor {
    return ops.unary(.cos, x);
}
pub fn sin(x: *Tensor) Error!*Tensor {
    return ops.unary(.sin, x);
}
pub fn log1p(x: *Tensor) Error!*Tensor {
    return ops.unary(.log1p, x);
}
pub fn sign(x: *Tensor) Error!*Tensor {
    return ops.unary(.sign, x);
}

/// Test-only hooks for `src/tensor/stock_test.zig`; empty in non-test builds so private pipeline installation stays hidden.
pub const test_hooks = if (@import("build_options").test_seams) struct {
    pub fn installPreloadedIntoForTest(map: *std.StringHashMapUnmanaged(metal.Pipeline), alloc: std.mem.Allocator, key: []const u8, p: metal.Pipeline) Error!metal.Pipeline {
        return installPreloadedInto(map, alloc, key, p);
    }
} else struct {};
