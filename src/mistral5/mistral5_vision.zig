//! Pixtral for native consolidated checkpoints. Each call owns one image's attention domain.
const std = @import("std");
const fast8 = @import("../fast8_dense.zig");
const api = @import("../tensor/api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const mw = @import("../model_weights.zig");
const st = @import("../safetensors.zig");
const expert_io = @import("../expert_io_types.zig");
const io_util = @import("../io_util.zig");
const log = @import("../log.zig");
const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
const encode_media = @import("../tensor/plan/encode_media.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const expectError = @import("../test_expect.zig").expectError;
const Arr = api.Arr;
const Allocator = std.mem.Allocator;
const d = 2048;
const heads = 16;
const hd = 128;
const ff = 6144;
const layers = 30;
const eps = 1e-5;
const types = @import("mistral5_types.zig");
pub const patch = types.vision_patch;
pub const merge = types.vision_merge;
pub const edge = types.vision_edge;
pub const features = types.vision_features;
pub const image_id = types.vision_image_id;
pub const break_id = types.vision_break_id;
pub const end_id = types.vision_end_id;

pub const VisionConfig = types.VisionConfig;
pub const rowsOf = types.visionRowsOf;

// The same manifest drives validation, resident billing, positional reads and tower binding.
const count = 6 + layers * 9;
const Spec = struct {
    name: []const u8,
    shape: [4]c_int,
    fn dims(self: *const Spec) []const c_int {
        return self.shape[0..(std.mem.indexOfScalar(c_int, &self.shape, 0) orelse 4)];
    }
    fn isLinear(self: *const Spec) bool {
        return self.dims().len == 2 and @rem(self.shape[1], 128) == 0;
    }
    fn scaleSpec(self: *const Spec, a: Allocator) !Spec {
        return .{
            .name = try std.mem.concat(a, u8, &.{ self.name[0 .. self.name.len - ".weight".len], ".scales" }),
            .shape = .{ @divExact(self.shape[1], 128), self.shape[0], 0, 0 },
        };
    }
    fn bytes(self: *const Spec) usize {
        var n: usize = 2;
        for (self.dims()) |s| n *= @intCast(s);
        return n;
    }
};

fn manifest(a: Allocator, v: VisionConfig) ![]Spec {
    _ = try v.validated();
    const out = try a.alloc(Spec, count);
    const dim: c_int = @intCast(v.dim);
    out[0] = .{ .name = "vision_encoder.patch_conv.weight", .shape = .{ d, 3, patch, patch } };
    out[1] = .{ .name = "vision_encoder.ln_pre.weight", .shape = .{ d, 0, 0, 0 } };
    out[2] = .{ .name = "pre_mm_projector_norm.weight", .shape = .{ d, 0, 0, 0 } };
    out[3] = .{ .name = "patch_merger.merging_layer.weight", .shape = .{ d, d * 4, 0, 0 } };
    out[4] = .{ .name = "vision_language_adapter.w_in.weight", .shape = .{ dim, d, 0, 0 } };
    out[5] = .{ .name = "vision_language_adapter.w_out.weight", .shape = .{ dim, dim, 0, 0 } };
    const suffixes = [_]Spec{
        .{ .name = "attention_norm", .shape = .{ d, 0, 0, 0 } },
        .{ .name = "attention.wq", .shape = .{ d, d, 0, 0 } },
        .{ .name = "attention.wk", .shape = .{ d, d, 0, 0 } },
        .{ .name = "attention.wv", .shape = .{ d, d, 0, 0 } },
        .{ .name = "attention.wo", .shape = .{ d, d, 0, 0 } },
        .{ .name = "ffn_norm", .shape = .{ d, 0, 0, 0 } },
        .{ .name = "feed_forward.w1", .shape = .{ ff, d, 0, 0 } },
        .{ .name = "feed_forward.w2", .shape = .{ d, ff, 0, 0 } },
        .{ .name = "feed_forward.w3", .shape = .{ ff, d, 0, 0 } },
    };
    for (0..layers) |i| for (suffixes, 0..) |s, j| {
        out[6 + i * suffixes.len + j] = .{ .name = try std.fmt.allocPrint(a, "vision_encoder.transformer.layers.{d}.{s}.weight", .{ i, s.name }), .shape = s.shape };
    };
    return out;
}

/// Add to a trunk map only after all reads succeed. Keys and retained slabs move together.
pub fn loadInto(io: std.Io, model_dir: []const u8, v: VisionConfig, dst: *mw.Weights) !void {
    var dir = try std.Io.Dir.cwd().openDir(io, model_dir, .{});
    defer dir.close(io);
    var src = try loadWeights(io, dst.allocator, dir, v);
    errdefer src.deinit();
    var names = src.map.keyIterator();
    while (names.next()) |name| if (dst.map.contains(name.*)) return error.DuplicateVisionWeight;
    try dst.map.ensureUnusedCapacity(src.map.count());
    var it = src.map.iterator();
    while (it.next()) |e| dst.map.putAssumeCapacityNoClobber(e.key_ptr.*, e.value_ptr.*);
    src.map.deinit();
}

/// Reads just the tower directly into Cooler slabs. The caller owns the returned weight map.
pub fn loadWeights(io: std.Io, a: Allocator, dir: std.Io.Dir, v: VisionConfig) !mw.Weights {
    var tmp = std.heap.ArenaAllocator.init(a);
    defer tmp.deinit();
    const aa = tmp.allocator();
    return loadSpecs(io, a, aa, dir, try manifest(aa, v));
}

fn loadSpecs(io: std.Io, a: Allocator, aa: Allocator, dir: std.Io.Dir, specs: []const Spec) !mw.Weights {
    const raw = try dir.readFileAlloc(io, "consolidated.safetensors.index.json", aa, .limited(64 << 20));
    const root = try std.json.parseFromSliceLeaky(std.json.Value, aa, raw, .{});
    if (root != .object) return error.InvalidSafetensorsIndex;
    const map = root.object.get("weight_map") orelse return error.InvalidSafetensorsIndex;
    if (map != .object) return error.InvalidSafetensorsIndex;
    const Shard = struct { file: std.Io.File, header: st.ParsedHeader };
    var shards: std.StringHashMapUnmanaged(Shard) = .empty;
    defer {
        var it = shards.valueIterator();
        while (it.next()) |s| s.file.close(io);
    }
    const Read = struct {
        spec: Spec,
        file: std.Io.File,
        offset: u64,
        slot: mw.WeightArena.Slot,
        bytes: usize,
        dtype: api.Dtype,
    };
    var reads: std.ArrayList(Read) = .empty;
    try reads.ensureTotalCapacity(aa, 2 * specs.len);
    var arena = mw.WeightArena.init(a);
    defer arena.deinit();
    for (specs) |weight| {
        var spec = weight;
        var is_scale = false;
        while (true) {
            const path = map.object.get(spec.name) orelse return error.MissingVisionWeights;
            if (path != .string or !std.mem.endsWith(u8, path.string, ".safetensors") or std.mem.indexOfAny(u8, path.string, "/\\\x00") != null) return error.InvalidShardName;
            if (!shards.contains(path.string)) {
                const file = try dir.openFile(io, path.string, .{});
                errdefer file.close(io);
                expert_io.applyReadHints(file.handle, .{ .nocache = true, .readahead_off = false });
                try shards.put(aa, path.string, .{ .file = file, .header = try st.readHeaderFile(io, aa, file) });
            }
            const shard = shards.getPtr(path.string).?;
            const e = shard.header.find(spec.name) orelse return error.MissingVisionWeights;
            const quantized = !is_scale and spec.isLinear() and e.wire_dtype == .i8;
            const dtype: st.WireDtype = if (is_scale) .f16 else if (quantized) .i8 else .bf16;
            const bytes = if (quantized) spec.bytes() / 2 else spec.bytes();
            if (e.wire_dtype != dtype or !std.mem.eql(c_int, e.shape, spec.dims()) or e.nbytes != bytes) return error.InvalidVisionWeight;
            const data_off = std.math.add(u64, shard.header.data_start, e.offset) catch return error.TruncatedVisionWeight;
            const data_end = std.math.add(u64, data_off, bytes) catch return error.TruncatedVisionWeight;
            if (shard.header.file_size > 0 and data_end > shard.header.file_size) return error.TruncatedVisionWeight;
            reads.appendAssumeCapacity(.{
                .spec = spec,
                .file = shard.file,
                .offset = data_off,
                .slot = try arena.reserve(bytes),
                .bytes = bytes,
                .dtype = dtype.toTensor(),
            });
            if (!quantized) break;
            spec = try weight.scaleSpec(aa);
            is_scale = true;
        }
    }
    try arena.allocateRegionsUnpinned();
    const ops = try aa.alloc(expert_io.ReadOp, reads.items.len);
    for (reads.items, ops) |r, *op| {
        op.* = .{ .fd = r.file.handle, .offset = r.offset, .dst = arena.sliceBytes(r.slot, r.bytes) };
    }
    if (ops.len > 0) {
        var pool = expert_io.IoPool.init(a, expert_io.IoPool.default_workers);
        defer pool.deinit();
        pool.readBatch(ops) catch |err| switch (err) {
            error.FillReadFailed => return error.TruncatedVisionWeight,
            else => return err,
        };
    }
    try arena.commitToEngine();
    var weights = mw.Weights.init(a);
    errdefer weights.deinit();
    for (reads.items) |r| {
        const key = try a.dupe(u8, r.spec.name);
        errdefer a.free(key);
        const arr = try arena.wrapSlot(r.slot, r.bytes, r.spec.dims(), r.dtype);
        errdefer api.free(arr.array);
        try weights.map.putNoClobber(key, arr.array);
    }
    return weights;
}

pub fn angle(y: u32, x: u32, pair: usize) f32 {
    const width = pair >= hd / 4;
    const k = 2 * (pair % (hd / 4)) + @as(usize, @intFromBool(width));
    return @as(f32, @floatFromInt(if (width) x else y)) / std.math.pow(f32, 10000, @as(f32, @floatFromInt(k)) / 64);
}

pub fn rotatePair(pair: [2]f32, y: u32, x: u32, j: usize) [2]f32 {
    const theta = angle(y, x, j);
    const c = @cos(theta);
    const s = @sin(theta);
    return .{ pair[0] * c - pair[1] * s, pair[0] * s + pair[1] * c };
}

/// Output index in F.unfold order to source index in [H,W,C].
pub fn mergeIndex(i: usize, w: usize, c: usize) usize {
    const cell = i / (4 * c);
    const y = cell / (w / 2) * 2 + i % 4 / 2;
    const x = cell % (w / 2) * 2 + i % 2;
    return (y * w + x) * c + i / 4 % c;
}
const gelu_k: f32 = 0.7978845608028654;
pub fn gelu(x: f32) f32 {
    return 0.5 * x * (1 + std.math.tanh(gelu_k * (x + 0.044715 * x * x * x)));
}
const Rope = struct { cos: Arr, sin: Arr };

fn fillRope(buf: []f32, h: u32, w: u32) void {
    const n = h * w;
    const plane = n * (hd / 2);
    for (0..hd / 2) |j| {
        const freq = angle(1, 1, j);
        for (0..n) |i| {
            const t = freq * @as(f32, @floatFromInt(if (j < hd / 4) i / w else i % w));
            buf[i * 64 + j] = @cos(t);
            buf[plane + i * 64 + j] = @sin(t);
        }
    }
}

/// Small host-side LRU of RoPE cos/sin tables keyed by patch grid, bounded to two grids.
const RopeCache = struct {
    const capacity = 2;
    const Entry = struct { h: u32, w: u32, buf: []f32 };
    mu: std.Io.Mutex = .init,
    entries: [capacity]?Entry = @splat(null),
    next: usize = 0,

    fn lock(self: *RopeCache) void {
        self.mu.lockUncancelable(std.Io.Threaded.global_single_threaded.io());
    }
    fn unlock(self: *RopeCache) void {
        self.mu.unlock(std.Io.Threaded.global_single_threaded.io());
    }
    fn load(self: *RopeCache, dst: []f32, h: u32, w: u32) bool {
        self.lock();
        defer self.unlock();
        for (self.entries) |entry| {
            const e = entry orelse continue;
            if (e.h == h and e.w == w and e.buf.len == dst.len) {
                @memcpy(dst, e.buf);
                return true;
            }
        }
        return false;
    }
    fn store(self: *RopeCache, a: Allocator, src: []const f32, h: u32, w: u32) void {
        const copy = a.dupe(f32, src) catch return;
        self.lock();
        defer self.unlock();
        for (self.entries) |entry| if (entry) |e| if (e.h == h and e.w == w) {
            a.free(copy);
            return;
        };
        if (self.entries[self.next]) |old| a.free(old.buf);
        self.entries[self.next] = .{ .h = h, .w = w, .buf = copy };
        self.next = (self.next + 1) % capacity;
    }
    fn deinit(self: *RopeCache, a: Allocator) void {
        self.lock();
        defer self.unlock();
        for (&self.entries) |*entry| {
            if (entry.*) |e| a.free(e.buf);
            entry.* = null;
        }
        self.next = 0;
    }
};

fn tables(a: Allocator, o: *Ops, h: u32, w: u32) !Rope {
    const n = h * w;
    const plane = n * (hd / 2);
    const buf = try a.alloc(f32, 2 * plane);
    defer a.free(buf);
    fillRope(buf, h, w);
    const shape = [_]c_int{ @intCast(n), 1, 64, 1 };
    return .{ .cos = try o.own(try api.newData(buf.ptr, &shape, .float32)), .sin = try o.own(try api.newData(buf[plane..].ptr, &shape, .float32)) };
}

fn linear(o: *Ops, x: Arr, weight: Arr, sc: Arr) !Arr {
    if (sc.ctx != null) return o.own(try fast8.linear(o.s, x, weight, sc, .zero));
    return o.binary(.mm, x, try o.transpose(weight, &.{ 1, 0 }));
}

// Native wq/wk have adjacent real/imaginary lanes, unlike the split converted layout.
fn rotate(x: Arr, r: Rope, n: c_int) !Arr {
    var o: Ops = .{ .s = api.stream() };
    defer o.deinit();
    const pairs = try o.reshape(try o.cast(x, .float32), &.{ n, heads, 64, 2 });
    const re = try o.slice(pairs, 3, 0, 1);
    const im = try o.slice(pairs, 3, 1, 2);
    const rot = try o.concat(&.{ try o.unary(.negative, im), re }, 3);
    const y = try o.binary(.add, try o.binary(.mul, pairs, r.cos), try o.binary(.mul, rot, r.sin));
    return o.result(try o.reshape(y, &.{ n, heads, hd }));
}

const stripe = 128;

/// Peak live tensor payload by phase. The caller prices the input and destination separately.
pub const scratchBytes = types.visionScratchBytes;

fn attention(o: *Ops, q: Arr, k: Arr, v: Arr, n: c_int) !Arr {
    const exact = api.engine.exactF32();
    defer exact.end();
    const qt = try o.transpose(q, &.{ 1, 0, 2 });
    const kt = try o.transpose(k, &.{ 1, 2, 0 });
    const vt = try o.transpose(try o.reshape(try o.cast(v, .float32), &.{ n, heads, hd }), &.{ 1, 0, 2 });
    const scale = try o.scalar(1.0 / @sqrt(@as(f32, hd)), .float32);
    const max_side = edge / patch;
    var parts: [(max_side * max_side + stripe - 1) / stripe]Arr = undefined;
    var used: usize = 0;
    var lo: c_int = 0;
    while (lo < n) : (lo += stripe) {
        var chunk: Ops = .{ .s = o.s };
        defer chunk.deinit();
        const hi = @min(n, lo + stripe);
        const dot = try chunk.binary(.mm, try chunk.slice(qt, 1, lo, hi), kt);
        const p = try chunk.softmax(try chunk.binary(.mul, dot, scale), 2);
        const ctx = try chunk.binary(.mm, p, vt);
        const flat = try chunk.reshape(try chunk.transpose(ctx, &.{ 1, 0, 2 }), &.{ hi - lo, d });
        const out = try chunk.cast(flat, .bfloat16);
        // Bound outstanding score storage even on the maximum grid.
        try api.eval(out);
        parts[used] = try o.own(try chunk.result(out));
        used += 1;
    }
    return o.own(try api.concat(parts[0..used], 0));
}

fn ownShared(o: *Ops, outputs: []const Arr) !void {
    for (outputs, 0..) |out, i| {
        errdefer for (outputs[i + 1 ..]) |rest| api.free(rest);
        _ = try o.own(out);
    }
}

fn block(x: Arr, w: *const [9]Arr, s: *const [9]Arr, r: Rope, n: c_int) !Arr {
    const norm1, const wq, const wk, const wv, const wo, const norm2, const w1, const w2, const w3 = w.*;
    const residual = blk: {
        var o: Ops = .{ .s = api.stream() };
        defer o.deinit();
        const z = try o.rms(x, norm1, eps);
        var qkv: [3]Arr = undefined;
        if (s[1].ctx != null and s[2].ctx != null and s[3].ctx != null) {
            try fast8.matmulShared(o.s, z, &.{ wq, wk, wv }, &.{ s[1], s[2], s[3] }, &qkv);
            try ownShared(&o, &qkv);
        } else {
            for (&qkv, 1..) |*out, i| out.* = try linear(&o, z, w[i], s[i]);
        }
        const q = try o.own(try rotate(qkv[0], r, n));
        const k = try o.own(try rotate(qkv[1], r, n));
        const ctx = try attention(&o, q, k, qkv[2], n);
        break :blk try o.result(try o.binary(.add, x, try linear(&o, ctx, wo, s[4])));
    };
    defer api.free(residual);
    var o: Ops = .{ .s = api.stream() };
    defer o.deinit();
    const z = try o.rms(residual, norm2, eps);
    var gu: [2]Arr = undefined;
    if (s[6].ctx != null and s[8].ctx != null) {
        try fast8.matmulSharedOut(o.s, z, &.{ w1, w3 }, &.{ s[6], s[8] }, &gu, .float32);
        try ownShared(&o, &gu);
    } else {
        gu[0] = try o.cast(try linear(&o, z, w1, s[6]), .float32);
        gu[1] = try o.cast(try linear(&o, z, w3, s[8]), .float32);
    }
    const gate, const up = gu;
    const act = try o.cast(try o.binary(.mul, try o.silu(gate), up), .bfloat16);
    const out = try o.binary(.add, residual, try linear(&o, act, w2, s[7]));
    try api.eval(out);
    return o.result(out);
}

fn geluGpu(o: *Ops, input: Arr) !Arr {
    const x = try o.cast(input, .float32);
    const cube = try o.binary(.mul, x, try o.binary(.mul, x, x));
    const arg = try o.binary(.add, x, try o.binary(.mul, cube, try o.scalar(0.044715, .float32)));
    const t = try o.own(try api.unary(.tanh, try o.binary(.mul, arg, try o.scalar(gelu_k, .float32))));
    const half = try o.binary(.mul, x, try o.scalar(0.5, .float32));
    return o.cast(try o.binary(.mul, half, try o.binary(.add, t, try o.scalar(1, .float32))), .bfloat16);
}

pub const Tower = struct {
    a: Allocator,
    v: VisionConfig,
    weights: [count]Arr,
    scales: [count]Arr = @splat(api.none),
    rope_cache: RopeCache = .{},

    pub fn init(a: Allocator, v: VisionConfig, weights: *const mw.Weights) !Tower {
        return initImpl(a, v, weights, false);
    }

    pub fn initDynamic(a: Allocator, v: VisionConfig, weights: *const mw.Weights) !Tower {
        return initImpl(a, v, weights, true);
    }

    fn initImpl(a: Allocator, v: VisionConfig, weights: *const mw.Weights, dynamic_runtime: bool) !Tower {
        var tmp = std.heap.ArenaAllocator.init(a);
        defer tmp.deinit();
        var self = Tower{ .a = a, .v = v, .weights = @splat(api.none) };
        errdefer self.deinit();
        for (try manifest(tmp.allocator(), v), &self.weights, &self.scales) |*spec, *dst, *scale| {
            const x = weights.get(spec.name) orelse return error.MissingVisionWeights;
            if (!api.isOurs(x) or !std.mem.eql(c_int, api.getShape(x), spec.dims())) return error.InvalidVisionWeight;
            if (spec.isLinear() and api.dtype(x) == .int8) {
                const ss = try spec.scaleSpec(tmp.allocator());
                const sc = weights.get(ss.name) orelse return error.MissingVisionWeights;
                if (!api.isOurs(sc) or api.dtype(sc) != .float16 or !std.mem.eql(c_int, api.getShape(sc), ss.dims())) return error.InvalidVisionWeight;
                scale.* = try api.retain(sc);
            } else if (api.dtype(x) != .bfloat16) return error.InvalidVisionWeight;
            dst.* = try api.retain(x);
        }
        try self.warmEngineWith(dynamic_runtime);
        return self;
    }
    pub fn deinit(self: *Tower) void {
        self.rope_cache.deinit(self.a);
        for (&self.weights, &self.scales) |*x, *sc| {
            api.free(sc.*);
            sc.* = api.none;
            api.free(x.*);
            x.* = api.none;
        }
    }

    /// Warms that ran in this process: tests read it to verify a load from a manifest skips redundant warms.
    pub var warms: u32 = 0;

    /// Patch grids whose 1-block runs cover every FAST8/BF16 GEMV/GEMM row regime (both block `n = h*w`
    /// and adapter `rows = n/4`), non-collapsed 5D patch-merge transpose (`h >= 4, w >= 4`), and multi-stripe
    /// attention concat (`n > stripe`), so any admissible image compiles zero late pipelines after `core.seal()`.
    pub const warm_grids = [_][2]u32{
        .{ 2, 2 }, // n=4 (block BM_V=4), rows=1 (adapter BM_V=1 NR=2/4)
        .{ 2, 4 }, // n=8 (block NAX verify), rows=2 (adapter BM_V=2)
        .{ 2, 6 }, // n=12 (unaligned attention), rows=3 (adapter BM_V=3)
        .{ 4, 4 }, // n=16, rows=4 (adapter BM_V=4), non-collapsed 5D transpose (h/2>=2, w/2>=2)
        .{ 4, 6 }, // n=24 (block BM=32 unaligned), rows=6 (adapter NAX verify)
        .{ 4, 8 }, // n=32 (block BM=32 aligned), rows=8
        .{ 4, 10 }, // n=40 (block BM=64 SK>1 unaligned), rows=10
        .{ 8, 8 }, // n=64 (block BM=64 SK>1 aligned), rows=16
        .{ 8, 10 }, // n=80 (block BM=64 SK=1 unaligned), rows=20 (adapter BM=32 unaligned)
        .{ 8, 16 }, // n=128 (block BM=64 SK=1 aligned, full stripe), rows=32 (adapter BM=32 aligned)
        .{ 12, 12 }, // n=144 (2 stripes 128+16 -> multi-part concat), rows=36 (adapter BM=64 SK>1 unaligned)
        .{ 16, 16 }, // n=256 (2 full stripes), rows=64 (adapter BM=64 SK>1 aligned)
        .{ 16, 18 }, // n=288, rows=72 (adapter BM=64 SK=1 unaligned)
        .{ 16, 24 }, // n=384, rows=96 (adapter BM=64 SK=1 aligned)
    };

    /// Key count past `softmax_looped_limit` (4096) so `looped_softmax_float32` compiles before seal.
    const context_keys: u32 = 8192;

    fn codecTag(self: *const Tower) []const u8 {
        var fast8_n: usize = 0;
        var linear_n: usize = 0;
        for (self.scales, 0..) |sc, idx| {
            // Adapter linears sit at 3..5; each block's 7 linears sit at offsets 1..4 and 6..8.
            const is_lin = (idx >= 3 and idx <= 5) or (idx >= 6 and switch ((idx - 6) % 9) {
                1, 2, 3, 4, 6, 7, 8 => true,
                else => false,
            });
            if (!is_lin) continue;
            linear_n += 1;
            if (sc.ctx != null) fast8_n += 1;
        }
        if (fast8_n == 0) return "bf16";
        if (fast8_n == linear_n) return "fast8";
        return "mixed";
    }

    /// Formats the Cooler pipeline manifest warm marker key for this tower's geometry and weight codec.
    pub fn warmMarkerKey(v: VisionConfig, codec: []const u8, buf: []u8) ![]const u8 {
        _ = try v.validated();
        return std.fmt.bufPrint(buf, "mistral5/{s}/{d}/w1", .{ codec, v.dim }) catch return error.InvalidVisionConfig;
    }

    /// Precompiles all Cooler vision pipelines (1-block encodes over `warm_grids`, media write/scatter
    /// ops, and >4096-key looped softmax) before `core.seal()` so the first image request compiles none.
    /// A settled manifest holding this tower's marker skips the warm.
    pub fn warmEngine(self: *Tower) !void {
        return self.warmEngineWith(false);
    }

    fn warmEngineWith(self: *Tower, dynamic_runtime: bool) !void {
        if (!api.engine.isEnabled()) return;
        var key_buf: [64]u8 = undefined;
        const key = try warmMarkerKey(self.v, self.codecTag(), &key_buf);
        if (cooler_pipelines.takeVisionWarmMarker(key)) return;
        warms += 1;
        const making = @import("../arch/handle.zig").making(true).?;
        defer making.end();
        var clock = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
        const made_before = api.engine.pipelinesMade().count;
        const es = api.stream();
        for (warm_grids, 0..) |hw, gi| {
            const h = hw[0];
            const w = hw[1];
            const n: usize = @as(usize, h) * w;
            const zeros = try self.a.alloc(f32, n * features);
            defer self.a.free(zeros);
            @memset(zeros, 0);
            if (!api.core_mod.dryOn()) {
                api.engine.room(&.{ zeros.len * @sizeOf(f32), @intCast(scratchBytes(n, self.v.dim)) });
            }
            const patches = blk: {
                const scope = api.enter(es);
                defer scope.end();
                break :blk try api.newData(zeros.ptr, &.{ @intCast(n), features }, .float32);
            };
            defer api.free(patches);
            const out = try self.encodeBlocks(patches, h, w, 1);
            defer api.free(out);
            if (gi == 0) try self.warmMediaPaths(es, out);
        }
        try self.warmContext(context_keys);
        api.engine.trim();
        log.info("[vision] mistral5 engine tower warmed: {d} pipelines, {d} ms\n", .{
            api.engine.pipelinesMade().count - made_before,
            clock.read() / std.time.ns_per_ms,
        });
        if (dynamic_runtime) {
            cooler_pipelines.markWarmedVisionKey(key);
        } else {
            cooler_pipelines.recordVisionWarmMarker(key);
        }
    }

    /// Zero-SSD-I/O, zero-GPU-RAM dry phantom warm for load-time dynamic vision (`init_dry_tower_for_plan`):
    /// skips immediately on a warm manifest or already-warmed process key, and on cold boot compiles all
    /// Pixtral PSOs under `core.beginRecording(.{ .dry = ... })` + `DryMakesGuard` before `core.seal(true)`.
    pub fn warmEngineDry(a: Allocator, v: VisionConfig, use_fast8: bool) !void {
        if (!api.engine.isEnabled()) return;
        const codec: []const u8 = if (use_fast8) "fast8" else "bf16";
        var key_buf: [64]u8 = undefined;
        const key = try warmMarkerKey(v, codec, &key_buf);
        if (cooler_pipelines.takeVisionWarmMarker(key)) return;
        warms += 1;
        const making = @import("../arch/handle.zig").making(true).?;
        defer making.end();
        const dry_makes = plan_api.DryMakesGuard.begin();
        defer dry_makes.end();
        var clock = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
        const made_before = api.engine.pipelinesMade().count;
        const es = api.stream();

        {
            var rec = plan_api.Recorder.begin(a);
            defer rec.deinit();
            var driver: plan_api.Driver = .{ .gpa = a };
            defer driver.deinit();
            try api.core_mod.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
            defer api.core_mod.endRecording() catch {};

            var tmp = std.heap.ArenaAllocator.init(a);
            defer tmp.deinit();
            const specs = try manifest(tmp.allocator(), v);

            var self = Tower{ .a = a, .v = v, .weights = @splat(api.none) };
            defer self.deinit();
            {
                const scope = api.enter(es);
                defer scope.end();
                for (specs[0..15], 0..) |*spec, idx| {
                    const quant = use_fast8 and spec.isLinear();
                    self.weights[idx] = try api.zeros(spec.dims(), if (quant) .int8 else .bfloat16);
                    if (quant) {
                        const ss = try spec.scaleSpec(tmp.allocator());
                        self.scales[idx] = try api.zeros(ss.dims(), .float16);
                    }
                }
                for (15..count) |idx| {
                    const src_idx = 6 + (idx - 6) % 9;
                    self.weights[idx] = try api.retain(self.weights[src_idx]);
                    if (self.scales[src_idx].ctx != null) self.scales[idx] = try api.retain(self.scales[src_idx]);
                }
            }
            for (warm_grids, 0..) |hw, gi| {
                const h = hw[0];
                const w = hw[1];
                const n: c_int = @intCast(@as(u32, h) * w);
                const patches = blk: {
                    const scope = api.enter(es);
                    defer scope.end();
                    break :blk try api.zeros(&.{ n, features }, .float32);
                };
                defer api.free(patches);
                const out = try self.encodeBlocks(patches, h, w, 1);
                defer api.free(out);
                if (gi == 0) try self.warmMediaPaths(es, out);
            }
            try self.warmContext(context_keys);
        }

        log.info("[vision] mistral5 engine tower dry-warmed ({s}): {d} pipelines, {d} ms\n", .{
            codec,
            api.engine.pipelinesMade().count - made_before,
            clock.read() / std.time.ns_per_ms,
        });
        cooler_pipelines.recordVisionWarmMarker(key);
    }

    /// Warms `encode_media.writeRows` (3D BF16 sliceUpdate/copyInto), `mistral5_media.scatter`'s
    /// `take(bf16, uint32, 0)` (needed on STQ packs whose FAST8/FAST6 embeddings never call `take`),
    /// and the `>16`-part BF16 concat fallback used by `attention` when `n > 2048`.
    fn warmMediaPaths(self: *const Tower, es: api.Stream, row_2d: Arr) !void {
        const scope = api.enter(es);
        defer scope.end();
        var media = try encode_media.makeMedia(self.v.dim, 2, .bfloat16);
        defer api.free(media);
        const rows_3d = try api.reshape(row_2d, &.{ 1, 1, @intCast(self.v.dim) });
        defer api.free(rows_3d);
        try encode_media.writeRows(&media, 0, rows_3d, self.v.dim, es);
        try encode_media.writeRows(&media, 1, rows_3d, self.v.dim, es);

        var o: Ops = .{ .s = es };
        defer o.deinit();
        const idx = [_]u32{ 0, 0 };
        const take_idx = try o.own(try api.newData(&idx, &.{idx.len}, .uint32));
        const gathered = try o.take(row_2d, take_idx, 0);
        try api.eval(gathered);

        var tiny: [17]Arr = undefined;
        const unit = try o.own(try api.zeros(&.{ 1, 4 }, .bfloat16));
        @memset(&tiny, unit);
        const joined = try o.concat(&tiny, 0);
        try api.eval(joined);
    }

    /// Warms `looped_softmax_float32` (>4096 keys) and exact-f32 context matmul for large Pixtral grids (up to 110x110).
    fn warmContext(self: *const Tower, keys: u32) !void {
        _ = self;
        const rows: c_int = 4;
        const k: c_int = @intCast(keys);
        const es = api.stream();
        if (!api.core_mod.dryOn()) {
            api.engine.room(&.{
                @as(usize, heads) * @as(usize, @intCast(rows)) * keys * @sizeOf(f32) * 2,
                @as(usize, heads) * keys * hd * @sizeOf(f32),
                @as(usize, heads) * @as(usize, @intCast(rows)) * hd * @sizeOf(f32),
            });
        }
        const scope = api.enter(es);
        defer scope.end();
        const exact = api.engine.exactF32();
        defer exact.end();
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const scores = try o.own(try api.zeros(&.{ heads, rows, k }, .float32));
        const vt = try o.own(try api.zeros(&.{ heads, k, hd }, .float32));
        const p = try o.softmax(scores, 2);
        const ctx = try o.binary(.mm, p, vt);
        try api.eval(ctx);
    }

    fn ropeTables(self: *Tower, o: *Ops, h: u32, w: u32) !Rope {
        const n = h * w;
        const plane = n * (hd / 2);
        const buf = try self.a.alloc(f32, 2 * plane);
        defer self.a.free(buf);
        if (!self.rope_cache.load(buf, h, w)) {
            fillRope(buf, h, w);
            self.rope_cache.store(self.a, buf, h, w);
        }
        const shape = [_]c_int{ @intCast(n), 1, 64, 1 };
        return .{ .cos = try o.own(try api.newData(buf.ptr, &shape, .float32)), .sin = try o.own(try api.newData(buf[plane..].ptr, &shape, .float32)) };
    }

    /// Raster patches [N,3*14*14] in CHW order -> owned BF16 [N/4,dim].
    pub fn encode(self: *Tower, patches: Arr, h: u32, w: u32) !Arr {
        return self.encodeBlocks(patches, h, w, layers);
    }

    fn encodeBlocks(self: *Tower, patches: Arr, h: u32, w: u32, num_blocks: usize) !Arr {
        const rows = try rowsOf(h, w);
        const n: c_int = @intCast(h * w);
        const scope = api.enter(api.stream());
        defer scope.end();
        if (!std.mem.eql(c_int, api.getShape(patches), &.{ n, features })) return error.InvalidVisionPatches;
        var o: Ops = .{ .s = api.stream() };
        defer o.deinit();
        const r = try self.ropeTables(&o, h, w);
        const conv = try o.reshape(self.weights[0], &.{ d, features });
        const projected = try linear(&o, try o.cast(patches, .bfloat16), conv, api.none);
        var x = try o.result(try o.rms(projected, self.weights[1], eps));
        defer api.free(x);
        for (0..num_blocks) |i| {
            const next = try block(x, self.weights[6 + 9 * i ..][0..9], self.scales[6 + 9 * i ..][0..9], r, n);
            api.free(x);
            x = next;
        }
        const norm = try o.rms(x, self.weights[2], self.v.norm_eps);
        const grid = try o.reshape(norm, &.{ @intCast(h / 2), 2, @intCast(w / 2), 2, d });
        const unfolded = try o.reshape(try o.transpose(grid, &.{ 0, 2, 4, 1, 3 }), &.{ @intCast(rows), 4 * d });
        const merged = try linear(&o, unfolded, self.weights[3], self.scales[3]);
        const hidden = try geluGpu(&o, try linear(&o, merged, self.weights[4], self.scales[4]));
        const out = try linear(&o, hidden, self.weights[5], self.scales[5]);
        try api.eval(out);
        return o.result(out);
    }
};

test "mistral5 Pixtral rope cache copies exact tables and evicts the oldest grid" {
    const a = std.testing.allocator;
    var cache: RopeCache = .{};
    defer cache.deinit(a);
    const h: u32 = 4;
    const w: u32 = 6;
    const plane = h * w * (hd / 2);
    const src = try a.alloc(f32, 2 * plane);
    defer a.free(src);
    fillRope(src, h, w);
    const dst = try a.alloc(f32, 2 * plane);
    defer a.free(dst);
    try std.testing.expect(!cache.load(dst, h, w));
    cache.store(a, src, h, w);
    try std.testing.expect(cache.load(dst, h, w));
    try std.testing.expectEqualSlices(f32, src, dst);
    try std.testing.expect(!cache.load(dst, h + 1, w));
    cache.store(a, src, h + 1, w);
    cache.store(a, src, h + 2, w);
    try std.testing.expect(!cache.load(dst, h, w));
    try std.testing.expect(cache.load(dst, h + 1, w));
    try std.testing.expect(cache.load(dst, h + 2, w));
}

test "mistral5 Pixtral adjacent complex pairs use alternating height and width frequencies" {
    const t = std.testing;
    const rotated = rotatePair(.{ 1, 2 }, 1, 0, 0);
    try t.expectApproxEqAbs(@as(f32, -1.1426397), rotated[0], 1e-6);
    try t.expectApproxEqAbs(@as(f32, 1.9220756), rotated[1], 1e-6);
    try t.expectEqual([2]f32{ 1, 2 }, rotatePair(.{ 1, 2 }, 1, 0, 32));
    try t.expectApproxEqAbs(@as(f32, 2), angle(2, 3, 0), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 1.4997884), angle(2, 3, 1), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 2.597893), angle(2, 3, 32), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.0003464346), angle(2, 3, 63), 1e-8);
}

test "mistral5 Pixtral unfold orders channels before 2x2 offsets" {
    const expected = [_]usize{ 0, 2, 8, 10, 1, 3, 9, 11, 4, 6, 12, 14, 5, 7, 13, 15 };
    for (expected, 0..) |want, i| try std.testing.expectEqual(want, mergeIndex(i, 4, 2));
}

test "mistral5 Pixtral tanh GELU" {
    try std.testing.expectApproxEqAbs(@as(f32, -0.158808), gelu(-1), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.954598), gelu(2), 1e-6);
}

test "mistral5 Pixtral config and consolidated manifest at both adapter widths" {
    const a = std.testing.allocator;
    var tmp = std.heap.ArenaAllocator.init(a);
    defer tmp.deinit();
    for ([_]u32{ 3072, 5632 }) |dim| {
        const fixture = try std.json.Stringify.valueAlloc(tmp.allocator(), try VisionConfig.init(dim, 1e-5), .{});
        const v = try VisionConfig.parseParamsJson(a, fixture);
        const obj = try std.json.parseFromSliceLeaky(std.json.Value, tmp.allocator(), fixture, .{});
        try std.testing.expectEqual(v, try VisionConfig.parseParamsObject(a, obj.object));
        const specs = try manifest(tmp.allocator(), v);
        try std.testing.expectEqual(276, specs.len);
        try std.testing.expectEqualSlices(c_int, &.{ @intCast(dim), 2048 }, specs[4].dims());
        try std.testing.expectEqualSlices(c_int, &.{ @intCast(dim), @intCast(dim) }, specs[5].dims());
        var bytes: u64 = 0;
        for (specs) |*s| bytes += s.bytes();
        try std.testing.expectEqual(@as(u64, 3339231232) + 2 * (dim - 3072) * (dim + 3072 + 2048), bytes);
        var bad = v;
        bad.vision_encoder.spatial_merge_size = 1;
        try expectError(error.InvalidVisionConfig, bad.validated());
    }
}

test "mistral5 maximum Pixtral grid has bounded score scratch" {
    const n = 110 * 110;
    try std.testing.expectEqual(3025, try rowsOf(110, 110));
    try expectError(error.InvalidImageGrid, rowsOf(112, 2));
    const peak = scratchBytes(n, 5632);
    try std.testing.expect(peak >= 3 * heads * stripe * n * 4);
    try std.testing.expect(peak < heads * n * n * 4);
    try std.testing.expectEqual(std.math.maxInt(u64), scratchBytes(n + 1, 5632));
}

test "mistral5 Pixtral FAST8 block matches dequantized BF16" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    var o: Ops = .{ .s = api.stream() };
    defer o.deinit();
    var tmp = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer tmp.deinit();
    const a = tmp.allocator();
    const specs = try manifest(a, try VisionConfig.init(3072, eps));
    var rng = std.Random.DefaultPrng.init(5678);
    const buf = try a.alloc(i8, ff * d);
    const scales = try a.alloc(f16, ff * d / 128);
    var w: [9]Arr = undefined;
    var s: [9]Arr = @splat(api.none);
    var ref: [9]Arr = undefined;
    const ones: [d]u16 = @splat(0x3f80);
    for (specs[6..15], 0..) |*spec, i| {
        if (!spec.isLinear()) {
            w[i] = try o.own(try api.newData(&ones, &.{d}, .bfloat16));
            ref[i] = w[i];
            continue;
        }
        const n = spec.shape[0];
        const k = spec.shape[1];
        rng.random().bytes(std.mem.sliceAsBytes(buf[0..@intCast(n * k)]));
        for (scales) |*sc| sc.* = @floatCast((0.5 + rng.random().float(f32)) * 0.00025);
        w[i] = try o.own(try api.newData(buf.ptr, spec.dims(), .int8));
        s[i] = try o.own(try api.newData(scales.ptr, &.{ @divExact(k, 128), n }, .float16));
        ref[i] = try o.own(try fast8.dequantizeChunk(o.s, w[i], s[i], 0, n));
    }
    var input: [8 * d]f32 = undefined;
    for (&input) |*v| v.* = rng.random().float(f32) * 2 - 1;
    const x = try o.cast(try o.own(try api.newData(&input, &.{ 8, d }, .float32)), .bfloat16);
    const r = try tables(a, &o, 2, 4);
    const y = try o.cast(try o.own(try block(x, &w, &s, r, 8)), .float32);
    const baseline = try o.cast(try o.own(try block(x, &ref, &@as([9]Arr, @splat(api.none)), r, 8)), .float32);
    var aa: f64 = 0;
    var bb: f64 = 0;
    var ab: f64 = 0;
    var err: f64 = 0;
    for (try api.data(f32, y), try api.data(f32, baseline)) |u, v| {
        aa += u * u;
        bb += v * v;
        ab += u * v;
        err += (u - v) * (u - v);
    }
    try std.testing.expect(@sqrt(err / bb) < 0.03);
    try std.testing.expect(ab / @sqrt(aa * bb) > 0.999);
}

test "mistral5 Pixtral standalone shard loads FAST8 scales alongside BF16" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const index =
        \\{"weight_map":{"a.weight":"v.safetensors","a.scales":"v.safetensors","b.weight":"v.safetensors"}}
    ;
    const header =
        \\{"a.weight":{"dtype":"I8","shape":[1,128],"data_offsets":[0,128]},"a.scales":{"dtype":"F16","shape":[1,1],"data_offsets":[128,130]},"b.weight":{"dtype":"BF16","shape":[1,128],"data_offsets":[130,386]}}
    ;
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, header.len, .little);
    const payload: [386]u8 = @splat(1);
    try tmp.dir.writeFile(io, .{ .sub_path = "consolidated.safetensors.index.json", .data = index });
    try tmp.dir.writeFile(io, .{ .sub_path = "v.safetensors", .data = &(len ++ header.* ++ payload) });
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var weights = try loadSpecs(io, std.testing.allocator, arena.allocator(), tmp.dir, &.{
        .{ .name = "a.weight", .shape = .{ 1, 128, 0, 0 } },
        .{ .name = "b.weight", .shape = .{ 1, 128, 0, 0 } },
    });
    defer weights.deinit();
    try std.testing.expectEqual(api.Dtype.int8, api.dtype(weights.get("a.weight").?));
    try std.testing.expectEqual(api.Dtype.float16, api.dtype(weights.get("a.scales").?));
    try std.testing.expectEqual(api.Dtype.bfloat16, api.dtype(weights.get("b.weight").?));
}

test "mistral5 Pixtral warmMarkerKey and warm_grids cover every row regime and 5D transpose (#1203)" {
    const t = std.testing;
    const nano = try VisionConfig.init(3072, eps);
    const flash = try VisionConfig.init(5632, eps);
    var b0: [64]u8 = undefined;
    var b1: [64]u8 = undefined;
    var b2: [64]u8 = undefined;
    const k_bf16 = try Tower.warmMarkerKey(nano, "bf16", &b0);
    const k_f8 = try Tower.warmMarkerKey(nano, "fast8", &b1);
    const k_flash = try Tower.warmMarkerKey(flash, "bf16", &b2);
    try t.expect(!std.mem.eql(u8, k_bf16, k_f8));
    try t.expect(!std.mem.eql(u8, k_bf16, k_flash));

    var seen_rows: [4]bool = @splat(false);
    var has_5d_transpose = false;
    var has_multi_stripe = false;
    var block_verify = false;
    var block_bm32_u = false;
    var block_bm32_a = false;
    var block_bm64_sk_u = false;
    var block_bm64_sk_a = false;
    var block_bm64_nosk_u = false;
    var block_bm64_nosk_a = false;
    var adapter_verify = false;
    var adapter_bm32_u = false;
    var adapter_bm32_a = false;
    var adapter_bm64_sk_u = false;
    var adapter_bm64_sk_a = false;
    var adapter_bm64_nosk_u = false;
    var adapter_bm64_nosk_a = false;

    for (Tower.warm_grids) |hw| {
        const h = hw[0];
        const w = hw[1];
        const rows = try rowsOf(h, w);
        const n: usize = @as(usize, h) * w;
        if (rows >= 1 and rows <= 4) seen_rows[rows - 1] = true;
        if (h >= 4 and w >= 4) has_5d_transpose = true;
        if (n > stripe) has_multi_stripe = true;

        if (n >= 5 and n <= 16) block_verify = true;
        if (n >= 17 and n <= 32 and n % 32 != 0) block_bm32_u = true;
        if (n >= 17 and n <= 32 and n % 32 == 0) block_bm32_a = true;
        if (n >= 33 and n <= 64 and n % 32 != 0) block_bm64_sk_u = true;
        if (n >= 33 and n <= 64 and n % 32 == 0) block_bm64_sk_a = true;
        if (n > 64 and n % 32 != 0) block_bm64_nosk_u = true;
        if (n > 64 and n % 32 == 0) block_bm64_nosk_a = true;

        if (rows >= 5 and rows <= 16) adapter_verify = true;
        if (rows >= 17 and rows <= 32 and rows % 32 != 0) adapter_bm32_u = true;
        if (rows >= 17 and rows <= 32 and rows % 32 == 0) adapter_bm32_a = true;
        if (rows >= 33 and rows <= 64 and rows % 32 != 0) adapter_bm64_sk_u = true;
        if (rows >= 33 and rows <= 64 and rows % 32 == 0) adapter_bm64_sk_a = true;
        if (rows > 64 and rows % 32 != 0) adapter_bm64_nosk_u = true;
        if (rows > 64 and rows % 32 == 0) adapter_bm64_nosk_a = true;
    }

    for (seen_rows) |s| try t.expect(s);
    try t.expect(has_5d_transpose);
    try t.expect(has_multi_stripe);
    try t.expect(block_verify and block_bm32_u and block_bm32_a and block_bm64_sk_u and block_bm64_sk_a and block_bm64_nosk_u and block_bm64_nosk_a);
    try t.expect(adapter_verify and adapter_bm32_u and adapter_bm32_a and adapter_bm64_sk_u and adapter_bm64_sk_a and adapter_bm64_nosk_u and adapter_bm64_nosk_a);
}

test "mistral5 Pixtral warmEngine precompiles all pipelines so post-seal encode compiles zero late PSOs (#1203)" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const a = std.testing.allocator;
    const v = try VisionConfig.init(3072, eps);
    var tmp = std.heap.ArenaAllocator.init(a);
    defer tmp.deinit();
    const specs = try manifest(tmp.allocator(), v);

    for ([_]bool{ false, true }) |use_fast8| {
        var weights = mw.Weights.init(a);
        defer weights.deinit();
        {
            const scope = api.enter(api.stream());
            defer scope.end();
            // Share layer 0's zero buffers across layers 1..29 so the test stays compact (~120 MB).
            var layer0_w: [9]Arr = @splat(api.none);
            var layer0_s: [9]Arr = @splat(api.none);
            for (specs, 0..) |*spec, idx| {
                const quant = use_fast8 and spec.isLinear();
                const arr = if (idx >= 15) try api.retain(layer0_w[(idx - 6) % 9]) else try api.zeros(spec.dims(), if (quant) .int8 else .bfloat16);
                errdefer api.free(arr);
                if (idx >= 6 and idx < 15) layer0_w[idx - 6] = arr;
                const key = try a.dupe(u8, spec.name);
                errdefer a.free(key);
                try weights.map.putNoClobber(key, arr);
                if (quant) {
                    const ss = try spec.scaleSpec(tmp.allocator());
                    const sc = if (idx >= 15) try api.retain(layer0_s[(idx - 6) % 9]) else try api.zeros(ss.dims(), .float16);
                    errdefer api.free(sc);
                    if (idx >= 6 and idx < 15) layer0_s[idx - 6] = sc;
                    const skey = try a.dupe(u8, ss.name);
                    errdefer a.free(skey);
                    try weights.map.putNoClobber(skey, sc);
                }
            }
        }
        var tower = try Tower.init(a, v, &weights);
        defer tower.deinit();
        api.engine.seal(true);
        defer api.engine.seal(false);
        const late_before = api.engine.latePipelines();
        // Cover 224x224 (16x16), non-square unaligned (10x14), minimal (2x2), and >4096-key / >16-stripe (64x66).
        for ([_][2]u32{ .{ 16, 16 }, .{ 10, 14 }, .{ 2, 2 }, .{ 64, 66 } }) |hw| {
            const n: c_int = @intCast(@as(u32, hw[0]) * hw[1]);
            const patches = blk: {
                const scope = api.enter(api.stream());
                defer scope.end();
                break :blk try api.zeros(&.{ n, features }, .float32);
            };
            defer api.free(patches);
            const out = try tower.encodeBlocks(patches, hw[0], hw[1], 1);
            api.free(out);
        }
        try std.testing.expectEqual(late_before, api.engine.latePipelines());
    }
}

test "mistral5 Pixtral: dynamic attach/encode/detach 3x loop (FAST8) is zero-leak, bit-exact with resident, and compiles 0 late PSOs" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    cooler_pipelines.clearWarmedVisionKeysForTest();
    defer cooler_pipelines.clearWarmedVisionKeysForTest();

    const a = std.testing.allocator;
    const io = std.testing.io;
    const metal = @import("../metal.zig");
    const model_mod = @import("../model.zig");
    const v = try VisionConfig.init(3072, eps);
    var tmp_arena = std.heap.ArenaAllocator.init(a);
    defer tmp_arena.deinit();
    const ta = tmp_arena.allocator();
    const specs = try manifest(ta, v);

    // Build a compact FAST8 Pixtral safetensors shard: layers 1..29 alias layer 0's payload offsets
    // so the shard is only ~96 MB on disk instead of 1.7 GB while exercising the real loadSpecs +
    // allocateRegionsUnpinned + Tower.initDynamic + detach path.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    var idx_json: std.ArrayList(u8) = .empty;
    defer idx_json.deinit(a);
    var payload_len: u64 = 0;
    const Off = struct { lo: u64, hi: u64 };
    var layer0_w_off: [9]Off = undefined;
    var layer0_s_off: [9]Off = undefined;

    try hdr.append(a, '{');
    try idx_json.appendSlice(a, "{\"weight_map\":{");
    var first_entry = true;
    for (specs, 0..) |*spec, idx| {
        const quant = spec.isLinear();
        var elems: u64 = 1;
        for (spec.dims()) |dv| elems *= @intCast(dv);
        const w_bytes: u64 = elems * (if (quant) @as(u64, 1) else 2);
        const w_off: Off = if (idx >= 15) layer0_w_off[(idx - 6) % 9] else blk: {
            const o = Off{ .lo = payload_len, .hi = payload_len + w_bytes };
            payload_len += w_bytes;
            if (idx >= 6 and idx < 15) layer0_w_off[idx - 6] = o;
            break :blk o;
        };
        if (!first_entry) {
            try hdr.append(a, ',');
            try idx_json.append(a, ',');
        }
        first_entry = false;
        try idx_json.appendSlice(a, try std.fmt.allocPrint(ta, "\"{s}\":\"model-00001-of-00001.safetensors\"", .{spec.name}));
        try hdr.appendSlice(a, try std.fmt.allocPrint(ta, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ spec.name, if (quant) "I8" else "BF16" }));
        for (spec.dims(), 0..) |dv, di| {
            if (di > 0) try hdr.append(a, ',');
            try hdr.appendSlice(a, try std.fmt.allocPrint(ta, "{d}", .{dv}));
        }
        try hdr.appendSlice(a, try std.fmt.allocPrint(ta, "],\"data_offsets\":[{d},{d}]}}", .{ w_off.lo, w_off.hi }));
        if (quant) {
            const ss = try spec.scaleSpec(ta);
            var s_elems: u64 = 1;
            for (ss.dims()) |dv| s_elems *= @intCast(dv);
            const s_bytes: u64 = s_elems * 2;
            const s_off: Off = if (idx >= 15) layer0_s_off[(idx - 6) % 9] else blk: {
                const o = Off{ .lo = payload_len, .hi = payload_len + s_bytes };
                payload_len += s_bytes;
                if (idx >= 6 and idx < 15) layer0_s_off[idx - 6] = o;
                break :blk o;
            };
            try idx_json.appendSlice(a, try std.fmt.allocPrint(ta, ",\"{s}\":\"model-00001-of-00001.safetensors\"", .{ss.name}));
            try hdr.appendSlice(a, try std.fmt.allocPrint(ta, ",\"{s}\":{{\"dtype\":\"F16\",\"shape\":[", .{ss.name}));
            for (ss.dims(), 0..) |dv, di| {
                if (di > 0) try hdr.append(a, ',');
                try hdr.appendSlice(a, try std.fmt.allocPrint(ta, "{d}", .{dv}));
            }
            try hdr.appendSlice(a, try std.fmt.allocPrint(ta, "],\"data_offsets\":[{d},{d}]}}", .{ s_off.lo, s_off.hi }));
        }
    }
    try hdr.append(a, '}');
    try idx_json.appendSlice(a, "}}");
    try tmp.dir.writeFile(io, .{ .sub_path = "consolidated.safetensors.index.json", .data = idx_json.items });

    // Write sparse-backed shard with deterministic non-zero header + zero payload (valid FAST8 + BF16 weights).
    {
        var f = try tmp.dir.createFile(io, "model-00001-of-00001.safetensors", .{});
        defer f.close(io);
        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, hdr.items.len, .little);
        try f.writePositionalAll(io, &len_buf, 0);
        try f.writePositionalAll(io, hdr.items, 8);
        const zero_tail = [_]u8{0};
        try f.writePositionalAll(io, &zero_tail, 8 + hdr.items.len + payload_len - 1);
    }

    // 1. Cold dry PSO warmup (0 SSD I/O) before seal.
    try Tower.warmEngineDry(a, v, true);

    // 2. Resident reference encode.
    const ref_bytes: []u8 = blk: {
        var res_w = try loadSpecs(io, a, ta, tmp.dir, specs);
        defer res_w.deinit();
        var res_tower = try Tower.init(a, v, &res_w);
        defer res_tower.deinit();
        const n: c_int = 4 * 4;
        const patches = pblk: {
            const scope = api.enter(api.stream());
            defer scope.end();
            break :pblk try api.zeros(&.{ n, features }, .float32);
        };
        defer api.free(patches);
        const out = try res_tower.encodeBlocks(patches, 4, 4, 1);
        defer api.free(out);
        try api.eval(out);
        const raw = try api.data(u8, out);
        break :blk try a.dupe(u8, raw);
    };
    defer a.free(ref_bytes);

    api.engine.close();
    metal.commitResident();
    api.engine.trim();

    api.engine.seal(true);
    defer api.engine.seal(false);

    const regions0 = mw.ownedRegionCount();
    const owned0 = model_mod.shared().owned_bytes.load(.monotonic);
    const mapped0 = api.core_mod.mappedTotal();
    const pool0 = api.core_mod.poolTotal();
    const late0 = api.engine.latePipelines();

    // 3. 3x dynamic attach -> encode -> bit-exact parity -> deterministic zero-leak detach -> 0 late PSOs!
    for (0..3) |_| {
        var dyn_w = try loadSpecs(io, a, ta, tmp.dir, specs);
        var dyn_tower = try Tower.initDynamic(a, v, &dyn_w);
        {
            const n: c_int = 4 * 4;
            const patches = pblk: {
                const scope = api.enter(api.stream());
                defer scope.end();
                break :pblk try api.zeros(&.{ n, features }, .float32);
            };
            defer api.free(patches);
            const out = try dyn_tower.encodeBlocks(patches, 4, 4, 1);
            defer api.free(out);
            try api.eval(out);
            const raw = try api.data(u8, out);
            try std.testing.expectEqualSlices(u8, ref_bytes, raw);
        }
        api.engine.close();
        dyn_tower.deinit();
        dyn_w.deinit();
        metal.commitResident();
        api.engine.trim();

        try std.testing.expectEqual(regions0, mw.ownedRegionCount());
        try std.testing.expectEqual(owned0, model_mod.shared().owned_bytes.load(.monotonic));
        try std.testing.expectEqual(mapped0, api.core_mod.mappedTotal());
        try std.testing.expectEqual(pool0, api.core_mod.poolTotal());
        try std.testing.expectEqual(late0, api.engine.latePipelines());
    }
}
