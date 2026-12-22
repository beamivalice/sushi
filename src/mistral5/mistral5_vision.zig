//! Pixtral for native consolidated checkpoints. Each call owns one image's attention domain.
const std = @import("std");
const fast8 = @import("../fast8_dense.zig");
const api = @import("../tensor/api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const mw = @import("../model_weights.zig");
const st = @import("../safetensors.zig");
const io_util = @import("../io_util.zig");
const log = @import("../log.zig");
const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
const encode_media = @import("../tensor/plan/encode_media.zig");
const expectError = @import("../test_expect.zig").expectError;
const Arr = api.Arr;
const Allocator = std.mem.Allocator;
const d = 2048;
const heads = 16;
const hd = 128;
const ff = 6144;
const layers = 30;
const eps = 1e-5;
pub const patch = 14;
pub const merge = 2;
pub const edge = 1540;
pub const features = 3 * patch * patch;
pub const image_id = 10;
pub const break_id = 12;
pub const end_id = 13;

pub const VisionConfig = struct {
    dim: u32,
    norm_eps: f32 = eps,
    vision_encoder: Encoder,

    pub const Encoder = struct {
        hidden_size: u32,
        intermediate_size: u32,
        num_hidden_layers: u32,
        num_attention_heads: u32,
        num_channels: u32,
        patch_size: u32,
        max_image_size: u32,
        spatial_merge_size: u32,
        rope_theta: f32,
        add_pre_mm_projector_layer_norm: bool,
        mm_projector_id: enum { patch_merge },
        adapter_bias: bool,
        projector_gelu_tanh_approximate: bool,
        image_token_id: u32,
        image_break_token_id: u32,
        image_end_token_id: u32,
    };
    const supported: Encoder = .{
        .hidden_size = d,
        .intermediate_size = ff,
        .num_hidden_layers = layers,
        .num_attention_heads = heads,
        .num_channels = 3,
        .patch_size = patch,
        .max_image_size = edge,
        .spatial_merge_size = merge,
        .rope_theta = 10000,
        .add_pre_mm_projector_layer_norm = true,
        .mm_projector_id = .patch_merge,
        .adapter_bias = false,
        .projector_gelu_tanh_approximate = true,
        .image_token_id = image_id,
        .image_break_token_id = break_id,
        .image_end_token_id = end_id,
    };

    pub fn init(dim: u32, norm_eps: f32) !VisionConfig {
        if ((dim != 3072 and dim != 5632) or !(norm_eps > 0) or !std.math.isFinite(norm_eps)) return error.InvalidVisionConfig;
        return .{ .dim = dim, .norm_eps = norm_eps, .vision_encoder = supported };
    }

    pub fn parseParamsJson(a: Allocator, bytes: []const u8) !VisionConfig {
        const parsed = try std.json.parseFromSlice(VisionConfig, a, bytes, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        return parsed.value.validated();
    }

    fn validated(v: VisionConfig) !VisionConfig {
        if (!std.meta.eql(v.vision_encoder, supported)) return error.InvalidVisionConfig;
        return init(v.dim, v.norm_eps);
    }

    pub fn parseParamsObject(a: Allocator, obj: std.json.ObjectMap) !VisionConfig {
        const parsed = try std.json.parseFromValue(VisionConfig, a, .{ .object = obj }, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        return parsed.value.validated();
    }

    pub fn apply(self: VisionConfig, config: anytype) void {
        config.has_vision = true;
        config.image_token_id = image_id;
        config.qv_depth = layers;
        config.qv_hidden = d;
        config.qv_heads = heads;
        config.qv_head_dim = hd;
        config.qv_intermediate = ff;
        config.qv_patch = patch;
        config.qv_temporal_patch = 1;
        config.qv_merge = merge;
        config.qv_out_hidden = self.dim;
        config.qv_min_pixels = patch * patch * merge * merge;
        config.qv_max_pixels = edge * edge;
    }
};

pub fn rowsOf(h: u32, w: u32) !usize {
    if (h == 0 or w == 0 or h > edge / patch or w > edge / patch or h % merge != 0 or w % merge != 0) return error.InvalidImageGrid;
    return (h / merge) * (w / merge);
}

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
                try shards.put(aa, path.string, .{ .file = file, .header = try st.readHeaderFile(io, aa, file) });
            }
            const shard = shards.getPtr(path.string).?;
            const e = shard.header.find(spec.name) orelse return error.MissingVisionWeights;
            const quantized = !is_scale and spec.isLinear() and e.wire_dtype == .i8;
            const dtype: st.WireDtype = if (is_scale) .f16 else if (quantized) .i8 else .bf16;
            const bytes = if (quantized) spec.bytes() / 2 else spec.bytes();
            if (e.wire_dtype != dtype or !std.mem.eql(c_int, e.shape, spec.dims()) or e.nbytes != bytes) return error.InvalidVisionWeight;
            reads.appendAssumeCapacity(.{
                .spec = spec,
                .file = shard.file,
                .offset = shard.header.data_start + e.offset,
                .slot = try arena.reserve(bytes),
                .bytes = bytes,
                .dtype = dtype.toTensor(),
            });
            if (!quantized) break;
            spec = try weight.scaleSpec(aa);
            is_scale = true;
        }
    }
    try arena.allocateRegions();
    for (reads.items) |r| {
        const dst = arena.sliceBytes(r.slot, r.bytes);
        if (try r.file.readPositionalAll(io, dst, r.offset) != dst.len) return error.TruncatedVisionWeight;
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

fn tables(a: Allocator, o: *Ops, h: u32, w: u32) !Rope {
    const n = h * w;
    const plane = n * (hd / 2);
    const buf = try a.alloc(f32, 2 * plane);
    defer a.free(buf);
    for (0..hd / 2) |j| {
        const freq = angle(1, 1, j);
        for (0..n) |i| {
            const t = freq * @as(f32, @floatFromInt(if (j < hd / 4) i / w else i % w));
            buf[i * 64 + j] = @cos(t);
            buf[plane + i * 64 + j] = @sin(t);
        }
    }
    const shape = [_]c_int{ @intCast(n), 1, 64, 1 };
    return .{ .cos = try o.own(try api.newData(buf.ptr, &shape, .float32)), .sin = try o.own(try api.newData(buf[plane..].ptr, &shape, .float32)) };
}

fn linear(o: *Ops, x: Arr, weight: Arr, sc: Arr) !Arr {
    if (sc.ctx != null) return o.own(try fast8.linear(o.s, x, weight, sc));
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
pub fn scratchBytes(n: u64, dim: u32) u64 {
    if (n > (edge / patch) * (edge / patch)) return std.math.maxInt(u64);
    const b = n * d * 2;
    const f = n * ff * 4;
    const common = n * (hd * 4 + features * 2) + 2 * b; // RoPE, patch cast, projection, initial norm
    const rotate_peak = 4 * b + 2 * b + 11 * b; // x, norm, Q/K, rotated Q, pair operations
    const q: u64 = @min(n, stripe);
    const scores = 3 * heads * q * n * 4; // dot, scale, softmax
    const attn = 5 * b + 6 * b + b + scores + q * d * (4 + 4 + 2);
    const ffn = 5 * b + 3 * f / 2 + 5 * f; // residuals, norm, down, output; BF16 and FP32 intermediates
    const adapter = 3 * b + b / 4 + (n / 4) * dim * (3 * 2 + 10 * 4);
    return common + @max(rotate_peak, attn, ffn, adapter);
}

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

    pub fn init(a: Allocator, v: VisionConfig, weights: *const mw.Weights) !Tower {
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
        try self.warmEngine();
        return self;
    }
    pub fn deinit(self: *Tower) void {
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
    pub fn warmEngine(self: *const Tower) !void {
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
            api.engine.room(&.{ zeros.len * @sizeOf(f32), @intCast(scratchBytes(n, self.v.dim)) });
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
        api.engine.room(&.{
            @as(usize, heads) * @as(usize, @intCast(rows)) * keys * @sizeOf(f32) * 2,
            @as(usize, heads) * keys * hd * @sizeOf(f32),
            @as(usize, heads) * @as(usize, @intCast(rows)) * hd * @sizeOf(f32),
        });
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

    /// Raster patches [N,3*14*14] in CHW order -> owned BF16 [N/4,dim].
    pub fn encode(self: *const Tower, patches: Arr, h: u32, w: u32) !Arr {
        return self.encodeBlocks(patches, h, w, layers);
    }

    fn encodeBlocks(self: *const Tower, patches: Arr, h: u32, w: u32, num_blocks: usize) !Arr {
        const rows = try rowsOf(h, w);
        const n: c_int = @intCast(h * w);
        const scope = api.enter(api.stream());
        defer scope.end();
        if (!std.mem.eql(c_int, api.getShape(patches), &.{ n, features })) return error.InvalidVisionPatches;
        var o: Ops = .{ .s = api.stream() };
        defer o.deinit();
        const r = try tables(self.a, &o, h, w);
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

test "mistral5 Pixtral: a tower deinit + init from the same weights encodes byte-identically (dynamic attach)" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const t = std.testing;
    const a = t.allocator;
    const v = try VisionConfig.init(3072, eps);
    var tmp = std.heap.ArenaAllocator.init(a);
    defer tmp.deinit();
    const specs = try manifest(tmp.allocator(), v);
    var weights = mw.Weights.init(a);
    defer weights.deinit();
    {
        const scope = api.enter(api.stream());
        defer scope.end();
        for (specs) |*spec| {
            const arr = try api.zeros(spec.dims(), .bfloat16);
            errdefer api.free(arr);
            const key = try a.dupe(u8, spec.name);
            errdefer a.free(key);
            try weights.map.putNoClobber(key, arr);
        }
    }
    const patches = blk: {
        const scope = api.enter(api.stream());
        defer scope.end();
        break :blk try api.zeros(&.{ 4, features }, .float32);
    };
    defer api.free(patches);

    var tower1 = try Tower.init(a, v, &weights);
    const out1 = try tower1.encodeBlocks(patches, 2, 2, 1);
    const got1 = try a.dupe(u16, try api.data(u16, out1));
    defer a.free(got1);
    api.free(out1);
    tower1.deinit();

    // A settled manifest holding this tower's marker, as a later load settles: pipelines are already made.
    const registry = @import("../tensor/pipeline_registry.zig");
    var key_buf: [64]u8 = undefined;
    const marker_key = try a.dupe(u8, try Tower.warmMarkerKey(v, "bf16", &key_buf));
    defer a.free(marker_key);
    try registry.putMarker(.{ .kind = .marker, .function = "vision tower", .key = marker_key });
    registry.settleMarkers(true);

    const warms_before = Tower.warms;
    var tower2 = try Tower.init(a, v, &weights);
    defer tower2.deinit();
    try t.expectEqual(warms_before, Tower.warms);
    const out2 = try tower2.encodeBlocks(patches, 2, 2, 1);
    defer api.free(out2);
    try t.expectEqualSlices(u16, got1, try api.data(u16, out2));
}

/// One-shard pack holding only the vision tensors `describeVision` emits for the Nano fixture
/// config, zero-filled past the safetensors header (sparse): enough for a `--vision-dynamic`
/// attach, which reads the tower alone (`Plan.initVision`), with no trunk tensors on disk.
fn buildDynamicVisionPack(io: std.Io, aa: Allocator, dir: std.Io.Dir, cfg: anytype) !void {
    const load = @import("mistral5_load.zig");
    const schema = @import("mistral5_weights.zig");
    const store = @import("mistral5_store.zig");
    const fixtures = @import("mistral5_fixtures.zig");
    const Config = @import("mistral5_config.zig").Config;
    cfg.* = try Config.parseParamsJson(aa, fixtures.config);
    var w = load.TestWriter{ .aa = aa };
    try w.hdr.appendSlice(aa, "{");
    try w.idx.appendSlice(aa, "{\"weight_map\":{");
    try schema.describeVision(cfg, &w);
    try w.hdr.appendSlice(aa, "}");
    try w.idx.appendSlice(aa, "}}");
    try dir.writeFile(io, .{ .sub_path = store.index_name, .data = w.idx.items });
    var f = try dir.createFile(io, "s.safetensors", .{});
    defer f.close(io);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, w.hdr.items.len, .little);
    try f.writePositionalAll(io, &len_buf, 0);
    try f.writePositionalAll(io, w.hdr.items, 8);
    try f.setLength(io, 8 + w.hdr.items.len + w.offset);
}

/// A valid one-tensor shard with no vision weights at all.
fn writeDynamicTinyShard(io: std.Io, dir: std.Io.Dir) !void {
    const header = "{\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[3072],\"data_offsets\":[0,6144]}}";
    try dir.writeFile(io, .{ .sub_path = "consolidated.safetensors.index.json", .data = "{\"weight_map\":{\"norm.weight\":\"s.safetensors\"}}" });
    var f = try dir.createFile(io, "s.safetensors", .{});
    defer f.close(io);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, header.len, .little);
    try f.writePositionalAll(io, &len_buf, 0);
    try f.writePositionalAll(io, header, 8);
    try f.setLength(io, 8 + header.len + 6144);
}

test "mistral5 Pixtral dynamic VisionEncoder attach/detach refcount maps once and releases at zero" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const MistralConfig = @import("mistral5_config.zig").Config;
    var cfg: MistralConfig = undefined;
    try buildDynamicVisionPack(io, aa, tmp.dir, &cfg);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const pack_dir = try aa.dupe(u8, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    const ModelConfig = @import("../model.zig").ModelConfig;
    var mcfg = ModelConfig{
        .model_type = "mistral5",
        .hidden_size = cfg.dim,
        .rms_norm_eps = cfg.norm_eps,
    };
    MistralConfig.set(&mcfg, cfg);
    (try VisionConfig.init(cfg.dim, cfg.norm_eps)).apply(&mcfg);
    const VisionEncoder = @import("../vision.zig").VisionEncoder;
    var enc = try VisionEncoder.initDetached(a, mcfg, pack_dir);
    defer enc.deinit();
    try t.expectEqual(@as(u32, 0), enc.dynamic.?.refs);
    try t.expect(enc.tower == null);
    try enc.attach();
    try t.expectEqual(@as(u32, 1), enc.dynamic.?.refs);
    try t.expect(enc.tower != null);
    try t.expect(enc.dynamic.?.weights != null);
    const first_patch = enc.dynamic.?.weights.?.get("vision_encoder.patch_conv.weight").?;
    const warms_after_first = Tower.warms;
    try enc.attach();
    try t.expectEqual(@as(u32, 2), enc.dynamic.?.refs);
    // The second attach counts only: no re-map of the weights and no re-warm of the tower.
    try t.expectEqual(warms_after_first, Tower.warms);
    try t.expectEqual(first_patch.ctx, enc.dynamic.?.weights.?.get("vision_encoder.patch_conv.weight").?.ctx);
    enc.detach();
    try t.expectEqual(@as(u32, 1), enc.dynamic.?.refs);
    try t.expect(enc.tower != null);
    try t.expect(enc.dynamic.?.weights != null);
    enc.detach();
    try t.expectEqual(@as(u32, 0), enc.dynamic.?.refs);
    try t.expect(enc.tower == null);
    try t.expect(enc.dynamic.?.weights == null);
    // A third detach is a no-op: refs must not underflow and nothing is freed twice.
    enc.detach();
    try t.expectEqual(@as(u32, 0), enc.dynamic.?.refs);
    try t.expect(enc.tower == null);
    try t.expect(enc.dynamic.?.weights == null);
}

test "mistral5 Pixtral dynamic VisionEncoder deinit while attached releases refs and weights" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const MistralConfig = @import("mistral5_config.zig").Config;
    var cfg: MistralConfig = undefined;
    try buildDynamicVisionPack(io, aa, tmp.dir, &cfg);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const pack_dir = try aa.dupe(u8, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    const ModelConfig = @import("../model.zig").ModelConfig;
    var mcfg = ModelConfig{
        .model_type = "mistral5",
        .hidden_size = cfg.dim,
        .rms_norm_eps = cfg.norm_eps,
    };
    MistralConfig.set(&mcfg, cfg);
    (try VisionConfig.init(cfg.dim, cfg.norm_eps)).apply(&mcfg);
    const VisionEncoder = @import("../vision.zig").VisionEncoder;
    var enc = try VisionEncoder.initDetached(a, mcfg, pack_dir);
    var done = false;
    defer if (!done) enc.deinit();
    try enc.attach();
    try enc.attach();
    try t.expectEqual(@as(u32, 2), enc.dynamic.?.refs);
    enc.deinit();
    done = true;
    try t.expectEqual(@as(u32, 0), enc.dynamic.?.refs);
    try t.expect(enc.dynamic.?.weights == null);
    try t.expect(enc.tower == null);
}

test "mistral5 Pixtral dynamic VisionEncoder failed attach leaves no tower, weights or refs" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const fixtures = @import("mistral5_fixtures.zig");
    const MistralConfig = @import("mistral5_config.zig").Config;
    const cfg = try MistralConfig.parseParamsJson(aa, fixtures.config);
    const ModelConfig = @import("../model.zig").ModelConfig;
    var mcfg = ModelConfig{
        .model_type = "mistral5",
        .hidden_size = cfg.dim,
        .rms_norm_eps = cfg.norm_eps,
    };
    MistralConfig.set(&mcfg, cfg);
    (try VisionConfig.init(cfg.dim, cfg.norm_eps)).apply(&mcfg);
    const VisionEncoder = @import("../vision.zig").VisionEncoder;

    // A claimed mistral5 pack with no vision tensors: the plan fails before anything is mapped.
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeDynamicTinyShard(io, tmp.dir);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tiny_dir = try aa.dupe(u8, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    var enc = try VisionEncoder.initDetached(a, mcfg, tiny_dir);
    defer enc.deinit();
    try expectError(error.MissingWeight, enc.attach());
    try t.expectEqual(@as(u32, 0), enc.dynamic.?.refs);
    try t.expect(enc.tower == null);
    try t.expect(enc.dynamic.?.weights == null);

    // No arch claims a default config, so its tower loader refuses with MissingVisionWeights
    // before touching the directory at all.
    var tmp2 = t.tmpDir(.{});
    defer tmp2.cleanup();
    var path_buf2: [std.fs.max_path_bytes]u8 = undefined;
    const empty_dir = try aa.dupe(u8, path_buf2[0..try tmp2.dir.realPath(io, &path_buf2)]);
    var enc2 = try VisionEncoder.initDetached(a, ModelConfig{}, empty_dir);
    defer enc2.deinit();
    try expectError(error.MissingVisionWeights, enc2.attach());
    try t.expectEqual(@as(u32, 0), enc2.dynamic.?.refs);
    try t.expect(enc2.tower == null);
    try t.expect(enc2.dynamic.?.weights == null);
}
