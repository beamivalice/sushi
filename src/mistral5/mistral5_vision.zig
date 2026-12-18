//! Pixtral for native consolidated checkpoints. Each call owns one image's attention domain.
const std = @import("std");
const fast8 = @import("../fast8_dense.zig");
const api = @import("../tensor/api.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const mw = @import("../model_weights.zig");
const st = @import("../safetensors.zig");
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

pub fn residentBytes(a: Allocator, v: VisionConfig) !u64 {
    var tmp = std.heap.ArenaAllocator.init(a);
    defer tmp.deinit();
    var sizes: [count]u64 = undefined;
    for (try manifest(tmp.allocator(), v), &sizes) |*s, *size| size.* = s.bytes();
    return mw.WeightArena.plannedMappedBytes(&sizes);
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
                .dtype = dtype.toMlx(),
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

    /// Raster patches [N,3*14*14] in CHW order -> owned BF16 [N/4,dim].
    pub fn encode(self: *const Tower, patches: Arr, h: u32, w: u32) !Arr {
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
        for (0..layers) |i| {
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
        try std.testing.expectError(error.InvalidVisionConfig, bad.validated());
    }
}

test "mistral5 maximum Pixtral grid has bounded score scratch" {
    const n = 110 * 110;
    try std.testing.expectEqual(3025, try rowsOf(110, 110));
    try std.testing.expectError(error.InvalidImageGrid, rowsOf(112, 2));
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
