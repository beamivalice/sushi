//! GLM-5.3-Flash vision tower and padded CLIP image processor.
//! Matches HF transformers/models/glm5_next/{modeling,image_processing}_glm5_next.py.
const std = @import("std");
const mlx = @import("../mlx.zig");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const base = @import("glm5_model.zig");
const common = @import("../vision_common.zig");
const Arr = mlx.mlx_array;
const Ops = base.Ops;
pub const Resized = common.Resized;
pub const QUERY_CHUNK: u64 = 256;
const MEAN = [3]f32{ 0.48145466, 0.4578275, 0.40821073 };
const STD = [3]f32{ 0.26862954, 0.26130258, 0.27577711 };

fn alignPixels(value: u32, factor: u32) u32 {
    return ((value - 1) / factor + 1) * factor;
}

fn alignFrames(frames: u32, temporal: u32) u64 {
    return @intFromFloat(@max(
        @as(f64, @floatFromInt(temporal)),
        common.roundHalfEven(@as(f64, @floatFromInt(frames)) / @as(f64, @floatFromInt(temporal))) * @as(f64, @floatFromInt(temporal)),
    ));
}

/// HF's aligned canvas; budgets count merged spatiotemporal tokens.
pub fn smartResize(frames: u32, height: u32, width: u32, temporal: u32, factor: u32, min_tokens: u32, max_tokens: u32) Resized {
    std.debug.assert(frames > 0 and height > 0 and width > 0 and temporal > 0 and factor > 0 and max_tokens > 0);
    const aligned_frames = alignFrames(frames, temporal);
    const pixels_per_token: u64 = @as(u64, temporal) * factor * factor;
    const min_pixels = @as(u64, min_tokens) * pixels_per_token;
    const max_pixels = @as(u64, max_tokens) * pixels_per_token;
    var h = alignPixels(height, factor);
    var w = alignPixels(width, factor);
    if (aligned_frames * h * w < min_pixels) {
        const scale = @sqrt(@as(f64, @floatFromInt(min_pixels)) / (@as(f64, @floatFromInt(aligned_frames)) * @as(f64, @floatFromInt(height)) * @as(f64, @floatFromInt(width))));
        h = alignPixels(@intFromFloat(@max(1, @ceil(@as(f64, @floatFromInt(height)) * scale))), factor);
        w = alignPixels(@intFromFloat(@max(1, @ceil(@as(f64, @floatFromInt(width)) * scale))), factor);
    }
    if (aligned_frames * h * w > max_pixels) {
        var low: u32 = 1;
        var high = height;
        h = factor;
        w = factor;
        while (low <= high) {
            const content_h = low + (high - low) / 2;
            const content_w: u32 = @intCast(@max(1, @as(u64, width) * content_h / height));
            const candidate_h = alignPixels(content_h, factor);
            const candidate_w = alignPixels(content_w, factor);
            if (aligned_frames * candidate_h * candidate_w <= max_pixels) {
                h = candidate_h;
                w = candidate_w;
                low = content_h + 1;
            } else high = content_h - 1;
        }
    }
    return .{ .h = h, .w = w };
}

/// Aspect-preserving bicubic content resize, right/bottom black padding, CLIP normalization.
pub fn resizeNormalizedChw(a: std.mem.Allocator, dst: []f32, rgb: []const u8, sh: u32, sw: u32, dh: u32, dw: u32, frames: u32, temporal: u32, factor: u32, min_tokens: u32) !void {
    if (sh == 0 or sw == 0 or dh == 0 or dw == 0 or frames == 0 or temporal == 0 or factor == 0 or dst.len != @as(usize, dh) * dw * 3) return error.InvalidImageDimensions;
    var scale = @min(@as(f64, @floatFromInt(dh)) / @as(f64, @floatFromInt(sh)), @as(f64, @floatFromInt(dw)) / @as(f64, @floatFromInt(sw)));
    const aligned_frames = alignFrames(frames, temporal);
    if (aligned_frames * sh * sw >= @as(u64, temporal) * factor * factor * min_tokens) scale = @min(1, scale);
    const ch: u32 = @intFromFloat(@max(1, @min(@as(f64, @floatFromInt(dh)), @floor(@as(f64, @floatFromInt(sh)) * scale))));
    const cw: u32 = @intFromFloat(@max(1, @min(@as(f64, @floatFromInt(dw)), @floor(@as(f64, @floatFromInt(sw)) * scale))));
    const resized = try common.resizeRgbU8(a, rgb, sh, sw, ch, cw, .bicubic);
    defer a.free(resized);
    const plane = @as(usize, dh) * dw;
    if (ch == dh and cw == dw) {
        common.normalizeRgbU8ToChw(dst, resized, MEAN, STD);
        return;
    }
    const pad_val = [3]f32{ -MEAN[0] / STD[0], -MEAN[1] / STD[1], -MEAN[2] / STD[2] };
    const src_stride = @as(usize, cw) * 3;
    for (0..ch) |y| {
        const row_off = y * dw;
        common.normalizeRgbU8Planes(
            dst[row_off..][0..cw],
            dst[plane + row_off ..][0..cw],
            dst[2 * plane + row_off ..][0..cw],
            resized[y * src_stride ..][0..src_stride],
            MEAN,
            STD,
        );
        if (cw < dw) {
            inline for (0..3) |c| @memset(dst[c * plane + row_off + cw ..][0 .. dw - cw], pad_val[c]);
        }
    }
    if (ch < dh) {
        const tail_off = @as(usize, ch) * dw;
        const tail_len = @as(usize, dh - ch) * dw;
        inline for (0..3) |c| @memset(dst[c * plane + tail_off ..][0..tail_len], pad_val[c]);
    }
}

const Projection = struct {
    linear: base.Linear,
    bias: ?Arr = null,
    fn load(weights: *const model_weights.Weights, prefix: []const u8, input: u32, output: u32, with_bias: bool) !Projection {
        const linear = try base.Linear.load(weights, prefix, input);
        if (linear.output != output) return error.InvalidGlmVisionWeights;
        var buf: [256]u8 = undefined;
        const bias = weights.get(try std.fmt.bufPrint(&buf, "{s}.bias", .{prefix}));
        if (with_bias and bias == null) return error.MissingVisionWeights;
        if (bias) |b| if (!std.mem.eql(c_int, mlx.getShape(b), &.{@intCast(output)})) return error.InvalidGlmVisionWeights;
        return .{ .linear = linear, .bias = bias };
    }
    fn apply(self: Projection, ops: *Ops, x: Arr) !Arr {
        const out = try self.linear.apply(ops, x);
        return if (self.bias) |b| ops.binary(.add, out, b) else out;
    }
};
const Mlp = struct {
    gate: Projection,
    up: Projection,
    down: Projection,
    fn load(weights: *const model_weights.Weights, prefix: []const u8, input: u32, middle: u32, with_bias: bool) !Mlp {
        var b: [256]u8 = undefined;
        return .{
            .gate = try Projection.load(weights, try std.fmt.bufPrint(&b, "{s}.gate_proj", .{prefix}), input, middle, with_bias),
            .up = try Projection.load(weights, try std.fmt.bufPrint(&b, "{s}.up_proj", .{prefix}), input, middle, with_bias),
            .down = try Projection.load(weights, try std.fmt.bufPrint(&b, "{s}.down_proj", .{prefix}), middle, input, with_bias),
        };
    }
    fn apply(self: Mlp, ops: *Ops, x: Arr, limit: f32) !Arr {
        const gate = try self.gate.apply(ops, x);
        const up = try self.up.apply(ops, x);
        const hi = try ops.scalar(limit, mlx.mlx_array_dtype(gate));
        const lo = try ops.scalar(-limit, mlx.mlx_array_dtype(up));
        return self.down.apply(ops, try ops.binary(.mul, try ops.silu(try ops.binary(.min, gate, hi)), try ops.binary(.max, try ops.binary(.min, up, hi), lo)));
    }
};
const Block = struct { norm1: Arr, norm2: Arr, q_norm: Arr, k_norm: Arr, qkv: Projection, proj: Projection, mlp: Mlp };
fn tensor(weights: *const model_weights.Weights, prefix: []const u8, leaf: []const u8) !Arr {
    var b: [256]u8 = undefined;
    return weights.get(try std.fmt.bufPrint(&b, "{s}.{s}", .{ prefix, leaf })) orelse error.MissingVisionWeights;
}

pub const GlmVision = struct {
    allocator: std.mem.Allocator,
    config: model.ModelConfig,
    s: mlx.mlx_stream,
    blocks: []Block,
    patch: Projection,
    downsample: Projection,
    post_norm: Arr,
    merger_proj: Projection,
    merger_norm_w: Arr,
    merger_norm_b: Arr,
    merger_mlp: Mlp,

    pub fn init(a: std.mem.Allocator, cfg: model.ModelConfig, weights: *const model_weights.Weights) !GlmVision {
        const s = mlx.mlx_default_gpu_stream_new();
        errdefer _ = mlx.mlx_stream_free(s);
        const blocks = try a.alloc(Block, cfg.qv_depth);
        errdefer a.free(blocks);
        const prefix = "model.visual";
        var b: [256]u8 = undefined;
        for (blocks, 0..) |*block, i| {
            const p = try std.fmt.bufPrint(&b, "{s}.blocks.{d}", .{ prefix, i });
            var l: [256]u8 = undefined;
            block.* = .{
                .norm1 = try tensor(weights, p, "norm1.weight"),
                .norm2 = try tensor(weights, p, "norm2.weight"),
                .q_norm = try tensor(weights, p, "attn.q_norm.weight"),
                .k_norm = try tensor(weights, p, "attn.k_norm.weight"),
                .qkv = try Projection.load(weights, try std.fmt.bufPrint(&l, "{s}.attn.qkv", .{p}), cfg.qv_hidden, 3 * cfg.qv_hidden, true),
                .proj = try Projection.load(weights, try std.fmt.bufPrint(&l, "{s}.attn.proj", .{p}), cfg.qv_hidden, cfg.qv_hidden, true),
                .mlp = try Mlp.load(weights, try std.fmt.bufPrint(&l, "{s}.mlp", .{p}), cfg.qv_hidden, cfg.qv_intermediate, true),
            };
        }
        var ops = Ops{ .s = s };
        defer ops.deinit();
        const patch_w = try tensor(weights, prefix, "patch_embed.proj.weight");
        const down_w = try tensor(weights, prefix, "downsample.weight");
        if (!std.mem.eql(c_int, mlx.getShape(patch_w), &.{ @intCast(cfg.qv_hidden), 3, @intCast(cfg.qv_temporal_patch), @intCast(cfg.qv_patch), @intCast(cfg.qv_patch) }) or
            !std.mem.eql(c_int, mlx.getShape(down_w), &.{ @intCast(cfg.qv_out_hidden), @intCast(cfg.qv_hidden), @intCast(cfg.qv_merge), @intCast(cfg.qv_merge) })) return error.InvalidGlmVisionWeights;
        const feature = 3 * cfg.qv_temporal_patch * cfg.qv_patch * cfg.qv_patch;
        const flat_patch = try ops.result(try ops.reshape(patch_w, &.{ @intCast(cfg.qv_hidden), @intCast(feature) }));
        errdefer _ = mlx.mlx_array_free(flat_patch);
        const flat_down = try ops.result(try ops.reshape(down_w, &.{ @intCast(cfg.qv_out_hidden), @intCast(cfg.qv_hidden * cfg.qv_merge * cfg.qv_merge) }));
        errdefer _ = mlx.mlx_array_free(flat_down);
        return .{
            .allocator = a,
            .config = cfg,
            .s = s,
            .blocks = blocks,
            .patch = .{ .linear = base.Linear.of(flat_patch, .{ .ctx = null }, .{ .ctx = null }, @intCast(feature), @intCast(cfg.qv_hidden)), .bias = try tensor(weights, prefix, "patch_embed.proj.bias") },
            .downsample = .{ .linear = base.Linear.of(flat_down, .{ .ctx = null }, .{ .ctx = null }, @intCast(cfg.qv_hidden * cfg.qv_merge * cfg.qv_merge), @intCast(cfg.qv_out_hidden)), .bias = try tensor(weights, prefix, "downsample.bias") },
            .post_norm = try tensor(weights, prefix, "post_layernorm.weight"),
            .merger_proj = try Projection.load(weights, "model.visual.merger.proj", cfg.qv_out_hidden, cfg.qv_out_hidden, false),
            .merger_norm_w = try tensor(weights, prefix, "merger.post_projection_norm.weight"),
            .merger_norm_b = try tensor(weights, prefix, "merger.post_projection_norm.bias"),
            .merger_mlp = try Mlp.load(weights, "model.visual.merger", cfg.qv_out_hidden, cfg.vision_proj_intermediate, false),
        };
    }
    pub fn deinit(self: *GlmVision) void {
        _ = mlx.mlx_array_free(self.patch.linear.w);
        _ = mlx.mlx_array_free(self.downsample.linear.w);
        self.allocator.free(self.blocks);
        _ = mlx.mlx_stream_free(self.s);
    }

    const Rope = struct {
        cos: Arr,
        sin: Arr,
        fn deinit(r: Rope) void {
            _ = mlx.mlx_array_free(r.cos);
            _ = mlx.mlx_array_free(r.sin);
        }
    };
    fn rope(self: *GlmVision, gh: u32, gw: u32) !Rope {
        const cfg = self.config;
        const n: usize = @as(usize, gh) * gw;
        const d: usize = cfg.qv_head_dim;
        const cos = try self.allocator.alloc(f32, n * d);
        defer self.allocator.free(cos);
        const sin = try self.allocator.alloc(f32, n * d);
        defer self.allocator.free(sin);
        try fillRopeHost(self.allocator, gh, gw, d, cfg.qv_merge, cfg.vision_rope_theta, cos, sin);
        return .{
            .cos = mlx.mlx_array_new_data(cos.ptr, &[_]c_int{ @intCast(n), 1, @intCast(d) }, 3, .float32),
            .sin = mlx.mlx_array_new_data(sin.ptr, &[_]c_int{ @intCast(n), 1, @intCast(d) }, 3, .float32),
        };
    }

    fn fillRopeHost(
        allocator: std.mem.Allocator,
        gh: u32,
        gw: u32,
        d: usize,
        merge: u32,
        rope_theta: f32,
        cos: []f32,
        sin: []f32,
    ) !void {
        const quarter = d / 4;
        const half = d / 2;
        if (gh == 0 or gw == 0 or quarter == 0) return;

        const inv = try allocator.alloc(f32, quarter);
        defer allocator.free(inv);
        for (0..quarter) |j| {
            inv[j] = std.math.pow(f32, rope_theta, -@as(f32, @floatFromInt(2 * j)) / @as(f32, @floatFromInt(half)));
        }
        const row_cos = try allocator.alloc(f32, @as(usize, gh) * quarter);
        defer allocator.free(row_cos);
        const row_sin = try allocator.alloc(f32, @as(usize, gh) * quarter);
        defer allocator.free(row_sin);
        const col_cos = try allocator.alloc(f32, @as(usize, gw) * quarter);
        defer allocator.free(col_cos);
        const col_sin = try allocator.alloc(f32, @as(usize, gw) * quarter);
        defer allocator.free(col_sin);

        for (0..gh) |r| {
            const rf: f32 = @floatFromInt(r);
            for (0..quarter) |j| {
                const angle = rf * inv[j];
                row_cos[r * quarter + j] = @cos(angle);
                row_sin[r * quarter + j] = @sin(angle);
            }
        }
        for (0..gw) |c| {
            const cf: f32 = @floatFromInt(c);
            for (0..quarter) |j| {
                const angle = cf * inv[j];
                col_cos[c * quarter + j] = @cos(angle);
                col_sin[c * quarter + j] = @sin(angle);
            }
        }

        const V8 = @Vector(8, f32);
        var row: usize = 0;
        for (0..gh / merge) |by| for (0..gw / merge) |bx| for (0..merge) |dy| for (0..merge) |dx| {
            const r = by * merge + dy;
            const c = bx * merge + dx;
            const dc = cos[row * d ..][0..d];
            const ds = sin[row * d ..][0..d];
            const rc = row_cos[r * quarter ..][0..quarter];
            const rs = row_sin[r * quarter ..][0..quarter];
            const cc = col_cos[c * quarter ..][0..quarter];
            const cs = col_sin[c * quarter ..][0..quarter];
            var j: usize = 0;
            while (j + 8 <= quarter) : (j += 8) {
                const vrc: V8 = rc[j..][0..8].*;
                const vrs: V8 = rs[j..][0..8].*;
                const vcc: V8 = cc[j..][0..8].*;
                const vcs: V8 = cs[j..][0..8].*;
                dc[j..][0..8].* = vrc;
                dc[quarter + j ..][0..8].* = vcc;
                dc[half + j ..][0..8].* = vrc;
                dc[half + quarter + j ..][0..8].* = vcc;
                ds[j..][0..8].* = vrs;
                ds[quarter + j ..][0..8].* = vcs;
                ds[half + j ..][0..8].* = vrs;
                ds[half + quarter + j ..][0..8].* = vcs;
            }
            while (j < quarter) : (j += 1) {
                dc[j] = rc[j];
                dc[quarter + j] = cc[j];
                dc[half + j] = rc[j];
                dc[half + quarter + j] = cc[j];
                ds[j] = rs[j];
                ds[quarter + j] = cs[j];
                ds[half + j] = rs[j];
                ds[half + quarter + j] = cs[j];
            }
            row += 1;
        };
    }
    fn rotate(_: *GlmVision, ops: *Ops, x: Arr, r: Rope, d: c_int) !Arr {
        const f = try ops.cast(x, .float32);
        const halves = [_]Arr{ try ops.unary(.negative, try ops.slice(f, 2, @divExact(d, 2), d)), try ops.slice(f, 2, 0, @divExact(d, 2)) };
        return ops.cast(try ops.binary(.add, try ops.binary(.mul, f, r.cos), try ops.binary(.mul, try ops.concat(&halves, 2), r.sin)), mlx.mlx_array_dtype(x));
    }
    fn attention(self: *GlmVision, ops: *Ops, x: Arr, block: Block, r: Rope, n: c_int) !Arr {
        const h: c_int = @intCast(self.config.qv_heads);
        const d: c_int = @intCast(self.config.qv_head_dim);
        const qkv = try ops.reshape(try block.qkv.apply(ops, x), &.{ n, 3, h, d });
        const q0 = try ops.rms(try ops.reshape(try ops.slice(qkv, 1, 0, 1), &.{ n, h, d }), block.q_norm, self.config.vision_eps);
        const k0 = try ops.rms(try ops.reshape(try ops.slice(qkv, 1, 1, 2), &.{ n, h, d }), block.k_norm, self.config.vision_eps);
        const q = try ops.reshape(try ops.transpose(try self.rotate(ops, q0, r, d), &.{ 1, 0, 2 }), &.{ 1, h, n, d });
        const k = try ops.reshape(try ops.transpose(try self.rotate(ops, k0, r, d), &.{ 1, 0, 2 }), &.{ 1, h, n, d });
        const v = try ops.transpose(try ops.reshape(try ops.slice(qkv, 1, 2, 3), &.{ 1, n, h, d }), &.{ 0, 2, 1, 3 });
        // Bound any fallback score sheet. Each query chunk sees every spatial key.
        var pieces = std.ArrayList(Arr).empty;
        defer {
            for (pieces.items) |piece| _ = mlx.mlx_array_free(piece);
            pieces.deinit(self.allocator);
        }
        var start: c_int = 0;
        while (start < n) : (start += @intCast(QUERY_CHUNK)) {
            var piece_ops = Ops{ .s = self.s };
            defer piece_ops.deinit();
            const queries = try piece_ops.slice(q, 2, start, @min(n, start + @as(c_int, @intCast(QUERY_CHUNK))));
            const out = try piece_ops.slot();
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(out, queries, k, v, 1 / @sqrt(@as(f32, @floatFromInt(d))), "", .{ .ctx = null }, .{ .ctx = null }, false, self.s));
            try mlx.check(mlx.mlx_array_eval(out.*));
            const piece = try piece_ops.result(out.*);
            pieces.append(self.allocator, piece) catch |err| {
                _ = mlx.mlx_array_free(piece);
                return err;
            };
        }
        const joined = try ops.concat(pieces.items, 2);
        return block.proj.apply(ops, try ops.reshape(try ops.transpose(joined, &.{ 0, 2, 1, 3 }), &.{ n, h * d }));
    }
    pub fn forward(self: *GlmVision, patches: Arr, gh: u32, gw: u32) !Arr {
        const cfg = self.config;
        const shape = mlx.getShape(patches);
        const n: c_int = @intCast(@as(u64, gh) * gw);
        if (n == 0 or gh % cfg.qv_merge != 0 or gw % cfg.qv_merge != 0 or shape.len != 2 or shape[0] != n or shape[1] != self.patch.linear.input) return error.InvalidPatchGrid;
        const r = try self.rope(gh, gw);
        defer r.deinit();
        var x: Arr = undefined;
        {
            var ops = Ops{ .s = self.s };
            defer ops.deinit();
            x = try ops.result(try self.patch.apply(&ops, try ops.cast(patches, mlx.mlx_array_dtype(self.patch.linear.w))));
        }
        defer _ = mlx.mlx_array_free(x);
        for (self.blocks) |block| {
            var ops = Ops{ .s = self.s };
            defer ops.deinit();
            const hidden = try ops.binary(.add, x, try self.attention(&ops, try ops.rms(x, block.norm1, cfg.vision_eps), block, r, n));
            const result = try ops.binary(.add, hidden, try block.mlp.apply(&ops, try ops.rms(hidden, block.norm2, cfg.vision_eps), cfg.vision_swiglu_limit));
            try mlx.check(mlx.mlx_array_eval(result));
            _ = mlx.mlx_array_free(x);
            x = try ops.result(result);
        }
        var ops = Ops{ .s = self.s };
        defer ops.deinit();
        const merged = @divExact(n, @as(c_int, @intCast(cfg.qv_merge * cfg.qv_merge)));
        const normalized = try ops.rms(x, self.post_norm, cfg.vision_eps);
        const grouped = try ops.reshape(normalized, &.{ merged, @intCast(cfg.qv_merge), @intCast(cfg.qv_merge), @intCast(cfg.qv_hidden) });
        const down = try self.downsample.apply(&ops, try ops.reshape(try ops.transpose(grouped, &.{ 0, 3, 1, 2 }), &.{ merged, @intCast(cfg.qv_hidden * cfg.qv_merge * cfg.qv_merge) }));
        const proj = try self.merger_proj.apply(&ops, down);
        const norm = try ops.layerNorm(proj, self.merger_norm_w, self.merger_norm_b, 1e-5);
        const f = try ops.cast(norm, .float32);
        const erf = try ops.slot();
        try mlx.check(mlx.mlx_erf(erf, try ops.binary(.mul, f, try ops.scalar(1 / @sqrt(@as(f32, 2)), .float32)), self.s));
        const gelu = try ops.cast(try ops.binary(.mul, try ops.binary(.mul, f, try ops.scalar(0.5, .float32)), try ops.binary(.add, erf.*, try ops.scalar(1, .float32))), mlx.mlx_array_dtype(norm));
        const out = try ops.reshape(try self.merger_mlp.apply(&ops, gelu, cfg.vision_swiglu_limit), &.{ 1, merged, @intCast(cfg.qv_out_hidden) });
        try mlx.check(mlx.mlx_array_eval(out));
        return ops.result(out);
    }
    pub fn forwardVideo(self: *GlmVision, patches: Arr, gt: u32, gh: u32, gw: u32) !Arr {
        if (gt == 0) return error.InvalidPatchGrid;
        const n: c_int = @intCast(@as(u64, gh) * gw);
        const shape = mlx.getShape(patches);
        if (shape.len != 2 or shape[0] != @as(u64, gt) * @as(u64, @intCast(n))) return error.InvalidPatchGrid;
        var ops = Ops{ .s = self.s };
        defer ops.deinit();
        const parts = try self.allocator.alloc(Arr, gt);
        var built: usize = 0;
        defer {
            for (parts[0..built]) |part| _ = mlx.mlx_array_free(part);
            self.allocator.free(parts);
        }
        for (parts, 0..) |*part, i| {
            var slice_ops = Ops{ .s = self.s };
            defer slice_ops.deinit();
            part.* = try self.forward(try slice_ops.slice(patches, 0, @as(c_int, @intCast(i)) * n, @as(c_int, @intCast(i + 1)) * n), gh, gw);
            built += 1;
        }
        return ops.result(try ops.concat(parts, 1));
    }
};

/// Evaluated per block and per query chunk, matching the bounded execution above.
pub fn encodeScratchBytes(cfg: *const model.ModelConfig, patches: u64) u64 {
    const scores = 4 * @as(u64, cfg.qv_heads) * @min(patches, QUERY_CHUNK) * patches;
    const activations = 4 * patches * (12 * @as(u64, cfg.qv_hidden) + 6 * @as(u64, cfg.qv_intermediate));
    const merged = patches / @max(@as(u64, cfg.qv_merge) * cfg.qv_merge, 1);
    const merger = 4 * merged * (8 * @as(u64, cfg.qv_out_hidden) + 6 * @as(u64, cfg.vision_proj_intermediate));
    return (64 << 20) + scores * 13 / 10 + @max(activations, merger);
}

fn tinyConfig() model.ModelConfig {
    return .{ .glm5_vision = true, .has_vision = true, .hidden_size = 64, .qv_depth = 2, .qv_hidden = 32, .qv_heads = 4, .qv_head_dim = 8, .qv_intermediate = 48, .qv_patch = 4, .qv_temporal_patch = 2, .qv_merge = 2, .qv_out_hidden = 64, .vision_proj_intermediate = 80, .vision_swiglu_limit = 0.7 };
}
fn tinyWeights(tmp: *std.testing.TmpDir) !model_weights.Weights {
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "tiny.safetensors", .data = @embedFile("../fixtures/glm5_vision_tiny.safetensors") });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const len = try tmp.dir.realPath(std.testing.io, &buf);
    const path = try std.fmt.allocPrintSentinel(std.testing.allocator, "{s}/tiny.safetensors", .{buf[0..len]}, 0);
    defer std.testing.allocator.free(path);
    var weights = model_weights.Weights.init(std.testing.allocator);
    errdefer weights.deinit();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    try model_weights.loadSafetensorsFile(std.testing.allocator, &weights, path, cpu, true);
    return weights;
}
fn assertReference(actual: Arr, expected: Arr, stream: mlx.mlx_stream) !void {
    const cos = try common.cosineSim(actual, expected, stream);
    const ratio = try common.rmsRatio(actual, expected, stream);
    errdefer std.debug.print("[glm-vision parity] cosine={d:.7} rms_ratio={d:.7}\n", .{ cos, ratio });
    try std.testing.expect(cos > 0.99995);
    try std.testing.expect(ratio > 0.998 and ratio < 1.002);
}

test "GLM vision tiny matches original HF tower across query chunks and video groups" {
    try mlx.requireGpu();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var weights = try tinyWeights(&tmp);
    defer weights.deinit();
    var tower = try GlmVision.init(std.testing.allocator, tinyConfig(), &weights);
    defer tower.deinit();
    const out = try tower.forward(weights.get("fixture.pixel_values").?, 16, 20);
    defer _ = mlx.mlx_array_free(out);
    try std.testing.expectEqualSlices(c_int, &.{ 1, 80, 64 }, mlx.getShape(out));
    const expected = weights.get("fixture.features").?;
    try assertReference(out, expected, tower.s);
    const video = try tower.forwardVideo(weights.get("fixture.video_pixel_values").?, 2, 6, 8);
    defer _ = mlx.mlx_array_free(video);
    try std.testing.expectEqualSlices(c_int, &.{ 1, 24, 64 }, mlx.getShape(video));
    try assertReference(video, weights.get("fixture.video_features").?, tower.s);
}

test "GLM vision processor matches original HF padded canvas CLIP pixels and patch order" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var weights = try tinyWeights(&tmp);
    defer weights.deinit();
    const rgb = weights.get("fixture.rgb").?;
    try mlx.check(mlx.mlx_array_eval(rgb));
    const rs = smartResize(2, 55, 81, 2, 8, 16, 32);
    try std.testing.expectEqual(@as(u32, 40), rs.h);
    try std.testing.expectEqual(@as(u32, 48), rs.w);
    const a = std.testing.allocator;
    const chw = try a.alloc(f32, @as(usize, rs.h) * rs.w * 3);
    defer a.free(chw);
    try resizeNormalizedChw(a, chw, mlx.mlx_array_data_uint8(rgb).?[0 .. 55 * 81 * 3], 55, 81, rs.h, rs.w, 2, 2, 8, 16);
    const patches = try a.alloc(f32, 10 * 12 * 3 * 2 * 4 * 4);
    defer a.free(patches);
    common.buildPixelValues(patches, chw, 3, rs.h, rs.w, 4, 2, 2);
    const expected = weights.get("fixture.processed_pixels").?;
    try mlx.check(mlx.mlx_array_eval(expected));
    const want = mlx.mlx_array_data_float32(expected).?[0..patches.len];
    var max_diff: f32 = 0;
    for (want, patches) |v, p| max_diff = @max(max_diff, @abs(v - p));
    errdefer std.debug.print("[glm-vision preprocessing] max_abs={d:.7}\n", .{max_diff});
    // Torchvision uint8 bicubic and Pillow's uint8 kernel differ by at most one pixel.
    try std.testing.expect(max_diff < 0.016);
    const pad_index: usize = 39 * rs.w + 47;
    for (0..3) |c| try std.testing.expectApproxEqAbs(-MEAN[c] / STD[c], chw[c * @as(usize, rs.h) * rs.w + pad_index], 1e-6);
}

test "GLM vision resize respects token floor canvas padding and large-image budget" {
    try std.testing.expectEqual(Resized{ .h = 476, .w = 672 }, smartResize(2, 450, 650, 2, 28, 16, 8000));
    const small = smartResize(2, 7, 11, 2, 28, 16, 8000);
    try std.testing.expect(small.h * small.w >= 16 * 28 * 28);
    const large = smartResize(2, 10000, 12000, 2, 28, 16, 8000);
    try std.testing.expect(large.h * large.w <= 8000 * 28 * 28);
    const video = smartResize(32, 2160, 3840, 2, 28, 16, 240000);
    try std.testing.expect(@as(u64, 16) * video.h * video.w <= 240000 * 28 * 28);
    const cfg = model.ModelConfig{ .qv_heads = 16, .qv_hidden = 1024, .qv_intermediate = 4096, .qv_out_hidden = 4096, .qv_merge = 2 };
    const bill = encodeScratchBytes(&cfg, 32000);
    try std.testing.expect(bill < 8_000_000_000);
    // Doubling a large grid doubles the bill; query chunks keep it linear in patches.
    const floor: u64 = 64 << 20;
    try std.testing.expectEqual(2 * (bill - floor), encodeScratchBytes(&cfg, 64000) - floor);
}

test "GLM vision smartResize and resizeNormalizedChw use aligned_frames for unaligned temporal floor" {
    const frames: u32 = 1;
    const temporal: u32 = 2;
    const factor: u32 = 28;
    const min_tokens: u32 = 16;
    const max_tokens: u32 = 8000;

    // 40x40 with 1 frame aligns to 2 frames: smartResize must divide min_pixels by aligned_frames (= 2),
    // giving the exact same canvas as frames = 2 instead of overshooting by sqrt(2).
    const got = smartResize(frames, 40, 40, temporal, factor, min_tokens, max_tokens);
    const aligned_ref = smartResize(temporal, 40, 40, temporal, factor, min_tokens, max_tokens);
    try std.testing.expectEqual(aligned_ref, got);
    try std.testing.expectEqual(Resized{ .h = 112, .w = 112 }, got);

    // 113x113 aligns to a 140x140 canvas; with aligned_frames = 2, 2*113*113 >= 2*28*28*16,
    // so resizeNormalizedChw must keep scale <= 1 (leaving right/bottom padding black) just like frames = 2.
    const a = std.testing.allocator;
    const sh: u32 = 113;
    const sw: u32 = 113;
    const rs = smartResize(frames, sh, sw, temporal, factor, min_tokens, max_tokens);
    try std.testing.expectEqual(Resized{ .h = 140, .w = 140 }, rs);
    const rgb = try a.alloc(u8, @as(usize, sh) * sw * 3);
    defer a.free(rgb);
    @memset(rgb, 255);
    const chw1 = try a.alloc(f32, @as(usize, rs.h) * rs.w * 3);
    defer a.free(chw1);
    const chw2 = try a.alloc(f32, @as(usize, rs.h) * rs.w * 3);
    defer a.free(chw2);
    try resizeNormalizedChw(a, chw1, rgb, sh, sw, rs.h, rs.w, frames, temporal, factor, min_tokens);
    try resizeNormalizedChw(a, chw2, rgb, sh, sw, rs.h, rs.w, temporal, temporal, factor, min_tokens);
    try std.testing.expectEqualSlices(f32, chw2, chw1);
    // Bottom-right corner is padding (black -> -MEAN[c]/STD[c]), not upscaled white content.
    const pad_idx: usize = (rs.h - 1) * rs.w + (rs.w - 1);
    for (0..3) |c| try std.testing.expectApproxEqAbs(-MEAN[c] / STD[c], chw1[c * @as(usize, rs.h) * rs.w + pad_idx], 1e-6);
}

test "GLM vision resizeNormalizedChw matches scalar CLIP reference on padded and unpadded canvases" {
    const a = std.testing.allocator;
    const extremes = [_]u8{ 0, 1, 127, 128, 254, 255 };
    const Case = struct { sh: u32, sw: u32, dh: u32, dw: u32 };
    const cases = [_]Case{
        // Unpadded fast path (ch == dh and cw == dw), including non-multiple-of-8 width.
        .{ .sh = 16, .sw = 17, .dh = 16, .dw = 17 },
        .{ .sh = 32, .sw = 32, .dh = 32, .dw = 32 },
        // Padded on right only, bottom only, and both (non-multiple-of-8 content widths).
        .{ .sh = 24, .sw = 17, .dh = 24, .dw = 24 },
        .{ .sh = 19, .sw = 32, .dh = 24, .dw = 32 },
        .{ .sh = 15, .sw = 31, .dh = 24, .dw = 40 },
    };
    for (cases) |tc| {
        const src_len = @as(usize, tc.sh) * tc.sw * 3;
        const rgb = try a.alloc(u8, src_len);
        defer a.free(rgb);
        for (rgb, 0..) |*b, i| {
            b.* = if (i < extremes.len * 3) extremes[i % extremes.len] else @truncate((i * 41 + 19) % 256);
        }
        const plane = @as(usize, tc.dh) * tc.dw;
        const got = try a.alloc(f32, plane * 3);
        defer a.free(got);
        // min_tokens = 1 so scale <= 1 keeps (ch, cw) == (sh, sw) when sh <= dh and sw <= dw.
        try resizeNormalizedChw(a, got, rgb, tc.sh, tc.sw, tc.dh, tc.dw, 2, 2, 8, 1);

        const resized = try common.resizeRgbU8(a, rgb, tc.sh, tc.sw, tc.sh, tc.sw, .bicubic);
        defer a.free(resized);
        for (0..3) |c| {
            const pad_v = -MEAN[c] / STD[c];
            for (0..tc.dh) |y| {
                for (0..tc.dw) |x| {
                    const want = if (y < tc.sh and x < tc.sw)
                        (@as(f32, @floatFromInt(resized[(y * tc.sw + x) * 3 + c])) / 255.0 - MEAN[c]) / STD[c]
                    else
                        pad_v;
                    try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got[c * plane + y * tc.dw + x])));
                }
            }
        }
    }
}

test "GlmVision.fillRopeHost matches scalar bit-for-bit across empty, sub-vector, exact, and odd-tail head dims" {
    const a = std.testing.allocator;
    const scalar = struct {
        fn run(gh: u32, gw: u32, d: usize, merge: u32, theta: f32, cos: []f32, sin: []f32) void {
            var row: usize = 0;
            for (0..gh / merge) |by| for (0..gw / merge) |bx| for (0..merge) |dy| for (0..merge) |dx| {
                for (0..d / 4) |j| {
                    const freq = std.math.pow(f32, theta, -@as(f32, @floatFromInt(2 * j)) / @as(f32, @floatFromInt(d / 2)));
                    for (0..2) |axis| {
                        const pos = if (axis == 0) by * merge + dy else bx * merge + dx;
                        const angle = @as(f32, @floatFromInt(pos)) * freq;
                        const off = axis * (d / 4) + j;
                        cos[row * d + off] = @cos(angle);
                        cos[row * d + off + d / 2] = @cos(angle);
                        sin[row * d + off] = @sin(angle);
                        sin[row * d + off + d / 2] = @sin(angle);
                    }
                }
                row += 1;
            };
        }
    }.run;

    const Case = struct { gh: u32, gw: u32, d: usize, merge: u32 };
    const cases = [_]Case{
        .{ .gh = 0, .gw = 4, .d = 64, .merge = 2 },
        .{ .gh = 4, .gw = 6, .d = 12, .merge = 2 }, // quarter = 3 (sub-vector)
        .{ .gh = 4, .gw = 6, .d = 32, .merge = 2 }, // quarter = 8 (exact)
        .{ .gh = 6, .gw = 8, .d = 44, .merge = 2 }, // quarter = 11 (8 + 3 tail)
        .{ .gh = 8, .gw = 12, .d = 64, .merge = 2 }, // quarter = 16 (production)
    };
    for (cases) |c| {
        const n = @as(usize, c.gh) * c.gw * c.d;
        const want_c = try a.alloc(f32, n);
        defer a.free(want_c);
        const want_s = try a.alloc(f32, n);
        defer a.free(want_s);
        const got_c = try a.alloc(f32, n);
        defer a.free(got_c);
        const got_s = try a.alloc(f32, n);
        defer a.free(got_s);
        scalar(c.gh, c.gw, c.d, c.merge, 10000.0, want_c, want_s);
        try GlmVision.fillRopeHost(a, c.gh, c.gw, c.d, c.merge, 10000.0, got_c, got_s);
        // Transcendental cosf/sinf vs LLVM-fused __sincosf_stret can differ by at most 1 ULP on macOS libm.
        for (want_c, got_c) |w, g| {
            const wb: u32 = @bitCast(w);
            const gb: u32 = @bitCast(g);
            try std.testing.expect(@max(wb, gb) - @min(wb, gb) <= 1);
        }
        for (want_s, got_s) |w, g| {
            const wb: u32 = @bitCast(w);
            const gb: u32 = @bitCast(g);
            try std.testing.expect(@max(wb, gb) - @min(wb, gb) <= 1);
        }
        // Tiled second half must be bit-identical to first half for every patch row.
        const half = c.d / 2;
        const rows = @as(usize, c.gh) * c.gw;
        for (0..rows) |r| {
            const row_off = r * c.d;
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(got_c[row_off..][0..half]), std.mem.sliceAsBytes(got_c[row_off + half ..][0..half]));
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(got_s[row_off..][0..half]), std.mem.sliceAsBytes(got_s[row_off + half ..][0..half]));
        }
    }
}
