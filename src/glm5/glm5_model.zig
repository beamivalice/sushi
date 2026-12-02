//! GLM trunk layers: affine/FP8 projections, mHC, KDA and the dense MLP.
const std = @import("std");
const mlx = @import("../mlx.zig");
const safetensors = @import("../safetensors.zig");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const primitive = @import("glm5_next.zig");
const Arr = mlx.mlx_array;
const fp8_block = @import("../fp8_block.zig");
const fp8_int8_nax = @import("../fp8_int8_nax.zig");
const affine_int8_nax = @import("../affine_int8_nax.zig");

/// Every GLM fast kernel defers to its reference arm.
pub var reference_numerics = false;
/// The lossless BF16 teacher is running: its latent cache stays BF16.
pub var teacher = false;

/// The one teacher decision: a NAX GPU runs the arms served packs run; any other GPU keeps the reference arms.
pub fn enterTeacher() void {
    teacher = true;
    reference_numerics = !naxArms();
}

pub fn leaveTeacher() void {
    teacher = false;
    reference_numerics = false;
}

/// The one device decision for GLM arms built on MLX's NAX kernels (fused D512 SDPA, NAX GEMM/QMM
/// tiles). Qwen's and MiMo's gate, so `SUSHI_FORCE_GPU_FAMILY_FALLBACK=1` rehearses an M1–M4.
pub fn naxArms() bool {
    return @import("../trunk.zig").verifyQmmNaxAvailable();
}

/// Whether GLM prefill routes affine g128 projections through zero-copy INT8 NAX by default.
/// Disabled in reference/teacher modes, on non-NAX GPUs, or when `affine_int8_nax.override == false`.
pub fn int8NaxEnabled() bool {
    return !reference_numerics and !teacher and affine_int8_nax.enabled() and naxArms();
}

/// Whether GLM prefill routes FP8 block-128 projections through zero-copy INT8 NAX by default.
pub fn fp8Int8NaxEnabled() bool {
    return !reference_numerics and !teacher and !fp8_block.reference_route and fp8_int8_nax.blockEnabled() and naxArms();
}

fn shapeRows(xs: []const c_int) ?usize {
    if (xs.len < 2 or xs[xs.len - 1] <= 0) return null;
    var rows: usize = 1;
    for (xs[0 .. xs.len - 1]) |d| {
        if (d <= 0) return null;
        rows = std.math.mul(usize, rows, @intCast(d)) catch return null;
    }
    return rows;
}

pub const Ops = @import("../mlx_ops.zig").Ops;
pub const storedAffineBits = @import("../mlx_ops.zig").storedAffineBits;

/// A calibration replay sets this to see every trunk projection's input; serving leaves it null.
pub const LinearTap = struct { ctx: *anyopaque, observe: *const fn (ctx: *anyopaque, w: Arr, x: Arr) anyerror!void };
pub var linear_tap: ?LinearTap = null;

/// How a projection's weight is stored, decided when it is bound.
pub const LinearKind = enum {
    /// u8 codes with f32 block scales.
    fp8,
    /// u32 codes with bf16 grids at group size 128; `bits` is their stored precision.
    affine,
    /// An affine projection whose weight is one the A6 prefill expansion serves (`glm5_a6_dense_once`).
    affine_a6,
    dense_bf16,
    dense,
};

pub const Linear = struct {
    w: Arr,
    scales: Arr = .{ .ctx = null },
    biases: Arr = .{ .ctx = null },
    input: c_int,
    output: c_int,
    kind: LinearKind,
    /// The affine precision, 0 off the affine kinds or where the stored grids are not a GLM pack's.
    bits: c_int,

    /// Binds the kind and the stored bits of the weight once, so a projection reads neither again.
    pub fn of(w: Arr, scales: Arr, biases: Arr, input: c_int, output: c_int) Linear {
        var value = Linear{ .w = w, .scales = scales, .biases = biases, .input = input, .output = output, .kind = .dense, .bits = 0 };
        if (mlx.mlx_array_dtype(w) == .uint8) {
            value.kind = .fp8;
        } else if (scales.ctx != null) {
            value.bits = storedAffineBits(w, scales, biases) catch 0;
            const ws = mlx.getShape(w);
            const grid = mlx.getShape(scales);
            const a6 = value.bits == 6 and biases.ctx != null and @import("glm5_a6_dense_once.zig").geometry(&.{ 1, 2048, input }, ws, grid, mlx.getShape(biases), .{ .bfloat16, mlx.mlx_array_dtype(w), mlx.mlx_array_dtype(scales), mlx.mlx_array_dtype(biases) });
            value.kind = if (a6) .affine_a6 else .affine;
        } else if (mlx.mlx_array_dtype(w) == .bfloat16) {
            value.kind = .dense_bf16;
        }
        return value;
    }

    pub fn load(weights: *const model_weights.Weights, base: []const u8, input: u32) !Linear {
        var buf: [256]u8 = undefined;
        const w = weights.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{base})) orelse return error.MissingGlmWeight;
        const shape = mlx.getShape(w);
        if (shape.len != 2 or input == 0 or input > std.math.maxInt(c_int) or shape[0] <= 0) return error.InvalidGlmLinear;
        if (mlx.mlx_array_dtype(w) == .uint8) {
            const sc = weights.get(try std.fmt.bufPrint(&buf, "{s}.weight_scale_inv", .{base})) orelse return error.MissingGlmWeight;
            if (input % fp8_block.BLOCK != 0 or shape[1] != input or mlx.mlx_array_dtype(sc) != .float32 or
                !std.mem.eql(c_int, &.{ @divTrunc(shape[0] + 127, 128), @intCast(input / 128) }, mlx.getShape(sc))) return error.InvalidGlmLinear;
            return of(w, sc, .{ .ctx = null }, @intCast(input), shape[0]);
        }
        if (mlx.mlx_array_dtype(w) == .uint32) {
            const sc = weights.get(try std.fmt.bufPrint(&buf, "{s}.scales", .{base})) orelse return error.MissingGlmWeight;
            const bias = weights.get(try std.fmt.bufPrint(&buf, "{s}.biases", .{base})) orelse return error.MissingGlmWeight;
            const grid = [_]c_int{ shape[0], @intCast(input / 128) };
            const bits = storedAffineBits(w, sc, bias) catch return error.InvalidGlmLinear;
            if (input % 128 != 0 or @as(u64, @intCast(shape[1])) * 32 != @as(u64, input) * @as(u64, @intCast(bits)) or
                !std.mem.eql(c_int, &grid, mlx.getShape(sc)) or !std.mem.eql(c_int, &grid, mlx.getShape(bias)) or
                mlx.mlx_array_dtype(sc) != .bfloat16 or mlx.mlx_array_dtype(bias) != .bfloat16) return error.InvalidGlmLinear;
            return of(w, sc, bias, @intCast(input), shape[0]);
        }
        if (shape[1] != input or (mlx.mlx_array_dtype(w) != .bfloat16 and mlx.mlx_array_dtype(w) != .float32)) return error.InvalidGlmLinear;
        return of(w, .{ .ctx = null }, .{ .ctx = null }, @intCast(input), shape[0]);
    }

    pub fn isFp8(self: Linear) bool {
        return self.kind == .fp8;
    }

    pub fn projectsDenseBf16(self: Linear) bool {
        return self.kind == .dense_bf16;
    }

    pub const PreQuantKind = enum { none, affine_g128, fp8_g128 };

    pub const PreQuantAct = union(enum) {
        affine: affine_int8_nax.QuantizedActivation,
        fp8: fp8_int8_nax.QuantizedActivation,

        pub fn deinit(self: PreQuantAct) void {
            switch (self) {
                .affine => |qa| qa.deinit(),
                .fp8 => |qa| qa.deinit(),
            }
        }
    };

    fn canUseInt8Nax(self: Linear, xs: []const c_int, x_dtype: mlx.mlx_dtype, rows: usize) bool {
        if (!int8NaxEnabled() or rows < affine_int8_nax.MIN_M or xs.len < 2) return false;
        if (self.kind != .affine_a6 and self.kind != .affine) return false;
        if (self.bits <= 0) return false;
        const bits: u32 = @intCast(self.bits);
        if (!affine_int8_nax.supportsShared(bits, 128)) return false;
        return affine_int8_nax.weightEligibleFor(self.w, self.scales, self.biases, x_dtype, bits, 128, xs[xs.len - 1]);
    }

    /// Returns the INT8 NAX pre-quantized format this linear is guaranteed to consume directly, or `.none`.
    pub fn preQuantKind(self: Linear, s: mlx.mlx_stream, rows: usize, k: c_int, x_dtype: mlx.mlx_dtype, shared: bool) PreQuantKind {
        if (linear_tap != null or !mlx.streamIsGpu(s) or k <= 0 or @mod(k, 128) != 0) return .none;
        if (x_dtype != .bfloat16 and x_dtype != .float16) return .none;
        return switch (self.kind) {
            .fp8 => if (fp8Int8NaxEnabled() and self.output > 0 and
                fp8_int8_nax.canProjectBlock(rows, k, x_dtype, self.w, self.scales, fp8_block.RowSplit.dense(@intCast(self.output))))
                .fp8_g128
            else
                .none,
            .affine_a6, .affine => if (int8NaxEnabled() and self.bits > 0 and
                affine_int8_nax.canMatmulPreQuant(rows, k, x_dtype, self.w, self.scales, self.biases, @intCast(self.bits), 128, shared))
                .affine_g128
            else
                .none,
            .dense_bf16, .dense => .none,
        };
    }

    /// Returns a shared `PreQuantKind` only if EVERY linear in `linears` consumes that exact format.
    pub fn sharedPreQuantKind(s: mlx.mlx_stream, linears: []const Linear, rows: usize, k: c_int, x_dtype: mlx.mlx_dtype) PreQuantKind {
        if (linears.len == 0) return .none;
        const shared = linears.len >= 2;
        const first = linears[0].preQuantKind(s, rows, k, x_dtype, shared);
        if (first == .none) return .none;
        for (linears[1..]) |lin| {
            if (lin.preQuantKind(s, rows, k, x_dtype, true) != first) return .none;
        }
        return first;
    }

    /// Project a pre-quantized `int8` activation directly through this linear (zero BF16 middleman).
    pub fn applyPreQuant(self: Linear, ops: *Ops, qa: PreQuantAct, x_shape: []const c_int) !?Arr {
        if (linear_tap != null) return null;
        return switch (self.kind) {
            .fp8 => blk: {
                if (!fp8Int8NaxEnabled() or qa != .fp8 or self.output <= 0) break :blk null;
                var one: [1]Arr = .{.{}};
                if (try fp8_int8_nax.blockQmmPreQuant(ops.s, qa.fp8, x_shape, self.w, self.scales, fp8_block.RowSplit.dense(@intCast(self.output)), &one)) {
                    break :blk try ops.own(one[0]);
                }
                break :blk null;
            },
            .affine_a6, .affine => blk: {
                if (!int8NaxEnabled() or qa != .affine or self.bits <= 0) break :blk null;
                if (try affine_int8_nax.qmatmulPreQuant(ops.s, qa.affine, x_shape, self.w, self.scales, self.biases, @intCast(self.bits), 128)) |y| {
                    break :blk try ops.own(y);
                }
                break :blk null;
            },
            .dense_bf16, .dense => null,
        };
    }

    /// Project sibling linears directly from a single pre-quantized `int8` activation.
    pub fn applySharedPreQuant(ops: *Ops, qa: PreQuantAct, x_shape: []const c_int, linears: []const Linear, outs: []Arr) !bool {
        std.debug.assert(linears.len == outs.len);
        for (linears, 0..) |lin, i| {
            outs[i] = (try lin.applyPreQuant(ops, qa, x_shape)) orelse return false;
        }
        return true;
    }

    /// Project one activation through sibling linears, quantizing `x` once for all eligible affine g128
    /// or FP8 block-128 prefill projections when zero-copy INT8 NAX is active.
    pub fn applyShared(ops: *Ops, x: Arr, linears: []const Linear, outs: []Arr) !void {
        if (linear_tap == null and mlx.streamIsGpu(ops.s) and x.ctx != null and linears.len >= 2) {
            const xs = mlx.getShape(x);
            if (shapeRows(xs)) |rows| {
                const k = xs[xs.len - 1];
                const x_dtype = mlx.mlx_array_dtype(x);
                if (fp8Int8NaxEnabled() and fp8_int8_nax.takesBlock(rows) and (x_dtype == .bfloat16 or x_dtype == .float16) and @mod(k, 64) == 0) {
                    var mask: u32 = 0;
                    var count: usize = 0;
                    for (linears, 0..) |lin, i| {
                        if (i < 32 and lin.kind == .fp8 and lin.output > 0 and
                            fp8_int8_nax.canProjectBlock(rows, k, x_dtype, lin.w, lin.scales, fp8_block.RowSplit.dense(@intCast(lin.output))))
                        {
                            mask |= @as(u32, 1) << @intCast(i);
                            count += 1;
                        }
                    }
                    if (count >= 2) {
                        if (try fp8_int8_nax.quantizeRowsGs(ops.s, x, false, 128)) |qa| {
                            defer qa.deinit();
                            for (linears, 0..) |lin, i| {
                                if (i < 32 and (mask & (@as(u32, 1) << @intCast(i))) != 0) {
                                    if (try lin.applyPreQuant(ops, .{ .fp8 = qa }, xs)) |y| {
                                        outs[i] = y;
                                        continue;
                                    }
                                }
                                outs[i] = try lin.apply(ops, x);
                            }
                            return;
                        }
                    }
                }
                if (int8NaxEnabled() and rows >= affine_int8_nax.MIN_M) {
                    var mask: u32 = 0;
                    var count: usize = 0;
                    for (linears, 0..) |lin, i| {
                        if (i < 32 and lin.canUseInt8Nax(xs, x_dtype, rows)) {
                            mask |= @as(u32, 1) << @intCast(i);
                            count += 1;
                        }
                    }
                    if (count >= 2) {
                        if (try affine_int8_nax.quantizeRows(ops.s, x, 128, false)) |qa| {
                            defer qa.deinit();
                            for (linears, 0..) |lin, i| {
                                if (i < 32 and (mask & (@as(u32, 1) << @intCast(i))) != 0) {
                                    if (try affine_int8_nax.matmulQuantized(ops.s, qa, xs, lin.w, lin.scales, lin.biases, @intCast(lin.bits), 128)) |y| {
                                        outs[i] = try ops.own(y);
                                        continue;
                                    }
                                }
                                outs[i] = try lin.apply(ops, x);
                            }
                            return;
                        }
                    }
                }
            }
        }
        for (linears, 0..) |lin, i| outs[i] = try lin.apply(ops, x);
    }

    pub fn apply(self: Linear, ops: *Ops, x: Arr) !Arr {
        if (linear_tap) |t| try t.observe(t.ctx, self.w, x);
        switch (self.kind) {
            .fp8 => return ops.own(if (reference_numerics or teacher)
                try fp8_block.linear(ops.s, x, self.w, self.scales)
            else
                try fp8_block.linearServing(ops.s, x, self.w, self.scales)),
            .affine_a6, .affine => {
                if (self.bits == 0) return error.InvalidAffine;
                if (int8NaxEnabled()) {
                    if (mlx.streamIsGpu(ops.s) and x.ctx != null) {
                        const xs = mlx.getShape(x);
                        if (shapeRows(xs)) |rows| {
                            if (rows >= affine_int8_nax.MIN_M and self.output >= @as(c_int, @intCast(affine_int8_nax.MIN_UNSHARED_N)) and self.canUseInt8Nax(xs, mlx.mlx_array_dtype(x), rows)) {
                                if (try affine_int8_nax.quantizeRows(ops.s, x, 128, false)) |qa| {
                                    defer qa.deinit();
                                    if (try affine_int8_nax.matmulQuantized(ops.s, qa, xs, self.w, self.scales, self.biases, @intCast(self.bits), 128)) |y| {
                                        return ops.own(y);
                                    }
                                }
                            }
                        }
                    }
                } else if (self.kind == .affine_a6) {
                    if (try @import("glm5_a6_dense_once.zig").tryPrefillBound(ops, x, self)) |result| return result;
                }
                return ops.qmmBits(x, self.w, self.scales, self.biases, true, self.bits);
            },
            .dense_bf16, .dense => return ops.binary(.mm, x, try ops.transpose(self.w, &.{ 1, 0 })),
        }
    }
};

fn named(weights: *const model_weights.Weights, prefix: []const u8, leaf: []const u8) !Arr {
    var buf: [256]u8 = undefined;
    return weights.get(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, leaf })) orelse error.MissingGlmWeight;
}

fn projection(weights: *const model_weights.Weights, prefix: []const u8, leaf: []const u8, inputs: u32, outputs: u32) !Linear {
    var buf: [256]u8 = undefined;
    const value = try Linear.load(weights, try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, leaf }), inputs);
    if (value.output != outputs) return error.InvalidGlmLinear;
    return value;
}

pub const DenseMlp = struct {
    gate: Linear,
    up: Linear,
    down: Linear,

    pub fn load(weights: *const model_weights.Weights, prefix: []const u8, hidden: u32, intermediate: u32) !DenseMlp {
        return .{
            .gate = try projection(weights, prefix, "gate_proj", hidden, intermediate),
            .up = try projection(weights, prefix, "up_proj", hidden, intermediate),
            .down = try projection(weights, prefix, "down_proj", intermediate, hidden),
        };
    }

    /// A decode row's routed output plus this expert, the expert riding the routed launches; null where it runs alone.
    pub fn applyFolded(self: DenseMlp, ops: *Ops, x: Arr, routed: @import("sushi_exl3").Bank, ids: Arr, scores: Arr, dec: @import("sushi_exl3").format.Decode, limit: f32) !?Arr {
        if (linear_tap != null) return null;
        const bank = struct {
            fn of(l: Linear) @import("glm5_decode.zig").Bank {
                return .{ .weight = l.w, .scales = l.scales, .biases = l.biases };
            }
        }.of;
        return @import("glm5_shared.zig").folded(ops.s, x, bank(self.gate), bank(self.up), bank(self.down), routed, ids, scores, dec, limit, try @import("../hc_prefill.zig").sigmoidTable(ops.s));
    }

    fn applyDown(self: DenseMlp, ops: *Ops, gate: Arr, up: Arr, limit: f32) !Arr {
        if (linear_tap == null and mlx.streamIsGpu(ops.s) and gate.ctx != null and up.ctx != null) {
            const gsh = mlx.getShape(gate);
            if (shapeRows(gsh)) |rows| {
                const dt = mlx.mlx_array_dtype(gate);
                const k = gsh[gsh.len - 1];
                const clamp_opt: ?f32 = if (limit > 0 and std.math.isFinite(limit)) limit else null;
                switch (self.down.preQuantKind(ops.s, rows, k, dt, false)) {
                    .affine_g128 => if (try affine_int8_nax.quantizeSwigluRows(ops.s, gate, up, 128, false, clamp_opt)) |qa| {
                        defer qa.deinit();
                        if (try self.down.applyPreQuant(ops, .{ .affine = qa }, gsh)) |out| return out;
                    },
                    .fp8_g128 => if (try fp8_int8_nax.quantizeSwigluRowsGs(ops.s, gate, up, false, 128, clamp_opt)) |qa| {
                        defer qa.deinit();
                        if (try self.down.applyPreQuant(ops, .{ .fp8 = qa }, gsh)) |out| return out;
                    },
                    .none => {},
                }
            }
        }
        if (try @import("glm5_activation.zig").apply(ops.s, gate, up, limit)) |middle|
            return self.down.apply(ops, try ops.own(middle));
        const hi = try ops.scalar(limit, mlx.mlx_array_dtype(gate));
        const lo = try ops.scalar(-limit, mlx.mlx_array_dtype(up));
        const cg = try ops.binary(.min, gate, hi);
        const cu = try ops.binary(.max, try ops.binary(.min, up, hi), lo);
        return self.down.apply(ops, try ops.binary(.mul, try ops.silu(cg), cu));
    }

    pub fn apply(self: DenseMlp, ops: *Ops, x: Arr, limit: f32) !Arr {
        if (linear_tap == null) if (try @import("glm5_shared.zig").gateUp(ops.s, x, .{ .weight = self.gate.w, .scales = self.gate.scales, .biases = self.gate.biases }, .{ .weight = self.up.w, .scales = self.up.scales, .biases = self.up.biases }, limit, try @import("../hc_prefill.zig").sigmoidTable(ops.s))) |middle|
            return self.down.apply(ops, try ops.own(middle));
        var pair: [2]Arr = undefined;
        try Linear.applyShared(ops, x, &.{ self.gate, self.up }, &pair);
        return self.applyDown(ops, pair[0], pair[1], limit);
    }

    /// Dense MLP consuming a pre-quantized `int8` input (e.g. fused `RMSNorm -> int8`),
    /// then fusing clamped `SwiGLU -> int8` directly into `down`.
    pub fn applyPreQuant(self: DenseMlp, ops: *Ops, qa: Linear.PreQuantAct, x_shape: []const c_int, limit: f32) !Arr {
        var pair: [2]Arr = undefined;
        if (!(try Linear.applySharedPreQuant(ops, qa, x_shape, &.{ self.gate, self.up }, &pair))) {
            return error.PreQuantApplyFailed;
        }
        return self.applyDown(ops, pair[0], pair[1], limit);
    }
};

var hc_mix_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn hcMixExact(ops: *Ops, x: Arr, w: Arr) !Arr {
    const shape = mlx.getShape(x);
    const rows = shape[0] * shape[1];
    const width = shape[2];
    if (hc_mix_kernel == null) {
        const inputs = mlx.mlx_vector_string_new_data(&[_][*:0]const u8{ "x", "w" }, 2);
        defer _ = mlx.mlx_vector_string_free(inputs);
        const outputs = mlx.mlx_vector_string_new_data(&[_][*:0]const u8{"out"}, 1);
        defer _ = mlx.mlx_vector_string_free(outputs);
        const source: [:0]const u8 =
            \\const uint group = threadgroup_position_in_grid.x;
            \\const uint row = group / 24u;
            \\const uint output = group % 24u;
            \\const uint lane = thread_position_in_threadgroup.x;
            \\threadgroup float partial[4];
            \\float value = 0.0f;
            \\for (uint d = lane; d < uint(WIDTH); d += 128u)
            \\  value += x[row * uint(WIDTH) + d] * float(w[output * uint(WIDTH) + d]);
            \\value = simd_sum(value);
            \\if (thread_index_in_simdgroup == 0) partial[simdgroup_index_in_threadgroup] = value;
            \\threadgroup_barrier(mem_flags::mem_threadgroup);
            \\if (lane == 0) out[row * 24u + output] = (partial[0] + partial[1]) + (partial[2] + partial[3]);
        ;
        const kernel = mlx.mlx_fast_metal_kernel_new("sushi_glm_hc_mix_fp32", inputs, outputs, source, "", true, false);
        if (kernel.ctx == null) return error.MetalKernelCompileFailed;
        hc_mix_kernel = kernel;
    }
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ shape[0], shape[1], 24 }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, rows * 24 * 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WIDTH", width));
    const inputs = mlx.mlx_vector_array_new_data(&[_]Arr{ x, w }, 2);
    defer _ = mlx.mlx_vector_array_free(inputs);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs, hc_mix_kernel.?, inputs, cfg, ops.s));
    const out = try ops.slot();
    try mlx.check(mlx.mlx_vector_array_get(out, outputs, 0));
    return out.*;
}

pub const Hc = struct {
    w: Arr,
    scale: Arr,
    base: Arr,
    /// `w` is a weight the RMS-fused prefill projection serves, checked when bound.
    rms_mix: bool,

    pub fn of(w: Arr, scale: Arr, base: Arr) Hc {
        return .{ .w = w, .scale = scale, .base = base, .rms_mix = @import("glm5_hc_prefill.zig").rmsMixWeight(w) };
    }

    pub fn load(weights: *const model_weights.Weights, prefix: []const u8, label: []const u8, hidden: u32) !Hc {
        var buf: [256]u8 = undefined;
        const value = Hc.of(
            try named(weights, prefix, try std.fmt.bufPrint(&buf, "{s}_fn", .{label})),
            try named(weights, prefix, try std.fmt.bufPrint(&buf, "{s}_scale", .{label})),
            try named(weights, prefix, try std.fmt.bufPrint(&buf, "{s}_base", .{label})),
        );
        if (!std.mem.eql(c_int, &.{ 24, @intCast(hidden * 4) }, mlx.getShape(value.w)) or
            mlx.mlx_array_size(value.scale) != 3 or mlx.mlx_array_size(value.base) != 24 or
            (mlx.mlx_array_dtype(value.w) != .float32 and mlx.mlx_array_dtype(value.w) != .bfloat16) or mlx.mlx_array_dtype(value.scale) != .float32 or mlx.mlx_array_dtype(value.base) != .float32) return error.InvalidGlmHc;
        return value;
    }

    pub fn collapse(self: Hc, ops: *Ops, x: Arr, cfg: *const model.ModelConfig) !primitive.HcResult {
        // Skip device/dtype eligibility probes for serial and short tree calls.
        if (self.rms_mix and mlx.getShape(x)[1] >= 128 and @import("glm5_hc_prefill.zig").enabled()) {
            if (try @import("glm5_hc_prefill.zig").experimentalRmsMixBound(ops.s, x, self.w, cfg.rms_norm_eps, 24)) |candidate| {
                const mixes = try ops.own(candidate);
                return primitive.hcCollapse(x, mixes, self.scale, self.base, @intCast(cfg.hc_sinkhorn_iters), cfg.hc_eps, ops.s);
            }
        }
        return self.collapseReference(ops, x, cfg);
    }

    /// Collapse and normalize the verifier's three-row branch input in one dispatch.
    pub fn collapseAndNorm(self: Hc, ops: *Ops, x: Arr, cfg: *const model.ModelConfig, weight: Arr) !primitive.HcResult {
        const cooperative = @import("glm5_hc_collapse_simd32.zig");
        var result = blk: {
            if (cooperative.enabled() and naxArms() and std.mem.eql(c_int, mlx.getShape(x), &.{ 1, 3, 4, 4096 })) {
                const mixes = try self.mixReference(ops, x, cfg);
                if (try cooperative.collapseNormalized(x, mixes, self.scale, self.base, @intCast(cfg.hc_sinkhorn_iters), cfg.hc_eps, ops.s, .{ .weight = weight, .epsilon = cfg.rms_norm_eps })) |result| return result;
                break :blk try primitive.hcCollapse(x, mixes, try ops.cast(self.scale, .float32), try ops.cast(self.base, .float32), @intCast(cfg.hc_sinkhorn_iters), cfg.hc_eps, ops.s);
            }
            break :blk try self.collapse(ops, x, cfg);
        };
        errdefer result.deinit();
        const normalized = try ops.result(try ops.rms(result.mixed, weight, cfg.rms_norm_eps));
        _ = mlx.mlx_array_free(result.mixed);
        result.mixed = normalized;
        return result;
    }

    /// The expansion kernel already rounded the residual and normalized its FP32 view.
    pub fn collapseFromNormalized(self: Hc, ops: *Ops, x: Arr, cfg: *const model.ModelConfig, weight: Arr, normalized: Arr) !primitive.HcResult {
        const mixes = try hcMixExact(ops, normalized, self.w);
        return (try @import("glm5_hc_collapse_simd32.zig").collapseNormalized(x, mixes, self.scale, self.base, @intCast(cfg.hc_sinkhorn_iters), cfg.hc_eps, ops.s, .{ .weight = weight, .epsilon = cfg.rms_norm_eps })) orelse error.InvalidGlmHc;
    }

    pub fn collapseReference(self: Hc, ops: *Ops, x: Arr, cfg: *const model.ModelConfig) !primitive.HcResult {
        const mixes = try self.mixReference(ops, x, cfg);
        return primitive.hcCollapse(x, mixes, try ops.cast(self.scale, .float32), try ops.cast(self.base, .float32), @intCast(cfg.hc_sinkhorn_iters), cfg.hc_eps, ops.s);
    }

    pub fn mixReference(self: Hc, ops: *Ops, x: Arr, cfg: *const model.ModelConfig) !Arr {
        const sh = mlx.getShape(x);
        const flat = try ops.reshape(try ops.cast(x, .float32), &.{ sh[0], sh[1], sh[2] * sh[3] });
        const normalized = try ops.rms(flat, .{ .ctx = null }, cfg.rms_norm_eps);
        // This sensitive FP32 projection must not take the backend's TF32 path.
        return hcMixExact(ops, normalized, self.w);
    }
};

fn compactConvTail(ops: *Ops, input: Arr, rows: c_int, keep: c_int) !Arr {
    const tail = try ops.slice(input, 1, rows, rows + keep);
    // A batch-one tail is already contiguous but still owns its whole prompt parent.
    if (rows > 1) return ops.own(try @import("../trunk.zig").materializedOwnedCopy(ops.s, tail));
    return ops.contiguous(tail);
}

pub const KdaLayer = struct {
    q: Linear,
    k: Linear,
    v: Linear,
    fa: Linear,
    fb: Linear,
    ga: Linear,
    gb: Linear,
    beta: Linear,
    out: Linear,
    conv_q: Arr,
    conv_k: Arr,
    conv_v: Arr,
    a_log: Arr,
    dt_bias: Arr,
    out_norm: Arr,
    prepared_conv: Arr = .{ .ctx = null },
    prepared_decay: Arr = .{ .ctx = null },
    prepared_cluster: Arr = .{ .ctx = null },

    pub fn prepare(self: *KdaLayer, stream: mlx.mlx_stream) !void {
        if (self.prepared_conv.ctx != null and self.prepared_decay.ctx != null) return;
        var ops = Ops{ .s = stream };
        defer ops.deinit();
        const conv = try ops.contiguous(try ops.transpose(try ops.concat(&.{ self.conv_q, self.conv_k, self.conv_v }, 0), &.{ 0, 2, 1 }));
        const decay = try ops.unary(.exp, self.a_log);
        const both = [_]Arr{ conv, decay };
        const vec = mlx.mlx_vector_array_new_data(&both, both.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
        const owned_conv = try ops.result(conv);
        errdefer _ = mlx.mlx_array_free(owned_conv);
        const owned_decay = try ops.result(decay);
        self.deinit();
        self.prepared_conv = owned_conv;
        self.prepared_decay = owned_decay;
    }

    pub fn deinit(self: *KdaLayer) void {
        if (self.prepared_conv.ctx != null) _ = mlx.mlx_array_free(self.prepared_conv);
        if (self.prepared_decay.ctx != null) _ = mlx.mlx_array_free(self.prepared_decay);
        if (self.prepared_cluster.ctx != null) _ = mlx.mlx_array_free(self.prepared_cluster);
        self.prepared_conv = .{ .ctx = null };
        self.prepared_decay = .{ .ctx = null };
        self.prepared_cluster = .{ .ctx = null };
    }

    pub fn preparePrefillCluster(self: *KdaLayer, stream: mlx.mlx_stream) !void {
        const cluster = @import("glm5_kda_prefill_cluster.zig");
        if (self.prepared_cluster.ctx != null or !cluster.enabled() or !mlx.streamIsGpu(stream) or
            !cluster.eligible(.{ self.fa, self.ga, self.beta })) return;
        var ops = Ops{ .s = stream };
        defer ops.deinit();
        const bank = try cluster.prepare(&ops, .{ self.fa, self.ga, self.beta });
        try mlx.check(mlx.mlx_array_eval(bank));
        self.prepared_cluster = try ops.result(bank);
    }

    pub fn prefillCluster(self: KdaLayer, ops: *Ops, x: Arr) !?[3]Arr {
        return @import("glm5_kda_prefill_cluster.zig").tryProject(ops, self.prepared_cluster, x);
    }

    pub fn load(weights: *const model_weights.Weights, prefix: []const u8, cfg: *const model.ModelConfig) !KdaLayer {
        const h = cfg.hidden_size;
        const d = cfg.linear_key_head_dim;
        const width = cfg.linear_num_value_heads * d;
        const result = KdaLayer{
            .q = try projection(weights, prefix, "q_proj", h, width),
            .k = try projection(weights, prefix, "k_proj", h, width),
            .v = try projection(weights, prefix, "v_proj", h, width),
            .fa = try projection(weights, prefix, "f_a_proj", h, d),
            .fb = try projection(weights, prefix, "f_b_proj", d, width),
            .ga = try projection(weights, prefix, "g_a_proj", h, d),
            .gb = try projection(weights, prefix, "g_b_proj", d, width),
            .beta = try projection(weights, prefix, "b_proj", h, cfg.linear_num_value_heads),
            .out = try projection(weights, prefix, "o_proj", width, h),
            .conv_q = try named(weights, prefix, "q_conv1d.weight"),
            .conv_k = try named(weights, prefix, "k_conv1d.weight"),
            .conv_v = try named(weights, prefix, "v_conv1d.weight"),
            .a_log = try named(weights, prefix, "A_log"),
            .dt_bias = try named(weights, prefix, "dt_bias"),
            .out_norm = try named(weights, prefix, "o_norm.weight"),
        };
        const conv_shape = [_]c_int{ @intCast(width), 1, @intCast(cfg.linear_conv_kernel_dim) };
        for ([_]Arr{ result.conv_q, result.conv_k, result.conv_v }) |w| {
            if (!std.mem.eql(c_int, &conv_shape, mlx.getShape(w)) or mlx.mlx_array_dtype(w) != .bfloat16) return error.InvalidGlmKdaWeight;
        }
        if (!std.mem.eql(c_int, &.{@intCast(cfg.linear_num_value_heads)}, mlx.getShape(result.a_log)) or
            !std.mem.eql(c_int, &.{@intCast(width)}, mlx.getShape(result.dt_bias)) or
            !std.mem.eql(c_int, &.{@intCast(d)}, mlx.getShape(result.out_norm)) or
            mlx.mlx_array_dtype(result.a_log) != .float32 or mlx.mlx_array_dtype(result.dt_bias) != .float32 or
            mlx.mlx_array_dtype(result.out_norm) != .bfloat16) return error.InvalidGlmKdaWeight;
        return result;
    }

    fn projectQkv(self: KdaLayer, ops: *Ops, x: Arr) !Arr {
        return ops.concat(&try self.projectQkvParts(ops, x), -1);
    }

    pub fn projectQkvParts(self: KdaLayer, ops: *Ops, x: Arr) ![3]Arr {
        return if (try @import("glm5_decode.zig").qkv(ops.s, x, .{
            .{ .weight = self.q.w, .scales = self.q.scales, .biases = self.q.biases },
            .{ .weight = self.k.w, .scales = self.k.scales, .biases = self.k.biases },
            .{ .weight = self.v.w, .scales = self.v.scales, .biases = self.v.biases },
        })) |group| blk: {
            var owned: usize = 0;
            errdefer for (group[owned..]) |value| {
                _ = mlx.mlx_array_free(value);
            };
            var result: [3]Arr = undefined;
            for (group, 0..) |value, i| {
                owned += 1; // Ops.own also frees its argument if ownership fails.
                result[i] = try ops.own(value);
            }
            break :blk result;
        } else blk: {
            var qkv: [3]Arr = undefined;
            try Linear.applyShared(ops, x, &.{ self.q, self.k, self.v }, &qkv);
            break :blk qkv;
        };
    }

    pub fn applyFused(self: KdaLayer, ops: *Ops, x: Arr, cfg: *const model.ModelConfig, state: *@import("../trunk.zig").SSMCacheEntry) !?Arr {
        const sh = mlx.getShape(x);
        if (sh.len != 3 or sh[0] != 1 or sh[1] != 1 or mlx.mlx_array_dtype(x) != .bfloat16 or cfg.linear_key_head_dim != 128 or cfg.linear_conv_kernel_dim != 4 or cfg.kda_gate_lower_bound != -5 or self.prepared_conv.ctx == null or self.prepared_decay.ctx == null) return null;
        const heads: c_int = @intCast(cfg.linear_num_value_heads);
        const width = heads * 128;
        const previous = if (state.initialized) state.conv_state else try ops.zeros(&.{ 1, 3, width * 3 }, .bfloat16);
        const recurrent = if (state.initialized) state.ssm_state else try ops.zeros(&.{ 1, heads, 128, 128 }, .float32);
        // The in-kernel projection skips `Linear.apply`, so the covariance tap must keep the staged path.
        const body_projects = linear_tap == null and self.fb.projectsDenseBf16() and self.gb.projectsDenseBf16();
        var inputs = @import("glm5_kda_fused.zig").Inputs{ .conv_weight = self.prepared_conv, .exp_a = self.prepared_decay, .dt_bias = self.dt_bias, .norm = self.out_norm, .conv_state = previous, .state = recurrent, .heads = heads, .norm_eps = cfg.rms_norm_eps, .lower = cfg.kda_gate_lower_bound };
        if (body_projects and self.fa.projectsDenseBf16() and self.ga.projectsDenseBf16() and self.beta.projectsDenseBf16()) {
            if (try @import("glm5_kda_project.zig").project(ops.s, x, .{
                .{ .weight = self.q.w, .scales = self.q.scales, .biases = self.q.biases },
                .{ .weight = self.k.w, .scales = self.k.scales, .biases = self.k.biases },
                .{ .weight = self.v.w, .scales = self.v.scales, .biases = self.v.biases },
            }, .{ .fa = self.fa.w, .ga = self.ga.w, .beta = self.beta.w })) |projected| {
                inputs.joined = try ops.own(projected.proj);
                inputs.second_stage = .{ .a_low = try ops.own(projected.a_low), .gate_low = try ops.own(projected.gate_low), .fb = self.fb.w, .gb = self.gb.w };
            }
        }
        if (inputs.joined.ctx == null) {
            inputs.qkv = try self.projectQkv(ops, x);
            const a_low = try self.fa.apply(ops, x);
            const gate_low = try self.ga.apply(ops, x);
            inputs.beta = try self.beta.apply(ops, x);
            if (body_projects) {
                inputs.second_stage = .{ .a_low = a_low, .gate_low = gate_low, .fb = self.fb.w, .gb = self.gb.w };
            } else {
                inputs.a = try self.fb.apply(ops, a_low);
                inputs.gate = try self.gb.apply(ops, gate_low);
            }
        }
        const result = (try @import("glm5_kda_fused.zig").step(ops.s, inputs)) orelse return null;
        defer result.deinit();
        try mlx.check(mlx.mlx_array_set(&state.conv_state, result.conv));
        try mlx.check(mlx.mlx_array_set(&state.ssm_state, result.state));
        state.initialized = true;
        return try self.out.apply(ops, result.y);
    }

    pub fn apply(self: KdaLayer, ops: *Ops, x: Arr, cfg: *const model.ModelConfig, state: *@import("../trunk.zig").SSMCacheEntry) !Arr {
        if (try self.applyFused(ops, x, cfg, state)) |result| return result;
        return self.applyReference(ops, x, cfg, state);
    }

    pub fn applyReference(self: KdaLayer, ops: *Ops, x: Arr, cfg: *const model.ModelConfig, state: *@import("../trunk.zig").SSMCacheEntry) !Arr {
        const sh = mlx.getShape(x);
        const heads: c_int = @intCast(cfg.linear_num_value_heads);
        const dim: c_int = @intCast(cfg.linear_key_head_dim);
        const width = heads * dim;
        const keep: c_int = @intCast(cfg.linear_conv_kernel_dim - 1);
        const projections = try self.projectQkvParts(ops, x);
        // A prefill chunk's prework reads the three projections in place, with no concatenated copy.
        const split = sh[1] >= 128;
        const joined = if (split) Arr{ .ctx = null } else try ops.concat(&projections, -1);
        const dims = [_]c_int{ sh[0], sh[1], heads, dim };
        const prework_mod = @import("glm5_kda_prework.zig");
        const conv_weight = if (self.prepared_conv.ctx != null) self.prepared_conv else try ops.contiguous(try ops.transpose(try ops.concat(&.{ self.conv_q, self.conv_k, self.conv_v }, 0), &.{ 0, 2, 1 }));
        const exp_decay = if (self.prepared_decay.ctx != null) self.prepared_decay else try ops.unary(.exp, self.a_log);
        const clustered = try self.prefillCluster(ops, x);
        const raw_a = try self.fb.apply(ops, if (clustered) |banks| banks[0] else try self.fa.apply(ops, x));
        const raw_beta = if (clustered) |banks| banks[2] else try self.beta.apply(ops, x);
        const prework: ?prework_mod.Result = if (sh[1] > 1) try prework_mod.apply(ops.s, .{
            .qkv = joined,
            .parts = if (split) projections else null,
            .a = raw_a,
            .beta = raw_beta,
            .conv_weight = conv_weight,
            .exp_a = exp_decay,
            .dt_bias = self.dt_bias,
            .conv_state = if (state.initialized) state.conv_state else null,
            .heads = heads,
            .lower = cfg.kda_gate_lower_bound,
        }) else null;
        defer if (prework) |value| value.deinit();
        const prepared = if (prework) |value| value else blk: {
            const previous = if (state.initialized) state.conv_state else try ops.zeros(&.{ sh[0], keep, width * 3 }, mlx.mlx_array_dtype(x));
            const conv_input = try ops.concat(&.{ previous, if (split) try ops.concat(&projections, -1) else joined }, 1);
            const convolved = try ops.silu(try ops.conv(conv_input, conv_weight, width * 3));
            const raw_q = try ops.cast(try ops.reshape(try ops.slice(convolved, 2, 0, width), &dims), .float32);
            const raw_k = try ops.cast(try ops.reshape(try ops.slice(convolved, 2, width, width * 2), &dims), .float32);
            const values = try ops.reshape(try ops.slice(convolved, 2, width * 2, width * 3), &dims);
            const epsilon = try ops.scalar(1e-6, .float32);
            const qnorm = try ops.unary(.rsqrt, try ops.binary(.add, try ops.reduce(try ops.binary(.mul, raw_q, raw_q), -1, false, true), epsilon));
            const knorm = try ops.unary(.rsqrt, try ops.binary(.add, try ops.reduce(try ops.binary(.mul, raw_k, raw_k), -1, false, true), epsilon));
            const q = try ops.cast(try ops.binary(.mul, try ops.binary(.mul, raw_q, qnorm), try ops.scalar(1 / @sqrt(@as(f32, @floatFromInt(dim))), .float32)), mlx.mlx_array_dtype(x));
            const k = try ops.cast(try ops.binary(.mul, raw_k, knorm), mlx.mlx_array_dtype(x));
            const a = try ops.reshape(try ops.cast(raw_a, .float32), &dims);
            const shift = try ops.reshape(try ops.cast(self.dt_bias, .float32), &.{ 1, 1, heads, dim });
            const magnitude = try ops.reshape(exp_decay, &.{ 1, 1, heads, 1 });
            const forget = try ops.unary(.sigmoid, try ops.binary(.mul, magnitude, try ops.binary(.add, a, shift)));
            const decay = try ops.unary(.exp, try ops.binary(.mul, forget, try ops.scalar(cfg.kda_gate_lower_bound, .float32)));
            const beta = try ops.unary(.sigmoid, raw_beta);
            const conv_tail = try compactConvTail(ops, conv_input, sh[1], keep);
            break :blk prework_mod.Result{ .q = q, .k = k, .v = values, .decay = decay, .beta = beta, .conv = conv_tail };
        };
        const recurrent = if (state.initialized) state.ssm_state else try ops.zeros(&.{ sh[0], heads, dim, dim }, .float32);
        const inputs = primitive.KdaInputs{ .q = prepared.q, .k = prepared.k, .v = prepared.v, .decay = prepared.decay, .beta = prepared.beta, .state = recurrent };
        const scheduled = if (sh[1] >= 128 and !reference_numerics) try @import("glm5_kda_value_rows.zig").run(inputs, 4, ops.s) else null;
        const result = scheduled orelse try primitive.kda(inputs, ops.s);
        defer result.deinit();
        try mlx.check(mlx.mlx_array_set(&state.conv_state, prepared.conv));
        try mlx.check(mlx.mlx_array_set(&state.ssm_state, result.state));
        state.initialized = true;
        const gate = try ops.reshape(try self.gb.apply(ops, if (clustered) |banks| banks[1] else try self.ga.apply(ops, x)), &dims);
        if (sh[1] > 1 and linear_tap == null) {
            const out_shape = [_]c_int{ sh[0], sh[1], width };
            switch (self.out.preQuantKind(ops.s, @intCast(sh[1]), width, mlx.mlx_array_dtype(x), false)) {
                .affine_g128 => if (try @import("glm5_kda_fused.zig").postQuantAffine(ops.s, result.y, gate, self.out_norm, cfg.rms_norm_eps)) |qa| {
                    defer qa.deinit();
                    if (try self.out.applyPreQuant(ops, .{ .affine = qa }, &out_shape)) |out| return out;
                },
                .fp8_g128 => if (try @import("glm5_kda_fused.zig").postQuantFp8(ops.s, result.y, gate, self.out_norm, cfg.rms_norm_eps)) |qa| {
                    defer qa.deinit();
                    if (try self.out.applyPreQuant(ops, .{ .fp8 = qa }, &out_shape)) |out| return out;
                },
                .none => {},
            }
        }
        const candidate = if (sh[1] > 1) try @import("glm5_kda_fused.zig").post(ops.s, result.y, gate, self.out_norm, cfg.rms_norm_eps) else null;
        const gated = if (candidate) |value| try ops.own(value) else blk: {
            const y = try ops.cast(result.y, .float32);
            const variance = try ops.reduce(try ops.binary(.mul, y, y), -1, true, true);
            const normalization = try ops.unary(.rsqrt, try ops.binary(.add, variance, try ops.scalar(cfg.rms_norm_eps, .float32)));
            const normalized = try ops.binary(.mul, try ops.binary(.mul, y, normalization), try ops.cast(self.out_norm, .float32));
            break :blk try ops.cast(try ops.binary(.mul, normalized, try ops.unary(.sigmoid, try ops.cast(gate, .float32))), mlx.mlx_array_dtype(x));
        };
        return self.out.apply(ops, try ops.reshape(gated, &.{ sh[0], sh[1], width }));
    }
};

test "GLM model affine projection and transpose preserve stored grids" {
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    var weights = model_weights.Weights.init(a);
    defer weights.deinit();
    const codes: [4 * 32]u32 = @splat(0x01010101);
    const scales: [4]u16 = @splat(0x3f00);
    const biases: [4]u16 = @splat(0);
    try weights.map.put(try a.dupe(u8, "p.weight"), mlx.mlx_array_new_data(&codes, &[_]c_int{ 4, 32 }, 2, .uint32));
    try weights.map.put(try a.dupe(u8, "p.scales"), mlx.mlx_array_new_data(&scales, &[_]c_int{ 4, 1 }, 2, .bfloat16));
    try weights.map.put(try a.dupe(u8, "p.biases"), mlx.mlx_array_new_data(&biases, &[_]c_int{ 4, 1 }, 2, .bfloat16));
    const linear = try Linear.load(&weights, "p", 128);
    var ops = Ops{ .s = s };
    defer ops.deinit();
    const x = try ops.ones(&.{ 1, 2, 128 }, .bfloat16);
    const y = try ops.cast(try linear.apply(&ops, x), .float32);
    try mlx.check(mlx.mlx_array_eval(y));
    for (mlx.mlx_array_data_float32(y).?[0..8]) |v| try std.testing.expectEqual(@as(f32, 64), v);
    const xt = try ops.ones(&.{ 1, 4 }, .bfloat16);
    const yt = try ops.cast(try ops.qmm(xt, linear.w, linear.scales, linear.biases, false), .float32);
    try mlx.check(mlx.mlx_array_eval(yt));
    for (mlx.mlx_array_data_float32(yt).?[0..128]) |v| try std.testing.expectEqual(@as(f32, 2), v);
    try std.testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(weights.get("p.weight").?));
    try std.testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(weights.get("p.scales").?));
}

test "GLM prefill convolution tail owns its compact storage" {
    const s = mlx.gpuStream();
    const rows = 64;
    const keep = 3;
    const width = 12;
    var data: [(rows + keep) * width]f32 = undefined;
    for (&data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) / 16;
    const parent = mlx.mlx_array_new_data(&data, &[_]c_int{ 1, rows + keep, width }, 3, .float32);
    defer _ = mlx.mlx_array_free(parent);
    var ops = Ops{ .s = s };
    defer ops.deinit();
    const tail = try compactConvTail(&ops, parent, rows, keep);
    try mlx.check(mlx.mlx_array_eval(parent));
    try mlx.check(mlx.mlx_array_eval(tail));
    const pp = mlx.mlx_array_data_float32(parent).?;
    const tp = mlx.mlx_array_data_float32(tail).?;
    try std.testing.expectEqualSlices(f32, data[rows * width ..], tp[0 .. keep * width]);
    const address = @intFromPtr(tp);
    try std.testing.expect(address < @intFromPtr(pp) or address >= @intFromPtr(pp) + @sizeOf(@TypeOf(data)));
}

fn putValidationWeight(weights: *model_weights.Weights, key: []const u8, shape: []const c_int, dtype: mlx.mlx_dtype) !void {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_zeros(&out, shape.ptr, shape.len, dtype, mlx.gpuStream()));
    try weights.map.put(try std.testing.allocator.dupe(u8, key), out);
}

test "GLM KDA loader refuses broadcast norms and malformed preserved tensors" {
    for (0..5) |bad| {
        var weights = model_weights.Weights.init(std.testing.allocator);
        defer weights.deinit();
        for ([_][]const u8{ "q_proj", "k_proj", "v_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj", "o_proj", "b_proj" }) |p| {
            var buf: [96]u8 = undefined;
            try putValidationWeight(&weights, try std.fmt.bufPrint(&buf, "a.{s}.weight", .{p}), &.{ if (std.mem.eql(u8, p, "b_proj")) 1 else 128, 128 }, .bfloat16);
        }
        for ([_][]const u8{ "a.q_conv1d.weight", "a.k_conv1d.weight", "a.v_conv1d.weight" }) |p|
            try putValidationWeight(&weights, p, if (bad == 2) &.{ 128, 4, 1 } else &.{ 128, 1, 4 }, .bfloat16);
        try putValidationWeight(&weights, "a.A_log", &.{1}, if (bad == 1) .bfloat16 else .float32);
        try putValidationWeight(&weights, "a.dt_bias", if (bad == 3) &.{127} else &.{128}, .float32);
        try putValidationWeight(&weights, "a.o_norm.weight", if (bad == 0) &.{1} else &.{128}, .bfloat16);
        const cfg = model.ModelConfig{ .hidden_size = 128, .linear_key_head_dim = 128, .linear_num_value_heads = 1, .linear_conv_kernel_dim = 4 };
        if (bad == 4) {
            _ = try KdaLayer.load(&weights, "a", &cfg);
        } else try std.testing.expectError(error.InvalidGlmKdaWeight, KdaLayer.load(&weights, "a", &cfg));
    }
}

test "GLM HC loader preserves BF16 matrix and requires FP32 coefficients" {
    for ([_]bool{ false, true }) |rounded| {
        var weights = model_weights.Weights.init(std.testing.allocator);
        defer weights.deinit();
        try putValidationWeight(&weights, "a.hc_attn_fn", &.{ 24, 512 }, .bfloat16);
        try putValidationWeight(&weights, "a.hc_attn_scale", &.{3}, if (rounded) .bfloat16 else .float32);
        try putValidationWeight(&weights, "a.hc_attn_base", &.{24}, .float32);
        if (rounded) {
            try std.testing.expectError(error.InvalidGlmHc, Hc.load(&weights, "a", "hc_attn", 128));
        } else {
            const hc = try Hc.load(&weights, "a", "hc_attn", 128);
            try std.testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(hc.w));
        }
    }
}

fn loadLayerFixture() !model_weights.Weights {
    const t = std.testing;
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var loaded = try safetensors.loadBytes(t.allocator, @embedFile("../fixtures/glm5_layers.safetensors"), cpu);
    defer loaded.deinit();
    var weights = model_weights.Weights.init(t.allocator);
    errdefer weights.deinit();
    var it = loaded.tensors.iterator();
    while (it.next()) |e| {
        const value = e.value_ptr.*;
        e.value_ptr.* = .{};
        errdefer _ = mlx.mlx_array_free(value);
        const k = try t.allocator.dupe(u8, e.key_ptr.*);
        errdefer t.allocator.free(k);
        try weights.map.put(k, value);
    }
    return weights;
}

fn expectLayerReference(actual: Arr, expected: Arr, abs: f32, rel: f32) !void {
    try std.testing.expectEqualSlices(c_int, mlx.getShape(expected), mlx.getShape(actual));
    try std.testing.expectEqual(mlx.mlx_array_dtype(expected), mlx.mlx_array_dtype(actual));
    var ops = Ops{ .s = mlx.gpuStream() };
    defer ops.deinit();
    const a = try ops.contiguous(try ops.cast(actual, .float32));
    const e = try ops.contiguous(try ops.cast(expected, .float32));
    try mlx.check(mlx.mlx_array_eval(a));
    try mlx.check(mlx.mlx_array_eval(e));
    const size = mlx.mlx_array_size(a);
    for (mlx.mlx_array_data_float32(a).?[0..size], mlx.mlx_array_data_float32(e).?[0..size]) |v, want|
        try std.testing.expectApproxEqAbs(want, v, abs + rel * @abs(want));
}

test "GLM reference full KDA apply matches oMLX serial and irregular chunks" {
    try mlx.requireGpu();
    var fixture = try loadLayerFixture();
    defer fixture.deinit();
    const cfg = model.ModelConfig{ .hidden_size = 128, .linear_key_head_dim = 128, .linear_num_value_heads = 1, .linear_conv_kernel_dim = 4, .kda_gate_lower_bound = -5, .rms_norm_eps = 1e-5 };
    var layer = try KdaLayer.load(&fixture, "a", &cfg);
    defer layer.deinit();
    try layer.prepare(mlx.gpuStream());
    const Case = struct { label: []const u8, chunks: []const c_int };
    for ([_]Case{ .{ .label = "full", .chunks = &.{5} }, .{ .label = "serial", .chunks = &.{ 1, 1, 1, 1, 1 } }, .{ .label = "irregular", .chunks = &.{ 2, 1, 2 } }, .{ .label = "cold", .chunks = &.{5} } }) |case| {
        var state = @import("../trunk.zig").SSMCacheEntry{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = !std.mem.eql(u8, case.label, "cold") };
        defer _ = mlx.mlx_array_free(state.conv_state);
        defer _ = mlx.mlx_array_free(state.ssm_state);
        try mlx.check(mlx.mlx_array_set(&state.conv_state, fixture.get("initial.conv").?));
        try mlx.check(mlx.mlx_array_set(&state.ssm_state, fixture.get("initial.state").?));
        var pos: c_int = 0;
        for (case.chunks) |count| {
            var ops = Ops{ .s = mlx.gpuStream() };
            defer ops.deinit();
            const input = try ops.slice(fixture.get("input").?, 1, pos, pos + count);
            const output = try layer.apply(&ops, input, &cfg, &state);
            var name: [48]u8 = undefined;
            const reference = fixture.get(try std.fmt.bufPrint(&name, "{s}.output", .{case.label})).?;
            // One BF16 rounding unit plus a small cancellation allowance.
            try expectLayerReference(output, try ops.slice(reference, 1, pos, pos + count), 0.001, 0.01);
            try mlx.check(mlx.mlx_array_eval(state.conv_state));
            try mlx.check(mlx.mlx_array_eval(state.ssm_state));
            pos += count;
        }
        var name: [48]u8 = undefined;
        try expectLayerReference(state.conv_state, fixture.get(try std.fmt.bufPrint(&name, "{s}.conv", .{case.label})).?, 0.001, 0.01);
        try expectLayerReference(state.ssm_state, fixture.get(try std.fmt.bufPrint(&name, "{s}.state", .{case.label})).?, 1e-5, 0.001);
    }
}

test "GLM reference mHC assembled collapse and expand match oMLX" {
    try mlx.requireGpu();
    var fixture = try loadLayerFixture();
    defer fixture.deinit();
    var ops = Ops{ .s = mlx.gpuStream() };
    defer ops.deinit();
    const hc = try Hc.load(&fixture, "h", "hc_attn", 128);
    const cfg = model.ModelConfig{ .rms_norm_eps = 1e-5 };
    const input = fixture.get("hc.input").?;
    const collapsed = try hc.collapse(&ops, input, &cfg);
    defer collapsed.deinit();
    try expectLayerReference(collapsed.mixed, fixture.get("hc.mixed").?, 0.002, 0.008);
    try expectLayerReference(collapsed.post, fixture.get("hc.post").?, 2e-5, 0);
    try expectLayerReference(collapsed.comb, fixture.get("hc.comb").?, 2e-5, 0);
    const expanded = try primitive.hcExpand(input, collapsed.mixed, collapsed.post, collapsed.comb, ops.s);
    defer _ = mlx.mlx_array_free(expanded);
    try expectLayerReference(expanded, fixture.get("hc.expanded").?, 0.002, 0.008);
}

test "GLM reference SiLU preserves source BF16 convolution and dense FFN rounding" {
    try mlx.requireGpu();
    var fixture = try loadLayerFixture();
    defer fixture.deinit();
    var ops = Ops{ .s = mlx.gpuStream() };
    defer ops.deinit();
    const input = fixture.get("silu.input").?;
    try expectLayerReference(try ops.silu(input), fixture.get("silu.conv").?, 0, 0);
    const hi = try ops.scalar(10, .bfloat16);
    const lo = try ops.scalar(-10, .bfloat16);
    const gate = try ops.binary(.min, input, hi);
    const up = try ops.binary(.max, try ops.binary(.min, fixture.get("silu.up").?, hi), lo);
    try expectLayerReference(try ops.binary(.mul, try ops.silu(gate), up), fixture.get("silu.dense").?, 0, 0);
}

test "GLM prepared KDA constants preserve results and have idempotent ownership" {
    try mlx.requireGpu();
    var fixture = try loadLayerFixture();
    defer fixture.deinit();
    const cfg = model.ModelConfig{ .hidden_size = 128, .linear_key_head_dim = 128, .linear_num_value_heads = 1, .linear_conv_kernel_dim = 4, .kda_gate_lower_bound = -5, .rms_norm_eps = 1e-5 };
    var layer = try KdaLayer.load(&fixture, "a", &cfg);
    defer layer.deinit();
    var results: [2]Arr = undefined;
    var states: [2]Arr = undefined;
    var made: usize = 0;
    defer for (0..made) |i| {
        _ = mlx.mlx_array_free(results[i]);
        _ = mlx.mlx_array_free(states[i]);
    };
    for (0..2) |pass| {
        if (pass == 1) {
            try layer.prepare(mlx.gpuStream());
            const owned = layer.prepared_conv.ctx;
            try layer.prepare(mlx.gpuStream());
            try std.testing.expectEqual(owned, layer.prepared_conv.ctx);
        }
        var ops = Ops{ .s = mlx.gpuStream() };
        defer ops.deinit();
        var state = @import("../trunk.zig").SSMCacheEntry{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
        defer _ = mlx.mlx_array_free(state.conv_state);
        defer _ = mlx.mlx_array_free(state.ssm_state);
        const out = try layer.apply(&ops, fixture.get("input").?, &cfg, &state);
        try mlx.check(mlx.mlx_array_eval(out));
        try mlx.check(mlx.mlx_array_eval(state.ssm_state));
        results[pass] = try ops.result(out);
        states[pass] = try ops.result(state.ssm_state);
        made += 1;
    }
    try expectLayerReference(results[0], results[1], 0, 0);
    try expectLayerReference(states[0], states[1], 0, 0);
    layer.deinit();
    layer.deinit();
    try std.testing.expect(layer.prepared_conv.ctx == null and layer.prepared_decay.ctx == null);
}

fn expectLayerBits(actual: Arr, expected: Arr) !void {
    try std.testing.expectEqualSlices(c_int, mlx.getShape(expected), mlx.getShape(actual));
    try std.testing.expectEqual(mlx.mlx_array_dtype(expected), mlx.mlx_array_dtype(actual));
    try mlx.check(mlx.mlx_array_eval(actual));
    try mlx.check(mlx.mlx_array_eval(expected));
    const n = mlx.mlx_array_size(actual);
    if (mlx.mlx_array_dtype(actual) == .bfloat16) {
        for (mlx.mlx_array_data_bfloat16(actual).?[0..n], mlx.mlx_array_data_bfloat16(expected).?[0..n]) |x, y| try std.testing.expectEqual(y, x);
    } else {
        for (mlx.mlx_array_data_float32(actual).?[0..n], mlx.mlx_array_data_float32(expected).?[0..n]) |x, y| try std.testing.expectEqual(@as(u32, @bitCast(y)), @as(u32, @bitCast(x)));
    }
}

test "GLM fused KDA decode preserves output and FP32 state exactly" {
    try mlx.requireGpu();
    for ([_]u32{ 1, 3, 64 }) |heads| {
        var fixture = try loadLayerFixture();
        defer fixture.deinit();
        if (heads > 1) {
            const Repeated = struct { key: []const u8, axis: c_int };
            for ([_]Repeated{
                .{ .key = "a.q_proj.weight", .axis = 0 },   .{ .key = "a.k_proj.weight", .axis = 0 },   .{ .key = "a.v_proj.weight", .axis = 0 },
                .{ .key = "a.f_b_proj.weight", .axis = 0 }, .{ .key = "a.g_b_proj.weight", .axis = 0 }, .{ .key = "a.b_proj.weight", .axis = 0 },
                .{ .key = "a.o_proj.weight", .axis = 1 },   .{ .key = "a.q_conv1d.weight", .axis = 0 }, .{ .key = "a.k_conv1d.weight", .axis = 0 },
                .{ .key = "a.v_conv1d.weight", .axis = 0 }, .{ .key = "a.A_log", .axis = 0 },           .{ .key = "a.dt_bias", .axis = 0 },
                .{ .key = "initial.conv", .axis = 2 },      .{ .key = "initial.state", .axis = 1 },
            }) |spec| {
                const value = fixture.map.getPtr(spec.key).?;
                var repeated = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_repeat_axis(&repeated, value.*, @intCast(heads), spec.axis, mlx.gpuStream()));
                _ = mlx.mlx_array_free(value.*);
                value.* = repeated;
            }
        }
        {
            var setup = Ops{ .s = mlx.gpuStream() };
            defer setup.deinit();
            var head_scale: [64]f32 = undefined;
            var logs: [64]f32 = undefined;
            for (head_scale[0..heads], logs[0..heads], 0..) |*scale, *value, h| {
                scale.* = 0.5 + @as(f32, @floatFromInt(h)) / 64;
                value.* = -0.5 + @as(f32, @floatFromInt(h)) / 32;
            }
            const decay = fixture.map.getPtr("a.A_log").?;
            const decay_new = mlx.mlx_array_new_data(&logs, &[_]c_int{@intCast(heads)}, 1, .float32);
            _ = mlx.mlx_array_free(decay.*);
            decay.* = decay_new;
            const factors = try setup.own(mlx.mlx_array_new_data(&head_scale, &[_]c_int{ @intCast(heads), 1 }, 2, .float32));
            const beta = fixture.map.getPtr("a.b_proj.weight").?;
            const beta_new = try setup.result(try setup.cast(try setup.binary(.mul, beta.*, factors), .bfloat16));
            _ = mlx.mlx_array_free(beta.*);
            beta.* = beta_new;
            const initial = fixture.map.getPtr("initial.state").?;
            const initial_new = try setup.result(try setup.binary(.mul, initial.*, try setup.reshape(factors, &.{ 1, @intCast(heads), 1, 1 })));
            _ = mlx.mlx_array_free(initial.*);
            initial.* = initial_new;
        }
        const cfg = model.ModelConfig{ .hidden_size = 128, .linear_key_head_dim = 128, .linear_num_value_heads = heads, .linear_conv_kernel_dim = 4, .kda_gate_lower_bound = -5, .rms_norm_eps = 1e-5 };
        var layer = try KdaLayer.load(&fixture, "a", &cfg);
        try layer.prepare(mlx.gpuStream());
        defer layer.deinit();
        for ([_]bool{ false, true }) |initial| {
            var reference = @import("../trunk.zig").SSMCacheEntry{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = initial };
            defer _ = mlx.mlx_array_free(reference.conv_state);
            defer _ = mlx.mlx_array_free(reference.ssm_state);
            var fused = @import("../trunk.zig").SSMCacheEntry{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = initial };
            defer _ = mlx.mlx_array_free(fused.conv_state);
            defer _ = mlx.mlx_array_free(fused.ssm_state);
            if (initial) {
                var ops = Ops{ .s = mlx.gpuStream() };
                defer ops.deinit();
                const conv = try ops.slice(fixture.get("initial.conv").?, 0, 0, 1);
                const recurrent = try ops.slice(fixture.get("initial.state").?, 0, 0, 1);
                try mlx.check(mlx.mlx_array_set(&reference.conv_state, conv));
                try mlx.check(mlx.mlx_array_set(&fused.conv_state, conv));
                try mlx.check(mlx.mlx_array_set(&reference.ssm_state, recurrent));
                try mlx.check(mlx.mlx_array_set(&fused.ssm_state, recurrent));
            }
            for (0..5) |i| {
                var ops = Ops{ .s = mlx.gpuStream() };
                defer ops.deinit();
                const x = try ops.slice(try ops.slice(fixture.get("input").?, 0, 0, 1), 1, @intCast(i), @intCast(i + 1));
                const expected = try layer.applyReference(&ops, x, &cfg, &reference);
                const projected_before = @import("glm5_kda_fused.zig").projectedDispatchCount();
                const got = (try layer.applyFused(&ops, x, &cfg, &fused)) orelse return error.TestExpectedFusedKda;
                try std.testing.expectEqual(projected_before + 1, @import("glm5_kda_fused.zig").projectedDispatchCount());
                try expectLayerBits(got, expected);
                try expectLayerBits(fused.conv_state, reference.conv_state);
                try expectLayerBits(fused.ssm_state, reference.ssm_state);
            }
        }
    }
}

test "GLM KDA prework integration preserves whole layer and state bits" {
    try mlx.requireGpu();
    const prework = @import("glm5_kda_prework.zig");
    defer prework.forceReferenceForTest(false);
    var fixture = try loadLayerFixture();
    defer fixture.deinit();
    const cfg = model.ModelConfig{ .hidden_size = 128, .linear_key_head_dim = 128, .linear_num_value_heads = 1, .linear_conv_kernel_dim = 4, .kda_gate_lower_bound = -5, .rms_norm_eps = 1e-5 };
    var layer = try KdaLayer.load(&fixture, "a", &cfg);
    defer layer.deinit();
    try layer.prepare(mlx.gpuStream());
    for ([_]bool{ false, true }) |hot| {
        var old = @import("../trunk.zig").SSMCacheEntry{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = hot };
        defer _ = mlx.mlx_array_free(old.conv_state);
        defer _ = mlx.mlx_array_free(old.ssm_state);
        var fused = @import("../trunk.zig").SSMCacheEntry{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = hot };
        defer _ = mlx.mlx_array_free(fused.conv_state);
        defer _ = mlx.mlx_array_free(fused.ssm_state);
        if (hot) {
            var ops = Ops{ .s = mlx.gpuStream() };
            defer ops.deinit();
            const conv = try ops.slice(fixture.get("initial.conv").?, 0, 0, 1);
            const state = try ops.slice(fixture.get("initial.state").?, 0, 0, 1);
            try mlx.check(mlx.mlx_array_set(&old.conv_state, conv));
            try mlx.check(mlx.mlx_array_set(&fused.conv_state, conv));
            try mlx.check(mlx.mlx_array_set(&old.ssm_state, state));
            try mlx.check(mlx.mlx_array_set(&fused.ssm_state, state));
        }
        var start: c_int = 0;
        for ([_]c_int{ 2, 3 }) |rows| {
            var ops = Ops{ .s = mlx.gpuStream() };
            defer ops.deinit();
            const x = try ops.slice(try ops.slice(fixture.get("input").?, 0, 0, 1), 1, start, start + rows);
            const before = prework.dispatchCount();
            prework.forceReferenceForTest(true);
            const want = try layer.applyReference(&ops, x, &cfg, &old);
            try std.testing.expectEqual(before, prework.dispatchCount());
            prework.forceReferenceForTest(false);
            const got = try layer.applyReference(&ops, x, &cfg, &fused);
            try std.testing.expectEqual(before + 1, prework.dispatchCount());
            for ([_]Arr{ want, old.conv_state, old.ssm_state }, [_]Arr{ got, fused.conv_state, fused.ssm_state }) |lhs, rhs| {
                const a = try ops.contiguous(try ops.cast(lhs, .float32));
                const b = try ops.contiguous(try ops.cast(rhs, .float32));
                try mlx.check(mlx.mlx_array_eval(a));
                try mlx.check(mlx.mlx_array_eval(b));
                const size = mlx.mlx_array_size(a);
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(mlx.mlx_array_data_float32(a).?[0..size]), std.mem.sliceAsBytes(mlx.mlx_array_data_float32(b).?[0..size]));
            }
            start += rows;
        }
    }
}

test "GLM KDA prefill chunk reads the projections in place with the staged path's bits" {
    try mlx.requireGpu();
    const prework = @import("glm5_kda_prework.zig");
    defer prework.forceReferenceForTest(false);
    const s = mlx.gpuStream();
    var fx = Ops{ .s = s };
    defer fx.deinit();
    const dense = struct {
        fn linear(o: *Ops, n: c_int, k: c_int, seed: u64) !Linear {
            return Linear.of(try syntheticArray(o, &.{ n, k }, .bfloat16, seed, -0.2, 0.2), .{ .ctx = null }, .{ .ctx = null }, k, n);
        }
    };
    var layer = KdaLayer{
        .q = try dense.linear(&fx, 256, 256, 10),
        .k = try dense.linear(&fx, 256, 256, 20),
        .v = try dense.linear(&fx, 256, 256, 30),
        .fa = try dense.linear(&fx, 128, 256, 40),
        .fb = try dense.linear(&fx, 256, 128, 50),
        .ga = try dense.linear(&fx, 128, 256, 60),
        .gb = try dense.linear(&fx, 256, 128, 70),
        .beta = try dense.linear(&fx, 2, 256, 80),
        .out = try dense.linear(&fx, 256, 256, 90),
        .conv_q = try syntheticArray(&fx, &.{ 256, 1, 4 }, .bfloat16, 100, -0.5, 0.5),
        .conv_k = try syntheticArray(&fx, &.{ 256, 1, 4 }, .bfloat16, 101, -0.5, 0.5),
        .conv_v = try syntheticArray(&fx, &.{ 256, 1, 4 }, .bfloat16, 102, -0.5, 0.5),
        .a_log = try syntheticArray(&fx, &.{2}, .float32, 103, -1, 1),
        .dt_bias = try syntheticArray(&fx, &.{256}, .float32, 104, -1, 1),
        .out_norm = try syntheticArray(&fx, &.{128}, .bfloat16, 105, 0.5, 1.5),
    };
    defer layer.deinit();
    try layer.prepare(s);
    const cfg = model.ModelConfig{ .hidden_size = 256, .linear_key_head_dim = 128, .linear_num_value_heads = 2, .linear_conv_kernel_dim = 4, .kda_gate_lower_bound = -5, .rms_norm_eps = 1e-5 };
    for ([_]c_int{ 127, 128, 130, 515 }) |rows| for ([_]bool{ false, true }) |hot| {
        var ops = Ops{ .s = s };
        defer ops.deinit();
        const x = try syntheticArray(&ops, &.{ 1, rows, 256 }, .bfloat16, 7, -1, 1);
        var states: [2]@import("../trunk.zig").SSMCacheEntry = undefined;
        for (&states) |*state| {
            state.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = hot };
            if (hot) {
                try mlx.check(mlx.mlx_array_set(&state.conv_state, try syntheticArray(&ops, &.{ 1, 3, 768 }, .bfloat16, 11, -1, 1)));
                try mlx.check(mlx.mlx_array_set(&state.ssm_state, try syntheticArray(&ops, &.{ 1, 2, 128, 128 }, .float32, 12, -0.1, 0.1)));
            }
        }
        defer for (states) |state| {
            _ = mlx.mlx_array_free(state.conv_state);
            _ = mlx.mlx_array_free(state.ssm_state);
        };
        prework.forceReferenceForTest(true);
        const want = try layer.applyReference(&ops, x, &cfg, &states[0]);
        prework.forceReferenceForTest(false);
        const before = prework.partsDispatchCount();
        const got = try layer.applyReference(&ops, x, &cfg, &states[1]);
        try std.testing.expectEqual(before + @intFromBool(rows >= 128), prework.partsDispatchCount());
        for ([_]Arr{ want, states[0].conv_state, states[0].ssm_state }, [_]Arr{ got, states[1].conv_state, states[1].ssm_state }) |lhs, rhs| {
            const a = try ops.contiguous(try ops.cast(lhs, .float32));
            const b = try ops.contiguous(try ops.cast(rhs, .float32));
            try mlx.check(mlx.mlx_array_eval(a));
            try mlx.check(mlx.mlx_array_eval(b));
            const size = mlx.mlx_array_size(a);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(mlx.mlx_array_data_float32(a).?[0..size]), std.mem.sliceAsBytes(mlx.mlx_array_data_float32(b).?[0..size]));
        }
    };
}

test "GLM model A6 stored projection transpose and embedding rows preserve geometry" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const stream = mlx.gpuStream();
    var weights = model_weights.Weights.init(a);
    defer weights.deinit();
    var codes: [4 * 24]u32 = @splat(0);
    var values: [4 * 128]f32 = undefined;
    for (&values, 0..) |*v, i| {
        const code: u32 = @intCast((i + i / 128) % 64);
        const shift: u5 = @intCast((i * 6) % 32);
        codes[i * 6 / 32] |= code << shift;
        if (shift > 26) codes[i * 6 / 32 + 1] |= code >> @as(u5, @intCast(32 - @as(u32, shift)));
        v.* = @as(f32, @floatFromInt(code)) * 0.125 - 1;
    }
    const scales: [4]u16 = @splat(0x3e00);
    const biases: [4]u16 = @splat(0xbf80);
    try weights.map.put(try a.dupe(u8, "p.weight"), mlx.mlx_array_new_data(&codes, &[_]c_int{ 4, 24 }, 2, .uint32));
    try weights.map.put(try a.dupe(u8, "p.scales"), mlx.mlx_array_new_data(&scales, &[_]c_int{ 4, 1 }, 2, .bfloat16));
    try weights.map.put(try a.dupe(u8, "p.biases"), mlx.mlx_array_new_data(&biases, &[_]c_int{ 4, 1 }, 2, .bfloat16));
    const linear = try Linear.load(&weights, "p", 128);
    var ops = Ops{ .s = stream };
    defer ops.deinit();
    try std.testing.expectEqual(@as(c_int, 6), try storedAffineBits(linear.w, linear.scales, linear.biases));
    const dense = try ops.dequant(linear.w, linear.scales, linear.biases);
    const densef = try ops.cast(dense, .float32);
    try mlx.check(mlx.mlx_array_eval(densef));
    try std.testing.expectEqualSlices(f32, &values, mlx.mlx_array_data_float32(densef).?[0..values.len]);
    const x = try ops.ones(&.{ 1, 2, 128 }, .bfloat16);
    const y = try ops.cast(try linear.apply(&ops, x), .float32);
    try mlx.check(mlx.mlx_array_eval(y));
    for (mlx.mlx_array_data_float32(y).?[0..8]) |v| try std.testing.expectEqual(@as(f32, 376), v);
    const xt = try ops.ones(&.{ 1, 4 }, .bfloat16);
    const yt = try ops.cast(try ops.qmm(xt, linear.w, linear.scales, linear.biases, false), .float32);
    const ref = try ops.cast(try ops.binary(.mm, xt, dense), .float32);
    try mlx.check(mlx.mlx_array_eval(yt));
    try mlx.check(mlx.mlx_array_eval(ref));
    try std.testing.expectEqualSlices(f32, mlx.mlx_array_data_float32(ref).?[0..128], mlx.mlx_array_data_float32(yt).?[0..128]);
    const ids = try ops.own(mlx.mlx_array_new_data(&[_]u32{ 3, 1 }, &.{ 1, 2 }, 2, .uint32));
    const selected = try ops.dequant(try ops.take(linear.w, ids, 0), try ops.take(linear.scales, ids, 0), try ops.take(linear.biases, ids, 0));
    const expected = try ops.take(dense, ids, 0);
    try mlx.check(mlx.mlx_array_eval(selected));
    try mlx.check(mlx.mlx_array_eval(expected));
    try std.testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(expected).?[0..256], mlx.mlx_array_data_bfloat16(selected).?[0..256]);
    try std.testing.expectError(error.InvalidGlmLinear, Linear.load(&weights, "p", 256));
    try std.testing.expectError(error.InvalidAffine, storedAffineBits(try ops.zeros(&.{ 4, 25 }, .uint32), linear.scales, linear.biases));
    try std.testing.expectError(error.InvalidAffine, storedAffineBits(try ops.zeros(&.{ 4, 16 }, .uint32), linear.scales, linear.biases));
    try std.testing.expectError(error.InvalidAffine, storedAffineBits(linear.w, linear.scales, try ops.zeros(&.{ 4, 2 }, .bfloat16)));
}

test "GLM model A5 stored projection dequantizes to its codes and applies through the generic quantized matmul" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    var weights = model_weights.Weights.init(a);
    defer weights.deinit();
    var codes: [4 * 20]u32 = @splat(0);
    var values: [4 * 128]f32 = undefined;
    for (&values, 0..) |*v, i| {
        const code: u32 = @intCast((i + i / 128) % 32);
        const shift: u5 = @intCast((i * 5) % 32);
        codes[i * 5 / 32] |= code << shift;
        if (shift > 27) codes[i * 5 / 32 + 1] |= code >> @as(u5, @intCast(32 - @as(u32, shift)));
        v.* = @as(f32, @floatFromInt(code)) * 0.125 - 1;
    }
    const scales: [4]u16 = @splat(0x3e00);
    const biases: [4]u16 = @splat(0xbf80);
    try weights.map.put(try a.dupe(u8, "p.weight"), mlx.mlx_array_new_data(&codes, &[_]c_int{ 4, 20 }, 2, .uint32));
    try weights.map.put(try a.dupe(u8, "p.scales"), mlx.mlx_array_new_data(&scales, &[_]c_int{ 4, 1 }, 2, .bfloat16));
    try weights.map.put(try a.dupe(u8, "p.biases"), mlx.mlx_array_new_data(&biases, &[_]c_int{ 4, 1 }, 2, .bfloat16));
    const linear = try Linear.load(&weights, "p", 128);
    var ops = Ops{ .s = mlx.gpuStream() };
    defer ops.deinit();
    try std.testing.expectEqual(@as(c_int, 5), try storedAffineBits(linear.w, linear.scales, linear.biases));
    const dense = try ops.cast(try ops.dequant(linear.w, linear.scales, linear.biases), .float32);
    try mlx.check(mlx.mlx_array_eval(dense));
    try std.testing.expectEqualSlices(f32, &values, mlx.mlx_array_data_float32(dense).?[0..values.len]);
    const y = try ops.cast(try linear.apply(&ops, try ops.ones(&.{ 1, 2, 128 }, .bfloat16)), .float32);
    try mlx.check(mlx.mlx_array_eval(y));
    for (0..4) |row| {
        var want: f32 = 0;
        for (values[row * 128 ..][0..128]) |v| want += v;
        try std.testing.expectApproxEqAbs(want, mlx.mlx_array_data_float32(y).?[row], 0.5);
    }
    try std.testing.expectError(error.InvalidAffine, storedAffineBits(try ops.zeros(&.{ 4, 28 }, .uint32), linear.scales, linear.biases));
}

test "GLM FP8 projection follows MiMo source arithmetic at decode and prefill widths" {
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const n = 129;
    const k = 256;
    var codes: [n * k]u8 = undefined;
    var decoded: [n * k]u16 = undefined;
    const scales = [_]f32{ 0.125, 0.25, 0.5, 1.0 };
    for (&codes, &decoded, 0..) |*code, *weight, i| {
        code.* = if (i % 3 == 0) 0xb8 else 0x38; // exactly +/-1 in E4M3FN
        const value = (if (code.* == 0x38) @as(f32, 1) else -1) * scales[(i / k / 128) * 2 + i % k / 128];
        weight.* = @truncate(@as(u32, @bitCast(value)) >> 16);
    }
    var weights = model_weights.Weights.init(a);
    defer weights.deinit();
    try weights.map.put(try a.dupe(u8, "p.weight"), mlx.mlx_array_new_data(&codes, &.{ n, k }, 2, .uint8));
    try weights.map.put(try a.dupe(u8, "p.weight_scale_inv"), mlx.mlx_array_new_data(&scales, &.{ 2, 2 }, 2, .float32));
    const linear = try Linear.load(&weights, "p", k);
    for ([_]c_int{ 1, 3, 8, 16, 17, 128 }) |rows| {
        var ops = Ops{ .s = s };
        defer ops.deinit();
        const x = try ops.ones(&.{ 1, rows, k }, .bfloat16);
        const y = try linear.apply(&ops, x);
        try mlx.check(mlx.mlx_array_eval(y));
        const values = mlx.mlx_array_data_bfloat16(y).?;
        for (0..@intCast(rows)) |r| for (0..n) |o| {
            var expected: f32 = 0;
            for (decoded[o * k ..][0..k]) |w| expected += @as(f32, @bitCast(@as(u32, w) << 16));
            const actual: f32 = @bitCast(@as(u32, values[r * n + o]) << 16);
            try std.testing.expectEqual(expected, actual);
        };
        try std.testing.expectEqual(mlx.mlx_dtype.uint8, mlx.mlx_array_dtype(linear.w));
        try std.testing.expectEqual(@as(u64, n * k + scales.len * 4), @import("glm5_diagnostic.zig").storedBytes(&weights));
    }
}

test "GLM NAX arms and their bills follow the one NAX gate" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const packed_nax = @import("glm5_attention_nax_packed.zig");
    const index_nax = @import("glm5_indexpool_nax.zig");
    const decode_batch = @import("glm5_attention_decode_batch.zig");
    const cluster = @import("glm5_kda_prefill_cluster.zig");
    const dense_once = @import("glm5_a6_dense_once.zig");
    const mla_prefill = @import("glm5_mla_prefill_batch.zig");
    const mla_verify = @import("glm5_mla_verify_batch.zig");
    for ([_]?bool{ null, false }) |gate| {
        const forced = @import("sushi_exl3").device.forceMatrix(gate);
        defer forced.end();
        const on = naxArms();
        var ops = Ops{ .s = s };
        defer ops.deinit();
        const latent = @import("glm5_latent.zig").Latent{ .data = try ops.zeros(&.{ 4, 512 }, .bfloat16) };
        const none: [2051]i32 = @splat(-1);
        const selected = try ops.own(mlx.mlx_array_new_data(&none, &.{ 1, 2051 }, 2, .int32));
        const composites = packed_nax.compositeCount();
        try std.testing.expect((try packed_nax.run(&ops, try ops.zeros(&.{ 1, 64, 512 }, .bfloat16), latent, selected, 3, 4, 1.0 / 16.0)) != null);
        try std.testing.expectEqual(!on, packed_nax.compositeCount() > composites);
        try std.testing.expectEqual(@as(usize, 32 * 1024 * 1024), decode_batch.scratchLimit());
        const scores = try index_nax.tryScores(try ops.zeros(&.{ 16, 32, 128 }, .bfloat16), try ops.zeros(&.{ 3584, 128 }, .bfloat16), try ops.zeros(&.{ 16, 32 }, .bfloat16), 3584 * 4 - 16, 3584, s);
        if (scores) |value| _ = try ops.own(value);
        try std.testing.expectEqual(on, scores != null);
        const a6 = [_]Arr{ try ops.zeros(&.{ 1, 2048, 4096 }, .bfloat16), try ops.zeros(&.{ 8192, 768 }, .uint32), try ops.zeros(&.{ 8192, 32 }, .bfloat16) };
        try std.testing.expectEqual(on, (try dense_once.tryPrefill(&ops, a6[0], a6[1], a6[2], a6[2])) != null);
        const bank = [_]Arr{ try ops.zeros(&.{ 64, 256, 96 }, .uint32), try ops.zeros(&.{ 64, 256, 4 }, .bfloat16) };
        try std.testing.expectEqual(on, (try mla_prefill.run(&ops, .{ .x = try ops.zeros(&.{ 128, 64, 1, 256 }, .bfloat16), .w = bank[0], .scales = bank[1], .biases = bank[1] }, .query)) != null);
        const stored = try ops.zeros(&.{ 64, 256, 512 }, .bfloat16);
        try std.testing.expectEqual(on, (try mla_prefill.run(&ops, .{ .x = try ops.zeros(&.{ 128, 64, 1, 256 }, .bfloat16), .w = stored }, .query)) != null);
        try std.testing.expectEqual(on, (try mla_verify.run(&ops, .{ .x = try ops.zeros(&.{ 3, 64, 1, 256 }, .bfloat16), .w = bank[0], .scales = bank[1], .biases = bank[1] }, .query)) != null);
        try std.testing.expectEqual(on, cluster.enabled());
        const bills = [_]usize{
            try index_nax.transientBudget(2048, 2),
            try cluster.transientBudget(2048, 2),
            try dense_once.transientBudget(2048, 2),
            try mla_prefill.transientBudget(2048, 2),
        };
        for (bills) |bill| try std.testing.expectEqual(on, bill > 0);
        try std.testing.expect(try packed_nax.compositeBytes(packed_nax.composite_rows) <= packed_nax.scratch_limit);
    }
}

pub fn syntheticArray(ops: *Ops, shape: []const c_int, dtype: mlx.mlx_dtype, seed: u64, low: f32, high: f32) !Arr {
    const key = try ops.slot();
    try mlx.check(mlx.mlx_random_key(key, seed));
    const out = try ops.slot();
    if (dtype == .uint32)
        try mlx.check(mlx.mlx_random_bits(out, shape.ptr, shape.len, 4, key.*, ops.s))
    else
        try mlx.check(mlx.mlx_random_uniform(out, try ops.scalar(low, dtype), try ops.scalar(high, dtype), shape.ptr, shape.len, dtype, key.*, ops.s));
    try mlx.check(mlx.mlx_array_eval(out.*));
    return out.*;
}

const BoundKind = enum { dense_bf16, dense_f32, affine5, affine6, affine8, a6, fp8 };

/// A weight of each stored kind under `p`, `n` rows by `k` inputs, in host memory the map owns.
fn putKind(weights: *model_weights.Weights, kind: BoundKind, n: usize, k: usize) !void {
    const a = std.testing.allocator;
    const rows: c_int = @intCast(n);
    var prng = std.Random.DefaultPrng.init(0x61a0 + @as(u64, @intFromEnum(kind)));
    const rnd = prng.random();
    switch (kind) {
        .dense_bf16, .dense_f32 => {
            const data = try a.alloc(f32, n * k);
            defer a.free(data);
            for (data) |*v| v.* = rnd.float(f32) - 0.5;
            if (kind == .dense_f32) {
                try weights.map.put(try a.dupe(u8, "p.weight"), mlx.mlx_array_new_data(data.ptr, &.{ rows, @intCast(k) }, 2, .float32));
            } else {
                const half = try a.alloc(u16, n * k);
                defer a.free(half);
                for (half, data) |*h, v| h.* = @truncate(@as(u32, @bitCast(v)) >> 16);
                try weights.map.put(try a.dupe(u8, "p.weight"), mlx.mlx_array_new_data(half.ptr, &.{ rows, @intCast(k) }, 2, .bfloat16));
            }
        },
        .fp8 => {
            const codes = try a.alloc(u8, n * k);
            defer a.free(codes);
            for (codes) |*c| c.* = if (rnd.boolean()) 0x38 else 0xb8;
            const grid = [_]f32{ 0.125, 0.25, 0.5, 1.0 };
            const blocks: usize = (n + 127) / 128;
            const scales = try a.alloc(f32, blocks * (k / 128));
            defer a.free(scales);
            for (scales, 0..) |*s, i| s.* = grid[i % grid.len];
            try weights.map.put(try a.dupe(u8, "p.weight"), mlx.mlx_array_new_data(codes.ptr, &.{ rows, @intCast(k) }, 2, .uint8));
            try weights.map.put(try a.dupe(u8, "p.weight_scale_inv"), mlx.mlx_array_new_data(scales.ptr, &.{ @intCast(blocks), @intCast(k / 128) }, 2, .float32));
        },
        .affine5, .affine6, .affine8, .a6 => {
            const bits: usize = switch (kind) {
                .affine5 => 5,
                .affine8 => 8,
                else => 6,
            };
            const words = k * bits / 32;
            const codes = try a.alloc(u32, n * words);
            defer a.free(codes);
            for (codes) |*c| c.* = rnd.int(u32);
            const grid = try a.alloc(u16, n * (k / 128));
            defer a.free(grid);
            for (grid) |*g| g.* = 0x3c00 | (rnd.int(u16) & 0x03ff);
            const offsets = try a.alloc(u16, grid.len);
            defer a.free(offsets);
            for (offsets) |*g| g.* = 0xbd00 | (rnd.int(u16) & 0x03ff);
            try weights.map.put(try a.dupe(u8, "p.weight"), mlx.mlx_array_new_data(codes.ptr, &.{ rows, @intCast(words) }, 2, .uint32));
            try weights.map.put(try a.dupe(u8, "p.scales"), mlx.mlx_array_new_data(grid.ptr, &.{ rows, @intCast(k / 128) }, 2, .bfloat16));
            try weights.map.put(try a.dupe(u8, "p.biases"), mlx.mlx_array_new_data(offsets.ptr, &.{ rows, @intCast(k / 128) }, 2, .bfloat16));
        },
    }
}

/// `Linear.apply` before kinds were bound: the weight's dtype read on every call.
fn unboundApply(ops: *Ops, w: Arr, sc: Arr, bi: Arr, x: Arr) !Arr {
    if (mlx.mlx_array_dtype(w) == .uint8) return ops.own(if (reference_numerics or teacher)
        try fp8_block.linear(ops.s, x, w, sc)
    else
        try fp8_block.linearServing(ops.s, x, w, sc));
    if (sc.ctx != null) {
        if (try @import("glm5_a6_dense_once.zig").tryPrefill(ops, x, w, sc, bi)) |result| return result;
        return ops.qmm(x, w, sc, bi, true);
    }
    return ops.binary(.mm, x, try ops.transpose(w, &.{ 1, 0 }));
}

fn kindShape(kind: BoundKind) [2]usize {
    return switch (kind) {
        .a6 => .{ 1536, 4096 },
        .fp8 => .{ 129, 256 },
        else => .{ 256, 512 },
    };
}

test "GLM bound linear: every stored kind gives the bytes of the per-call dtype dispatch" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const saved_int8 = affine_int8_nax.override;
    affine_int8_nax.override = false;
    defer affine_int8_nax.override = saved_int8;
    for (std.enums.values(BoundKind)) |kind| {
        var weights = model_weights.Weights.init(std.testing.allocator);
        defer weights.deinit();
        const shape = kindShape(kind);
        try putKind(&weights, kind, shape[0], shape[1]);
        const linear = try Linear.load(&weights, "p", @intCast(shape[1]));
        for ([_]c_int{ 1, 3, 17, 2048 }) |rows| {
            var ops = Ops{ .s = s };
            defer ops.deinit();
            const x = try syntheticArray(&ops, &.{ 1, rows, @intCast(shape[1]) }, .bfloat16, 5 + @as(u64, @intCast(rows)), -1, 1);
            const want = try unboundApply(&ops, linear.w, linear.scales, linear.biases, x);
            for (0..2) |_| {
                const got = try linear.apply(&ops, x);
                try std.testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
                try std.testing.expectEqual(mlx.mlx_array_dtype(want), mlx.mlx_array_dtype(got));
                var eq = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(eq);
                try mlx.check(mlx.mlx_array_equal(&eq, want, got, false, s));
                var same = false;
                try mlx.check(mlx.mlx_array_item_bool(&same, eq));
                try std.testing.expect(same);
            }
        }
    }
}

test "GLM bound linear: a projection reads no weight dtype, shape or bits per call" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    for (std.enums.values(BoundKind)) |kind| {
        var weights = model_weights.Weights.init(std.testing.allocator);
        defer weights.deinit();
        const shape = kindShape(kind);
        try putKind(&weights, kind, shape[0], shape[1]);
        const linear = try Linear.load(&weights, "p", @intCast(shape[1]));
        var ops = Ops{ .s = s };
        defer ops.deinit();
        const x = try syntheticArray(&ops, &.{ 1, 3, @intCast(shape[1]) }, .bfloat16, 9, -1, 1);
        _ = try linear.apply(&ops, x);
        const before = mlx.query_count;
        _ = try linear.apply(&ops, x);
        const queries = mlx.query_count - before;
        if (kind == .fp8) {
            // The FP8 kernel validates its own operands; the dispatch adds nothing to it.
            const direct = mlx.query_count;
            _ = try ops.own(try fp8_block.linearServing(s, x, linear.w, linear.scales));
            try std.testing.expectEqual(mlx.query_count - direct, queries);
        } else {
            // Affine arms check only the activation's shape to gate prefill INT8/A6 and read nothing of the weight.
            const max_queries: u64 = switch (kind) {
                .a6, .affine5, .affine6, .affine8 => 2,
                else => 0,
            };
            try std.testing.expect(queries <= max_queries);
        }
    }
}

test "GLM affine INT8 NAX: prefill engages on A5/A6/A8 g128 with shared reuse and respects decode, reference, and teacher gates" {
    try mlx.requireGpu();
    if (!naxArms()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const saved_override = affine_int8_nax.override;
    const saved_ref = reference_numerics;
    const saved_teacher = teacher;
    affine_int8_nax.override = null;
    reference_numerics = false;
    teacher = false;
    defer {
        affine_int8_nax.override = saved_override;
        reference_numerics = saved_ref;
        teacher = saved_teacher;
    }

    const k: usize = 512;
    const n: usize = 512;
    const m: c_int = @intCast(affine_int8_nax.MIN_M);
    for ([_]BoundKind{ .affine5, .affine6, .affine8 }) |kind| {
        var weights = model_weights.Weights.init(std.testing.allocator);
        defer weights.deinit();
        try putKind(&weights, kind, n, k);
        const lin = try Linear.load(&weights, "p", @intCast(k));
        var ops = Ops{ .s = s };
        defer ops.deinit();
        const x = try syntheticArray(&ops, &.{ 1, m, @intCast(k) }, .bfloat16, @as(u64, 401) + @intFromEnum(kind), -1, 1);

        const eng_before = affine_int8_nax.engaged;
        const got = try lin.apply(&ops, x);
        try std.testing.expectEqual(eng_before + 1, affine_int8_nax.engaged);

        const ref = try ops.qmmBits(x, lin.w, lin.scales, lin.biases, true, lin.bits);
        try mlx.check(mlx.mlx_array_eval(got));
        try mlx.check(mlx.mlx_array_eval(ref));
        var got32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(got32);
        var ref32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref32);
        try mlx.check(mlx.mlx_astype(&got32, got, .float32, s));
        try mlx.check(mlx.mlx_astype(&ref32, ref, .float32, s));
        try mlx.check(mlx.mlx_array_eval(got32));
        try mlx.check(mlx.mlx_array_eval(ref32));
        const count = mlx.mlx_array_size(got32);
        const gs = mlx.mlx_array_data_float32(got32).?[0..count];
        const rs = mlx.mlx_array_data_float32(ref32).?[0..count];
        var err_sq: f64 = 0;
        var ref_sq: f64 = 0;
        for (gs, rs) |g, r| {
            const d = @as(f64, g) - @as(f64, r);
            err_sq += d * d;
            ref_sq += @as(f64, r) * @as(f64, r);
        }
        try std.testing.expect(@sqrt(err_sq / @max(ref_sq, 1e-12)) < 2.5e-2);

        // Decode rows (< MIN_M) must not engage INT8 NAX.
        const x_dec = try ops.slice(x, 1, 0, 3);
        const dec_before = affine_int8_nax.engaged;
        _ = try lin.apply(&ops, x_dec);
        try std.testing.expectEqual(dec_before, affine_int8_nax.engaged);

        // reference_numerics and teacher modes must both bypass INT8 NAX.
        reference_numerics = true;
        const ref_before = affine_int8_nax.engaged;
        _ = try lin.apply(&ops, x);
        try std.testing.expectEqual(ref_before, affine_int8_nax.engaged);
        reference_numerics = false;

        teacher = true;
        const teach_before = affine_int8_nax.engaged;
        _ = try lin.apply(&ops, x);
        try std.testing.expectEqual(teach_before, affine_int8_nax.engaged);
        teacher = false;
    }

    // Shared activation reuse across 3 distinct sibling linears (KDA Q/K/V pattern):
    // 3 GEMMs, 1 activation quantization, matching individual INT8 projections bit-for-bit.
    var w0 = model_weights.Weights.init(std.testing.allocator);
    defer w0.deinit();
    var w1 = model_weights.Weights.init(std.testing.allocator);
    defer w1.deinit();
    var w2 = model_weights.Weights.init(std.testing.allocator);
    defer w2.deinit();
    try putKind(&w0, .affine6, n, k);
    try putKind(&w1, .affine5, n, k);
    try putKind(&w2, .affine8, n, k);
    const lins = [_]Linear{
        try Linear.load(&w0, "p", @intCast(k)),
        try Linear.load(&w1, "p", @intCast(k)),
        try Linear.load(&w2, "p", @intCast(k)),
    };
    var ops = Ops{ .s = s };
    defer ops.deinit();
    const x = try syntheticArray(&ops, &.{ 1, m, @intCast(k) }, .bfloat16, 777, -1, 1);
    const eng_before = affine_int8_nax.engaged;
    const q_before = affine_int8_nax.quant_calls;
    var shared_outs: [3]Arr = undefined;
    try Linear.applyShared(&ops, x, &lins, &shared_outs);
    try std.testing.expectEqual(eng_before + 3, affine_int8_nax.engaged);
    try std.testing.expectEqual(q_before + 1, affine_int8_nax.quant_calls);
    for (lins, shared_outs) |lin, got| {
        const single = try lin.apply(&ops, x);
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, single, got, false, s));
        var same = false;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try std.testing.expect(same);
    }

    // Narrow standalone projection (N=256 < MIN_UNSHARED_N) declines INT8 NAX, while applyShared
    // still amortizes one GS=128 quantization across narrow siblings.
    var nw0 = model_weights.Weights.init(std.testing.allocator);
    defer nw0.deinit();
    var nw1 = model_weights.Weights.init(std.testing.allocator);
    defer nw1.deinit();
    try putKind(&nw0, .affine5, 256, k);
    try putKind(&nw1, .affine8, 256, k);
    const nlins = [_]Linear{
        try Linear.load(&nw0, "p", @intCast(k)),
        try Linear.load(&nw1, "p", @intCast(k)),
    };
    const eng_narrow = affine_int8_nax.engaged;
    _ = try nlins[0].apply(&ops, x);
    try std.testing.expectEqual(eng_narrow, affine_int8_nax.engaged);
    var nshared: [2]Arr = undefined;
    const q_narrow = affine_int8_nax.quant_calls;
    try Linear.applyShared(&ops, x, &nlins, &nshared);
    try std.testing.expectEqual(eng_narrow + 2, affine_int8_nax.engaged);
    try std.testing.expectEqual(q_narrow + 1, affine_int8_nax.quant_calls);

    // Mixed 1 narrow affine (N=256 < MIN_UNSHARED_N) + 1 dense linear has count == 1 < 2:
    // delegates to lin.apply and declines INT8 NAX cleanly without wasting quantizeRows.
    var dw = model_weights.Weights.init(std.testing.allocator);
    defer dw.deinit();
    try putKind(&dw, .dense_bf16, 256, k);
    const mixed_lins = [_]Linear{
        nlins[0],
        try Linear.load(&dw, "p", @intCast(k)),
    };
    var mixed_outs: [2]Arr = undefined;
    const eng_mix = affine_int8_nax.engaged;
    const q_mix = affine_int8_nax.quant_calls;
    try Linear.applyShared(&ops, x, &mixed_lins, &mixed_outs);
    try std.testing.expectEqual(eng_mix, affine_int8_nax.engaged);
    try std.testing.expectEqual(q_mix, affine_int8_nax.quant_calls);
}

test "GLM DenseMlp fuses clamped SwiGLU -> int8 for affine and FP8 prefill and respects reference/teacher/tap gates" {
    try mlx.requireGpu();
    if (!naxArms()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var ops = Ops{ .s = s };
    defer ops.deinit();

    const saved_ref = reference_numerics;
    const saved_teacher = teacher;
    const saved_tap = linear_tap;
    const saved_aff_ov = affine_int8_nax.override;
    const saved_fp8_ov = fp8_int8_nax.block_override;
    const saved_fp8_ref = fp8_block.reference_route;
    defer {
        reference_numerics = saved_ref;
        teacher = saved_teacher;
        linear_tap = saved_tap;
        affine_int8_nax.override = saved_aff_ov;
        fp8_int8_nax.block_override = saved_fp8_ov;
        fp8_block.reference_route = saved_fp8_ref;
    }
    reference_numerics = false;
    teacher = false;
    linear_tap = null;
    affine_int8_nax.override = true;
    fp8_int8_nax.block_override = true;
    fp8_block.reference_route = false;

    const m: c_int = 256;
    const hidden: u32 = 512;
    const inter: u32 = 512;
    const key = try ops.slot();
    try mlx.check(mlx.mlx_random_key(key, 0x6150));
    const x = try ops.slot();
    try mlx.check(mlx.mlx_random_normal(x, &[_]c_int{ 1, m, @intCast(hidden) }, 3, .bfloat16, 0, 0.8, key.*, s));

    // 1. Affine DenseMlp: fused SwiGLU -> int8 engages and skips glm5_activation BF16 materialization.
    var w_aff = model_weights.Weights.init(std.testing.allocator);
    defer w_aff.deinit();
    try putKind(&w_aff, .affine6, @intCast(inter), @intCast(hidden));
    const gate_lin = try Linear.load(&w_aff, "p", hidden);
    var w_down = model_weights.Weights.init(std.testing.allocator);
    defer w_down.deinit();
    try putKind(&w_down, .affine6, @intCast(hidden), @intCast(inter));
    const down_lin = try Linear.load(&w_down, "p", inter);
    const mlp_aff = DenseMlp{ .gate = gate_lin, .up = gate_lin, .down = down_lin };

    const sw_before = affine_int8_nax.fused_swiglu_quant_calls;
    const q_before = affine_int8_nax.quant_calls;
    const y_fused = try mlp_aff.apply(&ops, x.*, 10);
    // 1 shared quantizeRows for (gate, up), 1 fused SwiGLU->int8 for down (NOT 2 quantizeRows!).
    try std.testing.expectEqual(sw_before + 1, affine_int8_nax.fused_swiglu_quant_calls);
    try std.testing.expectEqual(q_before + 1, affine_int8_nax.quant_calls);

    // Reference mode bypasses fusion and matches closely.
    reference_numerics = true;
    const sw_ref = affine_int8_nax.fused_swiglu_quant_calls;
    const y_ref = try mlp_aff.apply(&ops, x.*, 10);
    try std.testing.expectEqual(sw_ref, affine_int8_nax.fused_swiglu_quant_calls);
    reference_numerics = false;

    const gf = try @import("../test_support.zig").evalToF32(std.testing.allocator, y_fused, @intCast(m * @as(c_int, @intCast(hidden))), s);
    defer std.testing.allocator.free(gf);
    const rf = try @import("../test_support.zig").evalToF32(std.testing.allocator, y_ref, @intCast(m * @as(c_int, @intCast(hidden))), s);
    defer std.testing.allocator.free(rf);
    var num: f64 = 0;
    var den: f64 = 0;
    for (gf, rf) |g_v, r_v| {
        const d: f64 = @as(f64, g_v) - @as(f64, r_v);
        num += d * d;
        den += @as(f64, r_v) * @as(f64, r_v);
    }
    try std.testing.expect(@sqrt(num / @max(den, 1e-12)) < 0.05);

    // 2. FP8 DenseMlp: fused SwiGLU -> int8 engages and Linear.applyShared shares 1 FP8 quant across gate+up.
    var w_fp8 = model_weights.Weights.init(std.testing.allocator);
    defer w_fp8.deinit();
    try putKind(&w_fp8, .fp8, @intCast(inter), @intCast(hidden));
    const fp8_lin = try Linear.load(&w_fp8, "p", hidden);
    const mlp_fp8 = DenseMlp{ .gate = fp8_lin, .up = fp8_lin, .down = fp8_lin };

    const fsw_before = fp8_int8_nax.fused_swiglu_quant_calls;
    const fq_before = fp8_int8_nax.quant_calls;
    const y_fp8 = try mlp_fp8.apply(&ops, x.*, 10);
    try mlx.check(mlx.mlx_array_eval(y_fp8));
    try std.testing.expectEqual(fsw_before + 1, fp8_int8_nax.fused_swiglu_quant_calls);
    try std.testing.expectEqual(fq_before + 1, fp8_int8_nax.quant_calls);
}
