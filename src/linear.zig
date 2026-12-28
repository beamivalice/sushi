//! A trunk linear as the kind its weight is stored in, decided once when the weight is bound: dense, affine, FP8
//! block or trellis. A projection costs one tag switch, with no dtype query on the weight and no lookup of its
//! quantization parameters. A `Linear` borrows the arrays it holds: whoever loaded them frees them.
const std = @import("std");
const mlx = @import("tensor.zig");
const sushi_trellis = @import("sushi_trellis");
const fp8_block = @import("fp8_block.zig");
const fp8_int8_nax = @import("fp8_int8_nax.zig");
const expert_quant_mod = @import("expert_quant.zig");
const log = @import("log.zig");
const mlx_util = @import("tensor_util.zig");
const model_mod = @import("model.zig");
const verify_moe = @import("verify_moe.zig");
const affine_int8_nax = @import("affine_int8_nax.zig");
const nax_gate = @import("nax_gate.zig");
const expectError = @import("test_expect.zig").expectError;

const trellis_trunk = sushi_trellis.trunk;
const ModelConfig = model_mod.ModelConfig;
const QuantMode = model_mod.QuantMode;

pub const QuantParams = struct { bits: u32, group_size: u32, mode: QuantMode = .affine };

fn isValidAffineBits(bits: u64) bool {
    return switch (bits) {
        2, 3, 4, 5, 6, 8 => true,
        else => false,
    };
}

fn isValidAffineGroupSize(gs: u64) bool {
    return switch (gs) {
        32, 64, 128 => true,
        else => false,
    };
}

fn invalidQuantParams(comptime fmt: []const u8, args: anytype) error{InvalidQuantParams} {
    log.err("[quant] invalid quantization parameters: " ++ fmt ++ "\n", args);
    return error.InvalidQuantParams;
}

fn validateQuantShapes(w: mlx.mlx_array, sc: mlx.mlx_array) error{InvalidQuantParams}!struct { w_cols: u64, s_cols: u64, packed_bits: u64 } {
    const w_shape = mlx.getShape(w);
    const s_shape = mlx.getShape(sc);
    if (w_shape.len < 2 or s_shape.len < 2) {
        return invalidQuantParams("expected >=2D weight/scales (got w ndim={d}, sc ndim={d})", .{ w_shape.len, s_shape.len });
    }
    if (w_shape.len != s_shape.len or !std.mem.eql(c_int, w_shape[0 .. w_shape.len - 1], s_shape[0 .. s_shape.len - 1])) {
        return invalidQuantParams("weight/scales leading shape mismatch (w ndim={d}, sc ndim={d})", .{ w_shape.len, s_shape.len });
    }
    const w_cols = std.math.cast(u64, w_shape[w_shape.len - 1]) orelse return invalidQuantParams("negative weight columns ({d})", .{w_shape[w_shape.len - 1]});
    const s_cols = std.math.cast(u64, s_shape[s_shape.len - 1]) orelse return invalidQuantParams("negative scales columns ({d})", .{s_shape[s_shape.len - 1]});
    if (w_cols == 0 or s_cols == 0) {
        return invalidQuantParams("zero columns (w_cols={d}, s_cols={d})", .{ w_cols, s_cols });
    }
    const packed_bits = std.math.mul(u64, w_cols, 32) catch return invalidQuantParams("packed bit count overflow (w_cols={d})", .{w_cols});
    return .{ .w_cols = w_cols, .s_cols = s_cols, .packed_bits = packed_bits };
}

fn solveAffineUnhinted(w_cols: u64, s_cols: u64, preferred_gs: u32) error{InvalidQuantParams}!QuantParams {
    const packed_bits = std.math.mul(u64, w_cols, 32) catch return invalidQuantParams("packed bit count overflow (w_cols={d})", .{w_cols});
    if (packed_bits % s_cols != 0) {
        return invalidQuantParams("w_cols*32 ({d}) not divisible by s_cols ({d})", .{ packed_bits, s_cols });
    }
    const ratio = packed_bits / s_cols;
    if (isValidAffineGroupSize(preferred_gs) and ratio % preferred_gs == 0) {
        const bits = ratio / preferred_gs;
        if (isValidAffineBits(bits)) {
            return .{ .bits = @intCast(bits), .group_size = preferred_gs, .mode = .affine };
        }
    }
    var match: ?QuantParams = null;
    inline for ([_]u32{ 32, 64, 128 }) |gs| {
        if (ratio % gs == 0) {
            const bits = ratio / gs;
            if (isValidAffineBits(bits)) {
                if (match != null) {
                    return invalidQuantParams("ambiguous unhinted affine ratio={d} (w_cols={d}, s_cols={d}, preferred_gs={d})", .{ ratio, w_cols, s_cols, preferred_gs });
                }
                match = .{ .bits = @intCast(bits), .group_size = gs, .mode = .affine };
            }
        }
    }
    return match orelse invalidQuantParams("no valid affine (bits, gs) for ratio={d} (w_cols={d}, s_cols={d}, preferred_gs={d})", .{ ratio, w_cols, s_cols, preferred_gs });
}

pub fn floatDtypeTable(dtype: mlx.mlx_dtype) bool {
    return dtype == .bfloat16 or dtype == .float16 or dtype == .float32;
}

pub fn affineParamsFromGeometry(w: mlx.mlx_array, sc: mlx.mlx_array, in_dim: u32) ?QuantParams {
    if (sc.ctx == null) return null;
    const w_shape = mlx.getShape(w);
    const s_shape = mlx.getShape(sc);
    if (w_shape.len < 2 or s_shape.len < 2) return null;
    const w_cols = std.math.cast(u64, w_shape[w_shape.len - 1]) orelse return null;
    const s_cols = std.math.cast(u64, s_shape[s_shape.len - 1]) orelse return null;
    const geom = expert_quant_mod.affineGeomFromShapes(w_cols, s_cols, in_dim) orelse return null;
    return .{ .bits = geom.bits, .group_size = geom.group_size, .mode = .affine };
}

fn fpQuantModeFor(bits: u64, group_size: u64) ?QuantMode {
    if (bits == 8 and group_size == 32) return .mxfp8;
    if (bits == 4 and group_size == 32) return .mxfp4;
    return null;
}

pub fn computeQuantParams(config: *const ModelConfig, w: mlx.mlx_array, sc: mlx.mlx_array, in_dim: ?u32) error{InvalidQuantParams}!QuantParams {
    const dims = try validateQuantShapes(w, sc);
    const w_cols = dims.w_cols;
    const s_cols = dims.s_cols;
    const packed_bits = dims.packed_bits;
    const sc_dtype = mlx.mlx_array_dtype(sc);

    if (sc_dtype == .uint8) {
        if (in_dim) |in| {
            if (in == 0) return invalidQuantParams("zero in_dim for fp weight (w_cols={d}, s_cols={d})", .{ w_cols, s_cols });
            if (packed_bits % in != 0 or in % s_cols != 0) {
                return invalidQuantParams("fp geometry mismatch (w_cols={d}, s_cols={d}, in_dim={d})", .{ w_cols, s_cols, in });
            }
            const bits = packed_bits / in;
            const gs = in / s_cols;
            const mode = fpQuantModeFor(bits, gs) orelse {
                return invalidQuantParams("unsupported fp quant (bits={d}, gs={d}, w_cols={d}, s_cols={d}, in_dim={d})", .{ bits, gs, w_cols, s_cols, in });
            };
            if (config.quant_mode != .affine and bits == config.quant_bits and gs == config.quant_group_size) {
                return .{ .bits = config.quant_bits, .group_size = config.quant_group_size, .mode = config.quant_mode };
            }
            return .{ .bits = @intCast(bits), .group_size = @intCast(gs), .mode = mode };
        }
        if (packed_bits % s_cols != 0) {
            return invalidQuantParams("fp w_cols*32 ({d}) not divisible by s_cols ({d})", .{ packed_bits, s_cols });
        }
        const ratio = packed_bits / s_cols;
        if (config.quant_mode != .affine and fpQuantModeFor(config.quant_bits, config.quant_group_size) != config.quant_mode) {
            return invalidQuantParams("invalid config fp quant (mode={s}, bits={d}, gs={d})", .{ @tagName(config.quant_mode), config.quant_bits, config.quant_group_size });
        }
        if (ratio == 4 * 32) return .{ .bits = 4, .group_size = 32, .mode = .mxfp4 };
        if (ratio == 8 * 32) return .{ .bits = 8, .group_size = 32, .mode = .mxfp8 };
        return invalidQuantParams("invalid fp ratio={d} (w_cols={d}, s_cols={d})", .{ ratio, w_cols, s_cols });
    }

    if (!floatDtypeTable(sc_dtype)) {
        return invalidQuantParams("unsupported scales dtype={s} (w_cols={d}, s_cols={d})", .{ @tagName(sc_dtype), w_cols, s_cols });
    }

    if (in_dim) |in| {
        if (in == 0) return invalidQuantParams("zero in_dim for affine weight (w_cols={d}, s_cols={d})", .{ w_cols, s_cols });
        const geom = expert_quant_mod.affineGeomFromShapes(w_cols, s_cols, in) orelse {
            return invalidQuantParams("invalid affine geometry (w_cols={d}, s_cols={d}, in_dim={d})", .{ w_cols, s_cols, in });
        };
        return .{ .bits = geom.bits, .group_size = geom.group_size, .mode = .affine };
    }

    if (config.quant_mode == .affine) {
        return solveAffineUnhinted(w_cols, s_cols, config.quant_group_size);
    }

    return solveAffineUnhinted(w_cols, s_cols, 64);
}

pub const Affine = struct {
    w: mlx.mlx_array,
    s: mlx.mlx_array,
    b: mlx.mlx_array,
    /// Solved by the first projection and shared by every copy of the `Linear`. Behind a pointer because a projection
    /// holds `*const Linear`, which the compiler may assume is never written. One cell per bound bank, kept for the
    /// process.
    solved: *Solved,

    /// `bits` is 0 until the first projection reads the activation's inner dimension, which a tensor whose group size
    /// differs from the model's needs to be told apart (`computeQuantParams`); the three are then fixed.
    pub const Solved = struct { bits: u32 = 0, group: u32 = 0, mode: QuantMode = .affine };

    /// The bank's (bits, group size, mode), solved on the first call from the activation `x` it is applied to.
    pub fn params(self: *const Affine, ctx: Ctx, x: mlx.mlx_array) !QuantParams {
        return self.solvedParams() orelse try self.solve(ctx.config, mlx_util.lastDim(x));
    }

    /// The parameters for an activation `in_dim` wide, solved now unless a projection already did.
    pub fn solve(self: *const Affine, config: *const ModelConfig, in_dim: ?u32) !QuantParams {
        if (self.solvedParams()) |qp| return qp;
        const qp = try computeQuantParams(config, self.w, self.s, in_dim);
        self.solved.* = .{ .bits = qp.bits, .group = qp.group_size, .mode = qp.mode };
        return qp;
    }

    pub fn solvedParams(self: *const Affine) ?QuantParams {
        const cell = self.solved;
        if (cell.bits == 0) return null;
        return .{ .bits = cell.bits, .group_size = cell.group, .mode = cell.mode };
    }
};

pub const Trellis = struct {
    w: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    dec: sushi_trellis.format.Decode,
    geo: *const sushi_trellis.linear.Geo,
};

/// What a projection needs of the engine, per call.
pub const Ctx = struct {
    s: mlx.mlx_stream,
    config: *const ModelConfig,
    /// A spec verify's launches (`trunk.matmul`): trellis rows stay on one arm up to 16.
    wide: bool = false,
};

/// Pre-quantized activation format consumed directly by `Linear.applyPreQuant` / `Linear.applySharedPreQuant`.
pub const PreQuantPlan = enum {
    none,
    affine_g64,
    affine_g128,
    fp8_block_g128,
    mxfp8_g32,

    pub fn quantizeSwiglu(
        self: PreQuantPlan,
        s: mlx.mlx_stream,
        gate: mlx.mlx_array,
        up: mlx.mlx_array,
        grouped_pad: bool,
        clamp_limit: ?f32,
    ) !?PreQuantActivation {
        return switch (self) {
            .none => null,
            .affine_g64 => if (try affine_int8_nax.quantizeSwigluRows(s, gate, up, 64, grouped_pad, clamp_limit)) |qa| .{ .affine = qa } else null,
            .affine_g128 => if (try affine_int8_nax.quantizeSwigluRows(s, gate, up, 128, grouped_pad, clamp_limit)) |qa| .{ .affine = qa } else null,
            .fp8_block_g128 => if (try fp8_int8_nax.quantizeSwigluRowsGs(s, gate, up, grouped_pad, 128, clamp_limit)) |qa| .{ .fp8 = qa } else null,
            .mxfp8_g32 => if (try fp8_int8_nax.quantizeSwigluRowsGs(s, gate, up, grouped_pad, 32, clamp_limit)) |qa| .{ .fp8 = qa } else null,
        };
    }

    pub fn quantizeRmsNorm(
        self: PreQuantPlan,
        s: mlx.mlx_stream,
        x: mlx.mlx_array,
        w: mlx.mlx_array,
        eps: f32,
        grouped_pad: bool,
    ) !?PreQuantActivation {
        return switch (self) {
            .none => null,
            .affine_g64 => if (try affine_int8_nax.quantizeRmsNormRows(s, x, w, eps, 64, grouped_pad)) |qa| .{ .affine = qa } else null,
            .affine_g128 => if (try affine_int8_nax.quantizeRmsNormRows(s, x, w, eps, 128, grouped_pad)) |qa| .{ .affine = qa } else null,
            .fp8_block_g128 => if (try fp8_int8_nax.quantizeRmsNormRowsGs(s, x, w, eps, grouped_pad, 128)) |qa| .{ .fp8 = qa } else null,
            .mxfp8_g32 => if (try fp8_int8_nax.quantizeRmsNormRowsGs(s, x, w, eps, grouped_pad, 32)) |qa| .{ .fp8 = qa } else null,
        };
    }

    pub fn quantizeAddRmsNorm(
        self: PreQuantPlan,
        s: mlx.mlx_stream,
        a: mlx.mlx_array,
        b: mlx.mlx_array,
        w: mlx.mlx_array,
        eps: f32,
        grouped_pad: bool,
    ) !?PreQuantAddRmsNorm {
        return switch (self) {
            .none => null,
            .affine_g64 => if (try affine_int8_nax.quantizeAddRmsNormRows(s, a, b, w, eps, 64, grouped_pad)) |r| .{ .sum = r.sum, .qa = .{ .affine = r.qa } } else null,
            .affine_g128 => if (try affine_int8_nax.quantizeAddRmsNormRows(s, a, b, w, eps, 128, grouped_pad)) |r| .{ .sum = r.sum, .qa = .{ .affine = r.qa } } else null,
            .fp8_block_g128 => if (try fp8_int8_nax.quantizeAddRmsNormRowsGs(s, a, b, w, eps, grouped_pad, 128)) |r| .{ .sum = r.sum, .qa = .{ .fp8 = r.qa } } else null,
            .mxfp8_g32 => if (try fp8_int8_nax.quantizeAddRmsNormRowsGs(s, a, b, w, eps, grouped_pad, 32)) |r| .{ .sum = r.sum, .qa = .{ .fp8 = r.qa } } else null,
        };
    }
};

pub const PreQuantActivation = union(enum) {
    affine: affine_int8_nax.QuantizedActivation,
    fp8: fp8_int8_nax.QuantizedActivation,

    pub fn deinit(self: PreQuantActivation) void {
        switch (self) {
            .affine => |qa| qa.deinit(),
            .fp8 => |qa| qa.deinit(),
        }
    }
};

pub const PreQuantAddRmsNorm = struct {
    sum: mlx.mlx_array,
    qa: PreQuantActivation,

    pub fn deinit(self: PreQuantAddRmsNorm) void {
        _ = mlx.mlx_array_free(self.sum);
        self.qa.deinit();
    }
};

pub const Linear = union(enum) {
    /// No weight bound: an absent projection, or a weight struct nobody bound.
    absent,
    /// `[in, out]`, transposed at load.
    dense: mlx.mlx_array,
    affine: Affine,
    /// u8 codes and f32 tile scales, the FP8 source linear.
    fp8_block: struct { w: mlx.mlx_array, s: mlx.mlx_array },
    trellis: Trellis,

    /// The kind `w`, `s`, `b` are stored as: u8 codes are FP8 block, u16 words are a trellis bank (`s` and `b` its
    /// input and output scales), a weight with no scales is dense, any other an affine bank.
    pub fn bind(config: *const ModelConfig, w: mlx.mlx_array, s: mlx.mlx_array, b: mlx.mlx_array) !Linear {
        if (w.ctx == null) return .absent;
        switch (mlx.mlx_array_dtype(w)) {
            .uint8 => return .{ .fp8_block = .{ .w = w, .s = s } },
            .uint16 => return .{ .trellis = .{
                .w = w,
                .suh = s,
                .svh = b,
                .dec = config.trunk_quant orelse return error.TrunkQuantMissing,
                .geo = try sushi_trellis.linear.Geo.get(w, null, .{ .exact = true }),
            } },
            else => {},
        }
        if (s.ctx == null) return .{ .dense = w };
        const cell = try std.heap.smp_allocator.create(Affine.Solved);
        cell.* = .{};
        return .{ .affine = .{ .w = w, .s = s, .b = b, .solved = cell } };
    }

    /// The weight handle, for the encoder's tap.
    pub fn weight(self: *const Linear) mlx.mlx_array {
        return switch (self.*) {
            .absent => .{ .ctx = null },
            .dense => |w| w,
            .fp8_block => |f| f.w,
            inline .affine, .trellis => |p| p.w,
        };
    }

    /// The scales handle (`suh` for trellis), or null-ctx when dense or absent.
    pub fn scales(self: *const Linear) mlx.mlx_array {
        return switch (self.*) {
            .absent, .dense => .{ .ctx = null },
            .fp8_block => |f| f.s,
            .affine => |a| a.s,
            .trellis => |t| t.suh,
        };
    }

    /// The biases handle (`svh` for trellis), or null-ctx when dense, fp8_block, or absent.
    pub fn biases(self: *const Linear) mlx.mlx_array {
        return switch (self.*) {
            .absent, .dense, .fp8_block => .{ .ctx = null },
            .affine => |a| a.b,
            .trellis => |t| t.svh,
        };
    }

    /// `x @ W`, in the numbers the kind's path has always given.
    pub fn apply(self: *const Linear, ctx: Ctx, x: mlx.mlx_array) !mlx.mlx_array {
        return self.applyImpl(ctx, x, null, true);
    }

    /// Generalized `x @ W + scale * (x @ A) @ B` across any `Linear` storage format (dense, affine,
    /// FP8-block, or STQ/EXL3 trellis) on Sushi Cooler. Zero overhead when `lora == null`.
    pub fn applyWithLora(
        self: *const Linear,
        ctx: Ctx,
        x: mlx.mlx_array,
        lora: ?@import("tensor/loop_ops.zig").LoraPair,
    ) !mlx.mlx_array {
        const base = try self.apply(ctx, x);
        if (lora == null) return base;
        return @import("lora_rt.zig").applyLoraConsumeBase(ctx.s, base, x, lora);
    }

    /// Joined `17..64`-row trellis projection on Sushi Cooler: routes eligible contiguous EXL3 banks through
    /// precompiled `projectRowsI8` (`sushi_trellis_dense_row32_i8`) inside the caller's `GemmScope`, leaving
    /// `<= 16` rows, stacked banks, non-NAX hardware, and legacy MLX streams on `apply`.
    pub fn applyJoinedTrellis(self: *const Linear, ctx: Ctx, x: mlx.mlx_array) !mlx.mlx_array {
        if (!mlx.engine.isStream(ctx.s) or !ctx.wide) return self.apply(ctx, x);
        const t = switch (self.*) {
            .trellis => |*tr| tr,
            else => return self.apply(ctx, x),
        };
        const sh = mlx.getShape(x);
        if (sh.len < 2 or sh.len > 8) return self.apply(ctx, x);
        const in_dim = sh[sh.len - 1];
        var rows: c_int = 1;
        for (sh[0 .. sh.len - 1]) |d| rows *= d;
        const mode: sushi_trellis.project_rows.Mode = .{ .exact = true, .wide = true, .i8_row32 = true };
        if (rows <= sushi_trellis.project_rows.ROWS_NAX_BF16_MAX or rows > sushi_trellis.project_rows.rowsMax(mode)) {
            return self.apply(ctx, x);
        }
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, x, &[_]c_int{ rows, in_dim }, 2, ctx.s));
        if (!sushi_trellis.project_rows.projectRowsI8ServesFor(flat, t.w, t.suh, t.svh, mode, t.dec)) return self.apply(ctx, x);
        const y = try sushi_trellis.linear.linearWith(
            ctx.s,
            flat,
            .{ .trellis = t.w, .suh = t.suh, .svh = t.svh },
            t.dec,
            .{ .rows = mode, .decoded_billed = true },
        );
        defer _ = mlx.mlx_array_free(y);
        var out_shape: [8]c_int = undefined;
        @memcpy(out_shape[0..sh.len], sh);
        out_shape[sh.len - 1] = @intCast(trellis_trunk.outDim(t.w));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_reshape(&out, y, &out_shape, sh.len, ctx.s));
        return out;
    }

    fn applyImpl(self: *const Linear, ctx: Ctx, x: mlx.mlx_array, in_hint: ?u32, comptime check_prefill: bool) !mlx.mlx_array {
        switch (self.*) {
            .absent => return error.LinearUnbound,
            .dense => |w| return verify_moe.qmatmulBits(x, w, .{}, .{}, 0, 64, .affine, ctx.s),
            .fp8_block => |f| return fp8_block.linearServing(ctx.s, x, f.w, f.s),
            .trellis => |*t| return trellis_trunk.matmulGeo(ctx.s, x, t.w, t.suh, t.svh, t.geo, t.dec, ctx.wide),
            .affine => |*a| {
                const qp = if (in_hint) |hint| try a.solve(ctx.config, hint) else try a.params(ctx, x);
                return if (check_prefill)
                    verify_moe.qmatmulBits(x, a.w, a.s, a.b, qp.bits, qp.group_size, qp.mode, ctx.s)
                else
                    verify_moe.qmatmulBitsNoPrefill(x, a.w, a.s, a.b, qp.bits, qp.group_size, qp.mode, ctx.s);
            },
        }
    }

    fn isMxfp8Compat(qp: anytype, a: *const Affine) bool {
        return a.s.ctx != null and (qp.mode == .mxfp8 or (qp.mode == .affine and qp.bits == 8 and qp.group_size == 32 and a.b.ctx == null));
    }

    fn applySharedFp8(ctx: Ctx, x: mlx.mlx_array, linears: []const *const Linear, outs: []mlx.mlx_array) !bool {
        if (fp8_block.shared().reference_route or linears.len < 2 or outs.len < linears.len) return false;
        if (!nax_gate.verifyQmmNaxAvailable() or x.ctx == null or !mlx.streamIsGpu(ctx.s)) return false;
        const xsh = mlx.getShape(x);
        if (xsh.len < 2 or xsh.len > 8 or xsh[xsh.len - 1] <= 0) return false;
        const k = xsh[xsh.len - 1];
        const rows = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
        if (rows < @min(fp8_int8_nax.shared().block_min_m, fp8_int8_nax.shared().mxfp8_min_m)) return false;
        if (@mod(k, 64) != 0) return false;
        const dt = mlx.mlx_array_dtype(x);
        if (dt != .bfloat16 and dt != .float16) return false;

        var eligible_block: usize = 0;
        var eligible_mxfp8: usize = 0;
        var last_block: usize = 0;
        var last_mxfp8: usize = 0;
        for (linears, 0..) |lin, idx| {
            switch (lin.*) {
                .fp8_block => |f| {
                    if (f.w.ctx != null) {
                        const wsh = mlx.getShape(f.w);
                        if (wsh.len == 2 and wsh[0] > 0 and
                            fp8_int8_nax.canProjectBlock(rows, k, dt, f.w, f.s, fp8_block.RowSplit.dense(@intCast(wsh[0]))))
                        {
                            eligible_block += 1;
                            last_block = idx;
                        }
                    }
                },
                .affine => |*a| {
                    const qp = a.solve(ctx.config, @intCast(k)) catch continue;
                    if (isMxfp8Compat(qp, a) and fp8_int8_nax.canMatmulMxfp8(rows, k, dt, a.w, a.s)) {
                        eligible_mxfp8 += 1;
                        last_mxfp8 = idx;
                    }
                },
                else => {},
            }
        }
        if (eligible_block < 2 and eligible_mxfp8 < 2) return false;

        var qa_block_opt: ?fp8_int8_nax.QuantizedActivation = null;
        defer if (qa_block_opt) |qa| qa.deinit();
        var qa_mxfp8_opt: ?fp8_int8_nax.QuantizedActivation = null;
        defer if (qa_mxfp8_opt) |qa| qa.deinit();
        var block_failed = false;
        var mxfp8_failed = false;

        var done: usize = 0;
        errdefer for (outs[0..done]) |o| {
            _ = mlx.mlx_array_free(o);
        };
        for (linears, outs[0..linears.len], 0..) |lin, *out, idx| {
            switch (lin.*) {
                .fp8_block => |f| if (eligible_block >= 2 and !block_failed and f.w.ctx != null) {
                    const wsh = mlx.getShape(f.w);
                    if (wsh.len == 2 and wsh[0] > 0) {
                        const split = fp8_block.RowSplit.dense(@intCast(wsh[0]));
                        if (fp8_int8_nax.canProjectBlock(rows, k, dt, f.w, f.s, split)) {
                            if (qa_block_opt == null) {
                                qa_block_opt = try fp8_int8_nax.quantizeRowsGs(ctx.s, x, false, 128);
                                if (qa_block_opt == null) block_failed = true;
                            }
                            if (qa_block_opt) |qa| {
                                var one: [1]mlx.mlx_array = .{.{}};
                                const ok = try fp8_int8_nax.projectBlockQuantized(ctx.s, qa, xsh, f.w, f.s, split, &one);
                                if (idx == last_block) {
                                    qa.deinit();
                                    qa_block_opt = null;
                                }
                                if (ok) {
                                    out.* = one[0];
                                    done += 1;
                                    continue;
                                }
                            }
                        }
                    }
                },
                .affine => |*a| if (eligible_mxfp8 >= 2 and !mxfp8_failed) {
                    const qp = a.solve(ctx.config, @intCast(k)) catch null;
                    if (qp) |p| {
                        if (isMxfp8Compat(p, a) and fp8_int8_nax.canMatmulMxfp8(rows, k, dt, a.w, a.s)) {
                            if (qa_mxfp8_opt == null) {
                                qa_mxfp8_opt = try fp8_int8_nax.quantizeRows(ctx.s, x, false);
                                if (qa_mxfp8_opt == null) mxfp8_failed = true;
                            }
                            if (qa_mxfp8_opt) |qa| {
                                const my = try fp8_int8_nax.matmulMxfp8Quantized(ctx.s, qa, xsh, a.w, a.s);
                                if (idx == last_mxfp8) {
                                    qa.deinit();
                                    qa_mxfp8_opt = null;
                                }
                                if (my) |y| {
                                    out.* = y;
                                    done += 1;
                                    continue;
                                }
                            }
                        }
                    }
                },
                else => {},
            }
            out.* = try lin.apply(ctx, x);
            done += 1;
        }
        return true;
    }

    /// Project multiple `linears` from the same `x`, sharing one canonical-K INT8 activation
    /// quantization across all eligible affine-64/128 or fp8_block/mxfp8 projections during prefill.
    pub fn applyShared(ctx: Ctx, x: mlx.mlx_array, linears: []const *const Linear, outs: []mlx.mlx_array) !void {
        std.debug.assert(linears.len == outs.len);
        if (try applySharedFp8(ctx, x, linears, outs)) return;
        if (linears.len >= 2 and affine_int8_nax.enabled() and nax_gate.verifyQmmNaxAvailable() and x.ctx != null and mlx.streamIsGpu(ctx.s)) blk: {
            var affine_count: usize = 0;
            for (linears) |lin| {
                if (lin.* == .affine and lin.affine.b.ctx != null) affine_count += 1;
            }
            if (affine_count < 2) break :blk;

            const xsh = mlx.getShape(x);
            if (xsh.len < 2 or xsh.len > 8 or xsh[xsh.len - 1] <= 0) break :blk;
            const last = xsh[xsh.len - 1];
            if (@mod(last, 64) != 0) break :blk;
            const rows = mlx.mlx_array_size(x) / @as(usize, @intCast(last));
            if (rows < affine_int8_nax.MIN_M) {
                if (rows < verify_moe.PREFILL_DQ_GEMM_MIN_M) {
                    var done: usize = 0;
                    errdefer for (outs[0..done]) |o| {
                        _ = mlx.mlx_array_free(o);
                    };
                    for (linears, outs) |lin, *out| {
                        out.* = try lin.applyImpl(ctx, x, @intCast(last), false);
                        done += 1;
                    }
                    return;
                }
                break :blk;
            }
            const dt = mlx.mlx_array_dtype(x);
            if (dt != .bfloat16 and dt != .float16) break :blk;

            var eligible_64: usize = 0;
            var eligible_128: usize = 0;
            var last_64: usize = 0;
            var last_128: usize = 0;
            for (linears, 0..) |lin, idx| {
                if (lin.* == .affine) {
                    const a = &lin.affine;
                    const qp = a.solve(ctx.config, @intCast(last)) catch continue;
                    if (a.b.ctx != null and qp.mode == .affine and
                        affine_int8_nax.canMatmulQuantized(rows, xsh, dt, a.w, a.s, a.b, qp.bits, qp.group_size))
                    {
                        if (qp.group_size == 128) {
                            eligible_128 += 1;
                            last_128 = idx;
                        } else {
                            eligible_64 += 1;
                            last_64 = idx;
                        }
                    }
                }
            }
            if (eligible_64 < 2 and eligible_128 < 2) break :blk;

            var qa64_opt: ?affine_int8_nax.QuantizedActivation = null;
            defer if (qa64_opt) |qa| qa.deinit();
            var qa128_opt: ?affine_int8_nax.QuantizedActivation = null;
            defer if (qa128_opt) |qa| qa.deinit();
            var qa64_failed = false;
            var qa128_failed = false;

            var done: usize = 0;
            errdefer for (outs[0..done]) |o| {
                _ = mlx.mlx_array_free(o);
            };
            for (linears, outs, 0..) |lin, *out, idx| {
                if (lin.* == .affine) {
                    const a = &lin.affine;
                    const qp = a.solve(ctx.config, @intCast(last)) catch null;
                    if (qp) |p| {
                        const shared_gs = (p.group_size == 64 and eligible_64 >= 2) or (p.group_size == 128 and eligible_128 >= 2);
                        if (shared_gs and a.b.ctx != null and p.mode == .affine and
                            affine_int8_nax.canMatmulQuantized(rows, xsh, dt, a.w, a.s, a.b, p.bits, p.group_size))
                        {
                            const qa_slot: *?affine_int8_nax.QuantizedActivation = if (p.group_size == 128) &qa128_opt else &qa64_opt;
                            const failed_slot: *bool = if (p.group_size == 128) &qa128_failed else &qa64_failed;
                            const last_idx = if (p.group_size == 128) last_128 else last_64;
                            if (qa_slot.* == null and !failed_slot.*) {
                                qa_slot.* = try affine_int8_nax.quantizeRows(ctx.s, x, p.group_size, false);
                                if (qa_slot.* == null) failed_slot.* = true;
                            }
                            if (qa_slot.*) |qa| {
                                const iy = try affine_int8_nax.matmulQuantized(ctx.s, qa, xsh, a.w, a.s, a.b, p.bits, p.group_size);
                                if (idx == last_idx) {
                                    qa.deinit();
                                    qa_slot.* = null;
                                }
                                if (iy) |y| {
                                    out.* = y;
                                    done += 1;
                                    continue;
                                }
                            }
                        }
                    }
                }
                out.* = try lin.apply(ctx, x);
                done += 1;
            }
            return;
        }
        var done: usize = 0;
        errdefer for (outs[0..done]) |o| {
            _ = mlx.mlx_array_free(o);
        };
        for (linears, outs) |lin, *out| {
            out.* = try lin.apply(ctx, x);
            done += 1;
        }
    }

    /// Returns the INT8 NAX pre-quantized activation format this linear is guaranteed to consume
    /// directly without falling back to BF16, or `.none` when ineligible.
    pub fn preQuantPlan(self: *const Linear, ctx: Ctx, rows: usize, k: c_int, dt: mlx.mlx_dtype, shared: bool) PreQuantPlan {
        if (!mlx.streamIsGpu(ctx.s) or !nax_gate.verifyQmmNaxAvailable()) return .none;
        if ((dt != .bfloat16 and dt != .float16) or k <= 0) return .none;
        return switch (self.*) {
            .fp8_block => |f| blk: {
                if (fp8_block.shared().reference_route or f.w.ctx == null) break :blk .none;
                const wsh = mlx.getShape(f.w);
                if (wsh.len != 2 or wsh[0] <= 0) break :blk .none;
                break :blk if (fp8_int8_nax.canProjectBlock(rows, k, dt, f.w, f.s, fp8_block.RowSplit.dense(@intCast(wsh[0]))))
                    .fp8_block_g128
                else
                    .none;
            },
            .affine => |*a| blk: {
                const qp = a.solve(ctx.config, @intCast(k)) catch break :blk .none;
                if (!fp8_block.shared().reference_route and isMxfp8Compat(qp, a)) {
                    break :blk if (fp8_int8_nax.canMatmulMxfp8(rows, k, dt, a.w, a.s)) .mxfp8_g32 else .none;
                }
                if (a.b.ctx != null and qp.mode == .affine and
                    affine_int8_nax.canMatmulPreQuant(rows, k, dt, a.w, a.s, a.b, qp.bits, qp.group_size, shared))
                {
                    break :blk if (qp.group_size == 128) .affine_g128 else .affine_g64;
                }
                break :blk .none;
            },
            .absent, .dense, .trellis => .none,
        };
    }

    /// Returns a shared `PreQuantPlan` ONLY when EVERY linear in `linears` consumes that exact format.
    pub fn sharedPreQuantPlan(ctx: Ctx, linears: []const *const Linear, rows: usize, k: c_int, dt: mlx.mlx_dtype) PreQuantPlan {
        if (linears.len == 0) return .none;
        const shared = linears.len >= 2;
        const plan = linears[0].preQuantPlan(ctx, rows, k, dt, shared);
        if (plan == .none) return .none;
        for (linears[1..]) |lin| {
            if (lin.preQuantPlan(ctx, rows, k, dt, true) != plan) return .none;
        }
        return plan;
    }

    /// Project a pre-quantized INT8 activation directly through this linear with zero BF16 activation
    /// materialization and zero standalone `quantizeRows` dispatch.
    pub fn applyPreQuant(self: *const Linear, ctx: Ctx, qa: PreQuantActivation, x_shape: []const c_int) !?mlx.mlx_array {
        if (x_shape.len < 2 or x_shape.len > 8) return null;
        const k = x_shape[x_shape.len - 1];
        if (k <= 0) return null;
        return switch (self.*) {
            .fp8_block => |f| blk: {
                if (fp8_block.shared().reference_route or qa != .fp8 or f.w.ctx == null) break :blk null;
                const wsh = mlx.getShape(f.w);
                if (wsh.len != 2 or wsh[0] <= 0) break :blk null;
                var one: [1]mlx.mlx_array = .{.{}};
                if (try fp8_int8_nax.blockQmmPreQuant(ctx.s, qa.fp8, x_shape, f.w, f.s, fp8_block.RowSplit.dense(@intCast(wsh[0])), &one)) {
                    break :blk one[0];
                }
                break :blk null;
            },
            .affine => |*a| blk: {
                const qp = a.solve(ctx.config, @intCast(k)) catch break :blk null;
                if (!fp8_block.shared().reference_route and isMxfp8Compat(qp, a)) {
                    if (qa != .fp8) break :blk null;
                    break :blk try fp8_int8_nax.mxfp8QmmPreQuant(ctx.s, qa.fp8, x_shape, a.w, a.s);
                }
                if (qa != .affine or a.b.ctx == null or qp.mode != .affine) break :blk null;
                break :blk try affine_int8_nax.qmatmulPreQuant(ctx.s, qa.affine, x_shape, a.w, a.s, a.b, qp.bits, qp.group_size);
            },
            .absent, .dense, .trellis => null,
        };
    }

    /// Project multiple sibling linears from a single pre-quantized INT8 activation.
    pub fn applySharedPreQuant(ctx: Ctx, qa: PreQuantActivation, x_shape: []const c_int, linears: []const *const Linear, outs: []mlx.mlx_array) !bool {
        std.debug.assert(linears.len == outs.len);
        var done: usize = 0;
        errdefer for (outs[0..done]) |o| {
            _ = mlx.mlx_array_free(o);
        };
        for (linears, outs) |lin, *out| {
            const y = (try lin.applyPreQuant(ctx, qa, x_shape)) orelse {
                for (outs[0..done]) |o| _ = mlx.mlx_array_free(o);
                return false;
            };
            out.* = y;
            done += 1;
        }
        return true;
    }

    pub const AffinePrefillKind = enum { none, int8_nax, dq_fallback };
    pub const AffinePrefillInfo = struct {
        kind: AffinePrefillKind = .none,
        in_dim: u64 = 0,
        out_dim: u64 = 0,
        bits: u32 = 0,
        group_size: u32 = 0,
        is_f16: bool = false,
        shared_int8_eligible: bool = false,
    };

    /// Classifies an affine linear for prefill scratch/dequant billing using the exact
    /// geometry and parameter rules of `verify_moe.prefillAffine`.
    pub fn affinePrefillInfo(self: *const Linear, config: *const ModelConfig, in_hint: ?u32) AffinePrefillInfo {
        if (self.* != .affine) return .{};
        const a = &self.affine;
        if (a.w.ctx == null or a.s.ctx == null or a.b.ctx == null) return .{};
        const wsh = mlx.getShape(a.w);
        if (wsh.len != 2 or wsh[0] <= 0 or wsh[1] <= 0) return .{};
        const qp = a.solve(config, in_hint) catch return .{};
        if (qp.mode != .affine or qp.bits == 0) return .{};
        const out_dim: u64 = @intCast(wsh[0]);
        const in_dim: u64 = (@as(u64, @intCast(wsh[1])) * 32) / qp.bits;
        const k_cint = std.math.cast(c_int, in_dim) orelse return .{};
        const s_dt = mlx.mlx_array_dtype(a.s);
        const base_eligible = affine_int8_nax.covers(qp.bits, qp.group_size) and
            affine_int8_nax.weightEligibleFor(a.w, a.s, a.b, s_dt, qp.bits, qp.group_size, k_cint);
        const int8_eligible = base_eligible and out_dim >= affine_int8_nax.MIN_UNSHARED_N;
        return .{
            .kind = if (int8_eligible) .int8_nax else .dq_fallback,
            .in_dim = in_dim,
            .out_dim = out_dim,
            .bits = qp.bits,
            .group_size = qp.group_size,
            .is_f16 = s_dt == .float16,
            .shared_int8_eligible = base_eligible and out_dim >= affine_int8_nax.MIN_SHARED_N,
        };
    }

    /// The engine pool's bytes `apply` holds beside its output over `rows` 16-bit rows of `in` -> `out`: a trellis
    /// GEMM's prepared rows and f16 plane, an affine prefill's quantized activation scratch (or dequantized weight
    /// fallback when INT8 NAX is ineligible), or fp8/mxfp8 INT8 NAX scratch. Dense counts none.
    pub fn scratchBytes(self: *const Linear, ctx: Ctx, rows: u64, in: u64, out: u64) u64 {
        const pool = @import("tensor/pool_class.zig").poolBytes;
        return switch (self.*) {
            .trellis => |*t| if (trellis_trunk.gemmRows(rows, ctx.wide)) blk: {
                const tsh = mlx.getShape(t.w);
                const out_c = std.math.cast(c_int, out) orelse break :blk pool(rows * in * 2) + pool(rows * out * 2);
                if (@rem(in, 128) == 0 and tsh.len == 4) {
                    if (sushi_trellis.kernels.packedRate(tsh[3])) |rate| {
                        if (sushi_trellis.kernels.int8NaxServes(t.dec, rate, out_c)) {
                            break :blk pool(rows * in) + pool(rows * (in / 32)) + pool(rows * out * 2);
                        }
                    } else |_| {}
                }
                break :blk pool(rows * in * 2) + pool(rows * out * 2);
            } else 0,
            .affine => blk: {
                const in_u32 = std.math.cast(u32, in) orelse break :blk 0;
                const info = self.affinePrefillInfo(ctx.config, in_u32);
                switch (info.kind) {
                    .none => {
                        const a = &self.affine;
                        const qp = a.solve(ctx.config, in_u32) catch break :blk 0;
                        if (!fp8_block.shared().reference_route and isMxfp8Compat(qp, a) and fp8_int8_nax.takesMxfp8Dims(rows, in, out)) {
                            break :blk fp8_int8_nax.scratchBytes(rows, in);
                        }
                        break :blk 0;
                    },
                    .int8_nax => {
                        if (rows >= affine_int8_nax.MIN_M and affine_int8_nax.enabled() and nax_gate.verifyQmmNaxAvailable()) {
                            break :blk affine_int8_nax.scratchBytesForGroup(rows, in, info.group_size);
                        }
                    },
                    .dq_fallback => {},
                }
                const qp = self.affine.solvedParams() orelse break :blk 0;
                const dq = verify_moe.prefillDqGemmTakes(rows, qp.bits);
                break :blk if (dq) pool(in * out * 2) else 0;
            },
            .fp8_block => if (!fp8_block.shared().reference_route and fp8_int8_nax.takesBlock(rows)) fp8_int8_nax.scratchBytesBlock(rows, in) else 0,
            .absent, .dense => 0,
        };
    }

    /// `scratchBytes` plus the `[rows, lora_rank] f32` low-rank intermediate pool buffer held across
    /// `loraDown` -> `loraUpAdd` when `lora_rank > 0`.
    pub fn scratchBytesWithLora(
        self: *const Linear,
        ctx: Ctx,
        rows: u64,
        in: u64,
        out: u64,
        lora_rank: u32,
    ) u64 {
        const base_b = self.scratchBytes(ctx, rows, in, out);
        if (lora_rank == 0) return base_b;
        const pool = @import("tensor/pool_class.zig").poolBytes;
        return base_b + pool(rows * @as(u64, lora_rank) * 4);
    }
};

const testing = std.testing;
const expert_trellis = sushi_trellis.format;

const test_rows = [_]c_int{ 1, 2, 5, 8 };

fn randBf16(rnd: std.Random, shape: []const c_int, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    return @import("tensor_helpers_test.zig").attn256RandBf16Scaled(rnd, shape, scale, s);
}

fn bitsEqual(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !bool {
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, a, b, false, s));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    return same;
}

/// The projection as `Trunk.qmatmul` ran it before kinds were bound: two dtype queries, then the quantization
/// parameters solved from the weight and the activation.
fn tripleOracle(s: mlx.mlx_stream, config: *const ModelConfig, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array) !mlx.mlx_array {
    if (mlx.mlx_array_dtype(w) == .uint8) return fp8_block.linearServing(s, x, w, sc);
    if (mlx.mlx_array_dtype(w) == .uint16) return trellis_trunk.matmul(s, x, w, sc, bi, config.trunk_quant.?, false);
    if (sc.ctx == null) return verify_moe.qmatmulBits(x, w, sc, bi, config.quant_bits, config.quant_group_size, config.quant_mode, s);
    const qp = try computeQuantParams(config, w, sc, mlx_util.lastDim(x));
    return verify_moe.qmatmulBits(x, w, sc, bi, qp.bits, qp.group_size, qp.mode, s);
}

fn expectSameBytes(s: mlx.mlx_stream, config: *const ModelConfig, lin: *const Linear, rnd: std.Random, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, in: c_int) !void {
    for (test_rows) |rows| {
        const x = try randBf16(rnd, &.{ 1, rows, in }, 2.0, s);
        defer _ = mlx.mlx_array_free(x);
        const want = try tripleOracle(s, config, x, w, sc, bi);
        defer _ = mlx.mlx_array_free(want);
        // Twice: the first touch solves an affine bank's parameters, the second reads them.
        for (0..2) |_| {
            const got = try lin.apply(.{ .s = s, .config = config }, x);
            defer _ = mlx.mlx_array_free(got);
            try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
            try testing.expectEqual(mlx.mlx_array_dtype(want), mlx.mlx_array_dtype(got));
            try testing.expect(try bitsEqual(s, got, want));
        }
    }
}

test "linear: a bound dense weight gives the bytes of the triple path" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x11a1);
    const rnd = prng.random();
    const config = ModelConfig{ .quant_bits = 4, .quant_group_size = 64 };
    const w = try randBf16(rnd, &.{ 256, 384 }, 1.0, s);
    defer _ = mlx.mlx_array_free(w);
    const none = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none);
    const lin = try Linear.bind(&config, w, none, none);
    try testing.expect(lin == .dense);
    try expectSameBytes(s, &config, &lin, rnd, w, none, none, 256);
}

fn affineCase(bits: u32, group: u32) !void {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x11a2 + bits);
    const rnd = prng.random();
    const config = ModelConfig{ .quant_bits = bits, .quant_group_size = group };
    const dense = try randBf16(rnd, &.{ 384, 256 }, 1.0, s);
    defer _ = mlx.mlx_array_free(dense);
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_quantize(&parts, dense, .{ .value = @intCast(group), .has_value = true }, .{ .value = @intCast(bits), .has_value = true }, "affine", .{ .ctx = null }, s));
    var q: [3]mlx.mlx_array = undefined;
    for (&q, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, parts, i));
    }
    defer for (q) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const lin = try Linear.bind(&config, q[0], q[1], q[2]);
    try testing.expect(lin == .affine);
    try expectSameBytes(s, &config, &lin, rnd, q[0], q[1], q[2], 256);
    // Resolved by the first projection, and to what the triple path solves.
    const qp = try computeQuantParams(&config, q[0], q[1], 256);
    try testing.expectEqual(qp.bits, lin.affine.solved.bits);
    try testing.expectEqual(qp.group_size, lin.affine.solved.group);
}

test "linear: a bound affine 4-bit weight gives the bytes of the triple path" {
    try affineCase(4, 64);
}

test "linear: a bound affine 6-bit weight gives the bytes of the triple path" {
    try affineCase(6, 64);
}

test "linear: a bound affine 8-bit weight gives the bytes of the triple path" {
    try affineCase(8, 64);
}

test "linear: a bound FP8 block weight gives the bytes of the triple path" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x11a6);
    const rnd = prng.random();
    const config = ModelConfig{};
    var codes: [256 * 128]u8 = undefined;
    for (&codes) |*c| c.* = @intCast(0x20 + rnd.uintLessThan(u8, 0x40));
    const w = mlx.mlx_array_new_data(&codes, &[_]c_int{ 256, 128 }, 2, .uint8);
    defer _ = mlx.mlx_array_free(w);
    var scales: [2]f32 = .{ 3e-4, 7e-4 };
    const sc = mlx.mlx_array_new_data(&scales, &[_]c_int{ 2, 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(sc);
    const none = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none);
    const lin = try Linear.bind(&config, w, sc, none);
    try testing.expect(lin == .fp8_block);
    try expectSameBytes(s, &config, &lin, rnd, w, sc, none, 128);
}

fn trellisCase(n: u32) !void {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x11a7 + n);
    const rnd = prng.random();
    var config = ModelConfig{};
    config.trunk_quant = expert_trellis.Decode.tabled(.spec1, .w15);
    const bank = try trellis_trunk.TestBank.init(arena.allocator(), rnd, 256, 384, n);
    const t = try bank.triple(s);
    defer for ([_]mlx.mlx_array{ t.w, t.s, t.b }) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const lin = try Linear.bind(&config, t.w, t.s, t.b);
    try testing.expect(lin == .trellis);
    try expectSameBytes(s, &config, &lin, rnd, t.w, t.s, t.b, 256);
    config.trunk_quant = null;
    try expectError(error.TrunkQuantMissing, Linear.bind(&config, t.w, t.s, t.b));
}

test "linear: a bound trellis K4 weight gives the bytes of the triple path" {
    try trellisCase(64);
}

test "linear: a bound trellis K6 weight gives the bytes of the triple path" {
    try trellisCase(96);
}

test "linear: a Linear stays small enough to copy" {
    try testing.expect(@sizeOf(Linear) <= 128);
}

test "linear: an absent weight binds to nothing and refuses a projection" {
    try mlx.requireGpu();
    const config = ModelConfig{};
    const none = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none);
    const lin = try Linear.bind(&config, none, none, none);
    try testing.expect(lin == .absent);
    try expectError(error.LinearUnbound, lin.apply(.{ .s = mlx.gpuStream(), .config = &config }, none));
}

/// The shape, size and dtype queries `lin.apply` makes on `x`, run once to warm what a first call builds and once to count.
fn applyQueries(config: *const ModelConfig, lin: *const Linear, x: mlx.mlx_array, s: mlx.mlx_stream) !u64 {
    for (0..2) |i| {
        const before = mlx.queryCount();
        const y = try lin.apply(.{ .s = s, .config = config }, x);
        _ = mlx.mlx_array_free(y);
        if (i == 1) return mlx.queryCount() - before;
    }
    unreachable;
}

test "linear: a decode projection of each kind costs its activation's queries and no more" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x11c1);
    const rnd = prng.random();
    var config = ModelConfig{ .quant_bits = 4, .quant_group_size = 64 };
    config.trunk_quant = expert_trellis.Decode.tabled(.spec1, .w15);
    const x = try randBf16(rnd, &.{ 1, 1, 256 }, 2.0, s);
    defer _ = mlx.mlx_array_free(x);
    var got: [5]u64 = undefined;

    const bank = try trellis_trunk.TestBank.init(arena.allocator(), rnd, 256, 384, 64);
    const t = try bank.triple(s);
    defer for ([_]mlx.mlx_array{ t.w, t.s, t.b }) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const trellis = try Linear.bind(&config, t.w, t.s, t.b);
    got[0] = try applyQueries(&config, &trellis, x, s);

    var held: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (held.items) |a| _ = mlx.mlx_array_free(a);
        held.deinit(testing.allocator);
    }
    var parts: [2]trellis_trunk.Triple = undefined;
    for (&parts, [_]usize{ 256, 128 }) |*p, w| p.* = try (try trellis_trunk.TestBank.init(arena.allocator(), rnd, 256, w, 64)).triple(s);
    const orig = parts;
    defer for (orig) |o| for ([_]mlx.mlx_array{ o.w, o.s, o.b }) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const stack = (try trellis_trunk.fuse(&.{ &parts[0], &parts[1] }, &held, testing.allocator, s)).?;
    {
        var outs: [2]mlx.mlx_array = undefined;
        for (0..2) |i| {
            const before = mlx.queryCount();
            try testing.expect(try trellis_trunk.sharedProject(s, x, stack, config.trunk_quant.?, &outs, false));
            for (outs) |a| _ = mlx.mlx_array_free(a);
            if (i == 1) got[1] = mlx.queryCount() - before;
        }
    }

    const w = try randBf16(rnd, &.{ 256, 384 }, 1.0, s);
    defer _ = mlx.mlx_array_free(w);
    const none = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none);
    got[2] = try applyQueries(&config, &(try Linear.bind(&config, w, none, none)), x, s);

    const dense = try randBf16(rnd, &.{ 384, 256 }, 1.0, s);
    defer _ = mlx.mlx_array_free(dense);
    var quantized = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(quantized);
    try mlx.check(mlx.mlx_quantize(&quantized, dense, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", .{ .ctx = null }, s));
    var q: [3]mlx.mlx_array = undefined;
    for (&q, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, quantized, i));
    }
    defer for (q) |a| {
        _ = mlx.mlx_array_free(a);
    };
    got[3] = try applyQueries(&config, &(try Linear.bind(&config, q[0], q[1], q[2])), x, s);

    var codes: [128 * 128]u8 = @splat(0x38);
    const f8 = mlx.mlx_array_new_data(&codes, &[_]c_int{ 128, 128 }, 2, .uint8);
    defer _ = mlx.mlx_array_free(f8);
    const f8_scale = [_]f32{1e-3};
    const f8_sc = mlx.mlx_array_new_data(&f8_scale, &[_]c_int{ 1, 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(f8_sc);
    const x128 = try randBf16(rnd, &.{ 1, 1, 128 }, 2.0, s);
    defer _ = mlx.mlx_array_free(x128);
    got[4] = try applyQueries(&config, &(try Linear.bind(&config, f8, f8_sc, none)), x128, s);
    // The entry points that read the operands' shapes, for the fall-back calls and as the comparison.
    var bare = stack;
    bare.geo = null;
    var old: [2]u64 = undefined;
    {
        var outs: [2]mlx.mlx_array = undefined;
        for (0..2) |i| {
            const before = mlx.queryCount();
            try testing.expect(try trellis_trunk.sharedProject(s, x, bare, config.trunk_quant.?, &outs, false));
            for (outs) |a| _ = mlx.mlx_array_free(a);
            if (i == 1) old[0] = mlx.queryCount() - before;
        }
        for (0..2) |i| {
            const before = mlx.queryCount();
            const y = try trellis_trunk.matmul(s, x, t.w, t.s, t.b, config.trunk_quant.?, false);
            _ = mlx.mlx_array_free(y);
            if (i == 1) old[1] = mlx.queryCount() - before;
        }
    }
    // A trellis bank costs its activation's shape (two calls) and dtype; a dense single-row weight returns early
    // from `mtp_qmv.denseMatmul` before `mtp_dense_rows.matmul` (5 queries); affine and FP8 weights cost the queries
    // of their own matmul helpers. The shape-reading entry points cost 18 for one bank and 15 for a stacked pair; the
    // old `qmatmul` added two dtype queries to a bank's 18.
    try testing.expectEqual([2]u64{ 15, 18 }, old);
    try testing.expectEqual([5]u64{ 3, 3, 5, 8, 11 }, got);
    try testing.expect(old[0] > got[1] and old[1] > got[0]);
}

fn quantizeTestAffine(rnd: std.Random, out_dim: c_int, in_dim: c_int, bits: u32, gs: u32, s: mlx.mlx_stream) ![3]mlx.mlx_array {
    const dense = try randBf16(rnd, &.{ out_dim, in_dim }, 1.0, s);
    defer _ = mlx.mlx_array_free(dense);
    var quantized = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(quantized);
    try mlx.check(mlx.mlx_quantize(&quantized, dense, .{ .value = @intCast(gs), .has_value = true }, .{ .value = @intCast(bits), .has_value = true }, "affine", .{ .ctx = null }, s));
    var q: [3]mlx.mlx_array = undefined;
    for (&q, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        errdefer for (q[0..i]) |prev| {
            _ = mlx.mlx_array_free(prev);
        };
        try mlx.check(mlx.mlx_vector_array_get(a, quantized, i));
    }
    return q;
}

test "linear: INT8 NAX affine scratchBytes bills only quantized activation scratch and applyShared reuses across distinct projections" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x5C8A);
    const rnd = prng.random();
    const config = ModelConfig{ .quant_bits = 4, .quant_group_size = 64 };
    const ctx: Ctx = .{ .s = s, .config = &config };
    const in_dim: c_int = 256;
    const out_a: c_int = 2560;
    const out_b: c_int = 512;
    const out_5: c_int = 384;
    const out_3: c_int = 128;
    const rows: u64 = 2048;

    const qa = try quantizeTestAffine(rnd, out_a, in_dim, 4, 64, s);
    defer for (qa) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const qb = try quantizeTestAffine(rnd, out_b, in_dim, 8, 64, s);
    defer for (qb) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const q5 = try quantizeTestAffine(rnd, out_5, in_dim, 5, 64, s);
    defer for (q5) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const q3 = try quantizeTestAffine(rnd, out_3, in_dim, 3, 64, s);
    defer for (q3) |a| {
        _ = mlx.mlx_array_free(a);
    };

    const lin_a = try Linear.bind(&config, qa[0], qa[1], qa[2]);
    const lin_b = try Linear.bind(&config, qb[0], qb[1], qb[2]);
    const lin_5 = try Linear.bind(&config, q5[0], q5[1], q5[2]);
    const lin_3 = try Linear.bind(&config, q3[0], q3[1], q3[2]);
    const pool = @import("tensor/pool_class.zig").poolBytes;
    const int8_scratch = lin_a.scratchBytes(ctx, rows, @intCast(in_dim), @intCast(out_a));
    try testing.expectEqual(affine_int8_nax.scratchBytes(rows, @intCast(in_dim)), int8_scratch);
    try testing.expect(int8_scratch < pool(@as(u64, @intCast(in_dim)) * @as(u64, @intCast(out_a)) * 2));

    const saved = affine_int8_nax.shared().override;
    affine_int8_nax.shared().override = false;
    defer affine_int8_nax.shared().override = saved;
    try testing.expectEqual(pool(@as(u64, @intCast(in_dim)) * @as(u64, @intCast(out_a)) * 2), lin_a.scratchBytes(ctx, rows, @intCast(in_dim), @intCast(out_a)));
    affine_int8_nax.shared().override = saved;

    const x = try randBf16(rnd, &.{ 1, 256, in_dim }, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    const direct_a = try lin_a.apply(ctx, x);
    defer _ = mlx.mlx_array_free(direct_a);
    const direct_b = try lin_b.apply(ctx, x);
    defer _ = mlx.mlx_array_free(direct_b);
    const direct_5 = try lin_5.apply(ctx, x);
    defer _ = mlx.mlx_array_free(direct_5);
    const direct_3 = try lin_3.apply(ctx, x);
    defer _ = mlx.mlx_array_free(direct_3);
    try testing.expectEqualSlices(c_int, &.{ 1, 256, out_a }, mlx.getShape(direct_a));
    try testing.expectEqualSlices(c_int, &.{ 1, 256, out_b }, mlx.getShape(direct_b));

    var shared_outs: [2]mlx.mlx_array = undefined;
    const before_pair = affine_int8_nax.shared().engaged;
    const before_pair_q = affine_int8_nax.shared().quant_calls;
    try Linear.applyShared(ctx, x, &.{ &lin_a, &lin_b }, &shared_outs);
    defer for (shared_outs) |o| {
        _ = mlx.mlx_array_free(o);
    };
    try testing.expectEqual(before_pair + 2, affine_int8_nax.shared().engaged);
    try testing.expectEqual(before_pair_q + 1, affine_int8_nax.shared().quant_calls);
    try testing.expect(try bitsEqual(s, shared_outs[0], direct_a));
    try testing.expect(try bitsEqual(s, shared_outs[1], direct_b));

    // Mixed-kind applyShared (distinct 4-bit + 8-bit affine + trailing dense).
    const w_dense = try randBf16(rnd, &.{ in_dim, 64 }, 1.0, s);
    defer _ = mlx.mlx_array_free(w_dense);
    const none = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none);
    const dense_lin = try Linear.bind(&config, w_dense, none, none);

    var mixed_outs: [3]mlx.mlx_array = undefined;
    const before_engaged = affine_int8_nax.shared().engaged;
    try Linear.applyShared(ctx, x, &.{ &lin_a, &lin_b, &dense_lin }, &mixed_outs);
    defer for (mixed_outs) |o| {
        _ = mlx.mlx_array_free(o);
    };
    try testing.expectEqual(before_engaged + 2, affine_int8_nax.shared().engaged);
    const dense_direct = try dense_lin.apply(ctx, x);
    defer _ = mlx.mlx_array_free(dense_direct);
    try testing.expect(try bitsEqual(s, mixed_outs[0], direct_a));
    try testing.expect(try bitsEqual(s, mixed_outs[1], direct_b));
    try testing.expect(try bitsEqual(s, mixed_outs[2], dense_direct));

    // Anchored 5-bit gs=64 projection rides the shared INT8 activation alongside 4-bit + 8-bit siblings.
    var shared_5_outs: [3]mlx.mlx_array = undefined;
    const before_5 = affine_int8_nax.shared().engaged;
    const before_5_q = affine_int8_nax.shared().quant_calls;
    try Linear.applyShared(ctx, x, &.{ &lin_a, &lin_5, &lin_b }, &shared_5_outs);
    defer for (shared_5_outs) |o| {
        _ = mlx.mlx_array_free(o);
    };
    try testing.expectEqual(before_5 + 3, affine_int8_nax.shared().engaged);
    try testing.expectEqual(before_5_q + 1, affine_int8_nax.shared().quant_calls);
    try testing.expect(try bitsEqual(s, shared_5_outs[0], direct_a));
    try testing.expect(try bitsEqual(s, shared_5_outs[2], direct_b));
    const rel5 = blk: {
        const n_el = mlx.mlx_array_size(direct_5);
        const gf = try @import("tensor_helpers_test.zig").evalToF32(testing.allocator, shared_5_outs[1], n_el, s);
        defer testing.allocator.free(gf);
        const rf = try @import("tensor_helpers_test.zig").evalToF32(testing.allocator, direct_5, n_el, s);
        defer testing.allocator.free(rf);
        var num: f64 = 0;
        var den: f64 = 0;
        for (gf, rf) |gv, rv| {
            const d = @as(f64, gv) - @as(f64, rv);
            num += d * d;
            den += @as(f64, rv) * @as(f64, rv);
        }
        break :blk if (den > 0) @sqrt(num / den) else @sqrt(num);
    };
    try testing.expect(rel5 < 2.0e-2);

    // Interleaved ineligible 3-bit gs=64 projection falls back cleanly while 4-bit + 8-bit reuse qa.
    var mixed_quant_outs: [3]mlx.mlx_array = undefined;
    const before_mq = affine_int8_nax.shared().engaged;
    try Linear.applyShared(ctx, x, &.{ &lin_a, &lin_3, &lin_b }, &mixed_quant_outs);
    defer for (mixed_quant_outs) |o| {
        _ = mlx.mlx_array_free(o);
    };
    try testing.expectEqual(before_mq + 2, affine_int8_nax.shared().engaged);
    try testing.expect(try bitsEqual(s, mixed_quant_outs[0], direct_a));
    try testing.expect(try bitsEqual(s, mixed_quant_outs[1], direct_3));
    try testing.expect(try bitsEqual(s, mixed_quant_outs[2], direct_b));

    // < 2 affine linears: falls back cleanly without running quantizeRows.
    var pair_fallback: [2]mlx.mlx_array = undefined;
    const before_fb = affine_int8_nax.shared().engaged;
    try Linear.applyShared(ctx, x, &.{ &lin_a, &dense_lin }, &pair_fallback);
    defer for (pair_fallback) |o| {
        _ = mlx.mlx_array_free(o);
    };
    try testing.expectEqual(before_fb + 1, affine_int8_nax.shared().engaged);
    try testing.expect(try bitsEqual(s, pair_fallback[0], direct_a));
    try testing.expect(try bitsEqual(s, pair_fallback[1], dense_direct));

    // Decode row (rows=1): bit-identical and zero query-count regression vs separate apply calls.
    const x1 = try randBf16(rnd, &.{ 1, 1, in_dim }, 1.0, s);
    defer _ = mlx.mlx_array_free(x1);
    const direct_1a = try lin_a.apply(ctx, x1);
    defer _ = mlx.mlx_array_free(direct_1a);
    const direct_1b = try lin_b.apply(ctx, x1);
    defer _ = mlx.mlx_array_free(direct_1b);
    const q_before_direct = mlx.queryCount();
    const q_1a = try lin_a.apply(ctx, x1);
    defer _ = mlx.mlx_array_free(q_1a);
    const q_1b = try lin_b.apply(ctx, x1);
    defer _ = mlx.mlx_array_free(q_1b);
    const direct_queries = mlx.queryCount() - q_before_direct;

    var decode_outs: [2]mlx.mlx_array = undefined;
    const q_before_shared = mlx.queryCount();
    try Linear.applyShared(ctx, x1, &.{ &lin_a, &lin_b }, &decode_outs);
    defer for (decode_outs) |o| {
        _ = mlx.mlx_array_free(o);
    };
    const shared_queries = mlx.queryCount() - q_before_shared;
    try testing.expect(shared_queries <= direct_queries);
    try testing.expect(try bitsEqual(s, decode_outs[0], direct_1a));
    try testing.expect(try bitsEqual(s, decode_outs[1], direct_1b));

    // Mixed bits & group_size applyShared: (bits=8, gs=64, N=512) + (bits=8, gs=128, N=64) + (bits=5, gs=128, N=192):
    // the two gs=128 projections share one GS=128 QuantizedActivation while wide standalone gs=64 takes its own GS=64 path.
    var gs_lins: [3]Linear = undefined;
    var gs_arrays: [3][3]mlx.mlx_array = undefined;
    const specs = [_]struct { bits: u32, gs: u32, out: c_int }{
        .{ .bits = 8, .gs = 64, .out = 512 },
        .{ .bits = 8, .gs = 128, .out = 64 },
        .{ .bits = 5, .gs = 128, .out = 192 },
    };
    for (specs, 0..) |sp, idx| {
        const w_src = try randBf16(rnd, &.{ sp.out, in_dim }, 1.0, s);
        defer _ = mlx.mlx_array_free(w_src);
        var vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_quantize(&vec, w_src, .{ .value = @intCast(sp.gs), .has_value = true }, .{ .value = @intCast(sp.bits), .has_value = true }, "affine", .{ .ctx = null }, s));
        for (&gs_arrays[idx], 0..) |*a, j| {
            a.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(a, vec, j));
        }
        gs_lins[idx] = try Linear.bind(&config, gs_arrays[idx][0], gs_arrays[idx][1], gs_arrays[idx][2]);
    }
    defer for (gs_arrays) |arr| {
        for (arr) |a| _ = mlx.mlx_array_free(a);
    };

    var mix_gs_outs: [3]mlx.mlx_array = undefined;
    const before_mix_gs = affine_int8_nax.shared().engaged;
    const before_mix_gs_q = affine_int8_nax.shared().quant_calls;
    try Linear.applyShared(ctx, x, &.{ &gs_lins[0], &gs_lins[1], &gs_lins[2] }, &mix_gs_outs);
    defer for (mix_gs_outs) |o| {
        _ = mlx.mlx_array_free(o);
    };
    try testing.expectEqual(before_mix_gs + 3, affine_int8_nax.shared().engaged);
    try testing.expectEqual(before_mix_gs_q + 2, affine_int8_nax.shared().quant_calls);
    for (&gs_lins, mix_gs_outs) |*gl, mo| {
        const ref_out = try gl.apply(ctx, x);
        defer _ = mlx.mlx_array_free(ref_out);
        const rel = blk: {
            const n_el = mlx.mlx_array_size(ref_out);
            const gf = try @import("tensor_helpers_test.zig").evalToF32(testing.allocator, mo, n_el, s);
            defer testing.allocator.free(gf);
            const rf = try @import("tensor_helpers_test.zig").evalToF32(testing.allocator, ref_out, n_el, s);
            defer testing.allocator.free(rf);
            var num: f64 = 0;
            var den: f64 = 0;
            for (gf, rf) |gv, rv| {
                const d = @as(f64, gv) - @as(f64, rv);
                num += d * d;
                den += @as(f64, rv) * @as(f64, rv);
            }
            break :blk if (den > 0) @sqrt(num / den) else @sqrt(num);
        };
        try testing.expect(rel < 2.0e-2);
    }

    // Pure gs=128 pair (even with narrow N=64/192 < MIN_UNSHARED_N) shares one GS=128 QuantizedActivation,
    // while standalone apply on narrow N=192 declines INT8 NAX cleanly.
    {
        const before_narrow = affine_int8_nax.shared().engaged;
        const narrow_direct = try gs_lins[2].apply(ctx, x);
        defer _ = mlx.mlx_array_free(narrow_direct);
        try testing.expectEqual(before_narrow, affine_int8_nax.shared().engaged);

        var gs128_outs: [2]mlx.mlx_array = undefined;
        const before_gs128 = affine_int8_nax.shared().engaged;
        const before_gs128_q = affine_int8_nax.shared().quant_calls;
        try Linear.applyShared(ctx, x, &.{ &gs_lins[1], &gs_lins[2] }, &gs128_outs);
        defer for (gs128_outs) |o| {
            _ = mlx.mlx_array_free(o);
        };
        try testing.expectEqual(before_gs128 + 2, affine_int8_nax.shared().engaged);
        try testing.expectEqual(before_gs128_q + 1, affine_int8_nax.shared().quant_calls);
        try testing.expect(try bitsEqual(s, gs128_outs[0], mix_gs_outs[1]));
        try testing.expect(try bitsEqual(s, gs128_outs[1], mix_gs_outs[2]));
    }

    // Eligible bf16-scale affine + ineligible float32-scale affine: eligible == 1 < 2, so applyShared
    // falls back without wasting quantizeRows, and scratchBytes rejects float32 scales.
    {
        var sc_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc_f32);
        var bi_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bi_f32);
        try mlx.check(mlx.mlx_astype(&sc_f32, qa[1], .float32, s));
        try mlx.check(mlx.mlx_astype(&bi_f32, qa[2], .float32, s));
        const f32_lin = try Linear.bind(&config, qa[0], sc_f32, bi_f32);

        try testing.expectEqual(pool(@as(u64, @intCast(in_dim)) * @as(u64, @intCast(out_a)) * 2), f32_lin.scratchBytes(ctx, rows, @intCast(in_dim), @intCast(out_a)));
        try testing.expectEqual(@as(u64, 0), f32_lin.scratchBytes(ctx, 256, @intCast(in_dim), @intCast(out_a)));

        // Note: verify applyShared rejects ineligible affine linears in Loop 1 before quantizing:
        // (1) f32 scales fail canMatmulQuantized / scratchBytes, and (2) gs=32 affine + bf16-scale
        // gs=64 affine has eligible == 1 < 2 so applyShared falls back without wasting quantizeRows.
        const w_bad = try randBf16(rnd, &.{ out_a, in_dim }, 1.0, s);
        defer _ = mlx.mlx_array_free(w_bad);
        var vec_bad = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec_bad);
        try mlx.check(mlx.mlx_quantize(&vec_bad, w_bad, .{ .value = 32, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", .{ .ctx = null }, s));
        var qb_bad: [3]mlx.mlx_array = undefined;
        for (&qb_bad, 0..) |*a, j| {
            a.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(a, vec_bad, j));
        }
        defer for (qb_bad) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const gs32_lin = try Linear.bind(&config, qb_bad[0], qb_bad[1], qb_bad[2]);

        var mix_dt_outs: [2]mlx.mlx_array = undefined;
        const before_dt = affine_int8_nax.shared().engaged;
        try Linear.applyShared(ctx, x, &.{ &lin_a, &gs32_lin }, &mix_dt_outs);
        defer for (mix_dt_outs) |o| {
            _ = mlx.mlx_array_free(o);
        };
        // Only lin_a takes matmulWithRows (1 dispatch); gs32_lin falls back to stock without wasting quantizeRows.
        try testing.expectEqual(before_dt + 1, affine_int8_nax.shared().engaged);
        try testing.expect(try bitsEqual(s, mix_dt_outs[0], direct_a));
        try testing.expect(!affine_int8_nax.canMatmulQuantized(256, mlx.getShape(x), .bfloat16, qa[0], sc_f32, bi_f32, 4, 64));
    }
}

test "linear: affinePrefillInfo classifies {4,5,6,8}-bit gs={64,128}, narrow/uncovered dq fallbacks, and non-eligible linears" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0xAF10);
    const rnd = prng.random();
    const pool = @import("tensor/pool_class.zig").poolBytes;
    const config = ModelConfig{ .quant_bits = 4, .quant_group_size = 64 };
    const ctx: Ctx = .{ .s = s, .config = &config };
    const none = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none);

    for ([_]u32{ 64, 128 }) |gs| {
        for ([_]u32{ 4, 5, 6, 8 }) |bits| {
            const q = try quantizeTestAffine(rnd, 512, 256, bits, gs, s);
            defer for (q) |a| {
                _ = mlx.mlx_array_free(a);
            };
            const lin = try Linear.bind(&config, q[0], q[1], q[2]);
            const hinted = lin.affinePrefillInfo(&config, 256);
            try testing.expectEqual(Linear.AffinePrefillKind.int8_nax, hinted.kind);
            try testing.expect(hinted.shared_int8_eligible);
            try testing.expectEqual(@as(u64, 256), hinted.in_dim);
            try testing.expectEqual(@as(u64, 512), hinted.out_dim);
            try testing.expectEqual(bits, hinted.bits);
            try testing.expectEqual(gs, hinted.group_size);

            const cfg_gs = ModelConfig{ .quant_bits = bits, .quant_group_size = gs };
            const lin_unhinted = try Linear.bind(&cfg_gs, q[0], q[1], q[2]);
            const unhinted = lin_unhinted.affinePrefillInfo(&cfg_gs, null);
            try testing.expectEqual(Linear.AffinePrefillKind.int8_nax, unhinted.kind);
            try testing.expectEqual(@as(u64, 256), unhinted.in_dim);
            try testing.expectEqual(@as(u64, 512), unhinted.out_dim);
            if (nax_gate.verifyQmmNaxAvailable()) {
                try testing.expectEqual(
                    affine_int8_nax.scratchBytesForGroup(2048, 256, gs),
                    lin.scratchBytes(ctx, 2048, 256, 512),
                );
            }
        }
    }

    // Narrow standalone (out_dim=320 < MIN_UNSHARED_N), uncovered 3-bit/gs=64, and gs=32 classify as dq_fallback.
    const FallbackCase = struct { in_dim: c_int, out_dim: c_int, bits: u32, gs: u32, shared_ok: bool };
    for ([_]FallbackCase{
        .{ .in_dim = 256, .out_dim = 320, .bits = 4, .gs = 64, .shared_ok = true },
        .{ .in_dim = 256, .out_dim = 320, .bits = 5, .gs = 128, .shared_ok = true },
        .{ .in_dim = 256, .out_dim = 512, .bits = 3, .gs = 64, .shared_ok = false },
        .{ .in_dim = 160, .out_dim = 512, .bits = 4, .gs = 32, .shared_ok = false },
    }) |c| {
        const q = try quantizeTestAffine(rnd, c.out_dim, c.in_dim, c.bits, c.gs, s);
        defer for (q) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const lin = try Linear.bind(&config, q[0], q[1], q[2]);
        const info = lin.affinePrefillInfo(&config, @intCast(c.in_dim));
        try testing.expectEqual(Linear.AffinePrefillKind.dq_fallback, info.kind);
        try testing.expectEqual(c.shared_ok, info.shared_int8_eligible);
        try testing.expectEqual(@as(u64, @intCast(c.in_dim)), info.in_dim);
        try testing.expectEqual(@as(u64, @intCast(c.out_dim)), info.out_dim);
        try testing.expectEqual(pool(@as(u64, @intCast(c.in_dim)) * @as(u64, @intCast(c.out_dim)) * 2), lin.scratchBytes(ctx, 2048, @intCast(c.in_dim), @intCast(c.out_dim)));
    }

    // Dense, absent, fp8_block, null-bias affine (legacy mxfp), and mxfp8 classify as none.
    const w_dense = try randBf16(rnd, &.{ 256, 320 }, 1.0, s);
    defer _ = mlx.mlx_array_free(w_dense);
    const dense_lin = try Linear.bind(&config, w_dense, none, none);
    try testing.expectEqual(Linear.AffinePrefillKind.none, dense_lin.affinePrefillInfo(&config, 256).kind);

    const absent_lin = try Linear.bind(&config, none, none, none);
    try testing.expectEqual(Linear.AffinePrefillKind.none, absent_lin.affinePrefillInfo(&config, 256).kind);

    var codes: [128 * 128]u8 = @splat(0x38);
    const w_fp8 = mlx.mlx_array_new_data(&codes, &[_]c_int{ 128, 128 }, 2, .uint8);
    defer _ = mlx.mlx_array_free(w_fp8);
    const sc_vals = [_]f32{1e-3};
    const sc_fp8 = mlx.mlx_array_new_data(&sc_vals, &[_]c_int{ 1, 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(sc_fp8);
    const fp8_lin = try Linear.bind(&config, w_fp8, sc_fp8, none);
    try testing.expectEqual(Linear.AffinePrefillKind.none, fp8_lin.affinePrefillInfo(&config, 128).kind);

    const q4 = try quantizeTestAffine(rnd, 320, 256, 4, 64, s);
    defer for (q4) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const null_bias_lin = try Linear.bind(&config, q4[0], q4[1], none);
    try testing.expectEqual(Linear.AffinePrefillKind.none, null_bias_lin.affinePrefillInfo(&config, 256).kind);

    const mxfp_cfg = ModelConfig{ .quant_bits = 8, .quant_group_size = 32, .quant_mode = .mxfp8 };
    const mx_pair = try makeTestMxfp8(rnd, 128, 128);
    defer _ = mlx.mlx_array_free(mx_pair.w);
    defer _ = mlx.mlx_array_free(mx_pair.sc);
    const mxfp_lin = try Linear.bind(&mxfp_cfg, mx_pair.w, mx_pair.sc, none);
    try testing.expectEqual(Linear.AffinePrefillKind.none, mxfp_lin.affinePrefillInfo(&mxfp_cfg, 128).kind);
    try testing.expectEqual(@as(u64, 0), mxfp_lin.scratchBytes(.{ .s = s, .config = &mxfp_cfg }, 2048, 128, 128));
}

fn makeTestMxfp8(rnd: std.Random, n: c_int, k: c_int) !struct { w: mlx.mlx_array, sc: mlx.mlx_array } {
    const al = testing.allocator;
    const words = try al.alloc(u32, @intCast(n * @divExact(k, 4)));
    defer al.free(words);
    for (std.mem.sliceAsBytes(words)) |*b| {
        const v = rnd.int(u8);
        b.* = if ((v & 0x7f) == 0x7f) (v ^ 1) else v;
    }
    const sc = try al.alloc(u8, @intCast(n * @divExact(k, 32)));
    defer al.free(sc);
    for (sc) |*v| v.* = 117 + rnd.uintLessThan(u8, 4);
    const w_arr = try mlx.newData(words.ptr, &[_]c_int{ n, @divExact(k, 4) }, .uint32);
    errdefer _ = mlx.mlx_array_free(w_arr);
    const sc_arr = try mlx.newData(sc.ptr, &[_]c_int{ n, @divExact(k, 32) }, .uint8);
    return .{ .w = w_arr, .sc = sc_arr };
}

test "linear: PreQuantPlan and applyPreQuant/applySharedPreQuant match apply across affine, fp8_block, and mxfp8" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x90A1);
    const rnd = prng.random();
    const none = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none);

    const m: c_int = 256;
    const k: c_int = 1024;
    const n: c_int = 512;
    const x = try randBf16(rnd, &.{ 1, m, k }, 1.5, s);
    defer _ = mlx.mlx_array_free(x);
    const nw = try randBf16(rnd, &.{k}, 1.0, s);
    defer _ = mlx.mlx_array_free(nw);
    var normed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(normed);
    try mlx.check(mlx.mlx_fast_rms_norm(&normed, x, nw, 1e-6, s));

    // 1. Affine GS=64 shared PreQuant.
    const cfg64 = ModelConfig{ .quant_bits = 4, .quant_group_size = 64, .quant_mode = .affine };
    const ctx64: Ctx = .{ .s = s, .config = &cfg64 };
    const qa0 = try quantizeTestAffine(rnd, n, k, 4, 64, s);
    defer for (qa0) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const qa1 = try quantizeTestAffine(rnd, n, k, 4, 64, s);
    defer for (qa1) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const la0 = try Linear.bind(&cfg64, qa0[0], qa0[1], qa0[2]);
    const la1 = try Linear.bind(&cfg64, qa1[0], qa1[1], qa1[2]);
    const plan64 = Linear.sharedPreQuantPlan(ctx64, &.{ &la0, &la1 }, @intCast(m), k, .bfloat16);
    try testing.expectEqual(PreQuantPlan.affine_g64, plan64);
    const qact64 = (try plan64.quantizeRmsNorm(s, x, nw, 1e-6, false)).?;
    defer qact64.deinit();
    var pq_outs: [2]mlx.mlx_array = undefined;
    try testing.expect(try Linear.applySharedPreQuant(ctx64, qact64, &.{ 1, m, k }, &.{ &la0, &la1 }, &pq_outs));
    defer for (pq_outs) |o| {
        _ = mlx.mlx_array_free(o);
    };
    var ref_outs: [2]mlx.mlx_array = undefined;
    try Linear.applyShared(ctx64, normed, &.{ &la0, &la1 }, &ref_outs);
    defer for (ref_outs) |o| {
        _ = mlx.mlx_array_free(o);
    };
    for (0..2) |i| {
        const gf = try @import("tensor_helpers_test.zig").evalToF32(testing.allocator, pq_outs[i], @intCast(m * n), s);
        defer testing.allocator.free(gf);
        const rf = try @import("tensor_helpers_test.zig").evalToF32(testing.allocator, ref_outs[i], @intCast(m * n), s);
        defer testing.allocator.free(rf);
        var num: f64 = 0;
        var den: f64 = 0;
        for (gf, rf) |g_v, r_v| {
            const d: f64 = @as(f64, g_v) - @as(f64, r_v);
            num += d * d;
            den += @as(f64, r_v) * @as(f64, r_v);
        }
        try testing.expect(@sqrt(num / @max(den, 1e-12)) < 1e-3);
    }

    // 2. Mixed affine + dense must decline sharedPreQuantPlan.
    const wd = try randBf16(rnd, &.{ k, n }, 0.2, s);
    defer _ = mlx.mlx_array_free(wd);
    const ld = try Linear.bind(&cfg64, wd, none, none);
    try testing.expectEqual(PreQuantPlan.none, Linear.sharedPreQuantPlan(ctx64, &.{ &la0, &ld }, @intCast(m), k, .bfloat16));
}

test "linear: applyShared shares one INT8 quant across 4-linear and mixed fp8_block/mxfp8 bundles and bills GS=128 fp8_block scratch" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0xF84B);
    const rnd = prng.random();
    const none = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none);

    const saved_ref = fp8_block.shared().reference_route;
    const saved_blk = fp8_int8_nax.shared().block_override;
    const saved_mx = fp8_int8_nax.shared().mxfp8_override;
    defer {
        fp8_block.shared().reference_route = saved_ref;
        fp8_int8_nax.shared().block_override = saved_blk;
        fp8_int8_nax.shared().mxfp8_override = saved_mx;
    }
    fp8_block.shared().reference_route = false;
    fp8_int8_nax.shared().block_override = true;
    fp8_int8_nax.shared().mxfp8_override = true;

    const m: c_int = 256;
    const k: c_int = 1024;
    const n: c_int = 256;
    const x = try randBf16(rnd, &.{ 1, m, k }, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    const w_dense = try randBf16(rnd, &.{ k, 64 }, 0.25, s);
    defer _ = mlx.mlx_array_free(w_dense);
    const cfg_blk = ModelConfig{ .fp8_block128_trunk = true };
    const ctx_blk: Ctx = .{ .s = s, .config = &cfg_blk };
    const dense_lin = try Linear.bind(&cfg_blk, w_dense, none, none);
    const dense_ref = try dense_lin.apply(ctx_blk, x);
    defer _ = mlx.mlx_array_free(dense_ref);

    // 1. 4-linear fp8_block bundle (e.g. GDN qkv/z/a/b) and mixed fp8_block + dense bundle.
    var blk_ws: [4]mlx.mlx_array = .{ .{}, .{}, .{}, .{} };
    var blk_scs: [4]mlx.mlx_array = .{ .{}, .{}, .{}, .{} };
    defer for (blk_ws) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    defer for (blk_scs) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    var blk_lins: [4]Linear = undefined;
    var blk_refs: [4]mlx.mlx_array = .{ .{}, .{}, .{}, .{} };
    defer for (blk_refs) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    const srows: c_int = @divTrunc(n + 127, 128);
    const scols: c_int = @divTrunc(k + 127, 128);
    const w_host = try testing.allocator.alloc(u8, @intCast(n * k));
    defer testing.allocator.free(w_host);
    const sc_host = try testing.allocator.alloc(f32, @intCast(srows * scols));
    defer testing.allocator.free(sc_host);
    for (0..4) |i| {
        for (w_host) |*b| {
            const v = rnd.int(u8);
            b.* = if ((v & 0x7f) == 0x7f) 0 else v;
        }
        for (sc_host) |*v| v.* = 0.01 + rnd.float(f32) * 0.15;
        blk_ws[i] = try mlx.newData(w_host.ptr, &[_]c_int{ n, k }, .uint8);
        blk_scs[i] = try mlx.newData(sc_host.ptr, &[_]c_int{ srows, scols }, .float32);
        blk_lins[i] = try Linear.bind(&cfg_blk, blk_ws[i], blk_scs[i], none);
        blk_refs[i] = try blk_lins[i].apply(ctx_blk, x);
    }

    // scratchBytes for fp8_block must bill GS=128 (scratchBytesBlock), not GS=32 (scratchBytes).
    const blk_scratch = blk_lins[0].scratchBytes(ctx_blk, 2048, 4096, 512);
    try testing.expectEqual(fp8_int8_nax.scratchBytesBlock(2048, 4096), blk_scratch);
    try testing.expect(blk_scratch < fp8_int8_nax.scratchBytes(2048, 4096));

    var blk_outs4: [4]mlx.mlx_array = undefined;
    const q_before_blk4 = fp8_int8_nax.shared().quant_calls;
    const e_before_blk4 = fp8_int8_nax.shared().block_engaged;
    try Linear.applyShared(ctx_blk, x, &.{ &blk_lins[0], &blk_lins[1], &blk_lins[2], &blk_lins[3] }, &blk_outs4);
    defer for (blk_outs4) |o| {
        _ = mlx.mlx_array_free(o);
    };
    try testing.expectEqual(q_before_blk4 + 1, fp8_int8_nax.shared().quant_calls);
    try testing.expectEqual(e_before_blk4 + 4, fp8_int8_nax.shared().block_engaged);
    for (0..4) |i| try testing.expect(try bitsEqual(s, blk_outs4[i], blk_refs[i]));

    var blk_mix_outs: [3]mlx.mlx_array = undefined;
    const q_before_blkm = fp8_int8_nax.shared().quant_calls;
    const e_before_blkm = fp8_int8_nax.shared().block_engaged;
    try Linear.applyShared(ctx_blk, x, &.{ &blk_lins[0], &blk_lins[1], &dense_lin }, &blk_mix_outs);
    defer for (blk_mix_outs) |o| {
        _ = mlx.mlx_array_free(o);
    };
    try testing.expectEqual(q_before_blkm + 1, fp8_int8_nax.shared().quant_calls);
    try testing.expectEqual(e_before_blkm + 2, fp8_int8_nax.shared().block_engaged);
    try testing.expect(try bitsEqual(s, blk_mix_outs[0], blk_refs[0]));
    try testing.expect(try bitsEqual(s, blk_mix_outs[1], blk_refs[1]));
    try testing.expect(try bitsEqual(s, blk_mix_outs[2], dense_ref));

    // 2. 4-linear mxfp8 bundle and mixed mxfp8 + dense bundle.
    const cfg_mx = ModelConfig{ .quant_bits = 8, .quant_group_size = 32, .quant_mode = .mxfp8 };
    const ctx_mx: Ctx = .{ .s = s, .config = &cfg_mx };
    var mx_ws: [4]mlx.mlx_array = .{ .{}, .{}, .{}, .{} };
    var mx_scs: [4]mlx.mlx_array = .{ .{}, .{}, .{}, .{} };
    defer for (mx_ws) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    defer for (mx_scs) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    var mx_lins: [4]Linear = undefined;
    var mx_refs: [4]mlx.mlx_array = .{ .{}, .{}, .{}, .{} };
    defer for (mx_refs) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    for (0..4) |i| {
        const pair = try makeTestMxfp8(rnd, n, k);
        mx_ws[i] = pair.w;
        mx_scs[i] = pair.sc;
        mx_lins[i] = try Linear.bind(&cfg_mx, mx_ws[i], mx_scs[i], none);
        mx_refs[i] = try mx_lins[i].apply(ctx_mx, x);
    }

    var mx_outs4: [4]mlx.mlx_array = undefined;
    const q_before_mx4 = fp8_int8_nax.shared().quant_calls;
    const e_before_mx4 = fp8_int8_nax.shared().mxfp8_engaged;
    try Linear.applyShared(ctx_mx, x, &.{ &mx_lins[0], &mx_lins[1], &mx_lins[2], &mx_lins[3] }, &mx_outs4);
    defer for (mx_outs4) |o| {
        _ = mlx.mlx_array_free(o);
    };
    try testing.expectEqual(q_before_mx4 + 1, fp8_int8_nax.shared().quant_calls);
    try testing.expectEqual(e_before_mx4 + 4, fp8_int8_nax.shared().mxfp8_engaged);
    for (0..4) |i| try testing.expect(try bitsEqual(s, mx_outs4[i], mx_refs[i]));

    var mx_mix_outs: [3]mlx.mlx_array = undefined;
    const q_before_mxm = fp8_int8_nax.shared().quant_calls;
    const e_before_mxm = fp8_int8_nax.shared().mxfp8_engaged;
    try Linear.applyShared(ctx_mx, x, &.{ &mx_lins[0], &mx_lins[1], &dense_lin }, &mx_mix_outs);
    defer for (mx_mix_outs) |o| {
        _ = mlx.mlx_array_free(o);
    };
    try testing.expectEqual(q_before_mxm + 1, fp8_int8_nax.shared().quant_calls);
    try testing.expectEqual(e_before_mxm + 2, fp8_int8_nax.shared().mxfp8_engaged);
    try testing.expect(try bitsEqual(s, mx_mix_outs[0], mx_refs[0]));
    try testing.expect(try bitsEqual(s, mx_mix_outs[1], mx_refs[1]));
    try testing.expect(try bitsEqual(s, mx_mix_outs[2], dense_ref));
}
