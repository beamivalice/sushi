//! 100% model-agnostic forward/backward primitives for `bento tune`.
//!
//! Owned exclusively by Slice 2 (`tune-ops-metal`).
//! Ships with working pure-Zig CPU reference implementations in `feat/bento-tune-base` so
//! Slice 3 (`tune_dsv41.zig`) can execute CPU finite-difference tests independently before
//! Slice 2 adds the Direct Metal 3.2/4.0 MSL kernels.
const std = @import("std");
const metal_ctx = @import("metal_ctx.zig");
const exl3 = @import("sushi_exl3");

pub const Ops = struct {
    allocator: std.mem.Allocator,
    ctx: ?*metal_ctx.Ctx = null,

    pub fn init(a: std.mem.Allocator, ctx: ?*metal_ctx.Ctx) !Ops {
        return .{ .allocator = a, .ctx = ctx };
    }

    pub fn deinit(self: *Ops) void {
        _ = self;
    }

    /// Full-vocab KL(softmax(t_logits) || softmax(s_logits)) and in-place d_s_logits = (p_S - p_T) * (seed / denom).
    pub fn klLossAndDLogits(
        self: *Ops,
        s_logits_inout: []f32,
        t_logits: []const f32,
        rows: usize,
        vocab: usize,
        seed: f32,
        denom: f64,
    ) !f64 {
        _ = self;
        if (rows == 0 or vocab == 0) return 0.0;
        const scale: f64 = @as(f64, seed) / denom;
        var kl_sum: f64 = 0.0;
        for (0..rows) |r| {
            const s = s_logits_inout[r * vocab ..][0..vocab];
            const t = t_logits[r * vocab ..][0..vocab];
            var smax: f64 = -std.math.inf(f64);
            var tmax: f64 = -std.math.inf(f64);
            for (s, t) |sv, tv| {
                smax = @max(smax, @as(f64, sv));
                tmax = @max(tmax, @as(f64, tv));
            }
            var ssum: f64 = 0.0;
            var tsum: f64 = 0.0;
            for (s, t) |sv, tv| {
                ssum += @exp(@as(f64, sv) - smax);
                tsum += @exp(@as(f64, tv) - tmax);
            }
            const slogz = smax + @log(ssum);
            const tlogz = tmax + @log(tsum);
            for (s, t) |*sv, tv| {
                const lps = @as(f64, sv.*) - slogz;
                const lpt = @as(f64, tv) - tlogz;
                const ps = @exp(lps);
                const pt = @exp(lpt);
                kl_sum += pt * (lpt - lps);
                sv.* = @floatCast((ps - pt) * scale);
            }
        }
        return kl_sum;
    }

    pub fn rmsNormFwd(self: *Ops, x: []const f32, w: []const f32, out: []f32, inv_rms_out: []f32, rows: usize, dim: usize, eps: f32) !void {
        _ = self;
        const inv_d: f64 = 1.0 / @as(f64, @floatFromInt(dim));
        for (0..rows) |r| {
            const xr = x[r * dim ..][0..dim];
            const yr = out[r * dim ..][0..dim];
            var sq: f64 = 0.0;
            for (xr) |v| sq += @as(f64, v) * @as(f64, v);
            const inv: f32 = @floatCast(1.0 / @sqrt(sq * inv_d + @as(f64, eps)));
            inv_rms_out[r] = inv;
            for (xr, w, yr) |xv, wv, *yv| yv.* = xv * inv * wv;
        }
    }

    pub fn rmsNormBwd(self: *Ops, x: []const f32, w: []const f32, inv_rms: []const f32, dy: []const f32, dx_out: []f32, dw_accum: []f32, rows: usize, dim: usize) !void {
        _ = self;
        const inv_d: f64 = 1.0 / @as(f64, @floatFromInt(dim));
        for (0..rows) |r| {
            const xr = x[r * dim ..][0..dim];
            const dyr = dy[r * dim ..][0..dim];
            const dxr = dx_out[r * dim ..][0..dim];
            const inv: f64 = inv_rms[r];
            var dot: f64 = 0.0;
            for (xr, w, dyr, dw_accum) |xv, wv, dyv, *dwv| {
                const x_norm = @as(f64, xv) * inv;
                dwv.* += @floatCast(@as(f64, dyv) * x_norm);
                dot += @as(f64, dyv) * @as(f64, wv) * @as(f64, xv);
            }
            const coeff = dot * inv * inv * inv * inv_d;
            for (xr, w, dyr, dxr) |xv, wv, dyv, *dxv| {
                dxv.* = @floatCast(@as(f64, dyv) * @as(f64, wv) * inv - @as(f64, xv) * coeff);
            }
        }
    }

    pub fn clampedSwigluFwd(self: *Ops, gate: []const f32, up: []const f32, out: []f32, limit: f32) !void {
        _ = self;
        const has_lim = limit > 0.0 and std.math.isFinite(limit);
        for (gate, up, out) |g, u, *y| {
            const gc: f64 = if (has_lim and g > limit) limit else g;
            const uc: f64 = if (has_lim) std.math.clamp(@as(f64, u), -@as(f64, limit), @as(f64, limit)) else u;
            const sig = 1.0 / (1.0 + @exp(-gc));
            y.* = @floatCast(gc * sig * uc);
        }
    }

    pub fn clampedSwigluBwd(self: *Ops, gate: []const f32, up: []const f32, dy: []const f32, dgate_out: []f32, dup_out: []f32, limit: f32) !void {
        _ = self;
        const has_lim = limit > 0.0 and std.math.isFinite(limit);
        for (gate, up, dy, dgate_out, dup_out) |g, u, g_out, *dg, *du| {
            const g_sat = has_lim and g > limit;
            const u_sat = has_lim and (u > limit or u < -limit);
            const gc: f64 = if (g_sat) limit else g;
            const uc: f64 = if (has_lim) std.math.clamp(@as(f64, u), -@as(f64, limit), @as(f64, limit)) else u;
            const sig = 1.0 / (1.0 + @exp(-gc));
            const silu = gc * sig;
            const dsilu = sig * (1.0 + gc * (1.0 - sig));
            dg.* = if (g_sat) 0.0 else @floatCast(@as(f64, g_out) * uc * dsilu);
            du.* = if (u_sat) 0.0 else @floatCast(@as(f64, g_out) * silu);
        }
    }

    pub fn hadamard128(self: *Ops, data: []f32, rows: usize, dim: usize) !void {
        _ = self;
        if (dim % 128 != 0) return error.ShapeMismatch;
        for (0..rows) |r| {
            const row = data[r * dim ..][0..dim];
            var off: usize = 0;
            while (off < dim) : (off += 128) {
                exl3.format.hadamard128(row[off..][0..128]);
            }
        }
    }

    /// Forward y = H(H(x * suh) @ A) * svh. Saves z = H(H(x * suh) @ A) in `z_out` if non-null.
    pub fn stqLinearFwd(
        self: *Ops,
        x: []const f32,
        a_inner: []const f32,
        suh: []const f32,
        svh: []const f32,
        y_out: []f32,
        z_out: ?[]f32,
        rows: usize,
        in_dim: usize,
        out_dim: usize,
    ) !void {
        const buf = try self.allocator.alloc(f32, rows * in_dim);
        defer self.allocator.free(buf);
        for (0..rows) |r| {
            for (0..in_dim) |i| buf[r * in_dim + i] = x[r * in_dim + i] * suh[i];
        }
        try self.hadamard128(buf, rows, in_dim);
        const z = z_out orelse y_out;
        for (0..rows) |r| {
            for (0..out_dim) |o| {
                var acc: f64 = 0.0;
                for (0..in_dim) |i| acc += @as(f64, buf[r * in_dim + i]) * @as(f64, a_inner[i * out_dim + o]);
                z[r * out_dim + o] = @floatCast(acc);
            }
        }
        try self.hadamard128(z, rows, out_dim);
        for (0..rows) |r| {
            for (0..out_dim) |o| y_out[r * out_dim + o] = z[r * out_dim + o] * svh[o];
        }
    }

    /// Zero-transpose backward: given dy and saved z, computes dx, accumulates d_suh and d_svh.
    pub fn stqLinearBwd(
        self: *Ops,
        x: []const f32,
        z: []const f32,
        a_inner: []const f32,
        suh: []const f32,
        svh: []const f32,
        dy: []const f32,
        dx_out: []f32,
        d_suh_accum: []f32,
        d_svh_accum: []f32,
        rows: usize,
        in_dim: usize,
        out_dim: usize,
    ) !void {
        const g_rot = try self.allocator.alloc(f32, rows * out_dim);
        defer self.allocator.free(g_rot);
        for (0..rows) |r| {
            for (0..out_dim) |o| {
                const g = dy[r * out_dim + o];
                d_svh_accum[o] += g * z[r * out_dim + o];
                g_rot[r * out_dim + o] = g * svh[o];
            }
        }
        try self.hadamard128(g_rot, rows, out_dim);
        for (0..rows) |r| {
            for (0..in_dim) |i| {
                var acc: f64 = 0.0;
                for (0..out_dim) |o| acc += @as(f64, g_rot[r * out_dim + o]) * @as(f64, a_inner[i * out_dim + o]);
                dx_out[r * in_dim + i] = @floatCast(acc);
            }
        }
        try self.hadamard128(dx_out, rows, in_dim);
        for (0..rows) |r| {
            for (0..in_dim) |i| {
                const du = dx_out[r * in_dim + i];
                d_suh_accum[i] += du * x[r * in_dim + i];
                dx_out[r * in_dim + i] = du * suh[i];
            }
        }
    }

    pub fn rescaledCotangent(self: *Ops, grad: []f32, target: f32) f32 {
        _ = self;
        var mx: f32 = 0.0;
        for (grad) |v| {
            const av = @abs(v);
            if (av > mx) mx = av;
        }
        if (mx == 0.0 or !std.math.isFinite(mx) or target <= 0.0) return 1.0;
        const ratio = target / mx;
        const exp_f = @floor(@log2(ratio));
        const r: f32 = std.math.pow(f32, 2.0, exp_f);
        if (r == 1.0 or !std.math.isFinite(r) or r <= 0.0) return 1.0;
        for (grad) |*v| v.* *= r;
        return r;
    }

    pub fn checkFold(base_svh: []const f32, eff_svh: []const f32) !void {
        if (base_svh.len != eff_svh.len) return error.ShapeMismatch;
        for (base_svh, eff_svh) |b, e| {
            if (!std.math.isFinite(e)) return error.FoldNonFinite;
            if (b != 0.0) {
                const f16_e: f16 = @floatCast(e);
                const rounded: f32 = @floatCast(f16_e);
                if (rounded == 0.0 or (b > 0.0) != (rounded > 0.0)) return error.FoldSignOrZeroCorrupt;
            }
        }
    }
};

test "tune_host: tune_ops baseline KL and SwiGLU sanity" {
    const testing = std.testing;
    var ops = try Ops.init(testing.allocator, null);
    defer ops.deinit();
    var s = [_]f32{ 1.0, 2.0, 0.5, -1.0 };
    const t = [_]f32{ 1.0, 2.0, 0.5, -1.0 };
    const kl = try ops.klLossAndDLogits(&s, &t, 1, 4, 1.0, 1.0);
    try testing.expectApproxEqAbs(@as(f64, 0.0), kl, 1e-12);
    for (s) |g| try testing.expectApproxEqAbs(@as(f32, 0.0), g, 1e-6);
}
