//! Multi-group Adam/AdamW, LR schedules, Bayes soft coverage, and checkpoint state I/O.
//! Owned exclusively by Slice 1 (`tune-core-io-dp-optim`).
const std = @import("std");
const expectError = @import("../core/test_expect.zig").expectError;
const pack = @import("../core/pack.zig");
const shard_mod = @import("../core/shard.zig");
const types = @import("tune_types.zig");
const tune_ops = @import("tune_ops.zig");
const Pool = @import("../core/pool.zig").Pool;

pub fn lrScale(schedule: types.LrSchedule, step: u32, total_steps: u32) f32 {
    if (schedule == .constant or total_steps <= 1) return 1.0;
    const s = @min(step, total_steps);
    const t = @as(f64, @floatFromInt(s)) / @as(f64, @floatFromInt(total_steps));
    return @floatCast(0.5 * (1.0 + @cos(std.math.pi * t)));
}

pub fn coverageWeights(a: std.mem.Allocator, counts: []const u64, min_tokens: u64, tau: f64) ![]f32 {
    if (tau < 0.0 or !std.math.isFinite(tau)) return error.InvalidCoverageTau;
    const out = try a.alloc(f32, counts.len);
    for (counts, out) |c, *dst| {
        if (c == 0) {
            dst.* = 0.0;
        } else if (tau > 0.0) {
            const n: f64 = @floatFromInt(c);
            dst.* = @floatCast(n / (n + tau));
        } else {
            dst.* = if (c >= min_tokens) 1.0 else 0.0;
        }
    }
    return out;
}

/// 1-based global step at which trailing EMA begins (last 25% of planned steps, or step 1 when `total_steps <= 4`).
pub fn emaStartStep(total_steps: u64) u64 {
    if (total_steps <= 4) return 1;
    const tail_len = (total_steps + 3) / 4;
    return total_steps - tail_len + 1;
}

/// Exponential decay factor `beta = exp(-1 / tau)` with `tau = clamp(0.15 * total_steps, 4.0, 120.0)`.
pub fn emaBeta(total_steps: u64) f32 {
    const tau: f64 = @min(@as(f64, 120.0), @max(@as(f64, 4.0), 0.15 * @as(f64, @floatFromInt(total_steps))));
    return @floatCast(@exp(-1.0 / tau));
}

pub const eigen_swa_lam_min: f64 = -0.2;
pub const eigen_swa_lam_max: f64 = 1.0;

fn sigmoidF64(z: f64) f64 {
    if (!std.math.isFinite(z)) return 0.5;
    if (z >= 0.0) {
        const ez = @exp(-z);
        return 1.0 / (1.0 + ez);
    }
    const ez = @exp(z);
    return ez / (1.0 + ez);
}

fn clampedLogV(vi_f32: f32, floor: f64) f64 {
    const vi: f64 = @floatCast(vi_f32);
    const clamped = if (std.math.isFinite(vi) and vi > floor) vi else floor;
    return @log(clamped);
}

/// Curvature-conditioned Eigen-SWA (AdamW diagonal form) for a single parameter tensor.
pub fn eigenSwaTensor(theta_t: []const f32, ema: []const f32, v: []const f32, out: []f32) void {
    std.debug.assert(theta_t.len == ema.len and theta_t.len == v.len and theta_t.len == out.len);
    if (theta_t.len == 0) return;

    var max_v: f64 = 0.0;
    for (v) |vi_f32| {
        const vi: f64 = @floatCast(vi_f32);
        if (std.math.isFinite(vi) and vi > max_v) max_v = vi;
    }
    const floor: f64 = @max(max_v, 1e-30) * 1e-12;
    const lv0: f64 = clampedLogV(v[0], floor);

    var sum_d: f64 = 0.0;
    for (v) |vi_f32| {
        sum_d += clampedLogV(vi_f32, floor) - lv0;
    }
    const n_f64: f64 = @floatFromInt(v.len);
    const mean_d: f64 = sum_d / n_f64;

    var sq_sum: f64 = 0.0;
    for (v) |vi_f32| {
        const centered = (clampedLogV(vi_f32, floor) - lv0) - mean_d;
        sq_sum += centered * centered;
    }
    const std_dev: f64 = @sqrt(sq_sum / n_f64);
    const denom: f64 = @max(std_dev, 1e-12);

    const lam_span: f64 = eigen_swa_lam_max - eigen_swa_lam_min;
    for (theta_t, ema, v, out) |t_f32, e_f32, vi_f32, *dst| {
        const centered = (clampedLogV(vi_f32, floor) - lv0) - mean_d;
        const z: f64 = centered / denom;
        const lambda: f64 = eigen_swa_lam_min + lam_span * sigmoidF64(z);
        const t_val: f64 = @floatCast(t_f32);
        const e_val: f64 = @floatCast(e_f32);
        const eval_val: f64 = t_val + lambda * (e_val - t_val);
        const res: f32 = @floatCast(eval_val);
        dst.* = if (std.math.isFinite(res)) res else if (std.math.isFinite(t_f32)) t_f32 else 0.0;
    }
}

pub const Progress = struct {
    epoch: u32 = 0,
    step: u32 = 0,
    updates: u32 = 0,
    target: f32,
    best: f64 = 0,
    scored: ?f64 = null,
    accepted: bool = false,
    best_gen: u32 = 0,
    scored_gen: u32 = 0,
    ema_steps: u32 = 0,
    eigen_swa_kl: ?f64 = null,

    /// Omit default Eigen-SWA fields so checkpoints without `--eigen-swa` stay byte-identical.
    pub fn jsonStringify(self: @This(), jws: anytype) !void {
        try jws.beginObject();
        inline for (@typeInfo(@This()).@"struct".field_names) |name| {
            const emit = if (comptime std.mem.eql(u8, name, "ema_steps"))
                self.ema_steps != 0
            else if (comptime std.mem.eql(u8, name, "eigen_swa_kl"))
                self.eigen_swa_kl != null
            else
                true;
            if (emit) {
                try jws.objectField(name);
                try jws.write(@field(self, name));
            }
        }
        try jws.endObject();
    }

    pub fn flush(p: Progress, io: std.Io, path: []const u8, b: *pack.ShardBuilder, run_hash: ?[]const u8) !void {
        return p.flushWithKind(io, path, b, run_hash, null);
    }

    pub fn flushWithKind(p: Progress, io: std.Io, path: []const u8, b: *pack.ShardBuilder, run_hash: ?[]const u8, snapshot_kind: ?[]const u8) !void {
        const dir = try std.Io.Dir.cwd().openDir(io, std.fs.path.dirname(path) orelse ".", .{});
        defer dir.close(io);
        var e: [16]u8 = undefined;
        var s: [16]u8 = undefined;
        var k: [48]u8 = undefined;
        const progress = try std.json.Stringify.valueAlloc(b.allocator, p, .{});
        defer b.allocator.free(progress);
        var meta_buf: [6][2][]const u8 = undefined;
        var meta_len: usize = 0;
        meta_buf[meta_len] = .{ "progress", progress };
        meta_len += 1;
        meta_buf[meta_len] = .{ "epoch", try std.fmt.bufPrint(&e, "{d}", .{p.epoch}) };
        meta_len += 1;
        meta_buf[meta_len] = .{ "step", try std.fmt.bufPrint(&s, "{d}", .{p.step}) };
        meta_len += 1;
        meta_buf[meta_len] = .{ "best_kl", try std.fmt.bufPrint(&k, "{e}", .{p.best}) };
        meta_len += 1;
        if (run_hash) |rh| {
            meta_buf[meta_len] = .{ "tune_patches", rh };
            meta_len += 1;
        }
        if (snapshot_kind) |kind| {
            meta_buf[meta_len] = .{ "tune_snapshot_kind", kind };
            meta_len += 1;
        }
        try b.flush(io, dir, std.fs.path.basename(path), meta_buf[0..meta_len]);
    }
};

pub const StepOutcome = struct {
    applied: bool,
    nonfinite_units: usize,
};

pub const Optimizer = struct {
    allocator: std.mem.Allocator,
    specs: []const types.ParamSpec,
    m: []types.ParamBuf,
    v: []types.ParamBuf,
    ema: ?[]types.ParamBuf = null,
    ema_steps: u32 = 0,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1e-8,
    weight_decay: f32 = 0.0,
    steps: u32 = 0,
    skipped: []bool,
    ops: ?*tune_ops.Ops = null,
    m_slab: ?tune_ops.ParamSlab = null,
    v_slab: ?tune_ops.ParamSlab = null,
    unit_map: []u32 = &.{},
    n_units: usize = 0,
    descs: []tune_ops.AdamwTensorDesc = &.{},
    desc_spec_idx: []usize = &.{},
    total_blocks: usize = 0,
    unit_bad: []u32 = &.{},

    pub fn init(a: std.mem.Allocator, specs: []const types.ParamSpec, weight_decay: f32) !Optimizer {
        return initWithOptions(a, specs, weight_decay, null, false);
    }

    pub fn initWithOps(a: std.mem.Allocator, specs: []const types.ParamSpec, weight_decay: f32, ops: ?*tune_ops.Ops) !Optimizer {
        return initWithOptions(a, specs, weight_decay, ops, false);
    }

    fn allocZeroBufs(a: std.mem.Allocator, specs: []const types.ParamSpec) ![]types.ParamBuf {
        const bufs = try a.alloc(types.ParamBuf, specs.len);
        errdefer a.free(bufs);
        var done: usize = 0;
        errdefer for (0..done) |i| bufs[i].deinit(a);
        for (specs, 0..) |s, i| {
            bufs[i] = .{ .data = try a.alloc(f32, s.numel) };
            @memset(bufs[i].data, 0);
            done = i + 1;
        }
        return bufs;
    }

    pub fn initWithOptions(a: std.mem.Allocator, specs: []const types.ParamSpec, weight_decay: f32, ops: ?*tune_ops.Ops, eigen_swa: bool) !Optimizer {
        const skipped = try a.alloc(bool, specs.len);
        errdefer a.free(skipped);

        // Map arbitrary unit_idx values to dense 0..n_units-1 ids.
        const unit_map = try a.alloc(u32, specs.len);
        errdefer a.free(unit_map);
        var unique_units: std.AutoHashMapUnmanaged(u32, u32) = .empty;
        defer unique_units.deinit(a);
        var n_units: u32 = 0;
        for (specs, 0..) |s, i| {
            const gop = try unique_units.getOrPut(a, s.unit_idx);
            if (!gop.found_existing) {
                gop.value_ptr.* = n_units;
                n_units += 1;
            }
            unit_map[i] = gop.value_ptr.*;
        }

        const unit_bad = try a.alloc(u32, n_units);
        errdefer a.free(unit_bad);
        @memset(unit_bad, 0);

        const ema: ?[]types.ParamBuf = if (eigen_swa) try allocZeroBufs(a, specs) else null;
        errdefer if (ema) |eb| types.freeParamBufs(a, eb);

        if (ops != null and ops.?.ctx != null and specs.len > 0) {
            var m_slab = try tune_ops.ParamSlab.init(a, ops, specs);
            errdefer m_slab.deinit();
            var v_slab = try tune_ops.ParamSlab.init(a, ops, specs);
            errdefer v_slab.deinit();

            var non_empty: usize = 0;
            for (specs) |s| if (s.numel > 0) {
                non_empty += 1;
            };
            const descs = try a.alloc(tune_ops.AdamwTensorDesc, non_empty);
            errdefer a.free(descs);
            const desc_spec_idx = try a.alloc(usize, non_empty);
            errdefer a.free(desc_spec_idx);

            var cur_blk: u32 = 0;
            var di: usize = 0;
            for (specs, 0..) |s, i| {
                if (s.numel == 0) continue;
                const n_blk: u32 = @intCast((s.numel + 511) / 512);
                descs[di] = .{
                    .offset = m_slab.offsets[i],
                    .numel = s.numel,
                    .start_block = cur_blk,
                    .end_block = cur_blk + n_blk,
                    .unit_idx = unit_map[i],
                    .lr = 0,
                };
                desc_spec_idx[di] = i;
                cur_blk += n_blk;
                di += 1;
            }
            return .{
                .allocator = a,
                .skipped = skipped,
                .specs = specs,
                .m = m_slab.bufs,
                .v = v_slab.bufs,
                .ema = ema,
                .weight_decay = weight_decay,
                .ops = ops,
                .m_slab = m_slab,
                .v_slab = v_slab,
                .unit_map = unit_map,
                .n_units = n_units,
                .descs = descs,
                .desc_spec_idx = desc_spec_idx,
                .total_blocks = cur_blk,
                .unit_bad = unit_bad,
            };
        }

        const m = try a.alloc(types.ParamBuf, specs.len);
        errdefer a.free(m);
        const v = try a.alloc(types.ParamBuf, specs.len);
        errdefer a.free(v);
        var done: usize = 0;
        errdefer for (0..done) |i| {
            m[i].deinit(a);
            v[i].deinit(a);
        };
        for (specs, 0..) |s, i| {
            m[i] = .{ .data = try a.alloc(f32, s.numel) };
            errdefer m[i].deinit(a);
            @memset(m[i].data, 0);
            v[i] = .{ .data = try a.alloc(f32, s.numel) };
            @memset(v[i].data, 0);
            done = i + 1;
        }
        return .{
            .allocator = a,
            .skipped = skipped,
            .specs = specs,
            .m = m,
            .v = v,
            .ema = ema,
            .weight_decay = weight_decay,
            .unit_map = unit_map,
            .n_units = n_units,
            .unit_bad = unit_bad,
        };
    }

    pub fn deinit(self: *Optimizer) void {
        self.allocator.free(self.skipped);
        if (self.m_slab != null) {
            self.m_slab.?.deinit();
            self.v_slab.?.deinit();
        } else {
            types.freeParamBufs(self.allocator, self.m);
            types.freeParamBufs(self.allocator, self.v);
        }
        if (self.ema) |ema| types.freeParamBufs(self.allocator, ema);
        if (self.unit_map.len > 0) self.allocator.free(self.unit_map);
        if (self.descs.len > 0) self.allocator.free(self.descs);
        if (self.desc_spec_idx.len > 0) self.allocator.free(self.desc_spec_idx);
        if (self.unit_bad.len > 0) self.allocator.free(self.unit_bad);
    }

    pub fn resetEma(self: *Optimizer) void {
        if (self.ema) |ema| {
            for (ema) |b| @memset(b.data, 0);
        }
        self.ema_steps = 0;
    }

    /// Update trailing FP32 EMA when `global_step` (1-based) enters the trailing window of `total_steps`.
    /// Initializes directly to `params` on the first update so there is zero cold-start bias.
    pub fn updateEma(self: *Optimizer, params: []const types.ParamBuf, global_step: u64, total_steps: u64) void {
        const ema = self.ema orelse return;
        const start = emaStartStep(total_steps);
        if (global_step < start) {
            if (self.ema_steps != 0) self.resetEma();
            return;
        }
        const is_init = self.ema_steps == 0;
        const beta: f32 = emaBeta(total_steps);
        const one_minus_beta: f32 = 1.0 - beta;

        var total_numel: usize = 0;
        for (self.specs) |s| total_numel += s.numel;
        if (total_numel >= 524_288 and self.specs.len > 1) {
            const workers = @min(self.specs.len, @min(@as(usize, 16), std.Thread.getCpuCount() catch 4));
            if (workers > 1) {
                if (Pool.init(self.allocator, workers - 1)) |pool| {
                    defer pool.deinit();
                    const Job = struct {
                        ema: []types.ParamBuf,
                        params: []const types.ParamBuf,
                        is_init: bool,
                        beta: f32,
                        one_minus_beta: f32,
                        fn run(j: *@This(), idx: usize) void {
                            if (j.is_init) {
                                @memcpy(j.ema[idx].data, j.params[idx].data);
                            } else {
                                for (j.ema[idx].data, j.params[idx].data) |*e, x| {
                                    e.* = j.beta * e.* + j.one_minus_beta * x;
                                }
                            }
                        }
                    };
                    var job = Job{ .ema = ema, .params = params, .is_init = is_init, .beta = beta, .one_minus_beta = one_minus_beta };
                    pool.run(self.specs.len, &job, Job.run);
                    self.ema_steps += 1;
                    return;
                } else |_| {}
            }
        }

        for (ema, params) |e_buf, p_buf| {
            if (is_init) {
                @memcpy(e_buf.data, p_buf.data);
            } else {
                for (e_buf.data, p_buf.data) |*e, x| {
                    e.* = beta * e.* + one_minus_beta * x;
                }
            }
        }
        self.ema_steps += 1;
    }

    /// Compute Eigen-SWA candidate weights `theta_eval` into `out` from current `params`, `ema`, and AdamW `v`.
    pub fn computeEigenSwa(self: *const Optimizer, params: []const types.ParamBuf, out: []types.ParamBuf) !void {
        const ema = self.ema orelse return error.EigenSwaDisabled;
        if (self.ema_steps == 0) return error.NoEmaUpdates;
        if (params.len != self.specs.len or out.len != self.specs.len) return error.InvalidState;

        var total_numel: usize = 0;
        for (self.specs) |s| total_numel += s.numel;
        if (total_numel >= 524_288 and self.specs.len > 1) {
            const workers = @min(self.specs.len, @min(@as(usize, 16), std.Thread.getCpuCount() catch 4));
            if (workers > 1) {
                if (Pool.init(self.allocator, workers - 1)) |pool| {
                    defer pool.deinit();
                    const Job = struct {
                        params: []const types.ParamBuf,
                        ema: []const types.ParamBuf,
                        v: []const types.ParamBuf,
                        out: []types.ParamBuf,
                        fn run(j: *@This(), idx: usize) void {
                            eigenSwaTensor(j.params[idx].data, j.ema[idx].data, j.v[idx].data, j.out[idx].data);
                        }
                    };
                    var job = Job{ .params = params, .ema = ema, .v = self.v, .out = out };
                    pool.run(self.specs.len, &job, Job.run);
                    return;
                } else |_| {}
            }
        }

        for (params, ema, self.v, out) |p_buf, e_buf, v_buf, o_buf| {
            eigenSwaTensor(p_buf.data, e_buf.data, v_buf.data, o_buf.data);
        }
    }

    const Update = struct { x: f32, m: f32, v: f32 };

    fn update(self: *const Optimizer, x: f32, g: f32, m: f32, v: f32, lr: f32) Update {
        const first = self.beta1 * m + (1 - self.beta1) * g;
        const second = self.beta2 * v + (1 - self.beta2) * g * g;
        return .{ .m = first, .v = second, .x = x * (1 - lr * self.weight_decay) - lr * first / (@sqrt(second) + self.eps) };
    }

    fn resolveContiguousSlab(self: *const Optimizer, bufs: []const types.ParamBuf, offsets: []const usize) ?tune_ops.Bound {
        const ops = self.ops orelse return null;
        var slab_opt: ?tune_ops.SlabReg = null;
        for (self.specs, bufs, offsets) |spec, buf, off| {
            if (spec.numel == 0) continue;
            const bytes = std.mem.sliceAsBytes(buf.data);
            const s = slab_opt orelse (ops.lookupSlab(bytes.ptr, bytes.len) orelse return null);
            slab_opt = s;
            const base = @intFromPtr(s.ptr);
            const addr = @intFromPtr(bytes.ptr);
            if (addr < base or addr - base != off * @sizeOf(f32)) return null;
            if (bytes.len > s.cap - (addr - base)) return null;
        }
        if (slab_opt) |s| return .{ .buffer = s.buf, .offset = 0 };
        return null;
    }

    const GpuBindings = struct {
        ops: *tune_ops.Ops,
        p: tune_ops.Bound,
        g: tune_ops.Bound,
        m: tune_ops.Bound,
        v: tune_ops.Bound,
    };

    fn resolveGpuBindings(
        self: *const Optimizer,
        params: []const types.ParamBuf,
        grads: []const types.ParamBuf,
    ) ?GpuBindings {
        const ops = self.ops orelse return null;
        if (ops.ctx == null) return null;
        const m_slab = &(self.m_slab orelse return null);
        const v_slab = &(self.v_slab orelse return null);
        const m_b = m_slab.bound() orelse return null;
        const v_b = v_slab.bound() orelse return null;
        const p_b = self.resolveContiguousSlab(params, m_slab.offsets) orelse return null;
        const g_b = self.resolveContiguousSlab(grads, m_slab.offsets) orelse return null;
        if (!ops.ensureAdamwPipelines()) return null;
        return .{ .ops = ops, .p = p_b, .g = g_b, .m = m_b, .v = v_b };
    }

    fn applyStepGpu(
        self: *Optimizer,
        params: []types.ParamBuf,
        grads: []const types.ParamBuf,
        cfg: *const types.TuneConfig,
        lr_mult: f32,
    ) !?StepOutcome {
        const b = self.resolveGpuBindings(params, grads) orelse return null;

        for (self.descs, self.desc_spec_idx) |*d, si| {
            d.lr = cfg.lrForGroup(self.specs[si].group) * lr_mult;
        }
        const hyper = tune_ops.AdamwHyper{
            .n_descs = @intCast(self.descs.len),
            .beta1 = self.beta1,
            .beta2 = self.beta2,
            .one_minus_b1 = 1.0 - self.beta1,
            .one_minus_b2 = 1.0 - self.beta2,
            .eps = self.eps,
            .weight_decay = self.weight_decay,
        };
        var committed = false;
        b.ops.adamwStepBound(b.p, b.g, b.m, b.v, self.descs, self.total_blocks, self.unit_bad, hyper, &committed) catch |err| {
            // Never fall back to CPU after a Metal CB has been committed (would risk double-updating state).
            if (committed) return err;
            return null;
        };

        var result = StepOutcome{ .applied = false, .nonfinite_units = 0 };
        for (self.unit_bad) |bad| {
            if (bad != 0) result.nonfinite_units += 1;
        }
        for (self.specs, 0..) |_, i| {
            const skip = self.unit_bad[self.unit_map[i]] != 0;
            self.skipped[i] = skip;
            if (!skip) result.applied = true;
        }
        if (result.applied) self.steps += 1;
        return result;
    }

    pub fn isGpuReady(self: *const Optimizer, params: []const types.ParamBuf, grads: []const types.ParamBuf) bool {
        return self.resolveGpuBindings(params, grads) != null;
    }

    pub fn disableGpu(self: *Optimizer) void {
        self.ops = null;
    }

    pub fn applyStepTryStrict(
        self: *Optimizer,
        params: []types.ParamBuf,
        grads: []const types.ParamBuf,
        cfg: *const types.TuneConfig,
        lr_mult: f32,
        require_gpu: bool,
    ) !StepOutcome {
        if (try self.applyStepGpu(params, grads, cfg, lr_mult)) |res| return res;
        if (require_gpu) return error.GpuOptimizerUnavailable;
        return self.applyStepCpu(params, grads, cfg, lr_mult);
    }

    pub fn applyStepTry(
        self: *Optimizer,
        params: []types.ParamBuf,
        grads: []const types.ParamBuf,
        cfg: *const types.TuneConfig,
        lr_mult: f32,
    ) !StepOutcome {
        return self.applyStepTryStrict(params, grads, cfg, lr_mult, false);
    }

    pub fn applyStep(
        self: *Optimizer,
        params: []types.ParamBuf,
        grads: []const types.ParamBuf,
        cfg: *const types.TuneConfig,
        lr_mult: f32,
    ) StepOutcome {
        return self.applyStepTry(params, grads, cfg, lr_mult) catch @panic("GPU AdamW command buffer failed after commit");
    }

    pub fn applyStepCpu(
        self: *Optimizer,
        params: []types.ParamBuf,
        grads: []const types.ParamBuf,
        cfg: *const types.TuneConfig,
        lr_mult: f32,
    ) StepOutcome {
        @memset(self.skipped, false);
        var result = StepOutcome{ .applied = false, .nonfinite_units = 0 };

        // Parallelize across units on CPU when large (e.g. --force-cpu on 347.7M params).
        var total_numel: usize = 0;
        for (self.specs) |s| total_numel += s.numel;
        if (total_numel >= 524_288 and self.n_units > 1) {
            @memset(self.unit_bad, 0);
            const workers = @min(self.n_units, @min(16, std.Thread.getCpuCount() catch 4));
            if (workers > 1) {
                if (Pool.init(self.allocator, workers - 1)) |pool| {
                    defer pool.deinit();
                    const Job = struct {
                        opt: *Optimizer,
                        params: []types.ParamBuf,
                        grads: []const types.ParamBuf,
                        cfg: *const types.TuneConfig,
                        lr_mult: f32,
                        workers: usize,
                        fn run(j: *@This(), w: usize) void {
                            var u: usize = w;
                            while (u < j.opt.n_units) : (u += j.workers) {
                                var bad = false;
                                for (j.opt.specs, j.params, j.grads, j.opt.m, j.opt.v, j.opt.unit_map) |spec, p, grad, m, v, um| {
                                    if (um != u) continue;
                                    const lr = j.cfg.lrForGroup(spec.group) * j.lr_mult;
                                    for (p.data, grad.data, m.data, v.data) |x, g, mv, vv| {
                                        if (std.math.isFinite(g) and std.math.isFinite(g * g)) {
                                            const next = j.opt.update(x, g, mv, vv, lr);
                                            if (std.math.isFinite(next.m) and std.math.isFinite(next.v) and std.math.isFinite(next.x)) continue;
                                        }
                                        bad = true;
                                        break;
                                    }
                                    if (bad) break;
                                }
                                if (bad) {
                                    j.opt.unit_bad[u] = 1;
                                    continue;
                                }
                                for (j.opt.specs, j.params, j.grads, j.opt.m, j.opt.v, j.opt.unit_map) |spec, p, grad, m, v, um| {
                                    if (um != u) continue;
                                    const lr = j.cfg.lrForGroup(spec.group) * j.lr_mult;
                                    for (p.data, grad.data, m.data, v.data) |*x, d, *first, *second| {
                                        const next = j.opt.update(x.*, d, first.*, second.*, lr);
                                        first.* = next.m;
                                        second.* = next.v;
                                        x.* = next.x;
                                    }
                                }
                            }
                        }
                    };
                    var job = Job{ .opt = self, .params = params, .grads = grads, .cfg = cfg, .lr_mult = lr_mult, .workers = workers };
                    pool.run(workers, &job, Job.run);
                    for (self.unit_bad) |b| if (b != 0) {
                        result.nonfinite_units += 1;
                    };
                    for (self.specs, 0..) |_, i| {
                        const skip = self.unit_bad[self.unit_map[i]] != 0;
                        self.skipped[i] = skip;
                        if (!skip) result.applied = true;
                    }
                    if (result.applied) self.steps += 1;
                    return result;
                } else |_| {}
            }
        }

        // Mark every member, even if the adapter interleaves units.
        for (self.specs, grads, 0..) |spec, grad, i| {
            if (self.skipped[i]) continue;
            const lr = cfg.lrForGroup(spec.group) * lr_mult;
            for (params[i].data, grad.data, self.m[i].data, self.v[i].data) |x, g, m, v| {
                if (std.math.isFinite(g) and std.math.isFinite(g * g)) {
                    const next = self.update(x, g, m, v, lr);
                    if (std.math.isFinite(next.m) and std.math.isFinite(next.v) and std.math.isFinite(next.x)) continue;
                }
                for (self.specs, self.skipped) |other, *skip| {
                    if (other.unit_idx == spec.unit_idx) skip.* = true;
                }
                result.nonfinite_units += 1;
                break;
            }
        }
        for (self.specs, params, grads, self.m, self.v, self.skipped) |spec, p, g, m, v, skip| {
            if (skip) continue;
            const lr = cfg.lrForGroup(spec.group) * lr_mult;
            for (p.data, g.data, m.data, v.data) |*x, d, *first, *second| {
                const next = self.update(x.*, d, first.*, second.*, lr);
                first.* = next.m;
                second.* = next.v;
                x.* = next.x;
            }
            result.applied = true;
        }
        if (result.applied) self.steps += 1;
        return result;
    }

    fn stateName(self: *const Optimizer, spec: types.ParamSpec, field: []const u8) ![]u8 {
        return std.fmt.allocPrint(self.allocator, "{s}.{d}.{s}", .{ field, spec.unit_idx, spec.key });
    }

    fn stateShape(spec: *const types.ParamSpec) ![]const usize {
        if (spec.ndim > spec.shape.len) return error.InvalidState;
        const shape = spec.shape[0..spec.ndim];
        var count: usize = 1;
        for (shape) |d| count = try std.math.mul(usize, count, d);
        if (count != spec.numel) return error.InvalidState;
        return shape;
    }

    pub fn saveState(self: *const Optimizer, io: std.Io, path: []const u8, params: []const types.ParamBuf, epoch: u32, step: u32, best_kl: f64) !void {
        return self.saveCheckpoint(io, path, params, .{ .epoch = epoch, .step = step, .updates = step, .best = best_kl, .target = 1, .ema_steps = self.ema_steps }, null);
    }

    /// Zero-copy streaming safetensors checkpoint writer (avoids duplicating 4-5.5 GiB of p/m/v in RAM).
    pub fn saveCheckpoint(self: *const Optimizer, io: std.Io, path: []const u8, params: []const types.ParamBuf, persisted: Progress, run_hash: ?[]const u8) !void {
        const a = self.allocator;
        if (params.len != self.specs.len) return error.InvalidState;
        var head: std.ArrayList(u8) = .empty;
        defer head.deinit(a);
        var e_buf: [16]u8 = undefined;
        var s_buf: [16]u8 = undefined;
        var k_buf: [48]u8 = undefined;
        var ema_s_buf: [16]u8 = undefined;
        const progress_json = try std.json.Stringify.valueAlloc(a, persisted, .{});
        defer a.free(progress_json);
        var meta_buf: [7][2][]const u8 = undefined;
        var meta_len: usize = 0;
        meta_buf[meta_len] = .{ "progress", progress_json };
        meta_len += 1;
        meta_buf[meta_len] = .{ "epoch", try std.fmt.bufPrint(&e_buf, "{d}", .{persisted.epoch}) };
        meta_len += 1;
        meta_buf[meta_len] = .{ "step", try std.fmt.bufPrint(&s_buf, "{d}", .{persisted.step}) };
        meta_len += 1;
        meta_buf[meta_len] = .{ "best_kl", try std.fmt.bufPrint(&k_buf, "{e}", .{persisted.best}) };
        meta_len += 1;
        if (run_hash) |rh| {
            meta_buf[meta_len] = .{ "tune_run", rh };
            meta_len += 1;
        }
        if (self.ema != null) {
            std.debug.assert(persisted.ema_steps == self.ema_steps);
            meta_buf[meta_len] = .{ "eigen_swa", "1" };
            meta_len += 1;
            meta_buf[meta_len] = .{ "ema_steps", try std.fmt.bufPrint(&ema_s_buf, "{d}", .{persisted.ema_steps}) };
            meta_len += 1;
        }
        const meta_slice = meta_buf[0..meta_len];
        try head.appendSlice(a, "{\"__metadata__\":{");
        for (meta_slice, 0..) |pair, mi| {
            try head.print(a, "{s}{f}:{f}", .{ if (mi == 0) "" else ",", std.json.fmt(pair[0], .{}), std.json.fmt(pair[1], .{}) });
        }
        try head.append(a, '}');

        var payload_offset: usize = 0;
        for (self.specs, params, self.m, self.v, 0..) |*spec, p, m, v, si| {
            if (p.data.len != spec.numel) return error.InvalidState;
            const shape = try stateShape(spec);
            for ([_][]const u8{ "p", "m", "v" }, [_]types.ParamBuf{ p, m, v }) |field, buf| {
                const name = try self.stateName(spec.*, field);
                defer a.free(name);
                payload_offset = std.mem.alignForward(usize, payload_offset, 8);
                const byte_len = buf.data.len * @sizeOf(f32);
                try head.print(a, ",{f}:{{\"dtype\":\"F32\",\"shape\":[", .{std.json.fmt(name, .{})});
                for (shape, 0..) |d, di| try head.print(a, "{s}{d}", .{ if (di == 0) "" else ",", d });
                try head.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ payload_offset, payload_offset + byte_len });
                payload_offset += byte_len;
            }
            if (self.ema) |ema| {
                const name = try self.stateName(spec.*, "ema");
                defer a.free(name);
                payload_offset = std.mem.alignForward(usize, payload_offset, 8);
                const byte_len = ema[si].data.len * @sizeOf(f32);
                try head.print(a, ",{f}:{{\"dtype\":\"F32\",\"shape\":[", .{std.json.fmt(name, .{})});
                for (shape, 0..) |d, di| try head.print(a, "{s}{d}", .{ if (di == 0) "" else ",", d });
                try head.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ payload_offset, payload_offset + byte_len });
                payload_offset += byte_len;
            }
        }
        try head.append(a, '}');
        while (head.items.len % 8 != 0) try head.append(a, ' ');

        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, head.items.len, .little);

        const dir = try std.Io.Dir.cwd().openDir(io, std.fs.path.dirname(path) orelse ".", .{});
        defer dir.close(io);
        const file_name = std.fs.path.basename(path);
        var tmp_buf: [160]u8 = undefined;
        const tmp_name = try std.fmt.bufPrint(&tmp_buf, ".{s}.tmp", .{file_name});
        var file = try dir.createFile(io, tmp_name, .{});
        errdefer dir.deleteFile(io, tmp_name) catch {};
        {
            defer file.close(io);
            if (comptime @import("builtin").os.tag == .macos) {
                if (payload_offset >= 64 << 20) {
                    _ = std.c.fcntl(file.handle, std.c.F.NOCACHE, @as(c_int, 1));
                }
            }
            try file.writeStreamingAll(io, &len_buf);
            try file.writeStreamingAll(io, head.items);
            const pad_zeros: [8]u8 = @splat(0);
            var written: usize = 0;
            for (params, self.m, self.v, 0..) |p, m, v, si| {
                for ([_]types.ParamBuf{ p, m, v }) |buf| {
                    const rem = written % 8;
                    if (rem != 0) {
                        const pad = 8 - rem;
                        try file.writeStreamingAll(io, pad_zeros[0..pad]);
                        written += pad;
                    }
                    const bytes = std.mem.sliceAsBytes(buf.data);
                    if (bytes.len > 0) {
                        try pack.writeAllChunked(file, io, bytes);
                        written += bytes.len;
                    }
                }
                if (self.ema) |ema| {
                    const rem = written % 8;
                    if (rem != 0) {
                        const pad = 8 - rem;
                        try file.writeStreamingAll(io, pad_zeros[0..pad]);
                        written += pad;
                    }
                    const bytes = std.mem.sliceAsBytes(ema[si].data);
                    if (bytes.len > 0) {
                        try pack.writeAllChunked(file, io, bytes);
                        written += bytes.len;
                    }
                }
            }
            try shard_mod.fullSync(file.handle);
        }
        try dir.rename(tmp_name, dir, file_name, io);
        try shard_mod.fullSyncDir(dir);
    }

    pub fn loadState(self: *Optimizer, io: std.Io, path: []const u8, params: []types.ParamBuf, expected_run: ?[]const u8) !struct { epoch: u32, step: u32, best_kl: f64, progress: ?Progress } {
        const a = self.allocator;
        const f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        const raw = try a.alloc(u8, (try f.stat(io)).size);
        defer a.free(raw);
        try pack.readAllChunked(f, io, raw, 0, pack.read_chunk);
        var parsed = try @import("../core/safetensors.zig").parse(a, raw);
        defer parsed.deinit(a);
        if (expected_run) |want_run| {
            const got_run = parsed.metadata.get("tune_run") orelse return error.TuneWorkMismatch;
            if (!std.mem.eql(u8, got_run, want_run)) return error.TuneWorkMismatch;
        }
        const epoch = try std.fmt.parseInt(u32, parsed.metadata.get("epoch") orelse return error.InvalidState, 10);
        const step = try std.fmt.parseInt(u32, parsed.metadata.get("step") orelse return error.InvalidState, 10);
        const best = try std.fmt.parseFloat(f64, parsed.metadata.get("best_kl") orelse return error.InvalidState);
        const progress = if (parsed.metadata.get("progress")) |raw_progress| try std.json.parseFromSliceLeaky(Progress, a, raw_progress, .{}) else null;
        if (progress) |p| if (p.epoch != epoch or p.step != step or p.best != best) return error.InvalidTuneCheckpoint;
        const has_ema = self.ema != null;
        const meta_eigen = parsed.metadata.get("eigen_swa");
        var loaded_ema_steps: u32 = 0;
        if (has_ema) {
            if (meta_eigen == null or !std.mem.eql(u8, meta_eigen.?, "1")) return error.InvalidState;
            loaded_ema_steps = try std.fmt.parseInt(u32, parsed.metadata.get("ema_steps") orelse return error.InvalidState, 10);
            if (progress) |p| if (p.ema_steps != loaded_ema_steps) return error.InvalidTuneCheckpoint;
        } else {
            if (meta_eigen != null) return error.InvalidState;
        }
        const fields_per_param: usize = if (has_ema) 4 else 3;
        if (params.len != self.specs.len or parsed.tensors.count() != params.len * fields_per_param) return error.InvalidState;
        // Validate the complete checkpoint before changing live state.
        const copies = try a.alloc(struct { dst: []u8, src: []const u8 }, params.len * fields_per_param);
        defer a.free(copies);
        var i: usize = 0;
        for (self.specs, params, self.m, self.v, 0..) |*spec, p, m, v, si| {
            if (p.data.len != spec.numel) return error.InvalidState;
            const shape = try stateShape(spec);
            for ([_][]const u8{ "p", "m", "v" }, [_]types.ParamBuf{ p, m, v }) |field, buf| {
                const name = try self.stateName(spec.*, field);
                defer a.free(name);
                const view = parsed.tensors.get(name) orelse return error.InvalidState;
                const dst = std.mem.sliceAsBytes(buf.data);
                if (!std.mem.eql(u8, view.dtype, "F32") or !std.mem.eql(usize, view.shape, shape) or view.bytes.len != dst.len) return error.InvalidState;
                copies[i] = .{ .dst = dst, .src = view.bytes };
                i += 1;
            }
            if (self.ema) |ema| {
                const name = try self.stateName(spec.*, "ema");
                defer a.free(name);
                const view = parsed.tensors.get(name) orelse return error.InvalidState;
                const dst = std.mem.sliceAsBytes(ema[si].data);
                if (!std.mem.eql(u8, view.dtype, "F32") or !std.mem.eql(usize, view.shape, shape) or view.bytes.len != dst.len) return error.InvalidState;
                copies[i] = .{ .dst = dst, .src = view.bytes };
                i += 1;
            }
        }
        for (copies) |c| @memcpy(c.dst, c.src);
        self.steps = if (progress) |p| p.updates else step;
        self.ema_steps = loaded_ema_steps;
        return .{ .epoch = epoch, .step = step, .best_kl = best, .progress = progress };
    }
};

test "tune_host: AdamW group rates, noncontiguous unit rollback and safetensors resume" {
    const t = std.testing;
    const a = t.allocator;
    var specs: [3]types.ParamSpec = @splat(.{ .unit_idx = 0, .key = "x", .tensor_name = "x", .group = .experts, .kind = .rel_f32, .numel = 1, .shape = .{ 1, 0, 0, 0 } });
    specs[1].unit_idx = 1;
    specs[1].group = .banks;
    specs[2].key = "y";
    var opt = try Optimizer.init(a, &specs, 0.1);
    defer opt.deinit();
    var vals = [_]f32{ 1, 1, 1 };
    var g = [_]f32{ 1, 1, std.math.nan(f32) };
    var params: [3]types.ParamBuf = undefined;
    var grads: [3]types.ParamBuf = undefined;
    for (0..3) |i| {
        params[i] = .{ .data = vals[i..][0..1] };
        grads[i] = .{ .data = g[i..][0..1] };
    }
    const cfg = types.TuneConfig{ .lr = 0.1, .trunk_lr = 0.02 };
    g[1] = 1e20;
    const rejected = opt.applyStep(&params, &grads, &cfg, 1);
    try t.expect(!rejected.applied);
    try t.expectEqual(0, opt.steps);
    g[1] = 1;
    const result = opt.applyStep(&params, &grads, &cfg, 0.5);
    try t.expect(result.applied);
    try t.expectEqual(1, result.nonfinite_units);
    for ([_]usize{ 0, 2 }) |i| {
        try t.expectEqual(1, vals[i]);
        try t.expectEqual(0, opt.m[i].data[0]);
        try t.expectEqual(0, opt.v[i].data[0]);
    }
    try t.expectApproxEqAbs(@as(f32, 0.9673772), vals[1], 1e-6);
    const stable = vals;
    g[2] = 2;
    opt.weight_decay = std.math.floatMax(f32);
    try t.expect(!opt.applyStep(&params, &grads, &cfg, 100).applied);
    try t.expectEqualSlices(f32, &stable, &vals);
    try t.expectEqual(1, opt.steps);
    opt.weight_decay = 0.1;
    opt.v[2].data[0] = std.math.inf(f32);
    g[1] = std.math.inf(f32);
    try t.expect(!opt.applyStep(&params, &grads, &cfg, 1).applied);
    try t.expectEqual(0, opt.m[0].data[0]);
    try t.expectEqual(0, opt.v[0].data[0]);
    opt.v[2].data[0] = 0;
    g[1] = 1;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);
    const path = try std.fs.path.join(a, &.{ root, "state.safetensors" });
    defer a.free(path);
    try opt.saveState(t.io, path, &params, 3, 17, 0.123456789);
    const saved = vals;
    g[2] = 1;
    _ = opt.applyStep(&params, &grads, &cfg, 1);
    try t.expectApproxEqAbs(@as(f32, 0.673772), vals[0], 1e-5);
    const current = vals;
    specs[2].key = "missing";
    try expectError(error.InvalidState, opt.loadState(t.io, path, &params, null));
    try t.expectEqualSlices(f32, &current, &vals);
    specs[2].key = "y";
    const meta = try opt.loadState(t.io, path, &params, null);
    try t.expectEqual(17, opt.steps);
    try t.expectEqual(3, meta.epoch);
    try t.expectEqual(17, meta.step);
    try t.expectEqual(0.123456789, meta.best_kl);
    try t.expectEqualSlices(f32, &saved, &vals);
    try t.expectApproxEqAbs(@as(f32, 0.1), opt.m[1].data[0], 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.001), opt.v[1].data[0], 1e-6);
}

test "tune_host: coverage and cosine endpoints" {
    const t = std.testing;
    const soft = try coverageWeights(t.allocator, &.{ 0, 2, 6 }, 8, 2);
    defer t.allocator.free(soft);
    try t.expectEqualSlices(f32, &.{ 0, 0.5, 0.75 }, soft);
    const hard = try coverageWeights(t.allocator, &.{ 0, 1, 2 }, 2, 0);
    defer t.allocator.free(hard);
    try t.expectEqualSlices(f32, &.{ 0, 0, 1 }, hard);
    try t.expectEqual(1, lrScale(.cosine, 0, 3));
    try t.expectApproxEqAbs(@as(f32, 0.25), lrScale(.cosine, 2, 3), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.5), lrScale(.cosine, 1, 2), 1e-6);
}

test "tune_host: GPU AdamW formula parity, ParamSlab layout, and wide unscale parity" {
    const t = std.testing;
    const a = t.allocator;
    const specs = [_]types.ParamSpec{
        .{ .unit_idx = 0, .key = "a", .tensor_name = "a", .group = .experts, .kind = .rel_f16_scale, .shape = .{ 3, 0, 0, 0 }, .ndim = 1, .numel = 3 },
        .{ .unit_idx = 1, .key = "b", .tensor_name = "b", .group = .banks, .kind = .rel_f16_scale, .shape = .{ 5, 0, 0, 0 }, .ndim = 1, .numel = 5 },
        .{ .unit_idx = 0, .key = "c", .tensor_name = "c", .group = .norms, .kind = .rel_bf16_norm, .shape = .{ 2, 0, 0, 0 }, .ndim = 1, .numel = 2 },
    };
    var p_slab = try tune_ops.ParamSlab.init(a, null, &specs);
    defer p_slab.deinit();
    var g_slab = try tune_ops.ParamSlab.init(a, null, &specs);
    defer g_slab.deinit();
    // Verify 256-byte (64-float) alignment between tensors in ParamSlab.
    try t.expectEqual(@as(usize, 0), p_slab.offsets[0]);
    try t.expectEqual(@as(usize, 64), p_slab.offsets[1]);
    try t.expectEqual(@as(usize, 128), p_slab.offsets[2]);

    for (p_slab.bufs, g_slab.bufs, 0..) |pb, gb, ti| {
        for (pb.data, gb.data, 0..) |*x, *g, j| {
            x.* = 0.25 * @as(f32, @floatFromInt(ti * 10 + j + 1));
            g.* = -0.1 * @as(f32, @floatFromInt(j + 1)) + 0.03 * @as(f32, @floatFromInt(ti));
        }
    }

    var opt = try Optimizer.init(a, &specs, 0.01);
    defer opt.deinit();
    const cfg = types.TuneConfig{ .lr = 2e-4, .trunk_lr = 1e-4, .norm_lr = 3e-4, .weight_decay = 0.01 };

    // Reference check: adamwElem matches Optimizer.applyStep bit-for-bit across multiple steps.
    var ref_p: [3][5]f32 = @splat(@splat(0));
    var ref_m: [3][5]f32 = @splat(@splat(0));
    var ref_v: [3][5]f32 = @splat(@splat(0));
    for (p_slab.bufs, 0..) |pb, ti| @memcpy(ref_p[ti][0..pb.data.len], pb.data);

    for (0..3) |step_i| {
        const mult: f32 = if (step_i == 0) 1.0 else if (step_i == 1) 0.5 else 0.25;
        const out = opt.applyStep(p_slab.bufs, g_slab.bufs, &cfg, mult);
        try t.expect(out.applied);
        try t.expectEqual(@as(usize, 0), out.nonfinite_units);
        for (specs, 0..) |sp, ti| {
            const lr = cfg.lrForGroup(sp.group) * mult;
            for (0..sp.numel) |j| {
                const r = tune_ops.Ops.adamwElem(ref_p[ti][j], g_slab.bufs[ti].data[j], ref_m[ti][j], ref_v[ti][j], lr, opt.beta1, opt.beta2, opt.eps, opt.weight_decay);
                try t.expect(r.ok);
                ref_p[ti][j] = r.x;
                ref_m[ti][j] = r.m;
                ref_v[ti][j] = r.v;
                try t.expectEqual(r.x, p_slab.bufs[ti].data[j]);
                try t.expectEqual(r.m, opt.m[ti].data[j]);
                try t.expectEqual(r.v, opt.v[ti].data[j]);
            }
        }
    }

    // Non-finite check in unit 0 (tensor 2) must roll back tensor 0 and tensor 2 while updating unit 1 (tensor 1).
    g_slab.bufs[2].data[1] = 1e20; // g*g overflows f32
    const r_bad = tune_ops.Ops.adamwElem(p_slab.bufs[2].data[1], g_slab.bufs[2].data[1], opt.m[2].data[1], opt.v[2].data[1], cfg.norm_lr, opt.beta1, opt.beta2, opt.eps, opt.weight_decay);
    try t.expect(!r_bad.ok);
    const saved_u0_0 = p_slab.bufs[0].data[0];
    const saved_u1_0 = p_slab.bufs[1].data[0];
    const outcome = opt.applyStep(p_slab.bufs, g_slab.bufs, &cfg, 1.0);
    try t.expect(outcome.applied);
    try t.expectEqual(@as(usize, 1), outcome.nonfinite_units);
    try t.expectEqual(saved_u0_0, p_slab.bufs[0].data[0]);
    try t.expect(p_slab.bufs[1].data[0] != saved_u1_0);

    // Streaming checkpoint round-trip with odd-length F32 tensors (tests 8-byte alignment padding).
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);
    const ckpt_path = try std.fs.path.join(a, &.{ root, "stream-state.safetensors" });
    defer a.free(ckpt_path);
    try opt.saveCheckpoint(t.io, ckpt_path, p_slab.bufs, .{ .epoch = 1, .step = 4, .updates = opt.steps, .best = 0.25, .target = 64 }, "run-a");
    const snap_p0 = p_slab.bufs[0].data[0];
    const snap_p1 = p_slab.bufs[1].data[4];
    p_slab.bufs[0].data[0] = -999;
    p_slab.bufs[1].data[4] = -999;
    // Wrong run digest must be rejected before mutating any params or moments.
    try expectError(error.TuneWorkMismatch, opt.loadState(t.io, ckpt_path, p_slab.bufs, "run-b"));
    try t.expectEqual(@as(f32, -999), p_slab.bufs[0].data[0]);
    try t.expectEqual(@as(f32, -999), p_slab.bufs[1].data[4]);
    const loaded = try opt.loadState(t.io, ckpt_path, p_slab.bufs, "run-a");
    try t.expectEqual(@as(u32, 1), loaded.epoch);
    try t.expectEqual(@as(u32, 4), loaded.step);
    try t.expectEqual(snap_p0, p_slab.bufs[0].data[0]);
    try t.expectEqual(snap_p1, p_slab.bufs[1].data[4]);

    // Host-backed slabs / null GPU ctx must report isGpuReady() == false.
    try t.expect(!opt.isGpuReady(p_slab.bufs, g_slab.bufs));
    var host_ops = try tune_ops.Ops.init(a, null);
    defer host_ops.deinit();
    var opt_host_ops = try Optimizer.initWithOps(a, &specs, 0.01, &host_ops);
    defer opt_host_ops.deinit();
    try t.expect(!opt_host_ops.isGpuReady(p_slab.bufs, g_slab.bufs));

    // Wide-divisor unscaleSlices & 0-ULP unscaleElemF32 bit-exact parity (including 5/3, subnormals, >3.4e38, NaN/Inf).
    var ops = try tune_ops.Ops.init(a, null);
    defer ops.deinit();
    var unscale_a = [_]f32{ 0x1p100, -3.5, 1.25 };
    try ops.unscaleSlices(&.{&unscale_a}, 0x1p140);
    try t.expectEqual(@as(f32, 0x1p-40), unscale_a[0]);
    var unscale_b = [_]f32{ 1.0, 2.0 };
    try ops.unscaleSlices(&.{&unscale_b}, std.math.inf(f64));
    try t.expect(std.math.isNan(unscale_b[0]) and std.math.isNan(unscale_b[1]));

    const special_xs = [_]f32{
        5.0,
        1.0,
        -7.0,
        0.0,
        -0.0,
        0x1p100,
        0x1p127,
        0x1p-126,
        0x1p-130,
        0x1p-149,
        -0x1p-148,
        std.math.inf(f32),
        -std.math.inf(f32),
        std.math.nan(f32),
    };
    const special_denoms = [_]f64{
        3.0,
        -3.0,
        7.0,
        11.0,
        49.0,
        8192.0,
        12345.6789012345,
        0x1p140,
        3.0 * 0x1p140,
        7.0 * 0x1p20,
        -0x1p-140,
        3.0 * 0x1p-40,
        0x1p-1050, // subnormal f64 divisor
        0.0,
        std.math.inf(f64),
        std.math.nan(f64),
    };
    // Exact 53-bit significand tie counterexamples where a 48-bit (m_hi, m_lo) split collapses.
    const d1: f64 = 1.25 * (1.0 - 0x1p-24 + 0x1p-48) - 0x1p-51;
    const d2: f64 = 1.25 * (1.0 - 0x1p-24 + 0x1p-48) + 0x1p-51;
    try t.expectEqual(@as(u32, 0x3f80_0001), @as(u32, @bitCast(tune_ops.Ops.unscaleElemF32(1.25, tune_ops.Ops.decomposeUnscaleDivisor(d1)))));
    try t.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(tune_ops.Ops.unscaleElemF32(1.25, tune_ops.Ops.decomposeUnscaleDivisor(d2)))));
    // Single-rounded exact RNE f32(x / d) contract (no intermediate f64 double-rounding):
    // both CPU unscaleSlices and unscaleElemF32 agree bit-for-bit on double-rounding counterexamples.
    {
        var dr_a = [_]f32{1.25};
        try ops.unscaleSlices(&.{&dr_a}, 0x1.3ffffc40000b4p+0);
        try t.expectEqual(@as(u32, 0x3f80_0001), @as(u32, @bitCast(dr_a[0])));
        try t.expectEqual(@as(u32, @bitCast(dr_a[0])), @as(u32, @bitCast(tune_ops.Ops.unscaleElemF32(1.25, tune_ops.Ops.decomposeUnscaleDivisor(0x1.3ffffc40000b4p+0)))));
        var dr_b = [_]f32{0x1.2d3p+0};
        try ops.unscaleSlices(&.{&dr_b}, 0x1.2d30009698005p-128);
        try t.expectEqual(@as(u32, 0x7f7f_ffff), @as(u32, @bitCast(dr_b[0])));
        try t.expectEqual(@as(u32, @bitCast(dr_b[0])), @as(u32, @bitCast(tune_ops.Ops.unscaleElemF32(0x1.2d3p+0, tune_ops.Ops.decomposeUnscaleDivisor(0x1.2d30009698005p-128)))));
    }
    // Exact subnormal half-ULP boundary (q_exp = -150): exact tie rounds to 0, strictly above rounds to 2^-149.
    try t.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(tune_ops.Ops.unscaleElemF32(1.0, tune_ops.Ops.decomposeUnscaleDivisor(0x1p150)))));
    try t.expectEqual(@as(u32, 0x0000_0001), @as(u32, @bitCast(tune_ops.Ops.unscaleElemF32(1.0, tune_ops.Ops.decomposeUnscaleDivisor(0x1p150 * (1.0 - 0x1p-52))))));
    for (special_denoms) |denom| {
        const dc = tune_ops.Ops.decomposeUnscaleDivisor(denom);
        for (special_xs) |x| {
            const got = tune_ops.Ops.unscaleElemF32(x, dc);
            const want: f32 = if (!std.math.isFinite(denom) or denom == 0)
                std.math.nan(f32)
            else
                @floatCast(@as(f64, x) / denom);
            if (std.math.isNan(want)) {
                try t.expect(std.math.isNan(got));
            } else {
                try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
            }
        }
    }
    // 10,000 randomized (f32, f64) pairs spanning normal, subnormal, and wide-exponent regimes.
    var rng = std.Random.DefaultPrng.init(0x5eed_cafe);
    for (0..10_000) |_| {
        const exp_x: i32 = rng.random().intRangeAtMost(i32, -149, 126);
        const mant_x: f32 = 1.0 + rng.random().float(f32);
        const sx: f32 = if (rng.random().boolean()) -1.0 else 1.0;
        const x: f32 = std.math.ldexp(sx * mant_x, exp_x);
        const exp_d: i32 = rng.random().intRangeAtMost(i32, -160, 160);
        const mant_d: f64 = 1.0 + rng.random().float(f64);
        const sd: f64 = if (rng.random().boolean()) -1.0 else 1.0;
        const denom: f64 = std.math.ldexp(sd * mant_d, exp_d);
        const want: f32 = @floatCast(@as(f64, x) / denom);
        const got = tune_ops.Ops.unscaleElemF32(x, tune_ops.Ops.decomposeUnscaleDivisor(denom));
        try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
    }
}

test "tune_host: eigen-swa formula reference, extremes, uniform and zero/nonfinite v" {
    const t = std.testing;

    // 1. Exact hand-computed 2-element reference: v = [1.0, 1e-4] -> z = [+1.0, -1.0].
    {
        const theta_t = [_]f32{ 10.0, 20.0 };
        const ema = [_]f32{ 11.0, 22.0 };
        const v = [_]f32{ 1.0, 1e-4 };
        var out: [2]f32 = undefined;
        eigenSwaTensor(&theta_t, &ema, &v, &out);
        const sig_pos = 1.0 / (1.0 + @exp(@as(f64, -1.0)));
        const sig_neg = 1.0 / (1.0 + @exp(@as(f64, 1.0)));
        const lam0 = -0.2 + 1.2 * sig_pos;
        const lam1 = -0.2 + 1.2 * sig_neg;
        try t.expectApproxEqAbs(@as(f32, @floatCast(10.0 + lam0 * 1.0)), out[0], 1e-5);
        try t.expectApproxEqAbs(@as(f32, @floatCast(20.0 + lam1 * 2.0)), out[1], 1e-5);
    }

    // 2. High-v outlier snaps toward ema (lambda -> 1.0); low-v outlier extrapolates past theta_T (lambda -> -0.2).
    {
        var theta_t: [16]f32 = @splat(0.0);
        var ema: [16]f32 = @splat(1.0);
        var v_high_outlier: [16]f32 = @splat(1e-12);
        v_high_outlier[0] = 1.0;
        var out_hi: [16]f32 = undefined;
        eigenSwaTensor(&theta_t, &ema, &v_high_outlier, &out_hi);
        // z[0] = sqrt(15) ≈ 3.873 -> sigmoid ≈ 0.9796 -> lambda ≈ 0.9755 -> snaps tightly to ema (1.0).
        try t.expect(out_hi[0] > 0.95 and out_hi[0] <= 1.0);

        var v_low_outlier: [16]f32 = @splat(1.0);
        v_low_outlier[0] = 1e-12;
        var out_lo: [16]f32 = undefined;
        eigenSwaTensor(&theta_t, &ema, &v_low_outlier, &out_lo);
        // z[0] = -sqrt(15) ≈ -3.873 -> sigmoid ≈ 0.0204 -> lambda ≈ -0.1755 -> extrapolates past theta_T (0.0).
        try t.expect(out_lo[0] < -0.15 and out_lo[0] >= -0.2);
    }

    // 3. Uniform v and all-zero / tiny v give exact z = 0, lambda = 0.4, with zero NaN/Inf.
    for ([_][4]f32{
        .{ 0.25, 0.25, 0.25, 0.25 },
        .{ 0.0, 0.0, 0.0, 0.0 },
        .{ 1e-35, 1e-35, 1e-35, 1e-35 },
    }) |v_unif| {
        const theta_t = [_]f32{ 1.0, -2.0, 3.5, 0.0 };
        const ema = [_]f32{ 2.0, 0.0, 1.5, 10.0 };
        var out: [4]f32 = undefined;
        eigenSwaTensor(&theta_t, &ema, &v_unif, &out);
        for (theta_t, ema, out) |tv, ev, got| {
            const want: f32 = tv + 0.4 * (ev - tv);
            try t.expect(std.math.isFinite(got));
            try t.expectApproxEqAbs(want, got, 1e-6);
        }
    }

    // 4. Non-finite / negative / mixed edge-case v never produces NaN/Inf.
    {
        const theta_t = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
        const ema = [_]f32{ 1.5, 2.5, 3.5, 4.5, 5.5, 6.5 };
        const v_bad = [_]f32{ 0.0, -1.0, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), 1e-40 };
        var out: [6]f32 = undefined;
        eigenSwaTensor(&theta_t, &ema, &v_bad, &out);
        for (out) |val| try t.expect(std.math.isFinite(val));
    }

    // 5. Empty slice is a safe no-op.
    var empty: [0]f32 = .{};
    eigenSwaTensor(&empty, &empty, &empty, &empty);
}

test "tune_host: eigen-swa EMA schedule, zero cold-start bias, and state.safetensors resume round-trip" {
    const t = std.testing;
    const a = t.allocator;

    // Schedule boundaries & decay scaling.
    try t.expectEqual(@as(u64, 1), emaStartStep(1));
    try t.expectEqual(@as(u64, 1), emaStartStep(4));
    try t.expectEqual(@as(u64, 4), emaStartStep(5));
    try t.expectEqual(@as(u64, 7), emaStartStep(8));
    try t.expectEqual(@as(u64, 76), emaStartStep(100));
    try t.expectApproxEqAbs(@as(f32, @floatCast(@exp(-1.0 / 4.0))), emaBeta(4), 1e-6);
    try t.expectApproxEqAbs(@as(f32, @floatCast(@exp(-1.0 / 15.0))), emaBeta(100), 1e-6);
    try t.expectApproxEqAbs(@as(f32, @floatCast(@exp(-1.0 / 120.0))), emaBeta(1000), 1e-6);

    const specs = [_]types.ParamSpec{
        .{ .unit_idx = 0, .key = "w", .tensor_name = "w", .group = .experts, .kind = .rel_f32, .shape = .{ 3, 0, 0, 0 }, .ndim = 1, .numel = 3 },
    };

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);
    const plain_path = try std.fs.path.join(a, &.{ root, "plain.safetensors" });
    defer a.free(plain_path);
    const eigen_path = try std.fs.path.join(a, &.{ root, "eigen.safetensors" });
    defer a.free(eigen_path);

    // Default optimizer (eigen_swa == false) allocates no EMA and writes exactly 3*N tensors without eigen_swa metadata.
    var opt_plain = try Optimizer.init(a, &specs, 0);
    defer opt_plain.deinit();
    try t.expect(opt_plain.ema == null);
    var p_vals = [_]f32{ 1.0, 2.0, 3.0 };
    var params = [_]types.ParamBuf{.{ .data = &p_vals }};
    try opt_plain.saveState(t.io, plain_path, &params, 0, 1, 0.5);
    {
        const raw = try tmp.dir.readFileAlloc(t.io, "plain.safetensors", a, .limited(64 << 10));
        defer a.free(raw);
        var parsed = try @import("../core/safetensors.zig").parse(a, raw);
        defer parsed.deinit(a);
        try t.expectEqual(@as(usize, 3), parsed.tensors.count());
        try t.expect(parsed.metadata.get("eigen_swa") == null);
        try t.expect(parsed.metadata.get("ema_steps") == null);
    }

    // Enabled optimizer tracks trailing EMA, persists 4*N tensors, and resumes bit-identically.
    var opt_cont = try Optimizer.initWithOptions(a, &specs, 0, null, true);
    defer opt_cont.deinit();
    var opt_res = try Optimizer.initWithOptions(a, &specs, 0, null, true);
    defer opt_res.deinit();
    try t.expect(opt_cont.ema != null);

    // Steps 1..6 of 8 are before emaStartStep(8) == 7: EMA stays inactive.
    for (1..7) |step| {
        p_vals = .{ @floatFromInt(step), @floatFromInt(step * 2), @floatFromInt(step * 3) };
        opt_cont.updateEma(&params, step, 8);
        try t.expectEqual(@as(u32, 0), opt_cont.ema_steps);
    }
    // Step 7 initializes EMA directly to current params (zero cold-start bias).
    p_vals = .{ 10.0, -4.0, 0.5 };
    opt_cont.v[0].data[0] = 1.0;
    opt_cont.v[0].data[1] = 1e-2;
    opt_cont.v[0].data[2] = 1e-4;
    opt_cont.updateEma(&params, 7, 8);
    try t.expectEqual(@as(u32, 1), opt_cont.ema_steps);
    try t.expectEqualSlices(f32, &p_vals, opt_cont.ema.?[0].data);

    // Save checkpoint at step 7 and verify cross-mode rejection.
    try opt_cont.saveState(t.io, eigen_path, &params, 0, 7, 0.25);
    {
        const raw = try tmp.dir.readFileAlloc(t.io, "eigen.safetensors", a, .limited(64 << 10));
        defer a.free(raw);
        var parsed = try @import("../core/safetensors.zig").parse(a, raw);
        defer parsed.deinit(a);
        try t.expectEqual(@as(usize, 4), parsed.tensors.count());
        try t.expectEqualStrings("1", parsed.metadata.get("eigen_swa").?);
        try t.expectEqualStrings("1", parsed.metadata.get("ema_steps").?);
    }
    try expectError(error.InvalidState, opt_plain.loadState(t.io, eigen_path, &params, null));
    try expectError(error.InvalidState, opt_res.loadState(t.io, plain_path, &params, null));

    // Resume into opt_res, advance step 8 on both, and verify bit-exact parity.
    var p_res_vals = [_]f32{ -99.0, -99.0, -99.0 };
    var p_res = [_]types.ParamBuf{.{ .data = &p_res_vals }};
    _ = try opt_res.loadState(t.io, eigen_path, &p_res, null);
    try t.expectEqual(@as(u32, 1), opt_res.ema_steps);
    try t.expectEqualSlices(f32, opt_cont.ema.?[0].data, opt_res.ema.?[0].data);

    p_vals = .{ 12.0, -2.0, 2.5 };
    p_res_vals = p_vals;
    opt_cont.updateEma(&params, 8, 8);
    opt_res.updateEma(&p_res, 8, 8);
    try t.expectEqual(@as(u32, 2), opt_cont.ema_steps);
    try t.expectEqual(@as(u32, 2), opt_res.ema_steps);
    try t.expectEqualSlices(f32, opt_cont.ema.?[0].data, opt_res.ema.?[0].data);

    var out_cont_vals = [_]f32{ 0, 0, 0 };
    var out_res_vals = [_]f32{ 0, 0, 0 };
    var out_cont = [_]types.ParamBuf{.{ .data = &out_cont_vals }};
    var out_res = [_]types.ParamBuf{.{ .data = &out_res_vals }};
    try opt_cont.computeEigenSwa(&params, &out_cont);
    try opt_res.computeEigenSwa(&p_res, &out_res);
    try t.expectEqualSlices(f32, &out_cont_vals, &out_res_vals);
}
