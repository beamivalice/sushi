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

    pub fn flush(p: Progress, io: std.Io, path: []const u8, b: *pack.ShardBuilder, run_hash: ?[]const u8) !void {
        const dir = try std.Io.Dir.cwd().openDir(io, std.fs.path.dirname(path) orelse ".", .{});
        defer dir.close(io);
        var e: [16]u8 = undefined;
        var s: [16]u8 = undefined;
        var k: [48]u8 = undefined;
        const progress = try std.json.Stringify.valueAlloc(b.allocator, p, .{});
        defer b.allocator.free(progress);
        const metadata = [_][2][]const u8{
            .{ "progress", progress },
            .{ "epoch", try std.fmt.bufPrint(&e, "{d}", .{p.epoch}) },
            .{ "step", try std.fmt.bufPrint(&s, "{d}", .{p.step}) },
            .{ "best_kl", try std.fmt.bufPrint(&k, "{e}", .{p.best}) },
            .{ "tune_patches", run_hash orelse "" },
        };
        try b.flush(io, dir, std.fs.path.basename(path), metadata[0 .. metadata.len - @as(usize, @intFromBool(run_hash == null))]);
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
        return initWithOps(a, specs, weight_decay, null);
    }

    pub fn initWithOps(a: std.mem.Allocator, specs: []const types.ParamSpec, weight_decay: f32, ops: ?*tune_ops.Ops) !Optimizer {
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
        if (self.unit_map.len > 0) self.allocator.free(self.unit_map);
        if (self.descs.len > 0) self.allocator.free(self.descs);
        if (self.desc_spec_idx.len > 0) self.allocator.free(self.desc_spec_idx);
        if (self.unit_bad.len > 0) self.allocator.free(self.unit_bad);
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
        return self.saveCheckpoint(io, path, params, .{ .epoch = epoch, .step = step, .updates = step, .best = best_kl, .target = 1 }, null);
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
        const progress_json = try std.json.Stringify.valueAlloc(a, persisted, .{});
        defer a.free(progress_json);
        const metadata = [_][2][]const u8{
            .{ "progress", progress_json },
            .{ "epoch", try std.fmt.bufPrint(&e_buf, "{d}", .{persisted.epoch}) },
            .{ "step", try std.fmt.bufPrint(&s_buf, "{d}", .{persisted.step}) },
            .{ "best_kl", try std.fmt.bufPrint(&k_buf, "{e}", .{persisted.best}) },
            .{ "tune_run", run_hash orelse "" },
        };
        const meta_slice = metadata[0 .. metadata.len - @as(usize, @intFromBool(run_hash == null))];
        try head.appendSlice(a, "{\"__metadata__\":{");
        for (meta_slice, 0..) |pair, mi| {
            try head.print(a, "{s}{f}:{f}", .{ if (mi == 0) "" else ",", std.json.fmt(pair[0], .{}), std.json.fmt(pair[1], .{}) });
        }
        try head.append(a, '}');

        var payload_offset: usize = 0;
        for (self.specs, params, self.m, self.v) |*spec, p, m, v| {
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
            for (params, self.m, self.v) |p, m, v| {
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
        if (params.len != self.specs.len or parsed.tensors.count() != params.len * 3) return error.InvalidState;
        // Validate the complete checkpoint before changing live state.
        const copies = try a.alloc(struct { dst: []u8, src: []const u8 }, params.len * 3);
        defer a.free(copies);
        var i: usize = 0;
        for (self.specs, params, self.m, self.v) |*spec, p, m, v| {
            if (p.data.len != spec.numel) return error.InvalidState;
            for ([_][]const u8{ "p", "m", "v" }, [_]types.ParamBuf{ p, m, v }) |field, buf| {
                const name = try self.stateName(spec.*, field);
                defer a.free(name);
                const view = parsed.tensors.get(name) orelse return error.InvalidState;
                const dst = std.mem.sliceAsBytes(buf.data);
                if (!std.mem.eql(u8, view.dtype, "F32") or !std.mem.eql(usize, view.shape, try stateShape(spec)) or view.bytes.len != dst.len) return error.InvalidState;
                copies[i] = .{ .dst = dst, .src = view.bytes };
                i += 1;
            }
        }
        for (copies) |c| @memcpy(c.dst, c.src);
        self.steps = if (progress) |p| p.updates else step;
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
