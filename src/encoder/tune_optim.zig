//! Multi-group Adam/AdamW, LR schedules, Bayes soft coverage, and checkpoint state I/O.
//! Owned exclusively by Slice 1 (`tune-core-io-dp-optim`).
const std = @import("std");
const pack = @import("pack.zig");
const types = @import("tune_types.zig");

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

    pub fn init(a: std.mem.Allocator, specs: []const types.ParamSpec, weight_decay: f32) !Optimizer {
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
        return .{ .allocator = a, .skipped = try a.alloc(bool, specs.len), .specs = specs, .m = m, .v = v, .weight_decay = weight_decay };
    }

    pub fn deinit(self: *Optimizer) void {
        self.allocator.free(self.skipped);
        types.freeParamBufs(self.allocator, self.m);
        types.freeParamBufs(self.allocator, self.v);
    }

    const Update = struct { x: f32, m: f32, v: f32 };

    fn update(self: *const Optimizer, x: f32, g: f32, m: f32, v: f32, lr: f32) Update {
        const first = self.beta1 * m + (1 - self.beta1) * g;
        const second = self.beta2 * v + (1 - self.beta2) * g * g;
        return .{ .m = first, .v = second, .x = x * (1 - lr * self.weight_decay) - lr * first / (@sqrt(second) + self.eps) };
    }

    pub fn applyStep(
        self: *Optimizer,
        params: []types.ParamBuf,
        grads: []const types.ParamBuf,
        cfg: *const types.TuneConfig,
        lr_mult: f32,
    ) StepOutcome {
        @memset(self.skipped, false);
        var result = StepOutcome{ .applied = false, .nonfinite_units = 0 };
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
        return self.saveCheckpoint(io, path, params, .{ .epoch = epoch, .step = step, .updates = step, .best = best_kl, .target = 1 });
    }

    pub fn saveCheckpoint(self: *const Optimizer, io: std.Io, path: []const u8, params: []const types.ParamBuf, persisted: Progress) !void {
        const a = self.allocator;
        var b = pack.ShardBuilder.init(a);
        defer b.deinit();
        if (params.len != self.specs.len) return error.InvalidState;
        for (self.specs, params, self.m, self.v) |*spec, p, m, v| {
            if (p.data.len != spec.numel) return error.InvalidState;
            for ([_][]const u8{ "p", "m", "v" }, [_]types.ParamBuf{ p, m, v }) |field, buf| {
                const name = try self.stateName(spec.*, field);
                defer a.free(name);
                try b.add(name, "F32", try stateShape(spec), std.mem.sliceAsBytes(buf.data));
            }
        }
        try persisted.flush(io, path, &b, null);
    }

    pub fn loadState(self: *Optimizer, io: std.Io, path: []const u8, params: []types.ParamBuf) !struct { epoch: u32, step: u32, best_kl: f64, progress: ?Progress } {
        const a = self.allocator;
        const f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        const raw = try a.alloc(u8, (try f.stat(io)).size);
        defer a.free(raw);
        try pack.readAllChunked(f, io, raw, 0, pack.read_chunk);
        var parsed = try @import("safetensors.zig").parse(a, raw);
        defer parsed.deinit(a);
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
    try t.expectError(error.InvalidState, opt.loadState(t.io, path, &params));
    try t.expectEqualSlices(f32, &current, &vals);
    specs[2].key = "y";
    const meta = try opt.loadState(t.io, path, &params);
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
