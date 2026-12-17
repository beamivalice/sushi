//! Multi-group Adam/AdamW, LR schedules, Bayes soft coverage, and checkpoint state I/O.
//! Owned exclusively by Slice 1 (`tune-core-io-dp-optim`).
const std = @import("std");
const types = @import("tune_types.zig");

pub fn lrScale(schedule: types.LrSchedule, step: u32, total_steps: u32) f32 {
    if (schedule == .constant or total_steps <= 1) return 1.0;
    const s = @min(step, total_steps - 1);
    const t = @as(f64, @floatFromInt(s)) / @as(f64, @floatFromInt(total_steps - 1));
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
            @memset(m[i].data, 0);
            v[i] = .{ .data = try a.alloc(f32, s.numel) };
            @memset(v[i].data, 0);
            done = i + 1;
        }
        return .{ .allocator = a, .specs = specs, .m = m, .v = v, .weight_decay = weight_decay };
    }

    pub fn deinit(self: *Optimizer) void {
        types.freeParamBufs(self.allocator, self.m);
        types.freeParamBufs(self.allocator, self.v);
    }

    pub fn applyStep(
        self: *Optimizer,
        params: []types.ParamBuf,
        grads: []const types.ParamBuf,
        cfg: *const types.TuneConfig,
        lr_mult: f32,
    ) StepOutcome {
        _ = self;
        _ = params;
        _ = grads;
        _ = cfg;
        _ = lr_mult;
        return .{ .applied = false, .nonfinite_units = 0 };
    }

    pub fn saveState(self: *const Optimizer, io: std.Io, path: []const u8, params: []const types.ParamBuf, epoch: u32, step: u32, best_kl: f64) !void {
        _ = self;
        _ = io;
        _ = path;
        _ = params;
        _ = epoch;
        _ = step;
        _ = best_kl;
        return error.NotImplemented;
    }

    pub fn loadState(self: *Optimizer, io: std.Io, path: []const u8, params: []types.ParamBuf) !struct { epoch: u32, step: u32, best_kl: f64 } {
        _ = self;
        _ = io;
        _ = path;
        _ = params;
        return error.NotImplemented;
    }
};
