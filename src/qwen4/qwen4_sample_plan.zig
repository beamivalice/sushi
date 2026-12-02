//! Qwen4's samples on the arena (D97 everywhere), backed by `sample_arena`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const sample_arena = plan.sample_arena;
const sampler = @import("../sampler.zig");
const mtp_mod = @import("../mtp.zig");
const trunk_mod = @import("../trunk.zig");
const qwen4_plan = @import("qwen4_plan_exec.zig");

const Trunk = trunk_mod.Trunk;
const Plans = qwen4_plan.Plans;
const Mix = sampler.Mix;
const Arr = mlx.mlx_array;

pub const token_slots = sample_arena.token_slots;
pub const Masks = sample_arena.Masks;
pub const State = sample_arena.State;

const token_cfg: sample_arena.TokenConfig = .{
    .probe_grammar_off = false,
    .flat_logits = true,
    .settle_bf16 = true,
    .log_tag = "[qwen4-plan]",
};

pub fn begin(xfm: *Trunk, mix: Mix) !bool {
    const p = xfm.arch_state.qwen4.plans orelse return false;
    return sample_arena.begin(&p.sample, &p.host, xfm.s, mix);
}

pub fn end(xfm: *Trunk) !void {
    try sample_arena.end(&xfm.arch_state.qwen4.plans.?.sample);
}

pub fn fail(xfm: *Trunk) void {
    sample_arena.fail(&xfm.arch_state.qwen4.plans.?.sample);
}

pub fn token(xfm: *Trunk, lazy: Arr) !Arr {
    const p = xfm.arch_state.qwen4.plans.?;
    return sample_arena.token(&p.sample, xfm.s, lazy) catch |e| switch (e) {
        error.SampleTokenBlocksHeld => return error.Qwen4SampleTokensHeld,
        else => return e,
    };
}

pub fn forced(xfm: *Trunk, id: u32) !?Arr {
    const p = xfm.arch_state.qwen4.plans orelse return null;
    return sample_arena.forced(&p.sample, xfm.s, id) catch |e| switch (e) {
        error.SampleTokenBlocksHeld => return error.Qwen4SampleTokensHeld,
        else => return e,
    };
}

const Inputs = sample_arena.Inputs(0);

const Drawn = union(enum) {
    step: Arr,
    sync: sampler.SampleResult,

    pub fn deinit(d: Drawn) void {
        switch (d) {
            .step => |a| _ = mlx.mlx_array_free(a),
            .sync => {},
        }
    }
};

fn draw(xfm: *Trunk, st: *State, in: *const Inputs, mix: Mix) !Drawn {
    const s = xfm.s;
    switch (mix.entry) {
        .step, .verdict => {
            var sl_logits = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sl_logits);
            var target_logits = in.logits;
            if (mix.rows > 1) {
                const vocab: c_int = @intCast(xfm.config.vocab_size);
                try mlx.check(mlx.mlx_slice(&sl_logits, in.logits, &[_]c_int{ 0, mix.rows - 1, 0 }, 3, &[_]c_int{ 1, mix.rows, vocab }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                target_logits = sl_logits;
            }
            const step: sampler.Step = .{
                .logits = target_logits,
                .sampling = in.sampling,
                .generated = in.generated,
                .grammar = if (in.masks) |b| b[0..@as(usize, xfm.config.vocab_size)] else null,
            };
            return .{ .step = sample_arena.kept(st, s, try sampler.sampleStep(std.heap.page_allocator, step, s)) catch |e| switch (e) {
                error.SampleTokenBlocksHeld => return error.Qwen4SampleTokensHeld,
                else => return e,
            } };
        },
        .sync => {
            return .{ .sync = try sampler.sampleToken(in.logits, in.sampling, in.generated, s) };
        },
    }
}

pub fn makeTokens(xfm: *Trunk, st: *State) !void {
    try sample_arena.makeTokens(st, xfm.s);
}

/// Initializes sample state (logits blocks, f32+bf16 sampler draw kernels, fixed token ring) without dry probes
/// when a verified cached plan envelope supplies `p.narrow`.
pub fn initCached(xfm: *Trunk, p: *Plans, masks: Masks) !void {
    const rows_max: u8 = if (xfm.arch_state.qwen4.mtp != null) @intCast(@min(mtp_mod.MAX_DEPTH + 1, 17)) else 0;
    if (p.verify_logits_fixed[0] == null) try p.makeLogitsBlocks(xfm);
    try sample_arena.initState(token_cfg, &p.sample, xfm.config.vocab_size, xfm.s, masks, rows_max);
}

/// Measures worst-case D97 sample demand and folds it into `p.narrow`.
pub fn record(xfm: *Trunk, p: *Plans, masks: Masks) !void {
    const rows_max: u8 = if (xfm.arch_state.qwen4.mtp != null) @intCast(@min(mtp_mod.MAX_DEPTH + 1, 17)) else 0;
    if (p.verify_logits_fixed[0] == null) try p.makeLogitsBlocks(xfm);
    try sample_arena.recordEnvelopes(
        0,
        token_cfg,
        &p.sample,
        &p.narrow,
        p.alignment,
        p.guard,
        p.verify_logits_fixed[0].?,
        xfm.config.vocab_size,
        xfm.s,
        p.gpa,
        masks,
        rows_max,
        xfm,
        draw,
    );
}
