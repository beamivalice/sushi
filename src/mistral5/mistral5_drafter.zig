//! Generator-level rounds. The shared verifier owns sampling, grammar, EOS and budget decisions.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const sampler = @import("../sampler.zig");
const dr = @import("../drafter_round.zig");
const mtp = @import("mistral5_mtp.zig");
const model = @import("mistral5_model.zig");
const Trunk = trunk.Trunk;
const Ctx = trunk.ForwardCtx;

pub const Hooks = struct {
    pub const Draft = mtp.Draft;
    pub const row_grammar = @import("../text/row_grammar.zig");
    pub const max_verify_rows: u8 = mtp.max_rows;
    pub const copy_narrow: usize = mtp.depth;
    pub const meter_env: [:0]const u8 = "SUSHI_MISTRAL5_MTP_STAGE_TIMES";
    pub const meter_tag: []const u8 = "[m5-mtp-stage]";
    pub const diag_env = mtp.diag_env;
    pub const stageBlock = mtp.stageBlock;

    pub fn widthExactFor(is_pair1: bool, has_g17: bool) bool {
        return !(is_pair1 and has_g17);
    }

    // FAST6-G1, FAST8 and ragged MXFP4 keep the same per-row dot order through eight rows.
    // On G17, PAIR1 uses FP32 decode for m == 1 and INT8 NAX for m >= 2, so multi-row
    // verification does not share identical arithmetic with single-row decode.
    pub fn widthExact(xfm: *Trunk) bool {
        const is_pair1 = if (model.of(xfm)) |m| @import("mistral5_bill.zig").isPair1(&m.config) else |_| false;
        return widthExactFor(is_pair1, @import("sushi_device").current().has(.matrix_g17));
    }

    pub fn copyArm(xfm: *Trunk) ?dr.CopyArm {
        if (!widthExact(xfm)) return null;
        return .{ .exact_rows = max_verify_rows, .block = mtp.depth };
    }
    pub fn drafterWindow(xfm: *Trunk) usize {
        return if (model.of(xfm)) |m| m.config.max_pos else |_| dr.default_drafter_window;
    }
    pub fn vocab(xfm: *Trunk) usize {
        return xfm.config.vocab_size;
    }
    pub fn verdictStream(_: *Trunk, s: api.Stream) api.Stream {
        return s;
    }

    pub fn hasHandover(xfm: *Trunk, ctx: *Ctx) bool {
        const m = model.of(xfm) catch return false;
        return m.request(ctx).hidden.ctx != null;
    }

    pub fn draft(xfm: *Trunk, ctx: *Ctx, t1: u32) !Draft {
        return draftMeasured(xfm, ctx, t1, null, null);
    }

    pub const stochasticDraftEnabled = mtp.stochasticDraftEnabled;

    pub fn draftMeasured(xfm: *Trunk, ctx: *Ctx, t1: u32, limit: ?u32, meter: ?*dr.RoundMeter) !Draft {
        const m = try model.of(xfm);
        const r = m.request(ctx);
        if (r.cache.pos != ctx.cache.step or r.verify != null) return error.Mistral5CachePositionMismatch;
        const scope = api.enter(m.s);
        defer scope.end();
        const prev_pp = @import("../mlx.zig").engine.setPassPhase(.{ .kind = .mtp_draft, .active_slots = 1, .total_rows = 1 });
        defer _ = @import("../mlx.zig").engine.setPassPhase(prev_pp);
        const block = try mtp.draft(m, r, t1, limit orelse mtp.depth);
        if (meter) |timer| timer.mark(.stage);
        return block;
    }

    pub fn draftMeasuredSampled(
        xfm: *Trunk,
        ctx: *Ctx,
        t1: u32,
        limit: ?u32,
        sampling: sampler.SamplingParams,
        round_root: u64,
        draw_base: u64,
        meter: ?*dr.RoundMeter,
    ) !Draft {
        const m = try model.of(xfm);
        const r = m.request(ctx);
        if (r.cache.pos != ctx.cache.step or r.verify != null) return error.Mistral5CachePositionMismatch;
        const scope = api.enter(m.s);
        defer scope.end();
        const prev_pp = @import("../mlx.zig").engine.setPassPhase(.{ .kind = .mtp_draft, .active_slots = 1, .total_rows = 1 });
        defer _ = @import("../mlx.zig").engine.setPassPhase(prev_pp);
        const block = try mtp.draftSampled(m, r, t1, limit orelse mtp.depth, sampling, round_root, draw_base);
        if (meter) |timer| timer.mark(.stage);
        return block;
    }

    pub fn setPlainKeepHidden(xfm: *Trunk, keep: bool) bool {
        const m = model.of(xfm) catch return true;
        const prev = m.plain_keep_hidden;
        m.plain_keep_hidden = keep;
        return prev;
    }

    pub fn verifyPlain(xfm: *Trunk, ctx: *Ctx, id: u32) !api.Arr {
        const m = try model.of(xfm);
        const r = m.request(ctx);
        if (r.cache.pos != ctx.cache.step) return error.Mistral5CachePositionMismatch;
        const scope = api.enter(m.s);
        defer scope.end();
        const prev_pp = @import("../mlx.zig").engine.setPassPhase(.{ .kind = .decode, .active_slots = 1, .total_rows = 1 });
        defer _ = @import("../mlx.zig").engine.setPassPhase(prev_pp);
        const logits = if (m.greedyVerifyEligible(ctx, xfm.suppress_mask != null, 1))
            try m.verifyPlainGreedy(r, id, xfm.suppress_mask)
        else
            try m.verifyPlain(r, id);
        ctx.cache.step = r.cache.pos;
        return logits;
    }

    pub fn verify(xfm: *Trunk, ctx: *Ctx, ids: []const u32) !api.Arr {
        const m = try model.of(xfm);
        const r = m.request(ctx);
        if (r.cache.pos != ctx.cache.step) return error.Mistral5CachePositionMismatch;
        const scope = api.enter(m.s);
        defer scope.end();
        const v_rows: u16 = @intCast(@min(ids.len, std.math.maxInt(u16)));
        const prev_pp = @import("../mlx.zig").engine.setPassPhase(.{ .kind = .mtp_verify, .active_slots = 1, .total_rows = v_rows, .verify_rows = v_rows });
        defer _ = @import("../mlx.zig").engine.setPassPhase(prev_pp);
        try r.beginVerify(ids);
        errdefer r.abortVerify();
        const logits = if (m.greedyVerifyEligible(ctx, xfm.suppress_mask != null, ids.len))
            try m.forwardVerifyGreedy(r, ids, xfm.suppress_mask)
        else
            try m.forward(r, ids, null, .all);
        ctx.cache.step = r.cache.pos;
        return logits;
    }

    pub fn abort(xfm: *Trunk, ctx: *Ctx) void {
        const m = model.of(xfm) catch return;
        const r = m.request(ctx);
        const scope = api.enter(m.s);
        defer scope.end();
        r.abortVerify();
        ctx.cache.step = r.cache.pos;
    }

    pub fn finish(xfm: *Trunk, ctx: *Ctx, accepted: usize) !void {
        const m = try model.of(xfm);
        const r = m.request(ctx);
        const scope = api.enter(m.s);
        defer scope.end();
        try m.finishVerify(r, accepted);
        ctx.cache.step = r.cache.pos;
    }

    pub fn sampledDraws(params: sampler.SamplingParams, logits: api.Arr, rows: usize, s: api.Stream) !api.Arr {
        const scope = api.enter(s);
        defer scope.end();
        if (!scope.own or rows == 0 or rows > max_verify_rows) return error.SpecDecodeUnsupported;
        var masked = api.none;
        defer api.free(masked);
        if (params.suppress_mask) |mask| try sampler.applySuppressMask(&masked, logits, mask, s);
        const flat = try @import("../spec_types.zig").verifyRows2d(if (params.suppress_mask != null) masked else logits, @intCast(rows - 1), s);
        defer api.free(flat);
        return sampler.engineDraws(flat, params, s);
    }
};

pub fn beginGroupVerify(xfm: *Trunk, ctx: *Ctx, ids: []const u32) !void {
    const m = try model.of(xfm);
    const r = m.request(ctx);
    if (r.cache.pos != ctx.cache.step) return error.Mistral5CachePositionMismatch;
    const scope = api.enter(m.s);
    defer scope.end();
    try r.beginVerify(ids);
}

pub const finishGroupVerify = Hooks.finish;
pub const abortGroupVerify = Hooks.abort;

pub const rounds = dr.Rounds(Hooks);
pub const nextDrafterRound = rounds.nextDrafterRound;
pub const drafterResumeAfterForced = rounds.drafterResumeAfterForced;

test "mistral5 greedy verification keeps adaptive widths through eight rows" {
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    const exact = Hooks.widthExact(&xfm);
    try std.testing.expectEqual(8, Hooks.max_verify_rows);
    try std.testing.expectEqual(null, rounds.drafterFixedRows(.{ .temperature = 0 }, .{
        .min_rows = 1,
        .max_rows = Hooks.max_verify_rows,
    }, false, exact));
    try std.testing.expect(!Hooks.widthExactFor(true, true));
    try std.testing.expect(Hooks.widthExactFor(true, false));
    try std.testing.expect(Hooks.widthExactFor(false, true));
}

test "mistral5 copy arm and stage meter follow the verify contract" {
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    const arm = Hooks.copyArm(&xfm) orelse return error.MissingCopyArm;
    try std.testing.expectEqual(mtp.max_rows, arm.exact_rows);
    try std.testing.expectEqual(mtp.depth, arm.block);
    try std.testing.expectEqual(mtp.depth, Hooks.copy_narrow);
    var m: model.Model = undefined;
    m.config = std.mem.zeroes(@TypeOf(m.config));
    m.config.pack = .{ .expert_format = .pair1 };
    xfm.arch_state.mistral5.model = &m;
    if (@import("sushi_device").current().has(.matrix_g17)) {
        try std.testing.expect(!Hooks.widthExact(&xfm));
        try std.testing.expectEqual(@as(?dr.CopyArm, null), Hooks.copyArm(&xfm));
    } else {
        try std.testing.expect(Hooks.widthExact(&xfm));
    }
    const cfg = rounds.meterConfig();
    try std.testing.expectEqualStrings("SUSHI_MISTRAL5_MTP_STAGE_TIMES", cfg.stage_env.?);
    try std.testing.expectEqualStrings("[m5-mtp-stage]", cfg.stage_tag);
}

test "mistral5 drafter window uses the loaded context limit" {
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    try std.testing.expectEqual(dr.default_drafter_window, Hooks.drafterWindow(&xfm));
    var m: model.Model = undefined;
    m.config = std.mem.zeroes(@TypeOf(m.config));
    m.config.max_pos = 8192;
    xfm.arch_state.mistral5.model = &m;
    try std.testing.expectEqual(8192, Hooks.drafterWindow(&xfm));
}
