//! Muse-Glimmer-1.5 DFlash-2 speculative drafter face (`SpecTraits` + `SpecRoundTraits`).
//! Uses `glimmer_forward_call.zig` C-ABI exclusively so `glimmer.o` never imports `glimmer_dflash2.zig`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const sampler = @import("../sampler.zig");
const drafter_rows = @import("../drafter_rows.zig");
const dr = @import("../drafter_round.zig");
const spec_kind = @import("../spec_kind.zig");
const types = @import("glimmer_types.zig");
const fwd_call = @import("glimmer_forward_call.zig");

const Trunk = trunk.Trunk;
const Ctx = trunk.ForwardCtx;

pub const kinds = [_]spec_kind.Kind{.dspark};
pub const head_kind: spec_kind.Kind = .dspark;
pub const uses_drafter_rounds = true;
pub const Head = *Trunk;
pub const max_rows: u8 = types.dflash2_max_rows;
pub const diag_env: [:0]const u8 = "SUSHI_GLIMMER_DFLASH2_ROWS";

pub fn headOf(xfm: *Trunk, mtp_enabled: bool, _: ?*anyopaque) ?Head {
    if (!mtp_enabled) return null;
    const m = fwd_call.of(xfm) catch return null;
    return if (fwd_call.modelHasDrafter(m)) xfm else null;
}

pub fn drafterDiag() drafter_rows.Diag {
    const raw = std.c.getenv(diag_env) orelse return .off;
    return drafter_rows.parseDiag(std.mem.span(raw), max_rows);
}

pub fn stageBlock(xfm: *const Trunk) u32 {
    if (fwd_call.of(xfm)) |m| {
        const bs = fwd_call.modelDrafterBlockSize(m);
        if (bs >= 2) return @min(bs - 1, @as(u32, types.dflash2_max_drafts));
    } else |_| {}
    return @intCast(types.dflash2_max_drafts);
}

const topStageBlock = stageBlock;

pub fn soloCostPriors(_: *const Trunk) ?drafter_rows.CostPriors {
    // M5 Max Muse-Glimmer-1.5-30B-INT4 resident priors: ~30 ms plain decode, flat ~0.55 ms/row verify,
    // ~4.0 ms DFlash-2 draft pass (prevents slow EMA climb from an underpriced 6.5 ms baseline).
    return .{ .plain_ms = 30.0, .step_ms = 0.55, .draft_ms = 4.0 };
}

/// Adaptive DFlash-2 draft depth from `SoloPolicy.draftLimit()`.
/// Gives `SoloPolicy` +3 drafts of headroom above the current ladder rung so easy/code prompts
/// climb rapidly to full `L=16` (`15` drafts) while hard reasoning / cold start stays at `6..8`
/// drafts (avoiding bidirectional 15-`[MASK]` attention dilution).
/// Preserves exact `limit` for `0`/`1` (end-of-generation `rem_tokens` clamps) and honors `cap`.
pub fn adaptiveDraftLimit(cap: u32, limit: ?u32) u32 {
    const lim = limit orelse return cap;
    if (lim <= 1) return @min(cap, lim);
    return @min(cap, @max(@as(u32, 6), lim +| 3));
}

pub const Hooks = struct {
    pub const Draft = types.Draft;
    pub const row_grammar = @import("../text_chat.zig").row_grammar;
    pub const max_verify_rows: u8 = max_rows;
    pub const copy_narrow: usize = types.dflash2_max_drafts;
    pub const meter_env: [:0]const u8 = "SUSHI_GLIMMER_DFLASH2_STAGE_TIMES";
    pub const meter_tag: []const u8 = "[glimmer-dflash2]";
    pub const diag_env: [:0]const u8 = "SUSHI_GLIMMER_DFLASH2_ROWS";
    pub const stageBlock = topStageBlock;

    pub fn widthExact(_: *Trunk) bool {
        return true;
    }

    pub fn copyArm(xfm: *Trunk) ?dr.CopyArm {
        return .{ .exact_rows = max_rows, .block = topStageBlock(xfm) };
    }

    pub fn drafterWindow(xfm: *Trunk) usize {
        if (fwd_call.of(xfm)) |m| return fwd_call.modelDrafterWindow(m) else |_| return 2048;
    }

    pub fn vocab(xfm: *Trunk) usize {
        return xfm.config.vocab_size;
    }

    pub fn verdictStream(_: *Trunk, s: api.Stream) api.Stream {
        return s;
    }

    pub fn draft(xfm: *Trunk, ctx: *Ctx, t1: u32) !Draft {
        return draftMeasured(xfm, ctx, t1, null, null);
    }

    pub fn draftMeasured(xfm: *Trunk, ctx: *Ctx, t1: u32, limit: ?u32, meter: ?*dr.RoundMeter) !Draft {
        const m = try fwd_call.of(xfm);
        const r = fwd_call.modelRequest(m, ctx);
        if (r.cache.pos != ctx.cache.step or r.verify_start_pos != null) return error.GlimmerCachePositionMismatch;
        const scope = api.enter(fwd_call.modelStream(m));
        defer scope.end();
        const prev_pp = @import("../tensor.zig").engine.setPassPhase(.{ .kind = .mtp_draft, .active_slots = 1, .total_rows = 1 });
        defer _ = @import("../tensor.zig").engine.setPassPhase(prev_pp);
        const stage_cap: u32 = topStageBlock(xfm);
        const bounds = @import("../mtp_depth_bounds.zig").shared().active;
        const cap: u32 = if (bounds.max != 0) @min(stage_cap, bounds.max) else stage_cap;
        const eff_limit: u32 = adaptiveDraftLimit(cap, limit);
        const block = try fwd_call.modelDraftBlock(m, r, t1, eff_limit, 0.0, null);
        if (meter) |timer| timer.mark(.stage);
        return block;
    }

    pub fn verifyPlain(xfm: *Trunk, ctx: *Ctx, id: u32) !api.Arr {
        const m = try fwd_call.of(xfm);
        const r = fwd_call.modelRequest(m, ctx);
        if (r.cache.pos != ctx.cache.step) return error.GlimmerCachePositionMismatch;
        const scope = api.enter(fwd_call.modelStream(m));
        defer scope.end();
        const prev_pp = @import("../tensor.zig").engine.setPassPhase(.{ .kind = .decode, .active_slots = 1, .total_rows = 1 });
        defer _ = @import("../tensor.zig").engine.setPassPhase(prev_pp);
        const logits = try fwd_call.modelVerifyPlain(m, r, id);
        ctx.cache.step = r.cache.pos;
        return logits;
    }

    pub fn verify(xfm: *Trunk, ctx: *Ctx, ids: []const u32) !api.Arr {
        const m = try fwd_call.of(xfm);
        const r = fwd_call.modelRequest(m, ctx);
        if (r.cache.pos != ctx.cache.step) return error.GlimmerCachePositionMismatch;
        const scope = api.enter(fwd_call.modelStream(m));
        defer scope.end();
        const v_rows: u16 = @intCast(@min(ids.len, std.math.maxInt(u16)));
        const prev_pp = @import("../tensor.zig").engine.setPassPhase(.{ .kind = .mtp_verify, .active_slots = 1, .total_rows = v_rows, .verify_rows = v_rows });
        defer _ = @import("../tensor.zig").engine.setPassPhase(prev_pp);
        const logits = try fwd_call.modelVerifyBlock(m, r, ids);
        ctx.cache.step = r.cache.pos;
        return logits;
    }

    pub fn abort(xfm: *Trunk, ctx: *Ctx) void {
        const m = fwd_call.of(xfm) catch return;
        const r = fwd_call.modelRequest(m, ctx);
        const scope = api.enter(fwd_call.modelStream(m));
        defer scope.end();
        fwd_call.modelAbortVerify(m, r);
        ctx.cache.step = r.cache.pos;
    }

    pub fn finish(xfm: *Trunk, ctx: *Ctx, accepted: usize) !void {
        const m = try fwd_call.of(xfm);
        const r = fwd_call.modelRequest(m, ctx);
        const scope = api.enter(fwd_call.modelStream(m));
        defer scope.end();
        try fwd_call.modelFinishVerify(m, r, accepted);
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

pub const rounds = dr.Rounds(Hooks);
pub const nextDrafterRound = rounds.nextDrafterRound;
pub const drafterResumeAfterForced = rounds.drafterResumeAfterForced;

test "glimmer_drafter: exposes block drafter contract, 16-row verify cap, and 2048 window" {
    var xfm: Trunk = undefined;
    xfm.config = .{ .vocab_size = 202048 };
    xfm.arch_state = .{};
    try std.testing.expectEqual(@as(u8, 16), Hooks.max_verify_rows);
    try std.testing.expectEqual(@as(u32, 15), stageBlock(&xfm));
    try std.testing.expectEqual(@as(usize, 2048), Hooks.drafterWindow(&xfm));
    try std.testing.expectEqual(@as(?Head, null), headOf(&xfm, true, null));
    try std.testing.expectEqual(@as(?Head, null), headOf(&xfm, false, null));
    try std.testing.expect(Hooks.widthExact(&xfm));
    const arm = Hooks.copyArm(&xfm).?;
    try std.testing.expectEqual(@as(usize, 16), arm.exact_rows);
    try std.testing.expectEqual(@as(usize, 15), arm.block);
    const priors = soloCostPriors(&xfm).?;
    try std.testing.expect(priors.step_ms > 0 and priors.step_ms < priors.plain_ms);

    // Adaptive draft_k across SoloPolicy ladder rungs {2, 5, 8, 12, null} + explicit caps + tail rem_tokens.
    try std.testing.expectEqual(@as(u32, 0), adaptiveDraftLimit(15, 0));
    try std.testing.expectEqual(@as(u32, 1), adaptiveDraftLimit(15, 1));
    try std.testing.expectEqual(@as(u32, 6), adaptiveDraftLimit(15, 2));
    try std.testing.expectEqual(@as(u32, 8), adaptiveDraftLimit(15, 5));
    try std.testing.expectEqual(@as(u32, 11), adaptiveDraftLimit(15, 8));
    try std.testing.expectEqual(@as(u32, 15), adaptiveDraftLimit(15, 12));
    try std.testing.expectEqual(@as(u32, 15), adaptiveDraftLimit(15, null));
    try std.testing.expectEqual(@as(u32, 4), adaptiveDraftLimit(4, 2));
    try std.testing.expectEqual(@as(u32, 4), adaptiveDraftLimit(4, null));
}
