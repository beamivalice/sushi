//! Muse-Glimmer-1.5 DFlash-2 speculative drafter face (`SpecTraits` + `SpecRoundTraits`).
//! Uses `glimmer_forward_call.zig` C-ABI exclusively so `glimmer.o` never imports `glimmer_dflash2.zig`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const device = @import("sushi_device");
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

pub fn soloCostPriors(xfm: *const Trunk) ?drafter_rows.CostPriors {
    if (!xfm.config.expert_resident) return null;
    if (device.current().has(.matrix_g17)) {
        // M5 Max NAX resident priors: ~30 ms plain decode, flat ~0.08 ms/row verify
        // inside a single BM=16 NAX tile (1..16 rows), ~4.5 ms DFlash-2 draft pass.
        return .{ .plain_ms = 30.0, .step_ms = 0.08, .draft_ms = 4.5 };
    }
    // Metal 3 non-NAX resident priors: flat BM=8 m8_n16 tile (~45 ms for 1..8 rows vs ~75 ms
    // for 9..16 rows) and ~9.5 ms DFlash-2 draft pass (`lm_head` on <=7 rows in m8_n16).
    return .{ .plain_ms = 30.3, .step_ms = 0.15, .draft_ms = 9.5 };
}

/// True when `SUSHI_GLIMMER_DFLASH2_ROWS` explicitly overrides verify width (`sweep` or numeric rows).
/// Passive telemetry (`log`) and `off` keep production hardware width caps intact.
pub fn isDiagWidthOverride(d: drafter_rows.Diag) bool {
    return switch (d) {
        .sweep, .rows => true,
        .off, .log => false,
    };
}

/// Hardware-aware solo draft cap: NAX keeps the full `BM=16` tile (`stage_cap = 15`), while
/// Metal 3 non-NAX stays inside the `BM=8` `m8_n16` tile (`7` drafts = `8` verify rows, avoiding
/// the +30 ms `BM=8 -> BM=16` compute cliff and cutting `lm_head` to `m8_n16`) unless an explicit
/// `SUSHI_GLIMMER_DFLASH2_ROWS` width override (`sweep` or numeric rows) is active.
pub fn soloHardwareDraftCap(stage_cap: u32, has_g17: bool, diag_override: bool) u32 {
    if (has_g17 or diag_override) return stage_cap;
    return @min(stage_cap, 7);
}

/// Adaptive DFlash-2 draft depth from `SoloPolicy.draftLimit()`.
/// DFlash-2 is trained at `block_size = 16` (`15` masks) and runs in a single BM=16 NAX tile;
/// keeping the full `cap` for any `limit >= 2` matches training context and gives adaptive tree
/// expansion full depth/branch headroom while preserving exact `0`/`1` end-of-generation clamps and `cap`.
pub fn adaptiveDraftLimit(cap: u32, limit: ?u32) u32 {
    const lim = limit orelse return cap;
    if (lim <= 1) return @min(cap, lim);
    return cap;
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
        return draftMeasuredInternal(xfm, ctx, t1, limit, meter, false);
    }

    pub fn draftMeasuredTree(xfm: *Trunk, ctx: *Ctx, t1: u32, limit: ?u32, meter: ?*dr.RoundMeter) !Draft {
        return draftMeasuredInternal(xfm, ctx, t1, limit, meter, true);
    }

    fn draftMeasuredInternal(xfm: *Trunk, ctx: *Ctx, t1: u32, limit: ?u32, meter: ?*dr.RoundMeter, build_tree: bool) !Draft {
        const m = try fwd_call.of(xfm);
        const r = fwd_call.modelRequest(m, ctx);
        if (r.cache.pos != ctx.cache.step or r.verify_start_pos != null) return error.GlimmerCachePositionMismatch;
        const scope = api.enter(fwd_call.modelStream(m));
        defer scope.end();
        const prev_pp = @import("../tensor.zig").engine.setPassPhase(.{ .kind = .mtp_draft, .active_slots = 1, .total_rows = 1 });
        defer _ = @import("../tensor.zig").engine.setPassPhase(prev_pp);
        const stage_cap: u32 = soloHardwareDraftCap(topStageBlock(xfm), device.current().has(.matrix_g17), isDiagWidthOverride(drafterDiag()));
        const bounds = @import("../mtp_depth_bounds.zig").shared().active;
        const cap: u32 = if (bounds.max != 0) @min(stage_cap, bounds.max) else stage_cap;
        const eff_limit: u32 = adaptiveDraftLimit(cap, limit);
        const block = if (build_tree)
            try fwd_call.modelDraftBlockTree(m, r, t1, eff_limit, 0.0, null)
        else
            try fwd_call.modelDraftBlock(m, r, t1, eff_limit, 0.0, null);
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

    pub fn verifyTree(xfm: *Trunk, ctx: *Ctx, ids: []const u32, tree: types.TreeMeta) !api.Arr {
        const m = try fwd_call.of(xfm);
        const r = fwd_call.modelRequest(m, ctx);
        if (r.cache.pos != ctx.cache.step) return error.GlimmerCachePositionMismatch;
        const scope = api.enter(fwd_call.modelStream(m));
        defer scope.end();
        const v_rows: u16 = @intCast(@min(ids.len, std.math.maxInt(u16)));
        const prev_pp = @import("../tensor.zig").engine.setPassPhase(.{ .kind = .mtp_verify, .active_slots = 1, .total_rows = v_rows, .verify_rows = v_rows });
        defer _ = @import("../tensor.zig").engine.setPassPhase(prev_pp);
        const logits = try fwd_call.modelVerifyTree(m, r, ids, tree);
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

    pub fn finishTree(xfm: *Trunk, ctx: *Ctx, path: []const u32) !void {
        const m = try fwd_call.of(xfm);
        const r = fwd_call.modelRequest(m, ctx);
        const scope = api.enter(fwd_call.modelStream(m));
        defer scope.end();
        try fwd_call.modelFinishVerifyTree(m, r, path);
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
    xfm.config = .{ .vocab_size = 202048, .expert_resident = false };
    xfm.arch_state = .{};
    try std.testing.expectEqual(@as(?drafter_rows.CostPriors, null), soloCostPriors(&xfm));
    xfm.config.expert_resident = true;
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

    // Adaptive draft_k keeps full `cap` for any limit >= 2 (training block_size=16) and preserves 0/1/cap clamps.
    try std.testing.expectEqual(@as(u32, 0), adaptiveDraftLimit(15, 0));
    try std.testing.expectEqual(@as(u32, 1), adaptiveDraftLimit(15, 1));
    try std.testing.expectEqual(@as(u32, 15), adaptiveDraftLimit(15, 2));
    try std.testing.expectEqual(@as(u32, 15), adaptiveDraftLimit(15, 5));
    try std.testing.expectEqual(@as(u32, 15), adaptiveDraftLimit(15, 8));
    try std.testing.expectEqual(@as(u32, 15), adaptiveDraftLimit(15, 12));
    try std.testing.expectEqual(@as(u32, 15), adaptiveDraftLimit(15, null));
    try std.testing.expectEqual(@as(u32, 4), adaptiveDraftLimit(4, 2));
    try std.testing.expectEqual(@as(u32, 4), adaptiveDraftLimit(4, null));
    try std.testing.expect(!isDiagWidthOverride(.off));
    try std.testing.expect(!isDiagWidthOverride(.log));
    try std.testing.expect(isDiagWidthOverride(.sweep));
    try std.testing.expect(isDiagWidthOverride(.{ .rows = 16 }));
    try std.testing.expectEqual(@as(u32, 15), soloHardwareDraftCap(15, true, false));
    try std.testing.expectEqual(@as(u32, 7), soloHardwareDraftCap(15, false, isDiagWidthOverride(.off)));
    try std.testing.expectEqual(@as(u32, 7), soloHardwareDraftCap(15, false, isDiagWidthOverride(.log)));
    try std.testing.expectEqual(@as(u32, 15), soloHardwareDraftCap(15, false, isDiagWidthOverride(.sweep)));
    try std.testing.expectEqual(@as(u32, 15), soloHardwareDraftCap(15, false, isDiagWidthOverride(.{ .rows = 16 })));
    try std.testing.expectEqual(@as(u32, 4), soloHardwareDraftCap(4, false, false));

    // TreeMeta + SoloPolicy.treeRows: resident Glimmer priors (step_ms=0.12) keep all 16 profitable tree nodes!
    var pol = drafter_rows.Policy.initWithPriors(.{}, 15, priors);
    var tree: types.TreeMeta = .{ .len = 16 };
    const parents = [_]u8{ 0, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10 };
    tree.parent[0] = 0;
    tree.depth[0] = 0;
    tree.anc_mask[0] = 1;
    for (1..tree.len) |i| {
        tree.parent[i] = parents[i];
        tree.depth[i] = tree.depth[parents[i]] + 1;
        tree.anc_mask[i] = tree.anc_mask[parents[i]] | (@as(u16, 1) << @intCast(i));
    }
    try tree.validate();
    try std.testing.expect(!tree.isLinear());
    // Moderate conditional probs (p=0.45 at depth 1, 0.55 at depth 2..4) -> log-odds ~ -0.2 .. +0.2.
    var conf: [15]f32 = @splat(0.2);
    conf[0] = -0.2;
    conf[1] = -0.6;
    conf[10] = -1.4;
    const picked = pol.treeRows(tree.parent[0..16], &conf);
    try std.testing.expect(picked >= 12);
    pol.observeTreeRound(tree.parent[0..16], &conf, picked, &.{ 0, 2, 5, 9 }, 4.0, 30.5);
    try std.testing.expect(pol.cost.step_ms <= 0.25);
}
