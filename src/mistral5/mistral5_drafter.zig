//! Generator-level rounds. The shared verifier owns sampling, grammar, EOS and budget decisions.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const sampler = @import("../sampler.zig");
const dr = @import("../drafter_round.zig");
const fwd_call = @import("mistral5_forward_call.zig");
const types = @import("mistral5_types.zig");
const state = @import("mistral5_state.zig");
const prefix = @import("mistral5_prefix.zig");
const m5_tp = @import("mistral5_tp.zig");
const mtp = fwd_call.drafter;
const tp = @import("../tp_types.zig");
const Trunk = trunk.Trunk;
const Ctx = trunk.ForwardCtx;

pub const Hooks = struct {
    pub const Draft = mtp.Draft;
    pub const row_grammar = @import("../text_chat.zig").row_grammar;
    pub const max_verify_rows: u8 = mtp.max_rows;
    pub const copy_narrow: usize = mtp.depth;
    pub const meter_env: [:0]const u8 = "SUSHI_MISTRAL5_MTP_STAGE_TIMES";
    pub const meter_tag: []const u8 = "[m5-mtp-stage]";
    pub const diag_env = mtp.diag_env;
    pub const stageBlock = mtp.stageBlock;

    pub const exactVerifyRowsFor = mtp.exactVerifyRowsFor;
    pub const exactVerifyRows = mtp.exactVerifyRows;

    pub fn widthExactFor(is_pair1: bool, has_g17: bool, max_h: usize) bool {
        return exactVerifyRowsFor(is_pair1, has_g17, max_h) >= 2;
    }

    // Adaptive verification and copy need room for the current token and at least
    // one draft before PAIR1 or ragged MXFP4 switches to INT8 on G17.
    pub fn widthExact(xfm: *Trunk) bool {
        return exactVerifyRows(xfm) >= 2;
    }

    pub fn copyArm(xfm: *Trunk) ?dr.CopyArm {
        const exact_rows = exactVerifyRows(xfm);
        if (exact_rows < 2) return null;
        return .{ .exact_rows = exact_rows, .block = @min(@as(usize, mtp.depth), exact_rows -| 1) };
    }

    /// Standardized BurstEdit arm for Mistral 5:
    /// Capped at Mistral 5's billed/structural verify envelope (`mtp.max_rows = 8`; GDP trace caps at
    /// `16` rows and `mistral5_bill` bills `gdpVerifyBytes` per request at `max_verify_rows = 8`, adding
    /// ~8.5 MiB/row for 32 GDP blocks' replay history). Unlocks dual-order BurstEdit lookup & OpenAI
    /// `prediction` cursor with zero extra memory: up to `8` rows for unseeded sampled resident single-node
    /// loads (even on Flash G17 PAIR1 where `exact_rows = 4`), and strictly `exact_rows` on greedy `T=0`,
    /// seeded, greedy-equivalent, streamed, or TP loads.
    pub fn burstArm(xfm: *Trunk, sampling: sampler.SamplingParams) ?dr.BurstArm {
        const exact_rows = exactVerifyRows(xfm);
        const tp_active = blk_tp: {
            const rs = @import("../tp/slice_plan.zig").resolveRankSize(xfm.config.tp.rank, xfm.config.tp.size, xfm.config.tp.ibv_devices) catch
                break :blk_tp (xfm.config.tp.size orelse 1) > 1 or xfm.config.tp.ibv_devices != null;
            break :blk_tp rs.size > 1 or xfm.config.tp.ibv_devices != null;
        };
        const resident_local = !types.isStreamingActive(&xfm.config) and !tp.on() and !tp_active;
        return dr.resolveBurstArm(
            sampling,
            exact_rows >= 2,
            resident_local,
            exact_rows,
            mtp.max_rows,
            if (exact_rows >= 2) @min(@as(usize, mtp.depth), exact_rows -| 1) else @as(usize, mtp.depth),
        );
    }
    pub fn drafterWindow(xfm: *Trunk) usize {
        return if (fwd_call.of(xfm)) |m| fwd_call.modelConfig(m).max_pos else |_| dr.default_drafter_window;
    }
    pub fn vocab(xfm: *Trunk) usize {
        return xfm.config.vocab_size;
    }
    pub fn verdictStream(_: *Trunk, s: api.Stream) api.Stream {
        return s;
    }

    pub fn hasHandover(xfm: *Trunk, ctx: *Ctx) bool {
        const m = fwd_call.of(xfm) catch return false;
        return fwd_call.modelRequest(m, ctx).hidden.ctx != null;
    }

    pub fn draft(xfm: *Trunk, ctx: *Ctx, t1: u32) !Draft {
        return draftMeasured(xfm, ctx, t1, null, null);
    }

    pub const stochasticDraftEnabled = mtp.stochasticDraftEnabled;

    pub fn draftMeasured(xfm: *Trunk, ctx: *Ctx, t1: u32, limit: ?u32, meter: ?*dr.RoundMeter) !Draft {
        const m = try fwd_call.of(xfm);
        const r = fwd_call.modelRequest(m, ctx);
        if (r.cache.pos != ctx.cache.step or r.verify != null) return error.Mistral5CachePositionMismatch;
        const scope = api.enter(fwd_call.modelStream(m));
        defer scope.end();
        const prev_pp = @import("../tensor.zig").engine.setPassPhase(.{ .kind = .mtp_draft, .active_slots = 1, .total_rows = 1 });
        defer _ = @import("../tensor.zig").engine.setPassPhase(prev_pp);
        const cap: u32 = @intCast(stageBlock(xfm));
        const eff_limit: usize = @min(cap, limit orelse cap);
        if (fwd_call.modelMtpEnabled(m) and r.cache.pos > 0 and r.hidden.ctx != null) {
            const need = @min(r.limit, r.cache.pos + @min(types.mtp_depth, eff_limit) + 1);
            try prefix.reserveForStep(xfm, m, r, need);
        }
        const block = try mtp.draft(m, r, t1, eff_limit);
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
        const m = try fwd_call.of(xfm);
        const r = fwd_call.modelRequest(m, ctx);
        if (r.cache.pos != ctx.cache.step or r.verify != null) return error.Mistral5CachePositionMismatch;
        const scope = api.enter(fwd_call.modelStream(m));
        defer scope.end();
        const prev_pp = @import("../tensor.zig").engine.setPassPhase(.{ .kind = .mtp_draft, .active_slots = 1, .total_rows = 1 });
        defer _ = @import("../tensor.zig").engine.setPassPhase(prev_pp);
        const cap: u32 = @intCast(stageBlock(xfm));
        const eff_limit: usize = @min(cap, limit orelse cap);
        if (fwd_call.modelMtpEnabled(m) and r.cache.pos > 0 and r.hidden.ctx != null) {
            const need = @min(r.limit, r.cache.pos + @min(types.mtp_depth, eff_limit) + 1);
            try prefix.reserveForStep(xfm, m, r, need);
        }
        const block = try mtp.draftSampled(m, r, t1, eff_limit, sampling, round_root, draw_base);
        if (meter) |timer| timer.mark(.stage);
        return block;
    }

    pub fn setPlainKeepHidden(xfm: *Trunk, keep: bool) bool {
        const m = fwd_call.of(xfm) catch return true;
        const ptr = fwd_call.modelPlainKeepHiddenPtr(m);
        const prev = ptr.*;
        ptr.* = keep;
        return prev;
    }

    pub fn verifyPlain(xfm: *Trunk, ctx: *Ctx, id: u32) !api.Arr {
        if (tp.isLost()) return error.TpLost;
        const m = try fwd_call.of(xfm);
        const r = fwd_call.modelRequest(m, ctx);
        if (r.cache.pos != ctx.cache.step) return error.Mistral5CachePositionMismatch;
        if (r.verify != null) return error.Mistral5VerifyOpen;
        if (r.cache.pos + 1 > r.limit) return error.Mistral5ContextExceeded;
        if (id >= fwd_call.modelConfig(m).vocab_size) return error.InvalidMistral5Input;
        const scope = api.enter(fwd_call.modelStream(m));
        defer scope.end();
        const prev_pp = @import("../tensor.zig").engine.setPassPhase(.{ .kind = .decode, .active_slots = 1, .total_rows = 1 });
        defer _ = @import("../tensor.zig").engine.setPassPhase(prev_pp);
        try prefix.reserveForStep(xfm, m, r, r.cache.pos + 1);
        if (tp.canLeadLive()) try m5_tp.leadVerifyPlain(m, r, id);
        const logits = if (fwd_call.modelGreedyVerifyEligible(m, ctx, xfm.suppress_mask != null, 1))
            try fwd_call.modelVerifyPlainGreedy(m, r, id, xfm.suppress_mask)
        else
            try fwd_call.modelVerifyPlain(m, r, id);
        ctx.cache.step = r.cache.pos;
        return logits;
    }

    pub fn verify(xfm: *Trunk, ctx: *Ctx, ids: []const u32) !api.Arr {
        if (tp.isLost()) return error.TpLost;
        const m = try fwd_call.of(xfm);
        const r = fwd_call.modelRequest(m, ctx);
        if (r.cache.pos != ctx.cache.step) return error.Mistral5CachePositionMismatch;
        const scope = api.enter(fwd_call.modelStream(m));
        defer scope.end();
        const v_rows: u16 = @intCast(@min(ids.len, std.math.maxInt(u16)));
        const prev_pp = @import("../tensor.zig").engine.setPassPhase(.{ .kind = .mtp_verify, .active_slots = 1, .total_rows = v_rows, .verify_rows = v_rows });
        defer _ = @import("../tensor.zig").engine.setPassPhase(prev_pp);
        if (r.verify != null) return error.Mistral5VerifyOpen;
        if (ids.len == 0 or ids.len > types.verify_max) return error.SpecDecodeUnsupported;
        if (r.cache.pos + ids.len > r.limit) return error.Mistral5ContextExceeded;
        if (r.spec.gdp_count > state.max_gdp) return error.TensorShape;
        try prefix.reserveForStep(xfm, m, r, r.cache.pos + ids.len);
        try r.beginVerify(ids);
        errdefer r.abortVerify();
        if (tp.canLeadLive()) try m5_tp.leadVerify(m, r, ids);
        const logits = if (fwd_call.modelGreedyVerifyEligible(m, ctx, xfm.suppress_mask != null, ids.len))
            try fwd_call.modelForwardVerifyGreedy(m, r, ids, xfm.suppress_mask)
        else
            try fwd_call.modelForward(m, r, ids, null, .all);
        ctx.cache.step = r.cache.pos;
        return logits;
    }

    pub fn abort(xfm: *Trunk, ctx: *Ctx) void {
        const m = fwd_call.of(xfm) catch return;
        const r = fwd_call.modelRequest(m, ctx);
        const scope = api.enter(fwd_call.modelStream(m));
        defer scope.end();
        if (tp.canLeadLive()) m5_tp.leadAbortVerify(m, r) catch {};
        r.abortVerify();
        ctx.cache.step = r.cache.pos;
    }

    pub fn finish(xfm: *Trunk, ctx: *Ctx, accepted: usize) !void {
        if (tp.isLost()) return error.TpLost;
        const m = try fwd_call.of(xfm);
        const r = fwd_call.modelRequest(m, ctx);
        const v = if (r.verify) |*p| p else return error.Mistral5VerifyNotOpen;
        if (accepted >= v.n) return error.SpecDecodeUnsupported;
        const scope = api.enter(fwd_call.modelStream(m));
        defer scope.end();
        if (tp.canLeadLive()) try m5_tp.leadFinishVerify(m, r, accepted);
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

pub fn beginGroupVerify(xfm: *Trunk, ctx: *Ctx, ids: []const u32) !void {
    if (tp.isLost()) return error.TpLost;
    const m = try fwd_call.of(xfm);
    const r = fwd_call.modelRequest(m, ctx);
    if (r.cache.pos != ctx.cache.step) return error.Mistral5CachePositionMismatch;
    if (r.verify != null) return error.Mistral5VerifyOpen;
    if (ids.len == 0 or ids.len > types.verify_max) return error.SpecDecodeUnsupported;
    if (r.cache.pos + ids.len > r.limit) return error.Mistral5ContextExceeded;
    if (r.spec.gdp_count > state.max_gdp) return error.TensorShape;
    const scope = api.enter(fwd_call.modelStream(m));
    defer scope.end();
    try prefix.reserveForStep(xfm, m, r, r.cache.pos + ids.len);
    const VerifyCtx = struct {
        m: *types.ModelOpaque,
        r: *state.Request,
        ids: []const u32,
        pub fn beginLocal(c: *@This(), _: usize) !void {
            try c.r.beginVerify(c.ids);
        }
        pub fn dropLocal(c: *@This()) void {
            c.r.abortVerify();
        }
        pub fn leadBeginGroup(c: *@This(), _: usize) !void {
            if (tp.canLeadLive()) try m5_tp.leadBeginGroupVerify(c.m, c.r, c.ids);
        }
    };
    var vctx = VerifyCtx{ .m = m, .r = r, .ids = ids };
    var guard = try tp.GroupVerifyGuard.begin(tp.rpc.GroupVerifyHooks.from(VerifyCtx, &vctx), ids.len);
    guard.disown();
}

pub const finishGroupVerify = Hooks.finish;
pub const abortGroupVerify = Hooks.abort;

pub const rounds = dr.Rounds(Hooks);
pub const nextDrafterRound = rounds.nextDrafterRound;
pub const drafterResumeAfterForced = rounds.drafterResumeAfterForced;

test "mistral5 greedy verification keeps adaptive widths through eight rows" {
    var xfm: Trunk = undefined;
    xfm.config = .{};
    xfm.arch_state = .{};
    const exact = Hooks.widthExact(&xfm);
    try std.testing.expectEqual(8, Hooks.max_verify_rows);
    try std.testing.expectEqual(null, rounds.drafterFixedRows(.{ .temperature = 0 }, .{
        .min_rows = 1,
        .max_rows = Hooks.max_verify_rows,
    }, false, exact));
    try std.testing.expectEqual(@as(usize, 8), Hooks.exactVerifyRowsFor(true, true, 4096));
    try std.testing.expect(Hooks.widthExactFor(true, true, 4096));
    const flash_cap: usize = @min(
        @as(usize, Hooks.max_verify_rows),
        @as(usize, @intCast(types.pair1DecodeTokensG17(7168))),
    );
    try std.testing.expectEqual(flash_cap, Hooks.exactVerifyRowsFor(true, true, 7168));
    try std.testing.expectEqual(flash_cap >= 2, Hooks.widthExactFor(true, true, 7168));
    try std.testing.expect(Hooks.widthExactFor(true, false, 7168));
    try std.testing.expect(Hooks.widthExactFor(false, true, 7168));
}

test "mistral5 copy arm and stage meter follow the verify contract" {
    const device = @import("sushi_device");
    var xfm: Trunk = undefined;
    xfm.config = .{};
    xfm.arch_state = .{};
    const arm = Hooks.copyArm(&xfm) orelse return error.MissingCopyArm;
    try std.testing.expectEqual(mtp.max_rows, arm.exact_rows);
    try std.testing.expectEqual(mtp.depth, arm.block);
    try std.testing.expectEqual(mtp.depth, Hooks.copy_narrow);
    const M5Config = @import("mistral5_config.zig").Config;
    var m5_cfg = std.mem.zeroes(M5Config);
    m5_cfg.pack = .{ .expert_format = .pair1 };
    M5Config.set(&xfm.config, m5_cfg);
    {
        const nax_scope = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
        defer nax_scope.end();
        // Nano (max_h = 4096) stays on exact FP32 decode through 16 rows >= max_verify_rows (8).
        M5Config.ofMut(&xfm.config).?.moe.expert_hidden_dim = 4096;
        try std.testing.expect(Hooks.widthExact(&xfm));
        const nano_arm = Hooks.copyArm(&xfm) orelse return error.MissingCopyArm;
        try std.testing.expectEqual(@as(usize, mtp.max_rows), nano_arm.exact_rows);
        try std.testing.expectEqual(@as(usize, mtp.depth), Hooks.stageBlock(&xfm));

        // Flash (max_h = 7168) caps width-exact verify and copy rounds at decodeTokensG17(7168).
        M5Config.ofMut(&xfm.config).?.moe.expert_hidden_dim = 7168;
        const flash_cap: usize = @min(
            @as(usize, mtp.max_rows),
            @as(usize, @intCast(types.pair1DecodeTokensG17(7168))),
        );
        try std.testing.expectEqual(flash_cap >= 2, Hooks.widthExact(&xfm));
        const flash_arm = Hooks.copyArm(&xfm) orelse return error.MissingCopyArm;
        try std.testing.expectEqual(flash_cap, flash_arm.exact_rows);
        const expected_draft_cap = if (flash_cap < mtp.max_rows) flash_cap -| 1 else mtp.depth;
        try std.testing.expectEqual(expected_draft_cap, Hooks.stageBlock(&xfm));
        try std.testing.expectEqual(expected_draft_cap, flash_arm.block);
    }
    {
        const non_nax_scope = device.withProfile(device.simdOnly());
        defer non_nax_scope.end();
        M5Config.ofMut(&xfm.config).?.moe.expert_hidden_dim = 7168;
        try std.testing.expect(Hooks.widthExact(&xfm));
        const simd_arm = Hooks.copyArm(&xfm) orelse return error.MissingCopyArm;
        try std.testing.expectEqual(@as(usize, types.mtp_max_rows), simd_arm.exact_rows);
    }
    const cfg = rounds.meterConfig();
    try std.testing.expectEqualStrings("SUSHI_MISTRAL5_MTP_STAGE_TIMES", cfg.stage_env.?);
    try std.testing.expectEqualStrings("[m5-mtp-stage]", cfg.stage_tag);
}

test "mistral5 burstArm caps at billed mtp.max_rows=8 on resident sampled and stays strictly exact on T=0/seeded/streamed/TP" {
    const device = @import("sushi_device");
    const M5Config = @import("mistral5_config.zig").Config;
    var xfm: Trunk = undefined;
    xfm.config = .{ .expert_streaming = true, .expert_resident = true };
    xfm.arch_state = .{};
    var m5_cfg = std.mem.zeroes(M5Config);
    m5_cfg.pack = .{ .expert_format = .pair1 };
    m5_cfg.moe.expert_hidden_dim = 7168; // Flash G17 PAIR1: exact_rows = 4, billed mtp.max_rows = 8
    M5Config.set(&xfm.config, m5_cfg);

    const sampled: sampler.SamplingParams = .{ .temperature = 0.8 };
    const greedy: sampler.SamplingParams = .{ .temperature = 0.0 };
    const seeded: sampler.SamplingParams = .{ .temperature = 0.8, .seed = 123 };

    const nax_scope = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
    defer nax_scope.end();

    const flash_exact: usize = @min(@as(usize, mtp.max_rows), @as(usize, @intCast(types.pair1DecodeTokensG17(7168))));
    // Resident single-node sampled Flash unlocks full billed mtp.max_rows (8) with zero extra RAM.
    const res_sampled = Hooks.burstArm(&xfm, sampled) orelse return error.TestUnexpectedResult;
    try std.testing.expect(res_sampled.resident);
    try std.testing.expectEqual(@as(usize, mtp.max_rows), res_sampled.max_rows);
    try std.testing.expectEqual(flash_exact, res_sampled.exact_rows);

    // Greedy T=0 and seeded stay strictly at flash_exact (4).
    const res_greedy = Hooks.burstArm(&xfm, greedy) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(flash_exact, res_greedy.max_rows);
    const res_seeded = Hooks.burstArm(&xfm, seeded) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(flash_exact, res_seeded.max_rows);

    // Streamed and TP stay capped at flash_exact with resident=false.
    xfm.config.expert_resident = false;
    const stream_sampled = Hooks.burstArm(&xfm, sampled) orelse return error.TestUnexpectedResult;
    try std.testing.expect(!stream_sampled.resident);
    try std.testing.expectEqual(flash_exact, stream_sampled.max_rows);

    xfm.config.expert_resident = true;
    xfm.config.tp = .{ .rank = 0, .size = 2 };
    const tp_sampled = Hooks.burstArm(&xfm, sampled) orelse return error.TestUnexpectedResult;
    try std.testing.expect(!tp_sampled.resident);
    try std.testing.expectEqual(flash_exact, tp_sampled.max_rows);
}
