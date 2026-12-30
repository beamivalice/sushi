//! Hy4.1-flash's drafter slot: DFly2.1 (`hy4_dfly`) wired into shared `drafter_round.Rounds`.
//! Folds legacy `hy4_drafter_head.zig` directly into this file.
//! Block geometry on Hy4.1-flash: `dfly_block_size = 8`, `num_speculative_tokens = 7`,
//! `sample_from_anchor = true` -> `query_width = 7`, `slot_offset = 0`, `verify_width = 8`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const model_mod = @import("../model.zig");
const tp = @import("../tp_types.zig");
const group_sched = @import("../group_sched.zig");
const group_policy = @import("../group_spec_policy.zig");
const drafter_rows = @import("../drafter_rows.zig");
const spec_kind = @import("../spec_kind.zig");
const trunk_mod = @import("../trunk.zig");
const drafter_round = @import("../drafter_round.zig");
const cooler_kit = @import("../arch/cooler_kit.zig");
const hy4_config = @import("hy4_config.zig");
const hy4_dfly = @import("hy4_dfly.zig");
const hy4_plan = @import("hy4_plan.zig");
const hy4_forward = @import("hy4_forward_call.zig").fwd;
const hy4_model = @import("hy4_model.zig");
const hy4_state = @import("hy4_state.zig");
const hy4_kv = @import("hy4_kv.zig");
const hy4_tp = @import("hy4_tp.zig");
const Trunk = trunk_mod.Trunk;

/// Widest verify a round runs: anchor token plus drafts (verify_width = 8 on Hy4.1-flash, capped at 16).
pub const max_rows: usize = 16;

// ── Trunk-level drafter head surface (folded from deleted `hy4_drafter_head.zig`) ──

const diag_env_name: [:0]const u8 = "SUSHI_HY4_DFLY2_ROWS";
pub const diag_env: [:0]const u8 = diag_env_name;
pub const max_verify_rows: u8 = 16;

var diag_cache: ?drafter_rows.Diag = null;

pub fn drafterDiag() drafter_rows.Diag {
    if (diag_cache) |d| return d;
    const d: drafter_rows.Diag = if (std.c.getenv(diag_env_name)) |r|
        drafter_rows.parseDiag(std.mem.span(r), max_verify_rows)
    else
        .off;
    diag_cache = d;
    return d;
}

pub fn stageBlock(xfm: *const Trunk) u32 {
    return if (hy4_state.ofConst(xfm).model) |m| m.config.dfly.draft else drafter_rows.default_block;
}

pub const group_resident: group_policy.CostPriors = .{
    .base_ms = 20.0,
    .row_ms = 0.7,
    .draft_ms = 3.2,
    .cliff_rows = 16,
    .outlier_cap_mult = 1.5,
    .plain_row_drift = 0.08,
    .moe_row_decay = 496.0 / 512.0,
};

fn soloTpWorld(config: *const model_mod.ModelConfig) tp.TpWorld {
    if (tp.on()) return tp.TpWorld.checkedFromSize(tp.effSize()) catch .tp2;
    const rs = hy4_tp.resolvedRankSizeOrSingle(config);
    if (rs.size <= 1) return .tp1;
    return tp.TpWorld.checkedFromSize(rs.size) catch .tp2;
}

/// Resident Hy4.1-flash DFly2.1 verify/draft cost priors; streamed loads return null.
/// TP1 returns the exact calibrated TP1 literal; TP2+ delegates to `hy4_tp.specProfile`.
/// Does not touch `xfm.arch_state` (safe for config-only trunks in unit tests).
pub fn soloCostPriors(xfm: *const Trunk) ?drafter_rows.CostPriors {
    if (!xfm.config.expert_resident) return null;
    const world = soloTpWorld(&xfm.config);
    if (world == .tp1) return drafter_rows.CostPriors{ .plain_ms = 13.3, .step_ms = 1.6, .draft_ms = 1.7 };
    return hy4_tp.specProfile(&xfm.config, world).solo_priors;
}

const HeadMod = struct {
    pub const kinds = [_]spec_kind.Kind{.dfly2};
    pub const head_kind: spec_kind.Kind = .dfly2;
    pub const Head = *Trunk;
    pub const diag_env: [:0]const u8 = diag_env_name;
    pub const max_verify_rows: u8 = max_rows;
    pub const drafterDiag = @import("hy4_drafter.zig").drafterDiag;
    pub const stageBlock = @import("hy4_drafter.zig").stageBlock;
    pub const soloCostPriors = @import("hy4_drafter.zig").soloCostPriors;

    pub fn headOf(xfm: *Trunk, _: bool, _: ?*anyopaque) ?*Trunk {
        const st = hy4_state.ofConst(xfm);
        return if (st.model != null and st.drafter != null) xfm else null;
    }
};

// D97 guards joined groups by aggregate rows, independently of warm-up templates.
pub const free_narrow_widths = true;

/// Interpolate resident joined verify timings between four and eight slots (TP1).
/// The wide kernels pay a fixed launch step before their per-row work.
pub fn verifyCurve(n: usize) ?group_sched.VerifyCurve {
    if (n < 4 or n > 8) return null;
    const t = @as(f64, @floatFromInt(n - 4)) / 4;
    return .{
        .plain_ms = 21.4 + 9.8 * t,
        .at16_ms = 33 + 4 * t,
        .step_ms = 2 + t,
        .at24_ms = 44 + 6 * t,
        .at32_ms = 54 + 6 * t,
    };
}

/// TP-world-aware resident joined verify curve: TP1 delegates unchanged to `verifyCurve`,
/// while TP2+ uses live 2x80c calibrated anchors (`c=4 plain=16.1ms, at16=26.8ms`; `c=8 plain=23.2ms,
/// at16=29.6ms`, marginal slope `1.05 ms/row`) so cold-start and narrow rounds do not over-price TP2
/// verification with TP1 latency floors.
pub fn verifyCurveFor(n: usize, tp_world: tp.TpWorld) ?group_sched.VerifyCurve {
    if (tp_world == .tp1) return verifyCurve(n);
    if (n < 4 or n > 8) return null;
    const t = @as(f64, @floatFromInt(n - 4)) / 4.0;
    return switch (tp_world) {
        .tp1 => unreachable,
        .tp2 => .{
            .plain_ms = 16.1 + 7.1 * t,
            .at16_ms = 26.8 + 2.8 * t,
            .step_ms = 1.6 + 0.6 * t,
            .at24_ms = 36.0 + 4.2 * t,
            .at32_ms = 44.4 + 4.2 * t,
        },
        .tp4, .tp8 => .{
            .plain_ms = 12.1 + 5.3 * t,
            .at16_ms = 20.1 + 2.1 * t,
            .step_ms = 1.2 + 0.45 * t,
            .at24_ms = 27.0 + 3.15 * t,
            .at32_ms = 33.3 + 3.15 * t,
        },
    };
}

const Spec = struct {
    pub const arch_field = "hy4flash";
    pub const state_mod = hy4_state;
    pub const plan_mod = hy4_plan;
    pub const head_mod = HeadMod;
    pub const Request = hy4_model.Request;
    pub const Draft = hy4_dfly.Drafter.Draft;
    pub const Verify = hy4_state.State.Verify;
    pub const max_rows: usize = 16;
    pub const burst_max_rows: usize = hy4_config.burst_verify_rows_max;
    pub const max_batch_slots: usize = hy4_dfly.Drafter.max_batch_slots;
    pub const max_verdict_rows: usize = 16;
    pub const diag_env = "SUSHI_HY4_DFLY2_ROWS";
    pub const copy_narrow: usize = @intCast(hy4_forward.verify_rows_max - 1);
    pub const ModelMissingErr = error.Hy4ModelMissing;
    pub const DrafterMissingErr = error.Hy4DflyMissing;
    pub const RowsWidthErr = error.Hy4RowsWidth;
    pub const NoRequestErr = error.Hy4NoRequest;
    pub const CachePositionMismatchErr = error.Hy4CachePositionMismatch;
    pub const VerifyOpenErr = error.Hy4VerifyOpen;
    pub const VerifyNotOpenErr = error.Hy4VerifyNotOpen;

    /// Pure eligibility predicate for O(1) `keepRows` on partial verify accepts.
    /// Decoupled from `widthExact` so Hy4.1-Flash keeps O(1) `keepRows` (zero 48-layer rollback
    /// replays, zero extra TP collectives) while `widthExact` stays `false` to lock
    /// deterministic/greedy-equivalent requests onto a fixed verify width.
    pub fn fastKeepRowsFor(is_gpu_cooler: bool, has_stq_trunk: bool, has_stq_expert: bool, draft: u32) bool {
        return is_gpu_cooler and has_stq_trunk and has_stq_expert and draft + 1 <= hy4_config.verify_rows_max;
    }

    pub fn fastKeepRowsModel(m: *const hy4_model.Model) bool {
        return Spec.fastKeepRowsFor(
            api.isStream(m.s) and api.streamIsGpu(m.s),
            m.quant.trunk != null,
            m.quant.expert != null,
            m.config.dfly.draft,
        );
    }

    pub fn tryFastKeepRows(m: *hy4_model.Model, mk: *const hy4_kv.Mark, keep: usize) bool {
        return Spec.fastKeepRowsModel(m) and m.keepRowsApplies(mk, keep);
    }

    /// Hy4.1-Flash is not width-exact across `rows == 1` vs `rows >= 2`:
    /// `preferUltraScalarRow1`, `share_bf`/`routed_dt`/`rowF32` (FP32 vs BF16), `raggedGroup`
    /// (`group=0` vs `group=2`), and `soloAttnRoute` straddling `win_w=512` all split row-1 from
    /// multi-row verify. Returning `false` locks deterministic/greedy-equivalent requests onto a
    /// fixed speculative width instead of wall-clock adaptive widths.
    pub fn widthExact(_: *Trunk) bool {
        return false;
    }

    pub fn vocab(xfm: *Trunk) usize {
        return if (hy4_state.ofConst(xfm).model) |m| m.config.vocab else 0;
    }

    pub fn verifyRowsCap(m: *const hy4_model.Model) usize {
        return @max(@as(usize, @intCast(hy4_forward.verify_rows_max)), @as(usize, m.verify_rows_cap));
    }

    pub fn copyArm(xfm: *Trunk, exact: bool) ?drafter_round.CopyArm {
        const m = hy4_state.ofConst(xfm).model orelse return null;
        if (!exact) return null;
        return .{ .exact_rows = @intCast(hy4_forward.verify_rows_max), .block = m.config.dfly.draft };
    }

    /// Standardized BurstEdit arm for Hy4.1-Flash:
    /// - Hy4.1 has `widthExact == false`, so greedy (`T=0`), seeded, and greedy-equivalent requests
    ///   ALWAYS return `null` and stay strictly locked to their fixed narrow width (`<= 8`).
    /// - Unseeded genuinely stochastic requests on resident single-node NAX GPU loads widen up to
    ///   `m.verify_rows_cap` (`64`), while streamed / TP / non-NAX loads stay capped at `verify_rows_max` (`8`)
    ///   with zero extra memory overhead.
    pub fn burstArm(xfm: *Trunk, sampling: @import("../sampler.zig").SamplingParams) ?drafter_round.BurstArm {
        const st = hy4_state.ofConst(xfm);
        const m = st.model orelse return null;
        if (st.drafter == null) return null;
        const resident_local = !tp.on() and m.tp_shard == null and
            (if (m.experts) |eng| eng.allResident() else !m.streamed);
        const wide_cap: usize = if (resident_local) @as(usize, m.verify_rows_cap) else @intCast(hy4_forward.verify_rows_max);
        return drafter_round.resolveBurstArm(
            sampling,
            false,
            resident_local,
            @intCast(hy4_forward.verify_rows_max),
            wide_cap,
            m.config.dfly.draft,
        );
    }

    pub const SoloVerify = struct {
        const Match = @import("../mtp_lookup.zig").BurstMatch;
        const narrow = hy4_config.verify_rows_max - 1;

        // An absolute marker is only used in a private, single-request A/B test.
        fn enabled() bool {
            const value = std.c.getenv("SUSHI_HY4_DFLY_SOLO") orelse return true;
            if (value[0] == '/') return std.c.access(value, 0) == 0;
            return std.mem.eql(u8, std.mem.span(value), "1");
        }

        pub fn startFull(p: *const drafter_rows.Policy, block: u32, remaining: ?u32, room: ?u32) bool {
            return block == narrow and p.range.max_rows == block + 1 and !p.range.floored() and
                !p.cost.streamed and (remaining orelse 0) > block and (room orelse block + 1) > block and enabled();
        }

        // Delay only the first three serial measurements. Require both a high
        // commit rate and a wall-time margin, and recheck after every block.
        pub fn deferProbe(p: *const drafter_rows.Policy) bool {
            const g = &p.gate;
            if (p.range.floored() or p.cost.streamed or g.mode != .rounds or g.owed != 0 or
                g.serial_ms != null or g.window < g.cfg.window_rounds or g.since_probe >= 384 or
                g.since_probe < g.window *| 5 or p.low_stages != 0 or g.trial or g.strike) return false;
            return g.ms > 0 and g.tokens > 0 and g.ms < 0.85 * g.tokens * @as(f64, p.cost.plain_ms) and enabled();
        }

        pub fn burst(bm: Match, proposed: usize, idle: u32, proven: bool) usize {
            // A resynced cursor may only match punctuation. Stay within the
            // narrow verify window until the match spans three 4-grams.
            if (proposed <= narrow or bm.from_prediction or bm.match.suffix >= 12) return proposed;
            if (idle == 0 and proven and bm.tier == .cursor_direct) return proposed;
            return if (enabled()) narrow else proposed;
        }
    };

    pub fn pushSampledVerify(xfm: *Trunk, sampling: @import("../sampler.zig").SamplingParams) ?@import("../arch/prefix_controller.zig").ScopedOptBool {
        const m = hy4_state.ofConst(xfm).model orelse return null;
        const enable = !drafter_round.burstStrictExact(sampling) and !tp.on() and m.tp_shard == null;
        return @import("../arch/prefix_controller.zig").ScopedOptBool.push(&m.sampled_verify, enable);
    }

    pub fn narrowVerifyMax(xfm: *Trunk) ?usize {
        const m = hy4_state.ofConst(xfm).model orelse return null;
        const p = m.plans orelse return null;
        return if (p.drafter != null) @intCast(hy4_forward.verify_rows_max) else 1;
    }
};

const Kit = cooler_kit.CoolerDrafter(Spec);

pub const kinds = Kit.kinds;
pub const head_kind = Kit.head_kind;
pub const Head = Kit.Head;
pub const headOf = Kit.headOf;
pub const groupEligible = Kit.groupEligible;
pub const copyArm = Kit.Hooks.copyArm;
pub const burstArm = Kit.Hooks.burstArm;
pub const copy_narrow = Kit.Hooks.copy_narrow;
pub const widthExact = Spec.widthExact;
pub const fastKeepRowsFor = Spec.fastKeepRowsFor;
pub const fastKeepRowsModel = Spec.fastKeepRowsModel;
pub const tryFastKeepRows = Spec.tryFastKeepRows;
pub const draftBlock = Kit.draftBlock;
pub const draftBatch = Kit.draftBatch;
pub const beginGroupVerify = Kit.beginGroupVerify;
pub const finishGroupVerify = Kit.finishGroupVerify;
pub const rounds = Kit.rounds;
pub const nextDrafterRound = Kit.nextDrafterRound;
pub const drafterResumeAfterForced = Kit.drafterResumeAfterForced;

test "hy4 resident solo draft starts below the short-draft cost threshold" {
    const t = std.testing;
    const device = @import("sushi_device");
    const nax = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
    defer nax.end();

    var trunk: Trunk = undefined;
    trunk.config = .{ .expert_resident = true, .expert_layout = .trellis_k4 };
    const priors = soloCostPriors(&trunk).?;
    try t.expectApproxEqAbs(@as(f32, 13.3), priors.plain_ms, 1e-6);
    try t.expectApproxEqAbs(@as(f32, 1.6), priors.step_ms, 1e-6);
    try t.expectApproxEqAbs(@as(f32, 1.7), priors.draft_ms, 1e-6);
    try t.expect(priors.draft_ms < 0.20 * priors.plain_ms);

    // TP2 explicit size and --ibv-devices (with null size) both resolve calibrated TP2 solo priors.
    trunk.config.tp = .{ .rank = 0, .size = 2 };
    const tp2_priors = soloCostPriors(&trunk).?;
    try t.expectApproxEqAbs(@as(f32, 13.29), tp2_priors.plain_ms, 1e-6);
    try t.expectApproxEqAbs(@as(f32, 1.565), tp2_priors.step_ms, 1e-6);
    try t.expectApproxEqAbs(@as(f32, 2.15), tp2_priors.draft_ms, 1e-6);
    try t.expect(tp2_priors.draft_ms < 0.20 * tp2_priors.plain_ms);

    trunk.config.tp = .{ .rank = null, .size = null, .ibv_devices = "[[null,\"rdma_en2\"],[\"rdma_en2\",null]]" };
    const tp2_ibv = soloCostPriors(&trunk).?;
    try t.expectEqual(tp2_priors, tp2_ibv);

    trunk.config.expert_resident = false;
    try t.expect(soloCostPriors(&trunk) == null);
}

test "hy4 TP2 verifyCurveFor and allocateFreeWidths abort <20% acceptance and unlock wide verify at 66.3%" {
    const t = std.testing;
    const device = @import("sushi_device");
    const nax = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
    defer nax.end();

    const c = try hy4_config.parseText(hy4_config.release_config);
    var cfg: model_mod.ModelConfig = .{
        .model_type = "hy_v4_flash",
        .hidden_size = c.dim,
        .num_hidden_layers = c.layers,
        .vocab_size = c.vocab,
        .expert_resident = true,
        .expert_layout = .trellis_k4,
    };
    hy4_config.set(&cfg, c);
    const tp2 = hy4_tp.specProfile(&cfg, .tp2).cost_policy;

    // TP1 verifyCurveFor is identical to verifyCurve; TP2/TP4 are strictly lower with 1.05 ms/row marginal slope.
    for (1..10) |n| try t.expectEqual(verifyCurve(n), verifyCurveFor(n, .tp1));
    try t.expect(verifyCurveFor(3, .tp2) == null);
    try t.expect(verifyCurveFor(9, .tp2) == null);
    for (4..9) |n| {
        const c1 = verifyCurveFor(n, .tp1).?;
        const c2 = verifyCurveFor(n, .tp2).?;
        const c4 = verifyCurveFor(n, .tp4).?;
        try t.expect(c2.plain_ms < c1.plain_ms and c2.at16_ms < c1.at16_ms and c2.at24_ms < c1.at24_ms and c2.at32_ms < c1.at32_ms);
        try t.expect(c4.plain_ms < c2.plain_ms);
        try t.expectApproxEqAbs(@as(f64, 1.05), c2.marginalSlope(n), 1e-9);
    }

    const mins: [8]usize = @splat(1);
    const maxs4: [4]usize = @splat(8);
    const maxs8: [8]usize = @splat(4);
    const p15 = [_]f32{ 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15 };
    const p19 = [_]f32{ 0.19, 0.19, 0.19, 0.19, 0.19, 0.19, 0.19 };
    const p66 = [_]f32{ 0.663, 0.663, 0.663, 0.663, 0.663, 0.663, 0.663 };

    // 1. Cold-start abort safety (<20%) and 66.3% progress at c=4 and c=8.
    {
        var cost = group_policy.GroupCost.forLoad(tp2, true);
        cost.sunk_draft_ms = 2.73;
        var c4 = verifyCurveFor(4, .tp2).?;
        c4.spill16_ms = 6.0;
        var out4: [4]usize = undefined;
        var census: group_policy.AllocCensus = .{};

        const low15_4: [4][]const f32 = @splat(&p15);
        group_sched.allocateFreeWidths(&cost, 4, 32, mins[0..4], &maxs4, &low15_4, &out4, &census, c4);
        try t.expectEqual([4]usize{ 1, 1, 1, 1 }, out4);

        const low19_4: [4][]const f32 = @splat(&p19);
        group_sched.allocateFreeWidths(&cost, 4, 32, mins[0..4], &maxs4, &low19_4, &out4, &census, c4);
        try t.expectEqual([4]usize{ 1, 1, 1, 1 }, out4);

        const ok66_4: [4][]const f32 = @splat(&p66);
        group_sched.allocateFreeWidths(&cost, 4, 32, mins[0..4], &maxs4, &ok66_4, &out4, &census, c4);
        try t.expectEqual([4]usize{ 4, 4, 4, 4 }, out4);

        cost.sunk_draft_ms = 3.00;
        const c8 = verifyCurveFor(8, .tp2).?;
        var out8: [8]usize = undefined;

        const low15_8: [8][]const f32 = @splat(&p15);
        group_sched.allocateFreeWidths(&cost, 8, 32, &mins, &maxs8, &low15_8, &out8, &census, c8);
        try t.expectEqual([8]usize{ 1, 1, 1, 1, 1, 1, 1, 1 }, out8);

        const low19_8: [8][]const f32 = @splat(&p19);
        group_sched.allocateFreeWidths(&cost, 8, 32, &mins, &maxs8, &low19_8, &out8, &census, c8);
        try t.expectEqual([8]usize{ 1, 1, 1, 1, 1, 1, 1, 1 }, out8);

        const ok66_8: [8][]const f32 = @splat(&p66);
        group_sched.allocateFreeWidths(&cost, 8, 32, &mins, &maxs8, &ok66_8, &out8, &census, c8);
        for (out8) |w| try t.expect(w >= 2);
    }

    // 2. Live TP2 steady state at c=8 (plain=23.2ms, narrow verify(16)=29.54ms -> wide verify(24)=36.5ms):
    //    pre-wide keeps 66.3% verifying (>=16 rows, zero false plain_gain) and unlocks >16 rows on high-accept bursts;
    //    post-wide reaches 32 rows at 66.3% while <20% still aborts cleanly to plain.
    {
        var cost = group_policy.GroupCost.forLoad(tp2, true);
        cost.observePlain(8, 23.2);
        for (0..6) |_| cost.observeVerify(8, 16, 29.54, 0.2, 3.0);
        cost.sunk_draft_ms = 3.0;
        const c8 = verifyCurveFor(8, .tp2).?;
        var out8: [8]usize = undefined;
        var census: group_policy.AllocCensus = .{};

        const ok66_8: [8][]const f32 = @splat(&p66);
        group_sched.allocateFreeWidths(&cost, 8, 32, &mins, &maxs8, &ok66_8, &out8, &census, c8);
        for (out8) |w| try t.expect(w >= 2);

        const p80 = [_]f32{ 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80 };
        const hi80_8: [8][]const f32 = @splat(&p80);
        group_sched.allocateFreeWidths(&cost, 8, 32, &mins, &maxs8, &hi80_8, &out8, &census, c8);
        var sum_hi: usize = 0;
        for (out8) |w| sum_hi += w;
        try t.expect(sum_hi > 16);

        for (0..4) |_| cost.observeVerify(8, 24, 36.5, 0.2, 3.0);
        group_sched.allocateFreeWidths(&cost, 8, 32, &mins, &maxs8, &ok66_8, &out8, &census, c8);
        try t.expectEqual([8]usize{ 4, 4, 4, 4, 4, 4, 4, 4 }, out8);

        const low19_8: [8][]const f32 = @splat(&p19);
        group_sched.allocateFreeWidths(&cost, 8, 32, &mins, &maxs8, &low19_8, &out8, &census, c8);
        try t.expectEqual([8]usize{ 1, 1, 1, 1, 1, 1, 1, 1 }, out8);
    }
}

pub const group_cost_policy: group_policy.CostPolicy = .{
    .resident = group_resident,
    .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0 },
    .plain_row_drift = 0.02,
    .require_measured_plain = true,
    .guard_sparse_verify = true,
    .stale_plain_rounds = group_policy.GroupSchedState.plain_gain_probe_interval,
    .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
};

test "hy4 grouped resident cold start admits three likely drafts at four and eight slots" {
    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(group_cost_policy, true);
    const confidence = [_]f32{ 0.80, 0.80, 0.80 };
    const probs: [8][]const f32 = @splat(&confidence);
    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(4);
    var perm = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7 };
    var templates: [hy4_plan.max_group_templates][group_policy.max_rows]u16 = undefined;
    for ([_]usize{ 4, 8 }) |n| {
        try std.testing.expectEqual(32 / n - 1, hy4_plan.groupDraftWidth(7, 32, n));
        try std.testing.expectEqual(16 / n - 1, hy4_plan.groupDraftWidth(7, 16, n));
        const count = hy4_plan.groupWidthTemplates(7, 32, n, &templates);
        var rows: [8]usize = undefined;
        const dec = group_sched.finalizeTemplateWidths(&gs, n, 32, false, true, templates[0..count], mins[0..n], maxs[0..n], probs[0..n], maxs[0..n], perm[0..n], rows[0..n], null);
        try std.testing.expect(dec == .proceed);
        for (rows[0..n]) |width| try std.testing.expectEqual(@as(usize, 4), width);
    }
}

test "hy4 resident wide verify learns a cliff without repricing sixteen rows" {
    var cost = group_policy.GroupCost.forLoad(group_cost_policy, true);
    cost.observePlain(8, 26);
    const narrow = cost.expectedMs(8, 16);
    try std.testing.expect(narrow < 34);
    cost.observeVerify(8, 17, 55, 0, 3.2);
    try std.testing.expect(cost.cliff_ms > 0);
    try std.testing.expectEqual(narrow, cost.expectedMs(8, 16));
    try std.testing.expect(cost.expectedMs(8, 17) > narrow + 1);
}

test "hy4 grouped resident reprices stale rows after one gain probe interval" {
    var cost = group_policy.GroupCost.forLoad(group_cost_policy, true);
    const interval = group_policy.GroupSchedState.plain_gain_probe_interval;
    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(4);
    const probs: [8][]const f32 = @splat(&.{ 0.75, 0.75, 0.75 });
    var widths: [8]usize = undefined;
    // Just above break-even at the eighth row after expert reuse.
    cost.row_ms = 3.8;
    cost.wide_row_ms = cost.row_ms;
    for (0..interval - 1) |_| cost.observePlainWithFillOptDrift(8, 32, null, false);
    try std.testing.expectEqual(@as(f64, 3.8), cost.row_ms);
    group_policy.allocateGroupWidthsPiecewise(&cost, 8, 32, &mins, &maxs, &probs, &widths);
    try std.testing.expectEqual(mins, widths);
    cost.observePlainWithFillOptDrift(8, 32, null, false);
    group_policy.allocateGroupWidthsPiecewise(&cost, 8, 32, &mins, &maxs, &probs, &widths);
    for (widths) |width| try std.testing.expect(width >= 2);
}

test "hy4 grouped mixed batches fit planned widths at eight slots" {
    var templates: [hy4_plan.max_group_templates][group_policy.max_rows]u16 = undefined;
    const count = hy4_plan.groupWidthTemplates(7, 32, 8, &templates);
    for ([_][8]u16{
        .{ 4, 4, 3, 3, 2, 2, 1, 1 },
        .{ 3, 3, 3, 3, 2, 2, 2, 2 },
        .{ 5, 4, 3, 3, 2, 2, 1, 1 },
        .{ 6, 4, 3, 2, 2, 2, 1, 1 },
        .{ 4, 3, 3, 2, 2, 2, 2, 1 },
    }) |expected| {
        for (templates[0..count]) |tpl| {
            if (std.mem.eql(u16, tpl[0..8], &expected)) break;
        } else return error.MissingMixedTemplate;
    }
    try std.testing.expectEqual(@as(f64, 496.0 / 512.0), group_resident.moe_row_decay);
}

test "hy4 free verify probes cover feasible totals and peak widths within each kernel arm" {
    for ([_]usize{ 8, 16, 32 }) |cap| {
        var buf: [group_policy.max_rows]usize = undefined;
        for (hy4_plan.joinedGroupProbeSlots(cap, &buf)) |slots| {
            const probes = hy4_plan.verifyProbes(slots, cap, 8);
            for (probes.items[0..probes.len]) |item| {
                var sum: usize = 0;
                for (item.widths[0..slots]) |w| {
                    try std.testing.expect(w >= 1 and w <= 8);
                    sum += w;
                }
                try std.testing.expectEqual(item.total, sum);
                try std.testing.expect(sum <= cap);
            }
            for (slots + 1..@min(cap, slots * 8) + 1) |total| {
                const peak = @min(8, total - slots + 1);
                for (probes.items[0..probes.len]) |item| {
                    if (item.total < total or item.widths[0] < peak) continue;
                    if (total <= 8 and item.total > 8) continue;
                    if (total <= 16 and item.total > 16) continue;
                    if (total == 17 and item.total != 17) continue;
                    break;
                } else return error.MissingVerifyProbe;
            }
        }
    }
}

test "hy4_drafter: widthExact is false and copyArm is null while fastKeepRows stays decoupled for STQ GPU models" {
    const t = std.testing;
    var trunk: Trunk = undefined;
    trunk.arch_state = .{};
    try t.expect(!widthExact(&trunk));
    try t.expectEqual(@as(?drafter_round.CopyArm, null), copyArm(&trunk));

    // O(1) keepRows remains enabled on STQ Cooler GPU models (draft + 1 <= verify_rows_max)
    // even though widthExact is false, preventing 48-layer rollback replays on partial accepts.
    try t.expect(fastKeepRowsFor(true, true, true, 7));
    try t.expect(!fastKeepRowsFor(false, true, true, 7));
    try t.expect(!fastKeepRowsFor(true, false, true, 7));
    try t.expect(!fastKeepRowsFor(true, true, false, 7));
    try t.expect(!fastKeepRowsFor(true, true, true, @intCast(hy4_config.verify_rows_max)));

    var m: hy4_model.Model = undefined;
    m.s = .{};
    m.quant = .{};
    m.config = try hy4_config.parseText(hy4_config.release_config);
    try t.expect(!fastKeepRowsModel(&m));
}

test "hy4_drafter: burstArm unlocks 64-row wide verify only on unseeded sampled resident single-node loads and rejects T=0/seeded" {
    const t = std.testing;
    const sampler_mod = @import("../sampler.zig");
    const plan_api = @import("../tensor/plan/plan_api.zig");

    var m: hy4_model.Model = undefined;
    m.config = try hy4_config.parseText(hy4_config.release_config);
    m.streamed = false;
    m.experts = null;
    m.tp_shard = null;
    m.verify_rows_cap = hy4_config.burst_verify_rows_max;

    var trunk = @import("../test_support.zig").testTrunk("hy_v4_flash");
    const st = hy4_state.of(&trunk);
    st.model = &m;

    const sampled: sampler_mod.SamplingParams = .{ .temperature = 0.8 };
    const greedy: sampler_mod.SamplingParams = .{ .temperature = 0.0 };
    const seeded: sampler_mod.SamplingParams = .{ .temperature = 0.8, .seed = 7 };
    const topk1: sampler_mod.SamplingParams = .{ .temperature = 0.8, .top_k = 1 };

    m.sampled_verify = null;
    for ([_]sampler_mod.SamplingParams{ sampled, greedy, seeded, topk1 }, 0..) |params, i| {
        const guard = Kit.Hooks.pushSampledVerify(&trunk, params).?;
        try t.expectEqual(@as(?bool, i == 0), m.sampled_verify);
        guard.end();
        try t.expect(m.sampled_verify == null);
    }

    // Without drafter loaded, burstArm returns null.
    try t.expectEqual(@as(?drafter_round.BurstArm, null), burstArm(&trunk, sampled));

    // With drafter present, copyArm stays null (widthExact == false) while burstArm engages ONLY on unseeded sampled requests.
    st.drafter = @as(hy4_dfly.Drafter, undefined);
    defer st.drafter = null;
    try t.expectEqual(@as(?drafter_round.CopyArm, null), copyArm(&trunk));
    try t.expectEqual(@as(?drafter_round.BurstArm, null), burstArm(&trunk, greedy));
    try t.expectEqual(@as(?drafter_round.BurstArm, null), burstArm(&trunk, seeded));
    try t.expectEqual(@as(?drafter_round.BurstArm, null), burstArm(&trunk, topk1));

    const res_arm = burstArm(&trunk, sampled) orelse return error.TestUnexpectedResult;
    try t.expect(res_arm.resident);
    try t.expectEqual(@as(usize, hy4_config.burst_verify_rows_max), res_arm.max_rows);
    try t.expectEqual(@as(usize, hy4_config.verify_rows_max), res_arm.exact_rows);
    try t.expectEqual(@as(usize, m.config.dfly.draft), res_arm.block);

    // Streamed load stays capped at verify_rows_max (8) with resident=false.
    m.streamed = true;
    m.verify_rows_cap = hy4_config.verify_rows_max;
    const stream_arm = burstArm(&trunk, sampled) orelse return error.TestUnexpectedResult;
    try t.expect(!stream_arm.resident);
    try t.expectEqual(@as(usize, hy4_config.verify_rows_max), stream_arm.max_rows);
    try t.expectEqual(@as(?drafter_round.BurstArm, null), burstArm(&trunk, greedy));

    // TP load stays capped at verify_rows_max (8) with resident=false even when resident.
    m.streamed = false;
    m.verify_rows_cap = hy4_config.burst_verify_rows_max;
    const prev_mode = plan_api.current().mode;
    const prev_planned = tp.shared().planned_size;
    defer {
        plan_api.current().mode = prev_mode;
        tp.shared().planned_size = prev_planned;
    }
    plan_api.current().mode = .dry;
    tp.shared().planned_size = 2;
    const tp_arm = burstArm(&trunk, sampled) orelse return error.TestUnexpectedResult;
    try t.expect(!tp_arm.resident);
    try t.expectEqual(@as(usize, hy4_config.verify_rows_max), tp_arm.max_rows);

    // Hosted narrow / suspension verify cap stays strictly at verify_rows_max (8) even when verify_rows_cap=64.
    var plans: hy4_plan.Plans = .{
        .gpa = t.allocator,
        .reach = 4096,
        .kv = .dense,
        .drafter = &st.drafter.?,
    };
    m.plans = &plans;
    defer m.plans = null;
    try t.expectEqual(@as(?usize, hy4_config.verify_rows_max), Spec.narrowVerifyMax(&trunk));
}

test "hy4 solo verify respects remaining tokens, thinking room, width and plain probes" {
    const t = std.testing;
    const v = Kit.Hooks.SoloVerify;
    var p = drafter_rows.Policy.initWithPriors(.{}, 7, .{ .plain_ms = 15 });
    try t.expect(v.startFull(&p, 7, 8, null));
    try t.expect(!v.startFull(&p, 7, 7, null));
    try t.expect(!v.startFull(&p, 7, 8, 7));
    p.range.max_rows = 6;
    try t.expect(!v.startFull(&p, 7, 10, null));
    p.range.max_rows = 8;
    for (0..8) |_| p.gate.observeRound(45, 7);
    try t.expect(v.deferProbe(&p));
    p.gate.since_probe = 39;
    try t.expect(!v.deferProbe(&p));
    p.gate.since_probe = 384;
    try t.expect(!v.deferProbe(&p));
    p.gate.since_probe = 56;
    p.low_stages = 1;
    try t.expect(!v.deferProbe(&p));
    p.low_stages = 0;
    p.cost.streamed = true;
    try t.expect(!v.deferProbe(&p));
    p.cost.streamed = false;
    p.gate.serial_ms = 20;
    try t.expect(!v.deferProbe(&p));
    p.gate.serial_ms = null;
    p.gate.ms = 60 * p.gate.tokens;
    try t.expect(!v.deferProbe(&p));
}

test "hy4 solo burst narrows only uncertain copies and never grows an existing proposal" {
    const t = std.testing;
    const v = Kit.Hooks.SoloVerify;
    const ids: [63]u32 = @splat(1);
    var m: v.Match = .{ .match = .{ .draft = &ids, .suffix = 8 }, .tier = .cursor_resync, .available = 63 };
    try t.expectEqual(@as(usize, 7), v.burst(m, 31, 1, true));
    for (0..8) |n| try t.expectEqual(n, v.burst(m, n, 1, false));
    m.tier = .cursor_direct;
    try t.expectEqual(@as(usize, 31), v.burst(m, 31, 0, true));
    try t.expectEqual(@as(usize, 7), v.burst(m, 31, 1, true));
    m.from_prediction = true;
    try t.expectEqual(@as(usize, 31), v.burst(m, 31, 1, false));
    m.from_prediction = false;
    m.match.suffix = 12;
    try t.expectEqual(@as(usize, 31), v.burst(m, 31, 1, false));
}
