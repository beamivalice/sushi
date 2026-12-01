//! Step-5-Preview MTP-3 drafter slot (`arch/drafter.zig` + `drafter_round.Rounds(Hooks)`).
//!
//! A round drafts `1..=3` tokens sequentially through `step5_mtp.Drafter` (layers `92..94` on release),
//! verifies `[t1, drafts...]` through the backbone with a pre-verify mark (`Model.mark` / `Model.markSpan`),
//! and keeps the first `1 + accepted` rows by rolling back to the mark and replaying the kept rows (`Model.rollbackTo`).
//!
//! Integration hooks (picked up automatically via comptime `@hasField` / `@hasDecl` once wired into `step5_model.zig`
//! and `step5_plan.zig`, while compiling standalone right now against Phase 1 `step5_model.zig`):
//! - `step5_model.Request.verify: ?step5_state.Verify`
//! - `step5_model.Request.mtp_state: step5_mtp.MtpRequestState`
//! - `step5_model.Request.last_hidden: ?mlx.mlx_array` (un-normed FP32 residual before `model.norm`)
//! - `step5_model.Model.{keep_hidden, dropHidden, hasHandover, takeVerifyHiddens, markSpan, keepRowsApplies, keepRows}`
//! - `step5_plan.{runDraftLimit, runDraftBatch}`
const mlx = @import("../mlx.zig");
const trunk_mod = @import("../trunk.zig");
const spec_types = @import("../spec_types.zig");
const sampler = @import("../sampler.zig");
const drafter_round = @import("../drafter_round.zig");
const step5_mtp = @import("step5_mtp.zig");
const step5_model = @import("step5_model.zig");
const step5_plan = @import("step5_plan.zig");
const step5_state = @import("step5_state.zig");
const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;
const Generator = @import("../generate.zig").Generator;

pub const kinds = [_]spec_types.Kind{.mtp};
pub const head_kind: spec_types.Kind = .mtp;

/// Step-5 MTP-3 drafts over the model's own embedding table and per-request `MtpRequestState`.
pub const Head = *Trunk;

pub fn headOf(xfm: *Trunk, mtp_enabled: bool, _: ?*anyopaque) ?Head {
    if (!mtp_enabled) return null;
    return if (xfm.arch_state.step5.model != null and xfm.arch_state.step5.drafter != null) xfm else null;
}

/// Widest verify block for MTP-3: pending token `t1` plus up to `step5_mtp.max_layers` (3) drafted tokens.
pub const max_rows: usize = 1 + step5_mtp.max_layers;

pub fn groupEligible(gen: *const Generator) bool {
    if (!gen.drafter_on or gen.done or gen.spec_disabled_runtime) return false;
    if (gen.sampling.constraint != null or sampler.penaltyActive(gen.sampling)) return false;
    if (gen.sampling.think_bound != null or gen.sampling.call_force != null) return false;
    return !gen.samplesSync();
}

pub fn draftBlock(xfm: *Trunk, ctx: *ForwardCtx, t1: u32) !Hooks.Draft {
    return Hooks.draft(xfm, ctx, t1);
}

pub fn draftBatch(
    xfm: *Trunk,
    ctxs: []const *ForwardCtx,
    t1s: []const u32,
    max_drafts: usize,
    out: []Hooks.Draft,
) !void {
    const st = &xfm.arch_state.step5;
    const m = st.model orelse return error.Step5ModelMissing;
    const d = &(st.drafter orelse return error.Step5MtpMissing);
    const n = ctxs.len;
    if (n == 0 or n > step5_mtp.max_batch_slots or t1s.len != n or out.len != n) return error.Step5RowsWidth;

    if (comptime @hasDecl(step5_plan, "runDraftBatch")) {
        var reqs: [step5_mtp.max_batch_slots]*step5_model.Request = undefined;
        for (ctxs, 0..) |ctx, i| {
            const req = step5_state.requestOf(ctx) orelse return error.Step5NoRequest;
            if (req.pos != ctx.cache.step) return error.Step5CachePositionMismatch;
            reqs[i] = req;
        }
        return step5_plan.runDraftBatch(m, d, reqs[0..n], t1s, max_drafts, out);
    }

    var mtp_states: [step5_mtp.max_batch_slots]*step5_mtp.MtpRequestState = undefined;
    var h_targets: [step5_mtp.max_batch_slots]mlx.mlx_array = undefined;
    for (ctxs, 0..) |ctx, i| {
        const req = step5_state.requestOf(ctx) orelse &m.own;
        if (req.pos != ctx.cache.step) return error.Step5CachePositionMismatch;
        mtp_states[i] = try ensureMtpState(st, m, ctx, req);
        h_targets[i] = handoverHidden(st, req) orelse return error.Step5MtpNoHandover;
    }
    return d.draftBatch(m, mtp_states[0..n], t1s, h_targets[0..n], max_drafts, out);
}

pub fn beginGroupVerify(xfm: *Trunk, ctx: *ForwardCtx, ids: []const u32) !void {
    const st = &xfm.arch_state.step5;
    const m = st.model orelse return error.Step5ModelMissing;
    const scope = m.enterForward(step5_state.requestOf(ctx));
    defer scope.endForward();
    const r = m.req();
    if (r.pos != ctx.cache.step) return error.Step5CachePositionMismatch;
    if (ids.len == 0 or ids.len > max_rows) return error.SpecDecodeUnsupported;
    const v_slot = verifySlot(st, r);
    if (v_slot.* != null) return error.Step5VerifyOpen;
    var v: step5_state.Verify = .{
        .mark = if (ids.len > 1) try markForSpan(m, ids.len) else null,
        .ids = @splat(0),
        .n = ids.len,
    };
    @memcpy(v.ids[0..ids.len], ids);
    v_slot.* = v;
}

pub fn finishGroupVerify(xfm: *Trunk, ctx: *ForwardCtx, accepted: usize) !void {
    return Hooks.finish(xfm, ctx, accepted);
}

pub const Hooks = struct {
    pub const Draft = step5_mtp.Draft;
    pub const row_grammar = @import("../row_grammar.zig");
    pub const max_verify_rows: u8 = max_rows;
    pub const diag_env = "SUSHI_STEP5_MTP_ROWS";
    /// Drafts of the widest exact verify block (`max_rows - 1 = 3` for MTP-3).
    pub const copy_narrow: usize = max_rows - 1;

    pub fn draft(xfm: *Trunk, ctx: *ForwardCtx, t1: u32) !Draft {
        return draftMeasured(xfm, ctx, t1, null, null);
    }

    pub fn draftMeasured(
        xfm: *Trunk,
        ctx: *ForwardCtx,
        t1: u32,
        limit: ?u32,
        meter: ?*@import("../round_meter.zig").RoundMeter,
    ) !Draft {
        _ = meter;
        const st = &xfm.arch_state.step5;
        const m = st.model orelse return error.Step5ModelMissing;
        const d = &(st.drafter orelse return error.Step5MtpMissing);
        const scope = m.enterForward(step5_state.requestOf(ctx));
        defer scope.endForward();
        const r = m.req();
        if (r.pos != ctx.cache.step) return error.Step5CachePositionMismatch;
        const max_d: usize = if (limit) |l| @min(@as(usize, l), d.num_layers) else d.num_layers;
        if (comptime @hasDecl(step5_plan, "runDraftLimit")) {
            return step5_plan.runDraftLimit(m, d, t1, max_d);
        }
        const mtp_st = try ensureMtpState(st, m, ctx, r);
        const h_target = handoverHidden(st, r);
        return d.draftBlock(m, mtp_st, t1, h_target, max_d);
    }

    /// Advances the request by `ids` (`[t1, drafts...]`) with a mark before them, which `finish` returns to;
    /// returns every row's logits, f32 `[1, L, vocab]`.
    pub fn verify(xfm: *Trunk, ctx: *ForwardCtx, ids: []const u32) !mlx.mlx_array {
        const st = &xfm.arch_state.step5;
        const m = st.model orelse return error.Step5ModelMissing;
        const scope = m.enterForward(step5_state.requestOf(ctx));
        defer scope.endForward();
        const r = m.req();
        if (r.pos != ctx.cache.step) return error.Step5CachePositionMismatch;
        if (ids.len == 0 or ids.len > max_rows) return error.SpecDecodeUnsupported;
        const v_slot = verifySlot(st, r);
        if (v_slot.* != null) return error.Step5VerifyOpen;
        var v: step5_state.Verify = .{
            .mark = if (ids.len > 1) try markForSpan(m, ids.len) else null,
            .ids = @splat(0),
            .n = ids.len,
        };
        errdefer if (v.mark) |*mk| m.dropMark(mk);
        @memcpy(v.ids[0..ids.len], ids);
        if (xfm.expert_stream) |engine| engine.beginForward();
        defer if (xfm.expert_stream) |engine| engine.finishForward(ids.len);
        const logits = try step5_plan.run(m, ids, null, .all);
        defer _ = mlx.mlx_array_free(logits);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_reshape(&out, logits, &[_]c_int{ 1, @intCast(ids.len), mlx.getShape(logits)[1] }, 3, xfm.s));
        v_slot.* = v;
        ctx.cache.step = r.pos;
        return out;
    }

    pub fn verifyPlain(xfm: *Trunk, ctx: *ForwardCtx, id: u32) !mlx.mlx_array {
        const st = &xfm.arch_state.step5;
        const m = st.model orelse return error.Step5ModelMissing;
        const scope = m.enterForward(step5_state.requestOf(ctx));
        defer scope.endForward();
        const r = m.req();
        if (r.pos != ctx.cache.step) return error.Step5CachePositionMismatch;
        const v_slot = verifySlot(st, r);
        if (v_slot.* != null) return error.Step5VerifyOpen;
        var v: step5_state.Verify = .{ .mark = null, .ids = @splat(0), .n = 1 };
        v.ids[0] = id;
        const was_keep = setModelKeepHidden(m, false);
        defer _ = setModelKeepHidden(m, was_keep);
        dropModelHidden(st, m);
        if (xfm.expert_stream) |engine| engine.beginForward();
        defer if (xfm.expert_stream) |engine| engine.finishForward(1);
        const logits = try step5_plan.run(m, &.{id}, null, .last);
        defer _ = mlx.mlx_array_free(logits);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_reshape(&out, logits, &[_]c_int{ 1, 1, mlx.getShape(logits)[1] }, 3, xfm.s));
        v_slot.* = v;
        ctx.cache.step = r.pos;
        return out;
    }

    pub fn setPlainKeepHidden(xfm: *Trunk, keep: bool) bool {
        const st = &xfm.arch_state.step5;
        const m = st.model orelse return false;
        const was = setModelKeepHidden(m, keep);
        if (!keep and (!m.serves_requests or m.bound != null)) dropModelHidden(st, m);
        return was;
    }

    pub fn hasHandover(xfm: *Trunk, ctx: *ForwardCtx) bool {
        const st = &xfm.arch_state.step5;
        const m = st.model orelse return false;
        const r = step5_state.requestOf(ctx) orelse &m.own;
        if (comptime @hasDecl(step5_model.Model, "hasHandover")) return m.hasHandover(r);
        if (handoverHidden(st, r) != null) return true;
        if (step5_state.mtpStateOf(st, ctx)) |ms| return ms.has_tail[0];
        return false;
    }

    /// The round failed between `verify` and `finish`: drops the open verify mark and resets the request + MTP state.
    pub fn abort(xfm: *Trunk, ctx: *ForwardCtx) void {
        const st = &xfm.arch_state.step5;
        const m = st.model orelse return;
        const scope = m.enterForward(step5_state.requestOf(ctx));
        defer scope.endForward();
        step5_state.dropVerifyReq(m, st, m.req(), true);
        if (step5_state.mtpStateOf(st, ctx)) |ms| ms.reset();
        ctx.cache.step = 0;
    }

    /// Keeps the first `accepted + 1` rows of the open verify: rolls back past rejected drafts, replays kept rows,
    /// and catches up `MtpRequestState` when target verify hiddens are available.
    pub fn finish(xfm: *Trunk, ctx: *ForwardCtx, accepted: usize) !void {
        const st = &xfm.arch_state.step5;
        const m = st.model orelse return error.Step5ModelMissing;
        const scope = m.enterForward(step5_state.requestOf(ctx));
        defer scope.endForward();
        const r = m.req();
        const v_slot = verifySlot(st, r);
        const v = if (v_slot.*) |*vp| vp else return error.Step5VerifyNotOpen;
        const keep = 1 + accepted;
        if (keep > v.n) return error.SpecDecodeUnsupported;
        if (keep < v.n) {
            if (comptime @hasDecl(step5_model.Model, "keepRowsApplies") and @hasDecl(step5_model.Model, "keepRows")) {
                if (Hooks.widthExact(xfm) and m.keepRowsApplies(&v.mark.?, keep)) {
                    try m.keepRows(&v.mark.?, keep);
                } else {
                    if (xfm.expert_stream) |engine| engine.beginForward();
                    defer if (xfm.expert_stream) |engine| engine.finishForward(keep);
                    try m.rollbackTo(&v.mark.?, v.ids[0..keep]);
                }
            } else {
                if (xfm.expert_stream) |engine| engine.beginForward();
                defer if (xfm.expert_stream) |engine| engine.finishForward(keep);
                try m.rollbackTo(&v.mark.?, v.ids[0..keep]);
            }
        }
        var done = v_slot.*.?;
        v_slot.* = null;
        if (done.mark) |*mk| m.dropMark(mk);

        if (comptime @hasDecl(step5_model.Model, "takeVerifyHiddens")) {
            if (st.drafter) |*d| if (m.takeVerifyHiddens(r, keep)) |vh| {
                defer _ = mlx.mlx_array_free(vh);
                const mtp_st = try ensureMtpState(st, m, ctx, r);
                try mtp_st.syncCommitted(d, m, done.ids[0..keep], vh);
            };
        }
        ctx.cache.step = r.pos;
    }

    /// True on STQ Cooler GPU loads without expert-cache bias where verify rows match single-row decode arithmetic.
    pub fn widthExact(xfm: *Trunk) bool {
        const m = xfm.arch_state.step5.model orelse return false;
        if (!mlx.engine.isStream(m.s) or !mlx.streamIsGpu(m.s)) return false;
        if (m.quant.trunk == null or m.quant.expert == null) return false;
        if (m.experts) |e| if (e.cache_bias > 0) return false;
        return true;
    }

    pub fn verdictStream(_: *Trunk, s: mlx.mlx_stream) mlx.mlx_stream {
        return s;
    }

    pub fn sampledDraws(sampling: sampler.SamplingParams, logits: mlx.mlx_array, rows: usize, s: mlx.mlx_stream) !mlx.mlx_array {
        const host = mlx.engine.enter(s);
        defer host.end();
        if (rows > max_rows or !host.own) return error.SpecDecodeUnsupported;
        var masked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(masked);
        if (sampling.suppress_mask) |mk| try sampler.applySuppressMask(&masked, logits, mk, s);
        const rows2d = try spec_types.verifyRows2d(if (sampling.suppress_mask != null) masked else logits, @intCast(rows - 1), s);
        defer _ = mlx.mlx_array_free(rows2d);
        return sampler.engineDraws(rows2d, sampling, s);
    }

    pub fn vocab(xfm: *Trunk) usize {
        return if (xfm.arch_state.step5.model) |m| m.config.vocab_size else 0;
    }

    pub fn stageBlock(xfm: *Trunk) u32 {
        if (xfm.arch_state.step5.drafter) |d| return @intCast(d.num_layers);
        if (xfm.arch_state.step5.model) |m| if (m.config.num_nextn_predict_layers > 0) {
            return @min(m.config.num_nextn_predict_layers, @as(u32, step5_mtp.max_layers));
        };
        return @intCast(step5_mtp.max_layers);
    }

    pub fn copyArm(xfm: *Trunk) ?drafter_round.CopyArm {
        const d = xfm.arch_state.step5.drafter orelse return null;
        if (!Hooks.widthExact(xfm)) return null;
        return .{ .exact_rows = max_rows, .block = d.num_layers };
    }

    pub fn narrowVerifyMax(xfm: *Trunk) ?usize {
        const st = &xfm.arch_state.step5;
        const m = st.model orelse return null;
        if (m.plans == null) return null;
        return if (st.drafter != null) max_rows else 1;
    }
};

pub const rounds = drafter_round.Rounds(Hooks);
pub const drafter_rounds = rounds;
pub const nextDrafterRound = rounds.nextDrafterRound;

// ── Integration Hook Bridges ─────────────────────────────────────────────────────────────────────

fn verifySlot(st: *step5_state.State, r: *step5_model.Request) *?step5_state.Verify {
    if (comptime @hasField(step5_model.Request, "verify")) return &r.verify;
    return &st.verify;
}

fn handoverHidden(st: *const step5_state.State, r: *const step5_model.Request) ?mlx.mlx_array {
    if (comptime @hasField(step5_model.Request, "last_hidden")) return r.last_hidden;
    return st.last_hidden;
}

fn ensureMtpState(
    st: *step5_state.State,
    m: *step5_model.Model,
    ctx: *const ForwardCtx,
    r: *step5_model.Request,
) !*step5_mtp.MtpRequestState {
    if (comptime @hasField(step5_model.Request, "mtp_state")) return &r.mtp_state;
    if (step5_state.mtpOf(ctx)) |ms| return ms;
    const d = &(st.drafter orelse return error.Step5MtpMissing);
    if (st.mtp_own == null) {
        st.mtp_own = d.newState(m.config, r.kv);
    }
    return &st.mtp_own.?;
}

fn markForSpan(m: *step5_model.Model, span: usize) !step5_model.Model.Mark {
    if (comptime @hasDecl(step5_model.Model, "markSpan")) return m.markSpan(span);
    return m.mark();
}

fn setModelKeepHidden(m: *step5_model.Model, keep: bool) bool {
    if (comptime @hasField(step5_model.Model, "keep_hidden")) {
        const was = m.keep_hidden;
        m.keep_hidden = keep;
        return was;
    }
    return false;
}

fn dropModelHidden(st: *step5_state.State, m: *step5_model.Model) void {
    if (comptime @hasDecl(step5_model.Model, "dropHidden")) {
        m.dropHidden();
        return;
    }
    if (st.last_hidden) |h| {
        _ = mlx.mlx_array_free(h);
        st.last_hidden = null;
    }
}
