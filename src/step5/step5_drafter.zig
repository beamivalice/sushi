//! Step-5 MTP-3 drafter slot (`arch/drafter.zig` + `drafter_round.Rounds(Hooks)`).
//!
//! A round drafts `1..=3` tokens sequentially through `step5_mtp.Drafter` (layers `92..94` on release),
//! verifies `[t1, drafts...]` through the backbone with a pre-verify mark (`Model.markSpan`),
//! keeps the first `1 + accepted` rows via `Model.rollbackTo` replay when `keep < v.n`,
//! and advances per-request `MtpRequestState` on the verified target residuals via `step5_plan.runSyncCommitted`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk_mod = @import("../trunk.zig");
const spec_types = @import("../spec_types.zig");
const sampler = @import("../sampler.zig");
const drafter_round = @import("../drafter_round.zig");
const step5_drafter_head = @import("step5_drafter_head.zig");
const step5_forward = @import("step5_forward.zig");
const step5_mtp = @import("step5_mtp.zig");
const step5_model = @import("step5_model.zig");
const step5_plan = @import("step5_plan.zig");
const step5_state = @import("step5_state.zig");
const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;
const Generator = @import("../generate.zig").Generator;

pub const kinds = step5_drafter_head.kinds;
pub const head_kind = step5_drafter_head.head_kind;
pub const uses_drafter_rounds = step5_drafter_head.uses_drafter_rounds;
pub const Head = step5_drafter_head.Head;
pub const headOf = step5_drafter_head.headOf;
pub const max_rows = step5_drafter_head.max_rows;
pub const drafterDiag = step5_drafter_head.drafterDiag;
pub const stageBlock = step5_drafter_head.stageBlock;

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
    const cap = @min(max_drafts, d.num_layers);

    var reqs: [step5_mtp.max_batch_slots]*step5_model.Request = undefined;
    for (ctxs, 0..) |ctx, i| {
        const req = step5_state.requestOf(ctx) orelse return error.Step5NoRequest;
        if (req.pos != ctx.cache.step) return error.Step5CachePositionMismatch;
        reqs[i] = req;
    }
    return step5_plan.runDraftBatch(m, d, reqs[0..n], t1s, cap, out);
}

pub fn beginGroupVerify(xfm: *Trunk, ctx: *ForwardCtx, ids: []const u32) !void {
    const st = &xfm.arch_state.step5;
    const m = st.model orelse return error.Step5ModelMissing;
    const scope = m.enterForward(step5_state.requestOf(ctx));
    defer scope.endForward();
    const r = m.req();
    if (r.pos != ctx.cache.step) return error.Step5CachePositionMismatch;
    if (ids.len == 0 or ids.len > max_rows) return error.SpecDecodeUnsupported;
    if (r.verify != null) return error.Step5VerifyOpen;
    if (r.needsReserve(r.pos + ids.len)) {
        try m.reserveFor(@max(ctx.cache.end_tokens, @max(r.reach, r.pos + ids.len)));
    }
    var v: step5_state.Verify = .{
        .mark = if (ids.len > 1) try m.markSpan(ids.len) else null,
        .ids = @splat(0),
        .n = ids.len,
    };
    @memcpy(v.ids[0..ids.len], ids);
    r.verify = v;
}

pub fn finishGroupVerify(xfm: *Trunk, ctx: *ForwardCtx, accepted: usize) !void {
    return Hooks.finish(xfm, ctx, accepted);
}

/// How many trailing tokens of the current forward (`ids.len == n`) should be primed into `MtpRequestState`,
/// skipping early prefill chunks strictly before the final `step5_mtp.prime_tail_max` (512) prompt tokens.
pub fn primeTailWant(xfm: *const Trunk, m: *const step5_model.Model, n: usize, prefill_rest: usize, spliced: bool) usize {
    if (n == 0 or spliced or !m.keep_hidden or xfm.arch_state.step5.drafter == null or mlx.engine.dryOn()) return 0;
    return @min(n, step5_mtp.prime_tail_max -| prefill_rest);
}

/// Syncs `tail_rows` trailing host FP32 backbone residuals `h_tail` (`[tail_rows, H]`) and their matching tail of
/// `ids` into `r.mtp_state` in narrow `<= verify_rows_max` chunks (reusing `r.verify_hiddens_fixed` on Cooler so
/// zero closed-pool allocations or late Metal pipelines occur).
pub fn primeTail(
    xfm: *Trunk,
    m: *step5_model.Model,
    r: *step5_model.Request,
    ids: []const u32,
    h_tail: []const f32,
    tail_rows: usize,
) !void {
    const d = &(xfm.arch_state.step5.drafter orelse return);
    const n_rows = @min(tail_rows, ids.len);
    if (n_rows == 0) return;
    const h_dim: usize = m.config.hidden_size;
    if (h_tail.len < n_rows * h_dim) return error.Step5MtpShapeMismatch;

    const mtp_st = try m.ensureMtpState(r, d.num_layers);
    if (n_rows < ids.len and mtp_st.committed_pos > 0) mtp_st.empty();

    const sync_ids = ids[ids.len - n_rows ..];
    const chunk_max: usize = @intCast(step5_forward.verify_rows_max);
    r.verify_hiddens_len = 0;
    var off: usize = 0;
    while (off < n_rows) : (off += chunk_max) {
        const k = @min(chunk_max, n_rows - off);
        const f32_slice = h_tail[off * h_dim .. (off + k) * h_dim];
        if (r.verify_hiddens_fixed) |fixed| if (mlx.engine.isOurs(fixed)) {
            const dst = std.mem.bytesAsSlice(f32, try mlx.engine.hostWritable(fixed));
            @memcpy(dst[0 .. k * h_dim], f32_slice);
            var h_view = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(h_view);
            try mlx.check(mlx.mlx_slice(
                &h_view,
                fixed,
                &[_]c_int{ 0, 0 },
                2,
                &[_]c_int{ @intCast(k), @intCast(h_dim) },
                2,
                &[_]c_int{ 1, 1 },
                2,
                m.s,
            ));
            try step5_plan.runSyncCommitted(m, d, mtp_st, sync_ids[off .. off + k], h_view);
            continue;
        };
        const h_chunk = try mlx.newData(f32_slice.ptr, &.{ @intCast(k), @intCast(h_dim) }, .float32);
        defer _ = mlx.mlx_array_free(h_chunk);
        try step5_plan.runSyncCommitted(m, d, mtp_st, sync_ids[off .. off + k], h_chunk);
    }
}

/// Primes `r.mtp_state` right after `step5_plan.run` exits its arena in `arch.zig:forward`.
/// Uses `verify_hiddens_fixed` directly when `ids.len <= verify_rows_max` (zero CPU copy) and streams
/// `m.prime_tail_buf` through narrow `<= verify_rows_max` chunks when `ids.len > verify_rows_max`.
pub fn primeAfterForward(
    xfm: *Trunk,
    m: *step5_model.Model,
    r: *step5_model.Request,
    ids: []const u32,
    want_prime: usize,
) !void {
    const d = &(xfm.arch_state.step5.drafter orelse return);
    const tail_n = @min(want_prime, ids.len);
    if (tail_n == 0) return;

    if (comptime @hasField(step5_model.Model, "prime_tail_buf")) {
        if (m.prime_tail_rows > 0) {
            const buf = m.prime_tail_buf orelse return;
            const n_rows = @min(m.prime_tail_rows, tail_n);
            const h_dim: usize = m.config.hidden_size;
            const tail_buf = buf[(m.prime_tail_rows - n_rows) * h_dim .. m.prime_tail_rows * h_dim];
            return primeTail(xfm, m, r, ids, tail_buf, n_rows);
        }
    }

    const vh = m.takeVerifyHiddens(r, ids.len) orelse return;
    defer _ = mlx.mlx_array_free(vh);
    const mtp_st = try m.ensureMtpState(r, d.num_layers);
    if (tail_n < ids.len) {
        if (mtp_st.committed_pos > 0) mtp_st.empty();
        var sub = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sub);
        const h_dim: c_int = @intCast(m.config.hidden_size);
        try mlx.check(mlx.mlx_slice(
            &sub,
            vh,
            &[_]c_int{ @intCast(ids.len - tail_n), 0 },
            2,
            &[_]c_int{ @intCast(ids.len), h_dim },
            2,
            &[_]c_int{ 1, 1 },
            2,
            m.s,
        ));
        return step5_plan.runSyncCommitted(m, d, mtp_st, ids[ids.len - tail_n ..], sub);
    }
    return step5_plan.runSyncCommitted(m, d, mtp_st, ids, vh);
}

pub const Hooks = struct {
    pub const Draft = step5_mtp.Draft;
    pub const row_grammar = @import("../text/row_grammar.zig");
    pub const max_verify_rows: u8 = max_rows;
    pub const diag_env = "SUSHI_STEP5_MTP_ROWS";
    /// Drafts of the widest exact verify block (`max_rows - 1 = 3` for MTP-3).
    pub const copy_narrow: usize = max_rows - 1;
    /// Allow non-exact layouts (BF16 `bf16_split` packs) to gate speculation off via the cost gate.
    pub const gate_non_exact: bool = true;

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
        return step5_plan.runDraftLimit(m, d, t1, max_d);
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
        if (r.verify != null) return error.Step5VerifyOpen;
        if (r.needsReserve(r.pos + ids.len)) {
            try m.reserveFor(@max(ctx.cache.end_tokens, @max(r.reach, r.pos + ids.len)));
        }
        var v: step5_state.Verify = .{
            .mark = if (ids.len > 1) try m.markSpan(ids.len) else null,
            .ids = @splat(0),
            .n = ids.len,
        };
        @memcpy(v.ids[0..ids.len], ids);
        // Set `r.verify` BEFORE running `forwardSplicedServed` so `r.mtp_state` is preserved during verify.
        r.verify = v;
        errdefer step5_state.dropVerifyReq(m, r, false);
        if (xfm.expert_stream) |engine| engine.beginForward();
        defer if (xfm.expert_stream) |engine| engine.finishForward(ids.len);
        const logits = try step5_plan.run(m, ids, null, .all);
        defer _ = mlx.mlx_array_free(logits);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_reshape(&out, logits, &[_]c_int{ 1, @intCast(ids.len), mlx.getShape(logits)[1] }, 3, xfm.s));
        ctx.cache.step = r.pos;
        return out;
    }

    /// Plain 1-row readout when the cost gate or `--max-mtp-ctx` keeps the next round plain too:
    /// runs `.last` readout without hidden-state capture so `finish` skips the 3-layer MTP sync.
    pub fn verifyPlain(xfm: *Trunk, ctx: *ForwardCtx, id: u32) !mlx.mlx_array {
        const st = &xfm.arch_state.step5;
        const m = st.model orelse return error.Step5ModelMissing;
        const scope = m.enterForward(step5_state.requestOf(ctx));
        defer scope.endForward();
        const r = m.req();
        if (r.pos != ctx.cache.step) return error.Step5CachePositionMismatch;
        if (r.verify != null) return error.Step5VerifyOpen;
        if (r.needsReserve(r.pos + 1)) {
            try m.reserveFor(@max(ctx.cache.end_tokens, @max(r.reach, r.pos + 1)));
        }
        var v: step5_state.Verify = .{ .mark = null, .ids = @splat(0), .n = 1 };
        v.ids[0] = id;
        const was_keep = m.keep_hidden;
        m.keep_hidden = false;
        defer m.keep_hidden = was_keep;
        m.dropHidden();
        if (r.mtp_state.committed_pos > 0) r.mtp_state.empty();
        if (xfm.expert_stream) |engine| engine.beginForward();
        defer if (xfm.expert_stream) |engine| engine.finishForward(1);
        const logits = try step5_plan.run(m, &.{id}, null, .last);
        defer _ = mlx.mlx_array_free(logits);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_reshape(&out, logits, &[_]c_int{ 1, 1, mlx.getShape(logits)[1] }, 3, xfm.s));
        r.verify = v;
        ctx.cache.step = r.pos;
        return out;
    }

    pub fn setPlainKeepHidden(xfm: *Trunk, keep: bool) bool {
        const m = xfm.arch_state.step5.model orelse return false;
        const was = m.keep_hidden;
        m.keep_hidden = keep;
        if (!keep and (!m.serves_requests or m.bound != null)) {
            m.dropHidden();
            if (m.req().mtp_state.committed_pos > 0) m.req().mtp_state.empty();
        }
        return was;
    }

    pub fn hasHandover(xfm: *Trunk, ctx: *ForwardCtx) bool {
        const st = &xfm.arch_state.step5;
        const m = st.model orelse return false;
        const r = step5_state.requestOf(ctx) orelse &m.own;
        return m.hasHandover(r);
    }

    /// The round failed between `verify` and `finish`: drops the open verify mark and resets the request + MTP state.
    pub fn abort(xfm: *Trunk, ctx: *ForwardCtx) void {
        const st = &xfm.arch_state.step5;
        const m = st.model orelse return;
        const scope = m.enterForward(step5_state.requestOf(ctx));
        defer scope.endForward();
        step5_state.dropVerifyReq(m, m.req(), true);
        ctx.cache.step = 0;
    }

    /// Keeps the first `accepted + 1` rows of the open verify: rolls back past rejected drafts, replays kept rows,
    /// and catches up `MtpRequestState` on the verified target hiddens.
    pub fn finish(xfm: *Trunk, ctx: *ForwardCtx, accepted: usize) !void {
        const st = &xfm.arch_state.step5;
        const m = st.model orelse return error.Step5ModelMissing;
        const scope = m.enterForward(step5_state.requestOf(ctx));
        defer scope.endForward();
        const r = m.req();
        const v = if (r.verify) |*vp| vp else return error.Step5VerifyNotOpen;
        const keep = 1 + accepted;
        if (keep > v.n) return error.SpecDecodeUnsupported;
        if (keep < v.n) {
            if (xfm.expert_stream) |engine| engine.beginForward();
            defer if (xfm.expert_stream) |engine| engine.finishForward(keep);
            try m.rollbackTo(&v.mark.?, v.ids[0..keep]);
        }
        var done = r.verify.?;
        r.verify = null;
        if (done.mark) |*mk| m.dropMark(mk);

        if (st.drafter) |*d| if (m.takeVerifyHiddens(r, keep)) |vh| {
            defer _ = mlx.mlx_array_free(vh);
            const mtp_st = try m.ensureMtpState(r, d.num_layers);
            try step5_plan.runSyncCommitted(m, d, mtp_st, done.ids[0..keep], vh);
        };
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
        if (rows == 0 or rows > @import("step5_sample_plan.zig").max_verdict_rows or !host.own) return error.SpecDecodeUnsupported;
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

    pub fn stageBlock(xfm: *const Trunk) u32 {
        return step5_drafter_head.stageBlock(xfm);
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
pub const drafterResumeAfterForced = rounds.drafterResumeAfterForced;
