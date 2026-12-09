//! Step-5 MTP-3 drafter slot (`arch/drafter.zig` + `drafter_round.Rounds(Hooks)`).
//!
//! A round drafts `1..=3` tokens sequentially through `step5_mtp.Drafter` (layers `92..94` on release),
//! verifies `[t1, drafts...]` through the backbone with a pre-verify mark (`Model.markSpan`),
//! keeps the first `1 + accepted` rows via `Model.rollbackTo` replay when `keep < v.n`,
//! and advances per-request `MtpRequestState` on the verified target residuals via `step5_plan.runSyncCommitted`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk_mod = @import("../trunk.zig");
const drafter_round = @import("../drafter_round.zig");
const cooler_kit = @import("../arch/cooler_kit.zig");
const step5_drafter_head = @import("step5_drafter_head.zig");
const step5_forward = @import("step5_forward.zig");
const step5_mtp = @import("step5_mtp.zig");
const step5_model = @import("step5_model.zig");
const step5_plan = @import("step5_plan.zig");
const step5_state = @import("step5_state.zig");
const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;

pub const uses_drafter_rounds = step5_drafter_head.uses_drafter_rounds;
pub const max_rows = step5_drafter_head.max_rows;
pub const drafterDiag = step5_drafter_head.drafterDiag;
pub const stageBlock = step5_drafter_head.stageBlock;

const Spec = struct {
    pub const arch_field = "step5";
    pub const state_mod = step5_state;
    pub const plan_mod = step5_plan;
    pub const head_mod = step5_drafter_head;
    pub const Request = step5_model.Request;
    pub const Draft = step5_mtp.Draft;
    pub const Verify = step5_state.Verify;
    pub const max_rows: usize = step5_drafter_head.max_rows;
    pub const max_batch_slots: usize = step5_mtp.max_batch_slots;
    pub const max_verdict_rows: usize = @import("step5_sample_plan.zig").max_verdict_rows;
    pub const diag_env = "SUSHI_STEP5_MTP_ROWS";
    pub const copy_narrow: usize = step5_drafter_head.max_rows - 1;
    pub const gate_non_exact: bool = true;
    pub const ModelMissingErr = error.Step5ModelMissing;
    pub const DrafterMissingErr = error.Step5MtpMissing;
    pub const RowsWidthErr = error.Step5RowsWidth;
    pub const NoRequestErr = error.Step5NoRequest;
    pub const CachePositionMismatchErr = error.Step5CachePositionMismatch;
    pub const VerifyOpenErr = error.Step5VerifyOpen;
    pub const VerifyNotOpenErr = error.Step5VerifyNotOpen;

    pub fn clampBatchDrafts(d: *const step5_mtp.Drafter, max_drafts: usize) usize {
        return @min(max_drafts, d.num_layers);
    }

    pub fn resolveDraftLimit(d: *const step5_mtp.Drafter, limit: ?u32) ?usize {
        return if (limit) |l| @min(@as(usize, l), d.num_layers) else d.num_layers;
    }

    pub fn ensureVerifyReserve(m: *step5_model.Model, r: *step5_model.Request, ctx: *ForwardCtx, need: usize) !void {
        if (r.needsReserve(r.pos + need)) {
            try m.reserveFor(@max(ctx.cache.end_tokens, @max(r.reach, r.pos + need)));
        }
    }

    pub fn onPlainDropHidden(r: *step5_model.Request) void {
        if (r.mtp_state.committed_pos > 0) r.mtp_state.empty();
    }

    pub fn afterFinishVerify(st: *step5_state.State, m: *step5_model.Model, r: *step5_model.Request, kept_ids: []const u32) !void {
        if (st.drafter) |*d| if (m.takeVerifyHiddens(r, kept_ids.len)) |vh| {
            defer _ = mlx.mlx_array_free(vh);
            const mtp_st = try m.ensureMtpState(r, d.num_layers);
            try step5_plan.runSyncCommitted(m, d, mtp_st, kept_ids, vh);
        };
    }

    pub fn widthExact(xfm: *Trunk) bool {
        const m = xfm.arch_state.step5.model orelse return false;
        if (!mlx.engine.isStream(m.s) or !mlx.streamIsGpu(m.s)) return false;
        if (m.quant.trunk == null or m.quant.expert == null) return false;
        if (m.experts) |e| if (e.cache_bias > 0) return false;
        return true;
    }

    pub fn vocab(xfm: *Trunk) usize {
        return if (xfm.arch_state.step5.model) |m| m.config.vocab_size else 0;
    }

    pub fn copyArm(xfm: *Trunk, exact: bool) ?drafter_round.CopyArm {
        const d = xfm.arch_state.step5.drafter orelse return null;
        if (!exact) return null;
        return .{ .exact_rows = step5_drafter_head.max_rows, .block = d.num_layers };
    }

    pub fn narrowVerifyMax(xfm: *Trunk) ?usize {
        const st = &xfm.arch_state.step5;
        const m = st.model orelse return null;
        if (m.plans == null) return null;
        return if (st.drafter != null) step5_drafter_head.max_rows else 1;
    }
};

const Kit = cooler_kit.CoolerDrafter(Spec);

pub const kinds = Kit.kinds;
pub const head_kind = Kit.head_kind;
pub const Head = Kit.Head;
pub const headOf = Kit.headOf;
pub const groupEligible = Kit.groupEligible;
pub const draftBlock = Kit.draftBlock;
pub const draftBatch = Kit.draftBatch;
pub const beginGroupVerify = Kit.beginGroupVerify;
pub const finishGroupVerify = Kit.finishGroupVerify;
pub const Hooks = Kit.Hooks;
pub const rounds = Kit.rounds;
pub const nextDrafterRound = Kit.nextDrafterRound;
pub const drafterResumeAfterForced = Kit.drafterResumeAfterForced;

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
