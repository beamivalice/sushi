//! Flash-Next (`qwen4_exp`) top-level forward coordinator: prefill, serial/batched decode,
//! and grouped verify rows over acyclic subsystem leaves (`qwen4_common`, `qwen4_attn_kernels`,
//! `qwen4_attn`, `qwen4_moe`, `qwen4_mtp`, `qwen4_hc`, `qwen4_gdn`, `qwen4_qsa*`).

const std = @import("std");
const builtin = @import("builtin");
const sushi_exl3 = @import("sushi_exl3");
const mlx = @import("../mlx.zig");
const trunk_mod = @import("../trunk.zig");
const trunk_ops = @import("../trunk_ops.zig");
const linear_mod = @import("../linear.zig");
const forward_diag = @import("../forward_diag.zig");
const arch_state_mod = @import("../arch/handle.zig");
const model_handle = @import("../model_handle.zig");
const mtp_mod = @import("../mtp.zig");
const verify_moe = @import("../verify_moe.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const api = @import("../tensor/api.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_attn = @import("qwen4_attn.zig");
const qwen4_offload = @import("qwen4_offload.zig");
const qwen4_moe = @import("qwen4_moe.zig");
const qwen4_config = @import("qwen4_config.zig");
const qwen4_gdn = @import("qwen4_gdn.zig");
const qwen4_state = @import("qwen4_state.zig");
const qwen4_hc = @import("qwen4_hc.zig");
const qwen4_ssm_group = @import("qwen4_ssm_group.zig");
const qwen4_plan = @import("qwen4_plan_exec.zig");
const qwen4_store = @import("qwen4_store.zig");
const qwen4_loop = @import("qwen4_loop.zig");
const qwen4_loop_rt = @import("qwen4_loop_rt.zig");
const qwen4_qsa = @import("qwen4_qsa.zig");
const qwen4_qsa_select = @import("qwen4_qsa_select.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const loop_spec = @import("../loop_spec.zig");

const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;
const HcPending = qwen4_hc.HcPending;
const MAX_BATCH_ROWS = trunk_mod.MAX_BATCH_ROWS;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const SsmMergeKind = trunk_mod.SsmMergeKind;

const capturePrefillHidden = trunk_mod.capturePrefillHidden;
const capturePrefillHiddenLast = trunk_mod.capturePrefillHiddenLast;
const decodeProfileEnabled = trunk_mod.decodeProfileEnabled;
const decodeRowsProjection = trunk_mod.decodeRowsProjection;
const diagEnvOnCached = trunk_mod.diagEnvOnCached;
const layerCap = trunk_mod.layerCap;
const log = trunk_mod.log;
const materializedOwnedCopy = trunk_mod.materializedOwnedCopy;
const moeDumpBeginForward = trunk_mod.moeDumpBeginForward;
const moeDumpForwardDone = trunk_mod.moeDumpForwardDone;
const moeRouterFusedEnabled = trunk_mod.moeRouterFusedEnabled;
const sliceBatchRows = Trunk.sliceBatchRows;
const splitSpecCaptures = trunk_mod.splitSpecCaptures;
const ssmBindSlotRefs = qwen4_ssm_group.ssmBindSlotRefs;
const ssmBindTickState = qwen4_ssm_group.ssmBindTickState;
const ssmFreeMergedLayer = trunk_mod.ssmFreeMergedLayer;
const ssmFreeSpecCapture = trunk_mod.ssmFreeSpecCapture;
const ssmSplitAll = qwen4_ssm_group.ssmSplitAll;
const standinRef = trunk_mod.standinRef;

const Qwen4AttnProf = qwen4_common.Qwen4AttnProf;
const Qwen4FwdProf = qwen4_common.Qwen4FwdProf;
const Qwen4Trace = qwen4_common.Qwen4Trace;
const beginMropeChunk = qwen4_common.beginMropeChunk;
const endMropeChunk = qwen4_common.endMropeChunk;
const hcStreamMean = qwen4_common.hcStreamMean;
const qwen4Standin = qwen4_common.qwen4Standin;
const verifyLmHeadProjection = qwen4_common.verifyLmHeadProjection;

const attnDecodeRows = qwen4_attn.attnDecodeRows;
const attnVerifyRows = qwen4_attn.attnVerifyRows;
const gatedDeltaNet = qwen4_attn.gatedDeltaNet;
const gdnDecodeRows = qwen4_attn.gdnDecodeRows;
const gdnVerifyRows = qwen4_attn.gdnVerifyRows;
const qwen4AttnWith = qwen4_attn.qwen4AttnWith;

const DeferredQwenMoe = qwen4_moe.DeferredQwenMoe;
const StreamGdnUndo = qwen4_moe.StreamGdnUndo;
const forwardDenseMlpRows = qwen4_moe.forwardDenseMlpRows;
const streamedSuccessorSafe = qwen4_moe.streamedSuccessorSafe;
const verifyQwenMoe = qwen4_moe.verifyQwenMoe;

const VisitInfo = struct {
    layer_idx: usize,
    pass: usize,
    lora: ?*const qwen4_common.LayerLoraGpu,
    is_core_entry: bool,
    is_core_exit: bool,
    in_core: bool,
    mixer_idx: ?usize,
};

fn visitInfo(lp_opt: ?*const qwen4_loop_rt.LoopRuntime, visit: usize) VisitInfo {
    const lp = lp_opt orelse return .{
        .layer_idx = visit,
        .pass = 0,
        .lora = null,
        .is_core_entry = false,
        .is_core_exit = false,
        .in_core = false,
        .mixer_idx = null,
    };
    const cs: usize = lp.meta.core_start;
    const ce: usize = lp.meta.core_end;
    const cl: usize = lp.meta.coreLen();
    const depth: usize = lp.depth;
    if (visit < cs) {
        return .{ .layer_idx = visit, .pass = 0, .lora = null, .is_core_entry = false, .is_core_exit = false, .in_core = false, .mixer_idx = null };
    }
    if (visit < cs + depth * cl) {
        const rel = visit - cs;
        const pass = rel / cl;
        const lid = cs + rel % cl;
        return .{
            .layer_idx = lid,
            .pass = pass,
            .lora = if (pass > 0) lp.coreLoraAt(pass, lid) else null,
            .is_core_entry = lid == cs,
            .is_core_exit = lid == ce - 1,
            .in_core = true,
            .mixer_idx = lp.meta.mixerIndexOf(@intCast(lid)),
        };
    }
    const lid = visit - (depth - 1) * cl;
    return .{
        .layer_idx = lid,
        .pass = 0,
        .lora = lp.codaLoraAt(lid),
        .is_core_entry = false,
        .is_core_exit = false,
        .in_core = false,
        .mixer_idx = null,
    };
}

const RowLoopState = struct {
    anchor: mlx.mlx_array = .{ .ctx = null },
    s_prev: mlx.mlx_array = .{ .ctx = null },
    cd_ref: mlx.mlx_array = .{ .ctx = null },
    taps: [qwen4_loop.max_mixer_layers]mlx.mlx_array = @splat(.{ .ctx = null }),
    next_taps: [qwen4_loop.max_mixer_layers]mlx.mlx_array = @splat(.{ .ctx = null }),

    fn deinit(self: *RowLoopState) void {
        inline for (.{ &self.anchor, &self.s_prev, &self.cd_ref }) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
            a.* = .{ .ctx = null };
        }
        for (&self.taps) |*a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
            a.* = .{ .ctx = null };
        }
        for (&self.next_taps) |*a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
            a.* = .{ .ctx = null };
        }
    }

    fn setRef(dst: *mlx.mlx_array, src: mlx.mlx_array) !void {
        var next = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(next);
        try mlx.check(mlx.mlx_array_set(&next, src));
        if (dst.ctx != null) _ = mlx.mlx_array_free(dst.*);
        dst.* = next;
    }

    fn rotateTaps(self: *RowLoopState, count: usize) void {
        for (0..count) |i| {
            if (self.taps[i].ctx != null) _ = mlx.mlx_array_free(self.taps[i]);
            self.taps[i] = self.next_taps[i];
            self.next_taps[i] = .{ .ctx = null };
        }
    }

    fn clearCoreScratch(self: *RowLoopState, count: usize) void {
        inline for (.{ &self.anchor, &self.s_prev }) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
            a.* = .{ .ctx = null };
        }
        for (0..count) |i| {
            if (self.taps[i].ctx != null) _ = mlx.mlx_array_free(self.taps[i]);
            self.taps[i] = .{ .ctx = null };
            if (self.next_taps[i].ctx != null) _ = mlx.mlx_array_free(self.next_taps[i]);
            self.next_taps[i] = .{ .ctx = null };
        }
    }
};

/// Swaps the folded slice into `lw` for this visit (adapted passes/coda) and returns a
/// restore closure state: `true` when the slice must be restored to stock at visit end.
/// Leaves `lw` untouched when no folded trunk is active. Zero GPU work (field copies only).
fn bindFoldedVisit(lp_opt: ?*const qwen4_loop_rt.LoopRuntime, lw: *trunk_mod.MoeLayerWeights, vi: VisitInfo) bool {
    const lp = lp_opt orelse return false;
    if (!lp.folded_active) return false;
    const folded_here = if (vi.pass >= 1) lp.coreFoldedAt(vi.pass, vi.layer_idx) else if (vi.layer_idx >= lp.meta.core_end) lp.codaFoldedAt(vi.layer_idx) else false;
    if (!folded_here) return false;
    lp.applyFoldedVisit(lw, vi.layer_idx, vi.pass, true);
    return true;
}

fn restoreFoldedVisit(lp_opt: ?*const qwen4_loop_rt.LoopRuntime, lw: *trunk_mod.MoeLayerWeights, vi: VisitInfo) void {
    const lp = lp_opt orelse return;
    lp.applyFoldedVisit(lw, vi.layer_idx, vi.pass, false);
}

fn activeLoopOf(self: *const Trunk) ?*const qwen4_loop_rt.LoopRuntime {
    const lp = qwen4_state.ofConst(self).loop orelse return null;
    return if (lp.isActive()) lp else null;
}

fn thinkingMaskForCtx(ctx: *const ForwardCtx) u32 {
    const et = ctx.enable_thinking;
    return if (loop_spec.cdApplies(et orelse true, et != null)) 0xFFFF_FFFF else 0;
}

/// Applies pre-visit loop hooks (`anchor` capture on pass 0 core entry, `applyEntry` on pass >= 1 core entry,
/// and `applyCrossMixInto` on pass >= 1 mixer layers). Flushes `pending` only when needed.
fn loopBeforeVisit(
    self: *Trunk,
    lp: *const qwen4_loop_rt.LoopRuntime,
    vi: VisitInfo,
    st: *RowLoopState,
    h: *mlx.mlx_array,
    pending: *?HcPending,
    batch: c_int,
    seq_len: c_int,
) !void {
    if (!vi.in_core) return;
    if (vi.is_core_entry) {
        try qwen4_hc.hcFlush(self, h, batch, seq_len, pending);
        if (vi.pass == 0) {
            try RowLoopState.setRef(&st.anchor, h.*);
        } else {
            const entered = try lp.applyEntry(self.s, st.anchor, st.s_prev, vi.pass);
            _ = mlx.mlx_array_free(h.*);
            h.* = entered;
        }
    }
    if (vi.pass >= 1) if (vi.mixer_idx) |midx| {
        try qwen4_hc.hcFlush(self, h, batch, seq_len, pending);
        const m_src = switch (lp.meta.mixer_source) {
            .core_exit => st.s_prev,
            .layer_tap => st.taps[midx],
        };
        try lp.applyCrossMixInto(self.s, h, m_src, vi.layer_idx, vi.pass);
    };
}

/// Applies post-visit loop hooks (`layer_tap` capture, `s_prev`/`cd_ref` capture at core exit, and
/// single-row `applyLoopCd` at final core pass exit when `apply_cd_here` is true).
fn loopAfterVisit(
    self: *Trunk,
    lp: *const qwen4_loop_rt.LoopRuntime,
    vi: VisitInfo,
    st: *RowLoopState,
    h: *mlx.mlx_array,
    pending: *?HcPending,
    batch: c_int,
    seq_len: c_int,
    thinking_mask: u32,
    apply_cd_here: bool,
) !void {
    if (!vi.in_core) return;
    if (lp.meta.mixer_source == .layer_tap and vi.pass + 1 < lp.depth) {
        if (vi.mixer_idx) |midx| {
            try qwen4_hc.hcFlush(self, h, batch, seq_len, pending);
            try RowLoopState.setRef(&st.next_taps[midx], h.*);
        }
    }
    if (!vi.is_core_exit) return;
    try qwen4_hc.hcFlush(self, h, batch, seq_len, pending);
    const cd_ref_pass = loop_spec.cdRefPass(lp.cd_omega, lp.cd_ref, lp.depth);
    if (cd_ref_pass != null and cd_ref_pass.? == vi.pass) {
        try RowLoopState.setRef(&st.cd_ref, h.*);
    }
    if (vi.pass + 1 < lp.depth) {
        try RowLoopState.setRef(&st.s_prev, h.*);
        if (lp.meta.mixer_source == .layer_tap) st.rotateTaps(lp.meta.mixer_layers_len);
    } else {
        st.clearCoreScratch(lp.meta.mixer_layers_len);
        if (apply_cd_here and st.cd_ref.ctx != null) {
            try lp.applyLoopCdInto(self.s, h, st.cd_ref, thinking_mask);
            _ = mlx.mlx_array_free(st.cd_ref);
            st.cd_ref = .{ .ctx = null };
        }
    }
}

/// Concatenates `arrs[0..n]` (`[1, seq_i, hc * D]`) along axis 1 into `[1, total_tokens, hc * D]`.
fn concatAxis1(s: mlx.mlx_stream, arrs: []const mlx.mlx_array) !mlx.mlx_array {
    const vec = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 1, s));
    return out;
}

/// Replaces each `row.h` in `live` with its `[1, row.seq, hc * D]` slice along axis 1 of `joined`.
fn scatterAxis1ToRows(s: mlx.mlx_stream, joined: mlx.mlx_array, live: anytype) !void {
    const hc_d = mlx.getShape(joined)[2];
    var off: c_int = 0;
    for (live) |*row| {
        var sl = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(sl);
        try mlx.check(mlx.mlx_slice(&sl, joined, &.{ 0, off, 0 }, 3, &.{ 1, off + row.seq, hc_d }, 3, &.{ 1, 1, 1 }, 3, s));
        _ = mlx.mlx_array_free(row.h);
        row.h = sl;
        off += row.seq;
    }
}

/// Batched pre-visit loop hooks (`anchor` capture, `applyEntryIntoPrev` on pass >= 1 core entry,
/// and `applyCrossMixInto` on pass >= 1 mixer layers) across `live` slots of arbitrary `row.seq`.
/// Runs ONE GPU dispatch chain over `[1, sum(row.seq), hc * D]` when `live.len >= 2` (bit-exact with L=1).
fn loopBeforeVisitBatched(
    self: *Trunk,
    lp: *const qwen4_loop_rt.LoopRuntime,
    vi: VisitInfo,
    live: anytype,
    loop_sts: []RowLoopState,
) !void {
    if (!vi.in_core) return;
    const n = live.len;
    if (n == 1) {
        self.fwd_gen = live[0].generation;
        return loopBeforeVisit(self, lp, vi, &loop_sts[0], &live[0].h, &live[0].pending, 1, live[0].seq);
    }
    if (vi.is_core_entry) {
        for (live, 0..) |*row, i| {
            self.fwd_gen = row.generation;
            try qwen4_hc.hcFlush(self, &row.h, 1, row.seq, &row.pending);
            if (vi.pass == 0) try RowLoopState.setRef(&loop_sts[i].anchor, row.h);
        }
        if (vi.pass >= 1) {
            var a_arrs: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
            var p_arrs: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
            for (0..n) |i| {
                a_arrs[i] = loop_sts[i].anchor;
                p_arrs[i] = loop_sts[i].s_prev;
            }
            const a_cat = try concatAxis1(self.s, a_arrs[0..n]);
            defer _ = mlx.mlx_array_free(a_cat);
            var p_cat = try concatAxis1(self.s, p_arrs[0..n]);
            defer if (p_cat.ctx != null) {
                _ = mlx.mlx_array_free(p_cat);
            };
            try lp.applyEntryIntoPrev(self.s, a_cat, &p_cat, vi.pass);
            try scatterAxis1ToRows(self.s, p_cat, live);
        }
    }
    if (vi.pass >= 1) if (vi.mixer_idx) |midx| {
        var h_arrs: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
        var m_arrs: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
        for (live, 0..) |*row, i| {
            self.fwd_gen = row.generation;
            try qwen4_hc.hcFlush(self, &row.h, 1, row.seq, &row.pending);
            h_arrs[i] = row.h;
            m_arrs[i] = switch (lp.meta.mixer_source) {
                .core_exit => loop_sts[i].s_prev,
                .layer_tap => loop_sts[i].taps[midx],
            };
        }
        var h_cat = try concatAxis1(self.s, h_arrs[0..n]);
        defer if (h_cat.ctx != null) {
            _ = mlx.mlx_array_free(h_cat);
        };
        const m_cat = try concatAxis1(self.s, m_arrs[0..n]);
        defer _ = mlx.mlx_array_free(m_cat);
        try lp.applyCrossMixInto(self.s, &h_cat, m_cat, vi.layer_idx, vi.pass);
        try scatterAxis1ToRows(self.s, h_cat, live);
    };
}

/// Batched post-visit loop hooks. Mixed batches wider than the Metal mask apply LoopCD
/// per slot so a thinking prefix cannot activate non-thinking tokens past bit 31.
fn loopAfterVisitBatched(
    self: *Trunk,
    lp: *const qwen4_loop_rt.LoopRuntime,
    vi: VisitInfo,
    live: anytype,
    loop_sts: []RowLoopState,
) !void {
    if (!vi.in_core) return;
    const n = live.len;
    if (n == 1) {
        self.fwd_gen = live[0].generation;
        return loopAfterVisit(self, lp, vi, &loop_sts[0], &live[0].h, &live[0].pending, 1, live[0].seq, thinkingMaskForCtx(live[0].ctx), true);
    }
    for (live, 0..) |*row, i| {
        self.fwd_gen = row.generation;
        try loopAfterVisit(self, lp, vi, &loop_sts[i], &row.h, &row.pending, 1, row.seq, 0, false);
    }
    if (vi.is_core_exit and vi.pass + 1 == lp.depth and loop_sts[0].cd_ref.ctx != null) {
        defer for (loop_sts[0..n]) |*st| {
            if (st.cd_ref.ctx != null) _ = mlx.mlx_array_free(st.cd_ref);
            st.cd_ref = .{ .ctx = null };
        };
        var total_tokens: usize = 0;
        var all_think = true;
        var any_think = false;
        var mask: u32 = 0;
        for (live) |row| {
            const th = thinkingMaskForCtx(row.ctx) != 0;
            if (th) any_think = true else all_think = false;
            const w: usize = @intCast(row.seq);
            if (th and total_tokens < 32) {
                var t: usize = 0;
                while (t < w and total_tokens + t < 32) : (t += 1) {
                    mask |= (@as(u32, 1) << @intCast(total_tokens + t));
                }
            }
            total_tokens += w;
        }
        if (any_think and lp.cd_omega != 0.0) {
            if (qwen4_loop.joinedCdMask(total_tokens, all_think, mask)) |eff_mask| {
                var f_arrs: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
                var r_arrs: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
                for (live, 0..) |row, i| {
                    f_arrs[i] = row.h;
                    r_arrs[i] = loop_sts[i].cd_ref;
                }
                var f_cat = try concatAxis1(self.s, f_arrs[0..n]);
                defer if (f_cat.ctx != null) {
                    _ = mlx.mlx_array_free(f_cat);
                };
                const r_cat = try concatAxis1(self.s, r_arrs[0..n]);
                defer _ = mlx.mlx_array_free(r_cat);
                try lp.applyLoopCdInto(self.s, &f_cat, r_cat, eff_mask);
                try scatterAxis1ToRows(self.s, f_cat, live);
            } else {
                for (live, 0..) |*row, i| {
                    try lp.applyLoopCdInto(self.s, &row.h, loop_sts[i].cd_ref, thinkingMaskForCtx(row.ctx));
                }
            }
        }
    }
}

/// Joined row projection for mixed plain (`seq == 1`) + verify (`seq == 2..9`) batches up to
/// `joinedMaxRows(self.s)` (64 on NAX Cooler, 32 on SIMD Cooler, 16 on legacy MLX) when `qwen4_attn.verifyRowsJoined`
/// declines due to per-row widths outside `2..6`. Supports both trellis and affine8 (via
/// `decodeRowsProjection` -> `mtp_qmv.matmul`) banks with stacked input and standalone output LoRAs.
fn verifyRowsJoinedMixed(
    self: *Trunk,
    comptime kind: qwen4_attn.VerifyRowsKind,
    inputs: []const mlx.mlx_array,
    entries: []const *SSMCacheEntry,
    ctxs: []const *ForwardCtx,
    generations: []const u64,
    layer: usize,
    w: switch (kind) {
        .attention => *const trunk_mod.FullAttnWeights,
        .gdn => *const trunk_mod.LinearAttnWeights,
    },
) !?[]mlx.mlx_array {
    const max_rows = qwen4_common.joinedMaxRows(self.s);
    if (inputs.len < 2 or inputs.len > @as(usize, @intCast(max_rows))) return null;
    var trellis = false;
    inline for (switch (kind) {
        .attention => .{ "q", "k", "v" },
        .gdn => .{ "qkv", "z", "a", "b" },
    }) |name| switch (@field(w, name)) {
        .affine => {},
        .trellis => trellis = true,
        else => return null,
    };
    var widths: [MAX_BATCH_ROWS]c_int = undefined;
    var total: c_int = 0;
    for (inputs, 0..) |input, i| {
        const shape = mlx.getShape(input);
        if (shape.len != 3 or shape[0] != 1 or shape[2] != @as(c_int, @intCast(self.config.hidden_size)) or shape[1] < 1 or shape[1] > 9) return null;
        widths[i] = shape[1];
        total += shape[1];
    }
    if (total < 2 or total > max_rows) return null;
    if (trellis and sushi_exl3.trunk.gemmRows(@intCast(total), self.wideRows())) return null;

    const ones: [MAX_BATCH_ROWS]c_int = @splat(1);
    const total_u: usize = @intCast(total);
    const joined_was = sushi_exl3.trunk.joinedRows(trellis);
    defer _ = sushi_exl3.trunk.joinedRows(joined_was);

    const joined = try concatAxis1(self.s, inputs);
    defer _ = mlx.mlx_array_free(joined);

    var projections: switch (kind) {
        .attention => qwen4_attn.AttnVerifyInputs,
        .gdn => Trunk.GdnVerifyInputs,
    } = .{};
    defer projections.deinit();

    if (trellis and !try qwen4_attn.projectJoinedStack(self, kind, joined, w, &projections)) return null;
    if (kind == .gdn and w.ab != .absent) {
        const ab_opt: ?mlx.mlx_array = switch (w.ab) {
            .trellis => try qwen4_attn.projectJoinedTrellis(self, joined, &w.ab),
            .affine => |a| try decodeRowsProjection(self.s, joined, a.w, a.s, a.b, ones[0..total_u]),
            else => null,
        };
        if (ab_opt) |ab| {
            projections.a = ab;
            projections.b = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&projections.b, ab));
        }
    }
    inline for (switch (kind) {
        .attention => .{ "q", "k", "v" },
        .gdn => .{ "qkv", "z", "a", "b" },
    }) |name| {
        if (@field(projections, name).ctx == null) {
            @field(projections, name) = switch (@field(w, name)) {
                .trellis => try qwen4_attn.projectJoinedTrellis(self, joined, &@field(w, name)),
                .affine => |a| (try decodeRowsProjection(self.s, joined, a.w, a.s, a.b, ones[0..total_u])) orelse return null,
                else => return null,
            };
        }
    }
    if (qwen4_state.ofConst(self).active_lora) |lora| {
        switch (kind) {
            .attention => if (lora.hasAttnIn()) {
                const mid = try qwen4_common.computeStackedMid(self.s, joined, lora.attn_in_a_t);
                defer _ = mlx.mlx_array_free(mid);
                try qwen4_common.applyStackedMidUpInto(self.s, &projections.q, mid, lora.attn_q);
                try qwen4_common.applyStackedMidUpInto(self.s, &projections.k, mid, lora.attn_k);
                try qwen4_common.applyStackedMidUpInto(self.s, &projections.v, mid, lora.attn_v);
            },
            .gdn => if (lora.hasGdnIn()) {
                const hv: c_int = @intCast(self.config.linear_num_value_heads);
                if (w.ab != .absent and mlx.getShape(projections.a)[2] == 2 * hv and (lora.gdn_a.present() or lora.gdn_b.present())) {
                    const ash = mlx.getShape(projections.a);
                    var a_only = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(a_only);
                    try mlx.check(mlx.mlx_slice(&a_only, projections.a, &.{ 0, 0, 0 }, 3, &.{ ash[0], ash[1], hv }, 3, &.{ 1, 1, 1 }, 3, self.s));
                    var b_only = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(b_only);
                    try mlx.check(mlx.mlx_slice(&b_only, projections.a, &.{ 0, 0, hv }, 3, &.{ ash[0], ash[1], 2 * hv }, 3, &.{ 1, 1, 1 }, 3, self.s));
                    _ = mlx.mlx_array_free(projections.a);
                    _ = mlx.mlx_array_free(projections.b);
                    projections.a = a_only;
                    projections.b = b_only;
                }
                const mid = try qwen4_common.computeStackedMid(self.s, joined, lora.gdn_in_a_t);
                defer _ = mlx.mlx_array_free(mid);
                try qwen4_common.applyStackedMidUpInto(self.s, &projections.qkv, mid, lora.gdn_qkv);
                try qwen4_common.applyStackedMidUpInto(self.s, &projections.z, mid, lora.gdn_z);
                try qwen4_common.applyStackedMidUpInto(self.s, &projections.a, mid, lora.gdn_a);
                try qwen4_common.applyStackedMidUpInto(self.s, &projections.b, mid, lora.gdn_b);
            },
        }
    }

    var flat: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{});
    defer for (flat[0..inputs.len]) |value| {
        if (value.ctx != null) _ = mlx.mlx_array_free(value);
    };
    const prev_cap = self.spec_capture_ssm;
    defer self.spec_capture_ssm = prev_cap;
    if (kind == .attention) {
        try qwen4_attn.qwen4AttnProjectedSubBatched(self, ctxs, inputs, w, entries, generations, widths[0..inputs.len], @intCast(layer), &projections, null, flat[0..inputs.len]);
    } else {
        try qwen4_gdn.gatedDeltaNetProjectedSubBatched(self, inputs, w, entries, generations, widths[0..inputs.len], layer, &projections, null, flat[0..inputs.len]);
    }
    self.spec_capture_ssm = prev_cap;

    const out: *const linear_mod.Linear = switch (kind) {
        .attention => &w.o,
        .gdn => &w.out,
    };
    const joined_flat = try concatAxis1(self.s, flat[0..inputs.len]);
    defer _ = mlx.mlx_array_free(joined_flat);
    var projected: ?mlx.mlx_array = switch (out.*) {
        .trellis => try qwen4_attn.projectJoinedTrellis(self, joined_flat, out),
        .affine => |a| try decodeRowsProjection(self.s, joined_flat, a.w, a.s, a.b, ones[0..total_u]),
        else => null,
    };
    defer if (projected) |value| {
        _ = mlx.mlx_array_free(value);
    };
    const out_lora: ?qwen4_common.LoraGpuPair = if (qwen4_state.ofConst(self).active_lora) |l| switch (kind) {
        .attention => if (l.attn_o.present()) l.attn_o else null,
        .gdn => if (l.gdn_out.present()) l.gdn_out else null,
    } else null;
    if (projected != null) if (out_lora) |pair| {
        try qwen4_common.applyStandaloneLoraInto(self.s, &projected.?, joined_flat, pair);
    };
    const result = try self.allocator.alloc(mlx.mlx_array, inputs.len);
    var built: usize = 0;
    errdefer {
        for (result[0..built]) |value| _ = mlx.mlx_array_free(value);
        self.allocator.free(result);
    }
    var offset: c_int = 0;
    for (inputs, 0..) |_, i| {
        if (projected) |value| {
            result[i] = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(result[i]);
            try mlx.check(mlx.mlx_slice(&result[i], value, &.{ 0, offset, 0 }, 3, &.{ 1, offset + widths[i], mlx.getShape(value)[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
        } else {
            var y = try self.qmatmul(flat[i], out);
            errdefer _ = mlx.mlx_array_free(y);
            if (out_lora) |pair| try qwen4_common.applyStandaloneLoraInto(self.s, &y, flat[i], pair);
            result[i] = y;
        }
        built += 1;
        offset += widths[i];
    }
    if (trellis) qwen4_common.trellis_rows_joined +%= 1;
    switch (kind) {
        .attention => {
            qwen4_common.mtp_verify_attn_rows_calls +%= 1;
            if (projected != null) qwen4_common.mtp_verify_attn_output_calls +%= 1;
        },
        .gdn => {
            qwen4_common.mtp_verify_gdn_rows_calls +%= 1;
            if (projected != null) qwen4_common.mtp_verify_gdn_output_calls +%= 1;
        },
    }
    return result;
}

/// Plain decode rows of one forward, each byte-identical to its solo tick (`forwardQwen4DecodeRows`).
pub fn supportsBatchedQwen4Rows(self: *const Trunk) bool {
    return qwen4_state.ofConst(self).model != null and self.moe_layers != null and self.expert_stream == null and qwen4_config.supportsBatchedRows(&self.config);
}

pub fn qwen4VerifyRowsEligible(self: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *ForwardCtx) bool {
    const max_slots: usize = @min(MAX_BATCH_ROWS, @as(usize, @intCast(qwen4_common.joinedMaxRows(self.s))));
    if (qwen4_state.ofConst(self).model == null or !mlx.streamIsGpu(self.s) or !moeRouterFusedEnabled() or
        token_rows.len < 2 or token_rows.len > max_slots or token_rows.len != ctxs.len or
        self.config.hidden_size < 32 or self.config.num_experts_per_tok >= 32)
    {
        return false;
    }
    if (qwen4_common.qwen4_trace != null or diagEnvOnCached(&qwen4_common.qwen4_profile_fwd_env, "QWEN4_PROFILE_FWD")) return false;
    // The grouped verify reads resident expert banks; a streamed trunk has none.
    if (self.expert_stream != null) return false;
    const si = qwen4Standin();
    if (si.gdn or si.attn or si.mlp or si.gdn_recur or si.gdn_proj or si.attn_qsa or si.attn_sdpa or si.hc or si.moe_shared or si.moe_router or si.moe_gateup or si.moe_down) return false;
    for (self.moe_layers.?) |lw| switch (lw.mlp) {
        .moe => |*mw| if (mw.expert_bias != null) return false,
        else => return false,
    };
    var total_tokens: u64 = 0;
    for (token_rows, ctxs) |tokens, ctx| {
        const shape = mlx.getShape(tokens);
        if (shape.len != 2 or shape[0] != 1 or shape[1] < 1 or ctx.ssm_entries == null or qwen4_state.ctxOfConst(ctx).mrope_pos != null or ctx.vision_embeddings != null or
            ctx.capture_hidden != null or ctx.capture_hidden_all != null or qwen4_state.ctxOfConst(ctx).capture_stream_all != null or ctx.capture_layers != null or ctx.batch_slots != null)
        {
            return false;
        }
        total_tokens += @intCast(shape[1]);
    }
    if (self.config.num_experts == 0 or self.config.num_experts_per_tok == 0) return false;
    return (total_tokens * self.config.num_experts_per_tok) / self.config.num_experts < 4;
}

pub fn forwardQwen4VerifyRows(
    self: *Trunk,
    token_rows: []const mlx.mlx_array,
    ctxs: []const *ForwardCtx,
    out_logits: []mlx.mlx_array,
    out_last: []mlx.mlx_array,
    out_all: []mlx.mlx_array,
) !void {
    const loop_rt = activeLoopOf(self);
    try qwen4_hc.handOverIdsWriterBatch(self.s, token_rows);
    if (qwen4_state.ofConst(self).plans != null) {
        for (token_rows, ctxs) |tokens, ctx| {
            const seq: usize = @intCast(mlx.getShape(tokens)[1]);
            try qwen4_store.reserveFor(self, ctx.cache, ctx.ssm_entries, @max(ctx.cache.end_tokens, ctx.moe_seq_offset.* + seq), null);
        }
    } else if (loop_rt != null) {
        for (ctxs) |ctx| try qwen4_store.ensureLoopExtra(self, ctx.cache, ctx.ssm_entries);
    }
    var ex = try qwen4_plan.beginExec(self, false);
    errdefer qwen4_plan.abortExec(&ex);
    var generation = self.fwd_gen;
    var completed: usize = 0;
    errdefer self.releaseJoinedVerifyLogits();
    errdefer for (0..completed) |i| {
        _ = mlx.mlx_array_free(out_logits[i]);
        _ = mlx.mlx_array_free(out_last[i]);
        _ = mlx.mlx_array_free(out_all[i]);
    };
    const op_start = mlx.op_count.load(.monotonic);
    {
        const previous_hc_prepared = qwen4_common.mtp_verify_hc_prepared_active;
        qwen4_common.mtp_verify_hc_prepared_active = true;
        defer qwen4_common.mtp_verify_hc_prepared_active = previous_hc_prepared;
        const prev_group_rows = verify_moe.shared().group_rows;
        verify_moe.shared().group_rows = token_rows.len;
        defer verify_moe.shared().group_rows = prev_group_rows;
        const cfg = &self.config;
        const layers = self.moe_layers.?;
        const hc: c_int = @intCast(cfg.hc_count);
        const Row = struct {
            ctx: *ForwardCtx,
            tokens: mlx.mlx_array,
            entries: []SSMCacheEntry,
            offset: usize,
            seq: c_int,
            generation: u64,
            h: mlx.mlx_array,
            pending: ?HcPending = null,
        };
        var rows: [MAX_BATCH_ROWS]Row = undefined;
        var initialized: usize = 0;
        defer for (rows[0..initialized]) |*row| {
            if (row.pending) |*pending| pending.deinit();
            if (row.h.ctx != null) _ = mlx.mlx_array_free(row.h);
        };
        for (token_rows, ctxs, 0..) |tokens, ctx, i| {
            generation +%= 1;
            self.fwd_gen = generation;
            const seq = mlx.getShape(tokens)[1];
            const emb = try self.embedding(tokens);
            defer _ = mlx.mlx_array_free(emb);
            var h = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_tile(&h, emb, &.{ 1, 1, hc }, 3, self.s));
            errdefer _ = mlx.mlx_array_free(h);
            if (qwen4_state.ofConst(self).stream_f32 or diagEnvOnCached(&qwen4_common.qwen4_stream_f32_env, "QWEN4_STREAM_F32")) {
                var h32 = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&h32, h, .float32, self.s));
                _ = mlx.mlx_array_free(h);
                h = h32;
            }
            rows[i] = .{
                .ctx = ctx,
                .tokens = tokens,
                .entries = ctx.ssm_entries.?,
                .offset = ctx.moe_seq_offset.*,
                .seq = seq,
                .generation = generation,
                .h = h,
            };
            initialized += 1;
        }

        const wide_was = self.wide_rows;
        self.wide_rows = true;
        defer self.wide_rows = wide_was;
        self.spec_capture_ssm = true;
        defer self.spec_capture_ssm = false;
        var loop_sts: [MAX_BATCH_ROWS]RowLoopState = @splat(.{});
        defer if (loop_rt != null) for (loop_sts[0..initialized]) |*st| st.deinit();
        const n_layers = layerCap(cfg.num_hidden_layers);
        const total_visits = if (loop_rt) |lp| qwen4_loop.visits(lp.meta, n_layers, lp.depth) else n_layers;
        for (0..total_visits) |visit_idx| {
            const vi = visitInfo(loop_rt, visit_idx);
            const layer_idx = vi.layer_idx;
            const layer = &layers[layer_idx];
            if (loop_rt) |lp| {
                try loopBeforeVisitBatched(self, lp, vi, rows[0..initialized], loop_sts[0..initialized]);
            }
            qwen4_state.of(self).active_lora = vi.lora;
            defer qwen4_state.of(self).active_lora = null;
            const folded_bound = bindFoldedVisit(loop_rt, layer, vi);
            defer if (folded_bound) restoreFoldedVisit(loop_rt, layer, vi);

            var group_projection = true;
            if (group_projection) {
                var total: c_int = 0;
                for (rows[0..initialized]) |row| {
                    group_projection = group_projection and row.seq >= 1 and row.seq <= 9;
                    total += row.seq;
                }
                group_projection = group_projection and total <= qwen4_common.joinedMaxRows(self.s);
            }
            var attn_reads: [MAX_BATCH_ROWS]qwen4_hc.HcRead = undefined;
            var attn_count: usize = 0;
            defer for (attn_reads[0..attn_count]) |*read| read.deinit();
            var attn_inputs: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
            var attn_entries: [MAX_BATCH_ROWS]*SSMCacheEntry = undefined;
            var pass_ctxs_val: [MAX_BATCH_ROWS]ForwardCtx = undefined;
            var pass_ctxs: [MAX_BATCH_ROWS]*ForwardCtx = undefined;
            var generations: [MAX_BATCH_ROWS]u64 = undefined;
            const kv_layer_idx: usize = if (vi.pass >= 1) vi.pass - 1 else layer_idx;
            if (vi.pass == 0) if (layer.ple) |*pw| try qwen4_hc.addVerifyPleBatch(self, rows[0..initialized], pw, layer_idx);
            for (rows[0..initialized], 0..) |*row, i| {
                self.fwd_gen = row.generation;
                if (vi.pass >= 1) {
                    const le = qwen4_qsa_state.loopExtraOf(&row.entries[layer_idx]).?;
                    attn_entries[i] = &le.extra_ssm[vi.pass - 1];
                    if (layer.attn == .full) {
                        pass_ctxs_val[i] = row.ctx.*;
                        pass_ctxs_val[i].cache = &le.extra_kv.?;
                        pass_ctxs[i] = &pass_ctxs_val[i];
                    } else {
                        pass_ctxs[i] = row.ctx;
                    }
                } else {
                    attn_entries[i] = &row.entries[layer_idx];
                    pass_ctxs[i] = row.ctx;
                }
            }
            const joined_attn = try qwen4_hc.hcReadVerifyRows(self, rows[0..initialized], &layer.hc_attn.?);
            defer if (joined_attn) |values| {
                for (values) |*value| if (value.mixed.ctx != null) value.deinit();
                self.allocator.free(values);
            };
            for (rows[0..initialized], 0..) |*row, i| {
                self.fwd_gen = row.generation;
                var read = if (joined_attn) |values| blk: {
                    const value = values[i];
                    values[i] = .{ .mixed = .{}, .inj = .{} };
                    break :blk value;
                } else try qwen4_hc.hcReadPending(self, &row.h, &layer.hc_attn.?, 1, row.seq, &row.pending);
                if (group_projection) {
                    attn_reads[i] = read;
                    attn_count += 1;
                    attn_inputs[i] = read.mixed;
                    generations[i] = row.generation;
                } else {
                    defer read.deinit();
                    const prev_cap = self.spec_capture_ssm;
                    self.spec_capture_ssm = row.seq >= 2;
                    defer self.spec_capture_ssm = prev_cap;
                    const attn = switch (layer.attn) {
                        .linear => |*la| try gatedDeltaNet(self, read.mixed, la, attn_entries[i], layer_idx, 1, row.seq, row.seq > 1),
                        .full => |*fa| try qwen4AttnWith(self, pass_ctxs[i], read.mixed, fa, attn_entries[i], @intCast(kv_layer_idx), @intCast(row.offset), 0, 1, row.seq, row.seq > 1),
                    };
                    defer _ = mlx.mlx_array_free(attn);
                    try qwen4_hc.hcWriteOrDefer(self, &row.h, attn, read.inj, 1, row.seq, .{ .ctx = null }, &row.pending);
                }
            }
            if (group_projection) {
                const projected = switch (layer.attn) {
                    .linear => |*la| (try gdnVerifyRows(self, attn_inputs[0..initialized], attn_entries[0..initialized], generations[0..initialized], layer_idx, la)) orelse
                        try verifyRowsJoinedMixed(self, .gdn, attn_inputs[0..initialized], attn_entries[0..initialized], &.{}, generations[0..initialized], layer_idx, la),
                    .full => |*fa| (try attnVerifyRows(self, attn_inputs[0..initialized], attn_entries[0..initialized], pass_ctxs[0..initialized], generations[0..initialized], kv_layer_idx, fa)) orelse
                        try verifyRowsJoinedMixed(self, .attention, attn_inputs[0..initialized], attn_entries[0..initialized], pass_ctxs[0..initialized], generations[0..initialized], kv_layer_idx, fa),
                };
                defer if (projected) |values| {
                    for (values) |value| _ = mlx.mlx_array_free(value);
                    self.allocator.free(values);
                };
                for (rows[0..initialized], attn_reads[0..initialized], 0..) |*row, read, i| {
                    self.fwd_gen = row.generation;
                    const attn = if (projected) |values| try standinRef(values[i]) else blk_solo: {
                        const prev_cap = self.spec_capture_ssm;
                        self.spec_capture_ssm = row.seq >= 2;
                        defer self.spec_capture_ssm = prev_cap;
                        break :blk_solo switch (layer.attn) {
                            .linear => |*la| try gatedDeltaNet(self, read.mixed, la, attn_entries[i], layer_idx, 1, row.seq, row.seq > 1),
                            .full => |*fa| try qwen4AttnWith(self, pass_ctxs[i], read.mixed, fa, attn_entries[i], @intCast(kv_layer_idx), @intCast(row.offset), 0, 1, row.seq, row.seq > 1),
                        };
                    };
                    defer _ = mlx.mlx_array_free(attn);
                    try qwen4_hc.hcWriteOrDefer(self, &row.h, attn, read.inj, 1, row.seq, .{ .ctx = null }, &row.pending);
                }
            }
            if (vi.pass >= 1 and layer.attn == .full) {
                for (rows[0..initialized], 0..) |*row, i| qwen4_state.ctxOf(row.ctx).qsa_arms = qwen4_state.ctxOfConst(&pass_ctxs_val[i]).qsa_arms;
            }

            var reads: [MAX_BATCH_ROWS]qwen4_hc.HcRead = undefined;
            var read_count: usize = 0;
            defer for (reads[0..read_count]) |*read| read.deinit();
            var inputs: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
            const joined_mlp = try qwen4_hc.hcReadVerifyRows(self, rows[0..initialized], &layer.hc_mlp.?);
            defer if (joined_mlp) |values| {
                for (values) |*value| if (value.mixed.ctx != null) value.deinit();
                self.allocator.free(values);
            };
            for (rows[0..initialized], 0..) |*row, i| {
                self.fwd_gen = row.generation;
                reads[i] = if (joined_mlp) |values| blk: {
                    const value = values[i];
                    values[i] = .{ .mixed = .{}, .inj = .{} };
                    break :blk value;
                } else try qwen4_hc.hcReadPending(self, &row.h, &layer.hc_mlp.?, 1, row.seq, &row.pending);
                read_count += 1;
                inputs[i] = reads[i].mixed;
            }
            const mw = switch (layer.mlp) {
                .moe => |*weights| weights,
                else => unreachable,
            };
            // Wide INT8 expert dispatch can change routing on the next loop pass.
            // Keep whole slots together and leave LoopCD's token offsets unchanged.
            var first: usize = 0;
            while (first < initialized) {
                const end = if (loop_rt != null and cfg.expert_layout == .exl3_k4)
                    first + qwen4_loop.moeGroupLen(rows[first..initialized], sushi_exl3.kernels.DECODE_ROWS_MAX)
                else
                    initialized;
                const mlp = try qwen4_moe.moeRowsWithLora(self, inputs[first..end], mw, vi.lora);
                defer {
                    for (mlp) |value| _ = mlx.mlx_array_free(value);
                    self.allocator.free(mlp);
                }
                for (rows[first..end], mlp, reads[first..end]) |*row, value, read| {
                    self.fwd_gen = row.generation;
                    try qwen4_hc.hcWriteOrDefer(self, &row.h, value, read.inj, 1, row.seq, .{ .ctx = null }, &row.pending);
                }
                first = end;
            }
            if (loop_rt) |lp| {
                try loopAfterVisitBatched(self, lp, vi, rows[0..initialized], loop_sts[0..initialized]);
            }
        }

        var join_lmhead = initialized >= 2;
        var lmhead_total: c_int = 0;
        var lmhead_widths: [MAX_BATCH_ROWS]c_int = undefined;
        if (join_lmhead) {
            for (rows[0..initialized], 0..) |row, i| {
                join_lmhead = join_lmhead and !row.ctx.skip_lm_head and row.seq >= 1 and row.seq <= 9;
                lmhead_widths[i] = row.seq;
                lmhead_total += row.seq;
            }
            var lmhead_cap: c_int = qwen4_common.joinedMaxRows(self.s);
            if (ex.plans) |p| if (@import("../tensor/core.zig").poolGate() != .open or plan_api.arenaActive()) {
                if (p.verify_joined_fixed[0]) |b| {
                    const v: usize = @max(self.config.vocab_size, 1);
                    lmhead_cap = @min(lmhead_cap, @as(c_int, @intCast(mlx.mlx_array_size(b) / v)));
                } else {
                    lmhead_cap = 0;
                }
            };
            join_lmhead = join_lmhead and lmhead_total <= lmhead_cap;
        }
        var lmhead_inputs: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{});
        defer for (lmhead_inputs[0..initialized]) |value| {
            if (value.ctx != null) _ = mlx.mlx_array_free(value);
        };
        for (rows[0..initialized], 0..) |*row, i| {
            self.fwd_gen = row.generation;
            try qwen4_hc.hcFlush(self, &row.h, 1, row.seq, &row.pending);
            row.ctx.moe_seq_offset.* += @intCast(row.seq);
            var all = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&all, row.h));
            errdefer _ = mlx.mlx_array_free(all);
            const shape = mlx.getShape(row.h);
            var last = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&last, row.h, &.{ 0, shape[1] - 1, 0 }, 3, &.{ 1, shape[1], shape[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
            errdefer _ = mlx.mlx_array_free(last);
            const mix = try qwen4_hc.hcReadPending(self, &row.h, &qwen4_state.ofConst(self).mixer.?, 1, row.seq, &row.pending);
            _ = mlx.mlx_array_free(row.h);
            row.h = .{ .ctx = null };
            if (mix.inj.ctx != null) _ = mlx.mlx_array_free(mix.inj);
            const logits: mlx.mlx_array = if (join_lmhead) blk: {
                lmhead_inputs[i] = mix.mixed;
                break :blk .{};
            } else if (row.ctx.skip_lm_head)
                mix.mixed
            else blk: {
                defer _ = mlx.mlx_array_free(mix.mixed);
                break :blk try self.lmHeadProject(mix.mixed, row.ctx.argmax_only);
            };
            out_logits[i] = logits;
            out_last[i] = last;
            out_all[i] = all;
            completed += 1;
        }
        if (join_lmhead) {
            const vec = mlx.mlx_vector_array_new_data(&lmhead_inputs, initialized);
            defer _ = mlx.mlx_vector_array_free(vec);
            var joined = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(joined);
            try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 1, self.s));
            const joined_logits_opt: ?mlx.mlx_array = if (self.head.linear == .trellis and self.head.s.ctx != null) blk: {
                if (sushi_exl3.trunk.gemmRows(@intCast(lmhead_total), self.wideRows())) break :blk null;
                if (comptime builtin.is_test) trunk_mod.head_rows_for_test +%= @intCast(lmhead_total);
                const joined_was = sushi_exl3.trunk.joinedRows(true);
                defer _ = sushi_exl3.trunk.joinedRows(joined_was);
                break :blk try self.qmatmulJoinedTrellis(joined, &self.head.linear);
            } else (try verifyLmHeadProjection(self.s, joined, self.head.w, self.head.s, self.head.b, lmhead_widths[0..initialized])) orelse blk_aff: {
                const ones: [MAX_BATCH_ROWS]c_int = @splat(1);
                break :blk_aff try decodeRowsProjection(self.s, joined, self.head.w, self.head.s, self.head.b, ones[0..@intCast(lmhead_total)]);
            };
            if (joined_logits_opt) |logits_raw| {
                var logits = logits_raw;
                // Release any prior joined verify handle BEFORE picking a sole `verify_joined_fixed` slot.
                self.releaseJoinedVerifyLogits();
                if (ex.plans) |p| {
                    errdefer _ = mlx.mlx_array_free(logits);
                    try qwen4_plan.keepInFixed(&p.verify_joined_fixed, &p.verify_joined_turn, &logits, 1, self.s);
                }
                // The block stays published for the accept side; `out_logits`
                // are views of it either way.
                self.spec.verify_joined_logits = logits;
                var offset: c_int = 0;
                for (rows[0..initialized], 0..) |row, i| {
                    try mlx.check(mlx.mlx_slice(&out_logits[i], logits, &.{ 0, offset, 0 }, 3, &.{ 1, offset + row.seq, mlx.getShape(logits)[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
                    offset += row.seq;
                }
                qwen4_common.mtp_verify_lmhead_rows_calls +%= 1;
                const Once = struct {
                    var logged = false;
                };
                if (!Once.logged) {
                    Once.logged = true;
                    log.info("[batched] vocabulary verify projection engaged (slots={d})\n", .{initialized});
                }
            } else {
                for (rows[0..initialized], 0..) |row, i| {
                    out_logits[i] = try self.lmHeadProject(lmhead_inputs[i], row.ctx.argmax_only);
                    if (ex.plans) |p| {
                        if (mlx.mlx_array_dtype(out_logits[i]) != .bfloat16) {
                            try qwen4_plan.keepGlue(self, &out_logits[i]);
                        } else {
                            try qwen4_plan.keepInFixedSlice(&p.verify_logits_fixed, &p.verify_logits_turn, &out_logits[i], 1, self.s);
                        }
                    }
                }
            }
        } else if (ex.plans) |p| {
            for (0..initialized) |i| {
                if (mlx.mlx_array_dtype(out_logits[i]) != .bfloat16) {
                    try qwen4_plan.keepGlue(self, &out_logits[i]);
                } else {
                    try qwen4_plan.keepInFixedSlice(&p.verify_logits_fixed, &p.verify_logits_turn, &out_logits[i], 1, self.s);
                }
            }
        }
        if (ex.plans) |p| {
            for (0..initialized) |i| {
                try qwen4_plan.keepInFixedSlice(&p.hidden_fixed, &p.hidden_turn, &out_last[i], 1, self.s);
                try qwen4_plan.keepInFixedSlice(&p.hidden_all_fixed, &p.hidden_all_turn, &out_all[i], 1, self.s);
            }
        }
    }
    try qwen4_plan.endExec(&ex);
    self.fwd_gen = generation;
    const group_ops = mlx.op_count.load(.monotonic) - op_start;
    qwen4_common.mtp_verify_moe_group_graphs +%= 1;
    qwen4_common.mtp_verify_moe_group_last_ops = group_ops;
}

/// Plain batched decode on qwen4_exp: row i is slot i's decode tick. A row's recurrence, attention, PLE and
/// KV append run as the slot's solo tick runs them, on its own state at its own position. The ops that read
/// the same weights for every row (hyper-connection reads, projections, routed experts, lm_head) take one
/// pass through kernels whose per-row arithmetic is the single-row one. Returns N logits `[1, 1, V]`; the
/// caller owns each and the slice. `hidden_rows`, when given, receives every row's pre-mixer stream.
pub fn forwardQwen4DecodeRows(
    self: *Trunk,
    next_tokens: []const u32,
    ctxs: []const *ForwardCtx,
    hidden_rows: ?*?[]mlx.mlx_array,
) ![]mlx.mlx_array {
    const n = ctxs.len;
    std.debug.assert(n == next_tokens.len and n >= 1 and n <= MAX_BATCH_ROWS);
    const loop_rt = activeLoopOf(self);
    {
        var tok_slices: [MAX_BATCH_ROWS][]const u32 = undefined;
        for (0..n) |i| tok_slices[i] = next_tokens[i .. i + 1];
        qwen4_hc.warmDraftPle(self, ctxs, tok_slices[0..n]);
    }
    if (qwen4_state.ofConst(self).plans != null) {
        for (ctxs) |ctx| try qwen4_store.reserveFor(self, ctx.cache, ctx.ssm_entries, @max(ctx.cache.end_tokens, ctx.moe_seq_offset.* + 1), null);
    } else if (loop_rt != null) {
        for (ctxs) |ctx| try qwen4_store.ensureLoopExtra(self, ctx.cache, ctx.ssm_entries);
    }
    if (loop_rt != null) {
        for (ctxs) |ctx| if (ctx.ssm_entries) |es| qwen4_qsa_state.freeLoopExtraSpecCaptures(es);
    }
    for (ctxs) |ctx| try qwen4_ssm_group.ssmGroupRelease(self, ctx);
    var ex = try qwen4_plan.beginExec(self, false);
    errdefer qwen4_plan.abortExec(&ex);
    var hidden_out: ?[]mlx.mlx_array = null;
    errdefer if (hidden_out) |values| {
        for (values) |value| _ = mlx.mlx_array_free(value);
        self.allocator.free(values);
    };
    const logits = exec_blk: {
        if (!qwen4_common.qwen4_rows_logged) {
            qwen4_common.qwen4_rows_logged = true;
            log.info("[batched] qwen4 per-row decode engaged (slots={d})\n", .{n});
        }
        const prev_group_rows = verify_moe.shared().group_rows;
        verify_moe.shared().group_rows = n;
        defer verify_moe.shared().group_rows = prev_group_rows;
        const cfg = &self.config;
        const layers = self.moe_layers.?;
        const hc: c_int = @intCast(cfg.hc_count);
        const Row = struct {
            ctx: *ForwardCtx,
            tokens: mlx.mlx_array,
            entries: []SSMCacheEntry,
            offset: usize,
            seq: c_int,
            generation: u64,
            h: mlx.mlx_array,
            pending: ?HcPending = null,
        };
        var rows: [MAX_BATCH_ROWS]Row = undefined;
        var initialized: usize = 0;
        defer for (rows[0..initialized]) |*row| {
            if (row.pending) |*pending| pending.deinit();
            if (row.h.ctx != null) _ = mlx.mlx_array_free(row.h);
            _ = mlx.mlx_array_free(row.tokens);
        };
        for (ctxs) |ctx| ctx.lazy_ids = true;
        defer for (ctxs) |ctx| {
            ctx.lazy_ids = false;
        };
        errdefer for (ctxs) |ctx| qwen4_hc.discardDeferredPle(self, ctx);
        self.spec_capture_ssm = false;
        const wide_was = self.wide_rows;
        self.wide_rows = n > 1;
        defer self.wide_rows = wide_was;
        var generation = self.fwd_gen;
        for (ctxs, next_tokens) |ctx, token| {
            generation +%= 1;
            self.fwd_gen = generation;
            const id: i32 = @intCast(token);
            const tokens = try mlx.newData(&id, &[_]c_int{ 1, 1 }, .int32);
            errdefer _ = mlx.mlx_array_free(tokens);
            const emb = try self.embedding(tokens);
            defer _ = mlx.mlx_array_free(emb);
            var h = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_tile(&h, emb, &.{ 1, 1, hc }, 3, self.s));
            errdefer _ = mlx.mlx_array_free(h);
            if (qwen4_state.ofConst(self).stream_f32 or diagEnvOnCached(&qwen4_common.qwen4_stream_f32_env, "QWEN4_STREAM_F32")) {
                var h32 = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&h32, h, .float32, self.s));
                _ = mlx.mlx_array_free(h);
                h = h32;
            }
            rows[initialized] = .{
                .ctx = ctx,
                .tokens = tokens,
                .entries = ctx.ssm_entries orelse return error.MissingSsmEntries,
                .offset = ctx.moe_seq_offset.*,
                .seq = 1,
                .generation = generation,
                .h = h,
            };
            initialized += 1;
        }
        const live = rows[0..initialized];
        var loop_sts: [MAX_BATCH_ROWS]RowLoopState = @splat(.{});
        defer if (loop_rt != null) for (loop_sts[0..initialized]) |*st| st.deinit();
        const n_layers = layerCap(cfg.num_hidden_layers);
        const total_visits = if (loop_rt) |lp| qwen4_loop.visits(lp.meta, n_layers, lp.depth) else n_layers;

        for (0..total_visits) |visit_idx| {
            const vi = visitInfo(loop_rt, visit_idx);
            const layer_idx = vi.layer_idx;
            const layer = &layers[layer_idx];
            const li: u32 = @intCast(layer_idx);
            const kv_layer_idx: usize = if (vi.pass >= 1) vi.pass - 1 else layer_idx;
            if (loop_rt) |lp| {
                try loopBeforeVisitBatched(self, lp, vi, live, loop_sts[0..n]);
            }
            qwen4_state.of(self).active_lora = vi.lora;
            defer qwen4_state.of(self).active_lora = null;
            const folded_bound = bindFoldedVisit(loop_rt, layer, vi);
            defer if (folded_bound) restoreFoldedVisit(loop_rt, layer, vi);

            if (vi.pass == 0) if (layer.ple) |*pw| try qwen4_hc.addVerifyPleBatch(self, live, pw, layer_idx);

            var attn_reads: [MAX_BATCH_ROWS]qwen4_hc.HcRead = undefined;
            try qwen4_hc.hcReadRows(self, live, &layer.hc_attn.?, &attn_reads);
            defer for (attn_reads[0..n]) |*read| read.deinit();
            var inputs: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
            var entries: [MAX_BATCH_ROWS]*SSMCacheEntry = undefined;
            var pass_ctxs_val: [MAX_BATCH_ROWS]ForwardCtx = undefined;
            var pass_ctxs: [MAX_BATCH_ROWS]*ForwardCtx = undefined;
            var generations: [MAX_BATCH_ROWS]u64 = undefined;
            for (live, 0..) |*row, i| {
                inputs[i] = attn_reads[i].mixed;
                if (vi.pass >= 1) {
                    const le = qwen4_qsa_state.loopExtraOf(&row.entries[layer_idx]).?;
                    entries[i] = &le.extra_ssm[vi.pass - 1];
                    if (layer.attn == .full) {
                        pass_ctxs_val[i] = row.ctx.*;
                        pass_ctxs_val[i].cache = &le.extra_kv.?;
                        pass_ctxs[i] = &pass_ctxs_val[i];
                    } else {
                        pass_ctxs[i] = row.ctx;
                    }
                } else {
                    entries[i] = &row.entries[layer_idx];
                    pass_ctxs[i] = row.ctx;
                }
                generations[i] = row.generation;
            }
            const projected = switch (layer.attn) {
                .linear => |*la| try gdnDecodeRows(self, inputs[0..n], entries[0..n], generations[0..n], layer_idx, la),
                .full => |*fa| try attnDecodeRows(self, inputs[0..n], entries[0..n], pass_ctxs[0..n], generations[0..n], kv_layer_idx, fa),
            };
            defer if (projected) |values| {
                for (values) |value| _ = mlx.mlx_array_free(value);
                self.allocator.free(values);
            };
            for (live, attn_reads[0..n], 0..) |*row, read, i| {
                self.fwd_gen = row.generation;
                const attn = if (projected) |values| try standinRef(values[i]) else switch (layer.attn) {
                    .linear => |*la| try gatedDeltaNet(self, read.mixed, la, entries[i], layer_idx, 1, 1, false),
                    .full => |*fa| try qwen4AttnWith(self, pass_ctxs[i], read.mixed, fa, entries[i], @intCast(kv_layer_idx), @intCast(row.offset), 0, 1, 1, false),
                };
                defer _ = mlx.mlx_array_free(attn);
                try qwen4_hc.hcWriteOrDefer(self, &row.h, attn, read.inj, 1, 1, layer.hc_mlp.?.inject_flat, &row.pending);
            }
            if (vi.pass >= 1 and layer.attn == .full) {
                for (live, 0..) |*row, i| qwen4_state.ctxOf(row.ctx).qsa_arms = qwen4_state.ctxOfConst(&pass_ctxs_val[i]).qsa_arms;
            }

            var mlp_reads: [MAX_BATCH_ROWS]qwen4_hc.HcRead = undefined;
            try qwen4_hc.hcReadRows(self, live, &layer.hc_mlp.?, &mlp_reads);
            defer for (mlp_reads[0..n]) |*read| read.deinit();
            for (live, 0..) |_, i| inputs[i] = mlp_reads[i].mixed;
            const mlp: []mlx.mlx_array = switch (layer.mlp) {
                .moe => |*mw| try qwen4_moe.moeRowsWithLora(self, inputs[0..n], mw, vi.lora),
                .dense => |*dw| try forwardDenseMlpRows(self, inputs[0..n], dw),
            };
            defer {
                for (mlp) |value| _ = mlx.mlx_array_free(value);
                self.allocator.free(mlp);
            }
            const next_vi = if (visit_idx + 1 < total_visits) visitInfo(loop_rt, visit_idx + 1) else null;
            const need_flush_after = loop_rt != null and ((vi.in_core and (vi.is_core_exit or (loop_rt.?.meta.mixer_source == .layer_tap and vi.mixer_idx != null and vi.pass + 1 < loop_rt.?.depth))) or
                (next_vi != null and next_vi.?.in_core and (next_vi.?.is_core_entry or (next_vi.?.pass >= 1 and next_vi.?.mixer_idx != null))));
            const next_inject: mlx.mlx_array = if (next_vi != null and !need_flush_after) layers[next_vi.?.layer_idx].hc_attn.?.inject_flat else .{ .ctx = null };
            for (live, mlp, mlp_reads[0..n]) |*row, value, read| {
                self.fwd_gen = row.generation;
                try qwen4_hc.hcWriteOrDefer(self, &row.h, value, read.inj, 1, 1, next_inject, &row.pending);
            }
            if (loop_rt) |lp| {
                try loopAfterVisitBatched(self, lp, vi, live, loop_sts[0..n]);
            }
            _ = li;
        }

        if (hidden_rows != null) {
            hidden_out = try self.allocator.alloc(mlx.mlx_array, n);
            @memset(hidden_out.?, .{ .ctx = null });
        }
        var mixed: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (mixed[0..n]) |value| {
            if (value.ctx != null) _ = mlx.mlx_array_free(value);
        };
        for (live, 0..) |*row, i| {
            self.fwd_gen = row.generation;
            try qwen4_hc.hcFlush(self, &row.h, 1, 1, &row.pending);
            row.ctx.moe_seq_offset.* += 1;
            if (hidden_out) |values| values[i] = try materializedOwnedCopy(self.s, row.h);
            const mix = try qwen4_hc.hcReadPending(self, &row.h, &qwen4_state.ofConst(self).mixer.?, 1, 1, &row.pending);
            _ = mlx.mlx_array_free(row.h);
            row.h = .{ .ctx = null };
            if (mix.inj.ctx != null) _ = mlx.mlx_array_free(mix.inj);
            mixed[i] = mix.mixed;
        }

        const lgs = try self.allocator.alloc(mlx.mlx_array, n);
        var made: usize = 0;
        errdefer {
            for (lgs[0..made]) |value| _ = mlx.mlx_array_free(value);
            self.allocator.free(lgs);
        }
        var joined_logits: ?mlx.mlx_array = null;
        defer if (joined_logits) |value| {
            _ = mlx.mlx_array_free(value);
        };
        if (n >= 2 and n <= @as(usize, @intCast(qwen4_common.joinedMaxRows(self.s)))) {
            const vec = mlx.mlx_vector_array_new_data(&mixed, n);
            defer _ = mlx.mlx_vector_array_free(vec);
            var joined = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(joined);
            try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 1, self.s));
            if (self.head.linear == .trellis and self.head.s.ctx != null) {
                if (!sushi_exl3.trunk.gemmRows(@intCast(n), self.wideRows())) {
                    if (comptime builtin.is_test) trunk_mod.head_rows_for_test +%= n;
                    const joined_was = sushi_exl3.trunk.joinedRows(true);
                    defer _ = sushi_exl3.trunk.joinedRows(joined_was);
                    joined_logits = try self.qmatmulJoinedTrellis(joined, &self.head.linear);
                }
            } else {
                const widths: [MAX_BATCH_ROWS]c_int = @splat(1);
                joined_logits = try decodeRowsProjection(self.s, joined, self.head.w, self.head.s, self.head.b, widths[0..n]);
            }
        }
        for (live, 0..) |row, i| {
            lgs[i] = if (joined_logits) |value| slice_blk: {
                var slice = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(slice);
                try mlx.check(mlx.mlx_slice(&slice, value, &.{ 0, @intCast(i), 0 }, 3, &.{ 1, @as(c_int, @intCast(i)) + 1, mlx.getShape(value)[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
                break :slice_blk slice;
            } else try self.lmHeadProject(mixed[i], row.ctx.argmax_only);
            made += 1;
        }
        self.fwd_gen = generation;
        try qwen4_hc.flushDeferredPleGroup(self, ctxs);
        if (ex.plans) |p| {
            for (0..n) |i| {
                if (mlx.mlx_array_dtype(lgs[i]) != .bfloat16) {
                    try qwen4_plan.keepGlue(self, &lgs[i]);
                } else {
                    try qwen4_plan.keepInFixedSlice(&p.decode_logits_fixed, &p.decode_logits_turn, &lgs[i], 1, self.s);
                }
                if (hidden_out) |hs| try qwen4_plan.keepInFixedSlice(&p.hidden_fixed, &p.hidden_turn, &hs[i], 1, self.s);
            }
        }
        break :exec_blk lgs;
    };
    errdefer {
        for (logits) |value| _ = mlx.mlx_array_free(value);
        self.allocator.free(logits);
    }
    try qwen4_plan.endExec(&ex);
    if (hidden_rows) |dst| dst.* = hidden_out;
    hidden_out = null;
    return logits;
}

/// Qwen3.8-Flash-Next forward: embeddings tiled into `hc` residual
/// streams; every block reads a gated mix of the streams and writes back
/// through per-stream scalar gates; the n-gram PLE adds to the streams
/// before its layer; the final mixer replaces model.norm.
pub fn forwardQwen4With(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array) !mlx.mlx_array {
    Qwen4AttnProf.reset();
    errdefer Qwen4AttnProf.reset();
    const dumping = moeDumpBeginForward();
    defer if (dumping) moeDumpForwardDone();
    self.fwd_gen +%= 1; // per-forward QSA scratch key
    const ml = self.moe_layers.?;
    const cfg = &self.config;
    const offset = ctx.moe_seq_offset.*;
    const entries = ctx.ssm_entries orelse return error.MissingSsmEntries;
    const hc: c_int = @intCast(cfg.hc_count);
    try qwen4_hc.handOverIdsWriter(self.s, token_ids);

    const loop_rt = activeLoopOf(self);
    const tok_seq: c_int = if (mlx.getShape(token_ids).len >= 2) mlx.getShape(token_ids)[1] else 1;
    if (qwen4_state.ofConst(self).plans != null and ctx.batch_slots == null) {
        const end = offset + @as(usize, @intCast(tok_seq));
        if (plan_api.arenaActive()) {
            // A caller hosting this forward must reserve persistent storage before entering its arena.
            if (end > ctx.cache.end_tokens or end > ctx.cache.reserve_tokens) return error.FixedBlocksHeld;
        } else {
            try qwen4_store.reserveFor(self, ctx.cache, entries, @max(ctx.cache.end_tokens, end), null);
        }
    } else if (loop_rt != null and ctx.batch_slots == null) {
        try qwen4_store.ensureLoopExtra(self, ctx.cache, entries);
    }
    if (loop_rt != null and !ctx.capture_ssm_seq and ctx.batch_slots == null) {
        qwen4_qsa_state.freeLoopExtraSpecCaptures(entries);
    }
    const verify_max: c_int = @intCast(@min(mtp_mod.MAX_DEPTH + 1, 17));
    const narrow_max: c_int = qwen4_plan.narrowMaxRows(self);
    const kv_matches = if (qwen4_state.ofConst(self).plans) |p| std.meta.eql(ctx.cache.config, p.kv) else true;
    const active_mrope_chunk = tok_seq > 1 and if (qwen4_state.ctxOfConst(ctx).mrope()) |mc|
        offset + @as(usize, @intCast(tok_seq)) <= mc.total
    else
        false;
    const is_wide = !plan_host.dispatch.narrowForwardFits(.{
        .rows = @intCast(@max(tok_seq, 0)),
        .max_narrow = @intCast(narrow_max),
        .kv_matches = kv_matches,
        .has_vision = ctx.vision_embeddings != null or active_mrope_chunk,
    });
    var ex = try qwen4_plan.beginExec(self, is_wide);
    errdefer {
        _ = qwen4_plan.logExecRefusal(&ex, @intCast(@max(tok_seq, 0)), offset);
        qwen4_plan.abortExec(&ex);
    }
    const out = blk: {
        if (self.expert_stream) |engine| engine.beginForward();

        self.spec_capture_ssm = ctx.capture_ssm_seq;
        defer self.spec_capture_ssm = false;

        // Vision rows splice into the `hidden`-wide embeddings BEFORE the
        // hyper-connection tile (the reference masked_scatters, then repeats).
        const x_dims = blk_h: {
            const stream_in = qwen4_state.ctxOfConst(ctx).stream_in;
            var emb = if (stream_in == null) try self.embedding(token_ids) else mlx.mlx_array_new();
            if (stream_in == null) emb = try self.applyVisionEmbeddingsWith(ctx, emb, token_ids);
            defer _ = mlx.mlx_array_free(emb);
            const x_shape = if (stream_in == null) mlx.getShape(emb) else mlx.getShape(token_ids);
            const reps = [_]c_int{ 1, 1, hc };
            var h_init = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(h_init);
            if (stream_in) |stream| {
                try mlx.check(mlx.mlx_array_set(&h_init, stream));
            } else {
                try mlx.check(mlx.mlx_tile(&h_init, emb, &reps, 3, self.s));
            }
            break :blk_h .{ .batch = x_shape[0], .seq_len = x_shape[1], .h = h_init };
        };
        const batch: c_int = x_dims.batch;
        const seq_len: c_int = x_dims.seq_len;
        const is_prefill = seq_len > 1;
        var h = x_dims.h;
        errdefer _ = mlx.mlx_array_free(h);
        if (qwen4_state.ofConst(self).stream_f32 or diagEnvOnCached(&qwen4_common.qwen4_stream_f32_env, "QWEN4_STREAM_F32")) {
            var h32 = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&h32, h, .float32, self.s));
            _ = mlx.mlx_array_free(h);
            h = h32;
        }
        // Boundary zero includes all HC streams, matching the layer outputs.
        if (ctx.capture_layers) |cl| if (cl.input) |slot| {
            _ = mlx.mlx_array_set(slot, h);
            if (ex.plans) |p| {
                qwen4_plan.keepCaptureLayer(self, p, slot) catch |e| {
                    _ = mlx.mlx_array_free(slot.*);
                    slot.* = .{ .ctx = null };
                    return e;
                };
            }
        };
        // M-RoPE chunk tables: read by every full-attn layer AND the QSA
        // indexer's queries (its pooled block keys take a strided build).
        try beginMropeChunk(self, ctx, @intCast(offset), @intCast(seq_len), mlx.mlx_array_dtype(h));
        defer endMropeChunk(ctx);
        var dt = mlx.DtypeTrace.begin("qwen4", h, if (ml.len > 0) switch (ml[0].attn) {
            .full => |f| f.q_w,
            .linear => |la| la.qkv_w,
        } else null);

        const eval_cadence = Trunk.prefillEvalCadence(
            Trunk.PREFILL_EVAL_CADENCE_DEFAULT,
            cfg.head_dim,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            @intCast(seq_len),
            @as(u64, @intCast(offset)) + @as(u64, @intCast(seq_len)),
            ctx.cache.config.scheme != .off,
        );

        var prof = try Qwen4FwdProf.init(seq_len, h);
        var pending: ?HcPending = null;
        defer if (pending) |*pd| pd.deinit();

        const ladder = if (ctx.batch_slots != null) qwen4_state.ofConst(self).decode_async_ladder else self.decode_async_ladder;
        var ladder_blocked = false;

        const defer_moe = loop_rt == null and self.expert_stream != null and self.imatrix == null and batch == 1 and seq_len == 1 and
            !prof.timing and !prof.ops and !dt.on and !dumping and qwen4_common.qwen4_trace == null and ctx.capture_layers == null and
            @as(u16, @bitCast(qwen4Standin())) == 0 and !decodeProfileEnabled() and
            !diagEnvOnCached(&qwen4_common.expert_defer_sync_env, "SUSHI_EXPERT_DEFER_SYNC");
        var deferred: ?DeferredQwenMoe = null;
        defer if (deferred) |*d| d.deinit();
        var loop_st: RowLoopState = .{};
        defer if (loop_rt != null) loop_st.deinit();
        const n_layers = layerCap(cfg.num_hidden_layers);
        const total_visits = if (loop_rt) |lp| qwen4_loop.visits(lp.meta, n_layers, lp.depth) else n_layers;
        var visit_idx: usize = 0;
        while (visit_idx < total_visits) {
            const vi = visitInfo(loop_rt, visit_idx);
            const layer_idx = vi.layer_idx;
            const li: u32 = @intCast(layer_idx);
            if (dumping) forward_diag.moe_dump_layer = li;
            const lw = &ml[layer_idx];
            if (loop_rt) |lp| {
                try loopBeforeVisit(self, lp, vi, &loop_st, &h, &pending, batch, seq_len);
            }
            qwen4_state.of(self).active_lora = vi.lora;
            defer qwen4_state.of(self).active_lora = null;
            const folded_bound = bindFoldedVisit(loop_rt, lw, vi);
            defer if (folded_bound) restoreFoldedVisit(loop_rt, lw, vi);

            const entry: *SSMCacheEntry = if (vi.pass >= 1)
                &qwen4_qsa_state.loopExtraOf(&entries[layer_idx]).?.extra_ssm[vi.pass - 1]
            else
                &entries[layer_idx];
            var pass_ctx_val: ForwardCtx = undefined;
            const pass_ctx: *ForwardCtx = if (vi.pass >= 1 and lw.attn == .full) blk_pc: {
                pass_ctx_val = ctx.*;
                pass_ctx_val.cache = &qwen4_qsa_state.loopExtraOf(&entries[layer_idx]).?.extra_kv.?;
                break :blk_pc &pass_ctx_val;
            } else ctx;
            const kv_li: u32 = if (vi.pass >= 1) @intCast(vi.pass - 1) else li;

            const next_safe = defer_moe and visit_idx + 1 < total_visits and streamedSuccessorSafe(&ml[visitInfo(loop_rt, visit_idx + 1).layer_idx]);
            if (deferred != null and !streamedSuccessorSafe(lw))
                _ = try verifyQwenMoe(self, &deferred, &h, &pending, batch, seq_len);
            var undo: ?StreamGdnUndo = if (deferred != null) try StreamGdnUndo.init(entry) else null;
            defer if (undo) |*u| u.deinit();
            var submitted: ?Trunk.StreamMoe = null;
            defer if (submitted) |*work| work.deinit();

            if (vi.pass == 0 and lw.ple != null and !qwen4_state.ctxOfConst(ctx).skip_ple) {
                const pw = &lw.ple.?;
                try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                const add = try qwen4_hc.pleForward(self, ctx, h, token_ids, pw, entry, layer_idx, batch, seq_len);
                defer _ = mlx.mlx_array_free(add);
                var h_ple = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_add(&h_ple, h, add, self.s));
                _ = mlx.mlx_array_free(h);
                h = h_ple;
                if (prof.timing) try qwen4_hc.plePreEval(self, ctx);
                try prof.lap(h, .ple);
            }

            const si = qwen4Standin();
            const la_target: ?usize = if (vi.pass == 0 and loop_rt == null and deferred == null and ctx.batch_slots == null and batch == 1 and seq_len <= 16 and lw.attn == .linear) blk_la: {
                const rt = qwen4_state.ofConst(self).kv_offload orelse break :blk_la null;
                const k: usize = rt.lookaheadK();
                if (k == 0 or layer_idx + k >= n_layers) break :blk_la null;
                const lt = layer_idx + k;
                if (ml[lt].attn != .full) break :blk_la null;
                break :blk_la lt;
            } else null;
            {
                const pq_ok = !si.hc and trunk_mod.shared().linear_tap == null and qwen4_common.qwen4_trace == null;
                const attn_plan: linear_mod.PreQuantPlan = if (pq_ok) switch (lw.attn) {
                    .linear => |*la| if (!si.gdn) qwen4_gdn.gdnInputPreQuantPlan(self, la, batch, seq_len, mlx.mlx_array_dtype(h)) else .none,
                    .full => |*fa| if (!si.attn) qwen4_attn.attnInputPreQuantPlan(self, fa, batch, seq_len, mlx.mlx_array_dtype(h)) else .none,
                } else .none;
                var did_attn_pq = false;
                if (attn_plan != .none) blk_pq_attn: {
                    var pre_pq = (try qwen4_hc.hcReadPendingPreQuant(self, &h, &lw.hc_attn.?, batch, seq_len, &pending, attn_plan)) orelse break :blk_pq_attn;
                    defer pre_pq.deinit();
                    try prof.lap(pre_pq.xqArray(), .hc_read);
                    if (la_target) |lt| {
                        try runQsaLookaheadProbe(self, ctx, h, &ml[lt], &entries[lt], @intCast(offset), batch, seq_len);
                    }
                    const attn_out = switch (lw.attn) {
                        .linear => |*la| try qwen4_gdn.gatedDeltaNetPreQuant(self, &pre_pq.qa, la, entry, layer_idx, batch, seq_len, is_prefill),
                        .full => |*fa| try qwen4_attn.qwen4AttnPreQuant(self, pass_ctx, &pre_pq.qa, fa, entry, kv_li, @intCast(offset), 0, batch, seq_len, is_prefill),
                    };
                    defer _ = mlx.mlx_array_free(attn_out);
                    try prof.lap(attn_out, if (lw.attn == .linear) .gdn else .attn);
                    try qwen4_hc.hcWriteOrDefer(self, &h, attn_out, pre_pq.inj, batch, seq_len, lw.hc_mlp.?.inject_flat, &pending);
                    if (prof.timing) try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                    try prof.lap(h, .hc_write);
                    did_attn_pq = true;
                }
                if (!did_attn_pq) {
                    var pre: qwen4_hc.HcRead = if (si.hc) try qwen4_hc.hcReadStandin(self, h, batch, seq_len) else try qwen4_hc.hcReadPending(self, &h, &lw.hc_attn.?, batch, seq_len, &pending);
                    defer pre.deinit();
                    try prof.lap(pre.mixed, .hc_read);
                    if (la_target) |lt| {
                        try runQsaLookaheadProbe(self, ctx, h, &ml[lt], &entries[lt], @intCast(offset), batch, seq_len);
                    }
                    const attn_out = switch (lw.attn) {
                        .linear => |*la| if (si.gdn) try standinRef(pre.mixed) else try gatedDeltaNet(self, pre.mixed, la, entry, layer_idx, batch, seq_len, is_prefill),
                        .full => |*fa| if (si.attn) try standinRef(pre.mixed) else try qwen4AttnWith(self, pass_ctx, pre.mixed, fa, entry, kv_li, @intCast(offset), 0, batch, seq_len, is_prefill),
                    };
                    defer _ = mlx.mlx_array_free(attn_out);
                    try prof.lap(attn_out, if (lw.attn == .linear) .gdn else .attn);
                    if (vi.pass == 0 and layer_idx == 3) if (qwen4_common.qwen4_trace) |tr| {
                        Qwen4Trace.set(&tr.attn3_input, pre.mixed);
                        Qwen4Trace.set(&tr.attn3_out, attn_out);
                    };
                    if (vi.pass == 0 and layer_idx == 0) if (qwen4_common.qwen4_trace) |tr| {
                        Qwen4Trace.set(&tr.mixed_attn, pre.mixed);
                        Qwen4Trace.set(&tr.inj_attn, pre.inj);
                        Qwen4Trace.set(&tr.attn_out, attn_out);
                    };
                    if (si.hc) h = try qwen4_hc.hcWrite(self, h, attn_out, pre.inj, batch, seq_len) else try qwen4_hc.hcWriteOrDefer(self, &h, attn_out, pre.inj, batch, seq_len, lw.hc_mlp.?.inject_flat, &pending);
                    if (prof.timing) try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                    try prof.lap(h, .hc_write);
                }
            }
            if (vi.pass >= 1 and lw.attn == .full) {
                qwen4_state.ctxOf(ctx).qsa_arms = qwen4_state.ctxOfConst(&pass_ctx_val).qsa_arms;
            }

            const dense_plan: linear_mod.PreQuantPlan = if (!si.hc and !si.mlp and lw.mlp == .dense and deferred == null and
                trunk_mod.shared().linear_tap == null and qwen4_common.qwen4_trace == null and batch > 0 and seq_len > 0)
                linear_mod.Linear.sharedPreQuantPlan(self.linearCtx(), &.{ &lw.mlp.dense.gate, &lw.mlp.dense.up }, @as(usize, @intCast(batch)) * @as(usize, @intCast(seq_len)), @intCast(cfg.hidden_size), mlx.mlx_array_dtype(h))
            else
                .none;
            const next_vi = if (visit_idx + 1 < total_visits) visitInfo(loop_rt, visit_idx + 1) else null;
            const need_flush_after = loop_rt != null and ((vi.in_core and (vi.is_core_exit or (loop_rt.?.meta.mixer_source == .layer_tap and vi.mixer_idx != null and vi.pass + 1 < loop_rt.?.depth))) or
                (next_vi != null and next_vi.?.in_core and (next_vi.?.is_core_entry or (next_vi.?.pass >= 1 and next_vi.?.mixer_idx != null))));
            const next_inject = if (!si.hc and next_vi != null and !need_flush_after) (if (ml[next_vi.?.layer_idx].hc_attn) |ha| ha.inject_flat else mlx.mlx_array{ .ctx = null }) else mlx.mlx_array{ .ctx = null };
            var mlp_out: mlx.mlx_array = .{};
            defer if (mlp_out.ctx != null) {
                _ = mlx.mlx_array_free(mlp_out);
            };
            var did_dense_pq = false;
            if (dense_plan != .none) blk_pq_dense: {
                var pre2_pq = (try qwen4_hc.hcReadPendingPreQuant(self, &h, &lw.hc_mlp.?, batch, seq_len, &pending, dense_plan)) orelse break :blk_pq_dense;
                defer pre2_pq.deinit();
                try prof.lap(pre2_pq.xqArray(), .hc_read);
                const mixed_shape = [_]c_int{ batch, seq_len, @intCast(cfg.hidden_size) };
                mlp_out = try trunk_ops.denseMLPPreQuant(self, pre2_pq.qa.?, &mixed_shape, &lw.mlp.dense);
                pre2_pq.qa.?.deinit();
                pre2_pq.qa = null;
                try prof.lap(mlp_out, .mlp);
                try qwen4_hc.hcWriteOrDefer(self, &h, mlp_out, pre2_pq.inj, batch, seq_len, next_inject, &pending);
                if (prof.timing) try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                try prof.lap(h, .hc_write);
                did_dense_pq = true;
            }
            if (!did_dense_pq) {
                var pre2: qwen4_hc.HcRead = if (si.hc) try qwen4_hc.hcReadStandin(self, h, batch, seq_len) else try qwen4_hc.hcReadPending(self, &h, &lw.hc_mlp.?, batch, seq_len, &pending);
                defer pre2.deinit();
                try prof.lap(pre2.mixed, .hc_read);
                mlp_out = if (si.mlp) try standinRef(pre2.mixed) else switch (lw.mlp) {
                    .moe => |*mw| try qwen4_moe.moeMlpWithLora(
                        self,
                        pre2.mixed,
                        mw,
                        if (self.expert_stream != null) .{
                            .ctx = ctx,
                            .layer = @intCast(layer_idx),
                            .deferred = if (next_safe or deferred != null) &submitted else null,
                        } else null,
                        vi.lora,
                    ),
                    .dense => |*dw| try self.denseMLP(pre2.mixed, dw),
                };
                if (deferred != null) {
                    if (!try verifyQwenMoe(self, &deferred, &h, &pending, batch, seq_len)) {
                        undo.?.restore(entry);
                        continue;
                    }
                }
                if (submitted) |*work| {
                    if (next_safe) {
                        const saved_h = try standinRef(h);
                        errdefer _ = mlx.mlx_array_free(saved_h);
                        const saved_inj = try standinRef(pre2.inj);
                        deferred = .{ .moe = work.*, .h = saved_h, .inj = saved_inj };
                        submitted = null;
                    } else {
                        const exact = try self.finishStreamedMoe(work, &lw.mlp.moe, null);
                        _ = mlx.mlx_array_free(mlp_out);
                        mlp_out = exact;
                    }
                }
                try prof.lap(mlp_out, .mlp);
                if (vi.pass == 0 and layer_idx == 0) if (qwen4_common.qwen4_trace) |tr| {
                    Qwen4Trace.set(&tr.mixed_mlp, pre2.mixed);
                    Qwen4Trace.set(&tr.inj_mlp, pre2.inj);
                    Qwen4Trace.set(&tr.mlp_out, mlp_out);
                };
                if (si.hc) h = try qwen4_hc.hcWrite(self, h, mlp_out, pre2.inj, batch, seq_len) else try qwen4_hc.hcWriteOrDefer(self, &h, mlp_out, pre2.inj, batch, seq_len, next_inject, &pending);
                if (prof.timing) try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                try prof.lap(h, .hc_write);
            }
            if (loop_rt) |lp| {
                try loopAfterVisit(self, lp, vi, &loop_st, &h, &pending, batch, seq_len, thinkingMaskForCtx(ctx), true);
            }
            prof.endLayer(if (lw.ple != null) .ple else if (lw.attn == .linear) .gdn else .attn);
            if (ladder != 0 and seq_len == 1 and (visit_idx + 1) % ladder == 0 and !ladder_blocked) {
                // The host-filled PLE leaf must be ready before early evaluation.
                // A lazy token stays unresolved until the previous forward's draw finishes.
                if (qwen4_state.ctxOfConst(ctx).ple_pending) |pp| {
                    var ids_available = false;
                    if (mlx._mlx_array_is_available(&ids_available, pp.token_ids) == 0 and ids_available)
                        try qwen4_hc.flushDeferredPle(self, ctx)
                    else
                        ladder_blocked = true;
                }
                if (!ladder_blocked) {
                    // The HC write of mlp_out is deferred to the next read.
                    Trunk.ladderStepMulti(&.{ h, mlp_out }, ladder, visit_idx, seq_len);
                    if (ctx.batch_slots != null and !qwen4_common.qwen4_batched_ladder_engaged) {
                        qwen4_common.qwen4_batched_ladder_engaged = true;
                        log.info("[qwen4] batched decode ladder engaged: slots={d} stride={d}\n", .{ batch, ladder });
                    }
                }
            }

            if (vi.pass == 0) if (ctx.capture_layers) |cl| {
                for (cl.ids, cl.out) |cid, *slot| {
                    if (cid == li) {
                        try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                        if (cl.hc_mean == 0) {
                            _ = mlx.mlx_array_set(slot, h);
                        } else {
                            const tap = try hcStreamMean(self.s, h, cl.hc_mean);
                            _ = mlx.mlx_array_free(slot.*);
                            slot.* = tap;
                        }
                        if (ex.plans) |p| {
                            qwen4_plan.keepCaptureLayer(self, p, slot) catch |e| {
                                _ = mlx.mlx_array_free(slot.*);
                                slot.* = .{ .ctx = null };
                                return e;
                            };
                        }
                    }
                }
            };
            if (is_prefill and Trunk.prefillEvalCadenceApplies(seq_len) and ((visit_idx + 1) % eval_cadence == 0 or visit_idx + 1 == total_visits)) {
                try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                try qwen4_hc.plePreEval(self, ctx);
                try Trunk.evalCadencePoint(h, ctx.ssm_entries);
            }
            dt.layer(h, visit_idx);
            visit_idx += 1;
        }
        std.debug.assert(deferred == null);

        if (qwen4_state.ctxOfConst(ctx).capture_stream_all != null or ctx.capture_hidden != null or ctx.capture_hidden_all != null) {
            try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
            try qwen4_hc.plePreEval(self, ctx);
        }
        ctx.moe_seq_offset.* += @intCast(seq_len);
        dt.end(h);
        prof.report(seq_len, @as(usize, @intCast(offset)) + @as(usize, @intCast(seq_len)), ctx.capture_ssm_seq, cfg.num_hidden_layers - cfg.attnCacheLayerCount(), cfg.attnCacheLayerCount());
        Qwen4AttnProf.flush(seq_len, @as(usize, @intCast(offset)) + @as(usize, @intCast(seq_len)));
        if (qwen4_state.ctxOfConst(ctx).capture_stream_all) |target| try capturePrefillHidden(self.s, target, h, true);
        // On this arch the spec "hidden" IS the pre-mixer stream: the MTP head
        // consumes `[B, L, hc*hidden]`, never the mixed 2560 (vLLM/SGLang).
        // Settle only chunked prefill so its large chunk releases before `lm_head`;
        // 1-row capture and verify rows skip the mid-forward GPU drain.
        const settle = is_prefill and !qwen4_state.ctxOfConst(ctx).verify_rows;
        if (ctx.capture_hidden) |target| {
            try capturePrefillHiddenLast(self.s, target, h, settle);
        }
        if (ctx.capture_hidden_all) |target_all| try capturePrefillHidden(self.s, target_all, h, settle);

        const lm_logits_cap: ?c_int = if (ex.plans) |p| p.logits_rows else qwen4_plan.dry_logits_cap;
        const lm_last_only = !ctx.skip_lm_head and seq_len > 1 and (if (lm_logits_cap) |cap| seq_len > cap else false);
        var head_seq_len = seq_len;
        if (lm_last_only) {
            try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
            var h_last = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(h_last);
            const h_shape = mlx.getShape(h);
            const start = [_]c_int{ 0, seq_len - 1, 0 };
            const stop = [_]c_int{ h_shape[0], seq_len, h_shape[2] };
            const strides = [_]c_int{ 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&h_last, h, &start, 3, &stop, 3, &strides, 3, self.s));
            _ = mlx.mlx_array_free(h);
            h = h_last;
            head_seq_len = 1;
        }

        var logits: mlx.mlx_array = blk_head: {
            if (!ctx.skip_lm_head and self.head.s.ctx != null and !ctx.argmax_only and
                trunk_mod.shared().linear_tap == null and qwen4_common.qwen4_trace == null and batch > 0 and head_seq_len > 0)
            {
                const rows: usize = @as(usize, @intCast(batch)) * @as(usize, @intCast(head_seq_len));
                const hidden: c_int = @intCast(cfg.hidden_size);
                const lctx = self.linearCtx();
                const head_plan = self.head.linear.preQuantPlan(lctx, rows, hidden, mlx.mlx_array_dtype(h), false);
                if (head_plan != .none) {
                    if (try qwen4_hc.hcReadPendingPreQuant(self, &h, &qwen4_state.ofConst(self).mixer.?, batch, head_seq_len, &pending, head_plan)) |mix_pq_val| {
                        var mix_pq = mix_pq_val;
                        defer mix_pq.deinit();
                        _ = mlx.mlx_array_free(h);
                        h = .{ .ctx = null };
                        if (comptime builtin.is_test) trunk_mod.head_rows_for_test +%= rows;
                        const mixed_shape = [_]c_int{ batch, head_seq_len, hidden };
                        break :blk_head (try self.head.linear.applyPreQuant(lctx, mix_pq.qa.?, &mixed_shape)) orelse return error.PreQuantApplyFailed;
                    }
                }
            }
            const mix = try qwen4_hc.hcReadPending(self, &h, &qwen4_state.ofConst(self).mixer.?, batch, head_seq_len, &pending);
            // The function-scope errdefer reads `h` at unwind time, so surrender the handle where it is released.
            _ = mlx.mlx_array_free(h);
            h = .{ .ctx = null };
            if (mix.inj.ctx != null) _ = mlx.mlx_array_free(mix.inj);
            var final = mix.mixed;
            if (ctx.skip_lm_head) {
                if (self.expert_stream) |engine| engine.finishForward(@intCast(batch * seq_len));
                errdefer _ = mlx.mlx_array_free(final);
                if (ex.plans) |p| {
                    try qwen4_plan.keepInFixedOne(&p.wide_final_fixed, &final, 1, self.s);
                    if (ctx.capture_hidden) |t| try qwen4_plan.keepInFixedSlice(&p.hidden_fixed, &p.hidden_turn, t, 1, self.s);
                    if (ctx.capture_hidden_all) |t| {
                        if (seq_len > verify_max and p.wide_hidden_all_fixed[0] != null) {
                            try qwen4_plan.keepInFixed(&p.wide_hidden_all_fixed, &p.wide_hidden_all_turn, t, 1, self.s);
                        } else {
                            try qwen4_plan.keepInFixedSlice(&p.hidden_all_fixed, &p.hidden_all_turn, t, 1, self.s);
                        }
                    }
                    if (qwen4_state.ctxOfConst(ctx).capture_stream_all) |t| {
                        try qwen4_plan.keepInFixedSlice(&p.stream_fixed, &p.stream_turn, t, 1, self.s);
                    }
                }
                break :blk final;
            }
            const lgs = blk_lm: {
                errdefer _ = mlx.mlx_array_free(final);
                break :blk_lm try self.lmHeadProject(final, ctx.argmax_only);
            };
            _ = mlx.mlx_array_free(final);
            break :blk_head lgs;
        };
        if (self.expert_stream) |engine| engine.finishForward(@intCast(batch * seq_len));
        errdefer _ = mlx.mlx_array_free(logits);
        if (ex.plans) |p| {
            if (mlx.mlx_array_dtype(logits) != .bfloat16) {
                try qwen4_plan.keepGlue(self, &logits);
            } else if (mlx.mlx_array_size(logits) <= self.config.vocab_size) {
                try qwen4_plan.keepInFixedSlice(&p.decode_logits_fixed, &p.decode_logits_turn, &logits, 1, self.s);
            } else if (seq_len > verify_max and p.final_span_logits_fixed != null) {
                try qwen4_plan.keepInFixedOne(&p.final_span_logits_fixed, &logits, 1, self.s);
            } else {
                try qwen4_plan.keepInFixedSlice(&p.verify_logits_fixed, &p.verify_logits_turn, &logits, 1, self.s);
            }
            if (ctx.capture_hidden) |t| try qwen4_plan.keepInFixedSlice(&p.hidden_fixed, &p.hidden_turn, t, 1, self.s);
            if (ctx.capture_hidden_all) |t| {
                if (seq_len > verify_max and p.wide_hidden_all_fixed[0] != null) {
                    try qwen4_plan.keepInFixed(&p.wide_hidden_all_fixed, &p.wide_hidden_all_turn, t, 1, self.s);
                } else {
                    try qwen4_plan.keepInFixedSlice(&p.hidden_all_fixed, &p.hidden_all_turn, t, 1, self.s);
                }
            }
            if (qwen4_state.ctxOfConst(ctx).capture_stream_all) |t| {
                try qwen4_plan.keepInFixedSlice(&p.stream_fixed, &p.stream_turn, t, 1, self.s);
            }
        }
        break :blk logits;
    };
    errdefer _ = mlx.mlx_array_free(out);
    try qwen4_plan.endExec(&ex);
    if (!api.core_mod.dryOn() and ctx.batch_slots == null and !ctx.skip_lm_head and !qwen4_state.ctxOfConst(ctx).verify_rows) {
        if (qwen4_state.ofConst(self).kv_offload) |rt| {
            try maybeBenchHydrateFrozenContext(self, ctx, rt);
        }
    }
    return out;
}

/// Early-Residual QSA Lookahead probe (`SUSHI_QSA_LOOKAHEAD_K=0|1|2|3`, default `2`):
/// Runs `target_lw`'s exact `hcRead` + `idx_qk` + `q_rope` + `qsaSelectBlocks` READ-ONLY on
/// the early residual stream `h` against existing `target_entry.qsa_pooled` (zero mutation to
/// `h`, `target_entry`, `qsa_pooled`, or `cache`!) and enqueues a `.lookahead` offload job
/// (signaling `ev_gpu_step` with NO `waitReady`) so `workerMain` fetches & pins predicted pages
/// at full `W=16` P0 bandwidth behind the intervening GDN+MoE layers.
pub fn runQsaLookaheadProbe(
    self: *Trunk,
    ctx: *ForwardCtx,
    h: mlx.mlx_array,
    target_lw: *const trunk_mod.MoeLayerWeights,
    target_entry: *SSMCacheEntry,
    cache_len: c_int,
    batch: c_int,
    seq_len: c_int,
) !void {
    const rt = qwen4_state.ofConst(self).kv_offload orelse return;
    if (batch != 1 or seq_len <= 0 or seq_len > 16) return;
    if (ctx.batch_slots != null) return;
    if (target_lw.attn != .full or target_lw.hc_attn == null) return;
    const fa = &target_lw.attn.full;
    const si = qwen4Standin();
    if (fa.idx_qk_w.ctx == null or si.attn_qsa or si.hc) return;

    const cfg = &self.config;
    const ratio: c_int = @intCast(cfg.indexer_compress_ratio);
    const budget: c_int = @intCast(cfg.indexer_budget);
    const block_topk: c_int = @divTrunc(budget, ratio);
    const kv: c_int = cache_len + seq_len;
    if (kv <= budget + ratio - 1 or block_topk <= 0) return;
    if (target_entry.qsa_pooled.ctx == null) return;
    const nb_cached: c_int = mlx.getShape(target_entry.qsa_pooled)[1];
    if (nb_cached <= block_topk) return;
    if (!qwen4_qsa_select.qsaPooledRowContiguous(target_entry.qsa_pooled) or !mlx.streamIsGpu(self.s)) return;

    const dry = api.core_mod.dryOn();
    const acc = qwen4_qsa_state.qsaAccel(target_entry);
    var req_slot: u8 = 0;
    var layer_ord: u8 = 0;
    var pos0: usize = @intCast(cache_len);
    if (!dry) {
        if (!acc.offload_bound or acc.offload_ctx != @as(?*anyopaque, @ptrCast(rt))) return;
        req_slot = acc.offload_slot;
        layer_ord = acc.offload_ord;
        pos0 = rt.layerState(req_slot, layer_ord).pos;
        if (!rt.shouldLookahead(layer_ord, pos0)) return;
    } else {
        if (rt.lookaheadK() == 0) return;
    }

    // Subsample MTP verify rows to a contiguous prefix (`la_rows`, default 1 = committed row 0):
    // 7x less GPU compute (`hcRead`, `idx_qk`, `qsaSelectBlocks`), zero copy, exact RoPE offset,
    // and eliminates false-positive SSD reads from speculative draft rows 1..6.
    const la_rows: c_int = @min(seq_len, @as(c_int, rt.lookaheadRows()));
    var h_la_owned = mlx.mlx_array_new();
    defer if (h_la_owned.ctx != null) {
        _ = mlx.mlx_array_free(h_la_owned);
    };
    const h_la: mlx.mlx_array = if (la_rows < seq_len) blk_s: {
        const hsh = mlx.getShape(h);
        try mlx.check(mlx.mlx_slice(&h_la_owned, h, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, la_rows, hsh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.s));
        break :blk_s h_la_owned;
    } else h;

    var la_pre = try qwen4_hc.hcRead(self, h_la, &target_lw.hc_attn.?, batch, la_rows);
    defer la_pre.deinit();

    const n_idx: c_int = @intCast(cfg.indexer_n_heads);
    const idx_hd: c_int = @intCast(cfg.indexer_head_dim);
    const rope_dims: c_int = @intFromFloat(@as(f32, @floatFromInt(cfg.head_dim)) * cfg.partial_rotary_factor);
    const la_qk = try self.qmatmul(la_pre.mixed, &fa.idx_qk);
    defer _ = mlx.mlx_array_free(la_qk);

    var q_rope = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_rope);
    var fused_idx_q = false;
    if ((idx_hd == 128 or idx_hd == 256) and qwen4_state.ctxOfConst(ctx).mrope_cos_cur == null and
        qwen4_qsa_select.fusedIdxQNormRopeApplies(self.s, la_qk, fa.idx_q_norm, self.scalars.rms_eps_arr, n_idx, la_rows, idx_hd, rope_dims))
    blk: {
        const use_yarn = self.yarnActive();
        const eff_off: c_int = cache_len + (if (qwen4_state.ctxOfConst(ctx).mrope_pos != null) qwen4_state.ctxOfConst(ctx).mrope_delta else 0);
        const rope_family: usize = if (use_yarn) 1 else 0;
        const rope_base = mlx.mlx_optional_float{ .value = cfg.rope_theta, .has_value = !use_yarn };
        const rope_freqs: mlx.mlx_array = if (use_yarn) self.yarn.freqs.? else .{ .ctx = null };
        const rope_mscale: f32 = if (use_yarn) cfg.yarn_attention_factor else 1.0;
        const angles = try self.qkAngleRowsFor(rope_family, rope_dims, rope_base, rope_freqs, eff_off, la_rows, rope_mscale);
        defer angles.deinit();
        const fused_q = (try qwen4_qsa_select.fusedIdxQNormRope(
            self.s,
            la_qk,
            fa.idx_q_norm,
            angles.arr,
            self.scalars.rms_eps_arr,
            n_idx,
            la_rows,
            idx_hd,
            rope_dims,
        )) orelse break :blk;
        _ = mlx.mlx_array_free(q_rope);
        q_rope = fused_q;
        fused_idx_q = true;
    }
    if (!fused_idx_q) {
        const strides3 = [_]c_int{ 1, 1, 1 };
        var q = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q);
        try mlx.check(mlx.mlx_slice(&q, la_qk, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, la_rows, n_idx * idx_hd }, 3, &strides3, 3, self.s));
        const q_shape = [_]c_int{ batch, la_rows, n_idx, idx_hd };
        var q4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q4);
        try mlx.check(mlx.mlx_reshape(&q4, q, &q_shape, 4, self.s));
        const qn = try self.rmsNorm(q4, fa.idx_q_norm);
        defer _ = mlx.mlx_array_free(qn);
        const perm = [_]c_int{ 0, 2, 1, 3 };
        var qt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qt);
        try mlx.check(mlx.mlx_transpose_axes(&qt, qn, &perm, 4, self.s));
        if (qwen4_state.ctxOfConst(ctx).mrope_cos_cur) |cos| {
            _ = mlx.mlx_array_free(q_rope);
            if (la_rows < seq_len) {
                const csh = mlx.getShape(cos);
                var cos_la = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cos_la);
                var sin_la = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sin_la);
                const sin = qwen4_state.ctxOfConst(ctx).mrope_sin_cur.?;
                try mlx.check(mlx.mlx_slice(&cos_la, cos, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ csh[0], csh[1], la_rows, csh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, self.s));
                try mlx.check(mlx.mlx_slice(&sin_la, sin, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ csh[0], csh[1], la_rows, csh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, self.s));
                q_rope = try self.applyMrope(qt, cos_la, sin_la, rope_dims);
            } else {
                q_rope = try self.applyMrope(qt, cos, qwen4_state.ctxOfConst(ctx).mrope_sin_cur.?, rope_dims);
            }
        } else {
            const eff_off: c_int = cache_len + (if (qwen4_state.ctxOfConst(ctx).mrope_pos != null) qwen4_state.ctxOfConst(ctx).mrope_delta else 0);
            const use_yarn = self.yarnActive();
            try mlx.check(mlx.mlx_fast_rope(&q_rope, qt, rope_dims, false, mlx.mlx_optional_float{
                .value = cfg.rope_theta,
                .has_value = !use_yarn,
            }, 1.0, eff_off, if (use_yarn) self.yarn.freqs.? else .{ .ctx = null }, self.s));
            if (use_yarn) {
                try qwen4_common.yarnScaleRotated(self, &q_rope, rope_dims);
            }
        }
    }

    if (!qwen4_qsa_select.qsaScoreFusedEligibleFrom(q_rope, target_entry.qsa_pooled)) return;

    const la_blocks = try qwen4_qsa.qsaSelectBlocks(
        self,
        q_rope,
        .{ .ctx = null },
        target_entry.qsa_pooled,
        cache_len,
        la_rows,
        nb_cached,
        block_topk,
        true,
    );
    defer _ = mlx.mlx_array_free(la_blocks);
    if (dry or la_blocks.ctx == null) return;

    const bsh = mlx.getShape(la_blocks);
    if (bsh.len != 3 or bsh[1] <= 0 or bsh[2] <= 0) return;
    _ = try rt.scheduleLookahead(.{
        .req_slot = req_slot,
        .layer_ord = layer_ord,
        .kind = .rows,
        .rows = @intCast(bsh[1]),
        .cols = @intCast(bsh[2]),
        .logical_kL = @intCast(pos0),
        .blocks_arr = la_blocks,
        .is_prefill = false,
    });
}

var bench_hydrate_tokens_cache: ?usize = null;

fn benchHydrateTargetTokens() usize {
    if (bench_hydrate_tokens_cache) |v| return v;
    const raw = std.c.getenv("SUSHI_KV_OFFLOAD_BENCH_HYDRATE_TOKENS") orelse {
        bench_hydrate_tokens_cache = 0;
        return 0;
    };
    const parsed = std.fmt.parseInt(usize, std.mem.sliceTo(raw, 0), 10) catch 0;
    bench_hydrate_tokens_cache = parsed;
    return parsed;
}

fn benchSplitMix64(x0: u64) u64 {
    var x = x0 +% 0x9E37_79B9_7F4A_7C15;
    x = (x ^ (x >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    x = (x ^ (x >> 27)) *% 0x94D0_49BB_1331_11EB;
    return x ^ (x >> 31);
}

fn benchHydrateQsaEntry(self: *Trunk, entry: *SSMCacheEntry, ord: u8, target: usize, ratio: usize) !void {
    const acc = qwen4_qsa_state.qsaAccel(entry);
    const target_blocks: usize = target / ratio;
    if (entry.qsa_pooled.ctx != null) {
        const psh = mlx.getShape(entry.qsa_pooled);
        if (psh.len == 3 and psh[0] == 1 and psh[1] > 0 and psh[2] > 0) {
            const seed_blocks: usize = @intCast(psh[1]);
            const idx_hd: usize = @intCast(psh[2]);
            const src_contig = try api.contiguous(entry.qsa_pooled);
            defer api.free(src_contig);
            try mlx.check(mlx.mlx_array_eval(src_contig));
            const src_ptr = mlx.mlx_array_data_bfloat16(src_contig) orelse return error.MlxError;

            const dst = try self.allocator.alloc(u16, target_blocks * idx_hd);
            defer self.allocator.free(dst);
            const copy_blocks = @min(seed_blocks, target_blocks);
            @memcpy(dst[0 .. copy_blocks * idx_hd], src_ptr[0 .. copy_blocks * idx_hd]);
            for (copy_blocks..target_blocks) |blk| {
                const h = benchSplitMix64((@as(u64, ord) << 32) ^ @as(u64, blk));
                const gain: f32 = 0.80 + 0.40 * (@as(f32, @floatFromInt(h & 0xFFFF)) / 65535.0);
                const rot: usize = @intCast((h >> 16) % idx_hd);
                const src_row = src_ptr[(blk % seed_blocks) * idx_hd ..][0..idx_hd];
                const dst_row = dst[blk * idx_hd ..][0..idx_hd];
                for (0..idx_hd) |d| {
                    const v_f32: f32 = @bitCast(@as(u32, src_row[(d + rot) % idx_hd]) << 16);
                    const scaled: u32 = @bitCast(v_f32 * gain);
                    dst_row[d] = @intCast((scaled + 0x7FFF + ((scaled >> 16) & 1)) >> 16);
                }
            }

            const new_pooled = try mlx.newData(dst.ptr, &.{ 1, @intCast(target_blocks), @intCast(idx_hd) }, .bfloat16);
            errdefer _ = mlx.mlx_array_free(new_pooled);
            try mlx.check(mlx.mlx_array_eval(new_pooled));
            _ = mlx.mlx_array_free(entry.qsa_pooled);
            entry.qsa_pooled = new_pooled;
        }
    }
    entry.qsa_hist_rows = @intCast(target);
    acc.pooled_buf.deinit();
    acc.pooled_buf = .none;
    acc.pooled_alt.deinit();
    acc.pooled_alt = .none;
    acc.pooled_blocks = 0;
    acc.clearScoreBank();
    acc.reserve_rows = @max(acc.reserve_rows, target + 4096);
    acc.end_rows = @max(acc.end_rows, target + 4096);
}

/// Benchmark-only frozen-context bulk hydrator gated strictly by `SUSHI_KV_OFFLOAD_BENCH_HYDRATE_TOKENS`.
/// Runs right after a real seed prefill (`cur_pos >= 256`, outside plan execution) to expand all trunk
/// QSA layers (and live MTP head if offload-bound) `.kvp` SSD files and `qsa_pooled` banks to
/// `target_tokens` (e.g. `800,000`) in seconds with zero `MtpPositionGap`.
fn maybeBenchHydrateFrozenContext(self: *Trunk, ctx: *ForwardCtx, rt: *qwen4_offload.Runtime) !void {
    const raw_target = benchHydrateTargetTokens();
    if (raw_target == 0 or !mlx.engine.sealed()) return;
    const entries = ctx.ssm_entries orelse return;
    const cfg = &self.config;
    const ratio: usize = @max(@as(usize, cfg.indexer_compress_ratio), 1);

    // Locate the first offload-bound trunk QSA layer and verify this is a real seed prompt (not `warmServed`).
    const n_layers: usize = @min(@as(usize, cfg.num_hidden_layers), entries.len);
    var req_slot: ?u8 = null;
    var seed_pos: usize = 0;
    for (0..n_layers) |l| {
        if (cfg.isLinearLayer(@intCast(l))) continue;
        const acc = qwen4_qsa_state.qsaAccel(&entries[l]);
        if (acc.offload_bound and acc.offload_ctx == @as(?*anyopaque, @ptrCast(rt))) {
            req_slot = acc.offload_slot;
            seed_pos = rt.layerState(acc.offload_slot, acc.offload_ord).pos;
            break;
        }
    }
    const slot = req_slot orelse return;
    // Preserve `seed_pos % ratio` so existing `qsa_leftover` rows stay exact for both trunk and MTP head.
    const target: usize = (raw_target / ratio) * ratio + (seed_pos % ratio);
    if (seed_pos < 256 or target <= seed_pos) return;

    const io_ = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Clock.awake.now(io_).nanoseconds;
    try api.synchronize(self.s);

    var total_bytes: u64 = 0;
    var mtp_live_storage: qwen4_common.Qwen4MtpLive = undefined;
    var mtp_live_ptr: ?*qwen4_common.Qwen4MtpLive = null;

    {
        const owned = mlx.engine.widePhase();
        defer owned.end();

        for (0..n_layers) |l| {
            if (cfg.isLinearLayer(@intCast(l))) continue;
            const ord = qwen4_offload.Runtime.trunkOrdinal(cfg, @intCast(l)) orelse continue;
            const entry = &entries[l];
            const acc = qwen4_qsa_state.qsaAccel(entry);
            if (!acc.offload_bound or acc.offload_ctx != @as(?*anyopaque, @ptrCast(rt))) continue;

            total_bytes += try rt.hydrateBenchLayer(slot, ord, target, self.s);
            if (l < ctx.cache.entries.len) {
                ctx.cache.entries[l].offset = target;
            }
            try benchHydrateQsaEntry(self, entry, ord, target, ratio);
        }

        // Hydrate the active MTP head symmetrically so `m.pos_base + m.seq_offset == target` (zero `MtpPositionGap`).
        if (qwen4_state.of(self).mtp) |*m| {
            const m_acc = qwen4_qsa_state.qsaAccel(&m.entry);
            if (m_acc.offload_bound and m_acc.offload_ctx == @as(?*anyopaque, @ptrCast(rt)) and
                m_acc.offload_slot == slot and
                m.seq_offset >= 256 and m.seq_offset <= seed_pos)
            {
                const gap: usize = seed_pos - m.seq_offset;
                const mtp_target: usize = target - gap;
                total_bytes += try rt.hydrateBenchLayer(m_acc.offload_slot, m_acc.offload_ord, mtp_target, self.s);
                if (cfg.num_hidden_layers < m.cache.entries.len) {
                    m.cache.entries[cfg.num_hidden_layers].offset = mtp_target;
                }
                if (m.cache.entries.len > 0) {
                    m.cache.entries[0].offset = mtp_target;
                }
                m.cache.step = mtp_target;
                m.cache.end_tokens = @max(m.cache.end_tokens, mtp_target + 4096);
                m.seq_offset = mtp_target;
                try benchHydrateQsaEntry(self, &m.entry, m_acc.offload_ord, mtp_target, ratio);
                mtp_live_storage = .{
                    .cache = &m.cache,
                    .entry = &m.entry,
                    .seq_offset = &m.seq_offset,
                    .pos_base = &m.pos_base,
                    .qsa_marks = &m.qsa_marks,
                };
                mtp_live_ptr = &mtp_live_storage;
            }
        }
    }

    ctx.cache.step = target;
    ctx.cache.end_tokens = @max(ctx.cache.end_tokens, target + 4096);
    ctx.moe_seq_offset.* = target;
    try qwen4_store.reserveFor(self, ctx.cache, ctx.ssm_entries, target + 4096, mtp_live_ptr);

    const t1 = std.Io.Clock.awake.now(io_).nanoseconds;
    const elapsed_ms: u64 = @intCast(@max(t1 - t0, 0) / std.time.ns_per_ms);
    log.info(
        "[qwen4-offload-bench] hydrated pos={d} kvp_mb={d} mtp={s} in {d} ms\n",
        .{ target, total_bytes / (1024 * 1024), if (mtp_live_ptr != null) "yes" else "no", elapsed_ms },
    );
}

/// Packed prefill: several prompts' token rows forward as ONE `[1, total, hc*hidden]` stream through the tokenwise
/// trunk (embeddings, hyper-connections, MoE/dense MLPs, final mixer, lm_head), while the stateful pieces — PLE,
/// GDN recurrent state, full-attention KV/RoPE/QSA — run per row over that row's slice with the row's own ctx, cache
/// and entries. Each row's prompt is therefore bit-identical to its solo prefill: no row's tokens ever enter another
/// row's attention, recurrent scan, or PLE window, and the shared trunk ops are tokenwise. Serves both `qwen4_moe`
/// (H=2048/R=256/gqa=8) and `qwen4_exp` (H=2560/R=320/gqa=12) — one code path over `cfg`, never per-arch geometry.
///
/// Rows must be text-only cold or prefix-restored prefills: a vision splice, M-RoPE positions, LoopCD visits, a streamed-expert engine,
/// or a spec-capture verify would each need per-row state the joined stream does not carry, and the caller refuses
/// groups with any of them (`qwen4_sched.packedPrefillEligible`). Each row's `ctx.moe_seq_offset` advances by its own
/// span, its `cache.step` by its own writes, and its captured hiddens land in `row`'s spans (`PrefilledRow.take`).
pub fn forwardQwen4PrefillRows(
    self: *Trunk,
    token_rows: []const mlx.mlx_array,
    ctxs: []const *ForwardCtx,
    rows: []const *model_handle.PrefilledRow,
) !void {
    const n = token_rows.len;
    std.debug.assert(n >= 1 and n <= MAX_BATCH_ROWS and ctxs.len == n and rows.len == n);
    const ml = self.moe_layers orelse return error.PackedPrefillUnsupported;
    const cfg = &self.config;
    if (activeLoopOf(self) != null) return error.PackedPrefillUnsupported;
    const hc: c_int = @intCast(cfg.hc_count);
    var seqs: [MAX_BATCH_ROWS]c_int = undefined;
    var starts: [MAX_BATCH_ROWS]c_int = undefined;
    var gens: [MAX_BATCH_ROWS]u64 = undefined;
    var offsets: [MAX_BATCH_ROWS]usize = undefined;
    var total: c_int = 0;
    var kv_end: u64 = 0;
    for (token_rows, ctxs, 0..) |tokens, ctx, i| {
        const sh = mlx.getShape(tokens);
        seqs[i] = sh[1];
        starts[i] = total;
        total += seqs[i];
        offsets[i] = ctx.moe_seq_offset.*;
        kv_end = @max(kv_end, offsets[i] + @as(u64, @intCast(seqs[i])));
        self.fwd_gen +%= 1;
        gens[i] = self.fwd_gen;
    }
    if (qwen4_state.ofConst(self).kv_offload != null) {
        if (kv_end > qwen4_attn.offloadDeferTokens(cfg, false)) return error.PackedPrefillUnsupported;
        for (ctxs) |ctx| if (ctx.ssm_entries) |es| {
            for (es) |*e| if (qwen4_qsa_state.qsaAccelConst(e).offload_bound) return error.PackedPrefillUnsupported;
        };
    }
    // A joined prefill can outgrow both the shared trellis row kernel and
    // the routed decode kernel while an individual prompt still fits.
    const shortest = std.mem.min(c_int, seqs[0..n]);
    const split_moe = cfg.expert_layout == .exl3_k4 and
        ((shortest <= sushi_exl3.kernels.DECODE_ROWS_MAX and total > sushi_exl3.kernels.DECODE_ROWS_MAX) or
            (cfg.trunk_quant != null and shortest <= sushi_exl3.trunk.SHARED_ROWS_MAX and total > sushi_exl3.trunk.SHARED_ROWS_MAX));
    // Check before advancing any row, including callers outside PackedGroup.arrive.
    const verify_max: c_int = @intCast(mtp_mod.MAX_DEPTH + 1);
    const all_fit_small = std.mem.max(c_int, seqs[0..n]) <= verify_max;
    if (qwen4_state.ofConst(self).plans) |p| {
        if (p.has_mtp and !all_fit_small and
            (p.wide_hidden_all_fixed[0] == null or p.wide_hidden_all_fixed[1] == null)) return error.PackedPrefillUnsupported;
    }
    for (ctxs) |ctx| try qwen4_ssm_group.ssmGroupRelease(self, ctx);
    try qwen4_hc.handOverIdsWriterBatch(self.s, token_rows);
    if (qwen4_state.ofConst(self).plans != null) {
        for (ctxs, 0..) |ctx, i| try qwen4_store.reserveFor(self, ctx.cache, ctx.ssm_entries, @max(ctx.cache.end_tokens, ctx.moe_seq_offset.* + @as(usize, @intCast(seqs[i]))), null);
    }
    var ex = try qwen4_plan.beginExec(self, true);
    errdefer qwen4_plan.abortExec(&ex);
    const out = blk_exec: {
        var h = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h);
        {
            const ids = try concatAxis1(self.s, token_rows);
            defer _ = mlx.mlx_array_free(ids);
            const emb = try self.embedding(ids);
            defer _ = mlx.mlx_array_free(emb);
            try mlx.check(mlx.mlx_tile(&h, emb, &.{ 1, 1, hc }, 3, self.s));
        }
        if (qwen4_state.ofConst(self).stream_f32 or diagEnvOnCached(&qwen4_common.qwen4_stream_f32_env, "QWEN4_STREAM_F32")) {
            var h32 = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&h32, h, .float32, self.s));
            _ = mlx.mlx_array_free(h);
            h = h32;
        }
        const eval_cadence = Trunk.prefillEvalCadence(
            Trunk.PREFILL_EVAL_CADENCE_DEFAULT,
            cfg.head_dim,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            @intCast(total),
            kv_end,
            ctxs[0].cache.config.scheme != .off,
        );
        var pending: ?HcPending = null;
        defer if (pending) |*pd| pd.deinit();
        var parts: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
        var made: usize = 0;
        defer for (parts[0..made]) |p| {
            _ = mlx.mlx_array_free(p);
        };
        const si = qwen4Standin();
        const n_layers = layerCap(cfg.num_hidden_layers);
        for (0..n_layers) |layer_idx| {
            const lw = &ml[layer_idx];
            if (lw.ple) |*pw| {
                try qwen4_hc.hcFlush(self, &h, 1, total, &pending);
                for (0..n) |i| {
                    self.fwd_gen = gens[i];
                    const hs = try rowSlice(self.s, h, starts[i], seqs[i]);
                    defer _ = mlx.mlx_array_free(hs);
                    parts[i] = try qwen4_hc.pleForward(self, ctxs[i], hs, token_rows[i], pw, &ctxs[i].ssm_entries.?[layer_idx], layer_idx, 1, seqs[i]);
                    made += 1;
                }
                const add = try concatAxis1(self.s, parts[0..n]);
                defer _ = mlx.mlx_array_free(add);
                for (parts[0..made]) |p| _ = mlx.mlx_array_free(p);
                made = 0;
                var with_ple = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_add(&with_ple, h, add, self.s));
                _ = mlx.mlx_array_free(h);
                h = with_ple;
            }
            var pre = if (si.hc) try qwen4_hc.hcReadStandin(self, h, 1, total) else try qwen4_hc.hcReadPending(self, &h, &lw.hc_attn.?, 1, total, &pending);
            defer pre.deinit();
            for (0..n) |i| {
                self.fwd_gen = gens[i];
                const x = try rowSlice(self.s, pre.mixed, starts[i], seqs[i]);
                defer _ = mlx.mlx_array_free(x);
                const entry = &ctxs[i].ssm_entries.?[layer_idx];
                const row_is_prefill = seqs[i] > 1;
                parts[i] = switch (lw.attn) {
                    .linear => |*la| if (si.gdn) try standinRef(x) else try gatedDeltaNet(self, x, la, entry, layer_idx, 1, seqs[i], row_is_prefill),
                    .full => |*fa| if (si.attn) try standinRef(x) else try qwen4AttnWith(self, ctxs[i], x, fa, entry, @intCast(layer_idx), @intCast(offsets[i]), 0, 1, seqs[i], row_is_prefill),
                };
                made += 1;
            }
            const attn_out = try concatAxis1(self.s, parts[0..n]);
            defer _ = mlx.mlx_array_free(attn_out);
            for (parts[0..made]) |p| _ = mlx.mlx_array_free(p);
            made = 0;
            if (si.hc) h = try qwen4_hc.hcWrite(self, h, attn_out, pre.inj, 1, total) else try qwen4_hc.hcWriteOrDefer(self, &h, attn_out, pre.inj, 1, total, lw.hc_mlp.?.inject_flat, &pending);
            var pre2 = if (si.hc) try qwen4_hc.hcReadStandin(self, h, 1, total) else try qwen4_hc.hcReadPending(self, &h, &lw.hc_mlp.?, 1, total, &pending);
            defer pre2.deinit();
            const mlp_out = if (si.mlp) try standinRef(pre2.mixed) else switch (lw.mlp) {
                .moe => |*mw| if (split_moe) blk_moe: {
                    for (0..n) |i| {
                        const x = try rowSlice(self.s, pre2.mixed, starts[i], seqs[i]);
                        defer _ = mlx.mlx_array_free(x);
                        parts[i] = try qwen4_moe.moeMlpWithLora(self, x, mw, null, null);
                        made += 1;
                    }
                    const joined = try concatAxis1(self.s, parts[0..made]);
                    for (parts[0..made]) |part| _ = mlx.mlx_array_free(part);
                    made = 0;
                    break :blk_moe joined;
                } else try qwen4_moe.moeMlpWithLora(self, pre2.mixed, mw, null, null),
                .dense => |*dw| try self.denseMLP(pre2.mixed, dw),
            };
            defer _ = mlx.mlx_array_free(mlp_out);
            const next_inj = if (!si.hc and layer_idx + 1 < n_layers) (if (ml[layer_idx + 1].hc_attn) |ha| ha.inject_flat else mlx.mlx_array{ .ctx = null }) else mlx.mlx_array{ .ctx = null };
            if (si.hc) h = try qwen4_hc.hcWrite(self, h, mlp_out, pre2.inj, 1, total) else try qwen4_hc.hcWriteOrDefer(self, &h, mlp_out, pre2.inj, 1, total, next_inj, &pending);
            if (Trunk.prefillEvalCadenceApplies(total) and ((layer_idx + 1) % eval_cadence == 0 or layer_idx + 1 == n_layers)) {
                try qwen4_hc.hcFlush(self, &h, 1, total, &pending);
                for (ctxs) |c| try qwen4_hc.plePreEval(self, c);
                const vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(vec);
                _ = mlx.mlx_vector_array_append_value(vec, h);
                for (ctxs) |c| if (c.ssm_entries) |es| for (es) |*e| {
                    if (e.initialized) trunk_mod.ssm_cache.appendEvalArrays(vec, e);
                };
                try mlx.check(mlx.mlx_eval(vec));
            }
        }
        try qwen4_hc.hcFlush(self, &h, 1, total, &pending);
        for (ctxs) |c| try qwen4_hc.plePreEval(self, c);
        for (ctxs, 0..) |ctx, i| ctx.moe_seq_offset.* += @intCast(seqs[i]);
        var all_skip_lm_head = true;
        for (ctxs) |c| if (!c.skip_lm_head) {
            all_skip_lm_head = false;
            break;
        };
        var logits: mlx.mlx_array = .{ .ctx = null };
        defer if (logits.ctx != null) {
            _ = mlx.mlx_array_free(logits);
        };
        var vocab: c_int = 0;
        const logits_cap = if (ex.plans) |p| p.logits_rows else qwen4_plan.dry_logits_cap;
        var split_head = false;
        if (!all_skip_lm_head and self.head.linear == .trellis) {
            const joined_gemm = sushi_exl3.trunk.gemmRows(n, self.wideRows());
            for (seqs[0..n]) |seq| {
                const width = if (logits_cap) |cap| (if (seq > cap) 1 else seq) else seq;
                if (sushi_exl3.trunk.gemmRows(@intCast(width), self.wideRows()) != joined_gemm) {
                    split_head = true;
                    break;
                }
            }
        }
        if (split_head) {
            // Gathering only the last rows would change the head's activation
            // precision. Retain just one logit row after each solo-width readout.
            for (0..n) |i| {
                const seq = seqs[i];
                const width = if (logits_cap) |cap| (if (seq > cap) 1 else seq) else seq;
                const span = try rowSlice(self.s, h, starts[i] + seq - width, width);
                defer _ = mlx.mlx_array_free(span);
                var mix = if (si.hc) try qwen4_hc.hcReadStandin(self, span, 1, width) else try qwen4_hc.hcRead(self, span, &qwen4_state.ofConst(self).mixer.?, 1, width);
                defer mix.deinit();
                const lg = try self.lmHeadProject(mix.mixed, false);
                defer _ = mlx.mlx_array_free(lg);
                parts[i] = .{};
                try capturePrefillHiddenLast(self.s, &parts[i], lg, false);
                made += 1;
            }
            logits = try concatAxis1(self.s, parts[0..made]);
            vocab = mlx.getShape(logits)[2];
        } else if (!all_skip_lm_head) {
            var last_idx: [MAX_BATCH_ROWS]i32 = undefined;
            for (0..n) |i| last_idx[i] = starts[i] + seqs[i] - 1;
            const idx = blk_idx: {
                const h_idx = mlx.engine.enter(self.s);
                defer h_idx.end();
                break :blk_idx try mlx.newData(@ptrCast(&last_idx), &.{@intCast(n)}, .int32);
            };
            defer _ = mlx.mlx_array_free(idx);
            var lasts = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(lasts);
            try mlx.check(mlx.mlx_take_axis(&lasts, h, idx, 1, self.s));
            var no_pending: ?HcPending = null;
            const mix = if (si.hc) try qwen4_hc.hcReadStandin(self, lasts, 1, @intCast(n)) else try qwen4_hc.hcReadPending(self, &lasts, &qwen4_state.ofConst(self).mixer.?, 1, @intCast(n), &no_pending);
            if (mix.inj.ctx != null) _ = mlx.mlx_array_free(mix.inj);
            defer _ = mlx.mlx_array_free(mix.mixed);
            logits = try self.lmHeadProject(mix.mixed, false);
            vocab = mlx.getShape(logits)[2];
        }

        // Move every output span (`all`, `last`, `logits`) into Cooler's pre-allocated fixed
        // rings before `endExec(&ex)` so zero wide-arena stores escape (no `PlanEscape`).
        if (ex.plans) |p| {
            var h_wide: mlx.mlx_array = .{ .ctx = null };
            defer if (h_wide.ctx != null) {
                _ = mlx.mlx_array_free(h_wide);
            };
            // Prefer one shared chunk owner even for short rows when both fixed wide slots exist and fit `h`.
            // Only the tail then needs per-slot hidden_all blocks (or slot 1 when `!all_fit_small`).
            const wide_pair_ready = p.wide_hidden_all_fixed[0] != null and p.wide_hidden_all_fixed[1] != null;
            const fits_wide = wide_pair_ready and mlx.mlx_array_size(h) <= mlx.mlx_array_size(p.wide_hidden_all_fixed[0].?);
            if (p.has_mtp and wide_pair_ready and (!all_fit_small or (all_skip_lm_head and fits_wide))) {
                h_wide = h;
                h = .{ .ctx = null };
                try qwen4_plan.keepInFixed(&p.wide_hidden_all_fixed, &p.wide_hidden_all_turn, &h_wide, 1, self.s);
            }
            const h_src = if (h_wide.ctx != null) h_wide else h;
            for (rows, 0..) |row, i| {
                const span = &row.spans[row.n_spans];
                row.n_spans += 1;
                span.len = @intCast(seqs[i]);
                if (p.has_mtp) {
                    if (h_wide.ctx != null) {
                        span.all = try rowSlice(self.s, h_wide, starts[i], seqs[i]);
                    } else if (all_fit_small) {
                        span.all = blk_all: {
                            var all = try rowSlice(self.s, h_src, starts[i], seqs[i]);
                            errdefer _ = mlx.mlx_array_free(all);
                            try qwen4_plan.keepInFixedSlice(&p.hidden_all_fixed, &p.hidden_all_turn, &all, 1, self.s);
                            break :blk_all all;
                        };
                    }
                }
                if (p.has_mtp and all_skip_lm_head) {
                    // forwardChunk discards last_unused immediately. Borrow from the fixed span
                    // so only drafting tails occupy hidden_fixed alongside live decode slots.
                    span.last = try rowSlice(self.s, span.all, seqs[i] - 1, 1);
                } else if (!all_skip_lm_head) {
                    span.last = blk_last: {
                        var last = try rowSlice(self.s, h_src, starts[i] + seqs[i] - 1, 1);
                        errdefer _ = mlx.mlx_array_free(last);
                        try qwen4_plan.keepInFixedSlice(&p.hidden_fixed, &p.hidden_turn, &last, 1, self.s);
                        break :blk_last last;
                    };
                }
                if (!all_skip_lm_head) {
                    const r: c_int = @intCast(i);
                    span.logits = blk_lg: {
                        var sl = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(sl);
                        try mlx.check(mlx.mlx_slice(&sl, logits, &.{ 0, r, 0 }, 3, &.{ 1, r + 1, vocab }, 3, &.{ 1, 1, 1 }, 3, self.s));
                        if (mlx.mlx_array_dtype(sl) != .bfloat16) {
                            try qwen4_plan.keepGlue(self, &sl);
                        } else {
                            try qwen4_plan.keepInFixedSlice(&p.decode_logits_fixed, &p.decode_logits_turn, &sl, 1, self.s);
                        }
                        break :blk_lg sl;
                    };
                }
            }
        } else {
            for (rows, 0..) |row, i| {
                const span = &row.spans[row.n_spans];
                row.n_spans += 1;
                span.len = @intCast(seqs[i]);
                {
                    const all = try rowSlice(self.s, h, starts[i], seqs[i]);
                    defer _ = mlx.mlx_array_free(all);
                    span.all = try materializedOwnedCopy(self.s, all);
                }
                {
                    const last = try rowSlice(self.s, h, starts[i] + seqs[i] - 1, 1);
                    defer _ = mlx.mlx_array_free(last);
                    span.last = try materializedOwnedCopy(self.s, last);
                }
                if (!all_skip_lm_head) {
                    const r: c_int = @intCast(i);
                    var sl = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sl);
                    try mlx.check(mlx.mlx_slice(&sl, logits, &.{ 0, r, 0 }, 3, &.{ 1, r + 1, vocab }, 3, &.{ 1, 1, 1 }, 3, self.s));
                    span.logits = try materializedOwnedCopy(self.s, sl);
                }
            }
        }
        break :blk_exec {};
    };
    _ = out;
    try qwen4_plan.endExec(&ex);
    if (!qwen4_common.qwen4_packed_prefill_logged) {
        qwen4_common.qwen4_packed_prefill_logged = true;
        log.info("[batched-prefill] packed prefill engaged (rows={d})\n", .{n});
    }
}

/// `x[:, start:start+len]` of a `[1, T, D]` array.
fn rowSlice(s: mlx.mlx_stream, x: mlx.mlx_array, start: c_int, len: c_int) !mlx.mlx_array {
    const d = mlx.getShape(x)[2];
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, x, &.{ 0, start, 0 }, 3, &.{ 1, start + len, d }, 3, &.{ 1, 1, 1 }, 3, s));
    return out;
}

// ── Batched-decode forward pass ──

/// Batched decode for a GatedDeltaNet trunk: merges per-slot GDN recurrent state
/// into one `[N, ...]` entry per layer and routes full-attention KV caches via
/// `ctx.batch_slots`, returning N logits `[1,1,V]` (caller owns each and the slice).
/// `hidden_rows`, when given, receives every slot's pre-mixer stream `[1,1,hc*H]`.
pub fn forwardMoeBatchedDecode(
    self: *Trunk,
    next_tokens: []const u32,
    ctxs: []const *ForwardCtx,
    rope_offsets: []const u32,
    hidden_rows: ?*?[]mlx.mlx_array,
) ![]mlx.mlx_array {
    const N: c_int = @intCast(next_tokens.len);
    std.debug.assert(next_tokens.len == ctxs.len);
    std.debug.assert(ctxs.len == rope_offsets.len);
    std.debug.assert(N >= 1);
    const ml = self.moe_layers orelse return error.BatchedGdnRequiresMoeLayers;
    if (qwen4_state.ofConst(self).model == null) return error.BatchedRowsNeedQwen4State;
    if (activeLoopOf(self) != null) return error.BatchedGdnUnsupportedWithLoop;

    if (qwen4_state.ofConst(self).plans != null) {
        for (ctxs, rope_offsets) |ctx, off| {
            try qwen4_store.reserveFor(self, ctx.cache, ctx.ssm_entries, @max(ctx.cache.end_tokens, @as(usize, off) + 1), null);
        }
    }

    const qs = qwen4_state.of(self);
    const persist = qs.persistent_group_state_override orelse true;
    qs.ssm_group.allocator = self.allocator;
    const stable = persist and qs.ssm_group.live and qs.ssm_group.matches(ctxs);
    var kinds_buf: []SsmMergeKind = &.{};
    defer if (kinds_buf.len != 0) self.allocator.free(kinds_buf);
    const kinds: []const SsmMergeKind = if (stable) qs.ssm_group.kinds else blk: {
        kinds_buf = try self.allocator.alloc(SsmMergeKind, ml.len);
        for (ml, 0..) |*lw, l| kinds_buf[l] = .{ .linear = lw.is_linear, .ple = lw.ple != null };
        break :blk kinds_buf;
    };
    const bind = try ssmBindTickState(self.allocator, self.s, &qs.ssm_group, ctxs, kinds, persist);
    const merged = bind.merged;
    defer if (bind.owned) {
        for (merged) |*m| ssmFreeMergedLayer(m);
        self.allocator.free(merged);
    };
    if (qwen4_state.ofConst(self).plans != null) {
        try qwen4_store.reserveGroupFor(self, merged, ctxs.len);
    }

    var ex = try qwen4_plan.beginExec(self, false);
    errdefer qwen4_plan.abortExec(&ex);
    var hs_out: ?[]mlx.mlx_array = null;
    errdefer if (hs_out) |hs| {
        for (hs) |a| _ = mlx.mlx_array_free(a);
        self.allocator.free(hs);
    };
    const lgs = blk: {
        if (!qwen4_gdn.gdn_batched_logged) {
            qwen4_gdn.gdn_batched_logged = true;
            log.info("[batched] gdn batched decode engaged (slots={d})\n", .{next_tokens.len});
        }
        // [N,1] tokens.
        var token_buf = try self.allocator.alloc(i32, next_tokens.len);
        defer self.allocator.free(token_buf);
        for (next_tokens, 0..) |t, i| token_buf[i] = @intCast(t);
        const tok_shape = [_]c_int{ N, 1 };
        const token_arr = try mlx.newData(token_buf.ptr, &tok_shape, .int32);
        defer _ = mlx.mlx_array_free(token_arr);

        var hidden = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(hidden);
        const logits = try forwardMoeBatchedBound(self, token_arr, ctxs, rope_offsets, false, if (hidden_rows != null) &hidden else null, null, merged);
        defer _ = mlx.mlx_array_free(logits);
        if (hidden_rows != null) {
            const hs = try sliceBatchRows(self.allocator, self.s, hidden, next_tokens.len);
            errdefer {
                for (hs) |a| _ = mlx.mlx_array_free(a);
                self.allocator.free(hs);
            }
            if (ex.plans) |p| for (hs) |*a| try qwen4_plan.keepInFixedSlice(&p.hidden_fixed, &p.hidden_turn, a, 1, self.s);
            hs_out = hs;
        }
        const out_lgs = try sliceBatchRows(self.allocator, self.s, logits, next_tokens.len);
        errdefer {
            for (out_lgs) |a| _ = mlx.mlx_array_free(a);
            self.allocator.free(out_lgs);
        }
        if (ex.plans) |p| for (out_lgs) |*a| {
            if (mlx.mlx_array_dtype(a.*) != .bfloat16) {
                try qwen4_plan.keepGlue(self, a);
            } else {
                try qwen4_plan.keepInFixedSlice(&p.decode_logits_fixed, &p.decode_logits_turn, a, 1, self.s);
            }
        };
        break :blk out_lgs;
    };
    errdefer {
        for (lgs) |a| _ = mlx.mlx_array_free(a);
        self.allocator.free(lgs);
    }
    try qwen4_plan.endExec(&ex);
    if (persist) {
        if (!stable) ssmBindSlotRefs(&qs.ssm_group, ctxs);
    } else {
        try ssmSplitAll(self.s, merged, ctxs, kinds);
    }
    if (hidden_rows) |out| out.* = hs_out;
    hs_out = null;
    return lgs;
}

pub fn forwardMoeBatchedRows(
    self: *Trunk,
    token_arr: mlx.mlx_array,
    ctxs: []const *ForwardCtx,
    rope_offsets: []const u32,
    capture_ssm: bool,
    hidden_last: ?*mlx.mlx_array,
    hidden_all: ?*mlx.mlx_array,
) !mlx.mlx_array {
    const N: c_int = @intCast(ctxs.len);
    std.debug.assert(ctxs.len == rope_offsets.len);
    std.debug.assert(N >= 1);
    const ml = self.moe_layers orelse return error.BatchedGdnRequiresMoeLayers;
    if (qwen4_state.ofConst(self).model == null) return error.BatchedRowsNeedQwen4State;
    if (activeLoopOf(self) != null) return error.BatchedGdnUnsupportedWithLoop;

    const qs = qwen4_state.of(self);
    const persist = qs.persistent_group_state_override orelse true;
    qs.ssm_group.allocator = self.allocator;
    const stable = persist and qs.ssm_group.live and qs.ssm_group.matches(ctxs);
    var kinds_buf: []SsmMergeKind = &.{};
    defer if (kinds_buf.len != 0) self.allocator.free(kinds_buf);
    const kinds: []const SsmMergeKind = if (stable) qs.ssm_group.kinds else blk: {
        kinds_buf = try self.allocator.alloc(SsmMergeKind, ml.len);
        for (ml, 0..) |*lw, l| kinds_buf[l] = .{ .linear = lw.is_linear, .ple = lw.ple != null };
        break :blk kinds_buf;
    };
    const bind = try ssmBindTickState(self.allocator, self.s, &qs.ssm_group, ctxs, kinds, persist);
    const merged = bind.merged;
    defer if (bind.owned) {
        for (merged) |*m| ssmFreeMergedLayer(m);
        self.allocator.free(merged);
    };
    if (qwen4_state.ofConst(self).plans != null and plan_api.current().mode == .off) {
        try qwen4_store.reserveGroupFor(self, merged, ctxs.len);
    }

    // A verify's captures live on the merged entries until split below (or freed on error).
    defer if (capture_ssm) {
        for (merged) |*m| ssmFreeSpecCapture(m);
    };
    const logits = try forwardMoeBatchedBound(self, token_arr, ctxs, rope_offsets, capture_ssm, hidden_last, hidden_all, merged);
    errdefer _ = mlx.mlx_array_free(logits);

    if (persist) {
        if (capture_ssm) {
            for (merged, 0..) |*m, li| {
                if (!kinds[li].linear and !kinds[li].ple) continue;
                for (ctxs, 0..) |c, i| try splitSpecCaptures(self.s, m, &c.ssm_entries.?[li], i);
            }
        }
        if (!stable) ssmBindSlotRefs(&qs.ssm_group, ctxs);
    } else {
        try ssmSplitAll(self.s, merged, ctxs, kinds);
    }
    return logits;
}

fn forwardMoeBatchedBound(
    self: *Trunk,
    token_arr: mlx.mlx_array,
    ctxs: []const *ForwardCtx,
    rope_offsets: []const u32,
    capture_ssm: bool,
    hidden_last: ?*mlx.mlx_array,
    hidden_all: ?*mlx.mlx_array,
    merged: []SSMCacheEntry,
) !mlx.mlx_array {
    self.fwd_gen +%= 1; // per-forward QSA scratch key

    // Per-slot RoPE offsets, each already carrying its own M-RoPE delta.
    var off_buf = try self.allocator.alloc(i32, rope_offsets.len);
    defer self.allocator.free(off_buf);
    for (rope_offsets, 0..) |o, i| {
        const d: i32 = if (qwen4_state.ctxOfConst(ctxs[i]).mrope_pos != null) qwen4_state.ctxOfConst(ctxs[i]).mrope_delta else 0;
        off_buf[i] = @as(i32, @intCast(o)) + d;
    }
    const off_shape = [_]c_int{@intCast(ctxs.len)};
    const rope_offset_arr = try mlx.newData(off_buf.ptr, &off_shape, .int32);
    defer _ = mlx.mlx_array_free(rope_offset_arr);

    // Scratch ctx. `cache` is never read on this path — the batched branch
    // in `gatedFullAttnImpl` goes to the slot caches — but the field is
    // non-optional, so slot 0's stands in. `moe_seq_offset` likewise only
    // feeds the scalar-RoPE path the batched branch replaces.
    var scratch_offset: usize = rope_offsets[0];
    var bctx: ForwardCtx = .{
        .cache = ctxs[0].cache,
        .moe_seq_offset = &scratch_offset,
        .ssm_entries = merged,
        .capture_hidden = hidden_last,
        .capture_hidden_all = hidden_all,
        .capture_ssm_seq = capture_ssm,
        .vision_embeddings = null,
        .batch_slots = ctxs,
        .batch_rope_offsets = rope_offset_arr,
        .lazy_ids = qwen4_state.ofConst(self).model != null,
    };

    // GDN + PLE window merged here, QSA key histories reached per slot through `batch_slots` (kv differs).
    const logits = forwardQwen4With(self, &bctx, token_arr) catch |e| {
        qwen4_hc.discardDeferredPle(self, &bctx);
        return e;
    };
    errdefer {
        qwen4_hc.discardDeferredPle(self, &bctx);
        _ = mlx.mlx_array_free(logits);
    }
    try qwen4_hc.flushDeferredPle(self, &bctx);
    return logits;
}

/// Can these slots take ONE batched GDN decode tick? Every slot must
/// already carry initialized state for every linear layer — that is true
/// after any prefill, and false for a slot that has not run one, whose
/// zero-state would otherwise be merged at the wrong width.
pub fn batchedGdnReady(self: *const Trunk, ctxs: []const *ForwardCtx) bool {
    const ml = self.moe_layers orelse return false;
    for (ctxs) |c| {
        const entries = c.ssm_entries orelse return false;
        if (entries.len != ml.len) return false;
        for (ml, 0..) |*lw, i| {
            // The PLE layer merges its conv window too and reads the
            // slot's token history — both exist after any prefill.
            if (lw.ple != null and (entries[i].aux_state.ctx == null or !entries[i].ple_prev_valid)) return false;
            if (!lw.is_linear) continue;
            if (!entries[i].initialized) return false;
            if (entries[i].conv_state.ctx == null or entries[i].ssm_state.ctx == null) return false;
        }
    }
    return true;
}

pub fn supportsBatchedGdnDecode(self: *const Trunk) bool {
    // Share the architecture gate with the server's concurrency clamp.
    if (!qwen4_config.supportsBatchedGdnDecode(&self.config)) return false;
    // The loaded trunk must supply MoE layers and per-slot GDN state.
    if (self.moe_layers == null) return false;
    if (arch_state_mod.runsOwnModel(&self.arch_state)) return false;
    return true;
}

pub const ProducerInt8WarmPlans = struct {
    hc_mix: u4 = 0,
    gdn_normgate: u4 = 0,
    attn_gate: u4 = 0,

    pub fn bit(plan: linear_mod.PreQuantPlan) u4 {
        return switch (plan) {
            .none => 0,
            .affine_g64 => 1 << 0,
            .affine_g128 => 1 << 1,
            .fp8_block_g128 => 1 << 2,
            .mxfp8_g32 => 1 << 3,
        };
    }

    pub fn hasAny(self: @This()) bool {
        return (self.hc_mix | self.gdn_normgate | self.attn_gate) != 0;
    }
};

fn recordLayerProducerInt8Plans(
    self: *const Trunk,
    lw: *const trunk_mod.MoeLayerWeights,
    probe_rows: usize,
    probe_seq: c_int,
    hidden: c_int,
    value_dim: c_int,
    attn_k: c_int,
    plans: *ProducerInt8WarmPlans,
) void {
    const lctx = self.linearCtx();
    switch (lw.attn) {
        .linear => |*la| {
            plans.hc_mix |= ProducerInt8WarmPlans.bit(qwen4_gdn.gdnInputPreQuantPlan(self, la, 1, probe_seq, .bfloat16));
            if (self.config.linear_value_head_dim == 128 and value_dim > 0 and la.norm_w.ctx != null and mlx.mlx_array_dtype(la.norm_w) == .bfloat16) {
                plans.gdn_normgate |= ProducerInt8WarmPlans.bit(la.out.preQuantPlan(lctx, probe_rows, value_dim, .bfloat16, false));
            }
        },
        .full => |*fa| {
            plans.hc_mix |= ProducerInt8WarmPlans.bit(qwen4_attn.attnInputPreQuantPlan(self, fa, 1, probe_seq, .bfloat16));
            if (attn_k > 0) {
                plans.attn_gate |= ProducerInt8WarmPlans.bit(fa.o.preQuantPlan(lctx, probe_rows, attn_k, .bfloat16, false));
            }
        },
    }
    if (lw.mlp == .dense and hidden > 0) {
        const dw = &lw.mlp.dense;
        plans.hc_mix |= ProducerInt8WarmPlans.bit(linear_mod.Linear.sharedPreQuantPlan(lctx, &.{ &dw.gate, &dw.up }, probe_rows, hidden, .bfloat16));
    }
}

/// Inspects loaded Qwen4 trunk/MTP weights to find the exact `PreQuantPlan` specializations
/// active for Qwen4's fused producer -> `int8` kernels (`hc_mix`, `gdn_normgate`, `attn_gate`).
pub fn collectMlxProducerInt8Plans(self: *const Trunk) ProducerInt8WarmPlans {
    const affine_int8 = @import("../affine_int8_nax.zig");
    const fp8_int8 = @import("../fp8_int8_nax.zig");
    const cfg = &self.config;
    var plans: ProducerInt8WarmPlans = .{};
    const probe_rows: usize = @max(affine_int8.MIN_M, @max(fp8_int8.shared().block_min_m, fp8_int8.shared().mxfp8_min_m));
    const probe_seq: c_int = @intCast(probe_rows);
    const hidden: c_int = @intCast(cfg.hidden_size);
    const value_dim: c_int = @intCast(cfg.linear_num_value_heads * cfg.linear_value_head_dim);
    const attn_k: c_int = @intCast(cfg.num_attention_heads * cfg.head_dim);
    if (self.moe_layers) |layers| {
        for (layers) |*lw| {
            recordLayerProducerInt8Plans(self, lw, probe_rows, probe_seq, hidden, value_dim, attn_k, &plans);
        }
    }
    if (qwen4_state.ofConst(self).mtp) |*mtp| {
        recordLayerProducerInt8Plans(self, &mtp.layer, probe_rows, probe_seq, hidden, value_dim, attn_k, &plans);
    }
    if (self.head.s.ctx != null and hidden > 0) {
        plans.hc_mix |= ProducerInt8WarmPlans.bit(self.head.linear.preQuantPlan(self.linearCtx(), probe_rows, hidden, .bfloat16, false));
    }
    return plans;
}

/// Pre-compiles legacy MLX Metal JIT pipelines for active Qwen4 producer -> `int8` kernels
/// (`sushi_qwen4_hc_mix_int8`, `sushi_gdn_normgate_int8`, `sushi_qwen4_attn_gate_int8`) on tiny
/// synthetic tensors so cold wide prefills avoid first-touch JIT stalls.
/// Strictly skipped on Sushi Cooler (`mlx.engine.isStream`), non-GPU streams, and non-NAX hardware.
pub fn warmMlxProducerInt8Kernels(self: *Trunk) !void {
    const nax_gate = @import("../nax_gate.zig");
    const qwen4_attn_kernels = @import("qwen4_attn_kernels.zig");
    const s = self.s;
    if (mlx.engine.isStream(s) or !mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return;
    const plans = collectMlxProducerInt8Plans(self);
    if (!plans.hasAny()) return;

    const saved_hc = qwen4_hc.hc_mix_int8_calls;
    const saved_gdn = qwen4_gdn.gdn_normgate_int8_calls;
    const saved_attn = qwen4_attn_kernels.attn_gate_int8_calls;
    defer {
        qwen4_hc.hc_mix_int8_calls = saved_hc;
        qwen4_gdn.gdn_normgate_int8_calls = saved_gdn;
        qwen4_attn_kernels.attn_gate_int8_calls = saved_attn;
    }

    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    var outs_buf: [24]mlx.mlx_array = undefined;
    var n_outs: usize = 0;
    defer for (outs_buf[0..n_outs]) |a| {
        _ = mlx.mlx_array_free(a);
    };

    const appendQa = struct {
        fn push(qa: linear_mod.PreQuantActivation, buf: *[24]mlx.mlx_array, n: *usize, vec: mlx.mlx_vector_array) !void {
            const xq = switch (qa) {
                .affine => |a| a.xq,
                .fp8 => |f| f.xq,
            };
            const xs = switch (qa) {
                .affine => |a| a.xs,
                .fp8 => |f| f.xs,
            };
            buf[n.*] = xq;
            n.* += 1;
            buf[n.*] = xs;
            n.* += 1;
            try mlx.check(mlx.mlx_vector_array_append_value(vec, xq));
            try mlx.check(mlx.mlx_vector_array_append_value(vec, xs));
        }
    }.push;

    const cfg = &self.config;
    const all_plans = [_]linear_mod.PreQuantPlan{ .affine_g64, .affine_g128, .fp8_block_g128, .mxfp8_g32 };

    if (plans.hc_mix != 0 and cfg.hc_count >= 1 and cfg.hc_count <= 8 and
        cfg.hidden_size >= 128 and cfg.hidden_size <= 4096 and cfg.hidden_size % 128 == 0)
    {
        var z_hc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_hc);
        try mlx.check(mlx.mlx_zeros(&z_hc, &[_]c_int{ 1, 1, @intCast(cfg.hc_count), @intCast(cfg.hidden_size) }, 4, .bfloat16, s));
        for (all_plans) |plan| {
            if ((plans.hc_mix & ProducerInt8WarmPlans.bit(plan)) == 0) continue;
            if (try qwen4_hc.hcMixPreQuant(s, z_hc, z_hc, 1, 1, plan)) |qa| {
                try appendQa(qa, &outs_buf, &n_outs, eval_vec);
            }
        }
    }

    if (plans.gdn_normgate != 0 and cfg.linear_num_value_heads > 0 and cfg.linear_value_head_dim == 128) {
        const hv: c_int = @intCast(cfg.linear_num_value_heads);
        const dv: c_int = 128;
        const vdim: c_int = hv * dv;
        const warm_seq: c_int = 17; // hits TAB=1 wide-prefill specialization
        var z_y = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_y);
        try mlx.check(mlx.mlx_zeros(&z_y, &[_]c_int{ 1, warm_seq, hv, dv }, 4, .bfloat16, s));
        var z_z = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_z);
        try mlx.check(mlx.mlx_zeros(&z_z, &[_]c_int{ 1, warm_seq, vdim }, 3, .bfloat16, s));
        var z_nw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_nw);
        try mlx.check(mlx.mlx_ones(&z_nw, &[_]c_int{dv}, 1, .bfloat16, s));
        const eps = try mlx.newFloat(cfg.rms_norm_eps);
        defer _ = mlx.mlx_array_free(eps);
        for (all_plans) |plan| {
            if ((plans.gdn_normgate & ProducerInt8WarmPlans.bit(plan)) == 0) continue;
            if (try qwen4_gdn.gdnNormGatePreQuant(s, z_y, z_z, 0, vdim, z_nw, eps, !cfg.kda_sigmoid_out_gate, hv, dv, 1, warm_seq, plan)) |qa| {
                try appendQa(qa, &outs_buf, &n_outs, eval_vec);
            }
        }
    }

    if (plans.attn_gate != 0 and cfg.num_attention_heads > 0 and cfg.head_dim >= 8 and cfg.head_dim % 8 == 0) {
        const heads: c_int = @intCast(cfg.num_attention_heads);
        const hd: c_int = @intCast(cfg.head_dim);
        var z_attn = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_attn);
        try mlx.check(mlx.mlx_zeros(&z_attn, &[_]c_int{ 1, heads, 1, hd }, 4, .bfloat16, s));
        var z_qgate = mlx.mlx_array_new();
        defer if (z_qgate.ctx != null) {
            _ = mlx.mlx_array_free(z_qgate);
        };
        if (cfg.attn_output_gate) {
            try mlx.check(mlx.mlx_zeros(&z_qgate, &[_]c_int{ 1, 1, heads, hd * 2 }, 4, .bfloat16, s));
        }
        const qg_opt: ?mlx.mlx_array = if (cfg.attn_output_gate) z_qgate else null;
        for (all_plans) |plan| {
            if ((plans.attn_gate & ProducerInt8WarmPlans.bit(plan)) == 0) continue;
            if (try qwen4_attn_kernels.attnGatePreQuant(s, z_attn, .{}, qg_opt, cfg.attn_output_gate, plan)) |qa| {
                try appendQa(qa, &outs_buf, &n_outs, eval_vec);
            }
        }
    }

    if (n_outs > 0) {
        try mlx.check(mlx.mlx_eval(eval_vec));
        if (mlx.engine.isStream(s)) mlx.engine.trim() else _ = mlx.mlx_clear_cache();
    }
}
