//! Flash-Next's trunk-level batched MTP head forward step behind Rank 1 `arch/drafter.zig`
//! (`Drafter.forwardBatchedStep`). Strictly below `generate.zig` (zero `Generator`, `mtp_policy`,
//! or `mtp_round` imports); chain orchestration and sampling stay in `mtp_round.zig`.
const mlx = @import("../mlx.zig");
const arch_cooler = @import("../arch/handle.zig");
const mtp_mod = @import("../mtp.zig");
const qwen4_common = @import("qwen4_common.zig");
const spec_types = @import("../spec_types.zig");
const trunk = @import("../trunk.zig");
const qwen4_mtp = @import("qwen4_mtp.zig");
const Trunk = trunk.Trunk;

/// Rows a merged `[N, S]` verify may join. It is the joined-row ceiling (`qwen4_common.joinedMaxRows`:
/// 32 on Cooler, 16 on legacy MLX), never a draft-count floor: an equal-width multi-slot group of
/// N >= 2, S >= 2 runs ONE merged forward instead of N per-slot attention/GDN/lm_head dispatches.
pub fn mergedVerifyRowCap(s: mlx.mlx_stream) c_int {
    return qwen4_common.joinedMaxRows(s);
}

/// The width an equal-width multi-slot MTP group can merge into one `[N, S]` verify, else null.
///
/// `token_rows` are the group's `[1, S]` verify inputs. A merge needs every slot at the SAME width
/// `S >= 2` (a width-1 row is a plain tick, not a verify block), N >= 2 slots, and `N * S` inside the
/// joined-row ceiling. There is deliberately no `N * S <= 12` joined-projection floor: past it the
/// per-slot path pays N separate attention/GDN/concat dispatches, which the merged forward beats.
pub fn qwen4MergedVerifyWidth(token_rows: []const mlx.mlx_array, row_cap: c_int) ?c_int {
    if (token_rows.len < 2 or token_rows.len > trunk.MAX_BATCH_ROWS) return null;
    var widths: [trunk.MAX_BATCH_ROWS]c_int = @splat(0);
    for (token_rows, 0..) |row, i| {
        const sh = mlx.getShape(row);
        if (sh.len != 2 or sh[0] != 1) return null;
        widths[i] = sh[1];
    }
    return qwen4MergedVerifyWidthFor(widths[0..token_rows.len], row_cap);
}

/// Shape-free core of `qwen4MergedVerifyWidth`: every slot at the same width `S >= 2`, `N >= 2`, and
/// `N * S` within the joined-row ceiling.
pub fn qwen4MergedVerifyWidthFor(widths: []const c_int, row_cap: c_int) ?c_int {
    if (widths.len < 2) return null;
    const width = widths[0];
    if (width < 2) return null;
    if (@as(c_int, @intCast(widths.len)) * width > row_cap) return null;
    for (widths[1..]) |w| if (w != width) return null;
    return width;
}

/// Runs one batched MTP head forward across `states.len` requests (`<= 32`), folding any pending
/// history stash on `step == 0`, and writes each row's `StepOut` handles into `outs`.
pub fn forwardStep(
    xfm: *Trunk,
    states: []const *qwen4_mtp.Qwen4MtpState,
    rows_in: []const spec_types.MtpBatchRowView,
    step: u32,
    to: u32,
    want: mtp_mod.StepWant,
    outs: []mtp_mod.StepOut,
) !void {
    const n = states.len;
    if (n == 0 or n > 32 or rows_in.len != n or outs.len != n) return error.MtpBatchLengthMismatch;
    var rows: [32]qwen4_mtp.Qwen4MtpBatchRow = undefined;
    var merged_ids: [32]mlx.mlx_array = @splat(.{ .ctx = null });
    var merged_hidden: [32]mlx.mlx_array = @splat(.{ .ctx = null });
    var own_ids: [32]bool = @splat(false);
    var own_h: [32]bool = @splat(false);
    defer for (0..n) |k| {
        if (own_ids[k] and merged_ids[k].ctx != null) _ = mlx.mlx_array_free(merged_ids[k]);
        if (own_h[k] and merged_hidden[k].ctx != null) _ = mlx.mlx_array_free(merged_hidden[k]);
    };
    const project: qwen4_mtp.Qwen4MtpProject = switch (want) {
        .mixed => .mixed_last_row,
        .logits => .last_row,
        .none => .none,
    };
    for (states, rows_in, 0..) |st, row, k| {
        if (step == 0 and row.hist_stash.* != null) {
            var stash = row.hist_stash.*.?;
            row.hist_stash.* = null;
            defer stash.deinit();
            try qwen4_mtp.qwen4MtpTruncateOn(xfm, st, stash.off0);
            // Owned before the first call that can fail: the step's defer frees them on any error.
            const glue = try arch_cooler.beginGlue(xfm);
            errdefer glue.abort();
            merged_ids[k] = mlx.mlx_array_new();
            own_ids[k] = true;
            merged_hidden[k] = mlx.mlx_array_new();
            own_h[k] = true;
            const idv = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(idv);
            _ = mlx.mlx_vector_array_append_value(idv, stash.ids);
            _ = mlx.mlx_vector_array_append_value(idv, row.prev_tok);
            try mlx.check(mlx.mlx_concatenate_axis(&merged_ids[k], idv, 0, xfm.s));
            const hv = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(hv);
            _ = mlx.mlx_vector_array_append_value(hv, stash.hidden);
            _ = mlx.mlx_vector_array_append_value(hv, row.h_prev);
            try mlx.check(mlx.mlx_concatenate_axis(&merged_hidden[k], hv, 1, xfm.s));
            try glue.keep(&merged_ids[k]);
            try glue.keep(&merged_hidden[k]);
            try glue.end();
        } else {
            merged_ids[k] = row.prev_tok;
            merged_hidden[k] = row.h_prev;
        }
        const pos_offset: c_int = if (st.seq_offset == 0 and st.pos_base == -1)
            1
        else
            st.pos_base + @as(c_int, @intCast(st.seq_offset));
        rows[k] = .{
            .st = st,
            .stream = merged_hidden[k],
            .token_ids = merged_ids[k],
            .pos_offset = pos_offset,
        };
    }
    const raw_outs = try qwen4_mtp.qwen4MtpForwardBatched(xfm, rows[0..n], project, to);
    defer xfm.allocator.free(raw_outs);
    for (raw_outs, outs) |raw, *dst| {
        dst.* = .{
            .logits = raw.logits,
            .hidden_next = raw.stream,
            .rerank_x = raw.mixed,
        };
    }
}
