//! Flash-Next's trunk-level batched MTP head forward step behind Rank 1 `arch/drafter.zig`
//! (`Drafter.forwardBatchedStep`). Strictly below `generate.zig` (zero `Generator`, `mtp_policy`,
//! or `mtp_round` imports); chain orchestration and sampling stay in `mtp_round.zig`.
const mlx = @import("../tensor.zig");
const arch_cooler = @import("../arch/handle.zig");
const mtp_mod = @import("../mtp.zig");
const spec_types = @import("../spec_types.zig");
const trunk = @import("../trunk.zig");
const qwen4_mtp = @import("qwen4_mtp.zig");
const Trunk = trunk.Trunk;

/// Runs one batched MTP head forward across `states.len` requests (`<= MAX_BATCH_ROWS`), folding any pending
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
    if (n == 0 or n > trunk.MAX_BATCH_ROWS or rows_in.len != n or outs.len != n) return error.MtpBatchLengthMismatch;
    var rows: [trunk.MAX_BATCH_ROWS]qwen4_mtp.Qwen4MtpBatchRow = undefined;
    var merged_ids: [trunk.MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
    var merged_hidden: [trunk.MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
    var own_ids: [trunk.MAX_BATCH_ROWS]bool = @splat(false);
    var own_h: [trunk.MAX_BATCH_ROWS]bool = @splat(false);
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
