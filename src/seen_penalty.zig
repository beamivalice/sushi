const std = @import("std");
const mlx = @import("tensor.zig");

/// A repeat penalty of 0 or below, or non-finite (`NaN`, `±inf`, or subnormal whose reciprocal
/// overflows), is off: it would divide by zero, flip signs, or poison logits.
pub fn repeatOn(repeat_penalty: f32) bool {
    return std.math.isFinite(repeat_penalty) and repeat_penalty > 0.0 and repeat_penalty != 1.0 and std.math.isFinite(1.0 / repeat_penalty);
}

/// An additive penalty (`presence` or `frequency`) is active only when finite and nonzero.
pub fn additiveOn(penalty: f32) bool {
    return std.math.isFinite(penalty) and penalty != 0.0;
}

/// The three penalties of a request. `repeat` scales a seen id's logit (llama.cpp's); `presence` is
/// subtracted once per seen id and `frequency` once per occurrence (OpenAI's definitions).
pub const Penalties = struct {
    repeat: f32 = 1.0,
    presence: f32 = 0.0,
    frequency: f32 = 0.0,

    pub fn additiveActive(self: Penalties) bool {
        return additiveOn(self.presence) or additiveOn(self.frequency);
    }

    pub fn active(self: Penalties) bool {
        return repeatOn(self.repeat) or self.additiveActive();
    }
};

/// `[vocab]` int32 occurrences of each id in `ids`.
pub fn buildCounts(allocator: std.mem.Allocator, ids: []const u32, vocab: usize) !mlx.mlx_array {
    const buf = try allocator.alloc(i32, vocab);
    defer allocator.free(buf);
    @memset(buf, 0);
    for (ids) |id| {
        if (id < vocab) buf[id] += 1;
    }
    const shape = [_]c_int{@intCast(vocab)};
    return try mlx.newData(buf.ptr, &shape, .int32);
}

/// Occurrence counts of a request's committed ids that follow the ids as they grow: one `[vocab]` int32 host
/// buffer kept across ticks, so a tick pays for the ids committed since the last one (`sync`) rather than a fresh
/// allocation, a zero fill and a pass over every id. Owned by the request's `Generator`; `deinit` frees it. The
/// `first`/`last`/`synced` witness relies on the ids growing append-only: an in-place overwrite of a middle id that
/// leaves the length and both ends unchanged is not detected (call `reset`).
pub const Counter = struct {
    counts: []i32 = &.{},
    /// How many of the ids are tallied in `counts`.
    synced: usize = 0,
    /// The first and the last tallied id: a cheap witness that the ids are still the ones tallied.
    first: u32 = 0,
    last: u32 = 0,

    pub fn deinit(self: *Counter) void {
        if (self.counts.len != 0) std.heap.page_allocator.free(self.counts);
        self.* = .{};
    }

    /// Forgets every tally; the next `sync` starts from zero.
    pub fn reset(self: *Counter) void {
        if (self.counts.len != 0) @memset(self.counts, 0);
        self.synced = 0;
    }

    /// `counts` equal to a fresh tally of `ids` over `vocab` entries (ids outside the vocab count for nothing).
    /// Ids that only grew since the last call cost their tail; anything else (shorter, a different first or
    /// last tallied id, another vocab) starts over.
    pub fn sync(self: *Counter, ids: []const u32, vocab: usize) !void {
        if (self.counts.len != vocab) {
            self.deinit();
            self.counts = try std.heap.page_allocator.alloc(i32, vocab);
            @memset(self.counts, 0);
        }
        const same = self.synced == 0 or
            (self.synced <= ids.len and ids[0] == self.first and ids[self.synced - 1] == self.last);
        if (!same) self.reset();
        for (ids[self.synced..]) |id| {
            if (id < vocab) self.counts[id] += 1;
        }
        if (ids.len != 0) {
            self.first = ids[0];
            self.last = ids[ids.len - 1];
        }
        self.synced = ids.len;
    }

    /// A new `[vocab]` int32 array of the tally of `ids` (`buildCounts`' result); the caller frees it.
    pub fn array(self: *Counter, ids: []const u32, vocab: usize) !mlx.mlx_array {
        try self.sync(ids, vocab);
        const shape = [_]c_int{@intCast(vocab)};
        return try mlx.newData(self.counts.ptr, &shape, .int32);
    }
};

fn asFloat32(out: *mlx.mlx_array, a: mlx.mlx_array, s: mlx.mlx_stream) !void {
    try mlx.check(mlx.mlx_astype(out, a, .float32, s));
}

/// The penalties on every logit whose id has a nonzero entry in `counts` (int32, broadcast against
/// `logits`). The serial sampler and the MTP verify rows both come here, so a row equals its serial tick.
pub fn apply(res: *mlx.mlx_array, logits: mlx.mlx_array, counts: mlx.mlx_array, pen: Penalties, s: mlx.mlx_stream) !void {
    var current = logits;
    const zero_i = try mlx.newInt(0);
    defer _ = mlx.mlx_array_free(zero_i);
    var seen = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(seen);
    try mlx.check(mlx.mlx_greater(&seen, counts, zero_i, s));

    // Repeat penalty: seen tokens divide by the penalty when positive and multiply by it when negative.
    var penalized = mlx.mlx_array_new();
    var penalized_owned = false;
    defer if (penalized_owned) {
        _ = mlx.mlx_array_free(penalized);
    };

    if (repeatOn(pen.repeat)) {
        const rp = try mlx.newFloat(pen.repeat);
        defer _ = mlx.mlx_array_free(rp);
        const inv_rp = try mlx.newFloat(1.0 / pen.repeat);
        defer _ = mlx.mlx_array_free(inv_rp);
        const zero = try mlx.newFloat(0.0);
        defer _ = mlx.mlx_array_free(zero);

        var positive_mask = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(positive_mask);
        try mlx.check(mlx.mlx_greater(&positive_mask, current, zero, s));

        var pen_pos = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pen_pos);
        try mlx.check(mlx.mlx_multiply(&pen_pos, current, inv_rp, s));

        var pen_neg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pen_neg);
        try mlx.check(mlx.mlx_multiply(&pen_neg, current, rp, s));

        var sign_selected = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sign_selected);
        try mlx.check(mlx.mlx_where(&sign_selected, positive_mask, pen_pos, pen_neg, s));

        try mlx.check(mlx.mlx_where(&penalized, seen, sign_selected, current, s));
        current = penalized;
        penalized_owned = true;
    }

    const p_val: f32 = if (additiveOn(pen.presence)) pen.presence else 0.0;
    const f_val: f32 = if (additiveOn(pen.frequency)) pen.frequency else 0.0;
    if (p_val == 0.0 and f_val == 0.0) {
        try mlx.check(mlx.mlx_copy(res, current, s));
        return;
    }
    // Additive part in float32: presence * seen + frequency * count.
    var seen_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(seen_f);
    try asFloat32(&seen_f, seen, s);
    var counts_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(counts_f);
    try asFloat32(&counts_f, counts, s);
    const pp = try mlx.newFloat(p_val);
    defer _ = mlx.mlx_array_free(pp);
    const fp = try mlx.newFloat(f_val);
    defer _ = mlx.mlx_array_free(fp);
    var by_presence = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(by_presence);
    try mlx.check(mlx.mlx_multiply(&by_presence, seen_f, pp, s));
    var by_count = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(by_count);
    try mlx.check(mlx.mlx_multiply(&by_count, counts_f, fp, s));
    var subtract = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(subtract);
    try mlx.check(mlx.mlx_add(&subtract, by_presence, by_count, s));
    try mlx.check(mlx.mlx_subtract(res, current, subtract, s));
}

/// Row j of `logits` `[1, L, V]` under the penalties as its serial tick applies them: after the
/// committed ids (`committed`, `[V]` int32 counts) and `ids[0..j]` (`[1, L]` int32, inclusive, lazy is fine).
///
/// Row j differs from `apply(logits, committed)` only at the columns of `ids` (at most L of them), where the
/// count also holds the occurrences in `ids[0..j]`. So the `[V]` counts penalize the whole block by broadcast,
/// and the `[1, L, L]` block of those columns is penalized again under its exact counts and written back:
/// no `[1, L, V]` count tensor. A column named twice gets the same value from both writes (same logit, same
/// count). An id outside `[0, V)` is clamped to a column it only reads and writes (so it can never read out of the row), and
/// is masked out of every count, so it penalizes nothing, exactly as in the dense form.
pub fn shiftRows(out: *mlx.mlx_array, logits: mlx.mlx_array, ids: mlx.mlx_array, committed: mlx.mlx_array, pen: Penalties, s: mlx.mlx_stream) !void {
    const shape = mlx.getShape(logits);
    const id_shape = mlx.getShape(ids);
    if (shape.len != 3 or shape[0] != 1 or id_shape.len != 2 or id_shape[0] != 1 or id_shape[1] != shape[1] or shape[1] == 0 or shape[2] == 0)
        return shiftRowsDense(out, logits, ids, committed, pen, s);
    const rows = shape[1];
    const vocab = shape[2];

    var base = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(base);
    try apply(&base, logits, committed, pen, s);

    var ids32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids32);
    try mlx.check(mlx.mlx_astype(&ids32, ids, .int32, s));
    const lo = try mlx.newInt(0);
    defer _ = mlx.mlx_array_free(lo);
    const hi = try mlx.newInt(vocab - 1);
    defer _ = mlx.mlx_array_free(hi);
    var floored = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(floored);
    try mlx.check(mlx.mlx_maximum(&floored, ids32, lo, s));
    var safe = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(safe);
    try mlx.check(mlx.mlx_minimum(&safe, floored, hi, s));

    // The committed count of each drafted id, `[1, 1, L]` along the columns.
    var committed_at = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(committed_at);
    try mlx.check(mlx.mlx_take(&committed_at, committed, safe, s));
    var committed_cols = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(committed_cols);
    try mlx.check(mlx.mlx_expand_dims(&committed_cols, committed_at, 1, s));

    // hit[1, k, c]: draft k is the id of column c. Summed down k through row j, the occurrences in `ids[0..j]`.
    var ids_down = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids_down);
    try mlx.check(mlx.mlx_expand_dims(&ids_down, safe, 2, s));
    var ids_across = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids_across);
    try mlx.check(mlx.mlx_expand_dims(&ids_across, safe, 1, s));
    // Only ids that were in range count as occurrences: a clamped stray id must not pose as `0` or `V - 1`.
    var valid = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(valid);
    try mlx.check(mlx.mlx_equal(&valid, ids32, safe, s));
    var valid_down = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(valid_down);
    try mlx.check(mlx.mlx_expand_dims(&valid_down, valid, 2, s));
    var same = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(same);
    try mlx.check(mlx.mlx_equal(&same, ids_down, ids_across, s));
    var hit = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hit);
    try mlx.check(mlx.mlx_logical_and(&hit, same, valid_down, s));
    var hit_i = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hit_i);
    try mlx.check(mlx.mlx_astype(&hit_i, hit, .int32, s));
    var through = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(through);
    try mlx.check(mlx.mlx_cumsum(&through, hit_i, 1, false, true, s));
    var counts_sub = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(counts_sub);
    try mlx.check(mlx.mlx_add(&counts_sub, through, committed_cols, s));

    // The raw logits at those columns, row by row: `[1, L, L]`.
    const block = [_]c_int{ 1, rows, rows };
    var cols = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cols);
    try mlx.check(mlx.mlx_broadcast_to(&cols, ids_across, &block, 3, s));
    var logits_sub = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits_sub);
    try mlx.check(mlx.mlx_take_along_axis(&logits_sub, logits, cols, 2, s));
    var pen_sub = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pen_sub);
    try apply(&pen_sub, logits_sub, counts_sub, pen, s);

    try mlx.check(mlx.mlx_put_along_axis(out, base, cols, pen_sub, 2, s));
}

/// `shiftRows` by the `[1, L, V]` count tensor: any shape, and the reference the block form is tested against.
pub fn shiftRowsDense(out: *mlx.mlx_array, logits: mlx.mlx_array, ids: mlx.mlx_array, committed: mlx.mlx_array, pen: Penalties, s: mlx.mlx_stream) !void {
    const shape = mlx.getShape(logits);
    var vocab_ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vocab_ids);
    try mlx.check(mlx.mlx_arange(&vocab_ids, 0, @floatFromInt(shape[shape.len - 1]), 1, .int32, s));
    var column = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(column);
    try mlx.check(mlx.mlx_expand_dims(&column, ids, 2, s));
    var hit = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hit);
    try mlx.check(mlx.mlx_equal(&hit, column, vocab_ids, s));
    var hit_i = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hit_i);
    try mlx.check(mlx.mlx_astype(&hit_i, hit, .int32, s));
    var through = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(through);
    try mlx.check(mlx.mlx_cumsum(&through, hit_i, 1, false, true, s));
    var counts = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(counts);
    try mlx.check(mlx.mlx_add(&counts, through, committed, s));
    try apply(out, logits, counts, pen, s);
}
