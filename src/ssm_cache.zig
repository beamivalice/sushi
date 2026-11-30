const model_handle = @import("model_handle.zig");
const mlx_util = @import("mlx_util.zig");
pub const materializedOwnedCopy = mlx_util.materializedOwnedCopy;
const std = @import("std");
const test_note = @import("test_note.zig");
const mlx = @import("mlx.zig");
const mlx_pages = @import("mlx_pages.zig");
const testing = std.testing;
const kv_cache = @import("kv_cache.zig");
const disk_format = @import("disk_format.zig");
const prefix_policy = @import("prefix_policy.zig");
const KVCacheEntry = kv_cache.KVCacheEntry;
const Hold = kv_cache.Hold;
const arch_aux = @import("arch/prefix.zig").aux;
const qsaHistoryRows = arch_aux.qsaHistoryRows;
const qsaKeyAppendPlan = arch_aux.qsaKeyAppendPlan;
const qsaLeftoverAt = arch_aux.qsaLeftoverAt;
const qsaRawKeyBytes = arch_aux.qsaRawKeyBytes;
const qsaResliceToKeep = arch_aux.qsaResliceToKeep;
const ssmAuxIsQsaHistory = arch_aux.ssmAuxIsQsaHistory;
const ssmFreeQsaState = arch_aux.ssmFreeQsaState;
const test_support = @import("test_support.zig");
const qwen4ReadF32 = test_support.qwen4ReadF32;
const ForwardCtx = model_handle.ForwardCtx;

pub const SSMCacheEntry = struct {
    conv_state: mlx.mlx_array, // [B, kernel-1, conv_dim]
    ssm_state: mlx.mlx_array, // [B, Hv, Dv, Dk]
    initialized: bool,
    /// PLD spec-decode capture: per-position SSM states recorded by the GDN
    /// verify forward (`Trunk.spec_capture_ssm`). Shape [T, B, Hv, Dv, Dk]
    /// where T = verify length. Lets partial-accept rollback pick the
    /// accepted-position state WITHOUT a re-forward — the verify already ran the
    /// (sequential, expensive on a 48-layer GatedDeltaNet trunk) recurrence, so
    /// re-running it for the accepted prefix is pure waste. Null outside a
    /// capturing verify; freed at the end of every `nextPld` round.
    spec_state_seq: mlx.mlx_array = .{ .ctx = null },
    /// The verify that stored only its final state: what rollback replays the accepted rows from.
    /// Held instead of `spec_state_seq`, never beside it.
    spec_replay: arch_aux.Replay = .{},
    /// PLD spec-decode capture: the conv1d input `[B, (kernel-1)+T, conv_dim]`
    /// of the verify forward, so the accepted-position `conv_state` is just a
    /// slice (no re-forward). Null outside capture.
    spec_conv_input: mlx.mlx_array = .{ .ctx = null },
    /// Per-request aux state beside the recurrent pair: the PLE dilated-conv
    /// window `[B, (K-1)*dilation, hc*hidden]` on the PLE layer, the raw QSA
    /// indexer key history `[B, kv, idx_hd]` on full-attention layers.
    /// QSA history is a prefix of ONE buffer — stride checkpoints must NOT
    /// copy it (attachQsaHistoryToLatest puts one copy on the latest snap).
    aux_state: mlx.mlx_array = .{ .ctx = null },
    /// PLE: the (ngram_size-1) tokens preceding the next forward.
    /// The (ngram_size - 1) tokens preceding this entry.
    ple_prev: [PLE_PREV_MAX]u32 = @splat(0),
    ple_prev_valid: bool = false,
    /// Spec-verify capture for the PLE layer: the dilated-conv input
    /// `[B, state_len + T, hc*hidden]` and the token history (prev ++ ids)
    /// of the verify forward, so a partial accept slices instead of
    /// re-forwarding. Null / 0 outside a capturing verify.
    spec_ple_input: mlx.mlx_array = .{ .ctx = null },
    spec_ple_tokens: [32]u32 = @splat(0),
    spec_ple_len: u32 = 0,
    /// QSA: pooled + normed + roped block keys `[B, nb, idx_hd]` for the
    /// complete blocks of `aux_state`, extended incrementally per forward.
    qsa_pooled: mlx.mlx_array = .{ .ctx = null },
    qsa_ratio: c_int = 4,
    /// QSA raw-key history accelerator: a pre-grown `[B, cap, hd]` capacity buffer whose first
    /// `qsa_key_rows` rows are the history; `aux_state` stays the authority as a tight view.
    /// `qsaAppendKeys` trusts it only when `qsa_key_rows` equals the position being appended
    /// at; live sites that replace `aux_state` go through `ssmFreeQsaState`.
    qsa_key_buf: mlx_pages.InPlace = .none,
    qsa_key_rows: c_int = 0,
    /// Pooled-bank accelerators, same discipline: `qsa_pooled_buf` is the capacity buffer
    /// `qsa_pooled` views; `qsa_score_bank` is the f32 `[B, 1, hd, nb]` score operand,
    /// a view of `qsa_score_buf`, which grows by appended columns as blocks complete.
    qsa_pooled_buf: mlx_pages.InPlace = .none,
    qsa_pooled_blocks: c_int = 0,
    qsa_score_bank: mlx.mlx_array = .{ .ctx = null },
    qsa_score_buf: mlx_pages.InPlace = .none,
    qsa_score_blocks: c_int = 0,
    /// Rows this entry's QSA history is asked to hold up front (the counterpart of
    /// `KVCache.reserve_tokens`); the pooled bank derives its own by `ratio`. 0 = none.
    qsa_reserve_rows: usize = 0,
    /// The request's last row (`KVCache.requestEnd`): no history grow passes it. 0 = no request bounds it.
    qsa_end_rows: usize = 0,
    /// Logical QSA history length in tokens (`pooled_blocks * ratio + ring_tail`).
    qsa_hist_rows: c_int = 0,
    group: ?*PersistentSsmGroup = null,
    group_row: u16 = 0,
    group_layer: u16 = 0,
    /// Bumped on every write to this entry outside its group; the group refuses a
    /// member whose gen moved. Read only from the entries, never from a ctx copy.
    member_gen: u64 = 0,
    /// Static-bill Cooler fixed buffers: rotating pairs for recurrent updates written in place
    /// without escaping the arena (`turn` selects the slot the next step writes into).
    conv_fixed: [2]?mlx.mlx_array = .{ null, null },
    conv_turn: u1 = 0,
    ssm_fixed: [2]?mlx.mlx_array = .{ null, null },
    ssm_turn: u1 = 0,
    ple_fixed: [2]?mlx.mlx_array = .{ null, null },
    ple_turn: u1 = 0,
    spec_state_fixed: ?mlx.mlx_array = null,
    spec_conv_fixed: ?mlx.mlx_array = null,
    spec_ple_fixed: ?mlx.mlx_array = null,
    spec_a_fixed: ?mlx.mlx_array = null,
    spec_b_fixed: ?mlx.mlx_array = null,
    spec_ab_fixed: ?mlx.mlx_array = null,
    qsa_key_alt: mlx_pages.InPlace = .none,
    qsa_pooled_alt: mlx_pages.InPlace = .none,
};

/// Raw indexer-key rows kept per layer (tokens): verify width plus one block.
pub const QSA_RING_ROWS: c_int = 32;

/// The PLE tokens an entry carries before its next forward; the SSD record stores this many.
pub const PLE_PREV_MAX: usize = 8;

/// Widest `indexer_compress_ratio` the ring serves; past it a checkpoint is refused at load.
pub const QSA_MAX_COMPRESS_RATIO: c_int = 8;

pub fn arrayBytes(arr: mlx.mlx_array) u64 {
    if (arr.ctx == null) return 0;
    return @as(u64, mlx.mlx_array_size(arr)) * @as(u64, mlx.mlx_array_itemsize(arr));
}

pub fn kvEntriesBytes(entries: []const KVCacheEntry) u64 {
    var total: u64 = 0;
    for (entries) |e| {
        if (!e.initialized or e.shared_view) continue;
        inline for (.{ e.keys.array, e.values.array, e.keys_scales.array, e.keys_biases.array, e.values_scales.array, e.values_biases.array }) |arr| {
            total += arrayBytes(arr);
        }
    }
    return total;
}

/// An entry's state, recurrent and QSA, for a prefill chunk's one eval. A state left lazy keeps the chunk's graph and the
/// rows it was fed: until the next chunk reads it, or, on an entry no evaluated output reads (the MTP head's, whose
/// prefill outputs are dropped), until the prefill ends.
pub fn appendEvalArrays(vec: mlx.mlx_vector_array, e: *const SSMCacheEntry) void {
    inline for (.{ e.conv_state, e.ssm_state, e.aux_state, e.qsa_pooled, e.qsa_key_buf.array, e.qsa_pooled_buf.array, e.qsa_score_bank, e.qsa_score_buf.array }) |arr| {
        if (arr.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, arr);
    }
}

/// A live request's recurrent state, the hybrid's counterpart of its KV. Each QSA bank is billed
/// by its capacity buffer when it has one, never again through the view that reads it.
pub fn ssmEntryBytes(e: *const SSMCacheEntry) u64 {
    return arrayBytes(e.conv_state) + arrayBytes(e.ssm_state) + qsaRawKeyBytes(e) +
        arrayBytes(if (e.qsa_pooled_buf.array.ctx != null) e.qsa_pooled_buf.array else e.qsa_pooled) +
        arrayBytes(if (e.qsa_score_buf.array.ctx != null) e.qsa_score_buf.array else e.qsa_score_bank);
}

/// Append `chunk` into a pre-grown capacity buffer along `axis` and republish `view` as the
/// tight `count`-long prefix. The published view is dropped first: while it lives mlx copies
/// the buffer instead of donating it.
/// Materialize `src` straight into a capacity buffer already `reserve` rows long: the seed
/// half of `capBufAppend`, done once. A tight seed made the next append grow (two full passes
/// over the prefix, ~81 ms at 393k). Byte-identical to the pair it replaces.
pub fn seedCapBuf(s: mlx.mlx_stream, src: mlx.mlx_array, axis: usize, reserve: usize) !mlx_pages.InPlace {
    const sh = mlx.getShape(src);
    const nd: usize = sh.len;
    std.debug.assert(nd <= 4 and axis < nd);
    const held: usize = @intCast(sh[axis]);
    // No reservation (or one the history exceeds): the history's own rows, still on the page grid, since a clamp
    // republishes fewer rows over the same buffer and the appends then write into it.
    var shape = [_]c_int{ 0, 0, 0, 0 };
    var stop = [_]c_int{ 0, 0, 0, 0 };
    for (sh, 0..) |d, i| {
        shape[i] = d;
        stop[i] = d;
    }
    shape[axis] = @intCast(pagedAxis(s, src, axis, @max(reserve, held)));
    if (shape[axis] == sh[axis]) return mlx_pages.InPlace.adopt(try materializedOwnedCopy(s, src), .paged);
    const start = [_]c_int{ 0, 0, 0, 0 };
    var grown = try mlx_pages.inPlaceBuffer(shape[0..nd], mlx.mlx_array_dtype(src), s);
    defer grown.deinit();
    var seeded = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(seeded);
    const kept = try grown.write(&seeded, src, start[0..nd], stop[0..nd], s);
    // Not counted in `qsa_cap_buf_allocs`: that counter means "capBufAppend had to grow".
    arch_aux.noteHistorySeed();
    return kept;
}

/// A capacity buffer's length along `axis` on MLX: on its page grid (`mlx_pages`), so every append into it writes in
/// place. The engine of our own appends in place at any size.
fn pagedAxis(s: mlx.mlx_stream, like: mlx.mlx_array, axis: usize, len: usize) usize {
    if (mlx.engine.isStream(s)) return len;
    const sh = mlx.getShape(like);
    var row_bytes: u64 = mlx.mlx_array_itemsize(like);
    for (sh, 0..) |d, i| {
        if (i != axis) row_bytes *= @intCast(d);
    }
    return @intCast(mlx_pages.pagedCount(len, row_bytes));
}

/// Replaces `buf`, which holds `count` rows along `axis`, by a buffer of `new_cap` rows (on MLX's page grid) that has those rows
/// at its front: the shape and dtype of `like` (a chunk that is appended, or `buf` itself) give its other dimensions.
pub fn growCapBuf(s: mlx.mlx_stream, buf: *mlx_pages.InPlace, count: c_int, axis: usize, like: mlx.mlx_array, new_cap: usize) !void {
    const csh = mlx.getShape(like);
    const nd: usize = csh.len;
    const dtype = mlx.mlx_array_dtype(like);
    var start = [_]c_int{ 0, 0, 0, 0 };
    var stop = [_]c_int{ 0, 0, 0, 0 };
    var shape = [_]c_int{ 0, 0, 0, 0 };
    for (csh, 0..) |d, i| {
        shape[i] = d;
        stop[i] = d;
    }
    shape[axis] = @intCast(pagedAxis(s, like, axis, new_cap));
    var grown = try mlx_pages.inPlaceBuffer(shape[0..nd], dtype, s);
    errdefer grown.deinit();
    if (buf.array.ctx != null) {
        if (count > 0) {
            stop[axis] = count;
            var old = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(old);
            try mlx.check(mlx.mlx_slice(&old, buf.array, &start, nd, &stop, nd, &[_]c_int{ 1, 1, 1, 1 }, nd, s));
            var seeded = mlx.mlx_array_new();
            // Safe unscoped: on failure `grown` is still the old handle, so the two errdefers free two different arrays.
            errdefer _ = mlx.mlx_array_free(seeded);
            const filled = try grown.write(&seeded, old, start[0..nd], stop[0..nd], s);
            grown.deinit();
            grown = filled;
        }
        buf.deinit();
    }
    buf.* = grown;
}

/// `hold` is in tokens and a row holds `ratio` of them (a pooled block holds `indexer_compress_ratio`).
pub fn capBufAppend(s: mlx.mlx_stream, buf: *mlx_pages.InPlace, view: *mlx.mlx_array, count: *c_int, chunk: mlx.mlx_array, axis: usize, hold: Hold, ratio: usize) !void {
    const csh = mlx.getShape(chunk);
    const nd: usize = csh.len;
    std.debug.assert(nd <= 4 and axis < nd);
    const add = csh[axis];
    if (view.ctx != null) _ = mlx.mlx_array_free(view.*);
    view.* = .{ .ctx = null };

    const cap: usize = if (buf.array.ctx != null) @intCast(mlx.getShape(buf.array)[axis]) else 0;
    const plan = qsaKeyAppendPlan(@intCast(count.*), cap, @intCast(add), hold, ratio);
    var start = [_]c_int{ 0, 0, 0, 0 };
    var stop = [_]c_int{ 0, 0, 0, 0 };
    const strides = [_]c_int{ 1, 1, 1, 1 };
    for (csh, 0..) |d, i| stop[i] = d;

    if (plan.new_cap != cap) {
        arch_aux.noteCapBufAlloc();
        try growCapBuf(s, buf, count.*, axis, chunk, plan.new_cap);
    }
    start[axis] = count.*;
    stop[axis] = @intCast(plan.new_rows);
    // Block-scoped errdefer on purpose: `updated` becomes `buf.*` on the last line.
    {
        var updated = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(updated);
        const next = try buf.write(&updated, chunk, start[0..nd], stop[0..nd], s);
        _ = mlx.mlx_array_free(buf.array);
        buf.* = next;
    }
    try buf.landed(s);
    count.* = @intCast(plan.new_rows);

    start[axis] = 0;
    view.* = mlx.mlx_array_new();
    errdefer {
        _ = mlx.mlx_array_free(view.*);
        view.* = .{ .ctx = null };
    }
    try mlx.check(mlx.mlx_slice(view, buf.array, &start, nd, &stop, nd, &strides, nd, s));
}

/// SSM snapshot value. Holds clones of conv_state and ssm_state via refcount —
/// the underlying buffer is shared with the source entry, but the snapshot
/// owns its own array handles and frees them on deinit. Used for
/// speculative-decoding rollback (PLD) where we must be able to revert one
/// decode step on a hybrid model.
/// The `pos % ratio` raw indexer rows ending at MTP-head row `pos`, copied while the ring
/// still held them. The trunk restores at one of its checkpoint positions and the head is
/// clamped to that same row; by commit time the head's ring is a whole generated tail past
/// it, so the rows the next append must re-pool are kept here instead.
pub const QsaHeadMark = struct {
    pos: c_int = 0,
    rows: mlx.mlx_array = .{ .ctx = null },
};

/// Marks a head keeps. A prefill's checkpoints are capped at `ssm_checkpoint_max` (16) and a
/// warm turn merges the donor's; past this the list thins like the checkpoints themselves.
pub const QSA_HEAD_MARKS_MAX: usize = disk_format.HEAD_MARKS_MAX;

/// One owner of a head's marks: the live head holds one, its committed snapshot a
/// refcount-sharing copy. Positions ascend.
pub const QsaHeadMarkSet = struct {
    items: [QSA_HEAD_MARKS_MAX]QsaHeadMark = @splat(.{}),
    len: usize = 0,

    pub fn slice(self: *const QsaHeadMarkSet) []const QsaHeadMark {
        return self.items[0..self.len];
    }

    /// A second owner for every mark; both sets then free independently.
    pub fn share(src: []const QsaHeadMark) QsaHeadMarkSet {
        var out: QsaHeadMarkSet = .{};
        for (src) |m| {
            if (m.rows.ctx == null or out.len == QSA_HEAD_MARKS_MAX) continue;
            var arr = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(&arr, m.rows);
            out.items[out.len] = .{ .pos = m.pos, .rows = arr };
            out.len += 1;
        }
        return out;
    }

    pub fn deinit(self: *QsaHeadMarkSet) void {
        for (self.items[0..self.len]) |*m| {
            if (m.rows.ctx != null) _ = mlx.mlx_array_free(m.rows);
            m.* = .{};
        }
        self.len = 0;
    }

    pub fn bytes(self: *const QsaHeadMarkSet) u64 {
        var total: u64 = 0;
        for (self.items[0..self.len]) |m| {
            if (m.rows.ctx == null) continue;
            total += @as(u64, mlx.mlx_array_size(m.rows)) * @as(u64, mlx.mlx_array_itemsize(m.rows));
        }
        return total;
    }

    pub fn find(self: *const QsaHeadMarkSet, pos: c_int) ?mlx.mlx_array {
        for (self.items[0..self.len]) |m| {
            if (m.pos == pos and m.rows.ctx != null) return m.rows;
        }
        return null;
    }

    /// Marks above `pos` describe rows a clamp just discarded — the next append writes
    /// different tokens there.
    pub fn dropAbove(self: *QsaHeadMarkSet, pos: c_int) void {
        var i = self.len;
        while (i > 0 and self.items[i - 1].pos > pos) : (i -= 1) {
            if (self.items[i - 1].rows.ctx != null) _ = mlx.mlx_array_free(self.items[i - 1].rows);
            self.items[i - 1] = .{};
        }
        self.len = i;
    }

    pub fn dropAt(self: *QsaHeadMarkSet, idx: usize) void {
        if (self.items[idx].rows.ctx != null) _ = mlx.mlx_array_free(self.items[idx].rows);
        var i = idx;
        while (i + 1 < self.len) : (i += 1) self.items[i] = self.items[i + 1];
        self.items[self.len - 1] = .{};
        self.len -= 1;
    }

    /// Takes ownership of `rows`. A repeat at `pos` replaces; a full set thins its interior.
    pub fn put(self: *QsaHeadMarkSet, pos: c_int, rows: mlx.mlx_array) void {
        self.dropAbove(pos);
        if (self.len > 0 and self.items[self.len - 1].pos == pos) self.dropAt(self.len - 1);
        if (self.len == QSA_HEAD_MARKS_MAX) {
            self.dropAt(spanPreservingDropIndex(QsaHeadMark, self.slice(), markPosOf, .min_span_recency, null));
        }
        self.items[self.len] = .{ .pos = pos, .rows = rows };
        self.len += 1;
    }
};

pub fn markPosOf(m: *const QsaHeadMark) usize {
    return @intCast(@max(m.pos, 0));
}

pub const SSMCacheEntrySnapshot = struct {
    conv_state: mlx.mlx_array,
    ssm_state: mlx.mlx_array,
    initialized: bool,
    /// Per-request aux state beside the recurrent pair (see SSMCacheEntry):
    /// the PLE conv window / QSA key history, the pooled block keys, and the
    /// PLE token history. Null / invalid on every other arch.
    aux_state: mlx.mlx_array = .{ .ctx = null },
    qsa_pooled: mlx.mlx_array = .{ .ctx = null },
    qsa_ratio: c_int = 4,
    qsa_rows: c_int = 0,
    /// The (ngram_size - 1) tokens preceding this entry.
    ple_prev: [PLE_PREV_MAX]u32 = @splat(0),
    ple_prev_valid: bool = false,
};

/// `s`: the caller's stream (the engine's on Sushi Cooler), on which a live group row is copied out.
pub fn ssmSnapshot(src: *const SSMCacheEntry, s: mlx.mlx_stream) SSMCacheEntrySnapshot {
    const owned = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned) |w| w.end();
    var out: SSMCacheEntrySnapshot = .{
        .conv_state = mlx.mlx_array_new(),
        .ssm_state = mlx.mlx_array_new(),
        .initialized = src.initialized,
    };
    // mlx_array_set increments refcount on the underlying buffer; both handles
    // point at the same data. Subsequent writes to src.conv_state/ssm_state
    // create NEW handles so the snapshot's view is unaffected.
    //
    // We must guard each field independently — the two states are populated by
    // DIFFERENT code paths and either may legitimately be null even when
    // `initialized == true`:
    //   - An attention layer of a hybrid trunk holds neither.
    //   - GatedDeltaNet: `conv1dWithCache` sets `initialized=true` BEFORE the
    //     recurrence body initializes `ssm_state`, so a snapshot taken in the
    //     middle would see a null ssm_state. (Currently snapshots are only
    //     taken between full forward passes, but defensive null-handling
    //     prevents future regressions.)
    //
    // Calling `mlx_array_set` with a null source aborts the process via mlx-c's
    // default error handler ("expected a non-empty mlx_array"), so we cannot
    // rely on `try mlx.check(...)`.
    const had_error = mlx.errorPending();
    var grouped = false;
    if (src.group) |g| {
        if (g.live and src.group_layer < g.layers.len) {
            const m = g.layers[src.group_layer];
            const conv_ok = if (m.conv_state.ctx != null) blk: {
                const c = ssmMaterializeLive(s, src, m.conv_state) catch break :blk false;
                _ = mlx.mlx_array_free(out.conv_state);
                out.conv_state = c;
                break :blk true;
            } else true;
            const ssm_ok = if (m.ssm_state.ctx != null) blk: {
                const c = ssmMaterializeLive(s, src, m.ssm_state) catch break :blk false;
                _ = mlx.mlx_array_free(out.ssm_state);
                out.ssm_state = c;
                break :blk true;
            } else true;
            const aux_ok = if (m.aux_state.ctx != null) blk: {
                const c = ssmMaterializeLive(s, src, m.aux_state) catch break :blk false;
                out.aux_state = c;
                break :blk true;
            } else blk: {
                if (src.aux_state.ctx != null) {
                    out.aux_state = mlx.mlx_array_new();
                    _ = mlx.mlx_array_set(&out.aux_state, src.aux_state);
                }
                break :blk true;
            };
            if (conv_ok and ssm_ok and aux_ok) {
                if (ssmEvalHandles(&.{ out.conv_state, out.ssm_state, out.aux_state })) |_| {
                    grouped = true;
                } else |_| {}
            }
            if (!grouped) {
                mlx.dropLatchedErrorUnless(had_error);
                ssmSnapshotDeinit(&out);
                out = .{
                    .conv_state = mlx.mlx_array_new(),
                    .ssm_state = mlx.mlx_array_new(),
                    .initialized = src.initialized,
                };
            }
        }
    }
    if (!grouped) {
        if (src.conv_state.ctx != null) {
            _ = mlx.mlx_array_set(&out.conv_state, src.conv_state);
        }
        if (src.ssm_state.ctx != null) {
            _ = mlx.mlx_array_set(&out.ssm_state, src.ssm_state);
        }
        if (src.aux_state.ctx != null) {
            out.aux_state = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(&out.aux_state, src.aux_state);
        }
    }
    if (src.qsa_pooled.ctx != null) {
        out.qsa_pooled = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&out.qsa_pooled, src.qsa_pooled);
    }
    out.qsa_ratio = src.qsa_ratio;
    out.qsa_rows = qsaHistoryRows(src);
    out.ple_prev = src.ple_prev;
    out.ple_prev_valid = src.ple_prev_valid;
    return out;
}

pub fn ssmSnapshotDeinit(snap: *SSMCacheEntrySnapshot) void {
    _ = mlx.mlx_array_free(snap.conv_state);
    _ = mlx.mlx_array_free(snap.ssm_state);
    if (snap.aux_state.ctx != null) _ = mlx.mlx_array_free(snap.aux_state);
    if (snap.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(snap.qsa_pooled);
    snap.aux_state = .{ .ctx = null };
    snap.qsa_pooled = .{ .ctx = null };
}

/// `s`: the caller's stream (the engine's on Sushi Cooler), on which a live group row is patched.
pub fn ssmRestore(dst: *SSMCacheEntry, snap: *const SSMCacheEntrySnapshot, s: mlx.mlx_stream) !void {
    const owned = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned) |w| w.end();
    _ = mlx.mlx_array_free(dst.conv_state);
    _ = mlx.mlx_array_free(dst.ssm_state);
    dst.conv_state = mlx.mlx_array_new();
    dst.ssm_state = mlx.mlx_array_new();
    dst.initialized = snap.initialized;
    // Mirror snapshot's per-field null guard — the snapshot may legitimately
    // have a null ssm_state or null conv_state.
    if (snap.conv_state.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&dst.conv_state, snap.conv_state));
    }
    if (snap.ssm_state.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&dst.ssm_state, snap.ssm_state));
    }
    // The aux state: REPLACED, never merged — the entry may hold the
    // previous request's key history.
    ssmFreeQsaState(dst);
    if (snap.aux_state.ctx != null) {
        dst.aux_state = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&dst.aux_state, snap.aux_state));
    }
    if (snap.qsa_pooled.ctx != null) {
        dst.qsa_pooled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&dst.qsa_pooled, snap.qsa_pooled));
    }
    dst.qsa_ratio = snap.qsa_ratio;
    dst.ple_prev = snap.ple_prev;
    dst.ple_prev_valid = snap.ple_prev_valid;
    dst.qsa_hist_rows = snap.qsa_rows;
    if (snap.aux_state.ctx != null) {
        const sh = mlx.getShape(dst.aux_state);
        dst.qsa_key_rows = if (sh.len >= 2) sh[1] else 0;
    }
    if (snap.qsa_pooled.ctx != null) {
        const ps = mlx.getShape(dst.qsa_pooled);
        dst.qsa_pooled_blocks = if (ps.len >= 2) ps[1] else 0;
    }
    if (dst.group) |g| {
        try ssmPatchGroupRow(
            s,
            g,
            dst.group_row,
            dst.group_layer,
            dst.conv_state,
            dst.ssm_state,
            dst.aux_state,
            .{ .conv = dst.conv_state.ctx != null, .ssm = dst.ssm_state.ctx != null, .aux = dst.aux_state.ctx != null },
        );
    }
}

/// Free the transient PLD spec-decode capture buffers on an SSM entry
/// (`spec_state_seq` / `spec_conv_input`). Idempotent — safe to call on an
/// entry that never captured. Called at the end of every `nextPld` round and
/// in the cache teardown paths so the capture never outlives a round.
pub fn ssmFreeSpecCapture(entry: *SSMCacheEntry) void {
    entry.spec_replay.deinit();
    if (entry.spec_state_seq.ctx != null) {
        _ = mlx.mlx_array_free(entry.spec_state_seq);
        entry.spec_state_seq = .{ .ctx = null };
    }
    if (entry.spec_conv_input.ctx != null) {
        _ = mlx.mlx_array_free(entry.spec_conv_input);
        entry.spec_conv_input = .{ .ctx = null };
    }
    if (entry.spec_ple_input.ctx != null) {
        _ = mlx.mlx_array_free(entry.spec_ple_input);
        entry.spec_ple_input = .{ .ctx = null };
    }
    entry.spec_ple_len = 0;
}

/// Clear Cooler fixed-buffer handles without releasing them (for non-owning struct copies).
pub fn ssmZeroFixed(entry: *SSMCacheEntry) void {
    entry.conv_fixed = .{ null, null };
    entry.conv_turn = 0;
    entry.ssm_fixed = .{ null, null };
    entry.ssm_turn = 0;
    entry.ple_fixed = .{ null, null };
    entry.ple_turn = 0;
    entry.spec_state_fixed = null;
    entry.spec_conv_fixed = null;
    entry.spec_ple_fixed = null;
    entry.spec_a_fixed = null;
    entry.spec_b_fixed = null;
    entry.spec_ab_fixed = null;
    entry.qsa_key_alt = .none;
    entry.qsa_pooled_alt = .none;
}

/// Release and null all Cooler fixed buffers held on `entry`.
pub fn ssmFreeFixed(entry: *SSMCacheEntry) void {
    inline for (.{ &entry.conv_fixed, &entry.ssm_fixed, &entry.ple_fixed }) |pair| {
        for (pair) |*slot| {
            if (slot.*) |arr| {
                _ = mlx.mlx_array_free(arr);
                slot.* = null;
            }
        }
    }
    inline for (.{ &entry.spec_state_fixed, &entry.spec_conv_fixed, &entry.spec_ple_fixed, &entry.spec_a_fixed, &entry.spec_b_fixed, &entry.spec_ab_fixed }) |slot| {
        if (slot.*) |arr| {
            _ = mlx.mlx_array_free(arr);
            slot.* = null;
        }
    }
    entry.qsa_key_alt.deinit();
    entry.qsa_pooled_alt.deinit();
    entry.conv_turn = 0;
    entry.ssm_turn = 0;
    entry.ple_turn = 0;
}

fn ciFixed(v: anytype) c_int {
    return @intCast(v);
}

fn headRowsFixed(buf: mlx.mlx_array, rows: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(buf);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, buf, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ciFixed(rows), sh[1] }, 2, &[_]c_int{ 1, 1 }, 2, s));
    return out;
}

/// `value` written over the fixed ring block `buf` from element 0 in place. Reallocates only on
/// shape/dtype mismatch or when null.
pub fn writeFixed(buf: *?mlx.mlx_array, value: mlx.mlx_array, full: []const c_int, s: mlx.mlx_stream) !void {
    if (value.ctx == null) return error.TensorShape;
    const sh = mlx.getShape(value);
    const start: [4]c_int = @splat(0);
    if (sh.len != full.len or sh.len > start.len) return error.TensorShape;
    for (sh, full) |d, f| {
        if (d < 0 or f < 0 or d > f) return error.TensorShape;
    }
    const dt = mlx.mlx_array_dtype(value);
    if (buf.*) |b| if (mlx.mlx_array_dtype(b) != dt or !std.mem.eql(c_int, mlx.getShape(b), full)) {
        _ = mlx.mlx_array_free(b);
        buf.* = null;
    };
    if (buf.* == null) {
        buf.* = (try mlx_pages.ringBuffer(full, dt, s)).array;
    }
    if (mlx.mlx_array_size(value) == 0) return;
    const next = blk: {
        var up = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(up);
        break :blk try mlx_pages.InPlace.adopt(buf.*.?, .ring).write(&up, value, start[0..sh.len], sh, s);
    };
    _ = mlx.mlx_array_free(buf.*.?);
    buf.* = next.array;
    try next.landed(s);
}

/// Copies `value` into the first `size(value)` elements of `[>= cap_elems, 1]` ring owner `buf`
/// and returns a zero-copy view reshaped to `value`'s exact shape.
pub fn storeFixed(buf: *?mlx.mlx_array, value: mlx.mlx_array, cap_elems: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    if (value.ctx == null) return error.TensorShape;
    if (cap_elems < 0) return error.TensorShape;
    const sh = mlx.getShape(value);
    const n_usize = mlx.mlx_array_size(value);
    if (n_usize > std.math.maxInt(c_int)) return error.TensorShape;
    const n: c_int = @intCast(n_usize);
    const target_cap = @max(cap_elems, n);
    const dt = mlx.mlx_array_dtype(value);
    if (buf.*) |b| {
        const bsh = mlx.getShape(b);
        if (mlx.mlx_array_dtype(b) != dt or bsh.len != 2 or bsh[1] != 1 or bsh[0] < target_cap) {
            _ = mlx.mlx_array_free(b);
            buf.* = null;
        }
    }
    const actual_cap = if (buf.*) |b| mlx.getShape(b)[0] else target_cap;
    if (n == 0) {
        if (buf.* == null) buf.* = (try mlx_pages.ringBuffer(&.{ actual_cap, 1 }, dt, s)).array;
        const head = try headRowsFixed(buf.*.?, 0, s);
        if (sh.len == 2 and sh[1] == 1) return head;
        defer _ = mlx.mlx_array_free(head);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_reshape(&out, head, sh.ptr, sh.len, s));
        return out;
    }
    var cont = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cont);
    try mlx.check(mlx.mlx_contiguous(&cont, value, false, s));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, cont, &[_]c_int{ n, 1 }, 2, s));
    try writeFixed(buf, flat, &.{ actual_cap, 1 }, s);
    const head = try headRowsFixed(buf.*.?, @intCast(n), s);
    if (sh.len == 2 and sh[1] == 1) return head;
    defer _ = mlx.mlx_array_free(head);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, head, sh.ptr, sh.len, s));
    return out;
}

/// Picks a sole slot from a rotating 2-slot pair, preferring `turn_ptr.*` and falling back
/// to `turn_ptr.* ^ 1` when another view retains the preferred slot.
pub fn pickSolePair(blocks: *[2]?mlx.mlx_array, turn_ptr: *u1, s: mlx.mlx_stream) !u1 {
    const first = turn_ptr.*;
    if (mlx.engine.isStream(s)) {
        for ([2]u1{ first, first ^ 1 }) |idx| {
            const b = blocks[idx] orelse {
                turn_ptr.* = idx ^ 1;
                return idx;
            };
            if (!mlx.engine.isOurs(b) or try mlx.engine.sole(b)) {
                turn_ptr.* = idx ^ 1;
                return idx;
            }
        }
        return error.Qwen4FixedBlocksHeld;
    }
    turn_ptr.* = first ^ 1;
    return first;
}

/// Writes `value` into whichever slot of `blocks` is sole, returning a view reshaped to `value`'s shape.
pub fn storeFixedPair(blocks: *[2]?mlx.mlx_array, turn_ptr: *u1, value: mlx.mlx_array, cap_elems: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const turn = try pickSolePair(blocks, turn_ptr, s);
    return storeFixed(&blocks[turn], value, cap_elems, s);
}

fn ssmAxisView(s: mlx.mlx_stream, arr: mlx.mlx_array, axis: usize, i: usize) !mlx.mlx_array {
    const shape = mlx.getShape(arr);
    var start: [8]c_int = @splat(0);
    var stop: [8]c_int = @splat(0);
    const strides: [8]c_int = @splat(1);
    for (0..shape.len) |d| stop[d] = shape[d];
    start[axis] = @intCast(i);
    stop[axis] = @intCast(i + 1);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, arr, &start, @intCast(shape.len), &stop, @intCast(shape.len), &strides, @intCast(shape.len), s));
    return out;
}

pub fn splitSpecCaptures(s: mlx.mlx_stream, m: *const SSMCacheEntry, e: *SSMCacheEntry, i: usize) !void {
    if (m.spec_state_seq.ctx != null) {
        const own = try ssmAxisView(s, m.spec_state_seq, 1, i);
        if (e.spec_state_seq.ctx != null) _ = mlx.mlx_array_free(e.spec_state_seq);
        e.spec_state_seq = own;
    }
    if (m.spec_conv_input.ctx != null) {
        const own = try ssmAxisView(s, m.spec_conv_input, 0, i);
        if (e.spec_conv_input.ctx != null) _ = mlx.mlx_array_free(e.spec_conv_input);
        e.spec_conv_input = own;
    }
    if (m.spec_ple_input.ctx != null) {
        const own = try ssmAxisView(s, m.spec_ple_input, 0, i);
        if (e.spec_ple_input.ctx != null) _ = mlx.mlx_array_free(e.spec_ple_input);
        e.spec_ple_input = own;
    }
}

/// PLD partial-accept rollback for a GatedDeltaNet layer, using the
/// per-position capture from the verify forward instead of a re-forward.
/// Sets `conv_state` + `ssm_state` to the state AFTER processing the first
/// `1 + accepted` verify tokens (t1 + accepted accepted drafts).
///
/// Numerically identical to a fresh forward over `[t1, draft[0..accepted-1]]`:
/// the GDN recurrence is sequential, so the state captured at position
/// `accepted` of a length-(1+m) verify run is the exact same float32→bf16
/// value a length-(1+accepted) run would store as its final state. Likewise
/// `conv_state` is the same windowed slice of the same conv input. So this
/// preserves speculative decoding's byte-equivalence guarantee
/// (pinned by `tests/test_mtp_equivalence.sh`).
///
/// No-op when the entry holds no capture (non-GDN hybrid layer); the caller
/// only takes the fast path when capture succeeded.
/// `verify_len` is the number of positions the verify forward ran (T). A
/// GatedDeltaNet layer records it implicitly in `spec_state_seq`, but a
/// conv-only capture (no recurrent ssm_state at all) has
/// only `spec_conv_input`, whose leading `kernel-1` rows cannot be told from
/// verify positions without it. Passing it explicitly is what lets one helper
/// roll back both shapes.
/// True when a verify left this entry's recurrent state recoverable at any accepted row.
pub fn ssmHasSpecCapture(entry: *const SSMCacheEntry) bool {
    return entry.spec_state_seq.ctx != null or entry.spec_replay.held();
}

pub fn ssmRollbackFromCapture(entry: *SSMCacheEntry, accepted: u32, verify_len: u32, s: mlx.mlx_stream) !void {
    // Per-request aux state beside the recurrent pair. PLE layer: the conv
    // window + token history slice at 1+accepted (same shape as conv_state
    // below). Attention layer: the QSA raw-key history is positional — keep
    // the rows up to the accepted verify prefix.
    //
    // The two arms are exclusive: `aux_state` holds the PLE window on the PLE layer and the
    // QSA key history on a full-attention layer. `ssmFreeQsaState` frees AND nulls.
    var patch_conv = false;
    var patch_ssm = false;
    var patch_aux = false;
    if (entry.spec_ple_input.ctx != null) {
        const ci_shape = mlx.getShape(entry.spec_ple_input); // [B, state_len+T, hc*H]
        const state_len = ci_shape[1] - @as(c_int, @intCast(verify_len));
        const cstart: c_int = @intCast(1 + accepted);
        const start = [_]c_int{ 0, cstart, 0 };
        const stop = [_]c_int{ ci_shape[0], cstart + state_len, ci_shape[2] };
        const strides = [_]c_int{ 1, 1, 1 };
        var view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_slice(&view, entry.spec_ple_input, &start, 3, &stop, 3, &strides, 3, s));
        if (entry.ple_fixed[0] != null) {
            if (entry.aux_state.ctx != null) _ = mlx.mlx_array_free(entry.aux_state);
            entry.aux_state = .{ .ctx = null };
            entry.aux_state = try storeFixedPair(&entry.ple_fixed, &entry.ple_turn, view, @intCast(mlx.mlx_array_size(view)), s);
        } else {
            const owned = try materializedOwnedCopy(s, view);
            ssmFreeQsaState(entry);
            entry.aux_state = owned;
        }
        const ctx_len: usize = @as(usize, entry.spec_ple_len) - @as(usize, verify_len);
        for (0..ctx_len) |i| entry.ple_prev[i] = entry.spec_ple_tokens[1 + accepted + i];
        entry.ple_prev_valid = true;
        patch_aux = true;
    } else if ((entry.aux_state.ctx != null or entry.qsa_pooled.ctx != null) and entry.conv_state.ctx == null) {
        const hist = qsaHistoryRows(entry);
        const keep: c_int = hist - @as(c_int, @intCast(verify_len)) + @as(c_int, @intCast(1 + accepted));
        if (!try qsaResliceToKeep(entry, keep, s)) {
            if (entry.aux_state.ctx == null) {
                entry.qsa_hist_rows = keep;
                try truncatePooled(&entry.qsa_pooled, keep, entry.qsa_ratio, s, true);
            } else {
                const ks = mlx.getShape(entry.aux_state);
                const drop_tail = hist - keep;
                // A slice past the ring's own start clamps to empty instead of failing, so
                // the unservable rollback is named here.
                if (drop_tail > ks[1]) return error.QsaRollbackBeyondRing;
                const new_held = ks[1] - drop_tail;
                const start = [_]c_int{ 0, 0, 0 };
                const stop = [_]c_int{ ks[0], new_held, ks[2] };
                const strides = [_]c_int{ 1, 1, 1 };
                var view = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(view);
                try mlx.check(mlx.mlx_slice(&view, entry.aux_state, &start, 3, &stop, 3, &strides, 3, s));
                const owned = try materializedOwnedCopy(s, view);
                const pooled = entry.qsa_pooled;
                entry.qsa_pooled = .{ .ctx = null };
                ssmFreeQsaState(entry);
                entry.qsa_pooled = pooled;
                entry.aux_state = owned;
                entry.qsa_key_rows = new_held;
                entry.qsa_hist_rows = keep;
                try truncatePooled(&entry.qsa_pooled, keep, entry.qsa_ratio, s, true);
            }
        }
    }
    const acc: c_int = @intCast(accepted);
    if (entry.spec_state_seq.ctx == null and entry.spec_replay.held() and entry.spec_conv_input.ctx != null) {
        const replayed = try arch_aux.replayState(entry.spec_replay, entry.spec_conv_input, acc + 1, s);
        _ = mlx.mlx_array_free(entry.ssm_state);
        entry.ssm_state = .{ .ctx = null };
        if (entry.ssm_fixed[0] != null) {
            defer _ = mlx.mlx_array_free(replayed);
            entry.ssm_state = try storeFixedPair(&entry.ssm_fixed, &entry.ssm_turn, replayed, @intCast(mlx.mlx_array_size(replayed)), s);
        } else {
            entry.ssm_state = replayed;
        }
        patch_ssm = true;
    } else if (entry.spec_state_seq.ctx != null) {
        const seq_shape = mlx.getShape(entry.spec_state_seq); // [T, B, Hv, Dv, Dk]

        // ssm_state = spec_state_seq[accepted]  →  [B, Hv, Dv, Dk]
        {
            const start = [_]c_int{ acc, 0, 0, 0, 0 };
            const stop = [_]c_int{ acc + 1, seq_shape[1], seq_shape[2], seq_shape[3], seq_shape[4] };
            const strides = [_]c_int{ 1, 1, 1, 1, 1 };
            var sliced = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&sliced, entry.spec_state_seq, &start, 5, &stop, 5, &strides, 5, s));
            defer _ = mlx.mlx_array_free(sliced);
            const new_shape = [_]c_int{ seq_shape[1], seq_shape[2], seq_shape[3], seq_shape[4] };
            var reshaped = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&reshaped, sliced, &new_shape, 4, s));
            _ = mlx.mlx_array_free(entry.ssm_state);
            entry.ssm_state = .{ .ctx = null };
            if (entry.ssm_fixed[0] != null) {
                defer _ = mlx.mlx_array_free(reshaped);
                entry.ssm_state = try storeFixedPair(&entry.ssm_fixed, &entry.ssm_turn, reshaped, @intCast(mlx.mlx_array_size(reshaped)), s);
            } else {
                entry.ssm_state = reshaped;
            }
            patch_ssm = true;
        }
    }

    // conv_state = spec_conv_input[:, (1+accepted) : (1+accepted)+(kernel-1), :]
    if (entry.spec_conv_input.ctx != null) {
        const ci_shape = mlx.getShape(entry.spec_conv_input); // [B, (k-1)+T, conv_dim]
        const t_len: c_int = @intCast(verify_len);
        const km1 = ci_shape[1] - t_len; // kernel - 1
        const cstart: c_int = @intCast(1 + accepted);
        const start = [_]c_int{ 0, cstart, 0 };
        const stop = [_]c_int{ ci_shape[0], cstart + km1, ci_shape[2] };
        const strides = [_]c_int{ 1, 1, 1 };
        var new_conv = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&new_conv, entry.spec_conv_input, &start, 3, &stop, 3, &strides, 3, s));
        _ = mlx.mlx_array_free(entry.conv_state);
        entry.conv_state = .{ .ctx = null };
        if (entry.conv_fixed[0] != null) {
            defer _ = mlx.mlx_array_free(new_conv);
            entry.conv_state = try storeFixedPair(&entry.conv_fixed, &entry.conv_turn, new_conv, @intCast(mlx.mlx_array_size(new_conv)), s);
        } else {
            entry.conv_state = new_conv;
        }
        patch_conv = true;
    }
    if (entry.group) |g| {
        try ssmPatchGroupRow(s, g, entry.group_row, entry.group_layer, entry.conv_state, entry.ssm_state, entry.aux_state, .{
            .conv = patch_conv,
            .ssm = patch_ssm,
            .aux = patch_aux,
        });
    }
}

pub const SsmMergeKind = packed struct {
    linear: bool = false,
    ple: bool = false,
};

var ssm_member_gen_src: std.atomic.Value(u64) = .init(1);

pub fn nextSsmMemberGen() u64 {
    return ssm_member_gen_src.fetchAdd(1, .monotonic);
}

pub fn ssmBumpMemberGenEntries(entries: []SSMCacheEntry) void {
    const g = nextSsmMemberGen();
    for (entries) |*e| e.member_gen = g;
}

/// A cold write to a slot's entries (prefix-cache reset) must also leave the group,
/// or a repack would resurrect the pre-reset row from the merged buffer.
pub fn ssmDetachFromGroup(entries: []SSMCacheEntry) void {
    for (entries) |*e| {
        e.group = null;
        e.group_row = 0;
        e.group_layer = 0;
    }
    ssmBumpMemberGenEntries(entries);
}

const SsmPatchFields = packed struct {
    conv: bool = false,
    ssm: bool = false,
    aux: bool = false,
};

/// The batched tick's one owner of the merged GDN/conv/PLE state across ticks.
/// A stable group reads the current generation and writes the next; slots hold
/// (group, row, member_gen), never a slice view. Rows leave through
/// `ssmExportRow` (materialized + evaluated) before any generation is freed, and
/// `entries[].member_gen` is the ONE guard: any write outside the group bumps it
/// and `matches()` then refuses the slot. Retirement is MLX refcount: every
/// consumer holds its own handle.
pub const PersistentSsmGroup = struct {
    allocator: std.mem.Allocator = undefined,
    n: usize = 0,
    keys: []usize = &.{},
    gens: []u64 = &.{},
    member_entries: [][]SSMCacheEntry = &.{},
    layers: []SSMCacheEntry = &.{},
    kinds: []SsmMergeKind = &.{},
    live: bool = false,

    pub fn matches(self: *const PersistentSsmGroup, ctxs: []const *ForwardCtx) bool {
        if (!self.live or self.n != ctxs.len) return false;
        for (ctxs, 0..) |c, i| {
            const entries = c.ssm_entries orelse return false;
            if (self.keys[i] != @intFromPtr(entries.ptr)) return false;
            if (entries.len == 0 or self.gens[i] != entries[0].member_gen) return false;
        }
        return true;
    }

    pub fn clear(self: *PersistentSsmGroup) void {
        if (!self.live) return;
        ssmUnbindAll(self);
        for (self.layers) |*m| ssmFreeMergedLayer(m);
        self.allocator.free(self.layers);
        self.allocator.free(self.keys);
        self.allocator.free(self.gens);
        self.allocator.free(self.member_entries);
        self.allocator.free(self.kinds);
        self.layers = &.{};
        self.keys = &.{};
        self.gens = &.{};
        self.member_entries = &.{};
        self.kinds = &.{};
        self.n = 0;
        self.live = false;
    }

    pub fn deinit(self: *PersistentSsmGroup) void {
        self.clear();
    }
};

pub fn ssmRowView(s: mlx.mlx_stream, arr: mlx.mlx_array, i: usize) !mlx.mlx_array {
    const shape = mlx.getShape(arr);
    if (shape.len > 8) return error.SsmRankTooHigh;
    var start: [8]c_int = @splat(0);
    var stop: [8]c_int = @splat(0);
    const strides: [8]c_int = @splat(1);
    start[0] = @intCast(i);
    stop[0] = @intCast(i + 1);
    for (1..shape.len) |d| stop[d] = shape[d];
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, arr, &start, @intCast(shape.len), &stop, @intCast(shape.len), &strides, @intCast(shape.len), s));
    return out;
}

pub fn ssmFreeMergedLayer(m: *SSMCacheEntry) void {
    if (m.conv_state.ctx != null) _ = mlx.mlx_array_free(m.conv_state);
    if (m.ssm_state.ctx != null) _ = mlx.mlx_array_free(m.ssm_state);
    if (m.aux_state.ctx != null) _ = mlx.mlx_array_free(m.aux_state);
    ssmFreeSpecCapture(m);
    ssmFreeFixed(m);
    m.conv_state = .{ .ctx = null };
    m.ssm_state = .{ .ctx = null };
    m.aux_state = .{ .ctx = null };
    m.initialized = false;
}

pub fn ssmUnbindEntries(group: *PersistentSsmGroup, entries: []SSMCacheEntry) void {
    for (entries) |*e| {
        if (e.group == group) e.group = null;
    }
}

pub fn ssmUnbindAll(group: *PersistentSsmGroup) void {
    if (!group.live) return;
    for (group.member_entries) |entries| ssmUnbindEntries(group, entries);
}

pub fn ssmEvalHandles(arrs: []const mlx.mlx_array) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    var count: usize = 0;
    for (arrs) |a| {
        if (a.ctx == null) continue;
        _ = mlx.mlx_vector_array_append_value(vec, a);
        count += 1;
    }
    if (count > 0) try mlx.check(mlx.mlx_eval(vec));
}

fn ssmSliceUpdateRow(s: mlx.mlx_stream, parent: *mlx.mlx_array, row: usize, update: mlx.mlx_array) !void {
    const sh = mlx.getShape(parent.*);
    if (sh.len > 8) return error.SsmRankTooHigh;
    var start: [8]c_int = @splat(0);
    var stop: [8]c_int = @splat(0);
    const strides: [8]c_int = @splat(1);
    start[0] = @intCast(row);
    stop[0] = @intCast(row + 1);
    for (1..sh.len) |d| stop[d] = sh[d];
    var updated = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(updated);
    try mlx.check(mlx.mlx_slice_update(&updated, parent.*, update, &start, sh.len, &stop, sh.len, &strides, sh.len, s));
    _ = mlx.mlx_array_free(parent.*);
    parent.* = updated;
}

fn ssmPatchGroupRow(
    s: mlx.mlx_stream,
    group: *PersistentSsmGroup,
    row: usize,
    layer: usize,
    conv: mlx.mlx_array,
    ssm: mlx.mlx_array,
    aux: mlx.mlx_array,
    fields: SsmPatchFields,
) !void {
    if (!group.live or layer >= group.layers.len) return;
    const m = &group.layers[layer];
    if (fields.conv and conv.ctx != null and m.conv_state.ctx != null) {
        try ssmSliceUpdateRow(s, &m.conv_state, row, conv);
    }
    if (fields.ssm and ssm.ctx != null and m.ssm_state.ctx != null) {
        try ssmSliceUpdateRow(s, &m.ssm_state, row, ssm);
    }
    if (fields.aux and aux.ctx != null and m.aux_state.ctx != null) {
        try ssmSliceUpdateRow(s, &m.aux_state, row, aux);
    }
}

pub fn ssmMaterializeLive(
    s: mlx.mlx_stream,
    src: *const SSMCacheEntry,
    arr: mlx.mlx_array,
) !mlx.mlx_array {
    if (arr.ctx == null) return mlx.mlx_array_new();
    if (src.group) |g| {
        if (g.live) {
            const view = try ssmRowView(s, arr, src.group_row);
            defer _ = mlx.mlx_array_free(view);
            return materializedOwnedCopy(s, view);
        }
    }
    return materializedOwnedCopy(s, arr);
}

pub fn ssmLiveAux(e: *const SSMCacheEntry) mlx.mlx_array {
    if (e.group) |g| {
        if (g.live and e.group_layer < g.layers.len) {
            const a = g.layers[e.group_layer].aux_state;
            if (a.ctx != null) return a;
        }
    }
    return e.aux_state;
}

/// The blocks of a pooled bank a history cut to `keep_rows` still completes.
pub fn keptPooledBlocks(keep_rows: c_int, ratio: c_int) c_int {
    return @divTrunc(keep_rows, ratio);
}

/// Keep the pooled-key rows that are still complete blocks of a key history
/// truncated to `keep_rows` (the block size is implied by the two shapes).
/// Cut the pooled bank to the blocks `keep_rows` completes. `materialize` = a fresh buffer; false = a slice view.
pub fn truncatePooled(pooled: *mlx.mlx_array, keep_rows: c_int, ratio: c_int, s: mlx.mlx_stream, materialize: bool) !void {
    if (pooled.ctx == null) return;
    const ps = mlx.getShape(pooled.*);
    const keep_blocks = keptPooledBlocks(keep_rows, ratio);
    if (keep_blocks >= ps[1]) return;
    if (keep_blocks <= 0) {
        _ = mlx.mlx_array_free(pooled.*);
        pooled.* = .{ .ctx = null };
        return;
    }
    const start = [_]c_int{ 0, 0, 0 };
    const stop = [_]c_int{ ps[0], keep_blocks, ps[2] };
    const strides = [_]c_int{ 1, 1, 1 };
    var view = mlx.mlx_array_new();
    mlx.check(mlx.mlx_slice(&view, pooled.*, &start, 3, &stop, 3, &strides, 3, s)) catch |err| {
        _ = mlx.mlx_array_free(view);
        return err;
    };
    const owned = if (materialize) blk: {
        defer _ = mlx.mlx_array_free(view);
        break :blk try materializedOwnedCopy(s, view);
    } else view;
    _ = mlx.mlx_array_free(pooled.*);
    pooled.* = owned;
}

/// Phase 1 (performance-plan): per-position SSM checkpoint covering ALL hybrid
/// layers in the model. Captures the SSM/conv state after the model has been
/// forwarded over the first `pos` tokens of some prompt. Used by the hot prefix
/// cache to restore mid-sequence SSM state on a multi-turn warm request, so we
/// don't have to cold-prefill the shared prefix every turn.
///
/// A single checkpoint = one `SSMCacheEntrySnapshot` per layer (matching the
/// shape of `ctx.ssm_entries`). Layers whose ssm/conv state is uninitialized
/// at snapshot time hold a null-handle snapshot — `ssmRestore` is null-safe.
///
/// Memory: BF16 GatedDeltaNet state is ~260 KB per layer at typical
/// configurations. A 48-layer 1k-token snapshot stride 128 stores 8
/// checkpoints × 48 layers × 260 KB ≈ 100 MB. Bounded via
/// `HotPrefixCache.max_kv_bytes` (counts toward the same budget as KV).
pub const SSMCheckpoint = struct {
    /// 1-based KV position immediately AFTER forwarding `pos` tokens. The
    /// caller restores the slot's KVCache to exactly this position alongside
    /// the SSM state, so the model behaves as if it had only seen the first
    /// `pos` tokens of the prompt.
    pos: usize,
    /// Per-layer SSM snapshots — same length as `ctx.ssm_entries`. Non-SSM
    /// layers (plain attention) get a null-handle snapshot which is a no-op
    /// in `ssmRestore`.
    layers: []SSMCacheEntrySnapshot,
    /// Nonzero once the state left RAM for SSD (`release`): the bytes it held, which a disk byte
    /// budget still prices. The position stays, so every restore-point list still names it.
    released_bytes: u64 = 0,
    /// Explicit release flag so a 0-byte checkpoint (`release()` on empty/uninitialized layers) is still
    /// recognized as released by `isReleased()` instead of masquerading as a live checkpoint.
    released: bool = false,

    /// Frees the recurrent state, keeping the position.
    pub fn release(self: *SSMCheckpoint) void {
        if (self.isReleased()) return;
        self.released_bytes = ssmCheckpointBytes(self);
        self.released = true;
        for (self.layers) |*l| {
            ssmSnapshotDeinit(l);
            l.conv_state = mlx.mlx_array_new();
            l.ssm_state = mlx.mlx_array_new();
            l.initialized = false;
        }
    }

    pub fn isReleased(self: *const SSMCheckpoint) bool {
        return self.released or self.released_bytes != 0;
    }

    pub fn deinit(self: *SSMCheckpoint, allocator: std.mem.Allocator) void {
        for (self.layers) |*l| ssmSnapshotDeinit(l);
        allocator.free(self.layers);
        self.layers = &[_]SSMCacheEntrySnapshot{};
        self.pos = 0;
        self.released_bytes = 0;
        self.released = false;
    }
};

/// Checkpoint states one request holds in RAM when an SSD tier backs its cache: a write-through prefill
/// holds two (the one before the newest, until its file is written, and the one just captured); a request
/// it cannot serve is thinned to two and holds a third while one is captured. The admission bill and the
/// capture cap both read it.
pub const SSM_RESIDENT_MAX: u32 = 3;

/// Snapshot of every entry in `ssm_entries` at the current point. Caller owns
/// the resulting buffer (free via `SSMCheckpoint.deinit`).
///
/// Unlike the per-decode-step `ssmSnapshot` (PLD rollback — transient, so a
/// cheap refcount-share is right), checkpoints OUTLIVE the request inside the
/// hot prefix cache. The live conv/ssm states are routinely shared-buffer
/// SLICES of much larger parents (the prefill chunk's conv input
/// [B,(k-1)+T,C], the GDN capture sequence), so sharing the handle silently
/// retained the whole parent — the ~3.4x "[hot-cache] resident" under-count
/// on hybrid archs. `materializedOwnedCopy` forces a fresh buffer; the copies
/// are evaluated here, in one batch, so the parents' lifetimes end with the
/// chunk's activation graph instead of with the cache entry.
pub fn captureSsmCheckpoint(
    allocator: std.mem.Allocator,
    ssm_entries: []const SSMCacheEntry,
    pos: usize,
    s: mlx.mlx_stream,
) !SSMCheckpoint {
    const owned = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned) |w| w.end();
    const layers = try allocator.alloc(SSMCacheEntrySnapshot, ssm_entries.len);
    var built: usize = 0;
    errdefer {
        for (layers[0..built]) |*l| ssmSnapshotDeinit(l);
        allocator.free(layers);
    }
    for (ssm_entries, 0..) |*src, i| {
        var out: SSMCacheEntrySnapshot = .{
            .conv_state = mlx.mlx_array_new(),
            .ssm_state = mlx.mlx_array_new(),
            .initialized = src.initialized,
        };
        errdefer ssmSnapshotDeinit(&out);
        // Per-field null guards mirror `ssmSnapshot` — either state may
        // legitimately be null.
        const live_conv = if (src.group) |g| (if (g.live and src.group_layer < g.layers.len) g.layers[src.group_layer].conv_state else src.conv_state) else src.conv_state;
        const live_ssm = if (src.group) |g| (if (g.live and src.group_layer < g.layers.len) g.layers[src.group_layer].ssm_state else src.ssm_state) else src.ssm_state;
        const live_ple = ssmLiveAux(src);
        if (live_conv.ctx != null) {
            const c = try ssmMaterializeLive(s, src, live_conv);
            _ = mlx.mlx_array_free(out.conv_state);
            out.conv_state = c;
        }
        if (live_ssm.ctx != null) {
            const c = try ssmMaterializeLive(s, src, live_ssm);
            _ = mlx.mlx_array_free(out.ssm_state);
            out.ssm_state = c;
        }
        // PLE conv window (O(1), rides a GDN layer) is per-position state and
        // belongs in every checkpoint. QSA indexer history (aux && !conv) is
        // a prefix of one buffer — copying it at every stride is what OOM'd
        // a 400k prefill while auto-context advertised 700k–1M. One copy is
        // attached to the latest checkpoint after prefill.
        const grouped_ple = src.group != null and src.group.?.live and src.group_layer < src.group.?.layers.len and src.group.?.layers[src.group_layer].aux_state.ctx != null;
        if (grouped_ple or (src.aux_state.ctx != null and !ssmAuxIsQsaHistory(src))) {
            out.aux_state = try ssmMaterializeLive(s, src, live_ple);
        }
        out.qsa_ratio = src.qsa_ratio;
        if (!grouped_ple and ssmAuxIsQsaHistory(src)) {
            out.qsa_rows = @intCast(pos);
            if (src.aux_state.ctx != null) {
                out.aux_state = try qsaLeftoverAt(src.aux_state, qsaHistoryRows(src), @intCast(pos), src.qsa_ratio, s);
            }
        }
        out.ple_prev = src.ple_prev;
        out.ple_prev_valid = src.ple_prev_valid;
        layers[i] = out;
        built = i + 1;
    }
    // Materialize all copies in one batch so the parent buffers can be
    // released with the prefill chunk's graph. Without this eval the lazy
    // copy node itself keeps the parent alive.
    {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        var count: usize = 0;
        for (layers) |*l| {
            inline for (.{ l.conv_state, l.ssm_state, l.aux_state, l.qsa_pooled }) |arr| {
                if (arr.ctx != null) {
                    _ = mlx.mlx_vector_array_append_value(vec, arr);
                    count += 1;
                }
            }
        }
        if (count > 0) try mlx.check(mlx.mlx_eval(vec));
    }
    return .{ .pos = pos, .layers = layers };
}

/// A finishing slot's own state as a checkpoint at `pos`, MOVED out of `ssm_entries`: each array is re-materialized
/// with its live handle already dropped, so MLX donates a tight buffer instead of copying it, and a view of a larger
/// parent (a verify's capture) gets a tight copy and lets the parent go. The QSA history stays live for
/// `handoffQsaHistoryToLatest`. The entries hold no recurrent state afterwards. Not for a batched group's member.
pub fn handOverSsmCheckpoint(
    allocator: std.mem.Allocator,
    ssm_entries: []SSMCacheEntry,
    pos: usize,
    s: mlx.mlx_stream,
) !SSMCheckpoint {
    const owned = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned) |w| w.end();
    const layers = try allocator.alloc(SSMCacheEntrySnapshot, ssm_entries.len);
    var built: usize = 0;
    errdefer {
        for (layers[0..built]) |*l| ssmSnapshotDeinit(l);
        allocator.free(layers);
    }
    for (ssm_entries, 0..) |*src, i| {
        std.debug.assert(src.group == null or !src.group.?.live);
        var out: SSMCacheEntrySnapshot = .{
            .conv_state = mlx.mlx_array_new(),
            .ssm_state = mlx.mlx_array_new(),
            .initialized = src.initialized,
            .qsa_ratio = src.qsa_ratio,
            .ple_prev = src.ple_prev,
            .ple_prev_valid = src.ple_prev_valid,
        };
        errdefer ssmSnapshotDeinit(&out);
        // Read before the conv window leaves: an entry without one reads as a QSA layer.
        const qsa = ssmAuxIsQsaHistory(src);
        try moveTight(s, &src.conv_state, &out.conv_state);
        try moveTight(s, &src.ssm_state, &out.ssm_state);
        if (qsa) {
            out.qsa_rows = @intCast(pos);
            if (src.aux_state.ctx != null) {
                out.aux_state = try qsaLeftoverAt(src.aux_state, qsaHistoryRows(src), @intCast(pos), src.qsa_ratio, s);
            }
        } else {
            try moveTight(s, &src.aux_state, &out.aux_state);
        }
        src.initialized = false;
        layers[i] = out;
        built = i + 1;
    }
    {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        var count: usize = 0;
        for (layers) |*l| {
            inline for (.{ l.conv_state, l.ssm_state, l.aux_state }) |arr| {
                if (arr.ctx != null) {
                    _ = mlx.mlx_vector_array_append_value(vec, arr);
                    count += 1;
                }
            }
        }
        if (count > 0) try mlx.check(mlx.mlx_eval(vec));
    }
    return .{ .pos = pos, .layers = layers };
}

fn moveTight(s: mlx.mlx_stream, live: *mlx.mlx_array, dst: *mlx.mlx_array) !void {
    if (live.ctx == null) return;
    const owned = try materializedOwnedCopy(s, live.*);
    _ = mlx.mlx_array_free(live.*);
    live.* = .{ .ctx = null };
    if (dst.ctx != null) _ = mlx.mlx_array_free(dst.*);
    dst.* = owned;
}

/// `settle` evaluates the copy so it lets go of a prefill chunk; a verify's few rows stay
/// lazy and ride one dispatch with the lm_head and the accept read.
pub fn capturePrefillHidden(s: mlx.mlx_stream, dest: *mlx.mlx_array, src: mlx.mlx_array, settle: bool) !void {
    const owned = try materializedOwnedCopy(s, src);
    defer _ = mlx.mlx_array_free(owned);
    if (settle) try mlx.check(mlx.mlx_array_eval(owned));
    _ = mlx.mlx_array_set(dest, owned);
}

pub fn capturePrefillHiddenLast(s: mlx.mlx_stream, dest: *mlx.mlx_array, src: mlx.mlx_array, settle: bool) !void {
    const sh = mlx.getShape(src);
    const last = sh[1] - 1;
    var sliced = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sliced);
    try mlx.check(mlx.mlx_slice(&sliced, src, &[_]c_int{ 0, last, 0 }, 3, &[_]c_int{ sh[0], sh[1], sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    try capturePrefillHidden(s, dest, sliced, settle);
}

/// Test seams (inference thread only): the copy/eval counters let the retention and cadence tests see what the loop did.
pub var compact_conv_state_override: ?bool = null;
pub var compact_conv_state_copy_count: u64 = 0;
pub var cadence_conv_eval_count: u64 = 0;

pub fn compactConvStateEnabled() bool {
    return compact_conv_state_override orelse true;
}

/// A second owner for `cp`'s state: fresh handles and a fresh layer slice,
/// refcount-SHARING every underlying buffer (`mlx_array_set`, the same idiom
/// `ssmSnapshot` and `KVCache.snapshot` use). Both checkpoints then free
/// independently and the DATA outlives whichever dies first.
///
/// This is what makes checkpoint inheritance cheap enough to be unconditional:
/// a commit built on a restored prefix carries the donor entry's checkpoints
/// without re-copying multi-GB of GDN state, and evicting the donor later
/// frees nothing the inheritor still needs. `captureSsmCheckpoint` must
/// MATERIALIZE (its sources are slices of a live prefill graph); a checkpoint
/// is already materialized, so sharing it aliases nothing transient.
pub fn shareSsmCheckpoint(allocator: std.mem.Allocator, cp: *const SSMCheckpoint) !SSMCheckpoint {
    const layers = try allocator.alloc(SSMCacheEntrySnapshot, cp.layers.len);
    var built: usize = 0;
    errdefer {
        for (layers[0..built]) |*l| ssmSnapshotDeinit(l);
        allocator.free(layers);
    }
    for (cp.layers, 0..) |*src, i| {
        var out: SSMCacheEntrySnapshot = .{
            .conv_state = mlx.mlx_array_new(),
            .ssm_state = mlx.mlx_array_new(),
            .initialized = src.initialized,
        };
        // Per-field null guards: mlx_array_set on a null source aborts the
        // process via mlx-c's default error handler (see `ssmSnapshot`).
        if (src.conv_state.ctx != null) _ = mlx.mlx_array_set(&out.conv_state, src.conv_state);
        if (src.ssm_state.ctx != null) _ = mlx.mlx_array_set(&out.ssm_state, src.ssm_state);
        if (src.aux_state.ctx != null) {
            out.aux_state = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(&out.aux_state, src.aux_state);
        }
        if (src.qsa_pooled.ctx != null) {
            out.qsa_pooled = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(&out.qsa_pooled, src.qsa_pooled);
        }
        out.qsa_ratio = src.qsa_ratio;
        out.qsa_rows = src.qsa_rows;
        out.ple_prev = src.ple_prev;
        out.ple_prev_valid = src.ple_prev_valid;
        layers[i] = out;
        built = i + 1;
    }
    return .{ .pos = cp.pos, .layers = layers, .released_bytes = cp.released_bytes, .released = cp.released };
}

/// Restore every layer of `ssm_entries` from `cp`. Mirrors the per-layer
/// `ssmRestore` pattern — null-safe on either side.
pub fn restoreSsmCheckpoint(
    ssm_entries: []SSMCacheEntry,
    cp: *const SSMCheckpoint,
    s: mlx.mlx_stream,
) !void {
    if (ssm_entries.len != cp.layers.len) return error.SsmCheckpointLayerMismatch;
    for (ssm_entries, cp.layers) |*dst, *src| {
        try ssmRestore(dst, src, s);
    }
}

/// Total bytes held by an SSM checkpoint (sum of conv_state + ssm_state across
/// all layers). Used for hot-cache memory budgeting alongside `KVCacheSnapshot`
/// bytes.
pub fn ssmCheckpointBytes(cp: *const SSMCheckpoint) u64 {
    var total: u64 = 0;
    for (cp.layers) |l| {
        inline for (.{ l.conv_state, l.ssm_state, l.aux_state, l.qsa_pooled }) |arr| {
            if (arr.ctx != null) total += @as(u64, mlx.mlx_array_size(arr)) * @as(u64, mlx.mlx_array_itemsize(arr));
        }
    }
    return total;
}

pub const ThinPolicy = prefix_policy.ThinPolicy;
pub const spanPreservingDropIndex = prefix_policy.spanPreservingDropIndex;
pub const positionDropIndex = prefix_policy.positionDropIndex;
pub const positionDropIndexUsize = prefix_policy.positionDropIndexUsize;

/// `spanPreservingDropIndex` over a checkpoint list.
pub fn ssmCheckpointDropIndex(cps: []const SSMCheckpoint, policy: ThinPolicy, protect: ?usize) usize {
    return prefix_policy.checkpointDropIndex(SSMCheckpoint, cps, policy, protect);
}

test "splitSpecCaptures: spec_ple_input row view is the rollback shape" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    const N: c_int = 2;
    const state_len: c_int = 3;
    const verify_len: c_int = 4;
    const width: c_int = 5;
    var merged: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    defer ssmFreeSpecCapture(&merged);
    const n: f64 = @floatFromInt(N * (state_len + verify_len) * width);
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_arange(&flat, 0.0, n, 1.0, .float32, s));
    const shape = [_]c_int{ N, state_len + verify_len, width };
    merged.spec_ple_input = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&merged.spec_ple_input, flat, &shape, 3, s));

    var slots: [2]SSMCacheEntry = .{
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true },
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true },
    };
    defer for (&slots) |*e| {
        ssmFreeSpecCapture(e);
        if (e.aux_state.ctx != null) _ = mlx.mlx_array_free(e.aux_state);
    };
    try splitSpecCaptures(s, &merged, &slots[0], 0);
    try splitSpecCaptures(s, &merged, &slots[1], 1);
    for (&slots, 0..) |*e, i| {
        try t.expect(e.spec_ple_input.ctx != null);
        const sh = mlx.getShape(e.spec_ple_input);
        try t.expectEqual(@as(c_int, 1), sh[0]);
        try t.expectEqual(state_len + verify_len, sh[1]);
        try t.expectEqual(width, sh[2]);
        e.spec_ple_len = @intCast(state_len + verify_len);
        const accepted: u32 = if (i == 0) 1 else 0;
        try ssmRollbackFromCapture(e, accepted, @intCast(verify_len), s);
        try t.expect(e.aux_state.ctx != null);
        const ash = mlx.getShape(e.aux_state);
        try t.expectEqual(@as(c_int, 1), ash[0]);
        try t.expectEqual(state_len, ash[1]);
        try t.expectEqual(width, ash[2]);
    }
}

test "materializedOwnedCopy: -0.0 survives bit-for-bit" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const data = [_]f32{ -0.0, 0.0, 1.5, -2.5 };
    const x = mlx.mlx_array_new_data(@ptrCast(&data), &[_]c_int{4}, 1, .float32);
    defer _ = mlx.mlx_array_free(x);
    const out = try materializedOwnedCopy(s, x);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    const got = mlx.mlx_array_data_float32(out) orelse return error.NoData;
    try testing.expect(std.math.signbit(got[0]));
    try testing.expect(!std.math.signbit(got[1]));
    try testing.expectEqual(@as(f32, 1.5), got[2]);
    try testing.expectEqual(@as(f32, -2.5), got[3]);
}

test "SSMCacheEntry snapshot/restore round-trip preserves arrays" {
    const s = mlx.gpuStream();
    var entry: SSMCacheEntry = .{
        .conv_state = mlx.mlx_array_new(),
        .ssm_state = mlx.mlx_array_new(),
        .initialized = false,
    };
    defer {
        _ = mlx.mlx_array_free(entry.conv_state);
        _ = mlx.mlx_array_free(entry.ssm_state);
    }

    // Populate with arbitrary state.
    const conv_shape = [_]c_int{ 1, 3, 4 };
    _ = mlx.mlx_array_free(entry.conv_state);
    entry.conv_state = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&entry.conv_state, &conv_shape, 3, .float32, s));

    const ssm_shape = [_]c_int{ 1, 2, 8, 4 };
    _ = mlx.mlx_array_free(entry.ssm_state);
    entry.ssm_state = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&entry.ssm_state, &ssm_shape, 4, .float32, s));
    entry.initialized = true;

    var snap = ssmSnapshot(&entry, s);
    defer ssmSnapshotDeinit(&snap);

    // Mutate: replace ssm_state with a different shape.
    _ = mlx.mlx_array_free(entry.ssm_state);
    entry.ssm_state = mlx.mlx_array_new();
    const new_shape = [_]c_int{ 1, 1, 1, 1 };
    try mlx.check(mlx.mlx_zeros(&entry.ssm_state, &new_shape, 4, .float32, s));

    try ssmRestore(&entry, &snap, s);
    try testing.expect(entry.initialized);
    const restored_shape = mlx.getShape(entry.ssm_state);
    try testing.expectEqual(@as(c_int, 1), restored_shape[0]);
    try testing.expectEqual(@as(c_int, 2), restored_shape[1]);
    try testing.expectEqual(@as(c_int, 8), restored_shape[2]);
    try testing.expectEqual(@as(c_int, 4), restored_shape[3]);
}

test "captureSsmCheckpoint materializes state copies (parent-buffer retention class)" {
    // Hot-cache SSM checkpoints used to refcount-share the live conv/ssm
    // state handles. Those are routinely SLICES of much larger parent buffers
    // (e.g. the prefill chunk's conv input [B,(k-1)+T,C]), so a committed
    // entry silently retained the whole parent — the measured ~3.4x
    // "[hot-cache] resident" under-count on hybrid archs. Capture must
    // materialize an OWNED copy: the checkpoint's data pointer may not alias
    // the parent's buffer, and ssmCheckpointBytes must equal true retention.
    const s = mlx.gpuStream();

    // Parent buffer: [1, 1024, 8] f32, 32 KB.
    var parent = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(parent);
    {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_arange(&flat, 0.0, 8192.0, 1.0, .float32, s));
        const shape = [_]c_int{ 1, 1024, 8 };
        try mlx.check(mlx.mlx_reshape(&parent, flat, &shape, 3, s));
        _ = mlx.mlx_array_eval(parent);
    }

    // conv_state := parent[:, 1021:1024, :] — after eval this is a
    // shared-buffer view into `parent` (MLX slice keeps the parent alive).
    var entry: SSMCacheEntry = .{
        .conv_state = mlx.mlx_array_new(),
        .ssm_state = mlx.mlx_array_new(),
        .initialized = true,
    };
    defer {
        _ = mlx.mlx_array_free(entry.conv_state);
        _ = mlx.mlx_array_free(entry.ssm_state);
    }
    {
        const st = [_]c_int{ 0, 1021, 0 };
        const sp = [_]c_int{ 1, 1024, 8 };
        const sd = [_]c_int{ 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&entry.conv_state, parent, &st, 3, &sp, 3, &sd, 3, s));
        _ = mlx.mlx_array_eval(entry.conv_state);
    }

    var entries = [_]SSMCacheEntry{entry};
    var cp = try captureSsmCheckpoint(testing.allocator, &entries, 3, s);
    defer cp.deinit(testing.allocator);

    // The checkpoint's conv_state must live in its own buffer, outside the
    // parent's data range.
    _ = mlx.mlx_array_eval(cp.layers[0].conv_state);
    const parent_ptr = mlx.mlx_array_data_float32(parent).?;
    const parent_bytes = @as(u64, mlx.mlx_array_size(parent)) * @as(u64, mlx.mlx_array_itemsize(parent));
    const cp_ptr = mlx.mlx_array_data_float32(cp.layers[0].conv_state).?;
    const p0 = @intFromPtr(parent_ptr);
    const p1 = p0 + parent_bytes;
    const c0 = @intFromPtr(cp_ptr);
    try testing.expect(c0 < p0 or c0 >= p1);

    // Values must survive the copy: parent row 1021 starts at 1021*8.
    try testing.expectEqual(@as(f32, 1021.0 * 8.0), cp_ptr[0]);
    try testing.expectEqual(@as(f32, 1021.0 * 8.0 + 23.0), cp_ptr[23]);

    // Accounting matches true retention: 3*8 f32 elements, nothing more.
    try testing.expectEqual(@as(u64, 3 * 8 * 4), ssmCheckpointBytes(&cp));
}

test "handOverSsmCheckpoint moves a tight live state without a copy, gives a view its own buffer, and leaves the QSA history live" {
    try test_note.needArchs(&.{"qwen4"});
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const a = testing.allocator;
    const f32Array = struct {
        fn make(n: f64, shape: []const c_int, st: mlx.mlx_stream) !mlx.mlx_array {
            var flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(flat);
            try mlx.check(mlx.mlx_arange(&flat, 0.0, n, 1.0, .float32, st));
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_reshape(&out, flat, shape.ptr, shape.len, st));
            try mlx.check(mlx.mlx_array_eval(out));
            return out;
        }
    }.make;

    // GDN layer: a tight recurrent state and a conv window that is a view of a larger parent (a verify's conv input).
    const parent = try f32Array(1024 * 8, &.{ 1, 1024, 8 }, s);
    defer _ = mlx.mlx_array_free(parent);
    var gdn: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = try f32Array(4096, &.{ 1, 4, 32, 32 }, s), .initialized = true };
    try mlx.check(mlx.mlx_slice(&gdn.conv_state, parent, &[_]c_int{ 0, 1021, 0 }, 3, &[_]c_int{ 1, 1024, 8 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    try mlx.check(mlx.mlx_array_eval(gdn.conv_state));
    gdn.aux_state = try f32Array(6 * 16, &.{ 1, 6, 16 }, s);
    const ssm_ptr = @intFromPtr(mlx.mlx_array_data_float32(gdn.ssm_state).?);

    // QSA layer: the history stays with the slot; the checkpoint gets the leftover rows at its position.
    const ratio: c_int = 4;
    var qsa: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true, .qsa_ratio = ratio };
    qsa.aux_state = try f32Array(10 * 8, &.{ 1, 10, 8 }, s);
    qsa.qsa_hist_rows = 10;
    var entries = [_]SSMCacheEntry{ gdn, qsa };
    defer for (&entries) |*e| {
        _ = mlx.mlx_array_free(e.conv_state);
        _ = mlx.mlx_array_free(e.ssm_state);
        ssmFreeQsaState(e);
    };
    var reference = try captureSsmCheckpoint(a, &entries, 10, s);
    defer reference.deinit(a);
    // The capture's command buffer holds the live state until it completes; a move donates only a buffer the live
    // handle alone owns, so the hand-over waits for it.
    try mlx.check(mlx.mlx_synchronize(s));

    var cp = try handOverSsmCheckpoint(a, &entries, 10, s);
    defer cp.deinit(a);
    try testing.expectEqual(@as(usize, 10), cp.pos);
    // The tight state is the same buffer: nothing was copied.
    try testing.expectEqual(ssm_ptr, @intFromPtr(mlx.mlx_array_data_float32(cp.layers[0].ssm_state).?));
    // The view got its own buffer, outside the parent's.
    const p0 = @intFromPtr(mlx.mlx_array_data_float32(parent).?);
    const c0 = @intFromPtr(mlx.mlx_array_data_float32(cp.layers[0].conv_state).?);
    try testing.expect(c0 < p0 or c0 >= p0 + 1024 * 8 * 4);
    // The slot keeps no recurrent state, and keeps its QSA history.
    try testing.expect(entries[0].ssm_state.ctx == null and entries[0].conv_state.ctx == null and entries[0].aux_state.ctx == null);
    try testing.expect(entries[1].aux_state.ctx != null);
    // Same state and the same bytes as a capture at that position.
    try testing.expectEqual(ssmCheckpointBytes(&reference), ssmCheckpointBytes(&cp));
    for (cp.layers, reference.layers) |*got, *want| {
        try testing.expectEqual(want.qsa_rows, got.qsa_rows);
        inline for (.{ "conv_state", "ssm_state", "aux_state" }) |field| {
            const x = @field(got, field);
            const y = @field(want, field);
            try testing.expectEqual(x.ctx == null, y.ctx == null);
            if (x.ctx != null) {
                var same = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(same);
                try mlx.check(mlx.mlx_array_equal(&same, x, y, false, s));
                try mlx.check(mlx.mlx_array_eval(same));
                var yes = false;
                try mlx.check(mlx.mlx_array_item_bool(&yes, same));
                try testing.expect(yes);
            }
        }
    }
}

test "two-chunk prefill capture drops the chunk parent after the boundary eval" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const rows: c_int = 2048;
    const dim: c_int = 2048;
    const keep: c_int = 8;
    const parent_bytes: usize = @as(usize, @intCast(rows)) * @as(usize, @intCast(dim)) * 2;

    _ = mlx.mlx_synchronize(s);
    _ = mlx.mlx_clear_cache();
    var baseline: usize = 0;
    _ = mlx.mlx_get_active_memory(&baseline);

    var kept0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kept0);
    var kept1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kept1);
    const kept = [_]*mlx.mlx_array{ &kept0, &kept1 };

    var chunk: usize = 0;
    while (chunk < 2) : (chunk += 1) {
        var parent = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&parent, &[_]c_int{ 1, rows, dim }, 3, .float16, s));
        try mlx.check(mlx.mlx_array_eval(parent));
        var view = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&view, parent, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, keep, dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        try capturePrefillHidden(s, kept[chunk], view, true);
        var dummy = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dummy);
        try mlx.check(mlx.mlx_zeros(&dummy, &[_]c_int{1}, 1, .float16, s));
        try mlx.check(mlx.mlx_array_eval(dummy));
        _ = mlx.mlx_array_free(view);
        _ = mlx.mlx_array_free(parent);
        _ = mlx.mlx_synchronize(s);
        _ = mlx.mlx_clear_cache();
    }

    var after: usize = 0;
    _ = mlx.mlx_get_active_memory(&after);
    const delta = after -| baseline;
    try t.expect(delta < parent_bytes);
}

test "hidden capture: a verify's stays lazy for its one dispatch, a prefill chunk's is settled" {
    const s = mlx.gpuStream();
    const data = [_]f32{ 1, -2, 3, -4, 5, -6 };
    const shape = [_]c_int{ 1, 3, 2 };
    const base = mlx.mlx_array_new_data(&data, &shape, 3, .float32);
    defer _ = mlx.mlx_array_free(base);
    for ([_]bool{ false, true }) |settle| for ([_]bool{ false, true }) |last| {
        var src = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(src);
        try mlx.check(mlx.mlx_add(&src, base, base, s));
        var dest = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dest);
        if (last) try capturePrefillHiddenLast(s, &dest, src, settle) else try capturePrefillHidden(s, &dest, src, settle);
        var available = false;
        try mlx.check(mlx._mlx_array_is_available(&available, dest));
        try testing.expectEqual(settle, available);
        const got = try qwen4ReadF32(testing.allocator, dest, s);
        defer testing.allocator.free(got);
        const want: []const f32 = if (last) &.{ 10, -12 } else &.{ 2, -4, 6, -8, 10, -12 };
        try testing.expectEqualSlices(f32, want, got);
    };
}

test "a QSA pooled bank and score bank append in place at a reservation off MLX's page grid when MLX's pool holds buffers two pages past them" {
    try test_note.needArchs(&.{"qwen4"});
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    // Flash-Next's indexer: 128-wide BF16 pooled rows (256 B) on axis 1, FP32 score columns (512 B) on axis 3. A
    // 5,096-token reservation at ratio 4 is 1,274 blocks: 19.9 and 39.8 pages, a free buffer a page past either is theirs.
    const reserve: usize = 1274;
    const cases = [_]struct { shape: [4]c_int, axis: usize, dtype: mlx.mlx_dtype, pages: c_int }{
        .{ .shape = .{ 1, 0, 128, 0 }, .axis = 1, .dtype = .bfloat16, .pages = 21 },
        .{ .shape = .{ 1, 1, 128, 0 }, .axis = 3, .dtype = .float32, .pages = 41 },
    };
    for (cases) |c| {
        const nd: usize = if (c.axis == 1) 3 else 4;
        var chunks: [2]mlx.mlx_array = undefined;
        for (&chunks, [_]c_int{ 512, 1 }) |*chunk, n| {
            var shape = c.shape;
            shape[c.axis] = n;
            chunk.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(chunk, &shape, nd, c.dtype, s));
            try mlx.check(mlx.mlx_array_eval(chunk.*));
        }
        defer for (chunks) |chunk| {
            _ = mlx.mlx_array_free(chunk);
        };
        try test_support.seedMlxPool(s, c.pages * 16384, 64);
        var buf: mlx_pages.InPlace = .none;
        var view: mlx.mlx_array = .{ .ctx = null };
        defer buf.deinit();
        defer _ = mlx.mlx_array_free(view);
        var count: c_int = 0;
        var first: ?[*]const u8 = null;
        for (0..4) |step| {
            try capBufAppend(s, &buf, &view, &count, chunks[@min(step, 1)], c.axis, .{ .reserve = reserve * 4, .end = reserve * 4 }, 4);
            try mlx.check(mlx.mlx_array_eval(buf.array));
            try mlx.check(mlx.mlx_synchronize(s));
            if (step == 0) first = mlx.mlx_array_data_uint8(buf.array) else try testing.expectEqual(first, mlx.mlx_array_data_uint8(buf.array));
        }
    }
}

test "a QSA pooled bank re-seeded at a reservation off MLX's page grid appends in place when MLX's pool holds buffers two pages past it" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    // A restore re-seeds the bank's 512 blocks at the 1,274-block reservation (`seedCapBuf`), 19.9 pages of 256 B
    // rows, and appends in the same graph (`qsaAppendPooled`).
    var held = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(held);
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    try mlx.check(mlx.mlx_ones(&held, &[_]c_int{ 1, 512, 128 }, 3, .bfloat16, s));
    try mlx.check(mlx.mlx_ones(&row, &[_]c_int{ 1, 1, 128 }, 3, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(held));
    try mlx.check(mlx.mlx_array_eval(row));
    try test_support.seedMlxPool(s, 21 * 16384, 64);
    var buf = try seedCapBuf(s, held, 1, 1274);
    defer buf.deinit();
    var view: mlx.mlx_array = .{ .ctx = null };
    defer _ = mlx.mlx_array_free(view);
    var count: c_int = 512;
    var first: ?[*]const u8 = null;
    for (0..4) |step| {
        try capBufAppend(s, &buf, &view, &count, row, 1, .{ .reserve = 1274 * 4, .end = 1274 * 4 }, 4);
        try mlx.check(mlx.mlx_array_eval(buf.array));
        try mlx.check(mlx.mlx_synchronize(s));
        if (step == 0) first = mlx.mlx_array_data_uint8(buf.array) else try testing.expectEqual(first, mlx.mlx_array_data_uint8(buf.array));
    }
}

test "a short Flash-Next request's QSA pooled bank holds no more tokens' blocks than its bill's history rows" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const bills = @import("bills.zig");
    const cfg = @import("bills_fixtures_test.zig").qwen4ExpOomConfig();
    const ctx = bills.getEffectiveContextLength(&cfg);
    // A cold 300-token prompt in one chunk (no reservation), one reply token: 75 blocks of 128-wide BF16 keys, grown as
    // the engine bounds the request (`reserveQsaHistoryWithHead`).
    const seq: c_int = 300;
    var chunk = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(chunk);
    try mlx.check(mlx.mlx_ones(&chunk, &[_]c_int{ 1, @divTrunc(seq, 4), 128 }, 3, .bfloat16, s));
    var buf: mlx_pages.InPlace = .none;
    var view: mlx.mlx_array = .{ .ctx = null };
    defer buf.deinit();
    defer _ = mlx.mlx_array_free(view);
    var count: c_int = 0;
    try capBufAppend(s, &buf, &view, &count, chunk, 1, .{ .end = @intCast(seq + 1) }, 4);
    const blocks: u64 = @intCast(mlx.getShape(buf.array)[1]);
    const state_rows = @max(bills.cacheCapacityTokens(&cfg, @intCast(seq), 1, 2048, ctx, 0, null), @as(u64, @intCast(seq)));
    try testing.expect(blocks * 4 <= state_rows);
}

test "a seedCapBuf copy with no reservation, resliced below its rows, appends in place when MLX's pool holds buffers a page past it" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    // 1,100 pooled rows of 256 B: 17.2 pages, malloc'd as 18; a free 19-page buffer is theirs.
    var held = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(held);
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    try mlx.check(mlx.mlx_ones(&held, &[_]c_int{ 1, 1100, 128 }, 3, .bfloat16, s));
    try mlx.check(mlx.mlx_ones(&row, &[_]c_int{ 1, 1, 128 }, 3, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(held));
    try mlx.check(mlx.mlx_array_eval(row));
    try test_support.seedMlxPool(s, 19 * 16384, 32);
    // No reservation (reserve <= held): the history's own rows.
    var buf = try seedCapBuf(s, held, 1, 0);
    defer buf.deinit();
    try mlx.check(mlx.mlx_array_eval(buf.array));
    var view: mlx.mlx_array = .{ .ctx = null };
    defer _ = mlx.mlx_array_free(view);
    // A clamp (`qsaResliceToKeep`) republishes fewer rows over the same buffer.
    var count: c_int = 1070;
    var first: ?[*]const u8 = null;
    var moved: usize = 0;
    for (0..6) |step| {
        // The request ends at its sixth appended row.
        try capBufAppend(s, &buf, &view, &count, row, 1, .{ .end = 1070 + 6 }, 1);
        try mlx.check(mlx.mlx_array_eval(buf.array));
        try mlx.check(mlx.mlx_synchronize(s));
        const p = mlx.mlx_array_data_uint8(buf.array);
        if (step == 0) first = p else if (p != first) moved += 1;
    }
    try testing.expectEqual(@as(usize, 0), moved);
}

test "a capacity buffer an append finds off MLX's page grid is refused, never written in place" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    // 1,100 pooled rows of 256 B are 17.2 pages, with room for the append: the capacity is this buffer's, made elsewhere.
    var made = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&made, &[_]c_int{ 1, 1100, 128 }, 3, .bfloat16, s));
    var buf = mlx_pages.InPlace.adopt(made, .paged);
    defer buf.deinit();
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    try mlx.check(mlx.mlx_ones(&row, &[_]c_int{ 1, 1, 128 }, 3, .bfloat16, s));
    var view: mlx.mlx_array = .{ .ctx = null };
    defer _ = mlx.mlx_array_free(view);
    var count: c_int = 1000;
    try testing.expectError(error.InPlaceBufferOffPageGrid, capBufAppend(s, &buf, &view, &count, row, 1, .{ .end = 1100 }, 1));
}

test "SSMCheckpoint.release marks 0-byte checkpoints as released and shareSsmCheckpoint preserves it" {
    const layers = try testing.allocator.alloc(SSMCacheEntrySnapshot, 1);
    layers[0] = .{ .conv_state = .{}, .ssm_state = .{}, .initialized = false };
    var cp: SSMCheckpoint = .{ .pos = 128, .layers = layers };
    defer cp.deinit(testing.allocator);

    try testing.expect(!cp.isReleased());
    cp.release();
    try testing.expectEqual(@as(u64, 0), cp.released_bytes);
    try testing.expect(cp.isReleased());

    var shared = try shareSsmCheckpoint(testing.allocator, &cp);
    defer shared.deinit(testing.allocator);
    try testing.expect(shared.isReleased());
}

test "ssm_cache writeFixed and storeFixed reject null, bad rank/extents, negative cap, and handle zero-size tensors" {
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var buf: ?mlx.mlx_array = null;
    defer if (buf) |b| {
        _ = mlx.mlx_array_free(b);
    };

    // Null arrays must be refused before any MLX dtype/shape access.
    try testing.expectError(error.TensorShape, writeFixed(&buf, .{ .ctx = null }, &.{ 2, 4 }, cpu));
    try testing.expectError(error.TensorShape, storeFixed(&buf, .{ .ctx = null }, 8, cpu));

    // Rank > 4 must be refused rather than slicing past `start: [4]c_int`.
    const v5_data = [_]f32{1.0};
    const v5 = mlx.mlx_array_new_data(&v5_data, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, .float32);
    defer _ = mlx.mlx_array_free(v5);
    try testing.expectError(error.TensorShape, writeFixed(&buf, v5, &.{ 1, 1, 1, 1, 1 }, cpu));

    // Rank mismatch (`sh.len != full.len`), extent overflow (`d > f`), and negative extents must be refused.
    const v2_data = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const v2 = mlx.mlx_array_new_data(&v2_data, &[_]c_int{ 3, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(v2);
    try testing.expectError(error.TensorShape, writeFixed(&buf, v2, &.{ 3, 2, 1 }, cpu));
    try testing.expectError(error.TensorShape, writeFixed(&buf, v2, &.{ 2, 2 }, cpu));
    try testing.expectError(error.TensorShape, writeFixed(&buf, v2, &.{ -1, 2 }, cpu));
    try testing.expectError(error.TensorShape, storeFixed(&buf, v2, -1, cpu));

    // Zero-size tensor allocates/matches the fixed buffer cleanly without issuing a zero-extent write.
    var z = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z);
    try mlx.check(mlx.mlx_zeros(&z, &[_]c_int{ 0, 2 }, 2, .float32, cpu));
    try writeFixed(&buf, z, &.{ 3, 2 }, cpu);
    try testing.expect(buf != null);

    var sbuf: ?mlx.mlx_array = null;
    defer if (sbuf) |b| {
        _ = mlx.mlx_array_free(b);
    };
    const view = try storeFixed(&sbuf, z, 8, cpu);
    defer _ = mlx.mlx_array_free(view);
    try testing.expect(sbuf != null);
    try testing.expectEqualSlices(c_int, &.{ 8, 1 }, mlx.getShape(sbuf.?));
    try testing.expectEqualSlices(c_int, &.{ 0, 2 }, mlx.getShape(view));

    var sbuf0: ?mlx.mlx_array = null;
    defer if (sbuf0) |b| {
        _ = mlx.mlx_array_free(b);
    };
    const view0 = try storeFixed(&sbuf0, z, 0, cpu);
    defer _ = mlx.mlx_array_free(view0);
    try testing.expect(sbuf0 != null);
    try testing.expectEqualSlices(c_int, &.{ 0, 1 }, mlx.getShape(sbuf0.?));
    try testing.expectEqualSlices(c_int, &.{ 0, 2 }, mlx.getShape(view0));

    var z1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z1);
    try mlx.check(mlx.mlx_zeros(&z1, &[_]c_int{ 0, 1 }, 2, .float32, cpu));
    const view1 = try storeFixed(&sbuf, z1, 8, cpu);
    defer _ = mlx.mlx_array_free(view1);
    try testing.expectEqualSlices(c_int, &.{ 0, 1 }, mlx.getShape(view1));
}

test "ssmEvalHandles returns an error on faulted mlx_eval and ssmSnapshot falls back cleanly" {
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);

    var a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_ones(&a, &[_]c_int{ 1, 2 }, 2, .float32, cpu));

    // Empty / null slices succeed without invoking mlx_eval.
    try ssmEvalHandles(&.{.{ .ctx = null }});

    {
        mlx.fault.arm(1);
        defer mlx.fault.disarm();
        defer mlx.dropLatchedErrorUnless(false);
        try testing.expectError(error.MlxError, ssmEvalHandles(&.{a}));
        try testing.expect(mlx.fault.didFire());
    }

    const own_conv_data = [_]f32{ 42.0, 43.0 };
    const own_ssm_data = [_]f32{ 7.0, 8.0 };
    const grp_conv_data = [_]f32{ 99.0, 100.0 };
    const grp_ssm_data = [_]f32{ 88.0, 89.0 };
    var merged = [_]SSMCacheEntry{.{
        .conv_state = mlx.mlx_array_new_data(&grp_conv_data, &[_]c_int{ 1, 1, 2 }, 3, .float32),
        .ssm_state = mlx.mlx_array_new_data(&grp_ssm_data, &[_]c_int{ 1, 1, 2 }, 3, .float32),
        .initialized = true,
    }};
    defer {
        _ = mlx.mlx_array_free(merged[0].conv_state);
        _ = mlx.mlx_array_free(merged[0].ssm_state);
    }
    var group: PersistentSsmGroup = .{
        .layers = &merged,
        .live = true,
    };
    const src: SSMCacheEntry = .{
        .conv_state = mlx.mlx_array_new_data(&own_conv_data, &[_]c_int{ 1, 1, 2 }, 3, .float32),
        .ssm_state = mlx.mlx_array_new_data(&own_ssm_data, &[_]c_int{ 1, 1, 2 }, 3, .float32),
        .initialized = true,
        .group = &group,
        .group_layer = 0,
        .group_row = 0,
    };
    defer {
        _ = mlx.mlx_array_free(src.conv_state);
        _ = mlx.mlx_array_free(src.ssm_state);
    }

    // Measure the MLX call count of a clean grouped ssmSnapshot; its final call is ssmEvalHandles's mlx_eval.
    var rec: std.ArrayList(u64) = .empty;
    defer rec.deinit(testing.allocator);
    mlx.fault.sites.list = &rec;
    mlx.fault.sites.gpa = testing.allocator;
    mlx.fault.sites.paused = false;
    defer {
        mlx.fault.sites.list = null;
        mlx.fault.sites.paused = false;
    }
    var clean_snap = ssmSnapshot(&src, cpu);
    mlx.fault.sites.list = null;
    defer ssmSnapshotDeinit(&clean_snap);
    try mlx.check(mlx.mlx_array_eval(clean_snap.conv_state));
    const clean_conv = mlx.mlx_array_data_float32(clean_snap.conv_state) orelse return error.Unreadable;
    try testing.expectEqual(@as(f32, 99.0), clean_conv[0]);
    const eval_call: u64 = rec.items.len;
    try testing.expect(eval_call > 0);

    mlx.fault.arm(eval_call);
    var fallback_snap = ssmSnapshot(&src, cpu);
    const fired = mlx.fault.didFire();
    mlx.fault.disarm();
    mlx.dropLatchedErrorUnless(false);
    defer ssmSnapshotDeinit(&fallback_snap);
    try testing.expect(fired);
    try mlx.check(mlx.mlx_array_eval(fallback_snap.conv_state));
    try mlx.check(mlx.mlx_array_eval(fallback_snap.ssm_state));
    const got_conv = mlx.mlx_array_data_float32(fallback_snap.conv_state) orelse return error.Unreadable;
    const got_ssm = mlx.mlx_array_data_float32(fallback_snap.ssm_state) orelse return error.Unreadable;
    try testing.expectEqualSlices(f32, &own_conv_data, got_conv[0..2]);
    try testing.expectEqualSlices(f32, &own_ssm_data, got_ssm[0..2]);

    // Latching fault sweep across every mlx.check in the grouped path: fallback clears the newly latched error.
    var lk: u64 = 1;
    while (lk < 32) : (lk += 1) {
        mlx.armLatchingFaultForTest(lk);
        var latched_snap = ssmSnapshot(&src, cpu);
        const lfired = mlx.latchingFaultFiredForTest();
        mlx.armLatchingFaultForTest(0);
        defer ssmSnapshotDeinit(&latched_snap);
        try testing.expect(!mlx.errorPending());
        if (!lfired) break;
        try mlx.check(mlx.mlx_array_eval(latched_snap.conv_state));
        try mlx.check(mlx.mlx_array_eval(latched_snap.ssm_state));
        const lc = mlx.mlx_array_data_float32(latched_snap.conv_state) orelse return error.Unreadable;
        const ls = mlx.mlx_array_data_float32(latched_snap.ssm_state) orelse return error.Unreadable;
        try testing.expectEqualSlices(f32, &own_conv_data, lc[0..2]);
        try testing.expectEqualSlices(f32, &own_ssm_data, ls[0..2]);
    }
}
