const std = @import("std");
const testing = std.testing;
const mlx = @import("tensor.zig");
const mlx_util = @import("tensor_util.zig");
pub const materializedOwnedCopy = mlx_util.materializedOwnedCopy;
const fixed_ring = @import("tensor/plan/fixed_ring.zig");
const prefix_policy = @import("prefix_policy.zig");
fn expectError(expected: anyerror, actual: anytype) !void {
    if (actual) |_| {
        const Payload = @typeInfo(@TypeOf(actual)).error_union.payload;
        std.debug.print("expected error.{s}, found a {s}\n", .{ @errorName(expected), @typeName(Payload) });
        return error.TestExpectedError;
    } else |err| if (err != expected) {
        std.debug.print("expected error.{s}, found error.{s}\n", .{ @errorName(expected), @errorName(err) });
        return error.TestUnexpectedError;
    }
}
const err_name = @import("err_name.zig");

fn inlineSlotTypeTag(comptime T: type) u64 {
    const raw = @typeName(T);
    const tail = if (std.mem.lastIndexOfScalar(u8, raw, '.')) |dot| raw[dot + 1 ..] else raw;
    var h: u64 = 0xcbf29ce484222325;
    for (tail) |b| {
        h ^= b;
        h *%= 0x100000001b3;
    }
    h ^= @as(u64, @sizeOf(T)) << 16 | @as(u64, @alignOf(T));
    h *%= 0x100000001b3;
    return if (h == 0) 1 else h;
}

/// Inline type-erased storage carried on `SSMCacheEntry` so architecture-owned
/// state (GDN replay records, QSA history accelerators) lives without heap
/// allocation and without `ssm_cache.zig` importing architecture modules.
pub fn InlineSlot(comptime capacity: usize, comptime alignment: usize, comptime VTable: type) type {
    return struct {
        const Self = @This();
        storage: [capacity]u8 align(alignment) = @splat(0),
        vtable: ?*const VTable = null,
        type_tag: u64 = 0,

        pub fn init(self: *Self, comptime T: type, vt: *const VTable) *T {
            comptime {
                std.debug.assert(@sizeOf(T) <= capacity);
                std.debug.assert(@alignOf(T) <= alignment);
            }
            const tag = comptime inlineSlotTypeTag(T);
            if (self.vtable == null) {
                const ptr: *T = @ptrCast(@alignCast(&self.storage));
                ptr.* = .{};
                self.vtable = vt;
                self.type_tag = tag;
                return ptr;
            }
            std.debug.assert(self.vtable == vt or self.type_tag == tag);
            return @ptrCast(@alignCast(&self.storage));
        }

        pub fn get(self: *Self, comptime T: type, vt: *const VTable) ?*T {
            comptime {
                std.debug.assert(@sizeOf(T) <= capacity);
                std.debug.assert(@alignOf(T) <= alignment);
            }
            if (self.vtable == null) return null;
            std.debug.assert(self.vtable == vt or self.type_tag == comptime inlineSlotTypeTag(T));
            return @ptrCast(@alignCast(&self.storage));
        }

        pub fn getConst(self: *const Self, comptime T: type, vt: *const VTable) ?*const T {
            comptime {
                std.debug.assert(@sizeOf(T) <= capacity);
                std.debug.assert(@alignOf(T) <= alignment);
            }
            if (self.vtable == null) return null;
            std.debug.assert(self.vtable == vt or self.type_tag == comptime inlineSlotTypeTag(T));
            return @ptrCast(@alignCast(&self.storage));
        }

        pub fn clear(self: *Self) void {
            self.vtable = null;
            self.type_tag = 0;
            @memset(&self.storage, 0);
        }
    };
}

pub const ReplayDirectDsts = struct {
    ssm_out: ?mlx.mlx_array = null,
    conv_out: ?mlx.mlx_array = null,
};

pub const ReplayIntoResult = struct {
    ssm_state: mlx.mlx_array,
    conv_state: mlx.mlx_array = .{ .ctx = null },
    direct_ssm: bool = false,
    direct_conv: bool = false,
};

pub const ReplayPreStateInfo = struct {
    key: ?usize,
    elems: usize,
    dtype: mlx.mlx_dtype,
};

pub const ReplayVTable = struct {
    held: *const fn (*const anyopaque) bool,
    deinit: *const fn (*anyopaque) void,
    replay_state: *const fn (*const anyopaque, mlx.mlx_array, c_int, mlx.mlx_stream) err_name.Result(mlx.mlx_array),
    pre_state_info: ?*const fn (*const anyopaque) ?ReplayPreStateInfo = null,
    replay_state_into: ?*const fn (*const anyopaque, mlx.mlx_array, c_int, ReplayDirectDsts, mlx.mlx_stream) err_name.Result(ReplayIntoResult) = null,
};

pub const ReplaySlot = struct {
    raw: InlineSlot(128, 8, ReplayVTable) = .{},

    pub fn held(self: *const ReplaySlot) bool {
        const vt = self.raw.vtable orelse return false;
        return vt.held(@ptrCast(&self.raw.storage));
    }

    pub fn deinit(self: *ReplaySlot) void {
        const vt = self.raw.vtable orelse return;
        vt.deinit(@ptrCast(&self.raw.storage));
        self.raw.clear();
    }

    pub fn replayState(self: *const ReplaySlot, conv_input: mlx.mlx_array, rows: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
        const vt = self.raw.vtable orelse return .{ .ctx = null };
        return vt.replay_state(@ptrCast(&self.raw.storage), conv_input, rows, s).unwrap();
    }

    pub fn preStateInfo(self: *const ReplaySlot) ?ReplayPreStateInfo {
        const vt = self.raw.vtable orelse return null;
        const f = vt.pre_state_info orelse return null;
        return f(@ptrCast(&self.raw.storage));
    }

    pub fn hasReplayInto(self: *const ReplaySlot) bool {
        const vt = self.raw.vtable orelse return false;
        return vt.replay_state_into != null;
    }

    pub fn replayStateInto(self: *const ReplaySlot, conv_input: mlx.mlx_array, rows: c_int, dsts: ReplayDirectDsts, s: mlx.mlx_stream) !ReplayIntoResult {
        const vt = self.raw.vtable orelse return .{ .ssm_state = .{ .ctx = null } };
        if (vt.replay_state_into) |f| return f(@ptrCast(&self.raw.storage), conv_input, rows, dsts, s).unwrap();
        return .{ .ssm_state = try vt.replay_state(@ptrCast(&self.raw.storage), conv_input, rows, s).unwrap() };
    }

    pub fn init(self: *ReplaySlot, comptime T: type, vt: *const ReplayVTable) *T {
        return self.raw.init(T, vt);
    }

    pub fn get(self: *ReplaySlot, comptime T: type, vt: *const ReplayVTable) ?*T {
        return self.raw.get(T, vt);
    }

    pub fn getConst(self: *const ReplaySlot, comptime T: type, vt: *const ReplayVTable) ?*const T {
        return self.raw.getConst(T, vt);
    }
};

pub const AuxVTable = struct {
    append_eval: *const fn (*const anyopaque, mlx.mlx_vector_array) void,
    zero_fixed: *const fn (*anyopaque) void,
    free_fixed: *const fn (*anyopaque) void,
    free_state: *const fn (*anyopaque) void,
    free_spec_capture: ?*const fn (*anyopaque) void = null,
    entry_aux_bytes: *const fn (*const SSMCacheEntry) u64,
    key_rows: *const fn (*const anyopaque) c_int,
};

pub const AuxSlot = struct {
    raw: InlineSlot(192, 8, AuxVTable) = .{},

    pub fn used(self: *const AuxSlot) bool {
        return self.raw.vtable != null;
    }

    pub fn keyRows(self: *const AuxSlot) c_int {
        const vt = self.raw.vtable orelse return 0;
        return vt.key_rows(@ptrCast(&self.raw.storage));
    }

    pub fn appendEval(self: *const AuxSlot, vec: mlx.mlx_vector_array) void {
        const vt = self.raw.vtable orelse return;
        vt.append_eval(@ptrCast(&self.raw.storage), vec);
    }

    pub fn freeFixed(self: *AuxSlot) void {
        const vt = self.raw.vtable orelse return;
        vt.free_fixed(@ptrCast(&self.raw.storage));
    }

    pub fn freeState(self: *AuxSlot) void {
        const vt = self.raw.vtable orelse return;
        vt.free_state(@ptrCast(&self.raw.storage));
    }

    pub fn freeSpecCapture(self: *AuxSlot) void {
        const vt = self.raw.vtable orelse return;
        if (vt.free_spec_capture) |f| f(@ptrCast(&self.raw.storage));
    }

    pub fn init(self: *AuxSlot, comptime T: type, vt: *const AuxVTable) *T {
        return self.raw.init(T, vt);
    }

    pub fn get(self: *AuxSlot, comptime T: type, vt: *const AuxVTable) ?*T {
        return self.raw.get(T, vt);
    }

    pub fn getConst(self: *const AuxSlot, comptime T: type, vt: *const AuxVTable) ?*const T {
        return self.raw.getConst(T, vt);
    }
};

/// Optional architecture-owned aux lifecycle hooks passed from `trunk.zig` so
/// `ssm_cache.zig` stays arch-agnostic even for entries whose `aux_ext` slot
/// was not initialized directly (e.g., snapshot/disk restore fixtures).
pub const AuxHooks = struct {
    history_rows: *const fn (*const SSMCacheEntry) c_int,
    is_aux_history: *const fn (*const SSMCacheEntry) bool,
    free_aux_state: *const fn (*SSMCacheEntry) void,
    entry_aux_bytes: *const fn (*const SSMCacheEntry) u64,
    restore_aux: *const fn (*SSMCacheEntry, *const SSMCacheEntrySnapshot) void,
    rollback_aux: *const fn (*SSMCacheEntry, u32, u32, mlx.mlx_stream) err_name.Result(void),
    capture_aux_history: *const fn (*const SSMCacheEntry, usize, mlx.mlx_stream) err_name.Result(mlx.mlx_array),
};

comptime {
    err_name.assertNoRawErrors(ReplayVTable);
    err_name.assertNoRawErrors(AuxHooks);
}

pub const SSMCacheEntry = struct {
    conv_state: mlx.mlx_array, // [B, kernel-1, conv_dim]
    ssm_state: mlx.mlx_array, // [B, Hv, Dv, Dk]
    initialized: bool,
    /// PLD spec-decode capture: per-position SSM states recorded by the GDN
    /// verify forward (`Trunk.spec_capture_ssm`). Shape [T-1, B, Hv, Dv, Dk]
    /// where T = verify length (trimmed: full accept keeps live `ssm_state`).
    /// Lets partial-accept rollback pick the accepted-position state WITHOUT a
    /// re-forward — the verify already ran the (sequential, expensive on a
    /// 48-layer GatedDeltaNet trunk) recurrence, so re-running it for the
    /// accepted prefix is pure waste. Null outside a capturing verify; freed at
    /// the end of every `nextPld` round.
    spec_state_seq: mlx.mlx_array = .{ .ctx = null },
    /// The verify that stored only its final state: what rollback replays the accepted rows from.
    /// Held instead of `spec_state_seq`, never beside it. Arch-owned via `ReplayVTable`.
    spec_replay: ReplaySlot = .{},
    /// PLD spec-decode capture: the conv1d input `[B, (kernel-1)+T, conv_dim]`
    /// of the verify forward, so the accepted-position `conv_state` is just a
    /// slice (no re-forward). Null outside capture.
    spec_conv_input: mlx.mlx_array = .{ .ctx = null },
    /// Per-request aux state beside the recurrent pair: the PLE dilated-conv
    /// window `[B, (K-1)*dilation, hc*hidden]` on the PLE layer, or the raw
    /// arch-owned indexer key history `[B, kv, idx_hd]` on full-attention layers.
    aux_state: mlx.mlx_array = .{ .ctx = null },
    /// PLE: the (ngram_size-1) tokens preceding the next forward.
    ple_prev: [PLE_PREV_MAX]u32 = @splat(0),
    ple_prev_valid: bool = false,
    /// Spec-verify capture for the PLE layer: the dilated-conv input
    /// `[B, state_len + T, hc*hidden]` and the token history (prev ++ ids)
    /// of the verify forward, so a partial accept slices instead of
    /// re-forwarding. Null / 0 outside a capturing verify.
    spec_ple_input: mlx.mlx_array = .{ .ctx = null },
    spec_ple_tokens: [32]u32 = @splat(0),
    spec_ple_len: u32 = 0,
    /// Snapshot/wire pooled aux state and metadata carried across prefix-cache
    /// and SSD checkpoints; live accelerator buffers live in `aux_ext`.
    qsa_pooled: mlx.mlx_array = .{ .ctx = null },
    qsa_ratio: c_int = 4,
    qsa_hist_rows: c_int = 0,
    /// Arch-owned live aux accelerator state (capacity buffers, score bank,
    /// reservations, rollback alternates). Opaque to `ssm_cache.zig`.
    aux_ext: AuxSlot = .{},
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
};

/// The PLE tokens an entry carries before its next forward; the SSD record stores this many.
pub const PLE_PREV_MAX: usize = 8;

pub fn arrayBytes(arr: mlx.mlx_array) u64 {
    if (arr.ctx == null) return 0;
    return @as(u64, mlx.mlx_array_size(arr)) * @as(u64, mlx.mlx_array_itemsize(arr));
}

pub fn kvEntriesBytes(entries: anytype) u64 {
    var total: u64 = 0;
    for (entries) |e| {
        if (!e.initialized or e.shared_view) continue;
        inline for (.{ e.keys.array, e.values.array, e.keys_scales.array, e.keys_biases.array, e.values_scales.array, e.values_biases.array }) |arr| {
            total += arrayBytes(arr);
        }
    }
    return total;
}

/// An entry's state, recurrent and arch-owned aux, for a prefill chunk's one eval. A state left lazy keeps the chunk's
/// graph and the rows it was fed: until the next chunk reads it, or, on an entry no evaluated output reads (the MTP
/// head's, whose prefill outputs are dropped), until the prefill ends.
pub fn appendEvalArrays(vec: mlx.mlx_vector_array, e: *const SSMCacheEntry) void {
    inline for (.{ e.conv_state, e.ssm_state, e.aux_state, e.qsa_pooled }) |arr| {
        if (arr.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, arr);
    }
    e.aux_ext.appendEval(vec);
}

fn freeEntryAuxDefault(e: *SSMCacheEntry) void {
    if (e.aux_state.ctx != null) _ = mlx.mlx_array_free(e.aux_state);
    if (e.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(e.qsa_pooled);
    e.aux_ext.freeState();
    e.aux_state = .{ .ctx = null };
    e.qsa_pooled = .{ .ctx = null };
    e.qsa_hist_rows = 0;
}

/// A live request's recurrent state, the hybrid's counterpart of its KV. Arch-owned aux banks
/// are billed via `hooks` (or `aux_ext`) so capacity buffers are never double-counted with views.
pub fn ssmEntryBytesWith(e: *const SSMCacheEntry, hooks: ?*const AuxHooks) u64 {
    const aux_bytes: u64 = if (hooks) |h|
        h.entry_aux_bytes(e)
    else if (e.aux_ext.raw.vtable) |vt|
        vt.entry_aux_bytes(e)
    else
        arrayBytes(e.aux_state) + arrayBytes(e.qsa_pooled);
    return arrayBytes(e.conv_state) + arrayBytes(e.ssm_state) + aux_bytes;
}

pub fn ssmEntryBytes(e: *const SSMCacheEntry) u64 {
    return ssmEntryBytesWith(e, null);
}

/// SSM snapshot value. Holds clones of conv_state and ssm_state via refcount —
/// the underlying buffer is shared with the source entry, but the snapshot
/// owns its own array handles and frees them on deinit. Used for
/// speculative-decoding rollback (PLD) where we must be able to revert one
/// decode step on a hybrid model.
pub const SSMCacheEntrySnapshot = struct {
    conv_state: mlx.mlx_array,
    ssm_state: mlx.mlx_array,
    initialized: bool,
    /// Per-request aux state beside the recurrent pair (see SSMCacheEntry):
    /// the PLE conv window / arch-owned indexer history, the pooled block keys,
    /// and the PLE token history. Null / invalid on every other arch.
    aux_state: mlx.mlx_array = .{ .ctx = null },
    qsa_pooled: mlx.mlx_array = .{ .ctx = null },
    qsa_ratio: c_int = 4,
    qsa_rows: c_int = 0,
    /// The (ngram_size - 1) tokens preceding this entry.
    ple_prev: [PLE_PREV_MAX]u32 = @splat(0),
    ple_prev_valid: bool = false,
    /// True when `ssmSnapshotWith` failed to materialize/eval a live grouped row
    /// and fell back to private handles (which may be stale relative to the group).
    /// `ssmRestoreWith` refuses stale-fallback snapshots so exact rollback paths
    /// cannot silently install pre-group state (`proof/ssm-gdn/CacheBoundary.lean`: `fallback_witness`).
    grouped_stale_fallback: bool = false,
};

fn materializeGroupedSnapshot(src: *const SSMCacheEntry, s: mlx.mlx_stream, out: *SSMCacheEntrySnapshot) !bool {
    const g = src.group orelse return false;
    if (!g.live or src.group_layer >= g.layers.len) return false;
    const m = g.layers[src.group_layer];
    if (m.conv_state.ctx != null) {
        const c = try ssmMaterializeLive(s, src, m.conv_state);
        _ = mlx.mlx_array_free(out.conv_state);
        out.conv_state = c;
    }
    if (m.ssm_state.ctx != null) {
        const c = try ssmMaterializeLive(s, src, m.ssm_state);
        _ = mlx.mlx_array_free(out.ssm_state);
        out.ssm_state = c;
    }
    if (m.aux_state.ctx != null) {
        const c = try ssmMaterializeLive(s, src, m.aux_state);
        out.aux_state = c;
    } else if (src.aux_state.ctx != null) {
        out.aux_state = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&out.aux_state, src.aux_state));
    }
    try ssmEvalHandles(&.{ out.conv_state, out.ssm_state, out.aux_state });
    return true;
}

/// Exact snapshot: like `ssmSnapshot`, but propagates live grouped-row materialization/eval
/// failures instead of falling back to potentially stale private handles
/// (`proof/ssm-gdn/CacheBoundary.lean`: `fallback_witness`).
pub fn ssmSnapshotExact(src: *const SSMCacheEntry, s: mlx.mlx_stream) !SSMCacheEntrySnapshot {
    return ssmSnapshotExactWith(src, s, null);
}

pub fn ssmSnapshotExactWith(src: *const SSMCacheEntry, s: mlx.mlx_stream, hooks: ?*const AuxHooks) !SSMCacheEntrySnapshot {
    const owned = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned) |w| w.end();
    var out: SSMCacheEntrySnapshot = .{
        .conv_state = mlx.mlx_array_new(),
        .ssm_state = mlx.mlx_array_new(),
        .initialized = src.initialized,
    };
    errdefer ssmSnapshotDeinit(&out);
    const grouped = try materializeGroupedSnapshot(src, s, &out);
    if (!grouped) {
        if (src.conv_state.ctx != null) {
            try mlx.check(mlx.mlx_array_set(&out.conv_state, src.conv_state));
        }
        if (src.ssm_state.ctx != null) {
            try mlx.check(mlx.mlx_array_set(&out.ssm_state, src.ssm_state));
        }
        if (src.aux_state.ctx != null) {
            out.aux_state = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&out.aux_state, src.aux_state));
        }
    }
    if (src.qsa_pooled.ctx != null) {
        out.qsa_pooled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&out.qsa_pooled, src.qsa_pooled));
    }
    out.qsa_ratio = src.qsa_ratio;
    out.qsa_rows = if (hooks) |h| h.history_rows(src) else src.qsa_hist_rows;
    out.ple_prev = src.ple_prev;
    out.ple_prev_valid = src.ple_prev_valid;
    return out;
}

/// `s`: the caller's stream (the engine's on Sushi Cooler), on which a live group row is copied out.
/// Best-effort: on a live group evaluation fault, falls back to private handles and marks
/// `grouped_stale_fallback = true` so exact restore paths (`ssmRestoreWith`) reject it.
pub fn ssmSnapshot(src: *const SSMCacheEntry, s: mlx.mlx_stream) SSMCacheEntrySnapshot {
    return ssmSnapshotWith(src, s, null);
}

pub fn ssmSnapshotWith(src: *const SSMCacheEntry, s: mlx.mlx_stream, hooks: ?*const AuxHooks) SSMCacheEntrySnapshot {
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
    var stale_fallback = false;
    if (materializeGroupedSnapshot(src, s, &out)) |was_grouped| {
        grouped = was_grouped;
    } else |_| {
        stale_fallback = true;
        mlx.dropLatchedErrorUnless(had_error);
        ssmSnapshotDeinit(&out);
        out = .{
            .conv_state = mlx.mlx_array_new(),
            .ssm_state = mlx.mlx_array_new(),
            .initialized = src.initialized,
            .grouped_stale_fallback = true,
        };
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
    out.qsa_rows = if (hooks) |h| h.history_rows(src) else src.qsa_hist_rows;
    out.ple_prev = src.ple_prev;
    out.ple_prev_valid = src.ple_prev_valid;
    out.grouped_stale_fallback = stale_fallback;
    return out;
}

pub fn ssmSnapshotDeinit(snap: *SSMCacheEntrySnapshot) void {
    _ = mlx.mlx_array_free(snap.conv_state);
    _ = mlx.mlx_array_free(snap.ssm_state);
    if (snap.aux_state.ctx != null) _ = mlx.mlx_array_free(snap.aux_state);
    if (snap.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(snap.qsa_pooled);
    snap.conv_state = .{ .ctx = null };
    snap.ssm_state = .{ .ctx = null };
    snap.aux_state = .{ .ctx = null };
    snap.qsa_pooled = .{ .ctx = null };
    snap.grouped_stale_fallback = false;
}

fn clearRestoredEntry(ent: *SSMCacheEntry, hooks: ?*const AuxHooks) void {
    if (ent.conv_state.ctx != null) _ = mlx.mlx_array_free(ent.conv_state);
    if (ent.ssm_state.ctx != null) _ = mlx.mlx_array_free(ent.ssm_state);
    ent.conv_state = mlx.mlx_array_new();
    ent.ssm_state = mlx.mlx_array_new();
    ent.initialized = false;
    if (hooks) |h| {
        h.free_aux_state(ent);
    } else {
        freeEntryAuxDefault(ent);
    }
    ent.ple_prev = @splat(0);
    ent.ple_prev_valid = false;
}

/// `s`: the caller's stream (the engine's on Sushi Cooler), on which a live group row is patched.
pub fn ssmRestore(dst: *SSMCacheEntry, snap: *const SSMCacheEntrySnapshot, s: mlx.mlx_stream) !void {
    return ssmRestoreWith(dst, snap, s, null);
}

pub fn ssmRestoreWith(dst: *SSMCacheEntry, snap: *const SSMCacheEntrySnapshot, s: mlx.mlx_stream, hooks: ?*const AuxHooks) !void {
    if (snap.grouped_stale_fallback) return error.SsmSnapshotStaleFallback;
    const owned = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned) |w| w.end();
    // Stage every handle before mutating `dst` so a mid-layer MLX failure cannot leave
    // half-installed recurrent state (e.g. `conv_state` updated while `ssm_state` is null).
    var new_conv = mlx.mlx_array_new();
    errdefer if (new_conv.ctx != null) {
        _ = mlx.mlx_array_free(new_conv);
    };
    // Mirror snapshot's per-field null guard — the snapshot may legitimately
    // have a null ssm_state or null conv_state.
    if (snap.conv_state.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&new_conv, snap.conv_state));
    }
    var new_ssm = mlx.mlx_array_new();
    errdefer if (new_ssm.ctx != null) {
        _ = mlx.mlx_array_free(new_ssm);
    };
    if (snap.ssm_state.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&new_ssm, snap.ssm_state));
    }
    var new_aux: mlx.mlx_array = .{ .ctx = null };
    errdefer if (new_aux.ctx != null) {
        _ = mlx.mlx_array_free(new_aux);
    };
    if (snap.aux_state.ctx != null) {
        new_aux = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&new_aux, snap.aux_state));
    }
    var new_qsa_pooled: mlx.mlx_array = .{ .ctx = null };
    errdefer if (new_qsa_pooled.ctx != null) {
        _ = mlx.mlx_array_free(new_qsa_pooled);
    };
    if (snap.qsa_pooled.ctx != null) {
        new_qsa_pooled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&new_qsa_pooled, snap.qsa_pooled));
    }

    _ = mlx.mlx_array_free(dst.conv_state);
    _ = mlx.mlx_array_free(dst.ssm_state);
    dst.conv_state = new_conv;
    new_conv = .{ .ctx = null };
    dst.ssm_state = new_ssm;
    new_ssm = .{ .ctx = null };
    dst.initialized = snap.initialized;
    // The aux state: REPLACED, never merged — the entry may hold the
    // previous request's key history.
    if (hooks) |h| {
        h.free_aux_state(dst);
    } else {
        freeEntryAuxDefault(dst);
    }
    dst.aux_state = new_aux;
    new_aux = .{ .ctx = null };
    dst.qsa_pooled = new_qsa_pooled;
    new_qsa_pooled = .{ .ctx = null };
    dst.qsa_ratio = snap.qsa_ratio;
    dst.ple_prev = snap.ple_prev;
    dst.ple_prev_valid = snap.ple_prev_valid;
    dst.qsa_hist_rows = snap.qsa_rows;
    if (hooks) |h| h.restore_aux(dst, snap);
    if (dst.group) |g| {
        errdefer {
            clearRestoredEntry(dst, hooks);
            ssmDetachEntryGroup(dst, g);
        }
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
    entry.aux_ext.freeSpecCapture();
}

/// Release and null all Cooler fixed buffers held on `entry`.
pub fn ssmFreeFixed(entry: *SSMCacheEntry) void {
    inline for (.{ &entry.conv_fixed, &entry.ssm_fixed, &entry.ple_fixed }) |pair| {
        fixed_ring.freeSlice(pair);
    }
    inline for (.{ &entry.spec_state_fixed, &entry.spec_conv_fixed, &entry.spec_ple_fixed, &entry.spec_a_fixed, &entry.spec_b_fixed, &entry.spec_ab_fixed }) |slot| {
        fixed_ring.freeOne(slot);
    }
    entry.aux_ext.freeFixed();
    entry.conv_turn = 0;
    entry.ssm_turn = 0;
    entry.ple_turn = 0;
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
/// True when a verify left this entry's recurrent state recoverable at any partial accepted row.
pub fn ssmHasSpecCapture(entry: *const SSMCacheEntry) bool {
    return entry.spec_state_seq.ctx != null or entry.spec_replay.held();
}

/// Bounds-checked capture predicate for speculative rollback
/// (`proof/ssm-gdn/SsmRollback.lean`: `captured`, `final_absent`, `replay_exact`, `slice_exact`, `wrong_length_witness`):
/// requires `verify_len >= 1`, `accepted < verify_len`, for `spec_state_seq` requires partial accept
/// `1 + accepted < verify_len` and `accepted < captured_rows` (full acceptance must keep the live
/// final state), and requires `spec_conv_input` length consistent with `verify_len` and `conv_state`.
pub fn ssmCanRollbackCapture(entry: *const SSMCacheEntry, accepted: u32, verify_len: u32) bool {
    if (!ssmHasSpecCapture(entry)) return false;
    if (verify_len == 0 or verify_len > std.math.maxInt(c_int) or accepted >= verify_len) return false;
    const t_len: c_int = @intCast(verify_len);
    const acc: c_int = @intCast(accepted);
    if (entry.spec_state_seq.ctx != null) {
        const sh = mlx.getShape(entry.spec_state_seq);
        if (sh.len != 5 or acc + 1 >= t_len or acc >= sh[0]) return false;
        if (sh[0] != t_len - 1 and sh[0] != t_len) return false;
    }
    if (entry.spec_conv_input.ctx != null) {
        const ci = mlx.getShape(entry.spec_conv_input);
        if (ci.len != 3 or ci[1] <= t_len) return false;
        if (entry.conv_state.ctx != null) {
            const cs = mlx.getShape(entry.conv_state);
            if (cs.len != 3 or cs[0] != ci[0] or cs[1] != ci[1] - t_len or cs[2] != ci[2]) return false;
        }
    }
    return true;
}

pub fn ssmRollbackFromCapture(entry: *SSMCacheEntry, accepted: u32, verify_len: u32, s: mlx.mlx_stream) !void {
    return ssmRollbackFromCaptureWith(entry, accepted, verify_len, s, null);
}

const RollbackDirectSlot = struct { slot: u1, owner: mlx.mlx_array, held_by_view: bool };

fn pickRollbackRingSlot(
    blocks: *const [2]?mlx.mlx_array,
    turn: u1,
    current_view: mlx.mlx_array,
    avoid_key: ?usize,
    elems: usize,
    dtype: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) ?RollbackDirectSlot {
    if (!mlx.engine.isStream(s)) return null;
    for ([2]u1{ turn, turn ^ 1 }) |idx| {
        const b = blocks[idx] orelse continue;
        if (!mlx.engine.isOurs(b)) continue;
        if (mlx.mlx_array_dtype(b) != dtype) continue;
        const sh = mlx.getShape(b);
        if (sh.len != 2 or sh[1] != 1 or sh[0] < 0 or @as(usize, @intCast(sh[0])) < elems) continue;
        if (avoid_key) |ak| if (mlx.engine.storeKey(b) == ak) continue;
        if (mlx.engine.sole(b) catch false) return .{ .slot = idx, .owner = b, .held_by_view = false };
        if (current_view.ctx != null and (mlx.engine.soleWithView(b, current_view) catch false)) {
            return .{ .slot = idx, .owner = b, .held_by_view = true };
        }
    }
    return null;
}

fn bothRingSlotsHeld(blocks: *const [2]?mlx.mlx_array, current_view: mlx.mlx_array) bool {
    const b0 = blocks[0] orelse return false;
    const b1 = blocks[1] orelse return false;
    if (!mlx.engine.isOurs(b0) or !mlx.engine.isOurs(b1)) return false;
    for ([2]mlx.mlx_array{ b0, b1 }) |b| {
        if (mlx.engine.sole(b) catch false) return false;
        if (current_view.ctx != null and (mlx.engine.soleWithView(b, current_view) catch false)) return false;
    }
    return true;
}

pub fn ssmRollbackFromCaptureWith(entry: *SSMCacheEntry, accepted: u32, verify_len: u32, s: mlx.mlx_stream, hooks: ?*const AuxHooks) !void {
    // Validate rollback bounds and capture shapes up front before mutating any state
    // (`proof/ssm-gdn/SsmRollback.lean`: `captured`, `final_absent`, `replay_exact`, `slice_exact`, `wrong_length_witness`).
    if (verify_len == 0 or verify_len > std.math.maxInt(c_int) or accepted >= verify_len) {
        return error.SsmRollbackOutOfBounds;
    }
    const t_len: c_int = @intCast(verify_len);
    const acc: c_int = @intCast(accepted);
    if (entry.spec_ple_input.ctx != null) {
        const ple_shape = mlx.getShape(entry.spec_ple_input);
        if (ple_shape.len != 3 or ple_shape[1] <= t_len) return error.SsmRollbackShapeMismatch;
        if (entry.spec_ple_len < verify_len) return error.SsmRollbackShapeMismatch;
        const ctx_len: usize = @as(usize, entry.spec_ple_len) - @as(usize, verify_len);
        if (ctx_len > entry.ple_prev.len or @as(usize, 1 + accepted) + ctx_len > entry.spec_ple_tokens.len) {
            return error.SsmRollbackOutOfBounds;
        }
    }
    if (entry.spec_state_seq.ctx != null) {
        const seq_shape = mlx.getShape(entry.spec_state_seq);
        if (seq_shape.len != 5) return error.SsmRollbackShapeMismatch;
        // Full acceptance (`1 + accepted == verify_len`) must keep the live final state;
        // `spec_state_seq` only holds partial-accept states `0..T-2`.
        if (acc + 1 >= t_len or acc >= seq_shape[0]) return error.SsmRollbackOutOfBounds;
        if (seq_shape[0] != t_len - 1 and seq_shape[0] != t_len) return error.SsmRollbackShapeMismatch;
    }
    if (entry.spec_conv_input.ctx != null) {
        const ci_shape = mlx.getShape(entry.spec_conv_input);
        if (ci_shape.len != 3 or ci_shape[1] <= t_len) return error.SsmRollbackShapeMismatch;
        const km1 = ci_shape[1] - t_len;
        if (entry.conv_state.ctx != null) {
            const conv_shape = mlx.getShape(entry.conv_state);
            if (conv_shape.len != 3 or conv_shape[0] != ci_shape[0] or conv_shape[1] != km1 or conv_shape[2] != ci_shape[2]) {
                return error.SsmRollbackShapeMismatch;
            }
        }
    }
    // Detach the entire owning group slot if any mutation or group-row patch fails so `entries[0].member_gen`
    // cannot remain valid while a layer >= 1 row was half-patched or left stale against earlier rolled-back layers.
    errdefer if (entry.group) |g| ssmDetachEntryGroup(entry, g);
    // Per-request aux state beside the recurrent pair. PLE layer: the conv
    // window + token history slice at 1+accepted (same shape as conv_state
    // below). Attention layer: arch-owned aux history rollback via `hooks`.
    var patch_conv = false;
    var patch_ssm = false;
    var patch_aux = false;
    var conv_done = false;
    if (entry.spec_ple_input.ctx != null) {
        const ci_shape = mlx.getShape(entry.spec_ple_input); // [B, state_len+T, hc*H]
        const state_len = ci_shape[1] - t_len;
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
            entry.aux_state = try fixed_ring.storeFixedPair(&entry.ple_fixed, &entry.ple_turn, view, @intCast(mlx.mlx_array_size(view)), s);
        } else {
            if (mlx.engine.isStream(s) and mlx.engine.arenaActive()) {
                mlx.engine.setRefusal("ssm_cache.ssmRollbackFromCaptureWith: ple_fixed missing during an active arena execution");
                return error.FixedBlocksHeld;
            }
            const owned = try materializedOwnedCopy(s, view);
            if (hooks) |h| h.free_aux_state(entry) else freeEntryAuxDefault(entry);
            entry.aux_state = owned;
        }
        const ctx_len: usize = @as(usize, entry.spec_ple_len) - @as(usize, verify_len);
        for (0..ctx_len) |i| entry.ple_prev[i] = entry.spec_ple_tokens[1 + accepted + i];
        entry.ple_prev_valid = true;
        patch_aux = true;
    } else if ((entry.aux_state.ctx != null or entry.qsa_pooled.ctx != null or entry.aux_ext.used()) and entry.conv_state.ctx == null) {
        if (hooks) |h| try h.rollback_aux(entry, accepted, verify_len, s).unwrap();
    }
    if (entry.spec_state_seq.ctx == null and entry.spec_replay.held() and entry.spec_conv_input.ctx != null) {
        if (entry.spec_replay.hasReplayInto() and mlx.engine.isStream(s) and (entry.ssm_fixed[0] != null or entry.conv_fixed[0] != null)) {
            const pre_info = entry.spec_replay.preStateInfo();
            const ssm_slot = if (entry.ssm_fixed[0] != null) blk: {
                const info = pre_info orelse break :blk null;
                if (info.elems == 0) break :blk null;
                break :blk pickRollbackRingSlot(&entry.ssm_fixed, entry.ssm_turn, entry.ssm_state, info.key, info.elems, info.dtype, s);
            } else null;

            // Fail fast without mutating entry state or launching GPU work if ssm_fixed has no available slot.
            if (entry.ssm_fixed[0] != null and ssm_slot == null and bothRingSlotsHeld(&entry.ssm_fixed, entry.ssm_state)) {
                return error.FixedBlocksHeld;
            }

            const ci_shape = mlx.getShape(entry.spec_conv_input);
            const km1 = ci_shape[1] - @as(c_int, @intCast(verify_len));
            const conv_eligible = km1 == 3 and entry.conv_fixed[0] != null and mlx.mlx_array_dtype(entry.spec_conv_input) == .bfloat16 and ci_shape[0] == 1 and ci_shape[2] > 0;
            const conv_in_key: ?usize = if (mlx.engine.isOurs(entry.spec_conv_input)) mlx.engine.storeKey(entry.spec_conv_input) else null;
            const conv_elems: usize = if (conv_eligible) @intCast(@as(i64, ci_shape[0]) * 3 * ci_shape[2]) else 0;
            const conv_slot = if (conv_eligible)
                pickRollbackRingSlot(&entry.conv_fixed, entry.conv_turn, entry.conv_state, conv_in_key, conv_elems, .bfloat16, s)
            else
                null;
            if (entry.conv_fixed[0] != null and conv_slot == null and bothRingSlotsHeld(&entry.conv_fixed, entry.conv_state)) {
                return error.FixedBlocksHeld;
            }

            // Drop the current view pre-launch only when it is the sole extra reference on the
            // target ring slot (`store.refs == 2 -> 1`) so `kernel.launchInPlace` observes `sole`.
            if (ssm_slot) |ds| {
                if (ds.held_by_view and entry.ssm_state.ctx != null) {
                    _ = mlx.mlx_array_free(entry.ssm_state);
                    entry.ssm_state = .{ .ctx = null };
                }
            }
            if (conv_slot) |dc| {
                if (dc.held_by_view and entry.conv_state.ctx != null) {
                    _ = mlx.mlx_array_free(entry.conv_state);
                    entry.conv_state = .{ .ctx = null };
                }
            }

            var res = try entry.spec_replay.replayStateInto(
                entry.spec_conv_input,
                acc + 1,
                .{
                    .ssm_out = if (ssm_slot) |d| d.owner else null,
                    .conv_out = if (conv_slot) |d| d.owner else null,
                },
                s,
            );
            errdefer {
                if (res.ssm_state.ctx != null) _ = mlx.mlx_array_free(res.ssm_state);
                if (res.conv_state.ctx != null) _ = mlx.mlx_array_free(res.conv_state);
            }
            if (res.direct_ssm and ssm_slot != null) {
                if (entry.ssm_state.ctx != null) _ = mlx.mlx_array_free(entry.ssm_state);
                entry.ssm_state = res.ssm_state;
                res.ssm_state = .{ .ctx = null };
                entry.ssm_turn = ssm_slot.?.slot ^ 1;
            } else if (entry.ssm_fixed[0] != null) {
                const replayed = res.ssm_state;
                res.ssm_state = .{ .ctx = null };
                defer _ = mlx.mlx_array_free(replayed);
                if (entry.ssm_state.ctx != null) _ = mlx.mlx_array_free(entry.ssm_state);
                entry.ssm_state = .{ .ctx = null };
                entry.ssm_state = try fixed_ring.storeFixedPair(&entry.ssm_fixed, &entry.ssm_turn, replayed, @intCast(mlx.mlx_array_size(replayed)), s);
            } else {
                if (mlx.engine.isStream(s) and mlx.engine.arenaActive()) {
                    mlx.engine.setRefusal("ssm_cache.ssmRollbackFromCaptureWith: ssm_fixed missing during an active arena execution");
                    return error.FixedBlocksHeld;
                }
                if (entry.ssm_state.ctx != null) _ = mlx.mlx_array_free(entry.ssm_state);
                entry.ssm_state = res.ssm_state;
                res.ssm_state = .{ .ctx = null };
            }
            if (res.direct_conv and conv_slot != null) {
                if (entry.conv_state.ctx != null) _ = mlx.mlx_array_free(entry.conv_state);
                entry.conv_state = res.conv_state;
                res.conv_state = .{ .ctx = null };
                entry.conv_turn = conv_slot.?.slot ^ 1;
                patch_conv = true;
                conv_done = true;
            } else if (res.conv_state.ctx != null) {
                _ = mlx.mlx_array_free(res.conv_state);
                res.conv_state = .{ .ctx = null };
            }
            patch_ssm = true;
        } else {
            if (entry.ssm_fixed[0] == null and mlx.engine.isStream(s) and mlx.engine.arenaActive()) {
                mlx.engine.setRefusal("ssm_cache.ssmRollbackFromCaptureWith: ssm_fixed missing during an active arena execution");
                return error.FixedBlocksHeld;
            }
            const replayed = try entry.spec_replay.replayState(entry.spec_conv_input, acc + 1, s);
            if (entry.ssm_state.ctx != null) _ = mlx.mlx_array_free(entry.ssm_state);
            entry.ssm_state = .{ .ctx = null };
            if (entry.ssm_fixed[0] != null) {
                defer _ = mlx.mlx_array_free(replayed);
                entry.ssm_state = try fixed_ring.storeFixedPair(&entry.ssm_fixed, &entry.ssm_turn, replayed, @intCast(mlx.mlx_array_size(replayed)), s);
            } else {
                entry.ssm_state = replayed;
            }
            patch_ssm = true;
        }
    } else if (entry.spec_state_seq.ctx != null) {
        if (entry.ssm_fixed[0] == null and mlx.engine.isStream(s) and mlx.engine.arenaActive()) {
            mlx.engine.setRefusal("ssm_cache.ssmRollbackFromCaptureWith: ssm_fixed missing during an active arena execution");
            return error.FixedBlocksHeld;
        }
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
            if (entry.ssm_state.ctx != null) _ = mlx.mlx_array_free(entry.ssm_state);
            entry.ssm_state = .{ .ctx = null };
            if (entry.ssm_fixed[0] != null) {
                defer _ = mlx.mlx_array_free(reshaped);
                entry.ssm_state = try fixed_ring.storeFixedPair(&entry.ssm_fixed, &entry.ssm_turn, reshaped, @intCast(mlx.mlx_array_size(reshaped)), s);
            } else {
                entry.ssm_state = reshaped;
            }
            patch_ssm = true;
        }
    }

    // conv_state = spec_conv_input[:, (1+accepted) : (1+accepted)+(kernel-1), :]
    if (!conv_done and entry.spec_conv_input.ctx != null) {
        if (entry.conv_fixed[0] == null and mlx.engine.isStream(s) and mlx.engine.arenaActive()) {
            mlx.engine.setRefusal("ssm_cache.ssmRollbackFromCaptureWith: conv_fixed missing during an active arena execution");
            return error.FixedBlocksHeld;
        }
        const ci_shape = mlx.getShape(entry.spec_conv_input); // [B, (k-1)+T, conv_dim]
        const km1 = ci_shape[1] - t_len; // kernel - 1
        const cstart: c_int = @intCast(1 + accepted);
        const start = [_]c_int{ 0, cstart, 0 };
        const stop = [_]c_int{ ci_shape[0], cstart + km1, ci_shape[2] };
        const strides = [_]c_int{ 1, 1, 1 };
        var new_conv = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&new_conv, entry.spec_conv_input, &start, 3, &stop, 3, &strides, 3, s));
        if (entry.conv_state.ctx != null) _ = mlx.mlx_array_free(entry.conv_state);
        entry.conv_state = .{ .ctx = null };
        if (entry.conv_fixed[0] != null) {
            defer _ = mlx.mlx_array_free(new_conv);
            entry.conv_state = try fixed_ring.storeFixedPair(&entry.conv_fixed, &entry.conv_turn, new_conv, @intCast(mlx.mlx_array_size(new_conv)), s);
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

pub const member_gen_cell = prefix_policy.ssm_cache_member_gen_cell;

pub fn nextSsmMemberGen() u64 {
    return member_gen_cell.get().fetchAdd(1, .monotonic);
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

/// Detaches the entire slot owning `entry` from `g` (`g.member_entries[entry.group_row]` when present,
/// falling back to `entry[0..1]`), ensuring `entries[0].member_gen` is always invalidated on per-layer
/// rollback/restore failures so `PersistentSsmGroup.matches()` never trusts a half-patched row.
fn ssmDetachEntryGroup(entry: *SSMCacheEntry, g: *const PersistentSsmGroup) void {
    const row: usize = entry.group_row;
    if (row < g.member_entries.len and g.member_entries[row].len > 0) {
        ssmDetachFromGroup(g.member_entries[row]);
    }
    if (entry.group != null) ssmDetachFromGroup(entry[0..1]);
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

    pub fn matches(self: *const PersistentSsmGroup, ctxs: anytype) bool {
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

fn ssmSliceUpdateRow(
    s: mlx.mlx_stream,
    parent: *mlx.mlx_array,
    fixed: *[2]?mlx.mlx_array,
    turn: *u1,
    row: usize,
    update: mlx.mlx_array,
) !void {
    const sh = mlx.getShape(parent.*);
    if (sh.len > 8) return error.SsmRankTooHigh;
    if (mlx.engine.isStream(s) and fixed[0] != null) {
        const total_elems = mlx.mlx_array_size(parent.*);
        const row_elems = mlx.mlx_array_size(update);
        if (total_elems > std.math.maxInt(c_int) or row_elems > std.math.maxInt(c_int)) return error.TensorShape;
        const elems_ci: c_int = @intCast(total_elems);
        const row_ci: c_int = @intCast(row_elems);
        const row_off: c_int = @intCast(row * row_elems);
        const slot = try fixed_ring.pickSolePair(fixed, turn, s, true);
        // Copy `parent.*` into the sole ping-pong slot and immediately drop the temporary view
        // so `fixed[slot]` remains sole (`refs == 1`) for the in-place row write below.
        const copied_view = try fixed_ring.storeFixed(&fixed[slot], parent.*, elems_ci, s);
        _ = mlx.mlx_array_free(copied_view);
        if (row_ci > 0) {
            var cont = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cont);
            try mlx.check(mlx.mlx_contiguous(&cont, update, false, s));
            var flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(flat);
            try mlx.check(mlx.mlx_reshape(&flat, cont, &[_]c_int{ row_ci, 1 }, 2, s));
            try mlx.engine.writeSlice(&fixed[slot].?, flat, &.{ row_off, 0 }, &.{ row_off + row_ci, 1 });
        }
        var head = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(head);
        try mlx.check(mlx.mlx_slice(&head, fixed[slot].?, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ elems_ci, 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var reshaped = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(reshaped);
        try mlx.check(mlx.mlx_reshape(&reshaped, head, sh.ptr, sh.len, s));
        _ = mlx.mlx_array_free(parent.*);
        parent.* = reshaped;
        return;
    }
    if (mlx.engine.isStream(s) and mlx.engine.arenaActive()) {
        if (!mlx.engine.isOurs(parent.*) or !(try mlx.engine.sole(parent.*))) {
            mlx.engine.setRefusal("ssm_cache.ssmSliceUpdateRow: merged group state is held by another live view during an active arena execution");
            return error.FixedBlocksHeld;
        }
    }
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
    if (mlx.engine.isStream(s) and mlx.engine.isOurs(parent.*)) {
        mlx.engine.settleNow(parent.*) catch |e| {
            if (mlx.engine.arenaActive()) mlx.engine.dropPending(parent.*);
            return e;
        };
    }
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
        try ssmSliceUpdateRow(s, &m.conv_state, &m.conv_fixed, &m.conv_turn, row, conv);
    }
    if (fields.ssm and ssm.ctx != null and m.ssm_state.ctx != null) {
        try ssmSliceUpdateRow(s, &m.ssm_state, &m.ssm_fixed, &m.ssm_turn, row, ssm);
    }
    if (fields.aux and aux.ctx != null and m.aux_state.ctx != null) {
        try ssmSliceUpdateRow(s, &m.aux_state, &m.ple_fixed, &m.ple_turn, row, aux);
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
    /// Original layer slice parked by `release()` so `layers` becomes empty (rejecting any
    /// low-level layer-count check) while `deinit(allocator)` still frees the allocation cleanly
    /// (`proof/ssm-gdn/CacheBoundary.lean`: `released_witness`).
    released_layers: []SSMCacheEntrySnapshot = &.{},
    /// Its growing rows live on a newer checkpoint of the same entry (`PrefixTraits.lean_points`):
    /// it restores only beside that one and is never written to SSD.
    lean: bool = false,
    /// Optional rank-0 TP mirror ID (`tp_snap_epoch` + `tp_snap_id`, 0 = none) and lifecycle
    /// callbacks so an arch (e.g. Mistral 5 TP2) can refcount, lean, and free follower-side RAM
    /// snapshots across `shareSsmCheckpoint`, `release`, and `deinit` without `ssm_cache.zig`
    /// importing arch or TP modules.
    tp_snap_id: u64 = 0,
    tp_snap_epoch: u64 = 0,
    tp_snap_hooks: ?*const TpSnapHooks = null,

    pub const TpSnapHooks = struct {
        retain: *const fn (snap_epoch: u64, snap_id: u64, is_lean: bool) callconv(.c) void,
        release: *const fn (snap_epoch: u64, snap_id: u64, is_lean: bool) callconv(.c) void,
    };

    /// Frees the recurrent state, keeping the position and clearing `layers.len` to 0 so
    /// low-level layer-count checks can never accept a released checkpoint.
    pub fn release(self: *SSMCheckpoint) void {
        if (self.isReleased()) return;
        self.released_bytes = ssmCheckpointBytes(self);
        self.released = true;
        if (self.tp_snap_id != 0) {
            const id = self.tp_snap_id;
            const epoch = self.tp_snap_epoch;
            const was_lean = self.lean;
            const hooks = self.tp_snap_hooks;
            self.tp_snap_id = 0;
            self.tp_snap_epoch = 0;
            self.tp_snap_hooks = null;
            if (hooks) |h| h.release(epoch, id, was_lean);
        }
        self.lean = false;
        for (self.layers) |*l| {
            ssmSnapshotDeinit(l);
            l.initialized = false;
        }
        self.released_layers = self.layers;
        self.layers = &[_]SSMCacheEntrySnapshot{};
    }

    pub fn isReleased(self: *const SSMCheckpoint) bool {
        return self.released or self.released_bytes != 0;
    }

    pub fn deinit(self: *SSMCheckpoint, allocator: std.mem.Allocator) void {
        if (self.tp_snap_id != 0) {
            const id = self.tp_snap_id;
            const epoch = self.tp_snap_epoch;
            const was_lean = self.lean;
            const hooks = self.tp_snap_hooks;
            self.tp_snap_id = 0;
            self.tp_snap_epoch = 0;
            self.tp_snap_hooks = null;
            if (hooks) |h| h.release(epoch, id, was_lean);
        }
        for (self.layers) |*l| ssmSnapshotDeinit(l);
        if (self.layers.len > 0) allocator.free(self.layers);
        if (self.released_layers.len > 0) allocator.free(self.released_layers);
        self.layers = &[_]SSMCacheEntrySnapshot{};
        self.released_layers = &[_]SSMCacheEntrySnapshot{};
        self.pos = 0;
        self.released_bytes = 0;
        self.released = false;
        self.lean = false;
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
    return captureSsmCheckpointWith(allocator, ssm_entries, pos, s, null);
}

pub fn captureSsmCheckpointWith(
    allocator: std.mem.Allocator,
    ssm_entries: []const SSMCacheEntry,
    pos: usize,
    s: mlx.mlx_stream,
    hooks: ?*const AuxHooks,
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
        // belongs in every checkpoint. Arch-owned aux history is captured via
        // `hooks` so stride checkpoints keep only the partial-block tail.
        const is_aux_history = if (hooks) |h| h.is_aux_history(src) else false;
        const grouped_ple = src.group != null and src.group.?.live and src.group_layer < src.group.?.layers.len and src.group.?.layers[src.group_layer].aux_state.ctx != null;
        if (grouped_ple or (src.aux_state.ctx != null and !is_aux_history)) {
            out.aux_state = try ssmMaterializeLive(s, src, live_ple);
        }
        out.qsa_ratio = src.qsa_ratio;
        if (!grouped_ple and is_aux_history) {
            out.qsa_rows = @intCast(pos);
            if (src.aux_state.ctx != null) {
                out.aux_state = try hooks.?.capture_aux_history(src, pos, s).unwrap();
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
/// parent (a verify's capture) gets a tight copy and lets the parent go. Arch-owned aux history stays live for the
/// arch's handoff hook. The entries hold no recurrent state afterwards. Not for a batched group's member.
pub fn handOverSsmCheckpoint(
    allocator: std.mem.Allocator,
    ssm_entries: []SSMCacheEntry,
    pos: usize,
    s: mlx.mlx_stream,
) !SSMCheckpoint {
    return handOverSsmCheckpointWith(allocator, ssm_entries, pos, s, null);
}

pub fn handOverSsmCheckpointWith(
    allocator: std.mem.Allocator,
    ssm_entries: []SSMCacheEntry,
    pos: usize,
    s: mlx.mlx_stream,
    hooks: ?*const AuxHooks,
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
        // Read before the conv window leaves: an entry without one may read as an aux-history layer.
        const is_aux_history = if (hooks) |h| h.is_aux_history(src) else false;
        try moveTight(s, &src.conv_state, &out.conv_state);
        try moveTight(s, &src.ssm_state, &out.ssm_state);
        if (is_aux_history) {
            out.qsa_rows = @intCast(pos);
            if (src.aux_state.ctx != null) {
                out.aux_state = try hooks.?.capture_aux_history(src, pos, s).unwrap();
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
    if (mlx.engine.canMoveTight(live.*)) {
        if (dst.ctx != null) _ = mlx.mlx_array_free(dst.*);
        dst.* = live.*;
        live.* = .{ .ctx = null };
        return;
    }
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
        out.grouped_stale_fallback = src.grouped_stale_fallback;
        layers[i] = out;
        built = i + 1;
    }
    const share_snap_id: u64 = if (cp.isReleased()) 0 else cp.tp_snap_id;
    const share_snap_epoch: u64 = if (share_snap_id != 0) cp.tp_snap_epoch else 0;
    const share_snap_hooks: ?*const SSMCheckpoint.TpSnapHooks = if (share_snap_id != 0) cp.tp_snap_hooks else null;
    if (share_snap_id != 0) {
        if (share_snap_hooks) |h| h.retain(share_snap_epoch, share_snap_id, cp.lean);
    }
    return .{
        .pos = cp.pos,
        .layers = layers,
        .released_bytes = cp.released_bytes,
        .released = cp.released,
        .lean = cp.lean,
        .tp_snap_id = share_snap_id,
        .tp_snap_epoch = share_snap_epoch,
        .tp_snap_hooks = share_snap_hooks,
    };
}

/// Restore every layer of `ssm_entries` from `cp`. Mirrors the per-layer
/// `ssmRestore` pattern — null-safe on either side.
pub fn restoreSsmCheckpoint(
    ssm_entries: []SSMCacheEntry,
    cp: *const SSMCheckpoint,
    s: mlx.mlx_stream,
) !void {
    return restoreSsmCheckpointWith(ssm_entries, cp, s, null);
}

pub fn restoreSsmCheckpointWith(
    ssm_entries: []SSMCacheEntry,
    cp: *const SSMCheckpoint,
    s: mlx.mlx_stream,
    hooks: ?*const AuxHooks,
) !void {
    if (cp.isReleased()) return error.SsmCheckpointReleased;
    if (ssm_entries.len != cp.layers.len) return error.SsmCheckpointLayerMismatch;
    var installed: usize = 0;
    var patched_group = false;
    errdefer {
        for (ssm_entries[0..installed]) |*ent| clearRestoredEntry(ent, hooks);
        if (patched_group) ssmDetachFromGroup(ssm_entries);
    }
    for (ssm_entries, cp.layers) |*dst, *src| {
        if (dst.group != null) patched_group = true;
        try ssmRestoreWith(dst, src, s, hooks);
        installed += 1;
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

test "handOverSsmCheckpoint moves a tight live state without a copy and gives a view its own buffer" {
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

    var entries = [_]SSMCacheEntry{gdn};
    defer for (&entries) |*e| {
        _ = mlx.mlx_array_free(e.conv_state);
        _ = mlx.mlx_array_free(e.ssm_state);
        freeEntryAuxDefault(e);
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
    // The slot keeps no recurrent state afterwards.
    try testing.expect(entries[0].ssm_state.ctx == null and entries[0].conv_state.ctx == null and entries[0].aux_state.ctx == null);
    // Same state and the same bytes as a capture at that position.
    try testing.expectEqual(ssmCheckpointBytes(&reference), ssmCheckpointBytes(&cp));
    for (cp.layers, reference.layers) |*got, *want| {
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
        const wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
        defer if (wide) |w| w.end();
        var f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f);
        try mlx.check(mlx.mlx_astype(&f, dest, .float32, s));
        try mlx.check(mlx.mlx_array_eval(f));
        const n = mlx.mlx_array_size(f);
        const got = (mlx.mlx_array_data_float32(f) orelse return error.Unreadable)[0..n];
        const want: []const f32 = if (last) &.{ 10, -12 } else &.{ 2, -4, 6, -8, 10, -12 };
        try testing.expectEqualSlices(f32, want, got);
    };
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

test "ssmEvalHandles returns an error on faulted mlx_eval and ssmSnapshot falls back cleanly" {
    const cpu = mlx.engine.stream();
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
        try expectError(error.TensorError, ssmEvalHandles(&.{a}));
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
    mlx.fault.sitesPtr().list = &rec;
    mlx.fault.sitesPtr().gpa = testing.allocator;
    mlx.fault.sitesPtr().paused = false;
    defer {
        mlx.fault.sitesPtr().list = null;
        mlx.fault.sitesPtr().paused = false;
    }
    var clean_snap = ssmSnapshot(&src, cpu);
    mlx.fault.sitesPtr().list = null;
    defer ssmSnapshotDeinit(&clean_snap);
    try testing.expect(!clean_snap.grouped_stale_fallback);
    try mlx.check(mlx.mlx_array_eval(clean_snap.conv_state));
    const clean_conv = mlx.mlx_array_data_float32(clean_snap.conv_state) orelse return error.Unreadable;
    try testing.expectEqual(@as(f32, 99.0), clean_conv[0]);
    const eval_call: u64 = rec.items.len;
    try testing.expect(eval_call > 0);

    // Exact snapshot without fault succeeds with live group values (99, 88).
    var exact_ok = try ssmSnapshotExact(&src, cpu);
    defer ssmSnapshotDeinit(&exact_ok);
    try testing.expect(!exact_ok.grouped_stale_fallback);
    try mlx.check(mlx.mlx_array_eval(exact_ok.conv_state));
    const exact_conv = mlx.mlx_array_data_float32(exact_ok.conv_state) orelse return error.Unreadable;
    try testing.expectEqual(@as(f32, 99.0), exact_conv[0]);

    mlx.fault.arm(eval_call);
    var fallback_snap = ssmSnapshot(&src, cpu);
    const fired = mlx.fault.didFire();
    mlx.fault.disarm();
    mlx.dropLatchedErrorUnless(false);
    defer ssmSnapshotDeinit(&fallback_snap);
    try testing.expect(fired);
    try testing.expect(fallback_snap.grouped_stale_fallback);
    try mlx.check(mlx.mlx_array_eval(fallback_snap.conv_state));
    try mlx.check(mlx.mlx_array_eval(fallback_snap.ssm_state));
    const got_conv = mlx.mlx_array_data_float32(fallback_snap.conv_state) orelse return error.Unreadable;
    const got_ssm = mlx.mlx_array_data_float32(fallback_snap.ssm_state) orelse return error.Unreadable;
    try testing.expectEqualSlices(f32, &own_conv_data, got_conv[0..2]);
    try testing.expectEqualSlices(f32, &own_ssm_data, got_ssm[0..2]);

    // Exact rollback paths refuse stale fallback snapshots (`proof/ssm-gdn/CacheBoundary.lean`: `fallback_witness`).
    var restore_dst: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
    defer {
        _ = mlx.mlx_array_free(restore_dst.conv_state);
        _ = mlx.mlx_array_free(restore_dst.ssm_state);
    }
    try expectError(error.SsmSnapshotStaleFallback, ssmRestore(&restore_dst, &fallback_snap, cpu));
    try testing.expect(!restore_dst.initialized);

    // `ssmSnapshotExact` propagates the fault instead of silently returning stale private handles (42, 7).
    {
        mlx.fault.arm(eval_call);
        defer mlx.fault.disarm();
        defer mlx.dropLatchedErrorUnless(false);
        try expectError(error.TensorError, ssmSnapshotExact(&src, cpu));
        try testing.expect(mlx.fault.didFire());
    }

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
        try testing.expect(latched_snap.grouped_stale_fallback);
        try mlx.check(mlx.mlx_array_eval(latched_snap.conv_state));
        try mlx.check(mlx.mlx_array_eval(latched_snap.ssm_state));
        const lc = mlx.mlx_array_data_float32(latched_snap.conv_state) orelse return error.Unreadable;
        const ls = mlx.mlx_array_data_float32(latched_snap.ssm_state) orelse return error.Unreadable;
        try testing.expectEqualSlices(f32, &own_conv_data, lc[0..2]);
        try testing.expectEqualSlices(f32, &own_ssm_data, ls[0..2]);
    }
}

test "SSMCheckpoint.release invalidates layer count and restoreSsmCheckpoint rejects it (CacheBoundary.released_witness)" {
    // Anchored to `proof/ssm-gdn/CacheBoundary.lean`: `released_witness`, `release_still_fits`.
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);

    const conv_data = [_]f32{42.0};
    const ssm_data = [_]f32{7.0};
    const layers = try testing.allocator.alloc(SSMCacheEntrySnapshot, 1);
    layers[0] = .{
        .conv_state = mlx.mlx_array_new_data(&conv_data, &[_]c_int{ 1, 1, 1 }, 3, .float32),
        .ssm_state = mlx.mlx_array_new_data(&ssm_data, &[_]c_int{ 1, 1, 1, 1 }, 4, .float32),
        .initialized = true,
    };
    var cp: SSMCheckpoint = .{ .pos = 128, .layers = layers };
    defer cp.deinit(testing.allocator);

    try testing.expectEqual(@as(usize, 1), cp.layers.len);
    cp.release();
    try testing.expect(cp.isReleased());
    try testing.expectEqual(@as(usize, 0), cp.layers.len);
    try testing.expectEqual(@as(u64, 8), cp.released_bytes);

    var dst = [_]SSMCacheEntry{.{
        .conv_state = mlx.mlx_array_new(),
        .ssm_state = mlx.mlx_array_new(),
        .initialized = false,
    }};
    defer {
        _ = mlx.mlx_array_free(dst[0].conv_state);
        _ = mlx.mlx_array_free(dst[0].ssm_state);
    }
    try expectError(error.SsmCheckpointReleased, restoreSsmCheckpoint(&dst, &cp, cpu));
    try testing.expect(!dst[0].initialized);
    try testing.expect(dst[0].conv_state.ctx == null);
    try testing.expect(dst[0].ssm_state.ctx == null);

    // Even a zero-layer target cannot install a released checkpoint.
    var empty_dst: [0]SSMCacheEntry = .{};
    try expectError(error.SsmCheckpointReleased, restoreSsmCheckpoint(&empty_dst, &cp, cpu));

    var shared = try shareSsmCheckpoint(testing.allocator, &cp);
    defer shared.deinit(testing.allocator);
    try testing.expect(shared.isReleased());
    try testing.expectEqual(@as(usize, 0), shared.layers.len);
}

test "restoreSsmCheckpoint rolls back layers 0..k-1 on mid-layer failure (proof/ssm-gdn/CacheBoundary.lean)" {
    // Anchored to `proof/ssm-gdn_report.md` hazard #5: if layer 0 succeeds and setting layer 1's
    // conv or ssm handle fails, multi-layer install cleans up layer 0 and leaves no half-installed state.
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);

    const c0 = [_]f32{ 1.0, 2.0 };
    const s0 = [_]f32{ 3.0, 4.0 };
    const c1 = [_]f32{ 5.0, 6.0 };
    const s1 = [_]f32{ 7.0, 8.0 };
    const layers = try testing.allocator.alloc(SSMCacheEntrySnapshot, 2);
    layers[0] = .{
        .conv_state = mlx.mlx_array_new_data(&c0, &[_]c_int{ 1, 1, 2 }, 3, .float32),
        .ssm_state = mlx.mlx_array_new_data(&s0, &[_]c_int{ 1, 1, 1, 2 }, 4, .float32),
        .initialized = true,
    };
    layers[1] = .{
        .conv_state = mlx.mlx_array_new_data(&c1, &[_]c_int{ 1, 1, 2 }, 3, .float32),
        .ssm_state = mlx.mlx_array_new_data(&s1, &[_]c_int{ 1, 1, 1, 2 }, 4, .float32),
        .initialized = true,
    };
    var cp: SSMCheckpoint = .{ .pos = 64, .layers = layers };
    defer cp.deinit(testing.allocator);

    // Fault on checked call 3 (layer 1 conv_state) and call 4 (layer 1 ssm_state after layer 1 conv succeeded).
    for ([_]u64{ 3, 4 }) |fail_at| {
        var dst = [_]SSMCacheEntry{
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        };
        defer for (&dst) |*e| {
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
        };
        mlx.armLatchingFaultForTest(fail_at);
        defer mlx.armLatchingFaultForTest(0);
        defer mlx.dropLatchedErrorUnless(false);
        try expectError(error.TensorError, restoreSsmCheckpoint(&dst, &cp, cpu));
        try testing.expect(mlx.latchingFaultFiredForTest());
        for (&dst) |*e| {
            try testing.expect(!e.initialized);
            try testing.expect(e.conv_state.ctx == null);
            try testing.expect(e.ssm_state.ctx == null);
        }
    }
}

test "ssmRollbackFromCapture enforces capture bounds and verify_len consistency (SsmRollback.wrong_length_witness)" {
    // Anchored to `proof/ssm-gdn/SsmRollback.lean`: `captured`, `final_absent`, `wrong_length_witness`.
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);

    const conv_init = [_]f32{ 14.0, 15.0, 16.0 };
    const ssm_final = [_]f32{99.0};
    const seq_vals = [_]f32{ 101.0, 102.0, 103.0 }; // T=4 trimmed capture -> 3 rows
    const conv_in = [_]f32{ 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0 }; // h=3 + T=4 = 7 rows

    var entry: SSMCacheEntry = .{
        .conv_state = mlx.mlx_array_new_data(&conv_init, &[_]c_int{ 1, 3, 1 }, 3, .float32),
        .ssm_state = mlx.mlx_array_new_data(&ssm_final, &[_]c_int{ 1, 1, 1, 1 }, 4, .float32),
        .initialized = true,
        .spec_state_seq = mlx.mlx_array_new_data(&seq_vals, &[_]c_int{ 3, 1, 1, 1, 1 }, 5, .float32),
        .spec_conv_input = mlx.mlx_array_new_data(&conv_in, &[_]c_int{ 1, 7, 1 }, 3, .float32),
    };
    defer {
        ssmFreeSpecCapture(&entry);
        _ = mlx.mlx_array_free(entry.conv_state);
        _ = mlx.mlx_array_free(entry.ssm_state);
    }

    // Full acceptance (accepted=3 for T=4) must keep the live state, never read row 3 of a 3-row capture.
    try testing.expect(!ssmCanRollbackCapture(&entry, 3, 4));
    try expectError(error.SsmRollbackOutOfBounds, ssmRollbackFromCapture(&entry, 3, 4, cpu));

    // `wrong_length_witness`: passing T=3 for actual T=4 and history 3 must fail instead of returning [11,12,13,14].
    try testing.expect(!ssmCanRollbackCapture(&entry, 0, 3));
    try expectError(error.SsmRollbackShapeMismatch, ssmRollbackFromCapture(&entry, 0, 3, cpu));

    // Valid partial accept (accepted=0, T=4) returns conv_state=[11,12,13] and ssm_state=101.
    try testing.expect(ssmCanRollbackCapture(&entry, 0, 4));
    try ssmRollbackFromCapture(&entry, 0, 4, cpu);
    try mlx.check(mlx.mlx_array_eval(entry.conv_state));
    try mlx.check(mlx.mlx_array_eval(entry.ssm_state));
    const got_conv = (mlx.mlx_array_data_float32(entry.conv_state) orelse return error.Unreadable)[0..3];
    const got_ssm = (mlx.mlx_array_data_float32(entry.ssm_state) orelse return error.Unreadable)[0..1];
    try testing.expectEqualSlices(f32, &.{ 11.0, 12.0, 13.0 }, got_conv);
    try testing.expectEqualSlices(f32, &.{101.0}, got_ssm);
}

// Splithunt RED test for #1108 (`proof/ssm-gdn/CacheBoundary.lean` & hazard #5):
// In `restoreSsmCheckpointWith`, `if (has_group) patched_group = true;` runs AFTER `try ssmRestoreWith(...)`.
// When Layer 0 fails mid-way inside `ssmPatchGroupRow` (conv_state patched, ssm_state patch fails),
// `patched_group` stays false, skipping `ssmDetachFromGroup` and leaving `dst` attached to the live group
// with a corrupted half-patched group row (new conv_state + stale ssm_state).
test "splithunt #1108: restoreSsmCheckpoint detaches live group when layer 0 fails mid-patch" {
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);

    const old_conv = [_]f32{ 1.0, 2.0, 10.0, 20.0 }; // [2, 1, 2]
    const old_ssm = [_]f32{ 3.0, 4.0, 30.0, 40.0 }; // [2, 1, 1, 2]
    var glayers = [_]SSMCacheEntry{
        .{
            .conv_state = mlx.mlx_array_new_data(&old_conv, &[_]c_int{ 2, 1, 2 }, 3, .float32),
            .ssm_state = mlx.mlx_array_new_data(&old_ssm, &[_]c_int{ 2, 1, 1, 2 }, 4, .float32),
            .initialized = true,
        },
    };
    defer {
        _ = mlx.mlx_array_free(glayers[0].conv_state);
        _ = mlx.mlx_array_free(glayers[0].ssm_state);
    }
    var group: PersistentSsmGroup = .{
        .layers = &glayers,
        .live = true,
    };

    const new_conv = [_]f32{ 99.0, 88.0 };
    const new_ssm = [_]f32{ 77.0, 66.0 };
    const cp_layers = try testing.allocator.alloc(SSMCacheEntrySnapshot, 1);
    cp_layers[0] = .{
        .conv_state = mlx.mlx_array_new_data(&new_conv, &[_]c_int{ 1, 1, 2 }, 3, .float32),
        .ssm_state = mlx.mlx_array_new_data(&new_ssm, &[_]c_int{ 1, 1, 1, 2 }, 4, .float32),
        .initialized = true,
    };
    var cp: SSMCheckpoint = .{ .pos = 64, .layers = cp_layers };
    defer cp.deinit(testing.allocator);

    var dst = [_]SSMCacheEntry{
        .{
            .conv_state = mlx.mlx_array_new(),
            .ssm_state = mlx.mlx_array_new(),
            .initialized = true,
            .group = &group,
            .group_row = 0,
            .group_layer = 0,
        },
    };
    defer {
        _ = mlx.mlx_array_free(dst[0].conv_state);
        _ = mlx.mlx_array_free(dst[0].ssm_state);
    }

    // Checked MLX calls inside `restoreSsmCheckpoint` on layer 0:
    // 1 = mlx_array_set(conv), 2 = mlx_array_set(ssm),
    // 3 = mlx_slice_update(group.conv_state) [SUCCEEDS -> group row 0 conv is now [99, 88]!],
    // 4 = mlx_slice_update(group.ssm_state)  [FAULTS -> group row 0 ssm stays stale [3, 4]!].
    mlx.armLatchingFaultForTest(4);
    defer mlx.armLatchingFaultForTest(0);
    defer mlx.dropLatchedErrorUnless(false);

    try expectError(error.TensorError, restoreSsmCheckpoint(&dst, &cp, cpu));
    try testing.expect(mlx.latchingFaultFiredForTest());
    // Must detach from the live group so the half-patched row (new conv + stale ssm) cannot remain bound!
    try testing.expect(dst[0].group == null);
}

// Splithunt Round-2 RED test attacking #1118 (`ssmRollbackFromCaptureWith` errdefer + `PersistentSsmGroup.matches`):
// `PersistentSsmGroup.matches(ctxs)` and `ssmMembersFromCtxs` ONLY inspect `entries[0].member_gen`.
// When a multi-layer slot (`entries.len >= 2`) runs per-layer `ssmRollbackFromCapture` (as in
// `Generator.rollbackSsmFromCapture`) and layer 1 faults mid-`ssmPatchGroupRow` (conv patched, ssm patch fails),
// #1118's `errdefer ssmDetachFromGroup(entry[0..1])` only detaches `entries[1]` — leaving `entries[0].group == &group`
// and `entries[0].member_gen` untouched, so `group.matches(&ctxs)` STILL returns true and silently reuses the
// corrupted half-patched layer-1 group row on the next batched decode tick!
test "splithunt2: #1118 ssmRollbackFromCapture on layer > 0 must detach whole PersistentSsmGroup and invalidate matches()" {
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);

    const old_conv = [_]f32{ 1.0, 2.0, 10.0, 20.0 }; // [2, 1, 2]
    const old_ssm = [_]f32{ 3.0, 4.0, 30.0, 40.0 }; // [2, 1, 1, 2]
    var glayers = [_]SSMCacheEntry{
        .{
            .conv_state = mlx.mlx_array_new_data(&old_conv, &[_]c_int{ 2, 1, 2 }, 3, .float32),
            .ssm_state = mlx.mlx_array_new_data(&old_ssm, &[_]c_int{ 2, 1, 1, 2 }, 4, .float32),
            .initialized = true,
        },
        .{
            .conv_state = mlx.mlx_array_new_data(&old_conv, &[_]c_int{ 2, 1, 2 }, 3, .float32),
            .ssm_state = mlx.mlx_array_new_data(&old_ssm, &[_]c_int{ 2, 1, 1, 2 }, 4, .float32),
            .initialized = true,
        },
    };
    defer for (&glayers) |*gl| {
        _ = mlx.mlx_array_free(gl.conv_state);
        _ = mlx.mlx_array_free(gl.ssm_state);
    };

    // Build 2-layer slot entries with valid capture tensors (`verify_len = 2`, `accepted = 0`, `km1 = 1`).
    const cap_conv = [_]f32{ 1.0, 2.0, 99.0, 88.0, 77.0, 66.0 }; // [1, km1+T=3, 2]
    const cap_ssm = [_]f32{ 55.0, 44.0 }; // [T-1=1, 1, 1, 1, 2]
    var entries = [_]SSMCacheEntry{
        .{
            .conv_state = mlx.mlx_array_new_data(&[_]f32{ 1.0, 2.0 }, &[_]c_int{ 1, 1, 2 }, 3, .float32),
            .ssm_state = mlx.mlx_array_new_data(&[_]f32{ 3.0, 4.0 }, &[_]c_int{ 1, 1, 1, 2 }, 4, .float32),
            .spec_conv_input = mlx.mlx_array_new_data(&cap_conv, &[_]c_int{ 1, 3, 2 }, 3, .float32),
            .spec_state_seq = mlx.mlx_array_new_data(&cap_ssm, &[_]c_int{ 1, 1, 1, 1, 2 }, 5, .float32),
            .initialized = true,
            .member_gen = 42,
        },
        .{
            .conv_state = mlx.mlx_array_new_data(&[_]f32{ 1.0, 2.0 }, &[_]c_int{ 1, 1, 2 }, 3, .float32),
            .ssm_state = mlx.mlx_array_new_data(&[_]f32{ 3.0, 4.0 }, &[_]c_int{ 1, 1, 1, 2 }, 4, .float32),
            .spec_conv_input = mlx.mlx_array_new_data(&cap_conv, &[_]c_int{ 1, 3, 2 }, 3, .float32),
            .spec_state_seq = mlx.mlx_array_new_data(&cap_ssm, &[_]c_int{ 1, 1, 1, 1, 2 }, 5, .float32),
            .initialized = true,
            .member_gen = 42,
        },
    };
    defer for (&entries) |*e| {
        if (e.conv_state.ctx != null) _ = mlx.mlx_array_free(e.conv_state);
        if (e.ssm_state.ctx != null) _ = mlx.mlx_array_free(e.ssm_state);
        ssmFreeSpecCapture(e);
    };

    var keys = [_]usize{@intFromPtr(entries[0..].ptr)};
    var gens = [_]u64{42};
    var member_entries = [_][]SSMCacheEntry{entries[0..]};
    var group: PersistentSsmGroup = .{
        .n = 1,
        .keys = &keys,
        .gens = &gens,
        .member_entries = &member_entries,
        .layers = &glayers,
        .live = true,
    };
    for (&entries, 0..) |*e, li| {
        e.group = &group;
        e.group_row = 0;
        e.group_layer = @intCast(li);
    }

    const StubCtx = struct { ssm_entries: ?[]SSMCacheEntry };
    const ctxs = [_]StubCtx{.{ .ssm_entries = entries[0..] }};
    try testing.expect(group.matches(&ctxs));

    // Layer 0 succeeds cleanly (5 checked MLX ops: slice ssm, reshape ssm, slice conv, patch group conv, patch group ssm).
    try ssmRollbackFromCapture(&entries[0], 0, 2, cpu);

    // Layer 1 faults on its 5th checked MLX call (patch group ssm) AFTER patching group.layers[1].conv_state!
    mlx.armLatchingFaultForTest(5);
    defer mlx.armLatchingFaultForTest(0);
    defer mlx.dropLatchedErrorUnless(false);

    try expectError(error.TensorError, ssmRollbackFromCapture(&entries[1], 0, 2, cpu));
    try testing.expect(mlx.latchingFaultFiredForTest());
    // Layer 1 detached itself, but `group.matches(&ctxs)` and `entries[0].group` MUST NOT stay valid/attached!
    try testing.expect(entries[1].group == null);
    try testing.expect(!group.matches(&ctxs));
    try testing.expect(entries[0].group == null);
}
