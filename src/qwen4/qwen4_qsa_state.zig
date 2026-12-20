//! Tier 0 QSA leaf: QSA entry accelerator state, ring/capacity buffers, checkpoint history,
//! head marks, and shared QSA arm/probe primitives. Imports ZERO sibling `src/qwen4/*.zig` files.

const trunk_mod = @import("../trunk.zig");
const kv_cache = @import("../kv_cache.zig");
const ssm_cache = @import("../ssm_cache.zig");
const std = @import("std");
const mlx = @import("../mlx.zig");
const mlx_pages = @import("../mlx_pages.zig");
const disk_format = @import("../disk_format.zig");
const prefix_policy = @import("../prefix_policy.zig");
const round_cost_mod = @import("../round_cost.zig");
const log = @import("../log.zig");
const testing = std.testing;
const test_support = @import("../test_support.zig");
const expectError = @import("../test_expect.zig").expectError;
const testTrunk = test_support.testTrunk;
const attn256MaxDiff = test_support.attn256MaxDiff;
const attn256RandBf16 = test_support.attn256RandBf16;
const KVCache = trunk_mod.KVCache;
const Hold = trunk_mod.Hold;
const FUSED256_MIN_Q_LEN = trunk_mod.FUSED256_MIN_Q_LEN;
const SSMCacheEntry = ssm_cache.SSMCacheEntry;
const SSMCacheEntrySnapshot = ssm_cache.SSMCacheEntrySnapshot;
const SSMCheckpoint = ssm_cache.SSMCheckpoint;
const Trunk = trunk_mod.Trunk;
const arrayBytes = ssm_cache.arrayBytes;
const captureSsmCheckpoint = trunk_mod.captureSsmCheckpoint;
const handOverSsmCheckpoint = trunk_mod.handOverSsmCheckpoint;
const materializedOwnedCopy = ssm_cache.materializedOwnedCopy;
const restoreSsmCheckpoint = trunk_mod.restoreSsmCheckpoint;
const ssmCheckpointBytes = ssm_cache.ssmCheckpointBytes;
const ssmEntryBytes = trunk_mod.ssmEntryBytes;
const ssmFreeSpecCapture = ssm_cache.ssmFreeSpecCapture;
const ssmRollbackFromCapture = trunk_mod.ssmRollbackFromCapture;

/// Raw indexer-key rows kept per layer (tokens): verify width plus one block.
pub const QSA_RING_ROWS: c_int = 32;

/// Widest `indexer_compress_ratio` the ring serves; past it a checkpoint is refused at load.
pub const QSA_MAX_COMPRESS_RATIO: c_int = 8;

comptime {
    // A partial-accept rollback re-slices the ring to `keep`, so the ring must still hold a
    // whole verify width plus the partial block that width reopened.
    std.debug.assert(QSA_RING_ROWS >= @as(c_int, @intCast(round_cost_mod.MAX_WIDTH)) + QSA_MAX_COMPRESS_RATIO + 1);
}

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
            self.dropAt(prefix_policy.spanPreservingDropIndex(QsaHeadMark, self.slice(), markPosOf, .min_span_recency, null));
        }
        self.items[self.len] = .{ .pos = pos, .rows = rows };
        self.len += 1;
    }
};

pub fn markPosOf(m: *const QsaHeadMark) usize {
    return @intCast(@max(m.pos, 0));
}

/// Callback table binding a live `QsaEntryAccel` to a `qwen4_offload.Runtime` layer slot
/// without introducing a circular import between `qwen4_qsa_state` (Tier 0) and `qwen4_offload`.
pub const OffloadVTable = struct {
    truncate: *const fn (ctx: *anyopaque, req_slot: u8, layer_ord: u8, keep_pos: usize) anyerror!void,
    release: *const fn (ctx: *anyopaque, req_slot: u8, layer_ord: u8) void,
};

/// QSA-owned live accelerator state stored inline inside `SSMCacheEntry.aux_ext`.
/// Keeps raw-key ring capacity buffers, pooled-bank / score-bank capacity buffers,
/// request reservations, and verify-rollback alternates out of shared `ssm_cache.zig`.
pub const QsaEntryAccel = struct {
    /// Raw-key history accelerator: pre-grown `[B, cap, hd]` capacity buffer whose first
    /// `key_rows` rows are the history; `entry.aux_state` stays the authority as a tight view.
    key_buf: mlx_pages.InPlace = .none,
    key_rows: c_int = 0,
    /// Pooled-bank accelerators: `pooled_buf` is the capacity buffer `entry.qsa_pooled` views;
    /// `score_bank` is the f32 `[B, 1, hd, nb]` score operand, a view of `score_buf`.
    pooled_buf: mlx_pages.InPlace = .none,
    pooled_blocks: c_int = 0,
    score_bank: mlx.mlx_array = .{ .ctx = null },
    score_buf: mlx_pages.InPlace = .none,
    score_blocks: c_int = 0,
    /// Packed offload metadata (fits in trailing 4B alignment padding after `score_blocks`).
    offload_slot: u8 = 0,
    offload_ord: u8 = 0,
    offload_bound: bool = false,
    loop_extra_pass: u8 = 0,
    /// Rows this entry's QSA history is asked to hold up front (`KVCache.reserve_tokens`).
    reserve_rows: usize = 0,
    /// Request's last row (`KVCache.requestEnd`): no history grow passes it. 0 = unbound.
    end_rows: usize = 0,
    /// Cooler rotating alternates for verify rollback when a snapshot shares the primary buffer.
    key_alt: mlx_pages.InPlace = .none,
    pooled_alt: mlx_pages.InPlace = .none,
    /// Heap-allocated extra-pass state for Cooler looped reasoning (`T >= 2`, core layers only).
    /// Strictly `null` (`0 B` heap) when loop is off (`T = 1`).
    loop_extra: ?*LoopLayerExtra = null,
    /// Optional SSD KV offload runtime binding for atomic rollback & teardown.
    offload_ctx: ?*anyopaque = null,
    offload_vt: ?*const OffloadVTable = null,

    pub fn bindOffload(self: *QsaEntryAccel, ctx: *anyopaque, vt: *const OffloadVTable, req_slot: u8, layer_ord: u8) void {
        self.offload_ctx = ctx;
        self.offload_vt = vt;
        self.offload_slot = req_slot;
        self.offload_ord = layer_ord;
        self.offload_bound = true;
    }

    pub fn truncateOffload(self: *const QsaEntryAccel, keep_pos: usize) !void {
        if (!self.offload_bound) return;
        const ctx = self.offload_ctx orelse return;
        const vt = self.offload_vt orelse return;
        try vt.truncate(ctx, self.offload_slot, self.offload_ord, keep_pos);
    }

    pub fn freeBuffers(self: *QsaEntryAccel) void {
        if (self.offload_bound) {
            if (self.offload_ctx) |ctx| {
                if (self.offload_vt) |vt| vt.release(ctx, self.offload_slot, self.offload_ord);
            }
            self.offload_bound = false;
            self.offload_ctx = null;
            self.offload_vt = null;
        }
        self.key_buf.deinit();
        self.key_alt.deinit();
        self.pooled_buf.deinit();
        self.pooled_alt.deinit();
        if (self.score_bank.ctx != null) _ = mlx.mlx_array_free(self.score_bank);
        self.score_buf.deinit();
        if (self.loop_extra) |le| {
            le.deinit();
            self.loop_extra = null;
        }
        self.key_buf = .none;
        self.key_alt = .none;
        self.key_rows = 0;
        self.pooled_buf = .none;
        self.pooled_alt = .none;
        self.pooled_blocks = 0;
        self.score_bank = .{ .ctx = null };
        self.score_buf = .none;
        self.score_blocks = 0;
    }

    pub fn clearScoreBank(self: *QsaEntryAccel) void {
        if (self.score_bank.ctx != null) _ = mlx.mlx_array_free(self.score_bank);
        self.score_bank = .{ .ctx = null };
        self.score_buf.deinit();
        self.score_buf = .none;
        self.score_blocks = 0;
    }
};

/// Per-core-layer heap-allocated state for extra loop passes `p = 1..depth-1`.
/// For core GDN layers: `extra_ssm[0..depth-1]` holds conv/SSM state, fixed rings, and spec captures.
/// For core QSA layers: `extra_ssm[0..depth-1]` holds QSA key-history/pooled banks and `extra_kv` holds KV entries.
/// Zero heap bytes when loop is off (`QsaEntryAccel.loop_extra == null`).
pub const LoopLayerExtra = struct {
    gpa: std.mem.Allocator,
    extra_ssm: []SSMCacheEntry = &.{},
    extra_kv: ?KVCache = null,
    /// Packed extra-pass snapshot arrays stashed by infallible `restoreQsaAux` and unpacked on stream `s`.
    pending_a: mlx.mlx_array = .{ .ctx = null },
    pending_b: mlx.mlx_array = .{ .ctx = null },
    pending_is_qsa: bool = false,
    pending_pos: usize = 0,
    /// Borrowed pointers to core GDN layers' `LoopLayerExtra` attached on the first QSA layer
    /// so `rollbackQsaAux` automatically rolls back extra-pass GDN slots during MTP verify rollback.
    rollback_gdn_peers: []?*LoopLayerExtra = &.{},

    pub fn freeFixed(self: *LoopLayerExtra) void {
        for (self.extra_ssm) |*e| ssm_cache.ssmFreeFixed(e);
    }

    pub fn freeSpecCaptures(self: *LoopLayerExtra) void {
        for (self.extra_ssm) |*e| ssmFreeSpecCapture(e);
    }

    pub fn clearPending(self: *LoopLayerExtra) void {
        if (self.pending_a.ctx != null) _ = mlx.mlx_array_free(self.pending_a);
        if (self.pending_b.ctx != null) _ = mlx.mlx_array_free(self.pending_b);
        self.pending_a = .{ .ctx = null };
        self.pending_b = .{ .ctx = null };
        self.pending_is_qsa = false;
        self.pending_pos = 0;
    }

    pub fn deinit(self: *LoopLayerExtra) void {
        const gpa = self.gpa;
        self.clearPending();
        if (self.rollback_gdn_peers.len > 0) gpa.free(self.rollback_gdn_peers);
        for (self.extra_ssm) |*e| {
            ssmFreeSpecCapture(e);
            ssm_cache.ssmFreeFixed(e);
            if (e.conv_state.ctx != null) _ = mlx.mlx_array_free(e.conv_state);
            if (e.ssm_state.ctx != null) _ = mlx.mlx_array_free(e.ssm_state);
            ssmFreeQsaState(e);
        }
        if (self.extra_ssm.len > 0) gpa.free(self.extra_ssm);
        if (self.extra_kv) |*kv| kv.deinit();
        gpa.destroy(self);
    }

    pub fn bytes(self: *const LoopLayerExtra) u64 {
        var total: u64 = arrayBytes(self.pending_a) + arrayBytes(self.pending_b);
        for (self.extra_ssm) |*e| {
            total += ssmEntryBytes(e);
            for (e.conv_fixed) |a| if (a) |arr| {
                total += arrayBytes(arr);
            };
            for (e.ssm_fixed) |a| if (a) |arr| {
                total += arrayBytes(arr);
            };
            inline for (.{ e.spec_state_fixed, e.spec_conv_fixed, e.spec_a_fixed, e.spec_ab_fixed, e.spec_b_fixed }) |a| {
                if (a) |arr| total += arrayBytes(arr);
            }
        }
        if (self.extra_kv) |*kv| total += ssm_cache.kvEntriesBytes(kv.entries);
        return total;
    }

    pub fn appendEval(self: *const LoopLayerExtra, vec: mlx.mlx_vector_array) void {
        for (self.extra_ssm) |*e| ssm_cache.appendEvalArrays(vec, e);
        if (self.extra_kv) |*kv| {
            for (kv.entries) |e| {
                if (!e.initialized) continue;
                inline for (.{ e.keys.array, e.values.array, e.keys_scales.array, e.keys_biases.array, e.values_scales.array, e.values_biases.array }) |arr| {
                    if (arr.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, arr);
                }
            }
        }
    }
};

pub fn loopExtraOf(e: *SSMCacheEntry) ?*LoopLayerExtra {
    const acc = e.aux_ext.get(QsaEntryAccel, &qsa_accel_vtable) orelse return null;
    return acc.loop_extra;
}

pub fn loopExtraOfConst(e: *const SSMCacheEntry) ?*const LoopLayerExtra {
    const acc = e.aux_ext.getConst(QsaEntryAccel, &qsa_accel_vtable) orelse return null;
    return acc.loop_extra;
}

/// Ensures `entry` owns a `LoopLayerExtra` sized for `extra_passes` (`depth - 1`).
/// When `kv_cfg_opt != null` (QSA layer), also ensures `extra_kv` matches `kv_cfg_opt`.
pub fn ensureLoopLayerExtra(
    entry: *SSMCacheEntry,
    gpa: std.mem.Allocator,
    extra_passes: usize,
    kv_cfg_opt: ?trunk_mod.KVQuantConfig,
) !*LoopLayerExtra {
    const acc = qsaAccel(entry);
    if (acc.loop_extra) |le| {
        const ssm_ok = le.extra_ssm.len == extra_passes;
        if (ssm_ok) {
            if (kv_cfg_opt) |cfg| {
                if (le.extra_kv) |*kv| {
                    if (kv.entries.len == extra_passes and kv.config.scheme == cfg.scheme and kv.config.bits == cfg.bits and kv.config.group_size == cfg.group_size) return le;
                    kv.deinit();
                    le.extra_kv = null;
                    if (extra_passes > 0) {
                        le.extra_kv = try KVCache.initWithConfig(le.gpa, @intCast(extra_passes), cfg);
                    }
                    return le;
                } else if (extra_passes > 0) {
                    le.extra_kv = try KVCache.initWithConfig(le.gpa, @intCast(extra_passes), cfg);
                    return le;
                }
            } else if (le.extra_kv == null) {
                return le;
            }
        }
        // Preserve any pending restored snapshot across re-sizing (e.g. after `restoreQsaAux`).
        const pa = le.pending_a;
        const pb = le.pending_b;
        const pq = le.pending_is_qsa;
        const pp = le.pending_pos;
        le.pending_a = .{ .ctx = null };
        le.pending_b = .{ .ctx = null };
        le.deinit();
        acc.loop_extra = null;
        errdefer {
            if (pa.ctx != null) _ = mlx.mlx_array_free(pa);
            if (pb.ctx != null) _ = mlx.mlx_array_free(pb);
        }
        const fresh = try allocLoopLayerExtra(gpa, extra_passes, kv_cfg_opt);
        fresh.pending_a = pa;
        fresh.pending_b = pb;
        fresh.pending_is_qsa = pq;
        fresh.pending_pos = pp;
        acc.loop_extra = fresh;
        return fresh;
    }
    const fresh = try allocLoopLayerExtra(gpa, extra_passes, kv_cfg_opt);
    acc.loop_extra = fresh;
    return fresh;
}

fn allocLoopLayerExtra(gpa: std.mem.Allocator, extra_passes: usize, kv_cfg_opt: ?trunk_mod.KVQuantConfig) !*LoopLayerExtra {
    const le = try gpa.create(LoopLayerExtra);
    errdefer gpa.destroy(le);
    le.* = .{ .gpa = gpa };
    if (extra_passes > 0) {
        le.extra_ssm = try gpa.alloc(SSMCacheEntry, extra_passes);
        for (le.extra_ssm) |*e| e.* = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
    }
    errdefer if (le.extra_ssm.len > 0) gpa.free(le.extra_ssm);
    if (kv_cfg_opt) |cfg| {
        if (extra_passes > 0) {
            le.extra_kv = try KVCache.initWithConfig(gpa, @intCast(extra_passes), cfg);
        }
    }
    return le;
}

/// Clears any borrowed core-GDN rollback peer pointers on `first_qsa_layer` before reallocating
/// core `LoopLayerExtra` structs, preventing stale pointers on a mid-loop allocation failure.
pub fn clearLoopRollbackPeers(entries: []SSMCacheEntry, first_qsa_layer: usize) void {
    if (first_qsa_layer >= entries.len) return;
    const le = loopExtraOf(&entries[first_qsa_layer]) orelse return;
    if (le.rollback_gdn_peers.len > 0) {
        le.gpa.free(le.rollback_gdn_peers);
        le.rollback_gdn_peers = &.{};
    }
}

/// True when `entry` carries axis-0 stacked (`[1 + extra_passes, ...]`) QSA history arrays
/// left by a direct `restoreSsmCheckpoint` (e.g. latest-checkpoint RAM hit or SSD with no overlay).
pub fn entryHasStackedLoopQsa(entry: *const SSMCacheEntry, extra_passes: usize) bool {
    if (extra_passes == 0) return false;
    const want: c_int = @intCast(1 + extra_passes);
    if (entry.qsa_pooled.ctx != null) {
        const ps = mlx.getShape(entry.qsa_pooled);
        if (ps.len == 3 and ps[0] == want) return true;
    }
    if (entry.aux_state.ctx != null) {
        const ash = mlx.getShape(entry.aux_state);
        if (ash.len == 3 and ash[0] == want) return true;
    }
    return false;
}

/// Links all core GDN layers' `LoopLayerExtra` pointers onto the first QSA layer's `LoopLayerExtra`
/// so `rollbackQsaAux` rolls back BOTH extra-pass QSA and extra-pass GDN slots on MTP verify rollback.
pub fn linkLoopRollbackPeers(entries: []SSMCacheEntry, gpa: std.mem.Allocator, first_qsa_layer: usize, core_start: usize, core_end: usize) !void {
    if (first_qsa_layer >= entries.len) return;
    const carrier = qsaAccel(&entries[first_qsa_layer]);
    const carrier_le = carrier.loop_extra orelse blk: {
        const le = try allocLoopLayerExtra(gpa, 0, null);
        carrier.loop_extra = le;
        break :blk le;
    };
    var count: usize = 0;
    for (core_start..@min(core_end, entries.len)) |li| {
        if (loopExtraOf(&entries[li])) |le| {
            if (le.extra_kv == null and le.extra_ssm.len > 0) count += 1;
        }
    }
    if (carrier_le.rollback_gdn_peers.len > 0) {
        carrier_le.gpa.free(carrier_le.rollback_gdn_peers);
        carrier_le.rollback_gdn_peers = &.{};
    }
    if (count == 0) return;
    const peers = try carrier_le.gpa.alloc(?*LoopLayerExtra, count);
    var idx: usize = 0;
    for (core_start..@min(core_end, entries.len)) |li| {
        if (loopExtraOf(&entries[li])) |le| {
            if (le.extra_kv == null and le.extra_ssm.len > 0) {
                peers[idx] = le;
                idx += 1;
            }
        }
    }
    carrier_le.rollback_gdn_peers = peers;
}

/// Frees stale transient spec-capture arrays on all extra-pass GDN slots (safe/idempotent).
pub fn freeLoopExtraSpecCaptures(entries: []SSMCacheEntry) void {
    for (entries) |*e| {
        if (loopExtraOf(e)) |le| le.freeSpecCaptures();
    }
}

const LOOP_QKV_MAGIC: u32 = 0x51344B56; // "Q4KV"
const LOOP_QKV_HDR_BYTES: usize = 6 * 4;

const LoopQkvLayout = struct {
    e_cnt: usize,
    kv_h: usize,
    pos: usize,
    hd_q: usize,
    ng: usize,
    q_bytes: usize,
    sb_bytes: usize,
    per_pass: usize,
};

fn parseLoopQkvLayout(buf: []const u8) !LoopQkvLayout {
    if (buf.len < LOOP_QKV_HDR_BYTES) return error.MlxError;
    if (std.mem.readInt(u32, buf[0..4], .little) != LOOP_QKV_MAGIC) return error.MlxError;
    const e_cnt: usize = std.mem.readInt(u32, buf[4..8], .little);
    const kv_h: usize = std.mem.readInt(u32, buf[8..12], .little);
    const pos: usize = std.mem.readInt(u32, buf[12..16], .little);
    const hd_q: usize = std.mem.readInt(u32, buf[16..20], .little);
    const ng: usize = std.mem.readInt(u32, buf[20..24], .little);
    if (e_cnt == 0 or kv_h == 0 or pos == 0 or hd_q == 0 or ng == 0) return error.MlxError;
    const q_elems = std.math.mul(usize, std.math.mul(usize, kv_h, pos) catch return error.MlxError, hd_q) catch return error.MlxError;
    const sb_elems = std.math.mul(usize, std.math.mul(usize, kv_h, pos) catch return error.MlxError, ng) catch return error.MlxError;
    const q_bytes = std.math.mul(usize, q_elems, 4) catch return error.MlxError;
    const sb_bytes = std.math.mul(usize, sb_elems, 2) catch return error.MlxError;
    const per_pass = std.math.add(usize, q_bytes, std.math.mul(usize, sb_bytes, 2) catch return error.MlxError) catch return error.MlxError;
    const total = std.math.add(usize, LOOP_QKV_HDR_BYTES, std.math.mul(usize, e_cnt, per_pass) catch return error.MlxError) catch return error.MlxError;
    if (total != buf.len) return error.MlxError;
    return .{
        .e_cnt = e_cnt,
        .kv_h = kv_h,
        .pos = pos,
        .hd_q = hd_q,
        .ng = ng,
        .q_bytes = q_bytes,
        .sb_bytes = sb_bytes,
        .per_pass = per_pass,
    };
}

/// Reorders `[E, kv_h, pos, row_bytes]` <-> `[E, pos, kv_h, row_bytes]` in flat byte buffers.
fn reorderLoopQkvHeadPos(dst: []u8, src: []const u8, e_cnt: usize, kv_h: usize, pos: usize, row_bytes: usize, to_token_major: bool) void {
    const pass_stride = kv_h * pos * row_bytes;
    for (0..e_cnt) |e| {
        const dp = dst[e * pass_stride ..][0..pass_stride];
        const sp = src[e * pass_stride ..][0..pass_stride];
        for (0..kv_h) |h| {
            for (0..pos) |p| {
                const src_off = if (to_token_major) (h * pos + p) * row_bytes else (p * kv_h + h) * row_bytes;
                const dst_off = if (to_token_major) (p * kv_h + h) * row_bytes else (h * pos + p) * row_bytes;
                @memcpy(dp[dst_off .. dst_off + row_bytes], sp[src_off .. src_off + row_bytes]);
            }
        }
    }
}

pub const SplitExtraKv = struct {
    k: mlx.mlx_array = .{ .ctx = null },
    v: mlx.mlx_array = .{ .ctx = null },
    ks: mlx.mlx_array = .{ .ctx = null },
    kb: mlx.mlx_array = .{ .ctx = null },
    vs: mlx.mlx_array = .{ .ctx = null },
    vb: mlx.mlx_array = .{ .ctx = null },

    pub fn deinit(self: *SplitExtraKv) void {
        inline for (.{ self.k, self.v, self.ks, self.kb, self.vs, self.vb }) |arr| {
            if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
        }
        self.* = .{};
    }
};

/// Slices packed loop extra-pass QSA K/V (`conv_state` / `ssm_state`) to prefix `[0..keep_pos)`.
pub fn sliceExtraKvToPos(
    gpa: std.mem.Allocator,
    k_arr: mlx.mlx_array,
    v_arr: mlx.mlx_array,
    keep_pos: usize,
    s: mlx.mlx_stream,
) !struct { k: mlx.mlx_array, v: mlx.mlx_array } {
    if (keep_pos == 0) return error.MlxError;
    const k_is_u8 = mlx.mlx_array_dtype(k_arr) == .uint8 and mlx.mlx_array_ndim(k_arr) == 1;
    const v_is_u8 = mlx.mlx_array_dtype(v_arr) == .uint8 and mlx.mlx_array_ndim(v_arr) == 1;
    if (k_is_u8 != v_is_u8) return error.MlxError;
    if (k_is_u8) {
        try mlx.check(mlx.mlx_array_eval(k_arr));
        try mlx.check(mlx.mlx_array_eval(v_arr));
        const k_len = mlx.mlx_array_size(k_arr);
        const v_len = mlx.mlx_array_size(v_arr);
        const k_ptr = mlx.mlx_array_data_uint8(k_arr) orelse return error.MlxError;
        const v_ptr = mlx.mlx_array_data_uint8(v_arr) orelse return error.MlxError;
        const lay = try parseLoopQkvLayout(k_ptr[0..k_len]);
        const lay_v = try parseLoopQkvLayout(v_ptr[0..v_len]);
        if (lay.e_cnt != lay_v.e_cnt or lay.kv_h != lay_v.kv_h or lay.pos != lay_v.pos or lay.hd_q != lay_v.hd_q or lay.ng != lay_v.ng) {
            return error.MlxError;
        }
        if (keep_pos > lay.pos) return error.QsaHistoryGap;
        if (keep_pos == lay.pos) {
            var ko = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(ko);
            var vo = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(vo);
            try mlx.check(mlx.mlx_array_set(&ko, k_arr));
            try mlx.check(mlx.mlx_array_set(&vo, v_arr));
            return .{ .k = ko, .v = vo };
        }
        const dst_q_elems = lay.kv_h * keep_pos * lay.hd_q;
        const dst_sb_elems = lay.kv_h * keep_pos * lay.ng;
        const dst_q_bytes = dst_q_elems * 4;
        const dst_sb_bytes = dst_sb_elems * 2;
        const dst_per_pass = dst_q_bytes + 2 * dst_sb_bytes;
        const total = LOOP_QKV_HDR_BYTES + lay.e_cnt * dst_per_pass;
        const total_ci = std.math.cast(c_int, total) orelse return error.MlxError;
        const k_buf = try gpa.alloc(u8, total);
        defer gpa.free(k_buf);
        const v_buf = try gpa.alloc(u8, total);
        defer gpa.free(v_buf);
        const hdr = [_]u32{
            LOOP_QKV_MAGIC,
            @intCast(lay.e_cnt),
            @intCast(lay.kv_h),
            @intCast(keep_pos),
            @intCast(lay.hd_q),
            @intCast(lay.ng),
        };
        for (hdr, 0..) |hv, i| {
            std.mem.writeInt(u32, k_buf[i * 4 ..][0..4], hv, .little);
            std.mem.writeInt(u32, v_buf[i * 4 ..][0..4], hv, .little);
        }
        const src_q_head = lay.pos * lay.hd_q * 4;
        const dst_q_head = keep_pos * lay.hd_q * 4;
        const src_sb_head = lay.pos * lay.ng * 2;
        const dst_sb_head = keep_pos * lay.ng * 2;
        for (0..lay.e_cnt) |e| {
            const sp = LOOP_QKV_HDR_BYTES + e * lay.per_pass;
            const dp = LOOP_QKV_HDR_BYTES + e * dst_per_pass;
            for (0..lay.kv_h) |h| {
                const sq = sp + h * src_q_head;
                const dq = dp + h * dst_q_head;
                @memcpy(k_buf[dq .. dq + dst_q_head], k_ptr[sq .. sq + dst_q_head]);
                @memcpy(v_buf[dq .. dq + dst_q_head], v_ptr[sq .. sq + dst_q_head]);

                const ss = sp + lay.q_bytes + h * src_sb_head;
                const ds = dp + dst_q_bytes + h * dst_sb_head;
                @memcpy(k_buf[ds .. ds + dst_sb_head], k_ptr[ss .. ss + dst_sb_head]);
                @memcpy(v_buf[ds .. ds + dst_sb_head], v_ptr[ss .. ss + dst_sb_head]);

                const sb = sp + lay.q_bytes + lay.sb_bytes + h * src_sb_head;
                const db = dp + dst_q_bytes + dst_sb_bytes + h * dst_sb_head;
                @memcpy(k_buf[db .. db + dst_sb_head], k_ptr[sb .. sb + dst_sb_head]);
                @memcpy(v_buf[db .. db + dst_sb_head], v_ptr[sb .. sb + dst_sb_head]);
            }
        }
        const host = mlx.engine.enter(s);
        defer host.end();
        const ko = try mlx.newData(k_buf.ptr, &.{total_ci}, .uint8);
        errdefer _ = mlx.mlx_array_free(ko);
        const vo = try mlx.newData(v_buf.ptr, &.{total_ci}, .uint8);
        return .{ .k = ko, .v = vo };
    }

    const ksh = mlx.getShape(k_arr);
    const vsh = mlx.getShape(v_arr);
    if (mlx.mlx_array_dtype(k_arr) != mlx.mlx_array_dtype(v_arr)) return error.MlxError;
    if (ksh.len != 4 or vsh.len != 4 or !std.mem.eql(c_int, ksh, vsh) or ksh[2] <= 0) return error.MlxError;
    if (keep_pos > @as(usize, @intCast(ksh[2]))) return error.QsaHistoryGap;
    if (keep_pos == @as(usize, @intCast(ksh[2]))) {
        var ko = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ko);
        var vo = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(vo);
        try mlx.check(mlx.mlx_array_set(&ko, k_arr));
        try mlx.check(mlx.mlx_array_set(&vo, v_arr));
        return .{ .k = ko, .v = vo };
    }
    const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();
    const keep_i: c_int = @intCast(keep_pos);
    var ks = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ks);
    var vs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vs);
    try mlx.check(mlx.mlx_slice(&ks, k_arr, &.{ 0, 0, 0, 0 }, 4, &.{ ksh[0], ksh[1], keep_i, ksh[3] }, 4, &.{ 1, 1, 1, 1 }, 4, s));
    try mlx.check(mlx.mlx_slice(&vs, v_arr, &.{ 0, 0, 0, 0 }, 4, &.{ vsh[0], vsh[1], keep_i, vsh[3] }, 4, &.{ 1, 1, 1, 1 }, 4, s));
    const ko = try materializedOwnedCopy(s, ks);
    errdefer _ = mlx.mlx_array_free(ko);
    const vo = try materializedOwnedCopy(s, vs);
    return .{ .k = ko, .v = vo };
}

/// Converts packed loop extra-pass QSA K/V (`conv_state`/`ssm_state`) into token-major `[E, pos, kv_h, ...]`
/// tensors so `qsa.safetensors` segments (`q*.safetensors`) can slice along axis 1.
pub fn splitExtraKvForDisk(
    gpa: std.mem.Allocator,
    k_arr: mlx.mlx_array,
    v_arr: mlx.mlx_array,
    s: mlx.mlx_stream,
) !SplitExtraKv {
    var out: SplitExtraKv = .{};
    errdefer out.deinit();
    const k_is_u8 = mlx.mlx_array_dtype(k_arr) == .uint8 and mlx.mlx_array_ndim(k_arr) == 1;
    const v_is_u8 = mlx.mlx_array_dtype(v_arr) == .uint8 and mlx.mlx_array_ndim(v_arr) == 1;
    if (k_is_u8 != v_is_u8) return error.MlxError;
    if (k_is_u8) {
        try mlx.check(mlx.mlx_array_eval(k_arr));
        try mlx.check(mlx.mlx_array_eval(v_arr));
        const k_len = mlx.mlx_array_size(k_arr);
        const v_len = mlx.mlx_array_size(v_arr);
        const k_ptr = mlx.mlx_array_data_uint8(k_arr) orelse return error.MlxError;
        const v_ptr = mlx.mlx_array_data_uint8(v_arr) orelse return error.MlxError;
        const lay = try parseLoopQkvLayout(k_ptr[0..k_len]);
        const lay_v = try parseLoopQkvLayout(v_ptr[0..v_len]);
        if (lay.e_cnt != lay_v.e_cnt or lay.kv_h != lay_v.kv_h or lay.pos != lay_v.pos or lay.hd_q != lay_v.hd_q or lay.ng != lay_v.ng) {
            return error.MlxError;
        }
        const q_total = lay.e_cnt * lay.q_bytes;
        const sb_total = lay.e_cnt * lay.sb_bytes;
        const scratch = try gpa.alloc(u8, @max(q_total, sb_total));
        defer gpa.free(scratch);
        const q_shape = [_]c_int{ @intCast(lay.e_cnt), @intCast(lay.pos), @intCast(lay.kv_h), @intCast(lay.hd_q) };
        const sb_shape = [_]c_int{ @intCast(lay.e_cnt), @intCast(lay.pos), @intCast(lay.kv_h), @intCast(lay.ng) };
        const host = mlx.engine.enter(s);
        defer host.end();

        inline for (.{ k_ptr, v_ptr }, .{ &out.k, &out.v }, .{ &out.ks, &out.vs }, .{ &out.kb, &out.vb }) |src_ptr, dst_q, dst_s, dst_b| {
            // Copy each pass's q, scales, biases (which sit interleaved per pass) into contiguous `[E, pos, kv_h, dim]`.
            for (0..lay.e_cnt) |e| {
                const sp = LOOP_QKV_HDR_BYTES + e * lay.per_pass;
                reorderLoopQkvHeadPos(scratch[e * lay.q_bytes ..][0..lay.q_bytes], src_ptr[sp .. sp + lay.q_bytes], 1, lay.kv_h, lay.pos, lay.hd_q * 4, true);
            }
            dst_q.* = try mlx.newData(scratch.ptr, &q_shape, .uint32);

            for ([_]usize{ lay.q_bytes, lay.q_bytes + lay.sb_bytes }, [_]*mlx.mlx_array{ dst_s, dst_b }) |pass_off, dst_sb| {
                for (0..lay.e_cnt) |e| {
                    const sp = LOOP_QKV_HDR_BYTES + e * lay.per_pass + pass_off;
                    reorderLoopQkvHeadPos(scratch[e * lay.sb_bytes ..][0..lay.sb_bytes], src_ptr[sp .. sp + lay.sb_bytes], 1, lay.kv_h, lay.pos, lay.ng * 2, true);
                }
                dst_sb.* = try mlx.newData(scratch.ptr, &sb_shape, .bfloat16);
            }
        }
        return out;
    }

    const ksh = mlx.getShape(k_arr);
    const vsh = mlx.getShape(v_arr);
    if (mlx.mlx_array_dtype(k_arr) != mlx.mlx_array_dtype(v_arr)) return error.MlxError;
    if (ksh.len != 4 or vsh.len != 4 or !std.mem.eql(c_int, ksh, vsh)) return error.MlxError;
    const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();
    const perm = [_]c_int{ 0, 2, 1, 3 };
    var kt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kt);
    var vt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vt);
    try mlx.check(mlx.mlx_transpose_axes(&kt, k_arr, &perm, 4, s));
    try mlx.check(mlx.mlx_transpose_axes(&vt, v_arr, &perm, 4, s));
    out.k = try materializedOwnedCopy(s, kt);
    out.v = try materializedOwnedCopy(s, vt);
    return out;
}

/// Inverse of `splitExtraKvForDisk`: packs token-major `[E, pos, kv_h, ...]` disk arrays back into
/// `conv_state` / `ssm_state`.
pub fn packExtraKvFromDisk(
    gpa: std.mem.Allocator,
    xk: mlx.mlx_array,
    xv: mlx.mlx_array,
    xks_opt: ?mlx.mlx_array,
    xkb_opt: ?mlx.mlx_array,
    xvs_opt: ?mlx.mlx_array,
    xvb_opt: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !struct { k: mlx.mlx_array, v: mlx.mlx_array } {
    if (xks_opt != null or xkb_opt != null or xvs_opt != null or xvb_opt != null) {
        const xks = xks_opt orelse return error.DiskCacheCorruptSsm;
        const xkb = xkb_opt orelse return error.DiskCacheCorruptSsm;
        const xvs = xvs_opt orelse return error.DiskCacheCorruptSsm;
        const xvb = xvb_opt orelse return error.DiskCacheCorruptSsm;
        if (mlx.mlx_array_dtype(xk) != .uint32 or mlx.mlx_array_dtype(xv) != .uint32) return error.DiskCacheCorruptSsm;
        inline for (.{ xks, xkb, xvs, xvb }) |sb| {
            if (mlx.mlx_array_dtype(sb) != .bfloat16) return error.DiskCacheCorruptSsm;
        }
        const qsh = mlx.getShape(xk);
        const vsh = mlx.getShape(xv);
        const ssh = mlx.getShape(xks);
        if (qsh.len != 4 or vsh.len != 4 or ssh.len != 4) return error.DiskCacheCorruptSsm;
        if (!std.mem.eql(c_int, qsh, vsh)) return error.DiskCacheCorruptSsm;
        if (ssh[0] != qsh[0] or ssh[1] != qsh[1] or ssh[2] != qsh[2]) return error.DiskCacheCorruptSsm;
        if (!std.mem.eql(c_int, ssh, mlx.getShape(xkb)) or !std.mem.eql(c_int, ssh, mlx.getShape(xvs)) or !std.mem.eql(c_int, ssh, mlx.getShape(xvb))) {
            return error.DiskCacheCorruptSsm;
        }
        for (qsh) |d| if (d <= 0) return error.DiskCacheCorruptSsm;
        if (ssh[3] <= 0) return error.DiskCacheCorruptSsm;
        const e_cnt: usize = @intCast(qsh[0]);
        const pos: usize = @intCast(qsh[1]);
        const kv_h: usize = @intCast(qsh[2]);
        const hd_q: usize = @intCast(qsh[3]);
        const ng: usize = @intCast(ssh[3]);
        const q_elems = std.math.mul(usize, std.math.mul(usize, kv_h, pos) catch return error.DiskCacheCorruptSsm, hd_q) catch return error.DiskCacheCorruptSsm;
        const sb_elems = std.math.mul(usize, std.math.mul(usize, kv_h, pos) catch return error.DiskCacheCorruptSsm, ng) catch return error.DiskCacheCorruptSsm;
        const q_pass_bytes = std.math.mul(usize, q_elems, 4) catch return error.DiskCacheCorruptSsm;
        const sb_pass_bytes = std.math.mul(usize, sb_elems, 2) catch return error.DiskCacheCorruptSsm;
        const per_pass = std.math.add(usize, q_pass_bytes, std.math.mul(usize, sb_pass_bytes, 2) catch return error.DiskCacheCorruptSsm) catch return error.DiskCacheCorruptSsm;
        const total = std.math.add(usize, LOOP_QKV_HDR_BYTES, std.math.mul(usize, e_cnt, per_pass) catch return error.DiskCacheCorruptSsm) catch return error.DiskCacheCorruptSsm;
        const total_ci = std.math.cast(c_int, total) orelse return error.DiskCacheCorruptSsm;

        // Materialize row-contiguous copies before reading host pointers: axis-1 slice views keep the larger source axis-0 stride.
        // Enter the stream's engine above `mlx_vector_array_new` so direct Cooler callers outside `DiskTier.reading()`
        // never mix MLX vectors with Cooler tensors.
        const host = mlx.engine.enter(s);
        defer host.end();
        const src_arrs = [6]mlx.mlx_array{ xk, xv, xks, xkb, xvs, xvb };
        var contig: [6]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (contig) |arr| if (arr.ctx != null) {
            _ = mlx.mlx_array_free(arr);
        };
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        for (src_arrs, &contig) |src, *dst| {
            try mlx.check(mlx.mlx_contiguous(dst, src, false, s));
            _ = mlx.mlx_vector_array_append_value(eval_vec, dst.*);
        }
        try mlx.check(mlx.mlx_eval(eval_vec));

        const qk_ptr: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint32(contig[0]) orelse return error.DiskCacheCorruptSsm);
        const qv_ptr: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint32(contig[1]) orelse return error.DiskCacheCorruptSsm);
        const ks_ptr: [*]const u8 = @ptrCast(mlx.mlx_array_data_bfloat16(contig[2]) orelse return error.DiskCacheCorruptSsm);
        const kb_ptr: [*]const u8 = @ptrCast(mlx.mlx_array_data_bfloat16(contig[3]) orelse return error.DiskCacheCorruptSsm);
        const vs_ptr: [*]const u8 = @ptrCast(mlx.mlx_array_data_bfloat16(contig[4]) orelse return error.DiskCacheCorruptSsm);
        const vb_ptr: [*]const u8 = @ptrCast(mlx.mlx_array_data_bfloat16(contig[5]) orelse return error.DiskCacheCorruptSsm);

        const k_buf = try gpa.alloc(u8, total);
        defer gpa.free(k_buf);
        const v_buf = try gpa.alloc(u8, total);
        defer gpa.free(v_buf);
        const hdr = [_]u32{ LOOP_QKV_MAGIC, @intCast(e_cnt), @intCast(kv_h), @intCast(pos), @intCast(hd_q), @intCast(ng) };
        for (hdr, 0..) |hv, i| {
            std.mem.writeInt(u32, k_buf[i * 4 ..][0..4], hv, .little);
            std.mem.writeInt(u32, v_buf[i * 4 ..][0..4], hv, .little);
        }
        for (0..e_cnt) |e| {
            const dp = LOOP_QKV_HDR_BYTES + e * per_pass;
            reorderLoopQkvHeadPos(k_buf[dp .. dp + q_pass_bytes], qk_ptr[e * q_pass_bytes ..][0..q_pass_bytes], 1, kv_h, pos, hd_q * 4, false);
            reorderLoopQkvHeadPos(v_buf[dp .. dp + q_pass_bytes], qv_ptr[e * q_pass_bytes ..][0..q_pass_bytes], 1, kv_h, pos, hd_q * 4, false);
            reorderLoopQkvHeadPos(k_buf[dp + q_pass_bytes ..][0..sb_pass_bytes], ks_ptr[e * sb_pass_bytes ..][0..sb_pass_bytes], 1, kv_h, pos, ng * 2, false);
            reorderLoopQkvHeadPos(v_buf[dp + q_pass_bytes ..][0..sb_pass_bytes], vs_ptr[e * sb_pass_bytes ..][0..sb_pass_bytes], 1, kv_h, pos, ng * 2, false);
            reorderLoopQkvHeadPos(k_buf[dp + q_pass_bytes + sb_pass_bytes ..][0..sb_pass_bytes], kb_ptr[e * sb_pass_bytes ..][0..sb_pass_bytes], 1, kv_h, pos, ng * 2, false);
            reorderLoopQkvHeadPos(v_buf[dp + q_pass_bytes + sb_pass_bytes ..][0..sb_pass_bytes], vb_ptr[e * sb_pass_bytes ..][0..sb_pass_bytes], 1, kv_h, pos, ng * 2, false);
        }
        const ko = try mlx.newData(k_buf.ptr, &.{total_ci}, .uint8);
        errdefer _ = mlx.mlx_array_free(ko);
        const vo = try mlx.newData(v_buf.ptr, &.{total_ci}, .uint8);
        return .{ .k = ko, .v = vo };
    }

    if (mlx.mlx_array_dtype(xk) != .bfloat16 or mlx.mlx_array_dtype(xv) != .bfloat16) return error.DiskCacheCorruptSsm;
    const ksh = mlx.getShape(xk);
    const vsh = mlx.getShape(xv);
    if (ksh.len != 4 or vsh.len != 4 or !std.mem.eql(c_int, ksh, vsh)) return error.DiskCacheCorruptSsm;
    for (ksh) |d| if (d <= 0) return error.DiskCacheCorruptSsm;
    const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();
    const perm = [_]c_int{ 0, 2, 1, 3 };
    var kt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kt);
    var vt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vt);
    try mlx.check(mlx.mlx_transpose_axes(&kt, xk, &perm, 4, s));
    try mlx.check(mlx.mlx_transpose_axes(&vt, xv, &perm, 4, s));
    const ko = try materializedOwnedCopy(s, kt);
    errdefer _ = mlx.mlx_array_free(ko);
    const vo = try materializedOwnedCopy(s, vt);
    return .{ .k = ko, .v = vo };
}

fn packQuantKvSide(
    gpa: std.mem.Allocator,
    entries: []const trunk_mod.KVCacheEntry,
    is_keys: bool,
    keep_pos: usize,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();
    const e_cnt: u32 = @intCast(entries.len);
    const first_arr = if (is_keys) entries[0].keys.array else entries[0].values.array;
    const first_sc = if (is_keys) entries[0].keys_scales.array else entries[0].values_scales.array;
    const sh = mlx.getShape(first_arr);
    const ssh = mlx.getShape(first_sc);
    const kv_h: u32 = @intCast(sh[1]);
    const pos: u32 = @intCast(@min(keep_pos, entries[0].offset));
    const hd_q: u32 = @intCast(sh[3]);
    const ng: u32 = @intCast(ssh[3]);

    const q_elems = @as(usize, kv_h) * pos * hd_q;
    const sb_elems = @as(usize, kv_h) * pos * ng;
    const per_pass_bytes = q_elems * 4 + sb_elems * 2 + sb_elems * 2;
    const hdr_bytes: usize = 6 * 4;
    const total = hdr_bytes + @as(usize, e_cnt) * per_pass_bytes;
    const buf = try gpa.alloc(u8, total);
    defer gpa.free(buf);
    const hdr = [_]u32{ LOOP_QKV_MAGIC, e_cnt, kv_h, pos, hd_q, ng };
    for (hdr, 0..) |v, i| std.mem.writeInt(u32, buf[i * 4 ..][0..4], v, .little);

    var cursor: usize = hdr_bytes;
    for (entries) |ent| {
        const qa_full = if (is_keys) ent.keys.array else ent.values.array;
        const sa_full = if (is_keys) ent.keys_scales.array else ent.values_scales.array;
        const ba_full = if (is_keys) ent.keys_biases.array else ent.values_biases.array;

        var qa = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qa);
        var sa = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sa);
        var ba = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ba);
        try mlx.check(mlx.mlx_slice(&qa, qa_full, &.{ 0, 0, 0, 0 }, 4, &.{ 1, @intCast(kv_h), @intCast(pos), @intCast(hd_q) }, 4, &.{ 1, 1, 1, 1 }, 4, s));
        try mlx.check(mlx.mlx_slice(&sa, sa_full, &.{ 0, 0, 0, 0 }, 4, &.{ 1, @intCast(kv_h), @intCast(pos), @intCast(ng) }, 4, &.{ 1, 1, 1, 1 }, 4, s));
        try mlx.check(mlx.mlx_slice(&ba, ba_full, &.{ 0, 0, 0, 0 }, 4, &.{ 1, @intCast(kv_h), @intCast(pos), @intCast(ng) }, 4, &.{ 1, 1, 1, 1 }, 4, s));
        const qc = try materializedOwnedCopy(s, qa);
        defer _ = mlx.mlx_array_free(qc);
        const sc = try materializedOwnedCopy(s, sa);
        defer _ = mlx.mlx_array_free(sc);
        const bc = try materializedOwnedCopy(s, ba);
        defer _ = mlx.mlx_array_free(bc);
        try mlx.check(mlx.mlx_array_eval(qc));
        try mlx.check(mlx.mlx_array_eval(sc));
        try mlx.check(mlx.mlx_array_eval(bc));

        const q_ptr: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint32(qc) orelse return error.MlxError);
        const s_ptr: [*]const u8 = @ptrCast(mlx.mlx_array_data_bfloat16(sc) orelse return error.MlxError);
        const b_ptr: [*]const u8 = @ptrCast(mlx.mlx_array_data_bfloat16(bc) orelse return error.MlxError);
        @memcpy(buf[cursor .. cursor + q_elems * 4], q_ptr[0 .. q_elems * 4]);
        cursor += q_elems * 4;
        @memcpy(buf[cursor .. cursor + sb_elems * 2], s_ptr[0 .. sb_elems * 2]);
        cursor += sb_elems * 2;
        @memcpy(buf[cursor .. cursor + sb_elems * 2], b_ptr[0 .. sb_elems * 2]);
        cursor += sb_elems * 2;
    }
    const host = mlx.engine.enter(s);
    defer host.end();
    return mlx.newData(buf.ptr, &.{@intCast(total)}, .uint8);
}

fn packExtraKvSide(
    gpa: std.mem.Allocator,
    kv: *const KVCache,
    is_keys: bool,
    keep_pos: usize,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (kv.entries.len == 0 or !kv.entries[0].initialized or keep_pos == 0) return .{ .ctx = null };
    if (kv.config.scheme != .off) return packQuantKvSide(gpa, kv.entries, is_keys, keep_pos, s);
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    var slices = try gpa.alloc(mlx.mlx_array, kv.entries.len);
    defer {
        for (slices) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        gpa.free(slices);
    }
    @memset(slices, .{ .ctx = null });
    for (kv.entries, 0..) |ent, i| {
        const full = if (is_keys) ent.keys.array else ent.values.array;
        const sh = mlx.getShape(full);
        const pos: c_int = @intCast(@min(keep_pos, ent.offset));
        var sl = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(sl);
        try mlx.check(mlx.mlx_slice(&sl, full, &.{ 0, 0, 0, 0 }, 4, &.{ sh[0], sh[1], pos, sh[3] }, 4, &.{ 1, 1, 1, 1 }, 4, s));
        slices[i] = sl;
        _ = mlx.mlx_vector_array_append_value(vec, sl);
    }
    var cat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cat);
    try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 0, s));
    const owned = try materializedOwnedCopy(s, cat);
    _ = mlx.mlx_array_free(cat);
    return owned;
}

/// Compact 24-byte checkpoint header for SSD-offloaded looped extra-pass QSA KV:
/// stores logical pass count & token length instead of deep-cloning full `extra_kv` arrays in RAM.
pub const LOOP_OFFLOAD_MAGIC: u32 = 0x514F4646; // "QOFF"

fn packOffloadExtraKvMeta(e_cnt: usize, keep_pos: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    var hdr: [24]u8 = @splat(0);
    std.mem.writeInt(u32, hdr[0..4], LOOP_OFFLOAD_MAGIC, .little);
    std.mem.writeInt(u32, hdr[4..8], @intCast(e_cnt), .little);
    std.mem.writeInt(u32, hdr[8..12], @intCast(keep_pos), .little);
    const host = mlx.engine.enter(s);
    defer host.end();
    return mlx.newData(&hdr, &.{24}, .uint8);
}

/// Magic of the flat extra-pass GDN blob a PLE layer's `qsa_pooled` carries: that layer's
/// `aux_state` is its dilated-conv window, so the extra-pass conv and ssm stacks share one array.
const LOOP_GDN_BLOB_MAGIC: u32 = 0x314E4447; // "GDN1"

/// magic, passes, conv dims `[3]`, conv dtype, ssm dims `[4]`, ssm dtype — all u32 little-endian.
const LOOP_GDN_BLOB_HDR: usize = 12 * 4;

fn loopGdnBlobDtype(code: u32) ?mlx.mlx_dtype {
    return switch (code) {
        0 => .bfloat16,
        1 => .float32,
        else => null,
    };
}

fn loopGdnBlobDtypeCode(dt: mlx.mlx_dtype) ?u32 {
    return switch (dt) {
        .bfloat16 => 0,
        .float32 => 1,
        else => null,
    };
}

/// Is `arr` the flat extra-pass GDN blob, never a QSA pooled bank (always 3D bf16/f32)?
pub fn isLoopGdnBlob(arr: mlx.mlx_array) bool {
    if (arr.ctx == null) return false;
    if (mlx.mlx_array_dtype(arr) != .uint8 or mlx.mlx_array_ndim(arr) != 1) return false;
    if (mlx.mlx_array_size(arr) < LOOP_GDN_BLOB_HDR) return false;
    if (mlx.mlx_array_eval(arr) != 0) return false;
    const d = mlx.mlx_array_data_uint8(arr) orelse return false;
    return std.mem.readInt(u32, d[0..4], .little) == LOOP_GDN_BLOB_MAGIC;
}

/// Pack `le.extra_ssm`'s conv (`[E, K-1, C]`) and ssm (`[E, hv, dv, dk]`) stacks into one flat uint8 blob.
fn packLoopGdnBlob(le: *const LoopLayerExtra, s: mlx.mlx_stream) !mlx.mlx_array {
    if (le.extra_ssm.len == 0) return error.MlxError;
    const e_u32 = std.math.cast(u32, le.extra_ssm.len) orelse return error.MlxError;
    const e_ci = std.math.cast(c_int, le.extra_ssm.len) orelse return error.MlxError;
    const host = mlx.engine.enter(s);
    defer host.end();
    const cvec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(cvec);
    const svec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(svec);
    for (le.extra_ssm) |*xs| {
        if (xs.conv_state.ctx == null or xs.ssm_state.ctx == null) return error.MlxError;
        _ = mlx.mlx_vector_array_append_value(cvec, xs.conv_state);
        _ = mlx.mlx_vector_array_append_value(svec, xs.ssm_state);
    }
    var c_cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_cat);
    try mlx.check(mlx.mlx_concatenate_axis(&c_cat, cvec, 0, s));
    var s_cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(s_cat);
    try mlx.check(mlx.mlx_concatenate_axis(&s_cat, svec, 0, s));
    const csh = mlx.getShape(c_cat);
    const ssh = mlx.getShape(s_cat);
    if (csh.len != 3 or ssh.len != 4 or csh[0] != e_ci or ssh[0] != e_ci) return error.MlxError;
    if (csh[1] <= 0 or csh[2] <= 0 or ssh[1] <= 0 or ssh[2] <= 0 or ssh[3] <= 0) return error.MlxError;
    const cdt = loopGdnBlobDtypeCode(mlx.mlx_array_dtype(c_cat)) orelse return error.MlxError;
    const sdt = loopGdnBlobDtypeCode(mlx.mlx_array_dtype(s_cat)) orelse return error.MlxError;
    // `concatenate` on a 1-element vector (`T = 2` / `extra_passes == 1`) returns `arrays[0]` verbatim,
    // which may be a broadcast or strided view; force row-contiguous storage before reading raw bytes.
    var c_contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_contig);
    try mlx.check(mlx.mlx_contiguous(&c_contig, c_cat, false, s));
    var s_contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(s_contig);
    try mlx.check(mlx.mlx_contiguous(&s_contig, s_cat, false, s));
    try mlx.check(mlx.mlx_array_eval(c_contig));
    try mlx.check(mlx.mlx_array_eval(s_contig));
    const c_bytes = mlx.mlx_array_size(c_contig) * mlx.mlx_array_itemsize(c_contig);
    const s_bytes = mlx.mlx_array_size(s_contig) * mlx.mlx_array_itemsize(s_contig);
    const payload_bytes = std.math.add(usize, c_bytes, s_bytes) catch return error.MlxError;
    const total = std.math.add(usize, LOOP_GDN_BLOB_HDR, payload_bytes) catch return error.MlxError;
    const total_ci = std.math.cast(c_int, total) orelse return error.MlxError;
    const buf = try le.gpa.alloc(u8, total);
    defer le.gpa.free(buf);
    @memset(buf[0..LOOP_GDN_BLOB_HDR], 0);
    std.mem.writeInt(u32, buf[0..4], LOOP_GDN_BLOB_MAGIC, .little);
    std.mem.writeInt(u32, buf[4..8], e_u32, .little);
    for (0..3) |i| std.mem.writeInt(u32, buf[8 + i * 4 ..][0..4], @intCast(csh[i]), .little);
    std.mem.writeInt(u32, buf[20..24], cdt, .little);
    for (0..4) |i| std.mem.writeInt(u32, buf[24 + i * 4 ..][0..4], @intCast(ssh[i]), .little);
    std.mem.writeInt(u32, buf[40..44], sdt, .little);
    const cd = mlx.mlx_array_data_uint8(c_contig) orelse return error.MlxError;
    const sd = mlx.mlx_array_data_uint8(s_contig) orelse return error.MlxError;
    @memcpy(buf[LOOP_GDN_BLOB_HDR..][0..c_bytes], cd[0..c_bytes]);
    @memcpy(buf[LOOP_GDN_BLOB_HDR + c_bytes ..][0..s_bytes], sd[0..s_bytes]);
    return mlx.newData(buf.ptr, &[_]c_int{total_ci}, .uint8);
}

/// Unpack a flat extra-pass GDN blob into `le.extra_ssm`'s conv/ssm slots on stream `s`.
fn unpackLoopGdnBlob(le: *LoopLayerExtra, blob: mlx.mlx_array, s: mlx.mlx_stream) !void {
    if (!isLoopGdnBlob(blob)) return error.MlxError;
    const d = mlx.mlx_array_data_uint8(blob) orelse return error.MlxError;
    const e_cnt: usize = std.mem.readInt(u32, d[4..8], .little);
    if (e_cnt == 0 or e_cnt != le.extra_ssm.len) return error.MlxError;
    const e_ci = std.math.cast(c_int, e_cnt) orelse return error.MlxError;
    var csh: [3]c_int = undefined;
    for (0..3) |i| {
        const dim = std.math.cast(c_int, std.mem.readInt(u32, d[8 + i * 4 ..][0..4], .little)) orelse return error.MlxError;
        if (dim <= 0) return error.MlxError;
        csh[i] = dim;
    }
    const cdt = loopGdnBlobDtype(std.mem.readInt(u32, d[20..24], .little)) orelse return error.MlxError;
    var ssh: [4]c_int = undefined;
    for (0..4) |i| {
        const dim = std.math.cast(c_int, std.mem.readInt(u32, d[24 + i * 4 ..][0..4], .little)) orelse return error.MlxError;
        if (dim <= 0) return error.MlxError;
        ssh[i] = dim;
    }
    const sdt = loopGdnBlobDtype(std.mem.readInt(u32, d[40..44], .little)) orelse return error.MlxError;
    if (csh[0] != e_ci or ssh[0] != e_ci) return error.MlxError;
    const c_elems = std.math.mul(usize, std.math.mul(usize, @intCast(csh[1]), @intCast(csh[2])) catch return error.MlxError, e_cnt) catch return error.MlxError;
    const s_elems = std.math.mul(usize, std.math.mul(usize, std.math.mul(usize, @intCast(ssh[1]), @intCast(ssh[2])) catch return error.MlxError, @intCast(ssh[3])) catch return error.MlxError, e_cnt) catch return error.MlxError;
    const c_itemsize: usize = if (cdt == .float32) 4 else 2;
    const s_itemsize: usize = if (sdt == .float32) 4 else 2;
    const c_bytes = std.math.mul(usize, c_elems, c_itemsize) catch return error.MlxError;
    const s_bytes = std.math.mul(usize, s_elems, s_itemsize) catch return error.MlxError;
    const payload_bytes = std.math.add(usize, c_bytes, s_bytes) catch return error.MlxError;
    const total_bytes = std.math.add(usize, LOOP_GDN_BLOB_HDR, payload_bytes) catch return error.MlxError;
    if (total_bytes != mlx.mlx_array_size(blob)) return error.MlxError;
    const c_per = c_bytes / e_cnt;
    const s_per = s_bytes / e_cnt;
    const c_pass_sh = [_]c_int{ 1, csh[1], csh[2] };
    const s_pass_sh = [_]c_int{ 1, ssh[1], ssh[2], ssh[3] };
    const host = mlx.engine.enter(s);
    defer host.end();
    for (le.extra_ssm, 0..) |*xs, i| {
        const co = try mlx.newData(d + LOOP_GDN_BLOB_HDR + i * c_per, &c_pass_sh, cdt);
        errdefer _ = mlx.mlx_array_free(co);
        const so = try mlx.newData(d + LOOP_GDN_BLOB_HDR + c_bytes + i * s_per, &s_pass_sh, sdt);
        if (xs.conv_state.ctx != null) _ = mlx.mlx_array_free(xs.conv_state);
        if (xs.ssm_state.ctx != null) _ = mlx.mlx_array_free(xs.ssm_state);
        xs.conv_state = co;
        xs.ssm_state = so;
        xs.initialized = true;
    }
}

/// Packs all extra-pass GDN states and extra-pass QSA KV/history states from `entries` onto `cp`
/// so both RAM `HotPrefixCache` and SSD `DiskTier` persist & restore looped state losslessly.
pub fn attachLoopExtraToCheckpoint(cp: *SSMCheckpoint, entries: []const SSMCacheEntry, s: mlx.mlx_stream) !void {
    if (cp.layers.len != entries.len) return error.SsmCheckpointLayerMismatch;
    const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();
    var any = false;
    for (cp.layers, entries) |*dst, *src| {
        const le = loopExtraOfConst(src) orelse continue;
        if (le.extra_ssm.len == 0) continue;
        if (le.extra_kv) |*kv| {
            // Core QSA layer: pack extra-pass K/V into unused `dst.conv_state` / `dst.ssm_state`,
            // and stack axis-0 extra-pass QSA raw-key leftover onto `dst.aux_state` (and pooled onto `dst.qsa_pooled`).
            const is_offloaded = le.extra_ssm.len > 0 and qsaAccelConst(&le.extra_ssm[0]).offload_bound;
            if (dst.conv_state.ctx == null and dst.ssm_state.ctx == null and cp.pos > 0 and kv.entries.len > 0 and (kv.entries[0].initialized or is_offloaded)) {
                const pk = if (is_offloaded)
                    try packOffloadExtraKvMeta(kv.entries.len, cp.pos, s)
                else
                    try packExtraKvSide(le.gpa, kv, true, cp.pos, s);
                errdefer if (pk.ctx != null) {
                    _ = mlx.mlx_array_free(pk);
                };
                const pv = if (is_offloaded)
                    try packOffloadExtraKvMeta(kv.entries.len, cp.pos, s)
                else
                    try packExtraKvSide(le.gpa, kv, false, cp.pos, s);
                errdefer if (pv.ctx != null) {
                    _ = mlx.mlx_array_free(pv);
                };
                if (dst.conv_state.ctx != null) _ = mlx.mlx_array_free(dst.conv_state);
                if (dst.ssm_state.ctx != null) _ = mlx.mlx_array_free(dst.ssm_state);
                dst.conv_state = pk;
                dst.ssm_state = pv;
                dst.qsa_rows = @intCast(cp.pos);
                any = true;
            }
            if (dst.aux_state.ctx != null and mlx.getShape(dst.aux_state)[0] == 1) {
                const keep: c_int = @intCast(cp.pos);
                const vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(vec);
                _ = mlx.mlx_vector_array_append_value(vec, dst.aux_state);
                var extras = try le.gpa.alloc(mlx.mlx_array, le.extra_ssm.len);
                defer {
                    for (extras) |a| if (a.ctx != null) {
                        _ = mlx.mlx_array_free(a);
                    };
                    le.gpa.free(extras);
                }
                @memset(extras, .{ .ctx = null });
                var ok = true;
                for (le.extra_ssm, 0..) |*xs, i| {
                    if (xs.aux_state.ctx == null) {
                        ok = false;
                        break;
                    }
                    extras[i] = try qsaLeftoverAt(xs.aux_state, qsaHistoryRows(xs), keep, xs.qsa_ratio, s);
                    if (extras[i].ctx == null) {
                        ok = false;
                        break;
                    }
                    _ = mlx.mlx_vector_array_append_value(vec, extras[i]);
                }
                if (ok) {
                    var stacked = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(stacked);
                    try mlx.check(mlx.mlx_concatenate_axis(&stacked, vec, 0, s));
                    const owned = try materializedOwnedCopy(s, stacked);
                    _ = mlx.mlx_array_free(stacked);
                    _ = mlx.mlx_array_free(dst.aux_state);
                    dst.aux_state = owned;
                    any = true;
                }
            }
        } else if (dst.initialized and dst.aux_state.ctx != null and dst.qsa_pooled.ctx == null and
            dst.conv_state.ctx != null and mlx.mlx_array_size(dst.conv_state) > 0)
        {
            // PLE layer in the loop core: `aux_state` is the PLE dilated-conv window, so the
            // extra-pass conv `[E, K-1, C]` and ssm `[E, hv, dv, dk]` stacks share `qsa_pooled`
            // as one flat blob. `qsa_pooled` non-null also skips an already-populated checkpoint.
            var ok = true;
            for (le.extra_ssm) |*xs| {
                if (xs.conv_state.ctx == null or xs.ssm_state.ctx == null) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                dst.qsa_pooled = try packLoopGdnBlob(le, s);
                any = true;
            }
        } else if (dst.aux_state.ctx == null and dst.qsa_pooled.ctx == null and le.extra_ssm[0].conv_state.ctx != null and le.extra_ssm[0].ssm_state.ctx != null) {
            // Core GDN layer: stack `[E, K-1, C]` conv into `dst.aux_state` and `[E, hv, dv, dk]` ssm into `dst.qsa_pooled`.
            // Skip already-populated checkpoints so later `attachQsaHistoryToLatestMode` calls never overwrite
            // a checkpoint captured at `cp.pos = P` with `live`'s future `P + K` extra-pass states.
            const cvec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(cvec);
            const svec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(svec);
            var ok = true;
            for (le.extra_ssm) |*xs| {
                if (xs.conv_state.ctx == null or xs.ssm_state.ctx == null) {
                    ok = false;
                    break;
                }
                _ = mlx.mlx_vector_array_append_value(cvec, xs.conv_state);
                _ = mlx.mlx_vector_array_append_value(svec, xs.ssm_state);
            }
            if (ok) {
                var c_cat = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(c_cat);
                try mlx.check(mlx.mlx_concatenate_axis(&c_cat, cvec, 0, s));
                const c_own = try materializedOwnedCopy(s, c_cat);
                errdefer _ = mlx.mlx_array_free(c_own);

                var s_cat = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(s_cat);
                try mlx.check(mlx.mlx_concatenate_axis(&s_cat, svec, 0, s));
                const s_own = try materializedOwnedCopy(s, s_cat);

                if (dst.aux_state.ctx != null) _ = mlx.mlx_array_free(dst.aux_state);
                if (dst.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(dst.qsa_pooled);
                dst.aux_state = c_own;
                dst.qsa_pooled = s_own;
                any = true;
            }
        }
    }
    if (!any) return;
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    var n: usize = 0;
    for (cp.layers) |*l| {
        inline for (.{ l.conv_state, l.ssm_state, l.aux_state, l.qsa_pooled }) |arr| {
            if (arr.ctx != null) {
                _ = mlx.mlx_vector_array_append_value(vec, arr);
                n += 1;
            }
        }
    }
    if (n > 0) try mlx.check(mlx.mlx_eval(vec));
}

/// Unpacks any stashed extra-pass snapshot arrays on `entry` (left by `restoreQsaAux`) into its live
/// `extra_ssm` / `extra_kv` slots on stream `s`, and splits any axis-0 stacked `[1 + E, ...]` QSA
/// `aux_state`/`qsa_pooled` history (when `HotPrefixCache.restore` or `DiskTier` skipped `applyQsaHistoryAt`).
pub fn unpackPendingLoopExtra(entry: *SSMCacheEntry, s: mlx.mlx_stream) !void {
    const le = loopExtraOf(entry) orelse return;
    const has_blob = le.pending_a.ctx != null and le.pending_b.ctx == null and isLoopGdnBlob(le.pending_a);
    const has_pending = le.pending_a.ctx != null and le.pending_b.ctx != null;
    const has_stacked_qsa = le.extra_kv != null and entryHasStackedLoopQsa(entry, le.extra_ssm.len);
    if (!has_pending and !has_blob and !has_stacked_qsa) return;
    const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();

    if (has_blob) {
        defer le.clearPending();
        try unpackLoopGdnBlob(le, le.pending_a, s);
        return;
    }

    if (has_pending) {
        defer le.clearPending();
        if (!le.pending_is_qsa) {
            // Core GDN: pending_a = [E, K-1, C], pending_b = [E, hv, dv, dk]
            const csh = mlx.getShape(le.pending_a);
            const ssh = mlx.getShape(le.pending_b);
            if (csh.len != 3 or ssh.len != 4 or csh[0] <= 0 or ssh[0] <= 0 or
                @as(usize, @intCast(csh[0])) != le.extra_ssm.len or @as(usize, @intCast(ssh[0])) != le.extra_ssm.len)
                return error.MlxError;
            for (le.extra_ssm, 0..) |*xs, i| {
                const p: c_int = @intCast(i);
                var cv = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cv);
                try mlx.check(mlx.mlx_slice(&cv, le.pending_a, &.{ p, 0, 0 }, 3, &.{ p + 1, csh[1], csh[2] }, 3, &.{ 1, 1, 1 }, 3, s));
                const co = try materializedOwnedCopy(s, cv);
                errdefer _ = mlx.mlx_array_free(co);
                var sv = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sv);
                try mlx.check(mlx.mlx_slice(&sv, le.pending_b, &.{ p, 0, 0, 0 }, 4, &.{ p + 1, ssh[1], ssh[2], ssh[3] }, 4, &.{ 1, 1, 1, 1 }, 4, s));
                const so = try materializedOwnedCopy(s, sv);
                if (xs.conv_state.ctx != null) _ = mlx.mlx_array_free(xs.conv_state);
                if (xs.ssm_state.ctx != null) _ = mlx.mlx_array_free(xs.ssm_state);
                xs.conv_state = co;
                xs.ssm_state = so;
                xs.initialized = true;
            }
            return;
        }

        // Core QSA: unpack extra-pass K/V into `le.extra_kv`.
        if (le.extra_kv) |*kv| if (kv.entries.len > 0) {
            const a_is_u8 = mlx.mlx_array_dtype(le.pending_a) == .uint8 and mlx.mlx_array_ndim(le.pending_a) == 1;
            const b_is_u8 = mlx.mlx_array_dtype(le.pending_b) == .uint8 and mlx.mlx_array_ndim(le.pending_b) == 1;
            if (a_is_u8 != b_is_u8) return error.MlxError;
            if (a_is_u8) {
                // Quantized KV U8 pack: validate identical 24-byte header, positive dims, and exact byte length.
                try mlx.check(mlx.mlx_array_eval(le.pending_a));
                try mlx.check(mlx.mlx_array_eval(le.pending_b));
                const ka = mlx.mlx_array_data_uint8(le.pending_a) orelse return error.MlxError;
                const va = mlx.mlx_array_data_uint8(le.pending_b) orelse return error.MlxError;
                const klen = mlx.mlx_array_size(le.pending_a);
                const vlen = mlx.mlx_array_size(le.pending_b);
                if (klen < 24 or vlen != klen) return error.MlxError;
                if (!std.mem.eql(u8, ka[0..24], va[0..24])) return error.MlxError;
                const magic = std.mem.readInt(u32, ka[0..4], .little);
                if (magic == LOOP_OFFLOAD_MAGIC) {
                    if (klen != 24) return error.MlxError;
                    const e_cnt = std.mem.readInt(u32, ka[4..8], .little);
                    const pos = std.mem.readInt(u32, ka[8..12], .little);
                    if (e_cnt == 0 or pos == 0 or e_cnt != kv.entries.len) return error.MlxError;
                    for (kv.entries) |*ent| {
                        kv_cache.resetKVEntry(ent);
                        ent.offset = pos;
                        ent.initialized = false;
                        ent.shared_view = false;
                    }
                    kv.step = pos;
                    for (le.extra_ssm) |*xs| {
                        const xacc = qsaAccel(xs);
                        xacc.clearScoreBank();
                        try xacc.truncateOffload(pos);
                    }
                } else {
                    if (magic != LOOP_QKV_MAGIC) return error.MlxError;
                    const e_cnt = std.mem.readInt(u32, ka[4..8], .little);
                    const kv_h = std.mem.readInt(u32, ka[8..12], .little);
                    const pos = std.mem.readInt(u32, ka[12..16], .little);
                    const hd_q = std.mem.readInt(u32, ka[16..20], .little);
                    const ng = std.mem.readInt(u32, ka[20..24], .little);
                    if (e_cnt == 0 or kv_h == 0 or pos == 0 or hd_q == 0 or ng == 0) return error.MlxError;
                    if (e_cnt != kv.entries.len) return error.MlxError;
                    const q_elems = std.math.mul(usize, std.math.mul(usize, kv_h, pos) catch return error.MlxError, hd_q) catch return error.MlxError;
                    const sb_elems = std.math.mul(usize, std.math.mul(usize, kv_h, pos) catch return error.MlxError, ng) catch return error.MlxError;
                    const q_bytes = std.math.mul(usize, q_elems, 4) catch return error.MlxError;
                    const sb_bytes = std.math.mul(usize, sb_elems, 2) catch return error.MlxError;
                    const per_pass = std.math.add(usize, q_bytes, std.math.mul(usize, sb_bytes, 2) catch return error.MlxError) catch return error.MlxError;
                    const total = std.math.add(usize, 24, std.math.mul(usize, e_cnt, per_pass) catch return error.MlxError) catch return error.MlxError;
                    if (total != klen) return error.MlxError;
                    var cur: usize = 24;
                    const host = mlx.engine.enter(s);
                    defer host.end();
                    for (kv.entries) |*ent| {
                        kv_cache.resetKVEntry(ent);
                        const q_sh = [_]c_int{ 1, @intCast(kv_h), @intCast(pos), @intCast(hd_q) };
                        const sb_sh = [_]c_int{ 1, @intCast(kv_h), @intCast(pos), @intCast(ng) };
                        ent.keys = .{ .array = try mlx.newData(ka + cur, &q_sh, .uint32) };
                        ent.values = .{ .array = try mlx.newData(va + cur, &q_sh, .uint32) };
                        cur += q_bytes;
                        ent.keys_scales = .{ .array = try mlx.newData(ka + cur, &sb_sh, .bfloat16) };
                        ent.values_scales = .{ .array = try mlx.newData(va + cur, &sb_sh, .bfloat16) };
                        cur += sb_bytes;
                        ent.keys_biases = .{ .array = try mlx.newData(ka + cur, &sb_sh, .bfloat16) };
                        ent.values_biases = .{ .array = try mlx.newData(va + cur, &sb_sh, .bfloat16) };
                        cur += sb_bytes;
                        ent.offset = pos;
                        ent.initialized = true;
                        ent.shared_view = false;
                    }
                    kv.step = pos;
                }
            } else {
                // Dense BF16 [E, kv_h, pos, hd].
                const ksh = mlx.getShape(le.pending_a);
                const vsh = mlx.getShape(le.pending_b);
                if (mlx.mlx_array_dtype(le.pending_a) != mlx.mlx_array_dtype(le.pending_b) or
                    ksh.len != 4 or vsh.len != 4 or !std.mem.eql(c_int, ksh, vsh) or
                    ksh[0] <= 0 or ksh[2] <= 0 or @as(usize, @intCast(ksh[0])) != kv.entries.len)
                    return error.MlxError;
                const pos: usize = @intCast(ksh[2]);
                for (kv.entries, 0..) |*ent, i| {
                    const p: c_int = @intCast(i);
                    var kv_k = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(kv_k);
                    try mlx.check(mlx.mlx_slice(&kv_k, le.pending_a, &.{ p, 0, 0, 0 }, 4, &.{ p + 1, ksh[1], ksh[2], ksh[3] }, 4, &.{ 1, 1, 1, 1 }, 4, s));
                    const ko = try materializedOwnedCopy(s, kv_k);
                    errdefer _ = mlx.mlx_array_free(ko);
                    var kv_v = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(kv_v);
                    try mlx.check(mlx.mlx_slice(&kv_v, le.pending_b, &.{ p, 0, 0, 0 }, 4, &.{ p + 1, vsh[1], vsh[2], vsh[3] }, 4, &.{ 1, 1, 1, 1 }, 4, s));
                    const vo = try materializedOwnedCopy(s, kv_v);
                    kv_cache.resetKVEntry(ent);
                    ent.keys = .{ .array = ko };
                    ent.values = .{ .array = vo };
                    ent.offset = pos;
                    ent.initialized = true;
                    ent.shared_view = false;
                }
                kv.step = pos;
            }
        };
    }

    // Split any axis-0 stacked `[1 + E, ...]` QSA `qsa_pooled` / `aux_state` restored directly from a
    // latest checkpoint (RAM `HotPrefixCache.restore` when `qsaHistorySource == null`, or SSD with no overlay).
    if (has_stacked_qsa) {
        const want: c_int = @intCast(1 + le.extra_ssm.len);
        const acc = qsaAccel(entry);
        const hist_rows = entry.qsa_hist_rows;
        const ratio = entry.qsa_ratio;

        if (entry.qsa_pooled.ctx != null) {
            const ps = mlx.getShape(entry.qsa_pooled);
            if (ps.len == 3 and ps[0] == want) {
                const src_pooled = entry.qsa_pooled;
                defer _ = mlx.mlx_array_free(src_pooled);
                entry.qsa_pooled = .{ .ctx = null };
                acc.pooled_buf.deinit();
                acc.pooled_buf = .none;
                acc.pooled_blocks = 0;
                acc.clearScoreBank();

                var p0 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(p0);
                try mlx.check(mlx.mlx_slice(&p0, src_pooled, &.{ 0, 0, 0 }, 3, &.{ 1, ps[1], ps[2] }, 3, &.{ 1, 1, 1 }, 3, s));
                entry.qsa_pooled = try materializedOwnedCopy(s, p0);
                acc.pooled_blocks = ps[1];

                for (le.extra_ssm, 0..) |*xs, pi| {
                    const p_row: c_int = @intCast(pi + 1);
                    const xacc = qsaAccel(xs);
                    xacc.pooled_buf.deinit();
                    xacc.pooled_buf = .none;
                    xacc.pooled_blocks = 0;
                    xacc.clearScoreBank();
                    if (xs.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(xs.qsa_pooled);
                    xs.qsa_pooled = .{ .ctx = null };
                    var pv = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(pv);
                    try mlx.check(mlx.mlx_slice(&pv, src_pooled, &.{ p_row, 0, 0 }, 3, &.{ p_row + 1, ps[1], ps[2] }, 3, &.{ 1, 1, 1 }, 3, s));
                    xs.qsa_pooled = try materializedOwnedCopy(s, pv);
                    xs.qsa_ratio = ratio;
                    xs.qsa_hist_rows = hist_rows;
                    xacc.pooled_blocks = ps[1];
                }
            }
        }

        if (entry.aux_state.ctx != null) {
            const ash = mlx.getShape(entry.aux_state);
            if (ash.len == 3 and ash[0] == want) {
                const src_aux = entry.aux_state;
                defer _ = mlx.mlx_array_free(src_aux);
                entry.aux_state = .{ .ctx = null };
                acc.key_buf.deinit();
                acc.key_buf = .none;
                acc.key_rows = 0;
                acc.clearScoreBank();

                if (ash[1] > 0) {
                    var a0 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(a0);
                    try mlx.check(mlx.mlx_slice(&a0, src_aux, &.{ 0, 0, 0 }, 3, &.{ 1, ash[1], ash[2] }, 3, &.{ 1, 1, 1 }, 3, s));
                    entry.aux_state = try materializedOwnedCopy(s, a0);
                    acc.key_rows = ash[1];
                }

                for (le.extra_ssm, 0..) |*xs, pi| {
                    const p_row: c_int = @intCast(pi + 1);
                    const xacc = qsaAccel(xs);
                    xacc.key_buf.deinit();
                    xacc.key_buf = .none;
                    xacc.key_rows = 0;
                    xacc.clearScoreBank();
                    if (xs.aux_state.ctx != null) _ = mlx.mlx_array_free(xs.aux_state);
                    xs.aux_state = .{ .ctx = null };
                    if (ash[1] > 0) {
                        var av = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(av);
                        try mlx.check(mlx.mlx_slice(&av, src_aux, &.{ p_row, 0, 0 }, 3, &.{ p_row + 1, ash[1], ash[2] }, 3, &.{ 1, 1, 1 }, 3, s));
                        xs.aux_state = try materializedOwnedCopy(s, av);
                        xacc.key_rows = ash[1];
                    }
                    xs.qsa_ratio = ratio;
                    xs.qsa_hist_rows = hist_rows;
                }
            }
        }
    }
}

const empty_qsa_accel: QsaEntryAccel = .{};

pub const qsa_accel_vtable: ssm_cache.AuxVTable = .{
    .append_eval = struct {
        fn f(raw: *const anyopaque, vec: mlx.mlx_vector_array) void {
            const acc: *const QsaEntryAccel = @ptrCast(@alignCast(raw));
            inline for (.{ acc.key_buf.array, acc.pooled_buf.array, acc.score_bank, acc.score_buf.array }) |arr| {
                if (arr.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, arr);
            }
            if (acc.loop_extra) |le| le.appendEval(vec);
        }
    }.f,
    .zero_fixed = struct {
        fn f(raw: *anyopaque) void {
            const acc: *QsaEntryAccel = @ptrCast(@alignCast(raw));
            acc.key_alt = .none;
            acc.pooled_alt = .none;
        }
    }.f,
    .free_fixed = struct {
        fn f(raw: *anyopaque) void {
            const acc: *QsaEntryAccel = @ptrCast(@alignCast(raw));
            acc.key_alt.deinit();
            acc.pooled_alt.deinit();
            if (acc.loop_extra) |le| le.freeFixed();
        }
    }.f,
    .free_state = struct {
        fn f(raw: *anyopaque) void {
            const acc: *QsaEntryAccel = @ptrCast(@alignCast(raw));
            acc.freeBuffers();
        }
    }.f,
    .free_spec_capture = struct {
        fn f(raw: *anyopaque) void {
            const acc: *QsaEntryAccel = @ptrCast(@alignCast(raw));
            if (acc.loop_extra) |le| le.freeSpecCaptures();
        }
    }.f,
    .entry_aux_bytes = qsaEntryAuxBytes,
    .key_rows = struct {
        fn f(raw: *const anyopaque) c_int {
            const acc: *const QsaEntryAccel = @ptrCast(@alignCast(raw));
            return acc.key_rows;
        }
    }.f,
};

pub fn qsaAccel(e: *SSMCacheEntry) *QsaEntryAccel {
    return e.aux_ext.init(QsaEntryAccel, &qsa_accel_vtable);
}

pub fn qsaAccelConst(e: *const SSMCacheEntry) *const QsaEntryAccel {
    return e.aux_ext.getConst(QsaEntryAccel, &qsa_accel_vtable) orelse &empty_qsa_accel;
}

pub fn qsaAccelSlot(v: QsaEntryAccel) ssm_cache.AuxSlot {
    var slot: ssm_cache.AuxSlot = .{};
    slot.init(QsaEntryAccel, &qsa_accel_vtable).* = v;
    return slot;
}

pub fn clearQsaReservation(e: *SSMCacheEntry) void {
    const acc = e.aux_ext.get(QsaEntryAccel, &qsa_accel_vtable) orelse return;
    acc.reserve_rows = 0;
    acc.end_rows = 0;
}

pub fn qsaEntryAuxBytes(e: *const SSMCacheEntry) u64 {
    const acc = qsaAccelConst(e);
    const loop_bytes: u64 = if (acc.loop_extra) |le| le.bytes() else 0;
    return qsaRawKeyBytes(e) +
        arrayBytes(if (acc.pooled_buf.array.ctx != null) acc.pooled_buf.array else e.qsa_pooled) +
        arrayBytes(if (acc.score_buf.array.ctx != null) acc.score_buf.array else acc.score_bank) +
        loop_bytes;
}

fn tryStashPendingLoop(dst: *SSMCacheEntry, a: *mlx.mlx_array, b: *mlx.mlx_array, is_qsa: bool, pos: usize) !void {
    const acc = qsaAccel(dst);
    const le = acc.loop_extra orelse blk: {
        const fresh = try allocLoopLayerExtra(std.heap.c_allocator, 0, null);
        acc.loop_extra = fresh;
        break :blk fresh;
    };
    le.clearPending();
    le.pending_a = a.*;
    le.pending_b = b.*;
    le.pending_is_qsa = is_qsa;
    le.pending_pos = pos;
    a.* = .{ .ctx = null };
    b.* = .{ .ctx = null };
}

fn stashPendingLoop(dst: *SSMCacheEntry, a: *mlx.mlx_array, b: *mlx.mlx_array, is_qsa: bool, pos: usize) void {
    tryStashPendingLoop(dst, a, b, is_qsa, pos) catch return;
}

fn stashPendingBlob(dst: *SSMCacheEntry, blob: *mlx.mlx_array) void {
    const acc = qsaAccel(dst);
    const le = acc.loop_extra orelse blk: {
        const fresh = allocLoopLayerExtra(std.heap.c_allocator, 0, null) catch return;
        acc.loop_extra = fresh;
        break :blk fresh;
    };
    le.clearPending();
    le.pending_a = blob.*;
    blob.* = .{ .ctx = null };
}

fn restoreQsaAux(dst: *SSMCacheEntry, snap: *const SSMCacheEntrySnapshot) void {
    // 0. PLE layer in the loop core: `aux_state` is the PLE dilated-conv window (left where
    //    `ssmRestoreWith` put it) and `qsa_pooled` is the flat extra-pass GDN blob. Stash the blob
    //    for `unpackPendingLoopExtra` so it never reads as a QSA pooled bank.
    if (snap.aux_state.ctx != null and isLoopGdnBlob(snap.qsa_pooled)) {
        stashPendingBlob(dst, &dst.qsa_pooled);
        return;
    }
    // 1. Loop core GDN layer: `snap.initialized` + non-empty `conv_state` with extra 3D conv in `aux_state`
    //    and extra 4D ssm (`[E, hv, dv, dk]`) in `qsa_pooled` (QSA pooled banks are always 3D `[B, blocks, idx_hd]`).
    if (snap.initialized and snap.conv_state.ctx != null and mlx.mlx_array_size(snap.conv_state) > 0 and
        snap.aux_state.ctx != null and snap.qsa_pooled.ctx != null and mlx.mlx_array_ndim(snap.qsa_pooled) == 4)
    {
        stashPendingLoop(dst, &dst.aux_state, &dst.qsa_pooled, false, 0);
        return;
    }
    // 2. Loop core QSA layer: `!snap.initialized` with extra K/V packed in `conv_state` / `ssm_state`.
    if (!snap.initialized and snap.qsa_rows > 0 and snap.conv_state.ctx != null and snap.ssm_state.ctx != null) {
        stashPendingLoop(dst, &dst.conv_state, &dst.ssm_state, true, @intCast(snap.qsa_rows));
    }
    if (snap.aux_state.ctx == null and snap.qsa_pooled.ctx == null) return;
    const acc = qsaAccel(dst);
    if (snap.aux_state.ctx != null) {
        const sh = mlx.getShape(dst.aux_state);
        acc.key_rows = if (sh.len >= 2) sh[1] else 0;
    }
    if (snap.qsa_pooled.ctx != null) {
        const ps = mlx.getShape(dst.qsa_pooled);
        acc.pooled_blocks = if (ps.len >= 2) ps[1] else 0;
    }
}

fn rollbackQsaAux(entry: *SSMCacheEntry, accepted: u32, verify_len: u32, s: mlx.mlx_stream) !void {
    const has_qsa = entry.aux_state.ctx != null or entry.qsa_pooled.ctx != null;
    var qsa_keep: ?c_int = null;
    if (has_qsa) {
        const hist = qsaHistoryRows(entry);
        const keep: c_int = hist - @as(c_int, @intCast(verify_len)) + @as(c_int, @intCast(1 + accepted));
        qsa_keep = keep;
        if (!try qsaResliceToKeep(entry, keep, s)) {
            const ratio = @max(entry.qsa_ratio, 1);
            if (entry.aux_state.ctx == null) {
                if (keep < 0 or keep > hist or @mod(keep, ratio) != 0) return error.QsaRollbackBeyondRing;
                if (mlx.engine.isStream(s) and @import("../tensor/plan/plan_api.zig").arenaActive()) {
                    core.setRefusal("qsa.rollbackQsaAux: fallback pooled materialization refused during an active arena execution");
                    return error.FixedBlocksHeld;
                }
                try truncatePooled(&entry.qsa_pooled, keep, entry.qsa_ratio, s, true);
                entry.qsa_hist_rows = keep;
                const acc = qsaAccel(entry);
                acc.pooled_buf.deinit();
                acc.pooled_buf = .none;
                acc.pooled_blocks = if (entry.qsa_pooled.ctx != null) mlx.getShape(entry.qsa_pooled)[1] else 0;
                acc.clearScoreBank();
            } else {
                const ks = mlx.getShape(entry.aux_state);
                const drop_tail = hist - keep;
                // A slice past the ring's own start clamps to empty instead of failing, and a ring
                // that drops below `keep % ratio` loses the leftover needed to re-pool the tail block.
                if (keep < 0 or drop_tail < 0 or drop_tail > ks[1]) return error.QsaRollbackBeyondRing;
                const new_held = ks[1] - drop_tail;
                if (new_held < @mod(keep, ratio)) return error.QsaRollbackBeyondRing;
                if (mlx.engine.isStream(s) and @import("../tensor/plan/plan_api.zig").arenaActive()) {
                    core.setRefusal("qsa.rollbackQsaAux: fallback aux materialization refused during an active arena execution");
                    return error.FixedBlocksHeld;
                }
                const owned: mlx.mlx_array = if (new_held > 0) blk: {
                    const start = [_]c_int{ 0, 0, 0 };
                    const stop = [_]c_int{ ks[0], new_held, ks[2] };
                    const strides = [_]c_int{ 1, 1, 1 };
                    var view = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(view);
                    try mlx.check(mlx.mlx_slice(&view, entry.aux_state, &start, 3, &stop, 3, &strides, 3, s));
                    break :blk try materializedOwnedCopy(s, view);
                } else .{ .ctx = null };
                errdefer if (owned.ctx != null) {
                    _ = mlx.mlx_array_free(owned);
                };
                try truncatePooled(&entry.qsa_pooled, keep, entry.qsa_ratio, s, true);
                const pooled = entry.qsa_pooled;
                entry.qsa_pooled = .{ .ctx = null };
                // Preserve `loop_extra` and offload binding across ring reslice (only free pass-0 QSA buffers).
                const saved_loop = if (entry.aux_ext.get(QsaEntryAccel, &qsa_accel_vtable)) |acc| blk: {
                    const le = acc.loop_extra;
                    acc.loop_extra = null;
                    break :blk le;
                } else null;
                const SavedOffload = struct {
                    bound: bool = false,
                    slot: u8 = 0,
                    ord: u8 = 0,
                    ctx: ?*anyopaque = null,
                    vt: ?*const OffloadVTable = null,
                };
                const saved_offload: SavedOffload = if (entry.aux_ext.get(QsaEntryAccel, &qsa_accel_vtable)) |acc| blk: {
                    const so: SavedOffload = .{
                        .bound = acc.offload_bound,
                        .slot = acc.offload_slot,
                        .ord = acc.offload_ord,
                        .ctx = acc.offload_ctx,
                        .vt = acc.offload_vt,
                    };
                    acc.offload_bound = false;
                    acc.offload_ctx = null;
                    acc.offload_vt = null;
                    break :blk so;
                } else .{};
                ssmFreeQsaState(entry);
                if (saved_loop) |le| qsaAccel(entry).loop_extra = le;
                if (saved_offload.bound) {
                    qsaAccel(entry).bindOffload(saved_offload.ctx.?, saved_offload.vt.?, saved_offload.slot, saved_offload.ord);
                }
                entry.qsa_pooled = pooled;
                entry.aux_state = owned;
                qsaAccel(entry).key_rows = new_held;
                entry.qsa_hist_rows = keep;
                qsaAccel(entry).pooled_blocks = if (entry.qsa_pooled.ctx != null) mlx.getShape(entry.qsa_pooled)[1] else 0;
            }
        }
        // Atomic SSD KV offload truncation AFTER `QsaRollbackBeyondRing` validation & stale bank clearing.
        if (entry.aux_ext.getConst(QsaEntryAccel, &qsa_accel_vtable)) |acc| {
            try acc.truncateOffload(@intCast(@max(keep, 0)));
        }
    }
    // Roll back extra-pass QSA KV/history on this layer and any linked core GDN peers.
    if (loopExtraOf(entry)) |le| {
        if (le.extra_kv) |*kv| {
            var max_off: usize = kv.step;
            for (kv.entries) |ke| max_off = @max(max_off, ke.offset);
            const drop_tokens: usize = @as(usize, verify_len) -| (@as(usize, 1) + accepted);
            const keep_pos: usize = if (qsa_keep) |k| @intCast(@max(k, 0)) else max_off -| drop_tokens;
            if (max_off > keep_pos) {
                kv.step = max_off;
                try kv.truncate(keep_pos, s);
            }
            for (le.extra_ssm) |*xs| {
                if (ssmAuxIsQsaHistory(xs)) try rollbackQsaAux(xs, accepted, verify_len, s);
            }
        }
        for (le.rollback_gdn_peers) |peer_opt| {
            const peer = peer_opt orelse continue;
            for (peer.extra_ssm) |*xs| {
                try ssmRollbackFromCapture(xs, accepted, verify_len, s);
            }
        }
    }
}

fn captureQsaAuxHistory(src: *const SSMCacheEntry, pos: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    return qsaLeftoverAt(src.aux_state, qsaHistoryRows(src), @intCast(pos), src.qsa_ratio, s);
}

pub const ssm_hooks: ssm_cache.AuxHooks = .{
    .history_rows = qsaHistoryRows,
    .is_aux_history = ssmAuxIsQsaHistory,
    .free_aux_state = ssmFreeQsaState,
    .entry_aux_bytes = qsaEntryAuxBytes,
    .restore_aux = restoreQsaAux,
    .rollback_aux = rollbackQsaAux,
    .capture_aux_history = captureQsaAuxHistory,
};

pub const VerifyQsaSaved = struct {
    pub const SavedPooled = union(enum) {
        /// Snapshot owns the pooled blocks directly (or `.ctx == null` when `keep_blocks == 0`).
        owned: mlx.mlx_array,
        /// `capture` dropped `snap.qsa_pooled` so `pooled_buf` kept sole ownership for in-place appends;
        /// `restore` re-slices `pooled_buf` (swapping back from `pooled_alt` if verify swapped them).
        reslice_buf: struct { buf_ctx: ?*anyopaque, blocks: c_int },
    };
    pub const LoopKvMark = struct { offset: usize, initialized: bool };
    pub const LoopExtraSsm = struct {
        snap: SSMCacheEntrySnapshot,
        qsa: VerifyQsaSaved,
    };
    pub const LoopExtraSaved = struct {
        allocator: std.mem.Allocator,
        kv_marks: []LoopKvMark = &.{},
        kv_step: usize = 0,
        has_kv: bool = false,
        ssm: []LoopExtraSsm = &.{},

        pub fn deinit(self: *LoopExtraSaved) void {
            if (self.kv_marks.len > 0) self.allocator.free(self.kv_marks);
            for (self.ssm) |*saved| {
                ssm_cache.ssmSnapshotDeinit(&saved.snap);
                verifyQsaDeinitBase(&saved.qsa);
            }
            if (self.ssm.len > 0) self.allocator.free(self.ssm);
            self.allocator.destroy(self);
        }
    };

    key_buf_ctx: ?*anyopaque = null,
    pooled: SavedPooled = .{ .owned = .{ .ctx = null } },
    loop_extra: ?*LoopExtraSaved = null,
};

fn verifyQsaCaptureBase(entry: *const SSMCacheEntry, snap: *SSMCacheEntrySnapshot) VerifyQsaSaved {
    const acc = qsaAccelConst(entry);
    const keep_blocks: c_int = if (snap.qsa_ratio > 0) @divTrunc(snap.qsa_rows, snap.qsa_ratio) else 0;
    // Pre-allocated `pooled_buf` is append-only across a verify forward (like KV):
    // drop the snapshot's handle only when `pooled_buf` actually backs `keep_blocks`,
    // so the forward retains sole ownership and `restore` can safely re-slice it.
    const can_reslice_pooled = acc.pooled_buf.array.ctx != null and
        (keep_blocks == 0 or (snap.qsa_pooled.ctx != null and
            acc.pooled_blocks == keep_blocks and
            mlx.getShape(snap.qsa_pooled)[1] == keep_blocks and
            mlx.getShape(acc.pooled_buf.array)[1] >= keep_blocks));
    const pooled: VerifyQsaSaved.SavedPooled = if (can_reslice_pooled) blk: {
        if (snap.qsa_pooled.ctx != null) {
            _ = mlx.mlx_array_free(snap.qsa_pooled);
            snap.qsa_pooled = .{ .ctx = null };
        }
        break :blk .{ .reslice_buf = .{ .buf_ctx = acc.pooled_buf.array.ctx, .blocks = keep_blocks } };
    } else blk: {
        const owned = snap.qsa_pooled;
        snap.qsa_pooled = .{ .ctx = null };
        break :blk .{ .owned = owned };
    };
    return .{
        .key_buf_ctx = acc.key_buf.array.ctx,
        .pooled = pooled,
    };
}

pub fn verifyQsaCapture(allocator: std.mem.Allocator, entry: *const SSMCacheEntry, snap: *SSMCacheEntrySnapshot, s: mlx.mlx_stream) !VerifyQsaSaved {
    var out = verifyQsaCaptureBase(entry, snap);
    errdefer verifyQsaDeinitBase(&out);
    const le = loopExtraOfConst(entry) orelse return out;
    const has_kv = le.extra_kv != null;
    if (!has_kv and le.extra_ssm.len == 0) return out;

    const saved_le = try allocator.create(VerifyQsaSaved.LoopExtraSaved);
    errdefer allocator.destroy(saved_le);
    saved_le.* = .{ .allocator = allocator, .has_kv = has_kv };

    if (le.extra_kv) |kv| {
        saved_le.kv_step = kv.step;
        if (kv.entries.len > 0) {
            saved_le.kv_marks = try allocator.alloc(VerifyQsaSaved.LoopKvMark, kv.entries.len);
            for (kv.entries, saved_le.kv_marks) |ke, *mark| {
                mark.* = .{ .offset = ke.offset, .initialized = ke.initialized };
            }
        }
    }
    errdefer if (saved_le.kv_marks.len > 0) allocator.free(saved_le.kv_marks);

    if (le.extra_ssm.len > 0) {
        const extra_states = try allocator.alloc(VerifyQsaSaved.LoopExtraSsm, le.extra_ssm.len);
        var captured: usize = 0;
        errdefer {
            for (extra_states[0..captured]) |*es| {
                ssm_cache.ssmSnapshotDeinit(&es.snap);
                verifyQsaDeinitBase(&es.qsa);
            }
            allocator.free(extra_states);
        }
        for (le.extra_ssm, extra_states) |*xe, *es| {
            var xsnap = ssm_cache.ssmSnapshotWith(xe, s, &ssm_hooks);
            const xqsa = verifyQsaCaptureBase(xe, &xsnap);
            es.* = .{ .snap = xsnap, .qsa = xqsa };
            captured += 1;
        }
        saved_le.ssm = extra_states;
    }
    out.loop_extra = saved_le;
    return out;
}

fn verifyQsaRestoreBase(entry: *SSMCacheEntry, saved: *VerifyQsaSaved, s: mlx.mlx_stream) void {
    const has_aux = entry.aux_state.ctx != null or entry.qsa_pooled.ctx != null or
        saved.key_buf_ctx != null or
        (switch (saved.pooled) {
            .reslice_buf => true,
            .owned => |a| a.ctx != null,
        }) or
        entry.aux_ext.raw.vtable != null;
    if (!has_aux) return;
    const acc = qsaAccel(entry);
    if (entry.aux_state.ctx == null) {
        acc.key_rows = 0;
    } else if (acc.key_buf.array.ctx != null and acc.key_buf.array.ctx == saved.key_buf_ctx) {
        acc.key_rows = mlx.getShape(entry.aux_state)[1];
    } else if (saved.key_buf_ctx != null and acc.key_alt.array.ctx == saved.key_buf_ctx) {
        std.mem.swap(@TypeOf(acc.key_buf), &acc.key_buf, &acc.key_alt);
        acc.key_rows = mlx.getShape(entry.aux_state)[1];
    } else if (acc.key_buf.array.ctx == null) {
        acc.key_rows = mlx.getShape(entry.aux_state)[1];
    } else {
        acc.key_rows = 0;
    }
    switch (saved.pooled) {
        .reslice_buf => |rb| {
            if (acc.pooled_buf.array.ctx != rb.buf_ctx and rb.buf_ctx != null and acc.pooled_alt.array.ctx == rb.buf_ctx) {
                std.mem.swap(@TypeOf(acc.pooled_buf), &acc.pooled_buf, &acc.pooled_alt);
            }
            if (entry.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(entry.qsa_pooled);
            entry.qsa_pooled = .{ .ctx = null };
            acc.pooled_blocks = 0;
            if (rb.blocks > 0 and acc.pooled_buf.array.ctx != null and mlx.getShape(acc.pooled_buf.array)[1] >= rb.blocks) {
                const owned = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
                defer if (owned) |w| w.end();
                const sh = mlx.getShape(acc.pooled_buf.array);
                var view = mlx.mlx_array_new();
                if (mlx.mlx_slice(&view, acc.pooled_buf.array, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ sh[0], rb.blocks, sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s) == 0) {
                    entry.qsa_pooled = view;
                    acc.pooled_blocks = rb.blocks;
                } else {
                    _ = mlx.mlx_array_free(view);
                }
            }
        },
        .owned => |*owned_pooled| {
            if (entry.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(entry.qsa_pooled);
            entry.qsa_pooled = owned_pooled.*;
            owned_pooled.* = .{ .ctx = null };
            acc.pooled_blocks = if (acc.pooled_buf.array.ctx != null)
                0
            else if (entry.qsa_pooled.ctx != null)
                mlx.getShape(entry.qsa_pooled)[1]
            else
                0;
        },
    }
    if (acc.score_bank.ctx != null) _ = mlx.mlx_array_free(acc.score_bank);
    acc.score_bank = .{ .ctx = null };
    acc.score_blocks = 0;
}

pub fn verifyQsaRestore(entry: *SSMCacheEntry, saved: *VerifyQsaSaved, s: mlx.mlx_stream) void {
    verifyQsaRestoreBase(entry, saved, s);
    const saved_le = saved.loop_extra orelse return;
    const le = loopExtraOf(entry) orelse return;
    if (saved_le.has_kv) {
        if (le.extra_kv) |*kv| {
            if (kv.entries.len == saved_le.kv_marks.len) {
                for (kv.entries, saved_le.kv_marks) |*current, mark| {
                    if (!mark.initialized) {
                        kv_cache.freeKVEntry(current);
                        current.* = kv_cache.newEmptyKVEntry();
                    } else {
                        inline for (.{ "key_view", "value_view", "key_scales_view", "key_biases_view", "value_scales_view", "value_biases_view" }) |field| {
                            _ = mlx.mlx_array_free(@field(current, field));
                            @field(current, field) = mlx.mlx_array_new();
                        }
                    }
                    current.offset = mark.offset;
                }
            }
            kv.step = saved_le.kv_step;
        }
    }
    if (le.extra_ssm.len == saved_le.ssm.len) {
        for (le.extra_ssm, saved_le.ssm) |*xe, *xsaved| {
            if (xe.conv_state.ctx != null) _ = mlx.mlx_array_free(xe.conv_state);
            if (xe.ssm_state.ctx != null) _ = mlx.mlx_array_free(xe.ssm_state);
            ssmFreeSpecCapture(xe);
            xe.conv_state = xsaved.snap.conv_state;
            xe.ssm_state = xsaved.snap.ssm_state;
            xsaved.snap.conv_state = .{ .ctx = null };
            xsaved.snap.ssm_state = .{ .ctx = null };
            xe.initialized = xsaved.snap.initialized;
            xe.ple_prev = xsaved.snap.ple_prev;
            xe.ple_prev_valid = xsaved.snap.ple_prev_valid;
            if (xe.aux_state.ctx != null) _ = mlx.mlx_array_free(xe.aux_state);
            xe.aux_state = xsaved.snap.aux_state;
            xsaved.snap.aux_state = .{ .ctx = null };
            xe.qsa_ratio = xsaved.snap.qsa_ratio;
            xe.qsa_hist_rows = xsaved.snap.qsa_rows;
            verifyQsaRestoreBase(xe, &xsaved.qsa, s);
        }
    }
}

fn verifyQsaDeinitBase(saved: *VerifyQsaSaved) void {
    switch (saved.pooled) {
        .owned => |*arr| {
            if (arr.ctx != null) _ = mlx.mlx_array_free(arr.*);
            arr.* = .{ .ctx = null };
        },
        .reslice_buf => {},
    }
}

pub fn verifyQsaDeinit(saved: *VerifyQsaSaved) void {
    verifyQsaDeinitBase(saved);
    if (saved.loop_extra) |saved_le| {
        saved_le.deinit();
        saved.loop_extra = null;
    }
}

/// The blocks of a pooled bank a history cut to `keep_rows` still completes.
pub fn keptPooledBlocks(keep_rows: c_int, ratio: c_int) c_int {
    return @divTrunc(keep_rows, ratio);
}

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

/// Materialize `src` straight into a capacity buffer already `reserve` rows long: the seed
/// half of `capBufAppend`, done once. A tight seed made the next append grow (two full passes
/// over the prefix, ~81 ms at 393k). Byte-identical to the pair it replaces.
pub fn seedCapBuf(s: mlx.mlx_stream, src: mlx.mlx_array, axis: usize, reserve: usize) !mlx_pages.InPlace {
    if (mlx.engine.isStream(s) and @import("../tensor/plan/plan_api.zig").arenaActive()) {
        core.setRefusal("qsa.seedCapBuf: capacity buffer allocation refused during an active arena execution");
        return error.FixedBlocksHeld;
    }
    const sh = mlx.getShape(src);
    const nd: usize = sh.len;
    std.debug.assert(nd <= 4 and axis < nd);
    const held: usize = @intCast(sh[axis]);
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
    qsa_history_seeds += 1;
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
    if (mlx.engine.isStream(s) and @import("../tensor/plan/plan_api.zig").arenaActive()) {
        core.setRefusal("qsa.growCapBuf: capacity buffer growth refused during an active arena execution");
        return error.FixedBlocksHeld;
    }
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

/// Append `chunk` into a pre-grown capacity buffer along `axis` and republish `view` as the
/// tight `count`-long prefix. `hold` is in tokens and a row holds `ratio` of them.
pub fn capBufAppend(s: mlx.mlx_stream, buf: *mlx_pages.InPlace, view: *mlx.mlx_array, count: *c_int, chunk: mlx.mlx_array, axis: usize, hold: Hold, ratio: usize) !void {
    const csh = mlx.getShape(chunk);
    const nd: usize = csh.len;
    std.debug.assert(nd <= 4 and axis < nd);
    const add = csh[axis];

    const cap: usize = if (buf.array.ctx != null) @intCast(mlx.getShape(buf.array)[axis]) else 0;
    const plan = qsaKeyAppendPlan(@intCast(count.*), cap, @intCast(add), hold, ratio);
    if (mlx.engine.isStream(s) and @import("../tensor/plan/plan_api.zig").arenaActive()) {
        if (plan.new_cap != cap or buf.array.ctx == null or !mlx.engine.isOurs(buf.array)) {
            core.setRefusal("qsa.capBufAppend: capacity buffer missing or undersized during an active arena execution");
            return error.FixedBlocksHeld;
        }
        if (!(try mlx.engine.soleWithView(buf.array, view.*))) {
            core.setRefusal("qsa.capBufAppend: capacity buffer is held by another live view during an active arena execution");
            return error.FixedBlocksHeld;
        }
    }
    if (view.ctx != null) _ = mlx.mlx_array_free(view.*);
    view.* = .{ .ctx = null };
    var start = [_]c_int{ 0, 0, 0, 0 };
    var stop = [_]c_int{ 0, 0, 0, 0 };
    const strides = [_]c_int{ 1, 1, 1, 1 };
    for (csh, 0..) |d, i| stop[i] = d;

    if (plan.new_cap != cap) {
        qsa_cap_buf_allocs += 1;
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

// ── Shared Tier 0 QSA arm meters, switches, and probe utilities ──

pub var qsa_attn_kernel_override: ?bool = null;

pub fn qsaAttnKernelEnabled() bool {
    return qsa_attn_kernel_override orelse true;
}

/// One-shot gate keyed by a small bit index. `take` returns true the FIRST
/// time each bit is asked for.
pub const OneShotBits = struct {
    seen: u32 = 0,

    pub fn take(self: *OneShotBits, bit: u5) bool {
        const m: u32 = @as(u32, 1) << bit;
        if (self.seen & m != 0) return false;
        self.seen |= m;
        return true;
    }
    pub fn reset(self: *OneShotBits) void {
        self.seen = 0;
    }
};

/// Which arm served one qwen4_exp full-attention call.
pub const QsaArm = enum(u2) { mask = 0, decode_gather = 1, verify_gather = 2, prefill_gather = 3 };

/// Query-width bucket: decode (1), verify (2 .. FUSED256_MIN_Q_LEN-1),
/// prefill (>= FUSED256_MIN_Q_LEN).
pub fn qsaWidthBucket(seq_len: c_int) u2 {
    if (seq_len <= 1) return 0;
    if (seq_len < FUSED256_MIN_Q_LEN) return 1;
    return 2;
}

/// Why a gather arm handed the call back to the dense mask.
pub const QsaDeclineReason = enum(u5) {
    disabled,
    width,
    geometry,
    dtype,
    kv_floor,
    no_win,
    quant_layout,
    gather_shape,

    pub fn text(self: QsaDeclineReason) []const u8 {
        return switch (self) {
            .disabled => "kill switch",
            .width => "query width not this arm's",
            .geometry => "geometry",
            .dtype => "dtype",
            .kv_floor => "kv below the arm's floor",
            .no_win => "no sparsity win (gathered rows >= kv)",
            .quant_layout => "quant triple layout",
            .gather_shape => "gathered slab shape",
        };
    }
};

/// Decline reporter threaded through one gather call: `no(reason)` logs at
/// most once per (arm, reason) for the process and hands the caller the decline.
pub const QsaDecline = struct {
    bits: *OneShotBits,
    arm: []const u8,
    s: c_int = -1,
    kv: c_int = -1,

    pub fn no(self: *QsaDecline, r: QsaDeclineReason) ?mlx.mlx_array {
        if (self.bits.take(@backingInt(r))) {
            log.info(
                "[{s}] declined: {s} (S={d} kv={d}) — the dense [S, kv] mask arm serves this call\n",
                .{ self.arm, r.text(), self.s, self.kv },
            );
        }
        return null;
    }
};

/// Per-request tally of which arm served each full-attention call.
pub const QsaArmCounts = struct {
    mask: u32 = 0,
    decode: u32 = 0,
    verify: u32 = 0,
    prefill: u32 = 0,

    pub fn note(self: *QsaArmCounts, arm: QsaArm) void {
        switch (arm) {
            .mask => self.mask +|= 1,
            .decode_gather => self.decode +|= 1,
            .verify_gather => self.verify +|= 1,
            .prefill_gather => self.prefill +|= 1,
        }
    }
    /// A gather served the call: which gather is the query WIDTH's business.
    pub fn noteGather(self: *QsaArmCounts, seq_len: c_int) void {
        self.note(switch (qsaWidthBucket(seq_len)) {
            0 => .decode_gather,
            1 => .verify_gather,
            else => .prefill_gather,
        });
    }
    pub fn total(self: QsaArmCounts) u32 {
        return self.mask +| self.decode +| self.verify +| self.prefill;
    }
    pub fn take(self: *QsaArmCounts) ?QsaArmCounts {
        const c = self.*;
        self.reset();
        if (c.total() == 0) return null;
        return c;
    }
    pub fn majority(self: QsaArmCounts) ?QsaArm {
        if (self.total() == 0) return null;
        var best: QsaArm = .mask;
        var best_n: u32 = self.mask;
        if (self.decode >= best_n) {
            best = .decode_gather;
            best_n = self.decode;
        }
        if (self.verify >= best_n) {
            best = .verify_gather;
            best_n = self.verify;
        }
        if (self.prefill >= best_n) {
            best = .prefill_gather;
            best_n = self.prefill;
        }
        return best;
    }
    pub fn reset(self: *QsaArmCounts) void {
        self.* = .{};
    }
};

/// Engagement meters, one-shot per (arm, width bucket): bit = arm*4 + bucket.
pub var qsa_engaged_bits: OneShotBits = .{};

pub fn qsaEngagedBit(arm: QsaArm, seq_len: c_int) u5 {
    return @as(u5, @backingInt(arm)) * 4 + @as(u5, qsaWidthBucket(seq_len));
}

/// A probe as a trial (`arm_trial.run`): one whose op was refused, which the probe latches by name, could not run.
pub fn probeTrial(comptime probe: fn (mlx.mlx_stream) bool) fn (mlx.mlx_stream) anyerror!bool {
    return struct {
        fn trial(s: mlx.mlx_stream) anyerror!bool {
            const ok = probe(s);
            if (!ok and mlx.errorLatched()) return error.QsaProbeRefused;
            return ok;
        }
    }.trial;
}

pub fn qsaProbeBitEqual(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) bool {
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    if (mlx.mlx_array_equal(&eq, a, b, false, s) != 0) return false;
    if (mlx.mlx_array_eval(eq) != 0) return false;
    var ok: bool = false;
    if (mlx.mlx_array_item_bool(&ok, eq) != 0) return false;
    return ok;
}

// ── Live QSA ring, pooled-bank, and score-bank buffer management ──

pub var qsa_score_incremental_appends: usize = 0;

/// `n` columns of the block-score matmul's key operand: `[B, 1, hd, n]` f32, the pooled
/// bank transposed and up-cast.
pub fn qsaScoreCols(self: *Trunk, pooled: mlx.mlx_array, batch: c_int, n: c_int, idx_hd: c_int) !mlx.mlx_array {
    var k_rope = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_rope);
    try mlx.check(mlx.mlx_reshape(&k_rope, pooled, &[_]c_int{ batch, 1, n, idx_hd }, 4, self.s));
    const kperm = [_]c_int{ 0, 1, 3, 2 };
    var kt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kt);
    try mlx.check(mlx.mlx_transpose_axes(&kt, k_rope, &kperm, 4, self.s));
    var k32 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(k32);
    try mlx.check(mlx.mlx_astype(&k32, kt, .float32, self.s));
    return k32;
}

/// The score operand for `nb` blocks, borrowed. Built only on the composed arm.
/// A completed block appends columns; from-scratch rebuilds after restore, a cold
/// entry, or rollback.
pub fn qsaScoreBank(self: *Trunk, entry: *SSMCacheEntry, batch: c_int, nb: c_int, idx_hd: c_int) !mlx.mlx_array {
    const acc = qsaAccel(entry);
    if (acc.score_bank.ctx != null and acc.score_blocks == nb) return acc.score_bank;
    const old_nb = acc.score_blocks;
    const ratio: usize = @max(@as(usize, @intCast(entry.qsa_ratio)), 1);
    const hold = qsaHold(entry) orelse return error.QsaHistoryUnbound;
    if (acc.score_buf.array.ctx != null and old_nb > 0 and nb > old_nb and entry.qsa_pooled.ctx != null) {
        const psh = mlx.getShape(entry.qsa_pooled);
        if (psh[1] >= nb) {
            const n_new = nb - old_nb;
            var new_pooled = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(new_pooled);
            try mlx.check(mlx.mlx_slice(
                &new_pooled,
                entry.qsa_pooled,
                &[_]c_int{ 0, old_nb, 0 },
                3,
                &[_]c_int{ psh[0], nb, psh[2] },
                3,
                &[_]c_int{ 1, 1, 1 },
                3,
                self.s,
            ));
            const cols = try qsaScoreCols(self, new_pooled, batch, n_new, idx_hd);
            defer _ = mlx.mlx_array_free(cols);
            try capBufAppend(self.s, &acc.score_buf, &acc.score_bank, &acc.score_blocks, cols, 3, hold, ratio);
            self.arch_state.qwen4.qsa_score_bank_builds += 1;
            qsa_score_incremental_appends += 1;
            return acc.score_bank;
        }
    }
    if (acc.score_bank.ctx != null) _ = mlx.mlx_array_free(acc.score_bank);
    acc.score_bank = .{ .ctx = null };
    acc.score_blocks = 0;
    const keep_buf = if (acc.score_buf.array.ctx != null) blk: {
        const arr = acc.score_buf.array;
        const ash = mlx.getShape(arr);
        break :blk mlx.mlx_array_dtype(arr) == .float32 and ash.len == 4 and ash[0] == batch and ash[1] == 1 and ash[2] == idx_hd and ash[3] >= nb;
    } else false;
    if (!keep_buf) {
        if (mlx.engine.isStream(self.s) and @import("../tensor/plan/plan_api.zig").arenaActive()) {
            core.setRefusal("qsa.qsaScoreBank: score buffer missing or undersized during an active arena execution");
            return error.FixedBlocksHeld;
        }
        acc.score_buf.deinit();
        acc.score_buf = .none;
    }
    const cols = try qsaScoreCols(self, entry.qsa_pooled, batch, nb, idx_hd);
    defer _ = mlx.mlx_array_free(cols);
    try capBufAppend(self.s, &acc.score_buf, &acc.score_bank, &acc.score_blocks, cols, 3, hold, ratio);
    self.arch_state.qwen4.qsa_score_bank_builds += 1;
    return acc.score_bank;
}

pub fn qsaScoreOperand(self: *Trunk, entry: *SSMCacheEntry, batch: c_int, nb: c_int, idx_hd: c_int, fused: bool) !mlx.mlx_array {
    if (fused) return .{ .ctx = null };
    return qsaScoreBank(self, entry, batch, nb, idx_hd);
}

/// `fresh`: `src` is a result no one else holds, which the ring keeps as its buffer when it fits whole.
pub fn qsaInstallRing(_: *Trunk, entry: *SSMCacheEntry, src: mlx.mlx_array, s: mlx.mlx_stream, fresh: bool) !void {
    const acc = qsaAccel(entry);
    const sh = mlx.getShape(src);
    const rows = sh[1];
    const n: c_int = @min(rows, QSA_RING_ROWS);
    var tmp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tmp);
    var view = src;
    if (n < rows) {
        try mlx.check(mlx.mlx_slice(
            &tmp,
            src,
            &[_]c_int{ 0, rows - n, 0 },
            3,
            &[_]c_int{ sh[0], rows, sh[2] },
            3,
            &[_]c_int{ 1, 1, 1 },
            3,
            s,
        ));
        view = tmp;
    }
    const is_ring_buf = struct {
        fn ok(buf: *const mlx_pages.InPlace, b: c_int, hd: c_int, stream: mlx.mlx_stream) bool {
            const arr = buf.array;
            if (arr.ctx == null) return false;
            const ash = mlx.getShape(arr);
            return mlx.mlx_array_dtype(arr) == .bfloat16 and ash.len == 3 and ash[0] == b and ash[1] >= QSA_RING_ROWS and ash[2] == hd and buf.writable(stream);
        }
    }.ok;
    const arena_on = mlx.engine.isStream(s) and @import("../tensor/plan/plan_api.zig").arenaActive();
    if (arena_on) {
        const primary_ok = is_ring_buf(&acc.key_buf, sh[0], sh[2], s) and mlx.engine.isOurs(acc.key_buf.array) and try mlx.engine.soleWithView(acc.key_buf.array, entry.aux_state);
        const alt_ok = !primary_ok and is_ring_buf(&acc.key_alt, sh[0], sh[2], s) and mlx.engine.isOurs(acc.key_alt.array) and try mlx.engine.sole(acc.key_alt.array);
        if (!primary_ok and !alt_ok) {
            core.setRefusal("qsa.qsaInstallRing: raw key ring missing or held by another live view during an active arena execution");
            return error.FixedBlocksHeld;
        }
    }
    if (entry.aux_state.ctx != null) _ = mlx.mlx_array_free(entry.aux_state);
    entry.aux_state = .{ .ctx = null };
    acc.key_rows = 0;
    // If `key_buf` is missing/mismatched or shared by an external snapshot/rollback, flip to `key_alt` before writing in-place.
    if (mlx.engine.isStream(s)) {
        const key_ready = is_ring_buf(&acc.key_buf, sh[0], sh[2], s) and mlx.engine.isOurs(acc.key_buf.array) and try mlx.engine.sole(acc.key_buf.array);
        if (!key_ready and is_ring_buf(&acc.key_alt, sh[0], sh[2], s) and (!mlx.engine.isOurs(acc.key_alt.array) or try mlx.engine.sole(acc.key_alt.array))) {
            std.mem.swap(mlx_pages.InPlace, &acc.key_buf, &acc.key_alt);
        }
    }
    const keep_fixed = @import("../tensor/plan/plan_api.zig").session.mode != .off or
        (mlx.engine.isStream(s) and @import("../tensor/core.zig").poolGate() != .open);
    const reuse_ring = is_ring_buf(&acc.key_buf, sh[0], sh[2], s) and
        (keep_fixed or !(fresh and n == rows and rows == QSA_RING_ROWS));
    if (reuse_ring) {
        var updated = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(updated);
        const next = try acc.key_buf.write(&updated, view, &.{ 0, 0, 0 }, &.{ sh[0], n, sh[2] }, s);
        _ = mlx.mlx_array_free(acc.key_buf.array);
        acc.key_buf = next;
        updated = .{ .ctx = null };
        try acc.key_buf.landed(s);
    } else {
        if (arena_on) {
            core.setRefusal("qsa.qsaInstallRing: ring allocation refused during an active arena execution");
            return error.FixedBlocksHeld;
        }
        acc.key_buf.deinit();
        acc.key_buf = .none;
        // The ring's own fixed rows, shared with `src`: a ring keeps its size off the page grid.
        acc.key_buf = if (fresh and n == rows and rows == QSA_RING_ROWS) blk: {
            var kept = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(kept);
            try mlx.check(mlx.mlx_array_set(&kept, src));
            break :blk mlx_pages.InPlace.adopt(kept, .ring);
        } else try seedCapBuf(s, view, 1, @intCast(QSA_RING_ROWS));
    }
    var start = [_]c_int{ 0, 0, 0 };
    var stop = [_]c_int{ sh[0], n, sh[2] };
    entry.aux_state = mlx.mlx_array_new();
    errdefer {
        _ = mlx.mlx_array_free(entry.aux_state);
        entry.aux_state = .{ .ctx = null };
    }
    try mlx.check(mlx.mlx_slice(&entry.aux_state, acc.key_buf.array, &start, 3, &stop, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    acc.key_rows = n;
}

const api = @import("../tensor/api.zig");
const core = api.core_mod;
const custom = @import("../tensor/metallib_custom.zig");

// The custom launcher has twelve output slots. The direct encoder binds all
// sixteen destinations as writes, including the eight V pointers in the input list.
pub const scatter_kernel = custom.KernelSpec{
    .name = "sushi_qwen4_scatter_append",
    .inputs = &blk: {
        var ins: [18]custom.InputSlot = undefined;
        ins[0] = .{ .name = "meta", .ty = .{ .fixed = .uint32 } };
        ins[1] = .{ .name = "values", .ty = .{ .fixed = .uint16 } };
        for (0..8) |i| {
            ins[2 + i] = .{ .name = std.fmt.comptimePrint("s{d}", .{i}), .ty = .{ .fixed = .uint16 } };
            ins[10 + i] = .{ .name = std.fmt.comptimePrint("v{d}", .{i}), .ty = .{ .fixed = .uint16 } };
        }
        break :blk @as([18]custom.InputSlot, ins);
    },
    .outputs = &blk: {
        var outs: [8]custom.OutputSlot = undefined;
        for (&outs, 0..) |*o, i| o.* = .{ .name = std.fmt.comptimePrint("d{d}", .{i}), .ty = .{ .fixed = .uint16 } };
        break :blk @as([8]custom.OutputSlot, outs);
    },
    .source =
    \\uint3 g = thread_position_in_grid;
    \\uint i = g.z;
    \\const device uint *m = meta + 10*i;
    \\const device ushort *sources[] = {s0,s1,s2,s3,s4,s5,s6,s7};
    \\device ushort *keys[] = {d0,d1,d2,d3,d4,d5,d6,d7};
    \\const device ushort *vs[] = {v0,v1,v2,v3,v4,v5,v6,v7};
    \\uint col = g.x * 4;
    \\uint width = m[0], at = m[1], drop = m[2], rows = m[3];
    \\device ushort *dst = keys[i] + g.y*m[7] + col;
    \\const device ushort *src = sources[i] + m[4] + g.y*m[6] + col;
    \\// Each lane owns four columns across the whole ring, including the overlap.
    \\if (drop) for (uint r=0; r<at; ++r)
    \\    *reinterpret_cast<device ushort4*>(dst+r*width) = *reinterpret_cast<const device ushort4*>(dst+(r+drop)*width);
    \\for (uint r=0; r<rows; ++r) {
    \\    *reinterpret_cast<device ushort4*>(dst+(at+r)*width) = *reinterpret_cast<const device ushort4*>(src+r*m[5]);
    \\    if (m[7]) {
    \\        device ushort *vd = const_cast<device ushort*>(vs[i]) + g.y*m[7] + col;
    \\        const device ushort *v = values + i*m[8] + g.y*m[9] + col;
    \\        *reinterpret_cast<device ushort4*>(vd+(at+r)*width) = *reinterpret_cast<const device ushort4*>(v+r*meta[80]);
    \\    }
    \\}
    ,
};

const scatter_name = blk: {
    @setEvalBranchQuota(10000);
    var buf: [256]u8 = undefined;
    var ins: [scatter_kernel.inputs.len]custom.Dtype = undefined;
    for (scatter_kernel.inputs, &ins) |slot, *d| d.* = slot.ty.fixed;
    var outs: [scatter_kernel.outputs.len]custom.Dtype = undefined;
    for (scatter_kernel.outputs, &outs) |slot, *d| d.* = slot.ty.fixed;
    const name = custom.customFnName(&buf, &scatter_kernel, &.{}, &ins, &outs) catch unreachable;
    break :blk buf[0..name.len].*;
};
const scatter_spec = api.kernel_mod.Precompiled{ .fn_name = &scatter_name };

pub fn warmScatter(s: mlx.mlx_stream) !void {
    if (mlx.engine.isStream(s) and !mlx.engine.sealed()) _ = try api.kernel_mod.precompiledPipeline(scatter_spec);
}

const Scatter = struct {
    src: api.Arr,
    slot: usize = 0,
    dst: api.Arr,
    at: usize,
    drop: usize = 0,
    value: api.Arr = api.none,
};

fn scatterAppend(jobs: []const Scatter, values: ?api.Arr) !void {
    const dt = try core.ready(jobs[0].dst);
    const kv = values != null;
    const width: usize = @intCast(dt.shape[dt.ndim - 1]);
    const heads: usize = if (kv) @intCast(dt.shape[1]) else 1;
    const v = try core.ready(values orelse jobs[0].src);
    var meta: [81]u32 = @splat(0);
    meta[80] = @intCast(v.strides[v.ndim - 2]);
    for (jobs, 0..) |j, i| {
        const t = try core.ready(j.src);
        const d = try core.ready(j.dst);
        if (kv) _ = try core.ready(j.value);
        meta[i * 10 ..][0..10].* = .{
            @intCast(width),                 @intCast(j.at),                  @intCast(j.drop),       @intCast(t.shape[t.ndim - 2]),
            @intCast(j.slot * t.strides[0]), @intCast(t.strides[t.ndim - 2]), @intCast(t.strides[1]), if (kv) @intCast(d.strides[1]) else 0,
            @intCast(v.strides[0]),          @intCast(v.strides[1]),
        };
    }
    const pipeline = try api.kernel_mod.precompiledPipeline(scatter_spec);
    const p = try core.pass();
    p.pipeline(pipeline);
    p.bytes(std.mem.asBytes(&meta), 0);
    core.bind(p, v, 1);
    for (0..8) |i| {
        const j = jobs[@min(i, jobs.len - 1)];
        core.bind(p, core.of(j.src), 2 + i);
        if (kv) core.bindOut(p, core.of(j.value), 10 + i) else core.bind(p, v, 10 + i);
        core.bindOut(p, core.of(j.dst), 18 + i);
    }
    core.dispatch(p, .{ .x = width / 4, .y = heads, .z = jobs.len }, .{ .x = width / 4, .y = 1, .z = 1 });
}

fn scatterSource(a: api.Arr) bool {
    if (!core.isOurs(a)) return false;
    const t = core.of(a);
    if (t.ndim < 2 or t.pending != null or t.dtype != .bfloat16 or
        (t.store.at + t.offset) % 8 != 0 or t.strides[t.ndim - 1] != 1) return false;
    for (t.strides[0 .. t.ndim - 1], t.shape[0 .. t.ndim - 1]) |stride, n| {
        if (stride % 4 != 0 and n > 1) return false;
        if (stride > std.math.maxInt(u32)) return false;
    }
    return t.reach() <= std.math.maxInt(u32);
}

fn scatterTarget(buf: mlx_pages.InPlace, view: api.Arr, s: mlx.mlx_stream) !bool {
    const a = buf.array;
    return a.ctx != null and buf.writable(s) and scatterSource(a) and core.of(a).rowContiguous() and
        try mlx.engine.soleWithView(a, view);
}

pub fn scatterHistory(self: *Trunk, entries: []const *SSMCacheEntry, chunks: []const api.Arr, offsets: []const c_int, pooled: bool) !bool {
    var jobs: [8]Scatter = undefined;
    var views: [8]api.Arr = @splat(api.none);
    defer for (views) |v| if (v.ctx != null) api.free(v);
    var ends: [8]c_int = undefined;
    if (entries.len < 2 or entries.len > 8 or entries.len != chunks.len or
        entries.len != offsets.len or !mlx.engine.isStream(self.s)) return false;
    const first = mlx.getShape(chunks[0]);
    if (first.len != 3 or (first[2] != 128 and first[2] != 256)) return false;
    const width = first[2];
    for (entries, chunks, offsets, 0..) |e, chunk, offset, i| {
        const acc = qsaAccel(e);
        const buf = if (pooled) acc.pooled_buf else acc.key_buf;
        const view = if (pooled) e.qsa_pooled else e.aux_state;
        const held = if (pooled) acc.pooled_blocks else acc.key_rows;
        if (view.ctx == null or mlx.getShape(view).len != 3 or held != mlx.getShape(view)[1] or !scatterSource(chunk) or !try scatterTarget(buf, view, self.s)) return false;
        if (pooled) {
            if (held != offset or qsaHold(e) == null) return false;
        } else if (qsaHistoryRows(e) != offset) return false;
        const sh = mlx.getShape(chunk);
        const cap = mlx.getShape(buf.array);
        if (sh.len != 3 or sh[0] != 1 or sh[2] != width or sh[1] <= 0 or sh[1] >= QSA_RING_ROWS or
            cap.len != 3 or cap[0] != 1 or cap[2] != width) return false;
        const end = if (pooled) held + sh[1] else @min(held + sh[1], QSA_RING_ROWS);
        if (end > cap[1] or (!pooled and held > QSA_RING_ROWS)) return false;
        ends[i] = end;
        jobs[i] = .{ .src = chunk, .dst = buf.array, .at = @intCast(end - sh[1]), .drop = @intCast(held + sh[1] - end) };
        views[i] = try api.slice(buf.array, &.{ 0, 0, 0 }, &.{ 1, end, width }, &.{ 1, 1, 1 });
    }
    try scatterAppend(jobs[0..entries.len], null);
    for (entries, offsets, chunks, 0..) |e, offset, chunk, i| {
        const acc = qsaAccel(e);
        const view = if (pooled) &e.qsa_pooled else &e.aux_state;
        api.free(view.*);
        view.* = views[i];
        views[i] = api.none;
        if (pooled) acc.pooled_blocks = ends[i] else {
            acc.key_rows = ends[i];
            e.qsa_hist_rows = offset + mlx.getShape(chunk)[1];
        }
    }
    return true;
}

// Only the steady-state dense case. Growth, shared restores and sliding caches
// retain KVCache.updateDense's allocation, copy and compaction rules.
pub fn scatterDense(s: mlx.mlx_stream, caches: []const *KVCache, layer: u32, k: api.Arr, v: api.Arr) !bool {
    if (caches.len < 2 or caches.len > 8 or !mlx.engine.isStream(s) or caches[0].config.scheme != .off) return false;
    const sh = mlx.getShape(k);
    if (sh.len != 4 or sh[0] != caches.len or sh[1] != 2 or sh[2] <= 0 or sh[2] > 16 or sh[3] != 256 or !std.mem.eql(c_int, sh, mlx.getShape(v)) or
        !scatterSource(k) or !scatterSource(v)) return false;
    const rows: usize = @intCast(sh[2]);
    var jobs: [8]Scatter = undefined;
    var views: [16]api.Arr = @splat(api.none);
    defer for (views) |view| if (view.ctx != null) api.free(view);
    for (caches, 0..) |cache, i| {
        const e = &cache.entries[layer];
        if (cache.config.scheme != .off or !e.initialized or e.ringed or e.shared_view or cache.swa_ring_window != 0 or
            !try scatterTarget(e.keys, e.key_view, s) or !try scatterTarget(e.values, e.value_view, s)) return false;
        const cap = mlx.getShape(e.keys.array);
        if (cap.len != 4 or cap[0] != 1 or cap[1] != 2 or cap[3] != 256 or cap[2] < e.offset + rows or !std.mem.eql(c_int, cap, mlx.getShape(e.values.array))) return false;
        jobs[i] = .{ .src = k, .slot = i, .dst = e.keys.array, .value = e.values.array, .at = e.offset };
        for ([_]api.Arr{ e.keys.array, e.values.array }, 0..) |a, j| {
            views[2 * i + j] = try api.slice(a, &.{ 0, 0, 0, 0 }, &.{ 1, 2, @intCast(e.offset + rows), 256 }, &.{ 1, 1, 1, 1 });
        }
    }
    try scatterAppend(jobs[0..caches.len], v);
    for (caches, 0..) |cache, i| {
        const e = &cache.entries[layer];
        api.free(e.key_view);
        api.free(e.value_view);
        e.key_view = views[2 * i];
        e.value_view = views[2 * i + 1];
        views[2 * i] = api.none;
        views[2 * i + 1] = api.none;
        e.offset += rows;
        if (layer == 0) cache.step += rows;
    }
    return true;
}

/// Append this forward's raw indexer keys `[B, S, hd]` to the layer's QSA ring and
/// republish `entry.aux_state` as the tight view. `offset` is the authority the accelerator is checked against.
pub fn qsaAppendKeys(self: *Trunk, entry: *SSMCacheEntry, k_raw: mlx.mlx_array, offset: c_int) !void {
    const acc = qsaAccel(entry);
    const s = self.s;
    const add = mlx.getShape(k_raw)[1];
    var held: c_int = if (entry.aux_state.ctx != null) mlx.getShape(entry.aux_state)[1] else 0;
    const hist = qsaHistoryRows(entry);

    if (!(acc.key_buf.array.ctx != null and hist == offset and held == acc.key_rows)) {
        const ksh = mlx.getShape(k_raw);
        const reuse_key_buf = if (acc.key_buf.array.ctx != null) blk: {
            const arr = acc.key_buf.array;
            const ash = mlx.getShape(arr);
            break :blk mlx.mlx_array_dtype(arr) == .bfloat16 and ash.len == 3 and ash[0] == ksh[0] and ash[1] >= QSA_RING_ROWS and ash[2] == ksh[2];
        } else false;
        if (reuse_key_buf) {
            if (held > 0) {
                var src_keep = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(src_keep);
                try mlx.check(mlx.mlx_array_set(&src_keep, entry.aux_state));
                try qsaInstallRing(self, entry, src_keep, s, false);
                held = acc.key_rows;
            } else {
                if (entry.aux_state.ctx != null) _ = mlx.mlx_array_free(entry.aux_state);
                entry.aux_state = .{ .ctx = null };
                acc.key_rows = 0;
            }
        } else {
            if (mlx.engine.isStream(s) and @import("../tensor/plan/plan_api.zig").arenaActive()) {
                core.setRefusal("qsa.qsaAppendKeys: raw key ring missing or mismatched during an active arena execution");
                return error.FixedBlocksHeld;
            }
            acc.key_buf.deinit();
            acc.key_buf = .none;
            acc.key_rows = 0;
            if (held > 0) {
                acc.key_buf = try seedCapBuf(s, entry.aux_state, 1, @intCast(QSA_RING_ROWS));
                acc.key_rows = held;
            }
        }
    }

    const ring_cap: usize = @intCast(QSA_RING_ROWS);
    // A fresh layer seeds the ring at its own rows: grown by the cache's rule it would hold a whole 256-row step.
    if (add >= QSA_RING_ROWS or acc.key_buf.array.ctx == null) {
        try qsaInstallRing(self, entry, k_raw, s, false);
    } else if (held + add <= QSA_RING_ROWS) {
        if (mlx.engine.isStream(s) and @import("../tensor/plan/plan_api.zig").arenaActive()) {
            const ksh = mlx.getShape(k_raw);
            const primary_sole = mlx.engine.isOurs(acc.key_buf.array) and try mlx.engine.soleWithView(acc.key_buf.array, entry.aux_state);
            const alt_ok = !primary_sole and acc.key_alt.array.ctx != null and blk: {
                const arr = acc.key_alt.array;
                const ash = mlx.getShape(arr);
                break :blk mlx.mlx_array_dtype(arr) == .bfloat16 and ash.len == 3 and ash[0] == ksh[0] and ash[1] >= QSA_RING_ROWS and ash[2] == ksh[2] and acc.key_alt.writable(s) and mlx.engine.isOurs(arr) and try mlx.engine.sole(arr);
            };
            if (!primary_sole and !alt_ok) {
                core.setRefusal("qsa.qsaAppendKeys: raw key ring is held by another live view during an active arena execution");
                return error.FixedBlocksHeld;
            }
        }
        if (entry.aux_state.ctx != null) _ = mlx.mlx_array_free(entry.aux_state);
        entry.aux_state = .{ .ctx = null };
        acc.key_rows = 0;
        if (mlx.engine.isStream(s) and acc.key_buf.array.ctx != null and mlx.engine.isOurs(acc.key_buf.array) and !(try mlx.engine.sole(acc.key_buf.array)) and acc.key_alt.array.ctx != null) {
            if (held > 0) {
                const ash = mlx.getShape(acc.key_buf.array);
                var old_head = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(old_head);
                try mlx.check(mlx.mlx_slice(&old_head, acc.key_buf.array, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ ash[0], held, ash[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                var cat = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cat);
                const parts = [_]mlx.mlx_array{ old_head, k_raw };
                const vec = mlx.mlx_vector_array_new_data(&parts, 2);
                defer _ = mlx.mlx_vector_array_free(vec);
                try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, s));
                try qsaInstallRing(self, entry, cat, s, true);
            } else {
                try qsaInstallRing(self, entry, k_raw, s, false);
            }
        } else {
            acc.key_rows = held;
            try capBufAppend(s, &acc.key_buf, &entry.aux_state, &acc.key_rows, k_raw, 1, .{ .reserve = ring_cap, .end = ring_cap }, 1);
        }
    } else {
        const keep_old = QSA_RING_ROWS - add;
        const sh = mlx.getShape(entry.aux_state);
        var cat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat);
        {
            var old_tail = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(old_tail);
            try mlx.check(mlx.mlx_slice(
                &old_tail,
                entry.aux_state,
                &[_]c_int{ 0, held - keep_old, 0 },
                3,
                &[_]c_int{ sh[0], held, sh[2] },
                3,
                &[_]c_int{ 1, 1, 1 },
                3,
                s,
            ));
            const parts = [_]mlx.mlx_array{ old_tail, k_raw };
            const vec = mlx.mlx_vector_array_new_data(&parts, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, s));
        }
        try qsaInstallRing(self, entry, cat, s, true);
    }
    entry.qsa_hist_rows = offset + add;
}

/// Extend the pooled block-key bank by `new3` and republish `entry.qsa_pooled` as the tight
/// view, byte-identical to the old `concatenate`. A `nb_cached` mismatch re-seeds.
pub fn qsaAppendPooled(self: *Trunk, entry: *SSMCacheEntry, new3: mlx.mlx_array, nb_cached: c_int) !void {
    const acc = qsaAccel(entry);
    const s = self.s;
    if (!(acc.pooled_buf.array.ctx != null and acc.pooled_blocks == nb_cached)) {
        const nsh = mlx.getShape(new3);
        const total = nb_cached + nsh[1];
        const reuse_pooled_buf = if (acc.pooled_buf.array.ctx != null) blk: {
            const arr = acc.pooled_buf.array;
            const ash = mlx.getShape(arr);
            break :blk mlx.mlx_array_dtype(arr) == mlx.mlx_array_dtype(new3) and ash.len == 3 and ash[0] == nsh[0] and ash[1] >= total and ash[2] == nsh[2];
        } else false;
        if (reuse_pooled_buf) {
            if (nb_cached > 0 and entry.qsa_pooled.ctx != null) {
                var p_keep = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(p_keep);
                try mlx.check(mlx.mlx_slice(&p_keep, entry.qsa_pooled, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ nsh[0], nb_cached, nsh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                if (mlx.engine.isStream(s) and mlx.engine.isOurs(acc.pooled_buf.array) and !(try mlx.engine.sole(acc.pooled_buf.array)) and acc.pooled_alt.array.ctx != null) {
                    const a_sh = mlx.getShape(acc.pooled_alt.array);
                    if (mlx.mlx_array_dtype(acc.pooled_alt.array) == mlx.mlx_array_dtype(new3) and a_sh.len == 3 and a_sh[0] == nsh[0] and a_sh[1] >= total and a_sh[2] == nsh[2] and (!mlx.engine.isOurs(acc.pooled_alt.array) or try mlx.engine.sole(acc.pooled_alt.array))) {
                        std.mem.swap(mlx_pages.InPlace, &acc.pooled_buf, &acc.pooled_alt);
                    }
                }
                if (mlx.engine.isStream(s) and @import("../tensor/plan/plan_api.zig").arenaActive()) {
                    if (!mlx.engine.isOurs(acc.pooled_buf.array) or !(try mlx.engine.sole(acc.pooled_buf.array))) {
                        core.setRefusal("qsa.qsaAppendPooled: pooled buffer is held by another live view during an active arena execution");
                        return error.FixedBlocksHeld;
                    }
                }
                var updated = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(updated);
                const next = try acc.pooled_buf.write(&updated, p_keep, &.{ 0, 0, 0 }, &.{ nsh[0], nb_cached, nsh[2] }, s);
                _ = mlx.mlx_array_free(acc.pooled_buf.array);
                acc.pooled_buf = next;
                updated = .{ .ctx = null };
                try acc.pooled_buf.landed(s);
                _ = mlx.mlx_array_free(entry.qsa_pooled);
                entry.qsa_pooled = mlx.mlx_array_new();
                errdefer {
                    _ = mlx.mlx_array_free(entry.qsa_pooled);
                    entry.qsa_pooled = .{ .ctx = null };
                    acc.pooled_blocks = 0;
                }
                try mlx.check(mlx.mlx_slice(&entry.qsa_pooled, acc.pooled_buf.array, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ nsh[0], nb_cached, nsh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                acc.pooled_blocks = nb_cached;
            } else {
                if (entry.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(entry.qsa_pooled);
                entry.qsa_pooled = .{ .ctx = null };
                acc.pooled_blocks = 0;
            }
        } else {
            if (mlx.engine.isStream(s) and @import("../tensor/plan/plan_api.zig").arenaActive()) {
                core.setRefusal("qsa.qsaAppendPooled: pooled buffer missing or undersized during an active arena execution");
                return error.FixedBlocksHeld;
            }
            if (nb_cached > 0 and entry.qsa_pooled.ctx != null) {
                const seed_ratio: usize = @max(@as(usize, @intCast(entry.qsa_ratio)), 1);
                const seeded = try seedCapBuf(s, entry.qsa_pooled, 1, acc.reserve_rows / seed_ratio);
                acc.pooled_buf.deinit();
                acc.pooled_buf = seeded;
                acc.pooled_blocks = nb_cached;
            } else {
                acc.pooled_buf.deinit();
                acc.pooled_buf = .none;
                acc.pooled_blocks = 0;
            }
        }
    }
    // One row per completed block of `ratio` tokens.
    const ratio: usize = @max(@as(usize, @intCast(entry.qsa_ratio)), 1);
    if (mlx.engine.isStream(s) and acc.pooled_buf.array.ctx != null) {
        const need_swap = mlx.engine.isOurs(acc.pooled_buf.array) and !(try mlx.engine.soleWithView(acc.pooled_buf.array, entry.qsa_pooled));
        if (need_swap and acc.pooled_alt.array.ctx != null and (!mlx.engine.isOurs(acc.pooled_alt.array) or try mlx.engine.sole(acc.pooled_alt.array))) {
            const nsh = mlx.getShape(new3);
            const total = nb_cached + nsh[1];
            const ash = mlx.getShape(acc.pooled_alt.array);
            if (mlx.mlx_array_dtype(acc.pooled_alt.array) == mlx.mlx_array_dtype(new3) and ash.len == 3 and ash[0] == nsh[0] and ash[1] >= total and ash[2] == nsh[2]) {
                if (entry.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(entry.qsa_pooled);
                entry.qsa_pooled = .{ .ctx = null };
                var cat = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cat);
                var write_src = new3;
                if (nb_cached > 0) {
                    var old_head = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(old_head);
                    try mlx.check(mlx.mlx_slice(&old_head, acc.pooled_buf.array, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ nsh[0], nb_cached, nsh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                    const parts = [_]mlx.mlx_array{ old_head, new3 };
                    const vec = mlx.mlx_vector_array_new_data(&parts, 2);
                    defer _ = mlx.mlx_vector_array_free(vec);
                    try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, s));
                    write_src = cat;
                }
                std.mem.swap(mlx_pages.InPlace, &acc.pooled_buf, &acc.pooled_alt);
                var updated = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(updated);
                const next = try acc.pooled_buf.write(&updated, write_src, &.{ 0, 0, 0 }, &.{ nsh[0], total, nsh[2] }, s);
                _ = mlx.mlx_array_free(acc.pooled_buf.array);
                acc.pooled_buf = next;
                updated = .{ .ctx = null };
                try acc.pooled_buf.landed(s);
                entry.qsa_pooled = mlx.mlx_array_new();
                errdefer {
                    _ = mlx.mlx_array_free(entry.qsa_pooled);
                    entry.qsa_pooled = .{ .ctx = null };
                    acc.pooled_blocks = 0;
                }
                try mlx.check(mlx.mlx_slice(&entry.qsa_pooled, acc.pooled_buf.array, &[_]c_int{ 0, 0, 0 }, 3, &.{ nsh[0], total, nsh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                acc.pooled_blocks = total;
                return;
            }
        }
    }
    try capBufAppend(s, &acc.pooled_buf, &entry.qsa_pooled, &acc.pooled_blocks, new3, 1, qsaHold(entry) orelse return error.QsaHistoryUnbound, ratio);
}

/// The ring is a fixed size, so a config asking for a wider block than it can hold is refused
/// by name instead of serving a leftover the rollback cannot re-pool.
pub fn checkQsaCompressRatio(ratio: u32) !void {
    if (ratio == 0 or ratio > QSA_MAX_COMPRESS_RATIO) return error.UnsupportedQsaCompressRatio;
}

pub fn qsaRawKeyBytes(e: *const SSMCacheEntry) u64 {
    const acc = qsaAccelConst(e);
    return arrayBytes(if (acc.key_buf.array.ctx != null) acc.key_buf.array else e.aux_state);
}

pub fn qsaLeftoverAt(aux: mlx.mlx_array, hist: c_int, pos: c_int, ratio: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    return qsaRowsEndingAt(aux, hist, pos, @mod(pos, @max(ratio, 1)), s);
}

/// The `want` raw indexer rows ending at row `pos`, out of a buffer whose rows end at logical
/// row `hist`; null when the buffer no longer physically holds them.
fn qsaRowsEndingAt(aux: mlx.mlx_array, hist: c_int, pos: c_int, want: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    if (want <= 0 or aux.ctx == null) return .{ .ctx = null };
    const sh = mlx.getShape(aux);
    if (sh.len < 2 or sh[1] < want) return .{ .ctx = null };
    const held = sh[1];
    const ring_start = hist - held;
    const want_start = pos - want;
    if (want_start < ring_start or pos > hist) return .{ .ctx = null };
    const phys_from = want_start - ring_start;
    const phys_to = pos - ring_start;
    var view = mlx.mlx_array_new();
    mlx.check(mlx.mlx_slice(&view, aux, &[_]c_int{ 0, phys_from, 0 }, 3, &[_]c_int{ sh[0], phys_to, sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s)) catch |err| {
        _ = mlx.mlx_array_free(view);
        return err;
    };
    defer _ = mlx.mlx_array_free(view);
    return materializedOwnedCopy(s, view);
}

fn qsaRingTail(src: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(src);
    const n: c_int = @min(sh[1], QSA_RING_ROWS);
    if (n == sh[1]) return materializedOwnedCopy(s, src);
    var view = mlx.mlx_array_new();
    mlx.check(mlx.mlx_slice(&view, src, &[_]c_int{ 0, sh[1] - n, 0 }, 3, &[_]c_int{ sh[0], sh[1], sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s)) catch |err| {
        _ = mlx.mlx_array_free(view);
        return err;
    };
    defer _ = mlx.mlx_array_free(view);
    return materializedOwnedCopy(s, view);
}

/// Free and null a live entry's whole QSA state: the history, its capacity buffer and the pooled bank move together.
pub fn ssmFreeQsaState(e: *SSMCacheEntry) void {
    if (e.aux_state.ctx != null) _ = mlx.mlx_array_free(e.aux_state);
    if (e.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(e.qsa_pooled);
    e.aux_ext.freeState();
    e.aux_state = .{ .ctx = null };
    e.qsa_hist_rows = 0;
    e.qsa_pooled = .{ .ctx = null };
}

/// Where the next `add` rows of QSA raw-key history go, and how big the capacity buffer must
/// be. `cap == 0` = no buffer yet. Growth is the KV cache's proportional policy.
const QsaKeyAppendPlan = struct { new_cap: usize, write_at: usize, new_rows: usize };
pub fn qsaKeyAppendPlan(rows: usize, cap: usize, add: usize, hold: Hold, ratio: usize) QsaKeyAppendPlan {
    const need = rows + add;
    // The cache's rule (`KVCache.heldRows`) in rows of `ratio` tokens, as the bill prices the history.
    const grown = if (need <= cap) cap else KVCache.heldRows(cap, need, hold.per(ratio), &.{});
    return .{
        .new_cap = grown,
        .write_at = rows,
        .new_rows = need,
    };
}

/// How many times a capacity buffer actually allocated.
pub var qsa_cap_buf_allocs: usize = 0;

/// How many times a QSA history accelerator was re-seeded from its authority (`seedCapBuf`).
pub var qsa_history_seeds: usize = 0;

/// Pooled blocks every entry's history buffer has room for: the fewest, and 0 where none holds one (a cold or restored
/// history grows its first buffer at its first append). What the chunk bill prices the history's next growth from.
pub fn qsaPooledCapacity(entries: ?[]const SSMCacheEntry) usize {
    var fewest: usize = std.math.maxInt(usize);
    for (entries orelse return 0) |*e| {
        const acc = qsaAccelConst(e);
        if (acc.pooled_buf.array.ctx == null) continue;
        fewest = @min(fewest, @as(usize, @intCast(mlx.getShape(acc.pooled_buf.array)[1])));
    }
    return if (fewest == std.math.maxInt(usize)) 0 else fewest;
}

/// Grow every bound entry's pooled block-key bank and score bank that the next `rows` tokens would pass the capacity of, one
/// buffer per eval, before a decode or verify forward builds. Left to the forward, each layer's growth sat in its lazy graph
/// and every layer's old buffer was alive beside its new one until the step ran: the whole history twice, unbilled. The
/// capacity is the one `capBufAppend` would take (`qsaKeyAppendPlan`), so the forward finds it grown and appends in place.
pub fn growQsaHistoryAhead(entries: ?[]SSMCacheEntry, rows: usize, s: mlx.mlx_stream) !void {
    const owned = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned) |w| w.end();
    for (entries orelse return) |*e| {
        const hold = qsaHold(e) orelse continue;
        const acc = e.aux_ext.get(QsaEntryAccel, &qsa_accel_vtable) orelse continue;
        if (acc.pooled_buf.array.ctx == null or e.qsa_pooled.ctx == null or e.qsa_ratio <= 0) continue;
        const ratio: usize = @intCast(e.qsa_ratio);
        const hist: usize = @intCast(qsaHistoryRows(e));
        const need: c_int = @intCast((hist + rows) / ratio);
        try growCapBufAhead(s, &acc.pooled_buf, &e.qsa_pooled, acc.pooled_blocks, 1, need, hold, ratio);
        if (acc.score_buf.array.ctx != null and acc.score_blocks > 0) try growCapBufAhead(s, &acc.score_buf, &acc.score_bank, acc.score_blocks, 3, need, hold, ratio);
    }
}

/// One capacity buffer of `count` rows along `axis`, grown to hold `need` by the append's own plan when it does not: built,
/// evaluated and its old copy released (a synchronized stream, the engine's pool trimmed) before the caller's next buffer.
fn growCapBufAhead(s: mlx.mlx_stream, buf: *mlx_pages.InPlace, view: *mlx.mlx_array, count: c_int, axis: usize, need: c_int, hold: Hold, ratio: usize) !void {
    if (need <= count) return;
    const cap: usize = @intCast(mlx.getShape(buf.array)[axis]);
    const plan = qsaKeyAppendPlan(@intCast(count), cap, @intCast(need - count), hold, ratio);
    if (plan.new_cap == cap) return;
    // The view is a slice of the old buffer, which stays alive while it does.
    if (view.ctx != null) _ = mlx.mlx_array_free(view.*);
    view.* = .{ .ctx = null };
    qsa_cap_buf_allocs += 1;
    try growCapBuf(s, buf, count, axis, buf.array, plan.new_cap);
    try mlx.check(mlx.mlx_array_eval(buf.array));
    if (mlx.engine.isStream(s)) {
        mlx.engine.trim();
    } else {
        try mlx.check(mlx.mlx_synchronize(s));
        _ = mlx.mlx_clear_cache();
    }
    const sh = mlx.getShape(buf.array);
    var start = [_]c_int{ 0, 0, 0, 0 };
    var stop = [_]c_int{ 0, 0, 0, 0 };
    const strides = [_]c_int{ 1, 1, 1, 1 };
    for (sh, 0..) |d, i| stop[i] = d;
    stop[axis] = count;
    view.* = mlx.mlx_array_new();
    errdefer {
        _ = mlx.mlx_array_free(view.*);
        view.* = .{ .ctx = null };
    }
    try mlx.check(mlx.mlx_slice(view, buf.array, &start, sh.len, &stop, sh.len, &strides, sh.len, s));
}

/// Ask every live entry's QSA history to hold `tokens` rows up front (same lever as `KVCache.reserve`).
pub fn reserveQsaHistory(entries: ?[]SSMCacheEntry, hold: Hold) void {
    const es = entries orelse return;
    for (es) |*e| {
        const acc = qsaAccel(e);
        if (hold.reserve > acc.reserve_rows) acc.reserve_rows = @intCast(hold.reserve);
        acc.end_rows = @intCast(hold.end);
    }
}

pub fn reserveQsaHistoryWithHead(entries: ?[]SSMCacheEntry, head: ?*SSMCacheEntry, hold: Hold) void {
    reserveQsaHistory(entries, hold);
    if (head) |h| reserveQsaHistory(h[0..1], hold);
}

/// What the entry's request asks of its QSA history's growth, in tokens; null until a request binds it
/// (`reserveQsaHistory`), and an unbound history cannot grow.
pub fn qsaHold(e: *const SSMCacheEntry) ?Hold {
    const acc = qsaAccelConst(e);
    if (acc.end_rows == 0) return null;
    return .{ .reserve = acc.reserve_rows, .end = acc.end_rows };
}

pub const PreparedQsaReslice = struct {
    keep: c_int,
    new_held: c_int,
    new_aux: mlx.mlx_array,
    new_pooled: mlx.mlx_array,
    keep_existing_pooled: bool,
    new_pooled_blocks: c_int,

    pub fn deinit(self: *const PreparedQsaReslice) void {
        if (self.new_aux.ctx != null) _ = mlx.mlx_array_free(self.new_aux);
        if (self.new_pooled.ctx != null) _ = mlx.mlx_array_free(self.new_pooled);
    }
};

/// Prepare phase of `qsaResliceToKeep` with zero mutation to `entry`. Returns null when
/// the entry must take the caller's fallback path.
pub fn qsaPrepareResliceToKeep(entry: *const SSMCacheEntry, keep: c_int, s: mlx.mlx_stream) !?PreparedQsaReslice {
    const acc = qsaAccelConst(entry);
    const hist = qsaHistoryRows(entry);
    if (keep < 0 or keep > hist) return null;
    const drop_tail = hist - keep;
    const held = acc.key_rows;
    const aux_rows: c_int = if (entry.aux_state.ctx != null) mlx.getShape(entry.aux_state)[1] else 0;
    if (aux_rows != held) return null;
    if (drop_tail > held) return null;
    const new_held = held - drop_tail;
    const ratio = @max(entry.qsa_ratio, 1);
    // The retained ring must still hold `keep`'s own leftover for the next append to re-pool
    // it; short of that the clamp belongs to the caller's mark path, or to its named decline.
    if (new_held < @mod(keep, ratio)) return null;
    if (new_held > 0) {
        const buf_ok = acc.key_buf.array.ctx != null and
            mlx.getShape(acc.key_buf.array)[1] >= new_held;
        if (!buf_ok) return null;
    }

    // A null decline skips errdefer. Validate both banks before creating either view.
    const keep_blocks: c_int = @divTrunc(keep, ratio);
    var use_pooled_buf = false;
    var keep_existing_pooled = false;
    var new_pooled_blocks: c_int = 0;
    if (keep_blocks > 0) {
        if (entry.qsa_pooled.ctx == null) {
            // Cooler can reserve pooled capacity while the ring still holds the entire prefix.
            if (new_held < keep) return null;
        } else if (acc.pooled_buf.array.ctx != null) {
            if (acc.pooled_blocks < keep_blocks or mlx.getShape(acc.pooled_buf.array)[1] < keep_blocks) return null;
            use_pooled_buf = true;
            new_pooled_blocks = keep_blocks;
        } else {
            const ps = mlx.getShape(entry.qsa_pooled);
            keep_existing_pooled = keep_blocks >= ps[1];
            if (keep_existing_pooled and @as(i64, ps[1]) * ratio + new_held < keep) return null;
            new_pooled_blocks = @min(keep_blocks, ps[1]);
        }
    }

    const new_aux: mlx.mlx_array = if (new_held > 0)
        try sliceCapBuf(s, acc.key_buf.array, 1, new_held)
    else
        .{ .ctx = null };
    errdefer if (new_aux.ctx != null) {
        _ = mlx.mlx_array_free(new_aux);
    };

    var new_pooled: mlx.mlx_array = .{ .ctx = null };
    if (new_pooled_blocks > 0 and !keep_existing_pooled) {
        const bank = if (use_pooled_buf) acc.pooled_buf.array else entry.qsa_pooled;
        new_pooled = try sliceCapBuf(s, bank, 1, keep_blocks);
    }
    return .{
        .keep = keep,
        .new_held = new_held,
        .new_aux = new_aux,
        .new_pooled = new_pooled,
        .keep_existing_pooled = keep_existing_pooled,
        .new_pooled_blocks = new_pooled_blocks,
    };
}

/// Infallible commit phase of `qsaResliceToKeep`.
pub fn qsaCommitReslice(entry: *SSMCacheEntry, prep: PreparedQsaReslice, s: mlx.mlx_stream) void {
    const acc = qsaAccel(entry);
    if (entry.aux_state.ctx != null) _ = mlx.mlx_array_free(entry.aux_state);
    entry.aux_state = prep.new_aux;
    acc.key_rows = prep.new_held;
    entry.qsa_hist_rows = prep.keep;
    if (!prep.keep_existing_pooled) {
        if (entry.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(entry.qsa_pooled);
        entry.qsa_pooled = prep.new_pooled;
    }
    acc.pooled_blocks = prep.new_pooled_blocks;
    if (acc.score_bank.ctx != null) _ = mlx.mlx_array_free(acc.score_bank);
    acc.score_bank = .{ .ctx = null };
    if (!mlx.engine.isStream(s)) {
        acc.score_buf.deinit();
        acc.score_buf = .none;
    }
    acc.score_blocks = 0;
}

/// Re-publish an entry's QSA views over the first `keep` rows of the capacity buffers it
/// already owns, instead of copying the history out and re-seeding it. False (the caller
/// falls back to the copy) when there is no capacity buffer: a restore, a cold entry, a
/// post-adopt head.
pub fn qsaResliceToKeep(entry: *SSMCacheEntry, keep: c_int, s: mlx.mlx_stream) !bool {
    const prep = (try qsaPrepareResliceToKeep(entry, keep, s)) orelse return false;
    qsaCommitReslice(entry, prep, s);
    return true;
}

fn sliceCapBuf(s: mlx.mlx_stream, buf: mlx.mlx_array, axis: usize, new_count: c_int) !mlx.mlx_array {
    if (new_count <= 0) return .{ .ctx = null };
    const sh = mlx.getShape(buf);
    const nd: usize = sh.len;
    var start = [_]c_int{ 0, 0, 0, 0 };
    var stop = [_]c_int{ 0, 0, 0, 0 };
    const strides = [_]c_int{ 1, 1, 1, 1 };
    for (sh, 0..) |d, i| stop[i] = d;
    stop[axis] = new_count;
    var view = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_slice(&view, buf, &start, nd, &stop, nd, &strides, nd, s));
    return view;
}

pub fn qsaTestMeanBlocks(keys: mlx.mlx_array, row0: c_int, n_blocks: c_int, ratio: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(keys);
    const n_rows = n_blocks * ratio;
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_slice(&flat, keys, &[_]c_int{ 0, row0, 0 }, 3, &[_]c_int{ sh[0], row0 + n_rows, sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    var kb4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kb4);
    try mlx.check(mlx.mlx_reshape(&kb4, flat, &[_]c_int{ sh[0], n_blocks, ratio, sh[2] }, 4, s));
    var f32b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32b);
    try mlx.check(mlx.mlx_astype(&f32b, kb4, .float32, s));
    var mean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mean);
    try mlx.check(mlx.mlx_mean_axis(&mean, f32b, 2, false, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, mean, .bfloat16, s));
    return out;
}

pub fn qsaTestAppendPool(xfm: *Trunk, entry: *SSMCacheEntry, chunk: mlx.mlx_array, offset: c_int, s: mlx.mlx_stream) !void {
    const ratio = @max(entry.qsa_ratio, 1);
    const add = mlx.getShape(chunk)[1];
    const kv = offset + add;
    // A feed is a request whose last row is its own: it binds the history there, past any earlier request's end.
    const acc = qsaAccel(entry);
    acc.end_rows = @max(acc.end_rows, @as(usize, @intCast(kv)));
    const nb = @divTrunc(kv, ratio);
    const nb_cached: c_int = if (entry.qsa_pooled.ctx != null) mlx.getShape(entry.qsa_pooled)[1] else 0;
    if (nb > nb_cached) {
        const leftover_n = offset - nb_cached * ratio;
        const n_new = nb - nb_cached;
        const need = n_new * ratio;
        const from_k = need - leftover_n;
        var kb_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kb_flat);
        if (leftover_n == 0) {
            try mlx.check(mlx.mlx_slice(&kb_flat, chunk, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, need, mlx.getShape(chunk)[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        } else {
            const ash = mlx.getShape(entry.aux_state);
            var leftover = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(leftover);
            try mlx.check(mlx.mlx_slice(&leftover, entry.aux_state, &[_]c_int{ 0, ash[1] - leftover_n, 0 }, 3, &[_]c_int{ ash[0], ash[1], ash[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            var k_part = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_part);
            try mlx.check(mlx.mlx_slice(&k_part, chunk, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, from_k, mlx.getShape(chunk)[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            const parts = [_]mlx.mlx_array{ leftover, k_part };
            const vec = mlx.mlx_vector_array_new_data(&parts, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_concatenate_axis(&kb_flat, vec, 1, s));
        }
        const hd = mlx.getShape(chunk)[2];
        var kb4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kb4);
        try mlx.check(mlx.mlx_reshape(&kb4, kb_flat, &[_]c_int{ 1, n_new, ratio, hd }, 4, s));
        var f32b = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f32b);
        try mlx.check(mlx.mlx_astype(&f32b, kb4, .float32, s));
        var mean = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mean);
        try mlx.check(mlx.mlx_mean_axis(&mean, f32b, 2, false, s));
        var new3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(new3);
        try mlx.check(mlx.mlx_astype(&new3, mean, .bfloat16, s));
        try qsaAppendPooled(xfm, entry, new3, nb_cached);
    }
    try qsaAppendKeys(xfm, entry, chunk, offset);
}

pub fn qsaHistoryBytesHeld(cps: []const SSMCheckpoint) u64 {
    var total: u64 = 0;
    for (cps) |cp| {
        for (cp.layers) |l| {
            inline for (.{ l.aux_state, l.qsa_pooled }) |arr| {
                if (arr.ctx != null) total += @as(u64, mlx.mlx_array_size(arr)) * @as(u64, mlx.mlx_array_itemsize(arr));
            }
        }
    }
    return total;
}

/// QSA indexer key history lives on full-attention layers: `aux_state` is
/// `[B, kv, idx_hd]` and there is no conv recurrence (`conv_state` null or
/// an empty handle). PLE's dilated-conv window is `aux_state` on a GDN
/// layer that HAS a real `conv_state` — that window is O(1) and stays in
/// every checkpoint.
pub fn ssmAuxIsQsaHistory(e: *const SSMCacheEntry) bool {
    if (isLoopGdnBlob(e.qsa_pooled)) return false;
    if (e.qsa_pooled.ctx != null) return true;
    if (e.aux_state.ctx == null) return false;
    if (e.conv_state.ctx == null) return true;
    return mlx.mlx_array_size(e.conv_state) == 0;
}

pub fn qsaHistoryRows(e: *const SSMCacheEntry) c_int {
    if (e.qsa_hist_rows > 0) return e.qsa_hist_rows;
    if (!ssmAuxIsQsaHistory(e)) return 0;
    if (e.aux_state.ctx == null) return 0;
    const sh = mlx.getShape(e.aux_state);
    return if (sh.len >= 2) sh[1] else 0;
}

/// Whether a snapshot layer carries loop extra-pass QSA K/V (`!initialized` with `qsa_rows > 0`
/// and packed `conv_state`/`ssm_state`).
pub fn snapshotHasLoopExtraKv(l: *const SSMCacheEntrySnapshot) bool {
    return !l.initialized and l.qsa_rows > 0 and l.conv_state.ctx != null and l.ssm_state.ctx != null;
}

/// Exact byte size `sliceQsaHistoryOntoCheckpoint` will materialize on a `!initialized` layer
/// when slicing `src_l`'s packed loop extra-pass QSA K/V (`conv_state`/`ssm_state`) to `dst_pos`.
/// Pure metadata math (no `mlx_array_eval`): handles both quantized 1D `uint8` blobs (`LOOP_QKV_MAGIC`)
/// and dense 4D `[E, kv_h, pos, hd]` tensors.
pub fn slicedLoopExtraKvBytes(src_l: *const SSMCacheEntrySnapshot, src_pos: usize, dst_pos: usize) u64 {
    if (!snapshotHasLoopExtraKv(src_l) or dst_pos == 0) return 0;
    return slicedLoopExtraKvSideBytes(src_l.conv_state, src_l.qsa_rows, src_pos, dst_pos) +|
        slicedLoopExtraKvSideBytes(src_l.ssm_state, src_l.qsa_rows, src_pos, dst_pos);
}

fn slicedLoopExtraKvSideBytes(arr: mlx.mlx_array, qsa_rows: c_int, src_pos: usize, dst_pos: usize) u64 {
    if (arr.ctx == null or dst_pos == 0) return 0;
    const is_u8 = mlx.mlx_array_dtype(arr) == .uint8 and mlx.mlx_array_ndim(arr) == 1;
    if (is_u8) {
        const total: u64 = @intCast(mlx.mlx_array_size(arr));
        if (total < LOOP_QKV_HDR_BYTES) return 0;
        const rows: u64 = if (qsa_rows > 0) @intCast(qsa_rows) else @intCast(src_pos);
        if (rows == 0) return 0;
        const keep: u64 = @min(@as(u64, dst_pos), rows);
        const payload = total - LOOP_QKV_HDR_BYTES;
        return LOOP_QKV_HDR_BYTES +| (payload / rows) *| keep;
    }
    const sh = mlx.getShape(arr);
    if (sh.len != 4 or sh[2] <= 0) return 0;
    const rows: u64 = @intCast(sh[2]);
    const keep: u64 = @min(@as(u64, dst_pos), rows);
    const nbytes = @as(u64, mlx.mlx_array_size(arr)) *| @as(u64, mlx.mlx_array_itemsize(arr));
    return (nbytes / rows) *| keep;
}

pub fn checkpointHasLoopExtraKv(cp: *const SSMCheckpoint) bool {
    for (cp.layers) |*l| {
        if (snapshotHasLoopExtraKv(l)) return true;
    }
    return false;
}

/// `ssmAuxIsQsaHistory` over a snapshot layer.
/// Distinguishes loop core GDN layers (which pack extra-pass conv/ssm into `aux_state`/`qsa_pooled`
/// with `initialized == true` and `qsa_rows == 0`) from loop core QSA layers (which pack extra-pass
/// K/V into `conv_state`/`ssm_state` with `initialized == false` and `qsa_rows > 0`).
pub fn snapshotHasQsaHistory(l: *const SSMCacheEntrySnapshot) bool {
    // Loop core GDN layers pack 4D extra-pass `ssm_state` (`[E, hv, dv, dk]`) into `qsa_pooled` alongside
    // `initialized = true` + `aux_state`; real/synthetic QSA pooled banks are always 3D (`[B, blocks, idx_hd]`).
    if (l.initialized and l.aux_state.ctx != null and l.qsa_pooled.ctx != null and mlx.mlx_array_ndim(l.qsa_pooled) == 4) return false;
    // A PLE layer in the loop core packs the extra-pass GDN stacks into `qsa_pooled` as a flat blob.
    if (isLoopGdnBlob(l.qsa_pooled)) return false;
    if (!l.initialized and l.qsa_rows > 0 and (l.aux_state.ctx != null or l.qsa_pooled.ctx != null)) return true;
    return ssmAuxIsQsaHistory(&.{
        .conv_state = l.conv_state,
        .ssm_state = l.ssm_state,
        .aux_state = l.aux_state,
        .qsa_pooled = l.qsa_pooled,
        .initialized = l.initialized,
    });
}

pub fn checkpointHasQsaHistory(cp: *const SSMCheckpoint) bool {
    for (cp.layers) |*l| {
        if (snapshotHasQsaHistory(l)) return true;
    }
    return false;
}

/// Whether the pooled indexer bank — the history proper — lives on THIS checkpoint. Every
/// checkpoint carries its own raw leftover, so `checkpointHasQsaHistory` cannot answer "is this
/// the bank's home": a mid-block snap says yes on the leftover alone.
pub fn checkpointHasQsaPooled(cp: *const SSMCheckpoint) bool {
    for (cp.layers) |*l| {
        if (snapshotHasQsaHistory(l) and l.qsa_pooled.ctx != null) return true;
    }
    return false;
}

pub fn checkpointQsaAuxRows(cp: *const SSMCheckpoint) c_int {
    var r: c_int = 0;
    for (cp.layers) |*l| {
        if (!snapshotHasQsaHistory(l)) continue;
        if (l.qsa_rows > r) r = l.qsa_rows;
    }
    return r;
}

/// Raw leftover rows a checkpoint carries (0 on a non-QSA layer, and on a QSA layer whose
/// position is block-aligned).
fn checkpointQsaLeftoverRows(cp: *const SSMCheckpoint) c_int {
    var rows: c_int = 0;
    for (cp.layers) |*l| {
        if (!snapshotHasQsaHistory(l)) continue;
        if (l.aux_state.ctx == null) continue;
        const sh = mlx.getShape(l.aux_state);
        if (sh.len >= 2 and sh[1] > rows) rows = sh[1];
    }
    return rows;
}

fn qsaCoverTestCp(ring: c_int, blocks: c_int, rows: c_int, ratio: c_int, hd: c_int, s: mlx.mlx_stream) !SSMCheckpoint {
    const layers = try std.testing.allocator.alloc(SSMCacheEntrySnapshot, 1);
    errdefer std.testing.allocator.free(layers);
    layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = ratio, .qsa_rows = rows };
    var cp: SSMCheckpoint = .{ .pos = @intCast(rows), .layers = layers };
    errdefer cp.deinit(std.testing.allocator);
    if (ring > 0) {
        layers[0].aux_state = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&layers[0].aux_state, &[_]c_int{ 1, ring, hd }, 3, .float32, s));
    }
    if (blocks > 0) {
        layers[0].qsa_pooled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&layers[0].qsa_pooled, &[_]c_int{ 1, blocks, hd }, 3, .float32, s));
    }
    return cp;
}

/// Physical token rows held by a snapshot layer's packed loop extra-pass K/V (`conv_state`/`ssm_state`),
/// capped by `l.qsa_rows`. Returns 0 when the layer does not carry valid loop extra-pass K/V.
fn snapshotLoopExtraKvRows(l: *const SSMCacheEntrySnapshot) c_int {
    if (!snapshotHasLoopExtraKv(l)) return 0;
    if (mlx.mlx_array_dtype(l.conv_state) == .uint8 and mlx.mlx_array_ndim(l.conv_state) == 1) {
        if (mlx.mlx_array_dtype(l.ssm_state) != .uint8 or mlx.mlx_array_ndim(l.ssm_state) != 1) return 0;
        if (mlx.mlx_array_eval(l.conv_state) != 0 or mlx.mlx_array_eval(l.ssm_state) != 0) return 0;
        const k_ptr = mlx.mlx_array_data_uint8(l.conv_state) orelse return 0;
        const v_ptr = mlx.mlx_array_data_uint8(l.ssm_state) orelse return 0;
        const lay_k = parseLoopQkvLayout(k_ptr[0..mlx.mlx_array_size(l.conv_state)]) catch return 0;
        const lay_v = parseLoopQkvLayout(v_ptr[0..mlx.mlx_array_size(l.ssm_state)]) catch return 0;
        if (lay_k.pos != lay_v.pos) return 0;
        const phys = std.math.cast(c_int, lay_k.pos) orelse return 0;
        return @min(l.qsa_rows, phys);
    }
    const ksh = mlx.getShape(l.conv_state);
    const vsh = mlx.getShape(l.ssm_state);
    if (ksh.len != 4 or vsh.len != 4 or ksh[2] != vsh[2] or ksh[2] <= 0) return 0;
    return @min(l.qsa_rows, ksh[2]);
}

/// Whether a QSA restore at `pos` has its whole indexer history (and, when loop extra-pass K/V is
/// present on `src`, its full extra-pass K/V prefix): `cp` — the checkpoint being restored — carries
/// the raw leftover for `pos` (the `pos % ratio` rows the next append re-pools), and `src` a pooled
/// bank reaching `pos`. A ring sliced at another position is a miss, never a silently wrong leftover.
pub fn checkpointQsaCoversPos(cp: *const SSMCheckpoint, src: *const SSMCheckpoint, pos: usize) bool {
    const p: c_int = @intCast(pos);
    for (src.layers) |*l| {
        if (!snapshotHasLoopExtraKv(l)) continue;
        if (snapshotLoopExtraKvRows(l) < p) return false;
    }
    const logical = checkpointQsaAuxRows(src);
    if (logical == 0) return true;
    if (logical < p) return false;
    var has_pooled = false;
    var pblocks: c_int = 0;
    var ratio: c_int = 4;
    for (src.layers) |*l| {
        if (!snapshotHasQsaHistory(l)) continue;
        if (l.qsa_ratio > 0) ratio = l.qsa_ratio;
        if (l.qsa_pooled.ctx == null) continue;
        has_pooled = true;
        const ps = mlx.getShape(l.qsa_pooled);
        if (ps.len >= 2 and ps[1] > pblocks) pblocks = ps[1];
    }
    const r = @max(ratio, 1);
    if (has_pooled and pblocks < @divTrunc(p, r)) return false;
    if (!has_pooled) return qsaSourceHoldsRowsAt(src, p, p);
    const want_lv = @mod(p, r);
    const cp_rows = checkpointQsaLeftoverRows(cp);
    if (cp_rows == 0) return qsaSourceHoldsRowsAt(src, p, want_lv);
    if (cp_rows == want_lv) return true;
    return qsaSourceHoldsRowsAt(cp, p, want_lv) or qsaSourceHoldsRowsAt(src, p, want_lv);
}

pub fn qsaEntrySatisfiesForward(e: *const SSMCacheEntry, pos: c_int) bool {
    if (!ssmAuxIsQsaHistory(e)) return true;
    if (qsaHistoryRows(e) != pos) return false;
    const ratio = @max(e.qsa_ratio, 1);
    const blocks: c_int = if (e.qsa_pooled.ctx != null) mlx.getShape(e.qsa_pooled)[1] else 0;
    const held: c_int = if (e.aux_state.ctx != null) mlx.getShape(e.aux_state)[1] else 0;
    return blocks * ratio + held >= pos;
}

pub fn qsaRestoreSatisfiesForward(entries: []const SSMCacheEntry, pos: usize) bool {
    const p: c_int = @intCast(pos);
    for (entries) |*e| {
        if (!qsaEntrySatisfiesForward(e, p)) return false;
    }
    return true;
}

pub fn checkpointListHasQsaPooled(cps: []const SSMCheckpoint) bool {
    for (cps) |*cp| {
        if (checkpointHasQsaPooled(cp)) return true;
    }
    return false;
}

/// Whether every QSA layer of `src` physically holds the `want` raw rows ending at `pos`.
fn qsaSourceHoldsRowsAt(src: *const SSMCheckpoint, pos: c_int, want: c_int) bool {
    if (want <= 0) return true;
    var any = false;
    for (src.layers) |*l| {
        if (!snapshotHasQsaHistory(l)) continue;
        if (l.aux_state.ctx == null) return false;
        const sh = mlx.getShape(l.aux_state);
        if (sh.len < 2) return false;
        const hist: c_int = if (l.qsa_rows > 0) l.qsa_rows else sh[1];
        if (pos > hist or pos - want < hist - sh[1]) return false;
        any = true;
    }
    return any;
}

/// Copy QSA aux/pooled from the live entries onto the LATEST checkpoint —
/// ONE materialized copy, sliced to that checkpoint's position (a cancel
/// handoff attaches while the live history is ahead of the last stride
/// snap). Older snaps in `cps` drop any history they carried. No-op when
/// `cps` is empty or no layer holds QSA history.
pub fn attachQsaHistoryToLatest(cps: []SSMCheckpoint, live: []const SSMCacheEntry, s: mlx.mlx_stream) !void {
    return attachQsaHistoryToLatestMode(cps, live, s, .copy);
}

/// Rows a handed-off history may pin past the checkpoint's position before the handoff
/// materializes instead: an entry must never pin much more than `ssmCheckpointBytes` bills.
pub const QSA_HANDOFF_MAX_SLACK_ROWS: c_int = 16384;

/// The commit boundary: hand the slot's live QSA history to the latest checkpoint as a slice
/// view of the live capacity buffer, sliced to that checkpoint's position. The slot dies right
/// after, so the entry ends up the buffer's only owner. Too much slack materializes instead.
pub fn handoffQsaHistoryToLatest(cps: []SSMCheckpoint, live: []const SSMCacheEntry, s: mlx.mlx_stream) !void {
    return attachQsaHistoryToLatestMode(cps, live, s, .share);
}

/// The commit boundary of an entry that stays: like `handoffQsaHistoryToLatest`, but the checkpoint pins no slack, so the
/// entry holds the rows it is billed for. A history whose capacity buffer holds more than the checkpoint's blocks is copied.
pub fn commitQsaHistoryToLatest(cps: []SSMCheckpoint, live: []const SSMCacheEntry, s: mlx.mlx_stream) !void {
    return attachQsaHistoryToLatestMode(cps, live, s, .keep);
}

/// Transient write-through borrow: view the live QSA pooled bank sliced to the checkpoint's
/// position with no slack materialization. Caller must drop the borrowed history before returning
/// so the live capacity buffer is never pinned past the synchronous staging call.
pub fn lendQsaHistoryToLatest(cps: []SSMCheckpoint, live: []const SSMCacheEntry, s: mlx.mlx_stream) !void {
    return attachQsaHistoryToLatestMode(cps, live, s, .lend);
}

pub const QsaAttachMode = enum { copy, share, keep, lend };

/// Does sharing `buf_rows` rows of capacity for a `keep`-row snap pin more slack than `QSA_HANDOFF_MAX_SLACK_ROWS`?
pub fn qsaHandoffExceedsSlack(buf_rows: c_int, keep: c_int) bool {
    return buf_rows - keep > QSA_HANDOFF_MAX_SLACK_ROWS;
}

/// Tokens the pooled bank's capacity buffer holds: the buffer a view of the bank pins. Zero where the bank has no capacity
/// buffer, which a handoff never shares.
fn qsaPooledCapacityRows(src: *const SSMCacheEntry) c_int {
    const acc = qsaAccelConst(src);
    if (acc.pooled_buf.array.ctx == null) return 0;
    return mlx.getShape(acc.pooled_buf.array)[1] * @max(src.qsa_ratio, 1);
}

/// Does a lend of `src`'s bank as a view pin more slack past `keep` rows than `QSA_HANDOFF_MAX_SLACK_ROWS`?
fn qsaHandoffMustMaterialize(src: *const SSMCacheEntry, keep: c_int) bool {
    return qsaHandoffExceedsSlack(qsaPooledCapacityRows(src), keep);
}

/// Does the pooled bank's capacity buffer hold blocks past the ones a `keep`-row checkpoint keeps?
fn qsaPooledBufferHoldsPast(src: *const SSMCacheEntry, keep: c_int) bool {
    return qsaPooledCapacityRows(src) > keptPooledBlocks(keep, src.qsa_ratio) * @max(src.qsa_ratio, 1);
}

fn attachQsaHistoryToLatestMode(cps: []SSMCheckpoint, live: []const SSMCacheEntry, s: mlx.mlx_stream, mode: QsaAttachMode) !void {
    const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();
    if (cps.len == 0) return;
    const cp = &cps[cps.len - 1];
    if (cp.layers.len != live.len) return error.SsmCheckpointLayerMismatch;
    // Partial QSA banks across layers would mark `checkpointHasQsaPooled(cp)` true with missing layers
    // and pin the failing layer's reservation buffer; roll every bank on `cp` back on any copy or eval failure.
    errdefer dropQsaHistory(cp);
    const keep: c_int = @intCast(cp.pos);
    var copied: usize = 0;
    for (cp.layers, live) |*dst, *src| {
        if (!ssmAuxIsQsaHistory(src)) continue;
        const src_acc = qsaAccelConst(src);
        const materialize = switch (mode) {
            .copy => true,
            .share => qsaHandoffMustMaterialize(src, keep) or src_acc.pooled_buf.array.ctx == null,
            .keep => qsaPooledBufferHoldsPast(src, keep) or src_acc.pooled_buf.array.ctx == null,
            .lend => false,
        };
        if (src.qsa_pooled.ctx != null) {
            if (dst.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(dst.qsa_pooled);
            // Cut to the checkpoint's blocks first: a copy then holds only those, never the whole live bank beside them.
            dst.qsa_pooled = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&dst.qsa_pooled, src.qsa_pooled));
            try truncatePooled(&dst.qsa_pooled, keep, src.qsa_ratio, s, false);
            var stacked_ok = false;
            if (loopExtraOfConst(src)) |le| if (le.extra_kv != null and le.extra_ssm.len > 0 and dst.qsa_pooled.ctx != null) {
                // Stack extra-pass pooled banks along axis 0 (`[1 + E, nb, idx_hd]`) so SSD/RAM round-trips all passes.
                const pvec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(pvec);
                _ = mlx.mlx_vector_array_append_value(pvec, dst.qsa_pooled);
                var ex_p = try le.gpa.alloc(mlx.mlx_array, le.extra_ssm.len);
                defer {
                    for (ex_p) |a| if (a.ctx != null) {
                        _ = mlx.mlx_array_free(a);
                    };
                    le.gpa.free(ex_p);
                }
                @memset(ex_p, .{ .ctx = null });
                var ok = true;
                for (le.extra_ssm, 0..) |*xs, i| {
                    if (xs.qsa_pooled.ctx == null) {
                        ok = false;
                        break;
                    }
                    ex_p[i] = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_array_set(&ex_p[i], xs.qsa_pooled));
                    try truncatePooled(&ex_p[i], keep, xs.qsa_ratio, s, false);
                    if (ex_p[i].ctx == null) {
                        ok = false;
                        break;
                    }
                    _ = mlx.mlx_vector_array_append_value(pvec, ex_p[i]);
                }
                if (ok) {
                    var stacked = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(stacked);
                    try mlx.check(mlx.mlx_concatenate_axis(&stacked, pvec, 0, s));
                    const own = try materializedOwnedCopy(s, stacked);
                    _ = mlx.mlx_array_free(stacked);
                    _ = mlx.mlx_array_free(dst.qsa_pooled);
                    dst.qsa_pooled = own;
                    stacked_ok = true;
                }
            };
            if (!stacked_ok and materialize and dst.qsa_pooled.ctx != null) {
                const own = try materializedOwnedCopy(s, dst.qsa_pooled);
                _ = mlx.mlx_array_free(dst.qsa_pooled);
                dst.qsa_pooled = own;
            }
        }
        dst.qsa_ratio = src.qsa_ratio;
        copied += 1;
    }
    // Also attach extra-pass GDN/QSA KV states if `cp` came from `handOverSsmCheckpoint` without them yet.
    try attachLoopExtraToCheckpoint(cp, live, s);
    if (copied == 0) return;
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    var n: usize = 0;
    for (cp.layers) |*l| {
        if (!snapshotHasQsaHistory(l)) continue;
        inline for (.{ l.aux_state, l.qsa_pooled }) |arr| {
            if (arr.ctx != null) {
                _ = mlx.mlx_vector_array_append_value(vec, arr);
                n += 1;
            }
        }
    }
    if (n > 0) try mlx.check(mlx.mlx_eval(vec));
    recordQsaRowsOnCheckpoints(cps, live);
    keepOnlyLatestQsaHistory(cps);
}

fn recordQsaRowsOnCheckpoints(cps: []SSMCheckpoint, live: []const SSMCacheEntry) void {
    for (cps) |*cp| {
        if (cp.layers.len != live.len) continue;
        const pos_rows: c_int = @intCast(cp.pos);
        for (cp.layers, live) |*dst, src| {
            if (!ssmAuxIsQsaHistory(&src)) continue;
            if (dst.qsa_rows == 0) dst.qsa_rows = pos_rows;
            dst.qsa_ratio = src.qsa_ratio;
        }
    }
}

/// Keep the QSA history on the NEWEST snap that carries it and drop it from
/// every older one. A prefix-extend merge inherits the previous turn's latest
/// snap, so without this an agent session holds one full copy per turn.
pub fn keepOnlyLatestQsaHistory(cps: []SSMCheckpoint) void {
    var i = cps.len;
    var kept: ?usize = null;
    while (i > 0) {
        i -= 1;
        if (!checkpointHasQsaPooled(&cps[i])) continue;
        if (kept == null) {
            kept = i;
            continue;
        }
        dropQsaHistory(&cps[i]);
    }
    // The packed loop extra-pass QSA K/V is duplicated on every checkpoint too, but only the
    // history's home needs it: `applyQsaHistoryAt` slices it back to any older restore point, and
    // `sliceQsaHistoryOntoCheckpoint` re-slices it onto the last kept checkpoint on trim/shed.
    // Thin ONLY checkpoints strictly older than `home` (`cps[0..home_idx]`), and ONLY per-layer
    // when `home` carries that layer's loop extra-pass K/V with at least as many rows, so a
    // bank-less tail, non-QSA looped model, or mismatched layer never strands a restore point.
    // A no-op for a non-loop model, where `snapshotHasLoopExtraKv` is never true.
    const home_idx = kept orelse return;
    const home = &cps[home_idx];
    if (!checkpointHasLoopExtraKv(home)) return;
    for (cps[0..home_idx]) |*cp| {
        if (cp.pos > home.pos or cp.layers.len != home.layers.len) continue;
        dropLoopExtraKvCoveredBy(cp, home);
    }
}

fn dropLoopExtraKvCoveredBy(cp: *SSMCheckpoint, home: *const SSMCheckpoint) void {
    for (cp.layers, home.layers) |*l, *hl| {
        if (!snapshotHasLoopExtraKv(l)) continue;
        if (!snapshotHasLoopExtraKv(hl)) continue;
        if (hl.qsa_rows < l.qsa_rows) continue;
        if (l.conv_state.ctx != null) _ = mlx.mlx_array_free(l.conv_state);
        l.conv_state = .{ .ctx = null };
        if (l.ssm_state.ctx != null) _ = mlx.mlx_array_free(l.ssm_state);
        l.ssm_state = .{ .ctx = null };
        // `qsa_rows` stays: a layer may also carry QSA history or disk metadata whose rows it records.
    }
}

/// Free the pooled QSA banks `cp` carries (preserving loop extra-pass GDN states stored on GDN layers).
pub fn dropQsaHistory(cp: *SSMCheckpoint) void {
    for (cp.layers) |*l| {
        if (!snapshotHasQsaHistory(l)) continue;
        if (l.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(l.qsa_pooled);
        l.qsa_pooled = .{ .ctx = null };
    }
}

/// Any live QSA layer holds indexer history. On a QSA arch a restore that
/// leaves this false cannot prefill (QsaHistoryGap) — the cache treats it
/// as a miss.
pub fn entriesHaveQsaHistory(entries: []const SSMCacheEntry) bool {
    for (entries) |*e| {
        if (ssmAuxIsQsaHistory(e)) return true;
    }
    return false;
}

/// Overlay QSA history from `src_cp` (the entry's latest snap, full length)
/// onto `entries` already restored to `pos`. Slices aux to `pos` rows and
/// pooled to `pos/ratio` blocks. No-op on PLE/GDN layers (they already
/// hold the per-position window from `restoreSsmCheckpoint`).
/// `materialize` false = the destination holds a slice of `src_cp`'s bank (safe when the
/// checkpoint outlives the slot's first append); true = an owned copy, required when the
/// source is a transient such as the SSD tier's overlay.
pub fn applyQsaHistoryAt(entries: []SSMCacheEntry, src_cp: *const SSMCheckpoint, pos: usize, s: mlx.mlx_stream, materialize: bool) !void {
    if (entries.len != src_cp.layers.len) return error.SsmCheckpointLayerMismatch;
    const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();
    const keep: c_int = @intCast(pos);
    for (entries, src_cp.layers) |*dst, src| {
        const has_qsa_hist = snapshotHasQsaHistory(&src);
        const has_loop_kv = snapshotHasLoopExtraKv(&src);
        if (!has_qsa_hist and !has_loop_kv) continue;
        // After restoreSsmCheckpoint a QSA layer has no conv window.
        if (dst.conv_state.ctx != null and mlx.mlx_array_size(dst.conv_state) > 0) continue;
        if (has_qsa_hist) {
            const src_hist: c_int = if (src.qsa_rows > 0) src.qsa_rows else blk: {
                if (src.qsa_pooled.ctx == null) break :blk 0;
                break :blk keep;
            };
            if (src_hist < keep) return error.QsaHistoryGap;
            var own = dst.aux_state;
            dst.aux_state = .{ .ctx = null };
            // A failure below hands the entry its own leftover back (never a freed handle), for the caller's reset to free.
            errdefer if (own.ctx != null) {
                if (dst.aux_state.ctx != null) _ = mlx.mlx_array_free(dst.aux_state);
                dst.aux_state = own;
            };
            const acc = qsaAccel(dst);
            acc.key_buf.deinit();
            acc.key_buf = .none;
            acc.key_rows = 0;
            acc.pooled_buf.deinit();
            acc.pooled_buf = .none;
            if (dst.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(dst.qsa_pooled);
            dst.qsa_pooled = .{ .ctx = null };
            acc.pooled_blocks = 0;
            acc.clearScoreBank();
            const ratio = @max(src.qsa_ratio, 1);
            const stacked_passes: c_int = blk: {
                if (src.qsa_pooled.ctx != null) {
                    const ps = mlx.getShape(src.qsa_pooled);
                    if (ps.len >= 1 and ps[0] > 1) break :blk ps[0];
                }
                if (src.aux_state.ctx != null) {
                    const ash = mlx.getShape(src.aux_state);
                    if (ash.len >= 1 and ash[0] > 1) break :blk ash[0];
                }
                if (own.ctx != null) {
                    const osh = mlx.getShape(own);
                    if (osh.len >= 1 and osh[0] > 1) break :blk osh[0];
                }
                break :blk 1;
            };
            if (src.qsa_pooled.ctx != null) {
                const ps = mlx.getShape(src.qsa_pooled);
                const need_blocks = @divTrunc(keep, ratio);
                if (ps.len < 3 or ps[1] < need_blocks) return error.QsaHistoryGap;
                if (stacked_passes > 1) {
                    if (need_blocks > 0) {
                        var p0 = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(p0);
                        try mlx.check(mlx.mlx_slice(&p0, src.qsa_pooled, &.{ 0, 0, 0 }, 3, &.{ 1, need_blocks, ps[2] }, 3, &.{ 1, 1, 1 }, 3, s));
                        dst.qsa_pooled = try materializedOwnedCopy(s, p0);
                    } else {
                        dst.qsa_pooled = .{ .ctx = null };
                    }
                } else {
                    // Cut to `keep` before materializing so a longer source bank is never copied twice.
                    dst.qsa_pooled = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_array_set(&dst.qsa_pooled, src.qsa_pooled));
                    try truncatePooled(&dst.qsa_pooled, keep, ratio, s, false);
                    if (materialize and dst.qsa_pooled.ctx != null) {
                        const owned_copy = try materializedOwnedCopy(s, dst.qsa_pooled);
                        _ = mlx.mlx_array_free(dst.qsa_pooled);
                        dst.qsa_pooled = owned_copy;
                    }
                }
            }
            const from_src = blk: {
                if (stacked_passes > 1 and src.aux_state.ctx != null) {
                    const ash = mlx.getShape(src.aux_state);
                    if (ash.len == 3 and ash[0] >= stacked_passes and ash[1] > 0) {
                        var a0 = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(a0);
                        try mlx.check(mlx.mlx_slice(&a0, src.aux_state, &.{ 0, 0, 0 }, 3, &.{ 1, ash[1], ash[2] }, 3, &.{ 1, 1, 1 }, 3, s));
                        break :blk try qsaLeftoverAt(a0, src_hist, keep, ratio, s);
                    }
                }
                break :blk try qsaLeftoverAt(src.aux_state, src_hist, keep, ratio, s);
            };
            // Keep stacked `own` alive through extra-pass slicing when `from_src == null` (earlier checkpoint
            // whose `pos < src.pos` falls outside `src`'s raw-key ring), then free it cleanly.
            var stacked_own: mlx.mlx_array = .{ .ctx = null };
            defer if (stacked_own.ctx != null) {
                _ = mlx.mlx_array_free(stacked_own);
            };
            if (from_src.ctx != null) {
                if (own.ctx != null) {
                    _ = mlx.mlx_array_free(own);
                    own = .{ .ctx = null };
                }
                dst.aux_state = from_src;
            } else if (own.ctx != null) {
                const osh = mlx.getShape(own);
                if (stacked_passes > 1 and osh.len == 3 and osh[0] >= stacked_passes) {
                    if (osh[1] > 0) {
                        var o0 = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(o0);
                        try mlx.check(mlx.mlx_slice(&o0, own, &.{ 0, 0, 0 }, 3, &.{ 1, osh[1], osh[2] }, 3, &.{ 1, 1, 1 }, 3, s));
                        dst.aux_state = try materializedOwnedCopy(s, o0);
                    } else {
                        dst.aux_state = .{ .ctx = null };
                    }
                    stacked_own = own;
                    own = .{ .ctx = null };
                } else {
                    dst.aux_state = own;
                    own = .{ .ctx = null };
                }
            } else {
                dst.aux_state = .{ .ctx = null };
            }
            dst.qsa_ratio = src.qsa_ratio;
            dst.qsa_hist_rows = keep;
            acc.key_rows = if (dst.aux_state.ctx != null) mlx.getShape(dst.aux_state)[1] else 0;
            if (dst.qsa_pooled.ctx != null) {
                const ps = mlx.getShape(dst.qsa_pooled);
                acc.pooled_blocks = if (ps.len >= 2) ps[1] else 0;
            }
            // Unpack extra-pass QSA history slices (`rows 1..stacked_passes`) into `loop_extra.extra_ssm`!
            if (stacked_passes > 1) {
                const extra_n: usize = @intCast(stacked_passes - 1);
                const le = try ensureLoopLayerExtra(dst, std.heap.c_allocator, extra_n, null);
                for (le.extra_ssm, 0..) |*xs, pi| {
                    const p_row: c_int = @intCast(pi + 1);
                    const xacc = qsaAccel(xs);
                    xacc.key_buf.deinit();
                    xacc.key_buf = .none;
                    xacc.key_rows = 0;
                    xacc.pooled_buf.deinit();
                    xacc.pooled_buf = .none;
                    xacc.pooled_blocks = 0;
                    xacc.clearScoreBank();
                    if (xs.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(xs.qsa_pooled);
                    xs.qsa_pooled = .{ .ctx = null };
                    if (xs.aux_state.ctx != null) _ = mlx.mlx_array_free(xs.aux_state);
                    xs.aux_state = .{ .ctx = null };
                    if (src.qsa_pooled.ctx != null) {
                        const ps = mlx.getShape(src.qsa_pooled);
                        if (ps[0] > p_row) {
                            var pv = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(pv);
                            try mlx.check(mlx.mlx_slice(&pv, src.qsa_pooled, &.{ p_row, 0, 0 }, 3, &.{ p_row + 1, ps[1], ps[2] }, 3, &.{ 1, 1, 1 }, 3, s));
                            xs.qsa_pooled = try materializedOwnedCopy(s, pv);
                            try truncatePooled(&xs.qsa_pooled, keep, ratio, s, true);
                        }
                    }
                    if (from_src.ctx != null and src.aux_state.ctx != null) {
                        const ash = mlx.getShape(src.aux_state);
                        if (ash.len == 3 and ash[0] > p_row and ash[1] > 0) {
                            var av = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(av);
                            try mlx.check(mlx.mlx_slice(&av, src.aux_state, &.{ p_row, 0, 0 }, 3, &.{ p_row + 1, ash[1], ash[2] }, 3, &.{ 1, 1, 1 }, 3, s));
                            xs.aux_state = try qsaLeftoverAt(av, src_hist, keep, ratio, s);
                        }
                    } else if (stacked_own.ctx != null) {
                        const osh = mlx.getShape(stacked_own);
                        if (osh.len == 3 and osh[0] > p_row and osh[1] > 0) {
                            var ov = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(ov);
                            try mlx.check(mlx.mlx_slice(&ov, stacked_own, &.{ p_row, 0, 0 }, 3, &.{ p_row + 1, osh[1], osh[2] }, 3, &.{ 1, 1, 1 }, 3, s));
                            xs.aux_state = try materializedOwnedCopy(s, ov);
                        }
                    }
                    xs.qsa_ratio = src.qsa_ratio;
                    xs.qsa_hist_rows = keep;
                    xacc.key_rows = if (xs.aux_state.ctx != null) mlx.getShape(xs.aux_state)[1] else 0;
                    if (xs.qsa_pooled.ctx != null) {
                        const ps = mlx.getShape(xs.qsa_pooled);
                        xacc.pooled_blocks = if (ps.len >= 2) ps[1] else 0;
                    }
                }
            }
        }
        if (has_loop_kv) {
            if (src.qsa_rows < keep) return error.QsaHistoryGap;
            var sl = try sliceExtraKvToPos(std.heap.c_allocator, src.conv_state, src.ssm_state, pos, s);
            errdefer {
                if (sl.k.ctx != null) _ = mlx.mlx_array_free(sl.k);
                if (sl.v.ctx != null) _ = mlx.mlx_array_free(sl.v);
            }
            try tryStashPendingLoop(dst, &sl.k, &sl.v, true, pos);
            if (!has_qsa_hist) {
                dst.qsa_ratio = src.qsa_ratio;
                if (dst.qsa_hist_rows == 0) dst.qsa_hist_rows = keep;
            }
        }
    }
}

/// Copy QSA aux/pooled from `src` onto `dst`, sliced to `pos` rows. Used when
/// a byte-budget trim would drop the latest snap — the only one that carries
/// the indexer history. A 122880-token trim that freed that snap left aux
/// empty; the next prefill then reshaped a 4096-row chunk into
/// `(1, nb, 4, 128)` and aborted (MLX reshape, 77% RAM — not an OOM).
/// `pos` is `dst.pos`: a checkpoint's aux is normalized to exactly `pos % ratio` rows at
/// capture, which is what the keep-own arm relies on when the source cannot supply them.
pub fn sliceQsaHistoryOntoCheckpoint(dst: *SSMCheckpoint, src: *const SSMCheckpoint, pos: usize, s: mlx.mlx_stream) !void {
    if (dst.layers.len != src.layers.len) return error.SsmCheckpointLayerMismatch;
    const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();

    // Stage all replacements without mutating `dst` until every layer slice and `mlx_eval`
    // succeeds, so any failure leaves `dst` (including pre-existing `pos % ratio` raw-key
    // leftovers in `aux_state` and any pre-existing loop/pooled arrays) completely intact.
    const StagedLayer = struct {
        qsa_touched: bool = false,
        set_pooled: bool = false,
        pooled: mlx.mlx_array = .{ .ctx = null },
        aux_action: enum { keep, replace, clear } = .keep,
        aux: mlx.mlx_array = .{ .ctx = null },
        loop_touched: bool = false,
        loop_clear: bool = false,
        loop_k: mlx.mlx_array = .{ .ctx = null },
        loop_v: mlx.mlx_array = .{ .ctx = null },
        qsa_rows: c_int = 0,
        qsa_ratio: c_int = 4,

        fn deinitUnused(self: *@This()) void {
            if (self.pooled.ctx != null) {
                _ = mlx.mlx_array_free(self.pooled);
                self.pooled = .{ .ctx = null };
            }
            if (self.aux.ctx != null) {
                _ = mlx.mlx_array_free(self.aux);
                self.aux = .{ .ctx = null };
            }
            if (self.loop_k.ctx != null) {
                _ = mlx.mlx_array_free(self.loop_k);
                self.loop_k = .{ .ctx = null };
            }
            if (self.loop_v.ctx != null) {
                _ = mlx.mlx_array_free(self.loop_v);
                self.loop_v = .{ .ctx = null };
            }
        }
    };

    var stack_buf: [128]StagedLayer = undefined;
    const heap_staged: ?[]StagedLayer = if (dst.layers.len > stack_buf.len)
        try std.heap.c_allocator.alloc(StagedLayer, dst.layers.len)
    else
        null;
    defer if (heap_staged) |buf| std.heap.c_allocator.free(buf);
    const staged: []StagedLayer = if (heap_staged) |buf| buf else stack_buf[0..dst.layers.len];
    @memset(staged, .{});
    var committed = false;
    defer if (!committed) {
        for (staged) |*st| st.deinitUnused();
    };

    const keep: c_int = @intCast(pos);
    for (dst.layers, src.layers, staged) |d, s_l, *st| {
        if (!snapshotHasQsaHistory(&s_l)) continue;
        if (d.initialized and d.conv_state.ctx != null and mlx.mlx_array_size(d.conv_state) > 0) continue;
        const ratio = @max(s_l.qsa_ratio, 1);
        if (s_l.qsa_pooled.ctx != null) {
            st.pooled = try materializedOwnedCopy(s, s_l.qsa_pooled);
            try truncatePooled(&st.pooled, keep, ratio, s, true);
            st.set_pooled = true;
        }
        const src_hist: c_int = if (s_l.qsa_rows > 0) s_l.qsa_rows else keep;
        const leftover_n = @mod(keep, ratio);
        const leftover = try qsaLeftoverAt(s_l.aux_state, src_hist, keep, ratio, s);
        if (leftover.ctx != null) {
            st.aux = leftover;
            st.aux_action = .replace;
        } else if (leftover_n == 0) {
            st.aux_action = .clear;
        }
        st.qsa_touched = true;
        st.qsa_ratio = s_l.qsa_ratio;
        st.qsa_rows = keep;
    }

    // Loop extra-pass QSA KV lives in `conv_state`/`ssm_state` (either alongside `aux_state`/`qsa_pooled`
    // on QSA loop core layers or alone on non-QSA loop attention layers), so it is sliced in its own pass:
    // a bit-exact prefix copy of the source's `[0..src.pos)` extra-pass K/V down to `[0..pos)`. Without it
    // a trimmed newest checkpoint strands the last kept one with no extra-pass KV.
    for (dst.layers, src.layers, staged) |d, s_l, *st| {
        if (!snapshotHasLoopExtraKv(&s_l)) continue;
        // Never clobber a fixed GDN state: `dst` may carry one at this layer.
        if (d.initialized) continue;
        if (pos == 0) {
            // `sliceExtraKvToPos` refuses an empty prefix: a trimmed-to-nothing snap holds no loop KV.
            st.loop_touched = true;
            st.loop_clear = true;
            st.qsa_rows = 0;
            st.qsa_ratio = s_l.qsa_ratio;
            continue;
        }
        if (s_l.qsa_rows < keep) return error.QsaHistoryGap;
        const sl = try sliceExtraKvToPos(std.heap.c_allocator, s_l.conv_state, s_l.ssm_state, pos, s);
        st.loop_k = sl.k;
        st.loop_v = sl.v;
        st.loop_touched = true;
        st.qsa_rows = keep;
        st.qsa_ratio = s_l.qsa_ratio;
    }

    // Materialize now before committing onto `dst`: an unevaluated copy node keeps `src`'s buffer
    // alive, and evaluating first ensures a GPU eval error leaves `dst` untouched.
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    var n: usize = 0;
    for (staged) |st| {
        inline for (.{ st.pooled, st.aux, st.loop_k, st.loop_v }) |arr| {
            if (arr.ctx != null) {
                _ = mlx.mlx_vector_array_append_value(vec, arr);
                n += 1;
            }
        }
    }
    if (n > 0) try mlx.check(mlx.mlx_eval(vec));

    // Commit phase (infallible): transfer ownership of staged handles onto `dst` and free replaced handles.
    for (dst.layers, staged) |*d, *st| {
        if (st.qsa_touched) {
            if (st.set_pooled) {
                if (d.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(d.qsa_pooled);
                d.qsa_pooled = st.pooled;
                st.pooled = .{ .ctx = null };
            }
            switch (st.aux_action) {
                .replace => {
                    if (d.aux_state.ctx != null) _ = mlx.mlx_array_free(d.aux_state);
                    d.aux_state = st.aux;
                    st.aux = .{ .ctx = null };
                },
                .clear => {
                    if (d.aux_state.ctx != null) _ = mlx.mlx_array_free(d.aux_state);
                    d.aux_state = .{ .ctx = null };
                },
                .keep => {},
            }
            d.qsa_ratio = st.qsa_ratio;
            d.qsa_rows = st.qsa_rows;
        }
        if (st.loop_touched) {
            if (d.conv_state.ctx != null) _ = mlx.mlx_array_free(d.conv_state);
            if (d.ssm_state.ctx != null) _ = mlx.mlx_array_free(d.ssm_state);
            if (st.loop_clear) {
                d.conv_state = .{ .ctx = null };
                d.ssm_state = .{ .ctx = null };
            } else {
                d.conv_state = st.loop_k;
                d.ssm_state = st.loop_v;
                st.loop_k = .{ .ctx = null };
                st.loop_v = .{ .ctx = null };
            }
            d.qsa_rows = st.qsa_rows;
            d.qsa_ratio = st.qsa_ratio;
        }
    }
    committed = true;
}

test "checkQsaCompressRatio: a ratio the ring cannot hold is refused by name" {
    try expectError(error.UnsupportedQsaCompressRatio, checkQsaCompressRatio(0));
    try expectError(error.UnsupportedQsaCompressRatio, checkQsaCompressRatio(@intCast(QSA_MAX_COMPRESS_RATIO + 1)));
    try checkQsaCompressRatio(@intCast(QSA_MAX_COMPRESS_RATIO));
}

test "a PLE rollback leaves no freed-but-non-null QSA handle behind" {
    // The PLE arm never assigns `qsa_pooled` after `ssmFreeQsaState`; this pins that the helper nulls what it frees.
    const t = std.testing;
    const s = mlx.gpuStream();
    var e: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    defer {
        ssmFreeSpecCapture(&e);
        _ = mlx.mlx_array_free(e.conv_state);
        _ = mlx.mlx_array_free(e.ssm_state);
        ssmFreeQsaState(&e);
    }

    const state_len: c_int = 2;
    const verify_len: c_int = 3;
    const width: c_int = 4;
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    const n: f64 = @floatFromInt((state_len + verify_len) * width);
    try mlx.check(mlx.mlx_arange(&flat, 0.0, n, 1.0, .float32, s));
    const shape = [_]c_int{ 1, state_len + verify_len, width };
    try mlx.check(mlx.mlx_reshape(&e.spec_ple_input, flat, &shape, 3, s));
    e.spec_ple_len = @intCast(state_len + verify_len);

    // The impossible-today entry: a PLE window AND a QSA pooled bank on the same layer.
    var pflat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pflat);
    try mlx.check(mlx.mlx_arange(&pflat, 0.0, 8.0, 1.0, .float32, s));
    const pshape = [_]c_int{ 1, 2, 4 };
    try mlx.check(mlx.mlx_reshape(&e.qsa_pooled, pflat, &pshape, 3, s));
    var key_buf = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&key_buf, pflat, &pshape, 3, s));
    qsaAccel(&e).key_buf = mlx_pages.InPlace.adopt(key_buf, .paged);
    qsaAccel(&e).key_rows = 2;
    qsaAccel(&e).pooled_blocks = 2;

    try ssmRollbackFromCapture(&e, 1, @intCast(verify_len), s);

    try t.expect(e.aux_state.ctx != null);
    const got = mlx.getShape(e.aux_state);
    try t.expectEqual(state_len, got[1]);
    try t.expectEqual(width, got[2]);
    // Every QSA handle the arm dropped is null, not dangling.
    try t.expect(e.qsa_pooled.ctx == null);
    try t.expect(qsaAccelConst(&e).key_buf.array.ctx == null);
    try t.expect(qsaAccelConst(&e).pooled_buf.array.ctx == null);
    try t.expect(qsaAccelConst(&e).score_bank.ctx == null);
    try t.expect(qsaAccelConst(&e).score_buf.array.ctx == null);
    try t.expectEqual(@as(c_int, 0), qsaAccelConst(&e).key_rows);
    try t.expectEqual(@as(c_int, 0), qsaAccelConst(&e).pooled_blocks);
}

test "ssmRollbackFromCapture: padded verify_len keeps PLE tokens inside the real prefix" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    var e: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    defer {
        ssmFreeSpecCapture(&e);
        _ = mlx.mlx_array_free(e.conv_state);
        _ = mlx.mlx_array_free(e.ssm_state);
        ssmFreeQsaState(&e);
    }
    const state_len: c_int = 2;
    const m: u32 = 2;
    const verify_len: c_int = 4;
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    const n: f64 = @floatFromInt((state_len + verify_len) * 3);
    try mlx.check(mlx.mlx_arange(&flat, 0.0, n, 1.0, .float32, s));
    const shape = [_]c_int{ 1, state_len + verify_len, 3 };
    try mlx.check(mlx.mlx_reshape(&e.spec_ple_input, flat, &shape, 3, s));
    e.spec_ple_tokens = .{ 9, 8, 1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    e.spec_ple_len = @intCast(state_len + verify_len);
    try ssmRollbackFromCapture(&e, m, @intCast(verify_len), s);
    try t.expect(e.aux_state.ctx != null);
    try t.expectEqual(state_len, mlx.getShape(e.aux_state)[1]);
    try t.expectEqual(@as(u32, 2), e.ple_prev[0]);
    try t.expectEqual(@as(u32, 3), e.ple_prev[1]);
    try t.expect(e.ple_prev_valid);
}

test "QSA key history advances by S not 1" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    var xfm: Trunk = undefined;
    xfm.s = s;
    xfm.allocator = t.allocator;
    var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    defer ssmFreeQsaState(&entry);
    entry.qsa_ratio = 4;
    var prng = std.Random.DefaultPrng.init(0x51A0_0004);
    const chunk = try attn256RandBf16(prng.random(), &[_]c_int{ 1, 4, 16 }, s);
    defer _ = mlx.mlx_array_free(chunk);
    try qsaAppendKeys(&xfm, &entry, chunk, 0);
    try t.expectEqual(@as(c_int, 4), qsaHistoryRows(&entry));
}

test "ssmEntryBytes bills each QSA capacity buffer once, never the view beside it" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const zeros = struct {
        fn make(shape: []const c_int, st: mlx.mlx_stream) mlx.mlx_array {
            var a = mlx.mlx_array_new();
            _ = mlx.mlx_zeros(&a, shape.ptr, shape.len, .bfloat16, st);
            return a;
        }
        fn rows(buf: mlx.mlx_array, n: c_int, st: mlx.mlx_stream) !mlx.mlx_array {
            const sh = mlx.getShape(buf);
            var v = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(v);
            try mlx.check(mlx.mlx_slice(&v, buf, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ sh[0], n, sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, st));
            return v;
        }
    };
    var e: SSMCacheEntry = .{ .conv_state = zeros.make(&.{ 1, 3, 8 }, s), .ssm_state = zeros.make(&.{ 1, 2, 4, 4 }, s), .initialized = true };
    defer _ = mlx.mlx_array_free(e.conv_state);
    defer _ = mlx.mlx_array_free(e.ssm_state);
    qsaAccel(&e).key_buf = mlx_pages.InPlace.adopt(zeros.make(&.{ 1, 64, 16 }, s), .paged);
    defer _ = mlx.mlx_array_free(qsaAccelConst(&e).key_buf.array);
    e.aux_state = try zeros.rows(qsaAccelConst(&e).key_buf.array, 10, s);
    defer _ = mlx.mlx_array_free(e.aux_state);
    qsaAccel(&e).pooled_buf = mlx_pages.InPlace.adopt(zeros.make(&.{ 1, 32, 16 }, s), .paged);
    defer _ = mlx.mlx_array_free(qsaAccelConst(&e).pooled_buf.array);
    e.qsa_pooled = try zeros.rows(qsaAccelConst(&e).pooled_buf.array, 2, s);
    defer _ = mlx.mlx_array_free(e.qsa_pooled);
    const two: u64 = 2; // bf16
    try testing.expectEqual(two * (3 * 8 + 2 * 4 * 4 + 64 * 16 + 32 * 16), ssmEntryBytes(&e));

    // A restored entry holds only the tight arrays until its first append grows the buffers.
    var restored: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    restored.aux_state = e.aux_state;
    restored.qsa_pooled = e.qsa_pooled;
    try testing.expectEqual(two * (10 * 16 + 2 * 16), ssmEntryBytes(&restored));
}

test "qsa raw-key ring is O(RING_ROWS) at N rows" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    var xfm: Trunk = undefined;
    xfm.s = s;
    xfm.allocator = t.allocator;

    var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    defer ssmFreeQsaState(&entry);
    entry.qsa_ratio = 4;

    var prng = std.Random.DefaultPrng.init(0x51A0_B17E);
    const rnd = prng.random();
    const n: c_int = 256;
    const hd: c_int = 16;
    try t.expect(n > QSA_RING_ROWS);

    const chunk = try attn256RandBf16(rnd, &[_]c_int{ 1, n, hd }, s);
    defer _ = mlx.mlx_array_free(chunk);
    try qsaAppendKeys(&xfm, &entry, chunk, 0);
    try mlx.check(mlx.mlx_array_eval(qsaAccelConst(&entry).key_buf.array));

    const raw = qsaRawKeyBytes(&entry);
    const row: u64 = @as(u64, @intCast(hd)) * @as(u64, mlx.mlx_array_itemsize(qsaAccelConst(&entry).key_buf.array));
    const ring_cap = @as(u64, @intCast(QSA_RING_ROWS)) * row;
    try t.expectEqual(ring_cap, raw);
}

test "qsa raw-key ring: a fresh layer's first rows under the ring's size hold the ring's rows on MLX's page grid, as its bill prices" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    var xfm: Trunk = undefined;
    xfm.s = s;
    xfm.allocator = t.allocator;
    var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    defer ssmFreeQsaState(&entry);
    entry.qsa_ratio = 4;
    // Flash-Next's indexer keys: 128 bf16 a row. A short prompt's first forward, then decode rows.
    const hd: c_int = 128;
    var prng = std.Random.DefaultPrng.init(0x51A0_0032);
    const chunk = try attn256RandBf16(prng.random(), &[_]c_int{ 1, 5, hd }, s);
    defer _ = mlx.mlx_array_free(chunk);
    try qsaAppendKeys(&xfm, &entry, chunk, 0);
    const row = try attn256RandBf16(prng.random(), &[_]c_int{ 1, 1, hd }, s);
    defer _ = mlx.mlx_array_free(row);
    try qsaAppendKeys(&xfm, &entry, row, 5);
    try mlx.check(mlx.mlx_array_eval(qsaAccelConst(&entry).key_buf.array));
    const row_bytes: u64 = @as(u64, @intCast(hd)) * 2;
    const billed = mlx_pages.pagedCount(@intCast(QSA_RING_ROWS), row_bytes) * row_bytes;
    try t.expectEqual(billed, qsaRawKeyBytes(&entry));
    try t.expectEqual(@as(c_int, 6), mlx.getShape(entry.aux_state)[1]);
}

test "qsa raw-key ring: on the engine a decode row appended to a full ring is one dispatch and keeps the newest rows" {
    try mlx.requireGpu();
    const t = std.testing;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    var xfm: Trunk = undefined;
    xfm.s = s;
    xfm.allocator = t.allocator;
    var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    defer ssmFreeQsaState(&entry);
    entry.qsa_ratio = 4;
    const hd: c_int = 16;
    const rows: usize = @intCast(QSA_RING_ROWS + 3);
    const host = try t.allocator.alloc(u16, rows * @as(usize, @intCast(hd)));
    defer t.allocator.free(host);
    for (host, 0..) |*v, i| v.* = @intCast(0x3c00 + i % 4000);
    const all = try mlx.newData(host.ptr, &.{ 1, @intCast(rows), hd }, .bfloat16);
    defer _ = mlx.mlx_array_free(all);
    var at: c_int = 0;
    while (at < rows) : (at += 1) {
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        try mlx.check(mlx.mlx_slice(&row, all, &.{ 0, at, 0 }, 3, &.{ 1, at + 1, hd }, 3, &.{ 1, 1, 1 }, 3, s));
        var own = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(own);
        try mlx.check(mlx.mlx_contiguous(&own, row, false, s));
        try mlx.check(mlx.mlx_array_eval(own));
        const d0 = mlx.engine.stats().dispatches;
        try qsaAppendKeys(&xfm, &entry, own, at);
        // From the second shift on: the first also settles the last in-place append's deferred write.
        if (at > QSA_RING_ROWS) try t.expectEqual(@as(u64, 1), mlx.engine.stats().dispatches - d0);
    }
    var tight = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tight);
    try mlx.check(mlx.mlx_contiguous(&tight, entry.aux_state, false, s));
    try mlx.check(mlx.mlx_array_eval(tight));
    const got = mlx.mlx_array_data_uint16(tight).?;
    const keep: usize = @intCast(QSA_RING_ROWS);
    try t.expectEqualSlices(u16, host[(rows - keep) * @as(usize, @intCast(hd)) ..], got[0 .. keep * @as(usize, @intCast(hd))]);
}

test "qsa leftover: restore at L-30 then append/rollback re-pools bit-identically to a full bank" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    var xfm: Trunk = undefined;
    xfm.s = s;
    xfm.allocator = t.allocator;

    var prng = std.Random.DefaultPrng.init(0x1E40_7E11);
    const rnd = prng.random();
    const hd: c_int = 16;
    const ratio: c_int = 4;
    const L: c_int = 37;
    const pos: c_int = L - 30;
    try t.expect(pos > 0 and @mod(pos, ratio) != 0);

    const keys = try attn256RandBf16(rnd, &[_]c_int{ 1, L, hd }, s);
    defer _ = mlx.mlx_array_free(keys);

    var live_arr = [_]SSMCacheEntry{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = ratio }};
    defer ssmFreeQsaState(&live_arr[0]);
    {
        var first = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(first);
        try mlx.check(mlx.mlx_slice(&first, keys, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, pos, hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        try qsaTestAppendPool(&xfm, &live_arr[0], first, 0, s);
    }
    var cps: [2]SSMCheckpoint = undefined;
    cps[0] = try captureSsmCheckpoint(t.allocator, &live_arr, @intCast(pos), s);
    {
        var rest = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rest);
        try mlx.check(mlx.mlx_slice(&rest, keys, &[_]c_int{ 0, pos, 0 }, 3, &[_]c_int{ 1, L, hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        try qsaTestAppendPool(&xfm, &live_arr[0], rest, pos, s);
    }
    cps[1] = try captureSsmCheckpoint(t.allocator, &live_arr, @intCast(L), s);
    defer for (&cps) |*c| c.deinit(t.allocator);
    try attachQsaHistoryToLatest(&cps, &live_arr, s);

    var dest_arr = [_]SSMCacheEntry{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true }};
    defer ssmFreeQsaState(&dest_arr[0]);
    try restoreSsmCheckpoint(&dest_arr, &cps[0], s);
    try applyQsaHistoryAt(&dest_arr, &cps[1], @intCast(pos), s, false);

    // The restore carries the raw rows of the block `pos` reopened, and nothing else.
    const tail: c_int = @mod(pos, ratio);
    try t.expectEqual(tail, mlx.getShape(dest_arr[0].aux_state)[1]);
    {
        var want = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(want);
        try mlx.check(mlx.mlx_slice(&want, keys, &[_]c_int{ 0, pos - tail, 0 }, 3, &[_]c_int{ 1, pos, hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        try t.expectEqual(@as(f32, 0.0), try attn256MaxDiff(dest_arr[0].aux_state, want, s));
    }

    const verify_len: c_int = 4;
    {
        var verify = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(verify);
        try mlx.check(mlx.mlx_slice(&verify, keys, &[_]c_int{ 0, pos, 0 }, 3, &[_]c_int{ 1, pos + verify_len, hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        try qsaTestAppendPool(&xfm, &dest_arr[0], verify, pos, s);
    }
    // The block the verify closed was pooled from leftover + chunk: it must already be the
    // full bank's block, before the rollback gets a chance to drop it.
    {
        const closed = @divTrunc(pos + verify_len, ratio);
        try t.expect(closed > @divTrunc(pos, ratio));
        const ref_closed = try qsaTestMeanBlocks(keys, 0, closed, ratio, s);
        defer _ = mlx.mlx_array_free(ref_closed);
        try t.expectEqual(closed, qsaAccelConst(&dest_arr[0]).pooled_blocks);
        try t.expectEqual(@as(f32, 0.0), try attn256MaxDiff(dest_arr[0].qsa_pooled, ref_closed, s));
    }
    try ssmRollbackFromCapture(&dest_arr[0], 1, @intCast(verify_len), s);
    const keep: c_int = pos + 1 + 1;
    try t.expectEqual(keep, dest_arr[0].qsa_hist_rows);
    {
        var again = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(again);
        try mlx.check(mlx.mlx_slice(&again, keys, &[_]c_int{ 0, keep, 0 }, 3, &[_]c_int{ 1, keep + 3, hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        try qsaTestAppendPool(&xfm, &dest_arr[0], again, keep, s);
    }
    const final_len = keep + 3;
    const n_blocks = @divTrunc(final_len, ratio);
    const ref = try qsaTestMeanBlocks(keys, 0, n_blocks, ratio, s);
    defer _ = mlx.mlx_array_free(ref);
    try t.expectEqual(n_blocks, qsaAccelConst(&dest_arr[0]).pooled_blocks);
    try t.expectEqual(@as(f32, 0.0), try attn256MaxDiff(dest_arr[0].qsa_pooled, ref, s));
}

test "qsa rollback: a partial accept keeps the raw-key buffer and re-slices to keep" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    var xfm = testTrunk("qwen4_exp");
    xfm.s = s;
    xfm.allocator = t.allocator;
    xfm.arch_state.qwen4.qsa_score_bank_builds = 0;

    var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_ext = qsaAccelSlot(.{ .reserve_rows = 64, .end_rows = test_request_end }) };
    defer ssmFreeQsaState(&entry);
    entry.qsa_ratio = 4;

    var prng = std.Random.DefaultPrng.init(0x51A0_B0FF);
    const rnd = prng.random();
    const hd: c_int = 16;
    const prefix: c_int = 8;
    const verify_len: c_int = 4;
    const accepted: u32 = 1;
    const keep: c_int = prefix + @as(c_int, @intCast(1 + accepted));
    const keep_blocks: c_int = @divTrunc(keep, entry.qsa_ratio);

    {
        const chunk = try attn256RandBf16(rnd, &[_]c_int{ 1, prefix, hd }, s);
        defer _ = mlx.mlx_array_free(chunk);
        try qsaAppendKeys(&xfm, &entry, chunk, 0);
        const blocks = try attn256RandBf16(rnd, &[_]c_int{ 1, @divTrunc(prefix, entry.qsa_ratio), hd }, s);
        defer _ = mlx.mlx_array_free(blocks);
        try qsaAppendPooled(&xfm, &entry, blocks, 0);
    }
    {
        const chunk = try attn256RandBf16(rnd, &[_]c_int{ 1, verify_len, hd }, s);
        defer _ = mlx.mlx_array_free(chunk);
        try qsaAppendKeys(&xfm, &entry, chunk, prefix);
        const blocks = try attn256RandBf16(rnd, &[_]c_int{ 1, @divTrunc(verify_len, entry.qsa_ratio), hd }, s);
        defer _ = mlx.mlx_array_free(blocks);
        try qsaAppendPooled(&xfm, &entry, blocks, @divTrunc(prefix, entry.qsa_ratio));
    }
    try t.expectEqual(prefix + verify_len, qsaAccelConst(&entry).key_rows);
    try t.expect(qsaAccelConst(&entry).key_buf.array.ctx != null);
    _ = try qsaScoreBank(&xfm, &entry, 1, @divTrunc(prefix + verify_len, entry.qsa_ratio), hd);

    const kept_ref = blk: {
        const ks = mlx.getShape(entry.aux_state);
        var view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_slice(
            &view,
            entry.aux_state,
            &[_]c_int{ 0, 0, 0 },
            3,
            &[_]c_int{ ks[0], keep, ks[2] },
            3,
            &[_]c_int{ 1, 1, 1 },
            3,
            s,
        ));
        break :blk try materializedOwnedCopy(s, view);
    };
    defer _ = mlx.mlx_array_free(kept_ref);

    const kept_pooled = blk: {
        const ps = mlx.getShape(entry.qsa_pooled);
        var view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_slice(
            &view,
            entry.qsa_pooled,
            &[_]c_int{ 0, 0, 0 },
            3,
            &[_]c_int{ ps[0], keep_blocks, ps[2] },
            3,
            &[_]c_int{ 1, 1, 1 },
            3,
            s,
        ));
        break :blk try materializedOwnedCopy(s, view);
    };
    defer _ = mlx.mlx_array_free(kept_pooled);

    const buf_before = qsaAccelConst(&entry).key_buf.array.ctx;
    const pooled_buf_before = qsaAccelConst(&entry).pooled_buf.array.ctx;
    try ssmRollbackFromCapture(&entry, accepted, @intCast(verify_len), s);

    try t.expect(qsaAccelConst(&entry).key_buf.array.ctx == buf_before);
    try t.expectEqual(keep, qsaAccelConst(&entry).key_rows);
    try t.expectEqual(keep, mlx.getShape(entry.aux_state)[1]);
    try t.expect(qsaAccelConst(&entry).pooled_buf.array.ctx == pooled_buf_before);
    try t.expectEqual(keep_blocks, qsaAccelConst(&entry).pooled_blocks);
    try t.expectEqual(@as(f32, 0.0), try attn256MaxDiff(entry.qsa_pooled, kept_pooled, s));
    // The score bank is invalidated rather than truncated: its columns are a function of
    // the pooled bank and the next completed block rebuilds them.
    try t.expect(qsaAccelConst(&entry).score_bank.ctx == null);
    try t.expectEqual(@as(c_int, 0), qsaAccelConst(&entry).score_blocks);

    const tail = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, hd }, s);
    defer _ = mlx.mlx_array_free(tail);
    var reference = mlx.mlx_array_new();
    {
        const parts = [_]mlx.mlx_array{ kept_ref, tail };
        const vec = mlx.mlx_vector_array_new_data(&parts, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&reference, vec, 1, s));
    }
    defer _ = mlx.mlx_array_free(reference);

    try qsaAppendKeys(&xfm, &entry, tail, keep);
    try t.expectEqual(keep + 2, mlx.getShape(entry.aux_state)[1]);
    try t.expectEqual(@as(f32, 0.0), try attn256MaxDiff(entry.aux_state, reference, s));
}

test "qsa rollback: a rollback that reaches past the ring is a named error, not a negative slice" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const hd: c_int = 16;
    const ratio: c_int = 4;

    // A restored entry holds only the leftover at its position — no capacity buffer, so the
    // reslice declines and the copy path is what a too-wide verify reaches.
    var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = ratio };
    defer ssmFreeQsaState(&entry);
    entry.aux_state = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&entry.aux_state, &[_]c_int{ 1, 2, hd }, 3, .bfloat16, s));
    entry.qsa_pooled = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&entry.qsa_pooled, &[_]c_int{ 1, 11, hd }, 3, .bfloat16, s));
    qsaAccel(&entry).key_rows = 2;
    qsaAccel(&entry).pooled_blocks = 11;
    entry.qsa_hist_rows = 46;

    try expectError(error.QsaRollbackBeyondRing, ssmRollbackFromCapture(&entry, 0, 16, s));
}

test "checkpointQsaCoversPos: a bank-less leftover does not cover pos" {
    const t = std.testing;
    const s = mlx.gpuStream();
    var leftover = try qsaCoverTestCp(1, 0, 17, 4, 8, s);
    defer leftover.deinit(t.allocator);
    try t.expect(!checkpointQsaCoversPos(&leftover, &leftover, 17));
    try t.expect(!qsaRestoreSatisfiesForward(&.{
        .{
            .conv_state = .{ .ctx = null },
            .ssm_state = .{ .ctx = null },
            .aux_state = leftover.layers[0].aux_state,
            .qsa_pooled = .{ .ctx = null },
            .initialized = true,
            .qsa_ratio = 4,
            .qsa_hist_rows = 17,
        },
    }, 17));
}

test "checkpointHasQsaPooled: a mid-block leftover is not the pooled bank's home" {
    const t = std.testing;
    const s = mlx.gpuStream();
    // Every site that asks "does the indexer bank live on this checkpoint" must say no to a
    // leftover-only snap, or a warm turn at L-30 never gets the overlay and cold-prefills.
    var leftover_only = try qsaCoverTestCp(2, 0, 46, 4, 8, s);
    defer leftover_only.deinit(t.allocator);
    var with_bank = try qsaCoverTestCp(0, 16, 64, 4, 8, s);
    defer with_bank.deinit(t.allocator);
    try t.expect(checkpointHasQsaHistory(&leftover_only));
    try t.expect(!checkpointHasQsaPooled(&leftover_only));
    try t.expect(checkpointHasQsaPooled(&with_bank));
}

test "checkpointQsaCoversPos: a checkpoint without the leftover for pos is a miss" {
    const t = std.testing;
    const s = mlx.gpuStream();
    const hd: c_int = 8;
    const ratio: c_int = 4;
    // The history source: 64 rows as 16 pooled blocks beside a raw ring that is the newest
    // QSA_RING_ROWS rows — a v7 file's aux, the leftover at no position in particular.
    var src = try qsaCoverTestCp(QSA_RING_ROWS, 16, 64, ratio, hd, s);
    defer src.deinit(t.allocator);
    var at48 = try qsaCoverTestCp(0, 0, 48, ratio, hd, s);
    defer at48.deinit(t.allocator);
    var at46 = try qsaCoverTestCp(2, 0, 46, ratio, hd, s);
    defer at46.deinit(t.allocator);
    var at46_bare = try qsaCoverTestCp(0, 0, 46, ratio, hd, s);
    defer at46_bare.deinit(t.allocator);

    try t.expect(checkpointQsaCoversPos(&at48, &src, 48));
    try t.expect(checkpointQsaCoversPos(&at46, &src, 46));
    try t.expect(checkpointQsaCoversPos(&src, &src, 46));
    // A checkpoint with no leftover of its own (a v7 snap) covers pos when the source still
    // physically holds those rows — the whole raw history in a v7 entry file, and here the
    // rows 44..46 the newest ring happens to span.
    try t.expect(checkpointQsaCoversPos(&at46_bare, &src, 46));
    var full = try qsaCoverTestCp(64, 16, 64, ratio, hd, s);
    defer full.deinit(t.allocator);
    try t.expect(checkpointQsaCoversPos(&at46_bare, &full, 46));
    // Rows the source dropped are a miss, never a silently wrong leftover.
    var ring_at_256 = try qsaCoverTestCp(QSA_RING_ROWS, 64, 256, ratio, hd, s);
    defer ring_at_256.deinit(t.allocator);
    try t.expect(!checkpointQsaCoversPos(&at46_bare, &ring_at_256, 46));
    // A source whose pooled bank stops short of pos is still a miss.
    var short = try qsaCoverTestCp(QSA_RING_ROWS, 8, 64, ratio, hd, s);
    defer short.deinit(t.allocator);
    try t.expect(!checkpointQsaCoversPos(&at46, &short, 46));
}

test "checkpointQsaCoversPos: enforces loop extra-pass K/V coverage for non-QSA and truncated QSA sources" {
    const t = std.testing;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);

    var cp_bare = try qsaCoverTestCp(0, 0, 64, 4, 8, s);
    defer cp_bare.deinit(t.allocator);
    cp_bare.layers[0].initialized = false;

    // 1. Non-QSA loop source (`aux_state == null`, `qsa_pooled == null`, dense BF16 extra K/V covering 32 rows).
    {
        const layers = try t.allocator.alloc(SSMCacheEntrySnapshot, 1);
        layers[0] = .{
            .conv_state = mlx.mlx_array_new(),
            .ssm_state = mlx.mlx_array_new(),
            .initialized = false,
            .qsa_ratio = 4,
            .qsa_rows = 32,
        };
        var src: SSMCheckpoint = .{ .pos = 32, .layers = layers };
        defer src.deinit(t.allocator);
        try mlx.check(mlx.mlx_zeros(&layers[0].conv_state, &[_]c_int{ 1, 2, 32, 8 }, 4, .bfloat16, s));
        try mlx.check(mlx.mlx_zeros(&layers[0].ssm_state, &[_]c_int{ 1, 2, 32, 8 }, 4, .bfloat16, s));
        try t.expect(checkpointQsaCoversPos(&cp_bare, &src, 32));
        try t.expect(!checkpointQsaCoversPos(&cp_bare, &src, 48));
    }

    // 2. QSA + loop source where `qsa_pooled` covers 64 rows but dense extra K/V is truncated to 32 rows.
    {
        var src = try qsaCoverTestCp(0, 16, 64, 4, 8, s);
        defer src.deinit(t.allocator);
        src.layers[0].initialized = false;
        src.layers[0].conv_state = mlx.mlx_array_new();
        src.layers[0].ssm_state = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&src.layers[0].conv_state, &[_]c_int{ 1, 2, 32, 8 }, 4, .bfloat16, s));
        try mlx.check(mlx.mlx_zeros(&src.layers[0].ssm_state, &[_]c_int{ 1, 2, 32, 8 }, 4, .bfloat16, s));
        try t.expect(checkpointQsaCoversPos(&cp_bare, &src, 32));
        try t.expect(!checkpointQsaCoversPos(&cp_bare, &src, 64));
    }

    // 3. KV8 blob extra K/V (`uint8` 1D with `LOOP_QKV_MAGIC` header) covering 32 rows rejects pos 48.
    {
        const e_cnt: usize = 1;
        const kv_h: usize = 2;
        const pos: usize = 32;
        const hd_q: usize = 16;
        const ng: usize = 1;
        const total = LOOP_QKV_HDR_BYTES + e_cnt * (kv_h * pos * hd_q * 4 + 2 * kv_h * pos * ng * 2);
        const total_ci: c_int = @intCast(total);
        const raw = try t.allocator.alloc(u8, total);
        defer t.allocator.free(raw);
        @memset(raw, 0);
        const hdr = [_]u32{ LOOP_QKV_MAGIC, e_cnt, kv_h, pos, hd_q, ng };
        for (hdr, 0..) |hv, i| std.mem.writeInt(u32, raw[i * 4 ..][0..4], hv, .little);
        const layers = try t.allocator.alloc(SSMCacheEntrySnapshot, 1);
        layers[0] = .{
            .conv_state = .{ .ctx = null },
            .ssm_state = .{ .ctx = null },
            .initialized = false,
            .qsa_ratio = 4,
            .qsa_rows = 64,
        };
        var src: SSMCheckpoint = .{ .pos = 64, .layers = layers };
        defer src.deinit(t.allocator);
        layers[0].conv_state = try mlx.newData(raw.ptr, &.{total_ci}, .uint8);
        layers[0].ssm_state = try mlx.newData(raw.ptr, &.{total_ci}, .uint8);
        try t.expect(checkpointQsaCoversPos(&cp_bare, &src, 32));
        try t.expect(!checkpointQsaCoversPos(&cp_bare, &src, 48));
    }
}

test "checkpointQsaCoversPos: a 32-row ring on the bank covers every residue at or below its pos" {
    const t = std.testing;
    const s = mlx.gpuStream();
    const hd: c_int = 8;
    const ratio: c_int = 4;
    var src = try qsaCoverTestCp(QSA_RING_ROWS, 5, 20, ratio, hd, s);
    defer src.deinit(t.allocator);
    var r: usize = 0;
    while (r < 4) : (r += 1) {
        const pos: usize = 16 + r;
        var cp = try qsaCoverTestCp(0, 0, @intCast(pos), ratio, hd, s);
        defer cp.deinit(t.allocator);
        try t.expect(checkpointQsaCoversPos(&cp, &src, pos));
    }
}

test "QSA checkpoint aux+pooled bytes are O(rows + checkpoints)" {
    const s = mlx.gpuStream();
    const n: c_int = 64;
    const hd: c_int = 8;
    const ratio: c_int = 4;
    const aux_shape = [_]c_int{ 1, n, hd };
    const pooled_shape = [_]c_int{ 1, @divExact(n, ratio), hd };
    var aux = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(aux);
    {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_arange(&flat, 0.0, @floatFromInt(n * hd), 1.0, .float32, s));
        try mlx.check(mlx.mlx_reshape(&aux, flat, &aux_shape, 3, s));
        try mlx.check(mlx.mlx_array_eval(aux));
    }
    var pooled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pooled);
    {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_arange(&flat, 1000.0, 1000.0 + @as(f64, @floatFromInt((n / ratio) * hd)), 1.0, .float32, s));
        try mlx.check(mlx.mlx_reshape(&pooled, flat, &pooled_shape, 3, s));
        try mlx.check(mlx.mlx_array_eval(pooled));
    }
    const live: SSMCacheEntry = .{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = true,
        .aux_state = aux,
        .qsa_pooled = pooled,
        .qsa_ratio = ratio,
    };
    aux = mlx.mlx_array_new();
    pooled = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&aux, live.aux_state));
    try mlx.check(mlx.mlx_array_set(&pooled, live.qsa_pooled));
    var live_arr = [_]SSMCacheEntry{live};
    defer {
        if (live_arr[0].aux_state.ctx != null) _ = mlx.mlx_array_free(live_arr[0].aux_state);
        if (live_arr[0].qsa_pooled.ctx != null) _ = mlx.mlx_array_free(live_arr[0].qsa_pooled);
    }

    // 46 is mid-block on purpose: a restore there needs the two raw rows of the block it
    // reopens, so the leftover assertions below are not vacuous.
    const positions = [_]usize{ 16, 32, 46, 64 };
    var cps: [positions.len]SSMCheckpoint = undefined;
    for (positions, 0..) |p, i| {
        cps[i] = try captureSsmCheckpoint(testing.allocator, &live_arr, p, s);
    }
    defer for (&cps) |*c| c.deinit(testing.allocator);
    try attachQsaHistoryToLatest(&cps, &live_arr, s);

    const held = qsaHistoryBytesHeld(&cps);
    const one: u64 = @as(u64, @intCast(n)) * @as(u64, @intCast(hd)) * 4 +
        @as(u64, @intCast(@divExact(n, ratio))) * @as(u64, @intCast(hd)) * 4;
    try testing.expect(held <= one + @as(u64, positions.len) * 64);
    for (positions, 0..) |p, i| {
        try testing.expectEqual(@as(c_int, @intCast(p)), cps[i].layers[0].qsa_rows);
        try testing.expectEqual(@as(c_int, @intCast(p % @as(usize, @intCast(ratio)))), checkpointQsaLeftoverRows(&cps[i]));
    }
    try testing.expect(checkpointHasQsaHistory(&cps[positions.len - 1]));

    var dest = [_]SSMCacheEntry{.{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = true,
    }};
    defer ssmFreeQsaState(&dest[0]);
    try restoreSsmCheckpoint(&dest, &cps[2], s);
    try applyQsaHistoryAt(&dest, &cps[positions.len - 1], 46, s, false);
    // The leftover is the checkpoint's own raw rows 44 and 45, not the newest ring's overlap.
    try testing.expectEqual(@as(c_int, 2), mlx.getShape(dest[0].aux_state)[1]);
    {
        var want = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(want);
        try mlx.check(mlx.mlx_slice(&want, aux, &[_]c_int{ 0, 44, 0 }, 3, &[_]c_int{ 1, 46, hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(dest[0].aux_state, want, s));
    }
    try testing.expectEqual(@as(c_int, 11), qsaAccelConst(&dest[0]).pooled_blocks);
    try testing.expectEqual(@as(c_int, 46), dest[0].qsa_hist_rows);

    var t: Trunk = undefined;
    t.s = s;
    t.allocator = testing.allocator;
    const extra_shape = [_]c_int{ 1, 1, hd };
    var extra = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(extra);
    try mlx.check(mlx.mlx_ones(&extra, &extra_shape, 3, .float32, s));
    try qsaAppendKeys(&t, &dest[0], extra, 46);
    try mlx.check(mlx.mlx_array_eval(dest[0].aux_state));
    try testing.expectEqual(@as(c_int, 3), mlx.getShape(dest[0].aux_state)[1]);
    try testing.expect(cps[positions.len - 1].layers[0].aux_state.ctx == null);
}

test "qsa_rows is the checkpoint position, never current live length" {
    const s = mlx.gpuStream();
    const hd: c_int = 8;
    const ratio: c_int = 4;
    const aux_shape = [_]c_int{ 1, 16, hd };
    var aux = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(aux);
    try mlx.check(mlx.mlx_ones(&aux, &aux_shape, 3, .float32, s));
    var pooled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pooled);
    const pooled_shape = [_]c_int{ 1, 4, hd };
    try mlx.check(mlx.mlx_ones(&pooled, &pooled_shape, 3, .float32, s));
    var live16 = [_]SSMCacheEntry{.{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = true,
        .aux_state = aux,
        .qsa_pooled = pooled,
        .qsa_ratio = ratio,
    }};
    aux = mlx.mlx_array_new();
    pooled = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&aux, live16[0].aux_state));
    try mlx.check(mlx.mlx_array_set(&pooled, live16[0].qsa_pooled));
    defer ssmFreeQsaState(&live16[0]);

    var cp32 = try captureSsmCheckpoint(testing.allocator, &live16, 32, s);
    defer cp32.deinit(testing.allocator);
    try testing.expectEqual(@as(c_int, 32), cp32.layers[0].qsa_rows);

    const aux64_shape = [_]c_int{ 1, 64, hd };
    var aux64 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(aux64);
    try mlx.check(mlx.mlx_ones(&aux64, &aux64_shape, 3, .float32, s));
    var pooled64 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pooled64);
    const pooled64_shape = [_]c_int{ 1, 16, hd };
    try mlx.check(mlx.mlx_ones(&pooled64, &pooled64_shape, 3, .float32, s));
    var live64 = [_]SSMCacheEntry{.{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = true,
        .aux_state = aux64,
        .qsa_pooled = pooled64,
        .qsa_ratio = ratio,
    }};
    aux64 = mlx.mlx_array_new();
    pooled64 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&aux64, live64[0].aux_state));
    try mlx.check(mlx.mlx_array_set(&pooled64, live64[0].qsa_pooled));
    defer ssmFreeQsaState(&live64[0]);
    var cps = [_]SSMCheckpoint{
        try captureSsmCheckpoint(testing.allocator, &live64, 16, s),
        try captureSsmCheckpoint(testing.allocator, &live64, 64, s),
    };
    defer for (&cps) |*c| c.deinit(testing.allocator);
    try testing.expectEqual(@as(c_int, 16), cps[0].layers[0].qsa_rows);
    try testing.expectEqual(@as(c_int, 64), cps[1].layers[0].qsa_rows);

    const aux8_shape = [_]c_int{ 1, 8, hd };
    var aux8 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(aux8);
    try mlx.check(mlx.mlx_ones(&aux8, &aux8_shape, 3, .float32, s));
    var live8 = [_]SSMCacheEntry{.{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = true,
        .aux_state = aux8,
        .qsa_ratio = ratio,
    }};
    aux8 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&aux8, live8[0].aux_state));
    defer ssmFreeQsaState(&live8[0]);
    try attachQsaHistoryToLatest(&cps, &live8, s);
    try testing.expectEqual(@as(c_int, 16), cps[0].layers[0].qsa_rows);
    try testing.expectEqual(@as(c_int, 64), cps[1].layers[0].qsa_rows);
}

test "captureSsmCheckpoint does not copy QSA aux history" {
    // QSA indexer keys grow with seq. Copying them into every stride
    // snapshot is what OOM'd a 400k prefill. Capture must leave them on
    // the live entry; attachQsaHistoryToLatest puts one copy on the latest.
    const s = mlx.gpuStream();
    const aux_shape = [_]c_int{ 1, 2048, 128 };
    var aux = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(aux);
    try mlx.check(mlx.mlx_ones(&aux, &aux_shape, 3, .bfloat16, s));
    var pooled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pooled);
    const pooled_shape = [_]c_int{ 1, 512, 128 };
    try mlx.check(mlx.mlx_ones(&pooled, &pooled_shape, 3, .bfloat16, s));

    const entry: SSMCacheEntry = .{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = true,
        .aux_state = aux,
        .qsa_pooled = pooled,
        .qsa_ratio = 4,
    };
    aux = mlx.mlx_array_new();
    pooled = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&aux, entry.aux_state));
    try mlx.check(mlx.mlx_array_set(&pooled, entry.qsa_pooled));

    var entries = [_]SSMCacheEntry{entry};
    defer {
        if (entries[0].aux_state.ctx != null) _ = mlx.mlx_array_free(entries[0].aux_state);
        if (entries[0].qsa_pooled.ctx != null) _ = mlx.mlx_array_free(entries[0].qsa_pooled);
    }
    var cp = try captureSsmCheckpoint(testing.allocator, &entries, 2048, s);
    defer cp.deinit(testing.allocator);
    try testing.expect(!checkpointHasQsaHistory(&cp));
    try testing.expect(cp.layers[0].aux_state.ctx == null);
    try testing.expect(cp.layers[0].qsa_pooled.ctx == null);
    try testing.expect(entries[0].aux_state.ctx != null);
    try testing.expectEqual(@as(c_int, 2048), mlx.getShape(entries[0].aux_state)[1]);
}

test "attachQsaHistoryToLatest is one copy; applyQsaHistoryAt slices to pos" {
    const s = mlx.gpuStream();
    const n: c_int = 32;
    const aux_shape = [_]c_int{ 1, n, 8 };
    var aux = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(aux);
    {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_arange(&flat, 0.0, @floatFromInt(n * 8), 1.0, .float32, s));
        try mlx.check(mlx.mlx_reshape(&aux, flat, &aux_shape, 3, s));
        try mlx.check(mlx.mlx_array_eval(aux));
    }
    var pooled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pooled);
    try mlx.check(mlx.mlx_ones(&pooled, &[_]c_int{ 1, n / 4, 8 }, 3, .float32, s));
    const live: SSMCacheEntry = .{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = true,
        .aux_state = aux,
        .qsa_pooled = pooled,
        .qsa_ratio = 4,
    };
    pooled = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&pooled, live.qsa_pooled));
    aux = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&aux, live.aux_state));

    var live_arr = [_]SSMCacheEntry{live};
    defer {
        if (live_arr[0].aux_state.ctx != null) _ = mlx.mlx_array_free(live_arr[0].aux_state);
        if (live_arr[0].qsa_pooled.ctx != null) _ = mlx.mlx_array_free(live_arr[0].qsa_pooled);
    }
    const cp_a = try captureSsmCheckpoint(testing.allocator, &live_arr, 16, s);
    const cp_b = try captureSsmCheckpoint(testing.allocator, &live_arr, 32, s);
    var cps = [_]SSMCheckpoint{ cp_a, cp_b };
    defer for (&cps) |*c| c.deinit(testing.allocator);

    try testing.expect(!checkpointHasQsaHistory(&cps[0]));
    try testing.expect(!checkpointHasQsaHistory(&cps[1]));
    const bytes_before = ssmCheckpointBytes(&cps[0]) + ssmCheckpointBytes(&cps[1]);

    try attachQsaHistoryToLatest(&cps, &live_arr, s);
    try testing.expect(!checkpointHasQsaHistory(&cps[0]));
    try testing.expect(checkpointHasQsaHistory(&cps[1]));
    const pooled_bytes: u64 = @as(u64, @intCast(n / 4)) * 8 * 4;
    try testing.expectEqual(bytes_before + pooled_bytes, ssmCheckpointBytes(&cps[0]) + ssmCheckpointBytes(&cps[1]));

    var dest_arr = [_]SSMCacheEntry{.{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = true,
    }};
    defer ssmFreeQsaState(&dest_arr[0]);
    try restoreSsmCheckpoint(&dest_arr, &cps[0], s);
    try applyQsaHistoryAt(&dest_arr, &cps[1], 16, s, false);
    try testing.expect(dest_arr[0].aux_state.ctx == null);
    try testing.expectEqual(@as(c_int, 4), qsaAccelConst(&dest_arr[0]).pooled_blocks);

    try sliceQsaHistoryOntoCheckpoint(&cps[0], &cps[1], 16, s);
    try testing.expect(checkpointHasQsaHistory(&cps[0]));
    try testing.expect(cps[0].layers[0].aux_state.ctx == null);

    keepOnlyLatestQsaHistory(&cps);
    try testing.expect(!checkpointHasQsaHistory(&cps[0]));
    try testing.expect(checkpointHasQsaHistory(&cps[1]));
    try testing.expect(cps[1].layers[0].aux_state.ctx == null);

    var short = [_]SSMCheckpoint{try captureSsmCheckpoint(testing.allocator, &live_arr, 16, s)};
    defer short[0].deinit(testing.allocator);
    try attachQsaHistoryToLatest(&short, &live_arr, s);
    try testing.expect(short[0].layers[0].aux_state.ctx == null);
    try testing.expect(short[0].layers[0].qsa_pooled.ctx != null);
}

test "handoffQsaHistoryToLatest: the newest snap takes a VIEW of the live buffer — zero allocation, sliced to pos, bytes equal to the copy arm" {
    // The handoff hands the dying slot's buffer to the entry: same rows, same bytes, no allocation.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var t: Trunk = undefined;
    t.s = s;
    t.allocator = testing.allocator;
    const hd: c_int = 16;
    var prng = std.Random.DefaultPrng.init(0x5A5A_1D0F);
    const rnd = prng.random();

    var live = [_]SSMCacheEntry{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_ext = qsaAccelSlot(.{ .end_rows = test_request_end }) }};
    defer ssmFreeQsaState(&live[0]);
    // A reserved append: the buffer carries slack past the published rows.
    const keys = try attn256RandBf16(rnd, &[_]c_int{ 1, QSA_RING_ROWS, hd }, s);
    defer _ = mlx.mlx_array_free(keys);
    try qsaAppendKeys(&t, &live[0], keys, 0);
    const blocks = try attn256RandBf16(rnd, &[_]c_int{ 1, QSA_RING_ROWS / 4, hd }, s);
    defer _ = mlx.mlx_array_free(blocks);
    try qsaAppendPooled(&t, &live[0], blocks, 0);
    try mlx.check(mlx.mlx_array_eval(live[0].aux_state));
    try mlx.check(mlx.mlx_array_eval(live[0].qsa_pooled));
    try testing.expectEqual(QSA_RING_ROWS, mlx.getShape(qsaAccelConst(&live[0]).key_buf.array)[1]);

    var ref = [_]SSMCheckpoint{try captureSsmCheckpoint(testing.allocator, &live, @intCast(QSA_RING_ROWS), s)};
    defer ref[0].deinit(testing.allocator);
    try attachQsaHistoryToLatest(&ref, &live, s);

    var cps = [_]SSMCheckpoint{
        try captureSsmCheckpoint(testing.allocator, &live, 16, s),
        try captureSsmCheckpoint(testing.allocator, &live, @intCast(QSA_RING_ROWS), s),
    };
    defer for (&cps) |*c| c.deinit(testing.allocator);
    var before: usize = 0;
    _ = mlx.mlx_synchronize(s);
    _ = mlx.mlx_get_active_memory(&before);
    try handoffQsaHistoryToLatest(&cps, &live, s);
    var after: usize = 0;
    _ = mlx.mlx_get_active_memory(&after);
    try testing.expect(after <= before);
    try testing.expect(!checkpointHasQsaHistory(&cps[0]));
    try testing.expect(checkpointHasQsaHistory(&cps[1]));
    const got = &cps[1].layers[0];
    try testing.expect(got.aux_state.ctx == null);
    try testing.expectEqual(@as(c_int, QSA_RING_ROWS / 4), mlx.getShape(got.qsa_pooled)[1]);
    try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got.qsa_pooled, ref[0].layers[0].qsa_pooled, s));
    try testing.expectEqual(ssmCheckpointBytes(&ref[0]), ssmCheckpointBytes(&cps[1]));
    try testing.expectEqual(@as(u64, 8 * @as(u64, @intCast(hd)) * 2), ssmCheckpointBytes(&cps[1]));
    try testing.expectEqual(QSA_RING_ROWS, mlx.getShape(live[0].aux_state)[1]);
    ssmFreeQsaState(&live[0]);
    try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got.qsa_pooled, ref[0].layers[0].qsa_pooled, s));
}

test "handoffQsaHistoryToLatest materializes when the buffer's slack past the snap exceeds QSA_HANDOFF_MAX_SLACK_ROWS" {
    // Past the slack bar the handoff pays the copy.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var t: Trunk = undefined;
    t.s = s;
    t.allocator = testing.allocator;
    const hd: c_int = 16;
    var prng = std.Random.DefaultPrng.init(0x0DD5_1ACC);
    const rnd = prng.random();
    try testing.expect(!qsaHandoffExceedsSlack(512 + QSA_HANDOFF_MAX_SLACK_ROWS, 512));
    try testing.expect(qsaHandoffExceedsSlack(512 + QSA_HANDOFF_MAX_SLACK_ROWS + 1, 512));

    var live = [_]SSMCacheEntry{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true }};
    defer ssmFreeQsaState(&live[0]);
    const keys = try attn256RandBf16(rnd, &[_]c_int{ 1, QSA_RING_ROWS, hd }, s);
    defer _ = mlx.mlx_array_free(keys);
    try qsaAppendKeys(&t, &live[0], keys, 0);
    try mlx.check(mlx.mlx_array_eval(live[0].aux_state));
    var ref = [_]SSMCheckpoint{try captureSsmCheckpoint(testing.allocator, &live, @intCast(QSA_RING_ROWS), s)};
    defer ref[0].deinit(testing.allocator);
    try attachQsaHistoryToLatest(&ref, &live, s);

    var cps = [_]SSMCheckpoint{try captureSsmCheckpoint(testing.allocator, &live, @intCast(QSA_RING_ROWS), s)};
    defer cps[0].deinit(testing.allocator);
    try handoffQsaHistoryToLatest(&cps, &live, s);
    try testing.expect(cps[0].layers[0].aux_state.ctx == null);
    ssmFreeQsaState(&live[0]);
}

test "applyQsaHistoryAt: a sliced restore is a VIEW of the entry's history; the trim's slice is a real copy" {
    // Restore: the slot appends into qsa_pooled_buf via seedCapBuf, so a view of the entry is not written through.
    // Trim: the inherit slice must own its rows; a view would pin the donor's full bank.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const n: c_int = 32;
    const aux_shape = [_]c_int{ 1, n, 8 };
    var aux = mlx.mlx_array_new();
    {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_arange(&flat, 0.0, @floatFromInt(n * 8), 1.0, .float32, s));
        try mlx.check(mlx.mlx_reshape(&aux, flat, &aux_shape, 3, s));
        try mlx.check(mlx.mlx_array_eval(aux));
    }
    var pooled = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&pooled, &[_]c_int{ 1, n / 4, 8 }, 3, .float32, s));
    var live = [_]SSMCacheEntry{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_ext = qsaAccelSlot(.{ .end_rows = test_request_end }), .aux_state = aux, .qsa_pooled = pooled, .qsa_ratio = 4 }};
    defer ssmFreeQsaState(&live[0]);
    var cps = [_]SSMCheckpoint{try captureSsmCheckpoint(testing.allocator, &live, 32, s)};
    defer cps[0].deinit(testing.allocator);
    try attachQsaHistoryToLatest(&cps, &live, s);

    var dest = [_]SSMCacheEntry{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_ext = qsaAccelSlot(.{ .end_rows = test_request_end }) }};
    defer ssmFreeQsaState(&dest[0]);
    try restoreSsmCheckpoint(&dest, &cps[0], s);
    try applyQsaHistoryAt(&dest, &cps[0], 16, s, false);
    try testing.expectEqual(@as(c_int, 4), qsaAccelConst(&dest[0]).pooled_blocks);
    try mlx.check(mlx.mlx_array_eval(dest[0].qsa_pooled));
    try mlx.check(mlx.mlx_array_eval(cps[0].layers[0].qsa_pooled));
    const dest_ptr = mlx.mlx_array_data_float32(dest[0].qsa_pooled) orelse return error.TestUnexpectedResult;
    const src_ptr = mlx.mlx_array_data_float32(cps[0].layers[0].qsa_pooled) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(src_ptr, dest_ptr);

    var t: Trunk = undefined;
    t.s = s;
    t.allocator = testing.allocator;
    var extra = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(extra);
    try mlx.check(mlx.mlx_ones(&extra, &[_]c_int{ 1, 1, 8 }, 3, .float32, s));
    try qsaAppendPooled(&t, &dest[0], extra, qsaAccelConst(&dest[0]).pooled_blocks);
    try mlx.check(mlx.mlx_array_eval(dest[0].qsa_pooled));
    try mlx.check(mlx.mlx_array_eval(cps[0].layers[0].qsa_pooled));
    const after_ptr = mlx.mlx_array_data_float32(dest[0].qsa_pooled) orelse return error.TestUnexpectedResult;
    const src_after = mlx.mlx_array_data_float32(cps[0].layers[0].qsa_pooled) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(src_ptr, src_after);
    try testing.expect(after_ptr != src_ptr);

    var kept = [_]SSMCheckpoint{try captureSsmCheckpoint(testing.allocator, &live, 16, s)};
    defer kept[0].deinit(testing.allocator);
    try sliceQsaHistoryOntoCheckpoint(&kept[0], &cps[0], 16, s);
    try testing.expect(kept[0].layers[0].aux_state.ctx == null);
    try testing.expect(kept[0].layers[0].qsa_pooled.ctx != null);
    try mlx.check(mlx.mlx_array_eval(kept[0].layers[0].qsa_pooled));
    const trim_ptr = mlx.mlx_array_data_float32(kept[0].layers[0].qsa_pooled) orelse return error.TestUnexpectedResult;
    try testing.expect(trim_ptr != src_ptr);
}

test "ssm checkpoint carries the qwen4_exp aux state (key history, pooled keys, PLE tokens) through capture and restore" {
    const s = mlx.gpuStream();
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xA0C5);
    const rnd = prng.random();
    var src_e = [_]SSMCacheEntry{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = try attn256RandBf16(rnd, &[_]c_int{ 1, 3, 64 }, s), .ssm_state = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, 8, 8 }, s), .initialized = true },
    };
    // Layer 0 = a full-attention layer holding the QSA key history + pooled keys
    // (no conv/ssm state); layer 1 = a GDN layer that also carries the PLE
    // window in aux_state and the token history.
    src_e[0].aux_state = try attn256RandBf16(rnd, &[_]c_int{ 1, 37, 16 }, s);
    src_e[0].qsa_pooled = try attn256RandBf16(rnd, &[_]c_int{ 1, 9, 16 }, s);
    src_e[0].qsa_ratio = 4;
    src_e[1].aux_state = try attn256RandBf16(rnd, &[_]c_int{ 1, 6, 32 }, s);
    src_e[1].ple_prev = .{ 11, 22, 0, 0, 0, 0, 0, 0 };
    src_e[1].ple_prev_valid = true;
    defer for (&src_e) |*e| {
        _ = mlx.mlx_array_free(e.conv_state);
        _ = mlx.mlx_array_free(e.ssm_state);
        ssmFreeQsaState(e);
    };

    var cps = [_]SSMCheckpoint{try captureSsmCheckpoint(a, &src_e, 37, s)};
    defer cps[0].deinit(a);
    try std.testing.expectEqual(@as(c_int, 1), mlx.getShape(cps[0].layers[0].aux_state)[1]);
    try std.testing.expect(cps[0].layers[0].qsa_pooled.ctx == null);
    try std.testing.expect(cps[0].layers[1].ple_prev_valid and cps[0].layers[1].ple_prev[1] == 22);
    try std.testing.expect(cps[0].layers[1].aux_state.ctx != null);
    try attachQsaHistoryToLatest(&cps, &src_e, s);
    const cp = &cps[0];
    try std.testing.expectEqual(@as(c_int, 1), mlx.getShape(cp.layers[0].aux_state)[1]);
    try std.testing.expect(cp.layers[0].qsa_pooled.ctx != null);
    const expect_bytes: u64 = (1 * 16 + 9 * 16 + 6 * 32 + 3 * 64 + 2 * 8 * 8) * 2;
    try std.testing.expectEqual(expect_bytes, ssmCheckpointBytes(cp));

    // A restore target that holds a LATER request's state gets it replaced.
    var dst = [_]SSMCacheEntry{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    dst[0].aux_state = try attn256RandBf16(rnd, &[_]c_int{ 1, 90, 16 }, s);
    dst[1].ple_prev = .{ 7, 7, 0, 0, 0, 0, 0, 0 };
    dst[1].ple_prev_valid = true;
    defer for (&dst) |*e| {
        _ = mlx.mlx_array_free(e.conv_state);
        _ = mlx.mlx_array_free(e.ssm_state);
        ssmFreeQsaState(e);
    };
    try restoreSsmCheckpoint(&dst, cp, s);
    try applyQsaHistoryAt(&dst, cp, 37, s, false);
    try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(dst[0].aux_state, cp.layers[0].aux_state, s));
    try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(dst[0].qsa_pooled, src_e[0].qsa_pooled, s));
    try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(dst[1].aux_state, src_e[1].aux_state, s));
    try std.testing.expect(dst[1].qsa_pooled.ctx == null);
    try std.testing.expectEqual(@as(u32, 11), dst[1].ple_prev[0]);
    try std.testing.expect(dst[1].ple_prev_valid and !dst[0].ple_prev_valid);
    // The checkpoint owns its buffers: freeing the source leaves it intact.
    _ = mlx.mlx_array_free(src_e[0].aux_state);
    src_e[0].aux_state = .{ .ctx = null };
    try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(dst[0].aux_state, cp.layers[0].aux_state, s));
}

test "qsa key append plan: rows advance by S, capacity grows only when it must" {
    // A request ending past every append here: the policy alone sizes each grow.
    const far: Hold = .{ .end = 1 << 20 };
    const p0 = qsaKeyAppendPlan(0, 0, 4, far, 1);
    try testing.expectEqual(@as(usize, 0), p0.write_at);
    try testing.expectEqual(@as(usize, 4), p0.new_rows);
    try testing.expect(p0.new_cap >= 4);

    const p1 = qsaKeyAppendPlan(100, 512, 1, far, 1);
    try testing.expectEqual(@as(usize, 512), p1.new_cap);
    try testing.expectEqual(@as(usize, 100), p1.write_at);
    try testing.expectEqual(@as(usize, 101), p1.new_rows);

    const p2 = qsaKeyAppendPlan(511, 512, 1, far, 1);
    try testing.expectEqual(@as(usize, 512), p2.new_cap);
    try testing.expectEqual(@as(usize, 512), p2.new_rows);

    const p3 = qsaKeyAppendPlan(512, 512, 1, far, 1);
    try testing.expect(p3.new_cap >= 513);
    try testing.expectEqual(@as(usize, 512), p3.write_at);
    try testing.expectEqual(@as(usize, 513), p3.new_rows);

    const p4 = qsaKeyAppendPlan(500, 512, 4096, far, 1);
    try testing.expect(p4.new_cap >= 4596);
    try testing.expectEqual(@as(usize, 4596), p4.new_rows);
}

test "reserveQsaHistory: the MTP head entry is reserved at the same length" {
    var slot = [_]SSMCacheEntry{.{ .ssm_state = .{ .ctx = null }, .conv_state = .{ .ctx = null }, .initialized = false }};
    var head: SSMCacheEntry = .{ .ssm_state = .{ .ctx = null }, .conv_state = .{ .ctx = null }, .initialized = false };
    const tokens: usize = 8192;
    reserveQsaHistoryWithHead(slot[0..], &head, .{ .reserve = tokens, .end = tokens });
    try testing.expectEqual(tokens, qsaAccelConst(&slot[0]).reserve_rows);
    try testing.expectEqual(tokens, qsaAccelConst(&head).reserve_rows);
}

test "qsa history reservation: a reserved prefill allocates its buffers ONCE (#353 follow-up)" {
    // These buffers walked the +25% ladder beside a KV cache that had been sized once; the loop
    // below allocated ~30 times over 409,600 rows before `reserve_rows`; over the 65,536 here, about 22.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5E5E_4E5E);
    const rnd = prng.random();
    const hd: c_int = 128;
    const chunk_rows: c_int = 4096;
    const total: usize = 65_536;

    var t: Trunk = undefined;
    t.s = s;
    t.allocator = ta;
    var entries = [_]SSMCacheEntry{.{ .ssm_state = mlx.mlx_array_new(), .conv_state = mlx.mlx_array_new(), .initialized = false }};
    const entry = &entries[0];
    defer {
        ssmFreeQsaState(entry);
        _ = mlx.mlx_array_free(entry.ssm_state);
        _ = mlx.mlx_array_free(entry.conv_state);
    }

    reserveQsaHistory(entries[0..], .{ .reserve = total, .end = total });
    try testing.expectEqual(total, qsaAccelConst(entry).reserve_rows);

    var rows: c_int = 0;
    while (@as(usize, @intCast(rows)) < total) {
        const chunk = try attn256RandBf16(rnd, &[_]c_int{ 1, chunk_rows, hd }, s);
        defer _ = mlx.mlx_array_free(chunk);
        try qsaAppendKeys(&t, entry, chunk, rows);
        rows += chunk_rows;
    }
    try testing.expectEqual(QSA_RING_ROWS, mlx.getShape(entry.aux_state)[1]);
    try testing.expect(mlx.getShape(qsaAccelConst(entry).key_buf.array)[1] <= QSA_RING_ROWS);
    try testing.expectEqual(@as(c_int, @intCast(total)), entry.qsa_hist_rows);
}

test "qsa key append plan: a reservation raises the FIRST grow and nothing else" {
    // A request ending past every append here: only the reservation raises a grow.
    const r: Hold = .{ .reserve = 400_000, .end = 1 << 30 };
    try testing.expectEqual(@as(usize, 512), qsaKeyAppendPlan(100, 512, 1, r, 1).new_cap);
    // The reservation on the cache's 256-row steps (`KVCache.heldRows`).
    try testing.expectEqual(@as(usize, 400_128), qsaKeyAppendPlan(0, 0, 4096, r, 1).new_cap);
    try testing.expect(qsaKeyAppendPlan(0, 0, 500_000, r, 1).new_cap >= 500_000);
    try testing.expect(qsaKeyAppendPlan(400_000, 400_000, 1, r, 1).new_cap > 400_000);
}

test "qsa key history: capacity-buffer append equals the concatenated reference, across a growth boundary" {
    // The published `aux_state` must stay byte-for-byte the old `concatenate`, including across
    // reallocations and after a restore re-seeds the accelerator.
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    var t: Trunk = undefined;
    t.s = s;
    t.allocator = testing.allocator;

    const hd: c_int = 16;
    var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    defer ssmFreeQsaState(&entry);

    var prng = std.Random.DefaultPrng.init(0xB0FF_2C11);
    const rnd = prng.random();
    var reference = mlx.mlx_array{ .ctx = null };
    defer if (reference.ctx != null) {
        _ = mlx.mlx_array_free(reference);
    };
    var rows: c_int = 0;
    var step_i: usize = 0;
    while (step_i < 601) : (step_i += 1) {
        const add: c_int = if (step_i == 0) 7 else 1;
        const chunk = try attn256RandBf16(rnd, &[_]c_int{ 1, add, hd }, s);
        defer _ = mlx.mlx_array_free(chunk);
        var next_ref = mlx.mlx_array_new();
        if (reference.ctx != null) {
            const parts = [_]mlx.mlx_array{ reference, chunk };
            const vec = mlx.mlx_vector_array_new_data(&parts, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_concatenate_axis(&next_ref, vec, 1, s));
            _ = mlx.mlx_array_free(reference);
        } else {
            _ = mlx.mlx_array_free(next_ref);
            next_ref = try materializedOwnedCopy(s, chunk);
        }
        reference = next_ref;

        try qsaAppendKeys(&t, &entry, chunk, rows);
        rows += add;
        const tail = try qsaRingTail(reference, s);
        defer _ = mlx.mlx_array_free(tail);
        try testing.expectEqual(mlx.getShape(tail)[1], mlx.getShape(entry.aux_state)[1]);
        try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(entry.aux_state, tail, s));
        try testing.expect(mlx.getShape(qsaAccelConst(&entry).key_buf.array)[1] >= mlx.getShape(entry.aux_state)[1]);
    }
    try testing.expectEqual(QSA_RING_ROWS, mlx.getShape(entry.aux_state)[1]);

    // A restore replaces the history behind the accelerator's back; the append re-seeds from `aux_state`.
    const restored = try attn256RandBf16(rnd, &[_]c_int{ 1, rows, hd }, s);
    ssmFreeQsaState(&entry);
    entry.aux_state = restored;
    _ = mlx.mlx_array_free(reference);
    reference = try materializedOwnedCopy(s, restored);

    const tail = try attn256RandBf16(rnd, &[_]c_int{ 1, 3, hd }, s);
    defer _ = mlx.mlx_array_free(tail);
    {
        const parts = [_]mlx.mlx_array{ reference, tail };
        const vec = mlx.mlx_vector_array_new_data(&parts, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        var cat = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, s));
        _ = mlx.mlx_array_free(reference);
        reference = cat;
    }
    try qsaAppendKeys(&t, &entry, tail, rows);
    {
        const ring = try qsaRingTail(reference, s);
        defer _ = mlx.mlx_array_free(ring);
        try testing.expectEqual(mlx.getShape(ring)[1], mlx.getShape(entry.aux_state)[1]);
        try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(entry.aux_state, ring, s));
    }
    rows += 3;

    // A site that replaced `aux_state` without dropping the buffer still cannot poison the history.
    const shorter = try attn256RandBf16(rnd, &[_]c_int{ 1, 12, hd }, s);
    const stale_view = entry.aux_state;
    entry.aux_state = shorter; // key_buf deliberately left in place
    _ = mlx.mlx_array_free(stale_view);
    _ = mlx.mlx_array_free(reference);
    reference = try materializedOwnedCopy(s, shorter);
    const tail2 = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, hd }, s);
    defer _ = mlx.mlx_array_free(tail2);
    {
        const parts = [_]mlx.mlx_array{ reference, tail2 };
        const vec = mlx.mlx_vector_array_new_data(&parts, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        var cat = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, s));
        _ = mlx.mlx_array_free(reference);
        reference = cat;
    }
    try qsaAppendKeys(&t, &entry, tail2, 12);
    try testing.expectEqual(@as(c_int, 14), mlx.getShape(entry.aux_state)[1]);
    try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(entry.aux_state, reference, s));
}

test "qsa pooled bank: capacity append equals the concat, and the f32 score operand is rebuilt only when a block completes" {
    // The bf16 bank must stay byte-for-byte the old `concatenate`; 12 layers of one forward reuse one f32 build.
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    var t = testTrunk("qwen4_exp");
    t.s = s;
    t.allocator = testing.allocator;
    t.arch_state.qwen4.qsa_score_bank_builds = 0;

    const hd: c_int = 16;
    var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_ext = qsaAccelSlot(.{ .end_rows = test_request_end }) };
    defer ssmFreeQsaState(&entry);

    var prng = std.Random.DefaultPrng.init(0x9A17_3D02);
    const rnd = prng.random();
    var reference = mlx.mlx_array{ .ctx = null };
    defer if (reference.ctx != null) {
        _ = mlx.mlx_array_free(reference);
    };
    var nb: c_int = 0;
    var step_i: usize = 0;
    while (step_i < 400) : (step_i += 1) {
        const add: c_int = if (step_i == 0) 5 else 1;
        const new3 = try attn256RandBf16(rnd, &[_]c_int{ 1, add, hd }, s);
        defer _ = mlx.mlx_array_free(new3);
        var next_ref = mlx.mlx_array_new();
        if (reference.ctx != null) {
            const parts = [_]mlx.mlx_array{ reference, new3 };
            const vec = mlx.mlx_vector_array_new_data(&parts, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_concatenate_axis(&next_ref, vec, 1, s));
            _ = mlx.mlx_array_free(reference);
        } else {
            _ = mlx.mlx_array_free(next_ref);
            next_ref = try materializedOwnedCopy(s, new3);
        }
        reference = next_ref;

        try qsaAppendPooled(&t, &entry, new3, nb);
        nb += add;
        try testing.expectEqual(nb, mlx.getShape(entry.qsa_pooled)[1]);
        try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(entry.qsa_pooled, reference, s));
    }
    try testing.expect(mlx.getShape(qsaAccelConst(&entry).pooled_buf.array)[1] > nb);

    const before = t.arch_state.qwen4.qsa_score_bank_builds;
    const bank = try qsaScoreBank(&t, &entry, 1, nb, hd);
    try testing.expectEqual(before + 1, t.arch_state.qwen4.qsa_score_bank_builds);
    for (0..11) |_| {
        const again = try qsaScoreBank(&t, &entry, 1, nb, hd);
        try testing.expect(again.ctx == bank.ctx);
    }
    try testing.expectEqual(before + 1, t.arch_state.qwen4.qsa_score_bank_builds);
    try testing.expectEqual(@as(c_int, hd), mlx.getShape(bank)[2]);
    try testing.expectEqual(nb, mlx.getShape(bank)[3]);

    {
        var k_rope = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_rope);
        try mlx.check(mlx.mlx_reshape(&k_rope, entry.qsa_pooled, &[_]c_int{ 1, 1, nb, hd }, 4, s));
        var kt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kt);
        try mlx.check(mlx.mlx_transpose_axes(&kt, k_rope, &[_]c_int{ 0, 1, 3, 2 }, 4, s));
        var k32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k32);
        try mlx.check(mlx.mlx_astype(&k32, kt, .float32, s));
        try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(bank, k32, s));
    }

    const one = try attn256RandBf16(rnd, &[_]c_int{ 1, 1, hd }, s);
    defer _ = mlx.mlx_array_free(one);
    try qsaAppendPooled(&t, &entry, one, nb);
    _ = try qsaScoreBank(&t, &entry, 1, nb + 1, hd);
    try testing.expectEqual(before + 2, t.arch_state.qwen4.qsa_score_bank_builds);
    try testing.expectEqual(nb + 1, mlx.getShape(qsaAccelConst(&entry).score_bank)[3]);
}

test "qsa score bank: incremental column append matches a from-scratch rebuild" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    var t = testTrunk("qwen4_exp");
    t.s = s;
    t.allocator = testing.allocator;
    t.arch_state.qwen4.qsa_score_bank_builds = 0;

    const hd: c_int = 16;
    const batch: c_int = 1;
    var prng = std.Random.DefaultPrng.init(0x5C0E_BA11);
    const rnd = prng.random();

    var scratch: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_ext = qsaAccelSlot(.{ .end_rows = test_request_end }) };
    defer ssmFreeQsaState(&scratch);
    var incr: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_ext = qsaAccelSlot(.{ .end_rows = test_request_end }) };
    defer ssmFreeQsaState(&incr);

    const before = qsa_score_incremental_appends;
    var nb: c_int = 0;
    var step_i: usize = 0;
    while (step_i < 24) : (step_i += 1) {
        const add: c_int = if (step_i == 0) 5 else 1;
        const new3 = try attn256RandBf16(rnd, &[_]c_int{ batch, add, hd }, s);
        defer _ = mlx.mlx_array_free(new3);
        try qsaAppendPooled(&t, &scratch, new3, nb);
        try qsaAppendPooled(&t, &incr, new3, nb);
        nb += add;
        _ = try qsaScoreBank(&t, &incr, batch, nb, hd);
    }
    try testing.expectEqual(before + 23, qsa_score_incremental_appends);
    try testing.expect(mlx.getShape(qsaAccelConst(&incr).score_buf.array)[3] > nb);
    const bank_inc = try qsaScoreBank(&t, &incr, batch, nb, hd);
    const bank_scratch = try qsaScoreBank(&t, &scratch, batch, nb, hd);
    try testing.expectEqual(@as(c_int, hd), mlx.getShape(bank_inc)[2]);
    try testing.expectEqual(nb, mlx.getShape(bank_inc)[3]);
    try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(bank_inc, bank_scratch, s));
    {
        var k_rope = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_rope);
        try mlx.check(mlx.mlx_reshape(&k_rope, scratch.qsa_pooled, &[_]c_int{ batch, 1, nb, hd }, 4, s));
        var kt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kt);
        try mlx.check(mlx.mlx_transpose_axes(&kt, k_rope, &[_]c_int{ 0, 1, 3, 2 }, 4, s));
        var k32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k32);
        try mlx.check(mlx.mlx_astype(&k32, kt, .float32, s));
        try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(bank_inc, k32, s));
    }
    try testing.expect(qsa_score_incremental_appends > before);
}

test "qsa history: a restore-shaped re-seed lands AT the reservation, so the append never grows" {
    // A restore republishes `aux_state` but leaves the append accelerator empty, and the
    // re-seed used to produce a tight buffer that grew one line later (~81 ms at 384k).
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5EED_5EED);
    const rnd = prng.random();
    const hd: c_int = 128;
    const held: c_int = 4096;
    const reserve: usize = 8192;

    var t: Trunk = undefined;
    t.s = s;
    t.allocator = ta;
    var entries = [_]SSMCacheEntry{.{ .ssm_state = mlx.mlx_array_new(), .conv_state = mlx.mlx_array_new(), .initialized = false }};
    const entry = &entries[0];
    defer {
        ssmFreeQsaState(entry);
        _ = mlx.mlx_array_free(entry.ssm_state);
        _ = mlx.mlx_array_free(entry.conv_state);
    }
    reserveQsaHistory(entries[0..], .{ .reserve = reserve, .end = reserve });

    {
        const chunk = try attn256RandBf16(rnd, &[_]c_int{ 1, held, hd }, s);
        defer _ = mlx.mlx_array_free(chunk);
        try qsaAppendKeys(&t, entry, chunk, 0);
    }
    // A restore: `aux_state` survives, the accelerator does not.
    var authority = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&authority, entry.aux_state));
    const acc = qsaAccel(entry);
    _ = mlx.mlx_array_free(acc.key_buf.array);
    acc.key_buf = .none;
    acc.key_rows = 0;
    _ = mlx.mlx_array_free(entry.aux_state);
    entry.aux_state = authority;

    {
        const chunk = try attn256RandBf16(rnd, &[_]c_int{ 1, 30, hd }, s);
        defer _ = mlx.mlx_array_free(chunk);
        try qsaAppendKeys(&t, entry, chunk, held);
    }
    try testing.expectEqual(QSA_RING_ROWS, mlx.getShape(entry.aux_state)[1]);
    try testing.expectEqual(@as(c_int, held + 30), entry.qsa_hist_rows);

    acc.reserve_rows = 0;
    _ = mlx.mlx_array_free(acc.key_buf.array);
    acc.key_buf = .none;
    acc.key_rows = 0;
    {
        const chunk = try attn256RandBf16(rnd, &[_]c_int{ 1, 30, hd }, s);
        defer _ = mlx.mlx_array_free(chunk);
        try qsaAppendKeys(&t, entry, chunk, held + 30);
    }
    try testing.expectEqual(QSA_RING_ROWS, mlx.getShape(entry.aux_state)[1]);
    try testing.expectEqual(@as(c_int, held + 60), entry.qsa_hist_rows);
}

test "QSA checkpoint copy failure preserves the destination pooled bank" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const data = [_]f32{ 1, 2, 3, 4 };
    const shape = [_]c_int{ 1, 4, 1 };
    const layers = try testing.allocator.alloc(SSMCacheEntrySnapshot, 1);
    layers[0] = .{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = true,
        .qsa_pooled = mlx.mlx_array_new_data(&data, &shape, 3, .float32),
        .qsa_ratio = 4,
        .qsa_rows = 16,
    };
    var dst: SSMCheckpoint = .{ .pos = 8, .layers = layers };
    defer dst.deinit(testing.allocator);
    var src_layers = [_]SSMCacheEntrySnapshot{layers[0]};
    src_layers[0].qsa_pooled = mlx.mlx_array_new_data(&data, &shape, 3, .float32);
    defer _ = mlx.mlx_array_free(src_layers[0].qsa_pooled);
    const src: SSMCheckpoint = .{ .pos = 16, .layers = &src_layers };
    const original = dst.layers[0].qsa_pooled.ctx;
    mlx.fault.arm(1);
    defer mlx.fault.disarm();
    try expectError(error.MlxError, sliceQsaHistoryOntoCheckpoint(&dst, &src, 8, s));
    try testing.expect(mlx.fault.didFire());
    try testing.expectEqual(original, dst.layers[0].qsa_pooled.ctx);
    try testing.expectEqualSlices(c_int, &shape, mlx.getShape(dst.layers[0].qsa_pooled));
}

/// A unit test's cache stands for one request whose end lies past every row the test writes: the +25% policy alone
/// sizes its grows (`KVCache.heldRows`).
const test_request_end: usize = 1 << 20;

test "a decode step past the QSA history's capacity holds beside the grown history no more than one layer's buffer, not every layer's old copy" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const layers = 12;
    const idx_hd = 128;
    const ratio: c_int = 4;
    const cap: c_int = 1024;
    const Fill = struct {
        fn make(shape: []const c_int, dtype: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            var a = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(a);
            try mlx.check(mlx.mlx_zeros(&a, shape.ptr, shape.len, dtype, st));
            try mlx.check(mlx.mlx_array_eval(a));
            return a;
        }
        fn view(buf: mlx.mlx_array, axis: usize, n: c_int, st: mlx.mlx_stream) !mlx.mlx_array {
            const sh = mlx.getShape(buf);
            var stop = [_]c_int{ 0, 0, 0, 0 };
            for (sh, 0..) |d, i| stop[i] = d;
            stop[axis] = n;
            var v = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(v);
            try mlx.check(mlx.mlx_slice(&v, buf, &[_]c_int{ 0, 0, 0, 0 }, sh.len, &stop, sh.len, &[_]c_int{ 1, 1, 1, 1 }, sh.len, st));
            return v;
        }
    };
    var entries: [layers]SSMCacheEntry = undefined;
    for (&entries) |*e| {
        e.* = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
        e.qsa_ratio = ratio;
        const acc = qsaAccel(e);
        acc.pooled_buf = mlx_pages.InPlace.adopt(try Fill.make(&.{ 1, cap, idx_hd }, .bfloat16, s), .paged);
        e.qsa_pooled = try Fill.view(acc.pooled_buf.array, 1, cap, s);
        acc.pooled_blocks = cap;
        acc.score_buf = mlx_pages.InPlace.adopt(try Fill.make(&.{ 1, 1, idx_hd, cap }, .float32, s), .paged);
        acc.score_bank = try Fill.view(acc.score_buf.array, 3, cap, s);
        acc.score_blocks = cap;
        // Three tokens past the last block: the next row completes block 1,025.
        e.qsa_hist_rows = cap * ratio + 3;
        acc.reserve_rows = 0;
        acc.end_rows = 1 << 20;
    }
    defer for (&entries) |*e| ssmFreeQsaState(e);

    try mlx.check(mlx.mlx_synchronize(s));
    _ = mlx.mlx_clear_cache();
    _ = mlx.mlx_reset_peak_memory();
    // The step: every layer's growth ahead of the forward, then the forward's in-place appends of the new block, in one graph.
    try growQsaHistoryAhead(entries[0..], 1, s);
    const outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    for (&entries) |*e| {
        const acc = qsaAccel(e);
        const pooled_new = try Fill.make(&.{ 1, 1, idx_hd }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(pooled_new);
        const hold = qsaHold(e).?;
        const cols = try Fill.make(&.{ 1, 1, idx_hd, 1 }, .float32, s);
        defer _ = mlx.mlx_array_free(cols);
        try capBufAppend(s, &acc.pooled_buf, &e.qsa_pooled, &acc.pooled_blocks, pooled_new, 1, hold, ratio);
        try capBufAppend(s, &acc.score_buf, &acc.score_bank, &acc.score_blocks, cols, 3, hold, ratio);
        _ = mlx.mlx_vector_array_append_value(outs, acc.pooled_buf.array);
        _ = mlx.mlx_vector_array_append_value(outs, acc.score_buf.array);
    }
    try mlx.check(mlx.mlx_eval(outs));
    try mlx.check(mlx.mlx_synchronize(s));
    var peak: usize = 0;
    _ = mlx.mlx_get_peak_memory(&peak);
    _ = mlx.mlx_clear_cache();
    var live: usize = 0;
    _ = mlx.mlx_get_active_memory(&live);

    const grown: u64 = @intCast(mlx.getShape(qsaAccelConst(&entries[0]).pooled_buf.array)[1]);
    try testing.expect(grown > cap);
    // The forward's appends found the room: one block more in every bank, written in place of the grown buffers.
    for (&entries) |*e| {
        const acc = qsaAccelConst(e);
        try testing.expectEqual(cap + 1, acc.pooled_blocks);
        try testing.expectEqual(cap + 1, mlx.getShape(e.qsa_pooled)[1]);
        try testing.expectEqual(cap + 1, acc.score_blocks);
        try testing.expectEqual(grown, @as(u64, @intCast(mlx.getShape(acc.score_buf.array)[3])));
    }
    const pooled_buf: u64 = grown * idx_hd * 2;
    const score_buf: u64 = grown * idx_hd * 4;
    const one_layer = @max(pooled_buf, score_buf);
    const held = @as(u64, peak) -| live;
    errdefer std.debug.print("the history's growth holds {d} B past the grown history, one layer's widest buffer is {d} B\n", .{ held, one_layer });
    try testing.expect(held <= one_layer + mlx_pages.page);
}

/// Bytes the MLX allocator holds in use after a synchronize.
fn activeBytes(s: mlx.mlx_stream) usize {
    _ = mlx.mlx_synchronize(s);
    var bytes: usize = 0;
    _ = mlx.mlx_get_active_memory(&bytes);
    return bytes;
}

/// A live entry whose pooled bank was appended `rows` blocks into a capacity buffer reserved for `reserve` tokens.
fn reservedLiveEntry(t: *Trunk, rnd: std.Random, hd: c_int, rows: c_int, reserve: usize, s: mlx.mlx_stream) !SSMCacheEntry {
    var live: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_ext = qsaAccelSlot(.{ .reserve_rows = reserve, .end_rows = reserve }) };
    errdefer ssmFreeQsaState(&live);
    const keys = try attn256RandBf16(rnd, &[_]c_int{ 1, QSA_RING_ROWS, hd }, s);
    defer _ = mlx.mlx_array_free(keys);
    try qsaAppendKeys(t, &live, keys, 0);
    const blocks = try attn256RandBf16(rnd, &[_]c_int{ 1, rows, hd }, s);
    defer _ = mlx.mlx_array_free(blocks);
    try qsaAppendPooled(t, &live, blocks, 0);
    try mlx.check(mlx.mlx_array_eval(live.aux_state));
    try mlx.check(mlx.mlx_array_eval(live.qsa_pooled));
    return live;
}

test "a handoff over a bank reserved far past the checkpoint copies the checkpoint's rows and does not pin the reservation, lent or committed" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var t: Trunk = undefined;
    t.s = s;
    t.allocator = testing.allocator;
    const hd: c_int = 16;
    var prng = std.Random.DefaultPrng.init(0x7E5E_12ED);
    const rnd = prng.random();
    // A reservation four slack bars past the 256 rows the checkpoint keeps.
    const reserve: usize = 4 * @as(usize, @intCast(QSA_HANDOFF_MAX_SLACK_ROWS));
    for ([_]bool{ true, false }) |commit| {
        const none = activeBytes(s);
        var live = [_]SSMCacheEntry{try reservedLiveEntry(&t, rnd, hd, QSA_RING_ROWS / 4, reserve, s)};
        var cps = [_]SSMCheckpoint{try captureSsmCheckpoint(testing.allocator, &live, @intCast(QSA_RING_ROWS), s)};
        defer cps[0].deinit(testing.allocator);
        try testing.expect(mlx.getShape(qsaAccelConst(&live[0]).pooled_buf.array)[1] > 2 * @as(c_int, QSA_HANDOFF_MAX_SLACK_ROWS) / 4);
        if (commit) try commitQsaHistoryToLatest(&cps, &live, s) else try handoffQsaHistoryToLatest(&cps, &live, s);
        try mlx.check(mlx.mlx_array_eval(cps[0].layers[0].qsa_pooled));
        // The slot goes; the checkpoint holds the bank's own rows, not the reservation behind them.
        ssmFreeQsaState(&live[0]);
        const held = activeBytes(s) -| none;
        errdefer std.debug.print("handoff (commit {}): after the slot went the checkpoint pins {d} B for {d} B of rows\n", .{ commit, held, ssmCheckpointBytes(&cps[0]) });
        try testing.expect(held <= ssmCheckpointBytes(&cps[0]) + 16 * 1024);
    }
}

test "commitQsaHistoryToLatest takes the slot's buffer as a view where it holds no more than the checkpoint keeps, and a cut copy past it" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var t: Trunk = undefined;
    t.s = s;
    t.allocator = testing.allocator;
    const hd: c_int = 16;
    var prng = std.Random.DefaultPrng.init(0xC0DE_51AC);
    const rnd = prng.random();
    // A 256-block bank in a buffer of exactly 256 blocks (the cache's smallest step).
    const blocks: c_int = 256;
    // The checkpoint at the bank's last block: a view of the slot's buffer, no allocation.
    {
        var live = [_]SSMCacheEntry{try reservedLiveEntry(&t, rnd, hd, blocks, 4 * @as(usize, @intCast(blocks)), s)};
        defer ssmFreeQsaState(&live[0]);
        try testing.expectEqual(blocks, mlx.getShape(qsaAccelConst(&live[0]).pooled_buf.array)[1]);
        var cps = [_]SSMCheckpoint{try captureSsmCheckpoint(testing.allocator, &live, @intCast(4 * blocks), s)};
        defer cps[0].deinit(testing.allocator);
        const before = activeBytes(s);
        try commitQsaHistoryToLatest(&cps, &live, s);
        try testing.expect(activeBytes(s) <= before);
        try testing.expectEqual(blocks, mlx.getShape(cps[0].layers[0].qsa_pooled)[1]);
    }
    // A checkpoint a block short of it: a copy of the kept rows, equal to the copy arm's.
    {
        var live = [_]SSMCacheEntry{try reservedLiveEntry(&t, rnd, hd, blocks, 4 * @as(usize, @intCast(blocks)), s)};
        defer ssmFreeQsaState(&live[0]);
        var ref = [_]SSMCheckpoint{try captureSsmCheckpoint(testing.allocator, &live, @intCast(4 * blocks - 4), s)};
        defer ref[0].deinit(testing.allocator);
        try attachQsaHistoryToLatest(&ref, &live, s);
        var cps = [_]SSMCheckpoint{try captureSsmCheckpoint(testing.allocator, &live, @intCast(4 * blocks - 4), s)};
        defer cps[0].deinit(testing.allocator);
        const before = activeBytes(s);
        try commitQsaHistoryToLatest(&cps, &live, s);
        try mlx.check(mlx.mlx_array_eval(cps[0].layers[0].qsa_pooled));
        try testing.expect(activeBytes(s) > before);
        try testing.expectEqual(blocks - 1, mlx.getShape(cps[0].layers[0].qsa_pooled)[1]);
        try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(cps[0].layers[0].qsa_pooled, ref[0].layers[0].qsa_pooled, s));
    }
}

test "applyQsaHistoryAt and qsaResliceToKeep: truncating pooled bank updates qsa_pooled_blocks" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const hd: c_int = 8;

    // Source checkpoint at pos = 8 (2 pooled blocks for ratio = 4).
    var src_live = [_]SSMCacheEntry{.{
        .conv_state = mlx.mlx_array_new(),
        .ssm_state = mlx.mlx_array_new(),
        .initialized = true,
        .qsa_ratio = 4,
        .qsa_hist_rows = 8,
        .aux_ext = qsaAccelSlot(.{ .key_rows = 8, .pooled_blocks = 2 }),
    }};
    defer {
        _ = mlx.mlx_array_free(src_live[0].conv_state);
        _ = mlx.mlx_array_free(src_live[0].ssm_state);
        ssmFreeQsaState(&src_live[0]);
    }
    var keys = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&keys, &[_]c_int{ 1, 8, hd }, 3, .bfloat16, s));
    src_live[0].aux_state = keys;
    var pooled = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&pooled, &[_]c_int{ 1, 2, hd }, 3, .bfloat16, s));
    src_live[0].qsa_pooled = pooled;

    var cps = [_]SSMCheckpoint{try captureSsmCheckpoint(testing.allocator, &src_live, 8, s)};
    defer cps[0].deinit(testing.allocator);
    try attachQsaHistoryToLatest(&cps, &src_live, s);

    // 1. applyQsaHistoryAt with pos < ratio truncates pooled to null and must zero stale pooled_blocks.
    var dst = [_]SSMCacheEntry{.{
        .conv_state = mlx.mlx_array_new(),
        .ssm_state = mlx.mlx_array_new(),
        .initialized = true,
        .aux_ext = qsaAccelSlot(.{ .pooled_blocks = 5 }),
    }};
    defer {
        _ = mlx.mlx_array_free(dst[0].conv_state);
        _ = mlx.mlx_array_free(dst[0].ssm_state);
        ssmFreeQsaState(&dst[0]);
    }
    try applyQsaHistoryAt(&dst, &cps[0], 2, s, false);
    try testing.expect(dst[0].qsa_pooled.ctx == null);
    try testing.expectEqual(@as(c_int, 0), qsaAccelConst(&dst[0]).pooled_blocks);

    // 2. qsaResliceToKeep without a pooled cap buffer must keep pooled_blocks in sync with truncatePooled.
    var t: Trunk = undefined;
    t.s = s;
    t.allocator = testing.allocator;
    var e: SSMCacheEntry = .{
        .conv_state = mlx.mlx_array_new(),
        .ssm_state = mlx.mlx_array_new(),
        .initialized = true,
        .qsa_ratio = 4,
    };
    defer {
        _ = mlx.mlx_array_free(e.conv_state);
        _ = mlx.mlx_array_free(e.ssm_state);
        ssmFreeQsaState(&e);
    }
    try qsaInstallRing(&t, &e, keys, s, false);
    e.qsa_hist_rows = 8;
    e.qsa_pooled = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&e.qsa_pooled, &[_]c_int{ 1, 2, hd }, 3, .bfloat16, s));
    qsaAccel(&e).pooled_blocks = 2;

    try testing.expect(try qsaResliceToKeep(&e, 4, s));
    try testing.expectEqual(@as(c_int, 1), qsaAccelConst(&e).pooled_blocks);
    try testing.expect(try qsaResliceToKeep(&e, 2, s));
    try testing.expect(e.qsa_pooled.ctx == null);
    try testing.expectEqual(@as(c_int, 0), qsaAccelConst(&e).pooled_blocks);
}

test "commitQsaHistoryToLatest drops partial pooled banks on mid-layer failure and fails on eval error" {
    try mlx.requireGpu();
    const hd: c_int = 16;
    var prng = std.Random.DefaultPrng.init(0xF00D_1724);
    const rnd = prng.random();

    // Case 1: Cooler stream, 2 QSA layers with reservation slack; layer 2 fails with PoolOverBudget.
    // Every layer's pooled bank on the checkpoint must be dropped so `checkpointHasQsaPooled` is false.
    {
        const was_enabled = mlx.engine.enabled;
        mlx.engine.enabled = true;
        defer test_support.restoreEngine(was_enabled);
        const s = mlx.engine.stream();
        var t: Trunk = undefined;
        t.s = s;
        t.allocator = testing.allocator;
        const blocks: c_int = 16;
        var live = [_]SSMCacheEntry{
            try reservedLiveEntry(&t, rnd, hd, blocks, 4 * @as(usize, @intCast(blocks)) + 64, s),
            try reservedLiveEntry(&t, rnd, hd, blocks, 4 * @as(usize, @intCast(blocks)) + 64, s),
        };
        defer for (&live) |*e| ssmFreeQsaState(e);
        var cps = [_]SSMCheckpoint{try captureSsmCheckpoint(testing.allocator, &live, @intCast(4 * blocks - 4), s)};
        defer cps[0].deinit(testing.allocator);
        mlx.engine.close();

        mlx.engine.fault.arm(2);
        defer {
            mlx.engine.fault.disarm();
            if (mlx.errorPending()) {
                var buf: [128]u8 = undefined;
                _ = mlx.takeError(&buf);
            }
        }
        try expectError(error.MlxError, commitQsaHistoryToLatest(&cps, &live, s));
        try testing.expect(!mlx.engine.fault.armed());
        errdefer std.debug.print("commitQsaHistoryToLatest partial failure: hasQsaPooled={} l0_null={} l1_null={}\n", .{ checkpointHasQsaPooled(&cps[0]), cps[0].layers[0].qsa_pooled.ctx == null, cps[0].layers[1].qsa_pooled.ctx == null });
        try testing.expect(!checkpointHasQsaPooled(&cps[0]));
        try testing.expect(cps[0].layers[0].qsa_pooled.ctx == null);
        try testing.expect(cps[0].layers[1].qsa_pooled.ctx == null);
    }

    // Case 2: MLX stream, older checkpoint already owns QSA history; failing `mlx_eval` on the
    // newest checkpoint must return an error, drop the newest checkpoint's banks, and preserve older's.
    {
        const s = mlx.gpuStream();
        var live: [2]SSMCacheEntry = undefined;
        for (&live) |*e| {
            e.* = .{
                .conv_state = mlx.mlx_array_new(),
                .ssm_state = mlx.mlx_array_new(),
                .initialized = true,
                .qsa_ratio = 4,
                .qsa_hist_rows = 16,
                .aux_ext = qsaAccelSlot(.{ .key_rows = 0, .pooled_blocks = 4 }),
            };
            e.qsa_pooled = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&e.qsa_pooled, &[_]c_int{ 1, 4, hd }, 3, .bfloat16, s));
            try mlx.check(mlx.mlx_array_eval(e.qsa_pooled));
        }
        defer for (&live) |*e| {
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
            ssmFreeQsaState(e);
        };

        // Measure the exact faultable MLX call count of a clean attach (the final call is `mlx_eval(vec)`).
        var probe_cps = [_]SSMCheckpoint{try captureSsmCheckpoint(testing.allocator, &live, 16, s)};
        defer probe_cps[0].deinit(testing.allocator);
        var rec: std.ArrayList(u64) = .empty;
        defer rec.deinit(testing.allocator);
        mlx.fault.sites.list = &rec;
        mlx.fault.sites.gpa = testing.allocator;
        mlx.fault.sites.paused = false;
        defer {
            mlx.fault.sites.list = null;
            mlx.fault.sites.paused = false;
        }
        try attachQsaHistoryToLatest(&probe_cps, &live, s);
        mlx.fault.sites.list = null;
        const eval_call: u64 = rec.items.len;
        try testing.expect(eval_call > 0);

        var cps = [_]SSMCheckpoint{
            try captureSsmCheckpoint(testing.allocator, &live, 8, s),
            try captureSsmCheckpoint(testing.allocator, &live, 16, s),
        };
        defer for (&cps) |*cp| cp.deinit(testing.allocator);
        try attachQsaHistoryToLatest(cps[0..1], &live, s);
        try testing.expect(checkpointHasQsaPooled(&cps[0]));

        mlx.fault.arm(eval_call);
        defer mlx.fault.disarm();
        try expectError(error.MlxError, attachQsaHistoryToLatest(&cps, &live, s));
        try testing.expect(mlx.fault.didFire());
        try testing.expect(!checkpointHasQsaPooled(&cps[1]));
        try testing.expect(checkpointHasQsaPooled(&cps[0]));
    }
}

test "qsaResliceToKeep under a fault leaves the entry whole or at keep" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    var xfm = testTrunk("qwen4_exp");
    xfm.s = s;
    xfm.allocator = t.allocator;
    const hd: c_int = 16;
    const keep: c_int = 10;
    var k: u64 = 1;
    while (k < 200) : (k += 1) {
        var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_ext = qsaAccelSlot(.{ .reserve_rows = 64, .end_rows = test_request_end }) };
        defer ssmFreeQsaState(&entry);
        entry.qsa_ratio = 4;
        var prng = std.Random.DefaultPrng.init(0x51A0_B0FF);
        const rnd = prng.random();
        for ([_]c_int{ 0, 8 }, [_]c_int{ 8, 4 }) |at, len| {
            const chunk = try attn256RandBf16(rnd, &[_]c_int{ 1, len, hd }, s);
            defer _ = mlx.mlx_array_free(chunk);
            try qsaAppendKeys(&xfm, &entry, chunk, at);
            const blocks = try attn256RandBf16(rnd, &[_]c_int{ 1, @divTrunc(len, 4), hd }, s);
            defer _ = mlx.mlx_array_free(blocks);
            try qsaAppendPooled(&xfm, &entry, blocks, @divTrunc(at, 4));
        }
        const before = .{ qsaHistoryRows(&entry), qsaAccelConst(&entry).key_rows, qsaAccelConst(&entry).pooled_blocks };
        mlx.fault.arm(k);
        const r = qsaResliceToKeep(&entry, keep, s);
        const fired = mlx.fault.didFire();
        mlx.fault.disarm();
        mlx.dropLatchedErrorUnless(false);
        if (!fired) {
            try t.expect(try r);
            break;
        }
        const now = .{ qsaHistoryRows(&entry), qsaAccelConst(&entry).key_rows, qsaAccelConst(&entry).pooled_blocks };
        const whole = now[0] == before[0] and now[1] == before[1] and now[2] == before[2];
        const at_keep = now[0] == keep and now[2] == @divTrunc(keep, 4) and now[1] >= @mod(keep, 4);
        if (r) |ok| {
            try t.expect(ok);
            try t.expect(at_keep);
        } else |_| {
            try t.expect(whole);
        }
    }
}

test "handOverSsmCheckpoint moves a tight live state without a copy, gives a view its own buffer, and leaves the QSA history live" {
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
    try mlx.check(mlx.mlx_synchronize(s));

    var cp = try handOverSsmCheckpoint(a, &entries, 10, s);
    defer cp.deinit(a);
    try testing.expectEqual(@as(usize, 10), cp.pos);
    try testing.expectEqual(ssm_ptr, @intFromPtr(mlx.mlx_array_data_float32(cp.layers[0].ssm_state).?));
    const p0 = @intFromPtr(mlx.mlx_array_data_float32(parent).?);
    const c0 = @intFromPtr(mlx.mlx_array_data_float32(cp.layers[0].conv_state).?);
    try testing.expect(c0 < p0 or c0 >= p0 + 1024 * 8 * 4);
    try testing.expect(entries[0].ssm_state.ctx == null and entries[0].conv_state.ctx == null and entries[0].aux_state.ctx == null);
    try testing.expect(entries[1].aux_state.ctx != null);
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

test "a QSA pooled bank and score bank append in place at a reservation off MLX's page grid when MLX's pool holds buffers two pages past them" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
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

test "a seedCapBuf copy with no reservation, resliced below its rows, appends in place when MLX's pool holds buffers a page past it" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var held = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(held);
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    try mlx.check(mlx.mlx_ones(&held, &[_]c_int{ 1, 1100, 128 }, 3, .bfloat16, s));
    try mlx.check(mlx.mlx_ones(&row, &[_]c_int{ 1, 1, 128 }, 3, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(held));
    try mlx.check(mlx.mlx_array_eval(row));
    try test_support.seedMlxPool(s, 19 * 16384, 32);
    var buf = try seedCapBuf(s, held, 1, 0);
    defer buf.deinit();
    try mlx.check(mlx.mlx_array_eval(buf.array));
    var view: mlx.mlx_array = .{ .ctx = null };
    defer _ = mlx.mlx_array_free(view);
    var count: c_int = 1070;
    var first: ?[*]const u8 = null;
    var moved: usize = 0;
    for (0..6) |step| {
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
    try expectError(error.InPlaceBufferOffPageGrid, capBufAppend(s, &buf, &view, &count, row, 1, .{ .end = 1100 }, 1));
}

test "R2L-01: sliceQsaHistoryOntoCheckpoint preserves core QSA qsa_pooled when loop extra K/V sits in conv_state" {
    const s = mlx.gpuStream();
    const a = testing.allocator;

    var l0 = try a.alloc(SSMCacheEntrySnapshot, 1);
    l0[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
    var l1 = try a.alloc(SSMCacheEntrySnapshot, 1);
    l1[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
    var cp0: SSMCheckpoint = .{ .pos = 16, .layers = l0 };
    defer cp0.deinit(a);
    var cp1: SSMCheckpoint = .{ .pos = 32, .layers = l1 };
    defer cp1.deinit(a);

    try mlx.check(mlx.mlx_ones(&cp0.layers[0].conv_state, &[_]c_int{ 1, 2, 16, 8 }, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_ones(&cp0.layers[0].ssm_state, &[_]c_int{ 1, 2, 16, 8 }, 4, .bfloat16, s));
    cp0.layers[0].initialized = false;
    cp0.layers[0].qsa_ratio = 4;
    cp0.layers[0].qsa_rows = 16;

    try mlx.check(mlx.mlx_ones(&cp1.layers[0].conv_state, &[_]c_int{ 1, 2, 32, 8 }, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_ones(&cp1.layers[0].ssm_state, &[_]c_int{ 1, 2, 32, 8 }, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_ones(&cp1.layers[0].qsa_pooled, &[_]c_int{ 2, 8, 8 }, 3, .bfloat16, s));
    cp1.layers[0].initialized = false;
    cp1.layers[0].qsa_ratio = 4;
    cp1.layers[0].qsa_rows = 32;

    try sliceQsaHistoryOntoCheckpoint(&cp0, &cp1, cp0.pos, s);
    try testing.expect(cp0.layers[0].qsa_pooled.ctx != null);
    try testing.expectEqual(@as(c_int, 4), mlx.getShape(cp0.layers[0].qsa_pooled)[1]);
    try testing.expectEqual(@as(c_int, 16), cp0.layers[0].qsa_rows);
}

test "lendQsaHistoryToLatest borrows reserved Cooler pooled bank zero-copy past QSA_HANDOFF_MAX_SLACK_ROWS" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    var t: Trunk = undefined;
    t.s = s;
    t.allocator = testing.allocator;
    const hd: c_int = 128;
    const blocks: c_int = 512;
    const pos: usize = @intCast(blocks * 4);
    const reserve: usize = 4 * @as(usize, @intCast(QSA_HANDOFF_MAX_SLACK_ROWS));
    var prng = std.Random.DefaultPrng.init(0x1E4D_0428);
    var live = [_]SSMCacheEntry{try reservedLiveEntry(&t, prng.random(), hd, blocks, reserve, s)};
    defer ssmFreeQsaState(&live[0]);

    var cps_lend = [_]SSMCheckpoint{try captureSsmCheckpoint(testing.allocator, &live, pos, s)};
    defer cps_lend[0].deinit(testing.allocator);
    mlx.engine.close();
    mlx.engine.trim();
    const base_total = mlx.engine.poolTotal();
    mlx.engine.resetPoolPeak(.phase);

    try lendQsaHistoryToLatest(&cps_lend, &live, s);
    try testing.expectEqual(base_total, mlx.engine.poolHeldPeak(.phase));
    try testing.expectEqual(base_total, mlx.engine.poolTotal());
    try testing.expectEqual(mlx.engine.storeKey(qsaAccelConst(&live[0]).pooled_buf.array), mlx.engine.storeKey(cps_lend[0].layers[0].qsa_pooled));
    try testing.expectEqual(blocks, mlx.getShape(cps_lend[0].layers[0].qsa_pooled)[1]);

    // By contrast, `handoffQsaHistoryToLatest` still materializes when slack exceeds `QSA_HANDOFF_MAX_SLACK_ROWS`.
    var cps_handoff = [_]SSMCheckpoint{try captureSsmCheckpoint(testing.allocator, &live, pos, s)};
    defer cps_handoff[0].deinit(testing.allocator);
    try handoffQsaHistoryToLatest(&cps_handoff, &live, s);
    try testing.expect(mlx.engine.storeKey(qsaAccelConst(&live[0]).pooled_buf.array) != mlx.engine.storeKey(cps_handoff[0].layers[0].qsa_pooled));

    // `applyQsaHistoryAt(..., materialize=true)` slices to `keep` before copying so it never copies the full source bank twice.
    var dst = [_]SSMCacheEntry{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = 4 }};
    defer ssmFreeQsaState(&dst[0]);
    const keep: usize = 256; // 64 blocks out of 512
    const full_src_bytes: u64 = @intCast(blocks * hd * 2);
    mlx.engine.close();
    mlx.engine.trim();
    const before_apply = mlx.engine.poolTotal();
    mlx.engine.resetPoolPeak(.phase);
    try applyQsaHistoryAt(&dst, &cps_handoff[0], keep, s, true);
    const apply_peak = mlx.engine.poolHeldPeak(.phase) -| before_apply;
    try testing.expectEqual(@as(c_int, 64), mlx.getShape(dst[0].qsa_pooled)[1]);
    try testing.expect(apply_peak < full_src_bytes);
}

test "ssmFreeSpecCapture frees Qwen4 loop extra-pass GDN spec capture handles via AuxVTable" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    defer ssmFreeQsaState(&entry);

    const le = try ensureLoopLayerExtra(&entry, a, 2, null);
    try testing.expectEqual(@as(usize, 2), le.extra_ssm.len);

    // Populate both pass-0 and extra-pass spec capture handles.
    try mlx.check(mlx.mlx_ones(&entry.spec_state_seq, &[_]c_int{ 2, 1, 2, 2 }, 4, .float32, s));
    try mlx.check(mlx.mlx_ones(&entry.spec_conv_input, &[_]c_int{ 1, 3, 4 }, 3, .float32, s));
    for (le.extra_ssm) |*xe| {
        try mlx.check(mlx.mlx_ones(&xe.spec_state_seq, &[_]c_int{ 2, 1, 2, 2 }, 4, .float32, s));
        try mlx.check(mlx.mlx_ones(&xe.spec_conv_input, &[_]c_int{ 1, 3, 4 }, 3, .float32, s));
    }

    ssmFreeSpecCapture(&entry);

    try testing.expect(entry.spec_state_seq.ctx == null);
    try testing.expect(entry.spec_conv_input.ctx == null);
    for (le.extra_ssm) |*xe| {
        try testing.expect(xe.spec_state_seq.ctx == null);
        try testing.expect(xe.spec_conv_input.ctx == null);
        try testing.expect(!xe.spec_replay.held());
    }
    // Second call must stay idempotent.
    ssmFreeSpecCapture(&entry);
}

test "a PLE layer in the loop core keeps its conv window and round-trips the extra-pass GDN stacks" {
    // `aux_state` on a PLE layer is the dilated-conv window, so `attachLoopExtraToCheckpoint` used
    // to skip the layer and drop `le.extra_ssm` (zero-initialized GDN state after a prefix restore).
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const pos: usize = 10;

    // 1. `extra_cnt = 1` (T = 2) with stride-0 broadcast inputs + mixed bf16/f32 dtypes:
    //    `mlx_concatenate_axis` returns `arrays[0]` verbatim, so `packLoopGdnBlob` must materialize
    //    row-contiguous storage before copying bytes.
    {
        const extra_cnt: usize = 1;
        var live = [_]SSMCacheEntry{.{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true }};
        defer {
            ssmFreeSpecCapture(&live[0]);
            if (live[0].conv_state.ctx != null) _ = mlx.mlx_array_free(live[0].conv_state);
            if (live[0].ssm_state.ctx != null) _ = mlx.mlx_array_free(live[0].ssm_state);
            ssmFreeQsaState(&live[0]);
        }
        try mlx.check(mlx.mlx_ones(&live[0].conv_state, &[_]c_int{ 1, 3, 8 }, 3, .bfloat16, s));
        try mlx.check(mlx.mlx_ones(&live[0].ssm_state, &[_]c_int{ 1, 2, 4, 4 }, 4, .float32, s));
        const seven = try mlx.newFloat(7.0);
        defer _ = mlx.mlx_array_free(seven);
        try mlx.check(mlx.mlx_full(&live[0].aux_state, &[_]c_int{ 1, 9, 8 }, 3, seven, .float32, s));

        const le = try ensureLoopLayerExtra(&live[0], a, extra_cnt, null);
        le.extra_ssm[0].initialized = true;
        const cv_f32 = try mlx.newFloat(13.0);
        defer _ = mlx.mlx_array_free(cv_f32);
        var cv_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cv_bf16);
        try mlx.check(mlx.mlx_astype(&cv_bf16, cv_f32, .bfloat16, s));
        var c_bcast = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_broadcast_to(&c_bcast, cv_bf16, &[_]c_int{ 1, 3, 8 }, 3, s));
        le.extra_ssm[0].conv_state = c_bcast;
        const sv_f32 = try mlx.newFloat(107.0);
        defer _ = mlx.mlx_array_free(sv_f32);
        var s_bcast = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_broadcast_to(&s_bcast, sv_f32, &[_]c_int{ 1, 2, 4, 4 }, 4, s));
        le.extra_ssm[0].ssm_state = s_bcast;

        var cp = try captureSsmCheckpoint(a, &live, pos, s);
        defer cp.deinit(a);
        try attachLoopExtraToCheckpoint(&cp, &live, s);
        try testing.expect(isLoopGdnBlob(cp.layers[0].qsa_pooled));

        var dst = [_]SSMCacheEntry{.{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false }};
        defer {
            ssmFreeSpecCapture(&dst[0]);
            if (dst[0].conv_state.ctx != null) _ = mlx.mlx_array_free(dst[0].conv_state);
            if (dst[0].ssm_state.ctx != null) _ = mlx.mlx_array_free(dst[0].ssm_state);
            ssmFreeQsaState(&dst[0]);
        }
        try ssm_cache.ssmRestoreWith(&dst[0], &cp.layers[0], s, &ssm_hooks);
        const dst_le = try ensureLoopLayerExtra(&dst[0], a, extra_cnt, null);
        try unpackPendingLoopExtra(&dst[0], s);
        const xs = &dst_le.extra_ssm[0];
        try testing.expect(xs.initialized);
        try testing.expectEqualSlices(c_int, &[_]c_int{ 1, 3, 8 }, mlx.getShape(xs.conv_state));
        try testing.expectEqualSlices(c_int, &[_]c_int{ 1, 2, 4, 4 }, mlx.getShape(xs.ssm_state));
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(xs.conv_state));
        try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(xs.ssm_state));
        var c_out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c_out);
        try mlx.check(mlx.mlx_astype(&c_out, xs.conv_state, .float32, s));
        try mlx.check(mlx.mlx_array_eval(c_out));
        try mlx.check(mlx.mlx_array_eval(xs.ssm_state));
        const cd = mlx.mlx_array_data_float32(c_out).?;
        const sd = mlx.mlx_array_data_float32(xs.ssm_state).?;
        try testing.expectApproxEqAbs(@as(f32, 13.0), cd[0], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 13.0), cd[23], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 107.0), sd[0], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 107.0), sd[31], 1e-6);
    }

    // 2. `extra_cnt = 2` (T = 3) with mixed bf16/f32 dtypes, distinct per-element values,
    //    `dropQsaHistory` preservation, and re-attach idempotency.
    {
        const extra_cnt: usize = 2;
        var live = [_]SSMCacheEntry{.{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true }};
        defer {
            ssmFreeSpecCapture(&live[0]);
            if (live[0].conv_state.ctx != null) _ = mlx.mlx_array_free(live[0].conv_state);
            if (live[0].ssm_state.ctx != null) _ = mlx.mlx_array_free(live[0].ssm_state);
            ssmFreeQsaState(&live[0]);
        }
        try mlx.check(mlx.mlx_ones(&live[0].conv_state, &[_]c_int{ 1, 3, 8 }, 3, .bfloat16, s));
        try mlx.check(mlx.mlx_ones(&live[0].ssm_state, &[_]c_int{ 1, 2, 4, 4 }, 4, .float32, s));
        // The PLE dilated-conv window: `[1, (kernel-1)*ngram, hc*hidden]`.
        const seven = try mlx.newFloat(7.0);
        defer _ = mlx.mlx_array_free(seven);
        try mlx.check(mlx.mlx_full(&live[0].aux_state, &[_]c_int{ 1, 9, 8 }, 3, seven, .float32, s));
        const le = try ensureLoopLayerExtra(&live[0], a, extra_cnt, null);
        for (le.extra_ssm, 0..) |*xs, i| {
            xs.initialized = true;
            var c_vals: [24]f32 = undefined;
            for (&c_vals, 0..) |*v, idx| v.* = 11.0 + @as(f32, @floatFromInt(i * 100 + idx));
            const cf = try mlx.newData(&c_vals, &[_]c_int{ 1, 3, 8 }, .float32);
            defer _ = mlx.mlx_array_free(cf);
            var cb = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&cb, cf, .bfloat16, s));
            xs.conv_state = cb;
            var s_vals: [32]f32 = undefined;
            for (&s_vals, 0..) |*v, idx| v.* = 101.0 + @as(f32, @floatFromInt(i * 100 + idx));
            xs.ssm_state = try mlx.newData(&s_vals, &[_]c_int{ 1, 2, 4, 4 }, .float32);
        }

        var cps = [_]SSMCheckpoint{try captureSsmCheckpoint(a, &live, pos, s)};
        defer cps[0].deinit(a);
        try attachLoopExtraToCheckpoint(&cps[0], &live, s);

        // The window stays in `aux_state`; the packed stacks land in `qsa_pooled` and never read as QSA history.
        try testing.expect(cps[0].layers[0].aux_state.ctx != null);
        try testing.expectEqualSlices(c_int, &[_]c_int{ 1, 9, 8 }, mlx.getShape(cps[0].layers[0].aux_state));
        try testing.expect(isLoopGdnBlob(cps[0].layers[0].qsa_pooled));
        try testing.expect(!snapshotHasQsaHistory(&cps[0].layers[0]));
        try testing.expect(!checkpointHasQsaHistory(&cps[0]));

        // `dropQsaHistory` must preserve the PLE blob, and a second attach after mutating `live` must not overwrite it.
        dropQsaHistory(&cps[0]);
        try testing.expect(isLoopGdnBlob(cps[0].layers[0].qsa_pooled));
        const poison = try mlx.newFloat(250.0);
        defer _ = mlx.mlx_array_free(poison);
        var poison_conv = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_full(&poison_conv, &[_]c_int{ 1, 3, 8 }, 3, poison, .bfloat16, s));
        _ = mlx.mlx_array_free(le.extra_ssm[0].conv_state);
        le.extra_ssm[0].conv_state = poison_conv;
        try attachLoopExtraToCheckpoint(&cps[0], &live, s);

        var dst = [_]SSMCacheEntry{.{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false }};
        defer {
            ssmFreeSpecCapture(&dst[0]);
            if (dst[0].conv_state.ctx != null) _ = mlx.mlx_array_free(dst[0].conv_state);
            if (dst[0].ssm_state.ctx != null) _ = mlx.mlx_array_free(dst[0].ssm_state);
            ssmFreeQsaState(&dst[0]);
        }
        try ssm_cache.ssmRestoreWith(&dst[0], &cps[0].layers[0], s, &ssm_hooks);
        // The blob is stashed for `unpackPendingLoopExtra`, never left as a live pooled bank.
        try testing.expect(dst[0].qsa_pooled.ctx == null);
        try testing.expect(dst[0].aux_state.ctx != null);
        try testing.expectEqualSlices(c_int, &[_]c_int{ 1, 9, 8 }, mlx.getShape(dst[0].aux_state));
        const dst_le = try ensureLoopLayerExtra(&dst[0], a, extra_cnt, null);
        try unpackPendingLoopExtra(&dst[0], s);
        for (dst_le.extra_ssm, 0..) |*xs, i| {
            try testing.expect(xs.initialized);
            try testing.expectEqualSlices(c_int, &[_]c_int{ 1, 3, 8 }, mlx.getShape(xs.conv_state));
            try testing.expectEqualSlices(c_int, &[_]c_int{ 1, 2, 4, 4 }, mlx.getShape(xs.ssm_state));
            try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(xs.conv_state));
            try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(xs.ssm_state));
            var c_out = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_out);
            try mlx.check(mlx.mlx_astype(&c_out, xs.conv_state, .float32, s));
            try mlx.check(mlx.mlx_array_eval(c_out));
            try mlx.check(mlx.mlx_array_eval(xs.ssm_state));
            const cd = mlx.mlx_array_data_float32(c_out).?;
            const sd = mlx.mlx_array_data_float32(xs.ssm_state).?;
            try testing.expectApproxEqAbs(11.0 + @as(f32, @floatFromInt(i * 100)), cd[0], 1e-6);
            try testing.expectApproxEqAbs(11.0 + @as(f32, @floatFromInt(i * 100 + 23)), cd[23], 1e-6);
            try testing.expectApproxEqAbs(101.0 + @as(f32, @floatFromInt(i * 100)), sd[0], 1e-6);
            try testing.expectApproxEqAbs(101.0 + @as(f32, @floatFromInt(i * 100 + 31)), sd[31], 1e-6);
        }
        // The PLE window survived the restore untouched.
        try mlx.check(mlx.mlx_array_eval(dst[0].aux_state));
        const wd = mlx.mlx_array_data_float32(dst[0].aux_state).?;
        try testing.expectApproxEqAbs(@as(f32, 7.0), wd[0], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 7.0), wd[71], 1e-6);
    }

    // 3. Partial extra_ssm (pass 0 populated, pass 1 null) skips cleanly without error.
    {
        var live = [_]SSMCacheEntry{.{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true }};
        defer {
            ssmFreeSpecCapture(&live[0]);
            if (live[0].conv_state.ctx != null) _ = mlx.mlx_array_free(live[0].conv_state);
            if (live[0].ssm_state.ctx != null) _ = mlx.mlx_array_free(live[0].ssm_state);
            ssmFreeQsaState(&live[0]);
        }
        try mlx.check(mlx.mlx_ones(&live[0].conv_state, &[_]c_int{ 1, 3, 8 }, 3, .float32, s));
        try mlx.check(mlx.mlx_ones(&live[0].ssm_state, &[_]c_int{ 1, 2, 4, 4 }, 4, .float32, s));
        try mlx.check(mlx.mlx_ones(&live[0].aux_state, &[_]c_int{ 1, 9, 8 }, 3, .float32, s));
        const le = try ensureLoopLayerExtra(&live[0], a, 2, null);
        le.extra_ssm[0].initialized = true;
        var c0 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&c0, &[_]c_int{ 1, 3, 8 }, 3, .float32, s));
        le.extra_ssm[0].conv_state = c0;
        var s0 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&s0, &[_]c_int{ 1, 2, 4, 4 }, 4, .float32, s));
        le.extra_ssm[0].ssm_state = s0;

        var cp = try captureSsmCheckpoint(a, &live, pos, s);
        defer cp.deinit(a);
        try attachLoopExtraToCheckpoint(&cp, &live, s);
        try testing.expect(cp.layers[0].qsa_pooled.ctx == null);
    }
}

test "unpackLoopGdnBlob rejects corrupt headers without trapping" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    defer ssmFreeQsaState(&entry);
    const le = try ensureLoopLayerExtra(&entry, a, 1, null);

    // Valid baseline: e_cnt=1, csh=[1,2,2] bf16 (8B), ssh=[1,1,2,2] f32 (16B) => 48 + 24 = 72 bytes.
    var valid: [LOOP_GDN_BLOB_HDR + 24]u8 = @splat(0);
    std.mem.writeInt(u32, valid[0..4], LOOP_GDN_BLOB_MAGIC, .little);
    std.mem.writeInt(u32, valid[4..8], 1, .little);
    std.mem.writeInt(u32, valid[8..12], 1, .little);
    std.mem.writeInt(u32, valid[12..16], 2, .little);
    std.mem.writeInt(u32, valid[16..20], 2, .little);
    std.mem.writeInt(u32, valid[20..24], 0, .little); // bfloat16
    std.mem.writeInt(u32, valid[24..28], 1, .little);
    std.mem.writeInt(u32, valid[28..32], 1, .little);
    std.mem.writeInt(u32, valid[32..36], 2, .little);
    std.mem.writeInt(u32, valid[36..40], 2, .little);
    std.mem.writeInt(u32, valid[40..44], 1, .little); // float32

    const checkReject = struct {
        fn run(le_in: *LoopLayerExtra, bytes: []const u8, st: mlx.mlx_stream) !void {
            const arr = try mlx.newData(bytes.ptr, &[_]c_int{@intCast(bytes.len)}, .uint8);
            defer _ = mlx.mlx_array_free(arr);
            try expectError(error.MlxError, unpackLoopGdnBlob(le_in, arr, st));
        }
    }.run;

    // Truncated below header size.
    try checkReject(le, valid[0 .. LOOP_GDN_BLOB_HDR - 4], s);

    // Single-field corruptions: wrong magic, e_cnt=0, e_cnt mismatch, bit-31 dims, zero dims, bad dtypes, axis-0 mismatch, size mismatch.
    const mutations = [_]struct { off: usize, val: u32 }{
        .{ .off = 0, .val = 0xDEADBEEF },
        .{ .off = 4, .val = 0 },
        .{ .off = 4, .val = 2 },
        .{ .off = 8, .val = 2 },
        .{ .off = 12, .val = 0x8000_0001 },
        .{ .off = 16, .val = 0 },
        .{ .off = 20, .val = 2 },
        .{ .off = 24, .val = 2 },
        .{ .off = 28, .val = 0x8000_0001 },
        .{ .off = 36, .val = 0 },
        .{ .off = 40, .val = 2 },
        .{ .off = 12, .val = 3 },
    };
    for (mutations) |m| {
        var bad = valid;
        std.mem.writeInt(u32, bad[m.off..][0..4], m.val, .little);
        try checkReject(le, &bad, s);
    }

    // `c_bytes + s_bytes` usize overflow (each product fits in u64: 2^62 + 3*2^62 == 2^64).
    {
        var ovf = valid;
        std.mem.writeInt(u32, ovf[12..16], 0x4000_0000, .little);
        std.mem.writeInt(u32, ovf[16..20], 0x4000_0000, .little);
        std.mem.writeInt(u32, ovf[20..24], 1, .little); // f32 -> 2^62 bytes
        std.mem.writeInt(u32, ovf[28..32], 0x4000_0000, .little);
        std.mem.writeInt(u32, ovf[32..36], 0x4000_0000, .little);
        std.mem.writeInt(u32, ovf[36..40], 3, .little); // f32 -> 3*2^62 bytes
        std.mem.writeInt(u32, ovf[40..44], 1, .little);
        try checkReject(le, &ovf, s);
    }

    // Control: unmutated baseline unpacks cleanly with exact per-pass shapes.
    const good = try mlx.newData(&valid, &[_]c_int{@intCast(valid.len)}, .uint8);
    defer _ = mlx.mlx_array_free(good);
    try unpackLoopGdnBlob(le, good, s);
    try testing.expect(le.extra_ssm[0].initialized);
    try testing.expectEqualSlices(c_int, &[_]c_int{ 1, 2, 2 }, mlx.getShape(le.extra_ssm[0].conv_state));
    try testing.expectEqualSlices(c_int, &[_]c_int{ 1, 1, 2, 2 }, mlx.getShape(le.extra_ssm[0].ssm_state));
}

test "ensureLoopLayerExtra OOM leaves extra_kv null (no double-free) and frees pending handles on resize failure" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    // 1. OOM when replacing mismatched extra_kv must null le.extra_kv before initWithConfig so teardown never double-frees.
    {
        var fa = testing.FailingAllocator.init(a, .{ .fail_index = std.math.maxInt(usize) });
        const alloc = fa.allocator();
        var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
        defer ssmFreeQsaState(&entry);

        const cfg_a: trunk_mod.KVQuantConfig = .dense;
        const cfg_b: trunk_mod.KVQuantConfig = .{ .scheme = .affine, .bits = 4, .group_size = 64 };
        const le = try ensureLoopLayerExtra(&entry, alloc, 2, cfg_a);
        try testing.expect(le.extra_kv != null);

        // Fail the next allocation inside KVCache.initWithConfig.
        fa.fail_index = fa.alloc_index;
        try expectError(error.OutOfMemory, ensureLoopLayerExtra(&entry, alloc, 2, cfg_b));
        try testing.expect(le.extra_kv == null);
    }

    // 2. OOM when resizing LoopLayerExtra must free moved pending_a/pending_b handles via errdefer.
    {
        var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
        defer ssmFreeQsaState(&entry);

        const le = try ensureLoopLayerExtra(&entry, a, 1, null);
        try mlx.check(mlx.mlx_ones(&le.pending_a, &[_]c_int{ 2, 4 }, 2, .float32, s));
        try mlx.check(mlx.mlx_ones(&le.pending_b, &[_]c_int{ 2, 4 }, 2, .float32, s));

        try expectError(error.OutOfMemory, ensureLoopLayerExtra(&entry, testing.failing_allocator, 2, null));
        try testing.expect(loopExtraOf(&entry) == null);
    }
}

test "deephunt: unpackPendingLoopExtra rejects loop pass-count mismatch and asymmetric extra-KV shapes/dtypes" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    // 1. Dense BF16 extra-pass QSA KV with E=2 unpacked into E=1 slot must return an error, not silently succeed.
    {
        var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
        defer ssmFreeQsaState(&entry);
        const le = try ensureLoopLayerExtra(&entry, a, 1, .dense);
        try mlx.check(mlx.mlx_ones(&le.pending_a, &[_]c_int{ 2, 2, 8, 16 }, 4, .bfloat16, s));
        try mlx.check(mlx.mlx_ones(&le.pending_b, &[_]c_int{ 2, 2, 8, 16 }, 4, .bfloat16, s));
        le.pending_is_qsa = true;
        try expectError(error.MlxError, unpackPendingLoopExtra(&entry, s));
        try testing.expect(!le.extra_kv.?.entries[0].initialized);
    }

    // 2. Dense BF16 extra-pass QSA KV with mismatched K/V shapes (`vsh[0] != ksh[0]` or `vsh[2] != ksh[2]`) must error.
    {
        var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
        defer ssmFreeQsaState(&entry);
        const le = try ensureLoopLayerExtra(&entry, a, 2, .dense);
        try mlx.check(mlx.mlx_ones(&le.pending_a, &[_]c_int{ 2, 2, 8, 16 }, 4, .bfloat16, s));
        try mlx.check(mlx.mlx_ones(&le.pending_b, &[_]c_int{ 1, 2, 8, 16 }, 4, .bfloat16, s));
        le.pending_is_qsa = true;
        try expectError(error.MlxError, unpackPendingLoopExtra(&entry, s));
    }

    // 3. Core GDN stacked extra-pass state with E=2 unpacked into E=1 slot must return an error, not silently succeed.
    {
        var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
        defer ssmFreeQsaState(&entry);
        const le = try ensureLoopLayerExtra(&entry, a, 1, null);
        try mlx.check(mlx.mlx_ones(&le.pending_a, &[_]c_int{ 2, 3, 8 }, 3, .bfloat16, s));
        try mlx.check(mlx.mlx_ones(&le.pending_b, &[_]c_int{ 2, 2, 4, 4 }, 4, .float32, s));
        le.pending_is_qsa = false;
        try expectError(error.MlxError, unpackPendingLoopExtra(&entry, s));
        try testing.expect(!le.extra_ssm[0].initialized);
    }

    // 4. Asymmetric dtypes (`k_arr` 1D uint8 vs `v_arr` 4D bf16, and 4D f32 vs 4D bf16) must fail cleanly.
    {
        var k_u8 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_u8);
        try mlx.check(mlx.mlx_zeros(&k_u8, &[_]c_int{32}, 1, .uint8, s));
        var v_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_bf);
        try mlx.check(mlx.mlx_ones(&v_bf, &[_]c_int{ 1, 2, 8, 16 }, 4, .bfloat16, s));
        try expectError(error.MlxError, sliceExtraKvToPos(a, k_u8, v_bf, 4, s));
        try expectError(error.MlxError, splitExtraKvForDisk(a, k_u8, v_bf, s));

        var k_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_f32);
        try mlx.check(mlx.mlx_ones(&k_f32, &[_]c_int{ 1, 2, 8, 16 }, 4, .float32, s));
        try expectError(error.MlxError, sliceExtraKvToPos(a, k_f32, v_bf, 4, s));
        try expectError(error.MlxError, splitExtraKvForDisk(a, k_f32, v_bf, s));

        var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
        defer ssmFreeQsaState(&entry);
        const le = try ensureLoopLayerExtra(&entry, a, 1, .dense);
        try mlx.check(mlx.mlx_ones(&le.pending_a, &[_]c_int{ 1, 2, 8, 16 }, 4, .float32, s));
        try mlx.check(mlx.mlx_ones(&le.pending_b, &[_]c_int{ 1, 2, 8, 16 }, 4, .bfloat16, s));
        le.pending_is_qsa = true;
        try expectError(error.MlxError, unpackPendingLoopExtra(&entry, s));
    }
}

/// Builds a packed loop extra-pass QSA K/V blob (`LOOP_QKV_MAGIC` header + `e_cnt` passes of
/// `[q | scales | biases]`) whose bytes depend only on `(seed, section, e, h, t, byte_idx)`, so
/// slicing `src_pos -> dst_pos` via `sliceExtraKvToPos` matches a fresh `dst_pos` blob byte-for-byte.
fn qsaLoopKvBlobForTest(a: std.mem.Allocator, e_cnt: usize, kv_h: usize, pos: usize, hd_q: usize, ng: usize, seed: u8) !mlx.mlx_array {
    const q_tok = hd_q * 4;
    const sb_tok = ng * 2;
    const q_head = pos * q_tok;
    const sb_head = pos * sb_tok;
    const q_bytes = kv_h * q_head;
    const sb_bytes = kv_h * sb_head;
    const per_pass = q_bytes + 2 * sb_bytes;
    const total = LOOP_QKV_HDR_BYTES + e_cnt * per_pass;
    const buf = try a.alloc(u8, total);
    defer a.free(buf);
    @memset(buf, 0);
    const hdr = [_]u32{ LOOP_QKV_MAGIC, @intCast(e_cnt), @intCast(kv_h), @intCast(pos), @intCast(hd_q), @intCast(ng) };
    for (hdr, 0..) |hv, i| std.mem.writeInt(u32, buf[i * 4 ..][0..4], hv, .little);
    for (0..e_cnt) |e| {
        const base = LOOP_QKV_HDR_BYTES + e * per_pass;
        for (0..kv_h) |h| {
            for (0..pos) |tok| {
                const tag: u8 = @truncate(e * 31 + h * 17 + tok * 7);
                const q_off = base + h * q_head + tok * q_tok;
                for (0..q_tok) |j| buf[q_off + j] = seed +% tag +% @as(u8, @truncate(j));
                const s_off = base + q_bytes + h * sb_head + tok * sb_tok;
                for (0..sb_tok) |j| buf[s_off + j] = seed +% 0x40 +% tag +% @as(u8, @truncate(j));
                const b_off = base + q_bytes + sb_bytes + h * sb_head + tok * sb_tok;
                for (0..sb_tok) |j| buf[b_off + j] = seed +% 0x80 +% tag +% @as(u8, @truncate(j));
            }
        }
    }
    const total_ci: c_int = @intCast(total);
    return mlx.newData(buf.ptr, &.{total_ci}, .uint8);
}

test "keepOnlyLatestQsaHistory frees loop extra-pass QSA KV on older checkpoints and keeps GDN state" {
    try mlx.requireGpu();
    const t = std.testing;
    const a = t.allocator;
    const s = mlx.gpuStream();
    const e_cnt: usize = 1;
    const kv_h: usize = 2;
    const old_pos: usize = 16;
    const new_pos: usize = 32;
    const hd_q: usize = 8;
    const ng: usize = 1;
    const old_payload = kv_h * old_pos * hd_q * 4 + 2 * kv_h * old_pos * ng * 2;
    const old_blob_bytes: u64 = @intCast(LOOP_QKV_HDR_BYTES + e_cnt * old_payload);

    // Both checkpoints share the same 2-layer layout:
    //   layer 0 = loop core GDN (`initialized = true`, 3D extra conv in `aux_state`, 4D extra ssm in `qsa_pooled`)
    //   layer 1 = loop core QSA (`initialized = false`, packed extra-pass K/V in `conv_state`/`ssm_state`)
    var cps = [_]SSMCheckpoint{
        .{ .pos = old_pos, .layers = try a.alloc(SSMCacheEntrySnapshot, 2) },
        .{ .pos = new_pos, .layers = try a.alloc(SSMCacheEntrySnapshot, 2) },
    };
    for (&cps) |*cp| {
        cp.layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = 4 };
        cp.layers[1] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = @intCast(cp.pos) };
    }
    defer {
        cps[0].deinit(a);
        cps[1].deinit(a);
    }

    for (&cps) |*cp| {
        cp.layers[0].conv_state = mlx.mlx_array_new();
        cp.layers[0].ssm_state = mlx.mlx_array_new();
        cp.layers[0].aux_state = mlx.mlx_array_new();
        cp.layers[0].qsa_pooled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&cp.layers[0].conv_state, &[_]c_int{ 1, 3, 8 }, 3, .bfloat16, s));
        try mlx.check(mlx.mlx_ones(&cp.layers[0].ssm_state, &[_]c_int{ 1, 2, 4, 4 }, 4, .bfloat16, s));
        try mlx.check(mlx.mlx_ones(&cp.layers[0].aux_state, &[_]c_int{ 1, 3, 8 }, 3, .bfloat16, s));
        try mlx.check(mlx.mlx_ones(&cp.layers[0].qsa_pooled, &[_]c_int{ 1, 2, 4, 4 }, 4, .bfloat16, s));
    }
    cps[0].layers[1].conv_state = try qsaLoopKvBlobForTest(a, e_cnt, kv_h, old_pos, hd_q, ng, 7);
    cps[0].layers[1].ssm_state = try qsaLoopKvBlobForTest(a, e_cnt, kv_h, old_pos, hd_q, ng, 13);
    cps[1].layers[1].conv_state = try qsaLoopKvBlobForTest(a, e_cnt, kv_h, new_pos, hd_q, ng, 7);
    cps[1].layers[1].ssm_state = try qsaLoopKvBlobForTest(a, e_cnt, kv_h, new_pos, hd_q, ng, 13);
    cps[1].layers[1].qsa_pooled = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&cps[1].layers[1].qsa_pooled, &[_]c_int{ 2, 8, 8 }, 3, .bfloat16, s));

    try t.expect(snapshotHasLoopExtraKv(&cps[0].layers[1]));
    try t.expect(snapshotHasLoopExtraKv(&cps[1].layers[1]));
    try t.expect(checkpointHasQsaPooled(&cps[1]));

    const before = ssmCheckpointBytes(&cps[0]);
    keepOnlyLatestQsaHistory(&cps);
    // Exactly the packed loop extra-pass QSA KV went away on `cps[0]`, nothing else.
    try t.expectEqual(before - 2 * old_blob_bytes, ssmCheckpointBytes(&cps[0]));
    try t.expect(cps[0].layers[1].conv_state.ctx == null);
    try t.expect(cps[0].layers[1].ssm_state.ctx == null);
    try t.expect(!snapshotHasLoopExtraKv(&cps[0].layers[1]));
    try t.expectEqual(@as(c_int, @intCast(old_pos)), cps[0].layers[1].qsa_rows);
    // The fixed GDN state (including 4D extra-pass ssm in `qsa_pooled`) of layer 0 survives untouched.
    try t.expect(cps[0].layers[0].conv_state.ctx != null);
    try t.expect(cps[0].layers[0].ssm_state.ctx != null);
    try t.expect(cps[0].layers[0].aux_state.ctx != null);
    try t.expect(cps[0].layers[0].qsa_pooled.ctx != null);
    // The newest checkpoint keeps both its pooled bank and its loop extra-pass QSA KV.
    try t.expect(checkpointHasQsaPooled(&cps[1]));
    try t.expect(snapshotHasLoopExtraKv(&cps[1].layers[1]));
    // Exact byte prediction for slicing `cps[1]` back onto thinned `cps[0]`.
    try t.expectEqual(2 * old_blob_bytes, slicedLoopExtraKvBytes(&cps[1].layers[1], new_pos, old_pos));
}

test "keepOnlyLatestQsaHistory preserves loop extra-pass KV when no pooled bank exists or on a bank-less tail" {
    try mlx.requireGpu();
    const t = std.testing;
    const a = t.allocator;
    const s = mlx.gpuStream();

    // 1. Non-QSA looped model (no `qsa_pooled` on any checkpoint): neither checkpoint may lose its loop KV.
    {
        var cps = [_]SSMCheckpoint{
            .{ .pos = 16, .layers = try a.alloc(SSMCacheEntrySnapshot, 1) },
            .{ .pos = 32, .layers = try a.alloc(SSMCacheEntrySnapshot, 1) },
        };
        cps[0].layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = 16 };
        cps[1].layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = 32 };
        defer {
            cps[0].deinit(a);
            cps[1].deinit(a);
        }
        cps[0].layers[0].conv_state = try qsaLoopKvBlobForTest(a, 1, 1, 16, 8, 1, 5);
        cps[0].layers[0].ssm_state = try qsaLoopKvBlobForTest(a, 1, 1, 16, 8, 1, 9);
        cps[1].layers[0].conv_state = try qsaLoopKvBlobForTest(a, 1, 1, 32, 8, 1, 5);
        cps[1].layers[0].ssm_state = try qsaLoopKvBlobForTest(a, 1, 1, 32, 8, 1, 9);
        keepOnlyLatestQsaHistory(&cps);
        try t.expect(snapshotHasLoopExtraKv(&cps[0].layers[0]));
        try t.expect(snapshotHasLoopExtraKv(&cps[1].layers[0]));
    }

    // 2. Bank-less tail (`cps[0]` has pooled + loop KV, newer `cps[1]` has only loop KV):
    //    `cps[1]` (`pos = 32 > 16`) must NEVER be thinned because `cps[0]` cannot slice up to 32.
    {
        var cps = [_]SSMCheckpoint{
            .{ .pos = 16, .layers = try a.alloc(SSMCacheEntrySnapshot, 1) },
            .{ .pos = 32, .layers = try a.alloc(SSMCacheEntrySnapshot, 1) },
        };
        cps[0].layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = 16 };
        cps[1].layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = 32 };
        defer {
            cps[0].deinit(a);
            cps[1].deinit(a);
        }
        cps[0].layers[0].conv_state = try qsaLoopKvBlobForTest(a, 1, 1, 16, 8, 1, 5);
        cps[0].layers[0].ssm_state = try qsaLoopKvBlobForTest(a, 1, 1, 16, 8, 1, 9);
        cps[0].layers[0].qsa_pooled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&cps[0].layers[0].qsa_pooled, &[_]c_int{ 2, 4, 8 }, 3, .bfloat16, s));
        cps[1].layers[0].conv_state = try qsaLoopKvBlobForTest(a, 1, 1, 32, 8, 1, 5);
        cps[1].layers[0].ssm_state = try qsaLoopKvBlobForTest(a, 1, 1, 32, 8, 1, 9);
        keepOnlyLatestQsaHistory(&cps);
        try t.expect(snapshotHasLoopExtraKv(&cps[0].layers[0]));
        try t.expect(snapshotHasLoopExtraKv(&cps[1].layers[0]));
    }
}

test "keepOnlyLatestQsaHistory leaves non-loop checkpoints 100% untouched" {
    try mlx.requireGpu();
    const t = std.testing;
    const a = t.allocator;
    const s = mlx.gpuStream();
    var cps = [_]SSMCheckpoint{
        .{ .pos = 16, .layers = try a.alloc(SSMCacheEntrySnapshot, 2) },
        .{ .pos = 32, .layers = try a.alloc(SSMCacheEntrySnapshot, 2) },
    };
    for (&cps) |*cp| {
        cp.layers[0] = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true, .qsa_ratio = 4 };
        cp.layers[1] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = @intCast(cp.pos) };
    }
    defer {
        cps[0].deinit(a);
        cps[1].deinit(a);
    }
    for (&cps) |*cp| {
        try mlx.check(mlx.mlx_ones(&cp.layers[0].conv_state, &[_]c_int{ 1, 2, 8 }, 3, .bfloat16, s));
        try mlx.check(mlx.mlx_ones(&cp.layers[0].ssm_state, &[_]c_int{ 1, 2, 4, 4 }, 4, .bfloat16, s));
        cp.layers[0].aux_state = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&cp.layers[0].aux_state, &[_]c_int{ 1, 4, 8 }, 3, .bfloat16, s));
    }
    cps[1].layers[1].qsa_pooled = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&cps[1].layers[1].qsa_pooled, &[_]c_int{ 1, 8, 8 }, 3, .bfloat16, s));

    const c0 = cps[0].layers[0].conv_state.ctx;
    const s0 = cps[0].layers[0].ssm_state.ctx;
    const a0 = cps[0].layers[0].aux_state.ctx;
    const before = ssmCheckpointBytes(&cps[0]);
    keepOnlyLatestQsaHistory(&cps);
    try t.expectEqual(before, ssmCheckpointBytes(&cps[0]));
    try t.expectEqual(c0, cps[0].layers[0].conv_state.ctx);
    try t.expectEqual(s0, cps[0].layers[0].ssm_state.ctx);
    try t.expectEqual(a0, cps[0].layers[0].aux_state.ctx);
}

test "sliceQsaHistoryOntoCheckpoint slices loop extra-pass QSA KV onto the older checkpoint" {
    try mlx.requireGpu();
    const t = std.testing;
    const a = t.allocator;
    const s = mlx.gpuStream();
    const e_cnt: usize = 2;
    const kv_h: usize = 2;
    const src_pos: usize = 32;
    const dst_pos: usize = 16;
    const hd_q: usize = 8;
    const ng: usize = 1;

    var src_layers = try a.alloc(SSMCacheEntrySnapshot, 1);
    src_layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = @intCast(src_pos) };
    src_layers[0].conv_state = try qsaLoopKvBlobForTest(a, e_cnt, kv_h, src_pos, hd_q, ng, 11);
    src_layers[0].ssm_state = try qsaLoopKvBlobForTest(a, e_cnt, kv_h, src_pos, hd_q, ng, 29);
    var src: SSMCheckpoint = .{ .pos = src_pos, .layers = src_layers };
    defer src.deinit(a);

    var dst_layers = try a.alloc(SSMCacheEntrySnapshot, 1);
    dst_layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = 0 };
    var dst: SSMCheckpoint = .{ .pos = dst_pos, .layers = dst_layers };
    defer dst.deinit(a);

    try sliceQsaHistoryOntoCheckpoint(&dst, &src, dst_pos, s);

    try t.expect(snapshotHasLoopExtraKv(&dst.layers[0]));
    try t.expectEqual(@as(c_int, @intCast(dst_pos)), dst.layers[0].qsa_rows);
    try t.expectEqual(slicedLoopExtraKvBytes(&src.layers[0], src_pos, dst_pos), ssmCheckpointBytes(&dst));
    // Byte-for-byte prefix across all passes, heads, q/scales/biases (0 ULP), with distinct K/V seeds.
    try mlx.check(mlx.mlx_array_eval(dst.layers[0].conv_state));
    try mlx.check(mlx.mlx_array_eval(dst.layers[0].ssm_state));
    const want_k = try qsaLoopKvBlobForTest(a, e_cnt, kv_h, dst_pos, hd_q, ng, 11);
    defer _ = mlx.mlx_array_free(want_k);
    const want_v = try qsaLoopKvBlobForTest(a, e_cnt, kv_h, dst_pos, hd_q, ng, 29);
    defer _ = mlx.mlx_array_free(want_v);
    try mlx.check(mlx.mlx_array_eval(want_k));
    try mlx.check(mlx.mlx_array_eval(want_v));
    const got_k = mlx.mlx_array_data_uint8(dst.layers[0].conv_state).?;
    const exp_k = mlx.mlx_array_data_uint8(want_k).?;
    try t.expectEqual(mlx.mlx_array_size(want_k), mlx.mlx_array_size(dst.layers[0].conv_state));
    try t.expectEqualSlices(u8, exp_k[0..mlx.mlx_array_size(want_k)], got_k[0..mlx.mlx_array_size(want_k)]);
    const got_v = mlx.mlx_array_data_uint8(dst.layers[0].ssm_state).?;
    const exp_v = mlx.mlx_array_data_uint8(want_v).?;
    try t.expectEqual(mlx.mlx_array_size(want_v), mlx.mlx_array_size(dst.layers[0].ssm_state));
    try t.expectEqualSlices(u8, exp_v[0..mlx.mlx_array_size(want_v)], got_v[0..mlx.mlx_array_size(want_v)]);

    // Slicing to pos == 0 clears loop extra-pass KV cleanly.
    try sliceQsaHistoryOntoCheckpoint(&dst, &src, 0, s);
    try t.expect(dst.layers[0].conv_state.ctx == null);
    try t.expect(dst.layers[0].ssm_state.ctx == null);
    try t.expectEqual(@as(c_int, 0), dst.layers[0].qsa_rows);
}

test "sliceQsaHistoryOntoCheckpoint refuses a loop slice past the source's rows and rolls back earlier layers" {
    try mlx.requireGpu();
    const t = std.testing;
    const a = t.allocator;
    const s = mlx.gpuStream();
    var src_layers = try a.alloc(SSMCacheEntrySnapshot, 2);
    src_layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = 32 };
    src_layers[1] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = 16 };
    src_layers[0].conv_state = try qsaLoopKvBlobForTest(a, 1, 1, 32, 8, 1, 3);
    src_layers[0].ssm_state = try qsaLoopKvBlobForTest(a, 1, 1, 32, 8, 1, 5);
    src_layers[1].conv_state = try qsaLoopKvBlobForTest(a, 1, 1, 16, 8, 1, 7);
    src_layers[1].ssm_state = try qsaLoopKvBlobForTest(a, 1, 1, 16, 8, 1, 9);
    var src: SSMCheckpoint = .{ .pos = 32, .layers = src_layers };
    defer src.deinit(a);
    var dst_layers = try a.alloc(SSMCacheEntrySnapshot, 2);
    dst_layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = 0 };
    dst_layers[1] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = 0 };
    var dst: SSMCheckpoint = .{ .pos = 24, .layers = dst_layers };
    defer dst.deinit(a);
    try expectError(error.QsaHistoryGap, sliceQsaHistoryOntoCheckpoint(&dst, &src, 24, s));
    // Layer 0 succeeded before layer 1 failed; rollback must leave layer 0 untouched.
    try t.expect(dst.layers[0].conv_state.ctx == null);
    try t.expect(dst.layers[0].ssm_state.ctx == null);
    try t.expectEqual(@as(c_int, 0), dst.layers[0].qsa_rows);
    try t.expect(dst.layers[1].conv_state.ctx == null);
    try t.expect(dst.layers[1].ssm_state.ctx == null);
}

test "sliceQsaHistoryOntoCheckpoint preserves dst pre-existing aux_state leftover and metadata on error" {
    try mlx.requireGpu();
    const t = std.testing;
    const a = t.allocator;
    const s = mlx.gpuStream();

    // Layer 0 has a QSA pooled bank on `src` (pos=32) and a pre-existing 1-row raw leftover on `dst` (pos=25, 25%4=1).
    // Layer 1 has loop extra-pass QSA KV with `qsa_rows=16 < 25` so pass 2 fails with `error.QsaHistoryGap`.
    var src_layers = try a.alloc(SSMCacheEntrySnapshot, 2);
    src_layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = 32 };
    src_layers[1] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = 16 };
    src_layers[0].qsa_pooled = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&src_layers[0].qsa_pooled, &[_]c_int{ 1, 8, 4 }, 3, .bfloat16, s));
    src_layers[1].conv_state = try qsaLoopKvBlobForTest(a, 1, 1, 16, 8, 1, 7);
    src_layers[1].ssm_state = try qsaLoopKvBlobForTest(a, 1, 1, 16, 8, 1, 9);
    var src: SSMCheckpoint = .{ .pos = 32, .layers = src_layers };
    defer src.deinit(a);

    var dst_layers = try a.alloc(SSMCacheEntrySnapshot, 2);
    dst_layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = 25 };
    dst_layers[1] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = 25 };
    dst_layers[0].aux_state = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&dst_layers[0].aux_state, &[_]c_int{ 1, 1, 4 }, 3, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(dst_layers[0].aux_state));
    const orig_aux_ctx = dst_layers[0].aux_state.ctx;
    var dst: SSMCheckpoint = .{ .pos = 25, .layers = dst_layers };
    defer dst.deinit(a);

    try expectError(error.QsaHistoryGap, sliceQsaHistoryOntoCheckpoint(&dst, &src, 25, s));
    // Strong exception safety: `dst` must keep its original `aux_state` handle and metadata intact,
    // and must NOT retain any partially sliced `qsa_pooled` from pass 1.
    try t.expectEqual(orig_aux_ctx, dst.layers[0].aux_state.ctx);
    try t.expect(dst.layers[0].qsa_pooled.ctx == null);
    try t.expectEqual(@as(c_int, 25), dst.layers[0].qsa_rows);
    try t.expectEqual(@as(c_int, 4), dst.layers[0].qsa_ratio);
}

test "rollbackQsaAux fallback clears stale score_bank/pooled_buf, updates pooled_blocks, and rejects ring-leftover underflow" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();

    // Case 1: aux_state == null (block-aligned entry) rolling back to an earlier block boundary.
    // Must clear stale score_bank / score_blocks / pooled_buf and update pooled_blocks to match truncated qsa_pooled.
    {
        var e: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_hist_rows = 12 };
        defer ssmFreeQsaState(&e);
        var pbuf = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&pbuf, &[_]c_int{ 1, 4, 8 }, 3, .bfloat16, s));
        qsaAccel(&e).pooled_buf = mlx_pages.InPlace.adopt(pbuf, .paged);
        e.qsa_pooled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&e.qsa_pooled, qsaAccel(&e).pooled_buf.array, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 3, 8 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        qsaAccel(&e).pooled_blocks = 3;
        var sbuf = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&sbuf, &[_]c_int{ 1, 1, 8, 3 }, 4, .float32, s));
        qsaAccel(&e).score_bank = sbuf;
        qsaAccel(&e).score_blocks = 3;

        // verify_len = 5, accepted = 0 -> keep = 12 - 5 + 1 = 8 (block-aligned: 2 blocks).
        try rollbackQsaAux(&e, 0, 5, s);
        try t.expectEqual(@as(c_int, 8), e.qsa_hist_rows);
        try t.expect(e.qsa_pooled.ctx != null);
        try t.expectEqual(@as(c_int, 2), mlx.getShape(e.qsa_pooled)[1]);
        try t.expect(qsaAccelConst(&e).score_bank.ctx == null);
        try t.expectEqual(@as(c_int, 0), qsaAccelConst(&e).score_blocks);
        try t.expect(qsaAccelConst(&e).pooled_buf.array.ctx == null);
        try t.expectEqual(@as(c_int, 2), qsaAccelConst(&e).pooled_blocks);
    }

    // Case 2: aux_state == null rolling back to non-block-aligned keep=6 must fail with QsaRollbackBeyondRing.
    {
        var e: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_hist_rows = 8 };
        defer ssmFreeQsaState(&e);
        e.qsa_pooled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&e.qsa_pooled, &[_]c_int{ 1, 2, 8 }, 3, .bfloat16, s));
        try expectError(error.QsaRollbackBeyondRing, rollbackQsaAux(&e, 0, 3, s));
    }

    // Case 3: aux_state != null without key_buf (restored entry) whose ring holds 3 rows at hist=9 (rows 6..9).
    // Rolling back verify_len=4, accepted=0 -> keep=6 (6%4=2 leftover needed), but new_held = 3 - 3 = 0 < 2!
    // Must fail with QsaRollbackBeyondRing instead of silently producing a 0-row ring.
    {
        var e: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_hist_rows = 9 };
        defer ssmFreeQsaState(&e);
        e.aux_state = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&e.aux_state, &[_]c_int{ 1, 3, 8 }, 3, .bfloat16, s));
        qsaAccel(&e).key_rows = 3;
        e.qsa_pooled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&e.qsa_pooled, &[_]c_int{ 1, 2, 8 }, 3, .bfloat16, s));
        qsaAccel(&e).pooled_blocks = 2;
        try expectError(error.QsaRollbackBeyondRing, rollbackQsaAux(&e, 0, 4, s));
    }

    // Case 4: valid restored fallback rollback updates acc.pooled_blocks and nulls aux_state when new_held == 0.
    {
        var e: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_hist_rows = 10 };
        defer ssmFreeQsaState(&e);
        e.aux_state = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&e.aux_state, &[_]c_int{ 1, 2, 8 }, 3, .bfloat16, s));
        qsaAccel(&e).key_rows = 2;
        e.qsa_pooled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&e.qsa_pooled, &[_]c_int{ 1, 2, 8 }, 3, .bfloat16, s));
        qsaAccel(&e).pooled_blocks = 2;
        // verify_len=3, accepted=0 -> keep=8 (8%4=0), drop_tail=2, new_held=0 -> valid block-aligned rollback.
        try rollbackQsaAux(&e, 0, 3, s);
        try t.expect(e.aux_state.ctx == null);
        try t.expectEqual(@as(c_int, 0), qsaAccelConst(&e).key_rows);
        try t.expectEqual(@as(c_int, 2), qsaAccelConst(&e).pooled_blocks);
    }
}

test "applyQsaHistoryAt and unpackPendingLoopExtra clear stale score_bank and extra-pass pooled_blocks" {
    try mlx.requireGpu();
    const t = std.testing;
    const a = t.allocator;
    const s = mlx.gpuStream();

    // Stacked 2-pass checkpoint at pos=8 (2 blocks, ratio=4).
    var src_layers = try a.alloc(SSMCacheEntrySnapshot, 1);
    src_layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_rows = 8 };
    src_layers[0].qsa_pooled = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&src_layers[0].qsa_pooled, &[_]c_int{ 2, 2, 8 }, 3, .bfloat16, s));
    var src_cp: SSMCheckpoint = .{ .pos = 8, .layers = src_layers };
    defer src_cp.deinit(a);

    // Pre-populate dst (and extra pass 0) with stale score_bank / score_blocks and pooled_blocks.
    var dst = [_]SSMCacheEntry{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4 }};
    defer ssmFreeQsaState(&dst[0]);
    const le = try ensureLoopLayerExtra(&dst[0], std.heap.c_allocator, 1, null);
    var stale0 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&stale0, &[_]c_int{ 1, 1, 8, 2 }, 4, .float32, s));
    qsaAccel(&dst[0]).score_bank = stale0;
    qsaAccel(&dst[0]).score_blocks = 2;
    var stale1 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&stale1, &[_]c_int{ 1, 1, 8, 2 }, 4, .float32, s));
    qsaAccel(&le.extra_ssm[0]).score_bank = stale1;
    qsaAccel(&le.extra_ssm[0]).score_blocks = 2;
    qsaAccel(&le.extra_ssm[0]).pooled_blocks = 5;

    // Slice to pos=2 (< ratio=4 -> 0 pooled blocks): stale score_bank AND extra-pass pooled_blocks must clear.
    try applyQsaHistoryAt(&dst, &src_cp, 2, s, true);
    try t.expect(qsaAccelConst(&dst[0]).score_bank.ctx == null);
    try t.expectEqual(@as(c_int, 0), qsaAccelConst(&dst[0]).score_blocks);
    try t.expect(qsaAccelConst(&le.extra_ssm[0]).score_bank.ctx == null);
    try t.expectEqual(@as(c_int, 0), qsaAccelConst(&le.extra_ssm[0]).score_blocks);
    try t.expectEqual(@as(c_int, 0), qsaAccelConst(&le.extra_ssm[0]).pooled_blocks);

    // Now test unpackPendingLoopExtra on a stacked qsa_pooled with stale score_bank on both pass 0 and extra pass 0.
    var e2: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_hist_rows = 8 };
    defer ssmFreeQsaState(&e2);
    const le2 = try ensureLoopLayerExtra(&e2, std.heap.c_allocator, 1, .{ .scheme = .off, .bits = 0, .group_size = 0 });
    e2.qsa_pooled = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&e2.qsa_pooled, &[_]c_int{ 2, 2, 8 }, 3, .bfloat16, s));
    var s2a = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&s2a, &[_]c_int{ 1, 1, 8, 2 }, 4, .float32, s));
    qsaAccel(&e2).score_bank = s2a;
    qsaAccel(&e2).score_blocks = 2;
    var s2b = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&s2b, &[_]c_int{ 1, 1, 8, 2 }, 4, .float32, s));
    qsaAccel(&le2.extra_ssm[0]).score_bank = s2b;
    qsaAccel(&le2.extra_ssm[0]).score_blocks = 2;

    try unpackPendingLoopExtra(&e2, s);
    try t.expect(qsaAccelConst(&e2).score_bank.ctx == null);
    try t.expectEqual(@as(c_int, 0), qsaAccelConst(&e2).score_blocks);
    try t.expect(qsaAccelConst(&le2.extra_ssm[0]).score_bank.ctx == null);
    try t.expectEqual(@as(c_int, 0), qsaAccelConst(&le2.extra_ssm[0]).score_blocks);
}

test "qsa scatter shifts full rings and appends strided rows in one dispatch" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const scope = mlx.engine.enter(mlx.engine.stream());
    defer scope.end();
    var host: [8 * 2 * 256]u16 = undefined;
    for (&host, 0..) |*x, i| x.* = @intCast(i + 1);
    const src = try api.newData(&host, &.{ 8, 2, 256 }, .bfloat16);
    defer api.free(src);
    const keys = try api.slice(src, &.{ 0, 0, 128 }, &.{ 8, 2, 256 }, &.{ 1, 1, 1 });
    defer api.free(keys);
    var jobs: [8]Scatter = undefined;
    var made: usize = 0;
    defer for (jobs[0..made]) |job| api.free(job.dst);
    for (&jobs, 0..) |*job, i| {
        job.* = .{ .src = keys, .slot = i, .dst = try api.newData(&host, &.{ 1, 32, 128 }, .bfloat16), .at = 30, .drop = 2 };
        made += 1;
    }
    const before = mlx.engine.stats().dispatches;
    try warmScatter(mlx.engine.stream());
    const sealed = mlx.engine.sealed();
    const late = mlx.engine.latePipelines();
    mlx.engine.seal(true);
    defer mlx.engine.seal(sealed);
    try scatterAppend(&jobs, null);
    try testing.expectEqual(late, mlx.engine.latePipelines());
    try testing.expectEqual(before + 1, mlx.engine.stats().dispatches);
    for (jobs, 0..) |job, i| {
        const got = try api.data(u16, job.dst);
        try testing.expectEqualSlices(u16, host[256..], got[0 .. 30 * 128]);
        for (0..2) |r| {
            const start = (2 * i + r) * 256 + 128;
            try testing.expectEqualSlices(u16, host[start..][0..128], got[(30 + r) * 128 ..][0..128]);
        }
    }
}

test "qsa scatter publishes raw and pooled views and declines shared snapshots" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    var t: Trunk = undefined;
    t.s = s;
    t.allocator = testing.allocator;
    var rng = std.Random.DefaultPrng.init(432);
    var a = try reservedLiveEntry(&t, rng.random(), 256, 8, 512, s);
    defer ssmFreeQsaState(&a);
    var b = try reservedLiveEntry(&t, rng.random(), 256, 8, 512, s);
    defer ssmFreeQsaState(&b);
    const entries = [_]*SSMCacheEntry{ &a, &b };
    var chunks: [2]api.Arr = @splat(api.none);
    defer for (chunks) |x| api.free(x);
    for (&chunks) |*x| x.* = try attn256RandBf16(rng.random(), &.{ 1, 1, 256 }, s);
    try testing.expect(!try scatterHistory(&t, &.{ &a, &a }, &chunks, &.{ 32, 32 }, false));
    {
        const saved = try api.copy(b.qsa_pooled);
        defer api.free(saved);
        try testing.expect(!try scatterHistory(&t, &entries, &chunks, &.{ 8, 8 }, true));
    }
    {
        const saved = try api.copy(a.aux_state);
        defer api.free(saved);
        try testing.expect(!try scatterHistory(&t, &entries, &chunks, &.{ 32, 32 }, false));
    }
    try testing.expect(try scatterHistory(&t, &entries, &chunks, &.{ 32, 32 }, false));
    try testing.expect(try scatterHistory(&t, &entries, &chunks, &.{ 8, 8 }, true));
    for (entries, chunks) |e, x| {
        try testing.expectEqual(33, qsaHistoryRows(e));
        const expected = try api.data(u16, x);
        try testing.expectEqualSlices(u16, expected, (try api.data(u16, e.aux_state))[31 * 256 ..]);
        try testing.expectEqualSlices(u16, expected, (try api.data(u16, e.qsa_pooled))[8 * 256 ..]);
    }
}

test "qsa scatter writes both dense KV heads for eight slots with different offsets" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    var slots: [8]KVCache = undefined;
    var caches: [8]*KVCache = undefined;
    var host: [8 * 2 * 2 * 256]u16 = undefined;
    for (&host, 0..) |*x, i| x.* = @intCast(i + 1);
    const k = try api.newData(&host, &.{ 8, 2, 2, 256 }, .bfloat16);
    defer api.free(k);
    for (&host) |*x| x.* += 10000;
    const v = try api.newData(&host, &.{ 8, 2, 2, 256 }, .bfloat16);
    defer api.free(v);
    var initialized: usize = 0;
    defer for (slots[0..initialized]) |*cache| cache.deinit();
    for (&slots, 0..) |*cache, i| {
        cache.* = try KVCache.init(testing.allocator, 1);
        initialized += 1;
        cache.bound(16);
        caches[i] = cache;
        const seed = try api.zeros(&.{ 1, 2, @intCast(i + 1), 256 }, .bfloat16);
        defer api.free(seed);
        var view = try cache.update(0, seed, seed, s, 0);
        defer view.deinit();
        _ = try core.ready(view.k);
        _ = try core.ready(view.v);
    }
    {
        const saved = try api.copy(slots[7].entries[0].value_view);
        defer api.free(saved);
        try testing.expect(!try scatterDense(s, &caches, 0, k, v));
    }
    const too_many = caches ++ [_]*KVCache{caches[0]};
    try testing.expect(!try scatterDense(s, &too_many, 0, k, v));
    try warmScatter(s);
    const before = mlx.engine.stats().dispatches;
    try testing.expect(try scatterDense(s, &caches, 0, k, v));
    try testing.expectEqual(before + 1, mlx.engine.stats().dispatches);
    for (caches, 0..) |cache, i| {
        const e = cache.entries[0];
        try testing.expectEqual(i + 3, e.offset);
        try testing.expectEqual(i + 3, cache.step);
        for ([_]api.Arr{ e.keys.array, e.values.array }, [_]api.Arr{ k, v }) |dst, src| {
            const got = try api.data(u16, dst);
            const expected = try api.data(u16, src);
            const cap: usize = @intCast(mlx.getShape(dst)[2]);
            for (0..2) |h| try testing.expectEqualSlices(u16, expected[(i * 2 + h) * 512 ..][0..512], got[(h * cap + i + 1) * 256 ..][0..512]);
        }
    }
}

test "qsaPrepareResliceToKeep declines an undersized pooled buffer before rollback" {
    try checkQsaPooledFallback(.undersized);
}

test "qsaPrepareResliceToKeep declines stale capacity after owned verify restore" {
    try checkQsaPooledFallback(.restored);
}

fn checkQsaPooledFallback(mode: enum { undersized, restored }) !void {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    const hd = 8;
    var entry: SSMCacheEntry = .{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = true,
        .qsa_ratio = 4,
        .qsa_hist_rows = 16,
    };
    defer ssmFreeQsaState(&entry);
    const acc = qsaAccel(&entry);
    const keys: [8 * hd]f32 = @splat(0);
    acc.key_buf = mlx_pages.InPlace.adopt(mlx.mlx_array_new_data(&keys, &.{ 1, 8, hd }, 3, .float32), .paged);
    acc.key_rows = 8;
    entry.aux_state = try sliceCapBuf(s, acc.key_buf.array, 1, 8);

    const capacity: c_int = if (mode == .undersized) 2 else 4;
    const stale: [4 * hd]f32 = @splat(99);
    const live: [4 * hd]f32 = @splat(1);
    acc.pooled_buf = mlx_pages.InPlace.adopt(mlx.mlx_array_new_data(&stale, &.{ 1, capacity, hd }, 3, .float32), .paged);
    acc.pooled_blocks = 4;
    const pooled = mlx.mlx_array_new_data(&live, &.{ 1, 4, hd }, 3, .float32);
    if (mode == .restored) {
        var saved: VerifyQsaSaved = .{ .key_buf_ctx = acc.key_buf.array.ctx, .pooled = .{ .owned = pooled } };
        verifyQsaRestoreBase(&entry, &saved, s);
        try t.expectEqual(0, acc.pooled_blocks);
    } else {
        entry.qsa_pooled = pooled;
    }

    // A decline must precede even the raw-key slice, since null bypasses errdefer.
    {
        mlx.fault.arm(1);
        defer mlx.fault.disarm();
        const prep = try qsaPrepareResliceToKeep(&entry, 12, s);
        defer if (prep) |p| p.deinit();
        try t.expect(prep == null);
        try t.expect(!mlx.fault.didFire());
    }
    try t.expectEqual(pooled.ctx, entry.qsa_pooled.ctx);
    try rollbackQsaAux(&entry, 0, 5, s);
    try t.expect(qsaAccelConst(&entry).pooled_buf.array.ctx == null);
    try t.expectEqual(3, qsaAccelConst(&entry).pooled_blocks);
    try t.expect(entry.qsa_pooled.ctx != null);
    try t.expectEqualSlices(c_int, &.{ 1, 3, hd }, mlx.getShape(entry.qsa_pooled));
    try mlx.check(mlx.mlx_array_eval(entry.qsa_pooled));
    const data = mlx.mlx_array_data_float32(entry.qsa_pooled) orelse return error.TestUnexpectedResult;
    try t.expectEqualSlices(f32, live[0 .. 3 * hd], data[0 .. 3 * hd]);
    try t.expect(qsaEntrySatisfiesForward(&entry, 12));
}
