//! 4-wire TB5 RDMA Tensor Parallel support for Mistral 5 (Nano-95B & Flash-422B).
//! Owns load-time sharding geometry (`ShardInfo`), exact CPU slicers (`FAST6-G1`, `FAST8`, `BF16`, `MXFP8`),
//! and Cooler leader/follower RPC dispatch.
const std = @import("std");
const api = @import("../tensor/api.zig");
const tp = @import("../tp_types.zig");
const fast6_tables = @import("../fast6_g1_tables.zig");
const trunk = @import("../trunk.zig");
const host = @import("../arch/host.zig");
const ModelConfig = @import("../model.zig").ModelConfig;
const cfg = @import("mistral5_config.zig");
const state = @import("mistral5_state.zig");
const types = @import("mistral5_types.zig");
const model = @import("mistral5_model.zig");
const fwd = @import("mistral5_forward.zig");
const expectError = @import("../test_expect.zig").expectError;

const Allocator = std.mem.Allocator;
const Arr = api.Arr;

pub const ShardInfo = types.ShardInfo;

/// Exact SplitMix64 sign sequence matching `fast8_dense.zig:cpuSm64Sign` and the Metal
/// `fast6_dense` / `fast8_dense` activation-rotation kernels (`sm64_sign_f32(k)`).
pub fn sm64Sign(k: usize) f32 {
    var z: u64 = @as(u64, k) +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z ^= z >> 31;
    return if ((z & 1) != 0) -1.0 else 1.0;
}

/// Contiguous axis-0 slice `[row_lo .. row_hi)` of a row-major buffer with `row_stride_elems` elements per row.
pub fn sliceRowContig(
    dst: []u8,
    src: []const u8,
    elem_bytes: usize,
    row_stride_elems: usize,
    row_lo: usize,
    row_hi: usize,
) !void {
    if (elem_bytes == 0 or row_stride_elems == 0 or row_lo >= row_hi) return error.InvalidWeightShape;
    const row_bytes = std.math.mul(usize, row_stride_elems, elem_bytes) catch return error.InvalidWeightShape;
    const start = std.math.mul(usize, row_lo, row_bytes) catch return error.InvalidWeightShape;
    const end = std.math.mul(usize, row_hi, row_bytes) catch return error.InvalidWeightShape;
    if (end > src.len or dst.len != end - start) return error.InvalidWeightShape;
    @memcpy(dst, src[start..end]);
}

/// Axis-1 (column) slice `[col_lo .. col_hi)` of a row-major 2D matrix `[n_rows, full_cols]`.
/// Works for `BF16`, `FAST8` weights (`i8`), `FAST8` scales (`f16`, `[K/128, N]`), and `MXFP8` weights/scales.
pub fn sliceColContig(
    dst: []u8,
    src: []const u8,
    elem_bytes: usize,
    n_rows: usize,
    full_cols: usize,
    col_lo: usize,
    col_hi: usize,
) !void {
    if (elem_bytes == 0 or n_rows == 0 or full_cols == 0 or col_lo >= col_hi or col_hi > full_cols)
        return error.InvalidWeightShape;
    const full_row_bytes = std.math.mul(usize, full_cols, elem_bytes) catch return error.InvalidWeightShape;
    const local_row_bytes = std.math.mul(usize, col_hi - col_lo, elem_bytes) catch return error.InvalidWeightShape;
    const col_off_bytes = std.math.mul(usize, col_lo, elem_bytes) catch return error.InvalidWeightShape;
    const expected_src = std.math.mul(usize, n_rows, full_row_bytes) catch return error.InvalidWeightShape;
    const expected_dst = std.math.mul(usize, n_rows, local_row_bytes) catch return error.InvalidWeightShape;
    if (src.len != expected_src or dst.len != expected_dst) return error.InvalidWeightShape;
    for (0..n_rows) |r| {
        const s_off = r * full_row_bytes + col_off_bytes;
        const d_off = r * local_row_bytes;
        @memcpy(dst[d_off..][0..local_row_bytes], src[s_off..][0..local_row_bytes]);
    }
}

/// Bit-exact K-axis slicer for `FAST6-G1` packed weights `[n_rows, wordsForK(full_k)]`.
/// Each row stores `G = full_k / 128` 24-word blocks (`src_row[0 .. 24*G]`) followed by `G` `u16`
/// metadata entries (padded with zeros to a multiple of 4 `u16`s = 2 `u32`s).
/// Slices groups `[g_lo .. g_hi)` cleanly even when `(g_hi - g_lo) % 4 != 0` (e.g., Nano GDP `wo`
/// where `K = 1536 -> 768`, `G = 12 -> 6`).
pub fn sliceColFast6G1(
    dst: []u32,
    src: []const u32,
    n_rows: usize,
    full_k: usize,
    g_lo: usize,
    g_hi: usize,
) !void {
    if (n_rows == 0 or full_k == 0 or full_k % 128 != 0) return error.InvalidWeightShape;
    const full_g = full_k / 128;
    if (g_lo >= g_hi or g_hi > full_g) return error.InvalidWeightShape;
    const local_g = g_hi - g_lo;
    const src_words = fast6_tables.wordsForK(full_k);
    const dst_words = fast6_tables.wordsForK(local_g * 128);
    if (src.len != n_rows * src_words or dst.len != n_rows * dst_words) return error.InvalidWeightShape;

    const src_meta_word_off = 24 * full_g;
    const dst_meta_word_off = 24 * local_g;
    const dst_meta_u16_len = (dst_words - dst_meta_word_off) * 2;
    const blk_words = 24 * local_g;
    const src_blk_off = 24 * g_lo;

    for (0..n_rows) |r| {
        const s_row = src[r * src_words ..][0..src_words];
        const d_row = dst[r * dst_words ..][0..dst_words];
        // 1. Copy the 24-word encoded blocks for groups [g_lo .. g_hi).
        @memcpy(d_row[0..blk_words], s_row[src_blk_off..][0..blk_words]);
        // 2. Copy the per-group u16 metadata entries and zero-pad the tail to a multiple of 4 u16s.
        const s_meta = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(s_row[src_meta_word_off..]));
        const d_meta = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(d_row[dst_meta_word_off..]));
        @memcpy(d_meta[0..local_g], s_meta[g_lo..g_hi]);
        if (dst_meta_u16_len > local_g) {
            @memset(d_meta[local_g..dst_meta_u16_len], 0);
        }
    }
}

// ── Leader -> Follower RPC Wire Protocol ─────────────────────────────────────────────────────────

const verify_flag_plain: u32 = 1 << 0;
const rows_flag_prefill: u32 = 1 << 0;

pub const RestoreSub = enum(u32) {
    snap_take = 1,
    snap_restore = 2,
    disk_restore = 3,
};

pub const SnapTakeWire = struct {
    rid: u64,
    snap_id: u64,
    pos: usize,
    want_kv: bool,
    want_peer_gdp: bool = false,
};

pub const SnapRestoreWire = struct {
    rid: u64,
    cp_snap_id: u64,
    rows_snap_id: u64,
};

pub const DiskRestoreWire = struct {
    rid: u64,
    pos: usize,
    gdp_bytes_per_rank: usize,
};

pub const SnapBookOp = union(enum) {
    lean: u64,
    free: u64,
};

pub const SnapTakeFlags = packed struct(u32) {
    want_kv: bool = false,
    want_peer_gdp: bool = false,
    _pad: u30 = 0,
};

pub const SnapTakeFrame = extern struct {
    rid_lo: u32,
    rid_hi: u32,
    snap_id_lo: u32,
    snap_id_hi: u32,
    pos: u32,
    flags: SnapTakeFlags,
};

pub const SnapRestoreFrame = extern struct {
    rid_lo: u32,
    rid_hi: u32,
    cp_snap_id_lo: u32,
    cp_snap_id_hi: u32,
    rows_snap_id_lo: u32,
    rows_snap_id_hi: u32,
};

pub const DiskRestoreFrame = extern struct {
    rid_lo: u32,
    rid_hi: u32,
    pos: u32,
    gdp_bytes_per_rank: u32,
};

pub const SnapBookFrame = extern struct {
    kind: u32,
    snap_id_lo: u32,
    snap_id_hi: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

pub const ForwardFrame = extern struct {
    rid_lo: u32,
    rid_hi: u32,
    goal: u32,
    reset_needed: u32,
    ids_len: u32,
};

pub const ForwardGroupEntry = extern struct {
    rid_lo: u32,
    rid_hi: u32,
    ids_len: u32,
};

pub const ForwardPrefillGroupEntry = extern struct {
    rid_lo: u32,
    rid_hi: u32,
    goal: u32,
    do_reset: u32,
    rows: u32,
};

fn frameWords(comptime T: type) usize {
    comptime {
        std.debug.assert(@sizeOf(T) % 4 == 0);
        std.debug.assert(@alignOf(T) <= 4);
    }
    return @sizeOf(T) / 4;
}

inline fn frameToWords(comptime T: type, frame: T) [frameWords(T)]u32 {
    var out: [frameWords(T)]u32 = undefined;
    @memcpy(std.mem.sliceAsBytes(&out), std.mem.asBytes(&frame));
    return out;
}

inline fn writeFrame(comptime T: type, dst: []u32, frame: T) void {
    @memcpy(std.mem.sliceAsBytes(dst[0..frameWords(T)]), std.mem.asBytes(&frame));
}

inline fn readFrame(comptime T: type, src: []const u32) error{Mistral5InvalidTpPayload}!T {
    const n = comptime frameWords(T);
    if (src.len < n) return error.Mistral5InvalidTpPayload;
    return std.mem.bytesToValue(T, std.mem.sliceAsBytes(src[0..n]));
}

inline fn splitU64(v: u64) struct { lo: u32, hi: u32 } {
    return .{ .lo = @truncate(v), .hi = @truncate(v >> 32) };
}

inline fn joinU64(lo: u32, hi: u32) u64 {
    return @as(u64, lo) | (@as(u64, hi) << 32);
}

pub const snap_take_words: usize = frameWords(SnapTakeFrame);
pub const snap_restore_words: usize = frameWords(SnapRestoreFrame);
pub const disk_restore_words: usize = frameWords(DiskRestoreFrame);
const forward_frame_words: usize = frameWords(ForwardFrame);
const forward_group_entry_words: usize = frameWords(ForwardGroupEntry);
const forward_prefill_group_entry_words: usize = frameWords(ForwardPrefillGroupEntry);

comptime {
    std.debug.assert(@sizeOf(SnapTakeFrame) == 6 * 4);
    std.debug.assert(@sizeOf(SnapRestoreFrame) == 6 * 4);
    std.debug.assert(@sizeOf(DiskRestoreFrame) == 4 * 4);
    std.debug.assert(@sizeOf(SnapBookFrame) == tp.rpc.record_words * 4);
    std.debug.assert(@sizeOf(ForwardFrame) == 5 * 4);
    std.debug.assert(@sizeOf(ForwardGroupEntry) == 3 * 4);
    std.debug.assert(@sizeOf(ForwardPrefillGroupEntry) == 5 * 4);
}

pub fn encodeSnapTake(w: SnapTakeWire) [snap_take_words]u32 {
    const rid = splitU64(w.rid);
    const sid = splitU64(w.snap_id);
    return frameToWords(SnapTakeFrame, .{
        .rid_lo = rid.lo,
        .rid_hi = rid.hi,
        .snap_id_lo = sid.lo,
        .snap_id_hi = sid.hi,
        .pos = @intCast(w.pos),
        .flags = .{ .want_kv = w.want_kv, .want_peer_gdp = w.want_peer_gdp },
    });
}

pub fn decodeSnapTake(payload: []const u32) error{Mistral5InvalidTpPayload}!SnapTakeWire {
    if (payload.len != snap_take_words) return error.Mistral5InvalidTpPayload;
    const f = try readFrame(SnapTakeFrame, payload);
    const snap_id = joinU64(f.snap_id_lo, f.snap_id_hi);
    if (snap_id == 0 or f.pos == 0 or f.flags._pad != 0) return error.Mistral5InvalidTpPayload;
    return .{
        .rid = joinU64(f.rid_lo, f.rid_hi),
        .snap_id = snap_id,
        .pos = f.pos,
        .want_kv = f.flags.want_kv,
        .want_peer_gdp = f.flags.want_peer_gdp,
    };
}

pub fn encodeDiskRestore(w: DiskRestoreWire) [disk_restore_words]u32 {
    const rid = splitU64(w.rid);
    return frameToWords(DiskRestoreFrame, .{
        .rid_lo = rid.lo,
        .rid_hi = rid.hi,
        .pos = @intCast(w.pos),
        .gdp_bytes_per_rank = @intCast(w.gdp_bytes_per_rank),
    });
}

pub fn decodeDiskRestore(payload: []const u32) error{Mistral5InvalidTpPayload}!DiskRestoreWire {
    if (payload.len != disk_restore_words) return error.Mistral5InvalidTpPayload;
    const f = try readFrame(DiskRestoreFrame, payload);
    if (f.pos == 0 or f.gdp_bytes_per_rank == 0) return error.Mistral5InvalidTpPayload;
    return .{
        .rid = joinU64(f.rid_lo, f.rid_hi),
        .pos = f.pos,
        .gdp_bytes_per_rank = f.gdp_bytes_per_rank,
    };
}

pub fn encodeSnapRestore(w: SnapRestoreWire) [snap_restore_words]u32 {
    const rid = splitU64(w.rid);
    const cp = splitU64(w.cp_snap_id);
    const rows = splitU64(w.rows_snap_id);
    return frameToWords(SnapRestoreFrame, .{
        .rid_lo = rid.lo,
        .rid_hi = rid.hi,
        .cp_snap_id_lo = cp.lo,
        .cp_snap_id_hi = cp.hi,
        .rows_snap_id_lo = rows.lo,
        .rows_snap_id_hi = rows.hi,
    });
}

pub fn decodeSnapRestore(payload: []const u32) error{Mistral5InvalidTpPayload}!SnapRestoreWire {
    if (payload.len != snap_restore_words) return error.Mistral5InvalidTpPayload;
    const f = try readFrame(SnapRestoreFrame, payload);
    const cp_snap_id = joinU64(f.cp_snap_id_lo, f.cp_snap_id_hi);
    const rows_snap_id = joinU64(f.rows_snap_id_lo, f.rows_snap_id_hi);
    if (cp_snap_id == 0 or rows_snap_id == 0) return error.Mistral5InvalidTpPayload;
    return .{
        .rid = joinU64(f.rid_lo, f.rid_hi),
        .cp_snap_id = cp_snap_id,
        .rows_snap_id = rows_snap_id,
    };
}

pub fn decodeSnapBook(rec: []const u32) error{Mistral5InvalidTpPayload}!SnapBookOp {
    if (rec.len != tp.rpc.record_words) return error.Mistral5InvalidTpPayload;
    const f = try readFrame(SnapBookFrame, rec);
    const kind = tp.rpc.decodeBook(f.kind) catch return error.Mistral5InvalidTpPayload;
    const snap_id = joinU64(f.snap_id_lo, f.snap_id_hi);
    if (snap_id == 0 or f.pad0 != 0 or f.pad1 != 0) return error.Mistral5InvalidTpPayload;
    return switch (kind) {
        .snap_slice => .{ .lean = snap_id },
        .snap_free => .{ .free = snap_id },
        else => error.Mistral5InvalidTpPayload,
    };
}

// ── Per-Rank RAM Prefix-Cache Mirror Refcount Tracker (Rank 0) ──────────────────────────────────

const SnapRef = struct {
    total: u32 = 0,
    full: u32 = 0,
};

pub const SnapAction = enum { none, lean, free };

pub const SnapTracker = struct {
    mu: std.c.pthread_mutex_t = .{},
    next_id: u64 = 1,
    refs: std.AutoHashMapUnmanaged(u64, SnapRef) = .empty,

    pub fn reserve(self: *SnapTracker, allocator: Allocator) !u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const id = self.next_id;
        self.next_id +%= 1;
        if (self.next_id == 0) self.next_id = 1;
        try self.refs.put(allocator, id, .{ .total = 1, .full = 1 });
        return id;
    }

    pub fn cancel(self: *SnapTracker, id: u64) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        _ = self.refs.remove(id);
    }

    pub fn retain(self: *SnapTracker, id: u64, is_lean: bool) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.refs.getPtr(id)) |entry| {
            entry.total += 1;
            if (!is_lean) entry.full += 1;
        }
    }

    pub fn markLean(self: *SnapTracker, id: u64) SnapAction {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const entry = self.refs.getPtr(id) orelse return .none;
        if (entry.full == 0) return .none;
        entry.full -= 1;
        return if (entry.full == 0) .lean else .none;
    }

    pub fn release(self: *SnapTracker, id: u64, is_lean: bool) SnapAction {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const entry = self.refs.getPtr(id) orelse return .none;
        entry.total -|= 1;
        const dropped_full = !is_lean and entry.full > 0;
        if (dropped_full) entry.full -= 1;
        if (entry.total == 0) {
            _ = self.refs.remove(id);
            return .free;
        }
        if (dropped_full and entry.full == 0) return .lean;
        return .none;
    }

    pub fn count(self: *SnapTracker) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.refs.count();
    }

    pub fn deinitForTest(self: *SnapTracker, allocator: Allocator) void {
        self.refs.deinit(allocator);
        self.* = .{};
    }
};

var snap_tracker: SnapTracker = .{};

fn queueSnapAction(id: u64, action: SnapAction) void {
    const lo: u32 = @truncate(id);
    const hi: u32 = @truncate(id >> 32);
    switch (action) {
        .none => {},
        .lean => tp.queue(.snap_slice, .{ lo, hi, 0, 0 }) catch {},
        .free => tp.queue(.snap_free, .{ lo, hi, 0, 0 }) catch {},
    }
}

fn snapHookRetain(id: u64, is_lean: bool) callconv(.c) void {
    snap_tracker.retain(id, is_lean);
}

fn snapHookRelease(id: u64, is_lean: bool) callconv(.c) void {
    const action = snap_tracker.release(id, is_lean);
    queueSnapAction(id, action);
}

pub const snap_hooks: trunk.SSMCheckpoint.TpSnapHooks = .{
    .retain = snapHookRetain,
    .release = snapHookRelease,
};

pub fn onSnapLean(id: u64) void {
    if (id == 0) return;
    const action = snap_tracker.markLean(id);
    queueSnapAction(id, action);
}

pub fn reqIdOfReq(r: *const state.Request) u64 {
    if (r.is_own) return 0;
    return @intFromPtr(r);
}

pub fn reqIdOf(m: *const model.Model, r: *const state.Request) u64 {
    if (r == &m.own or r.is_own) return 0;
    return @intFromPtr(r);
}

fn markLedReq(r: *state.Request) u64 {
    const rid = reqIdOfReq(r);
    if (rid != 0) r.tp_led = true;
    return rid;
}

fn markLed(m: *const model.Model, r: *state.Request) u64 {
    const rid = reqIdOf(m, r);
    if (rid != 0) r.tp_led = true;
    return rid;
}

pub const SnapTakeResult = types.SnapTakeResult;

pub fn packLocalGdp(allocator: Allocator, r: *const state.Request) ![]u8 {
    const total: usize = @intCast(r.spec.fixedBytes());
    const out = try allocator.alloc(u8, total);
    errdefer allocator.free(out);
    var off: usize = 0;
    for (r.cache.gdpConst()) |g| {
        if (g.cold) return error.Mistral5ColdLayer;
        try api.evalAll(&.{ g.hist, g.state });
        const hb = try api.core_mod.hostRead(api.core_mod.of(g.hist));
        const sb = try api.core_mod.hostRead(api.core_mod.of(g.state));
        if (off + hb.len + sb.len > out.len) return error.Mistral5CheckpointMismatch;
        @memcpy(out[off..][0..hb.len], hb);
        off += hb.len;
        @memcpy(out[off..][0..sb.len], sb);
        off += sb.len;
    }
    if (off != out.len) return error.Mistral5CheckpointMismatch;
    return out;
}

pub fn unpackLocalGdp(r: *state.Request, raw: []const u8) !void {
    if (raw.len != @as(usize, @intCast(r.spec.fixedBytes()))) return error.Mistral5CheckpointMismatch;
    var off: usize = 0;
    for (r.cache.gdpSlice()) |*g| {
        const hb = try api.core_mod.hostBytes(api.core_mod.of(g.hist));
        const sb = try api.core_mod.hostBytes(api.core_mod.of(g.state));
        if (off + hb.len + sb.len > raw.len) return error.Mistral5CheckpointMismatch;
        @memcpy(hb, raw[off..][0..hb.len]);
        off += hb.len;
        @memcpy(sb, raw[off..][0..sb.len]);
        off += sb.len;
        g.cold = false;
    }
    if (off != raw.len) return error.Mistral5CheckpointMismatch;
}

pub fn leadSnapTake(m: *const model.Model, r: *state.Request, pos: usize, want_kv: bool) !u64 {
    return (try leadSnapTakeWithPeerGdp(m, r, pos, want_kv, false)).snap_id;
}

pub fn leadSnapTakeWithPeerGdp(m: *const model.Model, r: *state.Request, pos: usize, want_kv: bool, want_peer_gdp: bool) !SnapTakeResult {
    const pos_u32 = std.math.cast(u32, pos) orelse return error.Mistral5InvalidTpPayload;
    const rid = reqIdOf(m, r);
    const tracker = &snap_tracker;
    const snap_id = try tracker.reserve(std.heap.c_allocator);
    var led = false;
    errdefer if (!led) tracker.cancel(snap_id) else queueSnapAction(snap_id, tracker.release(snap_id, false));
    const body = encodeSnapTake(.{
        .rid = rid,
        .snap_id = snap_id,
        .pos = pos_u32,
        .want_kv = want_kv,
        .want_peer_gdp = want_peer_gdp,
    });
    try tp.lead(.restore_state, .{ .flags = @backingInt(RestoreSub.snap_take) }, &body);
    led = true;
    if (!want_peer_gdp) return .{ .snap_id = snap_id };

    const per_rank: usize = @intCast(r.spec.fixedBytes());
    const world_size: usize = @intCast(tp.effSize());
    var gathered = try tp.allGatherBytes(m.allocator, &.{}, per_rank);
    defer gathered.deinit(m.allocator);
    if (gathered.size != world_size or gathered.data.len != (world_size - 1) * per_rank)
        return error.Mistral5CheckpointMismatch;
    const arr = try api.newData(gathered.data.ptr, &.{@intCast(gathered.data.len)}, .uint8);
    return .{ .snap_id = snap_id, .peer_gdp = arr };
}

pub fn leadDiskRestore(r: *state.Request, pos: usize, peer_gdp: []u8) !void {
    const pos_u32 = std.math.cast(u32, pos) orelse return error.Mistral5InvalidTpPayload;
    if (r.offload_rt != null or pos == 0 or pos > r.cache.capacity) return error.Mistral5CheckpointMismatch;
    const per_rank: usize = std.math.cast(usize, r.spec.fixedBytes()) orelse return error.Mistral5InvalidTpPayload;
    const per_rank_u32 = std.math.cast(u32, per_rank) orelse return error.Mistral5InvalidTpPayload;
    const world_size: usize = @intCast(tp.effSize());
    if (world_size <= 1 or peer_gdp.len != (world_size - 1) * per_rank) return error.Mistral5CheckpointMismatch;
    const dsa_n: usize = r.spec.dsa_count;
    var kv_slices: [state.max_dsa][]u8 = undefined;
    var idx_slices: [state.max_dsa][]u8 = undefined;
    for (r.cache.dsaSlice()[0..dsa_n], 0..) |d, i| {
        const kv_w: usize = @intCast(r.cache.kvWidth(i));
        const idx_w: usize = @intCast(state.index_width);
        const kv_len = std.math.mul(usize, pos, kv_w) catch return error.Mistral5CheckpointMismatch;
        const idx_len = std.math.mul(usize, pos, idx_w) catch return error.Mistral5CheckpointMismatch;
        const kv_raw = try api.core_mod.hostBytes(api.core_mod.of(d.kv));
        const idx_raw = try api.core_mod.hostBytes(api.core_mod.of(d.index));
        if (kv_len > kv_raw.len or idx_len > idx_raw.len) return error.Mistral5CheckpointMismatch;
        kv_slices[i] = kv_raw[0..kv_len];
        idx_slices[i] = idx_raw[0..idx_len];
    }
    const rid = markLedReq(r);
    const body = encodeDiskRestore(.{
        .rid = rid,
        .pos = pos_u32,
        .gdp_bytes_per_rank = per_rank_u32,
    });
    try tp.lead(.restore_state, .{ .flags = @backingInt(RestoreSub.disk_restore) }, &body);
    try tp.bcastBytes(peer_gdp);
    for (0..dsa_n) |i| {
        try tp.bcastBytes(kv_slices[i]);
        try tp.bcastBytes(idx_slices[i]);
    }
}

pub fn leadSnapRestore(r: *state.Request, cp_snap_id: u64, rows_snap_id: u64) !void {
    const rid = markLedReq(r);
    const body = encodeSnapRestore(.{
        .rid = rid,
        .cp_snap_id = cp_snap_id,
        .rows_snap_id = rows_snap_id,
    });
    try tp.lead(.restore_state, .{ .flags = @backingInt(RestoreSub.snap_restore) }, &body);
}

pub fn leadForward(
    m: *const model.Model,
    r: *state.Request,
    reset_needed: bool,
    goal: usize,
    ids: []const u32,
    vision: ?types.VisionRows,
) !void {
    const goal_u32 = std.math.cast(u32, goal) orelse return error.Mistral5InvalidTpPayload;
    const ids_len_u32 = std.math.cast(u32, ids.len) orelse return error.Mistral5InvalidTpPayload;
    var vis_words: usize = 0;
    var vis_bytes: []const u8 = &.{};
    var vis_ndim: u32 = 0;
    var vis_shape: [3]u32 = .{ 0, 0, 0 };
    var vis_dtype: u32 = 0;
    var vis_offset: u32 = 0;
    var vis_contig: Arr = api.none;
    defer api.free(vis_contig);
    if (vision) |v| {
        const img_n = std.mem.count(u32, ids, &.{types.vision_image_id});
        if (img_n > 0) {
            const ve = v.rows;
            const sh = api.getShape(ve);
            if (sh.len < 2 or sh.len > 3 or (sh.len == 3 and sh[0] != 1)) return error.Mistral5InvalidTpPayload;
            const rows_dim = sh[sh.len - 2];
            const dim = sh[sh.len - 1];
            if (rows_dim < 0 or dim <= 0) return error.Mistral5InvalidTpPayload;
            const total_rows: usize = @intCast(rows_dim);
            const end_row = std.math.add(usize, v.offset, img_n) catch return error.Mistral5InvalidTpPayload;
            if (end_row > total_rows) return error.ImageSpliceMismatch;
            const sliced = if (sh.len == 2)
                try types.rows(ve, v.offset, end_row)
            else
                try api.slice(ve, &.{ 0, @intCast(v.offset), 0 }, &.{ 1, @intCast(end_row), dim }, &.{ 1, 1, 1 });
            defer api.free(sliced);
            vis_contig = try api.contiguous(sliced);
            try api.eval(vis_contig);
            const csh = api.getShape(vis_contig);
            vis_ndim = std.math.cast(u32, csh.len) orelse return error.Mistral5InvalidTpPayload;
            for (csh, 0..) |d, i| vis_shape[i] = std.math.cast(u32, d) orelse return error.Mistral5InvalidTpPayload;
            const dt = api.dtype(vis_contig);
            vis_dtype = std.math.cast(u32, @backingInt(dt)) orelse return error.Mistral5InvalidTpPayload;
            vis_offset = 0;
            vis_bytes = try api.core_mod.hostRead(api.core_mod.of(vis_contig));
            vis_words = (vis_bytes.len + 3) / 4;
        }
    }
    const rid = splitU64(markLed(m, r));
    const total = forward_frame_words + ids.len + vis_words;
    var stack_buf: [64]u32 = undefined;
    var heap_buf: ?[]u32 = null;
    defer if (heap_buf) |h| m.allocator.free(h);
    const body = if (total <= stack_buf.len) stack_buf[0..total] else blk: {
        const h = try m.allocator.alloc(u32, total);
        heap_buf = h;
        break :blk h;
    };
    writeFrame(ForwardFrame, body, .{
        .rid_lo = rid.lo,
        .rid_hi = rid.hi,
        .goal = goal_u32,
        .reset_needed = @intFromBool(reset_needed),
        .ids_len = ids_len_u32,
    });
    @memcpy(body[forward_frame_words..][0..ids.len], ids);
    if (vis_words > 0) {
        const dst_b = std.mem.sliceAsBytes(body[forward_frame_words + ids.len ..]);
        @memset(dst_b, 0);
        @memcpy(dst_b[0..vis_bytes.len], vis_bytes);
    }
    try tp.lead(.prefill, .{
        .rows = ids_len_u32,
        .media_ndim = vis_ndim,
        .media_shape = vis_shape,
        .media_dtype = vis_dtype,
        .media_offset = vis_offset,
    }, body);
}

pub fn leadVerifyPlain(m: *const model.Model, r: *state.Request, id: u32) !void {
    const rid = markLed(m, r);
    const body = [1]u32{id};
    try tp.lead(.verify, .{
        .pos = @truncate(rid),
        .arg = @truncate(rid >> 32),
        .rows = 1,
        .flags = verify_flag_plain,
    }, &body);
}

pub fn leadVerify(m: *const model.Model, r: *state.Request, ids: []const u32) !void {
    const rows_u32 = std.math.cast(u32, ids.len) orelse return error.Mistral5InvalidTpPayload;
    const rid = markLed(m, r);
    try tp.lead(.verify, .{
        .pos = @truncate(rid),
        .arg = @truncate(rid >> 32),
        .rows = rows_u32,
        .flags = 0,
    }, ids);
}

pub fn leadFinishVerify(m: *const model.Model, r: *state.Request, accepted: usize) !void {
    const acc_u32 = std.math.cast(u32, accepted) orelse return error.Mistral5InvalidTpPayload;
    const rid = markLed(m, r);
    try tp.lead(.end, .{
        .pos = @truncate(rid),
        .arg = @truncate(rid >> 32),
        .prev_accepted = acc_u32,
    }, &.{});
}

pub fn leadAbortVerify(m: *const model.Model, r: *state.Request) !void {
    const rid = markLed(m, r);
    try tp.lead(.drop_group, .{
        .pos = @truncate(rid),
        .arg = @truncate(rid >> 32),
    }, &.{});
}

pub fn leadBeginGroupVerify(m: *const model.Model, r: *state.Request, ids: []const u32) !void {
    const rows_u32 = std.math.cast(u32, ids.len) orelse return error.Mistral5InvalidTpPayload;
    const rid = markLed(m, r);
    try tp.lead(.begin_group, .{
        .pos = @truncate(rid),
        .arg = @truncate(rid >> 32),
        .rows = rows_u32,
    }, ids);
}

pub fn leadForwardGroups(m: *const model.Model, groups: []const state.GroupSpec) !void {
    const count_u32 = std.math.cast(u32, groups.len) orelse return error.Mistral5InvalidTpPayload;
    var total_words: usize = 1;
    for (groups) |g| {
        _ = std.math.cast(u32, g.ids.len) orelse return error.Mistral5InvalidTpPayload;
        total_words += forward_group_entry_words + g.ids.len;
    }
    var stack_buf: [128]u32 = undefined;
    var heap_buf: ?[]u32 = null;
    defer if (heap_buf) |h| m.allocator.free(h);
    const body = if (total_words <= stack_buf.len) stack_buf[0..total_words] else blk: {
        const h = try m.allocator.alloc(u32, total_words);
        heap_buf = h;
        break :blk h;
    };
    body[0] = count_u32;
    var at: usize = 1;
    for (groups) |g| {
        const rid = splitU64(markLed(m, g.req));
        writeFrame(ForwardGroupEntry, body[at..], .{
            .rid_lo = rid.lo,
            .rid_hi = rid.hi,
            .ids_len = @intCast(g.ids.len),
        });
        at += forward_group_entry_words;
        @memcpy(body[at..][0..g.ids.len], g.ids);
        at += g.ids.len;
    }
    try tp.lead(.forward_rows, .{ .rows = count_u32, .flags = 0 }, body);
}

pub fn leadForwardPrefillGroups(
    m: *const model.Model,
    groups: []const state.Group,
    goals: []const usize,
    resets: []const bool,
    ids: []const u32,
) !void {
    const count_u32 = std.math.cast(u32, groups.len) orelse return error.Mistral5InvalidTpPayload;
    var total_words: usize = 1;
    for (groups, goals) |g, goal| {
        _ = std.math.cast(u32, goal) orelse return error.Mistral5InvalidTpPayload;
        _ = std.math.cast(u32, g.rows) orelse return error.Mistral5InvalidTpPayload;
        total_words += forward_prefill_group_entry_words + g.rows;
    }
    const body = try m.allocator.alloc(u32, total_words);
    defer m.allocator.free(body);
    body[0] = count_u32;
    var at: usize = 1;
    var id_off: usize = 0;
    for (groups, goals, resets) |g, goal, do_reset| {
        const rid = splitU64(markLed(m, g.req));
        writeFrame(ForwardPrefillGroupEntry, body[at..], .{
            .rid_lo = rid.lo,
            .rid_hi = rid.hi,
            .goal = @intCast(goal),
            .do_reset = @intFromBool(do_reset),
            .rows = @intCast(g.rows),
        });
        at += forward_prefill_group_entry_words;
        @memcpy(body[at..][0..g.rows], ids[id_off..][0..g.rows]);
        at += g.rows;
        id_off += g.rows;
    }
    try tp.lead(.forward_rows, .{ .rows = count_u32, .flags = rows_flag_prefill }, body);
}

pub fn leadDropReq(rid: u64) void {
    if (rid == 0 or !tp.canLeadLive()) return;
    tp.lead(.drop_req, .{
        .pos = @truncate(rid),
        .arg = @truncate(rid >> 32),
    }, &.{}) catch {};
}

fn decodeMediaDtype(raw: u32) error{Mistral5InvalidTpPayload}!struct { dt: api.Dtype, elem_bytes: usize } {
    const raw_ci = std.math.cast(c_int, raw) orelse return error.Mistral5InvalidTpPayload;
    const dt = std.enums.fromInt(api.Dtype, raw_ci) orelse return error.Mistral5InvalidTpPayload;
    const elem_bytes: usize = switch (dt) {
        .bfloat16, .float16 => 2,
        .float32 => 4,
        else => return error.Mistral5InvalidTpPayload,
    };
    return .{ .dt = dt, .elem_bytes = elem_bytes };
}

fn resolveFollowerReq(
    gpa: Allocator,
    m: *model.Model,
    map: *std.AutoHashMapUnmanaged(u64, *state.Request),
    rid: u64,
) !*state.Request {
    if (rid == 0) return &m.own;
    if (map.get(rid)) |r| return r;
    const r = try gpa.create(state.Request);
    r.* = .{
        .spec = state.Spec.fromConfig(&m.config),
        .dim = m.config.dim,
        .limit = m.config.max_pos,
        .mtp_enabled = m.mtp_enabled,
        .offload_rt = if (m.kv_offload) |rt| @ptrCast(rt) else null,
    };
    errdefer {
        r.deinit();
        gpa.destroy(r);
    }
    try map.put(gpa, rid, r);
    return r;
}

fn followSnapTake(
    gpa: Allocator,
    m: *model.Model,
    req_map: *std.AutoHashMapUnmanaged(u64, *state.Request),
    follower_snaps: *std.AutoHashMapUnmanaged(u64, trunk.SSMCheckpoint),
    payload: []const u32,
    want_peer_gdp: *bool,
    collective_entered: *bool,
) !void {
    const w = try decodeSnapTake(payload);
    want_peer_gdp.* = w.want_peer_gdp;
    const r: *state.Request = if (w.rid == 0)
        &m.own
    else
        req_map.get(w.rid) orelse return error.Mistral5InvalidTpPayload;
    try follower_snaps.ensureUnusedCapacity(gpa, 1);
    var cp: trunk.SSMCheckpoint = undefined;
    try types.callUpper("prefixCaptureRequestWithKv", .{ gpa, @as(*types.RequestOpaque, @ptrCast(r)), w.pos, m.s, w.want_kv, @as(*types.CheckpointOpaque, @ptrCast(&cp)) });
    if (follower_snaps.fetchPutAssumeCapacity(w.snap_id, cp)) |prev| {
        var old = prev.value;
        old.deinit(gpa);
    }
    if (w.want_peer_gdp) {
        const local_gdp = try packLocalGdp(gpa, r);
        defer gpa.free(local_gdp);
        collective_entered.* = true;
        var gathered = try tp.allGatherBytes(gpa, local_gdp, local_gdp.len);
        gathered.deinit(gpa);
    }
    if (api.streamIsGpu(m.s)) try api.asyncEval(&.{});
}

fn followDiskRestore(
    gpa: Allocator,
    m: *model.Model,
    req_map: *std.AutoHashMapUnmanaged(u64, *state.Request),
    payload: []const u32,
    collective_done: *bool,
) !void {
    const w = try decodeDiskRestore(payload);
    const r = try resolveFollowerReq(gpa, m, req_map, w.rid);
    if (m.kv_offload != null or r.offload_rt != null) return error.Mistral5InvalidTpPayload;
    r.reset();
    try r.reserve(w.pos);
    errdefer r.reset();
    const world_size: usize = @intCast(m.shard.size);
    if (world_size <= 1 or m.shard.rank == 0 or w.gdp_bytes_per_rank != @as(usize, @intCast(r.spec.fixedBytes())))
        return error.Mistral5InvalidTpPayload;
    const dsa_n: usize = r.spec.dsa_count;
    var kv_slices: [state.max_dsa][]u8 = undefined;
    var idx_slices: [state.max_dsa][]u8 = undefined;
    for (r.cache.dsaSlice()[0..dsa_n], 0..) |d, i| {
        const kv_w: usize = @intCast(r.cache.kvWidth(i));
        const idx_w: usize = @intCast(state.index_width);
        const kv_len = std.math.mul(usize, w.pos, kv_w) catch return error.Mistral5InvalidTpPayload;
        const idx_len = std.math.mul(usize, w.pos, idx_w) catch return error.Mistral5InvalidTpPayload;
        const kv_raw = try api.core_mod.hostBytes(api.core_mod.of(d.kv));
        const idx_raw = try api.core_mod.hostBytes(api.core_mod.of(d.index));
        if (kv_len > kv_raw.len or idx_len > idx_raw.len) return error.Mistral5InvalidTpPayload;
        kv_slices[i] = kv_raw[0..kv_len];
        idx_slices[i] = idx_raw[0..idx_len];
    }
    const all_peer_gdp = try gpa.alloc(u8, (world_size - 1) * w.gdp_bytes_per_rank);
    defer gpa.free(all_peer_gdp);
    try tp.bcastBytes(all_peer_gdp);
    for (0..dsa_n) |i| {
        try tp.bcastBytes(kv_slices[i]);
        try tp.bcastBytes(idx_slices[i]);
    }
    collective_done.* = true;
    const my_off = (@as(usize, m.shard.rank) - 1) * w.gdp_bytes_per_rank;
    try unpackLocalGdp(r, all_peer_gdp[my_off..][0..w.gdp_bytes_per_rank]);
    r.cache.pos = w.pos;
    if (api.streamIsGpu(m.s)) try api.asyncEval(&.{});
}

pub fn followUntilWarmDone(xfm: *trunk.Trunk) !void {
    return followInternal(xfm, true);
}

pub fn followLoop(xfm: *trunk.Trunk) !void {
    return followInternal(xfm, false);
}

fn followInternal(xfm: *trunk.Trunk, stop_on_warm: bool) !void {
    const m = try model.of(xfm);
    const gpa = m.allocator;
    const was_suppressed = tp.leadSuppressed();
    tp.setSuppressLead(true);
    defer tp.setSuppressLead(was_suppressed);

    var req_map: std.AutoHashMapUnmanaged(u64, *state.Request) = .empty;
    defer {
        var it = req_map.valueIterator();
        while (it.next()) |rp| {
            rp.*.deinit();
            gpa.destroy(rp.*);
        }
        req_map.deinit(gpa);
    }
    var follower_snaps: std.AutoHashMapUnmanaged(u64, trunk.SSMCheckpoint) = .empty;
    defer {
        var it = follower_snaps.valueIterator();
        while (it.next()) |cp| cp.deinit(gpa);
        follower_snaps.deinit(gpa);
    }
    var body: std.ArrayList(u32) = .empty;
    defer body.deinit(gpa);

    while (true) {
        const hdr = try tp.follow(gpa, &body);
        if (hdr.book_words > body.items.len or hdr.book_words % tp.rpc.record_words != 0)
            return error.Mistral5InvalidTpPayload;
        if (hdr.book_words > 0) {
            const scope = api.enter(m.s);
            defer scope.end();
            var bi: usize = 0;
            while (bi < hdr.book_words) : (bi += tp.rpc.record_words) {
                const bop = try decodeSnapBook(body.items[bi..][0..tp.rpc.record_words]);
                switch (bop) {
                    .lean => |snap_id| {
                        if (follower_snaps.getPtr(snap_id)) |cp| _ = types.callUpper("prefixLeanCheckpoint", .{@as(*types.CheckpointOpaque, @ptrCast(cp))});
                    },
                    .free => |snap_id| {
                        if (follower_snaps.fetchRemove(snap_id)) |kv| {
                            var doomed = kv.value;
                            doomed.deinit(gpa);
                        }
                    },
                }
            }
        }
        const payload = body.items[@intCast(hdr.book_words)..];
        const op = try hdr.decodeOp();
        switch (op) {
            .shutdown => return,
            .warm => if (stop_on_warm) return,
            .reset_cache => {
                var it = req_map.valueIterator();
                while (it.next()) |rp| {
                    rp.*.deinit();
                    gpa.destroy(rp.*);
                }
                req_map.clearRetainingCapacity();
                m.own.reset();
                m.own.detachOffload();
                try host.resetHost(xfm);
            },
            .prefill => {
                const frame = try readFrame(ForwardFrame, payload);
                const rid = joinU64(frame.rid_lo, frame.rid_hi);
                const goal: usize = frame.goal;
                const reset_needed = frame.reset_needed != 0;
                const n_ids: usize = frame.ids_len;
                if (payload.len - forward_frame_words < n_ids) return error.Mistral5InvalidTpPayload;
                const ids = payload[forward_frame_words..][0..n_ids];

                const scope = api.enter(m.s);
                defer scope.end();

                var vis_arr: Arr = api.none;
                defer api.free(vis_arr);
                var vision: ?types.VisionRows = null;
                if (hdr.media_ndim > 0) {
                    if (hdr.media_ndim > 3) return error.Mistral5InvalidTpPayload;
                    const vis_bytes = std.mem.sliceAsBytes(payload[forward_frame_words + n_ids ..]);
                    const decoded = try decodeMediaDtype(hdr.media_dtype);
                    var shape: [3]c_int = .{ 0, 0, 0 };
                    var elems: usize = 1;
                    for (0..hdr.media_ndim) |i| {
                        if (hdr.media_shape[i] == 0) return error.Mistral5InvalidTpPayload;
                        shape[i] = @intCast(hdr.media_shape[i]);
                        elems = std.math.mul(usize, elems, hdr.media_shape[i]) catch return error.Mistral5InvalidTpPayload;
                    }
                    const need_bytes = std.math.mul(usize, elems, decoded.elem_bytes) catch return error.Mistral5InvalidTpPayload;
                    if (vis_bytes.len < need_bytes) return error.Mistral5InvalidTpPayload;
                    vis_arr = try api.newData(vis_bytes.ptr, shape[0..hdr.media_ndim], decoded.dt);
                    try api.eval(vis_arr);
                    vision = .{ .rows = vis_arr, .offset = hdr.media_offset };
                }

                const r = try resolveFollowerReq(gpa, m, &req_map, rid);
                if (reset_needed) r.reset();
                try m.ensureOffload(r);
                if (goal > 0) try r.reserve(@min(r.limit, goal));
                const h = try m.forward(r, ids, vision, .hidden);
                defer api.free(h);
                try api.eval(h);
            },
            .verify => {
                if (payload.len < hdr.rows or hdr.rows == 0) return error.Mistral5InvalidTpPayload;
                const rid: u64 = @as(u64, hdr.pos) | (@as(u64, hdr.arg) << 32);
                const scope = api.enter(m.s);
                defer scope.end();
                const r = try resolveFollowerReq(gpa, m, &req_map, rid);
                const ids = payload[0..hdr.rows];
                if ((hdr.flags & verify_flag_plain) != 0) {
                    const h = try m.forward(r, ids[0..1], null, .hidden);
                    defer api.free(h);
                    try api.eval(h);
                    r.verify = .{ .mark_pos = r.cache.pos, .hidden = api.none, .n = 1 };
                } else {
                    try r.beginVerify(ids);
                    errdefer r.abortVerify();
                    const h = try m.forward(r, ids, null, .hidden);
                    defer api.free(h);
                    try api.eval(h);
                }
            },
            .end => {
                const rid: u64 = @as(u64, hdr.pos) | (@as(u64, hdr.arg) << 32);
                const scope = api.enter(m.s);
                defer scope.end();
                const r = try resolveFollowerReq(gpa, m, &req_map, rid);
                try m.finishVerify(r, hdr.prev_accepted);
            },
            .begin_group => {
                if (payload.len < hdr.rows or hdr.rows == 0) return error.Mistral5InvalidTpPayload;
                const rid: u64 = @as(u64, hdr.pos) | (@as(u64, hdr.arg) << 32);
                const scope = api.enter(m.s);
                defer scope.end();
                const r = try resolveFollowerReq(gpa, m, &req_map, rid);
                try r.beginVerify(payload[0..hdr.rows]);
            },
            .drop_group => {
                const rid: u64 = @as(u64, hdr.pos) | (@as(u64, hdr.arg) << 32);
                const scope = api.enter(m.s);
                defer scope.end();
                if (rid == 0) {
                    m.own.abortVerify();
                } else if (req_map.get(rid)) |r| {
                    r.abortVerify();
                }
            },
            .forward_rows => {
                if (payload.len < 1) return error.Mistral5InvalidTpPayload;
                const count: usize = payload[0];
                if (count == 0 or count > types.max_batch) return error.Mistral5InvalidTpPayload;
                const scope = api.enter(m.s);
                defer scope.end();
                if ((hdr.flags & rows_flag_prefill) != 0) {
                    var batch: [types.max_batch]state.Group = undefined;
                    var ids_buf: [types.max_group_rows]u32 = undefined;
                    var total: usize = 0;
                    var at: usize = 1;
                    for (0..count) |i| {
                        const entry = try readFrame(ForwardPrefillGroupEntry, payload[at..]);
                        const rid = joinU64(entry.rid_lo, entry.rid_hi);
                        const goal: usize = entry.goal;
                        const do_reset = entry.do_reset != 0;
                        const n_ids: usize = entry.rows;
                        at += forward_prefill_group_entry_words;
                        if (n_ids == 0 or payload.len - at < n_ids or n_ids > ids_buf.len - total)
                            return error.Mistral5InvalidTpPayload;
                        const r = try resolveFollowerReq(gpa, m, &req_map, rid);
                        if (do_reset) r.reset();
                        try m.ensureOffload(r);
                        try r.reserve(@max(r.cache.pos + n_ids, @min(r.limit, goal)));
                        @memcpy(ids_buf[total..][0..n_ids], payload[at..][0..n_ids]);
                        batch[i] = .{ .req = r, .rows = n_ids };
                        total += n_ids;
                        at += n_ids;
                    }
                    if (at != payload.len) return error.Mistral5InvalidTpPayload;
                    const emb = try m.embed(ids_buf[0..total]);
                    defer api.free(emb);
                    const h = try fwd.forwardGroups(m, batch[0..count], emb);
                    defer api.free(h);
                    for (batch[0..count]) |g| try g.req.cache.advance(g.rows);
                    try api.eval(h);
                } else {
                    var groups_buf: [types.max_batch]state.GroupSpec = undefined;
                    var at: usize = 1;
                    for (0..count) |i| {
                        const entry = try readFrame(ForwardGroupEntry, payload[at..]);
                        const rid = joinU64(entry.rid_lo, entry.rid_hi);
                        const n_ids: usize = entry.ids_len;
                        at += forward_group_entry_words;
                        if (n_ids == 0 or payload.len - at < n_ids) return error.Mistral5InvalidTpPayload;
                        const r = try resolveFollowerReq(gpa, m, &req_map, rid);
                        groups_buf[i] = .{ .req = r, .ids = payload[at..][0..n_ids] };
                        at += n_ids;
                    }
                    if (at != payload.len) return error.Mistral5InvalidTpPayload;
                    const h = try m.joinHidden(groups_buf[0..count], false);
                    defer api.free(h);
                    try api.eval(h);
                }
            },
            .drop_req => {
                const rid: u64 = @as(u64, hdr.pos) | (@as(u64, hdr.arg) << 32);
                if (req_map.fetchRemove(rid)) |kv| {
                    kv.value.deinit();
                    gpa.destroy(kv.value);
                }
            },
            .restore_state => {
                const sub = std.enums.fromInt(RestoreSub, hdr.flags) orelse return error.Mistral5InvalidTpPayload;
                const scope = api.enter(m.s);
                defer scope.end();
                switch (sub) {
                    .snap_take => {
                        var want_peer_gdp = false;
                        var collective_entered = false;
                        followSnapTake(gpa, m, &req_map, &follower_snaps, payload, &want_peer_gdp, &collective_entered) catch |err| {
                            if (want_peer_gdp and !collective_entered) {
                                var abort_b = [1]u8{0};
                                _ = tp.allGatherBytes(gpa, &abort_b, 0) catch {};
                                tp.markLostWith(err, "mistral5_snap_take_pre_allgather");
                            }
                            return err;
                        };
                    },
                    .snap_restore => {
                        const w = try decodeSnapRestore(payload);
                        const cp = follower_snaps.getPtr(w.cp_snap_id) orelse return error.Mistral5InvalidTpPayload;
                        const rows_cp = if (!cp.lean)
                            cp
                        else
                            follower_snaps.getPtr(w.rows_snap_id) orelse return error.Mistral5InvalidTpPayload;
                        const r = try resolveFollowerReq(gpa, m, &req_map, w.rid);
                        r.reset();
                        try m.ensureOffload(r);
                        try types.callUpper("prefixInstall", .{ @as(*types.RequestOpaque, @ptrCast(r)), @as(*const types.CheckpointOpaque, @ptrCast(cp)), @as(*const types.CheckpointOpaque, @ptrCast(rows_cp)) });
                        if (api.streamIsGpu(m.s)) try api.asyncEval(&.{});
                    },
                    .disk_restore => {
                        var collective_done = false;
                        followDiskRestore(gpa, m, &req_map, payload, &collective_done) catch |err| {
                            if (!collective_done) {
                                tp.markLostWith(err, "mistral5_disk_restore_follower");
                            }
                            return err;
                        };
                    },
                }
            },
            .draft, .draft_batch, .finish_group, .reserve_req => return error.Mistral5InvalidTpPayload,
        }
    }
}

// ── Pure-Host Unit Tests ─────────────────────────────────────────────────────────────────────────

fn cpuFwht128Inplace(buf: []f32) void {
    std.debug.assert(buf.len == 128);
    var stride: usize = 1;
    while (stride < 128) : (stride <<= 1) {
        var j: usize = 0;
        while (j < 128) : (j += stride << 1) {
            for (0..stride) |i| {
                const a = buf[j + i];
                const b = buf[j + i + stride];
                buf[j + i] = a + b;
                buf[j + i + stride] = a - b;
            }
        }
    }
    const norm: f32 = 0.08838834764831845;
    for (buf) |*v| v.* *= norm;
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToBf16Rne(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb = (u >> 16) & 1;
    const rounded = u +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

test "mistral5 TP sliceColFast6G1 preserves bit-exact blocks and zero-padded tail metadata" {
    const t = std.testing;
    const alloc = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x5A1C_E601);
    const rng = prng.random();

    for ([_]struct { full_k: usize, g_lo: usize, g_hi: usize, n_rows: usize }{
        // Nano GDP wo: K=1536 -> 768 (G=12 -> 6, 6 % 4 == 2 tail padding!)
        .{ .full_k = 1536, .g_lo = 0, .g_hi = 6, .n_rows = 5 },
        .{ .full_k = 1536, .g_lo = 6, .g_hi = 12, .n_rows = 5 },
        // Nano DSA wo / shared w2: K=4096 -> 2048 (G=32 -> 16)
        .{ .full_k = 4096, .g_lo = 0, .g_hi = 16, .n_rows = 3 },
        .{ .full_k = 4096, .g_lo = 16, .g_hi = 32, .n_rows = 3 },
        // Odd group slice: K=1536 -> 384 (G=12 -> 3, 3 % 4 == 3)
        .{ .full_k = 1536, .g_lo = 3, .g_hi = 6, .n_rows = 2 },
    }) |case| {
        const full_g = case.full_k / 128;
        const local_g = case.g_hi - case.g_lo;
        const src_words = fast6_tables.wordsForK(case.full_k);
        const dst_words = fast6_tables.wordsForK(local_g * 128);
        try t.expectEqual(local_g * 128, fast6_tables.kFromWords(dst_words).?);

        const src = try alloc.alloc(u32, case.n_rows * src_words);
        defer alloc.free(src);
        for (src) |*w| w.* = rng.int(u32);

        const dst = try alloc.alloc(u32, case.n_rows * dst_words);
        defer alloc.free(dst);
        @memset(dst, 0xDEAD_BEEF);

        try sliceColFast6G1(dst, src, case.n_rows, case.full_k, case.g_lo, case.g_hi);

        for (0..case.n_rows) |r| {
            const s_row = src[r * src_words ..][0..src_words];
            const d_row = dst[r * dst_words ..][0..dst_words];
            const s_meta = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(s_row[24 * full_g ..]));
            const d_meta = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(d_row[24 * local_g ..]));

            // Every decoded 128-element block must match bit-for-bit.
            for (0..local_g) |lg| {
                const fg = case.g_lo + lg;
                var q_ref: [128]i8 = undefined;
                var q_got: [128]i8 = undefined;
                fast6_tables.decodeBlock128(s_row[24 * fg ..][0..24], s_meta[fg], &q_ref);
                fast6_tables.decodeBlock128(d_row[24 * lg ..][0..24], d_meta[lg], &q_got);
                try t.expectEqualSlices(i8, &q_ref, &q_got);
            }
            // Tail padding u16 entries past local_g must be strictly zero.
            const pad_len = (dst_words - 24 * local_g) * 2;
            for (local_g..pad_len) |p| {
                try t.expectEqual(@as(u16, 0), d_meta[p]);
            }
        }
    }

    // Invalid geometry rejected.
    var tiny_src: [26]u32 = @splat(0);
    var tiny_dst: [26]u32 = @splat(0);
    try expectError(error.InvalidWeightShape, sliceColFast6G1(&tiny_dst, &tiny_src, 1, 128, 1, 1));
    try expectError(error.InvalidWeightShape, sliceColFast6G1(&tiny_dst, &tiny_src, 1, 128, 0, 2));
    try expectError(error.InvalidWeightShape, sliceColFast6G1(&tiny_dst, &tiny_src, 1, 130, 0, 1));
}

test "mistral5 TP sliceRowContig and sliceColContig handle BF16, FAST8 (weight + group-major scales), and MXFP8" {
    const t = std.testing;
    // BF16 [4, 6] -> row slice [2..4), col slice [2..5).
    var bf_src: [24]u16 = undefined;
    for (&bf_src, 0..) |*v, i| v.* = @intCast(i + 1);

    var bf_rows: [12]u16 = undefined;
    try sliceRowContig(std.mem.sliceAsBytes(&bf_rows), std.mem.sliceAsBytes(&bf_src), 2, 6, 2, 4);
    try t.expectEqualSlices(u16, bf_src[12..24], &bf_rows);

    var bf_cols: [12]u16 = undefined;
    try sliceColContig(std.mem.sliceAsBytes(&bf_cols), std.mem.sliceAsBytes(&bf_src), 2, 4, 6, 2, 5);
    for (0..4) |r| {
        try t.expectEqualSlices(u16, bf_src[r * 6 + 2 ..][0..3], bf_cols[r * 3 ..][0..3]);
    }

    // FAST8: weight [N=4, K=256] i8, scales [G=2, N=4] f16 (group-major!).
    var f8_w: [4 * 256]u8 = undefined;
    for (&f8_w, 0..) |*b, i| b.* = @truncate(i *% 37 +% 3);
    var f8_s: [2 * 4]u16 = .{ 10, 11, 12, 13, 20, 21, 22, 23 };

    // Rank 1 N-slice [2..4): weight rows [2..4), scales cols [2..4)!
    var f8_w_n: [2 * 256]u8 = undefined;
    try sliceRowContig(&f8_w_n, &f8_w, 1, 256, 2, 4);
    try t.expectEqualSlices(u8, f8_w[512..1024], &f8_w_n);
    var f8_s_n: [2 * 2]u16 = undefined;
    try sliceColContig(std.mem.sliceAsBytes(&f8_s_n), std.mem.sliceAsBytes(&f8_s), 2, 2, 4, 2, 4);
    try t.expectEqualSlices(u16, &.{ 12, 13, 22, 23 }, &f8_s_n);

    // Rank 1 K-slice [128..256): weight cols [128..256), scales rows [1..2)!
    var f8_w_k: [4 * 128]u8 = undefined;
    try sliceColContig(&f8_w_k, &f8_w, 1, 4, 256, 128, 256);
    for (0..4) |r| try t.expectEqualSlices(u8, f8_w[r * 256 + 128 ..][0..128], f8_w_k[r * 128 ..][0..128]);
    var f8_s_k: [1 * 4]u16 = undefined;
    try sliceRowContig(std.mem.sliceAsBytes(&f8_s_k), std.mem.sliceAsBytes(&f8_s), 2, 4, 1, 2);
    try t.expectEqualSlices(u16, &.{ 20, 21, 22, 23 }, &f8_s_k);
}

test "mistral5 TP ShardInfo.fromConfig validates Nano-95B and Flash-422B across TP1/TP2/TP4" {
    const t = std.testing;
    const fixtures = @import("mistral5_fixtures.zig");
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const nano = try cfg.Config.parseParamsJson(a, fixtures.config);
    const s1 = try ShardInfo.fromConfig(&nano, 0, 1);
    try t.expect(!s1.isActive());
    try t.expectEqual(@as(u32, 16), s1.local_n_heads);
    try t.expectEqual(@as(u32, 24), s1.local_gdp_heads);
    try t.expectEqual(@as(u32, 12288), s1.local_hidden_dim);
    try t.expectEqual(@as(u32, 4096), s1.local_shared_hidden);
    try t.expectEqual(@as(u32, 512), s1.local_num_experts);
    try t.expectEqual(@as(u32, 0), s1.expert_lo);
    try t.expectEqual(@as(u32, 512), s1.expert_hi);

    const r0 = try ShardInfo.fromConfig(&nano, 0, 2);
    const r1 = try ShardInfo.fromConfig(&nano, 1, 2);
    try t.expect(r0.isActive() and !r0.isFollower());
    try t.expect(r1.isActive() and r1.isFollower());
    try t.expectEqual(@as(u32, 8), r0.local_n_heads);
    try t.expectEqual(@as(u32, 12), r0.local_gdp_heads);
    try t.expectEqual(@as(u32, 6144), r0.local_hidden_dim);
    try t.expectEqual(@as(u32, 2048), r0.local_shared_hidden);
    try t.expectEqual(@as(u32, 256), r0.local_num_experts);
    try t.expectEqual(@as(u32, 0), r0.expert_lo);
    try t.expectEqual(@as(u32, 256), r0.expert_hi);
    try t.expectEqual(@as(u32, 256), r1.local_num_experts);
    try t.expectEqual(@as(u32, 256), r1.expert_lo);
    try t.expectEqual(@as(u32, 512), r1.expert_hi);
    try t.expectEqual(@as(u32, 8), r1.q_head_lo);
    try t.expectEqual(@as(u32, 12), r1.gdp_head_lo);
    try t.expectEqual(@as(u32, 6144), r1.hidden_lo);
    try t.expectEqual(@as(u32, 2048), r1.shared_lo);

    // Local config on follower drops MTP while keeping full expert_hidden_dim & top_k.
    const c_loc0 = r0.localConfig(nano);
    const c_loc1 = r1.localConfig(nano);
    try t.expect(c_loc0.mtp != null);
    try t.expect(c_loc1.mtp == null);
    try t.expectEqual(@as(u32, 8), c_loc1.n_heads);
    try t.expectEqual(@as(u32, 12), c_loc1.gdp.n_v_heads);
    try t.expectEqual(@as(u32, 6144), c_loc1.hidden_dim);
    try t.expectEqual(nano.moe.expert_hidden_dim, c_loc1.moe.expert_hidden_dim);
    try t.expectEqual(nano.moe.top_k, c_loc1.moe.top_k);

    // TP4 on Nano: 512 experts split 128 per rank.
    var total_exp: u32 = 0;
    for (0..4) |rk| {
        const s4 = try ShardInfo.fromConfig(&nano, @intCast(rk), 4);
        total_exp += s4.local_num_experts;
        try t.expectEqual(@as(u32, 128), s4.local_num_experts);
        try t.expectEqual(@as(u32, @intCast(rk)) * 128, s4.expert_lo);
        try t.expectEqual(@as(u32, 4), s4.local_n_heads);
        try t.expectEqual(@as(u32, 6), s4.local_gdp_heads);
    }
    try t.expectEqual(@as(u32, 512), total_exp);

    // Flash-422B TP2 and TP4.
    const flash = try cfg.Config.parseParamsJson(a, fixtures.flash_config);
    const f1 = try ShardInfo.fromConfig(&flash, 1, 2);
    try t.expectEqual(flash.n_heads / 2, f1.local_n_heads);
    try t.expectEqual(flash.gdp.n_v_heads / 2, f1.local_gdp_heads);
    try t.expectEqual(flash.hidden_dim / 2, f1.local_hidden_dim);
    try t.expectEqual(@as(u32, 256), f1.local_num_experts);
    try t.expectEqual(@as(u32, 256), f1.expert_lo);
    try t.expectEqual(@as(u32, 512), f1.expert_hi);
    const f3_tp4 = try ShardInfo.fromConfig(&flash, 3, 4);
    try t.expectEqual(@as(u32, 128), f3_tp4.local_num_experts);
    try t.expectEqual(@as(u32, 384), f3_tp4.expert_lo);
    try t.expectEqual(@as(u32, 512), f3_tp4.expert_hi);

    // Invalid TP sizes / ranks rejected.
    try expectError(error.SushiTpGeometry, ShardInfo.fromConfig(&nano, 0, 0));
    try expectError(error.SushiTpGeometry, ShardInfo.fromConfig(&nano, 2, 2));
    try expectError(error.SushiTpGeometry, ShardInfo.fromConfig(&nano, 0, 3));
}

test "mistral5 ModelConfig tpSlicePlan, tpConfigDigest, and expertGeometry guard" {
    const t = std.testing;
    const fixtures = @import("mistral5_fixtures.zig");
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const nano = try cfg.Config.parseParamsJson(a, fixtures.config);

    var mc: ModelConfig = .{
        .model_type = "mistral5",
        .num_hidden_layers = nano.n_blocks,
        .hidden_size = nano.dim,
        .num_attention_heads = nano.n_heads,
        .num_key_value_heads = nano.n_kv_heads,
        .head_dim = nano.head_dim,
        .num_experts = nano.moe.num_experts,
        .num_experts_per_tok = nano.moe.top_k,
        .moe_intermediate_size = nano.moe.expert_hidden_dim,
        .has_vision = true,
        .keeps_tower = false,
        .tp = .{ .rank = 1, .size = 2 },
    };
    cfg.Config.set(&mc, nano);

    const pl = (try mc.tpSlicePlan()).?;
    try t.expectEqual(@as(u32, 1), pl.rank);
    try t.expectEqual(@as(u32, 2), pl.size);
    try t.expect(pl.replicate_drafter_rank0);

    // Mistral 5 shards routed experts by expert ID [e_lo..e_hi) with full intermediate width!
    const geom = try mc.checkedExpertGeometry();
    try t.expectEqual(nano.moe.expert_hidden_dim, geom.intermediate);
    try t.expectEqual(@as(?@import("../expert_quant.zig").TpMoeSlice, null), geom.tp_moe_slice);
    try t.expectEqual(@as(u16, 256), geom.experts);
    try t.expectEqual(@as(?@import("../expert_quant.zig").TpExpertRange, .{ .lo = 256, .hi = 512, .total = 512 }), geom.tp_expert_range);

    // Flash-422B at TP1/TP2/TP4 passes checkedExpertGeometry with exact expert-ID ranges.
    const flash = try cfg.Config.parseParamsJson(a, fixtures.flash_config);
    var mc_flash: ModelConfig = .{
        .model_type = "mistral5",
        .num_hidden_layers = flash.n_blocks,
        .hidden_size = flash.dim,
        .num_attention_heads = flash.n_heads,
        .num_key_value_heads = flash.n_kv_heads,
        .head_dim = flash.head_dim,
        .num_experts = flash.moe.num_experts,
        .num_experts_per_tok = flash.moe.top_k,
        .moe_intermediate_size = flash.moe.expert_hidden_dim,
    };
    cfg.Config.set(&mc_flash, flash);
    for ([_]struct { rk: u32, sz: u32, want_e: u16, lo: u16, hi: u16 }{
        .{ .rk = 0, .sz = 1, .want_e = 512, .lo = 0, .hi = 512 },
        .{ .rk = 0, .sz = 2, .want_e = 256, .lo = 0, .hi = 256 },
        .{ .rk = 1, .sz = 2, .want_e = 256, .lo = 256, .hi = 512 },
        .{ .rk = 2, .sz = 4, .want_e = 128, .lo = 256, .hi = 384 },
    }) |tc| {
        mc_flash.tp = .{ .rank = tc.rk, .size = tc.sz };
        const g = try mc_flash.checkedExpertGeometry();
        try t.expectEqual(tc.want_e, g.experts);
        try t.expectEqual(flash.moe.expert_hidden_dim, g.intermediate);
        if (tc.sz > 1) {
            try t.expectEqual(@as(?@import("../expert_quant.zig").TpExpertRange, .{ .lo = tc.lo, .hi = tc.hi, .total = 512 }), g.tp_expert_range);
        } else {
            try t.expectEqual(@as(?@import("../expert_quant.zig").TpExpertRange, null), g.tp_expert_range);
        }
    }

    // tpConfigDigest must be identical across rank 0 (keeps_tower=true) and rank 1 (keeps_tower=false)
    // when vision intent matches, and sensitive to vision overrides and mistral5 fields.
    const d_r1 = mc.tpConfigDigest();
    mc.tp.rank = 0;
    mc.keeps_tower = true;
    const d_r0 = mc.tpConfigDigest();
    try t.expectEqualSlices(u8, &d_r0, &d_r1);

    mc.overrides.vision = false;
    const d_novis = mc.tpConfigDigest();
    try t.expect(!std.mem.eql(u8, &d_r0, &d_novis));
    mc.overrides.vision = null;

    cfg.Config.ofMut(&mc).?.gdp.n_v_heads = 20;
    const d_changed = mc.tpConfigDigest();
    try t.expect(!std.mem.eql(u8, &d_r0, &d_changed));
    cfg.Config.ofMut(&mc).?.gdp.n_v_heads = nano.gdp.n_v_heads;

    // Newly hashed config fields (per-layer pattern, gdp.lower_bound, moe.routed_scale, expert_streaming, hybrid_probe).
    cfg.Config.ofMut(&mc).?.gdp.lower_bound = -20.0;
    try t.expect(!std.mem.eql(u8, &d_r0, &mc.tpConfigDigest()));
    cfg.Config.ofMut(&mc).?.gdp.lower_bound = nano.gdp.lower_bound;

    cfg.Config.ofMut(&mc).?.moe.routed_scale = 2.0;
    try t.expect(!std.mem.eql(u8, &d_r0, &mc.tpConfigDigest()));
    cfg.Config.ofMut(&mc).?.moe.routed_scale = nano.moe.routed_scale;

    mc.expert_streaming = true;
    try t.expect(!std.mem.eql(u8, &d_r0, &mc.tpConfigDigest()));
    mc.expert_streaming = false;

    cfg.Config.ofMut(&mc).?.layers_buf[0].ffn = .none;
    try t.expect(!std.mem.eql(u8, &d_r0, &mc.tpConfigDigest()));
    cfg.Config.ofMut(&mc).?.layers_buf[0].ffn = nano.layers_buf[0].ffn;

    // Comptime-exhaustive TpDigestFields also covers max_pos, unemb_fp32, mtp/vision sub-fields, and sublayer_buf
    // while ignoring inactive tail slots past n_blocks/n_sublayers.
    cfg.Config.ofMut(&mc).?.max_pos += 1;
    try t.expect(!std.mem.eql(u8, &d_r0, &mc.tpConfigDigest()));
    cfg.Config.ofMut(&mc).?.max_pos = nano.max_pos;

    cfg.Config.ofMut(&mc).?.unemb_fp32 = !nano.unemb_fp32;
    try t.expect(!std.mem.eql(u8, &d_r0, &mc.tpConfigDigest()));
    cfg.Config.ofMut(&mc).?.unemb_fp32 = nano.unemb_fp32;

    if (cfg.Config.ofMut(&mc).?.mtp) |*mtp| {
        const orig_depth = mtp.depth;
        mtp.depth += 1;
        try t.expect(!std.mem.eql(u8, &d_r0, &mc.tpConfigDigest()));
        mtp.depth = orig_depth;
    }

    if (cfg.Config.ofMut(&mc).?.vision) |*vis| {
        const orig_patch = vis.patch_size;
        vis.patch_size += 1;
        try t.expect(!std.mem.eql(u8, &d_r0, &mc.tpConfigDigest()));
        vis.patch_size = orig_patch;
    }

    if (nano.n_blocks < cfg.max_blocks) {
        cfg.Config.ofMut(&mc).?.layers_buf[nano.n_blocks].block_idx = 999;
        try t.expectEqualSlices(u8, &d_r0, &mc.tpConfigDigest());
        cfg.Config.ofMut(&mc).?.layers_buf[nano.n_blocks] = .{};
    }
}

test "mistral5 TP KGrainOffset native sm64Sign seeding restores exact rotated dot product on rank > 0" {
    const t = std.testing;
    const alloc = t.allocator;
    const KGrainOffset = tp.KGrainOffset;
    var prng = std.Random.DefaultPrng.init(0x5164_F1A7);
    const rng = prng.random();

    for ([_]struct { full_k: usize, k_lo: u32, local_k: usize }{
        .{ .full_k = 1536, .k_lo = 0, .local_k = 768 }, // Rank 0
        .{ .full_k = 1536, .k_lo = 768, .local_k = 768 }, // Nano GDP wo (grain=6)
        .{ .full_k = 4096, .k_lo = 2048, .local_k = 2048 }, // Nano DSA wo / shared w2 (grain=16)
        .{ .full_k = 12288, .k_lo = 6144, .local_k = 6144 }, // Nano Dense w2 (grain=48)
    }) |case| {
        const k_off = try KGrainOffset.checkedFromElements(case.k_lo);
        const k_base: usize = @intCast(k_off.elements());
        try t.expectEqual(@as(usize, case.k_lo), k_base);

        const x_full = try alloc.alloc(f32, case.full_k);
        defer alloc.free(x_full);
        const w_full = try alloc.alloc(f32, case.full_k);
        defer alloc.free(w_full);
        for (x_full, w_full) |*xv, *wv| {
            xv.* = (rng.float(f32) - 0.5) * 2.0;
            wv.* = (rng.float(f32) - 0.5) * 2.0;
        }

        // True partial dot product over [k_lo .. k_lo + local_k).
        var expected: f64 = 0.0;
        for (0..case.local_k) |j| {
            expected += @as(f64, x_full[k_base + j]) * @as(f64, w_full[k_base + j]);
        }

        // Pre-rotated weight stored in checkpoint: block-wise FWHT128(sm64Sign(k_base + j) * w).
        // Runtime seeds sm64Sign(k_off.elements() + j) natively — verify exact match vs FP64 dot
        // AND bit-exact identity against the legacy sign_fix(j) * sm64Sign(j) cancellation.
        var got: f64 = 0.0;
        var g: usize = 0;
        while (g < case.local_k) : (g += 128) {
            var w_blk: [128]f32 = undefined;
            var x_blk: [128]f32 = undefined;
            var legacy_blk: [128]f32 = undefined;
            for (0..128) |i| {
                const j = g + i;
                const s_global = sm64Sign(k_base + j);
                w_blk[i] = s_global * w_full[k_base + j];
                x_blk[i] = s_global * x_full[k_base + j];
                const sign_fix: f32 = if (sm64Sign(j) == s_global) 1.0 else -1.0;
                legacy_blk[i] = sm64Sign(j) * (x_full[k_base + j] * sign_fix);
            }
            cpuFwht128Inplace(&w_blk);
            cpuFwht128Inplace(&x_blk);
            cpuFwht128Inplace(&legacy_blk);
            for (0..128) |i| {
                try t.expectEqual(x_blk[i], legacy_blk[i]);
                got += @as(f64, x_blk[i]) * @as(f64, w_blk[i]);
            }
        }
        try t.expectApproxEqAbs(expected, got, 1e-4);
    }
}

test "mistral5 TP fused MoE top-k split [0..5)+[5..10) matches full [0..10) and hits sumFixed buckets" {
    const t = std.testing;
    // Bucket geometry check for Nano (dim=3072, latent=768 -> packed=3840 BF16):
    // T=1 -> 7,680 B (Bucket 0 <= 16 KiB), T=8 -> exact 61,440 B (Bucket 1 <= 64 KiB).
    const dim: usize = 3072;
    const latent: usize = 768;
    const packed_cols = dim + latent;
    try t.expectEqual(@as(usize, 7680), 1 * packed_cols * 2);
    try t.expectEqual(@as(usize, 61440), 8 * packed_cols * 2);

    var prng = std.Random.DefaultPrng.init(0xA0E5_7002);
    const rng = prng.random();
    const topk: usize = 10;
    const eps: f32 = 1e-5;

    var weights: [topk]f32 = undefined;
    var w_sum: f32 = 0;
    for (&weights) |*w| {
        w.* = 0.05 + rng.float(f32);
        w_sum += w.*;
    }
    for (&weights) |*w| w.* = (w.* / w_sum) * 3.16;

    var vals: [topk][latent]f32 = undefined;
    for (&vals) |*row| for (row) |*v| {
        v.* = (rng.float(f32) - 0.5) * 2.0;
    };
    var norm_w: [latent]u16 = undefined;
    for (&norm_w) |*nw| nw.* = f32ToBf16Rne(0.5 + rng.float(f32));

    // Reference: full sum across k=0..10, cast to BF16, RMS norm (exact mix_source math).
    var full_bf: [latent]f32 = undefined;
    var full_ss: f32 = 0;
    for (0..latent) |c| {
        var acc: f32 = 0;
        for (0..topk) |k| acc += weights[k] * vals[k][c];
        full_bf[c] = bf16ToF32(f32ToBf16Rne(acc));
        full_ss += full_bf[c] * full_bf[c];
    }
    const full_inv = 1.0 / @sqrt(full_ss / @as(f32, @floatFromInt(latent)) + eps);

    // TP2 split: rank 0 sums k=0..5 -> BF16, rank 1 sums k=5..10 -> BF16, AllReduce sums in BF16 -> RMS norm.
    var tp_bf: [latent]f32 = undefined;
    var tp_ss: f32 = 0;
    for (0..latent) |c| {
        var acc0: f32 = 0;
        var acc1: f32 = 0;
        for (0..5) |k| acc0 += weights[k] * vals[k][c];
        for (5..10) |k| acc1 += weights[k] * vals[k][c];
        const b0 = bf16ToF32(f32ToBf16Rne(acc0));
        const b1 = bf16ToF32(f32ToBf16Rne(acc1));
        tp_bf[c] = bf16ToF32(f32ToBf16Rne(b0 + b1));
        tp_ss += tp_bf[c] * tp_bf[c];
    }
    const tp_inv = 1.0 / @sqrt(tp_ss / @as(f32, @floatFromInt(latent)) + eps);

    var max_err: f32 = 0;
    for (0..latent) |c| {
        const sc = bf16ToF32(norm_w[c]);
        const ref_out = bf16ToF32(f32ToBf16Rne(full_bf[c] * full_inv)) * sc;
        const tp_out = bf16ToF32(f32ToBf16Rne(tp_bf[c] * tp_inv)) * sc;
        max_err = @max(max_err, @abs(ref_out - tp_out));
    }
    // At most ~2-3 BF16 ULPs across the partial BF16 AllReduce + RMS norm.
    try t.expect(max_err < 0.05);
}

test "mistral5 TP2 Plan.initWithShard and ModelWeights.initWithShard account for all tensors on rank 0 and rank 1" {
    const t = std.testing;
    const fixtures = @import("mistral5_fixtures.zig");
    const store_mod = @import("mistral5_store.zig");
    const schema = @import("mistral5_weights.zig");
    const mw = @import("../model_weights.zig");

    const Headers = struct {
        src: *store_mod.Source,
        pub fn skipTrunkExperts(_: *const @This()) bool {
            return true;
        }
        pub fn get(self: *@This(), p: []const u8, name: []const u8, shape: []const c_int, kind: schema.Kind) !Arr {
            const a = self.src.arena.allocator();
            const wire: @import("../safetensors.zig").WireDtype = switch (kind) {
                .bf16 => .bf16,
                .i32 => .i32,
                .f16 => .f16,
                .i8 => .i8,
                .fp8 => .f8_e4m3,
                .scale => .f8_e8m0,
                .widen, .f32 => .f32,
                .u32 => .u32,
                .u16 => .u16,
                .u8, .experts => .u8,
            };
            if (kind == .experts) {
                const count: usize = @intCast(shape[0]);
                const tail = name["experts.".len..];
                var elem_bytes: usize = wire.itemSize();
                for (shape[1..]) |n| elem_bytes *= @intCast(n);
                for (0..count) |id| {
                    const key = try std.fmt.allocPrint(a, "{s}experts.{d}.{s}", .{ p, id, tail });
                    try self.src.entries.put(a, key, .{
                        .fd = -1,
                        .offset = 0,
                        .entry = .{ .key = key, .shape = try a.dupe(c_int, shape[1..]), .wire_dtype = wire, .dtype = kind.dtype(), .offset = 0, .nbytes = elem_bytes },
                    });
                }
                return api.none;
            }
            const key = try std.mem.concat(a, u8, &.{ p, name });
            var nbytes: usize = wire.itemSize();
            for (shape) |n| nbytes *= @intCast(n);
            try self.src.entries.put(a, key, .{
                .fd = -1,
                .offset = 0,
                .entry = .{ .key = key, .shape = try a.dupe(c_int, shape), .wire_dtype = wire, .dtype = kind.dtype(), .offset = 0, .nbytes = nbytes },
            });
            return api.none;
        }
    };

    // Test across BF16, MXFP8, FAST8, and FAST6-G1 (with skip_trunk_experts = true so MTP experts remain dense).
    for ([_]struct { fp8: bool, pack: ?cfg.PackConfig }{
        .{ .fp8 = false, .pack = null },
        .{ .fp8 = true, .pack = null },
        .{ .fp8 = false, .pack = .{ .trunk_codec = .fast8, .expert_format = .mxfp4 } },
        .{ .fp8 = false, .pack = .{ .trunk_codec = .fast6_g1, .expert_format = .mxfp4 } },
    }) |case| {
        var src = store_mod.Source{ .io = t.io, .arena = .init(t.allocator) };
        defer src.deinit();
        const a = src.arena.allocator();
        var c = try cfg.Config.parseParamsJson(a, fixtures.config);
        c.fp8_trunk = case.fp8;
        c.pack = case.pack;
        // For synthetic header generation, omit MTP experts when pack != null (ragged/pair1 headers need on-disk metadata).
        if (case.pack != null) c.mtp = null;
        var headers = Headers{ .src = &src };
        var dummy = try schema.describe(a, &c, &headers, true);
        dummy.deinit(a);
        try schema.describeVision(&c, &headers);
        src.has_vision = true;

        for ([_]u32{ 0, 1 }) |rk| {
            const shard = try ShardInfo.fromConfig(&c, rk, 2);
            const plan = try store_mod.Plan.initWithShard(&src, &c, true, true, shard);
            try t.expectEqual(src.entries.count(), plan.consumed);

            var weights = mw.Weights.init(a);
            for (plan.outputs.items) |out| {
                const tens = try a.create(api.core_mod.Tensor);
                tens.* = .{ .store = undefined, .offset = 0, .dtype = out.kind.dtype(), .ndim = @intCast(out.shape.len), .shape = undefined, .strides = undefined };
                @memcpy(tens.shape[0..out.shape.len], out.shape);
                try weights.map.putNoClobber(out.name, api.core_mod.handle(tens));
            }
            var bound = try schema.ModelWeights.initWithShard(a, &c, &weights, !shard.isFollower(), true, shard);
            defer bound.deinit(a);

            // Rank 0 keeps MTP (full 16 Q heads, full 4096 shared hidden); Rank 1 skips MTP & vision!
            if (rk == 0) {
                try t.expectEqual(c.mtp != null, bound.mtp != null);
                try t.expect(bound.has_vision);
                if (bound.mtp) |mt| {
                    try t.expectEqual(@as(c_int, 4096), api.getShape(mt.attention.wo.weight)[1]);
                    try t.expectEqual(@as(c_int, 4096), api.getShape(mt.moe.shared_experts.w1.weight)[0]);
                }
            } else {
                try t.expect(bound.mtp == null);
                try t.expect(!bound.has_vision);
            }

            // Trunk GDP, DSA, Dense, and Shared MoE weights must be strictly halved!
            const gdp_wo = bound.blocks[0].attention.gdp.wo;
            const expected_gdp_k: c_int = if (case.pack != null and case.pack.?.trunk_codec == .fast6_g1)
                schema.fast6Words(768)
            else
                768;
            try t.expectEqual(expected_gdp_k, api.getShape(gdp_wo.weight)[1]);
            try t.expectEqual(@as(c_int, 768), api.getShape(bound.blocks[0].attention.gdp.o_norm)[0]);
            try t.expectEqual(@as(c_int, 12), api.getShape(bound.blocks[0].attention.gdp.A_log)[0]);
            try t.expectEqual(@as(c_int, 6144), api.getShape(bound.blocks[0].ffn.dense.w1.weight)[0]);
        }
    }
}

test "mistral5 TP snap_take, snap_restore, and snap_free/snap_lean wire round-trip and validation" {
    const t = std.testing;

    // snap_take round-trip (64-bit rid, 64-bit snap_id, pos, want_kv).
    const take_in: SnapTakeWire = .{
        .rid = 0x1122_3344_5566_7788,
        .snap_id = 0x99AA_BBCC_DDEE_FF01,
        .pos = 20245,
        .want_kv = true,
    };
    const take_words = encodeSnapTake(take_in);
    try t.expectEqual(take_in, try decodeSnapTake(&take_words));

    const take_no_kv: SnapTakeWire = .{ .rid = 0, .snap_id = 1, .pos = 4096, .want_kv = false, .want_peer_gdp = true };
    const take_no_kv_words = encodeSnapTake(take_no_kv);
    try t.expectEqual(take_no_kv, try decodeSnapTake(&take_no_kv_words));

    // disk_restore round-trip and validation.
    const dr_in: DiskRestoreWire = .{ .rid = 0x1234_5678_9ABC_DEF0, .pos = 20480, .gdp_bytes_per_rank = 32_972_800 };
    const dr_words = encodeDiskRestore(dr_in);
    try t.expectEqual(dr_in, try decodeDiskRestore(&dr_words));
    try expectError(error.Mistral5InvalidTpPayload, decodeDiskRestore(dr_words[0..3]));
    var bad_dr = dr_words;
    bad_dr[2] = 0;
    try expectError(error.Mistral5InvalidTpPayload, decodeDiskRestore(&bad_dr));
    bad_dr = dr_words;
    bad_dr[3] = 0;
    try expectError(error.Mistral5InvalidTpPayload, decodeDiskRestore(&bad_dr));

    // Invalid snap_take payloads rejected.
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapTake(take_words[0..5]));
    var bad_take = take_words;
    bad_take[2] = 0;
    bad_take[3] = 0;
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapTake(&bad_take));
    bad_take = take_words;
    bad_take[4] = 0;
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapTake(&bad_take));
    bad_take = take_words;
    bad_take[5] = 4;
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapTake(&bad_take));

    // snap_restore round-trip (both same-id and lean cp_id != rows_id).
    const rest_in: SnapRestoreWire = .{
        .rid = 0xCAFE_BABE_DEAD_BEEF,
        .cp_snap_id = 0x0000_0001_0000_0003,
        .rows_snap_id = 0x0000_0001_0000_0007,
    };
    const rest_words = encodeSnapRestore(rest_in);
    try t.expectEqual(rest_in, try decodeSnapRestore(&rest_words));

    // Invalid snap_restore payloads rejected.
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapRestore(rest_words[0..4]));
    var bad_rest = rest_words;
    bad_rest[2] = 0;
    bad_rest[3] = 0;
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapRestore(&bad_rest));
    bad_rest = rest_words;
    bad_rest[4] = 0;
    bad_rest[5] = 0;
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapRestore(&bad_rest));

    // Inline Book records for snap_lean (.snap_slice) and snap_free (.snap_free).
    const sid: u64 = 0x0000_0002_1234_5678;
    const lean_rec = [_]u32{ @backingInt(tp.Book.snap_slice), @truncate(sid), @truncate(sid >> 32), 0, 0 };
    const free_rec = [_]u32{ @backingInt(tp.Book.snap_free), @truncate(sid), @truncate(sid >> 32), 0, 0 };
    try t.expectEqual(SnapBookOp{ .lean = sid }, try decodeSnapBook(&lean_rec));
    try t.expectEqual(SnapBookOp{ .free = sid }, try decodeSnapBook(&free_rec));

    // Invalid Book records rejected (wrong length, unknown tag, unsupported book op, zero id, nonzero pad).
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapBook(free_rec[0..4]));
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapBook(&.{ 99, 1, 0, 0, 0 }));
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapBook(&.{ @backingInt(tp.Book.arm), 1, 0, 0, 0 }));
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapBook(&.{ @backingInt(tp.Book.snap_free), 0, 0, 0, 0 }));
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapBook(&.{ @backingInt(tp.Book.snap_free), 1, 0, 1, 0 }));

    // Extern wire frame exact little-endian word layout parity (ForwardFrame, ForwardGroupEntry, ForwardPrefillGroupEntry).
    const rid: u64 = 0xDEAD_BEEF_1234_5678;
    const rid_s = splitU64(rid);
    var fwd_buf: [forward_frame_words]u32 = undefined;
    writeFrame(ForwardFrame, &fwd_buf, .{
        .rid_lo = rid_s.lo,
        .rid_hi = rid_s.hi,
        .goal = 4096,
        .reset_needed = 1,
        .ids_len = 17,
    });
    try t.expectEqualSlices(u32, &.{ 0x1234_5678, 0xDEAD_BEEF, 4096, 1, 17 }, &fwd_buf);
    const fwd_dec = try readFrame(ForwardFrame, &fwd_buf);
    try t.expectEqual(rid, joinU64(fwd_dec.rid_lo, fwd_dec.rid_hi));
    try t.expectEqual(@as(u32, 4096), fwd_dec.goal);
    try t.expectEqual(@as(u32, 1), fwd_dec.reset_needed);
    try t.expectEqual(@as(u32, 17), fwd_dec.ids_len);
    try expectError(error.Mistral5InvalidTpPayload, readFrame(ForwardFrame, fwd_buf[0 .. forward_frame_words - 1]));

    var grp_buf: [forward_group_entry_words]u32 = undefined;
    writeFrame(ForwardGroupEntry, &grp_buf, .{ .rid_lo = rid_s.lo, .rid_hi = rid_s.hi, .ids_len = 5 });
    try t.expectEqualSlices(u32, &.{ 0x1234_5678, 0xDEAD_BEEF, 5 }, &grp_buf);
    const grp_dec = try readFrame(ForwardGroupEntry, &grp_buf);
    try t.expectEqual(rid, joinU64(grp_dec.rid_lo, grp_dec.rid_hi));
    try t.expectEqual(@as(u32, 5), grp_dec.ids_len);
    try expectError(error.Mistral5InvalidTpPayload, readFrame(ForwardGroupEntry, grp_buf[0 .. forward_group_entry_words - 1]));

    var pf_buf: [forward_prefill_group_entry_words]u32 = undefined;
    writeFrame(ForwardPrefillGroupEntry, &pf_buf, .{
        .rid_lo = rid_s.lo,
        .rid_hi = rid_s.hi,
        .goal = 8192,
        .do_reset = 1,
        .rows = 128,
    });
    try t.expectEqualSlices(u32, &.{ 0x1234_5678, 0xDEAD_BEEF, 8192, 1, 128 }, &pf_buf);
    const pf_dec = try readFrame(ForwardPrefillGroupEntry, &pf_buf);
    try t.expectEqual(rid, joinU64(pf_dec.rid_lo, pf_dec.rid_hi));
    try t.expectEqual(@as(u32, 8192), pf_dec.goal);
    try t.expectEqual(@as(u32, 1), pf_dec.do_reset);
    try t.expectEqual(@as(u32, 128), pf_dec.rows);
    try expectError(error.Mistral5InvalidTpPayload, readFrame(ForwardPrefillGroupEntry, pf_buf[0 .. forward_prefill_group_entry_words - 1]));
}

test "mistral5 TP SnapTracker refcounts shared, leaned, released, and freed checkpoints without leaks" {
    const t = std.testing;
    const a = t.allocator;

    var tracker: SnapTracker = .{};
    defer tracker.deinitForTest(a);

    // 1. Single owner: create -> lean -> release -> free.
    const id1 = try tracker.reserve(a);
    try t.expectEqual(@as(u64, 1), id1);
    try t.expectEqual(@as(usize, 1), tracker.count());
    try t.expectEqual(SnapAction.lean, tracker.markLean(id1));
    // Leaning twice is a safe no-op.
    try t.expectEqual(SnapAction.none, tracker.markLean(id1));
    try t.expectEqual(SnapAction.free, tracker.release(id1, true));
    try t.expectEqual(@as(usize, 0), tracker.count());

    // 2. Shared full checkpoint (Entry A full, Entry B clones then leans):
    //    Entry B leaning must NOT lean Rank 1 while Entry A still holds a full copy!
    const id2 = try tracker.reserve(a);
    try t.expectEqual(@as(u64, 2), id2);
    tracker.retain(id2, false); // Entry B shares full copy (total=2, full=2)
    try t.expectEqual(SnapAction.none, tracker.markLean(id2)); // Entry B leans (total=2, full=1)
    // Entry A is evicted while Entry B still keeps the lean copy -> drops last full ref, emits .lean!
    try t.expectEqual(SnapAction.lean, tracker.release(id2, false)); // (total=1, full=0)
    try t.expectEqual(@as(usize, 1), tracker.count());
    // Entry B is evicted -> drops last ref, emits .free!
    try t.expectEqual(SnapAction.free, tracker.release(id2, true));
    try t.expectEqual(@as(usize, 0), tracker.count());

    // 3. Cancel before send removes without queuing.
    const id3 = try tracker.reserve(a);
    try t.expectEqual(@as(usize, 1), tracker.count());
    tracker.cancel(id3);
    try t.expectEqual(@as(usize, 0), tracker.count());

    // 4. SSMCheckpoint TpSnapHooks integration: shareSsmCheckpoint, release(), and deinit() never double-release.
    const HookState = struct {
        var tr: SnapTracker = .{};
        var leans: usize = 0;
        var frees: usize = 0;
        fn onRetain(id: u64, is_lean: bool) callconv(.c) void {
            tr.retain(id, is_lean);
        }
        fn onRelease(id: u64, is_lean: bool) callconv(.c) void {
            switch (tr.release(id, is_lean)) {
                .none => {},
                .lean => leans += 1,
                .free => frees += 1,
            }
        }
        const hooks: trunk.SSMCheckpoint.TpSnapHooks = .{ .retain = onRetain, .release = onRelease };
    };
    HookState.tr = .{};
    HookState.leans = 0;
    HookState.frees = 0;
    defer HookState.tr.deinitForTest(a);

    const sid = try HookState.tr.reserve(a);
    var cp = trunk.SSMCheckpoint{
        .pos = 128,
        .layers = try a.alloc(trunk.SSMCacheEntrySnapshot, 0),
        .tp_snap_id = sid,
        .tp_snap_hooks = &HookState.hooks,
    };
    var cloned = try trunk.shareSsmCheckpoint(a, &cp);
    try t.expectEqual(sid, cloned.tp_snap_id);
    try t.expectEqual(@as(usize, 0), HookState.frees);

    // Calling release() then deinit() on `cp` releases once (total 2 -> 1); `cloned` still holds it.
    cp.release();
    try t.expectEqual(@as(u64, 0), cp.tp_snap_id);
    try t.expectEqual(@as(usize, 0), HookState.frees);
    cp.deinit(a);
    try t.expectEqual(@as(usize, 0), HookState.frees);
    try t.expectEqual(@as(usize, 1), HookState.tr.count());

    // Sharing a released checkpoint must NOT retain or copy tp_snap_id.
    var cloned_rel = try trunk.shareSsmCheckpoint(a, &cp);
    try t.expectEqual(@as(u64, 0), cloned_rel.tp_snap_id);
    cloned_rel.deinit(a);

    // Dropping the last live owner frees the snapshot exactly once.
    cloned.deinit(a);
    try t.expectEqual(@as(usize, 1), HookState.frees);
    try t.expectEqual(@as(usize, 0), HookState.tr.count());
}

test "mistral5 TP2 resident dense experts halve expert load bytes and account for all tensors" {
    const t = std.testing;
    const fixtures = @import("mistral5_fixtures.zig");
    const store_mod = @import("mistral5_store.zig");
    const schema = @import("mistral5_weights.zig");

    const Headers = struct {
        src: *store_mod.Source,
        pub fn skipTrunkExperts(_: *const @This()) bool {
            return false;
        }
        pub fn get(self: *@This(), p: []const u8, name: []const u8, shape: []const c_int, kind: schema.Kind) !Arr {
            const a = self.src.arena.allocator();
            const wire: @import("../safetensors.zig").WireDtype = switch (kind) {
                .bf16 => .bf16,
                .i32 => .i32,
                .f16 => .f16,
                .i8 => .i8,
                .fp8 => .f8_e4m3,
                .scale => .f8_e8m0,
                .widen, .f32 => .f32,
                .u32 => .u32,
                .u16 => .u16,
                .u8, .experts => .u8,
            };
            if (kind == .experts) {
                const count: usize = @intCast(shape[0]);
                const tail = name["experts.".len..];
                var elem_bytes: usize = wire.itemSize();
                for (shape[1..]) |n| elem_bytes *= @intCast(n);
                for (0..count) |id| {
                    const key = try std.fmt.allocPrint(a, "{s}experts.{d}.{s}", .{ p, id, tail });
                    try self.src.entries.put(a, key, .{
                        .fd = -1,
                        .offset = 0,
                        .entry = .{ .key = key, .shape = try a.dupe(c_int, shape[1..]), .wire_dtype = wire, .dtype = kind.dtype(), .offset = 0, .nbytes = elem_bytes },
                    });
                }
                return api.none;
            }
            const key = try std.mem.concat(a, u8, &.{ p, name });
            var nbytes: usize = wire.itemSize();
            for (shape) |n| nbytes *= @intCast(n);
            try self.src.entries.put(a, key, .{
                .fd = -1,
                .offset = 0,
                .entry = .{ .key = key, .shape = try a.dupe(c_int, shape), .wire_dtype = wire, .dtype = kind.dtype(), .offset = 0, .nbytes = nbytes },
            });
            return api.none;
        }
    };

    var src = store_mod.Source{ .io = t.io, .arena = .init(t.allocator) };
    defer src.deinit();
    const a = src.arena.allocator();
    var c = try cfg.Config.parseParamsJson(a, fixtures.config);
    c.mtp = null;
    var headers = Headers{ .src = &src };
    var dummy = try schema.describe(a, &c, &headers, false);
    dummy.deinit(a);

    const tp1_shard = try ShardInfo.fromConfig(&c, 0, 1);
    const tp1_plan = try store_mod.Plan.initWithShard(&src, &c, false, false, tp1_shard);
    const tp2_r0 = try store_mod.Plan.initWithShard(&src, &c, false, false, try ShardInfo.fromConfig(&c, 0, 2));
    const tp2_r1 = try store_mod.Plan.initWithShard(&src, &c, false, false, try ShardInfo.fromConfig(&c, 1, 2));

    try t.expectEqual(src.entries.count(), tp1_plan.consumed);
    try t.expectEqual(src.entries.count(), tp2_r0.consumed);
    try t.expectEqual(src.entries.count(), tp2_r1.consumed);
    var b_tp1: u64 = 0;
    for (tp1_plan.outputs.items) |o| b_tp1 += o.size;
    var b_r0: u64 = 0;
    for (tp2_r0.outputs.items) |o| b_r0 += o.size;
    var b_r1: u64 = 0;
    for (tp2_r1.outputs.items) |o| b_r1 += o.size;
    try t.expectEqual(b_r0, b_r1);
    // Sharding 512 routed experts across 2 ranks cuts total resident arena nearly in half.
    try t.expect(b_r0 * 100 < b_tp1 * 60);
    try t.expect(b_r0 * 100 > b_tp1 * 45);
}

test "mistral5 TP2 expert-ID masking matches full top-k including 0-local-route edge case" {
    const t = std.testing;
    const total_e: u32 = 512;
    const mid: u32 = 256;
    const topk: usize = 10;
    const latent: usize = 128;

    var prng = std.Random.DefaultPrng.init(0xE1D5_4A1D);
    const rng = prng.random();

    // Three token routing patterns: mixed, all-on-rank0 (0 routes on rank1), all-on-rank1 (0 routes on rank0).
    const cases = [_][topk]u32{
        .{ 3, 255, 256, 400, 17, 511, 0, 300, 128, 257 },
        .{ 0, 1, 2, 10, 20, 50, 100, 150, 200, 255 },
        .{ 256, 260, 280, 300, 350, 400, 420, 450, 500, 511 },
    };
    var weights: [topk]f32 = undefined;
    for (&weights) |*w| w.* = 0.05 + rng.float(f32) * 0.3;

    var bank: [total_e][latent]f32 = undefined;
    for (&bank) |*row| for (row) |*v| {
        v.* = (rng.float(f32) - 0.5) * 2.0;
    };

    for (cases) |ids| {
        var full: [latent]f32 = @splat(0);
        var r0: [latent]f32 = @splat(0);
        var r1: [latent]f32 = @splat(0);
        for (0..topk) |k| {
            const id = ids[k];
            const w = weights[k];
            for (0..latent) |c| {
                const prod = w * bank[id][c];
                full[c] += prod;
                if (id < mid) {
                    r0[c] += prod;
                } else {
                    r1[c] += prod;
                }
            }
        }
        for (0..latent) |c| {
            const sum_bf = bf16ToF32(f32ToBf16Rne(bf16ToF32(f32ToBf16Rne(r0[c])) + bf16ToF32(f32ToBf16Rne(r1[c]))));
            const ref_bf = bf16ToF32(f32ToBf16Rne(full[c]));
            try t.expect(!std.math.isNan(sum_bf));
            try t.expectApproxEqAbs(ref_bf, sum_bf, 0.05);
        }
    }
}
