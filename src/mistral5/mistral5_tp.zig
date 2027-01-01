//! 4-wire TB5 RDMA Tensor Parallel support for Mistral 5 (Nano-95B & Flash-422B).
//! Owned by `mistral5.o`: delegates weight slicing to `src/tp/codec_slice.zig`,
//! snapshot mirroring to `src/tp/snap_mirror.zig`, and the follower event loop to the
//! mandatory single `tp.runFollower(FollowerContract)` gateway in `expert_io_tp.o`.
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
const fwd_call = @import("mistral5_forward_call.zig");
const prefix = @import("mistral5_prefix.zig");
const expectError = @import("../test_expect.zig").expectError;

const Allocator = std.mem.Allocator;
const Arr = api.Arr;
const ModelOpaque = types.ModelOpaque;

pub const ShardInfo = types.ShardInfo;
pub const sm64Sign = tp.codec_slice.sm64Sign;
pub const sliceRowContig = tp.codec_slice.sliceRowContig;
pub const sliceColContig = tp.codec_slice.sliceColContig;

pub fn sliceColFast6G1(
    dst: []u32,
    src: []const u32,
    n_rows: usize,
    full_k: usize,
    g_lo: usize,
    g_hi: usize,
) !void {
    _ = try tp.codec_slice.sliceColFast6G1(dst, src, n_rows, full_k, g_lo, g_hi);
}

// ── Leader -> Follower RPC Wire Protocol ─────────────────────────────────────────────────────────

const verify_flag_plain: u32 = 1 << 0;
const rows_flag_prefill: u32 = 1 << 0;

pub const RestoreSub = tp.RestoreSub;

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

pub const SnapRestoreFrame = tp.rpc.SnapRestoreFrame;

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

const frameWords = tp.rpc.frameWords;
const frameToWords = tp.rpc.frameToWords;
const writeFrame = tp.rpc.writeFrame;

inline fn readFrame(comptime T: type, src: []const u32) error{Mistral5InvalidTpPayload}!T {
    return tp.rpc.readFrame(T, src) catch return error.Mistral5InvalidTpPayload;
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
    const rid = tp.packU64(w.rid);
    const sid = tp.packU64(w.snap_id);
    return frameToWords(SnapTakeFrame, .{
        .rid_lo = rid[0],
        .rid_hi = rid[1],
        .snap_id_lo = sid[0],
        .snap_id_hi = sid[1],
        .pos = @intCast(w.pos),
        .flags = .{ .want_kv = w.want_kv, .want_peer_gdp = w.want_peer_gdp },
    });
}

pub fn decodeSnapTake(payload: []const u32) error{Mistral5InvalidTpPayload}!SnapTakeWire {
    if (payload.len != snap_take_words) return error.Mistral5InvalidTpPayload;
    const f = try readFrame(SnapTakeFrame, payload);
    const snap_id = tp.unpackU64(.{ f.snap_id_lo, f.snap_id_hi });
    if (snap_id == 0 or f.pos == 0 or f.flags._pad != 0) return error.Mistral5InvalidTpPayload;
    return .{
        .rid = tp.unpackU64(.{ f.rid_lo, f.rid_hi }),
        .snap_id = snap_id,
        .pos = f.pos,
        .want_kv = f.flags.want_kv,
        .want_peer_gdp = f.flags.want_peer_gdp,
    };
}

pub fn encodeDiskRestore(w: DiskRestoreWire) [disk_restore_words]u32 {
    const rid = tp.packU64(w.rid);
    return frameToWords(DiskRestoreFrame, .{
        .rid_lo = rid[0],
        .rid_hi = rid[1],
        .pos = @intCast(w.pos),
        .gdp_bytes_per_rank = @intCast(w.gdp_bytes_per_rank),
    });
}

pub fn decodeDiskRestore(payload: []const u32) error{Mistral5InvalidTpPayload}!DiskRestoreWire {
    if (payload.len != disk_restore_words) return error.Mistral5InvalidTpPayload;
    const f = try readFrame(DiskRestoreFrame, payload);
    if (f.pos == 0 or f.gdp_bytes_per_rank == 0) return error.Mistral5InvalidTpPayload;
    return .{
        .rid = tp.unpackU64(.{ f.rid_lo, f.rid_hi }),
        .pos = f.pos,
        .gdp_bytes_per_rank = f.gdp_bytes_per_rank,
    };
}

pub fn encodeSnapRestore(w: SnapRestoreWire) [snap_restore_words]u32 {
    return tp.rpc.encodeSnapRestoreMsg(.{
        .rid = w.rid,
        .cp_snap = .{ .epoch = .invalid, .id = w.cp_snap_id },
        .rows_snap = .{ .epoch = .invalid, .id = w.rows_snap_id },
    });
}

pub fn decodeSnapRestore(payload: []const u32) error{Mistral5InvalidTpPayload}!SnapRestoreWire {
    if (payload.len != snap_restore_words) return error.Mistral5InvalidTpPayload;
    const f = try readFrame(SnapRestoreFrame, payload);
    const cp_snap_id = tp.unpackU64(.{ f.cp_snap_id_lo, f.cp_snap_id_hi });
    const rows_snap_id = tp.unpackU64(.{ f.rows_snap_id_lo, f.rows_snap_id_hi });
    if (cp_snap_id == 0 or rows_snap_id == 0) return error.Mistral5InvalidTpPayload;
    return .{
        .rid = tp.unpackU64(.{ f.rid_lo, f.rid_hi }),
        .cp_snap_id = cp_snap_id,
        .rows_snap_id = rows_snap_id,
    };
}

pub fn decodeSnapBook(rec: []const u32) error{Mistral5InvalidTpPayload}!SnapBookOp {
    if (rec.len != tp.rpc.record_words) return error.Mistral5InvalidTpPayload;
    const f = try readFrame(SnapBookFrame, rec);
    const kind = tp.rpc.decodeBook(f.kind) catch return error.Mistral5InvalidTpPayload;
    const snap_id = tp.unpackU64(.{ f.snap_id_lo, f.snap_id_hi });
    if (snap_id == 0 or f.pad0 != 0 or f.pad1 != 0) return error.Mistral5InvalidTpPayload;
    return switch (kind) {
        .snap_slice => .{ .lean = snap_id },
        .snap_free => .{ .free = snap_id },
        else => error.Mistral5InvalidTpPayload,
    };
}

// ── Per-Rank RAM Prefix-Cache Mirror Refcount Tracker (Rank 0) ──────────────────────────────────

pub const SnapAction = tp.snap_mirror.SnapAction;
pub const SnapTracker = tp.snap_mirror.SnapTracker;
pub const FollowerSnapMirror = tp.snap_mirror.SnapMirror(trunk.SSMCheckpoint);

var snap_tracker: SnapTracker = .{};

fn queueSnapAction(snap: tp.EpochedSnapId, action: SnapAction) void {
    switch (action) {
        .none => {},
        .lean => tp.leader.snapLean(snap) catch {},
        .free => tp.leader.snapFree(snap) catch {},
    }
}

fn snapHookRetain(epoch_raw: u64, id: u64, is_lean: bool) callconv(.c) void {
    snap_tracker.retain(.{ .epoch = .fromRaw(epoch_raw), .id = id }, is_lean);
}

fn snapHookRelease(epoch_raw: u64, id: u64, is_lean: bool) callconv(.c) void {
    const snap: tp.EpochedSnapId = .{ .epoch = .fromRaw(epoch_raw), .id = id };
    const action = snap_tracker.release(snap, is_lean, tp.sessionEpoch());
    queueSnapAction(snap, action);
}

pub const snap_hooks: trunk.SSMCheckpoint.TpSnapHooks = .{
    .retain = snapHookRetain,
    .release = snapHookRelease,
};

pub fn onSnapLean(snap: tp.EpochedSnapId) void {
    if (!snap.isValid()) return;
    const action = snap_tracker.markLean(snap, tp.sessionEpoch());
    queueSnapAction(snap, action);
}

pub fn canRestoreSnap(cp_snap: tp.EpochedSnapId, rows_snap: tp.EpochedSnapId) bool {
    const cur = tp.sessionEpoch();
    return snap_tracker.canRestore(cp_snap, cur) and snap_tracker.canRestore(rows_snap, cur);
}

pub fn resetSnaps() void {
    snap_tracker.resetAll();
}

pub fn reqIdOfReq(r: *const state.Request) u64 {
    if (r.is_own) return 0;
    return @intFromPtr(r);
}

pub fn reqIdOf(m: *const ModelOpaque, r: *const state.Request) u64 {
    if (r == fwd_call.modelOwnConst(m) or r.is_own) return 0;
    return @intFromPtr(r);
}

fn markLedReq(r: *state.Request) u64 {
    const rid = reqIdOfReq(r);
    if (rid != 0) r.tp_led = true;
    return rid;
}

fn markLed(m: *const ModelOpaque, r: *state.Request) u64 {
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

pub fn leadSnapTake(m: *const ModelOpaque, r: *state.Request, pos: usize, want_kv: bool) !tp.EpochedSnapId {
    return (try leadSnapTakeWithPeerGdp(m, r, pos, want_kv, false)).snap;
}

pub fn leadSnapTakeWithPeerGdp(m: *const ModelOpaque, r: *state.Request, pos: usize, want_kv: bool, want_peer_gdp: bool) !SnapTakeResult {
    const pos_u32 = std.math.cast(u32, pos) orelse return error.Mistral5InvalidTpPayload;
    const rid = reqIdOf(m, r);
    const tracker = &snap_tracker;
    const epoch = tp.sessionEpoch();
    const snap = try tracker.reserve(std.heap.c_allocator, epoch);
    var led = false;
    errdefer if (!led) tracker.cancel(snap) else queueSnapAction(snap, tracker.release(snap, false, tp.sessionEpoch()));
    const body = encodeSnapTake(.{
        .rid = rid,
        .snap_id = snap.id,
        .pos = pos_u32,
        .want_kv = want_kv,
        .want_peer_gdp = want_peer_gdp,
    });
    try tp.leader.restoreState(.{ .flags = @backingInt(RestoreSub.snap_take) }, &body);
    led = true;
    if (!want_peer_gdp) return .{ .snap = snap };

    const gpa = fwd_call.modelAllocator(m);
    const per_rank: usize = @intCast(r.spec.fixedBytes());
    const world_size: usize = @intCast(tp.effSize());
    var gathered = try tp.allGatherBytes(gpa, &.{}, per_rank);
    defer gathered.deinit(gpa);
    if (gathered.size != world_size or gathered.data.len != (world_size - 1) * per_rank)
        return error.Mistral5CheckpointMismatch;
    const arr = try api.newData(gathered.data.ptr, &.{@intCast(gathered.data.len)}, .uint8);
    return .{ .snap = snap, .peer_gdp = arr };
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
    try tp.leader.restoreState(.{ .flags = @backingInt(RestoreSub.disk_restore) }, &body);
    try tp.bcastBytes(peer_gdp);
    for (0..dsa_n) |i| {
        try tp.bcastBytes(kv_slices[i]);
        try tp.bcastBytes(idx_slices[i]);
    }
}

pub fn leadSnapRestore(r: *state.Request, cp_snap: tp.EpochedSnapId, rows_snap: tp.EpochedSnapId) !void {
    const cur = tp.sessionEpoch();
    if (!snap_tracker.canRestore(cp_snap, cur) or !snap_tracker.canRestore(rows_snap, cur)) {
        return error.TpStaleSnapshot;
    }
    const rid = markLedReq(r);
    try tp.leader.snapRestore(tp.TpReqId.fromU64(rid), cp_snap, rows_snap);
}

pub fn leadForward(
    m: *const ModelOpaque,
    r: *state.Request,
    reset_needed: bool,
    goal: usize,
    ids: []const u32,
    vision: ?types.VisionRows,
) !void {
    const gpa = fwd_call.modelAllocator(m);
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
    const rid = tp.packU64(markLed(m, r));
    const total = forward_frame_words + ids.len + vis_words;
    var stack_buf: [64]u32 = undefined;
    var heap_buf: ?[]u32 = null;
    defer if (heap_buf) |h| gpa.free(h);
    const body = if (total <= stack_buf.len) stack_buf[0..total] else blk: {
        const h = try gpa.alloc(u32, total);
        heap_buf = h;
        break :blk h;
    };
    writeFrame(ForwardFrame, body, .{
        .rid_lo = rid[0],
        .rid_hi = rid[1],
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
    const media_meta: ?tp.MediaMeta = if (vis_ndim > 0) .{
        .ndim = vis_ndim,
        .shape = vis_shape,
        .dtype = vis_dtype,
        .offset = vis_offset,
        .elems = 0,
    } else null;
    try tp.leader.prefill(.{
        .rows = ids_len_u32,
        .media = media_meta,
    }, body);
}

pub fn leadVerifyPlain(m: *const ModelOpaque, r: *state.Request, id: u32) !void {
    const rid = markLed(m, r);
    const body = [1]u32{id};
    try tp.leader.verify(tp.TpReqId.fromU64(rid), &body, verify_flag_plain);
}

pub fn leadVerify(m: *const ModelOpaque, r: *state.Request, ids: []const u32) !void {
    _ = std.math.cast(u32, ids.len) orelse return error.Mistral5InvalidTpPayload;
    const rid = markLed(m, r);
    try tp.leader.verify(tp.TpReqId.fromU64(rid), ids, 0);
}

pub fn leadFinishVerify(m: *const ModelOpaque, r: *state.Request, accepted: usize) !void {
    const acc_u32 = std.math.cast(u32, accepted) orelse return error.Mistral5InvalidTpPayload;
    const rid = markLed(m, r);
    try tp.leader.end(tp.TpReqId.fromU64(rid), acc_u32);
}

/// Broadcasts ONE `.finish_group` RPC committing pre-encoded `entries` for `reqs`
/// via `tp.leader.finishGroup` (replaces `N` serial `.end` RPCs in grouped verification).
pub fn leadFinishGroupEntries(
    m: *const ModelOpaque,
    reqs: []const *state.Request,
    entries: []const tp.FinishGroupEntry,
    flags: u32,
) !void {
    if (reqs.len != entries.len or reqs.len > types.max_batch) return error.Mistral5InvalidTpPayload;
    for (reqs) |r| _ = markLed(m, r);
    try tp.leader.finishGroup(fwd_call.modelAllocator(m), entries, flags);
}

pub fn leadFinishGroupVerify(m: *const ModelOpaque, reqs: []const *state.Request, accepteds: []const usize) !void {
    if (reqs.len != accepteds.len or reqs.len > types.max_batch) return error.Mistral5InvalidTpPayload;
    var entries: [types.max_batch]tp.FinishGroupEntry = undefined;
    for (reqs, accepteds, 0..) |r, acc, i| {
        const rid = markLed(m, r);
        entries[i] = tp.FinishGroupEntry.initHandle(tp.TpReqId.fromU64(rid), acc) catch return error.Mistral5InvalidTpPayload;
    }
    try tp.leader.finishGroup(fwd_call.modelAllocator(m), entries[0..reqs.len], 0);
}

pub fn leadAbortVerify(m: *const ModelOpaque, r: *state.Request) !void {
    const rid = markLed(m, r);
    try tp.leader.dropGroup(tp.TpReqId.fromU64(rid));
}

pub fn leadBeginGroupVerify(m: *const ModelOpaque, r: *state.Request, ids: []const u32) !void {
    const rows_u32 = std.math.cast(u32, ids.len) orelse return error.Mistral5InvalidTpPayload;
    const rid = markLed(m, r);
    var guard = try tp.leader.beginGroupVerify(tp.TpReqId.fromU64(rid), rows_u32, ids);
    guard.disown();
}

pub fn leadForwardGroups(m: *const ModelOpaque, groups: []const state.GroupSpec) !void {
    const gpa = fwd_call.modelAllocator(m);
    const count_u32 = std.math.cast(u32, groups.len) orelse return error.Mistral5InvalidTpPayload;
    var total_words: usize = 1;
    for (groups) |g| {
        _ = std.math.cast(u32, g.ids.len) orelse return error.Mistral5InvalidTpPayload;
        total_words += forward_group_entry_words + g.ids.len;
    }
    var stack_buf: [128]u32 = undefined;
    var heap_buf: ?[]u32 = null;
    defer if (heap_buf) |h| gpa.free(h);
    const body = if (total_words <= stack_buf.len) stack_buf[0..total_words] else blk: {
        const h = try gpa.alloc(u32, total_words);
        heap_buf = h;
        break :blk h;
    };
    body[0] = count_u32;
    var at: usize = 1;
    for (groups) |g| {
        const rid = tp.packU64(markLed(m, g.req));
        writeFrame(ForwardGroupEntry, body[at..], .{
            .rid_lo = rid[0],
            .rid_hi = rid[1],
            .ids_len = @intCast(g.ids.len),
        });
        at += forward_group_entry_words;
        @memcpy(body[at..][0..g.ids.len], g.ids);
        at += g.ids.len;
    }
    try tp.leader.forwardRows(count_u32, 0, body);
}

pub fn leadForwardPrefillGroups(
    m: *const ModelOpaque,
    groups: []const state.Group,
    goals: []const usize,
    resets: []const bool,
    ids: []const u32,
) !void {
    const gpa = fwd_call.modelAllocator(m);
    const count_u32 = std.math.cast(u32, groups.len) orelse return error.Mistral5InvalidTpPayload;
    var total_words: usize = 1;
    for (groups, goals) |g, goal| {
        _ = std.math.cast(u32, goal) orelse return error.Mistral5InvalidTpPayload;
        _ = std.math.cast(u32, g.rows) orelse return error.Mistral5InvalidTpPayload;
        total_words += forward_prefill_group_entry_words + g.rows;
    }
    const body = try gpa.alloc(u32, total_words);
    defer gpa.free(body);
    body[0] = count_u32;
    var at: usize = 1;
    var id_off: usize = 0;
    for (groups, goals, resets) |g, goal, do_reset| {
        const rid = tp.packU64(markLed(m, g.req));
        writeFrame(ForwardPrefillGroupEntry, body[at..], .{
            .rid_lo = rid[0],
            .rid_hi = rid[1],
            .goal = @intCast(goal),
            .do_reset = @intFromBool(do_reset),
            .rows = @intCast(g.rows),
        });
        at += forward_prefill_group_entry_words;
        @memcpy(body[at..][0..g.rows], ids[id_off..][0..g.rows]);
        at += g.rows;
        id_off += g.rows;
    }
    try tp.leader.forwardRows(count_u32, rows_flag_prefill, body);
}

pub fn leadDropReq(rid: u64) void {
    tp.leader.dropReq(tp.TpReqId.fromU64(rid));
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
    m: *ModelOpaque,
    map: *std.AutoHashMapUnmanaged(u64, *state.Request),
    rid: u64,
) !*state.Request {
    if (rid == 0) return fwd_call.modelOwn(m);
    if (map.get(rid)) |r| return r;
    const mcfg = fwd_call.modelConfig(m);
    const r = try gpa.create(state.Request);
    r.* = .{
        .spec = state.Spec.fromConfig(mcfg),
        .dim = mcfg.dim,
        .limit = mcfg.max_pos,
        .mtp_enabled = fwd_call.modelMtpEnabled(m),
        .offload_rt = fwd_call.modelKvOffload(m),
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
    m: *ModelOpaque,
    req_map: *std.AutoHashMapUnmanaged(u64, *state.Request),
    follower_snaps: *FollowerSnapMirror,
    payload: []const u32,
    want_peer_gdp: *bool,
    collective_entered: *bool,
) !void {
    const w = try decodeSnapTake(payload);
    want_peer_gdp.* = w.want_peer_gdp;
    const r: *state.Request = if (w.rid == 0)
        fwd_call.modelOwn(m)
    else
        req_map.get(w.rid) orelse return error.Mistral5InvalidTpPayload;
    const snap_key: tp.EpochedSnapId = .{ .epoch = tp.sessionEpoch(), .id = w.snap_id };
    if (!snap_key.isValid()) return error.Mistral5InvalidTpPayload;
    try follower_snaps.ensureUnusedCapacity(gpa, 1);
    const s = fwd_call.modelStream(m);
    const cp = try prefix.captureRequestWithKv(gpa, r, w.pos, s, w.want_kv);
    follower_snaps.putAssumeCapacity(gpa, snap_key, cp);
    if (w.want_peer_gdp) {
        const local_gdp = try packLocalGdp(gpa, r);
        defer gpa.free(local_gdp);
        collective_entered.* = true;
        var gathered = try tp.allGatherBytes(gpa, local_gdp, local_gdp.len);
        gathered.deinit(gpa);
    }
    if (api.streamIsGpu(s)) try api.asyncEval(&.{});
}

fn followDiskRestore(
    gpa: Allocator,
    m: *ModelOpaque,
    req_map: *std.AutoHashMapUnmanaged(u64, *state.Request),
    payload: []const u32,
    collective_done: *bool,
) !void {
    const w = try decodeDiskRestore(payload);
    const r = try resolveFollowerReq(gpa, m, req_map, w.rid);
    if (fwd_call.modelKvOffload(m) != null or r.offload_rt != null) return error.Mistral5InvalidTpPayload;
    r.reset();
    try r.reserve(w.pos);
    errdefer r.reset();
    const shard = fwd_call.modelShard(m);
    const world_size: usize = @intCast(shard.size);
    if (world_size <= 1 or shard.rank == 0 or w.gdp_bytes_per_rank != @as(usize, @intCast(r.spec.fixedBytes())))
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
    const my_off = (@as(usize, shard.rank) - 1) * w.gdp_bytes_per_rank;
    try unpackLocalGdp(r, all_peer_gdp[my_off..][0..w.gdp_bytes_per_rank]);
    r.cache.pos = w.pos;
    if (api.streamIsGpu(fwd_call.modelStream(m))) try api.asyncEval(&.{});
}

const Mistral5Follower = struct {
    xfm: *trunk.Trunk,
    m: *ModelOpaque,
    gpa: Allocator,
    req_map: std.AutoHashMapUnmanaged(u64, *state.Request) = .empty,
    follower_snaps: FollowerSnapMirror = .{},

    fn deinit(f: *Mistral5Follower) void {
        f.follower_snaps.deinit(f.gpa);
        var it = f.req_map.valueIterator();
        while (it.next()) |rp| {
            rp.*.deinit();
            f.gpa.destroy(rp.*);
        }
        f.req_map.deinit(f.gpa);
    }

    pub fn onWarm(_: *Mistral5Follower, _: bool) !void {}

    pub fn onResetCache(f: *Mistral5Follower) !void {
        f.follower_snaps.resetAll(f.gpa);
        var it = f.req_map.valueIterator();
        while (it.next()) |rp| {
            rp.*.deinit();
            f.gpa.destroy(rp.*);
        }
        f.req_map.clearRetainingCapacity();
        const own = fwd_call.modelOwn(f.m);
        own.reset();
        own.detachOffload();
        try host.resetHost(f.xfm);
    }

    pub fn onSnapLean(f: *Mistral5Follower, snap: tp.EpochedSnapId) !void {
        const scope = api.enter(fwd_call.modelStream(f.m));
        defer scope.end();
        if (f.follower_snaps.restore(snap, tp.sessionEpoch())) |cp| _ = prefix.leanCheckpoint(cp);
    }

    pub fn onSnapFree(f: *Mistral5Follower, snap: tp.EpochedSnapId) void {
        const scope = api.enter(fwd_call.modelStream(f.m));
        defer scope.end();
        _ = f.follower_snaps.removeAndDeinit(f.gpa, snap);
    }

    pub fn onPrefill(f: *Mistral5Follower, _: tp.Header, payload: []const u32, media: ?tp.MediaMeta) !void {
        const frame = try readFrame(ForwardFrame, payload);
        const rid = tp.unpackU64(.{ frame.rid_lo, frame.rid_hi });
        const goal: usize = frame.goal;
        const reset_needed = frame.reset_needed != 0;
        const n_ids: usize = frame.ids_len;
        if (n_ids == 0 or payload.len - forward_frame_words < n_ids) return error.Mistral5InvalidTpPayload;
        const ids = payload[forward_frame_words..][0..n_ids];

        const scope = api.enter(fwd_call.modelStream(f.m));
        defer scope.end();

        var vis_arr: Arr = api.none;
        defer api.free(vis_arr);
        var vision: ?types.VisionRows = null;
        if (media) |mm| {
            const vis_bytes = std.mem.sliceAsBytes(payload[forward_frame_words + n_ids ..]);
            const decoded = try decodeMediaDtype(mm.dtype);
            var shape: [3]c_int = .{ 0, 0, 0 };
            for (0..mm.ndim) |i| shape[i] = @intCast(mm.shape[i]);
            const need_bytes = std.math.mul(usize, mm.elems, decoded.elem_bytes) catch return error.Mistral5InvalidTpPayload;
            if (vis_bytes.len < need_bytes) return error.Mistral5InvalidTpPayload;
            vis_arr = try api.newData(vis_bytes.ptr, shape[0..mm.ndim], decoded.dt);
            try api.eval(vis_arr);
            vision = .{ .rows = vis_arr, .offset = mm.offset };
        }

        const r = try resolveFollowerReq(f.gpa, f.m, &f.req_map, rid);
        if (reset_needed) r.reset();
        try fwd_call.modelEnsureOffload(f.m, r);
        try r.reserve(r.reserveGoal(r.cache.pos + n_ids, goal));
        r.end_tokens = goal;
        const h = try fwd_call.modelForward(f.m, r, ids, vision, .hidden);
        defer api.free(h);
        try api.eval(h);
    }

    pub fn onVerify(f: *Mistral5Follower, hdr: tp.Header, rid: u64, ids: []const u32) !void {
        if (ids.len == 0) return error.Mistral5InvalidTpPayload;
        const scope = api.enter(fwd_call.modelStream(f.m));
        defer scope.end();
        const r = try resolveFollowerReq(f.gpa, f.m, &f.req_map, rid);
        if ((hdr.flags & verify_flag_plain) != 0) {
            if (r.verify != null) return error.Mistral5VerifyOpen;
            try fwd_call.modelEnsureOffload(f.m, r);
            try r.reserve(r.reserveGoal(r.cache.pos + 1, r.end_tokens));
            const h = try fwd_call.modelForward(f.m, r, ids[0..1], null, .hidden);
            defer api.free(h);
            try api.eval(h);
            r.verify = .{ .mark_pos = r.cache.pos, .hidden = api.none, .n = 1 };
        } else {
            if (r.verify != null) return error.Mistral5VerifyOpen;
            if (ids.len > types.verify_max) return error.SpecDecodeUnsupported;
            if (r.cache.pos + ids.len > r.limit) return error.Mistral5ContextExceeded;
            if (r.spec.gdp_count > state.max_gdp) return error.TensorShape;
            try fwd_call.modelEnsureOffload(f.m, r);
            try r.reserve(r.reserveGoal(r.cache.pos + ids.len, r.end_tokens));
            try r.beginVerify(ids);
            errdefer r.abortVerify();
            const h = try fwd_call.modelForward(f.m, r, ids, null, .hidden);
            defer api.free(h);
            try api.eval(h);
        }
    }

    pub fn onEnd(f: *Mistral5Follower, rid: u64, accepted: u32) !void {
        const scope = api.enter(fwd_call.modelStream(f.m));
        defer scope.end();
        const r = try resolveFollowerReq(f.gpa, f.m, &f.req_map, rid);
        try fwd_call.modelFinishVerify(f.m, r, accepted);
    }

    pub fn onBeginGroup(f: *Mistral5Follower, hdr: tp.Header, rid: u64, payload: []const u32) !void {
        if (payload.len < hdr.rows or hdr.rows == 0) return error.Mistral5InvalidTpPayload;
        const scope = api.enter(fwd_call.modelStream(f.m));
        defer scope.end();
        const r = try resolveFollowerReq(f.gpa, f.m, &f.req_map, rid);
        if (r.verify != null) return error.Mistral5VerifyOpen;
        if (hdr.rows > types.verify_max) return error.SpecDecodeUnsupported;
        if (r.cache.pos + hdr.rows > r.limit) return error.Mistral5ContextExceeded;
        if (r.spec.gdp_count > state.max_gdp) return error.TensorShape;
        try fwd_call.modelEnsureOffload(f.m, r);
        try r.reserve(r.reserveGoal(r.cache.pos + hdr.rows, r.end_tokens));
        try r.beginVerify(payload[0..hdr.rows]);
    }

    pub fn onDropGroup(f: *Mistral5Follower, rid: u64) void {
        const scope = api.enter(fwd_call.modelStream(f.m));
        defer scope.end();
        if (rid == 0) {
            fwd_call.modelOwn(f.m).abortVerify();
        } else if (f.req_map.get(rid)) |r| {
            r.abortVerify();
        }
    }

    pub fn onFinishGroup(f: *Mistral5Follower, entries: []const tp.FinishGroupEntry, _: u32) !void {
        if (entries.len > types.max_batch) return error.Mistral5InvalidTpPayload;
        const scope = api.enter(fwd_call.modelStream(f.m));
        defer scope.end();
        for (entries) |entry| {
            const r = try resolveFollowerReq(f.gpa, f.m, &f.req_map, entry.rid());
            try fwd_call.modelFinishVerify(f.m, r, entry.accepted);
        }
    }

    pub fn onForwardRows(f: *Mistral5Follower, hdr: tp.Header, payload: []const u32) !void {
        if (payload.len < 1) return error.Mistral5InvalidTpPayload;
        const count: usize = payload[0];
        if (count == 0 or count > types.max_batch) return error.Mistral5InvalidTpPayload;
        const scope = api.enter(fwd_call.modelStream(f.m));
        defer scope.end();
        if ((hdr.flags & rows_flag_prefill) != 0) {
            var batch: [types.max_batch]state.Group = undefined;
            var ids_buf: [types.max_group_rows]u32 = undefined;
            var total: usize = 0;
            var at: usize = 1;
            for (0..count) |i| {
                const entry = try readFrame(ForwardPrefillGroupEntry, payload[at..]);
                const rid = tp.unpackU64(.{ entry.rid_lo, entry.rid_hi });
                const goal: usize = entry.goal;
                const do_reset = entry.do_reset != 0;
                const n_ids: usize = entry.rows;
                at += forward_prefill_group_entry_words;
                if (n_ids == 0 or payload.len - at < n_ids or n_ids > ids_buf.len - total)
                    return error.Mistral5InvalidTpPayload;
                const r = try resolveFollowerReq(f.gpa, f.m, &f.req_map, rid);
                if (do_reset) r.reset();
                try fwd_call.modelEnsureOffload(f.m, r);
                try r.reserve(r.reserveGoal(r.cache.pos + n_ids, goal));
                r.end_tokens = goal;
                @memcpy(ids_buf[total..][0..n_ids], payload[at..][0..n_ids]);
                batch[i] = .{ .req = r, .rows = n_ids };
                total += n_ids;
                at += n_ids;
            }
            if (at != payload.len) return error.Mistral5InvalidTpPayload;
            const emb = try fwd_call.modelEmbed(f.m, ids_buf[0..total]);
            defer api.free(emb);
            const h = try fwd_call.forwardGroupsRaw(f.m, batch[0..count], emb);
            defer api.free(h);
            for (batch[0..count]) |g| try g.req.cache.advance(g.rows);
            try api.eval(h);
        } else {
            var groups_buf: [types.max_batch]state.GroupSpec = undefined;
            var at: usize = 1;
            for (0..count) |i| {
                const entry = try readFrame(ForwardGroupEntry, payload[at..]);
                const rid = tp.unpackU64(.{ entry.rid_lo, entry.rid_hi });
                const n_ids: usize = entry.ids_len;
                at += forward_group_entry_words;
                if (n_ids == 0 or payload.len - at < n_ids) return error.Mistral5InvalidTpPayload;
                const r = try resolveFollowerReq(f.gpa, f.m, &f.req_map, rid);
                groups_buf[i] = .{ .req = r, .ids = payload[at..][0..n_ids] };
                at += n_ids;
            }
            if (at != payload.len) return error.Mistral5InvalidTpPayload;
            const h = try fwd_call.modelJoinHidden(f.m, groups_buf[0..count], false);
            defer api.free(h);
            try api.eval(h);
        }
    }

    pub fn onDropReq(f: *Mistral5Follower, rid: u64) void {
        if (f.req_map.fetchRemove(rid)) |kv| {
            kv.value.deinit();
            f.gpa.destroy(kv.value);
        }
        // Symmetric with leader `sched.releaseState`: once all follower requests drain to idle,
        // release cached Metal pool buffers so stale small/medium size classes from prior turns
        // do not accumulate below `layerPoolKeepBytes` and force largest-first `Pool.evictFor`
        // to thrash active wide-prefill scratch buffers on subsequent turns.
        if (f.req_map.count() == 0) {
            const s = fwd_call.modelStream(f.m);
            if (api.streamIsGpu(s)) {
                const scope = api.enter(s);
                defer scope.end();
                api.engine.close();
                api.engine.trim();
            }
        }
    }

    pub fn onSnapRestore(f: *Mistral5Follower, rid: u64, cp_snap: tp.EpochedSnapId, rows_snap: tp.EpochedSnapId) !void {
        const s = fwd_call.modelStream(f.m);
        const scope = api.enter(s);
        defer scope.end();
        const cur_epoch = tp.sessionEpoch();
        const cp = f.follower_snaps.restore(cp_snap, cur_epoch) orelse return error.Mistral5InvalidTpPayload;
        const rows_cp = if (!cp.lean)
            cp
        else
            f.follower_snaps.restore(rows_snap, cur_epoch) orelse return error.Mistral5InvalidTpPayload;
        const r = try resolveFollowerReq(f.gpa, f.m, &f.req_map, rid);
        r.reset();
        try fwd_call.modelEnsureOffload(f.m, r);
        try prefix.install(r, cp, rows_cp);
        if (api.streamIsGpu(s)) try api.asyncEval(&.{});
    }

    pub fn onRestoreState(f: *Mistral5Follower, hdr: tp.Header, payload: []const u32) !void {
        const sub = std.enums.fromInt(RestoreSub, hdr.flags) orelse return error.Mistral5InvalidTpPayload;
        const scope = api.enter(fwd_call.modelStream(f.m));
        defer scope.end();
        switch (sub) {
            .snap_take => {
                var want_peer_gdp = false;
                var collective_entered = false;
                followSnapTake(f.gpa, f.m, &f.req_map, &f.follower_snaps, payload, &want_peer_gdp, &collective_entered) catch |err| {
                    if (want_peer_gdp and !collective_entered) {
                        var abort_b = [1]u8{0};
                        _ = tp.allGatherBytes(f.gpa, &abort_b, 0) catch {};
                        tp.markLostWith(err, "mistral5_snap_take_pre_allgather");
                    }
                    return err;
                };
            },
            .snap_restore => unreachable, // Handled by mandatory EpochedSnapId `onSnapRestore` gateway path.
            .disk_restore => {
                var collective_done = false;
                followDiskRestore(f.gpa, f.m, &f.req_map, payload, &collective_done) catch |err| {
                    if (!collective_done) {
                        tp.markLostWith(err, "mistral5_disk_restore_follower");
                    }
                    return err;
                };
            },
        }
    }
};

pub fn followUntilWarmDone(xfm: *trunk.Trunk) !void {
    return followInternal(xfm, true);
}

pub fn followLoop(xfm: *trunk.Trunk) !void {
    return followInternal(xfm, false);
}

fn followInternal(xfm: *trunk.Trunk, stop_on_warm: bool) !void {
    const m = try fwd_call.of(xfm);
    const gpa = fwd_call.modelAllocator(m);
    var follower: Mistral5Follower = .{ .xfm = xfm, .m = m, .gpa = gpa };
    defer follower.deinit();
    try tp.runFollower(gpa, tp.FollowerContract.from(Mistral5Follower, &follower), stop_on_warm);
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
        .{ .full_k = 1536, .g_lo = 0, .g_hi = 6, .n_rows = 5 },
        .{ .full_k = 1536, .g_lo = 6, .g_hi = 12, .n_rows = 5 },
        .{ .full_k = 4096, .g_lo = 0, .g_hi = 16, .n_rows = 3 },
        .{ .full_k = 4096, .g_lo = 16, .g_hi = 32, .n_rows = 3 },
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

            for (0..local_g) |lg| {
                const fg = case.g_lo + lg;
                var q_ref: [128]i8 = undefined;
                var q_got: [128]i8 = undefined;
                fast6_tables.decodeBlock128(s_row[24 * fg ..][0..24], s_meta[fg], &q_ref);
                fast6_tables.decodeBlock128(d_row[24 * lg ..][0..24], d_meta[lg], &q_got);
                try t.expectEqualSlices(i8, &q_ref, &q_got);
            }
            const pad_len = (dst_words - 24 * local_g) * 2;
            for (local_g..pad_len) |p| {
                try t.expectEqual(@as(u16, 0), d_meta[p]);
            }
        }
    }

    var tiny_src: [26]u32 = @splat(0);
    var tiny_dst: [26]u32 = @splat(0);
    try expectError(error.InvalidWeightShape, sliceColFast6G1(&tiny_dst, &tiny_src, 1, 128, 1, 1));
    try expectError(error.InvalidWeightShape, sliceColFast6G1(&tiny_dst, &tiny_src, 1, 128, 0, 2));
    try expectError(error.InvalidWeightShape, sliceColFast6G1(&tiny_dst, &tiny_src, 1, 130, 0, 1));
}

test "mistral5 TP sliceRowContig and sliceColContig handle BF16, FAST8 (weight + group-major scales), and MXFP8" {
    const t = std.testing;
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

    var f8_w: [4 * 256]u8 = undefined;
    for (&f8_w, 0..) |*b, i| b.* = @truncate(i *% 37 +% 3);
    var f8_s: [2 * 4]u16 = .{ 10, 11, 12, 13, 20, 21, 22, 23 };

    var f8_w_n: [2 * 256]u8 = undefined;
    try sliceRowContig(&f8_w_n, &f8_w, 1, 256, 2, 4);
    try t.expectEqualSlices(u8, f8_w[512..1024], &f8_w_n);
    var f8_s_n: [2 * 2]u16 = undefined;
    try sliceColContig(std.mem.sliceAsBytes(&f8_s_n), std.mem.sliceAsBytes(&f8_s), 2, 2, 4, 2, 4);
    try t.expectEqualSlices(u16, &.{ 12, 13, 22, 23 }, &f8_s_n);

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

    const c_loc0 = r0.localConfig(nano);
    const c_loc1 = r1.localConfig(nano);
    try t.expect(c_loc0.mtp != null);
    try t.expect(c_loc1.mtp == null);
    try t.expectEqual(@as(u32, 8), c_loc1.n_heads);
    try t.expectEqual(@as(u32, 12), c_loc1.gdp.n_v_heads);
    try t.expectEqual(@as(u32, 6144), c_loc1.hidden_dim);
    try t.expectEqual(nano.moe.expert_hidden_dim, c_loc1.moe.expert_hidden_dim);
    try t.expectEqual(nano.moe.top_k, c_loc1.moe.top_k);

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

    try expectError(error.SushiTpGeometry, ShardInfo.fromConfig(&nano, 0, 0));
    try expectError(error.SushiTpGeometry, ShardInfo.fromConfig(&nano, 2, 2));
    try expectError(error.SushiTpGeometry, ShardInfo.fromConfig(&nano, 0, 3));
}

test "mistral5 ModelConfig tpShardSpec, tpConfigDigest, and expertGeometry guard" {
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

    const sp = (try mc.tpShardSpec()).?;
    try t.expectEqual(@as(u32, 1), sp.rank);
    try t.expectEqual(tp.TpWorld.tp2, sp.size);
    try t.expectEqual(@as(u32, 2), sp.worldSize());
    try t.expectEqual(tp.Locality.rank0_local, sp.drafter_locality);
    try t.expectEqual(tp.Locality.rank0_local, sp.head_locality);
    try t.expect(!sp.drafterActiveOnRank());
    try t.expectEqual(std.meta.Tag(tp.MoeSharding).expert_id, std.meta.activeTag(sp.moe_sharding));
    try t.expectEqual(tp.ShardRange.full(nano.vocab_size), sp.vocab);
    try expectError(error.SushiTpUnsupportedArch, mc.tpSlicePlan());

    const geom = try mc.checkedExpertGeometry();
    try t.expectEqual(nano.moe.expert_hidden_dim, geom.intermediate);
    try t.expectEqual(@as(?@import("../expert_quant.zig").TpMoeSlice, null), geom.tp_moe_slice);
    try t.expectEqual(@as(u16, 256), geom.experts);
    try t.expectEqual(@as(?@import("../expert_quant.zig").TpExpertRange, .{ .lo = 256, .hi = 512, .total = 512 }), geom.tp_expert_range);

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
        .{ .full_k = 1536, .k_lo = 0, .local_k = 768 },
        .{ .full_k = 1536, .k_lo = 768, .local_k = 768 },
        .{ .full_k = 4096, .k_lo = 2048, .local_k = 2048 },
        .{ .full_k = 12288, .k_lo = 6144, .local_k = 6144 },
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

        var expected: f64 = 0.0;
        for (0..case.local_k) |j| {
            expected += @as(f64, x_full[k_base + j]) * @as(f64, w_full[k_base + j]);
        }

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

    var full_bf: [latent]f32 = undefined;
    var full_ss: f32 = 0;
    for (0..latent) |c| {
        var acc: f32 = 0;
        for (0..topk) |k| acc += weights[k] * vals[k][c];
        full_bf[c] = bf16ToF32(f32ToBf16Rne(acc));
        full_ss += full_bf[c] * full_bf[c];
    }
    const full_inv = 1.0 / @sqrt(full_ss / @as(f32, @floatFromInt(latent)) + eps);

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
    try t.expect(max_err < 0.05);
}

test "mistral5 TP snap_take, snap_restore, and snap_free/snap_lean wire round-trip and validation" {
    const t = std.testing;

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

    const rest_in: SnapRestoreWire = .{
        .rid = 0xCAFE_BABE_DEAD_BEEF,
        .cp_snap_id = 0x0000_0001_0000_0003,
        .rows_snap_id = 0x0000_0001_0000_0007,
    };
    const rest_words = encodeSnapRestore(rest_in);
    try t.expectEqual(rest_in, try decodeSnapRestore(&rest_words));

    try expectError(error.Mistral5InvalidTpPayload, decodeSnapRestore(rest_words[0..4]));
    var bad_rest = rest_words;
    bad_rest[2] = 0;
    bad_rest[3] = 0;
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapRestore(&bad_rest));
    bad_rest = rest_words;
    bad_rest[4] = 0;
    bad_rest[5] = 0;
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapRestore(&bad_rest));

    const sid: u64 = 0x0000_0002_1234_5678;
    const sw = tp.packU64(sid);
    const lean_rec = [_]u32{ @backingInt(tp.Book.snap_slice), sw[0], sw[1], 0, 0 };
    const free_rec = [_]u32{ @backingInt(tp.Book.snap_free), sw[0], sw[1], 0, 0 };
    try t.expectEqual(SnapBookOp{ .lean = sid }, try decodeSnapBook(&lean_rec));
    try t.expectEqual(SnapBookOp{ .free = sid }, try decodeSnapBook(&free_rec));

    try expectError(error.Mistral5InvalidTpPayload, decodeSnapBook(free_rec[0..4]));
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapBook(&.{ 99, 1, 0, 0, 0 }));
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapBook(&.{ @backingInt(tp.Book.arm), 1, 0, 0, 0 }));
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapBook(&.{ @backingInt(tp.Book.snap_free), 0, 0, 0, 0 }));
    try expectError(error.Mistral5InvalidTpPayload, decodeSnapBook(&.{ @backingInt(tp.Book.snap_free), 1, 0, 1, 0 }));

    const rid: u64 = 0xDEAD_BEEF_1234_5678;
    const rid_s = tp.packU64(rid);
    var fwd_buf: [forward_frame_words]u32 = undefined;
    writeFrame(ForwardFrame, &fwd_buf, .{
        .rid_lo = rid_s[0],
        .rid_hi = rid_s[1],
        .goal = 4096,
        .reset_needed = 1,
        .ids_len = 17,
    });
    try t.expectEqualSlices(u32, &.{ 0x1234_5678, 0xDEAD_BEEF, 4096, 1, 17 }, &fwd_buf);
    const fwd_dec = try readFrame(ForwardFrame, &fwd_buf);
    try t.expectEqual(rid, tp.unpackU64(.{ fwd_dec.rid_lo, fwd_dec.rid_hi }));
    try t.expectEqual(@as(u32, 4096), fwd_dec.goal);
    try t.expectEqual(@as(u32, 1), fwd_dec.reset_needed);
    try t.expectEqual(@as(u32, 17), fwd_dec.ids_len);
    try expectError(error.Mistral5InvalidTpPayload, readFrame(ForwardFrame, fwd_buf[0 .. forward_frame_words - 1]));

    var grp_buf: [forward_group_entry_words]u32 = undefined;
    writeFrame(ForwardGroupEntry, &grp_buf, .{ .rid_lo = rid_s[0], .rid_hi = rid_s[1], .ids_len = 5 });
    try t.expectEqualSlices(u32, &.{ 0x1234_5678, 0xDEAD_BEEF, 5 }, &grp_buf);
    const grp_dec = try readFrame(ForwardGroupEntry, &grp_buf);
    try t.expectEqual(rid, tp.unpackU64(.{ grp_dec.rid_lo, grp_dec.rid_hi }));
    try t.expectEqual(@as(u32, 5), grp_dec.ids_len);
    try expectError(error.Mistral5InvalidTpPayload, readFrame(ForwardGroupEntry, grp_buf[0 .. forward_group_entry_words - 1]));

    var pf_buf: [forward_prefill_group_entry_words]u32 = undefined;
    writeFrame(ForwardPrefillGroupEntry, &pf_buf, .{
        .rid_lo = rid_s[0],
        .rid_hi = rid_s[1],
        .goal = 8192,
        .do_reset = 1,
        .rows = 128,
    });
    try t.expectEqualSlices(u32, &.{ 0x1234_5678, 0xDEAD_BEEF, 8192, 1, 128 }, &pf_buf);
    const pf_dec = try readFrame(ForwardPrefillGroupEntry, &pf_buf);
    try t.expectEqual(rid, tp.unpackU64(.{ pf_dec.rid_lo, pf_dec.rid_hi }));
    try t.expectEqual(@as(u32, 8192), pf_dec.goal);
    try t.expectEqual(@as(u32, 1), pf_dec.do_reset);
    try t.expectEqual(@as(u32, 128), pf_dec.rows);
    try expectError(error.Mistral5InvalidTpPayload, readFrame(ForwardPrefillGroupEntry, pf_buf[0 .. forward_prefill_group_entry_words - 1]));
}

test "mistral5 TP SnapTracker refcounts shared, leaned, released, and freed checkpoints across epochs without leaks" {
    const t = std.testing;
    const a = t.allocator;
    const e1 = tp.TpSessionEpoch.invalid.next();
    const e2 = e1.next();

    var tracker: SnapTracker = .{};
    defer tracker.deinitForTest(a);

    const id1 = try tracker.reserve(a, e1);
    try t.expectEqual(@as(u64, 1), id1.id);
    try t.expectEqual(e1, id1.epoch);
    try t.expectEqual(@as(usize, 1), tracker.count());
    try t.expectEqual(SnapAction.lean, tracker.markLean(id1, e1));
    try t.expectEqual(SnapAction.none, tracker.markLean(id1, e1));
    try t.expectEqual(SnapAction.free, tracker.release(id1, true, e1));
    try t.expectEqual(@as(usize, 0), tracker.count());

    const id2 = try tracker.reserve(a, e1);
    try t.expectEqual(@as(u64, 2), id2.id);
    tracker.retain(id2, false);
    try t.expectEqual(SnapAction.none, tracker.markLean(id2, e1));
    try t.expectEqual(SnapAction.lean, tracker.release(id2, false, e1));
    try t.expectEqual(@as(usize, 1), tracker.count());
    try t.expectEqual(SnapAction.free, tracker.release(id2, true, e1));
    try t.expectEqual(@as(usize, 0), tracker.count());

    const id3 = try tracker.reserve(a, e1);
    try t.expect(tracker.canRestore(id3, e1));
    try t.expect(!tracker.canRestore(id3, e2));
    try t.expectEqual(SnapAction.none, tracker.markLean(id3, e2));
    try t.expectEqual(@as(usize, 1), tracker.count());
    tracker.cancel(id3);
    try t.expectEqual(@as(usize, 0), tracker.count());

    const HookState = struct {
        var tr: SnapTracker = .{};
        var cur_epoch: tp.TpSessionEpoch = .invalid;
        var leans: usize = 0;
        var frees: usize = 0;
        fn onRetain(epoch_raw: u64, id: u64, is_lean: bool) callconv(.c) void {
            tr.retain(.{ .epoch = .fromRaw(epoch_raw), .id = id }, is_lean);
        }
        fn onRelease(epoch_raw: u64, id: u64, is_lean: bool) callconv(.c) void {
            switch (tr.release(.{ .epoch = .fromRaw(epoch_raw), .id = id }, is_lean, cur_epoch)) {
                .none => {},
                .lean => leans += 1,
                .free => frees += 1,
            }
        }
        const hooks: trunk.SSMCheckpoint.TpSnapHooks = .{ .retain = onRetain, .release = onRelease };
    };
    HookState.tr = .{};
    HookState.cur_epoch = e1;
    HookState.leans = 0;
    HookState.frees = 0;
    defer HookState.tr.deinitForTest(a);

    const sid = try HookState.tr.reserve(a, e1);
    var cp = trunk.SSMCheckpoint{
        .pos = 128,
        .layers = try a.alloc(trunk.SSMCacheEntrySnapshot, 0),
        .tp_snap_id = sid.id,
        .tp_snap_epoch = sid.epoch.raw(),
        .tp_snap_hooks = &HookState.hooks,
    };
    var cloned = try trunk.shareSsmCheckpoint(a, &cp);
    try t.expectEqual(sid.id, cloned.tp_snap_id);
    try t.expectEqual(sid.epoch.raw(), cloned.tp_snap_epoch);
    try t.expectEqual(@as(usize, 0), HookState.frees);

    cp.release();
    try t.expectEqual(@as(u64, 0), cp.tp_snap_id);
    try t.expectEqual(@as(u64, 0), cp.tp_snap_epoch);
    try t.expectEqual(@as(usize, 0), HookState.frees);
    cp.deinit(a);
    try t.expectEqual(@as(usize, 0), HookState.frees);
    try t.expectEqual(@as(usize, 1), HookState.tr.count());

    var cloned_rel = try trunk.shareSsmCheckpoint(a, &cp);
    try t.expectEqual(@as(u64, 0), cloned_rel.tp_snap_id);
    try t.expectEqual(@as(u64, 0), cloned_rel.tp_snap_epoch);
    cloned_rel.deinit(a);

    cloned.deinit(a);
    try t.expectEqual(@as(usize, 1), HookState.frees);
    try t.expectEqual(@as(usize, 0), HookState.tr.count());
}

test "mistral5 TP2 expert-ID masking matches full top-k including 0-local-route edge case" {
    const t = std.testing;
    const total_e: u32 = 512;
    const mid: u32 = 256;
    const topk: usize = 10;
    const latent: usize = 128;

    var prng = std.Random.DefaultPrng.init(0xE1D5_4A1D);
    const rng = prng.random();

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
