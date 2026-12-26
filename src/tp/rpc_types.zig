//! Pure-`std` TP RPC wire types (`Op`, `Book`, `Header`, `Handshake`, `TpRpcMsg`,
//! `GroupVerifyGuard`, `FollowerContract`, typed `u64` & frame wire codecs).
//! Imported by both `src/tp/rpc.zig` / `src/tp/follower_gateway.zig` (inside `expert_io_tp.o`)
//! and external callers (`ablation.zig`, `tp_types.zig`, arch modules).
const std = @import("std");
const contract = @import("contract.zig");

pub const TpSessionEpoch = contract.TpSessionEpoch;
pub const EpochedSnapId = contract.EpochedSnapId;

/// Packs a 64-bit integer into two little-endian 32-bit wire words `{ lo, hi }`.
pub inline fn packU64(v: u64) [2]u32 {
    return .{ @truncate(v), @truncate(v >> 32) };
}

/// Unpacks two little-endian 32-bit wire words `{ lo, hi }` into a 64-bit integer.
pub inline fn unpackU64(words: [2]u32) u64 {
    return @as(u64, words[0]) | (@as(u64, words[1]) << 32);
}

/// Returns the word count of a 32-bit-aligned wire frame `extern struct`.
pub inline fn frameWords(comptime T: type) comptime_int {
    comptime {
        std.debug.assert(@sizeOf(T) % @sizeOf(u32) == 0);
        std.debug.assert(@alignOf(T) <= @alignOf(u32));
    }
    return @divExact(@sizeOf(T), @sizeOf(u32));
}

/// Converts a wire frame `extern struct` into a fixed `[frameWords(T)]u32` word array.
pub inline fn frameToWords(comptime T: type, frame: T) [frameWords(T)]u32 {
    var out: [frameWords(T)]u32 = undefined;
    @memcpy(std.mem.sliceAsBytes(&out), std.mem.asBytes(&frame));
    return out;
}

/// Serializes a wire frame `extern struct` at the start of `dst`.
pub inline fn writeFrame(comptime T: type, dst: []u32, frame: T) void {
    const n = comptime frameWords(T);
    std.debug.assert(dst.len >= n);
    @memcpy(std.mem.sliceAsBytes(dst[0..n]), std.mem.asBytes(&frame));
}

/// Deserializes a wire frame `extern struct` from the start of `src`.
pub inline fn readFrame(comptime T: type, src: []const u32) error{SushiTpInvalidPayload}!T {
    const n = comptime frameWords(T);
    if (src.len < n) return error.SushiTpInvalidPayload;
    return std.mem.bytesToValue(T, std.mem.sliceAsBytes(src[0..n])[0..@sizeOf(T)]);
}

pub const Op = enum(u32) {
    prefill = 1,
    draft,
    verify,
    end,
    reset_cache,
    shutdown,
    warm,
    forward_rows,
    draft_batch,
    begin_group,
    drop_group,
    finish_group,
    drop_req,
    reserve_req,
    restore_state,
};

pub const Book = enum(u32) {
    reset = 1,
    arm,
    snap_take,
    snap_slice,
    snap_free,
    restore,
};

pub const wire_magic: [4]u8 = .{ 'S', 'T', 'P', '1' };
pub const protocol_version: u32 = 3;
pub const max_body_words: usize = 64 * 1024 * 1024;

pub fn decodeOp(raw: u32) error{SushiTpInvalidOp}!Op {
    return std.enums.fromInt(Op, raw) orelse return error.SushiTpInvalidOp;
}

pub fn decodeBook(raw: u32) error{SushiTpInvalidBook}!Book {
    return std.enums.fromInt(Book, raw) orelse return error.SushiTpInvalidBook;
}

/// Deterministic 64-bit fingerprint of the TP RPC wire ABI (`protocol_version`, `Header` layout,
/// `inline_words`, `record_words`, and every `Op`/`Book` tag name and discriminant).
/// Any build with changed wire ops or header fields yields a different digest and fails connect.
pub fn wireAbiDigest() [8]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(&wire_magic);
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, protocol_version)));
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, @sizeOf(Header))));
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, inline_words)));
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, record_words)));
    const op_info = @typeInfo(Op).@"enum";
    inline for (op_info.field_names, op_info.field_values) |f_name, f_val| {
        h.update("op:");
        h.update(f_name);
        h.update("=");
        h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, @intCast(f_val))));
    }
    const book_info = @typeInfo(Book).@"enum";
    inline for (book_info.field_names, book_info.field_values) |f_name, f_val| {
        h.update("book:");
        h.update(f_name);
        h.update("=");
        h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, @intCast(f_val))));
    }
    var full: [32]u8 = undefined;
    h.final(&full);
    return full[0..8].*;
}

pub const Handshake = struct {
    magic: [4]u8 = wire_magic,
    protocol_version: u32 = protocol_version,
    world_size: u32 = 1,
    rank: u32 = 0,
    config_digest: [16]u8 = @splat(0),
    build_digest: [8]u8 = @splat(0),

    pub const wire_bytes: usize = 40;

    pub fn init(rank: u32, world_size: u32, config_digest: [16]u8) Handshake {
        return .{
            .magic = wire_magic,
            .protocol_version = protocol_version,
            .world_size = world_size,
            .rank = rank,
            .config_digest = config_digest,
            .build_digest = wireAbiDigest(),
        };
    }

    pub fn encode(self: Handshake) [wire_bytes]u8 {
        var out: [wire_bytes]u8 = undefined;
        @memcpy(out[0..4], &self.magic);
        std.mem.writeInt(u32, out[4..8], self.protocol_version, .little);
        std.mem.writeInt(u32, out[8..12], self.world_size, .little);
        std.mem.writeInt(u32, out[12..16], self.rank, .little);
        @memcpy(out[16..32], &self.config_digest);
        @memcpy(out[32..40], &self.build_digest);
        return out;
    }

    pub fn decode(raw: *const [wire_bytes]u8) error{SushiTpHandshakeBadMagic}!Handshake {
        if (!std.mem.eql(u8, raw[0..4], &wire_magic)) return error.SushiTpHandshakeBadMagic;
        return .{
            .magic = raw[0..4].*,
            .protocol_version = std.mem.readInt(u32, raw[4..8], .little),
            .world_size = std.mem.readInt(u32, raw[8..12], .little),
            .rank = std.mem.readInt(u32, raw[12..16], .little),
            .config_digest = raw[16..32].*,
            .build_digest = raw[32..40].*,
        };
    }

    pub fn verifyCluster(local: Handshake, gathered: []const u8) !void {
        if (local.world_size < 2 or local.rank >= local.world_size) return error.SushiTpWorldSizeMismatch;
        const expected_len = @as(usize, local.world_size) * wire_bytes;
        if (gathered.len != expected_len) return error.SushiTpWorldSizeMismatch;
        for (0..local.world_size) |r| {
            const peer = try decode(gathered[r * wire_bytes ..][0..wire_bytes]);
            if (peer.protocol_version != local.protocol_version) return error.SushiTpVersionMismatch;
            if (peer.world_size != local.world_size) return error.SushiTpWorldSizeMismatch;
            if (peer.rank != r) return error.SushiTpRankMismatch;
            if (!std.mem.eql(u8, &peer.build_digest, &local.build_digest)) return error.SushiTpBuildMismatch;
            if (!std.mem.eql(u8, &peer.config_digest, &local.config_digest)) return error.SushiTpConfigMismatch;
        }
    }
};

/// Concrete all-gather byte channel interface used by `exchangeHandshake` and fixed-queue coordination.
pub const Channel = struct {
    ctx: *anyopaque,
    all_gather: *const fn (*anyopaque, []const u8, []u8) anyerror!void,

    pub fn allGather(self: Channel, src: []const u8, dst: []u8) !void {
        return self.all_gather(self.ctx, src, dst);
    }

    pub fn from(comptime T: type, ptr: *T) Channel {
        const Adapter = struct {
            fn call(ctx: *anyopaque, src: []const u8, dst: []u8) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.allGather(src, dst);
            }
        };
        return .{ .ctx = @ptrCast(ptr), .all_gather = Adapter.call };
    }
};

/// Exchanges startup handshakes across all ranks via `channel`
/// and fails loudly if builds, protocol versions, ranks/world_size, or model configs diverge.
pub fn exchangeHandshake(channel: Channel, local: Handshake) !void {
    const max_ranks = 8;
    if (local.world_size < 2 or local.world_size > max_ranks) return error.SushiTpWorldSizeMismatch;
    const encoded = local.encode();
    var gathered: [max_ranks * Handshake.wire_bytes]u8 = undefined;
    const total = @as(usize, local.world_size) * Handshake.wire_bytes;
    try channel.allGather(&encoded, gathered[0..total]);
    try Handshake.verifyCluster(local, gathered[0..total]);
}

pub const Header = extern struct {
    seq: u32 = 0,
    pos: u32 = 0,
    op: u32 = 0,
    rows: u32 = 0,
    arg: u32 = 0,
    book_words: u32 = 0,
    payload_words: u32 = 0,
    flags: u32 = 0,
    prev_accepted: u32 = 0,
    strength_bits: u32 = 0,
    media_ndim: u32 = 0,
    media_shape: [3]u32 = .{ 0, 0, 0 },
    media_dtype: u32 = 0,
    media_offset: u32 = 0,

    pub const flag_want_all: u32 = 1 << 0;
    pub const flag_ablate: u32 = 1 << 1;
    pub const flag_prev_finish: u32 = 1 << 2;
    pub const flag_prev_record: u32 = 1 << 3;

    pub const words = @sizeOf(Header) / 4;

    pub fn hasWantAll(self: Header) bool {
        return (self.flags & flag_want_all) != 0;
    }

    pub fn hasAblate(self: Header) bool {
        return (self.flags & flag_ablate) != 0;
    }

    pub fn hasPrevFinish(self: Header) bool {
        return (self.flags & flag_prev_finish) != 0;
    }

    pub fn prevFinishRecord(self: Header) bool {
        return (self.flags & flag_prev_record) != 0;
    }

    pub fn decodeOp(self: Header) error{SushiTpInvalidOp}!Op {
        return std.enums.fromInt(Op, self.op) orelse return error.SushiTpInvalidOp;
    }

    /// Unpacks the 64-bit request ID stored in `(pos, arg)`.
    pub fn reqId(self: Header) u64 {
        return unpackU64(.{ self.pos, self.arg });
    }

    /// Returns a copy of this header with `rid` packed into `(pos, arg)`.
    pub fn withReqId(self: Header, rid: u64) Header {
        var out = self;
        const w = packU64(rid);
        out.pos = w[0];
        out.arg = w[1];
        return out;
    }
};

comptime {
    std.debug.assert(@sizeOf(Header) == 64);
}

/// Typed inline media metadata carried inside `Header.media_*` fields.
pub const MediaMeta = struct {
    ndim: u32,
    shape: [3]u32,
    dtype: u32,
    offset: u32,
    elems: usize,

    pub fn fromHeader(hdr: Header) error{SushiTpInvalidPayload}!?MediaMeta {
        if (hdr.media_ndim == 0) return null;
        if (hdr.media_ndim > 3) return error.SushiTpInvalidPayload;
        var elems: usize = 1;
        for (0..hdr.media_ndim) |i| {
            if (hdr.media_shape[i] == 0) return error.SushiTpInvalidPayload;
            elems = std.math.mul(usize, elems, hdr.media_shape[i]) catch return error.SushiTpInvalidPayload;
        }
        return .{
            .ndim = hdr.media_ndim,
            .shape = hdr.media_shape,
            .dtype = hdr.media_dtype,
            .offset = hdr.media_offset,
            .elems = elems,
        };
    }

    pub fn applyToHeader(self: MediaMeta, hdr: *Header) void {
        hdr.media_ndim = self.ndim;
        hdr.media_shape = self.shape;
        hdr.media_dtype = self.dtype;
        hdr.media_offset = self.offset;
    }
};

/// Shared 3-word (12-byte) wire record for `.finish_group` batch commits across all architectures.
pub const FinishGroupEntry = extern struct {
    rid_lo: u32,
    rid_hi: u32,
    accepted: u32,

    pub const words: usize = frameWords(@This());

    pub fn init(req_id: u64, accepted: usize) error{SushiTpInvalidPayload}!FinishGroupEntry {
        const acc = std.math.cast(u32, accepted) orelse return error.SushiTpInvalidPayload;
        const w = packU64(req_id);
        return .{
            .rid_lo = w[0],
            .rid_hi = w[1],
            .accepted = acc,
        };
    }

    pub fn rid(self: FinishGroupEntry) u64 {
        return unpackU64(.{ self.rid_lo, self.rid_hi });
    }
};

comptime {
    std.debug.assert(@sizeOf(FinishGroupEntry) == 3 * @sizeOf(u32));
}

pub fn finishGroupWords(count: usize) error{SushiTpInvalidPayload}!usize {
    const entry_words = std.math.mul(usize, count, FinishGroupEntry.words) catch return error.SushiTpInvalidPayload;
    return std.math.add(usize, 1, entry_words) catch return error.SushiTpInvalidPayload;
}

pub fn encodeFinishGroup(entries: []const FinishGroupEntry, dst: []u32) void {
    std.debug.assert(dst.len >= 1 + entries.len * FinishGroupEntry.words);
    dst[0] = @intCast(entries.len);
    var at: usize = 1;
    for (entries) |e| {
        writeFrame(FinishGroupEntry, dst[at..], e);
        at += FinishGroupEntry.words;
    }
}

pub fn decodeFinishGroup(payload: []const u32, out_entries: []FinishGroupEntry) error{SushiTpInvalidPayload}![]FinishGroupEntry {
    if (payload.len < 1) return error.SushiTpInvalidPayload;
    const count: usize = payload[0];
    if (count > out_entries.len) return error.SushiTpInvalidPayload;
    const need = try finishGroupWords(count);
    if (payload.len < need) return error.SushiTpInvalidPayload;
    var at: usize = 1;
    for (0..count) |i| {
        out_entries[i] = try readFrame(FinishGroupEntry, payload[at..]);
        at += FinishGroupEntry.words;
    }
    return out_entries[0..count];
}

/// Sub-operation tag for snapshot-aware `.restore_state` RPCs.
pub const RestoreSub = enum(u32) {
    snap_take = 1,
    snap_restore = 2,
    disk_restore = 3,
};

pub const SnapRestoreFrame = extern struct {
    rid_lo: u32,
    rid_hi: u32,
    cp_snap_id_lo: u32,
    cp_snap_id_hi: u32,
    rows_snap_id_lo: u32,
    rows_snap_id_hi: u32,

    pub const words: usize = frameWords(@This());
};

comptime {
    std.debug.assert(@sizeOf(SnapRestoreFrame) == 6 * @sizeOf(u32));
}

/// Epoch-qualified snapshot restore message (typed with `EpochedSnapId`).
pub const SnapRestoreMsg = struct {
    rid: u64,
    cp_snap: EpochedSnapId,
    rows_snap: EpochedSnapId,
};

pub fn encodeSnapRestoreMsg(msg: SnapRestoreMsg) [SnapRestoreFrame.words]u32 {
    const rid = packU64(msg.rid);
    const cp = packU64(msg.cp_snap.id);
    const rows = packU64(msg.rows_snap.id);
    return frameToWords(SnapRestoreFrame, .{
        .rid_lo = rid[0],
        .rid_hi = rid[1],
        .cp_snap_id_lo = cp[0],
        .cp_snap_id_hi = cp[1],
        .rows_snap_id_lo = rows[0],
        .rows_snap_id_hi = rows[1],
    });
}

pub fn decodeSnapRestoreMsg(
    payload: []const u32,
    current_epoch: TpSessionEpoch,
) error{ SushiTpInvalidPayload, TpStaleSnapshot }!SnapRestoreMsg {
    if (payload.len != SnapRestoreFrame.words) return error.SushiTpInvalidPayload;
    const f = try readFrame(SnapRestoreFrame, payload);
    const cp_id = unpackU64(.{ f.cp_snap_id_lo, f.cp_snap_id_hi });
    const rows_id = unpackU64(.{ f.rows_snap_id_lo, f.rows_snap_id_hi });
    if (cp_id == 0 or rows_id == 0) return error.SushiTpInvalidPayload;
    const cp_snap: EpochedSnapId = .{ .epoch = current_epoch, .id = cp_id };
    const rows_snap: EpochedSnapId = .{ .epoch = current_epoch, .id = rows_id };
    if (!cp_snap.matches(current_epoch) or !rows_snap.matches(current_epoch)) return error.TpStaleSnapshot;
    return .{
        .rid = unpackU64(.{ f.rid_lo, f.rid_hi }),
        .cp_snap = cp_snap,
        .rows_snap = rows_snap,
    };
}

/// Strongly-typed RPC message union eliminating ad-hoc `u64 <-> [2]u32` header packing across arch files.
pub const TpRpcMsg = union(enum) {
    shutdown,
    warm: u32,
    reset_cache,
    drop_req: u64,
    begin_group: struct {
        rid: u64,
        rows: u32,
        payload: []const u32 = &.{},
    },
    drop_group: u64,
    finish_group: struct {
        entries: []const FinishGroupEntry,
        flags: u32 = 0,
    },
    end: struct {
        rid: u64,
        accepted: u32,
    },
    verify: struct {
        rid: u64,
        rows: u32,
        flags: u32 = 0,
        ids: []const u32,
    },
    prefill: struct {
        rows: u32,
        flags: u32 = 0,
        strength_bits: u32 = 0,
        media: ?MediaMeta = null,
        body: []const u32,
    },
    forward_rows: struct {
        count: u32,
        flags: u32 = 0,
        body: []const u32,
    },
    snap_restore: SnapRestoreMsg,

    pub fn op(self: TpRpcMsg) Op {
        return switch (self) {
            .shutdown => .shutdown,
            .warm => .warm,
            .reset_cache => .reset_cache,
            .drop_req => .drop_req,
            .begin_group => .begin_group,
            .drop_group => .drop_group,
            .finish_group => .finish_group,
            .end => .end,
            .verify => .verify,
            .prefill => .prefill,
            .forward_rows => .forward_rows,
            .snap_restore => .restore_state,
        };
    }

    pub fn toHeader(self: TpRpcMsg) Header {
        return switch (self) {
            .shutdown => .{ .op = @backingInt(Op.shutdown) },
            .warm => |arg| .{ .op = @backingInt(Op.warm), .arg = arg },
            .reset_cache => .{ .op = @backingInt(Op.reset_cache) },
            .drop_req => |rid| (Header{ .op = @backingInt(Op.drop_req) }).withReqId(rid),
            .begin_group => |bg| (Header{ .op = @backingInt(Op.begin_group), .rows = bg.rows }).withReqId(bg.rid),
            .drop_group => |rid| (Header{ .op = @backingInt(Op.drop_group) }).withReqId(rid),
            .finish_group => |fg| .{ .op = @backingInt(Op.finish_group), .rows = @intCast(fg.entries.len), .flags = fg.flags },
            .end => |e| (Header{ .op = @backingInt(Op.end), .prev_accepted = e.accepted }).withReqId(e.rid),
            .verify => |v| (Header{ .op = @backingInt(Op.verify), .rows = v.rows, .flags = v.flags }).withReqId(v.rid),
            .prefill => |p| blk: {
                var h: Header = .{
                    .op = @backingInt(Op.prefill),
                    .rows = p.rows,
                    .flags = p.flags,
                    .strength_bits = p.strength_bits,
                };
                if (p.media) |m| m.applyToHeader(&h);
                break :blk h;
            },
            .forward_rows => |fr| .{ .op = @backingInt(Op.forward_rows), .rows = fr.count, .flags = fr.flags },
            .snap_restore => .{ .op = @backingInt(Op.restore_state), .flags = @backingInt(RestoreSub.snap_restore) },
        };
    }
};

pub const inline_words: usize = 32;
pub const packet_words: usize = Header.words + inline_words;
pub const record_words: usize = 5;

/// Fixed 5-word (20-byte) inline bookkeeping record sent between `Header` and `payload` words.
/// Storing typed `BookRecord` elements in `StreamState.book` makes partial 5-word records unrepresentable.
pub const BookRecord = extern struct {
    kind: u32,
    args: [4]u32,

    pub fn init(kind: Book, args: [4]u32) BookRecord {
        return .{ .kind = @backingInt(kind), .args = args };
    }

    pub fn decodeKind(self: BookRecord) error{SushiTpInvalidBook}!Book {
        return decodeBook(self.kind);
    }

    pub fn words(records: []const BookRecord) []const u32 {
        return std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(records));
    }
};

comptime {
    std.debug.assert(@sizeOf(BookRecord) == record_words * 4);
    std.debug.assert(@alignOf(BookRecord) == @alignOf(u32));
}

pub const Call = struct {
    h: Header,
    body: []u32,
};

pub const WordsFn = *const fn ([]u32) anyerror!void;

pub const GroupVerifyHooks = struct {
    ctx: *anyopaque,
    begin_local: *const fn (*anyopaque, usize) anyerror!void,
    drop_local: *const fn (*anyopaque) void,
    lead_begin_group: *const fn (*anyopaque, usize) anyerror!void,

    pub fn from(comptime T: type, ptr: *T) GroupVerifyHooks {
        const Adapter = struct {
            fn begin(ctx: *anyopaque, rows: usize) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.beginLocal(rows);
            }
            fn drop(ctx: *anyopaque) void {
                const self: *T = @ptrCast(@alignCast(ctx));
                self.dropLocal();
            }
            fn lead(ctx: *anyopaque, rows: usize) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.leadBeginGroup(rows);
            }
        };
        return .{
            .ctx = @ptrCast(ptr),
            .begin_local = Adapter.begin,
            .drop_local = Adapter.drop,
            .lead_begin_group = Adapter.lead,
        };
    }
};

pub fn beginGroupVerify(hooks: GroupVerifyHooks, rows: usize) !void {
    var guard = try GroupVerifyGuard.begin(hooks, rows);
    guard.disown();
}

/// Linear / scoped group verify guard:
/// `begin()` opens the local verify snapshot first (rolling back on lead error) and returns an armed
/// guard. Either `finishGroup()` broadcasts ONE `.finish_group` RPC + commits locally, `disown()`
/// hands ownership to an external batch commit table, or `defer guard.abortIfUnfinished()` rolls
/// back cleanly on any early error return.
pub const GroupVerifyGuard = struct {
    hooks: ?GroupVerifyHooks = null,
    finished: bool = false,

    pub const LeadFinishFn = *const fn (*anyopaque, []const FinishGroupEntry, u32) anyerror!void;
    pub const CommitLocalFn = *const fn (*anyopaque) anyerror!void;

    pub fn begin(hooks: GroupVerifyHooks, rows: usize) !GroupVerifyGuard {
        try hooks.begin_local(hooks.ctx, rows);
        errdefer hooks.drop_local(hooks.ctx);
        try hooks.lead_begin_group(hooks.ctx, rows);
        return .{ .hooks = hooks, .finished = false };
    }

    /// Creates an armed guard for a batch of already-opened verify snapshots whose abort cleanup
    /// is handled by `abort_ctx`/`abort_fn` if `finishGroup` does not complete.
    pub fn armBatch(abort_ctx: *anyopaque, abort_fn: *const fn (*anyopaque) void) GroupVerifyGuard {
        return .{
            .hooks = .{
                .ctx = abort_ctx,
                .begin_local = noopBegin,
                .drop_local = abort_fn,
                .lead_begin_group = noopBegin,
            },
            .finished = false,
        };
    }

    fn noopBegin(_: *anyopaque, _: usize) anyerror!void {}

    /// Releases ownership without invoking `drop_local` (used when handing off to `group_sched`).
    pub fn disown(self: *GroupVerifyGuard) void {
        self.finished = true;
        self.hooks = null;
    }

    /// Broadcasts a single `.finish_group` RPC via `lead_fn` and commits locally via `commit_local_fn`.
    /// Leaves the guard armed if either step errors so `defer guard.abortIfUnfinished()` rolls back.
    pub fn finishGroup(
        self: *GroupVerifyGuard,
        entries: []const FinishGroupEntry,
        flags: u32,
        lead_ctx: *anyopaque,
        lead_fn: LeadFinishFn,
        commit_ctx: *anyopaque,
        commit_local_fn: CommitLocalFn,
    ) !void {
        if (self.finished) return error.SushiTpVerifyAlreadyFinished;
        try lead_fn(lead_ctx, entries, flags);
        try commit_local_fn(commit_ctx);
        self.finished = true;
        self.hooks = null;
    }

    /// Rolls back via `drop_local` if neither `finishGroup` nor `disown` succeeded.
    pub fn abortIfUnfinished(self: *GroupVerifyGuard) void {
        if (self.finished) return;
        self.finished = true;
        if (self.hooks) |h| {
            h.drop_local(h.ctx);
            self.hooks = null;
        }
    }
};

/// Mandatory typed contract for every model architecture connecting to `tp.runFollower(...)`.
/// Core lifecycle & forward hooks (`on_warm`, `on_reset_cache`, `on_prefill`, `on_verify`,
/// `on_forward_rows`, `on_drop_req`) are NON-OPTIONAL; omitting any of them is a compile error.
pub const FollowerContract = struct {
    ctx: *anyopaque,

    // ── Mandatory non-optional callbacks ──
    on_warm: *const fn (*anyopaque, bool) anyerror!void,
    on_reset_cache: *const fn (*anyopaque) anyerror!void,
    on_prefill: *const fn (*anyopaque, Header, []const u32, ?MediaMeta) anyerror!void,
    on_verify: *const fn (*anyopaque, Header, u64, []const u32) anyerror!void,
    on_forward_rows: *const fn (*anyopaque, Header, []const u32) anyerror!void,
    on_drop_req: *const fn (*anyopaque, u64) void,

    // ── Optional model-capability callbacks ──
    on_end: ?*const fn (*anyopaque, u64, u32) anyerror!void = null,
    on_begin_group: ?*const fn (*anyopaque, Header, u64, []const u32) anyerror!void = null,
    on_drop_group: ?*const fn (*anyopaque, u64) void = null,
    on_finish_group: ?*const fn (*anyopaque, []const FinishGroupEntry, u32) anyerror!void = null,
    on_draft: ?*const fn (*anyopaque, Header, []const u32) anyerror!void = null,
    on_draft_batch: ?*const fn (*anyopaque, Header, []const u32) anyerror!void = null,
    on_reserve_req: ?*const fn (*anyopaque, Header, []const u32) anyerror!void = null,
    on_restore_state: ?*const fn (*anyopaque, Header, []const u32) anyerror!void = null,
    on_snap_restore: ?*const fn (*anyopaque, u64, EpochedSnapId, EpochedSnapId) anyerror!void = null,
    on_snap_lean: ?*const fn (*anyopaque, EpochedSnapId) anyerror!void = null,
    on_snap_free: ?*const fn (*anyopaque, EpochedSnapId) void = null,
    on_book: ?*const fn (*anyopaque, Book, [4]u32) anyerror!void = null,

    /// Comptime-checked builder binding a concrete follower handler struct `T` to `FollowerContract`.
    pub fn from(comptime T: type, ptr: *T) FollowerContract {
        comptime {
            for (.{ "onWarm", "onResetCache", "onPrefill", "onVerify", "onForwardRows", "onDropReq" }) |req_decl| {
                if (!@hasDecl(T, req_decl)) {
                    @compileError("FollowerContract violation (" ++ @typeName(T) ++ "): missing mandatory method `pub fn " ++ req_decl ++ "`");
                }
            }
        }
        const Adapter = struct {
            inline fn selfOf(raw: *anyopaque) *T {
                return @ptrCast(@alignCast(raw));
            }
            fn onWarm(raw: *anyopaque, stop_on_warm: bool) anyerror!void {
                return selfOf(raw).onWarm(stop_on_warm);
            }
            fn onResetCache(raw: *anyopaque) anyerror!void {
                return selfOf(raw).onResetCache();
            }
            fn onPrefill(raw: *anyopaque, hdr: Header, payload: []const u32, media: ?MediaMeta) anyerror!void {
                return selfOf(raw).onPrefill(hdr, payload, media);
            }
            fn onVerify(raw: *anyopaque, hdr: Header, rid: u64, ids: []const u32) anyerror!void {
                return selfOf(raw).onVerify(hdr, rid, ids);
            }
            fn onForwardRows(raw: *anyopaque, hdr: Header, payload: []const u32) anyerror!void {
                return selfOf(raw).onForwardRows(hdr, payload);
            }
            fn onDropReq(raw: *anyopaque, rid: u64) void {
                selfOf(raw).onDropReq(rid);
            }
            fn onEnd(raw: *anyopaque, rid: u64, accepted: u32) anyerror!void {
                return selfOf(raw).onEnd(rid, accepted);
            }
            fn onBeginGroup(raw: *anyopaque, hdr: Header, rid: u64, payload: []const u32) anyerror!void {
                return selfOf(raw).onBeginGroup(hdr, rid, payload);
            }
            fn onDropGroup(raw: *anyopaque, rid: u64) void {
                selfOf(raw).onDropGroup(rid);
            }
            fn onFinishGroup(raw: *anyopaque, entries: []const FinishGroupEntry, flags: u32) anyerror!void {
                return selfOf(raw).onFinishGroup(entries, flags);
            }
            fn onDraft(raw: *anyopaque, hdr: Header, payload: []const u32) anyerror!void {
                return selfOf(raw).onDraft(hdr, payload);
            }
            fn onDraftBatch(raw: *anyopaque, hdr: Header, payload: []const u32) anyerror!void {
                return selfOf(raw).onDraftBatch(hdr, payload);
            }
            fn onReserveReq(raw: *anyopaque, hdr: Header, payload: []const u32) anyerror!void {
                return selfOf(raw).onReserveReq(hdr, payload);
            }
            fn onRestoreState(raw: *anyopaque, hdr: Header, payload: []const u32) anyerror!void {
                return selfOf(raw).onRestoreState(hdr, payload);
            }
            fn onSnapRestore(raw: *anyopaque, rid: u64, cp_snap: EpochedSnapId, rows_snap: EpochedSnapId) anyerror!void {
                return selfOf(raw).onSnapRestore(rid, cp_snap, rows_snap);
            }
            fn onSnapLean(raw: *anyopaque, snap: EpochedSnapId) anyerror!void {
                return selfOf(raw).onSnapLean(snap);
            }
            fn onSnapFree(raw: *anyopaque, snap: EpochedSnapId) void {
                selfOf(raw).onSnapFree(snap);
            }
            fn onBook(raw: *anyopaque, kind: Book, args: [4]u32) anyerror!void {
                return selfOf(raw).onBook(kind, args);
            }
        };
        return .{
            .ctx = @ptrCast(ptr),
            .on_warm = Adapter.onWarm,
            .on_reset_cache = Adapter.onResetCache,
            .on_prefill = Adapter.onPrefill,
            .on_verify = Adapter.onVerify,
            .on_forward_rows = Adapter.onForwardRows,
            .on_drop_req = Adapter.onDropReq,
            .on_end = if (@hasDecl(T, "onEnd")) Adapter.onEnd else null,
            .on_begin_group = if (@hasDecl(T, "onBeginGroup")) Adapter.onBeginGroup else null,
            .on_drop_group = if (@hasDecl(T, "onDropGroup")) Adapter.onDropGroup else null,
            .on_finish_group = if (@hasDecl(T, "onFinishGroup")) Adapter.onFinishGroup else null,
            .on_draft = if (@hasDecl(T, "onDraft")) Adapter.onDraft else null,
            .on_draft_batch = if (@hasDecl(T, "onDraftBatch")) Adapter.onDraftBatch else null,
            .on_reserve_req = if (@hasDecl(T, "onReserveReq")) Adapter.onReserveReq else null,
            .on_restore_state = if (@hasDecl(T, "onRestoreState")) Adapter.onRestoreState else null,
            .on_snap_restore = if (@hasDecl(T, "onSnapRestore")) Adapter.onSnapRestore else null,
            .on_snap_lean = if (@hasDecl(T, "onSnapLean")) Adapter.onSnapLean else null,
            .on_snap_free = if (@hasDecl(T, "onSnapFree")) Adapter.onSnapFree else null,
            .on_book = if (@hasDecl(T, "onBook")) Adapter.onBook else null,
        };
    }
};
