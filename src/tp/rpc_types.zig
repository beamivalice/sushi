//! Pure-`std` TP RPC wire types (`Op`, `Book`, `Header`, `Handshake`, `GroupVerifyHooks`, `beginGroupVerify`).
//! Imported by both `src/tp/rpc.zig` (inside `expert_io_tp.o`) and external callers (e.g. `ablation.zig`, `tp_types.zig`).
const std = @import("std");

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
};

comptime {
    std.debug.assert(@sizeOf(Header) == 64);
}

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
    try hooks.begin_local(hooks.ctx, rows);
    errdefer hooks.drop_local(hooks.ctx);
    try hooks.lead_begin_group(hooks.ctx, rows);
}
