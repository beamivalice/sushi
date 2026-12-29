//! Flat content-addressed blob store for the SSD prefix cache (host tier, MLX-free).
//!
//! Stores immutable blobs under a flat two-level `(namespace, key)` address space (e.g.
//! `("e1", "c000000.safetensors")` or top-level `("", "key")`) with explicit blob refcounts
//! for zero-copy sharing across forked conversations.
//!
//! Each blob is a list of extents pointing to 128-bit `(xxh3, wyhash)` content-addressed blocks
//! stored once in append-only pack files under `<root>/v/packs/<id>.pack`. Metadata mutations are
//! checksummed journal records written before being applied, flushed with Darwin-safe `F_FULLFSYNC`
//! when `Options.sync_journal` is enabled, and periodically compacted into an atomic snapshot.
//! Dead pack runs are coalesced and reclaimed via 4 KiB-aligned `F_PUNCHHOLE`; empty packs are
//! unlinked. Pre-1.10.0 POSIX-VFS directories (missing or mismatched `<root>/v/format`) cleanly
//! reset on open.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const xxh3 = @import("../xxh3.zig");
const write_stats = @import("../disk_write_stats.zig");
const io_util = @import("../io_util.zig");
const err_name = @import("../err_name.zig");
const log = @import("../log.zig");

const Allocator = std.mem.Allocator;
pub const Dir = std.Io.Dir;
const File = std.Io.File;

pub const Kind = write_stats.Kind;

/// Magic and on-disk format version stored in `<root>/v/format`.
/// v1 was the unversioned pre-1.10.0 POSIX-VFS layout; v2 is this flat CAS blob store.
pub const FORMAT_MAGIC: [8]u8 = "SUSHICAS".*;
pub const FORMAT_VERSION: u32 = 2;
pub const FORMAT_HEADER_BYTES: usize = 12;

/// Tag of a segment that belongs to no tensor or row group.
pub const UNTAGGED: u32 = std.math.maxInt(u32);
/// Block size for unstructured byte blobs (`tokens.bin`, `meta.json`).
pub const BYTE_BLOCK: usize = 16 * 1024;

const MAX_NAME = 255;
pub const FRAME_HEAD = 12;
/// Snapshot footer record size (tag, sequence, next blob id, last mtime, last sequence).
/// An empty compacted store keeps only this record in `snapshot`.
pub const state_record_bytes: u64 = FRAME_HEAD + wireSize(.state);
/// `F_PUNCHHOLE` frees whole filesystem blocks only: APFS's are 4 KiB.
const HOLE_ALIGN: u64 = 4096;
/// Bounded pack descriptor cache size (active writer pack included).
pub const max_open_packs = 64;

const max_run_iovecs = 1024;
const max_run_call_bytes: usize = 1 << 30;

/// One block of a blob. `tensor` and `group` are caller tags preserved across reads.
pub const Segment = struct {
    bytes: []const u8,
    tensor: u32 = UNTAGGED,
    group: u32 = UNTAGGED,
};

pub const Payload = struct { kind: Kind, segments: []const Segment };

pub const OwnedPayload = struct {
    kind: Kind,
    segments: []Segment,

    pub fn deinit(self: OwnedPayload, allocator: Allocator) void {
        for (self.segments) |s| allocator.free(s.bytes);
        allocator.free(self.segments);
    }
};

pub const Options = struct {
    pack_limit: u64 = 1 << 30,
    /// Replay metadata without mutating any file on disk; queries only.
    read_only: bool = false,
    /// Auto-compact journal into snapshot once it exceeds `max(compact_min_bytes, 2 * snapshot_len)`.
    compact_min_bytes: u64 = 4 << 20,
    /// Flush journal/snapshot/format via Darwin-safe `F_FULLFSYNC` (with `E.NOTSUP` -> `fsync` fallback).
    sync_journal: bool = !build_options.test_seams,
};

pub const Stat = struct { size: u64, nlink: u32, ino: u64, mtime_ns: i128, is_dir: bool };
pub const DirEntry = struct { name: []u8, is_dir: bool };

pub const Gate = struct {
    at: enum { hash, pack_write, read },
    entered: std.atomic.Value(bool) = .init(false),
    open: std.atomic.Value(bool) = .init(false),
};

pub const Ticket = struct { id: u64, data_bytes: u64, size: u64 };
pub const Landed = struct { size: u64, data_bytes: u64, journal_bytes: u64 };
pub const KindStats = struct { data_bytes: u64 = 0, blocks: u64 = 0, dedup_blocks: u64 = 0, dedup_bytes: u64 = 0 };
pub const Recovery = struct {
    journal_torn_bytes: u64 = 0,
    pack_tail_bytes: u64 = 0,
    snapshot_dropped: bool = false,
    format_reset: bool = false,
};

pub const HoldMode = enum { create, replace, overwrite };

const Addr = struct { xxh: u64, wy: u64 };
const BlockKey = struct { addr: Addr, len: u32 };

const Ext = struct {
    addr: Addr,
    len: u32,
    tensor: u32,
    group: u32,

    fn key(e: Ext) BlockKey {
        return .{ .addr = e.addr, .len = e.len };
    }
    fn eql(a: Ext, b: Ext) bool {
        return a.addr.xxh == b.addr.xxh and a.addr.wy == b.addr.wy and a.len == b.len and a.tensor == b.tensor and a.group == b.group;
    }
};

pub const Block = struct { pack: u32, off: u32, kind: Kind, refs: u32, verified: bool };
pub const Ref = struct { ext: Ext, pack: u32, off: u32, kind: Kind };

const DeadRuns = struct {
    by_start: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    by_end: std.AutoHashMapUnmanaged(u32, u32) = .empty,

    fn deinit(self: *DeadRuns, a: Allocator) void {
        self.by_start.deinit(a);
        self.by_end.deinit(a);
    }
};

const Pack = struct {
    on_disk: bool = false,
    size: u64 = 0,
    live_blocks: u32 = 0,
    live_bytes: u64 = 0,
    unfilled: u32 = 0,
    holes: u64 = 0,
    dead: DeadRuns = .{},
};

const PackFiles = struct {
    mutex: std.Io.Mutex = .init,
    slots: [max_open_packs]?Slot = @splat(null),
    clock: u64 = 0,
    writing: ?u32 = null,

    const Slot = struct { id: u32, file: File, users: u32, used: u64, dropped: bool = false };
};

const PackUse = struct { id: u32, file: File, cached: bool };
const Hole = struct { pack: u32, off: u64, len: u64 };

/// Immutable content-addressed blob referenced by one or more `(namespace, key)` bindings.
const Blob = struct {
    id: u64,
    refs: u32,
    mtime: i128,
    kind: Kind,
    size: u64,
    exts: std.ArrayList(Ext) = .empty,
};

const Namespace = struct {
    blobs: std.StringHashMapUnmanaged(*Blob) = .empty,
};

const KeyPair = struct { ns: []const u8, key: []const u8 };

const ParsedPath = union(enum) {
    root,
    one: []const u8,
    two: KeyPair,
};

/// Parses a flat path into root, 1 component (`ns` or root-level key), or 2 components `(ns, key)`.
/// Rejects `.`, `..`, NUL, >255-byte components, or paths deeper than 2 levels.
pub fn parsePath(path: []const u8) !ParsedPath {
    var comps: [2][]const u8 = undefined;
    var n: usize = 0;
    var it = std.mem.tokenizeScalar(u8, path, '/');
    while (it.next()) |name| {
        if (name.len > MAX_NAME or n == 2) return error.InvalidPath;
        if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return error.InvalidPath;
        if (std.mem.indexOfScalar(u8, name, 0) != null) return error.InvalidPath;
        comps[n] = name;
        n += 1;
    }
    return switch (n) {
        0 => .root,
        1 => .{ .one = comps[0] },
        2 => .{ .two = .{ .ns = comps[0], .key = comps[1] } },
        else => unreachable,
    };
}

fn parseBlobPath(path: []const u8) !KeyPair {
    return switch (try parsePath(path)) {
        .root => error.InvalidPath,
        .one => |k| .{ .ns = "", .key = k },
        .two => |p| p,
    };
}

fn addrOf(bytes: []const u8) Addr {
    return .{ .xxh = xxh3.hash(bytes), .wy = std.hash.Wyhash.hash(0, bytes) };
}

/// Cuts `bytes` into `BYTE_BLOCK` slices borrowing `bytes`. Caller frees the slice array.
pub fn byteSegments(allocator: Allocator, bytes: []const u8) ![]Segment {
    const n = (bytes.len + BYTE_BLOCK - 1) / BYTE_BLOCK;
    const segs = try allocator.alloc(Segment, n);
    for (segs, 0..) |*s, i| {
        s.* = .{ .bytes = bytes[i * BYTE_BLOCK ..][0..@min(BYTE_BLOCK, bytes.len - i * BYTE_BLOCK)] };
    }
    return segs;
}

pub fn ownedBytes(a: Allocator, bytes: []const u8, kind: Kind) !OwnedPayload {
    const views = try byteSegments(a, bytes);
    defer a.free(views);
    const segs = try a.alloc(Segment, views.len);
    var made: usize = 0;
    errdefer {
        for (segs[0..made]) |sg| a.free(sg.bytes);
        a.free(segs);
    }
    for (views, segs) |src, *dst| {
        dst.* = .{ .bytes = try a.dupe(u8, src.bytes) };
        made += 1;
    }
    return .{ .kind = kind, .segments = segs };
}

fn clonePayload(a: Allocator, p: Payload) !OwnedPayload {
    const segs = try a.alloc(Segment, p.segments.len);
    var made: usize = 0;
    errdefer {
        for (segs[0..made]) |sg| a.free(sg.bytes);
        a.free(segs);
    }
    for (p.segments, segs) |src, *dst| {
        dst.* = .{ .bytes = try a.dupe(u8, src.bytes), .tensor = src.tensor, .group = src.group };
        made += 1;
    }
    return .{ .kind = p.kind, .segments = segs };
}

// ---------------------------------------------------------------- staging types

const Staged = struct {
    ns: []u8,
    key: []u8,
    mode: HoldMode,
    kind: Kind,
    held: std.Deque(OwnedPayload) = .empty,
    hashed: ?Hashed = null,
    fill: ?Fill = null,
    exts: []Ext = &.{},

    fn freeHeld(self: *Staged, a: Allocator) void {
        while (self.held.popFront()) |h| h.deinit(a);
        self.held.deinit(a);
        if (self.hashed) |h| h.deinit(a);
        self.hashed = null;
        if (self.fill) |f| f.deinit(a);
        self.fill = null;
    }
};

const Hashed = struct {
    payload: OwnedPayload,
    addrs: []Addr,

    fn deinit(self: Hashed, a: Allocator) void {
        self.payload.deinit(a);
        a.free(self.addrs);
    }
};

const Fill = struct {
    payload: OwnedPayload,
    slots: []Slot,

    const Slot = union(enum) {
        empty,
        shared: Ext,
        at: struct { ext: Ext, pack: u32, off: u32 },
        repeat: usize,
    };

    fn deinit(self: Fill, a: Allocator) void {
        self.payload.deinit(a);
        a.free(self.slots);
    }
};

/// Pre-allocated memory for a journaled `.put` so `publishTicket` cannot fail on OOM.
const PreparedPut = struct {
    map: *std.StringHashMapUnmanaged(*Blob),
    key: []const u8,
    owned_key: ?[]u8,
    blob: *Blob,

    fn deinit(self: *PreparedPut, a: Allocator) void {
        if (self.owned_key) |k| a.free(k);
        self.blob.exts.deinit(a);
        a.destroy(self.blob);
    }
};

const Pending = struct { id: u64, arena: std.heap.ArenaAllocator, rec: Rec, prep: PreparedPut };

// ---------------------------------------------------------------- journal codec (v2)

const REC_HEAD_BYTES: usize = @sizeOf(u8) + @sizeOf(u64);
const REF_WIRE_BYTES: usize = @sizeOf(u64) * 2 + @sizeOf(u32) * 5 + @sizeOf(u8);

comptime {
    std.debug.assert(REF_WIRE_BYTES == 37);
    std.debug.assert(state_record_bytes == 45);
}

pub const Tag = enum(u8) {
    create_ns = 1,
    put = 2,
    share = 3,
    delete = 4,
    delete_ns = 5,
    touch = 6,
    state = 7,
};

pub const Rec = union(Tag) {
    create_ns: []const u8,
    put: struct { ns: []const u8, key: []const u8, blob_id: u64, mtime: i64, kind: Kind, keep: u32, refs: []const Ref },
    share: struct { from_ns: []const u8, from_key: []const u8, to_ns: []const u8, to_key: []const u8 },
    delete: KeyPair,
    delete_ns: []const u8,
    touch: struct { ns: []const u8, key: []const u8, mtime: i64 },
    state: struct { next_id: u64, last_mtime: i64, last_seq: u64 },
};

/// Fixed (minimum) WAL record payload wire size in bytes for `t` (excluding `FRAME_HEAD` and
/// variable string/ref payload bytes). Exhaustively keyed on `Tag` so codec/tag drift fails at comptime.
pub fn wireSize(comptime t: Tag) usize {
    return REC_HEAD_BYTES + switch (t) {
        .create_ns => @sizeOf(u16),
        .put => 2 * @sizeOf(u16) + @sizeOf(u64) + @sizeOf(i64) + @sizeOf(u8) + 2 * @sizeOf(u32),
        .share => 4 * @sizeOf(u16),
        .delete => 2 * @sizeOf(u16),
        .delete_ns => @sizeOf(u16),
        .touch => 2 * @sizeOf(u16) + @sizeOf(i64),
        .state => @sizeOf(u64) + @sizeOf(i64) + @sizeOf(u64),
    };
}

pub fn payloadWireSize(rec: Rec) usize {
    return switch (rec) {
        .create_ns => |ns| wireSize(.create_ns) + ns.len,
        .put => |p| wireSize(.put) + p.ns.len + p.key.len + p.refs.len * REF_WIRE_BYTES,
        .share => |s| wireSize(.share) + s.from_ns.len + s.from_key.len + s.to_ns.len + s.to_key.len,
        .delete => |d| wireSize(.delete) + d.ns.len + d.key.len,
        .delete_ns => |ns| wireSize(.delete_ns) + ns.len,
        .touch => |t| wireSize(.touch) + t.ns.len + t.key.len,
        .state => wireSize(.state),
    };
}

pub const Enc = struct {
    list: std.ArrayList(u8) = .empty,
    a: Allocator,

    fn int(self: *Enc, comptime T: type, v: T) !void {
        var b: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &b, v, .little);
        try self.list.appendSlice(self.a, &b);
    }
    fn str(self: *Enc, s: []const u8) !void {
        try self.int(u16, @intCast(s.len));
        try self.list.appendSlice(self.a, s);
    }
    fn ref(self: *Enc, r: Ref) !void {
        try self.int(u64, r.ext.addr.xxh);
        try self.int(u64, r.ext.addr.wy);
        try self.int(u32, r.pack);
        try self.int(u32, r.off);
        try self.int(u32, r.ext.len);
        try self.int(u8, @backingInt(r.kind));
        try self.int(u32, r.ext.tensor);
        try self.int(u32, r.ext.group);
    }
    fn refs(self: *Enc, keep: u32, rs: []const Ref) !void {
        try self.int(u32, keep);
        try self.int(u32, @intCast(rs.len));
        for (rs) |r| try self.ref(r);
    }
};

const Dec = struct {
    buf: []const u8,
    pos: usize = 0,

    fn int(self: *Dec, comptime T: type) !T {
        if (self.pos + @sizeOf(T) > self.buf.len) return error.VfsCorrupt;
        const v = std.mem.readInt(T, self.buf[self.pos..][0..@sizeOf(T)], .little);
        self.pos += @sizeOf(T);
        return v;
    }
    fn str(self: *Dec) ![]const u8 {
        const n = try self.int(u16);
        if (self.pos + n > self.buf.len) return error.VfsCorrupt;
        defer self.pos += n;
        return self.buf[self.pos..][0..n];
    }
    fn kind(self: *Dec) !Kind {
        return std.enums.fromInt(Kind, try self.int(u8)) orelse error.VfsCorrupt;
    }
    fn ref(self: *Dec) !Ref {
        const xxh = try self.int(u64);
        const wy = try self.int(u64);
        const pack = try self.int(u32);
        const off = try self.int(u32);
        const len = try self.int(u32);
        const k = try self.kind();
        const tensor = try self.int(u32);
        const group = try self.int(u32);
        return .{ .ext = .{ .addr = .{ .xxh = xxh, .wy = wy }, .len = len, .tensor = tensor, .group = group }, .pack = pack, .off = off, .kind = k };
    }
    fn refs(self: *Dec, a: Allocator) !struct { keep: u32, refs: []Ref } {
        const keep = try self.int(u32);
        const n = try self.int(u32);
        if (n > (self.buf.len - self.pos) / REF_WIRE_BYTES) return error.VfsCorrupt;
        const out = try a.alloc(Ref, n);
        for (out) |*r| r.* = try self.ref();
        return .{ .keep = keep, .refs = out };
    }
};

pub fn encodeRec(e: *Enc, seq: u64, rec: Rec) !void {
    const start = e.list.items.len;
    try e.list.appendNTimes(e.a, 0, FRAME_HEAD);
    const tag: Tag = rec;
    try e.int(u8, @backingInt(tag));
    try e.int(u64, seq);
    switch (rec) {
        .create_ns => |ns| try e.str(ns),
        .put => |p| {
            try e.str(p.ns);
            try e.str(p.key);
            try e.int(u64, p.blob_id);
            try e.int(i64, p.mtime);
            try e.int(u8, @backingInt(p.kind));
            try e.refs(p.keep, p.refs);
        },
        .share => |s| {
            try e.str(s.from_ns);
            try e.str(s.from_key);
            try e.str(s.to_ns);
            try e.str(s.to_key);
        },
        .delete => |d| {
            try e.str(d.ns);
            try e.str(d.key);
        },
        .delete_ns => |ns| try e.str(ns),
        .touch => |t| {
            try e.str(t.ns);
            try e.str(t.key);
            try e.int(i64, t.mtime);
        },
        .state => |s| {
            try e.int(u64, s.next_id);
            try e.int(i64, s.last_mtime);
            try e.int(u64, s.last_seq);
        },
    }
    const payload = e.list.items[start + FRAME_HEAD ..];
    std.debug.assert(payload.len == payloadWireSize(rec));
    std.mem.writeInt(u32, e.list.items[start..][0..4], @intCast(payload.len), .little);
    std.mem.writeInt(u64, e.list.items[start + 4 ..][0..8], xxh3.hash(payload), .little);
}

pub const Decoded = struct { seq: u64, rec: Rec };

pub fn decodeRec(a: Allocator, payload: []const u8) !Decoded {
    var d: Dec = .{ .buf = payload };
    const tag = std.enums.fromInt(Tag, try d.int(u8)) orelse return error.VfsCorrupt;
    const min_bytes: usize = switch (tag) {
        inline else => |t| wireSize(t),
    };
    if (payload.len < min_bytes) return error.VfsCorrupt;
    const seq = try d.int(u64);
    const rec: Rec = switch (tag) {
        .create_ns => .{ .create_ns = try d.str() },
        .put => blk: {
            const ns = try d.str();
            const key = try d.str();
            const blob_id = try d.int(u64);
            const mtime = try d.int(i64);
            const kind = try d.kind();
            const r = try d.refs(a);
            break :blk .{ .put = .{ .ns = ns, .key = key, .blob_id = blob_id, .mtime = mtime, .kind = kind, .keep = r.keep, .refs = r.refs } };
        },
        .share => .{ .share = .{
            .from_ns = try d.str(),
            .from_key = try d.str(),
            .to_ns = try d.str(),
            .to_key = try d.str(),
        } },
        .delete => .{ .delete = .{ .ns = try d.str(), .key = try d.str() } },
        .delete_ns => .{ .delete_ns = try d.str() },
        .touch => .{ .touch = .{ .ns = try d.str(), .key = try d.str(), .mtime = try d.int(i64) } },
        .state => .{ .state = .{ .next_id = try d.int(u64), .last_mtime = try d.int(i64), .last_seq = try d.int(u64) } },
    };
    if (d.pos != payload.len or d.pos != payloadWireSize(rec)) return error.VfsCorrupt;
    return .{ .seq = seq, .rec = rec };
}

// ---------------------------------------------------------------- OS primitives

fn pageDown(x: u64) u64 {
    return x & ~(HOLE_ALIGN - 1);
}

fn pageUp(x: u64) u64 {
    return pageDown(x + HOLE_ALIGN - 1);
}

const FPunchhole = extern struct { fp_flags: c_uint = 0, reserved: c_uint = 0, fp_offset: i64, fp_length: i64 };

fn punchHole(f: File, off: u64, len: u64) std.posix.E {
    var ph: FPunchhole = .{ .fp_offset = @intCast(off), .fp_length = @intCast(len) };
    while (true) {
        const err = std.posix.errno(std.c.fcntl(f.handle, std.c.F.PUNCHHOLE, &ph));
        if (err == .INTR) continue;
        return err;
    }
}

pub fn isFullFsyncUnsupported(err: c_int) bool {
    const is_notsup = if (comptime @hasField(std.c.E, "NOTSUP")) err == @backingInt(std.c.E.NOTSUP) else false;
    return is_notsup or
        err == @backingInt(std.c.E.OPNOTSUPP) or
        err == @backingInt(std.c.E.INVAL) or
        err == @backingInt(std.c.E.NOTTY);
}

/// Flushes file data through the drive's write cache via Darwin `F_FULLFSYNC`, falling back to
/// `fsync` only when the filesystem/descriptor reports `F_FULLFSYNC` unsupported.
pub fn fullSync(fd: std.c.fd_t) !void {
    if (comptime @hasDecl(std.c.F, "FULLFSYNC")) {
        while (true) {
            if (std.c.fcntl(fd, std.c.F.FULLFSYNC) == 0) return;
            const err = std.c._errno().*;
            if (err == @backingInt(std.c.E.INTR)) continue;
            if (!isFullFsyncUnsupported(err)) return error.InputOutput;
            break;
        }
    }
    while (true) {
        if (std.c.fsync(fd) == 0) return;
        if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
        return error.InputOutput;
    }
}

pub fn shouldWarnFailure(count: u64) bool {
    if (count == 0) return false;
    if (count <= 1024) return (count & (count - 1)) == 0;
    return count % 1024 == 0;
}

/// Test counters: `.pack` descriptors configured `F_NOCACHE=1` / `F_RDAHEAD=0` through this module.
pub const TestCounters = struct {
    nocache_set: std.atomic.Value(u32) = .init(0),
    readahead_off: std.atomic.Value(u32) = .init(0),
};
pub var test_counters: TestCounters = .{};

/// `F_NOCACHE=1`, `F_RDAHEAD=0` on Darwin; mandatory on every `.pack` descriptor this module opens
/// so multi-GB prefix pack I/O never bloats macOS UBC file-backed RAM.
fn configurePackFd(fd: std.c.fd_t) void {
    if (comptime builtin.os.tag.isDarwin()) {
        _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
        _ = std.c.fcntl(fd, std.c.F.RDAHEAD, @as(c_int, 0));
    }
    if (comptime build_options.test_seams) {
        _ = test_counters.nocache_set.fetchAdd(1, .monotonic);
        _ = test_counters.readahead_off.fetchAdd(1, .monotonic);
    }
}

fn createFileNoFollow(dir: Dir, sub_path: []const u8, truncate: bool) !File {
    var flags: std.posix.O = .{
        .ACCMODE = .RDWR,
        .CREAT = true,
        .TRUNC = truncate,
        .NOFOLLOW = true,
        .CLOEXEC = true,
    };
    if (@hasField(std.posix.O, "LARGEFILE")) flags.LARGEFILE = true;
    const fd = try std.posix.openat(dir.handle, sub_path, flags, 0o666);
    return .{ .handle = fd, .flags = .{ .nonblocking = false } };
}

fn readFileNoFollowAlloc(dir: Dir, io: std.Io, sub_path: []const u8, a: Allocator, max_bytes: usize) ![]u8 {
    const f = try dir.openFile(io, sub_path, .{ .mode = .read_only, .follow_symlinks = false });
    defer f.close(io);
    var r = f.reader(io, &.{});
    return r.interface.allocRemaining(a, .limited(max_bytes)) catch |err| switch (err) {
        error.ReadFailed => return r.err orelse error.ReadFailed,
        error.OutOfMemory, error.StreamTooLong => |e| return e,
    };
}

fn formatHeaderBytes() [FORMAT_HEADER_BYTES]u8 {
    var out: [FORMAT_HEADER_BYTES]u8 = undefined;
    @memcpy(out[0..8], &FORMAT_MAGIC);
    std.mem.writeInt(u32, out[8..12], FORMAT_VERSION, .little);
    return out;
}

// ---------------------------------------------------------------- Store

pub const Store = struct {
    allocator: Allocator,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    opts: Options,
    vdir: Dir,

    namespaces: std.StringHashMapUnmanaged(Namespace) = .empty,
    root_blobs: std.StringHashMapUnmanaged(*Blob) = .empty,

    blocks: std.AutoHashMapUnmanaged(BlockKey, Block) = .empty,
    packs: std.AutoHashMapUnmanaged(u32, Pack) = .empty,
    files: PackFiles = .{},
    active: ?u32 = null,
    next_pack: u32 = 0,

    journal: ?File = null,
    journal_len: u64 = 0,
    snapshot_len: u64 = 0,
    seq: u64 = 0,
    next_id: u64 = 2,
    last_mtime: i128 = 0,
    logical_total: u64 = 0,

    tickets: std.AutoHashMapUnmanaged(u64, Staged) = .empty,
    next_ticket: u64 = 1,
    kind_stats: [write_stats.kind_count]KindStats = @splat(.{}),

    pending: ?Pending = null,
    replaying: bool = false,
    /// Bumped on every insert into / removal from `blocks`; lets recovery tell whether a sorted live-span slice
    /// taken after the snapshot replay is still exact once the journal has been replayed.
    blocks_gen: u64 = 0,
    /// Number of `sortedLiveSpans` passes run on this store (open-time recovery should need exactly one).
    span_sorts: u32 = 0,
    seen_end: std.AutoHashMapUnmanaged(u32, u64) = .empty,
    scratch: std.ArrayList(u8) = .empty,

    recovered: Recovery = .{},
    verify_count: u64 = 0,
    pinned_reads: std.atomic.Value(u64) = .init(0),
    holes: std.ArrayList(Hole) = .empty,
    holes_refused: bool = false,
    compact_failures: std.atomic.Value(u64) = .init(0),
    pack_delete_failures: std.atomic.Value(u64) = .init(0),
    broken: std.atomic.Value(bool) = .init(false),

    gate: if (build_options.test_seams) ?*Gate else void = if (build_options.test_seams) null else {},
    punch_limit: if (build_options.test_seams) ?usize else void = if (build_options.test_seams) null else {},
    fail_apply_once: if (build_options.test_seams) bool else void = if (build_options.test_seams) false else {},
    fail_rollback_set_length: if (build_options.test_seams) bool else void = if (build_options.test_seams) false else {},
    fail_write_substr: if (build_options.test_seams) ?[]const u8 else void = if (build_options.test_seams) null else {},

    /// Rebinds `self.io` onto the caller compile unit's `std.Io.Threaded` vtable under `-Dunits=true`
    /// so `engine.o` and arch `.o` units invoking `DiskTier`/`Store` always match their own error table.
    inline fn localIo(self: *const Store) std.Io {
        return io_util.local(self.io);
    }

    pub fn open(allocator: Allocator, io: std.Io, root: []const u8, opts: Options) !*Store {
        if (!opts.read_only) {
            try io_util.makeDirPath(io, root);
            var rdir = try Dir.openDirAbsolute(io, root, .{});
            defer rdir.close(io);
            rdir.createDir(io, "v", .default_dir) catch |err| switch (err) {
                error.PathAlreadyExists => {},
                else => return err,
            };
        }
        const v_path = try std.fmt.allocPrint(allocator, "{s}/v", .{root});
        defer allocator.free(v_path);
        var vdir = try Dir.openDirAbsolute(io, v_path, .{ .iterate = true, .follow_symlinks = false });
        errdefer vdir.close(io);

        if (!opts.read_only) {
            vdir.createDir(io, "packs", .default_dir) catch |err| switch (err) {
                error.PathAlreadyExists => {},
                else => return err,
            };
            var pdir = try vdir.openDir(io, "packs", .{ .follow_symlinks = false });
            pdir.close(io);
        }

        const self = try allocator.create(Store);
        errdefer allocator.destroy(self);
        self.* = .{ .allocator = allocator, .io = io, .opts = opts, .vdir = vdir };

        const fmt_state = try self.checkOrInitFormat(v_path);
        if (fmt_state == .ro_incompatible) return self;

        self.journal = if (opts.read_only)
            vdir.openFile(io, "journal", .{ .follow_symlinks = false }) catch |err| switch (err) {
                error.FileNotFound => null,
                else => return err,
            }
        else
            try createFileNoFollow(vdir, "journal", false);
        errdefer if (self.journal) |j| j.close(io);

        const cached_spans = self.recover() catch |e| {
            self.freeState();
            return e;
        };
        defer if (cached_spans) |sp| allocator.free(sp);
        if (!opts.read_only) self.markGaps(cached_spans);
        return self;
    }

    pub fn close(self: *Store) void {
        const allocator = self.allocator;
        self.freeState();
        if (self.journal) |j| j.close(self.localIo());
        self.vdir.close(self.localIo());
        allocator.destroy(self);
    }

    fn freeState(self: *Store) void {
        const a = self.allocator;
        if (self.pending) |*p| {
            p.prep.deinit(a);
            p.arena.deinit();
            self.pending = null;
        }
        self.clearNamespaceMaps(false);
        self.blocks.deinit(a);
        var pit = self.packs.valueIterator();
        while (pit.next()) |p| p.dead.deinit(a);
        self.packs.deinit(a);
        for (&self.files.slots) |*s| if (s.*) |sl| {
            sl.file.close(self.localIo());
            s.* = null;
        };
        self.holes.deinit(a);
        var tit = self.tickets.valueIterator();
        while (tit.next()) |t| {
            a.free(t.ns);
            a.free(t.key);
            a.free(t.exts);
            t.freeHeld(a);
        }
        self.tickets.deinit(a);
        self.seen_end.deinit(a);
        self.scratch.deinit(a);
    }

    fn clearNamespaceMaps(self: *Store, drop_blocks: bool) void {
        const a = self.allocator;
        var rit = self.root_blobs.iterator();
        while (rit.next()) |kv| {
            a.free(kv.key_ptr.*);
            self.releaseBlob(kv.value_ptr.*, drop_blocks);
        }
        self.root_blobs.deinit(a);
        self.root_blobs = .empty;

        var nit = self.namespaces.iterator();
        while (nit.next()) |nkv| {
            a.free(nkv.key_ptr.*);
            var bit = nkv.value_ptr.blobs.iterator();
            while (bit.next()) |bkv| {
                a.free(bkv.key_ptr.*);
                self.releaseBlob(bkv.value_ptr.*, drop_blocks);
            }
            nkv.value_ptr.blobs.deinit(a);
        }
        self.namespaces.deinit(a);
        self.namespaces = .empty;
    }

    const FormatCheck = enum { ready, ro_incompatible };

    /// Validates `<root>/v/format`. On a pre-1.10.0 unversioned POSIX-VFS directory or mismatched
    /// version, cleanly wipes stale files and re-initializes to `FORMAT_VERSION` (or returns empty
    /// without mutating disk in `read_only` mode).
    fn checkOrInitFormat(self: *Store, v_path: []const u8) !FormatCheck {
        const want = formatHeaderBytes();
        var buf: [FORMAT_HEADER_BYTES + 4]u8 = undefined;
        const status: enum { valid, missing, mismatch } = blk: {
            const f = self.vdir.openFile(self.localIo(), "format", .{ .mode = .read_only, .follow_symlinks = false }) catch |err| switch (err) {
                error.FileNotFound => break :blk .missing,
                else => return err,
            };
            defer f.close(self.localIo());
            const n = f.readPositionalAll(self.localIo(), &buf, 0) catch break :blk .mismatch;
            if (n == want.len and std.mem.eql(u8, buf[0..want.len], &want)) break :blk .valid;
            break :blk .mismatch;
        };
        if (status == .valid) return .ready;

        const has_legacy = status == .mismatch or try self.hasLegacyFiles();
        if (has_legacy) {
            self.recovered.format_reset = true;
            if (self.opts.read_only) return .ro_incompatible;
            try self.wipeDirectoryContents();
            log.info("  [prefix-store] reset legacy/incompatible prefix cache in {s} to format v{d}\n", .{ v_path, FORMAT_VERSION });
        } else if (self.opts.read_only) {
            return .ready;
        }
        try self.writeFormatFile(&want);
        return .ready;
    }

    fn hasLegacyFiles(self: *Store) !bool {
        for ([_][]const u8{ "journal", "snapshot", "snapshot.tmp" }) |name| {
            if (self.vdir.statFile(self.localIo(), name, .{ .follow_symlinks = false })) |_| {
                return true;
            } else |err| switch (err) {
                error.FileNotFound => {},
                else => return err,
            }
        }
        var pdir = self.vdir.openDir(self.localIo(), "packs", .{ .iterate = true, .follow_symlinks = false }) catch |err| switch (err) {
            error.FileNotFound => return false,
            else => return err,
        };
        defer pdir.close(self.localIo());
        var it = pdir.iterate();
        while (try it.next(self.localIo())) |ent| {
            if (ent.kind == .file) return true;
        }
        return false;
    }

    fn wipeDirectoryContents(self: *Store) !void {
        for ([_][]const u8{ "format", "format.tmp", "snapshot", "snapshot.tmp", "journal" }) |name| {
            self.vdir.deleteFile(self.localIo(), name) catch |err| switch (err) {
                error.FileNotFound => {},
                else => return err,
            };
        }
        var pdir = self.vdir.openDir(self.localIo(), "packs", .{ .iterate = true, .follow_symlinks = false }) catch |err| switch (err) {
            error.FileNotFound => return,
            else => return err,
        };
        defer pdir.close(self.localIo());
        var names: std.ArrayList([]u8) = .empty;
        defer {
            for (names.items) |nm| self.allocator.free(nm);
            names.deinit(self.allocator);
        }
        var it = pdir.iterate();
        while (try it.next(self.localIo())) |ent| {
            if (ent.kind != .file) continue;
            const copy = try self.allocator.dupe(u8, ent.name);
            errdefer self.allocator.free(copy);
            try names.append(self.allocator, copy);
        }
        for (names.items) |nm| {
            pdir.deleteFile(self.localIo(), nm) catch |err| switch (err) {
                error.FileNotFound => {},
                else => return err,
            };
        }
    }

    fn writeFormatFile(self: *Store, header: *const [FORMAT_HEADER_BYTES]u8) !void {
        {
            const f = try createFileNoFollow(self.vdir, "format.tmp", true);
            defer f.close(self.localIo());
            errdefer self.vdir.deleteFile(self.localIo(), "format.tmp") catch {};
            try f.writePositionalAll(self.localIo(), header, 0);
            if (self.opts.sync_journal) try fullSync(f.handle);
        }
        try self.vdir.rename("format.tmp", self.vdir, "format", self.localIo());
        if (self.opts.sync_journal) try fullSync(self.vdir.handle);
    }

    pub fn lock(self: *Store) void {
        self.mutex.lockUncancelable(self.localIo());
    }
    pub fn unlock(self: *Store) void {
        self.mutex.unlock(self.localIo());
    }

    // ------------------------------------------------------------ public: blob staging & writes

    pub fn create(self: *Store, path: []const u8, p: Payload) !u64 {
        const owned = try clonePayload(self.allocator, p);
        const t = try self.hold(path, .create, owned);
        return (try self.publish(t)).size;
    }

    pub fn writeBytes(self: *Store, path: []const u8, kind: Kind, bytes: []const u8) !void {
        const owned = try ownedBytes(self.allocator, bytes, kind);
        const t = try self.hold(path, .replace, owned);
        _ = try self.publish(t);
    }

    /// Writes `bytes` at byte `off` of `path` (creating or truncating first when `truncate`),
    /// then sets its logical length to `len`. Unchanged leading `BYTE_BLOCK` blocks are deduplicated
    /// in pack storage and skipped via `keep` in the journal record.
    pub fn writeAt(self: *Store, path: []const u8, truncate: bool, off: u64, bytes: []const u8, len: u64) !void {
        if (self.opts.read_only) return error.AccessDenied;
        if (self.isBroken()) return error.VfsBroken;
        const a = self.allocator;
        const end = std.math.add(u64, off, bytes.len) catch return error.Overflow;
        const cap = std.math.cast(usize, @max(len, end)) orelse return error.Overflow;
        const out_len = std.math.cast(usize, len) orelse return error.Overflow;
        const off_usize = std.math.cast(usize, off) orelse return error.Overflow;
        const buf = try a.alloc(u8, cap);
        defer a.free(buf);
        @memset(buf, 0);
        if (!truncate) {
            const old = self.readBytes(a, path) catch |err| switch (err) {
                error.FileNotFound => null,
                else => return err,
            };
            if (old) |prev| {
                defer a.free(prev);
                @memcpy(buf[0..@min(prev.len, buf.len)], prev[0..@min(prev.len, buf.len)]);
            }
        }
        @memcpy(buf[off_usize..][0..bytes.len], bytes);
        try self.writeBytes(path, .meta, buf[0..out_len]);
    }

    pub fn publish(self: *Store, t: Ticket) !Landed {
        self.hashBlocks(t.id) catch |e| {
            self.abortTicket(t.id);
            return e;
        };
        const appended = self.appendBlocks(t.id) catch |e| {
            self.abortTicket(t.id);
            return e;
        };
        self.fillBlocks(t.id) catch |e| {
            self.abortTicket(t.id);
            return e;
        };
        const journal_bytes = self.journalRecord(t.id) catch |e| {
            self.abortTicket(t.id);
            return e;
        };
        self.publishTicket(t.id);
        return .{ .size = t.size, .data_bytes = appended, .journal_bytes = journal_bytes };
    }

    /// Stages a blob payload for the 6-step async background writer pipeline. Takes ownership of `payload`.
    pub fn hold(self: *Store, path: []const u8, mode: HoldMode, payload: OwnedPayload) !Ticket {
        errdefer payload.deinit(self.allocator);
        if (self.opts.read_only) return error.AccessDenied;
        if (self.isBroken()) return error.VfsBroken;
        try self.checkInjectedWriteFail(path);
        const kp = try parseBlobPath(path);
        const a = self.allocator;
        const ns = try a.dupe(u8, kp.ns);
        errdefer a.free(ns);
        const key = try a.dupe(u8, kp.key);
        errdefer a.free(key);
        var size: u64 = 0;
        for (payload.segments) |sg| size += sg.bytes.len;
        var held: std.Deque(OwnedPayload) = .empty;
        try held.ensureTotalCapacity(a, 1);
        errdefer held.deinit(a);
        held.pushBackAssumeCapacity(payload);

        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        const id = self.next_ticket;
        try self.tickets.put(a, id, .{ .ns = ns, .key = key, .mode = mode, .kind = payload.kind, .held = held });
        self.next_ticket += 1;
        return .{ .id = id, .data_bytes = 0, .size = size };
    }

    pub fn holdPart(self: *Store, id: u64, payload: OwnedPayload) !u64 {
        const a = self.allocator;
        var size: u64 = 0;
        for (payload.segments) |sg| size += sg.bytes.len;
        self.lock();
        defer self.unlock();
        if (self.isBroken()) {
            payload.deinit(a);
            return error.VfsBroken;
        }
        const st = self.tickets.getPtr(id) orelse {
            payload.deinit(a);
            return 0;
        };
        st.held.pushBack(a, payload) catch |e| {
            payload.deinit(a);
            return e;
        };
        return size;
    }

    pub fn hashBlocks(self: *Store, id: u64) !void {
        const a = self.allocator;
        self.lock();
        if (self.isBroken()) {
            self.unlock();
            return error.VfsBroken;
        }
        const st0 = self.tickets.getPtr(id) orelse {
            self.unlock();
            return error.UnknownTicket;
        };
        if (st0.hashed != null) {
            self.unlock();
            return error.NotAppended;
        }
        if (st0.fill != null) {
            self.unlock();
            return error.NotFilled;
        }
        const payload = st0.held.popFront() orelse {
            self.unlock();
            return;
        };
        self.unlock();
        errdefer payload.deinit(a);
        const addrs = try a.alloc(Addr, payload.segments.len);
        errdefer a.free(addrs);
        self.passGate(.hash);
        for (payload.segments, addrs) |sg, *ad| ad.* = addrOf(sg.bytes);
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        const st = self.tickets.getPtr(id) orelse return error.UnknownTicket;
        if (st.hashed != null) return error.NotAppended;
        st.hashed = .{ .payload = payload, .addrs = addrs };
    }

    pub fn appendBlocks(self: *Store, id: u64) !u64 {
        const a = self.allocator;
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        const st = self.tickets.getPtr(id) orelse return error.UnknownTicket;
        if (st.fill != null) return error.NotFilled;
        const h = st.hashed orelse {
            if (st.held.len != 0) return error.NotHashed;
            return 0;
        };
        const payload = h.payload;
        const addrs = h.addrs;
        const n = payload.segments.len;
        const slots = try a.alloc(Fill.Slot, n);
        errdefer a.free(slots);
        var first: std.AutoHashMapUnmanaged(BlockKey, usize) = .empty;
        defer first.deinit(a);
        try first.ensureTotalCapacity(a, @intCast(n));
        var placed: u64 = 0;
        var made: usize = 0;
        errdefer self.unplace(slots[0..made]);
        const ks = &self.kind_stats[@backingInt(payload.kind)];
        for (payload.segments, addrs, slots, 0..) |sg, ad, *slot, i| {
            if (sg.bytes.len == 0) {
                slot.* = .empty;
            } else {
                if (sg.bytes.len > std.math.maxInt(u32)) return error.BlockTooLarge;
                const e: Ext = .{ .addr = ad, .len = @intCast(sg.bytes.len), .tensor = sg.tensor, .group = sg.group };
                if (self.blocks.contains(e.key())) {
                    self.acquireKnown(e);
                    ks.dedup_blocks += 1;
                    ks.dedup_bytes += e.len;
                    slot.* = .{ .shared = e };
                } else if (first.get(e.key())) |j| {
                    slot.* = .{ .repeat = j };
                } else {
                    const at = try self.place(e.len);
                    slot.* = .{ .at = .{ .ext = e, .pack = at.pack, .off = at.off } };
                    first.putAssumeCapacity(e.key(), i);
                    placed += e.len;
                }
            }
            made += 1;
        }
        st.hashed = null;
        a.free(addrs);
        st.fill = .{ .payload = payload, .slots = slots };
        return placed;
    }

    pub fn fillBlocks(self: *Store, id: u64) !void {
        const a = self.allocator;
        self.lock();
        if (self.isBroken()) {
            self.unlock();
            return error.VfsBroken;
        }
        const st0 = self.tickets.getPtr(id) orelse {
            self.unlock();
            return error.UnknownTicket;
        };
        const fill = st0.fill orelse {
            self.unlock();
            return;
        };
        st0.fill = null;
        self.unlock();
        defer fill.deinit(a);

        var failed: ?anyerror = null;
        var use: ?PackUse = null;
        for (fill.slots, fill.payload.segments) |slot, sg| switch (slot) {
            .at => |at| {
                self.passGate(.pack_write);
                if (use == null or use.?.id != at.pack) {
                    if (use) |u| self.releasePack(u);
                    use = null;
                    use = self.usePack(at.pack) catch |e| {
                        failed = e;
                        break;
                    };
                }
                use.?.file.writePositionalAll(self.localIo(), sg.bytes, at.off) catch |e| {
                    failed = e;
                    break;
                };
            },
            else => {},
        };
        if (use) |u| self.releasePack(u);

        const exts = a.alloc(Ext, fill.slots.len) catch |e| {
            failed = failed orelse e;
            self.lock();
            defer self.unlock();
            self.unplace(fill.slots);
            return failed.?;
        };
        errdefer a.free(exts);

        self.lock();
        defer self.unlock();
        if (failed) |e| {
            self.unplace(fill.slots);
            return e;
        }
        if (self.isBroken()) {
            self.unplace(fill.slots);
            return error.VfsBroken;
        }
        const st = self.tickets.getPtr(id) orelse {
            self.unplace(fill.slots);
            return error.UnknownTicket;
        };
        self.blocks.ensureUnusedCapacity(a, @intCast(fill.slots.len)) catch |e| {
            self.unplace(fill.slots);
            return e;
        };
        const ks = &self.kind_stats[@backingInt(fill.payload.kind)];
        var k: usize = 0;
        for (fill.slots, fill.payload.segments) |slot, sg| {
            const e: Ext = switch (slot) {
                .empty => continue,
                .shared => |e| e,
                .at => |at| blk: {
                    const p = self.packs.getPtr(at.pack).?;
                    p.unfilled -= 1;
                    if (self.blocks.contains(at.ext.key())) {
                        ks.dedup_blocks += 1;
                        ks.dedup_bytes += at.ext.len;
                        self.markDead(at.pack, at.off, at.ext.len);
                    } else {
                        self.blocks.putAssumeCapacity(at.ext.key(), .{ .pack = at.pack, .off = at.off, .kind = fill.payload.kind, .refs = 0, .verified = true });
                        ks.blocks += 1;
                        ks.data_bytes += at.ext.len;
                    }
                    self.acquireKnown(at.ext);
                    break :blk at.ext;
                },
                .repeat => |j| blk: {
                    const src = fill.slots[j].at.ext;
                    const e: Ext = .{ .addr = src.addr, .len = src.len, .tensor = sg.tensor, .group = sg.group };
                    self.acquireKnown(e);
                    ks.dedup_blocks += 1;
                    ks.dedup_bytes += e.len;
                    break :blk e;
                },
            };
            exts[k] = e;
            k += 1;
        }
        self.dropDrainedPacks(fill.slots);
        const joined = a.realloc(exts, st.exts.len + k) catch |e| {
            self.releaseAll(exts[0..k]);
            return e;
        };
        std.mem.copyBackwards(Ext, joined[st.exts.len..], joined[0..k]);
        @memcpy(joined[0..st.exts.len], st.exts);
        a.free(st.exts);
        st.exts = joined;
    }

    fn unplace(self: *Store, slots: []const Fill.Slot) void {
        for (slots) |slot| switch (slot) {
            .shared => |e| self.release(e),
            .at => |at| {
                self.packs.getPtr(at.pack).?.unfilled -= 1;
                self.markDead(at.pack, at.off, at.ext.len);
            },
            else => {},
        };
        self.dropDrainedPacks(slots);
    }

    fn dropDrainedPacks(self: *Store, slots: []const Fill.Slot) void {
        for (slots) |slot| switch (slot) {
            .at => |at| if (self.packs.get(at.pack)) |p| {
                if (p.live_blocks == 0 and p.unfilled == 0 and !self.replaying) self.dropPack(at.pack);
            },
            else => {},
        };
    }

    pub fn journalRecord(self: *Store, id: u64) !u64 {
        self.lock();
        errdefer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        const st = self.tickets.getPtr(id) orelse return error.UnknownTicket;
        if (st.held.len != 0 or st.hashed != null) return error.NotAppended;
        if (st.fill != null) return error.NotFilled;
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        errdefer arena.deinit();
        const rec = try self.buildPutRec(arena.allocator(), .{ .ns = st.ns, .key = st.key }, st.mode, st.kind, st.exts);
        var prep = try self.preparePut(rec.put);
        errdefer prep.deinit(self.allocator);
        const n = try self.journalAppend(rec);
        self.pending = .{ .id = id, .arena = arena, .rec = rec, .prep = prep };
        return n;
    }

    fn preparePut(self: *Store, p: @FieldType(Rec, "put")) !PreparedPut {
        const a = self.allocator;
        const map = try self.blobMapForWrite(p.ns, p.key, .replace);
        const old = map.get(p.key);
        const total = std.math.add(usize, p.keep, p.refs.len) catch return error.VfsCorrupt;
        if (p.keep > if (old) |b| b.exts.items.len else 0) return error.VfsCorrupt;
        for (p.refs) |r| {
            if (r.ext.len == 0 or @as(u64, r.off) + r.ext.len > std.math.maxInt(u32)) return error.VfsCorrupt;
            if (!self.blocks.contains(r.ext.key())) return error.VfsCorrupt;
        }
        const blob = try a.create(Blob);
        errdefer a.destroy(blob);
        blob.* = .{ .id = p.blob_id, .refs = 1, .mtime = p.mtime, .kind = p.kind, .size = 0 };
        errdefer blob.exts.deinit(a);
        try blob.exts.ensureTotalCapacity(a, total);
        var owned_key: ?[]u8 = null;
        errdefer if (owned_key) |k| a.free(k);
        if (old == null) {
            owned_key = try a.dupe(u8, p.key);
            try map.ensureUnusedCapacity(a, 1);
        }
        return .{ .map = map, .key = p.key, .owned_key = owned_key, .blob = blob };
    }

    fn applyPreparedPut(self: *Store, p: @FieldType(Rec, "put"), pr: PreparedPut) void {
        const old: ?*Blob = if (pr.owned_key == null) pr.map.get(pr.key).? else null;
        const blob = pr.blob;
        if (old) |b| blob.exts.appendSliceAssumeCapacity(b.exts.items[0..p.keep]);
        for (p.refs) |r| blob.exts.appendAssumeCapacity(r.ext);
        for (blob.exts.items) |e| {
            self.acquireKnown(e);
            blob.size += e.len;
        }
        if (old) |b| {
            pr.map.getPtr(pr.key).?.* = blob;
            self.releaseBlob(b, true);
        } else {
            pr.map.putAssumeCapacity(pr.owned_key.?, blob);
        }
        self.logical_total += blob.size;
        self.next_id = @max(self.next_id, p.blob_id +| 1);
        self.last_mtime = @max(self.last_mtime, p.mtime);
    }

    pub fn publishTicket(self: *Store, id: u64) void {
        const p = self.pending.?;
        std.debug.assert(p.id == id);
        self.pending = null;
        var arena = p.arena;
        defer arena.deinit();
        var st = self.tickets.fetchRemove(id).?.value;
        self.applyPreparedPut(p.rec.put, p.prep);
        self.autoCompactLocked();
        self.releaseAll(st.exts);
        self.allocator.free(st.ns);
        self.allocator.free(st.key);
        self.allocator.free(st.exts);
        st.freeHeld(self.allocator);
        self.unlock();
    }

    pub fn abortTicket(self: *Store, id: u64) void {
        self.lock();
        defer self.unlock();
        var kv = self.tickets.fetchRemove(id) orelse return;
        if (kv.value.fill) |f| self.unplace(f.slots);
        self.releaseAll(kv.value.exts);
        self.allocator.free(kv.value.ns);
        self.allocator.free(kv.value.key);
        self.allocator.free(kv.value.exts);
        kv.value.freeHeld(self.allocator);
    }

    pub fn opHashBlocks(ctx: *anyopaque, ticket: u64) err_name.Result(void) {
        return .from(@as(*Store, @ptrCast(@alignCast(ctx))).hashBlocks(ticket));
    }
    pub fn opAppendBlocks(ctx: *anyopaque, ticket: u64) err_name.Result(u64) {
        return .from(@as(*Store, @ptrCast(@alignCast(ctx))).appendBlocks(ticket));
    }
    pub fn opFillBlocks(ctx: *anyopaque, ticket: u64) err_name.Result(void) {
        return .from(@as(*Store, @ptrCast(@alignCast(ctx))).fillBlocks(ticket));
    }
    pub fn opJournalRecord(ctx: *anyopaque, ticket: u64) err_name.Result(u64) {
        return .from(@as(*Store, @ptrCast(@alignCast(ctx))).journalRecord(ticket));
    }
    pub fn opPublish(ctx: *anyopaque, ticket: u64) void {
        @as(*Store, @ptrCast(@alignCast(ctx))).publishTicket(ticket);
    }
    pub fn opAbort(ctx: *anyopaque, ticket: u64) void {
        @as(*Store, @ptrCast(@alignCast(ctx))).abortTicket(ticket);
    }

    // ------------------------------------------------------------ public: reads & lock-free scatter reads

    pub fn readBytes(self: *Store, allocator: Allocator, path: []const u8) ![]u8 {
        self.lock();
        defer self.unlock();
        const blob = try self.blobAt(path);
        const out = try allocator.alloc(u8, blob.size);
        errdefer allocator.free(out);
        var off: usize = 0;
        for (blob.exts.items) |e| {
            try self.readBlock(e, out[off..][0..e.len]);
            off += e.len;
        }
        return out;
    }

    pub fn readPayload(self: *Store, allocator: Allocator, path: []const u8) !OwnedPayload {
        self.lock();
        defer self.unlock();
        const blob = try self.blobAt(path);
        const segs = try allocator.alloc(Segment, blob.exts.items.len);
        var made: usize = 0;
        errdefer {
            for (segs[0..made]) |s| allocator.free(s.bytes);
            allocator.free(segs);
        }
        for (blob.exts.items, segs) |e, *s| {
            const buf = try allocator.alloc(u8, e.len);
            errdefer allocator.free(buf);
            try self.readBlock(e, buf);
            s.* = .{ .bytes = buf, .tensor = e.tensor, .group = e.group };
            made += 1;
        }
        return .{ .kind = blob.kind, .segments = segs };
    }

    pub const Placed = struct { pack: u32, off: u64, len: u32, tensor: u32, group: u32, xxh: u64, verified: bool };
    pub const PinnedFile = struct { exts: []Ext, placed: []Placed };

    pub fn pinFile(self: *Store, allocator: Allocator, path: []const u8) !PinnedFile {
        self.lock();
        defer self.unlock();
        const blob = try self.blobAt(path);
        const exts = try allocator.dupe(Ext, blob.exts.items);
        errdefer allocator.free(exts);
        const placed = try allocator.alloc(Placed, exts.len);
        errdefer allocator.free(placed);
        for (exts, placed) |e, *pl| {
            const b = self.blocks.get(e.key()) orelse return error.VfsCorrupt;
            const p = self.packs.get(b.pack) orelse return error.VfsCorrupt;
            if (!p.on_disk) return error.VfsCorrupt;
            pl.* = .{ .pack = b.pack, .off = b.off, .len = e.len, .tensor = e.tensor, .group = e.group, .xxh = e.addr.xxh, .verified = b.verified };
        }
        self.acquireAll(exts);
        return .{ .exts = exts, .placed = placed };
    }

    pub fn readPlaced(self: *Store, pl: Placed, from: u64, dst: []u8) !void {
        const end = std.math.add(u64, from, dst.len) catch return error.VfsCorrupt;
        if (end > pl.len) return error.VfsCorrupt;
        const file_off = std.math.add(u64, pl.off, from) catch return error.VfsCorrupt;
        self.passGate(.read);
        const use = try self.usePack(pl.pack);
        defer self.releasePack(use);
        _ = self.pinned_reads.fetchAdd(1, .monotonic);
        const got = try use.file.readPositionalAll(self.localIo(), dst, file_off);
        if (got != dst.len) return error.VfsCorrupt;
    }

    pub fn readRun(self: *Store, pack: u32, off: u64, dsts: []const []u8) !void {
        self.passGate(.read);
        const use = try self.usePack(pack);
        defer self.releasePack(use);
        var iov: [max_run_iovecs]std.posix.iovec = undefined;
        var at = off;
        var next: usize = 0;
        var head: []u8 = if (dsts.len > 0) dsts[0] else &.{};
        while (true) {
            while (head.len == 0) {
                next += 1;
                if (next >= dsts.len) return;
                head = dsts[next];
            }
            iov[0] = .{ .base = head.ptr, .len = @min(head.len, max_run_call_bytes) };
            var n: usize = 1;
            var bytes: usize = iov[0].len;
            var j = if (bytes == head.len) next + 1 else dsts.len;
            while (j < dsts.len and n < iov.len) : (j += 1) {
                const d = dsts[j];
                if (d.len == 0) continue;
                if (d.len > max_run_call_bytes - bytes) break;
                iov[n] = .{ .base = d.ptr, .len = d.len };
                n += 1;
                bytes += d.len;
            }
            if (io_util.checkedOffT(at, bytes) == null) return error.VfsCorrupt;
            const file_off: std.c.off_t = @intCast(at);
            _ = self.pinned_reads.fetchAdd(1, .monotonic);
            const rc = std.c.preadv(use.file.handle, &iov, @intCast(n), file_off);
            if (rc < 0) {
                if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                return error.InputOutput;
            }
            if (rc == 0) return error.VfsCorrupt;
            var got: usize = @intCast(rc);
            at += got;
            while (got > 0) {
                if (got < head.len) {
                    head = head[got..];
                    break;
                }
                got -= head.len;
                next += 1;
                if (next >= dsts.len) break;
                head = dsts[next];
            }
            if (next >= dsts.len) return;
        }
    }

    /// Reads a contiguous pack run into `dsts` via 16 KiB-aligned `pread` calls into `stage`
    /// followed by `memcpy`, keeping `F_NOCACHE` on the Darwin DMA fast path (~2x faster on
    /// unaligned packs with scattered 32–64 KiB destinations). Falls back to `readRun` for
    /// single-slice, small, unaligned, or undersized stage reads.
    pub fn readRunStaged(self: *Store, pack: u32, off: u64, dsts: []const []u8, stage: []u8) !void {
        const align_sz: usize = 16384;
        const align_mask: usize = align_sz - 1;
        const capped_len: usize = @min(stage.len, max_run_call_bytes);
        const stage_cap: usize = capped_len & ~align_mask;
        if (dsts.len <= 1 or stage_cap < align_sz * 2 or (@intFromPtr(stage.ptr) & align_mask) != 0) {
            return self.readRun(pack, off, dsts);
        }
        var total: u64 = 0;
        for (dsts) |d| {
            total = std.math.add(u64, total, d.len) catch return error.VfsCorrupt;
        }
        if (total < 64 * 1024) return self.readRun(pack, off, dsts);
        if (io_util.checkedOffT(off, total) == null) return error.VfsCorrupt;

        self.passGate(.read);
        const use = try self.usePack(pack);
        defer self.releasePack(use);

        var at = off;
        var rem: u64 = total;
        var next: usize = 0;
        var head: []u8 = dsts[0];
        while (rem > 0) {
            const lo = at & ~@as(u64, align_mask);
            const head_pad: usize = @intCast(at - lo);
            const take: usize = @intCast(@min(rem, @as(u64, stage_cap - head_pad)));
            const need: usize = head_pad + take;
            // `stage_cap` is a multiple of `align_sz` and `need <= stage_cap`, so `alignForward` cannot overflow or exceed `stage_cap`.
            const aligned_need = std.mem.alignForward(usize, need, align_sz);
            const read_cap: usize = if (io_util.checkedOffT(lo, aligned_need) != null) aligned_need else need;
            _ = self.pinned_reads.fetchAdd(1, .monotonic);
            var filled: usize = 0;
            while (filled < need) {
                const rc = std.c.pread(use.file.handle, stage[filled..].ptr, read_cap - filled, @intCast(lo + filled));
                if (rc < 0) {
                    if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                    return error.InputOutput;
                }
                if (rc == 0) return error.VfsCorrupt;
                filled += @intCast(rc);
            }
            var src = stage[head_pad..need];
            while (src.len > 0) {
                while (head.len == 0) {
                    next += 1;
                    if (next >= dsts.len) return;
                    head = dsts[next];
                }
                const n = @min(src.len, head.len);
                @memcpy(head[0..n], src[0..n]);
                src = src[n..];
                head = head[n..];
            }
            at += take;
            rem -= take;
        }
    }

    pub fn unpinFile(self: *Store, allocator: Allocator, pf: PinnedFile, checked: []const bool) void {
        self.lock();
        defer self.unlock();
        for (pf.exts, 0..) |e, i| {
            if (i >= checked.len or !checked[i]) continue;
            const b = self.blocks.getPtr(e.key()) orelse continue;
            if (b.verified) continue;
            b.verified = true;
            self.verify_count += 1;
        }
        self.releaseAll(pf.exts);
        allocator.free(pf.exts);
        allocator.free(pf.placed);
    }

    // ------------------------------------------------------------ public: flat namespace ops

    /// Zero-copy share: binds `to` to the same immutable CAS blob as `from`, incrementing its refcount.
    pub fn share(self: *Store, from: []const u8, to: []const u8) !void {
        if (self.opts.read_only) return error.AccessDenied;
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        const src_kp = switch (try parsePath(from)) {
            .root => return error.AccessDenied,
            .one => |a| blk: {
                if (self.namespaces.contains(a)) return error.AccessDenied;
                break :blk KeyPair{ .ns = "", .key = a };
            },
            .two => |p| p,
        };
        _ = (try self.blobLookup(src_kp)) orelse return error.FileNotFound;
        const dst_kp = switch (try parsePath(to)) {
            .root => return error.PathAlreadyExists,
            .one => |a| KeyPair{ .ns = "", .key = a },
            .two => |p| p,
        };
        const dst_map = try self.blobMapForWrite(dst_kp.ns, dst_kp.key, .create);
        if (dst_map.contains(dst_kp.key)) return error.PathAlreadyExists;
        _ = try self.commit(.{ .share = .{
            .from_ns = src_kp.ns,
            .from_key = src_kp.key,
            .to_ns = dst_kp.ns,
            .to_key = dst_kp.key,
        } });
    }

    /// Alias for `share` (compatibility with callers using `link`).
    pub const link = share;

    pub fn delete(self: *Store, path: []const u8) !void {
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        const kp: KeyPair = switch (try parsePath(path)) {
            .root => return error.IsDir,
            .one => |a| blk: {
                if (self.namespaces.contains(a)) return error.IsDir;
                break :blk .{ .ns = "", .key = a };
            },
            .two => |p| p,
        };
        if ((try self.blobLookup(kp)) == null) return error.FileNotFound;
        _ = try self.commit(.{ .delete = kp });
    }

    /// Alias for `delete`.
    pub const unlink = delete;

    pub fn mkdirp(self: *Store, path: []const u8) !void {
        if (self.opts.read_only) return error.AccessDenied;
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        switch (try parsePath(path)) {
            .root => return,
            .one => |ns| {
                if (self.namespaces.contains(ns)) return;
                if (self.root_blobs.contains(ns)) return error.NotDir;
                _ = try self.commit(.{ .create_ns = ns });
            },
            .two => return error.InvalidPath,
        }
    }

    pub fn mkdirExclusive(self: *Store, path: []const u8) !void {
        if (self.opts.read_only) return error.AccessDenied;
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        switch (try parsePath(path)) {
            .root => return error.PathAlreadyExists,
            .one => |ns| {
                if (self.namespaces.contains(ns) or self.root_blobs.contains(ns)) return error.PathAlreadyExists;
                _ = try self.commit(.{ .create_ns = ns });
            },
            .two => return error.InvalidPath,
        }
    }

    /// Deletes a namespace and all blobs in it (or a single blob); missing paths are a no-op.
    pub fn deleteTree(self: *Store, path: []const u8) !void {
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        switch (try parsePath(path)) {
            .root => return error.InvalidPath,
            .one => |a| {
                if (self.namespaces.contains(a)) {
                    _ = try self.commit(.{ .delete_ns = a });
                } else if (self.root_blobs.contains(a)) {
                    _ = try self.commit(.{ .delete = .{ .ns = "", .key = a } });
                }
            },
            .two => |kp| {
                const found = self.blobLookup(kp) catch |err| switch (err) {
                    error.NotDir => return,
                };
                if (found != null) _ = try self.commit(.{ .delete = kp });
            },
        }
    }

    pub fn iterate(self: *Store, allocator: Allocator, path: []const u8) ![]DirEntry {
        self.lock();
        defer self.unlock();
        var out: std.ArrayList(DirEntry) = .empty;
        errdefer {
            for (out.items) |e| allocator.free(e.name);
            out.deinit(allocator);
        }
        switch (try parsePath(path)) {
            .root => {
                var nit = self.namespaces.keyIterator();
                while (nit.next()) |k| {
                    const name = try allocator.dupe(u8, k.*);
                    errdefer allocator.free(name);
                    try out.append(allocator, .{ .name = name, .is_dir = true });
                }
                var rit = self.root_blobs.keyIterator();
                while (rit.next()) |k| {
                    const name = try allocator.dupe(u8, k.*);
                    errdefer allocator.free(name);
                    try out.append(allocator, .{ .name = name, .is_dir = false });
                }
            },
            .one => |ns| {
                const n = self.namespaces.getPtr(ns) orelse {
                    if (self.root_blobs.contains(ns)) return error.NotDir;
                    return error.FileNotFound;
                };
                var bit = n.blobs.keyIterator();
                while (bit.next()) |k| {
                    const name = try allocator.dupe(u8, k.*);
                    errdefer allocator.free(name);
                    try out.append(allocator, .{ .name = name, .is_dir = false });
                }
            },
            .two => |kp| {
                if ((try self.blobLookup(kp)) != null) return error.NotDir;
                return error.FileNotFound;
            },
        }
        return out.toOwnedSlice(allocator);
    }

    pub fn freeEntries(allocator: Allocator, entries: []DirEntry) void {
        for (entries) |e| allocator.free(e.name);
        allocator.free(entries);
    }

    pub fn stat(self: *Store, path: []const u8) ?Stat {
        self.lock();
        defer self.unlock();
        const parsed = parsePath(path) catch return null;
        return switch (parsed) {
            .root => .{ .size = 0, .nlink = 2, .ino = 1, .mtime_ns = 0, .is_dir = true },
            .one => |a| {
                if (self.namespaces.contains(a)) return .{ .size = 0, .nlink = 2, .ino = 0, .mtime_ns = 0, .is_dir = true };
                const b = self.root_blobs.get(a) orelse return null;
                return .{ .size = b.size, .nlink = b.refs, .ino = b.id, .mtime_ns = b.mtime, .is_dir = false };
            },
            .two => |kp| {
                const n = self.namespaces.getPtr(kp.ns) orelse return null;
                const b = n.blobs.get(kp.key) orelse return null;
                return .{ .size = b.size, .nlink = b.refs, .ino = b.id, .mtime_ns = b.mtime, .is_dir = false };
            },
        };
    }

    pub fn touch(self: *Store, path: []const u8, mtime_ns: i128) !void {
        if (self.opts.read_only) return error.AccessDenied;
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        const kp: KeyPair = switch (try parsePath(path)) {
            .root => return,
            .one => |a| blk: {
                if (self.namespaces.contains(a)) return;
                break :blk .{ .ns = "", .key = a };
            },
            .two => |p| p,
        };
        if ((try self.blobLookup(kp)) == null) return error.FileNotFound;
        _ = try self.commit(.{ .touch = .{ .ns = kp.ns, .key = kp.key, .mtime = clampMtime(mtime_ns) } });
    }

    pub fn nowNs(self: *Store) i128 {
        self.lock();
        defer self.unlock();
        return @max(std.Io.Timestamp.now(self.localIo(), .real).nanoseconds, self.last_mtime + 1);
    }

    // ------------------------------------------------------------ public: accounting & reclaim

    pub fn physicalBytes(self: *Store) u64 {
        self.lock();
        defer self.unlock();
        return self.physicalLocked();
    }

    pub fn bytesBeyondEmpty(self: *Store) u64 {
        self.lock();
        defer self.unlock();
        return self.physicalLocked() -| if (self.snapshot_len > 0) state_record_bytes else 0;
    }

    fn physicalLocked(self: *const Store) u64 {
        var n = self.journal_len +| self.snapshot_len;
        var it = self.packs.valueIterator();
        while (it.next()) |p| n +|= p.size -| p.holes;
        return n;
    }

    pub fn spaceBytes(self: *Store) struct { physical: u64, logical: u64 } {
        self.lock();
        defer self.unlock();
        return .{ .physical = self.physicalLocked(), .logical = self.logical_total };
    }

    pub fn logicalBytes(self: *Store) u64 {
        self.lock();
        defer self.unlock();
        return self.logical_total;
    }

    pub fn liveBytesBeyondEmpty(self: *Store) u64 {
        self.lock();
        defer self.unlock();
        var dead: u64 = 0;
        var it = self.packs.valueIterator();
        while (it.next()) |p| dead +|= p.size -| p.live_bytes -| p.holes;
        return self.physicalLocked() -| dead -| if (self.snapshot_len > 0) state_record_bytes else 0;
    }

    pub fn reclaim(self: *Store) u64 {
        if (self.opts.read_only) return 0;
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return 0;
        var freed: u64 = 0;
        var done: usize = 0;
        for (self.holes.items) |h| {
            if (build_options.test_seams) if (self.punch_limit) |n| if (done == n) break;
            const p = self.packs.getPtr(h.pack);
            if (self.holes_refused or p == null or !p.?.on_disk) {
                done += 1;
                continue;
            }
            const use = self.usePack(h.pack) catch break;
            const flen = use.file.length(self.localIo()) catch {
                self.releasePack(use);
                break;
            };
            done += 1;
            const h_end = h.off + h.len;
            if (h.off >= flen) {
                // Dead run past EOF (e.g. unplaced before fill or truncated pack): already unallocated on disk.
                self.releasePack(use);
                p.?.holes += h.len;
                continue;
            }
            const punch_end = if (h_end <= flen) h_end else pageDown(flen);
            const past_eof: u64 = if (h_end > flen) h_end - flen else 0;
            if (punch_end <= h.off) {
                self.releasePack(use);
                p.?.holes += past_eof;
                continue;
            }
            const punch_len = punch_end - h.off;
            const err = punchHole(use.file, h.off, punch_len);
            self.releasePack(use);
            if (err != .SUCCESS) {
                self.holes_refused = true;
                log.warn("  [prefix-store] volume refused F_PUNCHHOLE ({s}): dead bytes will free on pack drop\n", .{@tagName(err)});
                continue;
            }
            p.?.holes += punch_len + past_eof;
            freed += punch_len;
        }
        const left = self.holes.items.len - done;
        std.mem.copyForwards(Hole, self.holes.items[0..left], self.holes.items[done..]);
        self.holes.shrinkRetainingCapacity(left);
        return freed;
    }

    pub fn stats(self: *Store, kind: Kind) KindStats {
        self.lock();
        defer self.unlock();
        return self.kind_stats[@backingInt(kind)];
    }

    pub fn isBroken(self: *const Store) bool {
        return self.broken.load(.acquire);
    }

    pub fn compact(self: *Store) !void {
        if (self.opts.read_only) return error.AccessDenied;
        self.lock();
        defer self.unlock();
        self.compactLocked() catch |err| {
            if (err != error.AccessDenied and err != error.VfsBroken) self.recordCompactFailure(err);
            return err;
        };
    }

    // ------------------------------------------------------------ test seams

    pub fn testPackOpen(self: *Store, id: u32) bool {
        self.files.mutex.lockUncancelable(self.localIo());
        defer self.files.mutex.unlock(self.localIo());
        for (self.files.slots) |s| if (s) |sl| if (sl.id == id and !sl.dropped) return true;
        return false;
    }

    pub fn testFlipPlacedByte(self: *Store, pl: Placed) !void {
        const use = try self.usePack(pl.pack);
        defer self.releasePack(use);
        var one: [1]u8 = undefined;
        const at = pl.off + pl.len / 2;
        _ = try use.file.readPositionalAll(self.localIo(), &one, at);
        one[0] ^= 0x5a;
        try use.file.writePositionalAll(self.localIo(), &one, at);
    }

    pub fn testClearVerified(self: *Store) void {
        self.lock();
        defer self.unlock();
        var it = self.blocks.valueIterator();
        while (it.next()) |b| b.verified = false;
    }

    pub fn testLivePageBytes(self: *Store) !u64 {
        self.lock();
        defer self.unlock();
        const Span = struct {
            pack: u32,
            lo: u64,
            hi: u64,
            fn less(_: void, x: @This(), y: @This()) bool {
                if (x.pack != y.pack) return x.pack < y.pack;
                if (x.lo != y.lo) return x.lo < y.lo;
                return x.hi < y.hi;
            }
        };
        const spans = try self.allocator.alloc(Span, self.blocks.count());
        defer self.allocator.free(spans);
        var it = self.blocks.iterator();
        var n: usize = 0;
        while (it.next()) |kv| : (n += 1) {
            spans[n] = .{ .pack = kv.value_ptr.pack, .lo = pageDown(kv.value_ptr.off), .hi = pageUp(@as(u64, kv.value_ptr.off) + kv.key_ptr.len) };
        }
        std.mem.sortUnstable(Span, spans, {}, Span.less);
        var total: u64 = 0;
        var i: usize = 0;
        while (i < spans.len) {
            var cur = spans[i];
            i += 1;
            while (i < spans.len and spans[i].pack == cur.pack and spans[i].lo <= cur.hi) : (i += 1) cur.hi = @max(cur.hi, spans[i].hi);
            total += cur.hi - cur.lo;
        }
        return total;
    }

    pub fn testCheckDeadRuns(self: *Store) !void {
        self.lock();
        defer self.unlock();
        var pit = self.packs.valueIterator();
        while (pit.next()) |p| {
            if (p.dead.by_start.count() != p.dead.by_end.count()) return error.DeadRunsUnmirrored;
            const runs = try self.allocator.alloc([2]u32, p.dead.by_start.count());
            defer self.allocator.free(runs);
            var it = p.dead.by_start.iterator();
            var n: usize = 0;
            while (it.next()) |kv| : (n += 1) {
                if (p.dead.by_end.get(kv.value_ptr.*) != kv.key_ptr.*) return error.DeadRunsUnmirrored;
                runs[n] = .{ kv.key_ptr.*, kv.value_ptr.* };
            }
            std.mem.sortUnstable([2]u32, runs, {}, struct {
                fn less(_: void, x: [2]u32, y: [2]u32) bool {
                    return if (x[0] != y[0]) x[0] < y[0] else x[1] < y[1];
                }
            }.less);
            var dead: u64 = 0;
            for (runs, 0..) |r, i| {
                if (i > 0 and runs[i - 1][1] >= r[0]) return error.DeadRunsOverlap;
                dead += r[1] - r[0];
            }
            if (p.unfilled == 0 and dead != p.size - p.live_bytes) return error.DeadRunsMiscounted;
        }
    }

    // ------------------------------------------------------------ internal: lookup & blobs

    fn blobLookup(self: *Store, kp: KeyPair) !?*Blob {
        if (kp.ns.len == 0) return self.root_blobs.get(kp.key);
        const n = self.namespaces.getPtr(kp.ns) orelse {
            if (self.root_blobs.contains(kp.ns)) return error.NotDir;
            return null;
        };
        return n.blobs.get(kp.key);
    }

    fn blobAt(self: *Store, path: []const u8) !*Blob {
        return switch (try parsePath(path)) {
            .root => error.IsDir,
            .one => |a| {
                if (self.namespaces.contains(a)) return error.IsDir;
                return self.root_blobs.get(a) orelse error.FileNotFound;
            },
            .two => |kp| (try self.blobLookup(kp)) orelse error.FileNotFound,
        };
    }

    fn blobMapForWrite(self: *Store, ns: []const u8, key: []const u8, mode: HoldMode) !*std.StringHashMapUnmanaged(*Blob) {
        if (ns.len == 0) {
            if (self.namespaces.contains(key)) return if (mode == .create) error.PathAlreadyExists else error.IsDir;
            return &self.root_blobs;
        }
        const n = self.namespaces.getPtr(ns) orelse {
            if (self.root_blobs.contains(ns)) return error.NotDir;
            return error.FileNotFound;
        };
        return &n.blobs;
    }

    fn releaseBlob(self: *Store, blob: *Blob, drop_blocks: bool) void {
        blob.refs -= 1;
        if (blob.refs != 0) return;
        if (drop_blocks) {
            self.releaseAll(blob.exts.items);
            self.logical_total -= blob.size;
        }
        blob.exts.deinit(self.allocator);
        self.allocator.destroy(blob);
    }

    // ------------------------------------------------------------ internal: packs & blocks

    fn passGate(self: *Store, at: @FieldType(Gate, "at")) void {
        if (!build_options.test_seams) return;
        const g = self.gate orelse return;
        if (g.at != at) return;
        self.gate = null;
        g.entered.store(true, .release);
        while (!g.open.load(.acquire)) std.Io.sleep(self.localIo(), .fromMilliseconds(1), .real) catch {};
    }

    fn checkInjectedWriteFail(self: *const Store, path: []const u8) !void {
        if (build_options.test_seams) {
            if (self.fail_write_substr) |sub| {
                if (std.mem.indexOf(u8, path, sub) != null) return error.NoSpaceLeft;
            }
        }
    }

    fn place(self: *Store, len: u32) !struct { pack: u32, off: u32 } {
        if (self.active) |id| {
            const p = self.packs.getPtr(id).?;
            if (p.size > 0 and (p.size + len > self.opts.pack_limit or p.size + len > std.math.maxInt(u32))) self.active = null;
        }
        if (self.active == null) try self.newPack();
        const id = self.active.?;
        const p = self.packs.getPtr(id).?;
        if (p.size + len > std.math.maxInt(u32)) return error.BlockTooLarge;
        const off: u32 = @intCast(p.size);
        p.size += len;
        p.unfilled += 1;
        return .{ .pack = id, .off = off };
    }

    fn newPack(self: *Store) !void {
        const id = self.next_pack;
        try self.packs.ensureUnusedCapacity(self.allocator, 1);
        {
            const fc = &self.files;
            fc.mutex.lockUncancelable(self.localIo());
            defer fc.mutex.unlock(self.localIo());
            const slot = self.freeSlot();
            const f = try self.openPackFile(id, true);
            if (slot) |s| s.* = .{ .id = id, .file = f, .users = 0, .used = fc.clock } else f.close(self.localIo());
            fc.writing = id;
        }
        self.packs.putAssumeCapacity(id, .{ .on_disk = true });
        self.active = id;
        self.next_pack += 1;
    }

    fn usePack(self: *Store, id: u32) !PackUse {
        const fc = &self.files;
        fc.mutex.lockUncancelable(self.localIo());
        defer fc.mutex.unlock(self.localIo());
        fc.clock += 1;
        for (&fc.slots) |*s| if (s.*) |*sl| if (sl.id == id and !sl.dropped) {
            sl.users += 1;
            sl.used = fc.clock;
            return .{ .id = id, .file = sl.file, .cached = true };
        };
        const slot = self.freeSlot();
        const f = try self.openPackFile(id, false);
        const s = slot orelse return .{ .id = id, .file = f, .cached = false };
        s.* = .{ .id = id, .file = f, .users = 1, .used = fc.clock };
        return .{ .id = id, .file = f, .cached = true };
    }

    fn releasePack(self: *Store, use: PackUse) void {
        if (!use.cached) return use.file.close(self.localIo());
        const fc = &self.files;
        fc.mutex.lockUncancelable(self.localIo());
        defer fc.mutex.unlock(self.localIo());
        for (&fc.slots) |*s| if (s.*) |*sl| if (sl.file.handle == use.file.handle) {
            sl.users -= 1;
            if (sl.dropped and sl.users == 0) {
                sl.file.close(self.localIo());
                s.* = null;
            }
            return;
        };
        unreachable;
    }

    fn freeSlot(self: *Store) ?*?PackFiles.Slot {
        for (&self.files.slots) |*s| if (s.* == null) return s;
        return self.closeLru();
    }

    fn closeLru(self: *Store) ?*?PackFiles.Slot {
        const fc = &self.files;
        var lru: ?*?PackFiles.Slot = null;
        for (&fc.slots) |*s| if (s.*) |sl| {
            if (sl.users != 0 or sl.id == fc.writing) continue;
            if (lru == null or sl.used < lru.?.*.?.used) lru = s;
        };
        const s = lru orelse return null;
        s.*.?.file.close(self.localIo());
        s.* = null;
        return s;
    }

    fn openPackFile(self: *Store, id: u32, make: bool) !File {
        if (make and self.opts.read_only) return error.AccessDenied;
        var leaf_buf: [24]u8 = undefined;
        const leaf = packLeafName(&leaf_buf, id);
        while (true) {
            const got = blk: {
                var pdir = self.vdir.openDir(self.localIo(), "packs", .{ .follow_symlinks = false }) catch |e| break :blk e;
                defer pdir.close(self.localIo());
                break :blk if (make)
                    createFileNoFollow(pdir, leaf, true)
                else
                    pdir.openFile(self.localIo(), leaf, .{ .mode = if (self.opts.read_only) .read_only else .read_write, .follow_symlinks = false });
            };
            const f = got catch |e| {
                // Shed idle cached pack FDs under tight RLIMIT_NOFILE (`openDir` + `openFile` may need 2 FDs).
                if (e != error.ProcessFdQuotaExceeded or self.closeLru() == null) return e;
                continue;
            };
            configurePackFd(f.handle);
            return f;
        }
    }

    fn packLeafName(buf: *[24]u8, id: u32) []const u8 {
        return std.fmt.bufPrint(buf, "{d}.pack", .{id}) catch unreachable;
    }

    fn packName(buf: *[32]u8, id: u32) []const u8 {
        return std.fmt.bufPrint(buf, "packs/{d}.pack", .{id}) catch unreachable;
    }

    fn acquireBlock(self: *Store, b: *Block, len: u32) void {
        b.refs += 1;
        if (b.refs == 1) {
            const p = self.packs.getPtr(b.pack).?;
            p.live_blocks += 1;
            p.live_bytes += len;
        }
    }

    fn acquire(self: *Store, e: Ext) !void {
        const b = self.blocks.getPtr(e.key()) orelse return error.VfsCorrupt;
        self.acquireBlock(b, e.len);
    }

    fn acquireKnown(self: *Store, e: Ext) void {
        self.acquireBlock(self.blocks.getPtr(e.key()).?, e.len);
    }

    fn acquireAll(self: *Store, exts: []const Ext) void {
        for (exts) |e| self.acquireKnown(e);
    }

    fn release(self: *Store, e: Ext) void {
        const b = self.blocks.getPtr(e.key()).?;
        b.refs -= 1;
        if (b.refs != 0) return;
        const id = b.pack;
        const off = b.off;
        _ = self.blocks.remove(e.key());
        self.blocks_gen +%= 1;
        const p = self.packs.getPtr(id).?;
        p.live_blocks -= 1;
        p.live_bytes -= e.len;
        if (p.live_blocks == 0 and p.unfilled == 0 and !self.replaying) self.dropPack(id) else self.markDead(id, off, e.len);
    }

    fn releaseAll(self: *Store, exts: []const Ext) void {
        for (exts) |e| self.release(e);
    }

    fn dropPack(self: *Store, id: u32) void {
        var kv = self.packs.fetchRemove(id) orelse return;
        kv.value.dead.deinit(self.allocator);
        {
            const fc = &self.files;
            fc.mutex.lockUncancelable(self.localIo());
            defer fc.mutex.unlock(self.localIo());
            if (fc.writing == id) fc.writing = null;
            for (&fc.slots) |*s| if (s.*) |*sl| if (sl.id == id and !sl.dropped) {
                if (sl.users == 0) {
                    sl.file.close(self.localIo());
                    s.* = null;
                } else sl.dropped = true;
            };
        }
        if (kv.value.on_disk) self.deletePackFile(id, "dead");
        if (self.active == id) self.active = null;
    }

    fn deletePackFile(self: *Store, id: u32, reason: []const u8) void {
        var name_buf: [32]u8 = undefined;
        const name = packName(&name_buf, id);
        var leaf_buf: [24]u8 = undefined;
        const leaf = packLeafName(&leaf_buf, id);
        var pdir = self.vdir.openDir(self.localIo(), "packs", .{ .follow_symlinks = false }) catch |err| switch (err) {
            error.FileNotFound => return,
            else => {
                const n = self.pack_delete_failures.fetchAdd(1, .monotonic) + 1;
                if (shouldWarnFailure(n)) {
                    log.warn("  [prefix-store] deleting {s} pack {s} failed ({s}, failures={d})\n", .{ reason, name, @errorName(err), n });
                }
                return;
            },
        };
        defer pdir.close(self.localIo());
        pdir.deleteFile(self.localIo(), leaf) catch |err| switch (err) {
            error.FileNotFound => {},
            else => {
                const n = self.pack_delete_failures.fetchAdd(1, .monotonic) + 1;
                if (shouldWarnFailure(n)) {
                    log.warn("  [prefix-store] deleting {s} pack {s} failed ({s}, failures={d})\n", .{ reason, name, @errorName(err), n });
                }
            },
        };
    }

    fn markDead(self: *Store, id: u32, off: u32, len: u32) void {
        if (self.replaying or self.opts.read_only or len == 0) return;
        const a = self.allocator;
        const p = self.packs.getPtr(id) orelse return;
        if (off >= p.size) return;
        const end: u32 = @intCast(@min(@as(u64, off) + len, p.size));
        if (end <= off) return;
        p.dead.by_start.ensureUnusedCapacity(a, 1) catch return;
        p.dead.by_end.ensureUnusedCapacity(a, 1) catch return;
        self.holes.ensureUnusedCapacity(a, 1) catch return;
        var lo = off;
        var hi = end;
        if (p.dead.by_end.fetchRemove(off)) |kv| {
            lo = kv.value;
            _ = p.dead.by_start.remove(lo);
        }
        if (p.dead.by_start.fetchRemove(end)) |kv| {
            hi = kv.value;
            _ = p.dead.by_end.remove(hi);
        }
        if (p.dead.by_start.contains(lo) or p.dead.by_end.contains(hi)) return;
        p.dead.by_start.putAssumeCapacityNoClobber(lo, hi);
        p.dead.by_end.putAssumeCapacityNoClobber(hi, lo);
        if (self.holes_refused) return;
        const from = @max(pageDown(off), pageUp(lo));
        const to = @min(pageUp(end), pageDown(hi));
        if (to > from) self.holes.appendAssumeCapacity(.{ .pack = id, .off = from, .len = to - from });
    }

    /// Marks the dead runs between live extents. `cached_spans` is the sorted live-span slice recovery already built
    /// for the overlap check, valid only if `blocks` has not changed since; with `null` it is sorted here (once).
    fn markGaps(self: *Store, cached_spans: ?[]const LiveSpan) void {
        const fresh: ?[]LiveSpan = if (cached_spans == null) (self.sortedLiveSpans() catch return) else null;
        defer if (fresh) |f| self.allocator.free(f);
        const spans: []const LiveSpan = cached_spans orelse fresh.?;
        var i: usize = 0;
        while (i < spans.len) {
            const id = spans[i].pack;
            const p = self.packs.get(id) orelse {
                while (i < spans.len and spans[i].pack == id) : (i += 1) {}
                continue;
            };
            if (!p.on_disk) {
                while (i < spans.len and spans[i].pack == id) : (i += 1) {}
                continue;
            }
            const limit: u32 = @intCast(@min(p.size, std.math.maxInt(u32)));
            const pack_start = i;
            var overlap = false;
            var scan_at: u32 = 0;
            while (i < spans.len and spans[i].pack == id) : (i += 1) {
                if (spans[i].off < scan_at) overlap = true;
                scan_at = @max(scan_at, @min(spans[i].end, limit));
            }
            if (overlap) {
                self.holes_refused = true;
                log.warn("  [prefix-store] pack {d} has overlapping live extents: disabling F_PUNCHHOLE\n", .{id});
                continue;
            }
            var at: u32 = 0;
            for (spans[pack_start..i]) |sp| {
                const lo = @min(sp.off, limit);
                if (lo > at) self.markDead(id, at, lo - at);
                at = @max(at, @min(sp.end, limit));
            }
            if (limit > at) self.markDead(id, at, limit - at);
        }
    }

    fn readBlock(self: *Store, e: Ext, dst: []u8) !void {
        const b = self.blocks.getPtr(e.key()) orelse return error.VfsCorrupt;
        const p = self.packs.get(b.pack) orelse return error.VfsCorrupt;
        if (!p.on_disk) return error.VfsCorrupt;
        const use = try self.usePack(b.pack);
        defer self.releasePack(use);
        const got = try use.file.readPositionalAll(self.localIo(), dst, b.off);
        if (got != dst.len) return error.VfsCorrupt;
        if (b.verified) return;
        self.verify_count += 1;
        if (xxh3.hash(dst) != e.addr.xxh) return error.VfsCorrupt;
        b.verified = true;
    }

    // ------------------------------------------------------------ internal: journal & apply

    fn buildPutRec(self: *Store, a: Allocator, kp: KeyPair, mode: HoldMode, kind: Kind, exts: []const Ext) !Rec {
        const map = try self.blobMapForWrite(kp.ns, kp.key, mode);
        const old = map.get(kp.key);
        if (mode == .create and old != null) return error.PathAlreadyExists;

        var keep: u32 = 0;
        if (old) |b| {
            while (keep < b.exts.items.len and keep < exts.len and b.exts.items[keep].eql(exts[keep])) keep += 1;
        }
        const refs = try a.alloc(Ref, exts.len - keep);
        for (exts[keep..], refs) |e, *r| {
            const b = self.blocks.get(e.key()).?;
            r.* = .{ .ext = e, .pack = b.pack, .off = b.off, .kind = b.kind };
        }
        const mtime: i64 = clampMtime(self.tick());
        return .{ .put = .{
            .ns = try a.dupe(u8, kp.ns),
            .key = try a.dupe(u8, kp.key),
            .blob_id = self.next_id,
            .mtime = mtime,
            .kind = kind,
            .keep = keep,
            .refs = refs,
        } };
    }

    fn clampMtime(t: i128) i64 {
        return @intCast(std.math.clamp(t, std.math.minInt(i64), std.math.maxInt(i64)));
    }

    fn tick(self: *Store) i128 {
        const next = if (self.last_mtime < std.math.maxInt(i64)) self.last_mtime + 1 else std.math.maxInt(i64);
        const t = @min(@max(std.Io.Timestamp.now(self.localIo(), .real).nanoseconds, next), @as(i128, std.math.maxInt(i64)));
        self.last_mtime = t;
        return t;
    }

    fn rollbackJournalLength(self: *Store, prev_len: u64) !void {
        if (build_options.test_seams and self.fail_rollback_set_length) return error.InputOutput;
        try self.journal.?.setLength(self.localIo(), prev_len);
    }

    fn markBroken(self: *Store, rb_err: anyerror, apply_err: anyerror) void {
        if (!self.broken.swap(true, .acq_rel)) {
            log.warn("  [prefix-store] store marked broken after failed journal rollback ({s} while unwinding {s}): subsequent writes disabled\n", .{
                @errorName(rb_err),
                @errorName(apply_err),
            });
        }
    }

    fn recordCompactFailure(self: *Store, err: anyerror) void {
        const n = self.compact_failures.fetchAdd(1, .monotonic) + 1;
        if (shouldWarnFailure(n)) {
            log.warn("  [prefix-store] journal compaction failed ({s}, failures={d}, journal={d} B)\n", .{
                @errorName(err),
                n,
                self.journal_len,
            });
        }
    }

    fn autoCompactLocked(self: *Store) void {
        if (self.journal_len < @max(self.opts.compact_min_bytes, 2 * self.snapshot_len)) return;
        self.compactLocked() catch |err| self.recordCompactFailure(err);
    }

    fn commit(self: *Store, rec: Rec) !u64 {
        if (self.isBroken()) return error.VfsBroken;
        const prev_len = self.journal_len;
        const prev_seq = self.seq;
        const n = try self.journalAppend(rec);
        self.apply(rec) catch |err| {
            self.rollbackJournalLength(prev_len) catch |rb_err| {
                self.markBroken(rb_err, err);
                return err;
            };
            self.journal_len = prev_len;
            self.seq = prev_seq;
            return err;
        };
        self.autoCompactLocked();
        return n;
    }

    fn journalAppend(self: *Store, rec: Rec) !u64 {
        if (self.opts.read_only) return error.AccessDenied;
        if (self.isBroken()) return error.VfsBroken;
        const j = self.journal orelse return error.AccessDenied;
        var e: Enc = .{ .a = self.allocator, .list = self.scratch };
        defer {
            self.scratch = e.list;
            self.scratch.clearRetainingCapacity();
        }
        e.list.clearRetainingCapacity();
        try encodeRec(&e, self.seq + 1, rec);
        try j.writePositionalAll(self.localIo(), e.list.items, self.journal_len);
        if (self.opts.sync_journal) try fullSync(j.handle);
        const n: u64 = e.list.items.len;
        self.journal_len += n;
        self.seq += 1;
        return n;
    }

    fn validateComp(s: []const u8) !void {
        if (s.len == 0 or s.len > MAX_NAME) return error.VfsCorrupt;
        if (std.mem.eql(u8, s, ".") or std.mem.eql(u8, s, "..")) return error.VfsCorrupt;
        if (std.mem.indexOfAny(u8, s, "/\x00") != null) return error.VfsCorrupt;
    }

    fn apply(self: *Store, rec: Rec) !void {
        if (build_options.test_seams and self.fail_apply_once) {
            self.fail_apply_once = false;
            return error.OutOfMemory;
        }
        const a = self.allocator;
        switch (rec) {
            .create_ns => |ns| {
                try validateComp(ns);
                if (self.namespaces.contains(ns) or self.root_blobs.contains(ns)) return error.VfsCorrupt;
                const key = try a.dupe(u8, ns);
                errdefer a.free(key);
                try self.namespaces.put(a, key, .{});
            },
            .put => |p| {
                if (p.ns.len > 0) try validateComp(p.ns);
                try validateComp(p.key);
                const map = if (p.ns.len == 0) blk: {
                    if (self.namespaces.contains(p.key)) return error.VfsCorrupt;
                    break :blk &self.root_blobs;
                } else blk: {
                    const n = self.namespaces.getPtr(p.ns) orelse return error.VfsCorrupt;
                    break :blk &n.blobs;
                };
                const old = map.get(p.key);
                const blob = try a.create(Blob);
                errdefer a.destroy(blob);
                blob.* = .{ .id = p.blob_id, .refs = 1, .mtime = p.mtime, .kind = p.kind, .size = 0 };
                errdefer blob.exts.deinit(a);
                try self.collect(blob, if (old) |b| b.exts.items else &.{}, p.keep, p.refs);
                errdefer self.releaseAll(blob.exts.items);
                if (old) |b| {
                    map.getPtr(p.key).?.* = blob;
                    self.releaseBlob(b, true);
                } else {
                    const owned_key = try a.dupe(u8, p.key);
                    errdefer a.free(owned_key);
                    try map.put(a, owned_key, blob);
                }
                self.logical_total += blob.size;
                self.next_id = @max(self.next_id, p.blob_id +| 1);
                self.last_mtime = @max(self.last_mtime, p.mtime);
            },
            .share => |s| {
                if (s.from_ns.len > 0) try validateComp(s.from_ns);
                try validateComp(s.from_key);
                if (s.to_ns.len > 0) try validateComp(s.to_ns);
                try validateComp(s.to_key);
                const src = (self.blobLookup(.{ .ns = s.from_ns, .key = s.from_key }) catch return error.VfsCorrupt) orelse return error.VfsCorrupt;
                const dst_map = if (s.to_ns.len == 0) blk: {
                    if (self.namespaces.contains(s.to_key)) return error.VfsCorrupt;
                    break :blk &self.root_blobs;
                } else blk: {
                    const n = self.namespaces.getPtr(s.to_ns) orelse return error.VfsCorrupt;
                    break :blk &n.blobs;
                };
                if (dst_map.contains(s.to_key)) return error.VfsCorrupt;
                if (src.refs == std.math.maxInt(u32)) return error.VfsCorrupt;
                const owned_key = try a.dupe(u8, s.to_key);
                errdefer a.free(owned_key);
                try dst_map.put(a, owned_key, src);
                src.refs += 1;
            },
            .delete => |d| {
                if (d.ns.len > 0) try validateComp(d.ns);
                try validateComp(d.key);
                const map = if (d.ns.len == 0) &self.root_blobs else &(self.namespaces.getPtr(d.ns) orelse return error.VfsCorrupt).blobs;
                const kv = map.fetchRemove(d.key) orelse return error.VfsCorrupt;
                a.free(kv.key);
                self.releaseBlob(kv.value, true);
            },
            .delete_ns => |ns| {
                try validateComp(ns);
                var kv = self.namespaces.fetchRemove(ns) orelse return error.VfsCorrupt;
                a.free(kv.key);
                var bit = kv.value.blobs.iterator();
                while (bit.next()) |bkv| {
                    a.free(bkv.key_ptr.*);
                    self.releaseBlob(bkv.value_ptr.*, true);
                }
                kv.value.blobs.deinit(a);
            },
            .touch => |t| {
                if (t.ns.len > 0) try validateComp(t.ns);
                try validateComp(t.key);
                const blob = (self.blobLookup(.{ .ns = t.ns, .key = t.key }) catch return error.VfsCorrupt) orelse return error.VfsCorrupt;
                blob.mtime = t.mtime;
                self.last_mtime = @max(self.last_mtime, t.mtime);
            },
            .state => |s| {
                self.next_id = @max(self.next_id, s.next_id);
                self.last_mtime = @max(self.last_mtime, s.last_mtime);
            },
        }
    }

    fn collect(self: *Store, blob: *Blob, old: []const Ext, keep: u32, refs: []const Ref) !void {
        const a = self.allocator;
        if (keep > old.len) return error.VfsCorrupt;
        const total = std.math.add(usize, keep, refs.len) catch return error.VfsCorrupt;
        for (refs) |r| {
            if (r.ext.len == 0 or @as(u64, r.off) + r.ext.len > std.math.maxInt(u32)) return error.VfsCorrupt;
            if (!self.replaying and !self.blocks.contains(r.ext.key())) return error.VfsCorrupt;
        }
        try blob.exts.ensureTotalCapacity(a, total);
        blob.exts.appendSliceAssumeCapacity(old[0..keep]);
        var added: usize = 0;
        errdefer if (self.replaying) {
            for (refs[0..added]) |r| {
                if (self.blocks.get(r.ext.key())) |b| {
                    if (b.refs == 0) {
                        _ = self.blocks.remove(r.ext.key());
                        self.blocks_gen +%= 1;
                    }
                }
            }
        };
        for (refs) |r| {
            try self.ensureBlock(r);
            added += 1;
            blob.exts.appendAssumeCapacity(r.ext);
        }
        for (blob.exts.items, 0..) |e, n| {
            self.acquire(e) catch |err| {
                self.releaseAll(blob.exts.items[0..n]);
                return err;
            };
            blob.size += e.len;
        }
    }

    fn ensureBlock(self: *Store, r: Ref) !void {
        if (!self.replaying) {
            if (!self.blocks.contains(r.ext.key())) return error.VfsCorrupt;
            return;
        }
        const a = self.allocator;
        const end: u64 = @as(u64, r.off) + r.ext.len;
        if (r.ext.len == 0 or end > std.math.maxInt(u32)) return error.VfsCorrupt;
        if (self.blocks.get(r.ext.key())) |existing| {
            if (existing.pack != r.pack or existing.off != r.off or existing.kind != r.kind) return error.VfsCorrupt;
            return;
        }
        const seen = try self.seen_end.getOrPutValue(a, r.pack, 0);
        seen.value_ptr.* = @max(seen.value_ptr.*, end);
        _ = try self.packs.getOrPutValue(a, r.pack, .{});
        try self.blocks.put(a, r.ext.key(), .{ .pack = r.pack, .off = r.off, .kind = r.kind, .refs = 0, .verified = false });
        self.blocks_gen +%= 1;
        self.next_pack = @max(self.next_pack, r.pack +| 1);
    }

    // ------------------------------------------------------------ snapshot compaction

    fn compactLocked(self: *Store) !void {
        if (self.opts.read_only) return error.AccessDenied;
        if (self.isBroken()) return error.VfsBroken;
        const j = self.journal orelse return error.AccessDenied;
        const a = self.allocator;
        var e: Enc = .{ .a = a };
        defer e.list.deinit(a);
        var firsts: std.AutoHashMapUnmanaged(*Blob, KeyPair) = .empty;
        defer firsts.deinit(a);

        // Root blobs first.
        try self.snapshotBlobMap(&e, "", &self.root_blobs, &firsts);
        // Then every namespace and its blobs.
        var nit = self.namespaces.iterator();
        while (nit.next()) |nkv| {
            try encodeRec(&e, self.seq, .{ .create_ns = nkv.key_ptr.* });
            try self.snapshotBlobMap(&e, nkv.key_ptr.*, &nkv.value_ptr.blobs, &firsts);
        }
        try encodeRec(&e, self.seq, .{ .state = .{ .next_id = self.next_id, .last_mtime = clampMtime(self.last_mtime), .last_seq = self.seq } });

        {
            const f = try createFileNoFollow(self.vdir, "snapshot.tmp", true);
            defer f.close(self.localIo());
            errdefer self.vdir.deleteFile(self.localIo(), "snapshot.tmp") catch {};
            try f.writePositionalAll(self.localIo(), e.list.items, 0);
            if (self.opts.sync_journal) try fullSync(f.handle);
        }
        try self.vdir.rename("snapshot.tmp", self.vdir, "snapshot", self.localIo());
        if (self.opts.sync_journal) try fullSync(self.vdir.handle);
        self.snapshot_len = e.list.items.len;
        try j.setLength(self.localIo(), 0);
        if (self.opts.sync_journal) try fullSync(j.handle);
        self.journal_len = 0;
    }

    fn snapshotBlobMap(self: *Store, e: *Enc, ns: []const u8, map: *const std.StringHashMapUnmanaged(*Blob), firsts: *std.AutoHashMapUnmanaged(*Blob, KeyPair)) !void {
        const a = self.allocator;
        var it = map.iterator();
        while (it.next()) |kv| {
            const blob = kv.value_ptr.*;
            if (firsts.get(blob)) |first| {
                try encodeRec(e, self.seq, .{ .share = .{
                    .from_ns = first.ns,
                    .from_key = first.key,
                    .to_ns = ns,
                    .to_key = kv.key_ptr.*,
                } });
                continue;
            }
            const refs = try a.alloc(Ref, blob.exts.items.len);
            defer a.free(refs);
            for (blob.exts.items, refs) |x, *r| {
                const b = self.blocks.get(x.key()).?;
                r.* = .{ .ext = x, .pack = b.pack, .off = b.off, .kind = b.kind };
            }
            try encodeRec(e, self.seq, .{ .put = .{
                .ns = ns,
                .key = kv.key_ptr.*,
                .blob_id = blob.id,
                .mtime = clampMtime(blob.mtime),
                .kind = blob.kind,
                .keep = 0,
                .refs = refs,
            } });
            try firsts.put(a, blob, .{ .ns = ns, .key = kv.key_ptr.* });
        }
    }

    // ------------------------------------------------------------ recovery

    /// Replays snapshot + journal. Returns the sorted live-span slice (caller frees) built for the snapshot's overlap
    /// check when the journal replay left `blocks` untouched, so `markGaps` can reuse it without a second sort;
    /// `null` when there was no valid snapshot or the journal changed the block table.
    fn recover(self: *Store) !?[]LiveSpan {
        const a = self.allocator;
        self.replaying = true;
        defer self.replaying = false;
        const ro = self.opts.read_only;
        if (!ro) self.vdir.deleteFile(self.localIo(), "snapshot.tmp") catch {};
        var applied: u64 = 0;
        var spans: ?[]LiveSpan = null;
        errdefer if (spans) |sp| a.free(sp);

        if (readFileNoFollowAlloc(self.vdir, self.localIo(), "snapshot", a, 1 << 32)) |bytes| {
            defer a.free(bytes);
            if (self.replayFramesStrict(bytes)) |r| {
                self.snapshot_len = bytes.len;
                applied = r.last_seq;
                spans = r.spans;
            } else |err| {
                if (err == error.OutOfMemory) return err;
                self.recovered.snapshot_dropped = true;
                if (!ro) self.vdir.deleteFile(self.localIo(), "snapshot") catch |del_err| switch (del_err) {
                    error.FileNotFound => {},
                    else => log.warn("  [prefix-store] deleting corrupt snapshot failed ({s})\n", .{@errorName(del_err)}),
                };
                self.resetState();
            }
        } else |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        }

        const jbytes_opt: ?[]u8 = readFileNoFollowAlloc(self.vdir, self.localIo(), "journal", a, 1 << 32) catch |err| switch (err) {
            error.FileNotFound => if (ro) null else return err,
            else => return err,
        };
        defer if (jbytes_opt) |jb| a.free(jb);
        const gen_after_snapshot = self.blocks_gen;
        if (jbytes_opt) |jbytes| {
            const r = try self.replayFramesLenient(jbytes, applied, false);
            if (r.valid < jbytes.len) {
                self.recovered.journal_torn_bytes = jbytes.len - r.valid;
                if (!ro) try self.journal.?.setLength(self.localIo(), r.valid);
            }
            self.journal_len = r.valid;
            self.seq = @max(applied, r.last_seq);
        } else {
            self.journal_len = 0;
            self.seq = applied;
        }
        try self.attachPacks();
        self.seen_end.clearAndFree(a);
        if (spans != null and self.blocks_gen != gen_after_snapshot) {
            a.free(spans.?);
            spans = null;
        }
        return spans;
    }

    const Replayed = struct { valid: usize, last_seq: u64, spans: ?[]LiveSpan = null };
    const Lenient = struct { valid: usize, last_seq: u64, saw_state: bool };

    fn replayFramesStrict(self: *Store, bytes: []const u8) !Replayed {
        const r = try self.replayFramesLenient(bytes, 0, true);
        if (r.valid != bytes.len or !r.saw_state) return error.VfsCorrupt;
        const spans = try self.sortedLiveSpans();
        errdefer self.allocator.free(spans);
        for (1..@max(spans.len, 1)) |i| {
            if (spans[i].pack == spans[i - 1].pack and spans[i].off < spans[i - 1].end) return error.VfsCorrupt;
        }
        return .{ .valid = r.valid, .last_seq = r.last_seq, .spans = spans };
    }

    /// One live block extent in its pack.
    const LiveSpan = struct {
        pack: u32,
        off: u32,
        end: u32,
        fn less(_: void, x: @This(), y: @This()) bool {
            if (x.pack != y.pack) return x.pack < y.pack;
            if (x.off != y.off) return x.off < y.off;
            return x.end < y.end;
        }
    };

    /// Every live block as a `(pack, off, end)` span, sorted by pack then offset: the single sorted pass shared
    /// by the snapshot overlap check in `replayFramesStrict` and `markGaps`.
    fn sortedLiveSpans(self: *Store) ![]LiveSpan {
        self.span_sorts += 1;
        const spans = try self.allocator.alloc(LiveSpan, self.blocks.count());
        var it = self.blocks.iterator();
        var n: usize = 0;
        while (it.next()) |kv| : (n += 1) {
            spans[n] = .{ .pack = kv.value_ptr.pack, .off = kv.value_ptr.off, .end = kv.value_ptr.off +| kv.key_ptr.len };
        }
        std.mem.sortUnstable(LiveSpan, spans, {}, LiveSpan.less);
        return spans;
    }

    fn replayFramesLenient(self: *Store, bytes: []const u8, skip_upto: u64, is_snapshot: bool) !Lenient {
        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        var pos: usize = 0;
        var last_seq = skip_upto;
        var prev_journal_seq: u64 = 0;
        var saw_state = false;
        while (pos + FRAME_HEAD <= bytes.len) {
            if (is_snapshot and saw_state) break;
            const len = std.mem.readInt(u32, bytes[pos..][0..4], .little);
            const want = std.mem.readInt(u64, bytes[pos + 4 ..][0..8], .little);
            if (len > bytes.len - pos - FRAME_HEAD) break;
            const payload = bytes[pos + FRAME_HEAD ..][0..len];
            if (xxh3.hash(payload) != want) break;
            _ = arena_state.reset(.retain_capacity);
            const d = decodeRec(arena_state.allocator(), payload) catch |err| {
                if (err == error.OutOfMemory) return err;
                break;
            };
            if (!is_snapshot) {
                if (d.rec == .state or d.seq == 0 or d.seq <= prev_journal_seq) break;
                if (d.seq > skip_upto) {
                    self.apply(d.rec) catch |err| {
                        if (err == error.OutOfMemory) return err;
                        break;
                    };
                    last_seq = d.seq;
                }
                prev_journal_seq = d.seq;
            } else {
                if (d.rec == .state and d.rec.state.last_seq != d.seq) break;
                self.apply(d.rec) catch |err| {
                    if (err == error.OutOfMemory) return err;
                    break;
                };
                if (d.seq > last_seq) last_seq = d.seq;
                if (d.rec == .state) {
                    saw_state = true;
                    last_seq = d.rec.state.last_seq;
                }
            }
            pos += FRAME_HEAD + len;
        }
        return .{ .valid = pos, .last_seq = last_seq, .saw_state = saw_state };
    }

    fn resetState(self: *Store) void {
        const a = self.allocator;
        self.clearNamespaceMaps(false);
        self.blocks.clearAndFree(a);
        var pit = self.packs.valueIterator();
        while (pit.next()) |p| p.dead.deinit(a);
        self.packs.clearAndFree(a);
        self.seen_end.clearAndFree(a);
        self.next_id = 2;
        self.next_pack = 0;
        self.last_mtime = 0;
        self.logical_total = 0;
        self.snapshot_len = 0;
    }

    fn attachPacks(self: *Store) !void {
        const a = self.allocator;
        const ro = self.opts.read_only;
        var pdir = self.vdir.openDir(self.localIo(), "packs", .{ .iterate = true, .follow_symlinks = false }) catch |err| switch (err) {
            error.FileNotFound => if (ro) return else return err,
            else => return err,
        };
        defer pdir.close(self.localIo());
        var stray: std.ArrayList(u32) = .empty;
        defer stray.deinit(a);
        var it = pdir.iterate();
        while (try it.next(self.localIo())) |ent| {
            if (ent.kind != .file or !std.mem.endsWith(u8, ent.name, ".pack")) continue;
            const id = std.fmt.parseInt(u32, ent.name[0 .. ent.name.len - ".pack".len], 10) catch continue;
            const p = self.packs.getPtr(id) orelse {
                if (!ro) try stray.append(a, id);
                continue;
            };
            const f = pdir.openFile(self.localIo(), ent.name, .{ .mode = if (ro) .read_only else .read_write, .follow_symlinks = false }) catch |err| switch (err) {
                error.FileNotFound => if (ro) continue else return err,
                else => return err,
            };
            defer f.close(self.localIo());
            configurePackFd(f.handle);
            const size = try f.length(self.localIo());
            const refd = self.seen_end.get(id) orelse 0;
            if (!ro and size > refd) {
                self.recovered.pack_tail_bytes += size - refd;
                try f.setLength(self.localIo(), refd);
            }
            p.on_disk = true;
            p.size = if (ro) size else @min(size, refd);
            if (ro) {
                var st: std.c.Stat = undefined;
                if (std.c.fstat(f.handle, &st) == 0 and st.blocks >= 0) {
                    const alloc_bytes = @as(u64, @intCast(st.blocks)) * 512;
                    p.holes = p.size -| @min(p.size, alloc_bytes);
                }
            }
        }
        if (ro) return;
        for (stray.items) |id| {
            self.deletePackFile(id, "stray");
            self.next_pack = @max(self.next_pack, id +| 1);
        }
        var dead: std.ArrayList(u32) = .empty;
        defer dead.deinit(a);
        var pit = self.packs.iterator();
        while (pit.next()) |kv| {
            if (kv.value_ptr.live_blocks == 0) try dead.append(a, kv.key_ptr.*);
        }
        for (dead.items) |id| self.dropPack(id);
        var best: ?u32 = null;
        var bit = self.packs.iterator();
        while (bit.next()) |kv| {
            const refd = self.seen_end.get(kv.key_ptr.*) orelse 0;
            if (kv.value_ptr.on_disk and kv.value_ptr.size >= refd and (best == null or kv.key_ptr.* > best.?)) best = kv.key_ptr.*;
        }
        if (best) |id| {
            if (self.packs.get(id).?.size < self.opts.pack_limit) self.active = id;
        }
        self.files.writing = self.active;
    }
};
