//! Content-addressed virtual file layer for the SSD prefix cache (host tier, MLX-free).
//!
//! A file is a list of extents; an extent names a block by the 128-bit hash of its bytes, and a block
//! lives once in an append-only pack. The namespace answers `stat` (size, nlink, inode, mtime), `link`,
//! `rename` and `iterate` as a POSIX directory does, so a caller that reads those answers sees the
//! filesystem it would have had. Every namespace mutation is one checksummed journal record, written
//! before it is applied; `open` replays the snapshot, then the journal, and drops a torn tail.
//! Nothing is fsynced: a crash of the process loses nothing that was journaled, a power loss may.
//! A pack goes with its last live block; before that, `reclaim` punches the whole pages of its dead runs out of it,
//! so the volume holds a pack's live bytes, not its length.

const std = @import("std");
const xxh3 = @import("xxh3.zig");
const builtin = @import("builtin");
const write_stats = @import("disk_write_stats.zig");
const io_util = @import("io_util.zig");
const log = @import("log.zig");

const Allocator = std.mem.Allocator;
pub const Dir = std.Io.Dir;
const File = std.Io.File;

pub const Kind = write_stats.Kind;

/// Tag of a segment that belongs to no tensor or row group.
pub const UNTAGGED: u32 = std.math.maxInt(u32);
/// Block size for bytes the caller gives unstructured (`tokens.bin`, `meta.json`).
pub const BYTE_BLOCK: usize = 16 * 1024;

const MAX_DEPTH = 32;
const MAX_NAME = 255;
const FRAME_HEAD = 12;
/// A snapshot ends with one state record (tag, sequence, next inode, last mtime, last sequence), so a reopened layer
/// reuses no inode and no mtime. It is all an empty layer keeps after `compact`.
pub const state_record_bytes: u64 = FRAME_HEAD + 1 + 8 + 3 * 8;
/// `F_PUNCHHOLE` frees whole filesystem blocks only: APFS's are 4 KiB.
const HOLE_ALIGN: u64 = 4096;
/// Pack descriptors the layer holds at once, the pack being written among them: a tier of any size keeps this many
/// open, so its descriptors never grow with its bytes.
pub const max_open_packs = 16;

/// One block of a file. `tensor` and `group` are the caller's tags and come back from `readPayload`.
pub const Segment = struct {
    bytes: []const u8,
    tensor: u32 = UNTAGGED,
    group: u32 = UNTAGGED,
};

/// A file's bytes as the segments to store, in order. `kind` attributes the new blocks it writes.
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
    /// Replay the namespace and change no file: for a reader beside a layer another opener is writing. Such a
    /// Vfs answers queries only.
    read_only: bool = false,
    /// The journal compacts into the snapshot once it exceeds this and twice the snapshot.
    compact_min_bytes: u64 = 4 << 20,
};

/// `readRun` hands the kernel at most this many destinations and this many bytes in one call (`IOV_MAX`; a call's
/// byte count is an `int`).
const max_run_iovecs = 1024;
const max_run_call_bytes: usize = 1 << 30;

pub const Stat = struct { size: u64, nlink: u32, ino: u64, mtime_ns: i128, is_dir: bool };
pub const DirEntry = struct { name: []u8, is_dir: bool };
/// A test's hold on the next step `at` of a part's landing: `entered` once one reaches it, which then waits for
/// `open`.
pub const Gate = struct {
    at: enum { hash, pack_write, read },
    entered: std.atomic.Value(bool) = .init(false),
    open: std.atomic.Value(bool) = .init(false),
};
/// A staged file: `data_bytes` are the new block bytes already in the pack, `size` the file's logical size.
pub const Ticket = struct { id: u64, data_bytes: u64, size: u64 };
pub const Landed = struct { size: u64, data_bytes: u64, journal_bytes: u64 };
pub const KindStats = struct { data_bytes: u64 = 0, blocks: u64 = 0, dedup_blocks: u64 = 0, dedup_bytes: u64 = 0 };
pub const Recovery = struct { journal_torn_bytes: u64 = 0, pack_tail_bytes: u64 = 0, snapshot_dropped: bool = false };

const Addr = struct { xxh: u64, wy: u64 };
const Key = struct { addr: Addr, len: u32 };
const Ext = struct {
    addr: Addr,
    len: u32,
    tensor: u32,
    group: u32,

    fn key(e: Ext) Key {
        return .{ .addr = e.addr, .len = e.len };
    }
    fn eql(a: Ext, b: Ext) bool {
        return a.addr.xxh == b.addr.xxh and a.addr.wy == b.addr.wy and a.len == b.len and a.tensor == b.tensor and a.group == b.group;
    }
};
pub const Block = struct { pack: u32, off: u32, kind: Kind, refs: u32, verified: bool };
pub const Ref = struct { ext: Ext, pack: u32, off: u32, kind: Kind };
/// `on_disk`: its file was found at open or made here (a pack the journal names but the volume lacks reads as corrupt).
/// `unfilled` counts blocks placed in the pack that their `fillBlocks` has not written yet: the pack stays.
/// `holes` are the bytes `reclaim` punched out of its dead runs.
const Pack = struct { on_disk: bool = false, size: u64 = 0, live_blocks: u32 = 0, live_bytes: u64 = 0, unfilled: u32 = 0, holes: u64 = 0, dead: DeadRuns = .{} };

/// The open pack descriptors, at most `max_open_packs`: the pack being written stays open, the others open on demand
/// and the least recently used one no call is using closes first. Taken after the Vfs lock, never before it.
const PackFiles = struct {
    mutex: std.Io.Mutex = .init,
    slots: [max_open_packs]?Slot = @splat(null),
    clock: u64 = 0,
    writing: ?u32 = null,

    /// `dropped`: the pack went while a call used it; its last user closes it.
    const Slot = struct { id: u32, file: File, users: u32, used: u64, dropped: bool = false };
};

/// A pack's descriptor for one call, given back by `releasePack` before the call returns. `cached` is false for one
/// opened while every slot was in use: its release closes it.
const PackUse = struct { id: u32, file: File, cached: bool };
/// A pack's dead byte runs, merged, by both ends: a run that dies beside another joins it, so the pages they share
/// are freed too.
const DeadRuns = struct {
    by_start: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    by_end: std.AutoHashMapUnmanaged(u32, u32) = .empty,

    fn deinit(self: *DeadRuns, a: Allocator) void {
        self.by_start.deinit(a);
        self.by_end.deinit(a);
    }
};
/// Whole pages of a dead run not yet punched out of their pack.
const Hole = struct { pack: u32, off: u64, len: u64 };

const Vnode = struct {
    ino: u64,
    nlink: u32,
    mtime: i128,
    kind: Kind,
    size: u64,
    exts: std.ArrayList(Ext) = .empty,
};
const DirNode = struct {
    ino: u64,
    children: std.StringHashMapUnmanaged(Node) = .empty,
};
const Node = union(enum) {
    dir: *DirNode,
    file: *Vnode,

    fn same(a: Node, b: Node) bool {
        return switch (a) {
            .dir => |d| b == .dir and b.dir == d,
            .file => |f| b == .file and b.file == f,
        };
    }
};

const Mode = enum { create, replace, overwrite, edit };
/// `replace` lands as `tmp` + `rename` does (a new inode); `overwrite` as `open(O_TRUNC)` (an existing file keeps its).
pub const HoldMode = enum { create, replace, overwrite };
/// A staged file. `held` are its parts in order; a part moves to `hashed` (`hashBlocks`), to `fill` (`appendBlocks`
/// placed it) and into `exts`, pinned, once `fillBlocks` wrote it.
const Staged = struct {
    path: []u8,
    mode: Mode,
    kind: Kind,
    held: std.Deque(OwnedPayload) = .empty,
    hashed: ?Hashed = null,
    fill: ?Fill = null,
    exts: []Ext = &.{},
    /// Pack bytes a `stage*` appended that no `appendBlocks` has returned yet.
    unreported: u64 = 0,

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

/// A part `appendBlocks` placed: per segment, nothing (empty), a block already indexed (pinned then), the place its
/// bytes take in a pack (`fillBlocks` writes them there, outside the lock), or a repeat of an earlier placed segment.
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

/// Pre-allocated memory for a journaled `.put` or `.edit` record so `publishTicket` cannot fail on OOM.
const Prepared = union(enum) {
    put: struct {
        dir: *DirNode,
        name: []const u8,
        key: ?[]u8,
        vn: *Vnode,
    },
    edit: struct {
        vn: *Vnode,
        exts: std.ArrayList(Ext),
    },

    fn deinit(self: *Prepared, a: Allocator) void {
        switch (self.*) {
            .put => |*p| {
                if (p.key) |k| a.free(k);
                p.vn.exts.deinit(a);
                a.destroy(p.vn);
            },
            .edit => |*e| e.exts.deinit(a),
        }
    }
};

/// A journaled record waiting for its `publishTicket`; the Vfs lock stays held in between.
const Pending = struct { id: u64, arena: std.heap.ArenaAllocator, rec: Rec, prep: Prepared };

const Comps = struct {
    items: [MAX_DEPTH][]const u8 = undefined,
    n: usize = 0,

    fn slice(self: *const Comps) []const []const u8 {
        return self.items[0..self.n];
    }
};

pub fn split(path: []const u8) !Comps {
    var c: Comps = .{};
    var it = std.mem.tokenizeScalar(u8, path, '/');
    while (it.next()) |name| {
        if (name.len > MAX_NAME or c.n == MAX_DEPTH) return error.InvalidPath;
        if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return error.InvalidPath;
        if (std.mem.indexOfScalar(u8, name, 0) != null) return error.InvalidPath;
        c.items[c.n] = name;
        c.n += 1;
    }
    return c;
}

fn joinPath(a: Allocator, comps: []const []const u8) ![]u8 {
    return std.mem.join(a, "/", comps);
}

fn addrOf(bytes: []const u8) Addr {
    return .{ .xxh = xxh3.hash(bytes), .wy = std.hash.Wyhash.hash(0, bytes) };
}

/// `bytes` cut into BYTE_BLOCK segments that point into it; the caller frees the list.
pub fn byteSegments(allocator: Allocator, bytes: []const u8) ![]Segment {
    const n = (bytes.len + BYTE_BLOCK - 1) / BYTE_BLOCK;
    const segs = try allocator.alloc(Segment, n);
    for (segs, 0..) |*s, i| s.* = .{ .bytes = bytes[i * BYTE_BLOCK ..][0..@min(BYTE_BLOCK, bytes.len - i * BYTE_BLOCK)] };
    return segs;
}

// ---------------------------------------------------------------- journal records

const Rec = union(enum) {
    mkdir: struct { path: []const u8, ino: u64 },
    put: struct { path: []const u8, ino: u64, mtime: i64, kind: Kind, keep: u32, refs: []const Ref },
    edit: struct { path: []const u8, mtime: i64, keep: u32, refs: []const Ref },
    link: struct { from: []const u8, to: []const u8 },
    unlink: []const u8,
    rename: struct { from: []const u8, to: []const u8 },
    deltree: []const u8,
    touch: struct { path: []const u8, mtime: i64 },
    state: struct { next_ino: u64, last_mtime: i64, last_seq: u64 },
};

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
        if (n > (self.buf.len - self.pos) / 37) return error.VfsCorrupt;
        const out = try a.alloc(Ref, n);
        for (out) |*r| r.* = try self.ref();
        return .{ .keep = keep, .refs = out };
    }
};

const Tag = enum(u8) { mkdir = 1, put, edit, link, unlink, rename, deltree, touch, state };

pub fn encodeRec(e: *Enc, seq: u64, rec: Rec) !void {
    const start = e.list.items.len;
    try e.list.appendNTimes(e.a, 0, FRAME_HEAD);
    const tag: Tag = switch (rec) {
        inline else => |_, t| @field(Tag, @tagName(t)),
    };
    try e.int(u8, @backingInt(tag));
    try e.int(u64, seq);
    switch (rec) {
        .mkdir => |m| {
            try e.str(m.path);
            try e.int(u64, m.ino);
        },
        .put => |p| {
            try e.str(p.path);
            try e.int(u64, p.ino);
            try e.int(i64, p.mtime);
            try e.int(u8, @backingInt(p.kind));
            try e.refs(p.keep, p.refs);
        },
        .edit => |p| {
            try e.str(p.path);
            try e.int(i64, p.mtime);
            try e.refs(p.keep, p.refs);
        },
        .link => |l| {
            try e.str(l.from);
            try e.str(l.to);
        },
        .unlink => |p| try e.str(p),
        .rename => |r| {
            try e.str(r.from);
            try e.str(r.to);
        },
        .deltree => |p| try e.str(p),
        .touch => |t| {
            try e.str(t.path);
            try e.int(i64, t.mtime);
        },
        .state => |s| {
            try e.int(u64, s.next_ino);
            try e.int(i64, s.last_mtime);
            try e.int(u64, s.last_seq);
        },
    }
    const payload = e.list.items[start + FRAME_HEAD ..];
    std.mem.writeInt(u32, e.list.items[start..][0..4], @intCast(payload.len), .little);
    std.mem.writeInt(u64, e.list.items[start + 4 ..][0..8], xxh3.hash(payload), .little);
}

const Decoded = struct { seq: u64, rec: Rec };

fn decodeRec(a: Allocator, payload: []const u8) !Decoded {
    var d: Dec = .{ .buf = payload };
    const tag = std.enums.fromInt(Tag, try d.int(u8)) orelse return error.VfsCorrupt;
    const seq = try d.int(u64);
    const rec: Rec = switch (tag) {
        .mkdir => .{ .mkdir = .{ .path = try d.str(), .ino = try d.int(u64) } },
        .put => blk: {
            const path = try d.str();
            const ino = try d.int(u64);
            const mtime = try d.int(i64);
            const kind = try d.kind();
            const r = try d.refs(a);
            break :blk .{ .put = .{ .path = path, .ino = ino, .mtime = mtime, .kind = kind, .keep = r.keep, .refs = r.refs } };
        },
        .edit => blk: {
            const path = try d.str();
            const mtime = try d.int(i64);
            const r = try d.refs(a);
            break :blk .{ .edit = .{ .path = path, .mtime = mtime, .keep = r.keep, .refs = r.refs } };
        },
        .link => .{ .link = .{ .from = try d.str(), .to = try d.str() } },
        .unlink => .{ .unlink = try d.str() },
        .rename => .{ .rename = .{ .from = try d.str(), .to = try d.str() } },
        .deltree => .{ .deltree = try d.str() },
        .touch => .{ .touch = .{ .path = try d.str(), .mtime = try d.int(i64) } },
        .state => .{ .state = .{ .next_ino = try d.int(u64), .last_mtime = try d.int(i64), .last_seq = try d.int(u64) } },
    };
    if (d.pos != payload.len) return error.VfsCorrupt;
    return .{ .seq = seq, .rec = rec };
}

fn pageDown(x: u64) u64 {
    return x & ~(HOLE_ALIGN - 1);
}

fn pageUp(x: u64) u64 {
    return pageDown(x + HOLE_ALIGN - 1);
}

/// macOS `struct fpunchhole`.
const FPunchhole = extern struct { fp_flags: c_uint = 0, reserved: c_uint = 0, fp_offset: i64, fp_length: i64 };

/// Frees `[off, off + len)` of `f` (whole filesystem blocks); later reads of it return zeros.
fn punchHole(f: File, off: u64, len: u64) std.posix.E {
    var ph: FPunchhole = .{ .fp_offset = @intCast(off), .fp_length = @intCast(len) };
    return std.posix.errno(std.c.fcntl(f.handle, std.c.F.PUNCHHOLE, &ph));
}

/// Rate-limit failure warnings: log on the first failure, powers of two up to 1024, then every 1024th.
pub fn shouldWarnFailure(count: u64) bool {
    if (count == 0) return false;
    if (count <= 1024) return (count & (count - 1)) == 0;
    return count % 1024 == 0;
}

// ---------------------------------------------------------------- the VFS

pub const Vfs = struct {
    allocator: Allocator,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    opts: Options,
    vdir: Dir,
    root: *DirNode,

    blocks: std.AutoHashMapUnmanaged(Key, Block) = .empty,
    packs: std.AutoHashMapUnmanaged(u32, Pack) = .empty,
    files: PackFiles = .{},
    active: ?u32 = null,
    next_pack: u32 = 0,

    journal: File,
    journal_len: u64 = 0,
    snapshot_len: u64 = 0,
    seq: u64 = 0,
    next_ino: u64 = 2,
    last_mtime: i128 = 0,
    logical_total: u64 = 0,

    tickets: std.AutoHashMapUnmanaged(u64, Staged) = .empty,
    next_ticket: u64 = 1,
    kind_stats: [write_stats.kind_count]KindStats = @splat(.{}),

    pending: ?Pending = null,
    replaying: bool = false,
    seen_end: std.AutoHashMapUnmanaged(u32, u64) = .empty,
    scratch: std.ArrayList(u8) = .empty,

    recovered: Recovery = .{},
    /// Blocks hashed on a first read; a block written by this process is never counted.
    verify_count: u64 = 0,
    /// Positional read calls on pinned extents (`readPlaced`, `readRun`): what a restore's reads cost in syscalls.
    pinned_reads: std.atomic.Value(u64) = .init(0),
    /// Dead pages `reclaim` has yet to punch.
    holes: std.ArrayList(Hole) = .empty,
    /// The volume refused a punch: from then on a dead byte goes only with its pack.
    holes_refused: bool = false,
    /// Compaction failures observed in auto-compaction and explicit `compact` calls.
    compact_failures: std.atomic.Value(u64) = .init(0),
    /// Pack unlink failures in `dropPack` and recovery stray-pack cleanup (excluding `FileNotFound`).
    pack_delete_failures: std.atomic.Value(u64) = .init(0),
    /// Set once a failed `commit` also fails to roll back the journal (`setLength`): all subsequent writes
    /// immediately return `error.VfsBroken`.
    broken: std.atomic.Value(bool) = .init(false),
    /// Test seam: the next step the gate names waits there until the test opens it.
    gate: if (builtin.is_test) ?*Gate else void = if (builtin.is_test) null else {},
    /// Test seam: `reclaim` stops after this many punches, as a crash between two of them would.
    punch_limit: if (builtin.is_test) ?usize else void = if (builtin.is_test) null else {},
    /// Test seam: fail the next `apply` call inside `commit` with `error.OutOfMemory`.
    fail_apply_once: if (builtin.is_test) bool else void = if (builtin.is_test) false else {},
    /// Test seam: fail journal rollback `setLength` in `commit` with `error.InputOutput`.
    fail_rollback_set_length: if (builtin.is_test) bool else void = if (builtin.is_test) false else {},
    /// Test seam: fail file writes whose path contains this substring with `error.NoSpaceLeft`.
    fail_write_substr: if (builtin.is_test) ?[]const u8 else void = if (builtin.is_test) null else {},

    pub fn open(allocator: Allocator, io: std.Io, root: []const u8, opts: Options) !*Vfs {
        const packs_path = try std.fmt.allocPrint(allocator, "{s}/v/packs", .{root});
        defer allocator.free(packs_path);
        if (!opts.read_only) try io_util.makeDirPath(io, packs_path);
        const v_path = try std.fmt.allocPrint(allocator, "{s}/v", .{root});
        defer allocator.free(v_path);
        var vdir = try Dir.openDirAbsolute(io, v_path, .{ .iterate = true });
        errdefer vdir.close(io);
        const journal = if (opts.read_only)
            try vdir.openFile(io, "journal", .{})
        else
            try vdir.createFile(io, "journal", .{ .read = true, .truncate = false });
        errdefer journal.close(io);

        const root_node = try allocator.create(DirNode);
        root_node.* = .{ .ino = 1 };
        const self = allocator.create(Vfs) catch |e| {
            allocator.destroy(root_node);
            return e;
        };
        self.* = .{ .allocator = allocator, .io = io, .opts = opts, .vdir = vdir, .root = root_node, .journal = journal };
        self.recover() catch |e| {
            self.freeState();
            allocator.destroy(self);
            return e;
        };
        if (!opts.read_only) self.markGaps();
        return self;
    }

    pub fn close(self: *Vfs) void {
        const allocator = self.allocator;
        self.freeState();
        self.journal.close(self.io);
        self.vdir.close(self.io);
        allocator.destroy(self);
    }

    fn freeState(self: *Vfs) void {
        const a = self.allocator;
        if (self.pending) |*p| {
            p.prep.deinit(a);
            p.arena.deinit();
            self.pending = null;
        }
        self.removeNode(.{ .dir = self.root }, false);
        self.blocks.deinit(a);
        var pit = self.packs.valueIterator();
        while (pit.next()) |p| p.dead.deinit(a);
        self.packs.deinit(a);
        for (&self.files.slots) |*s| if (s.*) |sl| {
            sl.file.close(self.io);
            s.* = null;
        };
        self.holes.deinit(a);
        var tit = self.tickets.valueIterator();
        while (tit.next()) |t| {
            a.free(t.path);
            a.free(t.exts);
            t.freeHeld(a);
        }
        self.tickets.deinit(a);
        self.seen_end.deinit(a);
        self.scratch.deinit(a);
    }

    pub fn lock(self: *Vfs) void {
        self.mutex.lockUncancelable(self.io);
    }
    pub fn unlock(self: *Vfs) void {
        self.mutex.unlock(self.io);
    }

    // ------------------------------------------------------------ public: files

    pub fn create(self: *Vfs, path: []const u8, p: Payload) !u64 {
        return (try self.publish(try self.stageCreate(path, p))).size;
    }

    pub fn replace(self: *Vfs, path: []const u8, p: Payload) !u64 {
        return (try self.publish(try self.stageReplace(path, p))).size;
    }

    pub fn stageCreate(self: *Vfs, path: []const u8, p: Payload) !Ticket {
        return self.stageImpl(path, .create, p);
    }

    pub fn stageReplace(self: *Vfs, path: []const u8, p: Payload) !Ticket {
        return self.stageImpl(path, .replace, p);
    }

    /// Appends the blocks, journals the record and makes the file visible, in one call. On an error the
    /// ticket is released.
    pub fn publish(self: *Vfs, t: Ticket) !Landed {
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

    /// Drops a staged file; its new blocks stay in the pack as dead bytes.
    pub fn abandon(self: *Vfs, t: Ticket) void {
        self.abortTicket(t.id);
    }

    // The writer's six steps. A ticket is `hold` (or `stage*`), then per part `hashBlocks`, `appendBlocks` and
    // `fillBlocks`, then `journalRecord` and `publishTicket`, or `abortTicket` at any point before the last.
    // `journalRecord` returns with the Vfs lock held and `publishTicket` releases it, so no other mutation is
    // journaled between the two and the record's view of the namespace is the one it is applied to. The caller
    // sequences the six on one thread.

    /// Stages a file whose bytes the Vfs now owns (allocated with its allocator), also on an error. Nothing is
    /// hashed or written yet.
    pub fn hold(self: *Vfs, path: []const u8, mode: HoldMode, payload: OwnedPayload) !Ticket {
        errdefer payload.deinit(self.allocator);
        if (self.opts.read_only) return error.AccessDenied;
        if (self.isBroken()) return error.VfsBroken;
        try self.checkInjectedWriteFail(path);
        const c = try split(path);
        if (c.n == 0) return error.InvalidPath;
        const a = self.allocator;
        const owned = try a.dupe(u8, path);
        errdefer a.free(owned);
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
        try self.tickets.put(a, id, .{ .path = owned, .mode = switch (mode) {
            .create => .create,
            .replace => .replace,
            .overwrite => .overwrite,
        }, .kind = payload.kind, .held = held });
        self.next_ticket += 1;
        return .{ .id = id, .data_bytes = 0, .size = size };
    }

    /// Holds the next part of ticket `id`'s file: its bytes follow the parts held before. Returns the part's bytes,
    /// or 0 when the ticket is gone (the writer dropped it), the payload then freed. Takes `payload`.
    pub fn holdPart(self: *Vfs, id: u64, payload: OwnedPayload) !u64 {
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

    /// Hashes the first held part with no lock held, so the layer answers other threads meanwhile.
    pub fn hashBlocks(self: *Vfs, id: u64) !void {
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
        st.hashed = .{ .payload = payload, .addrs = addrs };
    }

    /// Places the blocks of the hashed part the index lacks at the end of the active pack, writing nothing:
    /// `fillBlocks` writes them with no lock held. Returns the pack bytes placed. The file stays invisible: its
    /// blocks are unreferenced until the journal record.
    pub fn appendBlocks(self: *Vfs, id: u64) !u64 {
        const a = self.allocator;
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        const st = self.tickets.getPtr(id) orelse return error.UnknownTicket;
        if (st.fill != null) return error.NotFilled;
        // A ticket staged with its bytes (`stage*`) appended them then; they count where it lands.
        const staged = st.unreported;
        st.unreported = 0;
        const h = st.hashed orelse {
            if (st.held.len != 0) return error.NotHashed;
            return staged;
        };
        const payload = h.payload;
        const addrs = h.addrs;
        const n = payload.segments.len;
        const slots = try a.alloc(Fill.Slot, n);
        errdefer a.free(slots);
        var first: std.AutoHashMapUnmanaged(Key, usize) = .empty;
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
        return staged + placed;
    }

    /// Writes the blocks the last `appendBlocks` placed, holding no lock while it does, then indexes them and pins
    /// the part's extents. A block another file indexed meanwhile is shared; its placed copy is dead bytes.
    pub fn fillBlocks(self: *Vfs, id: u64) !void {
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
                use.?.file.writePositionalAll(self.io, sg.bytes, at.off) catch |e| {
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

    /// Undoes `appendBlocks`' placing: unpins the shared blocks and leaves the placed bytes dead.
    fn unplace(self: *Vfs, slots: []const Fill.Slot) void {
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

    /// Drops a pack the placed slots wrote into once nothing lives in it and no placed block is still unwritten.
    fn dropDrainedPacks(self: *Vfs, slots: []const Fill.Slot) void {
        for (slots) |slot| switch (slot) {
            .at => |at| if (self.packs.get(at.pack)) |p| {
                if (p.live_blocks == 0 and p.unfilled == 0 and !self.replaying) self.dropPack(at.pack);
            },
            else => {},
        };
    }

    /// Appends the ticket's journal record and returns its bytes. On success the Vfs lock is still held until
    /// `publishTicket`; on an error it is released and the ticket stays for `abortTicket`.
    pub fn journalRecord(self: *Vfs, id: u64) !u64 {
        self.lock();
        errdefer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        const st = self.tickets.getPtr(id) orelse return error.UnknownTicket;
        if (st.held.len != 0 or st.hashed != null) return error.NotAppended;
        if (st.fill != null) return error.NotFilled;
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        errdefer arena.deinit();
        const rec = try self.buildRec(arena.allocator(), st.path, st.mode, st.kind, st.exts);
        // Pre-allocate every memory-side structure BEFORE journaling so `publishTicket` cannot fail on OOM.
        var prep = try self.prepareRec(rec);
        errdefer prep.deinit(self.allocator);
        const n = try self.journalAppend(rec);
        self.pending = .{ .id = id, .arena = arena, .rec = rec, .prep = prep };
        return n;
    }

    fn prepareRec(self: *Vfs, rec: Rec) !Prepared {
        const a = self.allocator;
        switch (rec) {
            .put => |p| {
                const c = try split(p.path);
                if (c.n == 0) return error.VfsCorrupt;
                const at = try self.parentOf(c.slice());
                const old: ?*Vnode = if (at.dir.children.get(at.name)) |n| switch (n) {
                    .file => |f| f,
                    .dir => return error.VfsCorrupt,
                } else null;
                const total = std.math.add(usize, p.keep, p.refs.len) catch return error.VfsCorrupt;
                if (p.keep > if (old) |f| f.exts.items.len else 0) return error.VfsCorrupt;
                for (p.refs) |r| {
                    if (r.ext.len == 0 or @as(u64, r.off) + r.ext.len > std.math.maxInt(u32)) return error.VfsCorrupt;
                    if (!self.blocks.contains(r.ext.key())) return error.VfsCorrupt;
                }
                const vn = try a.create(Vnode);
                errdefer a.destroy(vn);
                vn.* = .{ .ino = p.ino, .nlink = 1, .mtime = p.mtime, .kind = p.kind, .size = 0 };
                errdefer vn.exts.deinit(a);
                try vn.exts.ensureTotalCapacity(a, total);
                var key: ?[]u8 = null;
                errdefer if (key) |k| a.free(k);
                if (old == null) {
                    key = try a.dupe(u8, at.name);
                    try at.dir.children.ensureUnusedCapacity(a, 1);
                }
                return .{ .put = .{ .dir = at.dir, .name = at.name, .key = key, .vn = vn } };
            },
            .edit => |p| {
                const vn = try self.fileAt(p.path);
                if (p.keep > vn.exts.items.len) return error.VfsCorrupt;
                const total = std.math.add(usize, p.keep, p.refs.len) catch return error.VfsCorrupt;
                for (p.refs) |r| {
                    if (r.ext.len == 0 or @as(u64, r.off) + r.ext.len > std.math.maxInt(u32)) return error.VfsCorrupt;
                    if (!self.blocks.contains(r.ext.key())) return error.VfsCorrupt;
                }
                const exts = try std.ArrayList(Ext).initCapacity(a, total);
                return .{ .edit = .{ .vn = vn, .exts = exts } };
            },
            else => unreachable,
        }
    }

    fn applyPrepared(self: *Vfs, rec: Rec, prep: Prepared) void {
        switch (prep) {
            .put => |pr| {
                const p = rec.put;
                const old: ?*Vnode = if (pr.key == null) pr.dir.children.get(pr.name).?.file else null;
                const vn = pr.vn;
                if (old) |f| vn.exts.appendSliceAssumeCapacity(f.exts.items[0..p.keep]);
                for (p.refs) |r| vn.exts.appendAssumeCapacity(r.ext);
                for (vn.exts.items) |e| {
                    self.acquireKnown(e);
                    vn.size += e.len;
                }
                if (old) |f| {
                    pr.dir.children.getPtr(pr.name).?.* = .{ .file = vn };
                    self.removeNode(.{ .file = f }, true);
                } else {
                    pr.dir.children.putAssumeCapacity(pr.key.?, .{ .file = vn });
                }
                self.logical_total += vn.size;
                self.next_ino = @max(self.next_ino, p.ino +| 1);
                self.last_mtime = @max(self.last_mtime, p.mtime);
            },
            .edit => |ed| {
                const p = rec.edit;
                var exts = ed.exts;
                exts.appendSliceAssumeCapacity(ed.vn.exts.items[0..p.keep]);
                for (p.refs) |r| exts.appendAssumeCapacity(r.ext);
                var size: u64 = 0;
                for (exts.items) |e| {
                    self.acquireKnown(e);
                    size += e.len;
                }
                self.releaseAll(ed.vn.exts.items);
                self.logical_total -= ed.vn.size;
                ed.vn.exts.deinit(self.allocator);
                ed.vn.exts = exts;
                ed.vn.size = size;
                ed.vn.mtime = p.mtime;
                self.logical_total += size;
                self.last_mtime = @max(self.last_mtime, p.mtime);
            },
        }
    }

    /// Applies the journaled record: the file is visible to `stat` from here. Releases the lock
    /// `journalRecord` took.
    pub fn publishTicket(self: *Vfs, id: u64) void {
        const p = self.pending.?;
        std.debug.assert(p.id == id);
        self.pending = null;
        var arena = p.arena;
        defer arena.deinit();
        var st = self.tickets.fetchRemove(id).?.value;
        self.applyPrepared(p.rec, p.prep);
        self.autoCompactLocked();
        self.releaseAll(st.exts);
        self.allocator.free(st.path);
        self.allocator.free(st.exts);
        st.freeHeld(self.allocator);
        self.unlock();
    }

    /// Releases a ticket that never landed; blocks already appended stay in the pack as dead bytes. Never
    /// calls out of the Vfs, so it is safe under a caller's own lock.
    pub fn abortTicket(self: *Vfs, id: u64) void {
        self.lock();
        defer self.unlock();
        var kv = self.tickets.fetchRemove(id) orelse return;
        if (kv.value.fill) |f| self.unplace(f.slots);
        self.releaseAll(kv.value.exts);
        self.allocator.free(kv.value.path);
        self.allocator.free(kv.value.exts);
        kv.value.freeHeld(self.allocator);
    }

    /// The steps as plain functions over `ctx: *Vfs`, the shape the writer's op sink takes.
    pub fn opHashBlocks(ctx: *anyopaque, ticket: u64) anyerror!void {
        return @as(*Vfs, @ptrCast(@alignCast(ctx))).hashBlocks(ticket);
    }
    pub fn opAppendBlocks(ctx: *anyopaque, ticket: u64) anyerror!u64 {
        return @as(*Vfs, @ptrCast(@alignCast(ctx))).appendBlocks(ticket);
    }
    pub fn opFillBlocks(ctx: *anyopaque, ticket: u64) anyerror!void {
        return @as(*Vfs, @ptrCast(@alignCast(ctx))).fillBlocks(ticket);
    }
    pub fn opJournalRecord(ctx: *anyopaque, ticket: u64) anyerror!u64 {
        return @as(*Vfs, @ptrCast(@alignCast(ctx))).journalRecord(ticket);
    }
    pub fn opPublish(ctx: *anyopaque, ticket: u64) void {
        @as(*Vfs, @ptrCast(@alignCast(ctx))).publishTicket(ticket);
    }
    pub fn opAbort(ctx: *anyopaque, ticket: u64) void {
        @as(*Vfs, @ptrCast(@alignCast(ctx))).abortTicket(ticket);
    }

    /// `open(O_CREAT | O_TRUNC)` and write: the inode survives an existing file.
    pub fn writeBytes(self: *Vfs, path: []const u8, kind: Kind, bytes: []const u8) !void {
        const segs = try byteSegments(self.allocator, bytes);
        defer self.allocator.free(segs);
        _ = try self.publish(try self.stageImpl(path, .overwrite, .{ .kind = kind, .segments = segs }));
    }

    /// `pwrite` at `off`; a gap past the end reads as zeros.
    pub fn appendBytes(self: *Vfs, path: []const u8, off: u64, bytes: []const u8) !void {
        if (self.opts.read_only) return error.AccessDenied;
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        try self.checkInjectedWriteFail(path);
        const vn = try self.fileAt(path);
        if (bytes.len == 0) return;
        try self.splice(path, vn, off, bytes);
    }

    pub fn setLength(self: *Vfs, path: []const u8, len: u64) !void {
        if (self.opts.read_only) return error.AccessDenied;
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        try self.checkInjectedWriteFail(path);
        const a = self.allocator;
        const vn = try self.fileAt(path);
        if (len == vn.size) return;
        if (len > vn.size) {
            const zeros = try a.alloc(u8, len - vn.size);
            defer a.free(zeros);
            @memset(zeros, 0);
            return self.splice(path, vn, vn.size, zeros);
        }
        const exts = vn.exts.items;
        var start: u64 = 0;
        var i: usize = 0;
        while (i < exts.len and start + exts[i].len <= len) : (i += 1) start += exts[i].len;
        var fresh: Interned = .{ .exts = &.{}, .data_bytes = 0 };
        if (len > start) {
            const whole = try a.alloc(u8, exts[i].len);
            defer a.free(whole);
            try self.readBlock(exts[i], whole);
            fresh = try self.internBytes(vn.kind, whole[0..@intCast(len - start)]);
        }
        defer a.free(fresh.exts);
        const list = try self.joinPinned(exts[0..i], fresh.exts, &.{});
        defer a.free(list);
        defer self.releaseAll(list);
        _ = try self.land(path, .edit, vn.kind, list, fresh.data_bytes);
    }

    pub fn readBytes(self: *Vfs, allocator: Allocator, path: []const u8) ![]u8 {
        self.lock();
        defer self.unlock();
        const vn = try self.fileAt(path);
        const out = try allocator.alloc(u8, vn.size);
        errdefer allocator.free(out);
        var off: usize = 0;
        for (vn.exts.items) |e| {
            try self.readBlock(e, out[off..][0..e.len]);
            off += e.len;
        }
        return out;
    }

    pub fn readPayload(self: *Vfs, allocator: Allocator, path: []const u8) !OwnedPayload {
        self.lock();
        defer self.unlock();
        const vn = try self.fileAt(path);
        const segs = try allocator.alloc(Segment, vn.exts.items.len);
        var made: usize = 0;
        errdefer {
            for (segs[0..made]) |s| allocator.free(s.bytes);
            allocator.free(segs);
        }
        for (vn.exts.items, segs) |e, *s| {
            const buf = try allocator.alloc(u8, e.len);
            errdefer allocator.free(buf);
            try self.readBlock(e, buf);
            s.* = .{ .bytes = buf, .tensor = e.tensor, .group = e.group };
            made += 1;
        }
        return .{ .kind = vn.kind, .segments = segs };
    }

    // ------------------------------------------------------------ public: lock-free reads

    /// One extent of a file where a reader finds it: its pack and offset, its tags, its hash, and whether this
    /// process has checked its bytes against the hash.
    pub const Placed = struct { pack: u32, off: u64, len: u32, tensor: u32, group: u32, xxh: u64, verified: bool };

    /// A file's extents in order, pinned: no pack under them goes until `unpinFile`, so a reader reads them
    /// (`readPlaced`) with no lock held.
    pub const PinnedFile = struct { exts: []Ext, placed: []Placed };

    pub fn pinFile(self: *Vfs, allocator: Allocator, path: []const u8) !PinnedFile {
        self.lock();
        defer self.unlock();
        const vn = try self.fileAt(path);
        const exts = try allocator.dupe(Ext, vn.exts.items);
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

    /// Bytes `[from, from + dst.len)` of a pinned extent, read with no lock held.
    pub fn readPlaced(self: *Vfs, pl: Placed, from: u64, dst: []u8) !void {
        const end = std.math.add(u64, from, dst.len) catch return error.VfsCorrupt;
        if (end > pl.len) return error.VfsCorrupt;
        const file_off = std.math.add(u64, pl.off, from) catch return error.VfsCorrupt;
        self.passGate(.read);
        const use = try self.usePack(pl.pack);
        defer self.releasePack(use);
        _ = self.pinned_reads.fetchAdd(1, .monotonic);
        const got = try use.file.readPositionalAll(self.io, dst, file_off);
        if (got != dst.len) return error.VfsCorrupt;
    }

    /// The bytes of pack `pack` from `off` on, filling `dsts` in order: one run of pinned extents that sit one after
    /// another on the volume, read with no lock held and no copy.
    pub fn readRun(self: *Vfs, pack: u32, off: u64, dsts: []const []u8) !void {
        self.passGate(.read);
        const use = try self.usePack(pack);
        defer self.releasePack(use);
        var iov: [max_run_iovecs]std.posix.iovec = undefined;
        var at = off;
        var next: usize = 0;
        // What is still to fill of `dsts[next]`.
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
            // The destinations after a head that goes whole ride the same call.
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
            // The pack ends inside an extent the index placed in it.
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

    /// Test builds: puts `f` in pack `id`'s slot, opening the pack into one first, and returns the descriptor it held.
    pub fn testSwapPackFile(self: *Vfs, id: u32, f: File) File {
        self.releasePack(self.usePack(id) catch unreachable);
        for (&self.files.slots) |*s| if (s.*) |*sl| if (sl.id == id) {
            const old = sl.file;
            sl.file = f;
            return old;
        };
        unreachable;
    }

    /// Test builds: whether pack `id` holds an open descriptor.
    pub fn testPackOpen(self: *Vfs, id: u32) bool {
        for (self.files.slots) |s| if (s) |sl| if (sl.id == id) return true;
        return false;
    }

    /// Test builds: flips one byte in the middle of a pinned extent on the volume, rot only its hash can tell.
    pub fn testFlipPlacedByte(self: *Vfs, pl: Placed) !void {
        const use = try self.usePack(pl.pack);
        defer self.releasePack(use);
        var one: [1]u8 = undefined;
        const at = pl.off + pl.len / 2;
        _ = try use.file.readPositionalAll(self.io, &one, at);
        one[0] ^= 0x5a;
        try use.file.writePositionalAll(self.io, &one, at);
    }

    /// Test builds: clears every block's `verified` bit so subsequent reads verify block hashes as on a fresh open.
    pub fn testClearVerified(self: *Vfs) void {
        self.lock();
        defer self.unlock();
        var it = self.blocks.valueIterator();
        while (it.next()) |b| b.verified = false;
    }

    /// Releases `pinFile`'s pins. `checked[i]` says the reader matched extent i's bytes to its hash, so later reads
    /// skip the check, as `readBlock` does.
    pub fn unpinFile(self: *Vfs, allocator: Allocator, pf: PinnedFile, checked: []const bool) void {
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

    // ------------------------------------------------------------ public: namespace

    pub fn link(self: *Vfs, from: []const u8, to: []const u8) !void {
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        const cf = try split(from);
        const ct = try split(to);
        const src = try self.find(cf.slice()) orelse return error.FileNotFound;
        if (src == .dir) return error.AccessDenied;
        if (ct.n == 0) return error.PathAlreadyExists;
        const dst = try self.parentOf(ct.slice());
        if (dst.dir.children.contains(dst.name)) return error.PathAlreadyExists;
        const a = self.allocator;
        const pf = try joinPath(a, cf.slice());
        defer a.free(pf);
        const pt = try joinPath(a, ct.slice());
        defer a.free(pt);
        _ = try self.commit(.{ .link = .{ .from = pf, .to = pt } });
    }

    pub fn unlink(self: *Vfs, path: []const u8) !void {
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        const c = try split(path);
        const node = try self.find(c.slice()) orelse return error.FileNotFound;
        if (node == .dir) return error.IsDir;
        const p = try joinPath(self.allocator, c.slice());
        defer self.allocator.free(p);
        _ = try self.commit(.{ .unlink = p });
    }

    pub fn rename(self: *Vfs, from: []const u8, to: []const u8) !void {
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        const cf = try split(from);
        const ct = try split(to);
        if (cf.n == 0 or ct.n == 0) return error.InvalidPath;
        const src = try self.find(cf.slice()) orelse return error.FileNotFound;
        const dst_parent = try self.parentOf(ct.slice());
        if (src == .dir and ct.n > cf.n and commonPrefix(cf.slice(), ct.slice())) return error.InvalidPath;
        if (dst_parent.dir.children.get(dst_parent.name)) |dst| {
            if (src.same(dst)) return;
            switch (src) {
                .file => if (dst == .dir) return error.IsDir,
                .dir => switch (dst) {
                    .file => return error.NotDir,
                    .dir => |d| if (d.children.count() != 0) return error.DirNotEmpty,
                },
            }
        }
        const a = self.allocator;
        const pf = try joinPath(a, cf.slice());
        defer a.free(pf);
        const pt = try joinPath(a, ct.slice());
        defer a.free(pt);
        _ = try self.commit(.{ .rename = .{ .from = pf, .to = pt } });
    }

    pub fn mkdirp(self: *Vfs, path: []const u8) !void {
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        const c = try split(path);
        var cur = self.root;
        for (0..c.n) |i| {
            if (cur.children.get(c.items[i])) |child| {
                switch (child) {
                    .dir => |d| cur = d,
                    .file => return error.NotDir,
                }
                continue;
            }
            const p = try joinPath(self.allocator, c.items[0 .. i + 1]);
            defer self.allocator.free(p);
            const ino = self.next_ino;
            _ = try self.commit(.{ .mkdir = .{ .path = p, .ino = ino } });
            cur = cur.children.get(c.items[i]).?.dir;
        }
    }

    pub fn mkdirExclusive(self: *Vfs, path: []const u8) !void {
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        const c = try split(path);
        if (c.n == 0) return error.PathAlreadyExists;
        const at = try self.parentOf(c.slice());
        if (at.dir.children.contains(at.name)) return error.PathAlreadyExists;
        const p = try joinPath(self.allocator, c.slice());
        defer self.allocator.free(p);
        _ = try self.commit(.{ .mkdir = .{ .path = p, .ino = self.next_ino } });
    }

    /// Removes a file or a directory with everything below it; a missing path is not an error.
    pub fn deleteTree(self: *Vfs, path: []const u8) !void {
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        const c = try split(path);
        if (c.n == 0) return error.InvalidPath;
        _ = (try self.find(c.slice())) orelse return;
        const p = try joinPath(self.allocator, c.slice());
        defer self.allocator.free(p);
        _ = try self.commit(.{ .deltree = p });
    }

    pub fn iterate(self: *Vfs, allocator: Allocator, path: []const u8) ![]DirEntry {
        self.lock();
        defer self.unlock();
        const c = try split(path);
        const node = try self.find(c.slice()) orelse return error.FileNotFound;
        const d = switch (node) {
            .dir => |d| d,
            .file => return error.NotDir,
        };
        var out: std.ArrayList(DirEntry) = .empty;
        errdefer {
            for (out.items) |e| allocator.free(e.name);
            out.deinit(allocator);
        }
        var it = d.children.iterator();
        while (it.next()) |kv| {
            const name = try allocator.dupe(u8, kv.key_ptr.*);
            errdefer allocator.free(name);
            try out.append(allocator, .{ .name = name, .is_dir = kv.value_ptr.* == .dir });
        }
        return out.toOwnedSlice(allocator);
    }

    pub fn freeEntries(allocator: Allocator, entries: []DirEntry) void {
        for (entries) |e| allocator.free(e.name);
        allocator.free(entries);
    }

    pub fn stat(self: *Vfs, path: []const u8) ?Stat {
        self.lock();
        defer self.unlock();
        const c = split(path) catch return null;
        const node = (self.find(c.slice()) catch return null) orelse return null;
        return switch (node) {
            .dir => |d| .{ .size = 0, .nlink = 2, .ino = d.ino, .mtime_ns = 0, .is_dir = true },
            .file => |f| .{ .size = f.size, .nlink = f.nlink, .ino = f.ino, .mtime_ns = f.mtime, .is_dir = false },
        };
    }

    pub fn touch(self: *Vfs, path: []const u8, mtime_ns: i128) !void {
        if (self.opts.read_only) return error.AccessDenied;
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        const c = try split(path);
        const node = try self.find(c.slice()) orelse return error.FileNotFound;
        if (node == .dir) return;
        const p = try joinPath(self.allocator, c.slice());
        defer self.allocator.free(p);
        _ = try self.commit(.{ .touch = .{ .path = p, .mtime = clampMtime(mtime_ns) } });
    }

    /// The mtime the next mutation will take: wall clock, never at or before an earlier mtime.
    pub fn nowNs(self: *Vfs) i128 {
        self.lock();
        defer self.unlock();
        return @max(std.Io.Timestamp.now(self.io, .real).nanoseconds, self.last_mtime + 1);
    }

    // ------------------------------------------------------------ public: accounting

    /// The bytes the layer holds on the volume: its packs less their punched pages, its journal and its snapshot.
    pub fn physicalBytes(self: *Vfs) u64 {
        self.lock();
        defer self.unlock();
        return self.physicalLocked();
    }

    /// `physicalBytes` less the one record an empty layer keeps, its snapshot's state record (`state_record_bytes`).
    pub fn bytesBeyondEmpty(self: *Vfs) u64 {
        self.lock();
        defer self.unlock();
        return self.physicalLocked() -| if (self.snapshot_len > 0) state_record_bytes else 0;
    }

    fn physicalLocked(self: *const Vfs) u64 {
        var n = self.journal_len +| self.snapshot_len;
        var it = self.packs.valueIterator();
        while (it.next()) |p| n +|= p.size -| p.holes;
        return n;
    }

    /// Physical and logical bytes read together under one lock acquisition (for consistent disk-budget math).
    pub fn spaceBytes(self: *Vfs) struct { physical: u64, logical: u64 } {
        self.lock();
        defer self.unlock();
        return .{ .physical = self.physicalLocked(), .logical = self.logical_total };
    }

    /// The sum of the sizes of the distinct files, as `tierBytes` counts a directory of hard links.
    pub fn logicalBytes(self: *Vfs) u64 {
        self.lock();
        defer self.unlock();
        return self.logical_total;
    }

    /// What the live files hold on the volume, beyond an empty layer: `bytesBeyondEmpty` less `deadBytes`, read
    /// under one lock. It falls as a file is deleted, whether or not its pages have been punched yet.
    pub fn liveBytesBeyondEmpty(self: *Vfs) u64 {
        self.lock();
        defer self.unlock();
        var dead: u64 = 0;
        var it = self.packs.valueIterator();
        while (it.next()) |p| dead +|= p.size -| p.live_bytes -| p.holes;
        return self.physicalLocked() -| dead -| if (self.snapshot_len > 0) state_record_bytes else 0;
    }

    /// Pack bytes no live file references and the volume still holds: freed blocks, abandoned staging, failed
    /// writes, less the pages `reclaim` punched.
    pub fn deadBytes(self: *Vfs) u64 {
        self.lock();
        defer self.unlock();
        var n: u64 = 0;
        var it = self.packs.valueIterator();
        while (it.next()) |p| n +|= p.size -| p.live_bytes -| p.holes;
        return n;
    }

    /// Punches the dead pages queued since the last call out of their packs, so the volume gets them back as a plain
    /// file's unlink gives back its blocks. Returns the bytes freed. Runs under the lock: a pack cannot close under a
    /// punch, and only the writer's next step waits for it.
    pub fn reclaim(self: *Vfs) u64 {
        if (self.opts.read_only) return 0;
        self.lock();
        defer self.unlock();
        if (self.isBroken()) return 0;
        var freed: u64 = 0;
        var done: usize = 0;
        for (self.holes.items) |h| {
            if (builtin.is_test) if (self.punch_limit) |n| if (done == n) break;
            const p = self.packs.getPtr(h.pack);
            if (self.holes_refused or p == null or !p.?.on_disk) {
                done += 1;
                continue;
            }
            // A pack that cannot open now keeps its holes queued for the next reclaim.
            const use = self.usePack(h.pack) catch break;
            done += 1;
            const err = punchHole(use.file, h.off, h.len);
            self.releasePack(use);
            if (err != .SUCCESS) {
                self.holes_refused = true;
                log.warn("  [prefix-vfs] the volume refuses to free a pack's dead pages ({s}): they now go only with their pack\n", .{@tagName(err)});
                continue;
            }
            p.?.holes += h.len;
            freed += h.len;
        }
        const left = self.holes.items.len - done;
        std.mem.copyForwards(Hole, self.holes.items[0..left], self.holes.items[done..]);
        self.holes.shrinkRetainingCapacity(left);
        return freed;
    }

    /// Test builds: the bytes of the pack pages that hold a live byte. After `reclaim` the volume holds no other pack
    /// page but each pack's last.
    pub fn testLivePageBytes(self: *Vfs) !u64 {
        self.lock();
        defer self.unlock();
        const Span = struct {
            pack: u32,
            lo: u64,
            hi: u64,
            fn less(_: void, x: @This(), y: @This()) bool {
                return x.pack < y.pack or (x.pack == y.pack and x.lo < y.lo);
            }
        };
        const spans = try self.allocator.alloc(Span, self.blocks.count());
        defer self.allocator.free(spans);
        var it = self.blocks.iterator();
        var n: usize = 0;
        while (it.next()) |kv| : (n += 1) spans[n] = .{ .pack = kv.value_ptr.pack, .lo = pageDown(kv.value_ptr.off), .hi = pageUp(@as(u64, kv.value_ptr.off) + kv.key_ptr.len) };
        std.mem.sort(Span, spans, {}, Span.less);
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

    /// Test builds: fails unless each pack's dead runs hold its dead bytes once: both maps name the same runs, and no
    /// two runs overlap or touch.
    pub fn testCheckDeadRuns(self: *Vfs) !void {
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
            std.mem.sort([2]u32, runs, {}, struct {
                fn less(_: void, x: [2]u32, y: [2]u32) bool {
                    return x[0] < y[0];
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

    pub fn stats(self: *Vfs, kind: Kind) KindStats {
        self.lock();
        defer self.unlock();
        return self.kind_stats[@backingInt(kind)];
    }

    pub fn compactFailures(self: *const Vfs) u64 {
        return self.compact_failures.load(.monotonic);
    }

    pub fn packDeleteFailures(self: *const Vfs) u64 {
        return self.pack_delete_failures.load(.monotonic);
    }

    pub fn isBroken(self: *const Vfs) bool {
        return self.broken.load(.acquire);
    }

    fn checkInjectedWriteFail(self: *const Vfs, path: []const u8) !void {
        if (builtin.is_test) {
            if (self.fail_write_substr) |sub| {
                if (std.mem.indexOf(u8, path, sub) != null) return error.NoSpaceLeft;
            }
        }
    }

    fn recordCompactFailure(self: *Vfs, err: anyerror) void {
        const n = self.compact_failures.fetchAdd(1, .monotonic) + 1;
        if (shouldWarnFailure(n)) {
            log.warn("  [disk-cache] journal compaction failed ({s}, failures={d}, journal={d} B)\n", .{
                @errorName(err),
                n,
                self.journal_len,
            });
        }
    }

    fn autoCompactLocked(self: *Vfs) void {
        if (self.journal_len < @max(self.opts.compact_min_bytes, 2 * self.snapshot_len)) return;
        // A failed compaction leaves the old snapshot and the journal intact; the next commit retries.
        self.compactLocked() catch |err| self.recordCompactFailure(err);
    }

    fn deletePackFile(self: *Vfs, id: u32, reason: []const u8) void {
        var name_buf: [32]u8 = undefined;
        const name = packName(&name_buf, id);
        self.vdir.deleteFile(self.io, name) catch |err| switch (err) {
            error.FileNotFound => {},
            else => {
                const n = self.pack_delete_failures.fetchAdd(1, .monotonic) + 1;
                if (shouldWarnFailure(n)) {
                    log.warn("  [disk-cache] deleting {s} pack {s} failed ({s}, failures={d})\n", .{
                        reason,
                        name,
                        @errorName(err),
                        n,
                    });
                }
            },
        };
    }

    fn markBroken(self: *Vfs, rb_err: anyerror, apply_err: anyerror) void {
        if (!self.broken.swap(true, .acq_rel)) {
            log.warn("  [disk-cache] VFS marked broken after failed journal rollback ({s} while unwinding {s}): subsequent writes disabled\n", .{
                @errorName(rb_err),
                @errorName(apply_err),
            });
        }
    }

    /// Folds the journal into a fresh snapshot, atomically.
    pub fn compact(self: *Vfs) !void {
        if (self.opts.read_only) return error.AccessDenied;
        self.lock();
        defer self.unlock();
        self.compactLocked() catch |err| {
            if (err != error.AccessDenied and err != error.VfsBroken) self.recordCompactFailure(err);
            return err;
        };
    }

    // ------------------------------------------------------------ staging and blocks

    fn stageImpl(self: *Vfs, path: []const u8, mode: Mode, p: Payload) !Ticket {
        if (self.opts.read_only) return error.AccessDenied;
        if (self.isBroken()) return error.VfsBroken;
        try self.checkInjectedWriteFail(path);
        const c = try split(path);
        if (c.n == 0) return error.InvalidPath;
        const a = self.allocator;
        const addrs = try a.alloc(Addr, p.segments.len);
        defer a.free(addrs);
        for (p.segments, addrs) |s, *ad| ad.* = addrOf(s.bytes);

        self.lock();
        defer self.unlock();
        if (self.isBroken()) return error.VfsBroken;
        const fresh = try self.internLocked(p.kind, p.segments, addrs);
        errdefer {
            self.releaseAll(fresh.exts);
            a.free(fresh.exts);
        }
        const owned = try a.dupe(u8, path);
        errdefer a.free(owned);
        const id = self.next_ticket;
        try self.tickets.put(a, id, .{ .path = owned, .mode = mode, .kind = p.kind, .exts = fresh.exts, .unreported = fresh.data_bytes });
        self.next_ticket += 1;
        var size: u64 = 0;
        for (fresh.exts) |e| size += e.len;
        return .{ .id = id, .data_bytes = fresh.data_bytes, .size = size };
    }

    const Interned = struct { exts: []Ext, data_bytes: u64 };

    /// One pinned extent per non-empty segment: an existing block is shared, a new one is appended to the pack.
    fn internLocked(self: *Vfs, kind: Kind, segs: []const Segment, addrs: []const Addr) !Interned {
        if (self.isBroken()) return error.VfsBroken;
        const a = self.allocator;
        var exts: std.ArrayList(Ext) = .empty;
        errdefer {
            self.releaseAll(exts.items);
            exts.deinit(a);
        }
        var data_bytes: u64 = 0;
        const ks = &self.kind_stats[@backingInt(kind)];
        for (segs, addrs) |s, ad| {
            if (s.bytes.len == 0) continue;
            if (s.bytes.len > std.math.maxInt(u32)) return error.BlockTooLarge;
            const e: Ext = .{ .addr = ad, .len = @intCast(s.bytes.len), .tensor = s.tensor, .group = s.group };
            try exts.ensureUnusedCapacity(a, 1);
            if (self.blocks.contains(e.key())) {
                ks.dedup_blocks += 1;
                ks.dedup_bytes += e.len;
            } else {
                try self.appendBlock(e, s.bytes, kind);
                ks.blocks += 1;
                ks.data_bytes += e.len;
                data_bytes += e.len;
            }
            self.acquireKnown(e);
            exts.appendAssumeCapacity(e);
        }
        return .{ .exts = try exts.toOwnedSlice(a), .data_bytes = data_bytes };
    }

    /// `bytes` as 16 KiB blocks, pinned.
    fn internBytes(self: *Vfs, kind: Kind, bytes: []const u8) !Interned {
        const a = self.allocator;
        const segs = try byteSegments(a, bytes);
        defer a.free(segs);
        const addrs = try a.alloc(Addr, segs.len);
        defer a.free(addrs);
        for (segs, addrs) |s, *ad| ad.* = addrOf(s.bytes);
        return self.internLocked(kind, segs, addrs);
    }

    fn appendBlock(self: *Vfs, e: Ext, bytes: []const u8, kind: Kind) !void {
        const a = self.allocator;
        if (self.active) |id| {
            const p = self.packs.getPtr(id).?;
            if (p.size > 0 and (p.size + bytes.len > self.opts.pack_limit or p.size + bytes.len > std.math.maxInt(u32))) self.active = null;
        }
        if (self.active == null) try self.newPack();
        const id = self.active.?;
        const p = self.packs.getPtr(id).?;
        if (p.size + bytes.len > std.math.maxInt(u32)) return error.BlockTooLarge;
        try self.blocks.ensureUnusedCapacity(a, 1);
        self.passGate(.pack_write);
        const use = try self.usePack(id);
        defer self.releasePack(use);
        try use.file.writePositionalAll(self.io, bytes, p.size);
        self.blocks.putAssumeCapacity(e.key(), .{ .pack = id, .off = @intCast(p.size), .kind = kind, .refs = 0, .verified = true });
        p.size += bytes.len;
    }

    fn passGate(self: *Vfs, at: @FieldType(Gate, "at")) void {
        if (!builtin.is_test) return;
        const g = self.gate orelse return;
        if (g.at != at) return;
        self.gate = null;
        g.entered.store(true, .release);
        while (!g.open.load(.acquire)) std.Io.sleep(self.io, .fromMilliseconds(1), .real) catch {};
    }

    /// Room for a block of `len` bytes at the end of the active pack, counted in its size now and written later.
    fn place(self: *Vfs, len: u32) !struct { pack: u32, off: u32 } {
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

    fn newPack(self: *Vfs) !void {
        const id = self.next_pack;
        try self.packs.ensureUnusedCapacity(self.allocator, 1);
        {
            const fc = &self.files;
            fc.mutex.lockUncancelable(self.io);
            defer fc.mutex.unlock(self.io);
            const slot = self.freeSlot();
            const f = try self.openPackFile(id, true);
            if (slot) |s| s.* = .{ .id = id, .file = f, .users = 0, .used = fc.clock } else f.close(self.io);
            fc.writing = id;
        }
        self.packs.putAssumeCapacity(id, .{ .on_disk = true });
        self.active = id;
        self.next_pack += 1;
    }

    /// Pack `id`'s descriptor for one call: the cached one, else opened into a slot.
    fn usePack(self: *Vfs, id: u32) !PackUse {
        const fc = &self.files;
        fc.mutex.lockUncancelable(self.io);
        defer fc.mutex.unlock(self.io);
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

    fn releasePack(self: *Vfs, use: PackUse) void {
        if (!use.cached) return use.file.close(self.io);
        const fc = &self.files;
        fc.mutex.lockUncancelable(self.io);
        defer fc.mutex.unlock(self.io);
        for (&fc.slots) |*s| if (s.*) |*sl| if (sl.file.handle == use.file.handle) {
            sl.users -= 1;
            if (sl.dropped and sl.users == 0) {
                sl.file.close(self.io);
                s.* = null;
            }
            return;
        };
        unreachable;
    }

    /// An empty slot, made by closing the least recently used idle pack when every slot is taken; null when every
    /// slot is in use. Under `files.mutex`.
    fn freeSlot(self: *Vfs) ?*?PackFiles.Slot {
        for (&self.files.slots) |*s| if (s.* == null) return s;
        return self.closeLru();
    }

    /// Closes the least recently used pack no call is using, the pack being written aside, and returns its slot.
    /// Under `files.mutex`.
    fn closeLru(self: *Vfs) ?*?PackFiles.Slot {
        const fc = &self.files;
        var lru: ?*?PackFiles.Slot = null;
        for (&fc.slots) |*s| if (s.*) |sl| {
            if (sl.users != 0 or sl.id == fc.writing) continue;
            if (lru == null or sl.used < lru.?.*.?.used) lru = s;
        };
        const s = lru orelse return null;
        s.*.?.file.close(self.io);
        s.* = null;
        return s;
    }

    /// Opens (or makes) pack `id`'s file. Past the process's descriptor quota it closes the least recently used idle
    /// pack and tries once more. Under `files.mutex`.
    fn openPackFile(self: *Vfs, id: u32, make: bool) !File {
        if (make and self.opts.read_only) return error.AccessDenied;
        var name_buf: [32]u8 = undefined;
        const name = packName(&name_buf, id);
        var retried = false;
        while (true) {
            const got = if (make)
                self.vdir.createFile(self.io, name, .{ .read = true, .truncate = true })
            else
                self.vdir.openFile(self.io, name, .{ .mode = if (self.opts.read_only) .read_only else .read_write });
            return got catch |e| {
                if (e != error.ProcessFdQuotaExceeded or retried or self.closeLru() == null) return e;
                retried = true;
                continue;
            };
        }
    }

    /// `"packs/<u32>.pack"` is at most 21 bytes (6 + 10 + 5), so a 32-byte buffer cannot overflow.
    fn packName(buf: *[32]u8, id: u32) []const u8 {
        return std.fmt.bufPrint(buf, "packs/{d}.pack", .{id}) catch unreachable;
    }

    fn acquireBlock(self: *Vfs, b: *Block, len: u32) void {
        b.refs += 1;
        if (b.refs == 1) {
            const p = self.packs.getPtr(b.pack).?;
            p.live_blocks += 1;
            p.live_bytes += len;
        }
    }

    fn acquire(self: *Vfs, e: Ext) !void {
        const b = self.blocks.getPtr(e.key()) orelse return error.VfsCorrupt;
        self.acquireBlock(b, e.len);
    }

    /// Caller holds `self.lock()` and has already proven `e.key()` is present in `self.blocks`.
    fn acquireKnown(self: *Vfs, e: Ext) void {
        self.acquireBlock(self.blocks.getPtr(e.key()).?, e.len);
    }

    fn acquireAll(self: *Vfs, exts: []const Ext) void {
        for (exts) |e| self.acquireKnown(e);
    }

    fn release(self: *Vfs, e: Ext) void {
        const b = self.blocks.getPtr(e.key()).?;
        b.refs -= 1;
        if (b.refs != 0) return;
        const id = b.pack;
        const off = b.off;
        _ = self.blocks.remove(e.key());
        const p = self.packs.getPtr(id).?;
        p.live_blocks -= 1;
        p.live_bytes -= e.len;
        if (p.live_blocks == 0 and p.unfilled == 0 and !self.replaying) self.dropPack(id) else self.markDead(id, off, e.len);
    }

    fn releaseAll(self: *Vfs, exts: []const Ext) void {
        for (exts) |e| self.release(e);
    }

    fn dropPack(self: *Vfs, id: u32) void {
        var kv = self.packs.fetchRemove(id) orelse return;
        kv.value.dead.deinit(self.allocator);
        {
            const fc = &self.files;
            fc.mutex.lockUncancelable(self.io);
            defer fc.mutex.unlock(self.io);
            if (fc.writing == id) fc.writing = null;
            for (&fc.slots) |*s| if (s.*) |*sl| if (sl.id == id and !sl.dropped) {
                if (sl.users == 0) {
                    sl.file.close(self.io);
                    s.* = null;
                } else sl.dropped = true;
            };
        }
        if (kv.value.on_disk) self.deletePackFile(id, "dead");
        if (self.active == id) self.active = null;
    }

    /// Records `len` bytes at `off` of pack `id` as dead, joined to the dead runs beside them, and queues the pages the
    /// joined run frees that its parts did not. Bytes it cannot record stay until their pack goes or the next open.
    /// The caller marks only bytes nothing will write or read again: a punched page reads as zeros.
    fn markDead(self: *Vfs, id: u32, off: u32, len: u32) void {
        if (self.replaying or self.opts.read_only or len == 0) return;
        const a = self.allocator;
        const p = self.packs.getPtr(id) orelse return;
        // Clamp to the pack's actual on-disk size: a pack truncated by power loss may have live block metadata
        // extending past EOF, which must never queue holes past EOF or inflate `p.holes > p.size`.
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
        p.dead.by_start.putAssumeCapacityNoClobber(lo, hi);
        p.dead.by_end.putAssumeCapacityNoClobber(hi, lo);
        if (self.holes_refused) return;
        // The run's whole pages are [up(lo), down(hi)); those of its left part ended by down(off), its right part's
        // began at up(end).
        const from = @max(pageDown(off), pageUp(lo));
        const to = @min(pageUp(end), pageDown(hi));
        if (to > from) self.holes.appendAssumeCapacity(.{ .pack = id, .off = from, .len = to - from });
    }

    /// After a replay every pack byte outside a live block is dead, whatever left it there: a crash before its pages
    /// were punched, a staged file that never landed, the copy a racing writer placed.
    fn markGaps(self: *Vfs) void {
        const a = self.allocator;
        const Span = struct {
            pack: u32,
            off: u32,
            end: u32,
            fn less(_: void, x: @This(), y: @This()) bool {
                return x.pack < y.pack or (x.pack == y.pack and x.off < y.off);
            }
        };
        const spans = a.alloc(Span, self.blocks.count()) catch return;
        defer a.free(spans);
        var it = self.blocks.iterator();
        var n: usize = 0;
        while (it.next()) |kv| : (n += 1) spans[n] = .{ .pack = kv.value_ptr.pack, .off = kv.value_ptr.off, .end = kv.value_ptr.off +| kv.key_ptr.len };
        std.mem.sort(Span, spans, {}, Span.less);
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
            var at: u32 = 0;
            while (i < spans.len and spans[i].pack == id) : (i += 1) {
                const lo = @min(spans[i].off, limit);
                if (lo > at) self.markDead(id, at, lo - at);
                at = @max(at, @min(spans[i].end, limit));
            }
            if (limit > at) self.markDead(id, at, limit - at);
        }
    }

    /// Reads a whole block, verifying its checksum the first time this process reads it.
    fn readBlock(self: *Vfs, e: Ext, dst: []u8) !void {
        const b = self.blocks.getPtr(e.key()) orelse return error.VfsCorrupt;
        const p = self.packs.get(b.pack) orelse return error.VfsCorrupt;
        if (!p.on_disk) return error.VfsCorrupt;
        const use = try self.usePack(b.pack);
        defer self.releasePack(use);
        const got = try use.file.readPositionalAll(self.io, dst, b.off);
        if (got != dst.len) return error.VfsCorrupt;
        if (b.verified) return;
        self.verify_count += 1;
        if (xxh3.hash(dst) != e.addr.xxh) return error.VfsCorrupt;
        b.verified = true;
    }

    // ------------------------------------------------------------ namespace lookup

    fn find(self: *Vfs, comps: []const []const u8) !?Node {
        var cur: Node = .{ .dir = self.root };
        for (comps) |name| {
            const d = switch (cur) {
                .dir => |d| d,
                .file => return error.NotDir,
            };
            cur = d.children.get(name) orelse return null;
        }
        return cur;
    }

    const Parent = struct { dir: *DirNode, name: []const u8 };

    fn parentOf(self: *Vfs, comps: []const []const u8) !Parent {
        const p = try self.find(comps[0 .. comps.len - 1]) orelse return error.FileNotFound;
        return switch (p) {
            .dir => |d| .{ .dir = d, .name = comps[comps.len - 1] },
            .file => error.NotDir,
        };
    }

    fn fileAt(self: *Vfs, path: []const u8) !*Vnode {
        const c = try split(path);
        const node = try self.find(c.slice()) orelse return error.FileNotFound;
        return switch (node) {
            .file => |f| f,
            .dir => error.IsDir,
        };
    }

    fn commonPrefix(a: []const []const u8, b: []const []const u8) bool {
        if (b.len < a.len) return false;
        for (a, b[0..a.len]) |x, y| if (!std.mem.eql(u8, x, y)) return false;
        return true;
    }

    // ------------------------------------------------------------ writing a file

    /// Replaces the bytes in `[off, off + bytes.len)`, re-cutting only the blocks that overlap them.
    fn splice(self: *Vfs, path: []const u8, vn: *Vnode, off: u64, bytes: []const u8) !void {
        const a = self.allocator;
        const old = vn.exts.items;
        const from = @min(off, vn.size);
        const end = std.math.add(u64, off, bytes.len) catch return error.Overflow;
        var i: usize = 0;
        var start: u64 = 0;
        while (i < old.len and start + old[i].len <= from) : (i += 1) start += old[i].len;
        // A short untagged block at the write point is the tail of a byte file: re-cut it with the new bytes.
        if (i > 0 and start == from and old[i - 1].len < BYTE_BLOCK and old[i - 1].tensor == UNTAGGED and old[i - 1].group == UNTAGGED) {
            i -= 1;
            start -= old[i].len;
        }
        var j = i;
        var region_end = start;
        while (j < old.len and region_end < end and region_end < vn.size) : (j += 1) region_end += old[j].len;
        const new_len = if (end >= vn.size) end - start else region_end - start;
        const buf = try a.alloc(u8, new_len);
        defer a.free(buf);
        @memset(buf, 0);
        var at: usize = 0;
        for (old[i..j]) |e| {
            try self.readBlock(e, buf[at..][0..e.len]);
            at += e.len;
        }
        @memcpy(buf[off - start ..][0..bytes.len], bytes);

        const fresh = try self.internBytes(vn.kind, buf);
        defer a.free(fresh.exts);
        const list = try self.joinPinned(old[0..i], fresh.exts, old[j..]);
        defer a.free(list);
        defer self.releaseAll(list);
        _ = try self.land(path, .edit, vn.kind, list, fresh.data_bytes);
    }

    /// `head ++ fresh ++ tail` as one list in which every extent is pinned; `fresh` already was.
    fn joinPinned(self: *Vfs, head: []const Ext, fresh: []const Ext, tail: []const Ext) ![]Ext {
        const list = self.allocator.alloc(Ext, head.len + fresh.len + tail.len) catch |e| {
            self.releaseAll(fresh);
            return e;
        };
        @memcpy(list[0..head.len], head);
        @memcpy(list[head.len..][0..fresh.len], fresh);
        @memcpy(list[head.len + fresh.len ..], tail);
        self.acquireAll(head);
        self.acquireAll(tail);
        return list;
    }

    /// Journals and applies one file write whose extents are all pinned by the caller.
    fn land(self: *Vfs, path: []const u8, mode: Mode, kind: Kind, exts: []const Ext, data_bytes: u64) !Landed {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const rec = try self.buildRec(arena.allocator(), path, mode, kind, exts);
        const journal_bytes = try self.commit(rec);
        var size: u64 = 0;
        for (exts) |e| size += e.len;
        return .{ .size = size, .data_bytes = data_bytes, .journal_bytes = journal_bytes };
    }

    /// The record that writes `exts` to `path`, checked against the namespace as it is now. Its strings and
    /// refs are allocated from `a`.
    fn buildRec(self: *Vfs, a: Allocator, path: []const u8, mode: Mode, kind: Kind, exts: []const Ext) !Rec {
        const c = try split(path);
        if (c.n == 0) return error.InvalidPath;
        const at = try self.parentOf(c.slice());
        const existing = at.dir.children.get(at.name);
        var old: ?*Vnode = null;
        if (existing) |node| switch (node) {
            .dir => return if (mode == .create) error.PathAlreadyExists else error.IsDir,
            .file => |f| {
                if (mode == .create) return error.PathAlreadyExists;
                old = f;
            },
        };
        if (mode == .edit and old == null) return error.FileNotFound;

        var keep: u32 = 0;
        if (old) |f| {
            while (keep < f.exts.items.len and keep < exts.len and f.exts.items[keep].eql(exts[keep])) keep += 1;
        }
        const refs = try a.alloc(Ref, exts.len - keep);
        for (exts[keep..], refs) |e, *r| {
            const b = self.blocks.get(e.key()).?;
            r.* = .{ .ext = e, .pack = b.pack, .off = b.off, .kind = b.kind };
        }
        const norm = try joinPath(a, c.slice());
        const mtime: i64 = clampMtime(self.tick());
        return if (old != null and mode != .replace)
            .{ .edit = .{ .path = norm, .mtime = mtime, .keep = keep, .refs = refs } }
        else
            .{ .put = .{ .path = norm, .ino = self.next_ino, .mtime = mtime, .kind = kind, .keep = keep, .refs = refs } };
    }

    fn clampMtime(t: i128) i64 {
        return @intCast(std.math.clamp(t, std.math.minInt(i64), std.math.maxInt(i64)));
    }

    fn tick(self: *Vfs) i128 {
        const next = if (self.last_mtime < std.math.maxInt(i64)) self.last_mtime + 1 else std.math.maxInt(i64);
        const t = @min(@max(std.Io.Timestamp.now(self.io, .real).nanoseconds, next), @as(i128, std.math.maxInt(i64)));
        self.last_mtime = t;
        return t;
    }

    // ------------------------------------------------------------ journal

    fn rollbackJournalLength(self: *Vfs, prev_len: u64) !void {
        if (builtin.is_test and self.fail_rollback_set_length) return error.InputOutput;
        try self.journal.setLength(self.io, prev_len);
    }

    /// Journals `rec`, applies it, and compacts when the journal has outgrown the snapshot.
    pub fn commit(self: *Vfs, rec: Rec) !u64 {
        if (self.isBroken()) return error.VfsBroken;
        const prev_len = self.journal_len;
        const prev_seq = self.seq;
        const n = try self.journalAppend(rec);
        self.settle(rec) catch |err| {
            // Roll back the appended journal frame so memory and journal stay in sync on OOM/error.
            self.rollbackJournalLength(prev_len) catch |rb_err| {
                self.markBroken(rb_err, err);
                return err;
            };
            self.journal_len = prev_len;
            self.seq = prev_seq;
            return err;
        };
        return n;
    }

    fn journalAppend(self: *Vfs, rec: Rec) !u64 {
        if (self.opts.read_only) return error.AccessDenied;
        if (self.isBroken()) return error.VfsBroken;
        var e: Enc = .{ .a = self.allocator, .list = self.scratch };
        defer {
            self.scratch = e.list;
            self.scratch.clearRetainingCapacity();
        }
        e.list.clearRetainingCapacity();
        try encodeRec(&e, self.seq + 1, rec);
        try self.journal.writePositionalAll(self.io, e.list.items, self.journal_len);
        const n: u64 = e.list.items.len;
        self.journal_len += n;
        self.seq += 1;
        return n;
    }

    /// Applies a journaled record, then folds the journal into the snapshot if it has outgrown it.
    fn settle(self: *Vfs, rec: Rec) !void {
        try self.apply(rec);
        self.autoCompactLocked();
    }

    fn apply(self: *Vfs, rec: Rec) !void {
        if (builtin.is_test and self.fail_apply_once) {
            self.fail_apply_once = false;
            return error.OutOfMemory;
        }
        const a = self.allocator;
        switch (rec) {
            .mkdir => |m| {
                const c = try split(m.path);
                if (c.n == 0) return error.VfsCorrupt;
                const at = try self.parentOf(c.slice());
                if (at.dir.children.contains(at.name)) return error.VfsCorrupt;
                const d = try a.create(DirNode);
                errdefer a.destroy(d);
                d.* = .{ .ino = m.ino };
                const key = try a.dupe(u8, at.name);
                errdefer a.free(key);
                try at.dir.children.put(a, key, .{ .dir = d });
                self.next_ino = @max(self.next_ino, m.ino +| 1);
            },
            .put => |p| {
                const c = try split(p.path);
                if (c.n == 0) return error.VfsCorrupt;
                const at = try self.parentOf(c.slice());
                const old: ?*Vnode = if (at.dir.children.get(at.name)) |n| switch (n) {
                    .file => |f| f,
                    .dir => return error.VfsCorrupt,
                } else null;
                const vn = try a.create(Vnode);
                errdefer a.destroy(vn);
                vn.* = .{ .ino = p.ino, .nlink = 1, .mtime = p.mtime, .kind = p.kind, .size = 0 };
                errdefer vn.exts.deinit(a);
                try self.collect(vn, if (old) |f| f.exts.items else &.{}, p.keep, p.refs);
                errdefer self.releaseAll(vn.exts.items);
                if (old) |f| {
                    // The name now points at the new vnode; the old one loses this name.
                    const slot = at.dir.children.getPtr(at.name).?;
                    slot.* = .{ .file = vn };
                    self.removeNode(.{ .file = f }, true);
                } else {
                    const key = try a.dupe(u8, at.name);
                    errdefer a.free(key);
                    try at.dir.children.put(a, key, .{ .file = vn });
                }
                self.logical_total += vn.size;
                self.next_ino = @max(self.next_ino, p.ino +| 1);
                self.last_mtime = @max(self.last_mtime, p.mtime);
            },
            .edit => |p| {
                const vn = try self.fileAt(p.path);
                var fresh: Vnode = .{ .ino = vn.ino, .nlink = vn.nlink, .mtime = p.mtime, .kind = vn.kind, .size = 0 };
                errdefer fresh.exts.deinit(a);
                try self.collect(&fresh, vn.exts.items, p.keep, p.refs);
                self.releaseAll(vn.exts.items);
                self.logical_total -= vn.size;
                vn.exts.deinit(a);
                vn.exts = fresh.exts;
                vn.size = fresh.size;
                vn.mtime = p.mtime;
                self.logical_total += vn.size;
                self.last_mtime = @max(self.last_mtime, p.mtime);
            },
            .link => |l| {
                const cf = try split(l.from);
                const ct = try split(l.to);
                const src = (try self.find(cf.slice())) orelse return error.VfsCorrupt;
                if (src != .file or ct.n == 0) return error.VfsCorrupt;
                const at = try self.parentOf(ct.slice());
                if (at.dir.children.contains(at.name)) return error.VfsCorrupt;
                const key = try a.dupe(u8, at.name);
                errdefer a.free(key);
                try at.dir.children.put(a, key, src);
                src.file.nlink += 1;
            },
            .unlink => |p| {
                const c = try split(p);
                if (c.n == 0) return error.VfsCorrupt;
                const at = try self.parentOf(c.slice());
                const existing = at.dir.children.get(at.name) orelse return error.VfsCorrupt;
                if (existing != .file) return error.VfsCorrupt;
                const kv = at.dir.children.fetchRemove(at.name).?;
                a.free(kv.key);
                self.removeNode(kv.value, true);
            },
            .rename => |r| try self.applyRename(r.from, r.to),
            .deltree => |p| {
                const c = try split(p);
                if (c.n == 0) return error.VfsCorrupt;
                const at = try self.parentOf(c.slice());
                const kv = at.dir.children.fetchRemove(at.name) orelse return error.VfsCorrupt;
                a.free(kv.key);
                self.removeNode(kv.value, true);
            },
            .touch => |t| {
                const vn = try self.fileAt(t.path);
                vn.mtime = t.mtime;
                self.last_mtime = @max(self.last_mtime, t.mtime);
            },
            .state => |s| {
                self.next_ino = @max(self.next_ino, s.next_ino);
                self.last_mtime = @max(self.last_mtime, s.last_mtime);
            },
        }
    }

    /// `kept` of the old list followed by `refs`, acquired into `vn`, whose size is then the sum.
    fn collect(self: *Vfs, vn: *Vnode, old: []const Ext, keep: u32, refs: []const Ref) !void {
        const a = self.allocator;
        if (keep > old.len) return error.VfsCorrupt;
        const total = std.math.add(usize, keep, refs.len) catch return error.VfsCorrupt;
        for (refs) |r| {
            if (r.ext.len == 0 or @as(u64, r.off) + r.ext.len > std.math.maxInt(u32)) return error.VfsCorrupt;
            if (!self.replaying and !self.blocks.contains(r.ext.key())) return error.VfsCorrupt;
        }
        try vn.exts.ensureTotalCapacity(a, total);
        vn.exts.appendSliceAssumeCapacity(old[0..keep]);
        var added: usize = 0;
        errdefer if (self.replaying) {
            for (refs[0..added]) |r| {
                if (self.blocks.get(r.ext.key())) |b| {
                    if (b.refs == 0) _ = self.blocks.remove(r.ext.key());
                }
            }
        };
        for (refs) |r| {
            try self.ensureBlock(r);
            added += 1;
            vn.exts.appendAssumeCapacity(r.ext);
        }
        for (vn.exts.items, 0..) |e, n| {
            self.acquire(e) catch |err| {
                self.releaseAll(vn.exts.items[0..n]);
                return err;
            };
            vn.size += e.len;
        }
    }

    /// Replay learns a block's location from the first record that names it.
    fn ensureBlock(self: *Vfs, r: Ref) !void {
        if (!self.replaying) {
            if (!self.blocks.contains(r.ext.key())) return error.VfsCorrupt;
            return;
        }
        const a = self.allocator;
        const end: u64 = @as(u64, r.off) + r.ext.len;
        if (r.ext.len == 0 or end > std.math.maxInt(u32)) return error.VfsCorrupt;
        const seen = try self.seen_end.getOrPutValue(a, r.pack, 0);
        seen.value_ptr.* = @max(seen.value_ptr.*, end);
        if (self.blocks.contains(r.ext.key())) return;
        _ = try self.packs.getOrPutValue(a, r.pack, .{});
        try self.blocks.put(a, r.ext.key(), .{ .pack = r.pack, .off = r.off, .kind = r.kind, .refs = 0, .verified = false });
        self.next_pack = @max(self.next_pack, r.pack +| 1);
    }

    fn applyRename(self: *Vfs, from: []const u8, to: []const u8) !void {
        const a = self.allocator;
        const cf = try split(from);
        const ct = try split(to);
        if (cf.n == 0 or ct.n == 0) return error.VfsCorrupt;
        const sp = try self.parentOf(cf.slice());
        const src = sp.dir.children.get(sp.name) orelse return error.VfsCorrupt;
        if (src == .dir and ct.n > cf.n and commonPrefix(cf.slice(), ct.slice())) return error.VfsCorrupt;
        const dp = try self.parentOf(ct.slice());
        if (dp.dir.children.get(dp.name)) |dst| {
            if (src.same(dst)) return;
            switch (src) {
                .file => if (dst == .dir) return error.VfsCorrupt,
                .dir => switch (dst) {
                    .file => return error.VfsCorrupt,
                    .dir => |d| if (d.children.count() != 0) return error.VfsCorrupt,
                },
            }
        }
        try dp.dir.children.ensureUnusedCapacity(a, 1);
        const new_key = try a.dupe(u8, dp.name);
        if (dp.dir.children.fetchRemove(dp.name)) |kv| {
            a.free(kv.key);
            self.removeNode(kv.value, true);
        }
        const old = sp.dir.children.fetchRemove(sp.name).?;
        a.free(old.key);
        dp.dir.children.putAssumeCapacity(new_key, src);
    }

    /// Frees a subtree. `drop_blocks` is false only at teardown, where blocks are dropped with the index.
    fn removeNode(self: *Vfs, node: Node, drop_blocks: bool) void {
        const a = self.allocator;
        switch (node) {
            .file => |f| {
                f.nlink -= 1;
                if (f.nlink != 0) return;
                if (drop_blocks) {
                    self.releaseAll(f.exts.items);
                    self.logical_total -= f.size;
                }
                f.exts.deinit(a);
                a.destroy(f);
            },
            .dir => |d| {
                var it = d.children.iterator();
                while (it.next()) |kv| {
                    a.free(kv.key_ptr.*);
                    self.removeNode(kv.value_ptr.*, drop_blocks);
                }
                d.children.deinit(a);
                a.destroy(d);
            },
        }
    }

    // ------------------------------------------------------------ snapshot

    fn compactLocked(self: *Vfs) !void {
        if (self.opts.read_only) return error.AccessDenied;
        if (self.isBroken()) return error.VfsBroken;
        const a = self.allocator;
        var e: Enc = .{ .a = a };
        defer e.list.deinit(a);
        var firsts: std.AutoHashMapUnmanaged(*Vnode, []u8) = .empty;
        defer {
            var it = firsts.valueIterator();
            while (it.next()) |p| a.free(p.*);
            firsts.deinit(a);
        }
        try self.snapshotDir(&e, self.root, "", &firsts);
        try encodeRec(&e, self.seq, .{ .state = .{ .next_ino = self.next_ino, .last_mtime = clampMtime(self.last_mtime), .last_seq = self.seq } });

        {
            const f = try self.vdir.createFile(self.io, "snapshot.tmp", .{ .truncate = true });
            defer f.close(self.io);
            errdefer self.vdir.deleteFile(self.io, "snapshot.tmp") catch {};
            try f.writePositionalAll(self.io, e.list.items, 0);
        }
        try self.vdir.rename("snapshot.tmp", self.vdir, "snapshot", self.io);
        self.snapshot_len = e.list.items.len;
        try self.journal.setLength(self.io, 0);
        self.journal_len = 0;
    }

    fn snapshotDir(self: *Vfs, e: *Enc, d: *DirNode, prefix: []const u8, firsts: *std.AutoHashMapUnmanaged(*Vnode, []u8)) !void {
        const a = self.allocator;
        var it = d.children.iterator();
        while (it.next()) |kv| {
            const path = if (prefix.len == 0) try a.dupe(u8, kv.key_ptr.*) else try std.fmt.allocPrint(a, "{s}/{s}", .{ prefix, kv.key_ptr.* });
            var keep_path = false;
            defer if (!keep_path) a.free(path);
            switch (kv.value_ptr.*) {
                .dir => |sub| {
                    try encodeRec(e, self.seq, .{ .mkdir = .{ .path = path, .ino = sub.ino } });
                    try self.snapshotDir(e, sub, path, firsts);
                },
                .file => |vn| {
                    if (firsts.get(vn)) |first| {
                        try encodeRec(e, self.seq, .{ .link = .{ .from = first, .to = path } });
                        continue;
                    }
                    const refs = try a.alloc(Ref, vn.exts.items.len);
                    defer a.free(refs);
                    for (vn.exts.items, refs) |x, *r| {
                        const b = self.blocks.get(x.key()).?;
                        r.* = .{ .ext = x, .pack = b.pack, .off = b.off, .kind = b.kind };
                    }
                    try encodeRec(e, self.seq, .{ .put = .{ .path = path, .ino = vn.ino, .mtime = clampMtime(vn.mtime), .kind = vn.kind, .keep = 0, .refs = refs } });
                    try firsts.put(a, vn, path);
                    keep_path = true;
                },
            }
        }
    }

    // ------------------------------------------------------------ recovery

    fn recover(self: *Vfs) !void {
        const a = self.allocator;
        self.replaying = true;
        defer self.replaying = false;
        const ro = self.opts.read_only;
        if (!ro) self.vdir.deleteFile(self.io, "snapshot.tmp") catch {};
        var applied: u64 = 0;

        if (self.vdir.readFileAlloc(self.io, "snapshot", a, .limited(1 << 32))) |bytes| {
            defer a.free(bytes);
            if (self.replayFrames(bytes)) |r| {
                self.snapshot_len = bytes.len;
                applied = r.last_seq;
            } else |err| {
                if (err == error.OutOfMemory) return err;
                self.recovered.snapshot_dropped = true;
                if (!ro) self.vdir.deleteFile(self.io, "snapshot") catch |del_err| switch (del_err) {
                    error.FileNotFound => {},
                    else => log.warn("  [disk-cache] deleting corrupt snapshot failed ({s})\n", .{@errorName(del_err)}),
                };
                try self.resetNamespace();
            }
        } else |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        }

        const jbytes = try self.vdir.readFileAlloc(self.io, "journal", a, .limited(1 << 32));
        defer a.free(jbytes);
        const r = try self.replayFramesLenient(jbytes, applied);
        if (r.valid < jbytes.len) {
            self.recovered.journal_torn_bytes = jbytes.len - r.valid;
            if (!ro) try self.journal.setLength(self.io, r.valid);
        }
        self.journal_len = r.valid;
        self.seq = @max(applied, r.last_seq);
        try self.attachPacks();
        self.seen_end.clearAndFree(a);
    }

    const Replayed = struct { valid: usize, last_seq: u64 };

    /// Applies every frame of a snapshot; any bad frame, or a missing final state record, fails it whole.
    fn replayFrames(self: *Vfs, bytes: []const u8) !Replayed {
        const r = try self.replayFramesLenient(bytes, 0);
        if (r.valid != bytes.len or !r.saw_state) return error.VfsCorrupt;
        return .{ .valid = r.valid, .last_seq = r.last_seq };
    }

    const Lenient = struct { valid: usize, last_seq: u64, saw_state: bool };

    fn replayFramesLenient(self: *Vfs, bytes: []const u8, skip_upto: u64) !Lenient {
        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        var pos: usize = 0;
        var last_seq = skip_upto;
        var saw_state = false;
        while (pos + FRAME_HEAD <= bytes.len) {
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
            if (skip_upto == 0 or d.seq > skip_upto) {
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

    fn resetNamespace(self: *Vfs) !void {
        const a = self.allocator;
        const fresh = try a.create(DirNode);
        fresh.* = .{ .ino = 1 };
        self.removeNode(.{ .dir = self.root }, false);
        self.root = fresh;
        self.blocks.clearAndFree(a);
        var pit = self.packs.valueIterator();
        while (pit.next()) |p| p.dead.deinit(a);
        self.packs.clearAndFree(a);
        self.seen_end.clearAndFree(a);
        self.next_ino = 2;
        self.next_pack = 0;
        self.last_mtime = 0;
        self.logical_total = 0;
        self.snapshot_len = 0;
    }

    /// Opens the pack files the replay named, one at a time, trims what no record references, deletes the rest. No
    /// pack stays open. In read-only mode it records on-disk sizes without mutating or deleting anything.
    fn attachPacks(self: *Vfs) !void {
        const a = self.allocator;
        const ro = self.opts.read_only;
        var pdir = self.vdir.openDir(self.io, "packs", .{ .iterate = true }) catch |err| switch (err) {
            error.FileNotFound => if (ro) return else return err,
            else => return err,
        };
        defer pdir.close(self.io);
        var stray: std.ArrayList(u32) = .empty;
        defer stray.deinit(a);
        var it = pdir.iterate();
        while (try it.next(self.io)) |ent| {
            if (ent.kind != .file or !std.mem.endsWith(u8, ent.name, ".pack")) continue;
            const id = std.fmt.parseInt(u32, ent.name[0 .. ent.name.len - ".pack".len], 10) catch continue;
            const p = self.packs.getPtr(id) orelse {
                if (!ro) try stray.append(a, id);
                continue;
            };
            const f = pdir.openFile(self.io, ent.name, .{ .mode = if (ro) .read_only else .read_write }) catch |err| switch (err) {
                error.FileNotFound => if (ro) continue else return err,
                else => return err,
            };
            defer f.close(self.io);
            const size = try f.length(self.io);
            const refd = self.seen_end.get(id) orelse 0;
            if (!ro and size > refd) {
                self.recovered.pack_tail_bytes += size - refd;
                try f.setLength(self.io, refd);
            }
            p.on_disk = true;
            p.size = if (ro) size else @min(size, refd);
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
            // Never append into a pack shorter on disk than its journaled extents: new blocks would collide with
            // live block offsets in `[size, refd)`.
            const refd = self.seen_end.get(kv.key_ptr.*) orelse 0;
            if (kv.value_ptr.on_disk and kv.value_ptr.size >= refd and (best == null or kv.key_ptr.* > best.?)) best = kv.key_ptr.*;
        }
        if (best) |id| {
            if (self.packs.get(id).?.size < self.opts.pack_limit) self.active = id;
        }
        self.files.writing = self.active;
    }
};
