//! The SSD tier's file operations on the content-addressed layer (`prefix_vfs.zig`) at `<root>/v`.
//! Every call takes an absolute path under the tier root and routes it through the VFS.

const std = @import("std");
const io_util = @import("io_util.zig");
const builtin = @import("builtin");
const mlx = @import("mlx.zig");
const log = @import("log.zig");
const prefix_vfs = @import("prefix_vfs.zig");
const vt = @import("prefix_vfs_tensors.zig");
const safetensors = @import("safetensors.zig");
const disk_writer = @import("kv_disk_writer.zig");
const write_stats = @import("disk_write_stats.zig");

const Allocator = std.mem.Allocator;
const Vfs = prefix_vfs.Vfs;

var delete_failures: std.atomic.Value(u64) = .init(0);

/// Number of VFS `unlink` / `deleteTree` failures (excluding `FileNotFound`).
pub fn deleteFailures() u64 {
    return delete_failures.load(.monotonic);
}

/// Rate-limit failure warnings: log on the first failure, powers of two up to 1024, then every 1024th.
fn shouldWarnFailure(count: u64) bool {
    if (count == 0) return false;
    if (count <= 1024) return (count & (count - 1)) == 0;
    return count % 1024 == 0;
}

fn recordDeleteFailure(op: []const u8, path: []const u8, err: anyerror) void {
    const n = delete_failures.fetchAdd(1, .monotonic) + 1;
    if (shouldWarnFailure(n)) {
        log.warn("  [disk-cache] {s} {s} failed ({s}, failures={d})\n", .{ op, path, @errorName(err), n });
    }
}

/// What the tier reads of a file.
pub const Stat = struct { size: u64, nlink: u64, inode: u64, mtime_ns: i128 };
pub const DirEntry = prefix_vfs.DirEntry;

pub const Fs = struct {
    allocator: Allocator,
    io: std.Io,
    /// The tier root every path lives under. Borrowed from the tier unless `own_root`.
    root: []const u8,
    own_root: bool = false,
    /// A view of another `Fs`'s layer: `close` leaves it open.
    borrowed: bool = false,
    vfs: *Vfs,
    /// Where a synchronous mutation of the layer counts the pack and journal bytes it added (the tier's `stored`).
    stats: ?*write_stats.Stats = null,
    /// The writer's `land_mutex` while it runs: held around a synchronous mutation so its bytes are its own.
    land: ?*std.Io.Mutex = null,

    pub fn open(allocator: Allocator, io: std.Io, root: []const u8) !Fs {
        const vfs = try Vfs.open(allocator, io, root, .{});
        if (builtin.is_test) testing_layers.append(std.heap.page_allocator, .{ .root = root, .vfs = vfs }) catch {};
        return .{ .allocator = allocator, .io = io, .root = root, .vfs = vfs };
    }

    /// `open` on a copy of `root`, for a caller that holds no tier.
    pub fn openCopy(allocator: Allocator, io: std.Io, root: []const u8) !Fs {
        const own = try allocator.dupe(u8, root);
        errdefer allocator.free(own);
        var self = try open(allocator, io, own);
        self.own_root = true;
        return self;
    }

    pub fn close(self: *Fs) void {
        if (self.borrowed) return;
        if (builtin.is_test) {
            for (testing_layers.items, 0..) |l, i| if (l.vfs == self.vfs) {
                _ = testing_layers.swapRemove(i);
                break;
            };
        }
        self.vfs.close();
        if (self.own_root) self.allocator.free(self.root);
        self.own_root = false;
    }

    /// `path` below the root, without its `\x00`; null for a path outside it.
    fn rel(self: *const Fs, path_in: []const u8) ?[]const u8 {
        const path = std.mem.trimEnd(u8, path_in, "\x00");
        if (!std.mem.startsWith(u8, path, self.root)) return null;
        const rest = path[self.root.len..];
        if (rest.len == 0) return rest;
        if (rest[0] != '/') return null;
        return rest[1..];
    }

    // ── queries ──

    pub fn stat(self: *const Fs, path: []const u8) ?Stat {
        const st = self.vfs.stat(self.rel(path) orelse return null) orelse return null;
        if (st.is_dir) return null;
        return .{ .size = st.size, .nlink = st.nlink, .inode = st.ino, .mtime_ns = st.mtime_ns };
    }

    pub fn size(self: *const Fs, path: []const u8) ?u64 {
        return (self.stat(path) orelse return null).size;
    }

    /// The whole file, or null when it is missing or longer than `limit`.
    pub fn readAlloc(self: *const Fs, allocator: Allocator, path: []const u8, limit: usize) ?[]u8 {
        const r = self.rel(path) orelse return null;
        const st = self.vfs.stat(r) orelse return null;
        if (st.is_dir or st.size > limit) return null;
        return self.vfs.readBytes(allocator, r) catch null;
    }

    /// The whole safetensors byte image reconstructed from its tagged VFS blocks (or raw bytes),
    /// or null when missing or longer than `limit`.
    pub fn readSafetensorsAlloc(self: *const Fs, allocator: Allocator, path: []const u8, limit: usize) ?[]u8 {
        const r = self.rel(path) orelse return null;
        const st = self.vfs.stat(r) orelse return null;
        if (st.is_dir or st.size > limit) return null;
        return vt.regenerate(self.vfs, allocator, r) catch self.readAlloc(allocator, path, limit);
    }

    /// Does the file begin with `want`?
    pub fn startsWith(self: *const Fs, path: []const u8, want: []const u8) bool {
        const bytes = self.vfs.readBytes(self.allocator, self.rel(path) orelse return false) catch return false;
        defer self.allocator.free(bytes);
        return std.mem.startsWith(u8, bytes, want);
    }

    /// The names directly inside directory `dir`. The caller frees them with `freeEntries`.
    pub fn list(self: *const Fs, allocator: Allocator, dir: []const u8) ![]DirEntry {
        return self.vfs.iterate(allocator, self.rel(dir) orelse return error.FileNotFound) catch |e| switch (e) {
            error.FileNotFound => return &.{},
            else => return e,
        };
    }

    pub fn freeEntries(allocator: Allocator, entries: []DirEntry) void {
        for (entries) |e| allocator.free(e.name);
        allocator.free(entries);
    }

    // ── namespace ──

    /// Physical bytes before a synchronous mutation of the layer; `counted` ends it.
    fn begin(self: *const Fs) u64 {
        if (self.land) |m| m.lockUncancelable(self.io);
        return self.vfs.physicalBytes();
    }

    /// Counts the bytes the mutation since `before` added under `kind`.
    fn counted(self: *const Fs, before: u64, kind: write_stats.Kind) void {
        const n = self.vfs.physicalBytes() -| before;
        if (self.land) |m| m.unlock(self.io);
        if (self.stats) |st| st.recordStored(kind, n);
    }

    /// Unlinks `path` from the VFS, treating `error.FileNotFound` as already removed.
    /// Surfaces real failures (`AccessDenied`, `VfsBroken`, `IsDir`, `BadPathName`, I/O, etc.).
    pub fn tryDeleteFile(self: *const Fs, path: []const u8) !void {
        const r = self.rel(path) orelse return error.BadPathName;
        const before = self.begin();
        defer self.counted(before, .meta);
        self.vfs.unlink(r) catch |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        };
    }

    /// Unlinks `path` from the VFS. Returns `true` when the file was removed or was already absent
    /// (`error.FileNotFound`), and `false` on real failures (`AccessDenied`, `VfsBroken`, `IsDir`, I/O, etc.).
    pub fn deleteFileChecked(self: *const Fs, path: []const u8) bool {
        self.tryDeleteFile(path) catch |err| {
            recordDeleteFailure("unlink", path, err);
            return false;
        };
        return true;
    }

    pub fn deleteFile(self: *const Fs, path: []const u8) void {
        _ = self.deleteFileChecked(path);
    }

    /// Updates `path`'s mtime in the VFS via a tiny `.touch` journal record (no payload rewrite).
    pub fn touch(self: *const Fs, path: []const u8) void {
        self.touchAt(path, self.vfs.nowNs());
    }

    /// Updates `path`'s mtime in the VFS to an explicit nanosecond timestamp `mtime_ns`.
    pub fn touchAt(self: *const Fs, path: []const u8, mtime_ns: i128) void {
        const r = self.rel(path) orelse return;
        const before = self.begin();
        defer self.counted(before, .meta);
        self.vfs.touch(r, mtime_ns) catch {};
    }

    pub fn hardLink(self: *const Fs, old: []const u8, new: []const u8) !void {
        const old_sub = self.rel(old) orelse return error.BadPathName;
        const new_sub = self.rel(new) orelse return error.BadPathName;
        const before = self.begin();
        defer self.counted(before, .meta);
        return self.vfs.link(old_sub, new_sub);
    }

    /// Removes `dir` and everything below it from the VFS, treating a missing path as already removed.
    /// Surfaces real failures (`AccessDenied`, `VfsBroken`, `InvalidPath`, `BadPathName`, I/O, etc.).
    pub fn tryDeleteTree(self: *const Fs, dir: []const u8) !void {
        const sub = self.rel(dir) orelse return error.BadPathName;
        const before = self.begin();
        defer self.counted(before, .meta);
        self.vfs.deleteTree(sub) catch |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        };
    }

    /// Removes `dir` and everything below it from the VFS. Returns `true` when removed or already absent
    /// (`error.FileNotFound`), and `false` on real failures (`AccessDenied`, `VfsBroken`, `InvalidPath`, I/O, etc.).
    pub fn deleteTreeChecked(self: *const Fs, dir: []const u8) bool {
        self.tryDeleteTree(dir) catch |err| {
            recordDeleteFailure("deleteTree", dir, err);
            return false;
        };
        return true;
    }

    pub fn deleteTree(self: *const Fs, dir: []const u8) void {
        _ = self.deleteTreeChecked(dir);
    }

    pub fn mkdirp(self: *const Fs, dir: []const u8) !void {
        const r = self.rel(dir) orelse return error.BadPathName;
        const before = self.begin();
        defer self.counted(before, .meta);
        return self.vfs.mkdirp(r);
    }

    /// Creates `dir`; `error.PathAlreadyExists` when it exists.
    pub fn mkdirExclusive(self: *const Fs, dir: []const u8) !void {
        const r = self.rel(dir) orelse return error.BadPathName;
        const before = self.begin();
        defer self.counted(before, .meta);
        return self.vfs.mkdirExclusive(r);
    }

    // ── bytes ──

    /// Writes `bytes` at byte `off` of `path` (created; truncated first when `truncate`), then sets its length to
    /// `len`: the token record's in-place append.
    pub fn writeAt(self: *const Fs, path: []const u8, truncate: bool, off: u64, bytes: []const u8, len: u64) !void {
        const r = self.rel(path) orelse return error.BadPathName;
        const before = self.begin();
        defer self.counted(before, .meta);
        if (truncate or self.vfs.stat(r) == null) {
            try self.vfs.writeBytes(r, .meta, &.{});
        }
        try self.vfs.appendBytes(r, off, bytes);
        try self.vfs.setLength(r, len);
    }

    /// Writes `bytes` to `tmp`, then renames it to `final`.
    pub fn writeRenamed(self: *const Fs, tmp: []const u8, final: []const u8, bytes: []const u8) !void {
        const t = self.rel(tmp) orelse return error.BadPathName;
        const f = self.rel(final) orelse return error.BadPathName;
        const before = self.begin();
        defer self.counted(before, .meta);
        try self.vfs.writeBytes(t, .meta, bytes);
        try self.vfs.rename(t, f);
    }

    /// Writes `bytes` over `path` in place, keeping its inode if it exists.
    pub fn writeInPlace(self: *const Fs, path: []const u8, bytes: []const u8, kind: write_stats.Kind) !void {
        const r = self.rel(path) orelse return error.BadPathName;
        const before = self.begin();
        defer self.counted(before, kind);
        try self.vfs.writeBytes(r, kind, bytes);
    }

    // ── tensors ──

    /// Loads a safetensors file directly into Cooler Metal buffers (on Cooler stream) or MLX arrays.
    pub fn loadTensors(self: *const Fs, path: []const u8, s: mlx.mlx_stream) !safetensors.Loaded {
        const r = self.rel(path) orelse return error.MlxError;
        return vt.loadTensors(self.vfs, r, s) catch |e| switch (e) {
            error.OutOfMemory => e,
            else => error.MlxError,
        };
    }

    /// The tensors of the file at `path` (without its `\x00`) read into the bytes `into` names, no array made; its
    /// metadata, in `aa`. A missing, short or unparsable file fails as `loadTensors` fails on it.
    pub fn readTensorsInto(self: *const Fs, path: []const u8, aa: Allocator, into: vt.Sink) ![]const vt.MetaPair {
        return vt.readInto(self.vfs, self.rel(path) orelse return error.MlxError, aa, into);
    }

    /// A planned read of several of the tier's tensor files (`addTensors`), stepped by its caller.
    pub fn reader(self: *const Fs) vt.Reader {
        return vt.Reader.init(self.vfs);
    }

    /// `readTensorsInto` planned on `r` and read by its steps: here only the file's header is read.
    pub fn addTensors(self: *const Fs, r: *vt.Reader, path: []const u8, aa: Allocator, into: vt.Sink) ![]const vt.MetaPair {
        return r.add(self.rel(path) orelse return error.MlxError, aa, into);
    }

    /// Writes a tensor file in place on the calling thread. Returns its size. `maps` is empty or parallel to `tensors`.
    pub fn saveTensorsNow(self: *const Fs, path: []const u8, tensors: []const vt.Tensor, meta: []const vt.MetaPair, maps: []const ?vt.RowMap, kind: write_stats.Kind, s: mlx.mlx_stream) !u64 {
        const r = self.rel(path) orelse return error.BadPathName;
        const t = try vt.stageTensors(self.vfs, r, .replace, tensors, meta, maps, kind, s);
        const before = self.begin();
        defer self.counted(before, kind);
        return (try self.vfs.publish(t)).size;
    }

    /// Writes an already-serialized safetensors byte image in place on the calling thread as tagged VFS blocks.
    pub fn saveSafetensorsBytesNow(self: *const Fs, path: []const u8, bytes: []const u8, kind: write_stats.Kind) !u64 {
        const r = self.rel(path) orelse return error.BadPathName;
        const t = try vt.stageSafetensorsBytes(self.vfs, r, .replace, bytes, kind);
        const before = self.begin();
        defer self.counted(before, kind);
        return (try self.vfs.publish(t)).size;
    }

    /// Stages a tensor file behind the writer's queue; it lands as a replace. A file past the writer's part size goes
    /// as parts of one ticket, each waiting for room, and only the last publishes; the caller writes no block. Takes
    /// `path`. `maps` is empty or parallel to `tensors`.
    pub fn stageTensors(self: *const Fs, w: *disk_writer.Writer, path: []u8, tensors: []const vt.Tensor, meta: []const vt.MetaPair, maps: []const ?vt.RowMap, kind: write_stats.Kind, s: mlx.mlx_stream) !u64 {
        var path_owned: ?[]u8 = path;
        defer if (path_owned) |p| self.allocator.free(p);
        const r = self.rel(path) orelse return error.BadPathName;
        // The readback stays here (arrays are inference-thread-owned); the writer gets parts of bytes.
        var parts = try vt.Parts.init(self.allocator, tensors, meta, maps, s);
        defer parts.deinit();
        return self.stageParts(w, r, &path_owned, &parts, kind);
    }

    /// Stages an already-serialized safetensors byte image behind the writer's queue as tagged VFS blocks without
    /// touching MLX/Metal arrays. Takes `path`.
    pub fn stageSafetensorsBytes(self: *const Fs, w: *disk_writer.Writer, path: []u8, bytes: []const u8, kind: write_stats.Kind) !u64 {
        var path_owned: ?[]u8 = path;
        defer if (path_owned) |p| self.allocator.free(p);
        const r = self.rel(path) orelse return error.BadPathName;
        var parts = try vt.Parts.initFromBytes(self.allocator, bytes);
        defer parts.deinit();
        return self.stageParts(w, r, &path_owned, &parts, kind);
    }

    fn stageParts(self: *const Fs, w: *disk_writer.Writer, r: []const u8, path_owned: *?[]u8, parts: *vt.Parts, kind: write_stats.Kind) !u64 {
        const path = path_owned.*.?;
        const part_max = w.partBytes();
        var ticket: ?u64 = null;
        errdefer if (ticket) |t| {
            if (!w.fenceTicket(t)) self.vfs.abortTicket(t);
        };
        while (!parts.done()) {
            const n = parts.nextLen(part_max);
            w.waitForRoom(@intCast(n));
            const payload = try parts.take(part_max, kind);
            const first = ticket == null;
            if (ticket) |t| {
                if (try self.vfs.holdPart(t, payload) == 0 and n > 0) return error.WriteTicketAborted;
            } else {
                ticket = (try self.vfs.hold(r, .replace, payload)).id;
            }
            const last = parts.done();
            const part: disk_writer.Part = if (first and last) .whole else if (first) .first else if (last) .last else .middle;
            const op_path = if (last) path else try self.allocator.dupe(u8, path);
            if (last) path_owned.* = null;
            w.submitOpPart(op_path, self.sink(), .{ .ticket = ticket.?, .host_bytes = n, .logical_bytes = n }, part, kind);
        }
        return parts.size;
    }

    /// Stages a small byte file (`meta.json`) behind the writer's queue as one op. Takes `path` and `bytes`, also on
    /// an error.
    pub fn stageBytes(self: *const Fs, w: *disk_writer.Writer, path: []u8, bytes: []u8, kind: write_stats.Kind) !void {
        const a = self.allocator;
        var path_owned: ?[]u8 = path;
        defer if (path_owned) |p| a.free(p);
        const payload = blk: {
            defer a.free(bytes);
            break :blk try ownedBytes(a, bytes, kind);
        };
        const t = try self.vfs.hold(self.rel(path) orelse {
            payload.deinit(a);
            return error.BadPathName;
        }, .replace, payload);
        path_owned = null;
        w.submitOp(path, self.sink(), .{ .ticket = t.id, .host_bytes = t.size, .logical_bytes = t.size }, kind);
    }

    fn sink(self: *const Fs) disk_writer.OpSink {
        return .{ .ctx = self.vfs, .hashBlocks = Vfs.opHashBlocks, .appendBlocks = Vfs.opAppendBlocks, .fillBlocks = Vfs.opFillBlocks, .journalRecord = Vfs.opJournalRecord, .publish = Vfs.opPublish, .abort = Vfs.opAbort };
    }

    // ── accounting ──

    /// Gives the volume back the layer's dead bytes.
    pub fn reclaim(self: *const Fs) void {
        _ = self.vfs.reclaim();
    }

    /// The bytes the tier's files hold on the volume: the layer's packs, journal and snapshot, less the snapshot's state
    /// record an empty layer keeps (`prefix_vfs.state_record_bytes`).
    pub fn heldBytes(self: *const Fs) u64 {
        return self.vfs.bytesBeyondEmpty();
    }

    /// The bytes the tier's live files hold on the volume: `heldBytes` less what deleted files left unpunched.
    pub fn liveBytes(self: *const Fs) u64 {
        return self.vfs.liveBytesBeyondEmpty();
    }

    /// Folds the layer's journal into its snapshot, so the records of what was deleted stop holding the volume.
    pub fn compact(self: *const Fs) void {
        self.vfs.compact() catch |err| log.warn("  [prefix-vfs] compacting the journal failed: {s}\n", .{@errorName(err)});
    }
};

fn ownedBytes(a: Allocator, bytes: []const u8, kind: write_stats.Kind) !prefix_vfs.OwnedPayload {
    const views = try prefix_vfs.byteSegments(a, bytes);
    defer a.free(views);
    const segs = try a.alloc(prefix_vfs.Segment, views.len);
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

pub fn statFile(io: std.Io, abs_path: []const u8) ?std.Io.File.Stat {
    if (abs_path.len == 0 or !std.fs.path.isAbsolute(abs_path)) return null;
    const f = std.Io.Dir.openFileAbsolute(io, abs_path, .{}) catch return null;
    defer f.close(io);
    return f.stat(io) catch null;
}

pub fn readFileAlloc(allocator: Allocator, io: std.Io, abs_path: []const u8, limit: usize) ?[]u8 {
    if (abs_path.len == 0 or !std.fs.path.isAbsolute(abs_path)) return null;
    const f = std.Io.Dir.openFileAbsolute(io, abs_path, .{}) catch return null;
    defer f.close(io);
    var rb: [8192]u8 = undefined;
    var rs = f.reader(io, &rb);
    return rs.interface.allocRemaining(allocator, .limited(limit)) catch null;
}

comptime {
    // The token record is written as its in-memory bytes.
    std.debug.assert(builtin.cpu.arch.endian() == .little);
}

// ── Test helpers: a tier's files by absolute path, on its CAS layer ──

const Layer = struct { root: []const u8, vfs: *Vfs };
/// Test builds: every open layer, so a test reads a live tier's files through the layer that holds them.
var testing_layers: std.ArrayList(Layer) = .empty;

/// The files of the tier root holding `path` (`<root>/e<id>/...`, or `path` itself when it names no entry): the live
/// tier's layer, or one opened for the call. `close` it.
pub fn testFiles(io: std.Io, path: []const u8) !Fs {
    for (testing_layers.items) |l| {
        if (std.mem.startsWith(u8, path, l.root) and (path.len == l.root.len or path[l.root.len] == '/'))
            return .{ .allocator = std.testing.allocator, .io = io, .root = l.root, .vfs = l.vfs, .borrowed = true };
    }
    const root = entryRoot(path);
    try io_util.makeDirPath(io, root);
    return Fs.openCopy(std.testing.allocator, io, root);
}

/// `path` cut before its `/e<digits>` component.
fn entryRoot(path: []const u8) []const u8 {
    var end = path.len;
    while (std.mem.lastIndexOfScalar(u8, path[0..end], '/')) |slash| : (end = slash) {
        const comp = path[slash + 1 .. end];
        if (comp.len < 2 or comp[0] != 'e') continue;
        for (comp[1..]) |c| {
            if (!std.ascii.isDigit(c)) break;
        } else return path[0..slash];
    }
    return path;
}

pub fn testStat(io: std.Io, path: []const u8) ?Stat {
    var f = testFiles(io, path) catch return null;
    defer f.close();
    return f.stat(path);
}

pub fn testSize(io: std.Io, path: []const u8) ?u64 {
    return (testStat(io, path) orelse return null).size;
}

/// The file's bytes: a tensor file of the layer is regenerated from its blocks.
pub fn testRead(io: std.Io, path: []const u8, limit: usize) ?[]u8 {
    var f = testFiles(io, path) catch return null;
    defer f.close();
    if (!std.mem.endsWith(u8, path, ".safetensors")) return f.readAlloc(std.testing.allocator, path, limit);
    const r = f.rel(path) orelse return null;
    const st = f.vfs.stat(r) orelse return null;
    if (st.is_dir or st.size > limit) return null;
    // A file a test wrote as plain bytes is its own image.
    return vt.regenerate(f.vfs, std.testing.allocator, r) catch f.readAlloc(std.testing.allocator, path, limit);
}

/// Writes `bytes` as the whole of `path`, creating its directory.
pub fn testWrite(io: std.Io, path: []const u8, bytes: []const u8) !void {
    var f = try testFiles(io, path);
    defer f.close();
    try f.mkdirp(std.fs.path.dirname(path).?);
    try f.writeInPlace(path, bytes, .meta);
}

pub fn testDelete(io: std.Io, path: []const u8) void {
    var f = testFiles(io, path) catch return;
    defer f.close();
    f.deleteFile(path);
}

pub fn testMkdir(io: std.Io, path: []const u8) !void {
    var f = try testFiles(io, path);
    defer f.close();
    try f.mkdirp(path);
}

/// Flips one byte inside the first tensor block of file `path` on the content-addressed layer: rot that only the
/// block's hash can tell.
pub fn testFlipTensorByte(fs: *const Fs, path: []const u8) !void {
    const pf = try fs.vfs.pinFile(fs.allocator, fs.rel(path) orelse return error.FileNotFound);
    defer fs.vfs.unpinFile(fs.allocator, pf, &.{});
    for (pf.placed) |pl| {
        if (pl.tensor == prefix_vfs.UNTAGGED) continue;
        return fs.vfs.testFlipPlacedByte(pl);
    }
    return error.FileNotFound;
}

/// Clears cached block-verification bits on the layer so subsequent reads verify block hashes as on a fresh open.
pub fn testClearVerified(fs: *const Fs) void {
    fs.vfs.testClearVerified();
}

/// Flips one byte inside the last multi-byte tensor block of file `path` on the content-addressed layer (skipping
/// 1-byte absent-slot placeholders that `PointSink` passes over), so a stepped read hits bit-rot on a real read.
pub fn testFlipLastTensorByte(fs: *const Fs, path: []const u8) !void {
    const pf = try fs.vfs.pinFile(fs.allocator, fs.rel(path) orelse return error.FileNotFound);
    defer fs.vfs.unpinFile(fs.allocator, pf, &.{});
    var i = pf.placed.len;
    while (i > 0) {
        i -= 1;
        if (pf.placed[i].tensor == prefix_vfs.UNTAGGED or pf.placed[i].len <= 1) continue;
        return fs.vfs.testFlipPlacedByte(pf.placed[i]);
    }
    return error.FileNotFound;
}

fn joined(buf: []u8, base: []const u8, sub: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "{s}/{s}", .{ base, sub }) catch @panic("test path too long");
}

pub fn testStatAt(io: std.Io, base: []const u8, sub: []const u8) ?Stat {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    return testStat(io, joined(&buf, base, sub));
}

pub fn testReadAt(io: std.Io, base: []const u8, sub: []const u8, limit: usize) ?[]u8 {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    return testRead(io, joined(&buf, base, sub), limit);
}

pub fn testWriteAt(io: std.Io, base: []const u8, sub: []const u8, bytes: []const u8) !void {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    return testWrite(io, joined(&buf, base, sub), bytes);
}

pub fn testDeleteAt(io: std.Io, base: []const u8, sub: []const u8) void {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    testDelete(io, joined(&buf, base, sub));
}

pub fn testDeleteTreeAt(io: std.Io, base: []const u8, sub: []const u8) void {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = joined(&buf, base, sub);
    var f = testFiles(io, path) catch return;
    defer f.close();
    f.deleteTree(path);
}

pub fn testMkdirAt(io: std.Io, base: []const u8, sub: []const u8) !void {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    return testMkdir(io, joined(&buf, base, sub));
}

/// The names inside directory `dir`; free with `Fs.freeEntries(std.testing.allocator, ...)`.
pub fn testList(io: std.Io, dir: []const u8) ![]DirEntry {
    var f = try testFiles(io, dir);
    defer f.close();
    return f.list(std.testing.allocator, dir);
}

// ── Tests ──

const testing = std.testing;

test "kv_disk_fs: a tensor file reads into the bytes its reader names on the layer, from a file and from its bytes, its metadata seen first and a tensor passed over left unread" {
    try mlx.requireGpu();
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    var cas = try Fs.open(testing.allocator, io, root);
    defer cas.close();
    var dir_buf: [600]u8 = undefined;
    try cas.mkdirp(try std.fmt.bufPrint(&dir_buf, "{s}/e1", .{root}));
    var a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_arange(&a, 0, 12, 1, .float32, s));
    var a2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a2);
    try mlx.check(mlx.mlx_reshape(&a2, a, &[_]c_int{ 4, 3 }, 2, s));
    var b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.mlx_arange(&b, 0, 5, 1, .uint32, s));
    try mlx.check(mlx.mlx_array_eval(a2));
    try mlx.check(mlx.mlx_array_eval(b));
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/e1/s0000012.safetensors", .{root});
    defer testing.allocator.free(path);
    _ = try cas.saveTensorsNow(path, &.{ .{ .key = "a", .arr = a2 }, .{ .key = "b", .arr = b } }, &.{.{ .key = "layers", .value = "2" }}, &.{}, .ssm, s);
    const image = testRead(io, path, 1 << 20).?;
    defer testing.allocator.free(image);
    var plain_tmp = std.testing.tmpDir(.{});
    defer plain_tmp.cleanup();
    var plain_buf: [512]u8 = undefined;
    const plain_root = plain_buf[0..try plain_tmp.dir.realPath(io, &plain_buf)];
    const plain_path = try std.fmt.allocPrint(testing.allocator, "{s}/s0000012.safetensors", .{plain_root});
    defer testing.allocator.free(plain_path);
    {
        const f = try std.Io.Dir.createFileAbsolute(io, plain_path, .{});
        defer f.close(io);
        try f.writePositionalAll(io, image, 0);
    }
    const Into = struct {
        out: [12]f32 = @splat(-1),
        /// The metadata lives only for the read: its `layers` value is kept as read.
        layers: ?u8 = null,
        named_before_meta: bool = false,

        fn meta(ctx: *anyopaque, pairs: []const vt.MetaPair) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            for (pairs) |p| if (std.mem.eql(u8, p.key, "layers") and p.value.len == 1) {
                self.layers = p.value[0];
            };
        }

        fn dest(ctx: *anyopaque, t: vt.Named) anyerror!?[]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.layers == null) self.named_before_meta = true;
            if (!std.mem.eql(u8, t.key, "a")) return null;
            try testing.expectEqual(mlx.mlx_dtype.float32, t.dtype);
            try testing.expectEqualSlices(c_int, &.{ 4, 3 }, t.shape);
            return std.mem.sliceAsBytes(&self.out);
        }
    };
    var want: [12]f32 = undefined;
    for (&want, 0..) |*x, i| x.* = @floatFromInt(i);
    for (0..3) |how| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        var into: Into = .{};
        const sink: vt.Sink = .{ .ctx = &into, .dest = Into.dest, .meta = Into.meta };
        _ = switch (how) {
            0 => try cas.readTensorsInto(path, arena.allocator(), sink),
            1 => try safetensors.readFileInto(io, plain_path, arena.allocator(), sink),
            else => try vt.readBytesInto(image, arena.allocator(), sink),
        };
        try testing.expect(!into.named_before_meta);
        try testing.expectEqual(@as(?u8, '2'), into.layers);
        try testing.expectEqualSlices(f32, &want, &into.out);
    }
}

test "kv_disk_fs: a file larger than half the writer's permit goes to the writer in parts, the caller appending nothing" {
    try mlx.requireGpu();
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    var fs = try Fs.open(testing.allocator, io, root);
    defer fs.close();
    var w = disk_writer.Writer.init(testing.allocator, io);
    // Parts of 256 KiB: the 400 KB file is two, and both fit the permit while the writer is held.
    w.permit_bytes = 512 * 1024;
    try w.start();
    defer w.deinit();
    var dir_buf: [600]u8 = undefined;
    try fs.mkdirp(try std.fmt.bufPrint(&dir_buf, "{s}/e1", .{root}));

    var arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(arr);
    try mlx.check(mlx.mlx_arange(&arr, 0, 100_000, 1, .float32, s));
    try mlx.check(mlx.mlx_array_eval(arr));
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/e1/s0000128.safetensors", .{root});
    var probe_buf: [600]u8 = undefined;
    const probe = try std.fmt.bufPrint(&probe_buf, "{s}", .{path});

    w.setPaused(true);
    const phys0 = fs.vfs.physicalBytes();
    const n = try fs.stageTensors(&w, path, &.{.{ .key = "a", .arr = arr }}, &.{}, &.{}, .ssm, s);
    try testing.expectEqual(phys0, fs.vfs.physicalBytes());
    try testing.expect(fs.stat(probe) == null);
    try testing.expect(w.isPending(probe));
    w.setPaused(false);
    w.drain();
    try testing.expect(w.peakBytes() <= 512 * 1024);
    try testing.expectEqual(n, fs.size(probe).?);
    const image = testRead(io, probe, 1 << 20).?;
    defer testing.allocator.free(image);
    const data: [*]const u8 = @ptrCast(mlx.mlx_array_data_float32(arr).?);
    try testing.expectEqualSlices(u8, data[0 .. 100_000 * 4], image[image.len - 100_000 * 4 ..]);
}

test "kv_disk_fs: while the writer hashes or writes a file's blocks, the inference thread reads and writes the layer without waiting" {
    try landsBesideInference(.hash);
    try landsBesideInference(.pack_write);
}

/// The writer held at step `at` of landing a staged file while another thread reads `tokens.bin` and appends to it
/// synchronously, as the inference thread does in a persist.
fn landsBesideInference(at: @FieldType(prefix_vfs.Gate, "at")) !void {
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    var fs = try Fs.open(testing.allocator, io, root);
    defer fs.close();
    var w = disk_writer.Writer.init(testing.allocator, io);
    try w.start();
    defer w.deinit();
    fs.land = &w.land_mutex;
    var dir_buf: [600]u8 = undefined;
    try fs.mkdirp(try std.fmt.bufPrint(&dir_buf, "{s}/e1", .{root}));
    var tok_buf: [600]u8 = undefined;
    const tokens = try std.fmt.bufPrint(&tok_buf, "{s}/e1/tokens.bin", .{root});
    try fs.writeAt(tokens, true, 0, "abcd", 4);

    var gate: prefix_vfs.Gate = .{ .at = at };
    fs.vfs.gate = &gate;
    const chunk = try std.fmt.allocPrint(testing.allocator, "{s}/e1/c000000.safetensors", .{root});
    const bytes = try testing.allocator.alloc(u8, 1 << 20);
    for (bytes, 0..) |*b, i| b.* = @truncate((i *% 2654435761) >> 7);
    var want: [1 << 10]u8 = undefined;
    @memcpy(&want, bytes[0..want.len]);
    try fs.stageBytes(&w, chunk, bytes, .kv);
    var waited: usize = 0;
    while (!gate.entered.load(.acquire) and waited < 5000) : (waited += 1) std.Io.sleep(io, .fromMilliseconds(1), .real) catch {};
    try testing.expect(gate.entered.load(.acquire));

    // The inference thread's side: a read and a synchronous `tokens.bin` append while the writer is mid-append.
    const Inference = struct {
        read: std.atomic.Value(bool) = .init(false),
        wrote: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This(), f: *const Fs, path: []const u8) void {
            if (f.readAlloc(testing.allocator, path, 64)) |got| testing.allocator.free(got);
            self.read.store(true, .release);
            f.writeAt(path, false, 4, "efgh", 8) catch {};
            self.wrote.store(true, .release);
        }
    };
    var inf: Inference = .{};
    const t = try std.Thread.spawn(.{}, Inference.run, .{ &inf, &fs, tokens });
    waited = 0;
    while (!inf.wrote.load(.acquire) and waited < 2000) : (waited += 1) std.Io.sleep(io, .fromMilliseconds(1), .real) catch {};
    const read_free = inf.read.load(.acquire);
    const write_free = inf.wrote.load(.acquire);
    gate.open.store(true, .release);
    t.join();
    w.drain();
    try testing.expect(read_free);
    try testing.expect(write_free);

    const record = fs.readAlloc(testing.allocator, tokens, 64).?;
    defer testing.allocator.free(record);
    try testing.expectEqualStrings("abcdefgh", record);
    var chunk_buf: [600]u8 = undefined;
    const landed = fs.readAlloc(testing.allocator, try std.fmt.bufPrint(&chunk_buf, "{s}/e1/c000000.safetensors", .{root}), 2 << 20).?;
    defer testing.allocator.free(landed);
    try testing.expectEqual(@as(usize, 1 << 20), landed.len);
    try testing.expectEqualSlices(u8, &want, landed[0..want.len]);
}

test "kv_disk_fs: multi-part stageSafetensorsBytes fails with WriteTicketAborted when holdPart returns 0 after part 1" {
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    var fs = try Fs.open(testing.allocator, io, root);
    defer fs.close();
    var w = disk_writer.Writer.init(testing.allocator, io);
    // partBytes() is half of permit_bytes (128 KiB), so a 256 KiB tensor splits into multiple parts.
    w.permit_bytes = 256 * 1024;
    try w.start();
    defer w.deinit();
    var dir_buf: [600]u8 = undefined;
    try fs.mkdirp(try std.fmt.bufPrint(&dir_buf, "{s}/e1", .{root}));

    const hdr = "{\"a\":{\"dtype\":\"U8\",\"shape\":[262144],\"data_offsets\":[0,262144]}}";
    const image = try testing.allocator.alloc(u8, 8 + hdr.len + 262_144);
    defer testing.allocator.free(image);
    std.mem.writeInt(u64, image[0..8], hdr.len, .little);
    @memcpy(image[8..][0..hdr.len], hdr);
    @memset(image[8 + hdr.len ..], 0x5a);

    const path = try std.fmt.allocPrint(testing.allocator, "{s}/e1/s0000128.safetensors", .{root});
    var probe_buf: [600]u8 = undefined;
    const probe = try std.fmt.bufPrint(&probe_buf, "{s}", .{path});

    // Inject submit failure on part 1 so its ticket is aborted before part 2 calls Vfs.holdPart.
    w.injectFailure("s0000128.safetensors", .submit);
    defer w.injectFailure(null, .submit);
    try testing.expectError(error.WriteTicketAborted, fs.stageSafetensorsBytes(&w, path, image, .ssm));
    w.drain();
    try testing.expect(fs.stat(probe) == null);
    try testing.expect(!w.isPending(probe));
}

test "kv_disk_fs: tryDeleteFile/tryDeleteTree and checked helpers surface real failures while treating FileNotFound as removed" {
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];

    const e1_dir = try std.fmt.allocPrint(testing.allocator, "{s}/e1", .{root});
    defer testing.allocator.free(e1_dir);
    const f1 = try std.fmt.allocPrint(testing.allocator, "{s}/e1/a.bin", .{root});
    defer testing.allocator.free(f1);
    const f2 = try std.fmt.allocPrint(testing.allocator, "{s}/e1/b.bin", .{root});
    defer testing.allocator.free(f2);
    const missing = try std.fmt.allocPrint(testing.allocator, "{s}/e1/missing.bin", .{root});
    defer testing.allocator.free(missing);
    const missing_dir = try std.fmt.allocPrint(testing.allocator, "{s}/e999", .{root});
    defer testing.allocator.free(missing_dir);
    const outside = "/tmp/outside-kv-disk-fs-root/file.bin";

    {
        var fs = try Fs.open(testing.allocator, io, root);
        defer fs.close();
        try fs.mkdirp(e1_dir);
        try fs.writeInPlace(f1, "hello", .meta);
        try fs.writeInPlace(f2, "world", .meta);

        // Missing file / dir -> FileNotFound treated as already removed, zero failure increments.
        const fails0 = deleteFailures();
        try fs.tryDeleteFile(missing);
        try testing.expect(fs.deleteFileChecked(missing));
        try fs.tryDeleteTree(missing_dir);
        try testing.expect(fs.deleteTreeChecked(missing_dir));
        try testing.expectEqual(fails0, deleteFailures());

        // Real errors: IsDir on tryDeleteFile, BadPathName outside root, OutOfMemory via fail_apply_once.
        try testing.expectError(error.IsDir, fs.tryDeleteFile(e1_dir));
        try testing.expect(!fs.deleteFileChecked(e1_dir));
        try testing.expectError(error.BadPathName, fs.tryDeleteFile(outside));
        try testing.expect(!fs.deleteFileChecked(outside));
        try testing.expectError(error.BadPathName, fs.tryDeleteTree(outside));
        try testing.expect(!fs.deleteTreeChecked(outside));
        try testing.expectEqual(fails0 + 3, deleteFailures());

        fs.vfs.fail_apply_once = true;
        try testing.expectError(error.OutOfMemory, fs.tryDeleteFile(f1));
        try testing.expect(fs.stat(f1) != null);
        fs.vfs.fail_apply_once = true;
        try testing.expect(!fs.deleteFileChecked(f1));
        try testing.expect(fs.stat(f1) != null);
        fs.vfs.fail_apply_once = true;
        try testing.expect(!fs.deleteTreeChecked(e1_dir));
        try testing.expect(fs.stat(f1) != null);

        // Normal file unlink succeeds.
        try fs.tryDeleteFile(f1);
        try testing.expect(fs.stat(f1) == null);
    }

    // Unwritable VFS directory (chmod 0o500) opened read-only -> AccessDenied on existing file/tree,
    // while already-missing paths still report removed.
    const v_dir = try std.fmt.allocPrint(testing.allocator, "{s}/v", .{root});
    defer testing.allocator.free(v_dir);
    var v_z_buf: [std.fs.max_path_bytes + 1]u8 = undefined;
    @memcpy(v_z_buf[0..v_dir.len], v_dir);
    v_z_buf[v_dir.len] = 0;
    const v_z: [*:0]const u8 = @ptrCast(&v_z_buf);
    try testing.expectEqual(@as(c_int, 0), std.c.chmod(v_z, 0o500));
    defer _ = std.c.chmod(v_z, 0o700);

    {
        const ro_vfs = try Vfs.open(testing.allocator, io, root, .{ .read_only = true });
        var ro_fs: Fs = .{ .allocator = testing.allocator, .io = io, .root = root, .vfs = ro_vfs };
        defer ro_fs.close();

        const fails_ro = deleteFailures();
        try testing.expectError(error.AccessDenied, ro_fs.tryDeleteFile(f2));
        try testing.expect(!ro_fs.deleteFileChecked(f2));
        try testing.expectError(error.AccessDenied, ro_fs.tryDeleteTree(e1_dir));
        try testing.expect(!ro_fs.deleteTreeChecked(e1_dir));
        try testing.expectEqual(fails_ro + 2, deleteFailures());
        try testing.expect(ro_fs.stat(f2) != null);

        // Already-missing paths still return success/true on read-only VFS.
        try ro_fs.tryDeleteFile(missing);
        try testing.expect(ro_fs.deleteFileChecked(missing));
        try ro_fs.tryDeleteTree(missing_dir);
        try testing.expect(ro_fs.deleteTreeChecked(missing_dir));
        try testing.expectEqual(fails_ro + 2, deleteFailures());
    }

    // Restore permissions and confirm normal deleteTree succeeds.
    try testing.expectEqual(@as(c_int, 0), std.c.chmod(v_z, 0o700));
    {
        var fs2 = try Fs.open(testing.allocator, io, root);
        defer fs2.close();
        try testing.expect(fs2.stat(f2) != null);
        try testing.expect(fs2.deleteTreeChecked(e1_dir));
        try testing.expect(fs2.stat(f2) == null);
    }
}

test "R2D-02: saveTensorsNow and saveSafetensorsBytesNow replace inode without mutating hard-linked sibling" {
    try mlx.requireGpu();
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    var fs = try Fs.open(testing.allocator, io, root);
    defer fs.close();

    var d1_buf: [600]u8 = undefined;
    var d2_buf: [600]u8 = undefined;
    try fs.mkdirp(try std.fmt.bufPrint(&d1_buf, "{s}/e1", .{root}));
    try fs.mkdirp(try std.fmt.bufPrint(&d2_buf, "{s}/e2", .{root}));
    const p1 = try std.fmt.allocPrint(testing.allocator, "{s}/e1/qsa.safetensors", .{root});
    defer testing.allocator.free(p1);
    const p2 = try std.fmt.allocPrint(testing.allocator, "{s}/e2/qsa.safetensors", .{root});
    defer testing.allocator.free(p2);

    var a1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a1);
    try mlx.check(mlx.mlx_arange(&a1, 0, 8, 1, .float32, s));
    try mlx.check(mlx.mlx_array_eval(a1));

    var a2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a2);
    try mlx.check(mlx.mlx_arange(&a2, 100, 116, 1, .float32, s));
    try mlx.check(mlx.mlx_array_eval(a2));

    const sz1 = try fs.saveTensorsNow(p1, &.{.{ .key = "t", .arr = a1 }}, &.{}, &.{}, .qsa, s);
    try fs.hardLink(p1, p2);
    const ino1 = fs.stat(p2).?.inode;
    const img1 = fs.readSafetensorsAlloc(testing.allocator, p2, 1 << 20).?;
    defer testing.allocator.free(img1);

    // saveTensorsNow on donor p1 must allocate a fresh inode and leave hard-linked p2 untouched.
    const sz2 = try fs.saveTensorsNow(p1, &.{.{ .key = "t", .arr = a2 }}, &.{}, &.{}, .qsa, s);
    try testing.expect(sz2 > sz1);
    try testing.expectEqual(ino1, fs.stat(p2).?.inode);
    try testing.expect(fs.stat(p1).?.inode != ino1);
    try testing.expectEqual(sz1, fs.size(p2).?);
    const img2_after_tensors = fs.readSafetensorsAlloc(testing.allocator, p2, 1 << 20).?;
    defer testing.allocator.free(img2_after_tensors);
    try testing.expectEqualSlices(u8, img1, img2_after_tensors);

    // Same invariant for saveSafetensorsBytesNow.
    const p3 = try std.fmt.allocPrint(testing.allocator, "{s}/e2/qsa2.safetensors", .{root});
    defer testing.allocator.free(p3);
    try fs.hardLink(p1, p3);
    const ino_p1_v2 = fs.stat(p3).?.inode;
    _ = try fs.saveSafetensorsBytesNow(p1, img1, .qsa);
    try testing.expectEqual(ino_p1_v2, fs.stat(p3).?.inode);
    try testing.expect(fs.stat(p1).?.inode != ino_p1_v2);
    try testing.expectEqual(sz2, fs.size(p3).?);
}
