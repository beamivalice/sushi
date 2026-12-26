//! SSD page store: the spill tier of KV offload, living in `<dir>/kvp/`.
//!
//! One *delta* file per live request slot is append-only and sequential (`live_r<slot>_g<gen>.kvp`, or
//! PID+instance-scoped `live_r<slot>_g<gen>_p<pid>_i<inst>.kvp` when `Options.live_instance_id != 0`): sealed pages
//! are written once, coalesced to at most `ssd_io_governor.max_pwrite_bytes` per `pwritev`, only while the governor
//! says no P0/expert read is in flight. A request restored from a cached prefix reads that prefix straight from the
//! immutable sealed *base* (`e<id>.kvp`) and appends only new pages to its own delta: no page is ever copied.
//! Committing a request promotes its delta by `rename()` (same directory, same volume) to `e<id>.kvp` plus a page
//! index `e<id>.kvi`: zero bytes copied.
//!
//! Layout. Every file's pages sit at `header_bytes + file_page * page_bytes` (4 KiB-aligned), so `F_NOCACHE` reads and
//! writes stay aligned. A `(layer, page_id)` maps to a file page through the index (`layers * max_pages` u32, `0` =
//! absent), because a delta interleaves layers in seal order. Truncation (rollback, `#640` rewind) is logical: it
//! clears index entries; the dead pages are never re-referenced and only cost disk until the file is retired.
//!   .kvp = header[4096] | pages... | footer[32]   (header + footer magic, version, page_bytes, length, CRC32C)
//!   .kvi = header[64] | index | page_crc[file_pages] | crc32c
//! The footer binds the index (`kvi_crc`), so a mismatched pair fails to open.
//!
//! Hardening. Every descriptor opens with `F_NOCACHE=1` and `F_RDAHEAD=0` (pages must not double-cache in the UBC,
//! invisible to the D97 ledger). Every open, create, rename and delete under `kvp/` goes through a directory
//! descriptor with `O_NOFOLLOW` (`kvp/` itself too), so a planted symlink is refused, never followed.
//! MLX-free and arch-free.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const io_util = @import("../io_util.zig");
const governor_mod = @import("../ssd_io_governor.zig");
const timeline = @import("../timeline_trace.zig");
const types = @import("types.zig");
const expectError = @import("../test_expect.zig").expectError;

const c = std.c;

pub const header_bytes: u64 = 4096;
const footer_bytes: usize = 32;
const kvi_header_bytes: usize = 64;
pub const format_version: u32 = 1;
const kvp_magic = "SKVPAGE1".*;
const foot_magic = "SKVPFOOT".*;
const kvi_magic = "SKVIDX01".*;
pub const max_chain_depth: u32 = 8;
pub const sub_dir_name = "kvp";

pub const Error = types.StoreError;

pub const Options = struct {
    page_bytes: u32 = 16384,
    /// Offloaded layers the index covers.
    layers: u32,
    /// Largest `page_id + 1` per layer.
    max_pages: u32,
    /// The arbiter flushes yield to; null means the process-wide one.
    gov: ?*governor_mod.Governor = null,
    /// Check each page's CRC32C on read (tests and `--paranoid`; ~1 GB/s of CRC otherwise sits on the miss path).
    verify_reads: bool = false,
    /// Non-zero scopes live delta files as `live_r<slot>_g<gen>_p<pid>_i<id>.kvp` so multiple
    /// resident models (`--max-resident-models > 1`), concurrent processes, and crash-stranded
    /// legacy `live_r<slot>_g<gen>.kvp` files in a shared `kvp/` directory never collide on
    /// `O_CREAT | O_EXCL`. `0` keeps bare `live_r<slot>_g<gen>.kvp` for direct `Store` callers.
    live_instance_id: u64 = 0,
};

/// Returns a process-unique non-zero instance tag for namespaced live delta files.
pub fn nextLiveInstanceId() u64 {
    const counter = types.next_live_instance_id_cell.get();
    const id = counter.fetchAdd(1, .monotonic);
    return if (id == 0) counter.fetchAdd(1, .monotonic) else id;
}

fn currentPid() u32 {
    const pid = c.getpid();
    return if (pid > 0) @intCast(pid) else 1;
}

fn isPidAlive(pid: u32) bool {
    if (pid == 0 or pid > std.math.maxInt(c.pid_t)) return false;
    const rc = c.kill(@intCast(pid), @fromBackingInt(@intCast(0)));
    if (rc == 0) return true;
    // Fail closed: only unlink when the kernel confirms the PID does not exist (ESRCH).
    return errnoOf(rc) != .SRCH;
}

/// Where a page lives: descriptor, byte offset, and the CRC32C recorded when it was written.
pub const Loc = types.StoreLoc;

/// Test counters: descriptors configured `F_NOCACHE=1` / `F_RDAHEAD=0` through this module.
pub const TestCounters = struct {
    nocache_set: std.atomic.Value(u32) = .init(0),
    readahead_off: std.atomic.Value(u32) = .init(0),
};
pub var test_counters: TestCounters = .{};

fn errnoOf(rc: anytype) c.E {
    return std.posix.errno(rc);
}

fn ioNow() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

/// `F_NOCACHE=1`, `F_RDAHEAD=0` on Darwin; mandatory on every descriptor this module opens.
fn configureFd(fd: c_int) void {
    if (comptime builtin.os.tag.isDarwin()) {
        _ = c.fcntl(fd, c.F.NOCACHE, @as(c_int, 1));
        _ = c.fcntl(fd, c.F.RDAHEAD, @as(c_int, 0));
    }
    if (comptime build_options.test_seams) {
        _ = test_counters.nocache_set.fetchAdd(1, .monotonic);
        _ = test_counters.readahead_off.fetchAdd(1, .monotonic);
    }
}

const max_io_chunk: usize = 256 * 1024 * 1024;

/// `pread` exactly `dst.len` bytes at `offset`, retrying `EINTR` and short reads.
/// Chunks each syscall to 256 MiB to stay safely under macOS `INT_MAX`.
pub fn preadAll(fd: c_int, dst: []u8, offset: u64) bool {
    if (fd < 0) return false;
    var done: usize = 0;
    while (done < dst.len) {
        const off = io_util.checkedOffT(offset, done) orelse return false;
        const want = @min(dst.len - done, max_io_chunk);
        const n = c.pread(fd, dst[done..].ptr, want, off);
        if (n > 0) {
            done += @intCast(n);
            continue;
        }
        if (n == 0) return false;
        if (errnoOf(n) == .INTR) continue;
        return false;
    }
    return true;
}

fn pwriteAll(fd: c_int, src: []const u8, offset: u64) bool {
    var done: usize = 0;
    while (done < src.len) {
        const off = io_util.checkedOffT(offset, done) orelse return false;
        const want = @min(src.len - done, max_io_chunk);
        const n = c.pwrite(fd, src[done..].ptr, want, off);
        if (n > 0) {
            done += @intCast(n);
            continue;
        }
        if (n < 0 and errnoOf(n) == .INTR) continue;
        return false;
    }
    return true;
}

fn fullFsync(fd: c_int) bool {
    if (comptime builtin.os.tag.isDarwin()) {
        if (c.fcntl(fd, c.F.FULLFSYNC, @as(c_int, 0)) == 0) return true;
    }
    return c.fsync(fd) == 0;
}

fn fileLen(fd: c_int) ?u64 {
    const end = c.lseek(fd, 0, 2); // SEEK_END
    if (end < 0) return null;
    return @intCast(end);
}

const NameBuf = [96:0]u8;

fn nameZ(buf: *NameBuf, comptime fmt: []const u8, args: anytype) Error![:0]const u8 {
    const s = std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args) catch return error.NameTooLong;
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

fn le32(b: []u8, v: u32) void {
    std.mem.writeInt(u32, b[0..4], v, .little);
}
fn le64(b: []u8, v: u64) void {
    std.mem.writeInt(u64, b[0..8], v, .little);
}
fn rd32(b: []const u8) u32 {
    return std.mem.readInt(u32, b[0..4], .little);
}
fn rd64(b: []const u8) u64 {
    return std.mem.readInt(u64, b[0..8], .little);
}

pub fn crc32c(bytes: []const u8) u32 {
    return std.hash.crc.@"CRC-32/ISCSI".hash(bytes);
}

/// The CRC32C recorded for each page (and checked by `Options.verify_reads`).
pub fn pageCrc(bytes: []const u8) u32 {
    return crc32c(bytes);
}

const KvpHeader = struct {
    page_bytes: u32,
    layers: u32,
    max_pages: u32,
    base_entry_id: u64,
    base_pages: u32,
    file_pages: u32,
    sealed: bool,

    fn encode(h: KvpHeader, out: *[header_bytes]u8) void {
        @memset(out, 0);
        @memcpy(out[0..8], &kvp_magic);
        le32(out[8..], format_version);
        le32(out[12..], h.page_bytes);
        le32(out[16..], h.layers);
        le32(out[20..], h.max_pages);
        le64(out[24..], h.base_entry_id);
        le32(out[32..], h.base_pages);
        le32(out[36..], h.file_pages);
        le32(out[40..], @intFromBool(h.sealed));
        le32(out[60..], crc32c(out[0..60]));
    }

    fn decode(in: *const [header_bytes]u8) Error!KvpHeader {
        if (!std.mem.eql(u8, in[0..8], &kvp_magic)) return error.BadMagic;
        if (rd32(in[60..]) != crc32c(in[0..60])) return error.BadChecksum;
        if (rd32(in[8..]) != format_version) return error.BadVersion;
        return .{
            .page_bytes = rd32(in[12..]),
            .layers = rd32(in[16..]),
            .max_pages = rd32(in[20..]),
            .base_entry_id = rd64(in[24..]),
            .base_pages = rd32(in[32..]),
            .file_pages = rd32(in[36..]),
            .sealed = rd32(in[40..]) != 0,
        };
    }
};

/// Opens `<root>/kvp/` as a directory descriptor, `O_NOFOLLOW` on the leaf (`root` itself may be a symlink to
/// another volume, the operator's choice). With `create` the directory (and `root`) is made when missing; without,
/// a missing one is `error.NotFound`. A symlink or a file squatting on the name is `SymlinkRejected` / `DirInvalid`.
/// The caller closes the descriptor.
pub fn openKvpDirFd(root: []const u8, create: bool) Error!c_int {
    if (create) io_util.makeDirPath(ioNow(), root) catch return error.DirInvalid;
    var rootz: [std.fs.max_path_bytes:0]u8 = undefined;
    if (root.len >= rootz.len) return error.NameTooLong;
    @memcpy(rootz[0..root.len], root);
    rootz[root.len] = 0;
    const root_fd = c.open(&rootz, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, @as(c.mode_t, 0));
    if (root_fd < 0) return if (errnoOf(root_fd) == .NOENT) error.NotFound else error.DirInvalid;
    defer _ = c.close(root_fd);
    if (create) {
        const mk = c.mkdirat(root_fd, sub_dir_name, 0o700);
        if (mk != 0 and errnoOf(mk) != .EXIST) return error.DirInvalid;
    }
    const fd = c.openat(root_fd, sub_dir_name, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(c.mode_t, 0));
    if (fd >= 0) return fd;
    switch (errnoOf(fd)) {
        .NOENT => return error.NotFound,
        .LOOP => return error.SymlinkRejected,
        .NOTDIR => {
            // A symlink (to a directory or not) or a plain file squats on the name: tell them apart.
            var linkz: [std.fs.max_path_bytes:0]u8 = undefined;
            const p = std.fmt.bufPrint(linkz[0 .. linkz.len - 1], "{s}/{s}", .{ root, sub_dir_name }) catch return error.NameTooLong;
            linkz[p.len] = 0;
            var tmp: [8]u8 = undefined;
            if (c.readlink(&linkz, &tmp, tmp.len) >= 0) return error.SymlinkRejected;
            return error.DirInvalid;
        },
        else => return error.DirInvalid,
    }
}

/// What a sealed entry's two files say about themselves (no page is read).
pub const SealedInfo = struct {
    kvp_bytes: u64,
    kvi_bytes: u64,
    base_entry_id: u64,
    base_pages: u32,
    file_pages: u32,
    page_bytes: u32,
    layers: u32,
    max_pages: u32,

    pub fn totalBytes(i: SealedInfo) u64 {
        return i.kvp_bytes + i.kvi_bytes;
    }
};

fn openAtNoFollow(dir_fd: c_int, name: [:0]const u8, flags: c.O) Error!c_int {
    var f = flags;
    f.NOFOLLOW = true;
    f.CLOEXEC = true;
    const fd = c.openat(dir_fd, name.ptr, f, @as(c.mode_t, 0o600));
    if (fd < 0) return switch (errnoOf(fd)) {
        .LOOP => error.SymlinkRejected,
        .EXIST => error.FileExists,
        .NOENT => error.NotFound,
        else => error.IoFailed,
    };
    configureFd(fd);
    return fd;
}

const IndexSize = struct { bytes: usize, total: usize };

fn indexSize(layers: u32, max_pages: u32, file_pages: u32) Error!IndexSize {
    if (layers == 0 or max_pages == 0) return error.BadPageBytes;
    const slots = std.math.mul(usize, layers, max_pages) catch return error.BadPageBytes;
    const bytes = std.math.mul(usize, slots, 4) catch return error.BadPageBytes;
    const crcs = std.math.mul(usize, file_pages, 4) catch return error.BadPageBytes;
    const body = std.math.add(usize, bytes, crcs) catch return error.BadPageBytes;
    const total = std.math.add(usize, body, kvi_header_bytes + 4) catch return error.BadPageBytes;
    return .{ .bytes = bytes, .total = total };
}

/// Validates the header, footer and lengths of `e<id>.kvp` and the length of `e<id>.kvi` without reading a page or
/// the index (a full `Store.openBase` does that). Symlinks are refused.
pub fn statSealed(dir_fd: c_int, entry_id: u64) Error!SealedInfo {
    var nb: NameBuf = undefined;
    const fd = try openAtNoFollow(dir_fd, try nameZ(&nb, "e{d}.kvp", .{entry_id}), .{ .ACCMODE = .RDONLY });
    defer _ = c.close(fd);
    var hdr_buf: [header_bytes]u8 = undefined;
    if (!preadAll(fd, &hdr_buf, 0)) return error.Truncated;
    const hdr = try KvpHeader.decode(&hdr_buf);
    if (!hdr.sealed) return error.BadMagic;
    if (hdr.page_bytes < 4096 or hdr.page_bytes % 4096 != 0) return error.BadPageBytes;
    const total = header_bytes + @as(u64, hdr.file_pages) * hdr.page_bytes + footer_bytes;
    if ((fileLen(fd) orelse return error.IoFailed) != total) return error.Truncated;
    var foot: [footer_bytes]u8 = undefined;
    if (!preadAll(fd, &foot, total - footer_bytes)) return error.Truncated;
    if (!std.mem.eql(u8, foot[0..8], &foot_magic)) return error.BadMagic;
    if (rd32(foot[28..]) != crc32c(foot[0..28])) return error.BadChecksum;
    if (rd32(foot[8..]) != hdr.file_pages or rd64(foot[16..]) != total) return error.BadChecksum;
    const ifd = try openAtNoFollow(dir_fd, try nameZ(&nb, "e{d}.kvi", .{entry_id}), .{ .ACCMODE = .RDONLY });
    defer _ = c.close(ifd);
    const ilen = fileLen(ifd) orelse return error.IoFailed;
    const want = (try indexSize(hdr.layers, hdr.max_pages, hdr.file_pages)).total;
    if (ilen != want) return error.Truncated;
    return .{
        .kvp_bytes = total,
        .kvi_bytes = ilen,
        .base_entry_id = hdr.base_entry_id,
        .base_pages = hdr.base_pages,
        .file_pages = hdr.file_pages,
        .page_bytes = hdr.page_bytes,
        .layers = hdr.layers,
        .max_pages = hdr.max_pages,
    };
}

pub const ParsedLiveName = struct {
    req_slot: u8,
    req_gen: u32,
    pid: ?u32 = null,
    instance_id: ?u64 = null,
};

fn parseAsciiUnsigned(comptime T: type, s: []const u8) ?T {
    if (s.len == 0) return null;
    for (s) |ch| if (ch < '0' or ch > '9') return null;
    return std.fmt.parseInt(T, s, 10) catch null;
}

/// Parses a live page-file name (`live_r<slot>_g<gen>.kvp` or
/// `live_r<slot>_g<gen>_p<pid>_i<inst>.kvp`). Rejects path separators and malformed suffixes.
pub fn parseLiveName(name: []const u8) ?ParsedLiveName {
    if (!std.mem.startsWith(u8, name, "live_r") or !std.mem.endsWith(u8, name, ".kvp")) return null;
    if (std.mem.indexOfScalar(u8, name, '/') != null) return null;
    const body = name["live_r".len .. name.len - ".kvp".len];
    const g = std.mem.indexOf(u8, body, "_g") orelse return null;
    const slot = parseAsciiUnsigned(u8, body[0..g]) orelse return null;
    const rest = body[g + 2 ..];
    if (std.mem.indexOf(u8, rest, "_p")) |p| {
        const gen = parseAsciiUnsigned(u32, rest[0..p]) orelse return null;
        const after_p = rest[p + 2 ..];
        const i_pos = std.mem.indexOf(u8, after_p, "_i") orelse return null;
        const pid = parseAsciiUnsigned(u32, after_p[0..i_pos]) orelse return null;
        const inst = parseAsciiUnsigned(u64, after_p[i_pos + 2 ..]) orelse return null;
        if (pid == 0 or inst == 0) return null;
        return .{ .req_slot = slot, .req_gen = gen, .pid = pid, .instance_id = inst };
    }
    const gen = parseAsciiUnsigned(u32, rest) orelse return null;
    return .{ .req_slot = slot, .req_gen = gen };
}

/// True for a live page-file name (`live_r<slot>_g<gen>.kvp` or
/// `live_r<slot>_g<gen>_p<pid>_i<inst>.kvp`): no path separators, nothing else.
pub fn isLiveName(name: []const u8) bool {
    return parseLiveName(name) != null;
}

/// Promotes a live page file to sealed entry `<entry_id>` by `rename()` inside the kvp directory (same volume, zero
/// bytes copied). The `.kvi` index must already be at its final name (`Delta.seal` writes both; this is for a caller
/// that sealed the pair itself). A symlink in the source slot is refused.
pub fn adoptLive(dir_fd: c_int, live_name: []const u8, entry_id: u64) Error!void {
    if (!isLiveName(live_name) or live_name.len >= 96) return error.InvalidArgument;
    var from_b: NameBuf = undefined;
    @memcpy(from_b[0..live_name.len], live_name);
    from_b[live_name.len] = 0;
    const from = from_b[0..live_name.len :0];
    // The source must be a regular file we created, not a planted link.
    const probe = try openAtNoFollow(dir_fd, from, .{ .ACCMODE = .RDONLY });
    _ = c.close(probe);
    var nb: NameBuf = undefined;
    const to = try nameZ(&nb, "e{d}.kvp", .{entry_id});
    if (c.renameat(dir_fd, from.ptr, dir_fd, to.ptr) != 0) return error.IoFailed;
}

/// Undoes `adoptLive` (best effort): `e<id>.kvp` goes back to its live name when the adoption failed a later check.
pub fn restoreLive(dir_fd: c_int, live_name: []const u8, entry_id: u64) void {
    if (!isLiveName(live_name) or live_name.len >= 96) return;
    var from_b: NameBuf = undefined;
    @memcpy(from_b[0..live_name.len], live_name);
    from_b[live_name.len] = 0;
    var nb: NameBuf = undefined;
    const sealed = nameZ(&nb, "e{d}.kvp", .{entry_id}) catch return;
    _ = c.renameat(dir_fd, sealed.ptr, dir_fd, from_b[0..live_name.len :0].ptr);
}

/// Deletes `e<id>.kvp` and `e<id>.kvi` (names, never followed links). Idempotent.
pub fn unlinkEntry(dir_fd: c_int, entry_id: u64) void {
    var nb: NameBuf = undefined;
    if (nameZ(&nb, "e{d}.kvp", .{entry_id})) |n| _ = c.unlinkat(dir_fd, n.ptr, 0) else |_| {}
    if (nameZ(&nb, "e{d}.kvi", .{entry_id})) |n| _ = c.unlinkat(dir_fd, n.ptr, 0) else |_| {}
}

/// Read-only descriptors of a sealed entry's two files, both `F_NOCACHE=1`, `F_RDAHEAD=0`, `O_NOFOLLOW`.
pub const EntryFds = struct { kvp_fd: c_int, kvi_fd: c_int };

pub fn openEntryRO(dir_fd: c_int, entry_id: u64) Error!EntryFds {
    var nb: NameBuf = undefined;
    const kvp = try openAtNoFollow(dir_fd, try nameZ(&nb, "e{d}.kvp", .{entry_id}), .{ .ACCMODE = .RDONLY });
    errdefer _ = c.close(kvp);
    const kvi = try openAtNoFollow(dir_fd, try nameZ(&nb, "e{d}.kvi", .{entry_id}), .{ .ACCMODE = .RDONLY });
    return .{ .kvp_fd = kvp, .kvi_fd = kvi };
}

pub const GcStats = struct {
    removed_tmp: u32 = 0,
    removed_live: u32 = 0,
    removed_orphan_entries: u32 = 0,
};

pub const LiveRef = struct {
    req_slot: u8,
    req_gen: u32,
    pid: ?u32 = null,
    instance_id: ?u64 = null,
};

pub const Store = struct {
    gpa: std.mem.Allocator,
    dir_fd: ?std.posix.fd_t,
    page_bytes: u32,
    layers: u32,
    max_pages: u32,
    gov: *governor_mod.Governor,
    verify_reads: bool,
    live_instance_id: std.atomic.Value(u64) = .init(0),
    live_pid: u32 = 0,
    bytes_written: std.atomic.Value(u64) = .init(0),
    pwrites: std.atomic.Value(u64) = .init(0),
    pwrite_yields: std.atomic.Value(u64) = .init(0),
    /// Largest single `pwritev` issued, in bytes (asserts the flush cap in tests).
    max_chunk_bytes: std.atomic.Value(u64) = .init(0),
    dev_buf: [32]u8 = undefined,
    dev_len: u8 = 0,

    pub fn devLabel(self: *const Store) []const u8 {
        return if (self.dev_len > 0) self.dev_buf[0..self.dev_len] else "default";
    }

    /// Opens (creating) `<root>/kvp/`. `root` itself may be a symlink to another volume (the user's choice);
    /// `kvp/` and everything under it must not be.
    pub fn open(gpa: std.mem.Allocator, root: []const u8, opts: Options) Error!Store {
        if (opts.page_bytes < 4096 or opts.page_bytes % 4096 != 0 or opts.layers == 0 or opts.max_pages == 0) return error.InvalidArgument;
        _ = indexSize(opts.layers, opts.max_pages, 0) catch return error.InvalidArgument;
        const fd = try openKvpDirFd(root, true);
        var dev_buf: [32]u8 = undefined;
        const lbl = timeline.fdDevLabel(fd, &dev_buf);
        const dev_len: u8 = @intCast(lbl.len);
        if (lbl.ptr != &dev_buf) @memcpy(dev_buf[0..dev_len], lbl);
        return .{
            .gpa = gpa,
            .dir_fd = fd,
            .page_bytes = opts.page_bytes,
            .layers = opts.layers,
            .max_pages = opts.max_pages,
            .gov = opts.gov orelse governor_mod.global(),
            .verify_reads = opts.verify_reads,
            .live_instance_id = .init(opts.live_instance_id),
            .live_pid = if (opts.live_instance_id != 0) currentPid() else 0,
            .dev_buf = dev_buf,
            .dev_len = dev_len,
        };
    }

    /// Opens an already-created `kvp/` directory directly (e.g. `DiskTier.kvpDirPath`), without appending another `kvp/`.
    pub fn openAtDir(gpa: std.mem.Allocator, kvp_dir: []const u8, opts: Options) Error!Store {
        if (opts.page_bytes < 4096 or opts.page_bytes % 4096 != 0 or opts.layers == 0 or opts.max_pages == 0) return error.InvalidArgument;
        _ = indexSize(opts.layers, opts.max_pages, 0) catch return error.InvalidArgument;
        var dirz: [std.fs.max_path_bytes:0]u8 = undefined;
        if (kvp_dir.len >= dirz.len) return error.NameTooLong;
        @memcpy(dirz[0..kvp_dir.len], kvp_dir);
        dirz[kvp_dir.len] = 0;
        const fd = c.open(&dirz, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(c.mode_t, 0));
        if (fd < 0) return switch (errnoOf(fd)) {
            .NOENT => error.NotFound,
            .LOOP => error.SymlinkRejected,
            else => error.DirInvalid,
        };
        var dev_buf: [32]u8 = undefined;
        const lbl = timeline.fdDevLabel(fd, &dev_buf);
        const dev_len: u8 = @intCast(lbl.len);
        if (lbl.ptr != &dev_buf) @memcpy(dev_buf[0..dev_len], lbl);
        return .{
            .gpa = gpa,
            .dir_fd = fd,
            .page_bytes = opts.page_bytes,
            .layers = opts.layers,
            .max_pages = opts.max_pages,
            .gov = opts.gov orelse governor_mod.global(),
            .verify_reads = opts.verify_reads,
            .live_instance_id = .init(opts.live_instance_id),
            .live_pid = if (opts.live_instance_id != 0) currentPid() else 0,
            .dev_buf = dev_buf,
            .dev_len = dev_len,
        };
    }

    pub fn close(self: *Store) void {
        if (self.dir_fd) |fd| _ = c.close(fd);
        self.dir_fd = null;
    }

    fn requireDirFd(self: *const Store) Error!std.posix.fd_t {
        return self.dir_fd orelse error.DirInvalid;
    }

    fn openNoFollow(self: *Store, name: [:0]const u8, flags: c.O) Error!c_int {
        const dir_fd = try self.requireDirFd();
        var f = flags;
        f.NOFOLLOW = true;
        f.CLOEXEC = true;
        const fd = c.openat(dir_fd, name.ptr, f, @as(c.mode_t, 0o600));
        if (fd < 0) return switch (errnoOf(fd)) {
            .LOOP => error.SymlinkRejected,
            .EXIST => error.FileExists,
            .NOENT => error.NotFound,
            else => error.IoFailed,
        };
        configureFd(fd);
        return fd;
    }

    fn unlinkName(self: *Store, name: [:0]const u8) void {
        const dir_fd = self.dir_fd orelse return;
        _ = c.unlinkat(dir_fd, name.ptr, 0);
    }

    fn renameName(self: *Store, from: [:0]const u8, to: [:0]const u8) Error!void {
        const dir_fd = try self.requireDirFd();
        if (c.renameat(dir_fd, from.ptr, dir_fd, to.ptr) != 0) return error.IoFailed;
    }

    fn indexLen(self: *const Store) usize {
        return @as(usize, self.layers) * self.max_pages;
    }

    // ---------------------------------------------------------------- live delta

    /// A fresh append-only delta for `(req_slot, req_gen)`. `base` (owned from here on) serves logical pages
    /// `< base_limit` read-only; pass null/0 for a cold request.
    pub fn createDelta(self: *Store, req_slot: u8, req_gen: u32, base: ?*Base, base_limit: u32) Error!*Delta {
        if (base) |b| {
            if (b.page_bytes != self.page_bytes or b.layers != self.layers or b.max_pages != self.max_pages) return error.BadPageBytes;
        }
        const d = try self.gpa.create(Delta);
        errdefer self.gpa.destroy(d);
        const index = try self.gpa.alloc(u32, self.indexLen());
        errdefer self.gpa.free(index);
        @memset(index, 0);
        const index_crc = try self.gpa.alloc(u32, self.indexLen());
        errdefer self.gpa.free(index_crc);
        @memset(index_crc, 0);
        const base_limits = try self.gpa.alloc(u32, self.layers);
        errdefer self.gpa.free(base_limits);
        @memset(base_limits, if (base != null) base_limit else 0);
        d.* = .{
            .store = self,
            .fd = null,
            .req_slot = req_slot,
            .req_gen = req_gen,
            .index = index,
            .index_crc = index_crc,
            .base = base,
            .base_limit = if (base != null) base_limit else 0,
            .base_limits = base_limits,
        };
        const base_inst = self.live_instance_id.load(.monotonic);
        if (base_inst == 0) {
            const nm = try nameZ(&d.name, "live_r{d}_g{d}.kvp", .{ req_slot, req_gen });
            d.name_len = @intCast(nm.len);
            d.fd = try self.openNoFollow(nm, .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true });
        } else {
            // Retry with a fresh instance id if a stale file from a reused PID occupies the name,
            // preserving `O_CREAT | O_EXCL | O_NOFOLLOW` so existing files and symlinks are never touched.
            var attempt: usize = 0;
            while (true) : (attempt += 1) {
                const inst = if (attempt == 0) base_inst else nextLiveInstanceId();
                const nm = try nameZ(&d.name, "live_r{d}_g{d}_p{d}_i{d}.kvp", .{ req_slot, req_gen, self.live_pid, inst });
                d.name_len = @intCast(nm.len);
                const fd = self.openNoFollow(nm, .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true }) catch |err| switch (err) {
                    error.FileExists => {
                        if (attempt >= 63) return error.FileExists;
                        continue;
                    },
                    else => return err,
                };
                d.fd = fd;
                if (attempt != 0) self.live_instance_id.store(inst, .monotonic);
                break;
            }
        }
        errdefer {
            if (d.fd) |fd| {
                _ = c.close(fd);
                d.fd = null;
            }
            self.unlinkName(d.liveName());
        }
        try d.writeHeader(false);
        return d;
    }

    // ---------------------------------------------------------------- sealed entries

    /// Opens sealed entry `<id>` read-only (and its base chain), validating headers, footer, index and every CRC
    /// that binds the pair.
    pub fn openBase(self: *Store, entry_id: u64) Error!*Base {
        return self.openBaseDepth(entry_id, 0);
    }

    fn openBaseDepth(self: *Store, entry_id0: u64, _: u32) Error!*Base {
        // Iterative chain walk (was recursive): collect ids child->root with a seen guard, then
        // open root-first so `parent` links build bottom-up without recursion depth risk.
        var chain: [max_chain_depth]u64 = @splat(0);
        var n_chain: usize = 0;
        var cur_id: u64 = entry_id0;
        while (true) {
            if (n_chain >= max_chain_depth) return error.ChainTooDeep;
            for (chain[0..n_chain]) |seen| if (seen == cur_id) return error.ChainTooDeep;
            chain[n_chain] = cur_id;
            n_chain += 1;
            const peek = try self.peekBaseId(cur_id);
            if (peek == 0) break;
            cur_id = peek;
        }
        var parent: ?*Base = null;
        errdefer if (parent) |pp| pp.close();
        var ci: usize = n_chain;
        while (ci > 0) {
            ci -= 1;
            parent = try self.openBaseOne(chain[ci], parent);
        }
        return parent.?;
    }

    fn peekBaseId(self: *Store, entry_id: u64) Error!u64 {
        var nb: NameBuf = undefined;
        const kvp_name = try nameZ(&nb, "e{d}.kvp", .{entry_id});
        const fd = try self.openNoFollow(kvp_name, .{ .ACCMODE = .RDONLY });
        defer _ = c.close(fd);
        var hdr_buf: [header_bytes]u8 = undefined;
        if (!preadAll(fd, &hdr_buf, 0)) return error.Truncated;
        const hdr = try KvpHeader.decode(&hdr_buf);
        return hdr.base_entry_id;
    }

    fn openBaseOne(self: *Store, entry_id: u64, parent_in: ?*Base) Error!*Base {
        var nb: NameBuf = undefined;
        const kvp_name = try nameZ(&nb, "e{d}.kvp", .{entry_id});
        const fd = try self.openNoFollow(kvp_name, .{ .ACCMODE = .RDONLY });
        var fd_owned = true;
        errdefer if (fd_owned) {
            _ = c.close(fd);
        };
        var hdr_buf: [header_bytes]u8 = undefined;
        if (!preadAll(fd, &hdr_buf, 0)) return error.Truncated;
        const hdr = try KvpHeader.decode(&hdr_buf);
        if (!hdr.sealed) return error.BadMagic;
        if (hdr.page_bytes != self.page_bytes or hdr.layers != self.layers or hdr.max_pages != self.max_pages) return error.BadPageBytes;
        if (parent_in) |p| {
            if (hdr.base_entry_id != p.entry_id or hdr.base_pages > hdr.max_pages or hdr.base_pages > p.max_pages) return error.BadChecksum;
        } else {
            if (hdr.base_entry_id != 0 or hdr.base_pages != 0) return error.BadChecksum;
        }
        const total = header_bytes + @as(u64, hdr.file_pages) * self.page_bytes + footer_bytes;
        const len = fileLen(fd) orelse return error.IoFailed;
        if (len != total) return error.Truncated;
        var foot: [footer_bytes]u8 = undefined;
        if (!preadAll(fd, &foot, total - footer_bytes)) return error.Truncated;
        if (!std.mem.eql(u8, foot[0..8], &foot_magic)) return error.BadMagic;
        if (rd32(foot[28..]) != crc32c(foot[0..28])) return error.BadChecksum;
        if (rd32(foot[8..]) != hdr.file_pages or rd64(foot[16..]) != total) return error.BadChecksum;
        const footer_kvi_crc = rd32(foot[24..]);

        // The index file.
        const kvi_name = try nameZ(&nb, "e{d}.kvi", .{entry_id});
        const ifd = try self.openNoFollow(kvi_name, .{ .ACCMODE = .RDONLY });
        defer _ = c.close(ifd);
        const ilen = fileLen(ifd) orelse return error.IoFailed;
        const size = try indexSize(hdr.layers, hdr.max_pages, hdr.file_pages);
        const idx_bytes = size.bytes;
        const want = size.total;
        if (ilen != want) return error.Truncated;
        const kbuf = try self.gpa.alloc(u8, want);
        defer self.gpa.free(kbuf);
        if (!preadAll(ifd, kbuf, 0)) return error.Truncated;
        const tail_crc = rd32(kbuf[want - 4 ..]);
        if (tail_crc != crc32c(kbuf[0 .. want - 4]) or tail_crc != footer_kvi_crc) return error.BadChecksum;
        if (!std.mem.eql(u8, kbuf[0..8], &kvi_magic)) return error.BadMagic;
        if (rd32(kbuf[8..]) != format_version) return error.BadVersion;
        if (rd32(kbuf[12..]) != hdr.page_bytes or rd32(kbuf[16..]) != hdr.layers or rd32(kbuf[20..]) != hdr.max_pages or
            rd64(kbuf[24..]) != hdr.base_entry_id or rd32(kbuf[32..]) != hdr.base_pages or rd32(kbuf[36..]) != hdr.file_pages) return error.BadChecksum;

        const b = try self.gpa.create(Base);
        errdefer self.gpa.destroy(b);
        const index = try self.gpa.alloc(u32, self.indexLen());
        errdefer self.gpa.free(index);
        const crcs = try self.gpa.alloc(u32, hdr.file_pages);
        errdefer self.gpa.free(crcs);
        for (index, 0..) |*v, i| v.* = rd32(kbuf[kvi_header_bytes + i * 4 ..]);
        for (crcs, 0..) |*v, i| v.* = rd32(kbuf[kvi_header_bytes + idx_bytes + i * 4 ..]);
        for (index) |v| if (v > hdr.file_pages) return error.BadChecksum;
        const parent = parent_in;
        b.* = .{
            .gpa = self.gpa,
            .fd = fd,
            .entry_id = entry_id,
            .page_bytes = self.page_bytes,
            .layers = self.layers,
            .max_pages = self.max_pages,
            .base_entry_id = hdr.base_entry_id,
            .base_pages = hdr.base_pages,
            .file_pages = hdr.file_pages,
            .index = index,
            .page_crc = crcs,
            .parent = parent,
        };
        fd_owned = false;
        return b;
    }

    /// Deletes sealed entry `<id>` (both files). Idempotent.
    pub fn deleteEntry(self: *Store, entry_id: u64) void {
        const dir_fd = self.dir_fd orelse return;
        unlinkEntry(dir_fd, entry_id);
    }

    /// Opens sealed entry `<entry_id>` directly from `kvp_dir` using the entry's own header geometry
    /// (`page_bytes`, `layers`, `max_pages`) without requiring a matching `Store` instance.
    pub fn openBaseAtDir(gpa: std.mem.Allocator, kvp_dir: []const u8, entry_id: u64) Error!*Base {
        var dirz: [std.fs.max_path_bytes:0]u8 = undefined;
        if (kvp_dir.len >= dirz.len) return error.NameTooLong;
        @memcpy(dirz[0..kvp_dir.len], kvp_dir);
        dirz[kvp_dir.len] = 0;
        const dir_fd = c.open(&dirz, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(c.mode_t, 0));
        if (dir_fd < 0) return switch (errnoOf(dir_fd)) {
            .NOENT => error.NotFound,
            .LOOP => error.SymlinkRejected,
            else => error.DirInvalid,
        };
        defer _ = c.close(dir_fd);
        return openBaseAtDirFd(gpa, dir_fd, entry_id, 0);
    }

    fn openBaseAtDirFd(gpa: std.mem.Allocator, dir_fd: c_int, entry_id0: u64, _: usize) Error!*Base {
        var chain: [max_chain_depth]u64 = @splat(0);
        var n_chain: usize = 0;
        var cur_id: u64 = entry_id0;
        while (true) {
            if (n_chain >= max_chain_depth) return error.ChainTooDeep;
            for (chain[0..n_chain]) |seen| if (seen == cur_id) return error.ChainTooDeep;
            chain[n_chain] = cur_id;
            n_chain += 1;
            const peek = blk: {
                var nb0: NameBuf = undefined;
                const kn = try nameZ(&nb0, "e{d}.kvp", .{cur_id});
                const pfd = try openAtNoFollow(dir_fd, kn, .{ .ACCMODE = .RDONLY });
                defer _ = c.close(pfd);
                var hb0: [header_bytes]u8 = undefined;
                if (!preadAll(pfd, &hb0, 0)) return error.Truncated;
                const hh = try KvpHeader.decode(&hb0);
                break :blk hh.base_entry_id;
            };
            if (peek == 0) break;
            cur_id = peek;
        }
        var parent: ?*Base = null;
        errdefer if (parent) |pp| pp.close();
        var ci: usize = n_chain;
        while (ci > 0) {
            ci -= 1;
            parent = try openBaseAtDirOne(gpa, dir_fd, chain[ci], parent);
        }
        return parent.?;
    }

    fn openBaseAtDirOne(gpa: std.mem.Allocator, dir_fd: c_int, entry_id: u64, parent_in: ?*Base) Error!*Base {
        var nb: NameBuf = undefined;
        const kvp_name = try nameZ(&nb, "e{d}.kvp", .{entry_id});
        const fd = try openAtNoFollow(dir_fd, kvp_name, .{ .ACCMODE = .RDONLY });
        var fd_owned = true;
        errdefer if (fd_owned) {
            _ = c.close(fd);
        };
        var hb: [header_bytes]u8 = undefined;
        if (!preadAll(fd, &hb, 0)) return error.Truncated;
        const hdr = try KvpHeader.decode(&hb);
        if (!hdr.sealed) return error.BadMagic;
        if (hdr.page_bytes < 4096 or hdr.page_bytes % 4096 != 0) return error.BadPageBytes;
        const size = try indexSize(hdr.layers, hdr.max_pages, hdr.file_pages);
        if (parent_in) |p| {
            if (p.page_bytes != hdr.page_bytes or p.layers != hdr.layers) return error.BadPageBytes;
            if (hdr.base_entry_id != p.entry_id or hdr.base_pages > hdr.max_pages or hdr.base_pages > p.max_pages) return error.BadChecksum;
        } else {
            if (hdr.base_entry_id != 0 or hdr.base_pages != 0) return error.BadChecksum;
        }
        const total = header_bytes + @as(u64, hdr.file_pages) * hdr.page_bytes + footer_bytes;
        if ((fileLen(fd) orelse return error.IoFailed) != total) return error.Truncated;
        var foot: [footer_bytes]u8 = undefined;
        if (!preadAll(fd, &foot, total - footer_bytes)) return error.Truncated;
        if (!std.mem.eql(u8, foot[0..8], &foot_magic)) return error.BadMagic;
        if (rd32(foot[8..]) != hdr.file_pages or rd64(foot[16..]) != total) return error.BadChecksum;
        if (rd32(foot[28..]) != crc32c(foot[0..28])) return error.BadChecksum;
        const footer_kvi_crc = rd32(foot[24..]);

        const kvi_name = try nameZ(&nb, "e{d}.kvi", .{entry_id});
        const ifd = try openAtNoFollow(dir_fd, kvi_name, .{ .ACCMODE = .RDONLY });
        defer _ = c.close(ifd);
        const ilen = fileLen(ifd) orelse return error.IoFailed;
        const idx_len = size.bytes / 4;
        const idx_bytes = size.bytes;
        const want = size.total;
        if (ilen != want) return error.Truncated;
        const kbuf = try gpa.alloc(u8, want);
        defer gpa.free(kbuf);
        if (!preadAll(ifd, kbuf, 0)) return error.Truncated;
        const tail_crc = rd32(kbuf[want - 4 ..]);
        if (tail_crc != crc32c(kbuf[0 .. want - 4]) or tail_crc != footer_kvi_crc) return error.BadChecksum;
        if (!std.mem.eql(u8, kbuf[0..8], &kvi_magic)) return error.BadMagic;
        if (rd32(kbuf[8..]) != format_version) return error.BadVersion;
        if (rd32(kbuf[12..]) != hdr.page_bytes or rd32(kbuf[16..]) != hdr.layers or rd32(kbuf[20..]) != hdr.max_pages or
            rd64(kbuf[24..]) != hdr.base_entry_id or rd32(kbuf[32..]) != hdr.base_pages or rd32(kbuf[36..]) != hdr.file_pages) return error.BadChecksum;

        const b = try gpa.create(Base);
        errdefer gpa.destroy(b);
        const index = try gpa.alloc(u32, idx_len);
        errdefer gpa.free(index);
        const crcs = try gpa.alloc(u32, hdr.file_pages);
        errdefer gpa.free(crcs);
        for (index, 0..) |*v, i| v.* = rd32(kbuf[kvi_header_bytes + i * 4 ..]);
        for (crcs, 0..) |*v, i| v.* = rd32(kbuf[kvi_header_bytes + idx_bytes + i * 4 ..]);
        for (index) |v| if (v > hdr.file_pages) return error.BadChecksum;
        const parent = parent_in;
        b.* = .{
            .gpa = gpa,
            .fd = fd,
            .entry_id = entry_id,
            .page_bytes = hdr.page_bytes,
            .layers = hdr.layers,
            .max_pages = hdr.max_pages,
            .base_entry_id = hdr.base_entry_id,
            .base_pages = hdr.base_pages,
            .file_pages = hdr.file_pages,
            .index = index,
            .page_crc = crcs,
            .parent = parent,
        };
        fd_owned = false;
        return b;
    }

    /// Bytes `e<id>.kvp` + `e<id>.kvi` occupy, for the disk tier's on-volume accounting; null if absent.
    pub fn entryDiskBytes(self: *Store, entry_id: u64) ?u64 {
        const dir_fd = self.dir_fd orelse return null;
        var nb: NameBuf = undefined;
        var total: u64 = 0;
        inline for (.{ "e{d}.kvp", "e{d}.kvi" }) |fmt| {
            const n = nameZ(&nb, fmt, .{entry_id}) catch return null;
            const fd = c.openat(dir_fd, n.ptr, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true }, @as(c.mode_t, 0));
            if (fd < 0) return null;
            defer _ = c.close(fd);
            total += fileLen(fd) orelse return null;
        }
        return total;
    }

    // ---------------------------------------------------------------- orphan GC

    /// Removes what no live request or known entry owns (`gcDir` on this store's directory).
    pub fn gc(self: *Store, live: []const LiveRef, keep_entries: ?[]const u64) Error!GcStats {
        const dir_fd = try self.requireDirFd();
        return gcDir(self.gpa, dir_fd, live, keep_entries, false);
    }

    /// Removes PID-scoped `live_r<slot>_g<gen>_p<pid>_i<inst>.kvp` files whose owning PID is dead.
    /// Safe to run concurrently with sibling resident models and other live `sushi` processes.
    pub fn sweepDeadLive(self: *Store) u32 {
        const dir_fd = self.dir_fd orelse return 0;
        return sweepDeadLiveDir(self.gpa, dir_fd, if (self.live_pid != 0) self.live_pid else currentPid(), isPidAlive);
    }
};

/// Removes PID-scoped `live_r<slot>_g<gen>_p<pid>_i<inst>.kvp` files whose owning PID is no longer
/// alive (`pid != current_pid and !pid_alive_fn(pid)`). Never touches files owned by `current_pid`
/// (sibling resident models in this process), another live PID, or unscoped legacy files.
pub fn sweepDeadLiveDir(gpa: std.mem.Allocator, dir_fd: c_int, current_pid: u32, pid_alive_fn: *const fn (u32) bool) u32 {
    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |n| gpa.free(n);
        names.deinit(gpa);
    }
    const io = ioNow();
    const dir: std.Io.Dir = .{ .handle = dir_fd };
    var it = dir.iterate();
    while (it.next(io) catch return 0) |ent| {
        const parsed = parseLiveName(ent.name) orelse continue;
        const pid = parsed.pid orelse continue;
        if (pid == current_pid or pid_alive_fn(pid)) continue;
        queueName(gpa, &names, ent.name) catch break;
    }
    var removed: u32 = 0;
    for (names.items) |n| {
        var z: NameBuf = undefined;
        if (n.len >= z.len) continue;
        @memcpy(z[0..n.len], n);
        z[n.len] = 0;
        if (c.unlinkat(dir_fd, z[0..n.len :0].ptr, 0) == 0) removed += 1;
    }
    return removed;
}

/// Removes what no live request or known entry owns in the kvp directory `dir_fd`: `*.tmp` leftovers, live files
/// whose request is not in `live`, and sealed halves (`.kvp` without `.kvi` or the reverse). With `keep_entries`
/// non-null, sealed entries outside it go too (the disk tier's index is the owner list). Only startup can sweep live files.
/// PID-scoped live files belonging to `currentPid()` or any alive PID are preserved so concurrent sibling models and
/// other live processes are never disrupted.
pub fn gcDir(gpa: std.mem.Allocator, dir_fd: c_int, live: []const LiveRef, keep_entries: ?[]const u64, sweep_live: bool) Error!GcStats {
    return gcDirWithPid(gpa, dir_fd, live, keep_entries, sweep_live, currentPid(), isPidAlive);
}

pub fn gcDirWithPid(
    gpa: std.mem.Allocator,
    dir_fd: c_int,
    live: []const LiveRef,
    keep_entries: ?[]const u64,
    sweep_live: bool,
    current_pid: u32,
    pid_alive_fn: *const fn (u32) bool,
) Error!GcStats {
    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |n| gpa.free(n);
        names.deinit(gpa);
    }
    var kvp_ids: std.ArrayList(u64) = .empty;
    defer kvp_ids.deinit(gpa);
    var kvi_ids: std.ArrayList(u64) = .empty;
    defer kvi_ids.deinit(gpa);
    var stats: GcStats = .{};
    const io = ioNow();
    const dir: std.Io.Dir = .{ .handle = dir_fd };
    var it = dir.iterate();
    while (it.next(io) catch return error.IoFailed) |ent| {
        const n = ent.name;
        if (std.mem.endsWith(u8, n, ".tmp")) {
            try queueName(gpa, &names, n);
            stats.removed_tmp += 1;
        } else if (parseLiveName(n)) |parsed| {
            if (sweep_live and !liveOwns(live, n)) {
                const dead_or_legacy = if (parsed.pid) |pid|
                    pid != current_pid and !pid_alive_fn(pid)
                else
                    true;
                if (dead_or_legacy) {
                    try queueName(gpa, &names, n);
                    stats.removed_live += 1;
                }
            }
        } else if (entryIdOf(n, ".kvp")) |id| {
            try kvp_ids.append(gpa, id);
        } else if (entryIdOf(n, ".kvi")) |id| {
            try kvi_ids.append(gpa, id);
        }
    }
    var nb: NameBuf = undefined;
    for (kvp_ids.items) |id| {
        const paired = std.mem.indexOfScalar(u64, kvi_ids.items, id) != null;
        const known = if (keep_entries) |k| std.mem.indexOfScalar(u64, k, id) != null else true;
        if (paired and known) continue;
        try queueName(gpa, &names, try nameZ(&nb, "e{d}.kvp", .{id}));
        if (paired) try queueName(gpa, &names, try nameZ(&nb, "e{d}.kvi", .{id}));
        stats.removed_orphan_entries += 1;
    }
    for (kvi_ids.items) |id| {
        if (std.mem.indexOfScalar(u64, kvp_ids.items, id) != null) continue;
        try queueName(gpa, &names, try nameZ(&nb, "e{d}.kvi", .{id}));
        stats.removed_orphan_entries += 1;
    }
    for (names.items) |n| {
        var z: NameBuf = undefined;
        if (n.len >= z.len) continue;
        @memcpy(z[0..n.len], n);
        z[n.len] = 0;
        _ = c.unlinkat(dir_fd, z[0..n.len :0].ptr, 0);
    }
    return stats;
}

fn queueName(gpa: std.mem.Allocator, names: *std.ArrayList([]u8), name: []const u8) Error!void {
    const copy = try gpa.dupe(u8, name);
    errdefer gpa.free(copy);
    try names.append(gpa, copy);
}

fn liveOwns(live: []const LiveRef, name: []const u8) bool {
    const parsed = parseLiveName(name) orelse return false;
    for (live) |l| {
        if (l.req_slot == parsed.req_slot and l.req_gen == parsed.req_gen and
            l.pid == parsed.pid and l.instance_id == parsed.instance_id) return true;
    }
    return false;
}

fn entryIdOf(name: []const u8, ext: []const u8) ?u64 {
    if (name.len < 1 + ext.len + 1 or name[0] != 'e' or !std.mem.endsWith(u8, name, ext)) return null;
    return std.fmt.parseInt(u64, name[1 .. name.len - ext.len], 10) catch null;
}

/// A sealed, immutable entry opened read-only, with its base chain.
pub const Base = struct {
    gpa: std.mem.Allocator,
    fd: ?std.posix.fd_t,
    entry_id: u64,
    page_bytes: u32,
    layers: u32,
    max_pages: u32,
    base_entry_id: u64,
    /// Pages `< base_pages` come from `parent`.
    base_pages: u32,
    file_pages: u32,
    index: []u32,
    page_crc: []u32,
    parent: ?*Base,

    pub fn close(self: *Base) void {
        if (self.parent) |p| p.close();
        if (self.fd) |fd| {
            _ = c.close(fd);
            self.fd = null;
        }
        self.gpa.free(self.index);
        self.gpa.free(self.page_crc);
        self.gpa.destroy(self);
    }

    pub fn locate(self: *const Base, layer: u32, page: u32) ?Loc {
        if (layer >= self.layers or page >= self.max_pages) return null;
        if (page < self.base_pages) return if (self.parent) |p| p.locate(layer, page) else null;
        const v = self.index[@as(usize, layer) * self.max_pages + page];
        if (v == 0) return null;
        const fd = self.fd orelse return null;
        return .{ .fd = fd, .offset = header_bytes + @as(u64, v - 1) * self.page_bytes, .crc = self.page_crc[v - 1] };
    }

    pub inline fn pageBytes(self: *const Base) u32 {
        return self.page_bytes;
    }

    pub inline fn layersCount(self: *const Base) u32 {
        return self.layers;
    }

    pub fn chainDepth(self: *const Base) u32 {
        var depth: u32 = 1;
        var cur = self.parent;
        while (cur) |p| : (cur = p.parent) depth += 1;
        return depth;
    }

    pub fn hasEntry(self: *const Base, entry_id: u64) bool {
        var cur: ?*const Base = self;
        while (cur) |p| : (cur = p.parent) {
            if (p.entry_id == entry_id) return true;
        }
        return false;
    }
};

pub const WriteResult = types.StoreWriteResult;

/// The live append-only page file of one request. Not thread-safe: the owner serializes calls (writer = the flush
/// worker, index mutation = the owner's lock).
pub const Delta = struct {
    store: *Store,
    fd: ?std.posix.fd_t,
    req_slot: u8,
    req_gen: u32,
    name: NameBuf = undefined,
    name_len: u8 = 0,
    /// `(layer, page)` -> file page + 1 (`0` = absent), and the page's CRC32C beside it.
    index: []u32,
    index_crc: []u32,
    file_pages: u32 = 0,
    base: ?*Base,
    /// Scalar summary of `base_limits` (minimum across layers; 0 without a base).
    base_limit: u32,
    /// Per-layer page boundary: pages `< base_limits[layer]` (when not overridden in `index`) are served by `base`.
    base_limits: []u32,
    /// One past the highest page index ever committed (bounds truncation scans).
    hi_page: u32 = 0,
    dead_pages: u32 = 0,
    sealed: bool = false,

    /// Closes the file and the base. Unsealed files stay on disk for GC unless `abandon` ran.
    pub fn destroy(self: *Delta) void {
        const gpa = self.store.gpa;
        if (self.fd) |fd| {
            _ = c.close(fd);
            self.fd = null;
        }
        if (self.base) |b| b.close();
        gpa.free(self.index);
        gpa.free(self.index_crc);
        gpa.free(self.base_limits);
        gpa.destroy(self);
    }

    pub fn layerBaseLimit(self: *const Delta, layer: u32) u32 {
        if (self.base == null or layer >= self.base_limits.len) return 0;
        return self.base_limits[layer];
    }

    pub fn setBaseLimits(self: *Delta, limits: []const u32) void {
        const n = @min(limits.len, self.base_limits.len);
        @memcpy(self.base_limits[0..n], limits[0..n]);
        if (n < self.base_limits.len) @memset(self.base_limits[n..], 0);
        if (self.base == null or self.base_limits.len == 0) {
            self.base_limit = 0;
            return;
        }
        var lo: u32 = self.base_limits[0];
        for (self.base_limits[1..]) |lim| lo = @min(lo, lim);
        self.base_limit = lo;
    }

    pub fn liveName(self: *const Delta) [:0]const u8 {
        return self.name[0..self.name_len :0];
    }

    /// Deletes the live file (the request ended without committing) and releases everything.
    pub fn abandon(self: *Delta) void {
        if (!self.sealed and self.name_len > 0) {
            self.store.unlinkName(self.liveName());
        }
        self.destroy();
    }

    fn writeHeader(self: *Delta, sealed: bool) Error!void {
        var hb: [header_bytes]u8 = undefined;
        const h: KvpHeader = .{
            .page_bytes = self.store.page_bytes,
            .layers = self.store.layers,
            .max_pages = self.store.max_pages,
            .base_entry_id = if (self.base) |b| b.entry_id else 0,
            .base_pages = if (self.base != null) self.base_limit else 0,
            .file_pages = self.file_pages,
            .sealed = sealed,
        };
        h.encode(&hb);
        const fd = self.fd orelse return error.IoFailed;
        if (!pwriteAll(fd, &hb, 0)) return error.IoFailed;
    }

    /// Appends `pages` (each exactly `page_bytes`) at the file's end, coalesced into `pwritev`s of at most
    /// `max_pwrite_bytes`. Unless `force`, stops before a chunk whenever the governor reports a P0 or expert read
    /// in flight (`yielded`); the caller retries later. Pages are *written*, not yet *indexed*: `commit` each
    /// still-valid one at `first_file_idx + i` with `crc_out[i]`. `crc_out.len >= pages.len`.
    pub fn appendPages(self: *Delta, pages: []const []const u8, crc_out: []u32, force: bool) Error!WriteResult {
        const s = self.store;
        std.debug.assert(crc_out.len >= pages.len);
        var res: WriteResult = .{ .first_file_idx = self.file_pages };
        if (s.page_bytes > governor_mod.max_pwrite_bytes) {
            while (res.written < pages.len) {
                const p = pages[res.written];
                if (p.len != s.page_bytes) return error.InvalidArgument;
                if (1 > std.math.maxInt(u32) - self.file_pages) return error.InvalidArgument;
                const base_off = header_bytes + @as(u64, self.file_pages) * s.page_bytes;
                var pos: usize = 0;
                while (pos < p.len) {
                    if (!force and !s.gov.canIssuePwrite()) {
                        res.yielded = true;
                        _ = s.pwrite_yields.fetchAdd(1, .monotonic);
                        return res;
                    }
                    const chunk_len = @min(governor_mod.max_pwrite_bytes, p.len - pos);
                    const single_iov = [_]c.iovec_const{.{ .base = p.ptr + pos, .len = chunk_len }};
                    if (!self.writeChunk(&single_iov, base_off + pos, chunk_len)) {
                        if (res.written > 0) return res;
                        return error.IoFailed;
                    }
                    _ = s.bytes_written.fetchAdd(chunk_len, .monotonic);
                    _ = s.pwrites.fetchAdd(1, .monotonic);
                    var seen = s.max_chunk_bytes.load(.monotonic);
                    while (chunk_len > seen) seen = s.max_chunk_bytes.cmpxchgWeak(seen, chunk_len, .monotonic, .monotonic) orelse break;
                    pos += chunk_len;
                }
                crc_out[res.written] = crc32c(p);
                res.written += 1;
                self.file_pages += 1;
            }
            return res;
        }
        const per_chunk: usize = @min(64, governor_mod.max_pwrite_bytes / s.page_bytes);
        var iov: [64]c.iovec_const = undefined;
        while (res.written < pages.len) {
            if (!force and !s.gov.canIssuePwrite()) {
                res.yielded = true;
                _ = s.pwrite_yields.fetchAdd(1, .monotonic);
                break;
            }
            const n = @min(per_chunk, pages.len - res.written);
            for (0..n) |i| {
                const p = pages[res.written + i];
                if (p.len != s.page_bytes) return error.InvalidArgument;
                iov[i] = .{ .base = p.ptr, .len = p.len };
            }
            if (n > std.math.maxInt(u32) - self.file_pages) return error.InvalidArgument;
            const off = header_bytes + @as(u64, self.file_pages) * s.page_bytes;
            const total = n * s.page_bytes;
            if (!self.writeChunk(iov[0..n], off, total)) {
                if (res.written > 0) break;
                return error.IoFailed;
            }
            for (0..n) |i| crc_out[res.written + i] = crc32c(pages[res.written + i]);
            res.written += n;
            self.file_pages += @intCast(n);
            _ = s.bytes_written.fetchAdd(total, .monotonic);
            _ = s.pwrites.fetchAdd(1, .monotonic);
            var seen = s.max_chunk_bytes.load(.monotonic);
            while (total > seen) seen = s.max_chunk_bytes.cmpxchgWeak(seen, total, .monotonic, .monotonic) orelse break;
        }
        return res;
    }

    fn writeChunk(self: *Delta, iov: []const c.iovec_const, off: u64, total: usize) bool {
        const fd = self.fd orelse return false;
        const o = io_util.checkedOffT(off, total) orelse return false;
        _ = o;
        while (true) {
            const n = c.pwritev(fd, iov.ptr, @intCast(iov.len), @intCast(off));
            if (n == @as(isize, @intCast(total))) return true;
            if (n < 0 and errnoOf(n) == .INTR) continue;
            break;
        }
        // Short or failed vectored write: redo the chunk page by page (idempotent: same offsets, same bytes).
        var o2 = off;
        for (iov) |v| {
            if (!pwriteAll(fd, v.base[0..v.len], o2)) return false;
            o2 += v.len;
        }
        return true;
    }

    /// Records that `(layer, page)` lives at file page `file_idx`, whose CRC32C is `crc`.
    pub fn commit(self: *Delta, layer: u32, page: u32, file_idx: u32, crc: u32) void {
        std.debug.assert(layer < self.store.layers and page < self.store.max_pages and file_idx < self.file_pages);
        std.debug.assert(page >= self.layerBaseLimit(layer));
        const at = @as(usize, layer) * self.store.max_pages + page;
        self.index[at] = file_idx + 1;
        self.index_crc[at] = crc;
        self.hi_page = @max(self.hi_page, page + 1);
    }

    /// Logical truncation to `first_page`: every page `>= first_page` of every layer is forgotten (the dead file
    /// pages stay on disk, unreferenced); any layer base boundary above `first_page` is lowered to match. Returns
    /// the pages forgotten from this delta.
    pub fn truncate(self: *Delta, first_page: u32) u32 {
        const s = self.store;
        var cleared: u32 = 0;
        var layer: u32 = 0;
        while (layer < s.layers) : (layer += 1) {
            var p = first_page;
            while (p < self.hi_page) : (p += 1) {
                const slot = &self.index[@as(usize, layer) * s.max_pages + p];
                if (slot.* != 0) {
                    slot.* = 0;
                    cleared += 1;
                }
            }
            if (self.base_limits[layer] > first_page) self.base_limits[layer] = first_page;
        }
        self.hi_page = @min(self.hi_page, first_page);
        self.dead_pages += cleared;
        if (self.base_limit > first_page) self.base_limit = first_page;
        return cleared;
    }

    /// Per-layer logical truncation to `first_page`: forgets ONLY pages `>= first_page` of `layer`,
    /// leaving every other layer's index entries and base boundary (including layers with different
    /// `page_tokens` and higher page counts) completely untouched. Returns the delta index entries forgotten.
    pub fn truncateLayer(self: *Delta, layer: u32, first_page: u32) u32 {
        const s = self.store;
        if (layer >= s.layers) return 0;
        var cleared: u32 = 0;
        var p = first_page;
        while (p < self.hi_page) : (p += 1) {
            const slot = &self.index[@as(usize, layer) * s.max_pages + p];
            if (slot.* != 0) {
                slot.* = 0;
                cleared += 1;
            }
        }
        self.dead_pages += cleared;
        if (self.base != null and self.base_limits[layer] > first_page) {
            self.base_limits[layer] = first_page;
            if (self.base_limit > first_page) self.base_limit = first_page;
        }
        return cleared;
    }

    /// Where `(layer, page)` can be read: this delta's own committed pages first, else `base` below `base_limits[layer]`.
    pub fn locate(self: *const Delta, layer: u32, page: u32) ?Loc {
        const s = self.store;
        if (layer >= s.layers or page >= s.max_pages) return null;
        const at = @as(usize, layer) * s.max_pages + page;
        const v = self.index[at];
        if (v != 0) {
            const fd = self.fd orelse return null;
            return .{ .fd = fd, .offset = header_bytes + @as(u64, v - 1) * s.page_bytes, .crc = self.index_crc[at] };
        }
        if (page < self.layerBaseLimit(layer)) return if (self.base) |b| b.locate(layer, page) else null;
        return null;
    }

    /// Where the base holds `(layer, page)` regardless of `base_limit`: the partial boundary page a restore
    /// hydrates into the request's pinned tail slab (it will be sealed again, in the delta).
    pub fn locateBoundary(self: *const Delta, layer: u32, page: u32) ?Loc {
        if (self.base) |b| return b.locate(layer, page);
        return null;
    }

    /// Reads the page at `loc` into `dst` (`page_bytes`), checking its CRC when the store verifies reads.
    pub fn readAt(self: *const Delta, loc: Loc, dst: []u8) Error!void {
        return readLoc(self.store, loc, dst);
    }

    /// Materializes inherited base pages `[target + 1, base_limits[layer])` into this delta and
    /// lowers `base_limits[layer]` to `target` so page `target` can be cleanly rewritten.
    pub fn lowerBaseLimit(self: *Delta, layer: u32, target: u32) Error!void {
        const s = self.store;
        const base = self.base orelse return;
        if (layer >= self.base_limits.len or target >= self.base_limits[layer]) return;
        var scratch: ?[]u8 = null;
        defer if (scratch) |b| s.gpa.free(b);
        while (self.base_limits[layer] > target + 1) {
            const page = self.base_limits[layer] - 1;
            if (self.index[@as(usize, layer) * s.max_pages + page] != 0) {
                self.base_limits[layer] = page;
                continue;
            }
            const loc = base.locate(layer, page) orelse return error.PageNotOnDisk;
            if (scratch == null) scratch = try s.gpa.alloc(u8, s.page_bytes);
            try self.readAt(loc, scratch.?);
            var crc: [1]u32 = undefined;
            const w = try self.appendPages(&.{scratch.?}, &crc, true);
            self.base_limits[layer] = page;
            self.commit(layer, page, w.first_file_idx, crc[0]);
        }
        self.base_limits[layer] = target;
        if (self.base_limit > target) self.base_limit = target;
    }

    // The sealed format has one boundary. Move each longer prefix backwards one page
    // at a time so a failed read or write leaves all remaining inherited pages accessible.
    fn materializeBaseSuffixes(self: *Delta) Error!void {
        const base = self.base orelse return;
        const s = self.store;
        var scratch: ?[]u8 = null;
        defer if (scratch) |buf| s.gpa.free(buf);
        for (self.base_limits, 0..) |*limit, layer| {
            if (limit.* > s.max_pages) return error.InvalidArgument;
            while (limit.* > self.base_limit) {
                const page = limit.* - 1;
                if (self.index[layer * s.max_pages + page] != 0) {
                    limit.* = page;
                    continue;
                }
                const loc = base.locate(@intCast(layer), page) orelse return error.PageNotOnDisk;
                if (scratch == null) scratch = try s.gpa.alloc(u8, s.page_bytes);
                try self.readAt(loc, scratch.?);
                var crc: [1]u32 = undefined;
                const w = try self.appendPages(&.{scratch.?}, &crc, true);
                limit.* = page;
                self.commit(@intCast(layer), page, w.first_file_idx, crc[0]);
            }
        }
    }

    /// Materializes every present inherited base page `[0, base_limits[layer])` into this delta and
    /// detaches `self.base` so sealing produces a fresh depth-1 root entry (preventing chains from
    /// exceeding `max_chain_depth` or self-referencing `entry_id`).
    fn flattenBase(self: *Delta) Error!void {
        const base = self.base orelse return;
        const s = self.store;
        var scratch: ?[]u8 = null;
        defer if (scratch) |buf| s.gpa.free(buf);
        for (self.base_limits, 0..) |*limit, layer| {
            if (limit.* > s.max_pages) return error.InvalidArgument;
            while (limit.* > 0) {
                const page = limit.* - 1;
                if (self.index[layer * s.max_pages + page] != 0) {
                    limit.* = page;
                    if (self.base_limit > page) self.base_limit = page;
                    continue;
                }
                const loc = base.locate(@intCast(layer), page) orelse {
                    limit.* = page;
                    if (self.base_limit > page) self.base_limit = page;
                    continue;
                };
                if (scratch == null) scratch = try s.gpa.alloc(u8, s.page_bytes);
                try self.readAt(loc, scratch.?);
                var crc: [1]u32 = undefined;
                const w = try self.appendPages(&.{scratch.?}, &crc, true);
                limit.* = page;
                if (self.base_limit > page) self.base_limit = page;
                self.commit(@intCast(layer), page, w.first_file_idx, crc[0]);
            }
        }
        self.base_limit = 0;
        base.close();
        self.base = null;
    }

    /// Promotes the delta to sealed entry `<entry_id>`: index file, footer, header, then `rename()`s. Returns the
    /// bytes the entry occupies. Afterwards the delta only needs `destroy`.
    pub fn seal(self: *Delta, entry_id: u64) Error!u64 {
        const s = self.store;
        std.debug.assert(!self.sealed);
        if (self.base) |b| {
            if (b.chainDepth() >= max_chain_depth or b.hasEntry(entry_id)) {
                try self.flattenBase();
            } else {
                try self.materializeBaseSuffixes();
            }
        }
        const size = try indexSize(s.layers, s.max_pages, self.file_pages);
        const idx_bytes = size.bytes;
        const ilen = size.total;
        const buf = try s.gpa.alloc(u8, ilen);
        defer s.gpa.free(buf);
        @memset(buf[0..kvi_header_bytes], 0);
        @memcpy(buf[0..8], &kvi_magic);
        le32(buf[8..], format_version);
        le32(buf[12..], s.page_bytes);
        le32(buf[16..], s.layers);
        le32(buf[20..], s.max_pages);
        le64(buf[24..], if (self.base) |b| b.entry_id else 0);
        le32(buf[32..], if (self.base != null) self.base_limit else 0);
        le32(buf[36..], self.file_pages);
        for (self.index, 0..) |v, i| le32(buf[kvi_header_bytes + i * 4 ..], v);
        // Per file page CRCs: live pages carry theirs in the index; dead (truncated) pages are never read.
        @memset(buf[kvi_header_bytes + idx_bytes ..][0 .. @as(usize, self.file_pages) * 4], 0);
        for (self.index, self.index_crc) |v, crc| {
            if (v != 0) le32(buf[kvi_header_bytes + idx_bytes + @as(usize, v - 1) * 4 ..], crc);
        }
        const kvi_crc = crc32c(buf[0 .. ilen - 4]);
        le32(buf[ilen - 4 ..], kvi_crc);

        var nb1: NameBuf = undefined;
        var nb2: NameBuf = undefined;
        const tmp_name = try nameZ(&nb1, "e{d}.kvi.tmp", .{entry_id});
        const kvi_name = try nameZ(&nb2, "e{d}.kvi", .{entry_id});
        const ifd = try s.openNoFollow(tmp_name, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true });
        var tmp_alive = true;
        errdefer if (tmp_alive) s.unlinkName(tmp_name);
        {
            defer _ = c.close(ifd);
            if (!pwriteAll(ifd, buf, 0) or !fullFsync(ifd)) return error.IoFailed;
        }

        // Write, seal, and fsync `.kvp` BEFORE renaming either file; promote `.kvp` first and
        // rename `.kvi` last as the commit point so an orphan `.kvi` can never appear.
        var foot: [footer_bytes]u8 = undefined;
        @memset(&foot, 0);
        @memcpy(foot[0..8], &foot_magic);
        le32(foot[8..], self.file_pages);
        const total = header_bytes + @as(u64, self.file_pages) * s.page_bytes + footer_bytes;
        le64(foot[16..], total);
        le32(foot[24..], kvi_crc);
        le32(foot[28..], crc32c(foot[0..28]));
        const fd = self.fd orelse return error.IoFailed;
        if (!pwriteAll(fd, &foot, total - footer_bytes)) return error.IoFailed;
        try self.writeHeader(true);
        if (!fullFsync(fd)) return error.IoFailed;
        var nb3: NameBuf = undefined;
        const kvp_name = try nameZ(&nb3, "e{d}.kvp", .{entry_id});
        try s.renameName(self.liveName(), kvp_name);
        errdefer s.unlinkName(kvp_name);
        try s.renameName(tmp_name, kvi_name);
        tmp_alive = false;
        self.sealed = true;
        return total + ilen;
    }
};

/// Shared read path: `pread` the page, verify its CRC when the store asks.
pub fn readLoc(store: *const Store, loc: Loc, dst: []u8) Error!void {
    if (dst.len != store.page_bytes) return error.InvalidArgument;
    if (!preadAll(loc.fd, dst, loc.offset)) return error.IoFailed;
    if (store.verify_reads and crc32c(dst) != loc.crc) return error.BadChecksum;
}

// ------------------------------------------------------------------------ tests

const testing = std.testing;
const test_wait = @import("../test_wait.zig");

const page_bytes: u32 = 4096;

fn tmpRoot(tmp: *testing.TmpDir, buf: *[std.fs.max_path_bytes]u8) ![]const u8 {
    return buf[0..try tmp.dir.realPath(testing.io, buf)];
}

fn fillPage(buf: []u8, layer: u32, page: u32) void {
    for (buf, 0..) |*b, i| b.* = @truncate(i *% 131 +% layer *% 17 +% page *% 7 +% 3);
}

fn testStore(root: []const u8, gov: *governor_mod.Governor) !Store {
    return Store.open(testing.allocator, root, .{ .page_bytes = page_bytes, .layers = 3, .max_pages = 64, .gov = gov, .verify_reads = true });
}

fn pathExists(root: []const u8, sub: []const u8) bool {
    var b: [std.fs.max_path_bytes:0]u8 = undefined;
    const p = std.fmt.bufPrint(b[0 .. b.len - 1], "{s}/kvp/{s}", .{ root, sub }) catch return false;
    b[p.len] = 0;
    const fd = c.open(&b, .{ .ACCMODE = .RDONLY }, @as(c.mode_t, 0));
    if (fd < 0) return false;
    _ = c.close(fd);
    return true;
}

/// Writes pages `first..first+n` of `layer` through the delta in one batch and commits them.
fn writePages(d: *Delta, layer: u32, first: u32, n: u32, force: bool) !WriteResult {
    var bufs: [40][page_bytes]u8 = undefined;
    var refs: [40][]const u8 = undefined;
    for (0..n) |i| {
        fillPage(&bufs[i], layer, first + @as(u32, @intCast(i)));
        refs[i] = &bufs[i];
    }
    var crcs: [40]u32 = undefined;
    const r = try d.appendPages(refs[0..n], &crcs, force);
    for (0..r.written) |i| d.commit(layer, first + @as(u32, @intCast(i)), r.first_file_idx + @as(u32, @intCast(i)), crcs[i]);
    return r;
}

fn expectPage(d: *const Delta, layer: u32, page: u32) !void {
    const loc = d.locate(layer, page) orelse return error.PageMissing;
    var got: [page_bytes]u8 = undefined;
    var want: [page_bytes]u8 = undefined;
    try d.readAt(loc, &got);
    fillPage(&want, layer, page);
    try testing.expectEqualSlices(u8, &want, &got);
}

fn expectBasePage(b: *const Base, store: *const Store, layer: u32, page: u32) !void {
    const loc = b.locate(layer, page) orelse return error.PageMissing;
    var got: [page_bytes]u8 = undefined;
    var want: [page_bytes]u8 = undefined;
    try readLoc(store, loc, &got);
    fillPage(&want, layer, page);
    try testing.expectEqualSlices(u8, &want, &got);
}

test "store: write, coalesce under the flush cap, read back with CRC verification" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    var st = try testStore(root, &gov);
    defer st.close();
    const nocache_before = test_counters.nocache_set.load(.monotonic);
    const d = try st.createDelta(2, 5, null, 0);
    defer d.destroy();
    try testing.expectEqual(nocache_before + 1, test_counters.nocache_set.load(.monotonic));
    try testing.expect(test_counters.readahead_off.load(.monotonic) >= 1);
    // 100 pages across layers, in batches.
    for (0..3) |layer| {
        const r = try writePages(d, @intCast(layer), 0, 33, false);
        try testing.expectEqual(@as(usize, 33), r.written);
        try testing.expect(!r.yielded);
    }
    try testing.expectEqual(@as(u32, 99), d.file_pages);
    try testing.expect(st.max_chunk_bytes.load(.monotonic) <= governor_mod.max_pwrite_bytes);
    try testing.expectEqual(@as(u64, 99 * page_bytes), st.bytes_written.load(.monotonic));
    for (0..3) |layer| for (0..33) |p| try expectPage(d, @intCast(layer), @intCast(p));
    try testing.expect(d.locate(0, 33) == null);
    // A flipped byte in the file is caught by the CRC.
    const loc = d.locate(1, 4).?;
    var junk = [_]u8{0xFF};
    try testing.expect(pwriteAll(loc.fd, &junk, loc.offset + 10));
    var got: [page_bytes]u8 = undefined;
    try expectError(error.BadChecksum, d.readAt(loc, &got));
}

test "store: file offsets are u64 and stay exact past 4 GiB (sparse delta file)" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    var st = try testStore(root, &gov);
    defer st.close();
    const d = try st.createDelta(0, 1, null, 0);
    defer d.destroy();
    // Pretend 1.1 Mi pages (4.3 GiB of 4 KiB pages) were already appended: the next pages land past the 4 GiB mark.
    d.file_pages = 1_100_000;
    const r = try writePages(d, 1, 0, 5, true);
    try testing.expectEqual(@as(usize, 5), r.written);
    try testing.expectEqual(@as(u32, 1_100_000), r.first_file_idx);
    const loc = d.locate(1, 3).?;
    try testing.expect(loc.offset > (@as(u64, 1) << 32));
    try testing.expectEqual(header_bytes + @as(u64, 1_100_003) * page_bytes, loc.offset);
    for (0..5) |p| try expectPage(d, 1, @intCast(p));
}

test "store: pwrite chunks never exceed 256 KiB even for a huge batch" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    var st = try Store.open(testing.allocator, root, .{ .page_bytes = page_bytes, .layers = 1, .max_pages = 512, .gov = &gov });
    defer st.close();
    const d = try st.createDelta(0, 1, null, 0);
    defer d.destroy();
    const page = try testing.allocator.alloc(u8, page_bytes);
    defer testing.allocator.free(page);
    @memset(page, 0x11);
    var refs: [300][]const u8 = undefined;
    var crcs: [300]u32 = undefined;
    for (&refs) |*r| r.* = page;
    const r = try d.appendPages(&refs, &crcs, false);
    try testing.expectEqual(@as(usize, 300), r.written);
    try testing.expectEqual(@as(u64, governor_mod.max_pwrite_bytes), st.max_chunk_bytes.load(.monotonic));
    try testing.expect(st.pwrites.load(.monotonic) >= 300 * page_bytes / governor_mod.max_pwrite_bytes);
}

test "store: flush yields to a P0 read in flight and to an expert read, force overrides" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    var st = try testStore(root, &gov);
    defer st.close();
    const d = try st.createDelta(0, 1, null, 0);
    defer d.destroy();
    gov.enterP0();
    const r0 = try writePages(d, 0, 0, 8, false);
    try testing.expect(r0.yielded);
    try testing.expectEqual(@as(usize, 0), r0.written);
    try testing.expectEqual(@as(u32, 0), d.file_pages);
    gov.exitP0();
    gov.enterExpertRead();
    const r1 = try writePages(d, 0, 0, 8, false);
    try testing.expect(r1.yielded and r1.written == 0);
    const r2 = try writePages(d, 0, 0, 8, true); // forced (seal path)
    try testing.expectEqual(@as(usize, 8), r2.written);
    gov.exitExpertRead();
    try testing.expect(st.pwrite_yields.load(.monotonic) >= 2);
    const r3 = try writePages(d, 1, 0, 8, false);
    try testing.expectEqual(@as(usize, 8), r3.written);
    try testing.expectEqual(@as(u32, 8), r3.first_file_idx);
}

test "store: a flush parked behind a P0 read resumes once it ends" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    var st = try testStore(root, &gov);
    defer st.close();
    const d = try st.createDelta(0, 1, null, 0);
    defer d.destroy();
    const Ctx = struct {
        d: *Delta,
        done: std.atomic.Value(bool) = .init(false),
        fn run(ctx: *@This()) void {
            var buf: [page_bytes]u8 = undefined;
            @memset(&buf, 1);
            const refs = [_][]const u8{&buf};
            var crc: [1]u32 = undefined;
            while (true) {
                const r = ctx.d.appendPages(&refs, &crc, false) catch return;
                if (r.written == 1) break;
                std.Thread.yield() catch {};
            }
            ctx.done.store(true, .release);
        }
    };
    var ctx: Ctx = .{ .d = d };
    gov.enterP0();
    const t = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
    // While P0 is in flight nothing is written.
    var spin: test_wait.Bounded = .{ .what = "flusher to yield", .limit_ms = 2000 };
    while (st.pwrite_yields.load(.monotonic) == 0) try spin.tick();
    try testing.expect(!ctx.done.load(.acquire));
    gov.exitP0();
    var w: test_wait.Bounded = .{ .what = "flusher to finish after P0 ends" };
    while (!ctx.done.load(.acquire)) try w.tick();
    t.join();
    try testing.expectEqual(@as(u32, 1), d.file_pages);
}

test "store: logical truncation forgets pages, later pages append fresh" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    var st = try testStore(root, &gov);
    defer st.close();
    const d = try st.createDelta(0, 1, null, 0);
    defer d.destroy();
    for (0..2) |l| _ = try writePages(d, @intCast(l), 0, 10, false);
    try testing.expectEqual(@as(u32, 8), d.truncate(6)); // 2 layers * pages 6..9
    for (0..2) |l| {
        for (0..6) |p| try expectPage(d, @intCast(l), @intCast(p));
        for (6..10) |p| try testing.expect(d.locate(@intCast(l), @intCast(p)) == null);
    }
    // Rewrite page 6 with different bytes: appended at the end, old copy is dead.
    var alt: [page_bytes]u8 = undefined;
    @memset(&alt, 0xEE);
    const refs = [_][]const u8{&alt};
    var crc1: [1]u32 = undefined;
    const r = try d.appendPages(&refs, &crc1, false);
    d.commit(0, 6, r.first_file_idx, crc1[0]);
    var got: [page_bytes]u8 = undefined;
    try d.readAt(d.locate(0, 6).?, &got);
    try testing.expectEqualSlices(u8, &alt, &got);
    try testing.expectEqual(@as(u32, 21), d.file_pages);
    try testing.expectEqual(@as(u32, 8), d.dead_pages);
}

test "store: seal promotes by rename, reopens and verifies; tampering is refused" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    var st = try testStore(root, &gov);
    defer st.close();
    {
        const d = try st.createDelta(1, 9, null, 0);
        defer d.destroy();
        for (0..3) |l| _ = try writePages(d, @intCast(l), 0, 12, false);
        try testing.expect(pathExists(root, "live_r1_g9.kvp"));
        const bytes = try d.seal(41);
        try testing.expect(bytes > 36 * page_bytes);
        try testing.expect(!pathExists(root, "live_r1_g9.kvp"));
        try testing.expect(pathExists(root, "e41.kvp") and pathExists(root, "e41.kvi"));
        try testing.expectEqual(bytes, st.entryDiskBytes(41).?);
    }
    const b = try st.openBase(41);
    for (0..3) |l| for (0..12) |p| try expectBasePage(b, &st, @intCast(l), @intCast(p));
    try testing.expect(b.locate(0, 12) == null);
    b.close();
    // Tamper with the footer through a fresh RW descriptor: open refuses.
    var nb: NameBuf = undefined;
    const fd = c.openat(st.dir_fd.?, (try nameZ(&nb, "e41.kvp", .{})).ptr, .{ .ACCMODE = .RDWR }, @as(c.mode_t, 0));
    try testing.expect(fd >= 0);
    const len = fileLen(fd).?;
    var junk2 = [_]u8{0xAA};
    try testing.expect(pwriteAll(fd, &junk2, len - 5));
    try expectError(error.BadChecksum, st.openBase(41));
    // Truncated file.
    try testing.expectEqual(@as(c_int, 0), c.ftruncate(fd, @intCast(len - 100)));
    try expectError(error.Truncated, st.openBase(41));
    _ = c.close(fd);
    try expectError(error.NotFound, st.openBase(77));
    // A reopened store with different geometry refuses the files.
    var st2 = try Store.open(testing.allocator, root, .{ .page_bytes = 8192, .layers = 3, .max_pages = 64, .gov = &gov });
    defer st2.close();
    try expectError(error.BadPageBytes, st2.openBase(41));
}

test "store: base plus delta read, boundary hydration, rewind below the base, chained seal" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    var st = try testStore(root, &gov);
    defer st.close();
    {
        const d = try st.createDelta(0, 1, null, 0);
        defer d.destroy();
        for (0..2) |l| _ = try writePages(d, @intCast(l), 0, 10, false);
        _ = try d.seal(1);
    }
    // A new turn restores 8 full pages of entry 1 and appends its own pages 8..13.
    const base = try st.openBase(1);
    const d2 = try st.createDelta(0, 2, base, 8);
    for (0..2) |l| {
        for (0..8) |p| try expectPage(d2, @intCast(l), @intCast(p)); // served by the base
        try testing.expect(d2.locate(@intCast(l), 8) == null); // not in the delta yet
        const boundary = d2.locateBoundary(@intCast(l), 8).?; // hydrate source for the tail slab
        var got: [page_bytes]u8 = undefined;
        try readLoc(&st, boundary, &got);
        var want: [page_bytes]u8 = undefined;
        fillPage(&want, @intCast(l), 8);
        try testing.expectEqualSlices(u8, &want, &got);
    }
    // New turn's pages differ in content from the base's (same ids, different layer salt): use layer+10.
    var bufs: [6][page_bytes]u8 = undefined;
    var refs: [6][]const u8 = undefined;
    for (0..6) |i| {
        fillPage(&bufs[i], 77, 8 + @as(u32, @intCast(i)));
        refs[i] = &bufs[i];
    }
    var crc6: [6]u32 = undefined;
    const r = try d2.appendPages(&refs, &crc6, false);
    for (0..6) |i| d2.commit(0, 8 + @as(u32, @intCast(i)), r.first_file_idx + @as(u32, @intCast(i)), crc6[i]);
    var got: [page_bytes]u8 = undefined;
    try d2.readAt(d2.locate(0, 11).?, &got);
    try testing.expectEqualSlices(u8, &bufs[3], &got);
    // Writing a page that the base still owns is a bug the debug assert catches; truncation below the base is not.
    try testing.expectEqual(@as(u32, 6), d2.truncate(5));
    try testing.expect(d2.locate(0, 5) == null and d2.locate(0, 7) == null);
    try expectPage(d2, 1, 4);
    try testing.expectEqual(@as(u32, 5), d2.base_limit);
    // Reseal as a chain on top of entry 1 (base_pages = 5), then restore through the chain.
    var crc2: [2]u32 = undefined;
    const r2 = try d2.appendPages(refs[0..2], &crc2, false);
    d2.commit(0, 5, r2.first_file_idx, crc2[0]);
    d2.commit(0, 6, r2.first_file_idx + 1, crc2[1]);
    _ = try d2.seal(2);
    d2.destroy();
    const chained = try st.openBase(2);
    defer chained.close();
    try testing.expectEqual(@as(u64, 1), chained.base_entry_id);
    for (0..5) |p| try expectBasePage(chained, &st, 0, @intCast(p)); // from entry 1 through the chain
    var gotc: [page_bytes]u8 = undefined;
    try readLoc(&st, chained.locate(0, 6).?, &gotc);
    try testing.expectEqualSlices(u8, &bufs[1], &gotc);
    try testing.expect(chained.locate(0, 7) == null);
}

test "store: symlinked kvp directory and symlinked page files are refused, never followed" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};

    // 1. `<root>/kvp` is a symlink to another directory.
    var decoy_b: [std.fs.max_path_bytes:0]u8 = undefined;
    const decoy = try std.fmt.bufPrintSentinel(&decoy_b, "{s}/decoy", .{root}, 0);
    try io_util.makeDirPath(testing.io, decoy);
    var link_b: [std.fs.max_path_bytes:0]u8 = undefined;
    const link = try std.fmt.bufPrintSentinel(&link_b, "{s}/kvp", .{root}, 0);
    try testing.expectEqual(@as(c_int, 0), c.symlink(decoy.ptr, link.ptr));
    try expectError(error.SymlinkRejected, testStore(root, &gov));
    try testing.expectEqual(@as(c_int, 0), c.unlink(link.ptr));

    // 2. A plain file squatting on `kvp`.
    const fd = c.open(link.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true }, @as(c.mode_t, 0o600));
    try testing.expect(fd >= 0);
    _ = c.close(fd);
    try expectError(error.DirInvalid, testStore(root, &gov));
    try testing.expectEqual(@as(c_int, 0), c.unlink(link.ptr));

    // 3. Inside a good `kvp/`: a symlink where the live file would be created, and where an entry is read.
    var st = try testStore(root, &gov);
    defer st.close();
    var victim_b: [std.fs.max_path_bytes:0]u8 = undefined;
    const victim = try std.fmt.bufPrintSentinel(&victim_b, "{s}/victim.bin", .{root}, 0);
    const vfd = c.open(victim.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true }, @as(c.mode_t, 0o600));
    try testing.expect(vfd >= 0);
    _ = c.close(vfd);
    var l2_b: [std.fs.max_path_bytes:0]u8 = undefined;
    const l2 = try std.fmt.bufPrintSentinel(&l2_b, "{s}/kvp/live_r3_g4.kvp", .{root}, 0);
    try testing.expectEqual(@as(c_int, 0), c.symlink(victim.ptr, l2.ptr));
    const e = st.createDelta(3, 4, null, 0);
    try testing.expect(std.meta.isError(e));
    var l3_b: [std.fs.max_path_bytes:0]u8 = undefined;
    const l3 = try std.fmt.bufPrintSentinel(&l3_b, "{s}/kvp/e9.kvp", .{root}, 0);
    try testing.expectEqual(@as(c_int, 0), c.symlink(victim.ptr, l3.ptr));
    try expectError(error.SymlinkRejected, st.openBase(9));
    // The victim was never touched.
    const vr = c.open(victim.ptr, .{ .ACCMODE = .RDONLY }, @as(c.mode_t, 0));
    defer _ = c.close(vr);
    try testing.expectEqual(@as(u64, 0), fileLen(vr).?);
}

test "store: orphan GC removes dead live files, temp files and half-promoted entries, keeps the rest" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    var st = try testStore(root, &gov);
    defer st.close();
    // A good sealed entry, a live request that survives, and a dead one.
    {
        const d = try st.createDelta(0, 1, null, 0);
        defer d.destroy();
        _ = try writePages(d, 0, 0, 3, false);
        _ = try d.seal(5);
    }
    const alive = try st.createDelta(1, 2, null, 0);
    defer alive.destroy();
    const dead = try st.createDelta(2, 3, null, 0);
    dead.destroy();
    // tmp leftover, a kvi without a kvp (crash after the first rename), and a kvp without a kvi.
    inline for (.{ "e8.kvi.tmp", "e6.kvi", "e7.kvp" }) |n| {
        var nb: NameBuf = undefined;
        const fd = try st.openNoFollow(try nameZ(&nb, "{s}", .{n}), .{ .ACCMODE = .WRONLY, .CREAT = true });
        _ = c.close(fd);
    }
    const stats = try gcDir(st.gpa, st.dir_fd.?, &.{.{ .req_slot = 1, .req_gen = 2 }}, null, true);
    try testing.expectEqual(@as(u32, 1), stats.removed_tmp);
    try testing.expectEqual(@as(u32, 1), stats.removed_live);
    try testing.expectEqual(@as(u32, 2), stats.removed_orphan_entries);
    try testing.expect(pathExists(root, "e5.kvp") and pathExists(root, "e5.kvi") and pathExists(root, "live_r1_g2.kvp"));
    try testing.expect(!pathExists(root, "live_r2_g3.kvp") and !pathExists(root, "e8.kvi.tmp"));
    try testing.expect(!pathExists(root, "e6.kvi") and !pathExists(root, "e7.kvp"));
    // With an owner list that does not know entry 5, it goes too.
    const stats2 = try st.gc(&.{.{ .req_slot = 1, .req_gen = 2 }}, &.{99});
    try testing.expectEqual(@as(u32, 1), stats2.removed_orphan_entries);
    try testing.expect(!pathExists(root, "e5.kvp") and !pathExists(root, "e5.kvi"));
    const b = st.openBase(5);
    try expectError(error.NotFound, b);
}

test "store: abandon removes the live file; deleteEntry removes both halves" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    var st = try testStore(root, &gov);
    defer st.close();
    const d = try st.createDelta(4, 4, null, 0);
    try testing.expect(pathExists(root, "live_r4_g4.kvp"));
    d.abandon();
    try testing.expect(!pathExists(root, "live_r4_g4.kvp"));
    const d2 = try st.createDelta(4, 5, null, 0);
    _ = try writePages(d2, 0, 0, 2, false);
    _ = try d2.seal(3);
    d2.destroy();
    st.deleteEntry(3);
    try testing.expect(!pathExists(root, "e3.kvp") and !pathExists(root, "e3.kvi"));
    st.deleteEntry(3); // idempotent
    try testing.expect(st.entryDiskBytes(3) == null);
}

test "store: statSealed reads a sealed pair's sizes and chain without a page read; adoptLive renames; restoreLive undoes; links refused" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    var st = try testStore(root, &gov);
    defer st.close();
    {
        const d = try st.createDelta(0, 1, null, 0);
        defer d.destroy();
        _ = try writePages(d, 0, 0, 10, false);
        _ = try d.seal(11);
    }
    const base = try st.openBase(11);
    {
        const d = try st.createDelta(1, 2, base, 6);
        defer d.destroy();
        _ = try writePages(d, 1, 6, 3, false);
        _ = try d.seal(12);
    }
    const info_a = try statSealed(st.dir_fd.?, 11);
    try testing.expectEqual(@as(u64, 0), info_a.base_entry_id);
    try testing.expectEqual(@as(u32, 10), info_a.file_pages);
    try testing.expectEqual(st.entryDiskBytes(11).?, info_a.totalBytes());
    const info_b = try statSealed(st.dir_fd.?, 12);
    try testing.expectEqual(@as(u64, 11), info_b.base_entry_id);
    try testing.expectEqual(@as(u32, 6), info_b.base_pages);
    try expectError(error.NotFound, statSealed(st.dir_fd.?, 13));
    // The dir-level helpers agree with the Store's.
    const fds = try openEntryRO(st.dir_fd.?, 11);
    _ = c.close(fds.kvp_fd);
    _ = c.close(fds.kvi_fd);
    // Live-name promotion: rename e12.kvp to a live name, adopt it back as e20 (index copied to e20.kvi by hand).
    try testing.expect(isLiveName("live_r3_g77.kvp"));
    try testing.expect(!isLiveName("live_r3_g77.kvp/../x") and !isLiveName("e1.kvp") and !isLiveName("live_rx_g1.kvp"));
    var nb: NameBuf = undefined;
    const e12 = try nameZ(&nb, "e12.kvp", .{});
    try testing.expectEqual(@as(c_int, 0), c.renameat(st.dir_fd.?, e12.ptr, st.dir_fd.?, "live_r3_g77.kvp"));
    var nb2: NameBuf = undefined;
    try testing.expectEqual(@as(c_int, 0), c.renameat(st.dir_fd.?, (try nameZ(&nb2, "e12.kvi", .{})).ptr, st.dir_fd.?, "e20.kvi"));
    try adoptLive(st.dir_fd.?, "live_r3_g77.kvp", 20);
    try testing.expect(!pathExists(root, "live_r3_g77.kvp") and pathExists(root, "e20.kvp"));
    _ = try statSealed(st.dir_fd.?, 20);
    restoreLive(st.dir_fd.?, "live_r3_g77.kvp", 20);
    try testing.expect(pathExists(root, "live_r3_g77.kvp") and !pathExists(root, "e20.kvp"));
    try expectError(error.InvalidArgument, adoptLive(st.dir_fd.?, "../x.kvp", 20));
    unlinkEntry(st.dir_fd.?, 11);
    try testing.expect(!pathExists(root, "e11.kvp") and !pathExists(root, "e11.kvi"));
}

test "store: per-layer base_limits allow committing partial boundary pages and isolate truncateLayer" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    var st = try Store.open(testing.allocator, root, .{ .page_bytes = page_bytes, .layers = 2, .max_pages = 16, .gov = &gov, .verify_reads = true });
    defer st.close();
    // Base has 4 pages on layer 0 (e.g. ratio=2) and 8 pages on layer 1 (ratio=1).
    {
        const d0 = try st.createDelta(0, 1, null, 0);
        defer d0.destroy();
        _ = try writePages(d0, 0, 0, 4, false);
        _ = try writePages(d0, 1, 0, 8, false);
        _ = try d0.seal(1);
    }
    const base = try st.openBase(1);
    const d = try st.createDelta(1, 2, base, 0);
    defer d.destroy();
    // Layer 0 restored 3 full pages + partial page 3; layer 1 restored 7 full pages + partial page 7.
    d.setBaseLimits(&.{ 3, 7 });
    // Committing updated partial page 3 on layer 0 (< layer 1's limit AND < max_pages) must succeed
    // and override base's page 3 on locate, while layer 1's pages 0..6 still resolve from base.
    var p_new: [page_bytes]u8 = undefined;
    fillPage(&p_new, 99, 3);
    var crcs: [1]u32 = undefined;
    const w = try d.appendPages(&.{&p_new}, &crcs, true);
    try testing.expectEqual(@as(usize, 1), w.written);
    d.commit(0, 3, w.first_file_idx, crcs[0]);

    var got: [page_bytes]u8 = undefined;
    try d.readAt(d.locate(0, 3).?, &got);
    try testing.expectEqualSlices(u8, &p_new, &got);
    try testing.expect(d.locate(1, 6) != null);
    try testing.expectEqual(@as(?Loc, null), d.locate(1, 7));

    // Truncating layer 0 to page 2 must NOT disturb layer 1's base_limits[1] = 7.
    _ = d.truncateLayer(0, 2);
    try testing.expectEqual(@as(u32, 2), d.layerBaseLimit(0));
    try testing.expectEqual(@as(u32, 7), d.layerBaseLimit(1));
    try testing.expect(d.locate(1, 6) != null);
    try testing.expectEqual(@as(?Loc, null), d.locate(0, 2));

    _ = try d.seal(2);
    const dir = try std.fs.path.join(testing.allocator, &.{ root, "kvp" });
    defer testing.allocator.free(dir);
    const reopened = try Store.openBaseAtDir(testing.allocator, dir, 2);
    defer reopened.close();
    try testing.expectEqual(2, reopened.base_pages);
    try testing.expect(reopened.locate(0, 2) == null);
    for (0..7) |i| try expectBasePage(reopened, &st, 1, @intCast(i));
    try testing.expect(reopened.locate(1, 7) == null);
}

test "kv_offload: sealed index overflow and incompatible parent geometry are rejected" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    var st = try testStore(root, &gov);
    defer st.close();
    const d = try st.createDelta(0, 1, null, 0);
    defer d.destroy();
    _ = try d.seal(1);
    const child = try st.createDelta(0, 2, null, 0);
    defer child.destroy();
    _ = try child.seal(2);
    const fd = try st.openNoFollow("e2.kvp", .{ .ACCMODE = .RDWR });
    defer _ = c.close(fd);
    var hb: [header_bytes]u8 = undefined;
    try testing.expect(preadAll(fd, &hb, 0));
    const original = try KvpHeader.decode(&hb);
    for (0..2) |i| {
        var h = original;
        h.base_entry_id = 1;
        if (i == 0) h.page_bytes *= 2 else h.layers += 1;
        h.encode(&hb);
        try testing.expect(pwriteAll(fd, &hb, 0));
        try expectError(error.BadPageBytes, Store.openBaseAtDirFd(testing.allocator, st.dir_fd.?, 2, 0));
    }
    var h = original;
    h.layers = std.math.maxInt(u32);
    h.max_pages = std.math.maxInt(u32);
    h.encode(&hb);
    try testing.expect(pwriteAll(fd, &hb, 0));
    try expectError(error.BadPageBytes, statSealed(st.dir_fd.?, 2));
    try expectError(error.BadPageBytes, Store.openBaseAtDirFd(testing.allocator, st.dir_fd.?, 2, 0));
    try expectError(error.InvalidArgument, Store.open(testing.allocator, root, .{ .layers = h.layers, .max_pages = h.max_pages }));
}

fn countOpenFds() !usize {
    var dir = try std.Io.Dir.openDirAbsolute(testing.io, "/dev/fd", .{ .iterate = true });
    defer dir.close(testing.io);
    var it = dir.iterate();
    var count: usize = 0;
    while (try it.next(testing.io)) |_| count += 1;
    return count;
}

test "store: openBase and openBaseAtDir release all chain descriptors on close and error" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    var st = try testStore(root, &gov);
    defer st.close();
    const dir = try std.fs.path.join(testing.allocator, &.{ root, "kvp" });
    defer testing.allocator.free(dir);

    for (0..3) |i| {
        const page: u32 = @intCast(i);
        const base = if (i == 0) null else try st.openBase(i);
        errdefer if (base) |b| b.close();
        const d = try st.createDelta(0, page + 1, base, page);
        defer d.destroy();
        _ = try writePages(d, 0, page, 1, false);
        _ = try d.seal(i + 1);
    }

    const before = try countOpenFds();
    for ([_]bool{ false, true }) |at_dir| {
        {
            const b = if (at_dir) try Store.openBaseAtDir(testing.allocator, dir, 3) else try st.openBase(3);
            defer b.close();
            try testing.expectEqual(before + 3, try countOpenFds());
            for (0..3) |i| try expectBasePage(b, &st, 0, @intCast(i));
        }
        try testing.expectEqual(before, try countOpenFds());
    }

    // OOM at every allocation point across all 3 hops must leak zero descriptors and zero memory.
    for ([_]bool{ false, true }) |at_dir| {
        var oom_hits: usize = 0;
        var fail_idx: usize = 0;
        while (fail_idx < 64) : (fail_idx += 1) {
            var fa = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_idx });
            const res = if (at_dir)
                Store.openBaseAtDir(fa.allocator(), dir, 3)
            else blk: {
                var st_oom = st;
                st_oom.gpa = fa.allocator();
                break :blk st_oom.openBase(3);
            };
            if (res) |b| {
                b.close();
                try testing.expectEqual(before, try countOpenFds());
                break;
            } else |err| {
                try testing.expectEqual(error.OutOfMemory, err);
                try testing.expectEqual(before, try countOpenFds());
                oom_hits += 1;
            }
        }
        try testing.expect(oom_hits >= 12);
    }

    // Parent-geometry mismatch on leaf after parents open (openBaseAtDir path) must release all descriptors.
    {
        const kvp_fd = try st.openNoFollow("e3.kvp", .{ .ACCMODE = .RDWR });
        defer _ = c.close(kvp_fd);
        var orig_hb: [header_bytes]u8 = undefined;
        try testing.expect(preadAll(kvp_fd, &orig_hb, 0));
        defer _ = pwriteAll(kvp_fd, &orig_hb, 0);

        var bad = try KvpHeader.decode(&orig_hb);
        bad.page_bytes *= 2;
        var bad_hb: [header_bytes]u8 = undefined;
        bad.encode(&bad_hb);
        try testing.expect(pwriteAll(kvp_fd, &bad_hb, 0));
        try expectError(error.BadPageBytes, st.openBase(3));
        try testing.expectEqual(before + 1, try countOpenFds());
        try expectError(error.BadPageBytes, Store.openBaseAtDir(testing.allocator, dir, 3));
        try testing.expectEqual(before + 1, try countOpenFds());

        // Self-cycle in chain walk must also release all descriptors.
        var cyc = try KvpHeader.decode(&orig_hb);
        cyc.base_entry_id = 3;
        cyc.encode(&bad_hb);
        try testing.expect(pwriteAll(kvp_fd, &bad_hb, 0));
        try expectError(error.ChainTooDeep, st.openBase(3));
        try testing.expectEqual(before + 1, try countOpenFds());
        try expectError(error.ChainTooDeep, Store.openBaseAtDir(testing.allocator, dir, 3));
        try testing.expectEqual(before + 1, try countOpenFds());
    }
    try testing.expectEqual(before, try countOpenFds());

    // Keep all headers readable so both parents open before the leaf index fails.
    const fd3 = try st.openNoFollow("e3.kvi", .{ .ACCMODE = .WRONLY, .TRUNC = true });
    _ = c.close(fd3);
    try expectError(error.Truncated, st.openBase(3));
    try testing.expectEqual(before, try countOpenFds());
    try expectError(error.Truncated, Store.openBaseAtDir(testing.allocator, dir, 3));
    try testing.expectEqual(before, try countOpenFds());

    // Mid-chain index failure: root opens, entry 2 fails before leaf is opened.
    const fd2 = try st.openNoFollow("e2.kvi", .{ .ACCMODE = .WRONLY, .TRUNC = true });
    _ = c.close(fd2);
    try expectError(error.Truncated, st.openBase(3));
    try testing.expectEqual(before, try countOpenFds());
    try expectError(error.Truncated, Store.openBaseAtDir(testing.allocator, dir, 3));
    try testing.expectEqual(before, try countOpenFds());

    st.deleteEntry(1);
    try expectError(error.NotFound, st.openBase(3));
    try testing.expectEqual(before, try countOpenFds());
    try expectError(error.NotFound, Store.openBaseAtDir(testing.allocator, dir, 3));
    try testing.expectEqual(before, try countOpenFds());
}

test "store: openBase rejects mismatched base_pages / root non-zero base fields" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var rbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rbuf);
    var gov: governor_mod.Governor = .{};
    var st = try testStore(root, &gov);
    defer st.close();

    var page: [page_bytes]u8 = undefined;
    fillPage(&page, 0, 0);
    var crc: [1]u32 = undefined;
    const d1 = try st.createDelta(0, 1, null, 0);
    const w1 = try d1.appendPages(&.{&page}, &crc, true);
    d1.commit(0, 0, w1.first_file_idx, crc[0]);
    _ = try d1.seal(1);
    d1.destroy();

    const fd = try st.openNoFollow("e1.kvp", .{ .ACCMODE = .RDWR });
    defer _ = c.close(fd);
    var orig: [header_bytes]u8 = undefined;
    try testing.expect(preadAll(fd, &orig, 0));
    defer _ = pwriteAll(fd, &orig, 0);

    var bad = try KvpHeader.decode(&orig);
    bad.base_pages = 1;
    var bad_buf: [header_bytes]u8 = undefined;
    bad.encode(&bad_buf);
    try testing.expect(pwriteAll(fd, &bad_buf, 0));
    try expectError(error.BadChecksum, st.openBase(1));
}

test "store: Delta.lowerBaseLimit materializes inherited suffix before lowering boundary" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var rbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rbuf);
    var gov: governor_mod.Governor = .{};
    var st = try testStore(root, &gov);
    defer st.close();

    var pages: [4][page_bytes]u8 = undefined;
    var ptrs: [4][]const u8 = undefined;
    for (0..4) |i| {
        fillPage(&pages[i], 0, @intCast(i));
        ptrs[i] = &pages[i];
    }
    var crcs: [4]u32 = undefined;
    const d1 = try st.createDelta(0, 1, null, 0);
    const w1 = try d1.appendPages(&ptrs, &crcs, true);
    for (0..4) |i| d1.commit(0, @intCast(i), w1.first_file_idx + @as(u32, @intCast(i)), crcs[i]);
    _ = try d1.seal(1);
    d1.destroy();

    const base = try st.openBase(1);
    const d2 = try st.createDelta(0, 2, base, 4);
    defer d2.destroy();
    try d2.lowerBaseLimit(0, 1);
    try testing.expectEqual(@as(u32, 1), d2.layerBaseLimit(0));
    try testing.expectEqual(@as(u32, 1), d2.base_limit);

    // Page 1 can now be rewritten, while pages 2 and 3 remain readable from the delta.
    var repl: [page_bytes]u8 = undefined;
    @memset(&repl, 0xAA);
    var rcrc: [1]u32 = undefined;
    const wr = try d2.appendPages(&.{&repl}, &rcrc, true);
    d2.commit(0, 1, wr.first_file_idx, rcrc[0]);
    var out: [page_bytes]u8 = undefined;
    try d2.readAt(d2.locate(0, 2).?, &out);
    try testing.expectEqualSlices(u8, &pages[2], &out);
    try d2.readAt(d2.locate(0, 3).?, &out);
    try testing.expectEqualSlices(u8, &pages[3], &out);
}

test "store: namespaced live deltas isolate concurrent stores, survive stale files/symlinks, seal and abandon cleanly" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var rbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rbuf);
    var gov: governor_mod.Governor = .{};

    // Seed a crash-stranded legacy `live_r0_g1.kvp` and a symlink squatting on a PID-reused namespaced name.
    var seed = try testStore(root, &gov);
    defer seed.close();
    const legacy = try seed.createDelta(0, 1, null, 0);
    legacy.destroy(); // intentionally leaked without abandon
    try testing.expect(pathExists(root, "live_r0_g1.kvp"));

    var victim_b: [std.fs.max_path_bytes:0]u8 = undefined;
    const victim = try std.fmt.bufPrintSentinel(&victim_b, "{s}/victim_ns.bin", .{root}, 0);
    const vfd = c.open(victim.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true }, @as(c.mode_t, 0o600));
    try testing.expect(vfd >= 0);
    _ = c.close(vfd);

    const inst1 = nextLiveInstanceId();
    const inst2 = nextLiveInstanceId();
    var squat_b: [std.fs.max_path_bytes:0]u8 = undefined;
    const squat = try std.fmt.bufPrintSentinel(&squat_b, "{s}/kvp/live_r0_g1_p{d}_i{d}.kvp", .{ root, currentPid(), inst1 }, 0);
    try testing.expectEqual(@as(c_int, 0), c.symlink(victim.ptr, squat.ptr));

    var st1 = try Store.open(testing.allocator, root, .{
        .page_bytes = page_bytes,
        .layers = 3,
        .max_pages = 64,
        .gov = &gov,
        .verify_reads = true,
        .live_instance_id = inst1,
    });
    defer st1.close();
    var st2 = try Store.open(testing.allocator, root, .{
        .page_bytes = page_bytes,
        .layers = 3,
        .max_pages = 64,
        .gov = &gov,
        .verify_reads = true,
        .live_instance_id = inst2,
    });
    defer st2.close();

    // Both stores open (slot=0, gen=1) simultaneously despite legacy file and symlink collision.
    const d1 = try st1.createDelta(0, 1, null, 0);
    const d2 = try st2.createDelta(0, 1, null, 0);
    const n1 = try testing.allocator.dupe(u8, d1.liveName());
    defer testing.allocator.free(n1);
    const n2 = try testing.allocator.dupe(u8, d2.liveName());
    defer testing.allocator.free(n2);
    try testing.expect(isLiveName(n1));
    try testing.expect(isLiveName(n2));
    try testing.expect(!std.mem.eql(u8, n1, n2));
    try testing.expect(pathExists(root, n1));
    try testing.expect(pathExists(root, n2));

    // Symlink victim was never written to.
    const vr = c.open(victim.ptr, .{ .ACCMODE = .RDONLY }, @as(c.mode_t, 0));
    defer _ = c.close(vr);
    try testing.expectEqual(@as(u64, 0), fileLen(vr).?);

    // Abandon removes d1's namespaced file; seal promotes d2's namespaced file to e7.kvp.
    d1.abandon();
    try testing.expect(!pathExists(root, n1));
    try testing.expect(pathExists(root, n2));

    var page: [page_bytes]u8 = undefined;
    fillPage(&page, 1, 2);
    var crc: [1]u32 = undefined;
    const wr = try d2.appendPages(&.{&page}, &crc, true);
    d2.commit(1, 2, wr.first_file_idx, crc[0]);
    _ = try d2.seal(7);
    d2.destroy();
    try testing.expect(!pathExists(root, n2));
    try testing.expect(pathExists(root, "e7.kvp") and pathExists(root, "e7.kvi"));

    // Legacy stranded file is swept by gcDir(sweep_live=true); current-PID scoped name is preserved.
    try testing.expect(pathExists(root, "live_r0_g1.kvp"));
    const gc_stats = try gcDir(testing.allocator, st1.dir_fd.?, &.{}, &.{7}, true);
    try testing.expectEqual(@as(u32, 1), gc_stats.removed_live);
    try testing.expect(!pathExists(root, "live_r0_g1.kvp"));
    try testing.expect(pathExists(root, "e7.kvp"));
}

test "store: parseLiveName and sweepDeadLiveDir sweep only dead-PID scoped files" {
    try testing.expect(parseLiveName("live_r0_g1.kvp") != null);
    const scoped = parseLiveName("live_r2_g9_p1234_i56.kvp").?;
    try testing.expectEqual(@as(u8, 2), scoped.req_slot);
    try testing.expectEqual(@as(u32, 9), scoped.req_gen);
    try testing.expectEqual(@as(?u32, 1234), scoped.pid);
    try testing.expectEqual(@as(?u64, 56), scoped.instance_id);
    try testing.expect(parseLiveName("live_r0_g1_p0_i1.kvp") == null);
    try testing.expect(parseLiveName("live_r0_g1_p1_i0.kvp") == null);
    try testing.expect(parseLiveName("live_r0_g1_p12.kvp") == null);
    try testing.expect(parseLiveName("live_r0_g1_p12_i3/x.kvp") == null);
    try testing.expect(parseLiveName("live_r0_g1_p9999999999999999999_i1.kvp") == null);
    try testing.expect(parseLiveName("live_r0_g1_p-1_i1.kvp") == null);
    try testing.expect(parseLiveName("live_r0_g1_p+1_i1.kvp") == null);
    try testing.expect(parseLiveName("live_r0_g1_p1_2_i1.kvp") == null);
    try testing.expect(parseLiveName("live_r+0_g1.kvp") == null);
    try testing.expect(parseLiveName("live_r0_g1_0.kvp") == null);
    try testing.expect(parseLiveName("live_r0_g1_p12_i3x.kvp") == null);

    try testing.expect(!isPidAlive(0));
    try testing.expect(isPidAlive(1));
    try testing.expect(isPidAlive(currentPid()));
    try testing.expect(!isPidAlive(std.math.maxInt(u32)));

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var rbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rbuf);
    var gov: governor_mod.Governor = .{};
    var st = try testStore(root, &gov);
    defer st.close();

    inline for (.{
        "live_r0_g1.kvp",
        "live_r0_g1_p100_i1.kvp", // current_pid -> keep
        "live_r0_g1_p200_i2.kvp", // other live pid -> keep
        "live_r0_g1_p300_i3.kvp", // dead pid -> sweep
        "live_r1_g4_p301_i9.kvp", // dead pid -> sweep
    }) |n| {
        var nb: NameBuf = undefined;
        const fd = try st.openNoFollow(try nameZ(&nb, "{s}", .{n}), .{ .ACCMODE = .WRONLY, .CREAT = true });
        _ = c.close(fd);
    }

    const FakePid = struct {
        fn alive(pid: u32) bool {
            return pid == 200;
        }
    };
    const removed = sweepDeadLiveDir(testing.allocator, st.dir_fd.?, 100, FakePid.alive);
    try testing.expectEqual(@as(u32, 2), removed);
    try testing.expect(pathExists(root, "live_r0_g1.kvp"));
    try testing.expect(pathExists(root, "live_r0_g1_p100_i1.kvp"));
    try testing.expect(pathExists(root, "live_r0_g1_p200_i2.kvp"));
    try testing.expect(!pathExists(root, "live_r0_g1_p300_i3.kvp"));
    try testing.expect(!pathExists(root, "live_r1_g4_p301_i9.kvp"));
}

test "store: gcDir sweep_live preserves active PID-scoped live deltas of current and alive PIDs" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var rbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rbuf);
    var gov: governor_mod.Governor = .{};

    var st1 = try Store.open(testing.allocator, root, .{
        .page_bytes = page_bytes,
        .layers = 2,
        .max_pages = 32,
        .gov = &gov,
        .verify_reads = true,
        .live_instance_id = nextLiveInstanceId(),
    });
    defer st1.close();
    var st2 = try Store.open(testing.allocator, root, .{
        .page_bytes = page_bytes,
        .layers = 2,
        .max_pages = 32,
        .gov = &gov,
        .verify_reads = true,
        .live_instance_id = nextLiveInstanceId(),
    });
    defer st2.close();

    const d1 = try st1.createDelta(0, 1, null, 0);
    var d1_active = true;
    defer if (d1_active) d1.abandon();
    const d1_name = try testing.allocator.dupe(u8, d1.liveName());
    defer testing.allocator.free(d1_name);

    var page: [page_bytes]u8 = undefined;
    fillPage(&page, 0, 0);
    var crc: [1]u32 = undefined;
    const wr = try d1.appendPages(&.{&page}, &crc, true);
    d1.commit(0, 0, wr.first_file_idx, crc[0]);

    var nb: NameBuf = undefined;
    const alive_other = "live_r1_g2_p1_i999.kvp";
    const dead_other = "live_r2_g3_p4294967295_i77.kvp";
    for ([_][]const u8{ alive_other, dead_other }) |n| {
        const fd = try st2.openNoFollow(try nameZ(&nb, "{s}", .{n}), .{ .ACCMODE = .WRONLY, .CREAT = true });
        _ = c.close(fd);
    }

    _ = try gcDir(testing.allocator, st2.dir_fd.?, &.{}, &.{}, true);

    try testing.expect(!pathExists(root, dead_other));
    try testing.expect(pathExists(root, alive_other));
    try testing.expect(pathExists(root, d1_name));

    _ = try d1.seal(42);
    d1.destroy();
    d1_active = false;
    try testing.expect(pathExists(root, "e42.kvp") and pathExists(root, "e42.kvi"));
}

test "store: liveOwns matches pid and instance_id when specified" {
    const legacy: []const LiveRef = &.{.{ .req_slot = 1, .req_gen = 2 }};
    try testing.expect(liveOwns(legacy, "live_r1_g2.kvp"));
    try testing.expect(!liveOwns(legacy, "live_r1_g2_p100_i7.kvp"));

    const scoped: []const LiveRef = &.{.{ .req_slot = 1, .req_gen = 2, .pid = 100, .instance_id = 7 }};
    try testing.expect(liveOwns(scoped, "live_r1_g2_p100_i7.kvp"));
    try testing.expect(!liveOwns(scoped, "live_r1_g2_p100_i8.kvp"));
    try testing.expect(!liveOwns(scoped, "live_r1_g2_p200_i7.kvp"));
    try testing.expect(!liveOwns(scoped, "live_r1_g2.kvp"));
}

test "store: chained Delta.seal past max_chain_depth flattens cleanly and reopens (V2-18)" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var rbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rbuf);
    var gov: governor_mod.Governor = .{};
    var st = try testStore(root, &gov); // layers = 3 (layer 2 left sparse on purpose)
    defer st.close();

    // Build max_chain_depth + 2 = 10 chained turns, each adding 1 page on layers 0 and 1 (layer 2 sparse).
    const total_turns: u32 = max_chain_depth + 2;
    var turn: u32 = 0;
    while (turn < total_turns) : (turn += 1) {
        const prev_base: ?*Base = if (turn == 0) null else try st.openBase(turn);
        const d = try st.createDelta(0, turn + 1, prev_base, turn);
        defer d.destroy();
        for (0..2) |l| _ = try writePages(d, @intCast(l), turn, 1, true);
        _ = try d.seal(turn + 1);
    }

    // Turn 8 (id=8) sits at max_chain_depth, turn 9 (id=9) flattened to depth 1, turn 10 (id=10) chains at depth 2.
    const b8 = try st.openBase(max_chain_depth);
    defer b8.close();
    try testing.expectEqual(max_chain_depth, b8.chainDepth());

    const b9 = try st.openBase(max_chain_depth + 1);
    defer b9.close();
    try testing.expectEqual(@as(u32, 1), b9.chainDepth());
    try testing.expectEqual(@as(u64, 0), b9.base_entry_id);
    for (0..2) |l| {
        for (0..max_chain_depth + 1) |p| try expectBasePage(b9, &st, @intCast(l), @intCast(p));
    }
    try testing.expect(b9.locate(2, 0) == null);

    const b10 = try st.openBase(total_turns);
    defer b10.close();
    try testing.expectEqual(@as(u32, 2), b10.chainDepth());
    for (0..2) |l| {
        for (0..total_turns) |p| try expectBasePage(b10, &st, @intCast(l), @intCast(p));
    }

    // Reusing an ancestor's entry_id (depth-2 base `b10` -> parent `b9` has entry_id = max_chain_depth + 1)
    // must flatten instead of writing a cyclic chain.
    const ancestor_id: u64 = max_chain_depth + 1;
    const reuse_base = try st.openBase(total_turns);
    const d_reuse = try st.createDelta(0, total_turns + 1, reuse_base, total_turns);
    defer d_reuse.destroy();
    for (0..2) |l| _ = try writePages(d_reuse, @intCast(l), total_turns, 1, true);
    _ = try d_reuse.seal(ancestor_id);
    const b_reused = try st.openBase(ancestor_id);
    defer b_reused.close();
    try testing.expectEqual(@as(u32, 1), b_reused.chainDepth());
    try testing.expectEqual(@as(u64, 0), b_reused.base_entry_id);
    for (0..2) |l| {
        for (0..total_turns + 1) |p| try expectBasePage(b_reused, &st, @intCast(l), @intCast(p));
    }
}

test "store: Delta.appendPages respects 256 KiB pwrite cap when page_bytes > max_pwrite_bytes (V2-30)" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var rbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rbuf);
    var gov: governor_mod.Governor = .{};
    const big_page_bytes: u32 = governor_mod.max_pwrite_bytes + 4096;
    var st = try Store.open(testing.allocator, root, .{
        .page_bytes = big_page_bytes,
        .layers = 1,
        .max_pages = 8,
        .gov = &gov,
        .verify_reads = true,
    });
    defer st.close();

    const d = try st.createDelta(0, 1, null, 0);
    defer d.destroy();
    const p0 = try testing.allocator.alloc(u8, big_page_bytes);
    defer testing.allocator.free(p0);
    const p1 = try testing.allocator.alloc(u8, big_page_bytes);
    defer testing.allocator.free(p1);
    fillPage(p0, 0, 0);
    fillPage(p1, 0, 1);

    // Yield check while P0 is active.
    gov.enterP0();
    var crcs: [2]u32 = undefined;
    const yr = try d.appendPages(&.{ p0, p1 }, &crcs, false);
    try testing.expect(yr.yielded);
    try testing.expectEqual(@as(usize, 0), yr.written);
    try testing.expectEqual(@as(u32, 0), d.file_pages);
    gov.exitP0();

    // Non-forced write of two >256 KiB pages must split each write into <= 256 KiB chunks.
    const wr = try d.appendPages(&.{ p0, p1 }, &crcs, false);
    try testing.expectEqual(@as(usize, 2), wr.written);
    try testing.expect(!wr.yielded);
    try testing.expectEqual(@as(u64, governor_mod.max_pwrite_bytes), st.max_chunk_bytes.load(.monotonic));
    try testing.expectEqual(@as(u64, 4), st.pwrites.load(.monotonic));
    try testing.expectEqual(@as(u64, 2 * @as(u64, big_page_bytes)), st.bytes_written.load(.monotonic));
    d.commit(0, 0, wr.first_file_idx, crcs[0]);
    d.commit(0, 1, wr.first_file_idx + 1, crcs[1]);

    const got = try testing.allocator.alloc(u8, big_page_bytes);
    defer testing.allocator.free(got);
    try d.readAt(d.locate(0, 0).?, got);
    try testing.expectEqualSlices(u8, p0, got);
    try d.readAt(d.locate(0, 1).?, got);
    try testing.expectEqualSlices(u8, p1, got);
}
