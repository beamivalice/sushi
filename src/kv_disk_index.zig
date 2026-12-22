//! SSD prefix cache index lifecycle: manifest I/O, scan, poisoning, writer failure harvesting,
//! budget/GC/cut, held-point list operations, and point bequeathing.
//!
//! Strictly acyclic host-tier leaf (Rank 3): never imports `kv_disk_cache.zig`, `kv_disk_restore.zig`,
//! `kv_disk_persist.zig`, `mlx.zig`, `trunk.zig`, or `arch/prefix.zig`.

const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const builtin = @import("builtin");
const cache_stats = @import("cache_stats.zig");
const io_util = @import("io_util.zig");
const log = @import("log.zig");
const disk_placement = @import("disk_placement.zig");
const disk_format = @import("disk_format.zig");
const kv_disk_fs = @import("kv_disk_fs.zig");
const types = @import("kv_disk_types.zig");
const kv_store = @import("kv_offload/store.zig");
const expectError = @import("test_expect.zig").expectError;

const IndexEntry = types.IndexEntry;
const HeldPoint = types.HeldPoint;
const SideSeg = types.SideSeg;
const RingFile = types.RingFile;
const SpecMeta = types.SpecMeta;
const MIN_PERSIST_TOKENS = types.MIN_PERSIST_TOKENS;
const mib = types.mib;
const commonPrefixLen = types.commonPrefixLen;
const commitShares = types.commitShares;

/// Monotonic TTL for cached volume-space probes on hot store paths (30 s).
pub const BUDGET_PROBE_TTL_MS: i64 = 30 * 1000;
/// Headroom below `max_bytes` within which every store probes live volume space.
pub const BUDGET_PROBE_NEAR_CAP_BYTES: u64 = 2 * 1024 * 1024 * 1024;
pub const metaVersionFor = disk_format.metaVersionFor;

pub const cut_write_failures_cell = shared_cell.Shared(std.atomic.Value(u64), "kv_disk_index_cut_write_failures", .init(0));

/// Number of `cutEntryTo` persistence failures (`tokens.bin` or `meta.json`) that triggered entry removal.
pub fn cutWriteFailures() u64 {
    return cut_write_failures_cell.get().load(.monotonic);
}

/// Rate-limit failure warnings: log on the first failure, powers of two up to 1024, then every 1024th.
fn shouldWarnFailure(count: u64) bool {
    if (count == 0) return false;
    if (count <= 1024) return (count & (count - 1)) == 0;
    return count % 1024 == 0;
}

/// Readers of sealed page-offload sidecars, by entry id: a restore pins the entry it reads in place for as long as
/// its request lives, so the byte budget, `/v1/cache/clear` and a cut leave those files alone. A table, not a single
/// `restoring` key: `c > 1` requests restore from the same or different entries at once. Thread-safe: a reader may
/// unpin from a different thread than the one that evicts.
pub const KvpPins = struct {
    pub const capacity = 64;
    mu: std.Io.Mutex = .init,
    owner: std.atomic.Value(std.Thread.Id) = .init(0),
    /// Set atomically when a non-owner worker thread drops the last reader of an entry,
    /// so the owner's next entry retries any deferred budget enforcement (`DiskRestoreLedger.last_owner_retry`).
    worker_unpinned: std.atomic.Value(bool) = .init(false),
    ids: [capacity]u64 = @splat(0),
    counts: [capacity]u32 = @splat(0),
    used: usize = 0,

    fn io() std.Io {
        return std.Io.Threaded.global_single_threaded.io();
    }

    pub fn pin(self: *KvpPins, id: u64) error{TooManyKvpReaders}!void {
        self.mu.lockUncancelable(io());
        defer self.mu.unlock(io());
        for (self.ids[0..self.used], self.counts[0..self.used]) |slot, *n| {
            if (slot == id) {
                // Guard against u32 reader-count wrap (`DiskRestoreLedger.reader_limit`).
                if (n.* == std.math.maxInt(u32)) return error.TooManyKvpReaders;
                n.* += 1;
                return;
            }
        }
        if (self.used == capacity) return error.TooManyKvpReaders;
        self.ids[self.used] = id;
        self.counts[self.used] = 1;
        self.used += 1;
    }

    /// Releases one reader of `id`; true when that was the last.
    pub fn unpin(self: *KvpPins, id: u64) bool {
        self.mu.lockUncancelable(io());
        defer self.mu.unlock(io());
        for (self.ids[0..self.used], 0..) |slot, i| {
            if (slot != id) continue;
            std.debug.assert(self.counts[i] > 0);
            self.counts[i] -= 1;
            if (self.counts[i] != 0) return false;
            self.used -= 1;
            self.ids[i] = self.ids[self.used];
            self.counts[i] = self.counts[self.used];
            return true;
        }
        return false;
    }

    pub fn count(self: *KvpPins, id: u64) u32 {
        self.mu.lockUncancelable(io());
        defer self.mu.unlock(io());
        for (self.ids[0..self.used], self.counts[0..self.used]) |slot, n| if (slot == id) return n;
        return 0;
    }

    pub fn any(self: *KvpPins) bool {
        self.mu.lockUncancelable(io());
        defer self.mu.unlock(io());
        return self.used != 0;
    }

    /// The pinned ids, copied out (the table moves under other threads).
    pub fn snapshot(self: *KvpPins, out: *[capacity]u64) []const u64 {
        self.mu.lockUncancelable(io());
        defer self.mu.unlock(io());
        @memcpy(out[0..self.used], self.ids[0..self.used]);
        return out[0..self.used];
    }
};

/// Whether `items[idx]` may not be evicted for room: a reader holds its sidecar, or another entry's sidecar chains on it.
pub fn kvpBlockedIn(items: []const IndexEntry, pinned: []const u64, idx: usize) bool {
    const id = items[idx].id;
    if (std.mem.indexOfScalar(u64, pinned, id) != null) return true;
    if (items[idx].kvp_bytes == 0) return false;
    for (items, 0..) |*o, i| {
        if (i != idx and o.kvp_base == id and o.kvp_bytes > 0) return true;
    }
    return false;
}

/// A restore's read-only hold on an entry's sidecar: the pin plus both files open (`O_NOFOLLOW`, `F_NOCACHE=1`,
/// `F_RDAHEAD=0`). Close it with `closeKvpBase` when the request ends.
pub const KvpBase = struct {
    entry_id: u64,
    kvp_fd: c_int,
    kvi_fd: c_int,
    kvp_bytes: u64,
    kvi_bytes: u64,
    /// The sealed entry these pages chain on (0 = none): its pages are read through it.
    base_entry_id: u64,
    base_pages: u32,
};

pub const KvpError = error{ KvpEntryNotFound, KvpSizeMismatch, KvpBaseMissing, TooManyKvpReaders } || kv_store.Error;

/// Stack-buffered path builder for one entry directory (`<root>/e<id>/...`).
/// Formats `<root>/e<id>/` once into `buf` and writes only the filename tail in place,
/// eliminating heap allocation and OOM fallback guesses on entry path construction.
pub const EntryPath = struct {
    buf: [std.fs.max_path_bytes]u8 = undefined,
    prefix_len: usize,

    pub fn init(root: []const u8, id: u64) error{NameTooLong}!EntryPath {
        var self: EntryPath = .{ .prefix_len = 0 };
        const pre = std.fmt.bufPrint(&self.buf, "{s}/e{d}/", .{ root, id }) catch return error.NameTooLong;
        self.prefix_len = pre.len;
        return self;
    }

    /// `<root>/e<id>/` (with trailing slash; for writer prefix fencing/draining).
    pub fn dirSlash(self: *const EntryPath) []const u8 {
        return self.buf[0..self.prefix_len];
    }

    /// `<root>/e<id>` (without trailing slash; for mkdir/deleteTree).
    pub fn dir(self: *const EntryPath) []const u8 {
        return self.buf[0 .. self.prefix_len - 1];
    }

    /// Formats `<root>/e<id>/<fmt>` in place; valid until the next formatting call on `self`.
    pub fn format(self: *EntryPath, comptime fmt: []const u8, args: anytype) error{NameTooLong}![]const u8 {
        const tail = std.fmt.bufPrint(self.buf[self.prefix_len..], fmt, args) catch return error.NameTooLong;
        return self.buf[0 .. self.prefix_len + tail.len];
    }

    /// `<root>/e<id>/<name>` in place; valid until the next formatting call on `self`.
    pub fn file(self: *EntryPath, name: []const u8) error{NameTooLong}![]const u8 {
        if (name.len > self.buf.len - self.prefix_len) return error.NameTooLong;
        @memcpy(self.buf[self.prefix_len..][0..name.len], name);
        return self.buf[0 .. self.prefix_len + name.len];
    }

    pub fn chunk(self: *EntryPath, idx: usize) error{NameTooLong}![]const u8 {
        return self.format("c{d:0>6}.safetensors", .{idx});
    }

    pub fn ssm(self: *EntryPath, pos: usize) error{NameTooLong}![]const u8 {
        return self.format("s{d:0>7}.safetensors", .{pos});
    }

    pub fn ring(self: *EntryPath, pos: usize) error{NameTooLong}![]const u8 {
        return self.format("r{d:0>7}.safetensors", .{pos});
    }

    pub fn grown(self: *EntryPath, idx1: usize) error{NameTooLong}![]const u8 {
        return self.format("g{d:0>5}.safetensors", .{idx1});
    }

    pub fn seg(self: *EntryPath, letter: u8, idx: usize) error{NameTooLong}![]const u8 {
        return self.format("{c}{d:0>5}.safetensors", .{ letter, idx });
    }
};

// ── Top-level T-independent index, manifest, QSA-trim, and budget helpers ──

/// On-disk bytes deleting an entry would free (`freed`) alongside its full on-disk logical size (`logical`),
/// excluding RAM-held restore points (which occupy 0 bytes on SSD).
pub const DiskSizeReport = struct { freed: u64, logical: u64 };

pub const ScannedSegs = struct { segs: []SideSeg, inherited: u32, own_bytes: u64 };

pub const LoadedEntry = struct { e: IndexEntry, mtime: i128 };

const QsaFileMeta = struct {
    ratio: u32 = 4,
    rows: ?u32 = null,
};

/// Deletes the plain-file `e<id>` records a `real` tier left under `root`: the content-addressed layer never
/// reads or frees them, and they are not converted. Runs under the root lock, before the first scan.
pub fn dropPlainRecordsAt(io: std.Io, allocator: std.mem.Allocator, root: []const u8) void {
    var d = std.Io.Dir.openDirAbsolute(io, root, .{ .iterate = true }) catch return;
    defer d.close(io);
    var names = std.ArrayList([]u8).empty;
    defer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }
    var it = d.iterate();
    while (it.next(io) catch null) |dent| {
        if (dent.kind != .directory or dent.name.len < 2 or dent.name[0] != 'e') continue;
        _ = std.fmt.parseInt(u64, dent.name[1..], 10) catch continue;
        const name = allocator.dupe(u8, dent.name) catch continue;
        names.append(allocator, name) catch allocator.free(name);
    }
    var seen = disk_placement.InodeSet.init(allocator);
    defer seen.deinit();
    var removed: usize = 0;
    var freed: u64 = 0;
    for (names.items) |name| {
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const abs = std.fmt.bufPrint(&buf, "{s}/{s}", .{ root, name }) catch continue;
        const bytes = disk_placement.dirBytes(io, abs, &seen);
        d.deleteTree(io, name) catch continue;
        removed += 1;
        freed += bytes;
    }
    if (removed > 0) log.info("[disk-cache] removed {d} plain-file entries ({d:.1} MB) from {s}: the content-addressed layer does not read them\n", .{
        removed,
        @as(f64, @floatFromInt(freed)) / (1024.0 * 1024.0),
        root,
    });
}

/// The `e<id>` this absolute path belongs to under `root`, or null.
pub fn entryIdFromRootPath(root: []const u8, path: []const u8) ?u64 {
    if (!std.mem.startsWith(u8, path, root)) return null;
    var rest = path[root.len..];
    if (rest.len == 0 or rest[0] != '/') return null;
    rest = rest[1..];
    if (rest.len < 2 or rest[0] != 'e') return null;
    rest = rest[1..];
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse rest.len;
    return std.fmt.parseInt(u64, rest[0..slash], 10) catch null;
}

/// Whether entry `id` is in `entries`, unpoisoned, with a restore point at `pos`.
pub fn entriesHoldPoint(entries: []const IndexEntry, id: u64, pos: usize) bool {
    if (pos > std.math.maxInt(u32)) return false;
    for (entries) |*e| {
        if (e.id != id) continue;
        return !e.poisoned and std.mem.indexOfScalar(u32, e.ssm_positions, @intCast(pos)) != null;
    }
    return false;
}

/// Mark one entry dead. `chunk_bytes` stays its billing estimate: the removal path credits what the
/// commit billed, and every whole-ness reader checks `poisoned` itself.
pub fn poisonIndexEntry(e: *IndexEntry, err_name: []const u8) void {
    e.poisoned = true;
    log.warn("  [disk-cache] e{d} invalidated ({s})\n", .{ e.id, err_name });
}

/// Is entry `id` poisoned, or absent from `entries`?
pub fn entryPoisonedIn(entries: []const IndexEntry, id: u64) bool {
    for (entries) |*e| {
        if (e.id == id) return e.poisoned;
    }
    return true;
}

/// Free everything an IndexEntry owns. Every removal path (deinit,
/// eviction, invalidation, scan-append failure, extend-replace) must go
/// through this so a new owned field can't leak on one of them.
pub fn freeIndexEntry(allocator: std.mem.Allocator, e: *IndexEntry) void {
    allocator.free(e.tokens);
    disk_format.freeOwned(u64, allocator, &e.chunk_bytes, &e.chunk_bytes_cap);
    disk_format.freeOwned(u32, allocator, &e.ssm_positions, &e.ssm_positions_cap);
    disk_format.freeOwned(u64, allocator, &e.ssm_bytes, &e.ssm_bytes_cap);
    disk_format.freeOwned(RingFile, allocator, &e.rings, &e.rings_cap);
    disk_format.freeOwned(u64, allocator, &e.grown, &e.grown_cap);
    allocator.free(e.spec_segs);
    allocator.free(e.qsa_segs);
}

fn statIfPath(fs: *const kv_disk_fs.Fs, path_res: error{NameTooLong}![]const u8) ?kv_disk_fs.Stat {
    const p = path_res catch return null;
    return fs.stat(p);
}

pub fn chunkOnDiskAt(fs: *const kv_disk_fs.Fs, root: []const u8, e: *const IndexEntry, chunk: u32) bool {
    if (chunk >= e.chunk_bytes.len) return true;
    var ep = EntryPath.init(root, e.id) catch return false;
    const cp = ep.chunk(chunk) catch return false;
    const st = fs.stat(cp) orelse return false;
    return st.size == e.chunk_bytes[chunk];
}

/// Does the filesystem agree with the index about entry `id`? One stat per chunk; catches
/// a byte that went missing with no failed write at all.
pub fn entryWholeOnDiskAt(fs: *const kv_disk_fs.Fs, root: []const u8, entries: []const IndexEntry, id: u64) bool {
    for (entries) |*e| {
        if (e.id != id) continue;
        if (e.poisoned) return false;
        var ep = EntryPath.init(root, id) catch return false;
        for (e.chunk_bytes, 0..) |want, i| {
            if (want == 0) return false;
            const cp = ep.chunk(i) catch return false;
            const st = fs.stat(cp) orelse return false;
            if (st.size != want) return false;
        }
        return true;
    }
    return false;
}

/// A manifest's segment list checked against the files: null unless every one is there at its size.
pub fn scanSegsAt(allocator: std.mem.Allocator, fs: *const kv_disk_fs.Fs, root: []const u8, id: u64, letter: u8, sm: disk_format.SegsMeta) ?ScannedSegs {
    var ep = EntryPath.init(root, id) catch return null;
    const list = allocator.alloc(SideSeg, sm.files.len) catch return null;
    var own: u64 = 0;
    for (sm.files, list, 0..) |fv, *dst, j| {
        const sg = disk_format.segItem(fv) orelse break;
        const pp = ep.seg(letter, j) catch break;
        if (fs.size(pp) != sg.bytes) break;
        dst.* = sg;
        if (j >= sm.inherited) own += sg.bytes;
    } else return .{ .segs = list, .inherited = @min(sm.inherited, @as(u32, @intCast(list.len))), .own_bytes = own };
    allocator.free(list);
    return null;
}

pub fn scanSegsOwnedAt(allocator: std.mem.Allocator, fs: *const kv_disk_fs.Fs, root: []const u8, id: u64, letter: u8, sm: disk_format.OwnedSegsMeta) ?ScannedSegs {
    var ep = EntryPath.init(root, id) catch return null;
    const list = allocator.alloc(SideSeg, sm.files.len) catch return null;
    var own: u64 = 0;
    for (sm.files, list, 0..) |sg_opt, *dst, j| {
        const sg = sg_opt orelse break;
        const pp = ep.seg(letter, j) catch break;
        if (fs.size(pp) != sg.bytes) break;
        dst.* = sg;
        if (j >= sm.inherited) own += sg.bytes;
    } else return .{ .segs = list, .inherited = @min(sm.inherited, @as(u32, @intCast(list.len))), .own_bytes = own };
    allocator.free(list);
    return null;
}

/// Largest persisted SSM checkpoint position ≤ `limit` in an ascending slice; null when none qualifies.
pub fn highestSsmPosInSlice(ssm_positions: []const u32, limit: u32) ?u32 {
    var best: ?u32 = null;
    for (ssm_positions) |p| {
        if (p > limit) break; // sorted ascending
        best = p;
    }
    return best;
}

pub fn heldIndexIn(held: []const HeldPoint, id: u64, pos: u32) ?usize {
    for (held, 0..) |h, i| if (h.id == id and h.pos == pos) return i;
    return null;
}

/// Bytes deleting `e`'s directory returns to the volume: its non-chunk files plus every
/// chunk file nobody else links (`nlink == 1`). The filesystem is the refcount. Reads only.
pub fn bytesFreedByRemovingAt(fs: *const kv_disk_fs.Fs, root: []const u8, e: *const IndexEntry) u64 {
    var ep_opt: ?EntryPath = EntryPath.init(root, e.id) catch null;
    var freed: u64 = @as(u64, e.tokens.len) * 4 + e.spec_bytes + e.kvp_bytes;
    for ([_][]const SideSeg{ e.spec_segs, e.qsa_segs }, [_]u32{ e.spec_segs_inherited, e.qsa_segs_inherited }, "pq") |segs, inh, letter| {
        for (segs, 0..) |sg, j| {
            const st = if (ep_opt) |*ep| statIfPath(fs, ep.seg(letter, j)) else null;
            if (st) |s| {
                if (s.nlink <= 1) freed += s.size;
            } else if (j >= inh) {
                freed += sg.bytes;
            }
        }
    }
    for (e.ssm_positions, e.ssm_bytes) |pos, b| {
        const st = if (ep_opt) |*ep| statIfPath(fs, ep.ssm(pos)) else null;
        if (st) |s| {
            if (s.nlink <= 1) freed += s.size;
        } else {
            freed += b;
        }
    }
    for (e.grown, 0..) |gb, i| {
        const st = if (ep_opt) |*ep| statIfPath(fs, ep.grown(i + 1)) else null;
        if (st) |s| {
            if (s.nlink <= 1) freed += s.size;
        } else if (i >= e.inherited_grown) {
            freed += gb;
        }
    }
    for (e.rings) |r| freed += r.bytes;
    if (e.qsa_history_bytes > 0) {
        const st = if (ep_opt) |*ep| statIfPath(fs, ep.file("qsa.safetensors")) else null;
        if (st) |s| {
            if (s.nlink <= 1) freed += s.size;
        } else if (!e.inherited_qsa) {
            freed += e.qsa_history_bytes;
        }
    }
    for (e.chunk_bytes, 0..) |cb, i| {
        const st = if (ep_opt) |*ep| statIfPath(fs, ep.chunk(i)) else null;
        if (st) |s| {
            if (s.nlink <= 1) freed += s.size;
        } else if (i >= e.inherited_chunks) {
            freed += cb;
        }
    }
    return freed;
}

/// On-disk bytes deleting `e` would free (`freed`) alongside `e`'s full on-disk logical size (`logical`), excluding
/// RAM-held restore points (which occupy 0 bytes on SSD). Used by `evictionVictim` so neither RAM-held points nor
/// scan-order-dependent `e.bytes` can misclassify a linked donor.
pub fn diskBytesFreedAndLogicalAt(fs: *const kv_disk_fs.Fs, root: []const u8, held: []const HeldPoint, e: *const IndexEntry) DiskSizeReport {
    var ep_opt: ?EntryPath = EntryPath.init(root, e.id) catch null;
    const own_base: u64 = @as(u64, e.tokens.len) * 4 + e.spec_bytes + e.kvp_bytes;
    var freed: u64 = own_base;
    var logical: u64 = own_base;
    for ([_][]const SideSeg{ e.spec_segs, e.qsa_segs }, [_]u32{ e.spec_segs_inherited, e.qsa_segs_inherited }, "pq") |segs, inh, letter| {
        for (segs, 0..) |sg, j| {
            const st = if (ep_opt) |*ep| statIfPath(fs, ep.seg(letter, j)) else null;
            if (st) |s| {
                logical += s.size;
                if (s.nlink <= 1) freed += s.size;
            } else {
                logical += sg.bytes;
                if (j >= inh) freed += sg.bytes;
            }
        }
    }
    for (e.ssm_positions, e.ssm_bytes) |pos, b| {
        // A point held in RAM occupies no SSD bytes; removing `e` frees nothing on SSD for it.
        if (heldIndexIn(held, e.id, pos) != null) continue;
        const st = if (ep_opt) |*ep| statIfPath(fs, ep.ssm(pos)) else null;
        if (st) |s| {
            logical += s.size;
            if (s.nlink <= 1) freed += s.size;
        } else {
            logical += b;
            freed += b;
        }
    }
    for (e.grown, 0..) |gb, i| {
        const st = if (ep_opt) |*ep| statIfPath(fs, ep.grown(i + 1)) else null;
        if (st) |s| {
            logical += s.size;
            if (s.nlink <= 1) freed += s.size;
        } else {
            logical += gb;
            if (i >= e.inherited_grown) freed += gb;
        }
    }
    for (e.rings) |r| {
        logical += r.bytes;
        freed += r.bytes;
    }
    if (e.qsa_history_bytes > 0) {
        const st = if (ep_opt) |*ep| statIfPath(fs, ep.file("qsa.safetensors")) else null;
        if (st) |s| {
            logical += s.size;
            if (s.nlink <= 1) freed += s.size;
        } else {
            logical += e.qsa_history_bytes;
            if (!e.inherited_qsa) freed += e.qsa_history_bytes;
        }
    }
    for (e.chunk_bytes, 0..) |cb, i| {
        const st = if (ep_opt) |*ep| statIfPath(fs, ep.chunk(i)) else null;
        if (st) |s| {
            logical += s.size;
            if (s.nlink <= 1) freed += s.size;
        } else {
            logical += cb;
            if (i >= e.inherited_chunks) freed += cb;
        }
    }
    return .{ .freed = freed, .logical = logical };
}

/// Logical bytes billed in `total_bytes` for restore points currently held in RAM (0 bytes on SSD).
pub fn heldListedBytesOf(entries: []const IndexEntry, held: []const HeldPoint) u64 {
    if (held.len == 0) return 0;
    var n: u64 = 0;
    for (entries) |*e| {
        for (e.ssm_positions, e.ssm_bytes) |pos, cb| {
            if (heldIndexIn(held, e.id, pos) != null) n +|= cb;
        }
    }
    return n;
}

/// The record a tier over its cap by `need` bytes gives up: never the most recently used, which a commit in flight
/// is writing. The least recently used whose removal makes room: one that frees `need`, or at least half of its
/// own logical on-disk bytes. A record whose chunks an heir links frees little, and removing it costs a conversation
/// for no room, so it goes only where no other makes room: then the one that frees most, then the least recently used,
/// so the tier always comes down to one record (`enforceBudget` cuts that one). Null with one record or none.
pub fn evictionVictimIn(
    fs: *const kv_disk_fs.Fs,
    root: []const u8,
    items: []const IndexEntry,
    held: []const HeldPoint,
    restoring_id: ?u64,
    need: u64,
    kvp_pinned: []const u64,
) ?usize {
    if (items.len < 2) return null;
    var newest: usize = 0;
    for (items, 0..) |*e, i| {
        if (e.last_used > items[newest].last_used) newest = i;
    }
    var roomy: ?usize = null;
    var most: ?usize = null;
    var most_freed: u64 = 0;
    var oldest: ?usize = null;
    for (items, 0..) |*e, i| {
        if (i == newest or (restoring_id != null and restoring_id.? == e.id)) continue;
        // A reader holds its page sidecar, or another sidecar chains on it: going would break a live restore.
        if (kvpBlockedIn(items, kvp_pinned, i)) continue;
        if (oldest == null or e.last_used < items[oldest.?].last_used) oldest = i;
        const rep = diskBytesFreedAndLogicalAt(fs, root, held, e);
        if (rep.freed == 0) continue;
        if ((rep.freed >= need or rep.freed >= rep.logical / 2) and (roomy == null or e.last_used < items[roomy.?].last_used)) roomy = i;
        if (most == null or rep.freed > most_freed or (rep.freed == most_freed and e.last_used < items[most.?].last_used)) {
            most = i;
            most_freed = rep.freed;
        }
    }
    return roomy orelse most orelse oldest;
}

/// Number of row segments (`e.grown`) needed after cutting `e` to `p`: shared between `cutBytes` and `cutEntryTo`
/// so budget estimation and actual deletion never disagree.
fn keepGrownForCut(e: *const IndexEntry, p: u32) usize {
    if (e.grown.len == 0 or e.grown_span == 0) return 0;
    var top: u32 = if (e.ssm_positions.len == 0) p else 0;
    for (e.ssm_positions) |pos| {
        if (pos <= p) top = @max(top, pos);
    }
    return @min(top / e.grown_span, e.grown.len);
}

/// What `e` bills on disk after a cut to `p`: the on-disk files it keeps at the sizes it billed them (excluding
/// RAM-held points, which occupy 0 bytes on SSD), its spec state and its token tail gone. When `e` is the sole
/// resident and `total_bytes > e.bytes` (inherited files whose donor was evicted still live in `total_bytes`),
/// compute against `total_bytes` dropping all files past `p` so `entryCutTarget` matches what `cutEntryTo`
/// actually leaves on disk (`budgetBytes`).
pub fn cutBytesFor(
    chunk_tokens: u32,
    entries_len: usize,
    total_bytes: u64,
    held: []const HeldPoint,
    e: *const IndexEntry,
    p: u32,
) u64 {
    const sole_with_inherited = entries_len == 1 and total_bytes > e.bytes;
    var b: u64 = if (sole_with_inherited) total_bytes else e.bytes;
    const keep: usize = @min((@as(usize, p) + chunk_tokens - 1) / chunk_tokens, e.chunk_bytes.len);
    for (e.chunk_bytes[keep..], keep..) |cb, i| {
        if (sole_with_inherited or i >= e.inherited_chunks) b -|= cb;
    }
    for (e.ssm_positions, e.ssm_bytes) |pos, cb| {
        if (pos > p or heldIndexIn(held, e.id, pos) != null) b -|= cb;
    }
    for (e.rings) |r| {
        if (r.pos > p) b -|= r.bytes;
    }
    const keep_grown = keepGrownForCut(e, p);
    if (e.grown.len > 0 and e.grown_span > 0) {
        for (e.grown[keep_grown..], keep_grown..) |gb, i| {
            if (sole_with_inherited or i >= e.inherited_grown) b -|= gb;
        }
    }
    b -|= e.spec_bytes;
    const spec_inh = if (sole_with_inherited) 0 else @min(e.spec_segs_inherited, e.spec_segs.len);
    for (e.spec_segs[spec_inh..]) |sg| b -|= sg.bytes;
    b -|= @as(u64, e.tokens.len -| p) * 4;
    return b;
}

/// The highest restore point of `e` whose kept files fit `max_bytes`: a ring or checkpoint point, or a
/// chunk boundary on plain attention. Null when none does.
pub fn entryCutTargetFor(
    chunk_tokens: u32,
    max_bytes: u64,
    entries_len: usize,
    total_bytes: u64,
    held: []const HeldPoint,
    e: *const IndexEntry,
) ?u32 {
    var best: u32 = 0;
    if (e.rings.len > 0) {
        for (e.rings) |r| {
            if (r.pos < e.kv_len and r.pos > best and cutBytesFor(chunk_tokens, entries_len, total_bytes, held, e, r.pos) <= max_bytes) best = r.pos;
        }
    } else if (e.ssm_positions.len > 0) {
        for (e.ssm_positions) |p| {
            if (p < e.kv_len and p > best and cutBytesFor(chunk_tokens, entries_len, total_bytes, held, e, p) <= max_bytes) best = p;
        }
    } else {
        var k: usize = e.chunk_bytes.len;
        while (k > 0) : (k -= 1) {
            const p: u32 = @intCast(@min(@as(u64, k) * chunk_tokens, e.kv_len));
            if (p < e.kv_len and cutBytesFor(chunk_tokens, entries_len, total_bytes, held, e, p) <= max_bytes) {
                best = p;
                break;
            }
        }
    }
    return if (best >= MIN_PERSIST_TOKENS) best else null;
}

fn safetensorsDtypeBytes(dtype: []const u8) ?usize {
    if (std.mem.eql(u8, dtype, "F32") or std.mem.eql(u8, dtype, "I32") or std.mem.eql(u8, dtype, "U32")) return 4;
    if (std.mem.eql(u8, dtype, "F16") or std.mem.eql(u8, dtype, "BF16") or std.mem.eql(u8, dtype, "I16") or std.mem.eql(u8, dtype, "U16")) return 2;
    if (std.mem.eql(u8, dtype, "I8") or std.mem.eql(u8, dtype, "U8") or std.mem.eql(u8, dtype, "BOOL")) return 1;
    if (std.mem.eql(u8, dtype, "F64") or std.mem.eql(u8, dtype, "I64") or std.mem.eql(u8, dtype, "U64")) return 8;
    return null;
}

fn isSafeQsaTensorKey(key: []const u8) bool {
    if (key.len == 0) return false;
    for (key) |c| {
        if (!std.ascii.isAlphanumeric(c) and c != '.' and c != '_') return false;
    }
    return true;
}

/// Pure-Zig safetensors slicer for `qsa.safetensors` during `cutEntryTo`:
/// - `.pooled` tensors are sliced from `pooled_raw` (either `qsa.safetensors` or the kept
///   cut segment `q{keep_segs}.safetensors`) to `tail_rows / ratio` blocks.
/// - `.aux` tensors live unsegmented in `aux_raw` (`qsa.safetensors`) as a trailing ring
///   holding logical rows `[old_rows - old_dim1, old_rows)`. They are sliced to
///   `[0 .. total_rows - old_ring_start)` when `total_rows > old_ring_start`, or omitted
///   when `total_rows <= old_ring_start` (retaining `.pooled` without serving stale tail rows).
/// Rewrites `__metadata__` with `qsa_rows = total_rows`. Returns null on any mismatch so the
/// caller falls back to full QSA invalidation.
fn buildTrimmedQsaSafetensors(
    allocator: std.mem.Allocator,
    pooled_raw: []const u8,
    aux_raw: []const u8,
    old_rows_opt: ?u32,
    total_rows: u32,
    tail_rows: u32,
    keep_segs: usize,
    ratio: u32,
) ?[]u8 {
    if (pooled_raw.len < 8 or aux_raw.len < 8 or total_rows == 0 or tail_rows == 0 or ratio == 0) return null;
    const pooled_hdr_len = std.mem.readInt(u64, pooled_raw[0..8], .little);
    if (pooled_hdr_len == 0 or pooled_hdr_len > 16 * 1024 * 1024) return null;
    const pooled_data_base = std.math.add(usize, 8, std.math.cast(usize, pooled_hdr_len) orelse return null) catch return null;
    if (pooled_data_base > pooled_raw.len) return null;

    var parsed_pooled = std.json.parseFromSlice(std.json.Value, allocator, pooled_raw[8..pooled_data_base], .{}) catch return null;
    defer parsed_pooled.deinit();
    if (parsed_pooled.value != .object) return null;

    const same_src = pooled_raw.ptr == aux_raw.ptr and pooled_raw.len == aux_raw.len;
    var parsed_aux: ?std.json.Parsed(std.json.Value) = null;
    defer if (parsed_aux) |*pa| pa.deinit();
    var aux_data_base: usize = pooled_data_base;
    if (!same_src) {
        const aux_hdr_len = std.mem.readInt(u64, aux_raw[0..8], .little);
        if (aux_hdr_len == 0 or aux_hdr_len > 16 * 1024 * 1024) return null;
        aux_data_base = std.math.add(usize, 8, std.math.cast(usize, aux_hdr_len) orelse return null) catch return null;
        if (aux_data_base > aux_raw.len) return null;
        parsed_aux = std.json.parseFromSlice(std.json.Value, allocator, aux_raw[8..aux_data_base], .{}) catch return null;
        if (parsed_aux.?.value != .object) return null;
    }

    const Slice = struct {
        key: []const u8,
        dtype: []const u8,
        dim0: u64,
        new_dim1: u64,
        tail_shape: []const std.json.Value,
        old_plane_bytes: usize,
        new_plane_bytes: usize,
        src_bytes: []const u8,
    };
    var slices = std.ArrayList(Slice).empty;
    defer slices.deinit(allocator);
    var total_data: usize = 0;

    const Slicer = struct {
        fn isExtraKvKey(key: []const u8) bool {
            return std.mem.endsWith(u8, key, ".xk") or std.mem.endsWith(u8, key, ".xv") or
                std.mem.endsWith(u8, key, ".xks") or std.mem.endsWith(u8, key, ".xkb") or
                std.mem.endsWith(u8, key, ".xvs") or std.mem.endsWith(u8, key, ".xvb");
        }

        fn appendFrom(
            alloc: std.mem.Allocator,
            out_slices: *std.ArrayList(Slice),
            out_total: *usize,
            raw: []const u8,
            data_base: usize,
            root_obj: std.json.ObjectMap,
            want_kind: enum { growing, aux },
            old_rows_in: ?u32,
            tot_rows: u32,
            t_rows: u32,
            k_segs: usize,
            rat: u32,
        ) bool {
            var it = root_obj.iterator();
            while (it.next()) |kv| {
                const key = kv.key_ptr.*;
                if (std.mem.eql(u8, key, "__metadata__")) continue;
                if (!isSafeQsaTensorKey(key)) return false;
                const is_pooled = std.mem.endsWith(u8, key, ".pooled");
                const is_extra_kv = isExtraKvKey(key);
                const is_aux = std.mem.endsWith(u8, key, ".aux");
                if (!is_pooled and !is_extra_kv and !is_aux) return false;
                if (want_kind == .growing and !is_pooled and !is_extra_kv) continue;
                if (want_kind == .aux and !is_aux) continue;

                if (kv.value_ptr.* != .object) return false;
                const obj = kv.value_ptr.*.object;

                const dtype_v = obj.get("dtype") orelse return false;
                if (dtype_v != .string) return false;
                const elem_bytes = safetensorsDtypeBytes(dtype_v.string) orelse return false;

                const shape_v = obj.get("shape") orelse return false;
                if (shape_v != .array or shape_v.array.items.len < 2) return false;
                const shape_items = shape_v.array.items;
                if (shape_items[0] != .integer or shape_items[0].integer <= 0) return false;
                if (shape_items[1] != .integer or shape_items[1].integer <= 0) return false;
                const dim0: u64 = @intCast(shape_items[0].integer);
                const old_dim1: u64 = @intCast(shape_items[1].integer);

                const new_dim1: u64 = if (is_pooled) blk: {
                    const nb = @as(u64, t_rows) / @as(u64, rat);
                    if (nb == 0) {
                        if (k_segs > 0) continue;
                        return false;
                    }
                    if (nb > old_dim1) return false;
                    break :blk nb;
                } else if (is_extra_kv) blk: {
                    if (t_rows == 0 or @as(u64, t_rows) > old_dim1) return false;
                    break :blk @as(u64, t_rows);
                } else blk: {
                    const old_rows = old_rows_in orelse return false;
                    if (old_rows < tot_rows or old_dim1 > old_rows) return false;
                    const old_ring_start: u64 = @as(u64, old_rows) - old_dim1;
                    if (@as(u64, tot_rows) <= old_ring_start) continue;
                    const keep = @as(u64, tot_rows) - old_ring_start;
                    if (keep == 0 or keep > old_dim1) return false;
                    break :blk keep;
                };

                var inner: u64 = elem_bytes;
                for (shape_items[2..]) |dim_v| {
                    if (dim_v != .integer or dim_v.integer <= 0) return false;
                    inner = std.math.mul(u64, inner, @intCast(dim_v.integer)) catch return false;
                }
                const old_plane_u64 = std.math.mul(u64, old_dim1, inner) catch return false;
                const new_plane_u64 = std.math.mul(u64, new_dim1, inner) catch return false;
                const old_total_u64 = std.math.mul(u64, dim0, old_plane_u64) catch return false;
                const new_total_u64 = std.math.mul(u64, dim0, new_plane_u64) catch return false;
                const old_plane_bytes = std.math.cast(usize, old_plane_u64) orelse return false;
                const new_plane_bytes = std.math.cast(usize, new_plane_u64) orelse return false;
                const old_total_bytes = std.math.cast(usize, old_total_u64) orelse return false;
                const new_total_bytes = std.math.cast(usize, new_total_u64) orelse return false;

                const offs_v = obj.get("data_offsets") orelse return false;
                if (offs_v != .array or offs_v.array.items.len != 2) return false;
                if (offs_v.array.items[0] != .integer or offs_v.array.items[1] != .integer) return false;
                if (offs_v.array.items[0].integer < 0 or offs_v.array.items[1].integer < offs_v.array.items[0].integer) return false;
                const off0 = std.math.cast(usize, offs_v.array.items[0].integer) orelse return false;
                const off1 = std.math.cast(usize, offs_v.array.items[1].integer) orelse return false;
                if (off1 - off0 < old_total_bytes) return false;
                const src_start = std.math.add(usize, data_base, off0) catch return false;
                const src_end = std.math.add(usize, src_start, old_total_bytes) catch return false;
                if (src_end > raw.len) return false;

                out_total.* = std.math.add(usize, out_total.*, new_total_bytes) catch return false;
                out_slices.append(alloc, .{
                    .key = key,
                    .dtype = dtype_v.string,
                    .dim0 = dim0,
                    .new_dim1 = new_dim1,
                    .tail_shape = shape_items[2..],
                    .old_plane_bytes = old_plane_bytes,
                    .new_plane_bytes = new_plane_bytes,
                    .src_bytes = raw[src_start..src_end],
                }) catch return false;
            }
            return true;
        }
    };

    if (!Slicer.appendFrom(allocator, &slices, &total_data, pooled_raw, pooled_data_base, parsed_pooled.value.object, .growing, old_rows_opt, total_rows, tail_rows, keep_segs, ratio)) {
        return null;
    }
    const aux_obj = if (parsed_aux) |pa| pa.value.object else parsed_pooled.value.object;
    if (!Slicer.appendFrom(allocator, &slices, &total_data, aux_raw, aux_data_base, aux_obj, .aux, old_rows_opt, total_rows, tail_rows, keep_segs, ratio)) {
        return null;
    }
    if (slices.items.len == 0) return null;

    std.mem.sortUnstable(Slice, slices.items, {}, struct {
        fn lt(_: void, a: Slice, b: Slice) bool {
            return std.mem.lessThan(u8, a.key, b.key);
        }
    }.lt);

    var hdr = std.ArrayList(u8).empty;
    defer hdr.deinit(allocator);
    hdr.print(allocator, "{{\"__metadata__\":{{\"qsa_ratio\":\"{d}\",\"qsa_rows\":\"{d}\"}}", .{ ratio, total_rows }) catch return null;
    var cur_off: usize = 0;
    for (slices.items) |sl| {
        const out_bytes = @as(usize, @intCast(sl.dim0)) * sl.new_plane_bytes;
        hdr.print(allocator, ",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}", .{ sl.key, sl.dtype, sl.dim0, sl.new_dim1 }) catch return null;
        for (sl.tail_shape) |dim_v| {
            hdr.print(allocator, ",{d}", .{dim_v.integer}) catch return null;
        }
        hdr.print(allocator, "],\"data_offsets\":[{d},{d}]}}", .{ cur_off, cur_off + out_bytes }) catch return null;
        cur_off += out_bytes;
    }
    hdr.append(allocator, '}') catch return null;
    while (hdr.items.len % 8 != 0) hdr.append(allocator, ' ') catch return null;

    const out_len = std.math.add(usize, 8 + hdr.items.len, total_data) catch return null;
    const out = allocator.alloc(u8, out_len) catch return null;
    std.mem.writeInt(u64, out[0..8], hdr.items.len, .little);
    @memcpy(out[8 .. 8 + hdr.items.len], hdr.items);
    var dst: usize = 8 + hdr.items.len;
    for (slices.items) |sl| {
        for (0..@as(usize, @intCast(sl.dim0))) |b| {
            const sp = b * sl.old_plane_bytes;
            @memcpy(out[dst .. dst + sl.new_plane_bytes], sl.src_bytes[sp .. sp + sl.new_plane_bytes]);
            dst += sl.new_plane_bytes;
        }
    }
    return out;
}

fn parseQsaMetaFromSafetensors(allocator: std.mem.Allocator, raw: []const u8) QsaFileMeta {
    var out: QsaFileMeta = .{};
    if (raw.len < 8) return out;
    const hdr_len = std.mem.readInt(u64, raw[0..8], .little);
    if (hdr_len == 0 or hdr_len > 16 * 1024 * 1024) return out;
    const data_base = std.math.add(usize, 8, std.math.cast(usize, hdr_len) orelse return out) catch return out;
    if (data_base > raw.len) return out;
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw[8..data_base], .{}) catch return out;
    defer parsed.deinit();
    if (parsed.value != .object) return out;
    const meta = parsed.value.object.get("__metadata__") orelse return out;
    if (meta != .object) return out;
    if (meta.object.get("qsa_ratio")) |rv| {
        if (rv == .string) {
            if (std.fmt.parseInt(u32, rv.string, 10)) |ratio| {
                if (ratio >= 1 and ratio <= 64) out.ratio = ratio;
            } else |_| {}
        }
    }
    if (meta.object.get("qsa_rows")) |rowv| {
        if (rowv == .string) {
            if (std.fmt.parseInt(u32, rowv.string, 10)) |rows| {
                if (rows > 0) out.rows = rows;
            } else |_| {}
        }
    }
    return out;
}

fn deletePathCountFreedFs(fs: *const kv_disk_fs.Fs, path: []const u8) u64 {
    const st = fs.stat(path) orelse return 0;
    if (!fs.deleteFileChecked(path)) return 0;
    return if (st.nlink <= 1) st.size else 0;
}

/// Bytes deleting `<dir_abs><name>` returns to the volume: its size when it is the last link, else 0.
pub fn deleteCountFreedFs(fs: *const kv_disk_fs.Fs, dir_abs: []const u8, name: []const u8) u64 {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&path_buf, "{s}{s}", .{ dir_abs, name }) catch return 0;
    return deletePathCountFreedFs(fs, path);
}

/// Trims `qsa.safetensors` (and any `q<j>.safetensors` segments) to `p` rows when
/// `cutEntryTo` shortens an entry below `e.qsa_history_rows`, or invalidates (unlinks)
/// them if trimming is not possible so stale rows past `p` never survive on disk.
fn trimOrInvalidateQsaOnCutAt(
    allocator: std.mem.Allocator,
    fs: *const kv_disk_fs.Fs,
    seg_span: u32,
    e: *IndexEntry,
    ep_dir: *const EntryPath,
    p: u32,
    freed: *u64,
    added: *u64,
) void {
    if (e.qsa_history_bytes == 0 and e.qsa_history_rows == 0 and e.qsa_segs.len == 0) return;
    const segs_exceed = e.qsa_segs.len > 0 and (seg_span == 0 or p == 0 or @as(u64, e.qsa_segs.len) * seg_span >= p);
    if (e.qsa_history_rows <= p and !segs_exceed) return;

    var ep_qsa = ep_dir.*;
    var ep_seg = ep_dir.*;
    const qpath = ep_qsa.file("qsa.safetensors") catch null;

    // Attempt lossless in-place trim so the cut entry stays restorable at <= p with zero stale tail rows.
    trim_blk: {
        if (p == 0 or qpath == null) break :trim_blk;
        if (e.qsa_segs.len > 0 and seg_span == 0) break :trim_blk;
        const qraw = fs.readSafetensorsAlloc(allocator, qpath.?, 64 * 1024 * 1024) orelse break :trim_blk;
        defer allocator.free(qraw);
        const meta = parseQsaMetaFromSafetensors(allocator, qraw);
        const keep_segs: usize = if (e.qsa_segs.len > 0)
            @min((@as(usize, p) - 1) / seg_span, e.qsa_segs.len)
        else
            0;
        const tail_rows: u32 = p - @as(u32, @intCast(keep_segs)) * seg_span;
        var seg_raw: ?[]u8 = null;
        defer if (seg_raw) |sr| allocator.free(sr);
        const pooled_raw: []const u8 = if (keep_segs == e.qsa_segs.len) qraw else blk: {
            const sp = ep_seg.seg('q', keep_segs) catch break :trim_blk;
            seg_raw = fs.readSafetensorsAlloc(allocator, sp, 64 * 1024 * 1024) orelse break :trim_blk;
            break :blk seg_raw.?;
        };
        const trimmed = buildTrimmedQsaSafetensors(allocator, pooled_raw, qraw, meta.rows, p, tail_rows, keep_segs, meta.ratio) orelse break :trim_blk;
        defer allocator.free(trimmed);
        const kept_segs: []SideSeg = if (keep_segs > 0)
            (allocator.dupe(SideSeg, e.qsa_segs[0..keep_segs]) catch break :trim_blk)
        else
            &.{};

        // Unlink old qsa.safetensors first so a hard-linked sibling's inode is never mutated.
        if (fs.stat(qpath.?)) |qst| {
            if (!fs.deleteFileChecked(qpath.?)) {
                if (keep_segs > 0) allocator.free(kept_segs);
                break :trim_blk;
            }
            if (qst.nlink <= 1) freed.* += qst.size;
        }
        const new_bytes = fs.saveSafetensorsBytesNow(qpath.?, trimmed, .qsa) catch {
            if (keep_segs > 0) allocator.free(kept_segs);
            // Old qsa.safetensors was already unlinked; fall through to full invalidation.
            if (!e.inherited_qsa) e.bytes -|= e.qsa_history_bytes;
            e.qsa_history_bytes = 0;
            e.qsa_history_rows = 0;
            e.inherited_qsa = false;
            e.qsa_has_pooled = false;
            break :trim_blk;
        };
        for (keep_segs..e.qsa_segs.len) |j| {
            if (ep_seg.seg('q', j)) |sp| freed.* += deletePathCountFreedFs(fs, sp) else |_| {}
            if (j >= e.qsa_segs_inherited) e.bytes -|= e.qsa_segs[j].bytes;
        }
        if (!e.inherited_qsa) e.bytes -|= e.qsa_history_bytes;
        e.bytes +|= new_bytes;
        added.* +|= new_bytes;
        allocator.free(e.qsa_segs);
        e.qsa_segs = kept_segs;
        e.qsa_segs_inherited = @min(e.qsa_segs_inherited, @as(u32, @intCast(keep_segs)));
        e.qsa_history_bytes = new_bytes;
        e.qsa_history_rows = p;
        e.inherited_qsa = false;
        return;
    }

    // Fallback: invalidate QSA files wholesale so zero stale rows past `p` survive.
    if (qpath) |qp| freed.* += deletePathCountFreedFs(fs, qp);
    for (0..e.qsa_segs.len) |j| {
        if (ep_seg.seg('q', j)) |sp| freed.* += deletePathCountFreedFs(fs, sp) else |_| {}
    }
    if (!e.inherited_qsa) e.bytes -|= e.qsa_history_bytes;
    const qsa_inh = @min(e.qsa_segs_inherited, e.qsa_segs.len);
    for (e.qsa_segs[qsa_inh..]) |sg| e.bytes -|= sg.bytes;
    allocator.free(e.qsa_segs);
    e.qsa_segs = &.{};
    e.qsa_segs_inherited = 0;
    e.qsa_history_bytes = 0;
    e.qsa_history_rows = 0;
    e.inherited_qsa = false;
    e.qsa_has_pooled = false;
}

fn billSharedPath(fs: *const kv_disk_fs.Fs, path_res: error{NameTooLong}![]const u8, missing: u64, seen: *std.AutoHashMap(u64, void)) u64 {
    const p = path_res catch return missing;
    return billSharedFile(fs, p, missing, seen);
}

/// What a scanned file adds to the bill: its size the first time its inode is seen, 0 after (hard links), `missing` if gone.
fn billSharedFile(fs: *const kv_disk_fs.Fs, path: []const u8, missing: u64, seen: *std.AutoHashMap(u64, void)) u64 {
    const st = fs.stat(path) orelse return missing;
    if (st.nlink <= 1) return st.size;
    const gop = seen.getOrPut(@intCast(st.inode)) catch return st.size;
    return if (gop.found_existing) 0 else st.size;
}

/// Re-bill a scanned entry's chunk files against the inodes already counted this scan: the
/// first entry to see an inode pays for it.
pub fn billChunksOnceAt(fs: *const kv_disk_fs.Fs, root: []const u8, e: *IndexEntry, seen: *std.AutoHashMap(u64, void)) void {
    var ep_opt: ?EntryPath = EntryPath.init(root, e.id) catch null;
    var billed: u64 = @as(u64, e.tokens.len) * 4 + e.spec_bytes;
    for ([_][]const SideSeg{ e.spec_segs, e.qsa_segs }, "pq") |segs, letter| {
        for (segs, 0..) |sg, j| {
            billed += if (ep_opt) |*ep| billSharedPath(fs, ep.seg(letter, j), sg.bytes, seen) else sg.bytes;
        }
    }
    for (e.ssm_positions, e.ssm_bytes) |pos, b| {
        billed += if (ep_opt) |*ep| billSharedPath(fs, ep.ssm(pos), b, seen) else b;
    }
    for (e.grown, 0..) |gb, i| {
        billed += if (ep_opt) |*ep| billSharedPath(fs, ep.grown(i + 1), gb, seen) else gb;
    }
    for (e.rings) |r| billed += r.bytes;
    if (e.qsa_history_bytes > 0) {
        const missing: u64 = if (e.inherited_qsa) 0 else e.qsa_history_bytes;
        billed += if (ep_opt) |*ep| billSharedPath(fs, ep.file("qsa.safetensors"), missing, seen) else missing;
    }
    for (e.chunk_bytes, 0..) |cb, i| {
        billed += if (ep_opt) |*ep| billSharedPath(fs, ep.chunk(i), cb, seen) else cb;
    }
    e.bytes = billed;
}

/// Decode a `tokens.bin` record: `raw` holds `tokens.len` little-endian u32 words. 8 tokens (32
/// bytes) per step as one 32-byte load and one 8-lane store; the byte order is the same on a
/// little-endian host, so every u32 (including `0x8000_0000` and `0xFFFF_FFFF`) is bit-exact.
fn decodeTokensLe(raw: []const u8, tokens: []u32) void {
    std.debug.assert(raw.len >= tokens.len * 4);
    var i: usize = 0;
    if (builtin.cpu.arch.endian() == .little) {
        while (i + 8 <= tokens.len) : (i += 8) {
            const bytes: @Vector(32, u8) = raw[i * 4 ..][0..32].*;
            const words: @Vector(8, u32) = @bitCast(bytes);
            tokens[i..][0..8].* = words;
        }
    }
    while (i < tokens.len) : (i += 1) {
        tokens[i] = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
    }
}

pub fn loadEntryAt(allocator: std.mem.Allocator, fs: *const kv_disk_fs.Fs, root: []const u8, tier_chunk_tokens: u32, id: u64) ?LoadedEntry {
    var ep = EntryPath.init(root, id) catch return null;
    const meta_path = ep.file("meta.json") catch return null;

    const stat = fs.stat(meta_path) orelse return null;
    const content = fs.readAlloc(allocator, meta_path, 64 * 1024) orelse return null;
    defer allocator.free(content);

    // v2 = pure-attention (no ssm field); v3 adds SSM checkpoints; v4
    // adds optional spec snapshots; v5 the in-checkpoint MTP head's QSA half; v6 inherited
    // chunks; v9 ring restore points; v10 the media identity; v11 row segments. All restore; a
    // lower-version entry just carries none of the newer state, and a pre-v10 one holds no media row.
    var man = disk_format.parseManifestSlice(allocator, content) orelse return null;
    defer man.deinit();
    // v6: the leading `inherited_chunks` chunk files are hard links into a donor's.
    const inherited_rec = man.inherited_chunks;
    var kv_len = man.kv_len;
    const n_tokens = man.tokens;
    const chunk_tokens = man.chunk_tokens;
    const chunk_bytes_items = man.chunk_bytes;

    // Chunk geometry must match this tier's configuration — a stale root
    // written under a different chunk size can't be extended coherently.
    if (chunk_tokens != tier_chunk_tokens) return null;
    if (kv_len == 0 or kv_len > n_tokens) return null;

    const n_chunks: u64 = std.math.divCeil(u64, kv_len, chunk_tokens) catch return null;
    if (chunk_bytes_items.len != n_chunks) return null;

    // Validate each chunk file's size against the recorded one. A kill -9
    // mid-flush truncates the chunk being (re)written while meta still
    // describes the previous valid state — restoring it would poison the
    // cache (live: MLX "invalid data offsets exceeding the size of the
    // file"). Clamp to the last contiguous valid chunk and salvage the
    // prefix.
    var valid_chunks: u64 = 0;
    while (valid_chunks < n_chunks) : (valid_chunks += 1) {
        const want = chunk_bytes_items[@intCast(valid_chunks)] orelse break;
        const cp = ep.chunk(valid_chunks) catch return null;
        const have = fs.size(cp) orelse break;
        if (have != want) break;
    }
    if (valid_chunks < n_chunks) {
        const salvaged = valid_chunks * chunk_tokens;
        log.info("  [disk-cache] e{d}: chunk {d} invalid — salvaging {d}/{d} tokens\n", .{ id, valid_chunks, salvaged, kv_len });
        kv_len = salvaged;
        if (kv_len < MIN_PERSIST_TOKENS) return null;
    }

    const chunk_bytes = allocator.alloc(u64, @intCast(valid_chunks)) catch return null;
    for (chunk_bytes, 0..) |*cb, i| cb.* = chunk_bytes_items[i].?;

    // Token record.
    const tokens_path = ep.file("tokens.bin") catch {
        allocator.free(chunk_bytes);
        return null;
    };
    const raw = fs.readAlloc(allocator, tokens_path, 64 * 1024 * 1024) orelse {
        allocator.free(chunk_bytes);
        return null;
    };
    defer allocator.free(raw);
    // Longer is an extend's append that died before its manifest landed: the first `n_tokens` are the record.
    const want_tok_bytes = std.math.mul(u64, n_tokens, 4) catch {
        allocator.free(chunk_bytes);
        return null;
    };
    if (raw.len < want_tok_bytes) {
        allocator.free(chunk_bytes);
        return null;
    }
    const tokens = allocator.alloc(u32, n_tokens) catch {
        allocator.free(chunk_bytes);
        return null;
    };
    decodeTokensLe(raw[0..@intCast(want_tok_bytes)], tokens);
    const inherited: u32 = @intCast(@min(inherited_rec, chunk_bytes.len));
    var total: u64 = @as(u64, tokens.len) * 4;
    for (chunk_bytes[inherited..]) |cb| total += cb;

    // v11 row segments, kept up to the first one whose file is missing or the wrong size: a restore point
    // leaning on a later segment is dropped below.
    var grown_recorded: []const ?u64 = &.{};
    var grown_valid: usize = 0;
    var grown_span: u32 = 0;
    var grown_rec_span: u32 = 1;
    var grown_inherited: u32 = 0;
    if (man.grown) |gm| grown_blk: {
        grown_recorded = gm.bytes;
        grown_rec_span = gm.span;
        grown_inherited = gm.inherited orelse break :grown_blk;
        for (grown_recorded, 1..) |bv, j| {
            const want = bv orelse break;
            const gp = ep.grown(j) catch break;
            const have = fs.size(gp) orelse break;
            if (have != want) break;
            grown_valid = j;
            total += have;
        }
        if (grown_valid > 0) grown_span = gm.span;
    }

    // v3 SSM checkpoints (v2 entries have no "ssm" field → pure-attention,
    // stays empty). Each file's size is validated against the recorded one
    // — the same kill -9 salvage as chunks: a position whose file mismatches
    // (or now sits beyond a salvaged-down kv_len) is dropped individually.
    var ssm_positions: []u32 = &[_]u32{};
    var ssm_bytes: []u64 = &[_]u64{};
    const had_ssm_listed = man.ssm.len > 0;
    var pos_list = std.ArrayList(u32).empty;
    defer pos_list.deinit(allocator);
    var byte_list = std.ArrayList(u64).empty;
    defer byte_list.deinit(allocator);
    for (man.ssm) |item| {
        const pos = item.pos;
        const szrec = item.bytes;
        if (pos == 0 or pos > kv_len) continue; // beyond the salvaged KV → unusable
        if (grown_recorded.len > 0 and pos / grown_rec_span > grown_valid) continue; // its rows are in a lost segment
        const sp = ep.ssm(pos) catch continue;
        const have = fs.size(sp) orelse continue;
        if (have != szrec) continue; // truncated mid-flush — drop this position
        pos_list.append(allocator, @intCast(pos)) catch continue;
        byte_list.append(allocator, szrec) catch {
            _ = pos_list.pop();
            continue;
        };
    }
    if (pos_list.items.len > 0) {
        // meta lists positions ascending, but re-sort defensively so
        // highestSsmPosAtOrBelow / retention can trust the order.
        const Pair = struct { pos: u32, bytes: u64 };
        const pairs = allocator.alloc(Pair, pos_list.items.len) catch {
            allocator.free(tokens);
            allocator.free(chunk_bytes);
            return null;
        };
        defer allocator.free(pairs);
        for (pairs, 0..) |*pr, i| pr.* = .{ .pos = pos_list.items[i], .bytes = byte_list.items[i] };
        std.mem.sort(Pair, pairs, {}, struct {
            fn lt(_: void, a: Pair, b: Pair) bool {
                return a.pos < b.pos;
            }
        }.lt);
        // Deduplicate positions defensively so a hand-edited manifest cannot double-bill or repeat entries.
        var unique_ssm: usize = 0;
        for (pairs) |pr| {
            if (unique_ssm == 0 or pairs[unique_ssm - 1].pos != pr.pos) {
                pairs[unique_ssm] = pr;
                unique_ssm += 1;
            }
        }
        const uniq_pairs = pairs[0..unique_ssm];
        const sp_arr = allocator.alloc(u32, uniq_pairs.len) catch {
            allocator.free(tokens);
            allocator.free(chunk_bytes);
            return null;
        };
        const sb_arr = allocator.alloc(u64, uniq_pairs.len) catch {
            allocator.free(sp_arr);
            allocator.free(tokens);
            allocator.free(chunk_bytes);
            return null;
        };
        for (uniq_pairs, 0..) |pr, i| {
            sp_arr[i] = pr.pos;
            sb_arr[i] = pr.bytes;
            total += pr.bytes;
        }
        ssm_positions = sp_arr;
        ssm_bytes = sb_arr;
    }
    // A hybrid entry (SSM listed in meta) whose checkpoints ALL failed
    // validation is unusable — KV without any SSM state can't restore a
    // recurrent arch (the RAM path resets to cold in that case too). Drop
    // it wholesale.
    if (had_ssm_listed and ssm_positions.len == 0) {
        log.info("  [disk-cache] e{d}: all SSM checkpoints invalid — dropping hybrid entry\n", .{id});
        allocator.free(tokens);
        allocator.free(chunk_bytes);
        return null;
    }

    // v9 ring restore points, salvaged per file like the SSM checkpoints. A ringed entry whose
    // files all fail restores nothing (its chunks lack the ringed layers): dropped wholesale.
    var rings: []RingFile = &.{};
    if (man.ring.len > 0) {
        var list = std.ArrayList(RingFile).empty;
        defer list.deinit(allocator);
        for (man.ring) |item| {
            const pos = item.pos;
            const rows = item.rows;
            const szrec = item.bytes;
            if (pos > kv_len or rows == 0 or rows > pos) continue;
            const rp = ep.ring(pos) catch continue;
            const have = fs.size(rp) orelse continue;
            if (have != szrec) continue; // truncated mid-flush — drop this position
            list.append(allocator, .{ .pos = pos, .rows = rows, .bytes = szrec }) catch continue;
        }
        std.mem.sort(RingFile, list.items, {}, struct {
            fn lt(_: void, a: RingFile, b: RingFile) bool {
                return a.pos < b.pos;
            }
        }.lt);
        var unique_rings: usize = 0;
        for (list.items) |r| {
            if (unique_rings == 0 or list.items[unique_rings - 1].pos != r.pos) {
                list.items[unique_rings] = r;
                unique_rings += 1;
            }
        }
        list.shrinkRetainingCapacity(unique_rings);
        rings = if (list.items.len == 0) &.{} else list.toOwnedSlice(allocator) catch &.{};
        if (rings.len == 0) {
            log.info("  [disk-cache] e{d}: no valid ring file — dropping ringed entry\n", .{id});
            allocator.free(tokens);
            allocator.free(chunk_bytes);
            allocator.free(ssm_positions);
            allocator.free(ssm_bytes);
            return null;
        }
        for (rings) |r| total += r.bytes;
    }

    var qsa_history_bytes: u64 = 0;
    var qsa_history_rows: u32 = 0;
    var inherited_qsa = false;
    var qsa_has_pooled = false;
    var qsa_segs: []SideSeg = &.{};
    var qsa_segs_inherited: u32 = 0;
    if (man.qsa_history) |qh| qh_blk: {
        const rec_bytes = qh.bytes;
        const rec_rows = qh.rows;
        const qp = ep.file("qsa.safetensors") catch break :qh_blk;
        const have = fs.size(qp) orelse break :qh_blk;
        if (have != rec_bytes) {
            log.info("  [disk-cache] e{d}: qsa history size mismatch — dropping the history\n", .{id});
            break :qh_blk;
        }
        if (qh.segs) |sm| {
            const got = scanSegsOwnedAt(allocator, fs, root, id, 'q', sm) orelse {
                log.info("  [disk-cache] e{d}: qsa history segment missing or short — dropping the history\n", .{id});
                break :qh_blk;
            };
            qsa_segs = got.segs;
            qsa_segs_inherited = got.inherited;
            total += got.own_bytes;
        }
        inherited_qsa = qh.inherited;
        qsa_has_pooled = qh.pooled;
        qsa_history_bytes = rec_bytes;
        qsa_history_rows = @min(rec_rows, @as(u32, @intCast(kv_len)));
        if (!inherited_qsa) total += rec_bytes;
    }

    // v4 spec snapshots: validated by recorded file size (kill -9
    // salvage), but a bad spec drops only the SPEC — a restore then
    // starts blind, which is today's v2/v3 behavior anyway.
    var spec_bytes: u64 = 0;
    var spec_mtp: ?SpecMeta = null;
    var spec_segs: []SideSeg = &.{};
    var spec_segs_inherited: u32 = 0;
    if (man.spec) |sc| parse_spec: {
        const rec_bytes = sc.bytes;
        // Spare segments a spec-less commit kept: no sidecar, no spec.
        const spare = rec_bytes == 0;
        if (!spare) {
            const sp = ep.file("spec.safetensors") catch break :parse_spec;
            const have = fs.size(sp) orelse break :parse_spec;
            if (have != rec_bytes) {
                log.info("  [disk-cache] e{d}: spec sidecar size mismatch — dropping the spec\n", .{id});
                break :parse_spec;
            }
        }
        // Every listed segment must be whole, or the history is not.
        var seg_total: u64 = 0;
        if (sc.segs) |sm| {
            const got = scanSegsOwnedAt(allocator, fs, root, id, 'p', sm) orelse {
                log.info("  [disk-cache] e{d}: spec segment missing or short — dropping the spec\n", .{id});
                break :parse_spec;
            };
            spec_segs = got.segs;
            spec_segs_inherited = got.inherited;
            seg_total = got.own_bytes;
        }
        if (spare) {
            total += seg_total;
            break :parse_spec;
        }
        spec_mtp = sc.mtp;
        if (spec_mtp == null) {
            allocator.free(spec_segs);
            spec_segs = &.{};
            spec_segs_inherited = 0;
            break :parse_spec;
        }
        spec_bytes = rec_bytes;
        total += rec_bytes + seg_total;
    }

    var vision_key: u64 = if (man.media) |md| md.key else 0;
    var media_start: ?u32 = if (man.media) |md| md.start else null;
    if (media_start) |ms| if (ms >= kv_len) {
        vision_key = 0;
        media_start = null;
    };

    const grown = allocator.alloc(u64, grown_valid) catch {
        allocator.free(tokens);
        allocator.free(chunk_bytes);
        allocator.free(ssm_positions);
        allocator.free(ssm_bytes);
        allocator.free(rings);
        allocator.free(spec_segs);
        allocator.free(qsa_segs);
        return null;
    };
    for (grown, grown_recorded[0..grown_valid]) |*g, rec| g.* = rec.?;

    return .{
        .e = .{
            .id = id,
            .tokens = tokens,
            .tokens_hash = disk_format.hashTokens(tokens),
            .grown = grown,
            .grown_span = grown_span,
            .inherited_grown = @min(grown_inherited, @as(u32, @intCast(grown_valid))),
            .kv_len = @intCast(kv_len),
            .has_tools = man.has_tools,
            .vision_key = vision_key,
            .media_start = media_start,
            .quant = man.quant,
            .bytes = total,
            .inherited_chunks = inherited,
            .chunk_bytes = chunk_bytes,
            .ssm_positions = ssm_positions,
            .ssm_bytes = ssm_bytes,
            .spec_bytes = spec_bytes,
            .spec_mtp = spec_mtp,
            .spec_segs = spec_segs,
            .spec_segs_inherited = spec_segs_inherited,
            .qsa_history_bytes = qsa_history_bytes,
            .qsa_history_rows = qsa_history_rows,
            .inherited_qsa = inherited_qsa,
            .qsa_has_pooled = qsa_has_pooled,
            .qsa_segs = qsa_segs,
            .qsa_segs_inherited = qsa_segs_inherited,
            .rings = rings,
            .kvp_bytes = if (man.kvp) |k| k.bytes else 0,
            .kvp_base = if (man.kvp) |k| k.base else 0,
            .last_used = 0,
        },
        .mtime = stat.mtime_ns,
    };
}

/// Takes out of `positions` (ascending) the points off `grid` a request that restored at `landed` has passed:
/// below there an entry keeps its grid points and its highest point off the grid, the tip a later turn can still
/// land on. `keep_pos` (the point a live `PointJob` is reading) is never dropped.
pub fn dropSupersededWithGrid(grid: u32, positions: *std.ArrayList(u32), landed: u32, keep_pos: ?u32) void {
    var tip: u32 = 0;
    for (positions.items) |p| {
        if (p <= landed and p % grid != 0) tip = @max(tip, p);
    }
    var i: usize = 0;
    while (i < positions.items.len) {
        const p = positions.items[i];
        if (p < tip and p % grid != 0 and (keep_pos == null or p != keep_pos.?)) _ = positions.orderedRemove(i) else i += 1;
    }
}

/// Do `a` and `b` hold the same bytes for every row a restore at `p` reads: the same KV chunk files,
/// the same row segments on a split tier, and on a QSA record the same history segments?
pub fn sameRowsBelowAt(
    fs: *const kv_disk_fs.Fs,
    root: []const u8,
    points_hold_state: bool,
    chunk_tokens: u32,
    has_grown: bool,
    seg_span: u32,
    a: *const IndexEntry,
    b: *const IndexEntry,
    p: u32,
) bool {
    var ep_a = EntryPath.init(root, a.id) catch return false;
    var ep_b = EntryPath.init(root, b.id) catch return false;
    if (!points_hold_state or a.chunk_bytes.len > 0 or b.chunk_bytes.len > 0) {
        if (chunk_tokens == 0) return false;
        const n_chunks: usize = @intCast((@as(u64, p) + chunk_tokens - 1) / chunk_tokens);
        if (a.chunk_bytes.len < n_chunks or b.chunk_bytes.len < n_chunks) return false;
        for (0..n_chunks) |i| {
            const fa = ep_a.chunk(i) catch return false;
            const fb = ep_b.chunk(i) catch return false;
            const sa = fs.stat(fa) orelse return false;
            const sb = fs.stat(fb) orelse return false;
            if (sa.inode != sb.inode) return false;
        }
    } else if (!has_grown) {
        return false;
    }
    if (has_grown) {
        if (a.grown_span == 0 or a.grown_span != b.grown_span) return false;
        const k = p / a.grown_span;
        if (a.grown.len < k or b.grown.len < k) return false;
        for (1..k + 1) |j| {
            const fa = ep_a.grown(j) catch return false;
            const fb = ep_b.grown(j) catch return false;
            const sa = fs.stat(fa) orelse return false;
            const sb = fs.stat(fb) orelse return false;
            if (sa.inode != sb.inode) return false;
        }
    }
    if (a.qsa_history_rows == 0 and b.qsa_history_rows == 0) return true;
    if (b.qsa_history_rows < p or seg_span == 0 or p % seg_span != 0) return false;
    const k = p / seg_span;
    if (a.qsa_segs.len < k or b.qsa_segs.len < k) return false;
    for (a.qsa_segs[0..k], b.qsa_segs[0..k]) |x, y| if (x.hash != y.hash or x.bytes != y.bytes) return false;
    return true;
}

fn validateHooks(comptime DiskTier: type) void {
    const required_fields = .{
        "allocator",
        "io",
        "root",
        "max_bytes",
        "chunk_tokens",
        "ssd_first",
        "grown",
        "points_hold_state",
        "hold_stride",
        "restoring",
        "budget_deferred",
        "held",
        "held_bytes",
        "seg_span",
        "stats",
        "writer",
        "operator_cap",
        "space_probe",
        "budget_probe_ms",
        "budget_probe_cap",
        "budget_probe_fn",
        "store_declined",
        "base_dir",
        "entries",
        "next_id",
        "total_bytes",
        "counter",
        "fs",
        "kvp_live_bytes",
        "kvp_pins",
        "kvp_required",
    };
    inline for (required_fields) |field| {
        if (!@hasField(DiskTier, field)) {
            @compileError("kv_disk_index.Ops: DiskTier missing required field '" ++ field ++ "'");
        }
    }
}

pub fn Ops(comptime DiskTier: type) type {
    return struct {
        comptime {
            validateHooks(DiskTier);
        }

        pub fn dropPlainRecords(self: *DiskTier) void {
            dropPlainRecordsAt(io_util.local(self.io), self.allocator, self.root);
        }

        /// Attribute the writer's failed blobs to the entries that staged them and poison those
        /// entries. A counter alone misses the failure that lands between two spill passes.
        pub fn harvestWriteFailures(self: *DiskTier) usize {
            const w = self.writer orelse return 0;
            const fails = w.takeFailures();
            defer {
                for (fails) |f| self.allocator.free(f.path);
                self.allocator.free(fails);
            }
            var poisoned: usize = 0;
            for (fails) |*f| {
                const id = entryIdFromPath(self, f.path) orelse {
                    poisoned += poisonAll(self, f.errName());
                    continue;
                };
                for (self.entries.items) |*e| {
                    if (e.id != id or e.poisoned) continue;
                    poisonEntry(self, e, f.errName());
                    poisoned += 1;
                }
            }
            if (w.takeUnattributed()) poisoned += poisonAll(self, "unrecorded");
            return poisoned;
        }

        pub fn entryIdFromPath(self: *const DiskTier, path: []const u8) ?u64 {
            return entryIdFromRootPath(self.root, path);
        }

        pub fn holdsPoint(self: *const DiskTier, id: u64, pos: usize) bool {
            return entriesHoldPoint(self.entries.items, id, pos);
        }

        pub fn poisonId(self: *DiskTier, id: u64, err_name: []const u8) bool {
            for (self.entries.items) |*e| {
                if (e.id != id) continue;
                if (!e.poisoned) poisonEntry(self, e, err_name);
                return true;
            }
            return false;
        }

        pub fn poisonEntry(_: *DiskTier, e: *IndexEntry, err_name: []const u8) void {
            poisonIndexEntry(e, err_name);
        }

        pub fn poisonAll(self: *DiskTier, err_name: []const u8) usize {
            var n: usize = 0;
            for (self.entries.items) |*e| {
                if (e.poisoned) continue;
                poisonEntry(self, e, err_name);
                n += 1;
            }
            return n;
        }

        /// Reclaim the directories of poisoned entries that are neither actively restoring nor
        /// KVP-pinned/base-blocked (`DiskRestoreLedger.poison_bypass`). Runs on the commit path,
        /// never on the spill's check.
        pub fn dropPoisonedEntries(self: *DiskTier) void {
            var pins: [KvpPins.capacity]u64 = undefined;
            const pinned = self.kvp_pins.snapshot(&pins);
            // Remove poisoned leaves first so a poisoned base becomes eligible once its poisoned
            // children go, while preserving active restores and live pinned/referenced sidecars.
            while (true) {
                const before = self.entries.items.len;
                var i = before;
                while (i > 0) {
                    i -= 1;
                    const e = &self.entries.items[i];
                    if (!e.poisoned) continue;
                    if (isRestoringEntry(self, e.id) or kvpBlockedIn(self.entries.items, pinned, i)) continue;
                    log.info("  [disk-cache] dropping invalidated entry e{d}\n", .{e.id});
                    // `removeAt` swap-removes; the element moved into `i` was already checked.
                    removeAt(self, i);
                }
                if (self.entries.items.len == before) break;
            }
        }

        pub fn chunkOnDisk(self: *DiskTier, e: *const IndexEntry, chunk: u32) bool {
            return chunkOnDiskAt(&self.fs, self.root, e, chunk);
        }

        pub fn entryWholeOnDisk(self: *DiskTier, id: u64) bool {
            return entryWholeOnDiskAt(&self.fs, self.root, self.entries.items, id);
        }

        pub fn entryPoisoned(self: *const DiskTier, id: u64) bool {
            return entryPoisonedIn(self.entries.items, id);
        }

        /// Wait only for the files of entry `id`.
        pub fn drainEntry(self: *DiskTier, id: u64) void {
            const w = self.writer orelse return;
            const ep = EntryPath.init(self.root, id) catch {
                w.drain();
                return;
            };
            w.drainPrefix(ep.dirSlash());
        }

        pub fn freeIndexEntryOwned(self: *DiskTier, e: *IndexEntry) void {
            freeIndexEntry(self.allocator, e);
        }

        /// Re-derive `max_bytes` from the volume unconditionally (used by `setCap`, `sweepSiblings`, and when the
        /// TTL cache is stale). A failed probe keeps the operator cap; a volume with nothing left after the reserve
        /// declines new stores without touching what is already persisted.
        pub fn refreshDiskBudget(self: *DiskTier) void {
            const vs = self.space_probe(self.root) orelse {
                if (self.budget_deferred and self.max_bytes != 0 and budgetBytes(self) > self.max_bytes) enforceBudget(self);
                return;
            };
            self.budget_probe_ms = io_util.nowMsMonotonic(io_util.local(self.io));
            self.budget_probe_cap = self.operator_cap;
            self.budget_probe_fn = self.space_probe;
            // The tier's own bytes are in the volume's `used`: what it may hold is what is free plus what it holds.
            const budget = disk_placement.diskBudgetFromFreeSpace(self.operator_cap, vs.free +| diskBytes(self));
            if (budget) |b| {
                self.store_declined = false;
                if (b != self.max_bytes) self.max_bytes = b;
                // The cap may have moved under a resident that already holds more (a lowered `--prefix-cache-disk`,
                // `set_cap`); apply it now, not at the next allocation.
                if (budgetBytes(self) > self.max_bytes) enforceBudget(self) else self.budget_deferred = false;
            } else if (!self.store_declined) {
                self.store_declined = true;
                log.warn("[disk-cache] {s}: {d} MB free leaves nothing after the {d} MB reserve — no NEW entries persist (already-persisted entries stay restorable)\n", .{
                    self.root,
                    vs.free >> 20,
                    disk_placement.DISK_FREE_RESERVE >> 20,
                });
            }
        }

        /// Re-derive `max_bytes` from the volume if the cached probe is missing/stale (> 30 s), `store_declined`,
        /// unbounded (`max_bytes == 0`), `operator_cap` or `space_probe` changed, or usage is within 2 GiB of `max_bytes`.
        /// Returns true when a fresh probe ran, false when the cached budget was reused.
        pub fn refreshDiskBudgetIfDue(self: *DiskTier) bool {
            if (self.budget_probe_ms) |last_ms| {
                const now_ms = io_util.nowMsMonotonic(io_util.local(self.io));
                if (!self.store_declined and
                    !self.budget_deferred and
                    self.max_bytes != 0 and
                    self.operator_cap == self.budget_probe_cap and
                    self.space_probe == self.budget_probe_fn and
                    (budgetBytes(self) +| BUDGET_PROBE_NEAR_CAP_BYTES) < self.max_bytes and
                    now_ms >= last_ms and (now_ms -| last_ms) < BUDGET_PROBE_TTL_MS)
                {
                    return false;
                }
            }
            refreshDiskBudget(self);
            return true;
        }

        /// Sweep other models' fingerprints under the same base: strays always, LRU once they
        /// collectively exceed one budget's worth. SSD-first only.
        pub fn sweepSiblings(self: *DiskTier) void {
            self.joinSiblingSweep();
            if (!self.ssd_first) return;
            const base = self.base_dir orelse return;
            refreshDiskBudget(self);
            disk_placement.sweepBase(self.allocator, io_util.local(self.io), base, self.root, self.max_bytes);
        }

        // ── Page-offload sidecar (`<root>/kvp/`, see `kv_offload/store.zig`) ──

        /// `<root>/kvp`, where the offload engine spills pages and sealed entries live.
        pub fn kvpDirPath(self: *const DiskTier, buf: *[std.fs.max_path_bytes]u8) error{NameTooLong}![]const u8 {
            return std.fmt.bufPrint(buf, "{s}/{s}", .{ self.root, kv_store.sub_dir_name }) catch error.NameTooLong;
        }

        fn kvpEntryIdx(self: *const DiskTier, id: u64) ?usize {
            for (self.entries.items, 0..) |*e, i| if (e.id == id) return i;
            return null;
        }

        pub fn kvpIsBase(self: *const DiskTier, id: u64) bool {
            for (self.entries.items) |*o| if (o.kvp_base == id and o.kvp_bytes > 0) return true;
            return false;
        }

        fn unlinkKvpFiles(self: *DiskTier, id: u64) void {
            const fd = kv_store.openKvpDirFd(self.root, false) catch return;
            defer _ = std.c.close(fd);
            kv_store.unlinkEntry(fd, id);
        }

        /// Unlinks `e<id>.kvp`/`.kvi` when a snapshot failed `adoptSealedKvp`, so failed/rejected
        /// sidecars never linger as unbilled orphans on disk. No-op if the entry already holds an adopted sidecar.
        pub fn dropUnadoptedKvp(self: *DiskTier, entry_id: u64) void {
            if (kvpEntryIdx(self, entry_id)) |idx| {
                if (self.entries.items[idx].kvp_bytes != 0) return;
            }
            unlinkKvpFiles(self, entry_id);
        }

        /// Deletes `e`'s sidecar files and takes its bytes off the bill. Readers that already hold the files open keep
        /// reading them (an unlinked file lives until its last descriptor closes).
        pub fn dropKvpSidecar(self: *DiskTier, e: *IndexEntry) void {
            if (e.kvp_bytes == 0 and e.kvp_base == 0) return;
            unlinkKvpFiles(self, e.id);
            self.kvp_live_bytes -|= e.kvp_bytes;
            e.kvp_bytes = 0;
            e.kvp_base = 0;
        }

        /// Holds entry `id`'s sidecar against eviction, a cut and `/v1/cache/clear` until `unpinKvpEntry`.
        pub fn pinKvpEntry(self: *DiskTier, id: u64) KvpError!void {
            const i = kvpEntryIdx(self, id) orelse return error.KvpEntryNotFound;
            if (self.entries.items[i].kvp_bytes == 0) return error.KvpEntryNotFound;
            // Only the index owner opens a reader. Closing it may happen on a worker.
            self.kvp_pins.owner.store(std.Thread.getCurrentId(), .release);
            try self.kvp_pins.pin(id);
        }

        /// A worker only releases the pin and records `worker_unpinned` atomically so the index
        /// stays single-owner and deadlock-free. The owner applies any deferred budget enforcement
        /// immediately on its own final unpin or on its next unpin/commit after a worker final unpin
        /// (`DiskRestoreLedger.last_owner_retry`).
        pub fn unpinKvpEntry(self: *DiskTier, id: u64) void {
            const owner = self.kvp_pins.owner.load(.acquire) == std.Thread.getCurrentId();
            const last = self.kvp_pins.unpin(id);
            if (!owner) {
                if (last) self.kvp_pins.worker_unpinned.store(true, .release);
                return;
            }
            const worker_released = self.kvp_pins.worker_unpinned.swap(false, .acq_rel);
            if ((last or worker_released) and self.budget_deferred) enforceBudget(self);
        }

        pub fn isKvpPinned(self: *DiskTier, id: u64) bool {
            return self.kvp_pins.count(id) > 0;
        }

        pub fn kvpAnyPinned(self: *DiskTier) bool {
            return self.kvp_pins.any();
        }

        /// Pins entry `id` and opens its two files read-only (`O_NOFOLLOW`, `F_NOCACHE=1`, `F_RDAHEAD=0`).
        pub fn openKvpBase(self: *DiskTier, id: u64) KvpError!KvpBase {
            try pinKvpEntry(self, id);
            errdefer unpinKvpEntry(self, id);
            const dir_fd = try kv_store.openKvpDirFd(self.root, false);
            defer _ = std.c.close(dir_fd);
            const info = try kv_store.statSealed(dir_fd, id);
            const fds = try kv_store.openEntryRO(dir_fd, id);
            return .{
                .entry_id = id,
                .kvp_fd = fds.kvp_fd,
                .kvi_fd = fds.kvi_fd,
                .kvp_bytes = info.kvp_bytes,
                .kvi_bytes = info.kvi_bytes,
                .base_entry_id = info.base_entry_id,
                .base_pages = info.base_pages,
            };
        }

        pub fn closeKvpBase(self: *DiskTier, h: *KvpBase) void {
            _ = std.c.close(h.kvp_fd);
            _ = std.c.close(h.kvi_fd);
            h.kvp_fd = -1;
            h.kvi_fd = -1;
            unpinKvpEntry(self, h.entry_id);
        }

        /// Registers a sealed page-offload entry with the tier's index and bill, without copying a byte. The offload
        /// engine sealed it in `<root>/kvp/` (`e<id>.kvp` + `e<id>.kvi`); with `live_kvp_name` (a `live_r<slot>_g<gen>.kvp`
        /// file name in that directory) the data file is first promoted to `e<id>.kvp` by `rename()`. Entry `entry_id`
        /// must already be in the index (its tokens and restore points are committed the usual way). `kvp_bytes` and
        /// `kvi_bytes` are the sizes the caller expects (0 = take what the files say); a file that disagrees is refused.
        pub fn adoptSealedKvp(self: *DiskTier, entry_id: u64, live_kvp_name: ?[]const u8, kvi_bytes: u64, kvp_bytes: u64) KvpError!void {
            const idx = kvpEntryIdx(self, entry_id) orelse return error.KvpEntryNotFound;
            const dir_fd = try kv_store.openKvpDirFd(self.root, false);
            defer _ = std.c.close(dir_fd);
            if (live_kvp_name) |name| try kv_store.adoptLive(dir_fd, name, entry_id);
            // A refusal below leaves the live file where it was.
            errdefer if (live_kvp_name) |name| kv_store.restoreLive(dir_fd, name, entry_id);
            const info = try kv_store.statSealed(dir_fd, entry_id);
            if ((kvp_bytes != 0 and kvp_bytes != info.kvp_bytes) or (kvi_bytes != 0 and kvi_bytes != info.kvi_bytes)) return error.KvpSizeMismatch;
            if (info.base_entry_id != 0) {
                const bi = kvpEntryIdx(self, info.base_entry_id) orelse return error.KvpBaseMissing;
                if (self.entries.items[bi].kvp_bytes == 0 or info.base_entry_id == entry_id) return error.KvpBaseMissing;
            }
            var e = &self.entries.items[idx];
            self.kvp_live_bytes -|= e.kvp_bytes;
            e.kvp_bytes = info.totalBytes();
            e.kvp_base = info.base_entry_id;
            self.kvp_live_bytes +|= e.kvp_bytes;
            e.last_used = bump(self);
            // Staged metadata blocks sole-entry eviction. Budget first, then reacquire after swapRemove or a cut.
            if (self.max_bytes != 0 and budgetBytes(self) > self.max_bytes) {
                enforceBudget(self);
                e = &self.entries.items[kvpEntryIdx(self, entry_id) orelse return];
                if (e.kvp_bytes == 0) return;
            }
            writeMeta(self, e.*) catch |err| {
                e.meta_dirty = true;
                log.warn("  [disk-cache] e{d}: the record of its page sidecar was not written ({s})\n", .{ entry_id, @errorName(err) });
            };
        }

        /// Startup: the sidecar each manifest names must be there, whole, and chain on a surviving entry; one that is
        /// not is forgotten (its files go with the sweep). The sweep then removes what no entry owns: a dead request's
        /// `live_*.kvp`, temp files, and `e<id>.kvp`/`.kvi` halves or strays. Runs under the root lock, once.
        fn kvpValidateAndSweep(self: *DiskTier) void {
            var any = false;
            for (self.entries.items) |*e| {
                if (e.kvp_bytes != 0 or e.kvp_base != 0) any = true;
            }
            const dir_fd = kv_store.openKvpDirFd(self.root, false) catch |err| {
                if (err == error.SymlinkRejected) log.warn("  [disk-cache] {s}/kvp is a symlink: ignored, page sidecars off\n", .{self.root});
                for (self.entries.items) |*e| {
                    e.kvp_bytes = 0;
                    e.kvp_base = 0;
                }
                self.kvp_live_bytes = 0;
                return;
            };
            defer _ = std.c.close(dir_fd);
            if (any) {
                for (self.entries.items) |*e| {
                    if (e.kvp_bytes == 0) {
                        e.kvp_base = 0;
                        continue;
                    }
                    const info = kv_store.statSealed(dir_fd, e.id) catch |err| {
                        log.info("  [disk-cache] e{d}: page sidecar unusable ({s}) — dropping it\n", .{ e.id, @errorName(err) });
                        e.kvp_bytes = 0;
                        e.kvp_base = 0;
                        continue;
                    };
                    if (info.totalBytes() != e.kvp_bytes) {
                        log.info("  [disk-cache] e{d}: page sidecar size mismatch — dropping it\n", .{e.id});
                        e.kvp_bytes = 0;
                        e.kvp_base = 0;
                        continue;
                    }
                    e.kvp_base = info.base_entry_id;
                }
                // A chain is only as good as its base: drop sidecars until every link resolves.
                var changed = true;
                while (changed) {
                    changed = false;
                    for (self.entries.items) |*e| {
                        if (e.kvp_bytes == 0 or e.kvp_base == 0) continue;
                        const ok = if (kvpEntryIdx(self, e.kvp_base)) |bi| self.entries.items[bi].kvp_bytes != 0 else false;
                        if (!ok) {
                            log.info("  [disk-cache] e{d}: page sidecar chains on a missing e{d} — dropping it\n", .{ e.id, e.kvp_base });
                            e.kvp_bytes = 0;
                            e.kvp_base = 0;
                            changed = true;
                        }
                    }
                }
            }
            var live: u64 = 0;
            var keep: std.ArrayList(u64) = .empty;
            defer keep.deinit(self.allocator);
            for (self.entries.items) |*e| {
                if (e.kvp_bytes == 0) continue;
                live +|= e.kvp_bytes;
                keep.append(self.allocator, e.id) catch return;
            }
            self.kvp_live_bytes = live;
            const stats = kv_store.gcDir(self.allocator, dir_fd, &.{}, keep.items, true) catch return;
            if (stats.removed_tmp + stats.removed_live + stats.removed_orphan_entries > 0) {
                log.info("  [disk-cache] swept page sidecar leftovers: {d} temp, {d} live, {d} orphaned entry files\n", .{ stats.removed_tmp, stats.removed_live, stats.removed_orphan_entries });
            }
        }

        /// A new entry's id, claimed by creating its `e<id>`: an existing directory is never adopted.
        pub fn claimEntryId(self: *DiskTier) !u64 {
            while (true) {
                const id = self.next_id;
                self.next_id += 1;
                const ep = try EntryPath.init(self.root, id);
                self.fs.mkdirExclusive(ep.dir()) catch |err| switch (err) {
                    error.PathAlreadyExists => continue,
                    else => return err,
                };
                return id;
            }
        }

        pub fn scanSegs(self: *DiskTier, id: u64, letter: u8, sm: disk_format.SegsMeta) ?ScannedSegs {
            return scanSegsAt(self.allocator, &self.fs, self.root, id, letter, sm);
        }

        // ── Invalidation (mirrors the RAM cache API) ──

        pub fn invalidateAll(self: *DiskTier) void {
            var pins: [KvpPins.capacity]u64 = undefined;
            const pinned = self.kvp_pins.snapshot(&pins);
            var all_deleted = true;
            // Remove leaves first. A base becomes eligible only after its last child goes.
            // Also spare any actively restoring entry (`DiskRestoreLedger.clear_during_restore`).
            while (self.entries.items.len != 0) {
                const before = self.entries.items.len;
                var i = before;
                while (i > 0) {
                    i -= 1;
                    if (isRestoringEntry(self, self.entries.items[i].id) or kvpBlockedIn(self.entries.items, pinned, i)) continue;
                    if (!removeAtChecked(self, i)) all_deleted = false;
                }
                if (before == self.entries.items.len) return;
            }
            while (self.held.items.len > 0) dropHeldAt(self, 0);
            if (all_deleted) self.total_bytes = 0;
            if (!kvpAnyPinned(self)) {
                if (kv_store.openKvpDirFd(self.root, false)) |dir_fd| {
                    defer _ = std.c.close(dir_fd);
                    _ = kv_store.gcDir(self.allocator, dir_fd, &.{}, &.{}, false) catch {};
                } else |_| {}
            }
            self.budget_deferred = false;
            // An empty layer keeps only its snapshot's state record, not the journal of every delete.
            self.fs.compact();
        }

        pub fn invalidateNewest(self: *DiskTier) void {
            if (self.entries.items.len == 0) return;
            var pins: [KvpPins.capacity]u64 = undefined;
            const pinned = self.kvp_pins.snapshot(&pins);
            var newest_idx: ?usize = null;
            var newest_used: u64 = 0;
            for (self.entries.items, 0..) |*e, i| {
                if (isRestoringEntry(self, e.id) or kvpBlockedIn(self.entries.items, pinned, i)) continue;
                if (e.last_used >= newest_used) {
                    newest_used = e.last_used;
                    newest_idx = i;
                }
            }
            if (newest_idx) |idx| removeAt(self, idx);
        }

        // ── Internals ──

        pub fn bump(self: *DiskTier) u64 {
            self.counter += 1;
            return self.counter;
        }

        pub fn removeAt(self: *DiskTier, idx: usize) void {
            _ = removeAtChecked(self, idx);
        }

        fn removeAtChecked(self: *DiskTier, idx: usize) bool {
            var e = self.entries.swapRemove(idx);
            const held_freed = heldListedBytesOf(&.{e}, self.held.items);
            dropHeldOf(self, e.id);
            // Fenced first: what its writer had staged for the directory is discarded, not counted.
            if (EntryPath.init(self.root, e.id)) |ep| {
                if (self.writer) |w| w.fence(ep.dirSlash());
            } else |_| {}
            const freed = bytesFreedByRemovingWithOrphans(self, &e);
            const deleted = deleteEntryDirChecked(self, e.id);
            if (deleted) {
                self.total_bytes -|= freed;
            } else {
                self.total_bytes -|= held_freed;
            }
            dropKvpSidecar(self, &e);
            freeIndexEntryOwned(self, &e);
            return deleted;
        }

        pub fn bytesFreedByRemoving(self: *const DiskTier, e: *const IndexEntry) u64 {
            return bytesFreedByRemovingAt(&self.fs, self.root, e);
        }

        /// Bytes deleting `e`'s directory actually returns to the volume, including any orphaned
        /// data files left behind inside `e<id>/` by an earlier transient unlink failure (e.g. during
        /// `cutEntryTo` or superseded file cleanup) plus any listed non-shared files absent on disk
        /// (RAM-held points or fenced staged writes). Falls back to zero-alloc `bytesFreedByRemoving`
        /// if listing the directory fails.
        fn bytesFreedByRemovingWithOrphans(self: *const DiskTier, e: *const IndexEntry) u64 {
            // `total_bytes` never held the page sidecar (`kvp_live_bytes` does), so it is not part of this credit.
            const ep_dir = EntryPath.init(self.root, e.id) catch return bytesFreedByRemoving(self, e) -| e.kvp_bytes;
            const files = self.fs.list(self.allocator, ep_dir.dir()) catch return bytesFreedByRemoving(self, e) -| e.kvp_bytes;
            defer kv_disk_fs.Fs.freeEntries(self.allocator, files);
            var freed: u64 = 0;
            for (files) |f| {
                if (f.is_dir) continue;
                if (std.mem.eql(u8, f.name, "meta.json") or std.mem.endsWith(u8, f.name, ".tmp")) continue;
                var ep = ep_dir;
                const st = statIfPath(&self.fs, ep.file(f.name)) orelse continue;
                if (st.nlink <= 1) freed += st.size;
            }
            // Missing-file fallback: credit listed files that are not on disk (e.g. dropped RAM-held
            // points or fenced staged writes) and were therefore not visited by the directory walk.
            var ep = ep_dir;
            if (statIfPath(&self.fs, ep.file("tokens.bin")) == null) freed += @as(u64, e.tokens.len) * 4;
            if (e.spec_bytes > 0 and statIfPath(&self.fs, ep.file("spec.safetensors")) == null) freed += e.spec_bytes;
            for ([_][]const SideSeg{ e.spec_segs, e.qsa_segs }, [_]u32{ e.spec_segs_inherited, e.qsa_segs_inherited }, "pq") |segs, inh, letter| {
                for (segs, 0..) |sg, j| {
                    if (j >= inh and statIfPath(&self.fs, ep.seg(letter, j)) == null) freed += sg.bytes;
                }
            }
            for (e.ssm_positions, e.ssm_bytes) |pos, b| {
                if (statIfPath(&self.fs, ep.ssm(pos)) == null) freed += b;
            }
            for (e.grown, 0..) |gb, i| {
                if (i >= e.inherited_grown and statIfPath(&self.fs, ep.grown(i + 1)) == null) freed += gb;
            }
            for (e.rings) |r| {
                if (statIfPath(&self.fs, ep.ring(r.pos)) == null) freed += r.bytes;
            }
            if (e.qsa_history_bytes > 0 and !e.inherited_qsa and statIfPath(&self.fs, ep.file("qsa.safetensors")) == null) {
                freed += e.qsa_history_bytes;
            }
            for (e.chunk_bytes, 0..) |cb, i| {
                if (i >= e.inherited_chunks and statIfPath(&self.fs, ep.chunk(i)) == null) freed += cb;
            }
            return freed;
        }

        pub fn deleteEntryDirChecked(self: *DiskTier, id: u64) bool {
            // Epoch fence, the one removal site: staged bytes for this directory are discarded.
            // Format into a stack buffer so OOM can never degrade `w.fence(dir_abs)` into a global `w.fence(null)`.
            const ep = EntryPath.init(self.root, id) catch return false;
            if (self.writer) |w| w.fence(ep.dirSlash());
            if (!self.fs.deleteTreeChecked(ep.dir())) return false;
            self.fs.reclaim();
            return true;
        }

        pub fn deleteEntryDir(self: *DiskTier, id: u64) void {
            _ = deleteEntryDirChecked(self, id);
        }

        /// What the tier holds on the volume: its files' bytes, which on the content-addressed layer are the packs,
        /// journal and snapshot.
        pub fn diskBytes(self: *const DiskTier) u64 {
            return self.fs.heldBytes() +| self.kvp_live_bytes;
        }

        /// What the byte cap is measured against, the one reading every budget decision takes (`gcToBudget`,
        /// `enforceBudget`, `refreshDiskBudget`): the bytes the tier's live files hold on the volume plus those the writer
        /// has staged or in flight, capped by logical on-disk bytes (`total_bytes` minus RAM-held points, which bounds any
        /// brief overlap while an in-flight write lands before `inflight_bytes` clears). A deleted file's unpunched pages
        /// are excluded so evictions immediately see room.
        pub fn budgetBytes(self: *const DiskTier) u64 {
            // The page sidecars (`<root>/kvp/`) are plain files the content-addressed layer never sees;
            // factoring `kvp_live_bytes` outside the `@min` is bit-identical under u64 saturation
            // (`DiskRestoreLedger.bill_factor`).
            const logical_disk = self.total_bytes -| heldListedBytesOf(self.entries.items, self.held.items);
            const on_volume = self.fs.liveBytes() +| if (self.writer) |w| w.pendingBytes() else 0;
            return self.kvp_live_bytes +| @min(logical_disk, on_volume);
        }

        pub fn evictionVictim(self: *DiskTier, need: u64) ?usize {
            var pins: [KvpPins.capacity]u64 = undefined;
            const pinned = self.kvp_pins.snapshot(&pins);
            return evictionVictimIn(&self.fs, self.root, self.entries.items, self.held.items, if (self.restoring) |r| r.id else null, need, pinned);
        }

        /// The one owner of the byte cap, called wherever a budget is applied (scan, `refreshDiskBudget`,
        /// a commit): points off the grid and then whole records go, then a sole resident over the cap sheds its own off-grid
        /// points and if still over is cut to the highest restore point that fits, or dropped whole when none does, so the
        /// tier is never left over its cap.
        pub fn enforceBudget(self: *DiskTier) void {
            self.kvp_pins.worker_unpinned.store(false, .release);
            self.fs.reclaim();
            if (self.max_bytes == 0) {
                self.budget_deferred = false;
                return;
            }
            if (self.entries.items.len > 1) {
                thinOffGridPointsMode(self, false);
                evictToBudgetMulti(self);
            }
            // `evictToBudgetMulti` drains down to at most one entry (or two if one is restoring) while over budget;
            // what follows handles a sole resident.
            if (budgetBytes(self) <= self.max_bytes) {
                self.budget_deferred = false;
                return;
            }
            if (self.entries.items.len != 1) {
                if (self.restoring != null or self.kvp_pins.any()) self.budget_deferred = true;
                return;
            }
            const e = &self.entries.items[0];
            // A restore is reading it (`restoring`): `HotPrefixCache.finishRestore` re-applies the cap when it ends.
            if (isRestoringEntry(self, e.id) or self.kvp_pins.count(e.id) > 0) {
                self.budget_deferred = true;
                return;
            }
            // A poisoned entry cannot be restored; honouring the cap means dropping it, not keeping a cut corpse.
            if (e.poisoned) {
                log.info("  [disk-cache] dropped the last entry e{d} (byte budget; it is invalid)\n", .{e.id});
                removeAt(self, 0);
                self.budget_deferred = false;
                return;
            }
            // A required sidecar larger than the cap can never fit. Removal fences any earlier commit writes.
            if (entryWritesPending(self, e.id) and !(self.kvp_required and e.kvp_bytes > self.max_bytes)) {
                self.budget_deferred = true;
                return;
            }
            // Thin the sole survivor's off-grid points first (including a survivor spared while other entries existed);
            // defer `meta.json` if still over budget so a newly staged `meta.json` never blocks the cut/eviction below.
            thinOffGridPointsMode(self, true);
            if (budgetBytes(self) <= self.max_bytes) {
                self.budget_deferred = false;
                return;
            }
            // Cutting discards the sidecar, making a required-sidecar entry unusable.
            const target = (if (self.kvp_required) null else entryCutTarget(self, e)) orelse {
                log.info("  [disk-cache] evicted the last entry (byte budget; {d:.1} MB; no restore point fits)\n", .{mib(self.total_bytes)});
                cache_stats.shared().process.recordEviction(.ssd, e.bytes);
                removeAt(self, 0);
                self.budget_deferred = false;
                return;
            };
            log.info("  [disk-cache] cut the last entry e{d} to {d} tokens for the {d:.1} MB byte budget\n", .{ e.id, target, mib(self.max_bytes) });
            cutEntryTo(self, 0, target);
            if (self.entries.items.len == 0 or budgetBytes(self) <= self.max_bytes) {
                self.budget_deferred = false;
                return;
            }
            log.info("  [disk-cache] evicted the last entry (byte budget; {d:.1} MB; the cut left it over)\n", .{mib(self.total_bytes)});
            cache_stats.shared().process.recordEviction(.ssd, self.entries.items[0].bytes);
            removeAt(self, 0);
            self.budget_deferred = false;
        }

        pub fn entryCutTarget(self: *const DiskTier, e: *const IndexEntry) ?u32 {
            return entryCutTargetFor(self.chunk_tokens, self.max_bytes, self.entries.items.len, self.total_bytes, self.held.items, e);
        }

        pub fn cutBytes(self: *const DiskTier, e: *const IndexEntry, p: u32) u64 {
            return cutBytesFor(self.chunk_tokens, self.entries.items.len, self.total_bytes, self.held.items, e, p);
        }

        /// Cut entry `idx` to `p` tokens: drop every file the restore point no longer reaches, shorten the token
        /// record and its manifest, and credit the volume and the tier's bill with exactly what left.
        pub fn cutEntryTo(self: *DiskTier, idx: usize, p: u32) void {
            const e = &self.entries.items[idx];
            if (p > e.tokens.len) return;
            const ep_dir = EntryPath.init(self.root, e.id) catch return;
            var ep = ep_dir;
            const tokens = self.allocator.dupe(u32, e.tokens[0..p]) catch return;
            if (self.writer) |w| w.fence(ep_dir.dirSlash());
            // The sidecar holds pages for the whole record: a cut one keeps none (unless another sidecar chains on it).
            if (!kvpIsBase(self, e.id)) dropKvpSidecar(self, e);
            // Compute kept row segments BEFORE shrinking `e.ssm_positions` so an entry whose checkpoints are all
            // dropped (`pos > p`) keeps 0 segments rather than falling back to `p / grown_span`.
            const keep_grown = keepGrownForCut(e, p);
            var freed: u64 = 0;
            const keep: usize = @min((@as(usize, p) + self.chunk_tokens - 1) / self.chunk_tokens, e.chunk_bytes.len);
            for (keep..e.chunk_bytes.len) |i| {
                if (ep.chunk(i)) |cp| freed += deletePathCountFreedFs(&self.fs, cp) else |_| {}
                if (i >= e.inherited_chunks) e.bytes -|= e.chunk_bytes[i];
            }
            disk_format.shrinkOwned(u64, self.allocator, &e.chunk_bytes, &e.chunk_bytes_cap, keep);
            if (e.inherited_chunks > e.chunk_bytes.len) e.inherited_chunks = @intCast(e.chunk_bytes.len);
            var w: usize = 0;
            for (e.ssm_positions, e.ssm_bytes) |pos, cb| {
                if (pos > p) {
                    if (heldIndex(self, e.id, pos)) |hi| {
                        dropHeldAt(self, hi);
                        freed += cb;
                    } else if (ep.ssm(pos)) |sp| {
                        freed += deletePathCountFreedFs(&self.fs, sp);
                    } else |_| {}
                    e.bytes -|= cb;
                    continue;
                }
                e.ssm_positions[w] = pos;
                e.ssm_bytes[w] = cb;
                w += 1;
            }
            disk_format.shrinkOwned(u32, self.allocator, &e.ssm_positions, &e.ssm_positions_cap, w);
            disk_format.shrinkOwned(u64, self.allocator, &e.ssm_bytes, &e.ssm_bytes_cap, w);
            w = 0;
            for (e.rings) |r| {
                if (r.pos > p) {
                    if (ep.ring(r.pos)) |rp| freed += deletePathCountFreedFs(&self.fs, rp) else |_| {}
                    e.bytes -|= r.bytes;
                    continue;
                }
                e.rings[w] = r;
                w += 1;
            }
            disk_format.shrinkOwned(RingFile, self.allocator, &e.rings, &e.rings_cap, w);
            if (e.grown.len > 0 and e.grown_span > 0) {
                for (e.grown[keep_grown..], keep_grown..) |gb, i| {
                    if (ep.grown(i + 1)) |gp| freed += deletePathCountFreedFs(&self.fs, gp) else |_| {}
                    if (i >= e.inherited_grown) e.bytes -|= gb;
                }
                disk_format.shrinkOwned(u64, self.allocator, &e.grown, &e.grown_cap, keep_grown);
                if (e.inherited_grown > e.grown.len) e.inherited_grown = @intCast(e.grown.len);
            }
            // The spec describes the whole record; a cut record carries none (as the commit-time cut does).
            if (ep.file("spec.safetensors")) |sp| freed += deletePathCountFreedFs(&self.fs, sp) else |_| {}
            for (0..e.spec_segs.len) |j| {
                if (ep.seg('p', j)) |sp| freed += deletePathCountFreedFs(&self.fs, sp) else |_| {}
            }
            e.bytes -|= e.spec_bytes;
            const spec_inh = @min(e.spec_segs_inherited, e.spec_segs.len);
            for (e.spec_segs[spec_inh..]) |sg| e.bytes -|= sg.bytes;
            self.allocator.free(e.spec_segs);
            e.spec_segs = &.{};
            e.spec_segs_inherited = 0;
            e.spec_bytes = 0;
            e.spec_mtp = null;
            // Trim or invalidate QSA history past `p` so stale rows from the cut tail
            // can never survive on disk and corrupt a subsequent diverged continuation.
            var qsa_added: u64 = 0;
            trimOrInvalidateQsaOnCutAt(self.allocator, &self.fs, self.seg_span, e, &ep_dir, p, &freed, &qsa_added);
            self.total_bytes = (self.total_bytes -| freed) +| qsa_added;
            if (self.entries.items.len == 1) {
                // Sole resident owns every surviving file on disk (nlink == 1) and is billed for `self.total_bytes`;
                // clear inherited counts so a later off-chunk extend credits any replaced chunk properly.
                e.inherited_chunks = 0;
                e.inherited_grown = 0;
                e.inherited_qsa = false;
                e.qsa_segs_inherited = 0;
                e.spec_segs_inherited = 0;
                e.bytes = self.total_bytes;
            }

            const tpath = ep.file("tokens.bin") catch |err| {
                self.allocator.free(tokens);
                handleCutWriteFailure(self, idx, e.id, "tokens.bin", err);
                return;
            };
            const tok_bytes = std.mem.sliceAsBytes(tokens);
            self.fs.writeAt(tpath, true, 0, tok_bytes, tok_bytes.len) catch |err| {
                self.allocator.free(tokens);
                self.stats.recordFailed(tok_bytes.len);
                handleCutWriteFailure(self, idx, e.id, "tokens.bin", err);
                return;
            };
            self.stats.recordWritten(.meta, tok_bytes.len);
            const tail: u64 = @as(u64, e.tokens.len - p) * 4;
            self.allocator.free(e.tokens);
            e.tokens = tokens;
            e.tokens_hash = disk_format.hashTokens(tokens);
            e.bytes -|= tail;
            e.kv_len = @min(e.kv_len, p);
            // Cutting below the first media row leaves a pure-text prefix; keeping the pixel key would bar text prompts.
            if (e.media_start) |ms| if (ms >= p) {
                e.vision_key = 0;
                e.media_start = null;
            };
            e.last_used = bump(self);
            self.total_bytes -|= tail;
            if (self.entries.items.len == 1) e.bytes = self.total_bytes;
            // Write meta.json synchronously (writer was already fenced above) so disk-full/IO errors
            // cannot silently leave stale pre-cut metadata pointing at deleted chunks.
            writeMetaSync(self, e.*) catch |err| {
                handleCutWriteFailure(self, idx, e.id, "meta.json", err);
                return;
            };
            e.meta_dirty = false;
        }

        fn handleCutWriteFailure(self: *DiskTier, idx: usize, id: u64, file_name: []const u8, err: anyerror) void {
            const n = cut_write_failures_cell.get().fetchAdd(1, .monotonic) + 1;
            if (shouldWarnFailure(n)) {
                log.warn("  [disk-cache] e{d}: writing cut {s} failed ({s}, failures={d}) — removing inconsistent entry\n", .{
                    id,
                    file_name,
                    @errorName(err),
                    n,
                });
            }
            // Tail chunks/points were already unlinked; remove the entry wholesale so restart never
            // loads stale longer `tokens.bin` or `meta.json` pointing at deleted files.
            removeAt(self, idx);
        }

        pub fn deleteCountFreed(self: *DiskTier, dir_abs: []const u8, name: []const u8) u64 {
            return deleteCountFreedFs(&self.fs, dir_abs, name);
        }

        /// Before a whole record goes for room: every record gives up its restore points off the grid but its newest
        /// point, least recently used first, until the tier fits. A point there is one turn's fallback; a record is a
        /// conversation. A point held in RAM takes no room and stays.
        pub fn thinOffGridPoints(self: *DiskTier) void {
            thinOffGridPointsMode(self, false);
        }

        fn thinOffGridPointsMode(self: *DiskTier, defer_sole_meta_if_over: bool) void {
            if (self.entries.items.len == 0) return;
            var freed: u64 = 0;
            var points: usize = 0;
            // The most recently used record (highest `(last_used, idx)`) is spared while older entries exist.
            var newest_idx: usize = 0;
            for (self.entries.items, 0..) |*e, i| {
                if (e.last_used > self.entries.items[newest_idx].last_used or
                    (e.last_used == self.entries.items[newest_idx].last_used and i > newest_idx))
                {
                    newest_idx = i;
                }
            }
            var have_prev = false;
            var prev_used: u64 = 0;
            var prev_idx: usize = 0;
            while (budgetBytes(self) > self.max_bytes) {
                var next: ?usize = null;
                for (self.entries.items, 0..) |*e, i| {
                    if (have_prev and (e.last_used < prev_used or (e.last_used == prev_used and i <= prev_idx))) continue;
                    if (next) |n| {
                        const ne = &self.entries.items[n];
                        if (e.last_used < ne.last_used or (e.last_used == ne.last_used and i < n)) next = i;
                    } else {
                        next = i;
                    }
                }
                const idx = next orelse break;
                const e = &self.entries.items[idx];
                have_prev = true;
                prev_used = e.last_used;
                prev_idx = idx;
                // The most recently used record is the conversation being served: its points are the next turn's.
                if (idx == newest_idx and self.entries.items.len > 1) continue;
                if (e.poisoned or e.ssm_positions.len < 2 or entryWritesPending(self, e.id) or isRestoringEntry(self, e.id)) continue;
                const grid = pointGridFor(self, e);
                const id = e.id;
                const newest = e.ssm_positions[e.ssm_positions.len - 1];
                var at: usize = 0;
                var dropped = false;
                while (at < self.entries.items[idx].ssm_positions.len and budgetBytes(self) > self.max_bytes) {
                    const p = self.entries.items[idx].ssm_positions[at];
                    if (p == newest or p % grid == 0 or heldIndex(self, id, p) != null) {
                        at += 1;
                        continue;
                    }
                    const del = deleteSsmFileOutcome(self, id, p);
                    if (!del.deleted) {
                        at += 1;
                        continue;
                    }
                    freed += del.freed;
                    points += 1;
                    dropped = true;
                    unlistPointWithFreed(self, id, p, del.freed);
                }
                if (dropped) {
                    self.fs.reclaim();
                    // When `enforceBudget` is immediately about to cut or evict this still-over-budget sole entry, skip
                    // staging `meta.json` here (both `cutEntryTo` and `removeAt` write/delete it next).
                    const skip_meta = defer_sole_meta_if_over and self.entries.items.len == 1 and budgetBytes(self) > self.max_bytes;
                    if (!skip_meta) {
                        // The record on disk names its points: it follows the list at once, not at the entry's next commit.
                        writeMeta(self, self.entries.items[idx]) catch |err| {
                            self.entries.items[idx].meta_dirty = true;
                            log.warn("  [disk-cache] e{d}: the record of its thinned points was not written ({s})\n", .{ id, @errorName(err) });
                        };
                    }
                }
            }
            if (points > 0) log.info("  [disk-cache] dropped {d} restore points off the grid ({d:.1} MB) before any record (byte budget)\n", .{ points, mib(freed) });
        }

        fn evictToBudgetMulti(self: *DiskTier) void {
            while (self.entries.items.len > 1) {
                const held = budgetBytes(self);
                if (held <= self.max_bytes) break;
                const idx = evictionVictim(self, held - self.max_bytes) orelse break;
                const e = &self.entries.items[idx];
                log.info("  [disk-cache] evicted e{d} (byte budget; {d:.1} MB of {d:.1} MB over)\n", .{ e.id, mib(diskBytesFreedAndLogicalAt(&self.fs, self.root, self.held.items, e).freed), mib(held - self.max_bytes) });
                cache_stats.shared().process.recordEviction(.ssd, e.bytes);
                bequeathPoint(self, idx);
                removeAt(self, idx);
            }
        }

        pub fn gcToBudget(self: *DiskTier) void {
            // Files the writer replaced since the last GC left dead bytes; an eviction reclaims its own.
            self.fs.reclaim();
            if (self.max_bytes == 0) {
                self.budget_deferred = false;
                return;
            }
            thinOffGridPoints(self);
            evictToBudgetMulti(self);
            if (budgetBytes(self) <= self.max_bytes) {
                self.budget_deferred = false;
            } else if (self.restoring != null or self.kvp_pins.any()) {
                self.budget_deferred = true;
            }
        }

        pub fn writeMeta(self: *DiskTier, e: IndexEntry) !void {
            if (self.writer) |w| {
                var buf = std.ArrayList(u8).empty;
                defer buf.deinit(self.allocator);
                try renderMeta(self, &buf, e);
                var ep = try EntryPath.init(self.root, e.id);
                // One owner per branch: the staged branch hands `final_path` over on every path (a `defer`
                // does not cancel an enclosing `errdefer`, and that was a double free on ENOSPC).
                const final_path = try self.allocator.dupe(u8, try ep.file("meta.json"));
                // The index rides the same FIFO queue as the chunks, so it is the last file to land.
                // Its rendering is handed over, not copied, once the permit has room for it.
                w.waitForRoom(buf.items.len);
                const bytes = buf.toOwnedSlice(self.allocator) catch |err| {
                    self.allocator.free(final_path);
                    return err;
                };
                return self.fs.stageBytes(w, final_path, bytes, .meta);
            }
            return writeMetaSync(self, e);
        }

        fn writeMetaSync(self: *DiskTier, e: IndexEntry) !void {
            var buf = std.ArrayList(u8).empty;
            defer buf.deinit(self.allocator);
            try renderMeta(self, &buf, e);
            var ep = try EntryPath.init(self.root, e.id);
            const final_path = try ep.file("meta.json");
            errdefer self.stats.recordFailed(buf.items.len);
            try self.fs.writeInPlace(final_path, buf.items, .meta);
            self.stats.recordWritten(.meta, buf.items.len);
        }

        pub fn renderMeta(self: *DiskTier, out: *std.ArrayList(u8), e: IndexEntry) !void {
            return disk_format.renderMeta(self.allocator, out, e, self.chunk_tokens);
        }

        pub fn scan(self: *DiskTier) !void {
            const dents = self.fs.list(self.allocator, self.root) catch return;
            defer kv_disk_fs.Fs.freeEntries(self.allocator, dents);

            // Collected (entry, mtime) pairs; sorted by mtime → LRU order.
            var pending = std.ArrayList(LoadedEntry).empty;
            defer pending.deinit(self.allocator);

            for (dents) |dent| {
                if (!dent.is_dir) continue;
                if (dent.name.len < 2 or dent.name[0] != 'e') continue;
                const id = std.fmt.parseInt(u64, dent.name[1..], 10) catch continue;
                // Never reuse an id that has ever existed on disk — even a
                // dropped leftover's delete could fail and leave a dirty dir.
                if (id >= self.next_id) self.next_id = id + 1;
                if (loadEntry(self, id)) |loaded| {
                    pending.append(self.allocator, loaded) catch {
                        var le = loaded.e;
                        freeIndexEntryOwned(self, &le);
                        continue;
                    };
                } else {
                    // Crash leftover / corrupt — remove it. No age bar: `root_lock` keeps every other
                    // writer out of this root, so an index-less entry has no live writer.
                    log.info("  [disk-cache] dropping incomplete entry e{d}\n", .{id});
                    deleteEntryDir(self, id);
                }
            }

            std.mem.sort(LoadedEntry, pending.items, {}, struct {
                fn lessThan(_: void, a: LoadedEntry, b: LoadedEntry) bool {
                    return a.mtime < b.mtime;
                }
            }.lessThan);

            // Shared chunk files are counted once. Reserve entry capacity BEFORE mutating
            // `seen` (`DiskRestoreLedger.scan_link_fault`) so an append OOM never marks an
            // inode seen and zeroes a surviving sibling's hard-linked byte count.
            var seen = std.AutoHashMap(u64, void).init(self.allocator);
            defer seen.deinit();
            for (pending.items) |*p| {
                _ = admitScannedEntry(self, &p.e, &seen);
            }
            kvpValidateAndSweep(self);
            if (self.entries.items.len > 0) {
                log.info("  [disk-cache] scanned {d} persisted entries ({d:.1} MB) at {s}\n", .{
                    self.entries.items.len,
                    @as(f64, @floatFromInt(self.total_bytes)) / (1024.0 * 1024.0),
                    self.root,
                });
            }
        }

        /// Admit one scanned entry into `self.entries`: reserves capacity BEFORE calling
        /// `billChunksOnce` so a failed append never mutates `seen` (`DiskRestoreLedger.scan_link_fault`).
        pub fn admitScannedEntry(self: *DiskTier, e: *IndexEntry, seen: *std.AutoHashMap(u64, void)) bool {
            self.entries.ensureUnusedCapacity(self.allocator, 1) catch {
                freeIndexEntryOwned(self, e);
                return false;
            };
            e.last_used = bump(self);
            billChunksOnce(self, e, seen);
            self.entries.appendAssumeCapacity(e.*);
            self.total_bytes += e.bytes;
            return true;
        }

        pub fn billChunksOnce(self: *DiskTier, e: *IndexEntry, seen: *std.AutoHashMap(u64, void)) void {
            const ep_dir = EntryPath.init(self.root, e.id) catch {
                billChunksOnceAt(&self.fs, self.root, e, seen);
                return;
            };
            const files = self.fs.list(self.allocator, ep_dir.dir()) catch {
                billChunksOnceAt(&self.fs, self.root, e, seen);
                return;
            };
            defer kv_disk_fs.Fs.freeEntries(self.allocator, files);
            var billed: u64 = 0;
            for (files) |f| {
                if (f.is_dir) continue;
                if (std.mem.eql(u8, f.name, "meta.json") or std.mem.endsWith(u8, f.name, ".tmp")) continue;
                var ep = ep_dir;
                billed += billSharedPath(&self.fs, ep.file(f.name), 0, seen);
            }
            var ep = ep_dir;
            if (statIfPath(&self.fs, ep.file("tokens.bin")) == null) billed += @as(u64, e.tokens.len) * 4;
            if (e.spec_bytes > 0 and statIfPath(&self.fs, ep.file("spec.safetensors")) == null) billed += e.spec_bytes;
            for ([_][]const SideSeg{ e.spec_segs, e.qsa_segs }, "pq") |segs, letter| {
                for (segs, 0..) |sg, j| {
                    if (statIfPath(&self.fs, ep.seg(letter, j)) == null) billed += sg.bytes;
                }
            }
            for (e.ssm_positions, e.ssm_bytes) |pos, b| {
                if (statIfPath(&self.fs, ep.ssm(pos)) == null) billed += b;
            }
            for (e.grown, 0..) |gb, i| {
                if (statIfPath(&self.fs, ep.grown(i + 1)) == null) billed += gb;
            }
            for (e.rings) |r| {
                if (statIfPath(&self.fs, ep.ring(r.pos)) == null) billed += r.bytes;
            }
            if (e.qsa_history_bytes > 0 and !e.inherited_qsa and statIfPath(&self.fs, ep.file("qsa.safetensors")) == null) {
                billed += e.qsa_history_bytes;
            }
            for (e.chunk_bytes, 0..) |cb, i| {
                if (statIfPath(&self.fs, ep.chunk(i)) == null) billed += cb;
            }
            e.bytes = billed;
        }

        pub fn loadEntry(self: *DiskTier, id: u64) ?LoadedEntry {
            return loadEntryAt(self.allocator, &self.fs, self.root, self.chunk_tokens, id);
        }

        /// Non-blocking: does entry `id` still have files staged or in flight? An unarmed tier
        /// answers false (its writes were synchronous).
        pub fn entryWritesPending(self: *DiskTier, id: u64) bool {
            const w = self.writer orelse return false;
            const ep = EntryPath.init(self.root, id) catch return false;
            return w.pendingPrefix(ep.dirSlash());
        }

        pub fn isRestoringEntry(self: *const DiskTier, id: u64) bool {
            const r = self.restoring orelse return false;
            return r.id == id;
        }

        pub fn restoringPos(self: *const DiskTier, id: u64) ?u32 {
            const r = self.restoring orelse return null;
            return if (r.id == id) r.pos else null;
        }

        /// The grid a tier's restore points sit on: its row segments', else the one its load's prefills checkpoint on
        /// (`hold_stride`). 1 where the tier was told neither: every point is then a grid point, and none is dropped as off it.
        pub fn pointGrid(self: *const DiskTier) u32 {
            if (self.grown) |g| return g.span;
            return @max(self.hold_stride, 1);
        }

        /// The grid for `e`: uses `self.grown.span`, falling back to `e.grown_span` persisted in `meta.json` (so a tier
        /// reopened before `setDiskGrownSpec` still knows the entry's row-segment grid), else `self.hold_stride`.
        pub fn pointGridFor(self: *const DiskTier, e: *const IndexEntry) u32 {
            if (self.grown) |g| return g.span;
            if (e.grown_span > 0) return e.grown_span;
            return @max(self.hold_stride, 1);
        }

        pub fn dropSuperseded(self: *const DiskTier, positions: *std.ArrayList(u32), landed: u32, keep_pos: ?u32) void {
            dropSupersededWithGrid(pointGrid(self), positions, landed, keep_pos);
        }

        pub fn highestSsmPosAtOrBelow(self: *const DiskTier, idx: usize, limit: u32) ?u32 {
            return highestSsmPosInSlice(self.entries.items[idx].ssm_positions, limit);
        }

        pub const DeleteFileOutcome = struct {
            deleted: bool,
            freed: u64,
            shared_kept: bool,
        };

        pub fn deleteSsmFileOutcome(self: *DiskTier, id: u64, pos: u32) DeleteFileOutcome {
            if (heldIndex(self, id, pos)) |i| {
                const sz: u64 = self.held.items[i].bytes.len;
                dropHeldAt(self, i);
                return .{ .deleted = true, .freed = sz, .shared_kept = false };
            }
            var ep = EntryPath.init(self.root, id) catch return .{ .deleted = false, .freed = 0, .shared_kept = false };
            const path = ep.ssm(pos) catch return .{ .deleted = false, .freed = 0, .shared_kept = false };
            // A staged checkpoint may still be in the writer's queue; fence it before deleting, or
            // the write lands a file no index names.
            if (self.writer) |w| w.fence(path);
            const st = self.fs.stat(path);
            if (!self.fs.deleteFileChecked(path)) return .{ .deleted = false, .freed = 0, .shared_kept = false };
            if (st) |s| {
                if (s.nlink > 1) return .{ .deleted = true, .freed = 0, .shared_kept = true };
                return .{ .deleted = true, .freed = s.size, .shared_kept = false };
            }
            return .{ .deleted = true, .freed = 0, .shared_kept = false };
        }

        pub fn deleteSsmFileChecked(self: *DiskTier, id: u64, pos: u32) bool {
            return deleteSsmFileOutcome(self, id, pos).deleted;
        }

        pub fn deleteSsmFile(self: *DiskTier, id: u64, pos: u32) void {
            _ = deleteSsmFileChecked(self, id, pos);
        }

        pub fn heldIndex(self: *const DiskTier, id: u64, pos: u32) ?usize {
            return heldIndexIn(self.held.items, id, pos);
        }

        pub fn dropHeldAt(self: *DiskTier, i: usize) void {
            const h = self.held.orderedRemove(i);
            self.held_bytes -|= h.bytes.len;
            self.allocator.free(h.bytes);
        }

        pub fn dropHeldOf(self: *DiskTier, id: u64) void {
            var i: usize = 0;
            while (i < self.held.items.len) {
                if (self.held.items[i].id == id) dropHeldAt(self, i) else i += 1;
            }
        }

        /// Takes `pos` out of entry `id`'s listed points (a held point that goes unwritten); its manifest on disk still
        /// names it, and the next scan drops it there, as it drops any point whose file is missing.
        pub fn unlistPoint(self: *DiskTier, id: u64, pos: u32) void {
            unlistPointWithFreed(self, id, pos, null);
        }

        fn unlistPointWithFreed(self: *DiskTier, id: u64, pos: u32, freed_opt: ?u64) void {
            const e = for (self.entries.items) |*e| {
                if (e.id == id) break e;
            } else return;
            const at = std.mem.indexOfScalar(u32, e.ssm_positions, pos) orelse return;
            const sz = e.ssm_bytes[at];
            const delta = freed_opt orelse sz;
            std.mem.copyForwards(u32, e.ssm_positions[at..], e.ssm_positions[at + 1 ..]);
            std.mem.copyForwards(u64, e.ssm_bytes[at..], e.ssm_bytes[at + 1 ..]);
            disk_format.shrinkOwned(u32, self.allocator, &e.ssm_positions, &e.ssm_positions_cap, e.ssm_positions.len - 1);
            disk_format.shrinkOwned(u64, self.allocator, &e.ssm_bytes, &e.ssm_bytes_cap, e.ssm_bytes.len - 1);
            e.bytes -|= delta;
            self.total_bytes -|= delta;
        }

        /// Before `idx` is evicted: hard-link its highest point inside the prefix a resident entry provably holds
        /// the same rows for into that entry, when it beats that entry's own. Heirs keep points only past where they
        /// diverged, so once the oldest record of a conversation went a request that changed an early image restored
        /// nothing. The point's bytes move to the heir's bill: the tier's total stays the bytes on disk.
        pub fn bequeathPoint(self: *DiskTier, idx: usize) void {
            const dead = &self.entries.items[idx];
            if (dead.poisoned or dead.rings.len > 0) return;
            var best: ?struct { heir: usize, pos: u32, bytes: u64 } = null;
            for (self.entries.items, 0..) |*e, i| {
                if (i == idx or e.poisoned or e.rings.len > 0 or !std.meta.eql(e.quant, dead.quant)) continue;
                const media_cap = commitShares(e, .{ .key = dead.vision_key, .start = dead.media_start });
                const token_shared: u32 = @intCast(@min(commonPrefixLen(e.tokens, dead.tokens), e.kv_len, dead.kv_len));
                const shared: u32 = if (self.grown != null) token_shared else @min(token_shared, media_cap);
                const own: u32 = highestSsmPosAtOrBelow(self, i, shared) orelse 0;
                for (dead.ssm_positions, dead.ssm_bytes) |p, b| {
                    if (p > shared) break;
                    if (p <= own or (best != null and p <= best.?.pos)) continue;
                    // Skip held or unlanded points so they cannot shadow a lower landed point that CAN be bequeathed.
                    if (heldIndex(self, dead.id, p) != null) continue;
                    var ep = EntryPath.init(self.root, dead.id) catch continue;
                    const old_abs = ep.ssm(p) catch continue;
                    if (self.writer) |w| if (w.isPending(old_abs)) continue;
                    if (self.fs.size(old_abs) != b) continue;
                    // Past `media_cap` on a split tier, only a grid point whose every segment is a hard link
                    // proves identical rows; an off-grid tail is unverified past `k * span`.
                    if (p > media_cap and (dead.grown_span == 0 or p % dead.grown_span != 0)) continue;
                    if (!sameRowsBelow(self, dead, e, p)) continue;
                    best = .{ .heir = i, .pos = p, .bytes = b };
                }
            }
            const pick = best orelse return;
            linkPointInto(self, dead.id, pick.heir, pick.pos, pick.bytes) catch |err| {
                log.warn("  [disk-cache] keeping e{d}'s point at {d} failed: {s}\n", .{ dead.id, pick.pos, @errorName(err) });
                return;
            };
            log.info("  [disk-cache] e{d} keeps e{d}'s restore point at {d} by hard link\n", .{ self.entries.items[pick.heir].id, dead.id, pick.pos });
        }

        pub fn sameRowsBelow(self: *DiskTier, a: *const IndexEntry, b: *const IndexEntry, p: u32) bool {
            return sameRowsBelowAt(&self.fs, self.root, self.points_hold_state, self.chunk_tokens, self.grown != null, self.seg_span, a, b, p);
        }

        /// Hard-link entry `from`'s point at `pos` into entry `heir_idx` and list it there, billed to it.
        pub fn linkPointInto(self: *DiskTier, from: u64, heir_idx: usize, pos: u32, bytes: u64) !void {
            const heir = &self.entries.items[heir_idx];
            if (std.mem.indexOfScalar(u32, heir.ssm_positions, pos) != null) return error.PointAlreadyListed;
            var ep_old = try EntryPath.init(self.root, from);
            var ep_new = try EntryPath.init(self.root, heir.id);
            const old_abs = try ep_old.ssm(pos);
            const new_abs = try ep_new.ssm(pos);
            if (self.writer) |w| if (w.isPending(old_abs)) return error.PointNotLanded;
            if (self.fs.size(old_abs) != bytes) return error.PointNotLanded;
            try self.fs.hardLink(old_abs, new_abs);
            errdefer self.fs.deleteFile(new_abs);
            var at: usize = 0;
            while (at < heir.ssm_positions.len and heir.ssm_positions[at] < pos) at += 1;
            const positions = try self.allocator.alloc(u32, heir.ssm_positions.len + 1);
            errdefer self.allocator.free(positions);
            const sizes = try self.allocator.alloc(u64, heir.ssm_bytes.len + 1);
            errdefer self.allocator.free(sizes);
            @memcpy(positions[0..at], heir.ssm_positions[0..at]);
            positions[at] = pos;
            @memcpy(positions[at + 1 ..], heir.ssm_positions[at..]);
            @memcpy(sizes[0..at], heir.ssm_bytes[0..at]);
            sizes[at] = bytes;
            @memcpy(sizes[at + 1 ..], heir.ssm_bytes[at..]);
            var next = heir.*;
            next.ssm_positions = positions;
            next.ssm_positions_cap = 0;
            next.ssm_bytes = sizes;
            next.ssm_bytes_cap = 0;
            next.bytes += bytes;
            next.meta_dirty = false;
            try writeMeta(self, next);
            disk_format.freeOwned(u32, self.allocator, &heir.ssm_positions, &heir.ssm_positions_cap);
            disk_format.freeOwned(u64, self.allocator, &heir.ssm_bytes, &heir.ssm_bytes_cap);
            heir.* = next;
            // Hard-linking an existing inode allocates 0 new disk bytes; `bytesFreedByRemovingAt` and
            // `thinOffGridPointsMode` credit the inode's size only when its last link (`nlink <= 1`) goes.
        }
    };
}

test "decodeTokensLe: the 32-byte vector load is bit-exact against the scalar readInt over edge lengths" {
    const t = std.testing;
    const a = t.allocator;
    const lens = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127 };
    var prng = std.Random.DefaultPrng.init(0x70be_11d3);
    const rnd = prng.random();
    for (lens) |n| {
        const raw = try a.alloc(u8, n * 4);
        defer a.free(raw);
        const want = try a.alloc(u32, n);
        defer a.free(want);
        const got = try a.alloc(u32, n);
        defer a.free(got);
        for (0..6) |kind| {
            switch (kind) {
                0 => @memset(raw, 0x00),
                1 => @memset(raw, 0xFF),
                2 => @memset(raw, 0x80),
                3 => @memset(raw, 0x7F),
                4 => for (raw, 0..) |*b, i| {
                    b.* = @truncate(i);
                },
                // 0x00 0x00 0x00 0x80 repeating: every token is 0x8000_0000
                else => for (raw, 0..) |*b, i| {
                    b.* = if (i % 4 == 3) 0x80 else 0x00;
                },
            }
            for (want, 0..) |*w, i| w.* = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
            @memset(got, 0xDEAD_BEEF);
            decodeTokensLe(raw, got);
            try t.expectEqualSlices(u32, want, got);
        }
        // Random bytes, including every u32 boundary value.
        for (raw) |*b| b.* = @truncate(rnd.int(u32));
        for (want, 0..) |*w, i| w.* = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
        @memset(got, 0);
        decodeTokensLe(raw, got);
        try t.expectEqualSlices(u32, want, got);
    }
    // The u32 extremes, eight at a time so the vector path (not the tail) decodes them.
    const raw = [_]u8{
        0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
        0x00, 0x00, 0x00, 0x80, 0xFF, 0xFF, 0xFF, 0x7F,
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
        0xFF, 0xFF, 0xFF, 0x7F, 0x00, 0x00, 0x00, 0x80,
    };
    var got: [8]u32 = undefined;
    decodeTokensLe(&raw, &got);
    try t.expectEqualSlices(u32, &.{
        0, 0xFFFF_FFFF, 0x8000_0000, 0x7FFF_FFFF,
        1, 0x0100_0000, 0x7FFF_FFFF, 0x8000_0000,
    }, &got);
}

test "kvp budget: oversized sole sidecar is evicted before async metadata is staged" {
    const t = std.testing;
    const util = @import("kv_disk_helpers_test.zig");
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var tier = try util.growTier(t.io, try util.tmpRoot(&tmp, t.io, &buf), "kvp-async", false, true);
    defer tier.deinit();
    const writer = tier.writer orelse return error.NoBackgroundWriter;
    writer.setPaused(true);
    defer writer.setPaused(false);
    tier.kvp_required = true;
    tier.max_bytes = 1;
    var store = try kv_store.Store.open(t.allocator, tier.root, .{ .page_bytes = 4096, .layers = 1, .max_pages = 1 });
    defer store.close();
    for ([_]bool{ false, true }, 1..) |pending, id| {
        try tier.entries.append(t.allocator, .{
            .id = id,
            .tokens = &.{},
            .kv_len = 0,
            .has_tools = false,
            .quant = .dense,
            .bytes = 0,
            .chunk_bytes = &.{},
            .ssm_positions = &.{},
            .ssm_bytes = &.{},
            .last_used = 0,
        });
        if (pending) try tier.writeMeta(tier.entries.items[0]);
        const delta = try store.createDelta(0, @intCast(id), null, 0);
        defer delta.destroy();
        _ = try delta.seal(id);
        try tier.adoptSealedKvp(id, null, 0, 0);
        try t.expectEqual(0, tier.entryCount());
        try t.expectEqual(0, tier.kvp_live_bytes);
        try t.expectEqual(0, writer.pendingBytes());
    }
}

test "proof(DiskRestoreLedger.scan_link_fault): failed entry append leaves shared inode unbilled for surviving sibling" {
    // proof/prefix-cooler/DiskRestoreLedger.lean: scan_link_fault
    const t = std.testing;
    const util = @import("kv_disk_helpers_test.zig");
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var tier = try util.growTier(t.io, try util.tmpRoot(&tmp, t.io, &buf), "scan-link-fault", false, false);
    defer tier.deinit();

    // Two entry dirs sharing one hard-linked 4096-byte chunk file (nlink == 2).
    const id_a = try tier.claimEntryId();
    const id_b = try tier.claimEntryId();
    var ep_a = try EntryPath.init(tier.root, id_a);
    var ep_b = try EntryPath.init(tier.root, id_b);
    const chunk_payload: [4096]u8 = @splat(0x5A);
    try tier.fs.writeInPlace(try ep_a.chunk(0), &chunk_payload, .kv);
    try tier.fs.hardLink(try ep_a.chunk(0), try ep_b.chunk(0));

    var e_a: IndexEntry = .{
        .id = id_a,
        .tokens = &.{},
        .kv_len = 128,
        .has_tools = false,
        .quant = .dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 0,
    };
    var e_b: IndexEntry = .{
        .id = id_b,
        .tokens = &.{},
        .kv_len = 128,
        .has_tools = false,
        .quant = .dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 0,
    };

    var seen = std.AutoHashMap(u64, void).init(t.allocator);
    defer seen.deinit();

    // Inject immediate OOM on `e_a` so `entries.ensureUnusedCapacity` fails before `seen` is touched.
    const TierOps = Ops(@TypeOf(tier));
    var fail_alloc = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    const real_alloc = tier.allocator;
    tier.allocator = fail_alloc.allocator();
    const admitted_a = TierOps.admitScannedEntry(&tier, &e_a, &seen);
    tier.allocator = real_alloc;

    try t.expect(!admitted_a);
    try t.expectEqual(@as(usize, 0), seen.count());
    try t.expectEqual(@as(usize, 0), tier.entryCount());
    try t.expectEqual(@as(u64, 0), tier.total_bytes);

    // Surviving sibling `e_b` must bill the full 4096-byte hard-linked chunk, never 0.
    try t.expect(TierOps.admitScannedEntry(&tier, &e_b, &seen));
    try t.expectEqual(@as(usize, 1), tier.entryCount());
    try t.expectEqual(@as(u64, 4096), tier.entries.items[0].bytes);
    try t.expectEqual(@as(u64, 4096), tier.total_bytes);
}

test "proof(DiskRestoreLedger.reader_limit): KvpPins.pin rejects u32 reader overflow without wrapping" {
    // proof/prefix-cooler/DiskRestoreLedger.lean: reader_limit
    const t = std.testing;
    var pins: KvpPins = .{};
    try pins.pin(7);
    pins.counts[0] = std.math.maxInt(u32);
    try expectError(error.TooManyKvpReaders, pins.pin(7));
    try t.expectEqual(std.math.maxInt(u32), pins.count(7));
    try t.expectEqual(@as(usize, 1), pins.used);
}

test "proof(DiskRestoreLedger.clear_during_restore, poison_bypass): invalidateAll and dropPoisonedEntries spare restoring and pinned entries" {
    // proof/prefix-cooler/DiskRestoreLedger.lean: clear_during_restore, poison_bypass
    const t = std.testing;
    const util = @import("kv_disk_helpers_test.zig");
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var tier = try util.growTier(t.io, try util.tmpRoot(&tmp, t.io, &buf), "clear-poison-guard", false, false);
    defer tier.deinit();

    // Active restore on unpinned e7 + idle e8: invalidateAll must spare e7 and remove e8.
    try tier.entries.append(t.allocator, .{
        .id = 7,
        .tokens = &.{},
        .kv_len = 512,
        .has_tools = false,
        .quant = .dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 1,
    });
    try tier.entries.append(t.allocator, .{
        .id = 8,
        .tokens = &.{},
        .kv_len = 512,
        .has_tools = false,
        .quant = .dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 2,
    });
    tier.restoring = .{ .id = 7, .pos = 512 };
    tier.invalidateAll();
    try t.expectEqual(@as(usize, 1), tier.entryCount());
    try t.expectEqual(@as(u64, 7), tier.entries.items[0].id);

    // Poisoned e7 (restoring) + poisoned e9 (pinned sidecar): dropPoisonedEntries spares both.
    var store = try kv_store.Store.open(t.allocator, tier.root, .{ .page_bytes = 4096, .layers = 1, .max_pages = 1 });
    defer store.close();
    try tier.entries.append(t.allocator, .{
        .id = 9,
        .tokens = &.{},
        .kv_len = 512,
        .has_tools = false,
        .quant = .dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 3,
    });
    const delta = try store.createDelta(0, 9, null, 0);
    defer delta.destroy();
    _ = try delta.seal(9);
    try tier.adoptSealedKvp(9, null, 0, 0);
    try tier.pinKvpEntry(9);
    _ = tier.poisonAll("unattributed-test");

    tier.dropPoisonedEntries();
    try t.expectEqual(@as(usize, 2), tier.entryCount());

    // Once restore finishes, e7 drops while pinned e9 still survives.
    tier.restoring = null;
    tier.dropPoisonedEntries();
    try t.expectEqual(@as(usize, 1), tier.entryCount());
    try t.expectEqual(@as(u64, 9), tier.entries.items[0].id);

    // Once e9 unpins, dropPoisonedEntries reclaims it.
    tier.unpinKvpEntry(9);
    tier.dropPoisonedEntries();
    try t.expectEqual(@as(usize, 0), tier.entryCount());
    try t.expectEqual(@as(u64, 0), tier.kvp_live_bytes);
}

test "proof(DiskRestoreLedger.last_owner_retry): worker final unpin triggers deferred budget retry on next owner unpin" {
    // proof/prefix-cooler/DiskRestoreLedger.lean: last_owner_retry
    const t = std.testing;
    const util = @import("kv_disk_helpers_test.zig");
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var tier = try util.growTier(t.io, try util.tmpRoot(&tmp, t.io, &buf), "worker-retry", false, false);
    defer tier.deinit();

    var store = try kv_store.Store.open(t.allocator, tier.root, .{ .page_bytes = 4096, .layers = 1, .max_pages = 2 });
    defer store.close();
    for ([_]u64{ 1, 2 }) |id| {
        try tier.entries.append(t.allocator, .{
            .id = id,
            .tokens = &.{},
            .kv_len = 128,
            .has_tools = false,
            .quant = .dense,
            .bytes = 0,
            .chunk_bytes = &.{},
            .ssm_positions = &.{},
            .ssm_bytes = &.{},
            .last_used = id,
        });
        const delta = try store.createDelta(0, @intCast(id), null, 0);
        defer delta.destroy();
        _ = try delta.seal(id);
        try tier.adoptSealedKvp(id, null, 0, 0);
    }
    const one_kvp = tier.entries.items[0].kvp_bytes;
    tier.max_bytes = one_kvp;
    try tier.pinKvpEntry(1);
    try tier.pinKvpEntry(2);
    try tier.pinKvpEntry(2);
    tier.enforceBudget();
    try t.expect(tier.budget_deferred);
    try t.expectEqual(@as(usize, 2), tier.entryCount());

    // Worker releases the sole pin on e1: leaves eviction to owner, sets `worker_unpinned`.
    const worker = try std.Thread.spawn(.{}, @TypeOf(tier).unpinKvpEntry, .{ &tier, @as(u64, 1) });
    worker.join();
    try t.expect(tier.budget_deferred);
    try t.expect(!tier.isKvpPinned(1));
    try t.expect(tier.kvp_pins.worker_unpinned.load(.acquire));
    try t.expectEqual(@as(usize, 2), tier.entryCount());

    // Owner releases ONE of e2's two pins (not last for e2): `worker_unpinned` triggers immediate retry and evicts e1.
    tier.unpinKvpEntry(2);
    try t.expect(!tier.kvp_pins.worker_unpinned.load(.acquire));
    try t.expect(!tier.budget_deferred);
    try t.expectEqual(@as(usize, 1), tier.entryCount());
    try t.expectEqual(@as(u64, 2), tier.entries.items[0].id);

    tier.unpinKvpEntry(2);
}

test "proof(DiskRestoreLedger.bill_factor): factored budget formula matches unfactored saturating minimum across u64 extremes" {
    // proof/prefix-cooler/DiskRestoreLedger.lean: bill_factor
    const t = std.testing;
    const vals = [_]u64{ 0, 1, 7, 4096, std.math.maxInt(u64) - 4096, std.math.maxInt(u64) - 1, std.math.maxInt(u64) };
    for (vals) |total| {
        for (vals) |held| {
            for (vals) |live| {
                for (vals) |kvp| {
                    for (vals) |pending| {
                        const unfactored = @min((total -| held) +| kvp, (live +| kvp) +| pending);
                        const factored = kvp +| @min(total -| held, live +| pending);
                        try t.expectEqual(unfactored, factored);
                    }
                }
            }
        }
    }
}

test "enforceBudget sets budget_deferred when returning early on pending writes" {
    const t = std.testing;
    const util = @import("kv_disk_helpers_test.zig");
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    var tier = try util.growTier(t.io, try util.tmpRoot(&tmp, t.io, &pbuf), "pending-defer", false, false);
    defer tier.deinit();
    try tier.entries.append(t.allocator, .{
        .id = 7,
        .tokens = &.{},
        .kv_len = 0,
        .has_tools = false,
        .quant = .dense,
        .bytes = 4096,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 1,
    });
    tier.total_bytes = 4096;
    tier.max_bytes = 1;
    var writer = @import("kv_disk_writer.zig").Writer.init(t.allocator, t.io);
    defer writer.deinit();
    const ep = try EntryPath.init(tier.root, 7);
    writer.inflight_path = ep.dirSlash();
    writer.inflight_bytes = 4096;
    defer {
        writer.inflight_path = null;
        writer.inflight_bytes = 0;
    }
    tier.writer = &writer;
    defer tier.writer = null;
    tier.enforceBudget();
    try t.expect(tier.budget_deferred);
    try t.expectEqual(@as(usize, 1), tier.entryCount());
}

test "selectStoreTarget skips extend_idx for pinned or base .kvp sidecars" {
    const t = std.testing;
    const util = @import("kv_disk_helpers_test.zig");
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    var tier = try util.growTier(t.io, try util.tmpRoot(&tmp, t.io, &pbuf), "kvp-no-extend", false, false);
    defer tier.deinit();

    const toks1 = try t.allocator.dupe(u32, &.{ 1, 2, 3, 4 });
    const toks2 = try t.allocator.dupe(u32, &.{ 1, 2, 3, 4, 5, 6 });
    defer t.allocator.free(toks2);
    try tier.entries.append(t.allocator, .{
        .id = 1,
        .tokens = toks1,
        .kv_len = 4,
        .has_tools = false,
        .quant = .dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 1,
        .kvp_bytes = 4096,
    });
    // Unpinned non-base entry may be extended.
    const tgt_open = tier.selectStoreTarget(toks2, 6, false, .dense, .{ .key = 0, .start = null }, null, null, &.{});
    try t.expectEqual(@as(?usize, 0), tgt_open.extend_idx);

    // Pinned entry must NOT be extended in place.
    try tier.pinKvpEntry(1);
    const tgt_pinned = tier.selectStoreTarget(toks2, 6, false, .dense, .{ .key = 0, .start = null }, null, null, &.{});
    try t.expectEqual(@as(?usize, null), tgt_pinned.extend_idx);
    tier.unpinKvpEntry(1);

    // Delta parent base entry must NOT be extended in place (child branches off the shared prefix).
    {
        const child_toks = try t.allocator.dupe(u32, &.{ 1, 2, 3, 4, 9, 10 });
        errdefer t.allocator.free(child_toks);
        try tier.entries.append(t.allocator, .{
            .id = 2,
            .tokens = child_toks,
            .kv_len = 6,
            .has_tools = false,
            .quant = .dense,
            .bytes = 0,
            .chunk_bytes = &.{},
            .ssm_positions = &.{},
            .ssm_bytes = &.{},
            .last_used = 2,
            .kvp_bytes = 4096,
            .kvp_base = 1,
        });
    }
    const tgt_base = tier.selectStoreTarget(toks2, 6, false, .dense, .{ .key = 0, .start = null }, null, null, &.{});
    try t.expectEqual(@as(?usize, null), tgt_base.extend_idx);
}

test "selectStoreTarget does not supersede kvp_required entry missing its .kvp sidecar" {
    const t = std.testing;
    const util = @import("kv_disk_helpers_test.zig");
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    var tier = try util.growTier(t.io, try util.tmpRoot(&tmp, t.io, &pbuf), "kvp-req-retry", false, false);
    defer tier.deinit();
    tier.kvp_required = true;

    const toks = try t.allocator.dupe(u32, &.{ 10, 20, 30, 40 });
    try tier.entries.append(t.allocator, .{
        .id = 9,
        .tokens = toks,
        .kv_len = 4,
        .has_tools = false,
        .quant = .dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 1,
        .kvp_bytes = 0,
    });
    const tgt = tier.selectStoreTarget(toks, 4, false, .dense, .{ .key = 0, .start = null }, null, null, &.{});
    try t.expect(!tgt.superseded);
    try t.expectEqual(@as(?usize, 0), tgt.ssm_only_idx);

    tier.entries.items[0].kvp_bytes = 4096;
    const tgt_ok = tier.selectStoreTarget(toks, 4, false, .dense, .{ .key = 0, .start = null }, null, null, &.{});
    try t.expect(tgt_ok.superseded);
}

test "refreshDiskBudget enforces deferred sole over-budget entry even when space probe returns null" {
    const t = std.testing;
    const util = @import("kv_disk_helpers_test.zig");
    const NullProbe = struct {
        fn probe(_: []const u8) ?disk_placement.VolumeSpace {
            return null;
        }
    };
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    var tier = try util.growTier(t.io, try util.tmpRoot(&tmp, t.io, &pbuf), "defer-drain", false, false);
    defer tier.deinit();
    tier.space_probe = NullProbe.probe;
    tier.max_bytes = 1;
    tier.total_bytes = 4096;
    try tier.entries.append(t.allocator, .{
        .id = 11,
        .tokens = &.{},
        .kv_len = 0,
        .has_tools = false,
        .quant = .dense,
        .bytes = 4096,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 1,
    });
    var ep = try EntryPath.init(tier.root, 11);
    try tier.fs.mkdirp(ep.dir());
    const payload: [4096]u8 = @splat(0xAB);
    try tier.fs.writeInPlace(try ep.chunk(0), &payload, .kv);

    var writer = @import("kv_disk_writer.zig").Writer.init(t.allocator, t.io);
    defer writer.deinit();
    writer.inflight_path = ep.dirSlash();
    writer.inflight_bytes = 4096;
    defer {
        writer.inflight_path = null;
        writer.inflight_bytes = 0;
    }
    tier.writer = &writer;
    defer tier.writer = null;
    tier.enforceBudget();
    try t.expect(tier.budget_deferred);
    try t.expectEqual(@as(usize, 1), tier.entryCount());

    // Once the background writer drains, refreshDiskBudgetIfDue must re-run enforcement.
    writer.inflight_path = null;
    writer.inflight_bytes = 0;
    try t.expect(tier.refreshDiskBudgetIfDue());
    try t.expect(!tier.budget_deferred);
    try t.expectEqual(@as(usize, 0), tier.entryCount());
}
