const std = @import("std");
const builtin = @import("builtin");
const shared_cell = @import("shared_cell.zig");
const testing = std.testing;
const io_util = @import("io_util.zig");
const log = @import("log.zig");
const prefix_vfs = @import("prefix_vfs.zig");
const setting_source = @import("setting_source.zig");
const expectError = @import("test_expect.zig").expectError;

/// One piece of a writer-armed commit: the bytes it stages before its manifest commits. The
/// commit runs pieces until the entry is whole, so a crash keeps every finished piece.
pub const FLUSH_PIECE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Guard against a commit that never completes: 64 pieces is 128 GiB, past any tier.
pub const MAX_FLUSH_PIECES: usize = 64;

/// Free space the tier never uses, for resolution, every store and the report alike. Sizes are binary
/// (1 GB = 1 GiB), as the flag parser reads them.
pub const DISK_FREE_RESERVE: u64 = 4 * 1024 * 1024 * 1024;

/// What the volume leaves the tier: free space less the reserve.
pub fn freeDiskRoom(free_bytes: u64) u64 {
    return free_bytes -| DISK_FREE_RESERVE;
}

/// Bytes this tier may occupy given the operator cap (0 = none) and the volume's free space; null when
/// nothing is left ("do not store"), never 0.
pub fn diskBudgetFromFreeSpace(operator_cap: u64, free_bytes: u64) ?u64 {
    const avail = freeDiskRoom(free_bytes);
    const budget = if (operator_cap == 0) avail else @min(operator_cap, avail);
    if (budget == 0) return null;
    return budget;
}

/// The unnamed SSD budget's ceiling, the slack added to the per-token formula, and the free space it leaves.
pub const DEFAULT_DISK_CAP: u64 = 20 * 1024 * 1024 * 1024;

pub const DEFAULT_DISK_SLACK: u64 = 2 * 1024 * 1024 * 1024;

/// Which term set the SSD budget.
pub const DiskBound = enum {
    formula,
    cap,
    free_disk,
    flag,

    pub fn label(self: DiskBound) []const u8 {
        return switch (self) {
            .formula => "the formula",
            .cap => "20 GB cap",
            .free_disk => "free disk - 4 GB",
            .flag => "the flag",
        };
    }
};

/// `bytes` is the budget now; `cap` is the operator's ceiling (the flag, or the formula / 20 GB cap), never
/// derived from free space, which the tier re-reads before every store.
pub const DefaultDiskBudget = struct { bytes: u64, bound: DiskBound, cap: u64 };

/// An operator's `--prefix-cache-disk` is the budget as given; unnamed it is
/// `min(entries x context x bytes_per_token + 2 GB, 20 GB, free + held - 4 GB)`, where `held` is what the tier
/// already occupies on the volume. Null when that is not positive.
pub fn resolveDiskBudget(explicit: bool, ask: u64, entries: u32, context: u64, bytes_per_token: u64, free_bytes: u64, held_bytes: u64) ?DefaultDiskBudget {
    if (explicit) return if (ask == 0) null else .{ .bytes = ask, .bound = .flag, .cap = ask };
    const formula = @as(u64, entries) *| context *| bytes_per_token +| DEFAULT_DISK_SLACK;
    const room = freeDiskRoom(free_bytes +| held_bytes);
    if (room == 0) return null;
    const cap = @min(formula, DEFAULT_DISK_CAP);
    var out: DefaultDiskBudget = .{ .bytes = cap, .bound = if (DEFAULT_DISK_CAP < formula) .cap else .formula, .cap = cap };
    if (room < cap) out = .{ .bytes = room, .bound = .free_disk, .cap = cap };
    return out;
}

fn toGb(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0);
}

/// The startup line for the SSD tier: the sizing terms and the bound that set the number.
/// `ask_source` names where an explicit number came from: the launch flag or the settings file.
pub fn allocatingDiskLine(buf: []u8, plan: DefaultDiskBudget, entries: u32, context: u64, bytes_per_token: u64, dir: []const u8, ask_source: []const u8) []const u8 {
    const text = if (plan.bound == .flag)
        std.fmt.bufPrint(buf, "Allocating {d:.1} GB SSD for the prefix cache ({s}) at {s}", .{ toGb(plan.bytes), ask_source, dir })
    else
        std.fmt.bufPrint(buf, "Allocating {d:.1} GB SSD for the prefix cache ({d} entries x {d} tokens x {d:.1} KB + 2 GB; bound: {s}) at {s}", .{ toGb(plan.bytes), entries, context, @as(f64, @floatFromInt(bytes_per_token)) / 1024.0, plan.bound.label(), dir });
    return text catch buf[0..0];
}

/// The per-turn usage line, also what the web page shows.
pub fn diskUsageLine(buf: []u8, used: u64, budget: u64, entries: u64) []const u8 {
    return std.fmt.bufPrint(buf, "[disk-cache] usage {d:.2} / {d:.1} GB, {d} entries", .{ toGb(used), toGb(budget), entries }) catch buf[0..0];
}

/// The startup line when no SSD budget remains; `off_by` names the source of an explicit 0, which is a request, not a shortage.
pub fn diskOffLine(buf: []u8, free_bytes: u64, dir: []const u8, off_by: ?[]const u8) []const u8 {
    if (off_by) |source| return std.fmt.bufPrint(buf, "SSD prefix cache OFF: set to 0 by {s}", .{source}) catch buf[0..0];
    return std.fmt.bufPrint(buf, "SSD prefix cache OFF: {d:.1} GB free at {s} leaves nothing after the 4 GB reserve", .{ toGb(free_bytes), dir }) catch buf[0..0];
}

/// `volumeSpace` of the nearest existing ancestor: the cache directory is created on first store.
pub fn volumeSpaceNear(path: []const u8) ?VolumeSpace {
    var p = path;
    while (true) {
        if (volumeSpace(p)) |v| return v;
        p = std.fs.path.dirname(p) orelse return null;
    }
}

/// Effective live SSD KV-offload directory: `override_dir` (`--kv-offload-dir` or `server.kv_offload_dir`)
/// when set, else `kv_offload` under SUSHI_PREFIX_CACHE_DIR or `$HOME/.cache/sushi`. Single source of truth
/// shared by all offload runtimes, load preflight, `memory-bill`, `/v1/settings`, and `/v1/models/load-preview`.
pub fn kvOffloadDir(override_dir: ?[]const u8, buf: *[std.fs.max_path_bytes]u8) []const u8 {
    if (override_dir) |d| if (d.len > 0 and d.len <= buf.len) {
        if (d.ptr != buf.ptr) @memcpy(buf[0..d.len], d);
        return buf[0..d.len];
    };
    if (std.c.getenv("SUSHI_PREFIX_CACHE_DIR")) |root_z| {
        const root = std.mem.span(root_z);
        if (std.fs.path.isAbsolute(root)) {
            if (std.fmt.bufPrint(buf, "{s}/kv_offload", .{root})) |p| return p else |_| {}
        }
    }
    if (std.c.getenv("HOME")) |home_z| {
        const home = std.mem.span(home_z);
        if (std.fmt.bufPrint(buf, "{s}/.cache/sushi/kv_offload", .{home})) |p| return p else |_| {}
    }
    return "/tmp/sushi-kv-offload";
}

/// macOS `struct statfs`, leading fields only; the rest is slack. std has no binding for it.
const DarwinStatfs = extern struct {
    f_bsize: u32,
    f_iosize: i32,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_fsid: [2]i32,
    f_owner: u32,
    f_type: u32,
    f_flags: u32,
    f_fssubtype: u32,
    f_fstypename: [16]u8,
    f_mntonname: [1024]u8,
    tail: [3072]u8,
};
extern "c" fn statfs(path: [*:0]const u8, buf: *DarwinStatfs) c_int;

extern fn sushi_volume_free_for_use(path: [*:0]const u8) u64;

pub const VolumeSpace = struct { free: u64, total: u64 };

pub const CacheVolume = struct {
    path: []u8,
    name: ?[]u8 = null,
    space: ?VolumeSpace = null,

    pub fn deinit(self: CacheVolume, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        if (self.name) |name| allocator.free(name);
    }
};

/// The volume of the cache root, probed on the HTTP connection thread.
pub fn cacheVolume(allocator: std.mem.Allocator) !CacheVolume {
    const base = try defaultBaseDir(allocator);
    defer allocator.free(base);
    const explicit = if (std.c.getenv("SUSHI_PREFIX_CACHE_DIR")) |p| std.mem.span(p).len > 0 else false;
    return cacheVolumeAt(allocator, base, explicit);
}

/// An explicit `base` that does not exist is unavailable (no space, no name) rather than the volume of its nearest
/// existing parent; the default root, created on first write, reports the volume it will land on.
pub fn cacheVolumeAt(allocator: std.mem.Allocator, base: []const u8, explicit: bool) !CacheVolume {
    var candidate: []const u8 = base;
    var resolved: [std.fs.max_path_bytes]u8 = undefined;
    var real: ?[]const u8 = null;
    while (true) {
        var input: [std.fs.max_path_bytes:0]u8 = undefined;
        if (candidate.len >= input.len) break;
        @memcpy(input[0..candidate.len], candidate);
        input[candidate.len] = 0;
        if (std.c.realpath(&input, &resolved)) |p| {
            real = std.mem.span(p);
            break;
        }
        if (explicit) break;
        candidate = std.fs.path.dirname(candidate) orelse break;
    }
    const display_path = if (real) |path|
        if (candidate.len == base.len) try allocator.dupe(u8, path) else try std.fmt.allocPrint(allocator, "{s}{s}", .{ path, base[candidate.len..] })
    else
        try allocator.dupe(u8, base);
    var out: CacheVolume = .{ .path = display_path };
    errdefer out.deinit(allocator);
    const path = real orelse return out;
    out.space = volumeSpace(path) orelse return out;
    if (builtin.os.tag == .macos) {
        var input: [std.fs.max_path_bytes:0]u8 = undefined;
        @memcpy(input[0..path.len], path);
        input[path.len] = 0;
        var st: DarwinStatfs = undefined;
        if (statfs(input[0..path.len :0].ptr, &st) != 0) {
            out.space = null;
            return out;
        }
        const mount = std.mem.sliceTo(&st.f_mntonname, 0);
        out.name = try allocator.dupe(u8, if (std.mem.eql(u8, mount, "/")) "/" else std.fs.path.basename(mount));
    }
    return out;
}

/// Free and total bytes of the volume holding `path`, or null when the query fails or returns
/// implausible numbers (the plausibility check is the ABI guard).
pub fn volumeSpace(path: []const u8) ?VolumeSpace {
    var buf: [std.fs.max_path_bytes + 1]u8 = undefined;
    if (path.len >= buf.len) return null;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    var st: DarwinStatfs = undefined;
    if (statfs(buf[0..path.len :0].ptr, &st) != 0) return null;
    const bsize: u64 = st.f_bsize;
    if (bsize < 512 or bsize > (1 << 20) or !std.math.isPowerOfTwo(bsize)) return null;
    if (st.f_blocks == 0 or st.f_bavail > st.f_blocks) return null;
    const total = bsize *| st.f_blocks;
    // statfs excludes purgeable space the OS releases on demand; ask what a write really gets.
    const granted = sushi_volume_free_for_use(buf[0..path.len :0].ptr);
    return .{ .free = freeForUse(granted, total, bsize *| st.f_bavail), .total = total };
}

/// Which of the two answers a write really gets: the OS grant when it is one, else statfs.
fn freeForUse(granted: u64, total: u64, statfs_free: u64) u64 {
    if (granted > 0 and granted <= total) return granted;
    return statfs_free;
}

/// How a `DiskTier` asks what the volume has left. Injectable: with the live probe hard-wired
/// every SSD-first test asserted a property of the tester's free disk space.
pub const SpaceProbeFn = *const fn (path: []const u8) ?VolumeSpace;

/// Test hook, armed through `DiskTier.armTestSpace`.
pub var test_space: ?VolumeSpace = null;

pub var test_qsa_overlay_mismatch = false;

pub const SharedState = struct {
    test_ssm_write_qsa_aux: bool = false,
};
pub const state_cell = shared_cell.Shared(SharedState, "disk_placement_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

/// How many free-space probes the test hook answered.
pub var test_space_probes: usize = 0;

pub fn testSpaceProbe(path: []const u8) ?VolumeSpace {
    _ = path;
    test_space_probes += 1;
    return test_space;
}

/// Sentinel marker stamped inside a prefix-cache root directory owned by sushi (`ensureCacheRootSentinel`).
/// `sweepBase` refuses to lock or delete entries under any directory that lacks this marker
/// (unless it is empty or contains only genuine legacy sushi cache metadata/namespaces).
pub const CACHE_ROOT_SENTINEL = ".sushi-kv-cache-root";

/// True when `name` is an entry directory created by sushi: `e<digits>` (e.g. `e1`, `e42`).
pub fn isEntryDirName(name: []const u8) bool {
    if (name.len < 2 or name[0] != 'e') return false;
    for (name[1..]) |c| if (!std.ascii.isDigit(c)) return false;
    return true;
}

/// True when `name` is a private tier root created by `ownPrivateRoot`: `p<pid>-<seq>`.
pub fn isPrivateRootName(name: []const u8) bool {
    if (name.len < 4 or name[0] != 'p') return false;
    const dash = std.mem.indexOfScalar(u8, name[1..], '-') orelse return false;
    if (dash == 0 or dash + 2 >= name.len) return false;
    for (name[1 .. 1 + dash]) |c| if (!std.ascii.isDigit(c)) return false;
    for (name[2 + dash ..]) |c| if (!std.ascii.isDigit(c)) return false;
    return true;
}

/// True when `dir_name` inside `base` looks like an existing sushi prefix-cache namespace
/// (holds `.lock`, `index.json`, a `v/` CAS layer, or an `e<digits>` entry with `meta.json`/`tokens.bin`).
fn dirLooksLikeSushiNamespace(io: std.Io, base: std.Io.Dir, dir_name: []const u8) bool {
    var d = base.openDir(io, dir_name, .{ .iterate = true }) catch return false;
    defer d.close(io);
    if (d.statFile(io, ROOT_LOCK_NAME, .{})) |_| return true else |_| {}
    if (d.statFile(io, "index.json", .{})) |_| return true else |_| {}
    if (d.openDir(io, "v", .{})) |vd_const| {
        var vd = vd_const;
        defer vd.close(io);
        if (vd.statFile(io, "journal", .{})) |_| return true else |_| {}
        if (vd.statFile(io, "snapshot", .{})) |_| return true else |_| {}
        if (vd.openDir(io, "packs", .{})) |pd_const| {
            var pd = pd_const;
            pd.close(io);
            return true;
        } else |_| {}
    } else |_| {}
    var it = d.iterate();
    while (it.next(io) catch null) |dent| {
        if (dent.kind != .directory or !isEntryDirName(dent.name)) continue;
        var ed = d.openDir(io, dent.name, .{}) catch continue;
        defer ed.close(io);
        if (ed.statFile(io, "meta.json", .{})) |_| return true else |_| {}
        if (ed.statFile(io, "tokens.bin", .{})) |_| return true else |_| {}
    }
    return false;
}

fn isNamespaceGateName(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".gate") and isNamespaceName(name[0 .. name.len - 5]);
}

/// Verifies `base_dir` is a sushi prefix-cache root and stamps `CACHE_ROOT_SENTINEL` when safe:
/// - Already has `CACHE_ROOT_SENTINEL` -> true.
/// - Completely empty -> stamps sentinel and returns true.
/// - Existing genuine legacy `~/.sushi/kv-cache` (contains only sushi cache namespaces/gates/`index.json`,
///   plus optional `.DS_Store`, with zero foreign files/dirs) -> stamps sentinel and returns true.
/// - Any directory containing foreign files or directories without the sentinel -> returns false
///   without stamping or modifying anything.
pub fn ensureCacheRootSentinel(io: std.Io, base_dir: []const u8) bool {
    var base = std.Io.Dir.openDirAbsolute(io, base_dir, .{ .iterate = true }) catch return false;
    defer base.close(io);
    if (base.statFile(io, CACHE_ROOT_SENTINEL, .{})) |st| {
        if (st.kind == .file) return true;
    } else |_| {}

    var non_ds: usize = 0;
    var saw_sushi = false;
    var it = base.iterate();
    while (it.next(io) catch return false) |dent| {
        if (dent.kind == .file and std.mem.eql(u8, dent.name, CACHE_ROOT_SENTINEL)) return true;
        if (dent.kind == .file and std.mem.eql(u8, dent.name, ".DS_Store")) continue;
        non_ds += 1;
        if (dent.kind == .file and std.mem.eql(u8, dent.name, "index.json")) {
            saw_sushi = true;
            continue;
        }
        if (dent.kind == .file and isNamespaceGateName(dent.name)) {
            saw_sushi = true;
            continue;
        }
        if (dent.kind == .directory and isNamespaceName(dent.name) and dirLooksLikeSushiNamespace(io, base, dent.name)) {
            saw_sushi = true;
            continue;
        }
        // Foreign file, symlink, or non-sushi directory: never stamp or sweep this root.
        return false;
    }
    if (non_ds > 0 and !saw_sushi) return false;
    const f = base.createFile(io, CACHE_ROOT_SENTINEL, .{ .truncate = false }) catch return false;
    f.close(io);
    return true;
}

/// Identity of the weights the persisted KV was computed against: absolute
/// model dir + config.json size/mtime. A re-downloaded or re-quantized
/// checkpoint rewrites config.json, which rolls the fingerprint and orphans
/// the stale KV (GC'd by the disk budget eventually; different fingerprint
/// dirs never mix). 16 hex chars of XxHash64.
/// Root-wide LRU sweep across sibling model fingerprints (never `keep_root`, which the tier's
/// own `scan` owns), oldest first until they fit `sibling_budget`, plus index-less strays that
// `layer` set: `path` is the entry's name inside that sibling's content-addressed layer.
const SweepVictim = struct { path: []u8, bytes: u64, mtime: i128, layer: ?*prefix_vfs.Vfs = null };

/// Sweeps sibling model roots under `base_dir` to keep total sibling usage under `sibling_budget`.
/// Roots locked by another live process are skipped; index-less entry dirs are deleted if they
/// are old enough to be crash leftovers. Best effort.
pub fn sweepBase(
    allocator: std.mem.Allocator,
    io: std.Io,
    base_dir: []const u8,
    keep_root: []const u8,
    sibling_budget: u64,
) void {
    if (!ensureCacheRootSentinel(io, base_dir)) {
        log.warn("  [disk-cache] refusing to sweep {s}: directory is not a sushi prefix-cache root (missing {s})\n", .{ base_dir, CACHE_ROOT_SENTINEL });
        return;
    }
    var base = std.Io.Dir.openDirAbsolute(io, base_dir, .{ .iterate = true }) catch return;
    defer base.close(io);

    var victims = std.ArrayList(SweepVictim).empty;
    defer {
        for (victims.items) |v| allocator.free(v.path);
        victims.deinit(allocator);
    }
    var total: u64 = 0;
    var strays: usize = 0;
    var seen = InodeSet.init(allocator);
    defer seen.deinit();
    // Each swept root's lock is held to the end: a root a live tier owns is skipped, and no tier
    // can take one while its entries are being deleted.
    var held = std.ArrayList(std.Io.File).empty;
    defer {
        for (held.items) |f| f.close(io);
        held.deinit(allocator);
    }
    var layers = std.ArrayList(*prefix_vfs.Vfs).empty;
    defer {
        for (layers.items) |v| {
            _ = v.reclaim();
            v.close();
        }
        layers.deinit(allocator);
    }

    var fps = base.iterate();
    while (fps.next(io) catch null) |fp| {
        if (fp.kind != .directory) continue;
        const fp_abs = std.fmt.allocPrint(allocator, "{s}/{s}", .{ base_dir, fp.name }) catch continue;
        defer allocator.free(fp_abs);
        if (std.mem.eql(u8, fp_abs, keep_root)) continue; // the live tier owns its own
        const lock = (lockRoot(io, fp_abs) catch continue) orelse continue;
        held.append(allocator, lock) catch {
            lock.close(io);
            continue;
        };
        reapPrivateRoots(allocator, io, fp_abs);
        if (openLayer(allocator, io, fp_abs)) |v| {
            if (layers.append(allocator, v)) |_| {
                strays += sweepLayer(allocator, v, &victims, &total);
            } else |_| v.close();
        }

        var fpd = std.Io.Dir.openDirAbsolute(io, fp_abs, .{ .iterate = true }) catch continue;
        defer fpd.close(io);
        var es = fpd.iterate();
        while (es.next(io) catch null) |dent| {
            if (dent.kind != .directory) continue;
            if (!isEntryDirName(dent.name)) continue;
            const e_abs = std.fmt.allocPrint(allocator, "{s}/{s}", .{ fp_abs, dent.name }) catch continue;
            const meta = std.fmt.allocPrint(allocator, "{s}/meta.json", .{e_abs}) catch {
                allocator.free(e_abs);
                continue;
            };
            defer allocator.free(meta);
            const st = std.Io.Dir.cwd().statFile(io, meta, .{}) catch {
                // No index: a crash leftover, OR another server's flush in progress (meta lands
                // last). Age is the only signal.
                if (dirYoungerThan(io, e_abs, STRAY_MIN_AGE_NS)) {
                    allocator.free(e_abs);
                    continue;
                }
                deleteTreeAbsolute(io, e_abs);
                allocator.free(e_abs);
                strays += 1;
                continue;
            };
            // A `.tmp` older than the same bar is a crash leftover of the writer's tmp+rename.
            reapStaleTmp(io, e_abs);
            const bytes = dirBytes(io, e_abs, &seen);
            total += bytes;
            victims.append(allocator, .{ .path = e_abs, .bytes = bytes, .mtime = st.mtime.nanoseconds }) catch {
                allocator.free(e_abs);
            };
        }
    }

    if (strays > 0) log.info("  [disk-cache] swept {d} stray entry directories under {s}\n", .{ strays, base_dir });
    if (total <= sibling_budget) return;

    std.mem.sort(SweepVictim, victims.items, {}, struct {
        fn lt(_: void, a: SweepVictim, b: SweepVictim) bool {
            return a.mtime < b.mtime;
        }
    }.lt);
    var freed: u64 = 0;
    for (victims.items) |v| {
        if (total -| freed <= sibling_budget) break;
        if (v.layer) |l| l.deleteTree(v.path) catch {} else deleteTreeAbsolute(io, v.path);
        freed += v.bytes;
    }
    if (freed > 0) {
        log.info("  [disk-cache] root-wide LRU freed {d} MB across other models ({d} MB held, {d} MB budget)\n", .{
            freed >> 20,
            total >> 20,
            sibling_budget >> 20,
        });
    }
}

/// A sibling root's content-addressed layer (`<root>/v`), or null when it has none. The caller holds the root's lock.
fn openLayer(allocator: std.mem.Allocator, io: std.Io, root_abs: []const u8) ?*prefix_vfs.Vfs {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const v_abs = std.fmt.bufPrint(&buf, "{s}/v", .{root_abs}) catch return null;
    var d = std.Io.Dir.openDirAbsolute(io, v_abs, .{}) catch return null;
    d.close(io);
    return prefix_vfs.Vfs.open(allocator, io, root_abs, .{}) catch null;
}

/// The plain-file sweep of one root's entries, on its content-addressed layer: an index-less entry old enough is a
/// stray and goes now; every other entry becomes a victim. Returns the strays removed.
fn sweepLayer(allocator: std.mem.Allocator, v: *prefix_vfs.Vfs, victims: *std.ArrayList(SweepVictim), total: *u64) usize {
    const ents = v.iterate(allocator, "") catch return 0;
    defer prefix_vfs.Vfs.freeEntries(allocator, ents);
    var seen = std.AutoHashMap(u64, void).init(allocator);
    defer seen.deinit();
    const now = v.nowNs();
    var strays: usize = 0;
    for (ents) |dent| {
        if (!dent.is_dir or !isEntryDirName(dent.name)) continue;
        const files = v.iterate(allocator, dent.name) catch continue;
        defer prefix_vfs.Vfs.freeEntries(allocator, files);
        var bytes: u64 = 0;
        var young = false;
        var meta_mtime: ?i128 = null;
        for (files) |f| {
            if (f.is_dir) continue;
            var pb: [std.fs.max_path_bytes]u8 = undefined;
            const sub = std.fmt.bufPrint(&pb, "{s}/{s}", .{ dent.name, f.name }) catch continue;
            const st = v.stat(sub) orelse continue;
            if (std.mem.eql(u8, f.name, "meta.json")) meta_mtime = st.mtime_ns;
            if (now -| st.mtime_ns < STRAY_MIN_AGE_NS) young = true;
            if (st.nlink > 1 and (seen.fetchPut(st.ino, {}) catch null) != null) continue;
            bytes += st.size;
        }
        const mtime = meta_mtime orelse {
            if (young) continue;
            v.deleteTree(dent.name) catch {};
            strays += 1;
            continue;
        };
        const name = allocator.dupe(u8, dent.name) catch continue;
        victims.append(allocator, .{ .path = name, .bytes = bytes, .mtime = mtime, .layer = v }) catch {
            allocator.free(name);
            continue;
        };
        total.* += bytes;
    }
    return strays;
}

/// The flock that marks a tier root as owned by a live tier (`DiskTier.root_lock`).
const ROOT_LOCK_NAME = ".lock";

/// Distinguishes the private roots of several tiers in one process.
var private_root_seq = std.atomic.Value(u32).init(0);

/// Take `<root_abs>/.lock` without waiting; the returned file holds the lock until closed.
/// Null when a live tier holds it. The lock file is never unlinked (a racing open would lock a
/// second inode).
pub fn lockRoot(io: std.Io, root_abs: []const u8) !?std.Io.File {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, "{s}/" ++ ROOT_LOCK_NAME, .{root_abs});
    return std.Io.Dir.createFileAbsolute(io, path, .{ .truncate = false, .lock = .exclusive, .lock_nonblocking = true }) catch |err| switch (err) {
        error.WouldBlock => null,
        else => err,
    };
}

/// The gate of one namespace, `<base>/<fingerprint>.gate`, taken blocking and held briefly. It lives beside the
/// namespace directory, never inside it, so deleting the namespace leaves it in place. A tier holds it while it
/// creates and locks its root; a clear holds it from its liveness check to the end of its delete. A root's own
/// `.lock` is inside the tree a clear deletes, so it cannot order a clear against a tier that opens meanwhile. The
/// file is never unlinked (a racing open would lock a second inode).
pub fn lockNamespaceGate(io: std.Io, base_abs: []const u8, fingerprint: []const u8) !std.Io.File {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, "{s}/{s}.gate", .{ base_abs, fingerprint });
    return std.Io.Dir.createFileAbsolute(io, path, .{ .truncate = false, .lock = .exclusive });
}

/// Does a live tier own `root_abs`? A root without a lock file has none.
pub fn rootIsLive(io: std.Io, root_abs: []const u8) bool {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/" ++ ROOT_LOCK_NAME, .{root_abs}) catch return true;
    const f = std.Io.Dir.openFileAbsolute(io, path, .{ .lock = .exclusive, .lock_nonblocking = true }) catch |err|
        return err != error.FileNotFound;
    f.close(io);
    return false;
}

/// Does a live tier own the namespace directory, through its shared root or a private `p<pid>-<n>` root inside it?
pub fn namespaceIsLive(io: std.Io, ns_abs: []const u8) bool {
    return rootIsLive(io, ns_abs) or privateRootIsLive(io, ns_abs);
}

pub fn privateRootIsLive(io: std.Io, ns_abs: []const u8) bool {
    var d = std.Io.Dir.openDirAbsolute(io, ns_abs, .{ .iterate = true }) catch return false;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch null) |dent| {
        if (dent.kind != .directory or !isPrivateRootName(dent.name)) continue;
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const sub = std.fmt.bufPrint(&buf, "{s}/{s}", .{ ns_abs, dent.name }) catch return true;
        if (rootIsLive(io, sub)) return true;
    }
    return false;
}

/// Create and lock a private root `<shared>/p<pid>-<n>` for a tier whose shared root is owned.
pub fn ownPrivateRoot(allocator: std.mem.Allocator, io: std.Io, shared_dir: []const u8) !struct { root: []u8, lock: std.Io.File } {
    for (0..8) |_| {
        const root = try std.fmt.allocPrint(allocator, "{s}/p{d}-{d}", .{ shared_dir, std.c.getpid(), private_root_seq.fetchAdd(1, .monotonic) });
        errdefer allocator.free(root);
        try io_util.makeDirPath(io, root);
        if (try lockRoot(io, root)) |lock| return .{ .root = root, .lock = lock };
        allocator.free(root);
    }
    return error.DiskCacheRootBusy;
}

/// Remove the private roots under `root_abs` whose tier is gone (a crash skips `deinit`). A young
/// one may belong to a tier between its mkdir and its lock.
pub fn reapPrivateRoots(allocator: std.mem.Allocator, io: std.Io, root_abs: []const u8) void {
    var d = std.Io.Dir.openDirAbsolute(io, root_abs, .{ .iterate = true }) catch return;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch null) |dent| {
        if (dent.kind != .directory or !isPrivateRootName(dent.name)) continue;
        const sub = std.fmt.allocPrint(allocator, "{s}/{s}", .{ root_abs, dent.name }) catch continue;
        defer allocator.free(sub);
        const lock = (lockRoot(io, sub) catch continue) orelse continue;
        defer lock.close(io);
        if (dirYoungerThan(io, sub, STRAY_MIN_AGE_NS)) continue;
        log.info("  [disk-cache] removing {s}, the private SSD tier of a process that is gone\n", .{sub});
        d.deleteTree(io, dent.name) catch {};
    }
}

/// How old an index-less entry directory must be before a sweep may treat it as a crash leftover.
pub const STRAY_MIN_AGE_NS: i128 = 10 * 60 * @as(i128, std.time.ns_per_s);

/// True when any regular file directly inside `dir_abs` was modified within `age_ns`. Unreadable = young.
fn dirYoungerThan(io: std.Io, dir_abs: []const u8, age_ns: i128) bool {
    var d = std.Io.Dir.openDirAbsolute(io, dir_abs, .{ .iterate = true }) catch return true;
    defer d.close(io);
    const now = std.Io.Timestamp.now(io, .real).nanoseconds;
    var it = d.iterate();
    while (it.next(io) catch null) |dent| {
        if (dent.kind != .file) continue;
        const st = d.statFile(io, dent.name, .{}) catch return true;
        if (now -| st.mtime.nanoseconds < age_ns) return true;
    }
    return false;
}

/// Delete `.tmp` files in `dir_abs` older than `STRAY_MIN_AGE_NS`.
fn reapStaleTmp(io: std.Io, dir_abs: []const u8) void {
    var d = std.Io.Dir.openDirAbsolute(io, dir_abs, .{ .iterate = true }) catch return;
    defer d.close(io);
    const now = std.Io.Timestamp.now(io, .real).nanoseconds;
    var it = d.iterate();
    while (it.next(io) catch null) |dent| {
        if (dent.kind != .file) continue;
        if (!std.mem.endsWith(u8, dent.name, ".tmp")) continue;
        const st = d.statFile(io, dent.name, .{}) catch continue;
        if (now -| st.mtime.nanoseconds < STRAY_MIN_AGE_NS) continue;
        d.deleteFile(io, dent.name) catch {};
    }
}

/// Bytes the tier `<base>/<fingerprint>` already holds on the volume: the files of every `e<id>` directory, and
/// the packs, journal and snapshot of a content-addressed layer (`v/`), which hold its files' bytes once.
pub fn tierBytes(io: std.Io, base_dir: []const u8, fingerprint: []const u8) u64 {
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = std.fmt.bufPrint(&root_buf, "{s}/{s}", .{ base_dir, fingerprint }) catch return 0;
    // Another live tier's bytes: a tier loading beside it keeps a private root (`DiskTier.init`).
    if (rootIsLive(io, root)) return 0;
    var d = std.Io.Dir.openDirAbsolute(io, root, .{ .iterate = true }) catch return 0;
    defer d.close(io);
    var seen = InodeSet.init(std.heap.page_allocator);
    defer seen.deinit();
    var total: u64 = 0;
    var it = d.iterate();
    while (it.next(io) catch null) |dent| {
        if (dent.kind != .directory) continue;
        var e_buf: [std.fs.max_path_bytes]u8 = undefined;
        if (std.mem.eql(u8, dent.name, "v")) {
            for ([_][]const u8{ "v", "v/packs" }) |sub| {
                const v_abs = std.fmt.bufPrint(&e_buf, "{s}/{s}", .{ root, sub }) catch continue;
                total +|= heldBytes(io, v_abs);
            }
            continue;
        }
        if (dent.name.len < 2 or dent.name[0] != 'e') continue;
        const e_abs = std.fmt.bufPrint(&e_buf, "{s}/{s}", .{ root, dent.name }) catch continue;
        total +|= dirBytes(io, e_abs, &seen);
    }
    return total;
}

/// Inodes already counted: chunk sharing hard-links one file into several entries.
pub const InodeSet = std.AutoHashMap(std.Io.File.INode, void);

/// Bytes of the regular files directly inside `dir_abs` whose inode `seen` has not counted yet.
pub fn dirBytes(io: std.Io, dir_abs: []const u8, seen: *InodeSet) u64 {
    var d = std.Io.Dir.openDirAbsolute(io, dir_abs, .{ .iterate = true }) catch return 0;
    defer d.close(io);
    var total: u64 = 0;
    var it = d.iterate();
    while (it.next(io) catch null) |dent| {
        if (dent.kind != .file) continue;
        const st = d.statFile(io, dent.name, .{}) catch continue;
        if (st.nlink > 1 and (seen.fetchPut(st.inode, {}) catch null) != null) continue;
        total += st.size;
    }
    return total;
}

/// Bytes the files directly inside `dir_abs` hold on the volume: a pack's punched pages are not (`Vfs.reclaim`).
fn heldBytes(io: std.Io, dir_abs: []const u8) u64 {
    var d = std.Io.Dir.openDirAbsolute(io, dir_abs, .{ .iterate = true }) catch return 0;
    defer d.close(io);
    var total: u64 = 0;
    var it = d.iterate();
    while (it.next(io) catch null) |dent| {
        if (dent.kind != .file) continue;
        var pb: [std.fs.max_path_bytes + 1]u8 = undefined;
        const p = std.fmt.bufPrintSentinel(&pb, "{s}/{s}", .{ dir_abs, dent.name }, 0) catch continue;
        var st: std.c.Stat = undefined;
        if (std.c.stat(p.ptr, &st) != 0) continue;
        total += @min(@as(u64, @intCast(st.size)), @as(u64, @intCast(st.blocks)) * 512);
    }
    return total;
}

pub fn deleteTreeAbsolute(io: std.Io, dir_abs: []const u8) void {
    const parent = std.fs.path.dirname(dir_abs) orelse return;
    const name = std.fs.path.basename(dir_abs);
    var pd = std.Io.Dir.openDirAbsolute(io, parent, .{ .iterate = true }) catch return;
    defer pd.close(io);
    pd.deleteTree(io, name) catch {};
}

fn fingerprintFile(h: *std.hash.XxHash64, io: std.Io, dir: std.Io.Dir, name: []const u8) void {
    h.update(name);
    h.update(&[_]u8{0});
    const st = dir.statFile(io, name, .{}) catch {
        h.update(&[_]u8{0});
        return;
    };
    h.update(&[_]u8{1});
    h.update(std.mem.asBytes(&st.size));
    const mt: i128 = st.mtime.nanoseconds;
    h.update(std.mem.asBytes(&mt));
}

/// Referenced shard filenames declared by `model.safetensors.index.json`, or null when absent or stale.
/// Free with `freeShardSet`.
pub fn indexShardSet(io: std.Io, dir: std.Io.Dir) ?std.StringHashMapUnmanaged(void) {
    const a = std.heap.page_allocator;
    const raw = dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 * 1024 * 1024)) catch
        (dir.readFileAlloc(io, "consolidated.safetensors.index.json", a, .limited(64 * 1024 * 1024)) catch return null);
    defer a.free(raw);
    var parsed = std.json.parseFromSlice(std.json.Value, a, raw, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const wm = parsed.value.object.get("weight_map") orelse return null;
    if (wm != .object) return null;
    var set: std.StringHashMapUnmanaged(void) = .empty;
    for (wm.object.values()) |v| {
        if (v != .string) continue;
        if (set.contains(v.string)) continue;
        const key = a.dupe(u8, v.string) catch continue;
        set.put(a, key, {}) catch {
            a.free(key);
            continue;
        };
    }
    // An index none of whose shards exist is stale (the repo was re-sharded
    // after this index was written); the directory is then the set.
    var any_present = false;
    var keys = set.keyIterator();
    while (keys.next()) |k| {
        _ = dir.statFile(io, k.*, .{}) catch continue;
        any_present = true;
        break;
    }
    if (!any_present) {
        log.warn("model.safetensors.index.json names no shard in this directory; loading every *.safetensors instead\n", .{});
        freeShardSet(&set);
        return null;
    }
    return set;
}

/// Free a set from `indexShardSet`.
pub fn freeShardSet(set: *std.StringHashMapUnmanaged(void)) void {
    var keys = set.keyIterator();
    while (keys.next()) |k| std.heap.page_allocator.free(k.*);
    set.deinit(std.heap.page_allocator);
}

pub fn modelFingerprint(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) ![]u8 {
    return modelFingerprintWithLayout(allocator, io, model_dir, null);
}

/// `layout` names a stored-state layout the model files do not tell apart; null keeps the historical fingerprint.
pub fn modelFingerprintWithLayout(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, layout: ?[]const u8) ![]u8 {
    return modelFingerprintFor(allocator, io, model_dir, layout, null);
}

/// Hash a JSON value in canonical form (sorted object keys, normalized numbers, whitespace-independent)
/// so formatting or key-order changes in `--config-overrides` do not orphan SSD prefix caches.
fn hashCanonicalJsonValue(h: *std.hash.XxHash64, arena: std.mem.Allocator, val: std.json.Value) !void {
    switch (val) {
        .null => h.update("N"),
        .bool => |b| h.update(if (b) "T" else "F"),
        .integer => |n| {
            // Normalize numbers through f64 when exact ([-2^53, 2^53]) so `4` and `4.0` hash identically.
            const max_exact_f64: i64 = @as(i64, 1) << 53;
            if (n >= -max_exact_f64 and n <= max_exact_f64) {
                const f: f64 = @floatFromInt(n);
                const bits: u64 = @bitCast(if (f == 0.0) @as(f64, 0.0) else f);
                h.update("D");
                h.update(std.mem.asBytes(&bits));
            } else {
                h.update("I");
                h.update(std.mem.asBytes(&n));
            }
        },
        .float => |f| {
            const norm: f64 = if (f == 0.0) 0.0 else f;
            const bits: u64 = @bitCast(norm);
            h.update("D");
            h.update(std.mem.asBytes(&bits));
        },
        .number_string => |s| {
            if (std.fmt.parseFloat(f64, s)) |f| {
                const norm: f64 = if (f == 0.0) 0.0 else f;
                const bits: u64 = @bitCast(norm);
                h.update("D");
                h.update(std.mem.asBytes(&bits));
            } else |_| {
                h.update("U");
                const len: u64 = s.len;
                h.update(std.mem.asBytes(&len));
                h.update(s);
            }
        },
        .string => |s| {
            h.update("S");
            const len: u64 = s.len;
            h.update(std.mem.asBytes(&len));
            h.update(s);
        },
        .array => |arr| {
            h.update("[");
            const len: u64 = arr.items.len;
            h.update(std.mem.asBytes(&len));
            for (arr.items) |item| try hashCanonicalJsonValue(h, arena, item);
            h.update("]");
        },
        .object => |obj| {
            h.update("{");
            const keys = try arena.alloc([]const u8, obj.count());
            var ki: usize = 0;
            var it = obj.iterator();
            while (it.next()) |entry| : (ki += 1) keys[ki] = entry.key_ptr.*;
            std.mem.sortUnstable([]const u8, keys, {}, struct {
                fn less(_: void, a: []const u8, b: []const u8) bool {
                    return std.mem.lessThan(u8, a, b);
                }
            }.less);
            const len: u64 = keys.len;
            h.update(std.mem.asBytes(&len));
            for (keys) |k| {
                h.update("K");
                const klen: u64 = k.len;
                h.update(std.mem.asBytes(&klen));
                h.update(k);
                try hashCanonicalJsonValue(h, arena, obj.get(k).?);
            }
            h.update("}");
        },
    }
}

/// Mix `--config-overrides` into `h` canonically (whitespace & key-order independent; empty `{}` is a no-op).
fn hashCanonicalConfigOverrides(h: *std.hash.XxHash64, allocator: std.mem.Allocator, raw: []const u8) void {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, aa, trimmed, .{}) catch {
        h.update(trimmed);
        return;
    };
    if (doc == .object and doc.object.count() == 0) return;
    hashCanonicalJsonValue(h, aa, doc) catch {
        h.update(trimmed);
    };
}

/// `yarn_factor` is the per-model RoPE override the model's config was parsed with: stored KV is only valid under the
/// RoPE that computed it, as with the global `--config-overrides`.
pub fn modelFingerprintFor(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, layout: ?[]const u8, yarn_factor: ?u8) ![]u8 {
    if (model_dir.len == 0 or !std.fs.path.isAbsolute(model_dir)) return error.BadModelDir;
    var h = std.hash.XxHash64.init(0x6b76_6361_6368_6531);
    h.update(model_dir);
    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(cfg_path);
    if (std.Io.Dir.cwd().statFile(io, cfg_path, .{}) catch null) |st| {
        h.update(std.mem.asBytes(&st.size));
        const mt: i128 = st.mtime.nanoseconds;
        h.update(std.mem.asBytes(&mt));
    }
    const params_path = try std.fmt.allocPrint(allocator, "{s}/params.json", .{model_dir});
    defer allocator.free(params_path);
    if (std.Io.Dir.cwd().statFile(io, params_path, .{}) catch null) |st| {
        h.update("params.json");
        h.update(std.mem.asBytes(&st.size));
        const mt: i128 = st.mtime.nanoseconds;
        h.update(std.mem.asBytes(&mt));
    }
    var dir = try std.Io.Dir.openDirAbsolute(io, model_dir, .{ .iterate = true });
    defer dir.close(io);
    var referenced = indexShardSet(io, dir);
    defer if (referenced) |*r| freeShardSet(r);
    var names = std.ArrayList([]const u8).empty;
    defer {
        for (names.items) |name| allocator.free(name);
        names.deinit(allocator);
    }
    if (referenced) |r| {
        var it = r.keyIterator();
        while (it.next()) |name| {
            const owned = try allocator.dupe(u8, name.*);
            errdefer allocator.free(owned);
            try names.append(allocator, owned);
        }
    } else {
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .file and entry.kind != .sym_link) continue;
            if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
            const owned = try allocator.dupe(u8, entry.name);
            errdefer allocator.free(owned);
            try names.append(allocator, owned);
        }
    }
    std.mem.sortUnstable([]const u8, names.items, {}, struct {
        fn less(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.less);
    for (names.items) |name| fingerprintFile(&h, io, dir, name);
    fingerprintFile(&h, io, dir, "ngram_table.bin");
    if (setting_source.getConfigOverrides()) |raw| hashCanonicalConfigOverrides(&h, allocator, raw);
    if (yarn_factor) |f| h.update(&[_]u8{ 'y', f });
    if (layout) |tag| h.update(tag);
    return std.fmt.allocPrint(allocator, "{x:0>16}", .{h.final()});
}

/// Persistence root; an explicit directory also isolates live cache tests.
pub fn defaultBaseDir(allocator: std.mem.Allocator) ![]u8 {
    return cacheBaseDir(allocator, if (std.c.getenv("HOME")) |h| std.mem.span(h) else null, if (std.c.getenv("SUSHI_PREFIX_CACHE_DIR")) |p| std.mem.span(p) else null);
}

fn cacheBaseDir(allocator: std.mem.Allocator, home: ?[]const u8, override: ?[]const u8) ![]u8 {
    if (override) |path| {
        if (path.len > 0) {
            if (!std.fs.path.isAbsolute(path)) return error.InvalidCacheDirectory;
            return allocator.dupe(u8, path);
        }
    }
    return std.fmt.allocPrint(allocator, "{s}/.sushi/kv-cache", .{home orelse return error.NoHome});
}

pub const ns_name_len = 16;

/// A namespace directory is `<16 lowercase hex>`, the model fingerprint (`modelFingerprint`).
pub fn isNamespaceName(name: []const u8) bool {
    if (name.len != ns_name_len) return false;
    for (name) |c| if (!std.ascii.isDigit(c) and (c < 'a' or c > 'f')) return false;
    return true;
}

pub fn namespaceId(name: []const u8) ?u64 {
    if (!isNamespaceName(name)) return null;
    return std.fmt.parseInt(u64, name, 16) catch null;
}

/// The namespace a tier root lives in: `<base>/<fp>` or, for a private root, `<base>/<fp>/p<pid>-<n>`.
/// 0 when the root is not under a namespace directory.
pub fn namespaceOfRoot(root: []const u8, private_root: bool) u64 {
    const dir = if (private_root) std.fs.path.dirname(root) orelse return 0 else root;
    return namespaceId(std.fs.path.basename(dir)) orelse 0;
}

fn testTmpRoot(tmp: *std.testing.TmpDir, io: std.Io, buf: []u8) ![]const u8 {
    const n = try tmp.dir.realPath(io, buf);
    return buf[0..n];
}

test "prefix cache root: explicit absolute directory and default home path" {
    const a = std.testing.allocator;
    const explicit = try cacheBaseDir(a, null, "/tmp/sushi-cache-test");
    defer a.free(explicit);
    try std.testing.expectEqualStrings("/tmp/sushi-cache-test", explicit);
    const fallback = try cacheBaseDir(a, "/tmp/sushi-test-user", "");
    defer a.free(fallback);
    try std.testing.expectEqualStrings("/tmp/sushi-test-user/.sushi/kv-cache", fallback);
    try expectError(error.InvalidCacheDirectory, cacheBaseDir(a, null, "relative"));
    try expectError(error.NoHome, cacheBaseDir(a, null, null));
}

test "namespaceIsLive: a lock on a private root inside the namespace makes the namespace live" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try testTmpRoot(&tmp, io, &buf);
    try tmp.dir.createDirPath(io, "ns/p999-0");
    try tmp.dir.createDirPath(io, "ns/e1");
    const ns = try std.fmt.allocPrint(testing.allocator, "{s}/ns", .{base});
    defer testing.allocator.free(ns);
    const private = try std.fmt.allocPrint(testing.allocator, "{s}/p999-0", .{ns});
    defer testing.allocator.free(private);

    try testing.expect(!namespaceIsLive(io, ns));
    const held = (try lockRoot(io, private)).?;
    try testing.expect(namespaceIsLive(io, ns));
    held.close(io);
    try testing.expect(!namespaceIsLive(io, ns));
}

test "DiskTier: hard-linked chunks are counted once by the root-wide sweep and tierBytes" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try testTmpRoot(&tmp, io, &buf);

    const chunk: [1000]u8 = @splat(0);
    try tmp.dir.writeFile(io, .{ .sub_path = CACHE_ROOT_SENTINEL, .data = "" });
    try tmp.dir.createDirPath(io, "fp-shared/e1");
    try tmp.dir.createDirPath(io, "fp-shared/e2");
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-shared/e1/c000000.safetensors", .data = &chunk });
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-shared/e1/meta.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-shared/e2/meta.json", .data = "{}" });
    try std.Io.Dir.hardLink(tmp.dir, "fp-shared/e1/c000000.safetensors", tmp.dir, "fp-shared/e2/c000000.safetensors", io, .{});

    try testing.expectEqual(@as(u64, 1004), tierBytes(io, base, "fp-shared"));

    // 1004 B held, so a 1500 B budget deletes nothing.
    const other = try std.fmt.allocPrint(testing.allocator, "{s}/fp-other", .{base});
    defer testing.allocator.free(other);
    sweepBase(testing.allocator, io, base, other, 1500);
    try testing.expect(tmp.dir.statFile(io, "fp-shared/e1/meta.json", .{}) catch null != null);
    try testing.expect(tmp.dir.statFile(io, "fp-shared/e2/meta.json", .{}) catch null != null);
}

test "modelFingerprint: stable per path, rolls with config.json changes" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try testTmpRoot(&tmp, io, &buf);

    try tmp.dir.createDirPath(io, "model-a");
    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/config.json", .data = "{\"model_type\":\"x\"}" });
    const dir_a = try std.fmt.allocPrint(testing.allocator, "{s}/model-a", .{base});
    defer testing.allocator.free(dir_a);

    const fp1 = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp1);
    const fp2 = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp2);
    try testing.expectEqualStrings(fp1, fp2);
    try testing.expectEqual(@as(usize, 16), fp1.len);

    // Rewriting config.json (re-download / re-quant) rolls the fingerprint.
    std.Io.sleep(io, .fromMilliseconds(20), .real) catch {};
    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/config.json", .data = "{\"model_type\":\"y\",\"pad\":1}" });
    const fp3 = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp3);
    try testing.expect(!std.mem.eql(u8, fp1, fp3));

    try expectError(error.BadModelDir, modelFingerprint(testing.allocator, io, ""));
    try expectError(error.BadModelDir, modelFingerprint(testing.allocator, io, "rel/path"));
}

test "modelFingerprint: rolls with --config-overrides" {
    defer setting_source.setConfigOverrides(null);
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try testTmpRoot(&tmp, io, &buf);

    try tmp.dir.createDirPath(io, "model-a");
    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/config.json", .data = "{\"model_type\":\"x\"}" });
    const dir_a = try std.fmt.allocPrint(testing.allocator, "{s}/model-a", .{base});
    defer testing.allocator.free(dir_a);

    setting_source.setConfigOverrides(null);
    const fp_none = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp_none);

    const yarn = "{\"text_config\":{\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4.0}}}";
    setting_source.setConfigOverrides(yarn);
    const fp_over = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp_over);
    try testing.expectEqual(@as(usize, 16), fp_over.len);
    try testing.expect(!std.mem.eql(u8, fp_none, fp_over));

    setting_source.setConfigOverrides(yarn);
    const fp_again = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp_again);
    try testing.expectEqualStrings(fp_over, fp_again);

    // Canonical JSON hashing: whitespace, key-order, and int-vs-float spelling of identical JSON
    // produce the EXACT same fingerprint so cosmetic formatting changes never orphan SSD caches,
    // while any value change still produces a distinct fingerprint.
    const yarn_ws = "{\"text_config\": {\"rope_parameters\": {\"factor\": 4, \"rope_type\": \"yarn\"}}}";
    setting_source.setConfigOverrides(yarn_ws);
    const fp_ws = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp_ws);
    try testing.expectEqualStrings(fp_over, fp_ws);

    const yarn_diff = "{\"text_config\":{\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":2.0}}}";
    setting_source.setConfigOverrides(yarn_diff);
    const fp_diff = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp_diff);
    try testing.expect(!std.mem.eql(u8, fp_over, fp_diff));

    setting_source.setConfigOverrides(" { } ");
    const fp_empty = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp_empty);
    try testing.expectEqualStrings(fp_none, fp_empty);
}

test "modelFingerprint: a per-model YaRN factor gets its own namespace, and no factor leaves the fingerprint as it was" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try testTmpRoot(&tmp, io, &buf);

    try tmp.dir.createDirPath(io, "model-a");
    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/config.json", .data = "{\"model_type\":\"x\"}" });
    const dir_a = try std.fmt.allocPrint(testing.allocator, "{s}/model-a", .{base});
    defer testing.allocator.free(dir_a);

    const plain = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(plain);
    const none = try modelFingerprintFor(testing.allocator, io, dir_a, null, null);
    defer testing.allocator.free(none);
    try testing.expectEqualStrings(plain, none);

    const one = try modelFingerprintFor(testing.allocator, io, dir_a, null, 1);
    defer testing.allocator.free(one);
    const two = try modelFingerprintFor(testing.allocator, io, dir_a, null, 2);
    defer testing.allocator.free(two);
    const four = try modelFingerprintFor(testing.allocator, io, dir_a, null, 4);
    defer testing.allocator.free(four);
    const two_again = try modelFingerprintFor(testing.allocator, io, dir_a, null, 2);
    defer testing.allocator.free(two_again);
    try testing.expect(!std.mem.eql(u8, plain, one));
    try testing.expect(!std.mem.eql(u8, one, two));
    try testing.expect(!std.mem.eql(u8, one, four));
    try testing.expect(!std.mem.eql(u8, plain, two));
    try testing.expect(!std.mem.eql(u8, two, four));
    try testing.expectEqualStrings(two, two_again);

    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/params.json", .data = "{\"dim\":128}" });
    const with_params = try modelFingerprintFor(testing.allocator, io, dir_a, null, null);
    defer testing.allocator.free(with_params);
    try testing.expect(!std.mem.eql(u8, plain, with_params));

    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/params.json", .data = "{\"dim\":2560}" });
    const with_params2 = try modelFingerprintFor(testing.allocator, io, dir_a, null, null);
    defer testing.allocator.free(with_params2);
    try testing.expect(!std.mem.eql(u8, with_params, with_params2));
}

test "resolveDiskBudget: the formula, the 20 GB cap and free disk - 4 GB bind in turn; no room is null; a flag wins" {
    const GB: u64 = 1024 * 1024 * 1024;
    const MB: u64 = 1024 * 1024;
    // 2 entries x 1000 tokens x 1 MB + 2 GB: the formula binds.
    const small = resolveDiskBudget(false, DEFAULT_DISK_CAP, 2, 1000, MB, 500 * GB, 0).?;
    try testing.expectEqual(@as(u64, 2000 * MB + 2 * GB), small.bytes);
    try testing.expectEqual(DiskBound.formula, small.bound);
    // 32 entries x 262144 tokens x 18.4 kB is far past 20 GB.
    const big = resolveDiskBudget(false, DEFAULT_DISK_CAP, 32, 262144, 18_400, 500 * GB, 0).?;
    try testing.expectEqual(DEFAULT_DISK_CAP, big.bytes);
    try testing.expectEqual(DiskBound.cap, big.bound);
    // 10 GB free leaves 6.
    const tight = resolveDiskBudget(false, DEFAULT_DISK_CAP, 32, 262144, 18_400, 10 * GB, 0).?;
    try testing.expectEqual(6 * GB, tight.bytes);
    try testing.expectEqual(DiskBound.free_disk, tight.bound);
    try testing.expectEqual(@as(?DefaultDiskBudget, null), resolveDiskBudget(false, DEFAULT_DISK_CAP, 32, 262144, 18_400, 4 * GB, 0));
    try testing.expectEqual(@as(?DefaultDiskBudget, null), resolveDiskBudget(false, DEFAULT_DISK_CAP, 32, 262144, 18_400, 1 * GB, 0));
    // Overflow saturates to the cap, never wraps.
    try testing.expectEqual(DEFAULT_DISK_CAP, resolveDiskBudget(false, 0, std.math.maxInt(u32), std.math.maxInt(u64), 1 << 40, 500 * GB, 0).?.bytes);
    // An explicit number is the budget, whatever the formula or the free space say; 0 is off.
    const flag = resolveDiskBudget(true, 50 * GB, 32, 262144, 18_400, 10 * GB, 0).?;
    try testing.expectEqual(@as(u64, 50 * GB), flag.bytes);
    try testing.expectEqual(DiskBound.flag, flag.bound);
    try testing.expectEqual(@as(?DefaultDiskBudget, null), resolveDiskBudget(true, 0, 32, 262144, 18_400, 500 * GB, 0));
}

test "diskUsageLine: used / budget in GB and the entry count" {
    var buf: [128]u8 = undefined;
    const GB: u64 = 1024 * 1024 * 1024;
    try testing.expectEqualStrings("[disk-cache] usage 3.50 / 20.0 GB, 5 entries", diskUsageLine(&buf, 3 * GB + GB / 2, 20 * GB, 5));
}

test "allocatingDiskLine: starts with Allocating and names the terms, the bound and the directory" {
    var buf: [256]u8 = undefined;
    const GB: u64 = 1024 * 1024 * 1024;
    const line = allocatingDiskLine(&buf, .{ .bytes = 20 * GB, .bound = .cap, .cap = 20 * GB }, 32, 262144, 18_400, "/c", "--prefix-cache-disk");
    try testing.expectEqualStrings("Allocating 20.0 GB SSD for the prefix cache (32 entries x 262144 tokens x 18.0 KB + 2 GB; bound: 20 GB cap) at /c", line);
    const flag = allocatingDiskLine(&buf, .{ .bytes = 12 * GB, .bound = .flag, .cap = 12 * GB }, 32, 0, 0, "/c", "--prefix-cache-disk");
    try testing.expectEqualStrings("Allocating 12.0 GB SSD for the prefix cache (--prefix-cache-disk) at /c", flag);
    const from_file = allocatingDiskLine(&buf, .{ .bytes = 5 * GB, .bound = .flag, .cap = 5 * GB }, 32, 0, 0, "/c", "model-settings.json");
    try testing.expectEqualStrings("Allocating 5.0 GB SSD for the prefix cache (model-settings.json) at /c", from_file);
    try testing.expectEqualStrings("SSD prefix cache OFF: 3.0 GB free at /c leaves nothing after the 4 GB reserve", diskOffLine(&buf, 3 * GB, "/c", null));
    try testing.expectEqualStrings("SSD prefix cache OFF: set to 0 by model-settings.json", diskOffLine(&buf, 1400 * GB, "/c", "model-settings.json"));
}

test "diskBudgetFromFreeSpace: the one reserve is 4 GiB, whatever the volume; nothing left stores nothing" {
    const GB: u64 = 1 << 30;
    try testing.expectEqual(@as(?u64, 1020 * GB), diskBudgetFromFreeSpace(0, 1024 * GB));
    try testing.expectEqual(@as(?u64, 100 * GB), diskBudgetFromFreeSpace(100 * GB, 1024 * GB));
    // A small budget is still a budget: free less 4 GiB, announced and stored alike.
    try testing.expectEqual(@as(?u64, 6 * GB), diskBudgetFromFreeSpace(0, 10 * GB));
    try testing.expectEqual(@as(?u64, GB / 2), diskBudgetFromFreeSpace(0, 4 * GB + GB / 2));
    // The operator's cap is a cap, not a promise the volume must keep.
    try testing.expectEqual(@as(?u64, 6 * GB), diskBudgetFromFreeSpace(500 * GB, 10 * GB));
    // Refuse, never a silent 0.
    try testing.expectEqual(@as(?u64, null), diskBudgetFromFreeSpace(0, 4 * GB));
    try testing.expectEqual(@as(?u64, null), diskBudgetFromFreeSpace(500 * GB, 2 * GB));
    // Load-time resolution and the store-time bound read the same free space the same way.
    for ([_]u64{ 10 * GB, 5 * GB, 4 * GB + GB / 2, 3 * GB }) |free| {
        const announced = resolveDiskBudget(false, DEFAULT_DISK_CAP, 32, 1 << 20, 1 << 20, free, 0);
        const stored = diskBudgetFromFreeSpace(if (announced) |a| a.cap else 0, free);
        try testing.expectEqual(if (announced) |a| @as(?u64, a.bytes) else null, stored);
    }
}

test "volumeSpace: the live probe is plausible or null (statfs ABI guard)" {
    // On this machine the probe must succeed: a null means the struct layout broke.
    const vs = volumeSpace("/") orelse return error.VolumeSpaceProbeFailed;
    try testing.expect(vs.total > 0);
    try testing.expect(vs.free <= vs.total);
    try testing.expect(vs.total > 1024 * 1024 * 1024); // a macOS root volume
}

test "cache volume: statfs names the filesystem mounted at root" {
    if (builtin.os.tag != .macos) return;
    var st: DarwinStatfs = undefined;
    try testing.expectEqual(@as(c_int, 0), statfs("/", &st));
    try testing.expectEqualStrings("/", std.mem.sliceTo(&st.f_mntonname, 0));
}

test "cache volume: an existing root names its volume; a missing explicit root is unavailable, a missing default is not" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(testing.io, &buf)];

    const here = try cacheVolumeAt(a, root, true);
    defer here.deinit(a);
    try testing.expectEqualStrings(root, here.path);
    try testing.expect(here.name != null and here.space != null);

    const missing = try std.fmt.allocPrint(a, "{s}/not/yet", .{root});
    defer a.free(missing);
    const gone = try cacheVolumeAt(a, missing, true);
    defer gone.deinit(a);
    try testing.expectEqualStrings(missing, gone.path);
    try testing.expect(gone.name == null and gone.space == null);

    const later = try cacheVolumeAt(a, missing, false);
    defer later.deinit(a);
    try testing.expectEqualStrings(missing, later.path);
    try testing.expectEqualStrings(here.name.?, later.name.?);
    try testing.expect(later.space != null);
}

test "volumeSpace: free is what the OS grants, never statfs' f_bavail" {
    // The choice, not the live numbers: two samples of free disk space are never equal under a suite that writes.
    const GB: u64 = 1024 * 1024 * 1024;
    try testing.expectEqual(@as(u64, 117 * GB), freeForUse(117 * GB, 500 * GB, 36 * GB));
    try testing.expectEqual(@as(u64, 36 * GB), freeForUse(0, 500 * GB, 36 * GB));
    try testing.expectEqual(@as(u64, 36 * GB), freeForUse(500 * GB + 1, 500 * GB, 36 * GB));
    // The grant probe is wired: absent it, every volume would fall back to f_bavail.
    try testing.expect(sushi_volume_free_for_use("/") > 0);
}

test "volumeSpace: sushi_volume_free_for_use returns 0 on empty or invalid UTF-8 paths without aborting" {
    try testing.expectEqual(@as(u64, 0), sushi_volume_free_for_use(""));
    try testing.expectEqual(@as(u64, 0), sushi_volume_free_for_use("\xff"));
    try testing.expect(sushi_volume_free_for_use("/") > 0);
}

test "H-05: sweepBase never locks or deletes foreign e1/p1 directories without sentinel" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try testTmpRoot(&tmp, io, &buf);

    // Foreign directory layout: no sushi sentinel, contains both direct e1/p1 and nested e1/p1/p123-0 aged past STRAY_MIN_AGE_NS.
    const dirs = [_][]const u8{
        "e1",
        "p1",
        "foreign_app/e1",
        "foreign_app/p1",
        "foreign_app/p123-0",
    };
    const aged: std.Io.Timestamp = .{
        .nanoseconds = std.Io.Timestamp.now(io, .real).nanoseconds - 2 * @as(i96, @intCast(STRAY_MIN_AGE_NS)),
    };
    for (dirs) |d| {
        try tmp.dir.createDirPath(io, d);
        const fpath = try std.fmt.allocPrint(testing.allocator, "{s}/precious.txt", .{d});
        defer testing.allocator.free(fpath);
        try tmp.dir.writeFile(io, .{ .sub_path = fpath, .data = "do not delete" });
        try tmp.dir.setTimestamps(io, fpath, .{ .modify_timestamp = .{ .new = aged } });
    }

    const other = try std.fmt.allocPrint(testing.allocator, "{s}/keep-unused", .{base});
    defer testing.allocator.free(other);
    sweepBase(testing.allocator, io, base, other, 0);

    // Every foreign directory and file must survive untouched, and NO `.lock` or sentinel may be created.
    for (dirs) |d| {
        const fpath = try std.fmt.allocPrint(testing.allocator, "{s}/precious.txt", .{d});
        defer testing.allocator.free(fpath);
        try testing.expect(tmp.dir.statFile(io, fpath, .{}) catch null != null);
        const lpath = try std.fmt.allocPrint(testing.allocator, "{s}/.lock", .{d});
        defer testing.allocator.free(lpath);
        try expectError(error.FileNotFound, tmp.dir.statFile(io, lpath, .{}));
    }
    try expectError(error.FileNotFound, tmp.dir.statFile(io, "foreign_app/.lock", .{}));
    try expectError(error.FileNotFound, tmp.dir.statFile(io, ".sushi-kv-cache-root", .{}));
}

test "H-05: legacy genuine sushi cache root upgrades with sentinel while mixed foreign root is refused" {
    const io = std.testing.io;
    // Arm 1: genuine pre-sentinel legacy cache root (only 16-hex sushi namespace with meta.json) stamps sentinel and sweeps.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try testTmpRoot(&tmp, io, &buf);
        try tmp.dir.createDirPath(io, "0123456789abcdef/e1");
        try tmp.dir.writeFile(io, .{ .sub_path = "0123456789abcdef/e1/meta.json", .data = "{}" });
        try tmp.dir.writeFile(io, .{ .sub_path = "0123456789abcdef/e1/c000000.safetensors", .data = "0123456789" });
        const other = try std.fmt.allocPrint(testing.allocator, "{s}/fedcba9876543210", .{base});
        defer testing.allocator.free(other);

        sweepBase(testing.allocator, io, base, other, 0);
        try testing.expect(tmp.dir.statFile(io, CACHE_ROOT_SENTINEL, .{}) catch null != null);
        try expectError(error.FileNotFound, tmp.dir.statFile(io, "0123456789abcdef/e1/meta.json", .{}));
    }
    // Arm 2: directory containing a sushi namespace PLUS a foreign directory refuses to stamp or sweep.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try testTmpRoot(&tmp, io, &buf);
        try tmp.dir.createDirPath(io, "0123456789abcdef/e1");
        try tmp.dir.writeFile(io, .{ .sub_path = "0123456789abcdef/e1/meta.json", .data = "{}" });
        try tmp.dir.createDirPath(io, "documents/e1");
        try tmp.dir.writeFile(io, .{ .sub_path = "documents/e1/keep.txt", .data = "keep" });
        const other = try std.fmt.allocPrint(testing.allocator, "{s}/fedcba9876543210", .{base});
        defer testing.allocator.free(other);

        sweepBase(testing.allocator, io, base, other, 0);
        try expectError(error.FileNotFound, tmp.dir.statFile(io, CACHE_ROOT_SENTINEL, .{}));
        try testing.expect(tmp.dir.statFile(io, "0123456789abcdef/e1/meta.json", .{}) catch null != null);
        try testing.expect(tmp.dir.statFile(io, "documents/e1/keep.txt", .{}) catch null != null);
    }
}

pub fn kvOffloadInitError(dir: []const u8, err: anyerror) anyerror {
    switch (err) {
        error.DirInvalid, error.SymlinkRejected, error.NameTooLong => {
            log.err("[kv-offload] invalid directory {s} ({s})\n", .{ dir, @errorName(err) });
            return error.KvOffloadDirInvalid;
        },
        else => return err,
    }
}

test "kv offload directory errors preserve unrelated failures" {
    try std.testing.expectEqual(error.KvOffloadDirInvalid, kvOffloadInitError("/tmp", error.DirInvalid));
    try std.testing.expectEqual(error.KvOffloadDirInvalid, kvOffloadInitError("/tmp", error.SymlinkRejected));
    try std.testing.expectEqual(error.OutOfMemory, kvOffloadInitError("/tmp", error.OutOfMemory));
}
