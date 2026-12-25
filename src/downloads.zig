//! The web page's Available list. `GET /v1/downloads` lists the published Sushi packs (the `cli.aliases()` table plus
//! the org's public repos Hugging Face lists) with size, fit for this Mac's RAM and whether each is on disk, beside
//! the download queue; `POST /v1/downloads` queues a pack, `POST /v1/downloads/cancel` stops or unqueues one.
//! Downloads run one at a time through `cli.pullRepo` on a thread this module owns, never the inference thread and
//! never a connection thread. Partials and the pull manifest stay on disk, so a stopped download resumes when it is
//! started again, after a restart too. The byte accounting, speed and space rules are in `download_progress.zig`.
const std = @import("std");
const test_note = @import("test_note.zig");
const http = @import("http.zig");
const cli = @import("cli.zig");
const dp = @import("download_progress.zig");
const pack_update_types = @import("pack_update_types.zig");
const host_http_call = @import("host_http_call.zig");
const pack_state = @import("pack_state.zig");
const hf_pull = @import("hf_pull.zig");
const pull_chunks = @import("pull_chunks.zig");
const disk_placement = @import("disk_placement_client.zig");
const model_settings = @import("model_settings.zig");
const status = @import("status.zig");
const io_util = @import("io_util.zig");
const log = @import("log.zig");
const http_conn = @import("http_conn.zig");
const server_state = @import("server_state.zig");
const expectError = @import("test_expect.zig").expectError;
const FolderId = @import("folder_identity.zig").FolderId;
const ModelRegistry = @import("model_registry.zig").ModelRegistry;

const Allocator = std.mem.Allocator;
const Phase = dp.Phase;

comptime {
    std.debug.assert(dp.default_connections == model_settings.default_download_connections);
    std.debug.assert(dp.min_connections == model_settings.min_download_connections);
    std.debug.assert(dp.max_connections == model_settings.max_download_connections);
}

const Job = struct {
    allocator: Allocator,
    seq: u64 = 0,
    repo: []u8,
    /// The pack folder it fills: an installed pack's own folder for an update.
    dest: []u8,
    /// Canonical folder identity captured when queued so post-delete cleanup still matches after removal.
    folder: FolderId = .unset,
    update: bool = false,
    phase: Phase = .queued,
    progress: dp.Progress = .{},
    message: []u8 = &.{},
    cancel: std.atomic.Value(bool) = .init(false),
    /// The pull succeeded and the pack is being registered: a Stop is too late, since the job then ends `done`.
    registering: bool = false,
    /// The curl children in flight (single-stream or up to 16 parallel range workers), unreaped while set
    /// (`cli.waitExitedUnreaped`), so a SIGTERM never hits a recycled process id.
    pids: dp.PidSet = .{},
    /// Live aggregate bytes downloaded for the file in flight during parallel ranged transfers.
    live_file_bytes: ?u64 = null,
    meter: dp.Meter = .{},

    fn create(allocator: Allocator, repo: []const u8, dest: []const u8, update: bool) !*Job {
        const job = try allocator.create(Job);
        job.* = .{ .allocator = allocator, .seq = next_job_seq.fetchAdd(1, .monotonic), .repo = &.{}, .dest = &.{}, .update = update };
        errdefer job.destroy();
        job.repo = try allocator.dupe(u8, repo);
        job.dest = try allocator.dupe(u8, dest);
        return job;
    }

    fn destroy(self: *Job) void {
        const a = self.allocator;
        a.free(self.repo);
        a.free(self.dest);
        a.free(self.message);
        self.progress.deinit(a);
        a.destroy(self);
    }

    fn setMessage(self: *Job, text: []const u8) void {
        const copy = self.allocator.dupe(u8, text) catch return;
        self.allocator.free(self.message);
        self.message = copy;
    }

    /// Bytes of the file in flight on disk now, from live parallel progress or its partial.
    fn partialNow(self: *const Job, io: std.Io) u64 {
        if (self.progress.file.len == 0) return 0;
        if (self.phase == .verifying) return self.progress.file_size;
        if (self.live_file_bytes) |live| return @min(live, self.progress.file_size);
        return partialSize(io, self.dest, self.progress.file, self.progress.file_size);
    }
};

fn partialSize(io: std.Io, dir: []const u8, file: []const u8, expected_size: u64) u64 {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/{s}.partial", .{ dir, file }) catch return 0;
    const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch return 0;
    if (pull_chunks.completedBytesInDir(io, std.Io.Dir.cwd(), path, "", expected_size, st.size)) |done| {
        return done;
    }
    return st.size;
}

const gpa = std.heap.smp_allocator;

var mu: std.c.pthread_mutex_t = .{};
var next_job_seq = std.atomic.Value(u64).init(1);
var jobs: std.ArrayList(*Job) = .empty;
var worker_running = false;
var stopping = false;
/// Downloads threads reading the registry now. A detached thread cannot be joined, so `stopServing` waits for this to
/// reach zero (`registryBusy`) before the registry is freed, and `stop` closes the gate that raises it.
var registry_users: u32 = 0;

/// The one way a downloads thread of its own (the worker, the catalog refresh) reaches the registry: a handler runs
/// on a connection thread that shutdown drains, these two are not drained, so each holds a use that `registryBusy`
/// counts. `begin` is null once the server is stopping.
const RegistryUse = struct {
    registry: ?*ModelRegistry,

    fn begin() ?RegistryUse {
        lock();
        defer unlock();
        if (stopping) return null;
        registry_users += 1;
        return .{ .registry = server_state.shared().global_registry };
    }

    fn end(_: RegistryUse) void {
        lock();
        defer unlock();
        registry_users -= 1;
    }
};

/// Whether a downloads thread may still be reading the registry; once `stop` returned and this reads false, none will.
pub fn registryBusy() bool {
    lock();
    defer unlock();
    return registry_users > 0;
}

fn lock() void {
    _ = std.c.pthread_mutex_lock(&mu);
}

fn unlock() void {
    _ = std.c.pthread_mutex_unlock(&mu);
}

// ── The catalog ─────────────────────────────────────────────────────────

const Entry = struct { repo: []const u8, size: ?u64, files: []hf_pull.RepoFile = &.{}, update: ?pack_update_types.Available = null };

const CatalogState = enum { loading, ready, offline };

var cat_arena: ?std.heap.ArenaAllocator = null;
var cat_entries: []Entry = &.{};
var cat_state: CatalogState = .loading;
var cat_at_ms: i64 = 0;
var cat_busy = false;

const fresh_ms: i64 = 10 * 60 * 1000;
const offline_retry_ms: i64 = 60 * 1000;

/// Known packs first, in table order, then the org's other public Sushi repos; a pack Hugging Face says is not
/// there (unpublished, private) is left out, and with no answer at all the known packs stand without sizes. With
/// `updates`, each installed pack's update is looked up too.
fn buildCatalog(arena: Allocator, io: std.Io, rs: []const []const u8, updates: bool) struct { entries: []Entry, state: CatalogState } {
    var repos = std.ArrayList([]const u8).empty;
    for (cli.aliases()) |a| repos.append(arena, a.repo) catch {};
    const listed = cli.fetchOrgPacks(arena, io);
    if (listed) |ids| for (ids) |id| {
        if (cli.aliasForRepo(id) == null) repos.append(arena, id) catch {};
    };
    var entries = std.ArrayList(Entry).empty;
    var offline = false;
    for (repos.items, 0..) |repo, i| {
        const outcome: cli.ListingOutcome = if (offline) .offline else cli.fetchRepoListing(arena, io, repo);
        if (i == 0 and outcome == .offline and listed == null) offline = true;
        var e: Entry = .{ .repo = repo, .size = null };
        switch (outcome) {
            .listed => |l| {
                e.size = l.size;
                e.files = l.files;
            },
            .not_found => continue,
            .offline => {},
        }
        if (!offline and updates) if (installedPath(arena, io, rs, repo)) |path| {
            switch (host_http_call.packUpdateCheckPack(arena, io, cli.knownPacks(), path)) {
                .available => |u| e.update = u,
                else => {},
            }
        };
        entries.append(arena, e) catch {};
    }
    return .{ .entries = entries.items, .state = if (offline) .offline else .ready };
}

/// The folders the catalog thread looks installed packs up in, copied into `arena`.
fn catalogRoots(arena: Allocator, io: std.Io) error{ ShuttingDown, OutOfMemory }![]const []const u8 {
    const use = RegistryUse.begin() orelse return error.ShuttingDown;
    defer use.end();
    var dest_buf: [std.fs.max_path_bytes]u8 = undefined;
    var roots_buf: [9][]const u8 = undefined;
    const found = roots(&roots_buf, destRoot(&dest_buf, io, use.registry).path, use.registry);
    const copy = try arena.alloc([]const u8, found.len);
    for (found, copy) |r, *c| c.* = try arena.dupe(u8, r);
    return copy;
}

fn refreshThread(io: std.Io, updates: bool) void {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    const rs = catalogRoots(arena.allocator(), io) catch |err| {
        log.debug("[download] catalog refresh abandoned: {t}\n", .{err});
        arena.deinit();
        lock();
        defer unlock();
        cat_busy = false;
        return;
    };
    const built = buildCatalog(arena.allocator(), io, rs, updates);
    lock();
    defer unlock();
    if (cat_arena) |*old| old.deinit();
    cat_arena = arena;
    cat_entries = built.entries;
    cat_state = built.state;
    cat_at_ms = io_util.nowMsMonotonic(io);
    cat_busy = false;
}

/// Starts a catalog refresh, at most one at a time: on Check (`force`), on the first look, and while automatic checks
/// are on when the last one is stale. Installed packs' updates are looked up only on Check or with the checks on.
/// Holds `mu`.
fn refreshIfStaleLocked(io: std.Io, force: bool) void {
    if (cat_busy) return;
    const auto = host_http_call.packUpdateAutoChecksOn();
    const age = io_util.nowMsMonotonic(io) - cat_at_ms;
    const stale = cat_at_ms == 0 or force or (auto and age > (if (cat_state == .offline) offline_retry_ms else fresh_ms));
    if (!stale) return;
    const t = std.Thread.spawn(.{}, refreshThread, .{ io, auto or force }) catch return;
    t.detach();
    cat_busy = true;
    if (cat_entries.len == 0) cat_state = .loading;
}

/// The catalog's own spelling of `repo` (an alias or a fetched repo), or null for a repo it does not list. Holds `mu`.
fn catalogRepoLocked(repo: []const u8) ?[]const u8 {
    if (cli.aliasForRepo(repo)) |a| return a.repo;
    for (cat_entries) |e| if (std.ascii.eqlIgnoreCase(e.repo, repo)) return e.repo;
    return null;
}

// ── Where packs go ──────────────────────────────────────────────────────

const Dest = struct { path: []const u8, source: []const u8, locked: bool };

fn settingsPath(buf: []u8, registry: ?*ModelRegistry) []const u8 {
    return if (registry) |r| r.settings_path orelse model_settings.defaultPath(buf) else model_settings.defaultPath(buf);
}

fn currentConnections(io: std.Io, registry: ?*ModelRegistry) u8 {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    return model_settings.downloadConnectionsAt(gpa, io, settingsPath(&path_buf, registry));
}

/// The models folder the Settings tab edits: the `--model-dir` flag, else `server.models_dir`, else the default.
fn destRoot(buf: []u8, io: std.Io, registry: ?*ModelRegistry) Dest {
    const locks = &model_settings.shared().launch_locks;
    if (locks.models_dir.set) return .{ .path = locks.models_dir.text(), .source = "flag", .locked = true };
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const settings_path = settingsPath(&path_buf, registry);
    var file = model_settings.load(gpa, io, settings_path);
    defer file.deinit();
    if (model_settings.server(&file).models_dir) |d| if (d.len <= buf.len) {
        @memcpy(buf[0..d.len], d);
        return .{ .path = buf[0..d.len], .source = "file", .locked = false };
    };
    const home = io_util.homeDir() orelse return .{ .path = "", .source = "default", .locked = false };
    return .{ .path = std.fmt.bufPrint(buf, "{s}/.sushi/models", .{home}) catch "", .source = "default", .locked = false };
}

/// The destination first, then the folders the server discovered from.
fn roots(buf: *[9][]const u8, dest: []const u8, registry: ?*ModelRegistry) []const []const u8 {
    var n: usize = 0;
    if (dest.len > 0) {
        buf[0] = dest;
        n = 1;
    }
    const boot = if (registry) |r| if (r.discovery) |d| d.roots else &.{} else &.{};
    for (boot) |r| {
        if (n == buf.len) break;
        if (dest.len > 0 and std.mem.eql(u8, r, buf[0])) continue;
        buf[n] = r;
        n += 1;
    }
    return buf[0..n];
}

fn installedPath(allocator: Allocator, io: std.Io, rs: []const []const u8, repo: []const u8) ?[]u8 {
    for (rs) |r| if (cli.catalogPackPath(io, allocator, r, repo)) |p| return p;
    return null;
}

/// Where a download of `repo` fills: the installed pack's folder, else the one a stopped pull of it left, else its
/// own folder under `root`.
fn downloadFolder(allocator: Allocator, io: std.Io, rs: []const []const u8, root: []const u8, repo: []const u8) ![]u8 {
    if (installedPath(allocator, io, rs, repo)) |p| return p;
    for (rs) |r| if (cli.stoppedPackPath(io, allocator, r, repo)) |p| return p;
    return ownFolder(allocator, root, repo);
}

/// `<root>/<org>/<repo>`, where a download of a pack not yet installed goes.
fn ownFolder(allocator: Allocator, root: []const u8, repo: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}/{s}", .{ std.mem.trimEnd(u8, root, "/"), repo });
}

/// Bytes on disk under `path`, two levels deep (a pack's layout), partials included; null when it is not there.
fn dirBytes(io: std.Io, path: []const u8) ?u64 {
    var dir = std.Io.Dir.openDirAbsolute(io, path, .{ .iterate = true }) catch return null;
    defer dir.close(io);
    return dirBytesIn(io, dir, 2);
}

fn dirBytesIn(io: std.Io, dir: std.Io.Dir, depth: u8) u64 {
    var total: u64 = 0;
    var it = dir.iterate();
    while (it.next(io) catch null) |e| switch (e.kind) {
        .file => total += pull_chunks.packDirEntryBytes(io, dir, e.name),
        .directory => if (depth > 1) {
            var sub = dir.openDir(io, e.name, .{ .iterate = true }) catch continue;
            defer sub.close(io);
            total += dirBytesIn(io, sub, depth - 1);
        },
        else => {},
    };
    return total;
}

/// What a start still has to fetch for a pack of `size` in `dest`: the listed bytes less the files the folder
/// already holds at their size (links followed), the rule the pull's own check applies to its listing.
fn precheckNeed(io: std.Io, dest: []const u8, size: u64, files: []const hf_pull.RepoFile) u64 {
    return size -| hf_pull.bytesPresent(io, dest, files);
}

/// The id of the model in memory served from `folder`, or null. Caller holds the registry's mutex. An unloading model
/// counts: requests still read it until its drain ends, and the unload may be refused and the model serve on.
fn loadedModelAtLocked(allocator: Allocator, folder: *const FolderId) Allocator.Error!?[]u8 {
    const reg = server_state.shared().global_registry orelse return null;
    const e = reg.peekByPathLocked(folder) orelse return null;
    if (e.deleting) return try allocator.dupe(u8, e.id);
    switch (e.state) {
        .unloaded, .error_state => return null,
        .loading, .ready, .evicting => {},
    }
    return try allocator.dupe(u8, e.id);
}

/// True iff any pack download job is currently active (used as a fail-closed fallback when `FolderId.of` fails).
pub fn hasAnyActiveJob() bool {
    lock();
    defer unlock();
    for (jobs.items) |j| {
        if (j.phase.active()) return true;
    }
    return false;
}

/// True iff an active (queued/listing/checking/downloading/verifying) pack download targets `folder`.
/// Unlike `loadGate`, this never inspects `pack_state.of` on disk, so trashed/missing/incomplete folders
/// do not falsely appear as actively downloading.
pub fn hasActiveJobFor(io: std.Io, folder: *const FolderId) bool {
    lock();
    defer unlock();
    for (jobs.items) |j| {
        if (!j.phase.active()) continue;
        if (j.folder.eql(folder)) return true;
        const filling = FolderId.of(io, j.dest) catch continue;
        if (filling.eql(folder)) return true;
    }
    return false;
}

/// Drop any finished/cancelled/failed job record for a deleted folder so the Available tab does not
/// keep stale "Stopped / Resume" state after the user deletes the pack from disk.
pub fn forgetFinishedJobFor(io: std.Io, folder: *const FolderId) void {
    lock();
    defer unlock();
    var i: usize = 0;
    while (i < jobs.items.len) {
        const j = jobs.items[i];
        if (!j.phase.active()) {
            const dest_fid = FolderId.of(io, j.dest) catch null;
            if (j.folder.eql(folder) or (dest_fid != null and dest_fid.?.eql(folder))) {
                _ = jobs.orderedRemove(i);
                j.destroy();
                continue;
            }
        }
        i += 1;
    }
}

/// The registry's load gate on `folder`, the one the entry's path opens now: a pack folder a queued or running download
/// or update fills cannot load, since its files are replaced one by one and a load would read some of each revision;
/// nor can any folder `pack_state` says is not loadable (a stopped or failed pull's, a sealed file since replaced). A
/// job's folder is derived from its `dest` at the check too, so neither side keeps an identity from before a
/// rename or a relink.
pub fn loadGate(io_in: std.Io, buf: []u8, folder: *const FolderId) ?[]const u8 {
    const io = io_util.local(io_in);
    {
        lock();
        defer unlock();
        for (jobs.items) |j| {
            if (!j.phase.active()) continue;
            if (!j.folder.eql(folder)) {
                const filling = FolderId.of(io, j.dest) catch continue;
                if (!filling.eql(folder)) continue;
            }
            return std.fmt.bufPrint(buf, "{s} is being {s} on Downloads: wait for it to finish, or stop it there, then load it", .{ j.repo, if (j.update) "updated" else "downloaded" }) catch
                "This model is being downloaded on Downloads: wait for it to finish, or stop it there, then load it";
        }
    }
    const state = pack_state.of(io, folder.bytes());
    if (state.loadable()) return null;
    const n = @min(buf.len, state.reason().len);
    @memcpy(buf[0..n], state.reason()[0..n]);
    return buf[0..n];
}

// ── The download thread ─────────────────────────────────────────────────

fn onLine(impl: *anyopaque, line: []const u8) void {
    const job: *Job = @ptrCast(@alignCast(impl));
    log.info("[download] {s}: {s}\n", .{ job.repo, line });
    if (!std.mem.startsWith(u8, line, "error: ")) return;
    lock();
    defer unlock();
    job.setMessage(line["error: ".len..]);
}

var worker_io: std.Io = undefined;

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

/// Tests only: the destination volume's space, so a test's verdict does not depend on the disk it runs on.
var volume_space_override: ?disk_placement.VolumeSpace = null;

fn onEvent(impl: *anyopaque, ev: cli.PullEvent) bool {
    const job: *Job = @ptrCast(@alignCast(impl));
    const space = if (ev == .listed) (volume_space_override orelse disk_placement.volumeSpaceNear(job.dest)) else null;
    const partial = if (ev == .file and !ev.file.skip) partialSize(worker_io, job.dest, ev.file.path, ev.file.size) else 0;
    lock();
    defer unlock();
    switch (ev) {
        .listed => |l| {
            job.progress.files = l.files;
            job.progress.total = l.bytes;
            const need = l.bytes -| l.present;
            if (space) |v| if (dp.spaceVerdict(need, v.free, v.total) == .short) {
                var buf: [256]u8 = undefined;
                job.setMessage(std.fmt.bufPrint(&buf, "needs {d:.1} GiB more; the destination has {d:.1} GiB free and keeps {d:.1} GiB in reserve", .{ gib(need), gib(v.free), gib(dp.reserve(v.total)) }) catch "not enough free space");
                return false;
            };
        },
        .checking => job.phase = .checking,
        .file => |f| {
            job.live_file_bytes = null;
            job.progress.startFile(job.allocator, f, partial) catch {};
            if (!f.skip) job.phase = .downloading;
        },
        .child_add => |pid| {
            if (job.cancel.load(.monotonic)) return false;
            _ = job.pids.add(pid);
        },
        .child_remove => |pid| job.pids.remove(pid),
        .file_progress => |maybe_bytes| {
            if (maybe_bytes) |bytes| {
                job.live_file_bytes = @min(bytes, job.progress.file_size);
            } else {
                job.live_file_bytes = null;
                job.progress.resume_from = 0;
                job.meter = .{};
            }
        },
        .verifying => {
            job.live_file_bytes = null;
            job.phase = .verifying;
        },
    }
    return !job.cancel.load(.monotonic);
}

fn nextQueuedLocked() ?*Job {
    for (jobs.items) |j| if (j.phase == .queued) return j;
    return null;
}

fn workerLoop(io: std.Io) void {
    while (true) {
        lock();
        const job = (if (stopping) null else nextQueuedLocked()) orelse {
            worker_running = false;
            unlock();
            return;
        };
        job.phase = .listing;
        job.setMessage("");
        job.meter = .{};
        unlock();

        const conns: u8 = if (RegistryUse.begin()) |use| blk: {
            defer use.end();
            break :blk currentConnections(io, use.registry);
        } else dp.default_connections;
        const reporter: cli.Reporter = .{ .impl = job, .reportFn = &onLine, .eventFn = &onEvent, .stop = &job.cancel };
        const ok = if (cli.pullRepo(gpa, io, .{ .repo = job.repo }, job.dest, reporter, false, conns)) |_| true else |_| false;

        finishJob(io, job, ok);
    }
}

/// A pull's end. A failed or stopped pull is over at once. A finished one stays active (`verifying`) until its pack
/// is registered: `GET /v1/downloads` reporting `done` is the page's one cue to refresh `/v1/models`, so the pack
/// must be listed by then. The job is not dropped while active, so it is used through the registry rescan.
fn finishJob(io: std.Io, job: *Job, ok: bool) void {
    lock();
    job.progress.endFile(job.allocator, ok);
    job.pids.clear();
    job.live_file_bytes = null;
    if (!ok) {
        job.phase = if (job.cancel.load(.monotonic)) .cancelled else .failed;
        if (job.phase == .failed and job.message.len == 0) job.setMessage("the download failed");
        if (job.phase != .failed) job.setMessage("");
        unlock();
        return;
    }
    // A user's Stop answered before this point took effect: the files are complete, but the job ends as stopped. A
    // server stop sets the same flag, yet the files finished: the job is done and records its revision, and only the
    // registry absorb is skipped (the next boot's discovery lists the pack).
    if (job.cancel.load(.monotonic) and !stopping) {
        job.phase = .cancelled;
        job.setMessage("");
        unlock();
        return;
    }
    job.registering = true;
    // The pack is now the published revision: its row drops the update without asking Hugging Face again.
    for (cat_entries) |*e| if (std.ascii.eqlIgnoreCase(e.repo, job.repo)) {
        e.update = null;
    };
    unlock();
    packPulled(io, job.dest);
    if (RegistryUse.begin()) |use| {
        defer use.end();
        if (use.registry) |r| {
            const added = r.absorbDownload(job.dest) catch 0;
            log.info("[download] {s} is ready; models rescanned, {d} added\n", .{ job.repo, added });
        }
    }
    lock();
    defer unlock();
    job.phase = .done;
    job.setMessage("");
}

/// A finished pull leaves the pack at the published revision: its `/v1/models` row stops naming an update.
fn packPulled(io: std.Io, dest: []const u8) void {
    host_http_call.packUpdateRecord(io, dest, .current);
}

/// Queues `repo` into the pack folder `dest` and starts the download thread when it is idle. False when it is
/// already queued or running.
fn enqueue(io: std.Io, repo: []const u8, dest: []const u8, folder: FolderId, update: bool) !bool {
    lock();
    defer unlock();
    if (stopping) return error.ShuttingDown;
    var i: usize = 0;
    while (i < jobs.items.len) {
        const j = jobs.items[i];
        if (std.ascii.eqlIgnoreCase(j.repo, repo)) {
            if (j.phase.active()) return false;
            _ = jobs.orderedRemove(i);
            j.destroy();
        } else i += 1;
    }
    const job = try Job.create(gpa, repo, dest, update);
    job.folder = folder;
    errdefer job.destroy();
    try jobs.ensureUnusedCapacity(gpa, 1);
    // The thread waits on `mu` until this returns, so it finds the job; it is spawned before the append, so a failed
    // spawn leaves no pointer to the freed job.
    if (!worker_running) {
        worker_io = io;
        const t = try std.Thread.spawn(.{}, workerLoop, .{io});
        t.detach();
        worker_running = true;
    }
    jobs.appendAssumeCapacity(job);
    return true;
}

const CancelAnswer = enum { stopped, none, too_late };

/// Stops a running download (its partials stay) or drops a queued one. `none` when `repo` has neither; `too_late` for
/// a pull that finished and is being registered, which ends `done` whatever is asked.
fn cancel(repo: []const u8) CancelAnswer {
    lock();
    defer unlock();
    for (jobs.items) |j| {
        if (!std.ascii.eqlIgnoreCase(j.repo, repo) or !j.phase.active()) continue;
        if (j.registering) return .too_late;
        if (j.phase == .queued) {
            j.phase = .cancelled;
        } else {
            j.cancel.store(true, .monotonic);
            for (j.pids.slice()) |pid| _ = std.c.kill(pid, .TERM);
        }
        return .stopped;
    }
    return .none;
}

/// Server shutdown: no curl outlives the server, nothing queued starts, nothing new is queued and no downloads
/// thread begins reading the registry (the ones that already do are waited for through `registryBusy`).
pub fn stop() void {
    lock();
    defer unlock();
    stopping = true;
    for (jobs.items) |j| {
        if (j.phase == .queued) j.phase = .cancelled;
        j.cancel.store(true, .monotonic);
        for (j.pids.slice()) |pid| _ = std.c.kill(pid, .TERM);
    }
}

/// A server's boot: the downloads open to it. `stop` is its shutdown; the two are the only writers of `stopping`.
pub fn start() void {
    lock();
    defer unlock();
    stopping = false;
}

/// The downloads take work: a server is serving and has not begun its shutdown.
pub fn serving() bool {
    lock();
    defer unlock();
    return !stopping;
}

// ── The answer ──────────────────────────────────────────────────────────

pub const PackView = struct {
    repo: []const u8,
    size: ?u64,
    installed: ?[]const u8 = null,
    /// Bytes on disk of a pack folder that is there but not complete; null while that pack downloads.
    partial_bytes: ?u64 = null,
    update: ?pack_update_types.Available = null,
};

/// `'path'` for a shell, a `'` written as `'\''`.
fn shellQuote(w: *std.Io.Writer, path: []const u8) !void {
    try w.writeByte('\'');
    for (path) |c| if (c == '\'') try w.writeAll("'\\''") else try w.writeByte(c);
    try w.writeByte('\'');
}

/// One pack row: what it is, whether this Mac's RAM meets its tier (null for a pack not in the table), the pack
/// `sushi list` recommends, what is on disk, and for a downloaded known pack its recommended launch.
pub fn writePack(w: *std.Io.Writer, p: PackView, ram_gb: u64) !void {
    const a = cli.aliasForRepo(p.repo);
    const base = p.repo[(std.mem.indexOfScalar(u8, p.repo, '/') orelse 0) + 1 ..];
    const recommended = if (a) |al| if (cli.recommendedAlias(al.name, ram_gb)) |r| std.mem.eql(u8, r.repo, al.repo) else false else false;
    var launch_buf: [2 * std.fs.max_path_bytes]u8 = undefined;
    var lw = std.Io.Writer.fixed(&launch_buf);
    const launch: ?[]const u8 = if (p.installed != null and a != null) blk: {
        lw.writeAll("sushi serve --model ") catch break :blk null;
        shellQuote(&lw, p.installed.?) catch break :blk null;
        if (a.?.serve_flags.len > 0) lw.print(" {s}", .{a.?.serve_flags}) catch break :blk null;
        break :blk lw.buffered();
    } else null;
    try std.json.Stringify.value(.{
        .repo = p.repo,
        .name = if (a) |al| al.name else base,
        .tag = if (a) |al| al.tag else "",
        .size_bytes = p.size,
        .tier_gb = if (a) |al| @as(?u32, al.tier_gb) else null,
        .fits = if (a) |al| @as(?bool, cli.verdictFor(al, ram_gb) == .fits) else null,
        .streams_experts = if (a) |al| al.streams_experts else false,
        .recommended = recommended,
        .installed = p.installed != null,
        .path = p.installed,
        .partial_bytes = p.partial_bytes,
        .update = if (p.update) |u| @as(?struct { current: []const u8, latest: []const u8 }, .{ .current = u.local, .latest = u.latest }) else null,
        .launch = launch,
    }, .{}, w);
}

const JobSnap = struct {
    seq: u64,
    repo: []const u8,
    dest: []const u8,
    phase: Phase,
    live: bool,
    stopping: bool,
    progress: dp.Progress,
    live_file_bytes: ?u64,
    message: []const u8,
    speed: ?f64,
    fetched: u64 = 0,
    done: u64 = 0,
};

fn renderJobs(w: *std.Io.Writer, arena: Allocator, io: std.Io) !void {
    var snaps: []JobSnap = &.{};
    {
        lock();
        defer unlock();
        snaps = try arena.alloc(JobSnap, jobs.items.len);
        for (jobs.items, snaps) |j, *s| {
            const live = j.phase.active();
            s.* = .{
                .seq = j.seq,
                .repo = try arena.dupe(u8, j.repo),
                .dest = try arena.dupe(u8, j.dest),
                .phase = j.phase,
                .live = live,
                .stopping = live and j.cancel.load(.monotonic),
                .progress = .{
                    .files = j.progress.files,
                    .file_index = j.progress.file_index,
                    .total = j.progress.total,
                    .done = j.progress.done,
                    .file = if (j.progress.file.len > 0) try arena.dupe(u8, j.progress.file) else &.{},
                    .file_size = j.progress.file_size,
                    .resume_from = j.progress.resume_from,
                    .fetched = j.progress.fetched,
                },
                .live_file_bytes = j.live_file_bytes,
                .message = if (j.message.len > 0) try arena.dupe(u8, j.message) else &.{},
                .speed = if (j.phase == .downloading or j.phase == .verifying) j.meter.rate() else null,
            };
        }
    }

    // Perform slow-volume partial stat/chunk inspection strictly outside `downloads.mu`.
    var any_downloading = false;
    for (snaps) |*s| {
        const partial: u64 = if (!s.live or s.progress.file.len == 0)
            0
        else if (s.phase == .verifying)
            s.progress.file_size
        else if (s.live_file_bytes) |live_b|
            @min(live_b, s.progress.file_size)
        else
            partialSize(io, s.dest, s.progress.file, s.progress.file_size);
        const at = s.progress.now(partial);
        s.done = at.done;
        s.fetched = at.fetched;
        if (s.phase == .downloading) any_downloading = true;
    }

    if (any_downloading) {
        const now_ms = io_util.nowMsMonotonic(io);
        lock();
        defer unlock();
        for (snaps) |*s| {
            if (s.phase != .downloading) continue;
            for (jobs.items) |j| {
                if (j.seq != s.seq) continue;
                if (j.phase == .downloading) j.meter.add(now_ms, s.fetched);
                s.speed = if (j.phase == .downloading or j.phase == .verifying) j.meter.rate() else null;
                break;
            }
        }
    }

    for (snaps, 0..) |*s, i| {
        if (i > 0) try w.writeAll(",");
        const eta: ?u64 = if (s.speed) |sp| if (sp >= 1) @intFromFloat(@as(f64, @floatFromInt(s.progress.total -| s.done)) / sp) else null else null;
        try std.json.Stringify.value(.{
            .repo = s.repo,
            .dest = s.dest,
            .phase = @tagName(s.phase),
            .stopping = s.stopping,
            .files = s.progress.files,
            .file_index = s.progress.file_index,
            .total_bytes = s.progress.total,
            .done_bytes = s.done,
            .file = if (s.progress.file.len > 0 and s.live) @as(?struct { path: []const u8, size: u64, done: u64 }, .{ .path = s.progress.file, .size = s.progress.file_size, .done = s.done - s.progress.done }) else null,
            .speed_bps = if (s.speed) |sp| @as(?u64, @intFromFloat(sp)) else null,
            .eta_s = eta,
            .message = if (s.message.len > 0) @as(?[]const u8, s.message) else null,
        }, .{}, w);
    }
}

fn render(allocator: Allocator, io: std.Io) ![]u8 {
    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // The catalog and the downloading packs, copied under the lock; the disk is read without it.
    var entries: []Entry = &.{};
    var state: CatalogState = undefined;
    var refreshing = false;
    var active = std.ArrayList([]const u8).empty;
    {
        lock();
        defer unlock();
        state = if (cat_busy and cat_entries.len == 0) .loading else cat_state;
        refreshing = cat_busy;
        if (cat_entries.len > 0 or cat_state == .ready) {
            entries = try arena.alloc(Entry, cat_entries.len);
            for (cat_entries, entries) |e, *c| c.* = .{
                .repo = try arena.dupe(u8, e.repo),
                .size = e.size,
                .update = if (e.update) |u| @as(?pack_update_types.Available, .{ .local = try arena.dupe(u8, u.local), .latest = try arena.dupe(u8, u.latest), .command = "" }) else null,
            };
        } else {
            entries = try arena.alloc(Entry, cli.aliases().len);
            for (cli.aliases(), entries) |a, *c| c.* = .{ .repo = a.repo, .size = null };
        }
        for (jobs.items) |j| if (j.phase.active()) try active.append(arena, try arena.dupe(u8, j.repo));
    }

    var dest_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dest = destRoot(&dest_buf, io, server_state.shared().global_registry);
    var roots_buf: [9][]const u8 = undefined;
    const rs = roots(&roots_buf, dest.path, server_state.shared().global_registry);
    const volume = try disk_placement.cacheVolumeAt(allocator, dest.path, false);
    defer volume.deinit(allocator);
    const ram = status.getTotalMemBytes();
    const ram_gb = cli.installedGb(ram);
    const conns = currentConnections(io, server_state.shared().global_registry);

    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    const w = &out.writer;
    try w.print("{{\"ram_bytes\":{d},\"ram_gb\":{d},\"update_check\":{},\"connections\":{d},\"connections_min\":{d},\"connections_max\":{d},\"dest\":", .{
        ram,
        ram_gb,
        host_http_call.packUpdateAutoChecksOn(),
        conns,
        dp.min_connections,
        dp.max_connections,
    });
    try std.json.Stringify.value(.{
        .path = dest.path,
        .source = dest.source,
        .locked = dest.locked,
        .volume = volume.name,
        .free_bytes = if (volume.space) |s| @as(?u64, s.free) else null,
        .total_bytes = if (volume.space) |s| @as(?u64, s.total) else null,
    }, .{}, w);
    try w.print(",\"catalog\":\"{s}\",\"refreshing\":{},\"packs\":[", .{ @tagName(state), refreshing });
    for (entries, 0..) |e, i| {
        if (i > 0) try w.writeAll(",");
        const installed = installedPath(arena, io, rs, e.repo);
        const downloading = for (active.items) |r| {
            if (std.ascii.eqlIgnoreCase(r, e.repo)) break true;
        } else false;
        const partial = if (installed == null and !downloading) dirBytes(io, try downloadFolder(arena, io, rs, dest.path, e.repo)) else null;
        try writePack(w, .{ .repo = e.repo, .size = e.size, .installed = installed, .partial_bytes = partial, .update = if (installed != null) e.update else null }, ram_gb);
    }
    try w.writeAll("],\"jobs\":[");
    try renderJobs(w, arena, io);
    try w.writeAll("]}");
    return out.toOwnedSlice();
}

// ── Routes ──────────────────────────────────────────────────────────────

/// `GET /v1/downloads[?refresh=1|?background=1]`: the catalog, this Mac and the queue. A refresh runs in the
/// background; the answer never waits on Hugging Face. The page's look from another tab (`background=1`) asks
/// Hugging Face nothing while automatic checks are off (`--no-update-check`, `pack_update_check: false`).
pub fn handleGet(allocator: Allocator, stream: *http_conn.Conn, raw_path: []const u8) !void {
    const background = std.mem.indexOf(u8, raw_path, "background=1") != null;
    const force_refresh = std.mem.indexOf(u8, raw_path, "refresh=1") != null;
    if (!background or host_http_call.packUpdateAutoChecksOn()) {
        lock();
        defer unlock();
        refreshIfStaleLocked(stream.io, force_refresh);
    }
    if (force_refresh) host_http_call.loopDownloadRefreshUpstreamAll(stream.io);
    const body = try render(allocator, stream.io);
    defer allocator.free(body);
    try http_conn.sendResponseQuiet(stream, "200 OK", "application/json", body);
}

fn bodyRepo(arena: Allocator, body: []const u8) ?[]const u8 {
    const Req = struct { repo: []const u8 = "" };
    const req = std.json.parseFromSliceLeaky(Req, arena, body, .{ .ignore_unknown_fields = true }) catch return null;
    return if (req.repo.len == 0) null else req.repo;
}

/// A model in memory at the folder refuses the download (`loaded_as` is its id); otherwise it is queued. The registry's
/// mutex spans both steps: a load checks the queue under it (`load_gate`). The folder is checked whether or not its
/// pack looks installed: a stopped pull's folder (its `.pull-incomplete` marker) can hold a loaded model too.
fn claimDest(arena: Allocator, io: std.Io, repo: []const u8, dest: []const u8, folder: *const FolderId, update: bool) struct { loaded_as: ?[]u8, queued: anyerror!bool } {
    const reg = server_state.shared().global_registry;
    if (reg) |r| r.mutex.lockUncancelable(r.io);
    defer if (reg) |r| r.mutex.unlock(r.io);
    // A model whose id cannot be copied is still in memory: the claim fails, never queues over it.
    const loaded_as = loadedModelAtLocked(arena, folder) catch |err| return .{ .loaded_as = null, .queued = err };
    return .{ .loaded_as = loaded_as, .queued = if (loaded_as != null) false else enqueue(io, repo, dest, folder.*, update) };
}

/// `POST /v1/downloads {"repo":"beamster/<repo>"}`: only a pack the catalog lists, under its own spelling. A pack
/// already downloaded is updated in its own folder, and refused while it is loaded. A new pack that would eat into the
/// destination's reserve is refused with 507 and one that leaves under a tenth of the volume free carries a `warning`;
/// the download checks again against the exact listing before it writes.
pub fn handleStart(allocator: Allocator, stream: *http_conn.Conn, body: []const u8) !void {
    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const asked = bodyRepo(arena, body) orelse
        return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Send {\"repo\":\"beamster/<repo>\"}", 400);
    if (!dp.validRepo(cli.HF_ORG, asked))
        return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Not a Sushi pack: downloads come from the Hugging Face org beamster only", 400);
    var size: ?u64 = null;
    var listing: []hf_pull.RepoFile = &.{};
    const repo = blk: {
        lock();
        defer unlock();
        const r = catalogRepoLocked(asked) orelse break :blk null;
        for (cat_entries) |e| if (std.mem.eql(u8, e.repo, r)) {
            size = e.size;
            // The catalog's arena goes with its next refresh: the pre-check reads its own copy of every row, its
            // content id included (`bytesPresent` keys the partials by it).
            listing = try hf_pull.dupeListing(arena, e.files);
        };
        break :blk try arena.dupe(u8, r);
    } orelse return http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "Not a published Sushi pack; Check again refreshes the list", 404);

    var dest_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = destRoot(&dest_buf, stream.io, server_state.shared().global_registry).path;
    var roots_buf: [9][]const u8 = undefined;
    const installed = installedPath(arena, stream.io, roots(&roots_buf, root, server_state.shared().global_registry), repo);
    if (installed == null and root.len == 0) {
        return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "HOME is not set; pass --model-dir or set server.models_dir", 400);
    }
    const dest = installed orelse try downloadFolder(arena, stream.io, roots(&roots_buf, root, server_state.shared().global_registry), root, repo);
    var warning: ?[]const u8 = null;
    if (installed == null) if (size) |s| if (disk_placement.volumeSpaceNear(dest)) |v| {
        const need = precheckNeed(stream.io, dest, s, listing);
        switch (dp.spaceVerdict(need, v.free, v.total)) {
            .short => {
                const msg = try std.fmt.allocPrint(arena, "{s} needs {d:.1} GiB; the destination has {d:.1} GiB free and keeps {d:.1} GiB in reserve", .{ repo, gib(need), gib(v.free), gib(dp.reserve(v.total)) });
                return http_conn.sendErrorResponse(allocator, stream, "507 Insufficient Storage", "insufficient_storage", msg, 507);
            },
            .low => warning = try std.fmt.allocPrint(arena, "leaves {d:.1} GiB free on the destination", .{gib(v.free - need)}),
            .fits => {},
        }
    };
    const dest_folder = FolderId.of(stream.io, dest) catch return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "The downloads folder is not a usable path", 400);
    const claim = claimDest(arena, stream.io, repo, dest, &dest_folder, installed != null);
    if (claim.loaded_as) |id| {
        const msg = try std.fmt.allocPrint(arena, "{s} is loaded as {s}: unload {s} first, then update it", .{ repo, id, id });
        return http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "model_loaded", msg, 409);
    }
    const queued_now = claim.queued catch |err| switch (err) {
        error.ShuttingDown => return http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", http.shutting_down_type, http.shutting_down_message, 503),
        else => return err,
    };
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try std.json.Stringify.value(.{ .ok = true, .queued = queued_now, .repo = repo, .dest = dest, .warning = warning }, .{}, &out.writer);
    try http_conn.sendResponse(stream, "202 Accepted", "application/json", out.written());
}

/// `POST /v1/downloads/cancel {"repo":...}`: the partials stay, so starting it again resumes.
pub fn handleCancel(allocator: Allocator, stream: *http_conn.Conn, body: []const u8) !void {
    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    const repo = bodyRepo(arena_state.allocator(), body) orelse
        return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Send {\"repo\":\"beamster/<repo>\"}", 400);
    switch (cancel(repo)) {
        .none => return http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "No download of that pack is queued or running", 404),
        .too_late => return http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "download_finishing", "That download has finished and its pack is being registered: it cannot be stopped now", 409),
        .stopped => try http_conn.sendResponse(stream, "200 OK", "application/json", "{\"ok\":true}"),
    }
}

/// `POST /v1/downloads/settings {"connections": N}`: validates `1..16` and persists atomically to
/// `model-settings.json` (`server.download_connections`) so restarts preserve it and new/queued downloads use it.
pub fn handleSettings(allocator: Allocator, stream: *http_conn.Conn, body: []const u8) !void {
    const n = dp.parseConnectionsBody(allocator, body) orelse
        return http_conn.sendErrorResponse(
            allocator,
            stream,
            "400 Bad Request",
            "invalid_request_error",
            "Send {\"connections\": N} with an integer N in 1..16",
            400,
        );
    const use = RegistryUse.begin() orelse
        return http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", http.shutting_down_type, http.shutting_down_message, 503);
    defer use.end();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = settingsPath(&path_buf, use.registry);
    model_settings.writeEdits(allocator, stream.io, path, model_settings.server_section, &.{
        .{ .key = "download_connections", .value = .{ .integer = n } },
    }) catch |err| switch (err) {
        error.HomeNotSet => return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "HOME is not set; cannot save download settings", 400),
        error.MalformedSettingsFile => return http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "settings_file_malformed", "The settings file is not a JSON object; fix or remove it before saving", 409),
        else => return http_conn.sendErrorResponse(allocator, stream, "500 Internal Server Error", "settings_write_failed", "Could not save download settings", 500),
    };
    var out_buf: [128]u8 = undefined;
    const resp = std.fmt.bufPrint(&out_buf, "{{\"ok\":true,\"connections\":{d},\"connections_min\":{d},\"connections_max\":{d}}}", .{
        n,
        dp.min_connections,
        dp.max_connections,
    }) catch unreachable;
    try http_conn.sendResponse(stream, "200 OK", "application/json", resp);
}

const testing = std.testing;

test "downloads: a pack row carries the tier verdict, the recommended pack and its recommended launch" {
    try test_note.needArchs(&.{ "qwen4", "dsv41" });
    const Row = struct { repo: []const u8, tier_gb: ?u32 = null, fits: ?bool = null, recommended: bool, installed: bool, streams_experts: bool, name: []const u8, launch: ?[]const u8 = null };
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const row = struct {
        fn of(a: Allocator, p: PackView, ram_gb: u64) !Row {
            var buf: [4096]u8 = undefined;
            var w = std.Io.Writer.fixed(&buf);
            try writePack(&w, p, ram_gb);
            return std.json.parseFromSliceLeaky(Row, a, w.buffered(), .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
        }
    }.of;
    const q275 = try row(arena, .{ .repo = "beamster/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw", .size = 40 << 30 }, 64);
    try testing.expect(q275.recommended and q275.fits.? and q275.tier_gb.? == 64 and q275.launch == null);
    try testing.expectEqualStrings("qwen3.8-flash-next", q275.name);
    const q4 = try row(arena, .{ .repo = "beamster/Qwen3.8-Flash-Next-Sushi-STQ-4bpw", .size = null, .installed = "/m/it's/Qwen3.8-Flash-Next-Sushi-STQ-4bpw" }, 64);
    try testing.expect(!q4.recommended and !q4.fits.? and q4.installed);
    try testing.expect(std.mem.startsWith(u8, q4.launch.?, "sushi serve --model '/m/it'\\''s/Qwen3.8-Flash-Next-Sushi-STQ-4bpw' --mtp --kv-quant 8"));
    const q35_225_16 = try row(arena, .{ .repo = "beamster/Qwen4-35B-A3B-Sushi-STQ-2.25bpw", .size = 50 << 30, .installed = "/m/q35-225" }, 16);
    try testing.expect(q35_225_16.recommended and !q35_225_16.fits.? and q35_225_16.tier_gb.? == 24);
    try testing.expectEqualStrings("qwen4-35b-a3b", q35_225_16.name);
    try testing.expect(std.mem.startsWith(u8, q35_225_16.launch.?, "sushi serve --model '/m/q35-225' --memory-budget-gb 10 --mtp --kv-quant 8 --mtp-head-kv-quant --qwen-gdn 16 --ctx-size 32768"));
    const q35_225_24 = try row(arena, .{ .repo = "beamster/Qwen4-35B-A3B-Sushi-STQ-2.25bpw", .size = 50 << 30 }, 24);
    try testing.expect(!q35_225_24.recommended and q35_225_24.fits.? and q35_225_24.tier_gb.? == 24);
    const q35_3 = try row(arena, .{ .repo = "beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw", .size = 53 << 30, .installed = "/m/q35-3" }, 24);
    try testing.expect(q35_3.recommended and q35_3.fits.? and q35_3.tier_gb.? == 24);
    try testing.expectEqualStrings("qwen4-35b-a3b", q35_3.name);
    try testing.expect(std.mem.startsWith(u8, q35_3.launch.?, "sushi serve --model '/m/q35-3' --mtp --kv-quant 8 --mtp-head-kv-quant --qwen-gdn 16 --ctx-size 32768"));
    const q35_4_24 = try row(arena, .{ .repo = "beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw", .size = 57 << 30 }, 24);
    try testing.expect(!q35_4_24.recommended and !q35_4_24.fits.? and q35_4_24.tier_gb.? == 32);
    const q35_4_32 = try row(arena, .{ .repo = "beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw", .size = 57 << 30, .installed = "/m/q35-4" }, 32);
    try testing.expect(q35_4_32.recommended and q35_4_32.fits.? and q35_4_32.tier_gb.? == 32);
    try testing.expectEqualStrings("qwen4-35b-a3b", q35_4_32.name);
    try testing.expect(std.mem.startsWith(u8, q35_4_32.launch.?, "sushi serve --model '/m/q35-4' --mtp --kv-quant 8 --mtp-head-kv-quant --ctx-size 131072"));
    const ds64 = try row(arena, .{ .repo = "beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw", .size = 1, .installed = "/m/d" }, 64);
    try testing.expect(ds64.streams_experts and ds64.fits.? and ds64.recommended and ds64.tier_gb.? == 64);
    try testing.expectEqualStrings("sushi serve --model '/m/d'", ds64.launch.?);
    if (comptime @hasField(@import("arch/meta.zig").Tag, "mistral5")) {
        const nano2 = try row(arena, .{ .repo = "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw", .size = 1 }, 32);
        try testing.expect(nano2.streams_experts and nano2.fits.? and nano2.recommended and nano2.tier_gb.? == 32);
        try testing.expectEqualStrings("nemochonk-nano", nano2.name);
        const nano2_48 = try row(arena, .{ .repo = "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw", .size = 1 }, 48);
        try testing.expect(nano2_48.fits.? and !nano2_48.recommended);
        const nano275 = try row(arena, .{ .repo = "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2.75bpw", .size = 1 }, 48);
        try testing.expect(nano275.streams_experts and nano275.fits.? and nano275.recommended and nano275.tier_gb.? == 48);
        try testing.expectEqualStrings("nemochonk-nano", nano275.name);
        const nano = try row(arena, .{ .repo = "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi", .size = 1 }, 64);
        try testing.expect(nano.streams_experts and nano.fits.? and nano.recommended and nano.tier_gb.? == 64);
        try testing.expectEqualStrings("nemochonk-nano", nano.name);
        const flash24 = try row(arena, .{ .repo = "beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw", .size = 1 }, 128);
        try testing.expect(flash24.streams_experts and flash24.fits.? and flash24.recommended and flash24.tier_gb.? == 128);
        try testing.expectEqualStrings("nemochonk-flash", flash24.name);
        const flash = PackView{ .repo = "beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi", .size = 1, .installed = "/m/f" };
        const flash128 = try row(arena, flash, 128);
        try testing.expect(flash128.streams_experts and flash128.fits.? and !flash128.recommended and flash128.tier_gb.? == 128);
        try testing.expectEqualStrings("nemochonk-flash", flash128.name);
        const flash256 = try row(arena, flash, 256);
        try testing.expect(flash256.recommended);
        try testing.expectEqualStrings("sushi serve --model '/m/f'", flash256.launch.?);
    }
    if (comptime @hasField(@import("arch/meta.zig").Tag, "hy4flash")) {
        const hy225_64 = try row(arena, .{ .repo = "beamster/Hy4.1-Flash-Sushi-STQ-2.25bpw", .size = 1 }, 64);
        try testing.expect(hy225_64.streams_experts and hy225_64.fits.? and hy225_64.recommended and hy225_64.tier_gb.? == 64);
        try testing.expectEqualStrings("hy4.1-flash", hy225_64.name);
        const hy225_96 = try row(arena, .{ .repo = "beamster/Hy4.1-Flash-Sushi-STQ-2.25bpw", .size = 1 }, 96);
        try testing.expect(hy225_96.fits.? and !hy225_96.recommended);
        const hy4 = PackView{ .repo = "beamster/Hy4.1-Flash-Sushi-STQ", .size = 1, .installed = "/m/hy4" };
        const hy4_64 = try row(arena, hy4, 64);
        try testing.expect(hy4_64.streams_experts and !hy4_64.fits.? and !hy4_64.recommended and hy4_64.tier_gb.? == 96);
        try testing.expectEqualStrings("hy4.1-flash", hy4_64.name);
        const hy4_96 = try row(arena, hy4, 96);
        try testing.expect(hy4_96.fits.? and hy4_96.recommended);
        try testing.expectEqualStrings("sushi serve --model '/m/hy4'", hy4_96.launch.?);
    }
    // A pack published after this build has no tier and no recipe: no verdict, never recommended, no launch line.
    const new = try row(arena, .{ .repo = "beamster/New-Sushi-3bpw", .size = 1, .installed = "/m/n" }, 128);
    try testing.expect(new.fits == null and new.tier_gb == null and !new.recommended and new.launch == null);
    try testing.expectEqualStrings("New-Sushi-3bpw", new.name);
}

test "downloads: an update is refused for a model in memory, also while it loads or unloads" {
    const reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const e = try reg.registerStub("m", "/packs/m", 10);
    const prev = server_state.shared().global_registry;
    server_state.shared().global_registry = reg;
    defer server_state.shared().global_registry = prev;
    for (std.enums.values(@import("model_registry.zig").LoadState)) |state| {
        e.state = state;
        const folder = try FolderId.of(testing.io, "/packs/m/");
        const id = try loadedModelAtLocked(testing.allocator, &folder);
        defer if (id) |i| testing.allocator.free(i);
        const in_memory = state == .loading or state == .ready or state == .evicting;
        try testing.expectEqual(in_memory, id != null);
        // A copy of the id that fails is an error, never "no model here": an update must not start over it.
        var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
        if (in_memory) try expectError(error.OutOfMemory, loadedModelAtLocked(failing.allocator(), &folder));
    }
    e.state = .unloaded;
}

test "downloads: a finished pull drops the update claim from the pack row" {
    const dest = "/packs/Updated-Sushi-3bpw";
    host_http_call.packUpdateRecord(testing.io, dest, .{ .available = .{ .local = "1.0", .latest = "2.0", .command = "sushi pull x", .repo = "org/x" } });
    defer host_http_call.packUpdateRecord(testing.io, dest, .current);
    const before = try host_http_call.packUpdateRowFragment(testing.io, testing.allocator, dest);
    defer testing.allocator.free(before);
    try testing.expect(before.len > 0);
    packPulled(testing.io, dest);
    const after = try host_http_call.packUpdateRowFragment(testing.io, testing.allocator, dest);
    defer testing.allocator.free(after);
    try testing.expectEqualStrings("", after);
}

test "downloads: progress follows the pull's events, and a stop is answered at the next one" {
    worker_io = testing.io;
    volume_space_override = .{ .free = 300 << 30, .total = 1000 << 30 };
    defer volume_space_override = null;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var p: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(testing.io, &p);
    const job = try Job.create(testing.allocator, "beamster/X", p[0..n], false);
    defer job.destroy();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "b.safetensors.partial", .data = "1234" });
    try testing.expect(onEvent(job, .{ .listed = .{ .files = 3, .bytes = 30, .present = 0 } }));
    try testing.expect(onEvent(job, .{ .file = .{ .index = 1, .path = "a.json", .size = 10, .skip = true } }));
    try testing.expect(onEvent(job, .{ .file = .{ .index = 2, .path = "b.safetensors", .size = 10, .skip = false } }));
    try testing.expectEqual(Phase.downloading, job.phase);
    try testing.expectEqual(@as(u64, 4), job.progress.resume_from);
    try testing.expectEqual(@as(u64, 4), job.partialNow(testing.io));
    try testing.expect(onEvent(job, .verifying));
    try testing.expectEqual(@as(u64, 10), job.partialNow(testing.io));
    try testing.expect(onEvent(job, .{ .file = .{ .index = 3, .path = "c.safetensors", .size = 10, .skip = false } }));
    try testing.expectEqual(@as(u64, 20), job.progress.done);
    try testing.expectEqual(@as(u64, 6), job.progress.fetched);
    job.cancel.store(true, .monotonic);
    try testing.expect(!onEvent(job, .{ .child_add = 42 }));
    try testing.expectEqual(@as(usize, 0), job.pids.slice().len);
}

test "downloads: multi-pid tracking and live parallel progress update cleanly" {
    worker_io = testing.io;
    volume_space_override = .{ .free = 300 << 30, .total = 1000 << 30 };
    defer volume_space_override = null;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var p: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(testing.io, &p);
    const job = try Job.create(testing.allocator, "beamster/Parallel", p[0..n], false);
    defer job.destroy();

    try testing.expect(onEvent(job, .{ .listed = .{ .files = 1, .bytes = 100, .present = 0 } }));
    try testing.expect(onEvent(job, .{ .file = .{ .index = 1, .path = "big.safetensors", .size = 100, .skip = false } }));
    try testing.expect(onEvent(job, .{ .child_add = 1001 }));
    try testing.expect(onEvent(job, .{ .child_add = 1002 }));
    try testing.expectEqual(@as(usize, 2), job.pids.slice().len);

    // Live parallel progress overrides sparse stat size on disk.
    try testing.expect(onEvent(job, .{ .file_progress = 42 }));
    try testing.expectEqual(@as(u64, 42), job.partialNow(testing.io));
    // Clamped to file_size.
    try testing.expect(onEvent(job, .{ .file_progress = 999 }));
    try testing.expectEqual(@as(u64, 100), job.partialNow(testing.io));

    // Range fallback deletes `.partial` and emits `.file_progress = null`: live override clears,
    // resume_from resets to 0, meter resets, and partialNow follows single-stream disk growth.
    job.progress.resume_from = 20;
    job.meter.add(1000, 10);
    job.meter.add(2000, 30);
    try testing.expect(onEvent(job, .{ .file_progress = null }));
    try testing.expect(job.live_file_bytes == null);
    try testing.expectEqual(@as(u64, 0), job.progress.resume_from);
    try testing.expectEqual(@as(usize, 0), job.meter.n);
    try testing.expectEqual(@as(u64, 0), job.partialNow(testing.io));
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "big.safetensors.partial", .data = "01234567890123456789012345678901234" });
    try testing.expectEqual(@as(u64, 35), job.partialNow(testing.io));
    const after = job.progress.now(job.partialNow(testing.io));
    try testing.expectEqual(@as(u64, 35), after.done);
    try testing.expectEqual(@as(u64, 35), after.fetched);

    try testing.expect(onEvent(job, .{ .child_remove = 1001 }));
    try testing.expectEqual(@as(usize, 1), job.pids.slice().len);
    try testing.expectEqual(@as(std.posix.pid_t, 1002), job.pids.slice()[0]);
    try testing.expect(onEvent(job, .{ .child_remove = 1002 }));
    try testing.expectEqual(@as(usize, 0), job.pids.slice().len);
}

test "downloads: download_connections persists through model-settings.json and defaults to 2" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var p: [std.fs.max_path_bytes]u8 = undefined;
    const dir = p[0..try tmp.dir.realPath(io, &p)];
    const settings_path = try std.fmt.allocPrint(testing.allocator, "{s}/model-settings.json", .{dir});
    defer testing.allocator.free(settings_path);

    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    reg.settings_path = settings_path;

    try testing.expectEqual(@as(u8, 2), currentConnections(io, reg));
    try model_settings.writeEdits(testing.allocator, io, settings_path, model_settings.server_section, &.{
        .{ .key = "download_connections", .value = .{ .integer = 6 } },
    });
    try testing.expectEqual(@as(u8, 6), currentConnections(io, reg));
}

test "downloads: a pack whose shards are links needs nothing, so the 507 pre-check must bill it as 0" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(root);
    // The shard lives on another drive and is linked in: the H3 mirror layout `cli.cmdList` names.
    try tmp.dir.createDirPath(io, "elsewhere");
    try tmp.dir.writeFile(io, .{ .sub_path = "elsewhere/model.safetensors", .data = "0123456789" });
    try tmp.dir.createDirPath(io, "beamster/Pack");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/Pack/config.json", .data = "{}" });
    try tmp.dir.symLink(io, "../../elsewhere/model.safetensors", "beamster/Pack/model.safetensors", .{});
    // A stopped or failed pull's marker: `installed` is null, so handleStart's space pre-check runs on this folder.
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/Pack/" ++ pack_state.pull_marker, .data = "" });
    const pack = try std.fmt.allocPrint(testing.allocator, "{s}/beamster/Pack", .{root});
    defer testing.allocator.free(pack);
    // The catalog's listing of the pack: the one shard the folder already holds, through its link.
    const files = [_]hf_pull.RepoFile{.{ .path = @constCast("model.safetensors"), .size = 10 }};
    // "one that needs nothing more writes nothing, so it passes however full the volume already is".
    try testing.expectEqual(@as(u64, 0), precheckNeed(io, pack, 10, &files));
}

test "downloads: a download of a pack whose flat-layout update stopped fills the flat folder" {
    const io = testing.io;
    const md = @import("model_discovery.zig");
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(root);
    const repo = cli.aliases()[0].repo;
    const base = repo[std.mem.indexOfScalar(u8, repo, '/').? + 1 ..];
    try md.writePackStub(io, tmp.dir, base);
    var sb: [512]u8 = undefined;
    try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&sb, "{s}/model.safetensors.partial", .{base}), .data = "01234" });
    try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&sb, "{s}/{s}", .{ base, pack_state.pull_marker }), .data = repo });
    const flat = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ root, base });
    defer testing.allocator.free(flat);
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const got = try downloadFolder(arena_state.allocator(), io, &.{root}, root, repo);
    try testing.expectEqualStrings(flat, got);
}

test "downloads: a pack that cannot fit is stopped once its listing is known, naming the space" {
    worker_io = testing.io;
    const job = try Job.create(testing.allocator, "beamster/X", "/", false);
    defer job.destroy();
    // A disk already inside its reserve (a twentieth of 1 TiB): a need of any size is short, a need of 0 is not.
    const v: disk_placement.VolumeSpace = .{ .free = 20 << 30, .total = 1 << 40 };
    volume_space_override = v;
    defer volume_space_override = null;
    try testing.expect(!onEvent(job, .{ .listed = .{ .files = 1, .bytes = v.free + (1 << 40), .present = 0 } }));
    try testing.expect(std.mem.indexOf(u8, job.message, "GiB free") != null);
    // What is on disk already is not needed again.
    try testing.expect(onEvent(job, .{ .listed = .{ .files = 1, .bytes = v.free + (1 << 40), .present = v.free + (1 << 40) } }));
}

// ── One folder, one identity: spellings of a folder never make two models ──

const FolderFixture = struct {
    tmp: testing.TmpDir,
    root_buf: [std.fs.max_path_bytes]u8 = undefined,
    root: []const u8 = "",
    reg: *ModelRegistry = undefined,
    prev_reg: ?*@import("model_registry.zig").ModelRegistry = null,
    saved_locks: model_settings.LaunchLocks = undefined,

    /// A pack of the catalog installed under a models root that `--model-dir` names with a trailing slash (as a shell's
    /// tab completion leaves it), discovered by the registry as a boot does.
    fn init(self: *FolderFixture) !void {
        const io = testing.io;
        const md = @import("model_discovery.zig");
        self.tmp = testing.tmpDir(.{ .iterate = true });
        const repo = cli.aliases()[0].repo;
        try md.writePackStub(io, self.tmp.dir, repo);
        var sb: [256]u8 = undefined;
        try self.tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&sb, "{s}/model.safetensors", .{repo}), .data = "0123456789" });
        var rb: [std.fs.max_path_bytes]u8 = undefined;
        const real = rb[0..try self.tmp.dir.realPath(io, &rb)];
        self.root = try std.fmt.bufPrint(&self.root_buf, "{s}/", .{real});
        self.saved_locks = model_settings.shared().launch_locks;
        model_settings.shared().launch_locks.models_dir.pin("{s}", .{self.root});
        const found = try md.discoverModelsMany(io, testing.allocator, &.{self.root});
        self.reg = try @import("model_registry.zig").ModelRegistry.init(testing.allocator, io, found, 2, 0, null);
        self.reg.load_gate = ModelRegistry.wrapLoadGate(loadGate);
        self.prev_reg = server_state.shared().global_registry;
        server_state.shared().global_registry = self.reg;
    }

    fn deinit(self: *FolderFixture) void {
        server_state.shared().global_registry = self.prev_reg;
        self.reg.deinit();
        model_settings.shared().launch_locks = self.saved_locks;
        self.tmp.cleanup();
    }

    /// handleStart's own step: the folder an update of `repo` fills.
    fn installed(self: *FolderFixture, arena: Allocator) ![]const u8 {
        _ = self;
        var dest_buf: [std.fs.max_path_bytes]u8 = undefined;
        var roots_buf: [9][]const u8 = undefined;
        return installedPath(arena, testing.io, roots(&roots_buf, destRoot(&dest_buf, testing.io, server_state.shared().global_registry).path, server_state.shared().global_registry), cli.aliases()[0].repo) orelse error.PackNotInstalled;
    }
};

test "downloads: with --model-dir typed with a trailing slash, an update of the loaded pack is still refused" {
    var s: FolderFixture = .{ .tmp = undefined };
    try s.init();
    defer s.deinit();
    const e = s.reg.peek(cli.aliases()[0].repo) orelse return error.PackNotDiscovered;
    e.state = .ready;
    defer e.state = .unloaded;
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const installed = try s.installed(arena_state.allocator());
    s.reg.mutex.lockUncancelable(testing.io);
    const loaded_as = try loadedModelAtLocked(arena_state.allocator(), &(try FolderId.of(testing.io, installed)));
    s.reg.mutex.unlock(testing.io);
    try testing.expect(loaded_as != null);
}

test "downloads: with --model-dir typed with a trailing slash, a running update of an installed pack gates its load" {
    var s: FolderFixture = .{ .tmp = undefined };
    try s.init();
    defer s.deinit();
    const e = s.reg.peek(cli.aliases()[0].repo) orelse return error.PackNotDiscovered;
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const installed = try s.installed(arena_state.allocator());
    const job = try Job.create(testing.allocator, cli.aliases()[0].repo, installed, true);
    job.phase = .downloading;
    lock();
    jobs.append(gpa, job) catch unreachable;
    unlock();
    defer {
        lock();
        _ = jobs.pop();
        unlock();
        job.destroy();
    }
    var gb: [512]u8 = undefined;
    const why = s.reg.loadBlocked(&gb, e);
    try testing.expect(why != null);
}

test "downloads: with --model-dir typed with a trailing slash, a finished update registers no second entry for its folder" {
    var s: FolderFixture = .{ .tmp = undefined };
    try s.init();
    defer s.deinit();
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const installed = try s.installed(arena_state.allocator());
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const settings = try std.fmt.bufPrint(&pb, "{s}settings.json", .{s.root});
    const before = s.reg.entries.count();
    _ = try s.reg.absorbDownloadWithSettings(settings, installed);
    try testing.expectEqual(before, s.reg.entries.count());
}

test "downloads: a pack folder spelled in another case than the catalog's still refuses an update while loaded" {
    const io = testing.io;
    const md = @import("model_discovery.zig");
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const repo = cli.aliases()[0].repo;
    const name = repo[std.mem.indexOfScalar(u8, repo, '/').? + 1 ..];
    var lower_buf: [256]u8 = undefined;
    const lower = std.ascii.lowerString(&lower_buf, name);
    try md.writePackStub(io, tmp.dir, lower);
    var sb: [512]u8 = undefined;
    try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&sb, "{s}/model.safetensors", .{lower}), .data = "0123456789" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = rb[0..try tmp.dir.realPath(io, &rb)];
    const saved_locks = model_settings.shared().launch_locks;
    defer model_settings.shared().launch_locks = saved_locks;
    model_settings.shared().launch_locks.models_dir.pin("{s}", .{root});
    const found = try md.discoverModelsMany(io, testing.allocator, &.{root});
    const reg = try ModelRegistry.init(testing.allocator, io, found, 2, 0, null);
    defer reg.deinit();
    const prev = server_state.shared().global_registry;
    server_state.shared().global_registry = reg;
    defer server_state.shared().global_registry = prev;
    const e = reg.peek(lower) orelse return error.PackNotDiscovered;
    e.state = .ready;
    defer e.state = .unloaded;
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    // The folder is found under another case only on a case-insensitive volume.
    tmp.dir.access(io, name, .{}) catch return error.SkipZigTest;
    var dest_buf: [std.fs.max_path_bytes]u8 = undefined;
    var roots_buf: [9][]const u8 = undefined;
    const installed = installedPath(arena_state.allocator(), io, roots(&roots_buf, destRoot(&dest_buf, io, server_state.shared().global_registry).path, server_state.shared().global_registry), repo) orelse return error.PackNotInstalled;
    reg.mutex.lockUncancelable(io);
    const loaded_as = try loadedModelAtLocked(arena_state.allocator(), &(try FolderId.of(testing.io, installed)));
    reg.mutex.unlock(io);
    try testing.expect(loaded_as != null);
}

test "downloads: a folder a stopped pull left, with a model loaded from it, refuses a new download" {
    var s: FolderFixture = .{ .tmp = undefined };
    try s.init();
    defer s.deinit();
    const e = s.reg.peek(cli.aliases()[0].repo) orelse return error.PackNotDiscovered;
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const dest = try std.fmt.allocPrint(arena_state.allocator(), "{s}/{s}", .{ std.mem.trimEnd(u8, s.root, "/"), cli.aliases()[0].repo });
    try s.tmp.dir.writeFile(testing.io, .{ .sub_path = try std.fmt.allocPrint(arena_state.allocator(), "{s}/{s}", .{ cli.aliases()[0].repo, pack_state.pull_marker }), .data = "" });
    // The marker makes the pack read as not installed: the check must not depend on that.
    try testing.expect(!pack_state.of(testing.io, dest).loadable());
    e.state = .ready;
    defer e.state = .unloaded;
    const folder = try FolderId.of(testing.io, dest);
    const claim = claimDest(arena_state.allocator(), testing.io, cli.aliases()[0].repo, dest, &folder, false);
    try testing.expectEqualStrings(e.id, claim.loaded_as orelse return error.DownloadQueuedOverALoadedModel);
}
// ── The download gates against a folder whose spelling or link changed after it listed ──

const GateFixture = struct {
    tmp: std.testing.TmpDir,
    root_buf: [std.fs.max_path_bytes]u8 = undefined,
    root: []const u8 = "",
    reg: *ModelRegistry = undefined,
    prev: ?*@import("model_registry.zig").ModelRegistry = null,

    fn deinit(s: *GateFixture) void {
        server_state.shared().global_registry = s.prev;
        s.reg.deinit();
        s.tmp.cleanup();
    }
};

test "downloads: a loaded pack folder renamed in case only still refuses an update, and its running update still gates the load" {
    const io = testing.io;
    const md = @import("model_discovery.zig");
    var s: GateFixture = .{ .tmp = testing.tmpDir(.{ .iterate = true }) };
    try md.writePackStub(io, s.tmp.dir, "beamster/Pack");
    try s.tmp.dir.writeFile(io, .{ .sub_path = "beamster/Pack/model.safetensors", .data = "0123456789" });
    s.root = s.root_buf[0..try s.tmp.dir.realPath(io, &s.root_buf)];
    s.reg = try ModelRegistry.init(testing.allocator, io, try md.discoverModelsMany(io, testing.allocator, &.{s.root}), 2, 0, null);
    s.prev = server_state.shared().global_registry;
    server_state.shared().global_registry = s.reg;
    defer s.deinit();
    s.reg.load_gate = ModelRegistry.wrapLoadGate(loadGate);
    const e = s.reg.peek("beamster/Pack") orelse return error.PackNotDiscovered;
    e.state = .ready;
    defer e.state = .unloaded;
    // Renamed in Finder while loaded: Pack -> pack. One folder on APFS, under both spellings.
    try s.tmp.dir.rename("beamster/Pack", s.tmp.dir, "beamster/pack", io);
    s.tmp.dir.access(io, "beamster/Pack", .{}) catch return error.SkipZigTest;
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const dest = try std.fmt.allocPrint(arena_state.allocator(), "{s}/beamster/pack", .{s.root});
    const folder = try FolderId.of(io, dest);
    // claimDest's first half (its second would start a real pull): the model in memory at the folder.
    s.reg.mutex.lockUncancelable(io);
    const loaded_as = try loadedModelAtLocked(arena_state.allocator(), &folder);
    s.reg.mutex.unlock(io);
    // The other half: a running update of that folder gates the entry's load.
    const job = try Job.create(testing.allocator, "beamster/Pack", dest, true);
    job.phase = .downloading;
    lock();
    jobs.append(gpa, job) catch unreachable;
    unlock();
    defer {
        lock();
        _ = jobs.pop();
        unlock();
        job.destroy();
    }
    var gb: [512]u8 = undefined;
    const why = s.reg.loadBlocked(&gb, e);
    try testing.expect(why != null);
    try testing.expectEqualStrings(e.id, loaded_as orelse return error.UpdateQueuedOverALoadedModel);
}

test "downloads: a symlinked models folder pointed at a stopped pull's copy: the load gate sees its marker" {
    const io = testing.io;
    const md = @import("model_discovery.zig");
    var s: GateFixture = .{ .tmp = testing.tmpDir(.{ .iterate = true }) };
    try md.writePackStub(io, s.tmp.dir, "diskA/beamster/P");
    try s.tmp.dir.writeFile(io, .{ .sub_path = "diskA/beamster/P/model.safetensors", .data = "0123" });
    try md.writePackStub(io, s.tmp.dir, "diskB/beamster/P");
    try s.tmp.dir.writeFile(io, .{ .sub_path = "diskB/beamster/P/model.safetensors", .data = "01234567" });
    try s.tmp.dir.writeFile(io, .{ .sub_path = "diskB/beamster/P/" ++ pack_state.pull_marker, .data = "" });
    s.root = s.root_buf[0..try s.tmp.dir.realPath(io, &s.root_buf)];
    try s.tmp.dir.symLink(io, "diskA", "models", .{ .is_directory = true });
    var lb: [std.fs.max_path_bytes]u8 = undefined;
    const link_root = try std.fmt.bufPrint(&lb, "{s}/models", .{s.root});
    s.reg = try ModelRegistry.init(testing.allocator, io, try md.discoverModelsMany(io, testing.allocator, &.{link_root}), 2, 0, null);
    s.prev = server_state.shared().global_registry;
    server_state.shared().global_registry = s.reg;
    defer s.deinit();
    s.reg.load_gate = ModelRegistry.wrapLoadGate(loadGate);
    const e = s.reg.peek("beamster/P") orelse return error.PackNotDiscovered;
    try s.tmp.dir.deleteFile(io, "models");
    try s.tmp.dir.symLink(io, "diskB", "models", .{ .is_directory = true });
    _ = try s.reg.rescanWithSettings("/nonexistent/sushi-test/model-settings.json");
    var gb: [512]u8 = undefined;
    const why = s.reg.loadBlocked(&gb, e);
    try testing.expect(why != null);
}

test "downloads: a pull reports done only once its pack is registered, so the one refresh the page makes on done lists it" {
    // A server this process served before has stopped the downloads: this pull runs on a serving one.
    start();
    const io = testing.io;
    const md = @import("model_discovery.zig");
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try md.writePackStub(io, tmp.dir, "beamster/Fresh");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/Fresh/model.safetensors", .data = "0123456789" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const dest = try std.fmt.allocPrint(testing.allocator, "{s}/beamster/Fresh", .{rb[0..try tmp.dir.realPath(io, &rb)]});
    defer testing.allocator.free(dest);
    // A server that walks no root: the pack is listed through its own folder (`absorbDownload`).
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    reg.settings_path = "/nonexistent/sushi-test/model-settings.json";
    const prev = server_state.shared().global_registry;
    server_state.shared().global_registry = reg;
    defer server_state.shared().global_registry = prev;
    host_http_call.packUpdateRecord(testing.io, dest, .{ .available = .{ .local = "1.0", .latest = "2.0", .command = "sushi pull x", .repo = "beamster/Fresh" } });
    defer host_http_call.packUpdateRecord(testing.io, dest, .current);
    const job = try Job.create(testing.allocator, "beamster/Fresh", dest, true);
    defer job.destroy();
    job.phase = .verifying;

    // The registry is busy (a request holds its mutex): the pack cannot be listed yet. The pull's end has made its
    // update row current by the time we see it; done must not be published before the listing.
    reg.mutex.lockUncancelable(io);
    const finisher = try std.Thread.spawn(.{}, struct {
        fn run(j: *Job) void {
            finishJob(testing.io, j, true);
        }
    }.run, .{job});
    var spins: usize = 0;
    while (true) : (spins += 1) {
        const row = try host_http_call.packUpdateRowFragment(testing.io, testing.allocator, dest);
        defer testing.allocator.free(row);
        if (row.len == 0) break;
        if (spins == 50_000_000) {
            reg.mutex.unlock(io);
            finisher.join();
            return error.PullEndNeverRecordedItsPack;
        }
        std.Thread.yield() catch {};
    }
    lock();
    const phase_while_unlisted = job.phase;
    unlock();
    reg.mutex.unlock(io);
    finisher.join();
    try testing.expect(phase_while_unlisted != .done);
    try testing.expectEqual(Phase.done, job.phase);
    try testing.expect(reg.peekByPath(dest) != null);
}

test "downloads: a pull that finishes as the server stops registers its pack before the drain reports the registry free" {
    // A server this process served before has stopped the downloads: this pull runs on a serving one.
    start();
    const io = testing.io;
    const md = @import("model_discovery.zig");
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try md.writePackStub(io, tmp.dir, "beamster/Late");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/Late/model.safetensors", .data = "0123456789" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const dest = try std.fmt.allocPrint(testing.allocator, "{s}/beamster/Late", .{rb[0..try tmp.dir.realPath(io, &rb)]});
    defer testing.allocator.free(dest);
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    reg.settings_path = "/nonexistent/sushi-test/model-settings.json";
    const prev = server_state.shared().global_registry;
    server_state.shared().global_registry = reg;
    defer server_state.shared().global_registry = prev;
    const job = try Job.create(testing.allocator, "beamster/Late", dest, false);
    defer job.destroy();
    job.phase = .verifying;
    // A request holds the registry as the pull ends; the pull's own rescan waits for it.
    reg.mutex.lockUncancelable(io);
    const finisher = try std.Thread.spawn(.{}, struct {
        fn run(j: *Job) void {
            finishJob(testing.io, j, true);
        }
    }.run, .{job});
    var spins: usize = 0;
    while (reg.mutex.state.load(.monotonic) != .contended) : (spins += 1) {
        if (spins == 200_000_000) {
            reg.mutex.unlock(io);
            finisher.join();
            return error.FinisherNeverWaited;
        }
        std.Thread.yield() catch {};
    }
    // The server stops: the request ends, and `stopServing` waits until nothing of the downloads reads the registry.
    stop();
    defer start();
    reg.mutex.unlock(io);
    spins = 0;
    while (registryBusy()) : (spins += 1) {
        if (spins == 200_000_000) {
            finisher.join();
            return error.DrainNeverIdle;
        }
        std.Thread.yield() catch {};
    }
    // What `registry.deinit` would free now is read once more, as the teardown does: the pull's registration is over.
    reg.mutex.lockUncancelable(io);
    const listed_when_idle = reg.entries.count();
    reg.mutex.unlock(io);
    finisher.join();
    try testing.expectEqual(@as(usize, 1), listed_when_idle);
    try testing.expectEqual(listed_when_idle, reg.entries.count());
}

test "downloads: a catalog refresh that starts after the server stopped reads no registry" {
    const io = testing.io;
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    reg.settings_path = "/nonexistent/sushi-test/model-settings.json";
    const prev = server_state.shared().global_registry;
    server_state.shared().global_registry = reg;
    defer server_state.shared().global_registry = prev;
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    stop();
    defer start();
    try expectError(error.ShuttingDown, catalogRoots(arena_state.allocator(), io));
    try testing.expect(!registryBusy());
}

test "downloads: a pull that finishes after the server stopped registers nothing and leaves the registry free" {
    const io = testing.io;
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    reg.settings_path = "/nonexistent/sushi-test/model-settings.json";
    const prev = server_state.shared().global_registry;
    server_state.shared().global_registry = reg;
    defer server_state.shared().global_registry = prev;
    const job = try Job.create(testing.allocator, "beamster/Never", "/nonexistent/sushi-test/beamster/Never", false);
    defer job.destroy();
    job.phase = .verifying;
    stop();
    defer start();
    finishJob(testing.io, job, true);
    try testing.expectEqual(Phase.done, job.phase);
    try testing.expect(!registryBusy());
    try testing.expectEqual(@as(usize, 0), reg.entries.count());
}

test "downloads: a pull whose files finished as the server stops ends done and records its revision, registering nothing" {
    const io = testing.io;
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    reg.settings_path = "/nonexistent/sushi-test/model-settings.json";
    const prev = server_state.shared().global_registry;
    server_state.shared().global_registry = reg;
    defer server_state.shared().global_registry = prev;
    const dest = "/nonexistent/sushi-test/beamster/Finished";
    const job = try Job.create(testing.allocator, "beamster/Finished", dest, true);
    defer job.destroy();
    job.phase = .verifying;
    host_http_call.packUpdateRecord(testing.io, dest, .{ .available = .{ .local = "1.0", .latest = "2.0", .command = "sushi pull x", .repo = "beamster/Finished" } });
    lock();
    try jobs.append(gpa, job);
    unlock();
    defer {
        lock();
        for (jobs.items, 0..) |j, i| if (j == job) {
            _ = jobs.orderedRemove(i);
            break;
        };
        unlock();
        start();
    }
    // The server stops as the last file verifies: the files are whole, so the job is done, not stopped.
    stop();
    finishJob(testing.io, job, true);
    try testing.expectEqual(Phase.done, job.phase);
    const row = try host_http_call.packUpdateRowFragment(testing.io, testing.allocator, dest);
    defer testing.allocator.free(row);
    try testing.expectEqualStrings("", row);
    try testing.expect(!registryBusy());
    try testing.expectEqual(@as(usize, 0), reg.entries.count());
}

test "downloads: a Stop sent while the finished pull's pack is being registered is refused as too late, not answered stopped" {
    start();
    const io = testing.io;
    const md = @import("model_discovery.zig");
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try md.writePackStub(io, tmp.dir, "beamster/Late");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/Late/model.safetensors", .data = "0123456789" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const dest = try std.fmt.allocPrint(testing.allocator, "{s}/beamster/Late", .{rb[0..try tmp.dir.realPath(io, &rb)]});
    defer testing.allocator.free(dest);
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    reg.settings_path = "/nonexistent/sushi-test/model-settings.json";
    const prev = server_state.shared().global_registry;
    server_state.shared().global_registry = reg;
    defer server_state.shared().global_registry = prev;
    const job = try Job.create(testing.allocator, "beamster/Late", dest, false);
    job.phase = .verifying;
    lock();
    try jobs.append(gpa, job);
    unlock();
    defer {
        lock();
        _ = jobs.pop();
        unlock();
        job.destroy();
    }
    reg.mutex.lockUncancelable(io);
    const finisher = try std.Thread.spawn(.{}, struct {
        fn run(j: *Job) void {
            finishJob(testing.io, j, true);
        }
    }.run, .{job});
    var spins: usize = 0;
    while (reg.mutex.state.load(.monotonic) != .contended) : (spins += 1) {
        if (spins == 200_000_000) {
            reg.mutex.unlock(io);
            finisher.join();
            return error.FinisherNeverWaited;
        }
        std.Thread.yield() catch {};
    }
    const answer = cancel("beamster/Late");
    reg.mutex.unlock(io);
    finisher.join();
    // The pack is registered and the job done: the Stop must not have answered that it stopped it.
    try testing.expectEqual(Phase.done, job.phase);
    try testing.expect(reg.peekByPath(dest) != null);
    try testing.expectEqual(CancelAnswer.too_late, answer);
}

test "downloads: a Stop that lands as the last file verifies ends the job stopped, with its pack not registered" {
    start();
    const io = testing.io;
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    reg.settings_path = "/nonexistent/sushi-test/model-settings.json";
    const prev = server_state.shared().global_registry;
    server_state.shared().global_registry = reg;
    defer server_state.shared().global_registry = prev;
    const job = try Job.create(testing.allocator, "beamster/Never", "/nonexistent/sushi-test/beamster/Never", false);
    defer job.destroy();
    job.phase = .verifying;
    job.cancel.store(true, .monotonic);
    finishJob(testing.io, job, true);
    try testing.expectEqual(Phase.cancelled, job.phase);
    try testing.expectEqual(@as(usize, 0), reg.entries.count());
}

test "downloads: a pull an older sushi stopped (.partial, no marker) cannot load" {
    const io = testing.io;
    const md = @import("model_discovery.zig");
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var p: [std.fs.max_path_bytes]u8 = undefined;
    const root = p[0..try tmp.dir.realPath(io, &p)];
    try md.writePackStub(io, tmp.dir, "beamster/Legacy");
    // The state a pull by an older sushi left: the small files whole, the weights only a .partial, and no
    // `.pull-incomplete` (that marker did not exist then -- the `.partial` rule stands in).
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/Legacy/model.safetensors.partial", .data = "xx" });
    var found = try md.discoverModelsMany(io, testing.allocator, &.{root});
    defer found.deinit();
    try testing.expectEqual(@as(usize, 0), found.models.len); // /v1/models does not offer it
    const pack = try std.fmt.allocPrint(testing.allocator, "{s}/beamster/Legacy", .{root});
    defer testing.allocator.free(pack);
    if (pack_state.of(io, pack).loadable()) {
        std.debug.print("the interrupted folder reads loadable\n", .{});
        return error.Present;
    }
    const folder = try FolderId.of(io, pack);
    var gb: [1024]u8 = undefined;
    if (loadGate(io, &gb, &folder) == null) {
        std.debug.print("the load gate lets a folder whose weights are only .partial load\n", .{});
        return error.GateOpen;
    }
}

test "downloads: the boot's startup load refuses a folder a stopped pull left" {
    const io = testing.io;
    const md = @import("model_discovery.zig");
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try md.writePackStub(io, tmp.dir, "beamster/Legacy");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/Legacy/" ++ pack_state.pull_marker, .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/Legacy/model.safetensors.partial", .data = "xx" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = rb[0..try tmp.dir.realPath(io, &rb)];
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    reg.load_gate = ModelRegistry.wrapLoadGate(loadGate);
    // `--model <folder>` registers its folder whatever discovery lists.
    const pack = try std.fmt.allocPrint(testing.allocator, "{s}/beamster/Legacy", .{root});
    defer testing.allocator.free(pack);
    const e = try reg.registerLaunchFolder(pack);
    var gb: [512]u8 = undefined;
    if (!(reg.loadBlocked(&gb, e) != null)) {
        std.debug.print("the request path admits the marked folder\n", .{});
        return error.RequestGateOpen;
    }
    // The boot's own load (`Scheduler.init` -> `claimStartupLoad`) must not skip the gate that refuses it.
    try expectError(error.PackDownloading, reg.claimStartupLoad(e, 0));
    try testing.expect(e.state == .unloaded);
}

test "downloads: forgetFinishedJobFor and hasActiveJobFor match stored FolderId after symlinked folder is deleted" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "real/Pack");
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const real_path = try std.fmt.allocPrint(testing.allocator, "{s}/real/Pack", .{root});
    defer testing.allocator.free(real_path);
    const link_path = try std.fmt.allocPrint(testing.allocator, "{s}/link-pack", .{root});
    defer testing.allocator.free(link_path);
    try tmp.dir.symLink(io, real_path, "link-pack", .{ .is_directory = true });

    const real_folder = try FolderId.of(io, real_path);
    const job = try Job.create(gpa, "beamster/LinkTest", link_path, false);
    job.folder = real_folder;
    job.phase = .cancelled;

    lock();
    const saved = jobs;
    jobs = .empty;
    try jobs.append(gpa, job);
    unlock();
    defer {
        lock();
        for (jobs.items) |j| j.destroy();
        jobs.deinit(gpa);
        jobs = saved;
        unlock();
    }

    // Delete both the symlink and target directory so FolderId.of(io, j.dest) can no longer match `real_folder`.
    try tmp.dir.deleteFile(io, "link-pack");
    try tmp.dir.deleteTree(io, "real/Pack");

    lock();
    job.phase = .downloading;
    unlock();
    try testing.expect(hasActiveJobFor(io, &real_folder));
    var gate_buf: [256]u8 = undefined;
    try testing.expect(loadGate(io, &gate_buf, &real_folder) != null);

    lock();
    job.phase = .cancelled;
    unlock();
    forgetFinishedJobFor(io, &real_folder);
    lock();
    const remaining = jobs.items.len;
    unlock();
    try testing.expectEqual(@as(usize, 0), remaining);
}
