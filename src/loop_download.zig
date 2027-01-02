//! Per-model official loop adapter download & update manager (`POST /v1/models/loop/download`,
//! `POST /v1/models/loop/check`).
//!
//! Downloads official `sliderforthewin` loop adapters from Hugging Face into `<model_dir>/.loop-download-tmp/`,
//! verifies every file's manifest schema, geometry, safetensors framing, and SHA-256 checksums, writes
//! `.sushi-loop-meta.json`, then atomically installs (or rollback-safe swaps on update) into `<model_dir>/loop/`.
//! Never writes into the read-only Hugging Face Hub cache, never accepts arbitrary filesystem paths, respects
//! `pack_update_check` / `--no-update-check` for automatic upstream checks, and cleans up `.loop-download-tmp`
//! on any failure while leaving any existing `<model_dir>/loop` untouched.
const std = @import("std");
const build_options = @import("build_options");
const arch_flags = @import("arch/flags.zig");
const download_progress = @import("download_progress.zig");
const FolderId = @import("folder_identity.zig").FolderId;
const hf_pull = @import("hf_pull.zig");
const http = @import("http.zig");
const http_conn = @import("http_conn.zig");
const io_util = @import("io_util.zig");
const log = @import("log.zig");
const loop_spec = @import("loop_spec.zig");
const loop_catalog = @import("loop_catalog.zig");
const model_discovery = @import("model_discovery.zig");
const model_registry_mod = @import("model_registry.zig");
const model_settings = @import("model_settings.zig");
const pack_update = @import("pack_update.zig");
const server_state = @import("server_state.zig");
const expectError = @import("test_expect.zig").expectError;

const Allocator = std.mem.Allocator;
const ModelRegistry = model_registry_mod.ModelRegistry;

const gpa = std.heap.smp_allocator;

/// Daily TTL for automatic Tier 2 upstream manifest checks (matches `pack_update` cadence).
const upstream_ttl_ms: i64 = 24 * 60 * 60 * 1000;
const max_remote_manifest_bytes: usize = 256 * 1024;

extern "c" fn waitid(idtype: c_uint, id: c_uint, infop: *std.c.siginfo_t, options: c_int) c_int;

const Job = struct {
    allocator: Allocator,
    model_id: []u8,
    model_path: []u8,
    folder: FolderId,
    entry: *const loop_spec.CatalogEntry,
    is_update: bool = false,
    state: loop_spec.DownloadState = .downloading,
    completed_bytes: u64 = 0,
    current_file: []const u8 = "",
    error_msg: []u8 = &.{},
    cancel: std.atomic.Value(bool) = .init(false),
    pid: ?std.posix.pid_t = null,
    /// True until the detached worker thread finishes its final lock release.
    running: bool = true,

    fn create(
        allocator: Allocator,
        model_id: []const u8,
        model_path: []const u8,
        folder: FolderId,
        entry: *const loop_spec.CatalogEntry,
        is_update: bool,
    ) !*Job {
        const job = try allocator.create(Job);
        job.* = .{
            .allocator = allocator,
            .model_id = &.{},
            .model_path = &.{},
            .folder = folder,
            .entry = entry,
            .is_update = is_update,
        };
        errdefer job.destroy();
        job.model_id = try allocator.dupe(u8, model_id);
        job.model_path = try allocator.dupe(u8, model_path);
        return job;
    }

    fn destroy(self: *Job) void {
        const a = self.allocator;
        a.free(self.model_id);
        a.free(self.model_path);
        a.free(self.error_msg);
        a.destroy(self);
    }

    fn setError(self: *Job, text: []const u8) void {
        const copy = self.allocator.dupe(u8, text) catch return;
        self.allocator.free(self.error_msg);
        self.error_msg = copy;
    }

    fn isActive(self: *const Job) bool {
        return self.state == .downloading or self.state == .verifying;
    }
};

const UpstreamCacheEntry = struct {
    checked_at_ms: i64 = 0,
    checking: bool = false,
    check_gen: u64 = 0,
    last_ok: bool = false,
    has_remote: bool = false,
    fingerprint: [64]u8 = @splat(0),
    version_buf: [64]u8 = @splat(0),
    version_len: u8 = 0,
    revision_buf: [64]u8 = @splat(0),
    revision_len: u8 = 0,

    fn version(self: *const UpstreamCacheEntry) []const u8 {
        return self.version_buf[0..self.version_len];
    }

    fn setRemote(self: *UpstreamCacheEntry, fp: [64]u8, ver: []const u8, rev: ?[]const u8) void {
        self.has_remote = true;
        self.fingerprint = fp;
        const vn = @min(self.version_buf.len, ver.len);
        @memcpy(self.version_buf[0..vn], ver[0..vn]);
        self.version_len = @intCast(vn);
        if (rev) |r| {
            const rn = @min(self.revision_buf.len, r.len);
            @memcpy(self.revision_buf[0..rn], r[0..rn]);
            self.revision_len = @intCast(rn);
        } else {
            self.revision_len = 0;
        }
    }
};

const ProbeCacheEntry = struct {
    folder: FolderId = .unset,
    catalog_idx: usize = 0,
    dir_mtime: i96 = 0,
    idx_mtime: i96 = 0,
    idx_size: u64 = 0,
    sig_mtime: i96 = 0,
    sig_size: u64 = 0,
    matched: bool = false,
};

var mu: std.c.pthread_mutex_t = .{};
var jobs: std.ArrayList(*Job) = .empty;
const catalog_slots: usize = loop_catalog.max_catalog;
var upstream_cache: [catalog_slots]UpstreamCacheEntry = @splat(.{});
var manifest_pids: [catalog_slots]?std.posix.pid_t = @splat(null);
var manifest_cancels: [catalog_slots]std.atomic.Value(bool) = blk: {
    var arr: [catalog_slots]std.atomic.Value(bool) = undefined;
    for (&arr) |*c| c.* = .init(false);
    break :blk arr;
};
var probe_cache: std.ArrayList(ProbeCacheEntry) = .empty;
var test_weight_probe_override: ?bool = null;
var stopping = false;
var registry_users: u32 = 0;
var hf_header_seq = std.atomic.Value(u32).init(0);

fn lock() void {
    _ = std.c.pthread_mutex_lock(&mu);
}

fn unlock() void {
    _ = std.c.pthread_mutex_unlock(&mu);
}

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

/// Server boot hook: allows loop adapter downloads and upstream checks to run.
pub fn start() void {
    lock();
    defer unlock();
    stopping = false;
    for (&manifest_cancels) |*c| c.store(false, .monotonic);
}

/// Server shutdown hook: signals any active loop download or manifest-check curl process to terminate and blocks new ones.
pub fn stop() void {
    lock();
    defer unlock();
    stopping = true;
    for (jobs.items) |j| {
        j.cancel.store(true, .monotonic);
        if (j.pid) |pid| _ = std.c.kill(pid, .TERM);
    }
    for (&manifest_pids, &manifest_cancels) |pid_opt, *c| {
        c.store(true, .monotonic);
        if (pid_opt) |pid| _ = std.c.kill(pid, .TERM);
    }
}

/// True iff any loop adapter download/update worker is actively running (fail-closed fallback when `FolderId.of` fails).
pub fn hasAnyActiveJob() bool {
    lock();
    defer unlock();
    for (jobs.items) |j| {
        if (j.isActive() or j.running) return true;
    }
    return false;
}

/// Whether a loop download worker is currently reading the registry; waited on by `server.stopServing`.
pub fn registryBusy() bool {
    lock();
    defer unlock();
    return registry_users > 0;
}

/// True iff a loop adapter download/update worker is actively running for `folder`.
pub fn hasActiveJobFor(io: std.Io, folder: *const FolderId) bool {
    lock();
    defer unlock();
    for (jobs.items) |j| {
        if (!j.isActive() and !j.running) continue;
        if (j.folder.eql(folder)) return true;
        const jf = FolderId.of(io, j.model_path) catch continue;
        if (jf.eql(folder)) return true;
    }
    return false;
}

/// Drop any completed/failed loop download record for a deleted model folder.
pub fn forgetFinishedJobFor(io: std.Io, folder: *const FolderId) void {
    lock();
    defer unlock();
    var i: usize = 0;
    while (i < jobs.items.len) {
        const j = jobs.items[i];
        if (!j.isActive() and !j.running) {
            const jf = FolderId.of(io, j.model_path) catch null;
            if (j.folder.eql(folder) or (jf != null and jf.?.eql(folder))) {
                _ = jobs.orderedRemove(i);
                j.destroy();
                continue;
            }
        }
        i += 1;
    }
}

/// Endpoint base URL for loop adapter downloads: `SUSHI_HF_ENDPOINT`, else `HF_ENDPOINT`, else `https://huggingface.co`.
pub fn endpoint() []const u8 {
    if (std.c.getenv("SUSHI_HF_ENDPOINT")) |e| {
        const trimmed = std.mem.trimEnd(u8, std.mem.span(e), "/");
        if (trimmed.len > 0) return trimmed;
    }
    if (std.c.getenv("HF_ENDPOINT")) |e| {
        const trimmed = std.mem.trimEnd(u8, std.mem.span(e), "/");
        if (trimmed.len > 0) return trimmed;
    }
    return hf_pull.default_endpoint;
}

fn pathStartsWithDir(path: []const u8, root: []const u8) bool {
    const p = std.mem.trimEnd(u8, path, "/");
    const r = std.mem.trimEnd(u8, root, "/");
    if (p.len == 0 or r.len == 0) return false;
    if (p.len < r.len or !std.mem.startsWith(u8, p, r)) return false;
    return p.len == r.len or p[r.len] == '/';
}

/// Resolves relative or symlinked directory paths (e.g. `sushi serve ./model` or macOS `/var` -> `/private/var`)
/// to their canonical absolute path; falls back to `path` if the directory cannot be opened.
fn canonicalizeDirInto(io: std.Io, path: []const u8, buf: *[std.fs.max_path_bytes]u8) []const u8 {
    if (path.len == 0) return path;
    var d = std.Io.Dir.cwd().openDir(io, path, .{}) catch return path;
    defer d.close(io);
    const n = d.realPath(io, buf) catch return path;
    return buf[0..n];
}

fn hasHfSnapshotSegment(path: []const u8) bool {
    if (std.mem.indexOf(u8, path, "/models--")) |m_idx| {
        if (std.mem.indexOf(u8, path[m_idx + "/models--".len ..], "/snapshots/") != null) return true;
    }
    return false;
}

/// True iff `model_path` lives inside the read-only Hugging Face Hub cache layout
/// (either under `hf_cache_dir`, or matching `<hub>/models--<repo>/snapshots/<rev>`).
pub fn isPathInHfCache(io: std.Io, model_path: []const u8, hf_cache_dir: ?[]const u8) bool {
    if (model_path.len == 0) return false;
    // Detect HF Hub cache snapshot paths even when HF_HUB_CACHE is overridden or unset.
    if (hasHfSnapshotSegment(model_path)) return true;
    var m_buf: [std.fs.max_path_bytes]u8 = undefined;
    const mp = canonicalizeDirInto(io, model_path, &m_buf);
    if (hasHfSnapshotSegment(mp)) return true;
    const root = hf_cache_dir orelse return false;
    if (pathStartsWithDir(model_path, root) or pathStartsWithDir(mp, root)) return true;
    var r_buf: [std.fs.max_path_bytes]u8 = undefined;
    const rp = canonicalizeDirInto(io, root, &r_buf);
    return pathStartsWithDir(mp, rp);
}

/// Returns `"hf_cache"` when `model_path` is in the read-only Hugging Face Hub cache, else `null`.
pub fn blockedReason(allocator: Allocator, io: std.Io, model_path: []const u8, from_hf_cache: bool) ?[]const u8 {
    if (from_hf_cache) return "hf_cache";
    const hf_dir = model_discovery.hfHubCacheRoot(allocator) catch null;
    defer if (hf_dir) |d| allocator.free(d);
    if (isPathInHfCache(io, model_path, hf_dir)) return "hf_cache";
    return null;
}

// ── Tier 1 + Tier 2 Upstream Version Resolution ─────────────────────────

pub const LatestInfo = struct {
    fingerprint: [64]u8,
    version_buf: [64]u8 = @splat(0),
    version_len: u8 = 0,
    from_remote: bool = false,

    pub fn version(self: *const LatestInfo) []const u8 {
        return self.version_buf[0..self.version_len];
    }

    fn init(fp: [64]u8, ver: []const u8, from_remote: bool) LatestInfo {
        var out: LatestInfo = .{ .fingerprint = fp, .from_remote = from_remote };
        const n = @min(out.version_buf.len, ver.len);
        @memcpy(out.version_buf[0..n], ver[0..n]);
        out.version_len = @intCast(n);
        return out;
    }
};

const RemoteManifest = struct {
    identity: loop_spec.ManifestIdentity,
    revision: ?[]u8 = null,

    fn deinit(self: *RemoteManifest, allocator: Allocator) void {
        if (self.revision) |r| allocator.free(r);
        self.* = undefined;
    }
};

/// Fetches ONLY the lightweight `< 2 KB` remote manifest JSON + `X-Repo-Commit` header from Hugging Face.
/// Retries anonymously once if an expired/invalid HF token receives HTTP 401 on a public loop adapter repo.
fn fetchRemoteManifest(allocator: Allocator, io: std.Io, catalog_idx: usize, entry: *const loop_spec.CatalogEntry) !RemoteManifest {
    var auth = HfAuth.initProcess(allocator, io) catch return error.FetchFailed;
    defer auth.deinit(allocator, io);

    const url = try hf_pull.hfUrl(allocator, endpoint(), "/{s}/raw/main/{s}", .{ entry.repo, entry.manifest_remote_path });
    defer allocator.free(url);

    var first_status: ?u16 = null;
    return fetchRemoteManifestOnce(allocator, io, catalog_idx, url, entry, auth, &first_status) catch |err| {
        if (err == error.ShuttingDown or auth.arg == null or first_status != 401) return err;
        var retry_status: ?u16 = null;
        return fetchRemoteManifestOnce(allocator, io, catalog_idx, url, entry, .{}, &retry_status);
    };
}

fn fetchRemoteManifestOnce(
    allocator: Allocator,
    io: std.Io,
    catalog_idx: usize,
    url: []const u8,
    entry: *const loop_spec.CatalogEntry,
    auth: HfAuth,
    status_out: *?u16,
) !RemoteManifest {
    const tmp_dir = tmpDir();
    var body_tmp = try createUniqueTempFile(allocator, io, tmp_dir, "sushi-loop-chk", ".json");
    body_tmp.file.close(io);
    defer {
        std.Io.Dir.cwd().deleteFile(io, body_tmp.path) catch {};
        allocator.free(body_tmp.path);
    }
    var hdr_tmp = try createUniqueTempFile(allocator, io, tmp_dir, "sushi-loop-chk", ".hdr");
    hdr_tmp.file.close(io);
    defer {
        std.Io.Dir.cwd().deleteFile(io, hdr_tmp.path) catch {};
        allocator.free(hdr_tmp.path);
    }
    var status_tmp = try createUniqueTempFile(allocator, io, tmp_dir, "sushi-loop-chk-st", ".txt");
    var status_open = true;
    defer {
        if (status_open) status_tmp.file.close(io);
        std.Io.Dir.cwd().deleteFile(io, status_tmp.path) catch {};
        allocator.free(status_tmp.path);
    }

    // Omit `-f` so HTTP/2 401/404 responses still report their status cleanly via `-w "%{http_code}"` / `-D`.
    var argv = std.ArrayList([]const u8).empty;
    defer argv.deinit(allocator);
    try argv.appendSlice(allocator, &.{
        "curl",         "-g",
        "-sL",          "--connect-timeout",
        "3",            "--max-time",
        "8",            "--max-filesize",
        "262144",       "-D",
        hdr_tmp.path,   "-w",
        "%{http_code}", "-o",
        body_tmp.path,
    });
    if (auth.arg) |hdr| try argv.appendSlice(allocator, &.{ "-H", hdr });
    try argv.append(allocator, url);

    {
        lock();
        defer unlock();
        if (stopping) return error.ShuttingDown;
        manifest_cancels[catalog_idx].store(false, .monotonic);
    }
    var child = std.process.spawn(io, .{
        .argv = argv.items,
        .stdin = .ignore,
        .stdout = .{ .file = status_tmp.file },
        .stderr = .ignore,
    }) catch return error.FetchFailed;
    status_tmp.file.close(io);
    status_open = false;
    const pid = child.id.?;
    const stop_now = blk: {
        lock();
        defer unlock();
        if (stopping) break :blk true;
        manifest_pids[catalog_idx] = pid;
        break :blk false;
    };
    if (stop_now) {
        child.kill(io);
        return error.ShuttingDown;
    }
    waitExitedUnreaped(pid, &manifest_cancels[catalog_idx]);
    {
        lock();
        defer unlock();
        manifest_pids[catalog_idx] = null;
    }
    const term = child.wait(io) catch return error.FetchFailed;

    var status_buf: [64]u8 = undefined;
    const status_raw = readFileHead(io, status_tmp.path, &status_buf);
    const hdrs = std.Io.Dir.cwd().readFileAlloc(io, hdr_tmp.path, allocator, .limited(64 * 1024)) catch "";
    defer if (hdrs.len > 0) allocator.free(hdrs);
    const http_status = resolveHttpStatus(status_raw, hdrs);
    status_out.* = http_status;

    switch (term) {
        .exited => |code| if (code != 0) return error.FetchFailed,
        else => return error.FetchFailed,
    }
    if (http_status != 200) return error.FetchFailed;

    const raw = std.Io.Dir.cwd().readFileAlloc(io, body_tmp.path, allocator, .limited(max_remote_manifest_bytes)) catch return error.FetchFailed;
    defer allocator.free(raw);

    var id = loop_spec.manifestIdentityFromJson(allocator, entry.format, raw, null, null, entry) orelse return error.InvalidManifest;
    const rev: ?[]u8 = if (loop_spec.parseRepoCommitHeader(hdrs)) |r| try allocator.dupe(u8, r) else null;
    errdefer if (rev) |r| allocator.free(r);

    // If the remote manifest has a brand-new fingerprint and only fell back to a generic short hash,
    // keep the short revision/fingerprint label cleanly.
    if (id.version_len == 0) id.setVersion(id.fingerprint[0..8]);
    return .{ .identity = id, .revision = rev };
}

/// Executes one upstream manifest fetch for `idx`. Caller MUST have already claimed `upstream_cache[idx].checking = true`.
fn checkOneUpstreamBody(io: std.Io, idx: usize) bool {
    const cat = loop_catalog.officialCatalog();
    if (idx >= cat.len) return false;
    const entry = &cat[idx];
    var remote = fetchRemoteManifest(gpa, io, idx, entry) catch null;
    defer if (remote) |*r| r.deinit(gpa);
    const now = io_util.nowMsMonotonic(io);
    const ok = remote != null;
    lock();
    defer unlock();
    upstream_cache[idx].checking = false;
    upstream_cache[idx].checked_at_ms = now;
    upstream_cache[idx].check_gen += 1;
    upstream_cache[idx].last_ok = ok;
    if (remote) |r| {
        upstream_cache[idx].setRemote(r.identity.fingerprint, r.identity.version(), r.revision);
    }
    return ok;
}

fn checkOneUpstreamThread(io: std.Io, idx: usize) void {
    _ = checkOneUpstreamBody(io, idx);
}

/// Runs an explicit synchronous upstream check for `idx`, coordinating with `stopping` and any
/// in-flight background/concurrent check so duplicate `curl`s are never spawned and `checking` never races.
fn checkOneUpstreamSync(io: std.Io, idx: usize) error{ShuttingDown}!bool {
    if (idx >= loop_catalog.officialCatalog().len) return false;
    lock();
    if (stopping) {
        unlock();
        return error.ShuttingDown;
    }
    if (!upstream_cache[idx].checking) {
        upstream_cache[idx].checking = true;
        unlock();
        return checkOneUpstreamBody(io, idx);
    }
    const start_gen = upstream_cache[idx].check_gen;
    unlock();

    while (true) {
        var ts = std.c.timespec{ .sec = 0, .nsec = 20_000_000 };
        _ = std.c.nanosleep(&ts, null);
        lock();
        const done = !upstream_cache[idx].checking or upstream_cache[idx].check_gen != start_gen;
        const is_stopping = stopping;
        const ok = upstream_cache[idx].last_ok;
        unlock();
        if (done) return ok;
        if (is_stopping) return error.ShuttingDown;
    }
}

fn spawnUpstreamCheckLocked(io: std.Io, idx: usize) void {
    if (idx >= loop_catalog.officialCatalog().len) return;
    if (stopping or upstream_cache[idx].checking) return;
    upstream_cache[idx].checking = true;
    const t = std.Thread.spawn(.{}, checkOneUpstreamThread, .{ io, idx }) catch {
        upstream_cache[idx].checking = false;
        return;
    };
    t.detach();
}

/// Triggers a background Tier 2 upstream manifest refresh for every official catalog entry.
/// Called when the user explicitly clicks "Check again" on Downloads or via `POST /v1/models/loop/check`.
pub fn refreshUpstreamAll(io: std.Io) void {
    lock();
    defer unlock();
    for (0..loop_catalog.officialCatalog().len) |idx| {
        spawnUpstreamCheckLocked(io, idx);
    }
}

/// Retry failed automatic upstream checks after 5 minutes instead of suppressing them for 24 hours.
const upstream_fail_ttl_ms: i64 = 5 * 60 * 1000;

fn upstreamStale(c: *const UpstreamCacheEntry, now: i64) bool {
    const ttl = if (c.last_ok) upstream_ttl_ms else upstream_fail_ttl_ms;
    return c.checked_at_ms == 0 or (now - c.checked_at_ms) >= ttl;
}

/// Resolves the latest known version/fingerprint for `entry` using Tier 1 (built-in catalog floor)
/// overlaid by any cached Tier 2 live HF result. When `allow_auto_refresh` is true AND
/// `pack_update.autoChecksOn()` is enabled (neither `--no-update-check` nor `pack_update_check: false`),
/// triggers a non-blocking daily background fetch if the cache entry is missing or stale.
pub fn latestFor(io: std.Io, entry: *const loop_spec.CatalogEntry, allow_auto_refresh: bool) LatestInfo {
    const idx = loop_catalog.catalogIndexOf(entry) orelse return LatestInfo.init(entry.fingerprint, entry.version, false);
    const now = io_util.nowMsMonotonic(io);
    const auto_on = allow_auto_refresh and pack_update.autoChecksOn();

    lock();
    defer unlock();
    const c = &upstream_cache[idx];
    if (auto_on and !c.checking) {
        if (upstreamStale(c, now)) spawnUpstreamCheckLocked(io, idx);
    }
    if (c.has_remote) return LatestInfo.init(c.fingerprint, c.version(), true);
    return LatestInfo.init(entry.fingerprint, entry.version, false);
}

// ── Job Status & LoopProps Population ───────────────────────────────────

pub const Status = struct {
    state: loop_spec.DownloadState = .idle,
    bytes_done: u64 = 0,
    error_msg: ?[]u8 = null,

    pub fn deinit(self: *Status, allocator: Allocator) void {
        if (self.error_msg) |m| allocator.free(m);
        self.* = .{};
    }
};

fn partialSize(io: std.Io, model_path: []const u8, local_rel: []const u8) u64 {
    if (model_path.len == 0 or local_rel.len == 0) return 0;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const p = std.fmt.bufPrint(&buf, "{s}/{s}/{s}.part", .{
        std.mem.trimEnd(u8, model_path, "/"),
        loop_spec.staged_subdir,
        local_rel,
    }) catch return 0;
    return (std.Io.Dir.cwd().statFile(io, p, .{}) catch return 0).size;
}

fn findJobLocked(io: std.Io, model_path: []const u8) ?*Job {
    const fid: ?FolderId = FolderId.of(io, model_path) catch null;
    for (jobs.items) |j| {
        if (std.mem.eql(u8, j.model_path, model_path)) return j;
        if (fid) |f| if (j.folder.eql(&f)) return j;
    }
    return null;
}

/// Returns the current loop adapter download/update status for `model_path`.
/// Active downloads/verifications are always reported (including during an update when `baked_available`
/// is already true). A completed install clears any earlier error once `baked_available` (or up-to-date
/// fingerprint for updates) holds.
pub fn statusFor(allocator: Allocator, io: std.Io, model_path: []const u8, baked_available: bool, up_to_date: bool) Status {
    if (model_path.len == 0) return .{};
    var state: loop_spec.DownloadState = .idle;
    var completed: u64 = 0;
    var cur_file: []const u8 = "";
    var err_copy: ?[]u8 = null;
    {
        lock();
        defer unlock();
        const j = findJobLocked(io, model_path) orelse return .{};
        state = j.state;
        completed = j.completed_bytes;
        cur_file = j.current_file;
        if (j.state == .failed) {
            const cleared = if (j.is_update) up_to_date else baked_available;
            if (cleared) {
                state = .idle;
            } else if (j.error_msg.len > 0) {
                err_copy = allocator.dupe(u8, j.error_msg) catch null;
            }
        }
    }
    const bytes_done: u64 = switch (state) {
        .downloading => completed + partialSize(io, model_path, cur_file),
        .verifying => completed,
        .idle, .failed => 0,
    };
    return .{
        .state = state,
        .bytes_done = bytes_done,
        .error_msg = err_copy,
    };
}

const ProbeSig = struct { dir_mtime: i96, idx_mtime: i96, idx_size: u64, mtime: i96, size: u64 };

fn weightProbeSignature(allocator: Allocator, io: std.Io, model_path: []const u8, probe: loop_spec.WeightProbe) ProbeSig {
    var dir = if (std.fs.path.isAbsolute(model_path))
        std.Io.Dir.openDirAbsolute(io, model_path, .{}) catch return .{ .dir_mtime = 0, .idx_mtime = 0, .idx_size = 0, .mtime = 0, .size = 0 }
    else
        std.Io.Dir.cwd().openDir(io, model_path, .{}) catch return .{ .dir_mtime = 0, .idx_mtime = 0, .idx_size = 0, .mtime = 0, .size = 0 };
    defer dir.close(io);
    const dir_mtime: i96 = if (dir.stat(io)) |ds| ds.mtime.nanoseconds else |_| 0;
    if (probe.fast_shard) |shard| {
        if (dir.statFile(io, shard, .{})) |st| return .{ .dir_mtime = dir_mtime, .idx_mtime = 0, .idx_size = 0, .mtime = st.mtime.nanoseconds, .size = st.size } else |_| {}
    }
    if (dir.statFile(io, "model.safetensors.index.json", .{})) |idx_st| {
        if (loop_spec.findShardInIndex(allocator, io, dir, probe.tensor_name)) |shard| {
            defer allocator.free(shard);
            if (dir.statFile(io, shard, .{})) |st| {
                return .{
                    .dir_mtime = dir_mtime,
                    .idx_mtime = idx_st.mtime.nanoseconds,
                    .idx_size = idx_st.size,
                    .mtime = st.mtime.nanoseconds,
                    .size = st.size,
                };
            } else |_| {}
        }
        return .{ .dir_mtime = dir_mtime, .idx_mtime = idx_st.mtime.nanoseconds, .idx_size = idx_st.size, .mtime = 0, .size = 0 };
    } else |_| {}
    if (dir.statFile(io, "model.safetensors", .{})) |st| return .{ .dir_mtime = dir_mtime, .idx_mtime = 0, .idx_size = 0, .mtime = st.mtime.nanoseconds, .size = st.size } else |_| {}
    return .{ .dir_mtime = dir_mtime, .idx_mtime = 0, .idx_size = 0, .mtime = 0, .size = 0 };
}

fn matchesWeightProbeCached(
    allocator: Allocator,
    io: std.Io,
    model_path: []const u8,
    catalog_idx: usize,
    probe: loop_spec.WeightProbe,
) bool {
    if (comptime build_options.test_seams) {
        if (test_weight_probe_override) |v| return v;
    }
    const fid = FolderId.of(io, model_path) catch null;
    const sig = weightProbeSignature(allocator, io, model_path, probe);
    if (fid) |f| {
        lock();
        defer unlock();
        for (probe_cache.items) |entry| {
            if (entry.catalog_idx == catalog_idx and entry.folder.eql(&f) and
                entry.dir_mtime == sig.dir_mtime and
                entry.idx_mtime == sig.idx_mtime and entry.idx_size == sig.idx_size and
                entry.sig_mtime == sig.mtime and entry.sig_size == sig.size)
            {
                return entry.matched;
            }
        }
    }
    const matched = loop_spec.matchesWeightProbe(allocator, io, model_path, probe);
    if (fid) |f| {
        lock();
        defer unlock();
        for (probe_cache.items) |*entry| {
            if (entry.catalog_idx == catalog_idx and entry.folder.eql(&f)) {
                entry.dir_mtime = sig.dir_mtime;
                entry.idx_mtime = sig.idx_mtime;
                entry.idx_size = sig.idx_size;
                entry.sig_mtime = sig.mtime;
                entry.sig_size = sig.size;
                entry.matched = matched;
                return matched;
            }
        }
        if (probe_cache.items.len >= 256) _ = probe_cache.orderedRemove(0);
        probe_cache.append(gpa, .{
            .folder = f,
            .catalog_idx = catalog_idx,
            .dir_mtime = sig.dir_mtime,
            .idx_mtime = sig.idx_mtime,
            .idx_size = sig.idx_size,
            .sig_mtime = sig.mtime,
            .sig_size = sig.size,
            .matched = matched,
        }) catch {};
    }
    return matched;
}

/// Resolves the matching official loop adapter catalog entry for `model_path`, enforcing any
/// checkpoint `weight_probe` declared on the catalog entry (cached per folder identity + shard stat).
fn catalogEntryForPath(
    allocator: Allocator,
    io: std.Io,
    model_type: []const u8,
    num_hidden_layers: u32,
    hidden_size: u32,
    model_path: []const u8,
) ?*const loop_spec.CatalogEntry {
    for (loop_catalog.officialCatalog(), 0..) |*entry, idx| {
        if (!entry.matchesModelType(model_type) or
            entry.num_hidden_layers != num_hidden_layers or
            entry.hidden_size != hidden_size) continue;
        if (entry.weight_probe) |wp| {
            if (!matchesWeightProbeCached(allocator, io, model_path, idx, wp)) continue;
        }
        return entry;
    }
    return null;
}

/// Populates `download_*`, version fingerprint, and `update_available` fields on `lp` when `lp.supported` is true.
/// Uses `allocator` only for short-lived scratch I/O (freed before return); `lp` owns all inline buffers by value.
pub fn populateLoopProps(
    allocator: Allocator,
    io: std.Io,
    lp: *loop_spec.LoopProps,
    model_type: []const u8,
    num_hidden_layers: u32,
    hidden_size: u32,
    model_path: []const u8,
    from_hf_cache: bool,
) void {
    if (!lp.supported) return;
    var canon_buf: [std.fs.max_path_bytes]u8 = undefined;
    const canon_path = canonicalizeDirInto(io, model_path, &canon_buf);
    const cat_entry = catalogEntryForPath(allocator, io, model_type, num_hidden_layers, hidden_size, canon_path);
    var latest_opt: ?LatestInfo = null;
    if (cat_entry) |entry| {
        lp.download_repo = entry.repo;
        lp.download_bytes = entry.approx_bytes;
        const latest = latestFor(io, entry, true);
        latest_opt = latest;
        lp.latest_version.set(latest.version());
        lp.latest_fingerprint.set(&latest.fingerprint);
    } else {
        lp.download_repo = null;
        lp.download_bytes = 0;
        lp.latest_version.clear();
        lp.latest_fingerprint.clear();
    }
    lp.download_blocked_reason = blockedReason(allocator, io, canon_path, from_hf_cache);

    var up_to_date = false;
    if (lp.baked_available) {
        if (loop_spec.readInstalledInfo(allocator, io, canon_path, cat_entry)) |inst| {
            lp.installed_version.set(inst.version());
            lp.installed_fingerprint.set(&inst.fingerprint);
            if (latest_opt) |latest| {
                const same = std.ascii.eqlIgnoreCase(&inst.fingerprint, &latest.fingerprint);
                lp.update_available = !same;
                up_to_date = same;
            } else {
                lp.update_available = false;
                up_to_date = true;
            }
        } else {
            lp.installed_version.clear();
            lp.installed_fingerprint.clear();
            lp.update_available = false;
            up_to_date = false;
        }
    } else {
        lp.installed_version.clear();
        lp.installed_fingerprint.clear();
        lp.update_available = false;
    }

    var st = statusFor(allocator, io, canon_path, lp.baked_available, up_to_date);
    defer st.deinit(allocator);
    lp.download_state = st.state;
    lp.download_bytes_done = st.bytes_done;
    if (st.error_msg) |msg| lp.download_error.set(msg) else lp.download_error.clear();
}

// ── Background Download Worker ──────────────────────────────────────────

const HfAuth = struct {
    arg: ?[]u8 = null,

    fn initProcess(allocator: Allocator, io: std.Io) !HfAuth {
        const tmp_dir = tmpDir();
        const token = (try pack_update.resolveHfToken(allocator, io, pack_update.HfEnv.fromProcess())) orelse return .{};
        defer allocator.free(token);
        const line = try std.fmt.allocPrint(allocator, "Authorization: Bearer {s}\n", .{token});
        defer allocator.free(line);
        var rand_bytes: [8]u8 = undefined;
        io.random(&rand_bytes);
        const nonce = std.mem.readInt(u64, &rand_bytes, .little);
        const arg = try std.fmt.allocPrint(allocator, "@{s}/sushi-loop-hf-{d}-{x:0>16}-{d}.hdr", .{
            tmp_dir, std.c.getpid(), nonce, hf_header_seq.fetchAdd(1, .monotonic),
        });
        errdefer allocator.free(arg);
        const file = try std.Io.Dir.cwd().createFile(io, arg[1..], .{ .exclusive = true, .permissions = .fromMode(0o600) });
        defer file.close(io);
        errdefer std.Io.Dir.cwd().deleteFile(io, arg[1..]) catch {};
        try file.writeStreamingAll(io, line);
        return .{ .arg = arg };
    }

    fn deinit(self: *HfAuth, allocator: Allocator, io: std.Io) void {
        const arg = self.arg orelse return;
        std.Io.Dir.cwd().deleteFile(io, arg[1..]) catch {};
        allocator.free(arg);
        self.arg = null;
    }
};

fn waitExitedUnreaped(pid: std.posix.pid_t, stop_flag: *const std.atomic.Value(bool)) void {
    const P_PID = 1;
    const WEXITED = 0x04;
    const WNOWAIT = 0x20;
    const WNOHANG = 0x01;
    var info: std.c.siginfo_t = undefined;
    while (true) {
        if (stop_flag.load(.monotonic)) _ = std.c.kill(pid, .TERM);
        info = std.mem.zeroes(std.c.siginfo_t);
        if (waitid(P_PID, @intCast(pid), &info, WEXITED | WNOWAIT | WNOHANG) != 0) {
            if (std.c._errno().* != @backingInt(std.c.E.INTR)) return;
        } else if (info.pid == pid) return;
        var ts = std.c.timespec{ .sec = 0, .nsec = 50_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }
}

const DownloadedFile = struct {
    size: u64,
    repo_commit: ?[]u8 = null,
};

const max_http_headers_bytes: usize = 1024 * 1024;
const max_curl_err_bytes: usize = 256;

fn tmpDir() []const u8 {
    if (std.c.getenv("TMPDIR")) |t| {
        const trimmed = std.mem.trimEnd(u8, std.mem.span(t), "/");
        if (trimmed.len > 0) return trimmed;
    }
    return "/tmp";
}

const TempFile = struct {
    path: []u8,
    file: std.Io.File,
};

fn createUniqueTempFile(
    allocator: Allocator,
    io: std.Io,
    dir: []const u8,
    prefix: []const u8,
    ext: []const u8,
) !TempFile {
    var rand_bytes: [8]u8 = undefined;
    io.random(&rand_bytes);
    const nonce = std.mem.readInt(u64, &rand_bytes, .little);
    const seq = hf_header_seq.fetchAdd(1, .monotonic);
    const path = try std.fmt.allocPrint(allocator, "{s}/{s}-{d}-{x:0>16}-{d}{s}", .{
        dir, prefix, std.c.getpid(), nonce, seq, ext,
    });
    errdefer allocator.free(path);
    const file = try std.Io.Dir.cwd().createFile(io, path, .{ .exclusive = true, .permissions = .fromMode(0o600) });
    return .{ .path = path, .file = file };
}

const FailDetail = struct {
    buf: [160]u8 = undefined,
    len: usize = 0,

    fn set(self: *FailDetail, comptime fmt: []const u8, args: anytype) void {
        var tmp: [512]u8 = undefined;
        const s = std.fmt.bufPrint(&tmp, fmt, args) catch {
            self.len = 0;
            return;
        };
        const n = @min(self.buf.len, s.len);
        @memcpy(self.buf[0..n], s[0..n]);
        self.len = n;
    }

    fn slice(self: *const FailDetail) []const u8 {
        return self.buf[0..self.len];
    }
};

/// Normalizes untrusted curl stderr bytes to single-line printable ASCII (`0x20..0x7e`) so
/// truncation can never split multi-byte UTF-8 or inject C0/C1 control sequences into logs or JSON.
fn sanitizeErrSnippet(raw: []const u8, out: []u8) []const u8 {
    var n: usize = 0;
    var last_space = false;
    for (raw) |c| {
        if (n >= out.len) break;
        if (c <= 0x20 or c >= 0x7f) {
            if (!last_space and n > 0) {
                out[n] = ' ';
                n += 1;
                last_space = true;
            }
            continue;
        }
        out[n] = c;
        n += 1;
        last_space = false;
    }
    return std.mem.trimEnd(u8, out[0..n], " ");
}

fn readFileHead(io: std.Io, path: []const u8, buf: []u8) []const u8 {
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return "";
    defer f.close(io);
    const n = f.readPositionalAll(io, buf, 0) catch return "";
    return buf[0..n];
}

fn parseHttpCode3(s: []const u8) ?u16 {
    if (s.len != 3) return null;
    if (!std.ascii.isDigit(s[0]) or !std.ascii.isDigit(s[1]) or !std.ascii.isDigit(s[2])) return null;
    const code: u16 = @as(u16, s[0] - '0') * 100 + @as(u16, s[1] - '0') * 10 + @as(u16, s[2] - '0');
    return if (code >= 100 and code <= 599) code else null;
}

/// Returns the final HTTP status code from a curl `-D` header dump (handles redirect chains), or null.
fn parseLastHttpStatus(hdrs: []const u8) ?u16 {
    var last: ?u16 = null;
    var lines = std.mem.splitScalar(u8, hdrs, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, " \t\r");
        if (!std.ascii.startsWithIgnoreCase(line, "HTTP/")) continue;
        const sp = std.mem.indexOfScalar(u8, line, ' ') orelse continue;
        const rest = std.mem.trimStart(u8, line[sp + 1 ..], " \t");
        if (rest.len < 3) continue;
        if (rest.len > 3 and rest[3] != ' ' and rest[3] != '\t') continue;
        if (parseHttpCode3(rest[0..3])) |code| {
            const reason = std.mem.trim(u8, rest[3..], " \t");
            if (code == 200 and (std.ascii.eqlIgnoreCase(reason, "Connection established") or
                std.ascii.eqlIgnoreCase(reason, "Tunnel established"))) continue;
            last = code;
        }
    }
    return last;
}

/// Parses curl's `-w "%{http_code}"` stdout token, returning null on empty/invalid/`000`.
fn parseCurlStatus(raw: []const u8) ?u16 {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    return parseHttpCode3(t);
}

fn resolveHttpStatus(curl_code_raw: []const u8, hdrs: []const u8) ?u16 {
    return parseCurlStatus(curl_code_raw) orelse parseLastHttpStatus(hdrs);
}

fn setHttpFailDetail(detail: ?*FailDetail, status: u16) void {
    if (detail) |d| {
        if (status == 401 or status == 403) {
            d.set("HTTP {d}; check HF_TOKEN", .{status});
        } else {
            d.set("HTTP {d}", .{status});
        }
    }
}

fn downloadOneFile(
    allocator: Allocator,
    io: std.Io,
    job: *Job,
    staged_dir: []const u8,
    url: []const u8,
    dest_path: []const u8,
    capture_commit: bool,
    allow_not_found: bool,
    anon_fallback: *bool,
    detail: ?*FailDetail,
) !DownloadedFile {
    var auth = if (!anon_fallback.*) HfAuth.initProcess(allocator, io) catch |err| {
        if (detail) |d| d.set("HF auth: {s}", .{@errorName(err)});
        return error.DownloadFailed;
    } else HfAuth{};
    defer auth.deinit(allocator, io);

    var first_status: ?u16 = null;
    if (downloadOneAttempt(allocator, io, job, staged_dir, url, dest_path, capture_commit, allow_not_found, auth, &first_status, detail)) |dl| {
        return dl;
    } else |err| {
        if (err == error.Cancelled or auth.arg == null or first_status != 401) return err;
        // Expired/invalid HF token returned HTTP 401: retry anonymously once for public loop repos.
        var retry_status: ?u16 = null;
        if (detail) |d| d.len = 0;
        if (downloadOneAttempt(allocator, io, job, staged_dir, url, dest_path, capture_commit, allow_not_found, .{}, &retry_status, detail)) |dl| {
            anon_fallback.* = true;
            log.warn("[loop-download] {s}: Hugging Face token rejected (HTTP 401); retrying anonymously — run `hf auth login` or unset HF_TOKEN\n", .{job.model_id});
            return dl;
        } else |retry_err| {
            if (retry_err == error.Cancelled) return error.Cancelled;
            if (allow_not_found and retry_err == error.NotFound) {
                anon_fallback.* = true;
                return error.NotFound;
            }
            if (retry_status == 401 or retry_status == 403 or retry_status == 404) {
                if (detail) |d| d.set("HTTP 401: Hugging Face token rejected or expired; run `hf auth login` or check HF_TOKEN", .{});
                return error.DownloadFailed;
            }
            return retry_err;
        }
    }
}

fn downloadOneAttempt(
    allocator: Allocator,
    io: std.Io,
    job: *Job,
    staged_dir: []const u8,
    url: []const u8,
    dest_path: []const u8,
    capture_commit: bool,
    allow_not_found: bool,
    auth: HfAuth,
    status_out: *?u16,
    detail: ?*FailDetail,
) !DownloadedFile {
    var retry = hf_pull.CurlRetry{};
    while (true) {
        return downloadOneTransfer(allocator, io, job, staged_dir, url, dest_path, capture_commit, allow_not_found, auth, status_out, detail, &retry) catch |err| switch (err) {
            error.RetryTransfer => continue,
            else => return err,
        };
    }
}

fn downloadOneTransfer(
    allocator: Allocator,
    io: std.Io,
    job: *Job,
    staged_dir: []const u8,
    url: []const u8,
    dest_path: []const u8,
    capture_commit: bool,
    allow_not_found: bool,
    auth: HfAuth,
    status_out: *?u16,
    detail: ?*FailDetail,
    retry: *hf_pull.CurlRetry,
) !DownloadedFile {
    status_out.* = null;
    const part_path = try std.fmt.allocPrint(allocator, "{s}.part", .{dest_path});
    defer allocator.free(part_path);
    errdefer std.Io.Dir.cwd().deleteFile(io, part_path) catch {};

    // Stage curl's transient status/stderr/header files inside the private `.loop-download-tmp`
    // directory rather than shared `/tmp` so broken `$TMPDIR` or PID reuse can never break downloads.
    var status_tmp = createUniqueTempFile(allocator, io, staged_dir, ".curl-st", ".txt") catch |err| {
        if (detail) |d| d.set("create status temp file: {s}", .{@errorName(err)});
        return error.DownloadFailed;
    };
    var status_open = true;
    defer {
        if (status_open) status_tmp.file.close(io);
        std.Io.Dir.cwd().deleteFile(io, status_tmp.path) catch {};
        allocator.free(status_tmp.path);
    }

    var err_tmp = createUniqueTempFile(allocator, io, staged_dir, ".curl-err", ".txt") catch |err| {
        if (detail) |d| d.set("create stderr temp file: {s}", .{@errorName(err)});
        return error.DownloadFailed;
    };
    var err_open = true;
    defer {
        if (err_open) err_tmp.file.close(io);
        std.Io.Dir.cwd().deleteFile(io, err_tmp.path) catch {};
        allocator.free(err_tmp.path);
    }

    var hdr_path: ?[]u8 = null;
    defer if (hdr_path) |hp| {
        std.Io.Dir.cwd().deleteFile(io, hp) catch {};
        allocator.free(hp);
    };
    if (capture_commit or allow_not_found or auth.arg != null) {
        var hdr_tmp = createUniqueTempFile(allocator, io, staged_dir, ".curl-hdr", ".hdr") catch |err| {
            if (detail) |d| d.set("create header temp file: {s}", .{@errorName(err)});
            return error.DownloadFailed;
        };
        hdr_tmp.file.close(io);
        hdr_path = hdr_tmp.path;
    }

    // Omit `-f`: on HTTP/2 404, `-f` aborts the stream mid-flight with CURLE_RECV_ERROR (56) and
    // forces reliance on `-D` header flushing.
    var argv = std.ArrayList([]const u8).empty;
    defer argv.deinit(allocator);
    try argv.appendSlice(allocator, &.{
        "curl",         "-g",
        "-L",           "--connect-timeout",
        "5",            "--speed-limit",
        "1024",         "--speed-time",
        "60",           "--create-dirs",
        "-sS",          "-w",
        "%{http_code}",
    });
    if (hdr_path) |hp| try argv.appendSlice(allocator, &.{ "-D", hp });
    if (auth.arg) |hdr| try argv.appendSlice(allocator, &.{ "-H", hdr });
    try argv.appendSlice(allocator, &.{ "-o", part_path, url });

    var child = std.process.spawn(io, .{
        .argv = argv.items,
        .stdin = .ignore,
        .stdout = .{ .file = status_tmp.file },
        .stderr = .{ .file = err_tmp.file },
    }) catch |err| {
        if (detail) |d| d.set("spawn curl: {s}", .{@errorName(err)});
        return error.DownloadFailed;
    };
    status_tmp.file.close(io);
    status_open = false;
    err_tmp.file.close(io);
    err_open = false;

    const pid = child.id.?;
    const already_cancelled = blk: {
        lock();
        defer unlock();
        if (job.cancel.load(.monotonic)) break :blk true;
        job.pid = pid;
        break :blk false;
    };
    if (already_cancelled) {
        child.kill(io);
        return error.Cancelled;
    }
    waitExitedUnreaped(pid, &job.cancel);
    {
        lock();
        defer unlock();
        job.pid = null;
    }
    const term = child.wait(io) catch |err| {
        if (detail) |d| d.set("wait curl: {s}", .{@errorName(err)});
        return error.DownloadFailed;
    };
    if (job.cancel.load(.monotonic)) return error.Cancelled;

    var status_buf: [64]u8 = undefined;
    const status_raw = readFileHead(io, status_tmp.path, &status_buf);
    var hdrs_owned: ?[]u8 = null;
    defer if (hdrs_owned) |h| allocator.free(h);
    const readHdrs = struct {
        fn get(alloc: Allocator, io_in: std.Io, hp_opt: ?[]u8, slot: *?[]u8) []const u8 {
            if (slot.*) |h| return h;
            const hp = hp_opt orelse return "";
            const h = std.Io.Dir.cwd().readFileAlloc(io_in, hp, alloc, .limited(max_http_headers_bytes)) catch return "";
            slot.* = h;
            return h;
        }
    }.get;

    const http_status = parseCurlStatus(status_raw) orelse
        parseLastHttpStatus(readHdrs(allocator, io, hdr_path, &hdrs_owned));
    if (term == .exited and retry.again(io, term.exited, http_status, &job.cancel)) return error.RetryTransfer;
    if (job.cancel.load(.monotonic)) return error.Cancelled;
    status_out.* = http_status;

    switch (term) {
        .exited => |code| {
            if (code != 0) {
                if (http_status) |st_code| {
                    if (allow_not_found and st_code == 404) return error.NotFound;
                    // On non-zero curl exit, only 4xx/5xx is an HTTP error; 1xx/2xx/3xx (e.g.
                    // truncated 200 transfer or 302 redirect whose target failed to connect)
                    // must surface the curl exit code and stderr instead.
                    if (st_code >= 400) {
                        setHttpFailDetail(detail, st_code);
                        return error.DownloadFailed;
                    }
                }
                if (detail) |d| {
                    var err_buf: [max_curl_err_bytes]u8 = undefined;
                    var clean_buf: [96]u8 = undefined;
                    const err_raw = readFileHead(io, err_tmp.path, &err_buf);
                    const cleaned = sanitizeErrSnippet(err_raw, &clean_buf);
                    if (cleaned.len > 0) {
                        d.set("curl exit {d}: {s}", .{ code, cleaned });
                    } else {
                        d.set("curl exit {d}", .{code});
                    }
                }
                return error.DownloadFailed;
            }
            const st_code = http_status orelse {
                if (detail) |d| d.set("missing HTTP status", .{});
                return error.DownloadFailed;
            };
            if (allow_not_found and st_code == 404) return error.NotFound;
            if (st_code != 200) {
                setHttpFailDetail(detail, st_code);
                return error.DownloadFailed;
            }
        },
        else => {
            if (detail) |d| d.set("curl terminated by signal", .{});
            return error.DownloadFailed;
        },
    }
    if (job.cancel.load(.monotonic)) return error.Cancelled;

    const st = std.Io.Dir.cwd().statFile(io, part_path, .{}) catch |err| {
        if (detail) |d| d.set("stat downloaded file: {s}", .{@errorName(err)});
        return error.DownloadFailed;
    };
    std.Io.Dir.renameAbsolute(part_path, dest_path, io) catch |err| {
        if (detail) |d| d.set("rename downloaded file: {s}", .{@errorName(err)});
        return error.DownloadFailed;
    };

    var commit: ?[]u8 = null;
    if (capture_commit) {
        const hdrs = readHdrs(allocator, io, hdr_path, &hdrs_owned);
        if (loop_spec.parseRepoCommitHeader(hdrs)) |c| {
            commit = allocator.dupe(u8, c) catch null;
        }
    }
    return .{ .size = st.size, .repo_commit = commit };
}

fn failJob(job: *Job, message: []const u8) void {
    lock();
    defer unlock();
    job.setError(message);
}

fn readStagedIdentity(allocator: Allocator, io: std.Io, staged_dir: []const u8, entry: *const loop_spec.CatalogEntry) ?loop_spec.ManifestIdentity {
    var dir = std.Io.Dir.openDirAbsolute(io, staged_dir, .{}) catch return null;
    defer dir.close(io);
    const fname = switch (entry.format) {
        .single_bundle => "loop_adapter_mlx.json",
        .split_bundle => "loop.json",
    };
    const raw = dir.readFileAlloc(io, fname, allocator, .limited(1 << 20)) catch return null;
    defer allocator.free(raw);
    return loop_spec.manifestIdentityFromJson(allocator, entry.format, raw, null, null, entry);
}

fn workerRun(io: std.Io, job: *Job) void {
    var installed = false;
    // A retry can destroy the job and reuse its staging directory as soon as we publish completion.
    defer {
        lock();
        defer unlock();
        job.current_file = "";
        job.pid = null;
        job.state = if (installed) .idle else .failed;
        job.running = false;
    }

    const model_dir = std.mem.trimEnd(u8, job.model_path, "/");
    const staged_dir = std.fmt.allocPrint(gpa, "{s}/{s}", .{ model_dir, loop_spec.staged_subdir }) catch {
        failJob(job, "out of memory preparing loop adapter download");
        return;
    };
    defer gpa.free(staged_dir);

    // Clean any leftover staging directory from an earlier interrupted attempt.
    loop_spec.removeStagedDir(io, job.model_path);
    io_util.makeDirPath(io, staged_dir) catch {
        failJob(job, "could not create staging directory inside the model folder (check folder permissions)");
        return;
    };

    defer if (!installed) loop_spec.removeStagedDir(io, job.model_path);

    var revision: ?[]u8 = null;
    defer if (revision) |r| gpa.free(r);

    const base = endpoint();
    var anon_fallback = false;
    for (job.entry.files) |f| {
        if (job.cancel.load(.monotonic)) {
            failJob(job, "loop adapter download was cancelled");
            return;
        }
        {
            lock();
            job.current_file = f.local_path;
            unlock();
        }
        const url = hf_pull.hfUrl(gpa, base, "/{s}/resolve/main/{s}", .{ job.entry.repo, f.remote_path }) catch {
            failJob(job, "out of memory formatting download URL");
            return;
        };
        defer gpa.free(url);
        const dest_path = std.fmt.allocPrint(gpa, "{s}/{s}", .{ staged_dir, f.local_path }) catch {
            failJob(job, "out of memory formatting destination path");
            return;
        };
        defer gpa.free(dest_path);

        const capture_commit = revision == null and std.mem.eql(u8, f.remote_path, job.entry.manifest_remote_path);
        var fail_detail: FailDetail = .{};
        const dl = downloadOneFile(gpa, io, job, staged_dir, url, dest_path, capture_commit, f.optional, &anon_fallback, &fail_detail) catch |err| {
            if (err == error.NotFound and f.optional) {
                log.debug("[loop-download] {s}: optional file {s} absent (HTTP 404), skipping\n", .{ job.model_id, f.remote_path });
                lock();
                job.current_file = "";
                unlock();
                continue;
            }
            if (err == error.Cancelled) {
                failJob(job, "loop adapter download was cancelled");
            } else {
                var msg_buf: [320]u8 = undefined;
                const reason = fail_detail.slice();
                const msg = if (reason.len > 0)
                    std.fmt.bufPrint(&msg_buf, "failed to download {s} from {s} ({s})", .{ f.remote_path, job.entry.repo, reason }) catch "download failed"
                else
                    std.fmt.bufPrint(&msg_buf, "failed to download {s} from {s} ({s}; check network or HF_TOKEN)", .{ f.remote_path, job.entry.repo, @errorName(err) }) catch "download failed";
                log.warn("[loop-download] {s}: {s}\n", .{ job.model_id, msg });
                failJob(job, msg);
            }
            return;
        };
        if (dl.repo_commit) |rc| {
            if (revision) |old| gpa.free(old);
            revision = rc;
        }
        lock();
        job.completed_bytes += dl.size;
        job.current_file = "";
        unlock();
    }

    {
        lock();
        job.state = .verifying;
        job.current_file = "";
        unlock();
    }

    loop_spec.verifyStagedDir(gpa, io, staged_dir, job.entry) catch |err| {
        const msg = loop_spec.describeVerifyError(err);
        log.warn("[loop-download] {s}: verification failed ({s}): {s}\n", .{ job.model_id, @errorName(err), msg });
        failJob(job, msg);
        return;
    };

    const identity = readStagedIdentity(gpa, io, staged_dir, job.entry);
    if (identity) |id| {
        loop_spec.writeLoopMeta(
            gpa,
            io,
            staged_dir,
            job.entry.repo,
            revision,
            &id.fingerprint,
            id.version(),
            io_util.nowSecs(io),
        ) catch |err| {
            log.warn("[loop-download] {s}: could not write {s}: {s}\n", .{ job.model_id, loop_spec.meta_filename, @errorName(err) });
        };
    }

    loop_catalog.installStagedDir(io, job.model_path, job.is_update) catch |err| {
        var msg_buf: [192]u8 = undefined;
        const msg = std.fmt.bufPrint(&msg_buf, "failed to install loop adapter into /loop ({s})", .{@errorName(err)}) catch "failed to install loop adapter";
        log.warn("[loop-download] {s}: {s}\n", .{ job.model_id, msg });
        failJob(job, msg);
        return;
    };
    installed = true;

    // Update the in-memory upstream cache with the verified manifest we just pulled so `update_available` clears immediately.
    if (identity) |id| if (loop_catalog.catalogIndexOf(job.entry)) |idx| {
        const now = io_util.nowMsMonotonic(io);
        lock();
        upstream_cache[idx].checked_at_ms = now;
        upstream_cache[idx].last_ok = true;
        upstream_cache[idx].setRemote(id.fingerprint, id.version(), revision);
        unlock();
    };

    if (RegistryUse.begin()) |use| {
        defer use.end();
        if (use.registry) |reg| {
            var entry_opt: ?*model_registry_mod.LoadedModel = null;
            {
                reg.mutex.lockUncancelable(reg.io);
                defer reg.mutex.unlock(reg.io);
                entry_opt = reg.peekByPathLocked(&job.folder);
            }
            if (entry_opt) |entry| reg.forgetLoadFailure(entry);
        }
    }

    log.info("[loop-download] {s}: {s} {s} into {s}/{s}\n", .{
        job.model_id,
        if (job.is_update) "updated" else "installed",
        job.entry.repo,
        model_dir,
        loop_spec.baked_subdir,
    });
}

pub const StartOutcome = enum { started, already_installed, already_downloading };

/// Starts a background download (or rollback-safe update when `is_update == true`) of `entry` into `<model_path>/loop/`.
pub fn startDownload(
    io: std.Io,
    model_id: []const u8,
    model_path: []const u8,
    entry: *const loop_spec.CatalogEntry,
    is_update: bool,
) !StartOutcome {
    var canon_buf: [std.fs.max_path_bytes]u8 = undefined;
    const canon_path = canonicalizeDirInto(io, model_path, &canon_buf);
    const folder = try FolderId.of(io, canon_path);
    const already_baked = !is_update and loop_catalog.hasBakedAdapter(io, canon_path);

    const job = try reserveDownloadJob(io, model_id, canon_path, folder, entry, is_update, already_baked) orelse {
        return if (already_baked) .already_installed else .already_downloading;
    };
    spawnReservedJob(io, job) catch |err| {
        dropReservedJob(job);
        return err;
    };
    return .started;
}

fn reserveDownloadJob(
    _: std.Io,
    model_id: []const u8,
    canon_path: []const u8,
    folder: FolderId,
    entry: *const loop_spec.CatalogEntry,
    is_update: bool,
    already_baked: bool,
) !?*Job {
    const new_job = if (already_baked) null else try Job.create(gpa, model_id, canon_path, folder, entry, is_update);
    errdefer if (new_job) |j| j.destroy();

    lock();
    defer unlock();
    if (stopping) return error.ShuttingDown;

    var i: usize = 0;
    while (i < jobs.items.len) {
        const j = jobs.items[i];
        if (std.mem.eql(u8, j.model_path, canon_path) or j.folder.eql(&folder)) {
            if (j.isActive() or j.running) {
                if (new_job) |nj| nj.destroy();
                return null;
            }
            _ = jobs.orderedRemove(i);
            j.destroy();
        } else i += 1;
    }

    if (already_baked) return null;
    const job = new_job.?;
    try jobs.append(gpa, job);
    return job;
}

fn spawnReservedJob(io: std.Io, job: *Job) !void {
    const t = try std.Thread.spawn(.{}, workerRun, .{ io, job });
    t.detach();
}

fn dropReservedJob(job: *Job) void {
    lock();
    defer unlock();
    for (jobs.items, 0..) |j, i| {
        if (j == job) {
            _ = jobs.orderedRemove(i);
            break;
        }
    }
    job.destroy();
}

// ── HTTP Routes: POST /v1/models/loop/download & POST /v1/models/loop/check ──

const DownloadRequest = struct {
    model: []const u8,
    update: bool = false,
};

fn parseDownloadRequest(arena: Allocator, body: []const u8) ?DownloadRequest {
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, body, .{}) catch return null;
    if (parsed != .object) return null;
    var model_id: ?[]const u8 = null;
    var update = false;
    var it = parsed.object.iterator();
    while (it.next()) |kv| {
        const k = kv.key_ptr.*;
        const v = kv.value_ptr.*;
        if (std.mem.eql(u8, k, "model")) {
            if (v != .string or v.string.len == 0) return null;
            model_id = v.string;
        } else if (std.mem.eql(u8, k, "update")) {
            if (v != .bool) return null;
            update = v.bool;
        } else {
            return null;
        }
    }
    return .{ .model = model_id orelse return null, .update = update };
}

fn parseCheckModelId(arena: Allocator, body: []const u8) error{InvalidRequest}!?[]const u8 {
    const trimmed = std.mem.trim(u8, body, " \t\r\n");
    if (trimmed.len == 0) return null;
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, trimmed, .{}) catch return error.InvalidRequest;
    if (parsed != .object) return error.InvalidRequest;
    if (parsed.object.count() == 0) return null;
    if (parsed.object.count() != 1) return error.InvalidRequest;
    const mv = parsed.object.get("model") orelse return error.InvalidRequest;
    if (mv == .null) return null;
    if (mv != .string or mv.string.len == 0) return error.InvalidRequest;
    return mv.string;
}

/// Starts a loop adapter download only if `entry` is still listed in `registry`, not mid-delete,
/// still resolves to the same canonical `FolderId`, and is not blocked (e.g. symlinked into HF cache).
/// Disk I/O (`canonicalizeDirInto`, `hasBakedAdapter`, `blockedReason`) and `Thread.spawn` run
/// outside `registry.mutex` and `loop_download.mu`; only the final listing + folder-identity check
/// and job reservation hold `registry.mutex -> loop_download.mu`.
fn startDownloadIfListed(
    io: std.Io,
    registry: *ModelRegistry,
    entry: *model_registry_mod.LoadedModel,
    model_id: []const u8,
    model_path: []const u8,
    cat_entry: *const loop_spec.CatalogEntry,
    is_update: bool,
) !StartOutcome {
    var canon_buf: [std.fs.max_path_bytes]u8 = undefined;
    const canon_path = canonicalizeDirInto(io, model_path, &canon_buf);
    const folder = try FolderId.of(io, canon_path);
    if (blockedReason(gpa, io, canon_path, false)) |reason| {
        return if (std.mem.eql(u8, reason, "hf_cache")) error.HfCacheReadOnly else error.DownloadBlocked;
    }
    const already_baked = !is_update and loop_catalog.hasBakedAdapter(io, canon_path);

    const job: ?*Job = blk: {
        registry.mutex.lockUncancelable(io);
        defer registry.mutex.unlock(io);
        if (!registry.listsLocked(entry) or entry.deleting) return error.UnknownModelId;
        if (entry.from_hf_cache) return error.HfCacheReadOnly;
        const cur_folder = entry.folderNow(io) catch return error.ModelPathChanged;
        if (!cur_folder.eql(&folder)) return error.ModelPathChanged;
        break :blk try reserveDownloadJob(io, model_id, canon_path, folder, cat_entry, is_update, already_baked);
    };
    const reserved = job orelse return if (already_baked) .already_installed else .already_downloading;
    spawnReservedJob(io, reserved) catch |err| {
        dropReservedJob(reserved);
        return err;
    };
    return .started;
}

const ResolvedModel = struct {
    entry: *model_registry_mod.LoadedModel,
    path: []const u8,
    arch: []const u8,
    from_hf_cache: bool,
    supported: bool,
    num_layers: u32,
    hidden_size: u32,
};

fn resolveModelForLoop(arena: Allocator, io: std.Io, registry: *ModelRegistry, model_id: []const u8) !ResolvedModel {
    const entry = try registry.resolveEntry(model_id);
    var model_path: []const u8 = "";
    var arch_hint: []const u8 = "";
    var from_hf_cache = false;
    var ready_supported = false;
    var is_ready = false;
    var ready_layers: u32 = 0;
    var ready_hidden: u32 = 0;
    {
        registry.mutex.lockUncancelable(io);
        defer registry.mutex.unlock(io);
        if (!registry.listsLocked(entry) or entry.deleting) return error.UnknownModelId;
        model_path = try arena.dupe(u8, entry.path);
        arch_hint = try arena.dupe(u8, entry.archHint());
        from_hf_cache = entry.from_hf_cache;
        if (entry.state == .ready and entry.config != null) {
            const c = entry.config.?;
            is_ready = true;
            arch_hint = try arena.dupe(u8, c.model_type);
            ready_supported = arch_flags.supportsLoop(c);
            ready_layers = @intCast(c.num_hidden_layers);
            ready_hidden = @intCast(c.hidden_size);
        }
    }

    // `/v1/settings` saves under the registry's own path; a symlinked folder canonicalizes to another key.
    const raw_path = model_path;
    var canon_buf: [std.fs.max_path_bytes]u8 = undefined;
    const canon_path = canonicalizeDirInto(io, model_path, &canon_buf);
    if (!std.mem.eql(u8, canon_path, model_path)) {
        model_path = try arena.dupe(u8, canon_path);
    }

    var supported = ready_supported;
    var effective_arch = arch_hint;
    var num_layers = ready_layers;
    var hidden_size = ready_hidden;
    if (!is_ready) {
        const sm = model_discovery.readStubMeta(io, arena, model_path);
        effective_arch = if (arch_hint.len > 0) arch_hint else try arena.dupe(u8, sm.modelType());
        var spath_buf: [std.fs.max_path_bytes]u8 = undefined;
        const spath = registry.settings_path orelse model_settings.defaultPath(&spath_buf);
        var sfile = model_settings.load(arena, io, spath);
        defer sfile.deinit();
        const probe = model_discovery.stubProbeConfig(effective_arch, &sm, savedOverride(&sfile, raw_path, model_path));
        supported = arch_flags.supportsLoop(&probe);
        num_layers = sm.num_hidden_layers;
        hidden_size = sm.hidden_size;
    }
    return .{
        .entry = entry,
        .path = model_path,
        .arch = effective_arch,
        .from_hf_cache = from_hf_cache,
        .supported = supported,
        .num_layers = num_layers,
        .hidden_size = hidden_size,
    };
}

/// A model's saved settings: under the path the registry knows it by (the key `/v1/settings` saves under), else under
/// its canonical path, so a symlinked model folder keeps its `*_cooler: false` opt-out.
fn savedOverride(sfile: *const model_settings.Settings, raw_path: []const u8, canon_path: []const u8) model_settings.Override {
    const o = sfile.lookup(raw_path);
    if (!o.isEmpty() or std.mem.eql(u8, raw_path, canon_path)) return o;
    return sfile.lookup(canon_path);
}

/// `POST /v1/models/loop/download {"model":"<id>"[, "update":true]}`: starts an atomic, SHA-256-verified
/// download or rollback-safe update of the official loop adapter for a registered Cooler-eligible model.
pub fn handleDownload(allocator: Allocator, stream: *http_conn.Conn, body: []const u8) !void {
    const registry = server_state.shared().global_registry orelse {
        return http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", http.not_ready_message, 503);
    };
    if (download_progress.startRefused(http_conn.peerIsLoopback(stream), server_state.shared().g_api_key != null or server_state.shared().g_admin_key != null)) {
        return http_conn.sendErrorResponse(allocator, stream, "403 Forbidden", "invalid_request_error", "A download from another machine needs the server started with --api-key or --admin-key", 403);
    }

    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const req = parseDownloadRequest(arena, body) orelse
        return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Send {\"model\":\"<id>\"}", 400);

    const rm = resolveModelForLoop(arena, stream.io, registry, req.model) catch
        return http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404);

    if (!rm.supported) {
        return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "This model does not support looped reasoning (requires a Cooler-eligible pack)", 400);
    }

    const cat_entry = catalogEntryForPath(arena, stream.io, rm.arch, rm.num_layers, rm.hidden_size, rm.path) orelse {
        return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "No official loop adapter is available for this model checkpoint", 400);
    };

    if (blockedReason(arena, stream.io, rm.path, rm.from_hf_cache)) |reason| {
        if (std.mem.eql(u8, reason, "hf_cache")) {
            return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "hf_cache_read_only", "This model lives in the read-only Hugging Face Hub cache; copy or pull it into your models folder to install a loop adapter", 400);
        }
        return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "download_blocked", "Loop adapter installation is blocked for this model folder", 400);
    }

    const baked = loop_catalog.hasBakedAdapter(stream.io, rm.path);
    var is_update = false;
    if (baked) {
        const latest = latestFor(stream.io, cat_entry, false);
        const update_avail = if (loop_spec.readInstalledInfo(arena, stream.io, rm.path, cat_entry)) |inst|
            !std.ascii.eqlIgnoreCase(&inst.fingerprint, &latest.fingerprint)
        else
            false;
        if (req.update or update_avail) {
            is_update = true;
        }
    }

    const outcome = startDownloadIfListed(stream.io, registry, rm.entry, req.model, rm.path, cat_entry, is_update) catch |err| switch (err) {
        error.UnknownModelId => return http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404),
        error.HfCacheReadOnly => return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "hf_cache_read_only", "This model lives in the read-only Hugging Face Hub cache; copy or pull it into your models folder to install a loop adapter", 400),
        error.DownloadBlocked => return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "download_blocked", "Loop adapter installation is blocked for this model folder", 400),
        error.ModelPathChanged => return http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "invalid_request_error", "Model folder changed while preparing the loop adapter download; please retry", 409),
        error.ShuttingDown => return http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", http.shutting_down_type, http.shutting_down_message, 503),
        else => return http_conn.sendErrorResponse(allocator, stream, "500 Internal Server Error", "internal_error", "Could not start loop adapter download", 500),
    };

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    switch (outcome) {
        .already_installed => {
            try std.json.Stringify.value(.{
                .ok = true,
                .already_installed = true,
                .up_to_date = true,
                .repo = cat_entry.repo,
                .bytes = cat_entry.approx_bytes,
            }, .{}, &out.writer);
            try http_conn.sendResponse(stream, "200 OK", "application/json", out.written());
        },
        .already_downloading => {
            var st = statusFor(arena, stream.io, rm.path, baked, false);
            defer st.deinit(arena);
            try std.json.Stringify.value(.{
                .ok = true,
                .started = false,
                .update = is_update,
                .state = @tagName(st.state),
                .repo = cat_entry.repo,
                .bytes = cat_entry.approx_bytes,
            }, .{}, &out.writer);
            try http_conn.sendResponse(stream, "200 OK", "application/json", out.written());
        },
        .started => {
            try std.json.Stringify.value(.{
                .ok = true,
                .started = true,
                .update = is_update,
                .state = "downloading",
                .repo = cat_entry.repo,
                .bytes = cat_entry.approx_bytes,
            }, .{}, &out.writer);
            try http_conn.sendResponse(stream, "202 Accepted", "application/json", out.written());
        },
    }
}

/// `POST /v1/models/loop/check` (empty body, `{}`, or `{"model":"<id>"}`): explicitly checks Hugging Face
/// for the latest loop adapter manifest(s), bypassing the 24h TTL cache.
pub fn handleCheck(allocator: Allocator, stream: *http_conn.Conn, body: []const u8) !void {
    const registry = server_state.shared().global_registry orelse {
        return http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", http.not_ready_message, 503);
    };
    if (download_progress.startRefused(http_conn.peerIsLoopback(stream), server_state.shared().g_api_key != null or server_state.shared().g_admin_key != null)) {
        return http_conn.sendErrorResponse(allocator, stream, "403 Forbidden", "invalid_request_error", "Checking for loop adapter updates from another machine needs the server started with --api-key or --admin-key", 403);
    }
    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const model_id = parseCheckModelId(arena, body) catch
        return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Send {} or {\"model\":\"<id>\"}", 400);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    if (model_id) |id| {
        const rm = resolveModelForLoop(arena, stream.io, registry, id) catch
            return http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404);
        const cat_entry = if (rm.supported) catalogEntryForPath(arena, stream.io, rm.arch, rm.num_layers, rm.hidden_size, rm.path) else null;
        if (cat_entry) |entry| {
            var checked_ok = false;
            if (loop_catalog.catalogIndexOf(entry)) |idx| {
                checked_ok = checkOneUpstreamSync(stream.io, idx) catch |err| switch (err) {
                    error.ShuttingDown => return http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", http.shutting_down_type, http.shutting_down_message, 503),
                };
            }
            const latest = latestFor(stream.io, entry, false);
            const baked = loop_catalog.hasBakedAdapter(stream.io, rm.path);
            const inst = if (baked) loop_spec.readInstalledInfo(arena, stream.io, rm.path, entry) else null;
            const update_available = if (inst) |in_info| !std.ascii.eqlIgnoreCase(&in_info.fingerprint, &latest.fingerprint) else false;
            try std.json.Stringify.value(.{
                .ok = true,
                .repo = entry.repo,
                .checked = checked_ok,
                .installed_version = if (inst) |*in_info| @as(?[]const u8, in_info.version()) else null,
                .latest_version = latest.version(),
                .latest_fingerprint = latest.fingerprint[0..],
                .update_available = update_available,
            }, .{}, &out.writer);
        } else {
            try std.json.Stringify.value(.{ .ok = true, .checked = false, .update_available = false }, .{}, &out.writer);
        }
        try http_conn.sendResponse(stream, "200 OK", "application/json", out.written());
        return;
    }

    {
        lock();
        const is_stopping = stopping;
        unlock();
        if (is_stopping) {
            return http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", http.shutting_down_type, http.shutting_down_message, 503);
        }
    }
    refreshUpstreamAll(stream.io);
    try std.json.Stringify.value(.{ .ok = true, .checking = true }, .{}, &out.writer);
    try http_conn.sendResponse(stream, "200 OK", "application/json", out.written());
}

/// Test-only helper: waits for all background loop download workers and upstream checks to settle and resets state.
pub fn resetForTest() void {
    if (comptime !build_options.test_seams) @compileError("test only");
    while (true) {
        lock();
        var any_running = false;
        for (jobs.items) |j| if (j.running) {
            any_running = true;
            break;
        };
        for (&upstream_cache) |*c| if (c.checking) {
            any_running = true;
            break;
        };
        if (!any_running) {
            for (jobs.items) |j| j.destroy();
            jobs.clearRetainingCapacity();
            probe_cache.clearRetainingCapacity();
            test_weight_probe_override = null;
            upstream_cache = @splat(.{});
            stopping = false;
            unlock();
            return;
        }
        unlock();
        var ts = std.c.timespec{ .sec = 0, .nsec = 10_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }
}

// ── Tests ────────────────────────────────────────────────────────────────

const testing = std.testing;

test "loop_download: detects read-only HF Hub cache paths and rejects non-cache model dirs" {
    const io = testing.io;
    try testing.expect(isPathInHfCache(io, "/Users/me/.cache/huggingface/hub/models--beamster--Qwen4/snapshots/abc123", null));
    try testing.expect(isPathInHfCache(io, "/custom/hf/hub/models--org--Model/snapshots/rev1", "/custom/hf/hub"));
    try testing.expect(isPathInHfCache(io, "/custom/hf/hub/some-subdir", "/custom/hf/hub"));
    try testing.expect(!isPathInHfCache(io, "/custom/hf/hub-other/model", "/custom/hf/hub"));
    try testing.expect(!isPathInHfCache(io, "/Users/me/.sushi/models/beamster/Qwen4-35B-A3B", "/Users/me/.cache/huggingface/hub"));
    try testing.expectEqualStrings("hf_cache", blockedReason(testing.allocator, io, "/Users/me/.sushi/models/any", true).?);
    try testing.expectEqualStrings("hf_cache", blockedReason(testing.allocator, io, "/tmp/x/models--org--m/snapshots/deadbeef", false).?);
    try testing.expect(blockedReason(testing.allocator, io, "/Users/me/.sushi/models/beamster/Qwen4-35B-A3B", false) == null);
}

test "loop_download: parseDownloadRequest accepts model + optional update and rejects extra fields" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const r1 = parseDownloadRequest(a, "{\"model\":\"Qwen4-35B-A3B\"}").?;
    try testing.expectEqualStrings("Qwen4-35B-A3B", r1.model);
    try testing.expect(!r1.update);
    const r2 = parseDownloadRequest(a, "{\"model\":\"Qwen4-35B-A3B\",\"update\":true}").?;
    try testing.expect(r2.update);
    try testing.expect(parseDownloadRequest(a, "{}") == null);
    try testing.expect(parseDownloadRequest(a, "{\"model\":\"\"}") == null);
    try testing.expect(parseDownloadRequest(a, "{\"model\":123}") == null);
    try testing.expect(parseDownloadRequest(a, "{\"model\":\"a\",\"update\":\"yes\"}") == null);
    try testing.expect(parseDownloadRequest(a, "{\"model\":\"a\",\"path\":\"/tmp\"}") == null);
    try testing.expect(parseDownloadRequest(a, "not json") == null);
}

test "loop_download: populateLoopProps fills catalog, hf_cache block, version fingerprints, and update_available for older /loop installs" {
    resetForTest();
    defer resetForTest();
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    // 1. Fresh model without /loop: download metadata + Tier 1 latest_version/fingerprint, update_available = false.
    var lp: loop_spec.LoopProps = .{ .supported = true, .baked_available = false };
    populateLoopProps(a, io, &lp, "qwen4_moe", 40, 2048, dir, false);
    try testing.expectEqualStrings("sliderforthewin/Looped-Qwen4-35B-A3B", lp.download_repo.?);
    try testing.expectEqual(@as(u64, 23_924_759), lp.download_bytes);
    try testing.expectEqualStrings("v1.0-t3", lp.latest_version.slice().?);
    try testing.expect(lp.latest_fingerprint.slice() != null and lp.latest_fingerprint.slice().?.len == 64);
    try testing.expect(lp.installed_version.slice() == null and lp.installed_fingerprint.slice() == null);
    try testing.expect(!lp.update_available);
    try testing.expect(lp.download_blocked_reason == null);
    try testing.expectEqual(loop_spec.DownloadState.idle, lp.download_state);

    // 2. Non-1017 DeepSeek-V4.1 checkpoint (e.g. 1214 or missing 1017 weight probe) must NOT receive the 1017 catalog entry.
    var ds_1214: loop_spec.LoopProps = .{ .supported = true, .baked_available = false };
    populateLoopProps(a, io, &ds_1214, "deepseek_v41", 40, 5120, dir, false);
    try testing.expect(ds_1214.download_repo == null);
    try testing.expectEqual(@as(u64, 0), ds_1214.download_bytes);
    try testing.expect(ds_1214.latest_version.slice() == null);
    try testing.expect(!ds_1214.update_available);

    // 2b. Matching 1017 DSv4.1 checkpoint with pre-existing manual /loop (r5a-000300) triggers update_available = true offline against Tier 1 v41-000060!
    test_weight_probe_override = true;
    defer test_weight_probe_override = null;
    try tmp.dir.createDirPath(io, "loop");
    try tmp.dir.writeFile(io, .{
        .sub_path = "loop/loop.json",
        .data =
        \\{"format":"sushi-dsv41-loop-v1","core":[24,36],"passes":3,"hidden":5120,
        \\"entry_sha256":"1111111111111111111111111111111111111111111111111111111111111111",
        \\"adapters":{"core":{"adapter_sha256":"2222222222222222222222222222222222222222222222222222222222222222"},
        \\"coda":{"adapter_sha256":"3333333333333333333333333333333333333333333333333333333333333333"}},
        \\"source":{"run":"r5a","step":300}}
        ,
    });
    var ds_old: loop_spec.LoopProps = .{ .supported = true, .baked_available = true };
    populateLoopProps(a, io, &ds_old, "deepseek_v41", 40, 5120, dir, false);
    try testing.expectEqualStrings("r5a-000300", ds_old.installed_version.slice().?);
    try testing.expectEqualStrings("v41-000060", ds_old.latest_version.slice().?);
    try testing.expect(ds_old.update_available);

    // Replacing /loop with official v41-000060 flips update_available -> false!
    try tmp.dir.writeFile(io, .{
        .sub_path = "loop/loop.json",
        .data =
        \\{"format":"sushi-dsv41-loop-v1","core":[24,36],"passes":3,"hidden":5120,
        \\"entry_sha256":"43b2cfce02f110b6c94ccb67b1bae4610973c45cc4c176c4ae0c6c627c8df251",
        \\"adapters":{"core":{"adapter_sha256":"c9e819bbc5da53267afc221b971edd38e34d9fa1f6a49cbbb48f27ea54c1facd"},
        \\"coda":{"adapter_sha256":"83e16cf07321d0af1a066a51c054f05f4cdd4d52ac6a8dcf9422a08eb7227cd2"}},
        \\"source":{"source":"v41_graft_train/ckpt/step-000060/loop","step":60}}
        ,
    });
    var ds_cur: loop_spec.LoopProps = .{ .supported = true, .baked_available = true };
    populateLoopProps(a, io, &ds_cur, "deepseek_v41", 40, 5120, dir, false);
    try testing.expectEqualStrings("v41-000060", ds_cur.installed_version.slice().?);
    try testing.expectEqualStrings("v41-000060", ds_cur.latest_version.slice().?);
    try testing.expect(!ds_cur.update_available);

    // 3. pack_update_check = false guarantees automatic Tier 2 upstream checks never fire.
    const saved_auto = pack_update.autoOn();
    defer pack_update.setAuto(saved_auto);
    pack_update.setAuto(false);
    const cat_ds = loop_catalog.catalogEntryFor("deepseek_v41", 40, 5120).?;
    const ds_idx = loop_catalog.catalogIndexOf(cat_ds).?;
    _ = latestFor(io, cat_ds, true);
    {
        lock();
        defer unlock();
        try testing.expect(!upstream_cache[ds_idx].checking);
        try testing.expectEqual(@as(i64, 0), upstream_cache[ds_idx].checked_at_ms);
    }

    // 4. Read-only HF cache marks download_blocked_reason = "hf_cache".
    var hf_lp: loop_spec.LoopProps = .{ .supported = true, .baked_available = false };
    populateLoopProps(a, io, &hf_lp, "qwen4_exp", 48, 2560, dir, true);
    try testing.expectEqualStrings("sliderforthewin/Looped-Qwen3.8-Flash-Next", hf_lp.download_repo.?);
    try testing.expectEqualStrings("hf_cache", hf_lp.download_blocked_reason.?);

    // 5. Unsupported model and wrong geometry leave download_repo = null.
    var unsup: loop_spec.LoopProps = .{ .supported = false };
    populateLoopProps(a, io, &unsup, "qwen4_moe", 40, 2048, dir, false);
    try testing.expect(unsup.download_repo == null);
    var cut: loop_spec.LoopProps = .{ .supported = true };
    populateLoopProps(a, io, &cut, "qwen4_moe", 4, 2048, dir, false);
    try testing.expect(cut.download_repo == null);
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "loop_download: end-to-end loopback download, SHA-256 failure cleanup, .sushi-loop-meta.json compatibility, and rollback-safe update" {
    const entry = loop_catalog.catalogEntryFor("qwen4_moe", 40, 2048) orelse return error.SkipZigTest;
    resetForTest();
    defer resetForTest();

    const a = testing.allocator;
    const io = testing.io;

    // Build two valid minimal safetensors payloads (v1 and v2) and one corrupt payload.
    const makeSt = struct {
        fn build(alloc: Allocator, body: []const u8) ![]u8 {
            const hdr = "{}";
            const buf = try alloc.alloc(u8, 8 + hdr.len + body.len);
            std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
            @memcpy(buf[8 .. 8 + hdr.len], hdr);
            @memcpy(buf[8 + hdr.len ..], body);
            return buf;
        }
        fn shaHex(data: []const u8) [64]u8 {
            var d: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(data, &d, .{});
            return std.fmt.bytesToHex(d, .lower);
        }
    };
    const st_v1 = try makeSt.build(a, "weights-v1-payload");
    defer a.free(st_v1);
    const st_v2 = try makeSt.build(a, "weights-v2-payload-newer");
    defer a.free(st_v2);
    const st_corrupt = try makeSt.build(a, "corrupt-bytes-mismatch");
    defer a.free(st_corrupt);
    const sha_v1 = makeSt.shaHex(st_v1);
    const sha_v2 = makeSt.shaHex(st_v2);

    const manifest_v1 = try std.fmt.allocPrint(a,
        \\{{"format":"mlx_serve_looped_qwen4_exp_v1","sha256":"{s}","num_passes":3,"core_start":12,"core_end":28,"hc_count":4,"hidden_size":2048,"mixer_layers":[15],"mixer_source":"core_exit","s_hat_mode":"rms_match","coda_lora_layers":0,"dtype":"bfloat16","tensor_count":1,"version":"v1-test"}}
    , .{&sha_v1});
    defer a.free(manifest_v1);
    const manifest_v2 = try std.fmt.allocPrint(a,
        \\{{"format":"mlx_serve_looped_qwen4_exp_v1","sha256":"{s}","num_passes":3,"core_start":12,"core_end":28,"hc_count":4,"hidden_size":2048,"mixer_layers":[15],"mixer_source":"core_exit","s_hat_mode":"rms_match","coda_lora_layers":0,"dtype":"bfloat16","tensor_count":1,"version":"v2-test"}}
    , .{&sha_v2});
    defer a.free(manifest_v2);

    const StubServer = struct {
        listener: std.Io.net.Server,
        io: std.Io,
        mode: std.atomic.Value(u8) = .init(0), // 0 = corrupt v1, 1 = valid v1, 2 = corrupt v2, 3 = valid v2
        stop_srv: std.atomic.Value(bool) = .init(false),
        m1: []const u8,
        m2: []const u8,
        s1: []const u8,
        s2: []const u8,
        sc: []const u8,

        fn serve(self: *@This()) void {
            while (!self.stop_srv.load(.acquire)) {
                var stream = self.listener.accept(self.io) catch break;
                defer stream.close(self.io);
                if (self.stop_srv.load(.acquire)) break;
                var req_buf: [2048]u8 = undefined;
                const n_raw = std.c.read(stream.socket.handle, &req_buf, req_buf.len);
                if (n_raw <= 0) continue;
                const req = req_buf[0..@intCast(n_raw)];
                const is_json = std.mem.indexOf(u8, req, "loop_adapter_mlx.json") != null;
                const mode = self.mode.load(.acquire);
                const payload: []const u8 = if (is_json)
                    (if (mode <= 1) self.m1 else self.m2)
                else switch (mode) {
                    0, 2 => self.sc,
                    1 => self.s1,
                    else => self.s2,
                };
                const commit = if (mode <= 1) "1111111122222222333333334444444455555555" else "aaaaaaaa22222222333333334444444455555555";
                var hbuf: [512]u8 = undefined;
                const hdr = std.fmt.bufPrint(&hbuf, "HTTP/1.1 200 OK\r\nContent-Length: {d}\r\nX-Repo-Commit: {s}\r\nConnection: close\r\n\r\n", .{ payload.len, commit }) catch continue;
                var wbuf: [2048]u8 = undefined;
                var writer = stream.writer(self.io, &wbuf);
                writer.interface.writeAll(hdr) catch continue;
                writer.interface.writeAll(payload) catch continue;
                writer.interface.flush() catch continue;
            }
        }
    };

    const listener = try http_conn.startListener("127.0.0.1", 0);
    const port = listener.socket.address.ip4.port;
    var stub: StubServer = .{
        .listener = listener,
        .io = io,
        .m1 = manifest_v1,
        .m2 = manifest_v2,
        .s1 = st_v1,
        .s2 = st_v2,
        .sc = st_corrupt,
    };
    const srv_thread = try std.Thread.spawn(.{}, StubServer.serve, .{&stub});
    defer {
        stub.stop_srv.store(true, .release);
        // Wake `accept` cleanly on macOS by connecting once before closing the listener.
        const wake_addr = std.Io.net.IpAddress.parse("127.0.0.1", port) catch unreachable;
        if (std.Io.net.IpAddress.connect(&wake_addr, io, .{ .mode = .stream })) |ws| {
            ws.close(io);
        } else |_| {}
        srv_thread.join();
        stub.listener.deinit(io);
    }

    const old_ep: ?[:0]u8 = if (std.c.getenv("SUSHI_HF_ENDPOINT")) |e| try a.dupeSentinel(u8, std.mem.span(e), 0) else null;
    defer {
        if (old_ep) |z| {
            _ = setenv("SUSHI_HF_ENDPOINT", z.ptr, 1);
            a.free(z);
        } else {
            _ = unsetenv("SUSHI_HF_ENDPOINT");
        }
    }
    var ep_buf: [64:0]u8 = undefined;
    const ep = try std.fmt.bufPrint(&ep_buf, "http://127.0.0.1:{d}", .{port});
    ep_buf[ep.len] = 0;
    _ = setenv("SUSHI_HF_ENDPOINT", ep_buf[0..ep.len :0].ptr, 1);

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const model_dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    const waitJobDone = struct {
        fn wait() void {
            while (true) {
                lock();
                var any_running = false;
                for (jobs.items) |j| if (j.running) {
                    any_running = true;
                    break;
                };
                unlock();
                if (!any_running) return;
                var ts = std.c.timespec{ .sec = 0, .nsec = 10_000_000 };
                _ = std.c.nanosleep(&ts, null);
            }
        }
    }.wait;

    // 1. Corrupt download fails SHA-256, cleans up .loop-download-tmp, leaves hasBakedAdapter == false.
    stub.mode.store(0, .release);
    try testing.expectEqual(StartOutcome.started, try startDownload(io, "test-qwen", model_dir, entry, false));
    waitJobDone();
    try testing.expect(!loop_catalog.hasBakedAdapter(io, model_dir));
    try expectError(error.FileNotFound, tmp.dir.openDir(io, loop_spec.staged_subdir, .{}));
    {
        var st = statusFor(a, io, model_dir, false, false);
        defer st.deinit(a);
        try testing.expectEqual(loop_spec.DownloadState.failed, st.state);
        try testing.expect(st.error_msg != null and std.mem.indexOf(u8, st.error_msg.?, "SHA-256") != null);
    }

    // 2. Valid v1 download succeeds, writes .sushi-loop-meta.json, installs to /loop, clears error, and loads cleanly.
    stub.mode.store(1, .release);
    try testing.expectEqual(StartOutcome.started, try startDownload(io, "test-qwen", model_dir, entry, false));
    waitJobDone();
    try testing.expect(loop_catalog.hasBakedAdapter(io, model_dir));
    try expectError(error.FileNotFound, tmp.dir.openDir(io, loop_spec.staged_subdir, .{}));
    _ = try tmp.dir.statFile(io, "loop/" ++ loop_spec.meta_filename, .{});
    const inst_v1 = loop_spec.readInstalledInfo(a, io, model_dir, entry).?;
    try testing.expectEqualSlices(u8, &sha_v1, &inst_v1.fingerprint);
    try testing.expectEqualStrings("v1-test", inst_v1.version());
    {
        var st = statusFor(a, io, model_dir, true, true);
        defer st.deinit(a);
        try testing.expectEqual(loop_spec.DownloadState.idle, st.state);
        try testing.expect(st.error_msg == null);
    }

    // 3. Corrupt update leaves existing v1 /loop 100% untouched!
    stub.mode.store(2, .release);
    try testing.expectEqual(StartOutcome.started, try startDownload(io, "test-qwen", model_dir, entry, true));
    waitJobDone();
    try testing.expect(loop_catalog.hasBakedAdapter(io, model_dir));
    try expectError(error.FileNotFound, tmp.dir.openDir(io, loop_spec.staged_subdir, .{}));
    const still_v1 = loop_spec.readInstalledInfo(a, io, model_dir, entry).?;
    try testing.expectEqualSlices(u8, &sha_v1, &still_v1.fingerprint);
    try testing.expectEqualStrings("v1-test", still_v1.version());

    // 4. Valid v2 update atomically swaps into /loop, removes .loop-prev, and updates fingerprint + version!
    stub.mode.store(3, .release);
    try testing.expectEqual(StartOutcome.started, try startDownload(io, "test-qwen", model_dir, entry, true));
    waitJobDone();
    try testing.expect(loop_catalog.hasBakedAdapter(io, model_dir));
    try expectError(error.FileNotFound, tmp.dir.openDir(io, loop_spec.prev_subdir, .{}));
    const inst_v2 = loop_spec.readInstalledInfo(a, io, model_dir, entry).?;
    try testing.expectEqualSlices(u8, &sha_v2, &inst_v2.fingerprint);
    try testing.expectEqualStrings("v2-test", inst_v2.version());
    var lp_after: loop_spec.LoopProps = .{ .supported = true, .baked_available = true };
    populateLoopProps(a, io, &lp_after, "qwen4_moe", 40, 2048, model_dir, false);
    try testing.expect(!lp_after.update_available);
    try testing.expectEqualStrings("v2-test", lp_after.installed_version.slice().?);

    // 5. Explicit check reports `false` when remote is unreachable even if an earlier cached remote fetch exists,
    // and respects `stopping` (returns ShuttingDown).
    const idx = loop_catalog.catalogIndexOf(entry).?;
    try testing.expect(try checkOneUpstreamSync(io, idx));
    _ = setenv("SUSHI_HF_ENDPOINT", "http://127.0.0.1:1", 1);
    try testing.expect(!(try checkOneUpstreamSync(io, idx)));
    stop();
    try expectError(error.ShuttingDown, checkOneUpstreamSync(io, idx));
    start();
}

test "loop_download: a Cooler opt-out saved under a symlinked model folder path is still read" {
    const io = testing.io;
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "real");
    try tmp.dir.symLink(io, "real", "link", .{});
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const link_path = try std.fmt.allocPrint(a, "{s}/link", .{root});
    var canon_buf: [std.fs.max_path_bytes]u8 = undefined;
    const canon = canonicalizeDirInto(io, link_path, &canon_buf);
    try testing.expect(!std.mem.eql(u8, canon, link_path));

    // Saved under the symlink path, as `/v1/settings` keys it by the registry's path.
    const by_link = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"loop\":false}}}}", .{link_path});
    var sfile = try model_settings.parse(testing.allocator, by_link);
    defer sfile.deinit();
    try testing.expect(sfile.lookup(canon).loop == null);
    try testing.expectEqual(@as(?bool, false), savedOverride(&sfile, link_path, canon).loop);

    // Saved under the canonical path, it is found as well.
    const by_canon = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"loop\":true}}}}", .{canon});
    var cfile = try model_settings.parse(testing.allocator, by_canon);
    defer cfile.deinit();
    try testing.expectEqual(@as(?bool, true), savedOverride(&cfile, link_path, canon).loop);
}

test "loop_download: an empty /loop manifest reads as not installed, and a stray manifest of the other format does not shadow the installed one" {
    const entry = loop_catalog.catalogEntryFor("qwen4_moe", 40, 2048) orelse return error.SkipZigTest;
    if (entry.format != .single_bundle) return error.SkipZigTest;
    resetForTest();
    defer resetForTest();
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    // A 0-byte manifest is no install: Download is offered again rather than answering already_installed.
    try tmp.dir.createDirPath(io, "loop");
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop_adapter_mlx.json", .data = "" });
    try testing.expect(!loop_catalog.hasBakedAdapter(io, dir));
    var empty: loop_spec.LoopProps = .{ .supported = true, .baked_available = loop_catalog.hasBakedAdapter(io, dir) };
    populateLoopProps(a, io, &empty, "qwen4_moe", 40, 2048, dir, false);
    try testing.expect(empty.installed_fingerprint.slice() == null);
    try testing.expectEqual(loop_spec.DownloadState.idle, empty.download_state);

    // A stray `loop.json` beside the catalog's own manifest leaves the installed fingerprint readable.
    const sha = "abababababababababababababababababababababababababababababababab";
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop_adapter_mlx.json", .data = "{\"sha256\":\"" ++ sha ++ "\",\"num_passes\":3}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop.json", .data = "{}" });
    try testing.expect(loop_catalog.hasBakedAdapter(io, dir));
    var shadowed: loop_spec.LoopProps = .{ .supported = true, .baked_available = true };
    populateLoopProps(a, io, &shadowed, "qwen4_moe", 40, 2048, dir, false);
    try testing.expectEqualStrings(sha, shadowed.installed_fingerprint.slice().?);
    try testing.expect(shadowed.update_available);
}

test "loop_download: failed upstream checks retry after 5 min while successful checks cache for 24 h" {
    const t0: i64 = 100_000_000;
    var c: UpstreamCacheEntry = .{};
    try testing.expect(upstreamStale(&c, t0));

    c.checked_at_ms = t0;
    c.last_ok = false;
    try testing.expect(!upstreamStale(&c, t0 + upstream_fail_ttl_ms - 1));
    try testing.expect(upstreamStale(&c, t0 + upstream_fail_ttl_ms));

    c.last_ok = true;
    try testing.expect(!upstreamStale(&c, t0 + upstream_fail_ttl_ms));
    try testing.expect(!upstreamStale(&c, t0 + upstream_ttl_ms - 1));
    try testing.expect(upstreamStale(&c, t0 + upstream_ttl_ms));
}

test "loop_download: startDownloadIfListed refuses deleting or retired entries under registry.mutex" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "model");
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const model_dir = try std.fmt.allocPrint(testing.allocator, "{s}/model", .{root});
    defer testing.allocator.free(model_dir);

    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", model_dir, 100);
    const cat_entry = &loop_catalog.officialCatalog()[0];

    entry.deleting = true;
    try expectError(error.UnknownModelId, startDownloadIfListed(io, reg, entry, "m", model_dir, cat_entry, false));
    entry.deleting = false;

    // Simulate a retired entry (removed from `entries`, pointer kept alive in `retired`).
    reg.mutex.lockUncancelable(io);
    _ = reg.entries.remove("m");
    try reg.retired.append(reg.allocator, entry);
    reg.mutex.unlock(io);
    try expectError(error.UnknownModelId, startDownloadIfListed(io, reg, entry, "m", model_dir, cat_entry, false));

    lock();
    const count = jobs.items.len;
    unlock();
    try testing.expectEqual(@as(usize, 0), count);
}

test "loop_download: weightProbeSignature tracks mapped shard replacement when fast_shard is absent" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data = "{\"weight_map\":{\"layers.0.hc_attn_fn\":\"shard-00001.safetensors\"}}",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "shard-00001.safetensors", .data = "1234" });

    const probe: loop_spec.WeightProbe = .{
        .tensor_name = "layers.0.hc_attn_fn",
        .fast_shard = null,
        .head_bytes = 4096,
        .sha256 = @splat('0'),
    };
    const sig1 = weightProbeSignature(a, io, dir, probe);
    try testing.expectEqual(@as(u64, 4), sig1.size);
    try testing.expect(sig1.idx_size > 0);

    try tmp.dir.writeFile(io, .{ .sub_path = "shard-00001.safetensors", .data = "1234567890" });
    const sig2 = weightProbeSignature(a, io, dir, probe);
    try testing.expectEqual(@as(u64, 10), sig2.size);
    try testing.expect(sig1.size != sig2.size);
}

test "loop_download: parseLastHttpStatus, resolveHttpStatus, sanitizeErrSnippet, and FailDetail handle HTTP/2/3, redirects, malformed codes, C1/UTF-8, and overflow" {
    try testing.expectEqual(@as(?u16, 404), parseLastHttpStatus("HTTP/2 404 \r\ncontent-length: 15\r\n\r\n"));
    try testing.expectEqual(@as(?u16, 404), parseLastHttpStatus("http/2 404 \r\ncontent-length: 15\r\n\r\n"));
    try testing.expectEqual(@as(?u16, 404), parseLastHttpStatus("HTTP/3 404\ncontent-length: 15\n\n"));
    try testing.expectEqual(@as(?u16, 404), parseLastHttpStatus("HTTP/1.1 302 Found\r\nLocation: /x\r\n\r\nHTTP/2 404\r\n\r\n"));
    try testing.expectEqual(@as(?u16, 200), parseLastHttpStatus("HTTP/2 307 \r\n\r\nHTTP/2 200 \r\n"));
    try testing.expectEqual(@as(?u16, null), parseLastHttpStatus(""));
    try testing.expectEqual(@as(?u16, null), parseLastHttpStatus("not-http 404\r\n"));
    try testing.expectEqual(@as(?u16, null), parseLastHttpStatus("HTTP/2 4040\r\n"));
    try testing.expectEqual(@as(?u16, null), parseLastHttpStatus("HTTP/2 +44\r\n"));
    try testing.expectEqual(@as(?u16, null), parseLastHttpStatus("HTTP/2 099\r\n"));
    try testing.expectEqual(@as(?u16, null), parseLastHttpStatus("HTTP/2 600\r\n"));

    try testing.expectEqual(@as(?u16, 404), parseCurlStatus("404\n"));
    try testing.expectEqual(@as(?u16, null), parseCurlStatus("000"));
    try testing.expectEqual(@as(?u16, null), parseCurlStatus("+44"));
    try testing.expectEqual(@as(?u16, null), parseCurlStatus("099"));
    try testing.expectEqual(@as(?u16, null), parseCurlStatus("600"));
    try testing.expectEqual(@as(?u16, null), parseCurlStatus(""));
    try testing.expectEqual(@as(?u16, 404), resolveHttpStatus("404", ""));
    try testing.expectEqual(@as(?u16, 404), resolveHttpStatus("000", "HTTP/2 404 \r\n\r\n"));
    try testing.expectEqual(@as(?u16, 200), resolveHttpStatus("200", "HTTP/2 404 \r\n\r\n"));

    var sbuf: [32]u8 = undefined;
    try testing.expectEqualStrings("curl: (6) bad host", sanitizeErrSnippet("  curl: (6)\nbad\thost\r\n  ", &sbuf));
    // C1 CSI (0x9b), ESC (0x1b), and non-ASCII UTF-8 bytes never corrupt UTF-8 or inject control chars.
    var abuf: [16]u8 = undefined;
    const cleaned = sanitizeErrSnippet("err\x1b[31m\x9b\xc3\xa9  ok", &abuf);
    try testing.expect(std.unicode.utf8ValidateSlice(cleaned));
    try testing.expectEqualStrings("err [31m ok", cleaned);

    // FailDetail truncates cleanly on >160-byte messages instead of dropping to empty.
    var fd: FailDetail = .{};
    const long_msg: [200]u8 = @splat('a');
    fd.set("prefix: {s}", .{&long_msg});
    try testing.expectEqual(@as(usize, 160), fd.slice().len);
    try testing.expect(std.mem.startsWith(u8, fd.slice(), "prefix: aaa"));

    // tmpDir() falls back to "/tmp" when TMPDIR is "/" or empty, and strips trailing slashes.
    const old_tmp: ?[:0]u8 = if (std.c.getenv("TMPDIR")) |e| try testing.allocator.dupeSentinel(u8, std.mem.span(e), 0) else null;
    defer {
        if (old_tmp) |z| {
            _ = setenv("TMPDIR", z.ptr, 1);
            testing.allocator.free(z);
        } else {
            _ = unsetenv("TMPDIR");
        }
    }
    _ = setenv("TMPDIR", "/", 1);
    try testing.expectEqualStrings("/tmp", tmpDir());
    _ = setenv("TMPDIR", "/var/tmp///", 1);
    try testing.expectEqualStrings("/var/tmp", tmpDir());
}

test "loop_download: optional folded_trunk 404 skips cleanly (including redirect/truncated/large headers) and failure paths clean up and report accurate status" {
    const entry = loop_catalog.catalogEntryFor("qwen4_moe", 40, 2048) orelse return error.SkipZigTest;
    resetForTest();
    defer resetForTest();

    const a = testing.allocator;
    const io = testing.io;

    const hdr = "{}";
    const body = "weights-opt-test";
    const st_valid = try a.alloc(u8, 8 + hdr.len + body.len);
    defer a.free(st_valid);
    std.mem.writeInt(u64, st_valid[0..8], hdr.len, .little);
    @memcpy(st_valid[8 .. 8 + hdr.len], hdr);
    @memcpy(st_valid[8 + hdr.len ..], body);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(st_valid, &digest, .{});
    const sha_valid = std.fmt.bytesToHex(digest, .lower);
    const manifest = try std.fmt.allocPrint(a,
        \\{{"format":"mlx_serve_looped_qwen4_exp_v1","sha256":"{s}","num_passes":3,"core_start":12,"core_end":28,"hc_count":4,"hidden_size":2048,"mixer_layers":[15],"mixer_source":"core_exit","s_hat_mode":"rms_match","coda_lora_layers":0,"dtype":"bfloat16","tensor_count":1,"version":"v1-opt"}}
    , .{&sha_valid});
    defer a.free(manifest);

    // Mode 0: optional folded_trunk returns HTTP 404 (15-byte Entry not found) -> install succeeds without folded_trunk or .part/.curl-* files.
    // Mode 1: optional folded_trunk returns HTTP 404 with truncated body (forces curl exit 18) -> still skips cleanly.
    // Mode 2: optional folded_trunk returns HTTP 404 after >64 KiB of header padding -> still skips cleanly.
    // Mode 3: optional folded_trunk returns HTTP 403 -> fails loudly with "HTTP 403" surfaced in error_msg.
    // Mode 4: required loop_adapter_mlx.safetensors returns HTTP 404 -> fails loudly with "HTTP 404" surfaced in error_msg.
    // Mode 5: optional folded_trunk redirects 302 -> 404 -> skips cleanly with zero leftover files.
    // Mode 6: required weights returns HTTP 200 with truncated body (curl exit 18) -> NEVER succeeds, surfaces "curl exit 18".
    // Mode 7: required weights returns HTTP 302 redirecting to unreachable port -> surfaces "curl exit" (NOT "HTTP 302").
    // Mode 8: required weights returns HTTP 206 Partial Content on non-Range GET -> fails with "HTTP 206".
    // Mode 9: required weights stalls -> stop() cancels cleanly, reaps curl, removes staging dir, reports cancelled.
    const StubServer = struct {
        listener: std.Io.net.Server,
        io: std.Io,
        mode: std.atomic.Value(u8) = .init(0),
        stop_srv: std.atomic.Value(bool) = .init(false),
        stalled: std.atomic.Value(bool) = .init(false),
        manifest: []const u8,
        st: []const u8,

        fn serve(self: *@This()) void {
            var pad: [70 * 1024]u8 = @splat('x');
            _ = &pad;
            while (!self.stop_srv.load(.acquire)) {
                var stream = self.listener.accept(self.io) catch break;
                defer stream.close(self.io);
                if (self.stop_srv.load(.acquire)) break;
                var req_buf: [2048]u8 = undefined;
                const n_raw = std.c.read(stream.socket.handle, &req_buf, req_buf.len);
                if (n_raw <= 0) continue;
                const req = req_buf[0..@intCast(n_raw)];
                const mode = self.mode.load(.acquire);
                const is_json = std.mem.indexOf(u8, req, "loop_adapter_mlx.json") != null;
                const is_opt = std.mem.indexOf(u8, req, "folded_trunk.safetensors") != null;
                const is_missing_target = std.mem.indexOf(u8, req, "/missing-opt") != null;
                var wbuf: [4096]u8 = undefined;
                var writer = stream.writer(self.io, &wbuf);
                var hbuf: [512]u8 = undefined;

                if (is_json) {
                    const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 200 OK\r\nContent-Length: {d}\r\nX-Repo-Commit: 1574631bdf25566d969a65292cc41234da4228c8\r\nConnection: close\r\n\r\n", .{self.manifest.len}) catch continue;
                    writer.interface.writeAll(h) catch continue;
                    writer.interface.writeAll(self.manifest) catch continue;
                } else if (is_missing_target) {
                    const err_body = "Entry not found";
                    const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 404 Not Found\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{err_body.len}) catch continue;
                    writer.interface.writeAll(h) catch continue;
                    writer.interface.writeAll(err_body) catch continue;
                } else if (is_opt and mode == 0) {
                    const err_body = "Entry not found";
                    const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nContent-Length: {d}\r\nX-Error-Code: EntryNotFound\r\nConnection: close\r\n\r\n", .{err_body.len}) catch continue;
                    writer.interface.writeAll(h) catch continue;
                    writer.interface.writeAll(err_body) catch continue;
                } else if (is_opt and mode == 1) {
                    writer.interface.writeAll("HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nContent-Length: 100\r\nConnection: close\r\n\r\nhalf") catch continue;
                } else if (is_opt and mode == 2) {
                    const err_body = "Entry not found";
                    writer.interface.writeAll("HTTP/1.1 404 Not Found\r\nX-Pad: ") catch continue;
                    writer.interface.writeAll(&pad) catch continue;
                    const h = std.fmt.bufPrint(&hbuf, "\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{err_body.len}) catch continue;
                    writer.interface.writeAll(h) catch continue;
                    writer.interface.writeAll(err_body) catch continue;
                } else if (is_opt and mode == 3) {
                    const err_body = "Forbidden";
                    const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 403 Forbidden\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{err_body.len}) catch continue;
                    writer.interface.writeAll(h) catch continue;
                    writer.interface.writeAll(err_body) catch continue;
                } else if (!is_opt and mode == 4) {
                    const err_body = "Entry not found";
                    const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 404 Not Found\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{err_body.len}) catch continue;
                    writer.interface.writeAll(h) catch continue;
                    writer.interface.writeAll(err_body) catch continue;
                } else if (is_opt and mode == 5) {
                    writer.interface.writeAll("HTTP/1.1 302 Found\r\nLocation: /missing-opt\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") catch continue;
                } else if (!is_opt and mode == 6) {
                    writer.interface.writeAll("HTTP/1.1 200 OK\r\nContent-Length: 1000\r\nConnection: close\r\n\r\ntruncated") catch continue;
                } else if (!is_opt and mode == 7) {
                    writer.interface.writeAll("HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/unreachable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") catch continue;
                } else if (!is_opt and mode == 8) {
                    const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 206 Partial Content\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{self.st.len}) catch continue;
                    writer.interface.writeAll(h) catch continue;
                    writer.interface.writeAll(self.st) catch continue;
                } else if (!is_opt and mode == 9) {
                    writer.interface.writeAll("HTTP/1.1 200 OK\r\nContent-Length: 100000\r\nConnection: close\r\n\r\npart") catch continue;
                    writer.interface.flush() catch continue;
                    self.stalled.store(true, .release);
                    while (!self.stop_srv.load(.acquire) and self.mode.load(.acquire) == 9) {
                        var ts = std.c.timespec{ .sec = 0, .nsec = 20_000_000 };
                        _ = std.c.nanosleep(&ts, null);
                    }
                    continue;
                } else {
                    const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 200 OK\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{self.st.len}) catch continue;
                    writer.interface.writeAll(h) catch continue;
                    writer.interface.writeAll(self.st) catch continue;
                }
                writer.interface.flush() catch continue;
            }
        }
    };

    const listener = try http_conn.startListener("127.0.0.1", 0);
    const port = listener.socket.address.ip4.port;
    var stub: StubServer = .{ .listener = listener, .io = io, .manifest = manifest, .st = st_valid };
    const srv_thread = try std.Thread.spawn(.{}, StubServer.serve, .{&stub});
    defer {
        stub.stop_srv.store(true, .release);
        const wake_addr = std.Io.net.IpAddress.parse("127.0.0.1", port) catch unreachable;
        if (std.Io.net.IpAddress.connect(&wake_addr, io, .{ .mode = .stream })) |ws| ws.close(io) else |_| {}
        srv_thread.join();
        stub.listener.deinit(io);
    }

    const old_ep: ?[:0]u8 = if (std.c.getenv("SUSHI_HF_ENDPOINT")) |e| try a.dupeSentinel(u8, std.mem.span(e), 0) else null;
    defer {
        if (old_ep) |z| {
            _ = setenv("SUSHI_HF_ENDPOINT", z.ptr, 1);
            a.free(z);
        } else {
            _ = unsetenv("SUSHI_HF_ENDPOINT");
        }
    }
    var ep_buf: [64:0]u8 = undefined;
    const ep = try std.fmt.bufPrint(&ep_buf, "http://127.0.0.1:{d}", .{port});
    ep_buf[ep.len] = 0;
    _ = setenv("SUSHI_HF_ENDPOINT", ep_buf[0..ep.len :0].ptr, 1);

    const waitJobDone = struct {
        fn wait() void {
            while (true) {
                lock();
                var any_running = false;
                for (jobs.items) |j| if (j.running) {
                    any_running = true;
                    break;
                };
                unlock();
                if (!any_running) return;
                var ts = std.c.timespec{ .sec = 0, .nsec = 10_000_000 };
                _ = std.c.nanosleep(&ts, null);
            }
        }
    }.wait;

    inline for (.{ 0, 1, 2, 5 }) |mode| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const model_dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        stub.mode.store(mode, .release);
        try testing.expectEqual(StartOutcome.started, try startDownload(io, "test-opt", model_dir, entry, false));
        waitJobDone();
        try testing.expect(loop_catalog.hasBakedAdapter(io, model_dir));
        try expectError(error.FileNotFound, tmp.dir.statFile(io, "loop/folded_trunk.safetensors", .{}));
        try expectError(error.FileNotFound, tmp.dir.statFile(io, "loop/folded_trunk.safetensors.part", .{}));
        try expectError(error.FileNotFound, tmp.dir.openDir(io, loop_spec.staged_subdir, .{}));
        // Ensure zero transient `.curl-*` temp files leak into the installed `/loop` dir.
        var loop_dir = try tmp.dir.openDir(io, "loop", .{ .iterate = true });
        defer loop_dir.close(io);
        var it = loop_dir.iterate();
        while (try it.next(io)) |e| {
            try testing.expect(!std.mem.startsWith(u8, e.name, ".curl-"));
            try testing.expect(!std.mem.endsWith(u8, e.name, ".part"));
        }
    }

    // Mode 3: non-404 HTTP 403 on optional file must fail and report "HTTP 403".
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const model_dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        stub.mode.store(3, .release);
        try testing.expectEqual(StartOutcome.started, try startDownload(io, "test-opt", model_dir, entry, false));
        waitJobDone();
        try testing.expect(!loop_catalog.hasBakedAdapter(io, model_dir));
        try expectError(error.FileNotFound, tmp.dir.openDir(io, loop_spec.staged_subdir, .{}));
        var st = statusFor(a, io, model_dir, false, false);
        defer st.deinit(a);
        try testing.expectEqual(loop_spec.DownloadState.failed, st.state);
        try testing.expect(st.error_msg != null and std.mem.indexOf(u8, st.error_msg.?, "HTTP 403") != null);
    }

    // Mode 4: HTTP 404 on required file must fail and report "HTTP 404".
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const model_dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        stub.mode.store(4, .release);
        try testing.expectEqual(StartOutcome.started, try startDownload(io, "test-opt", model_dir, entry, false));
        waitJobDone();
        try testing.expect(!loop_catalog.hasBakedAdapter(io, model_dir));
        try expectError(error.FileNotFound, tmp.dir.openDir(io, loop_spec.staged_subdir, .{}));
        var st = statusFor(a, io, model_dir, false, false);
        defer st.deinit(a);
        try testing.expectEqual(loop_spec.DownloadState.failed, st.state);
        try testing.expect(st.error_msg != null and std.mem.indexOf(u8, st.error_msg.?, "HTTP 404") != null);
    }

    // Mode 6: HTTP 200 with truncated transfer (curl exit 18) must NEVER succeed and must clean staging.
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const model_dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        stub.mode.store(6, .release);
        try testing.expectEqual(StartOutcome.started, try startDownload(io, "test-opt", model_dir, entry, false));
        waitJobDone();
        try testing.expect(!loop_catalog.hasBakedAdapter(io, model_dir));
        try expectError(error.FileNotFound, tmp.dir.openDir(io, loop_spec.staged_subdir, .{}));
        var st = statusFor(a, io, model_dir, false, false);
        defer st.deinit(a);
        try testing.expectEqual(loop_spec.DownloadState.failed, st.state);
        try testing.expect(st.error_msg != null and std.mem.indexOf(u8, st.error_msg.?, "curl exit 18") != null);
    }

    // Mode 7: HTTP 302 redirecting to unreachable CDN must surface curl exit error, NOT "HTTP 302".
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const model_dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        stub.mode.store(7, .release);
        try testing.expectEqual(StartOutcome.started, try startDownload(io, "test-opt", model_dir, entry, false));
        waitJobDone();
        try testing.expect(!loop_catalog.hasBakedAdapter(io, model_dir));
        try expectError(error.FileNotFound, tmp.dir.openDir(io, loop_spec.staged_subdir, .{}));
        var st = statusFor(a, io, model_dir, false, false);
        defer st.deinit(a);
        try testing.expectEqual(loop_spec.DownloadState.failed, st.state);
        try testing.expect(st.error_msg != null and std.mem.indexOf(u8, st.error_msg.?, "curl exit") != null);
        try testing.expect(std.mem.indexOf(u8, st.error_msg.?, "HTTP 302") == null);
    }

    // Mode 8: HTTP 206 Partial Content on non-Range GET must fail with "HTTP 206".
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const model_dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        stub.mode.store(8, .release);
        try testing.expectEqual(StartOutcome.started, try startDownload(io, "test-opt", model_dir, entry, false));
        waitJobDone();
        try testing.expect(!loop_catalog.hasBakedAdapter(io, model_dir));
        try expectError(error.FileNotFound, tmp.dir.openDir(io, loop_spec.staged_subdir, .{}));
        var st = statusFor(a, io, model_dir, false, false);
        defer st.deinit(a);
        try testing.expectEqual(loop_spec.DownloadState.failed, st.state);
        try testing.expect(st.error_msg != null and std.mem.indexOf(u8, st.error_msg.?, "HTTP 206") != null);
    }

    // Mode 9: Cancellation mid-transfer reaps curl and cleans up staging + temp files.
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const model_dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        stub.stalled.store(false, .release);
        stub.mode.store(9, .release);
        try testing.expectEqual(StartOutcome.started, try startDownload(io, "test-opt", model_dir, entry, false));
        while (!stub.stalled.load(.acquire)) {
            var ts = std.c.timespec{ .sec = 0, .nsec = 10_000_000 };
            _ = std.c.nanosleep(&ts, null);
        }
        stop();
        waitJobDone();
        stub.mode.store(0, .release);
        start();
        try testing.expect(!loop_catalog.hasBakedAdapter(io, model_dir));
        try expectError(error.FileNotFound, tmp.dir.openDir(io, loop_spec.staged_subdir, .{}));
        var st = statusFor(a, io, model_dir, false, false);
        defer st.deinit(a);
        try testing.expectEqual(loop_spec.DownloadState.failed, st.state);
        try testing.expect(st.error_msg != null and std.mem.indexOf(u8, st.error_msg.?, "cancelled") != null);
    }
}

test "issue #1601: loop download and upstream manifest check retry anonymously on HTTP 401 (preserving optional 404 skip) and surface HTTP 401 on private repo" {
    const entry = loop_catalog.catalogEntryFor("qwen4_moe", 40, 2048) orelse return error.SkipZigTest;
    resetForTest();
    defer resetForTest();

    const a = testing.allocator;
    const io = testing.io;

    const hdr = "{}";
    const body = "weights-1601-test";
    const st_valid = try a.alloc(u8, 8 + hdr.len + body.len);
    defer a.free(st_valid);
    std.mem.writeInt(u64, st_valid[0..8], hdr.len, .little);
    @memcpy(st_valid[8 .. 8 + hdr.len], hdr);
    @memcpy(st_valid[8 + hdr.len ..], body);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(st_valid, &digest, .{});
    const sha_valid = std.fmt.bytesToHex(digest, .lower);
    const manifest = try std.fmt.allocPrint(a,
        \\{{"format":"mlx_serve_looped_qwen4_exp_v1","sha256":"{s}","num_passes":3,"core_start":12,"core_end":28,"hc_count":4,"hidden_size":2048,"mixer_layers":[15],"mixer_source":"core_exit","s_hat_mode":"rms_match","coda_lora_layers":0,"dtype":"bfloat16","tensor_count":1,"version":"v1-1601"}}
    , .{&sha_valid});
    defer a.free(manifest);

    // Mode 0 (public): expired Bearer token gets 401; anonymous succeeds for manifest+weights and returns 404 for optional folded_trunk.
    // Mode 1 (private): expired Bearer token gets 401; anonymous gets 403 Forbidden.
    const StubServer = struct {
        listener: std.Io.net.Server,
        io: std.Io,
        mode: std.atomic.Value(u8) = .init(0),
        stop_srv: std.atomic.Value(bool) = .init(false),
        auth_401_hits: std.atomic.Value(u32) = .init(0),
        anon_hits: std.atomic.Value(u32) = .init(0),
        manifest: []const u8,
        st: []const u8,

        fn serve(self: *@This()) void {
            while (!self.stop_srv.load(.acquire)) {
                var stream = self.listener.accept(self.io) catch break;
                defer stream.close(self.io);
                if (self.stop_srv.load(.acquire)) break;
                var req_buf: [2048]u8 = undefined;
                const n_raw = std.c.read(stream.socket.handle, &req_buf, req_buf.len);
                if (n_raw <= 0) continue;
                const req = req_buf[0..@intCast(n_raw)];
                const has_tok = std.mem.indexOf(u8, req, "Bearer expired-loop-tok") != null;
                var wbuf: [4096]u8 = undefined;
                var writer = stream.writer(self.io, &wbuf);
                var hbuf: [512]u8 = undefined;

                if (has_tok) {
                    _ = self.auth_401_hits.fetchAdd(1, .monotonic);
                    writer.interface.writeAll("HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") catch continue;
                    writer.interface.flush() catch continue;
                    continue;
                }
                _ = self.anon_hits.fetchAdd(1, .monotonic);
                if (self.mode.load(.acquire) == 1) {
                    writer.interface.writeAll("HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") catch continue;
                    writer.interface.flush() catch continue;
                    continue;
                }
                const is_json = std.mem.indexOf(u8, req, "loop_adapter_mlx.json") != null;
                const is_opt = std.mem.indexOf(u8, req, "folded_trunk.safetensors") != null;
                if (is_json) {
                    const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 200 OK\r\nContent-Length: {d}\r\nX-Repo-Commit: 1601160116011601160116011601160116011601\r\nConnection: close\r\n\r\n", .{self.manifest.len}) catch continue;
                    writer.interface.writeAll(h) catch continue;
                    writer.interface.writeAll(self.manifest) catch continue;
                } else if (is_opt) {
                    const err_body = "Entry not found";
                    const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 404 Not Found\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{err_body.len}) catch continue;
                    writer.interface.writeAll(h) catch continue;
                    writer.interface.writeAll(err_body) catch continue;
                } else {
                    const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 200 OK\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{self.st.len}) catch continue;
                    writer.interface.writeAll(h) catch continue;
                    writer.interface.writeAll(self.st) catch continue;
                }
                writer.interface.flush() catch continue;
            }
        }
    };

    const listener = try http_conn.startListener("127.0.0.1", 0);
    const port = listener.socket.address.ip4.port;
    var stub: StubServer = .{ .listener = listener, .io = io, .manifest = manifest, .st = st_valid };
    const srv_thread = try std.Thread.spawn(.{}, StubServer.serve, .{&stub});
    defer {
        stub.stop_srv.store(true, .release);
        const wake_addr = std.Io.net.IpAddress.parse("127.0.0.1", port) catch unreachable;
        if (std.Io.net.IpAddress.connect(&wake_addr, io, .{ .mode = .stream })) |ws| ws.close(io) else |_| {}
        srv_thread.join();
        stub.listener.deinit(io);
    }

    const old_ep: ?[:0]u8 = if (std.c.getenv("SUSHI_HF_ENDPOINT")) |e| try a.dupeSentinel(u8, std.mem.span(e), 0) else null;
    const old_tok: ?[:0]u8 = if (std.c.getenv("HF_TOKEN")) |e| try a.dupeSentinel(u8, std.mem.span(e), 0) else null;
    defer {
        if (old_ep) |z| {
            _ = setenv("SUSHI_HF_ENDPOINT", z.ptr, 1);
            a.free(z);
        } else _ = unsetenv("SUSHI_HF_ENDPOINT");
        if (old_tok) |z| {
            _ = setenv("HF_TOKEN", z.ptr, 1);
            a.free(z);
        } else _ = unsetenv("HF_TOKEN");
    }
    var ep_buf: [64:0]u8 = undefined;
    const ep = try std.fmt.bufPrint(&ep_buf, "http://127.0.0.1:{d}", .{port});
    ep_buf[ep.len] = 0;
    _ = setenv("SUSHI_HF_ENDPOINT", ep_buf[0..ep.len :0].ptr, 1);
    _ = setenv("HF_TOKEN", "expired-loop-tok", 1);

    const waitJobDone = struct {
        fn wait() void {
            while (true) {
                lock();
                var any_running = false;
                for (jobs.items) |j| if (j.running) {
                    any_running = true;
                    break;
                };
                unlock();
                if (!any_running) return;
                var ts = std.c.timespec{ .sec = 0, .nsec = 10_000_000 };
                _ = std.c.nanosleep(&ts, null);
            }
        }
    }.wait;

    // 1. Upstream manifest check retries anonymously on 401 and returns version + commit.
    {
        var remote = try fetchRemoteManifest(a, io, 0, entry);
        defer remote.deinit(a);
        try testing.expectEqualStrings("v1-1601", remote.identity.version());
        try testing.expectEqualStrings("1601160116011601160116011601160116011601", remote.revision.?);
        try testing.expectEqual(@as(u32, 1), stub.auth_401_hits.load(.monotonic));
        try testing.expectEqual(@as(u32, 1), stub.anon_hits.load(.monotonic));
    }

    // 2. Public loop download with expired token: retries anonymously on file 1, sticks anon_fallback across files
    // so optional folded_trunk.safetensors 404 skips cleanly instead of failing with HTTP 401.
    {
        stub.auth_401_hits.store(0, .monotonic);
        stub.anon_hits.store(0, .monotonic);
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const model_dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        stub.mode.store(0, .release);
        try testing.expectEqual(StartOutcome.started, try startDownload(io, "test-1601-pub", model_dir, entry, false));
        waitJobDone();
        try testing.expect(loop_catalog.hasBakedAdapter(io, model_dir));
        // Only the very first file tried auth once; subsequent files (weights + optional folded_trunk) stayed anonymous.
        try testing.expectEqual(@as(u32, 1), stub.auth_401_hits.load(.monotonic));
        try testing.expectEqual(@as(u32, 3), stub.anon_hits.load(.monotonic));
    }

    // 3. Private/gated loop download with expired token (401 auth -> 403 anon): fails with HTTP 401 token-rejected error.
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const model_dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        stub.mode.store(1, .release);
        try testing.expectEqual(StartOutcome.started, try startDownload(io, "test-1601-priv", model_dir, entry, false));
        waitJobDone();
        try testing.expect(!loop_catalog.hasBakedAdapter(io, model_dir));
        try expectError(error.FileNotFound, tmp.dir.openDir(io, loop_spec.staged_subdir, .{}));
        var st = statusFor(a, io, model_dir, false, false);
        defer st.deinit(a);
        try testing.expectEqual(loop_spec.DownloadState.failed, st.state);
        try testing.expect(st.error_msg != null and std.mem.indexOf(u8, st.error_msg.?, "HTTP 401") != null);
        try testing.expect(std.mem.indexOf(u8, st.error_msg.?, "token rejected or expired") != null);
    }
}

test "loop_download: anonymous 401 retry preserves optional folded_trunk 404 skip" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    const StubServer = struct {
        listener: std.Io.net.Server,
        io: std.Io,
        stop_srv: std.atomic.Value(bool) = .init(false),
        auth_401_hits: std.atomic.Value(u32) = .init(0),
        anon_404_hits: std.atomic.Value(u32) = .init(0),

        fn serve(self: *@This()) void {
            while (!self.stop_srv.load(.acquire)) {
                var stream = self.listener.accept(self.io) catch break;
                defer stream.close(self.io);
                if (self.stop_srv.load(.acquire)) break;
                var req_buf: [2048]u8 = undefined;
                const n_raw = std.c.read(stream.socket.handle, &req_buf, req_buf.len);
                if (n_raw <= 0) continue;
                const req = req_buf[0..@intCast(n_raw)];
                var wbuf: [1024]u8 = undefined;
                var writer = stream.writer(self.io, &wbuf);
                if (std.mem.indexOf(u8, req, "Bearer expired-opt-tok") != null) {
                    _ = self.auth_401_hits.fetchAdd(1, .monotonic);
                    writer.interface.writeAll("HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") catch continue;
                } else {
                    _ = self.anon_404_hits.fetchAdd(1, .monotonic);
                    const body = "Not found";
                    var hbuf: [256]u8 = undefined;
                    const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 404 Not Found\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len}) catch continue;
                    writer.interface.writeAll(h) catch continue;
                    writer.interface.writeAll(body) catch continue;
                }
                writer.interface.flush() catch continue;
            }
        }
    };

    const listener = try http_conn.startListener("127.0.0.1", 0);
    const port = listener.socket.address.ip4.port;
    var stub: StubServer = .{ .listener = listener, .io = io };
    const srv_thread = try std.Thread.spawn(.{}, StubServer.serve, .{&stub});
    defer {
        stub.stop_srv.store(true, .release);
        const wake_addr = std.Io.net.IpAddress.parse("127.0.0.1", port) catch unreachable;
        if (std.Io.net.IpAddress.connect(&wake_addr, io, .{ .mode = .stream })) |ws| ws.close(io) else |_| {}
        srv_thread.join();
        stub.listener.deinit(io);
    }

    const old_tok: ?[:0]u8 = if (std.c.getenv("HF_TOKEN")) |e| try a.dupeSentinel(u8, std.mem.span(e), 0) else null;
    defer {
        if (old_tok) |z| {
            _ = setenv("HF_TOKEN", z.ptr, 1);
            a.free(z);
        } else _ = unsetenv("HF_TOKEN");
    }
    _ = setenv("HF_TOKEN", "expired-opt-tok", 1);

    const entry = loop_catalog.catalogEntryFor("qwen4_moe", 40, 2048) orelse return error.SkipZigTest;
    const job = try Job.create(a, "test-opt-401-404", dir_path, .unset, entry, false);
    defer job.destroy();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/folded_trunk.safetensors", .{port});
    defer a.free(url);
    const dest = try std.fmt.allocPrint(a, "{s}/folded_trunk.safetensors", .{dir_path});
    defer a.free(dest);

    var anon_fallback = false;
    var detail: FailDetail = .{};
    try expectError(error.NotFound, downloadOneFile(a, io, job, dir_path, url, dest, false, true, &anon_fallback, &detail));
    try testing.expect(anon_fallback);
    try testing.expectEqual(@as(u32, 1), stub.auth_401_hits.load(.monotonic));
    try testing.expectEqual(@as(u32, 1), stub.anon_404_hits.load(.monotonic));
    try testing.expectEqual(@as(usize, 0), detail.slice().len);
}

test "loop_download: a cancelled worker keeps the folder reserved through staging cleanup" {
    const entry = loop_catalog.catalogEntryFor("qwen4_moe", 40, 2048) orelse return error.SkipZigTest;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(io, &buf)];
    const folder = try FolderId.of(io, path);
    const job = (try reserveDownloadJob(io, "cancel", path, folder, entry, false, false)).?;
    defer dropReservedJob(job);

    // Observe the real cleanup synchronously, without racing a polling thread.
    const Probe = struct {
        var reserved: ?bool = null;

        fn deleteDir(ctx: ?*anyopaque, dir: std.Io.Dir, name: []const u8) std.Io.Dir.DeleteDirError!void {
            if (std.mem.eql(u8, name, loop_spec.staged_subdir)) reserved = hasAnyActiveJob();
            return testing.io.vtable.dirDeleteDir(ctx, dir, name);
        }
    };
    var vtable = io.vtable.*;
    vtable.dirDeleteDir = Probe.deleteDir;
    Probe.reserved = null;
    job.cancel.store(true, .monotonic);
    workerRun(.{ .userdata = io.userdata, .vtable = &vtable }, job);
    try testing.expectEqual(@as(?bool, true), Probe.reserved);
    try testing.expect(!hasActiveJobFor(io, &folder));
    try testing.expectEqual(loop_spec.DownloadState.failed, job.state);
    try expectError(error.FileNotFound, tmp.dir.openDir(io, loop_spec.staged_subdir, .{}));
}

test "loop_download: retries transient 503 with clean .part and fails fast on truncated HTTP 200" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    const StubServer = struct {
        listener: std.Io.net.Server,
        io: std.Io,
        stop_srv: std.atomic.Value(bool) = .init(false),
        retry_hits: std.atomic.Value(u32) = .init(0),
        trunc_hits: std.atomic.Value(u32) = .init(0),

        fn serve(self: *@This()) void {
            while (!self.stop_srv.load(.acquire)) {
                var stream = self.listener.accept(self.io) catch break;
                defer stream.close(self.io);
                if (self.stop_srv.load(.acquire)) break;
                var req_buf: [2048]u8 = undefined;
                const n_raw = std.c.read(stream.socket.handle, &req_buf, req_buf.len);
                if (n_raw <= 0) continue;
                const req = req_buf[0..@intCast(n_raw)];
                var wbuf: [1024]u8 = undefined;
                var writer = stream.writer(self.io, &wbuf);
                if (std.mem.indexOf(u8, req, "GET /flaky ") != null) {
                    const hit = self.retry_hits.fetchAdd(1, .monotonic);
                    if (hit == 0) {
                        const err_body = "Service Unavailable";
                        var hbuf: [256]u8 = undefined;
                        const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 503 Service Unavailable\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{err_body.len}) catch continue;
                        writer.interface.writeAll(h) catch continue;
                        writer.interface.writeAll(err_body) catch continue;
                    } else {
                        const ok_body = "clean-payload";
                        var hbuf: [256]u8 = undefined;
                        const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 200 OK\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ok_body.len}) catch continue;
                        writer.interface.writeAll(h) catch continue;
                        writer.interface.writeAll(ok_body) catch continue;
                    }
                } else {
                    _ = self.trunc_hits.fetchAdd(1, .monotonic);
                    writer.interface.writeAll("HTTP/1.1 200 OK\r\nContent-Length: 1000\r\nConnection: close\r\n\r\nabcde") catch continue;
                }
                writer.interface.flush() catch continue;
            }
        }
    };

    const listener = try http_conn.startListener("127.0.0.1", 0);
    const port = listener.socket.address.ip4.port;
    var stub: StubServer = .{ .listener = listener, .io = io };
    const srv_thread = try std.Thread.spawn(.{}, StubServer.serve, .{&stub});
    defer {
        stub.stop_srv.store(true, .release);
        const wake_addr = std.Io.net.IpAddress.parse("127.0.0.1", port) catch unreachable;
        if (std.Io.net.IpAddress.connect(&wake_addr, io, .{ .mode = .stream })) |ws| ws.close(io) else |_| {}
        srv_thread.join();
        stub.listener.deinit(io);
    }

    const entry = loop_catalog.catalogEntryFor("qwen4_moe", 40, 2048) orelse return error.SkipZigTest;
    const job = try Job.create(a, "test-retry-503", dir_path, .unset, entry, false);
    defer job.destroy();

    const flaky_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/flaky", .{port});
    defer a.free(flaky_url);
    const flaky_dest = try std.fmt.allocPrint(a, "{s}/flaky.bin", .{dir_path});
    defer a.free(flaky_dest);
    var status: ?u16 = null;
    var detail: FailDetail = .{};
    const dl = try downloadOneAttempt(a, io, job, dir_path, flaky_url, flaky_dest, false, false, .{}, &status, &detail);
    try testing.expectEqual(@as(?u16, 200), status);
    try testing.expectEqual(@as(u64, "clean-payload".len), dl.size);
    try testing.expectEqual(@as(u32, 2), stub.retry_hits.load(.monotonic));
    const got = try tmp.dir.readFileAlloc(io, "flaky.bin", a, .limited(64));
    defer a.free(got);
    try testing.expectEqualStrings("clean-payload", got);

    const trunc_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/trunc200", .{port});
    defer a.free(trunc_url);
    const trunc_dest = try std.fmt.allocPrint(a, "{s}/trunc.bin", .{dir_path});
    defer a.free(trunc_dest);
    status = null;
    detail = .{};
    try expectError(error.DownloadFailed, downloadOneAttempt(a, io, job, dir_path, trunc_url, trunc_dest, false, false, .{}, &status, &detail));
    try testing.expectEqual(@as(?u16, 200), status);
    try testing.expectEqual(@as(u32, 1), stub.trunc_hits.load(.monotonic));
    try testing.expect(std.mem.indexOf(u8, detail.slice(), "curl exit 18") != null);
    try expectError(error.FileNotFound, tmp.dir.statFile(io, "trunc.bin.part", .{}));
}
