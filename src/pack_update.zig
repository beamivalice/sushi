//! A pack's revision against the one published on Hugging Face. `config.json` carries `pack_revision.id`; a config
//! without it is a legacy pack, revision 1.0. `sushi list` and the server ask and say "update available" only when
//! the remote revision is higher; an answer that never arrived claims nothing either way.

const std = @import("std");
const log = @import("log.zig");
const runtime_state = @import("runtime_state.zig");
const hf_pull = @import("hf_pull.zig");
const update = @import("update.zig");
const download_progress = @import("download_progress.zig");
const pack_update_types = @import("pack_update_types.zig");
const http_head = @import("http_head.zig");
const FolderId = @import("folder_identity.zig").FolderId;

const Allocator = std.mem.Allocator;

pub const legacy_revision = pack_update_types.legacy_revision;
pub const Known = pack_update_types.Known;
pub const revisionOf = pack_update_types.revisionOf;
pub const compareRevisions = pack_update_types.compareRevisions;
pub const Target = pack_update_types.Target;

fn repoBasename(repo: []const u8) []const u8 {
    return repo[(std.mem.lastIndexOfScalar(u8, repo, '/') orelse return repo) + 1 ..];
}

fn pullSpec(arena: Allocator, k: Known) ?[]const u8 {
    if (k.is_default) return k.name;
    return std.fmt.allocPrint(arena, "{s}:{s}", .{ k.name, k.tag }) catch null;
}

const ManifestRepo = union(enum) {
    absent,
    invalid,
    valid: []const u8,
};

fn manifestRepo(arena: Allocator, manifest_json: []const u8) ManifestRepo {
    const Doc = struct { repo: []const u8 = "" };
    const doc = std.json.parseFromSliceLeaky(Doc, arena, manifest_json, .{ .ignore_unknown_fields = true }) catch return .absent;
    if (doc.repo.len == 0) return .absent;
    if (!download_progress.validRepo(download_progress.default_org, doc.repo)) return .invalid;
    return .{ .valid = doc.repo };
}

fn validPullTarget(pull: []const u8) bool {
    if (download_progress.validRepo(download_progress.default_org, pull)) return true;
    // Otherwise an alias or alias:tag from `known` (e.g. `deepseek-v4.1-flash`, `qwen3.8-flash-next:2.75bpw`).
    if (pull.len == 0 or pull[0] == '-' or pull[0] == '.' or pull[0] == ':' or pull[pull.len - 1] == ':') return false;
    if (std.mem.indexOf(u8, pull, "..") != null) return false;
    var colons: usize = 0;
    for (pull) |c| {
        if (c == ':') {
            colons += 1;
            if (colons > 1) return false;
            continue;
        }
        if (!std.ascii.isAlphanumeric(c) and c != '.' and c != '_' and c != '-') return false;
    }
    return true;
}

/// The repo a local pack folder came from: the pull manifest's `repo` when it names a valid `beamster/<repo>`,
/// else (when absent) the published pack whose repo basename the folder carries. A manifest with an invalid `repo`
/// is rejected without fallback.
pub fn resolveTarget(arena: Allocator, known: []const Known, folder: []const u8, manifest_json: ?[]const u8) ?Target {
    if (manifest_json) |m| switch (manifestRepo(arena, m)) {
        .valid => |repo| {
            for (known) |k| if (std.ascii.eqlIgnoreCase(k.repo, repo)) return .{ .repo = k.repo, .pull = pullSpec(arena, k) orelse return null };
            return .{ .repo = repo, .pull = repo };
        },
        .invalid => return null,
        .absent => {},
    };
    for (known) |k| {
        if (std.ascii.eqlIgnoreCase(repoBasename(k.repo), folder)) return .{ .repo = k.repo, .pull = pullSpec(arena, k) orelse return null };
    }
    return null;
}

pub const Available = pack_update_types.Available;
pub const Status = pack_update_types.Status;

pub fn decide(arena: Allocator, local: ?[]const u8, remote: ?[]const u8, target: Target) Allocator.Error!Status {
    if (!download_progress.validRepo(download_progress.default_org, target.repo)) return .unknown;
    if (!validPullTarget(target.pull)) return .unknown;
    const l = local orelse return .unknown;
    const r = remote orelse return .unknown;
    const order = compareRevisions(r, l) orelse return .unknown;
    if (order != .gt) return .current;
    return .{ .available = .{
        .local = l,
        .latest = r,
        .command = try std.fmt.allocPrint(arena, "sushi pull {s}", .{target.pull}),
        .repo = target.repo,
    } };
}

pub const listLine = pack_update_types.listLine;
pub const metaFragment = pack_update_types.metaFragment;

// ── Hugging Face credentials ────────────────────────────────────────────

pub const HfEnv = pack_update_types.HfEnv;
pub const resolveHfToken = pack_update_types.resolveHfToken;

// ── The check ───────────────────────────────────────────────────────────

const fetch_timeout_s = 5;

/// The remote `config.json` of `repo`, or null for anything but a 200 inside a few seconds: offline, a 404 and a
/// private repo without a token all read as "no answer".
pub fn fetchRemoteConfig(arena: Allocator, io: std.Io, repo: []const u8) ?[]const u8 {
    if (!download_progress.validRepo(download_progress.default_org, repo)) return null;
    const url = hf_pull.hfUrl(arena, hf_pull.endpoint(), "/{s}/resolve/main/config.json", .{repo}) catch return null;
    const U = union(enum) { got: ?[]const u8, timer: std.Io.Cancelable!void };
    var buf: [2]U = undefined;
    var sel = std.Io.Select(U).init(io, &buf);
    sel.concurrent(.got, getBody, .{ arena, io, url }) catch return getBody(arena, io, url);
    sel.concurrent(.timer, std.Io.sleep, .{ io, std.Io.Duration.fromSeconds(fetch_timeout_s), .awake }) catch {};
    const first = sel.await() catch {
        while (sel.cancel()) |_| {}
        return null;
    };
    while (sel.cancel()) |_| {}
    return switch (first) {
        .got => |r| r,
        .timer => null,
    };
}

const BodyResult = union(enum) { ok: []const u8, unauthorized, failed };

fn getBody(arena: Allocator, io: std.Io, url: []const u8) ?[]const u8 {
    const token = resolveHfToken(arena, io, HfEnv.fromProcess()) catch null;
    return getBodyWithFallback(arena, io, url, token);
}

fn getBodyWithFallback(arena: Allocator, io: std.Io, url: []const u8, token: ?[]const u8) ?[]const u8 {
    return switch (getBodyWithTokenResult(arena, io, url, token)) {
        .ok => |body| body,
        // If an expired/invalid HF token gets HTTP 401, retry once anonymously so public pack checks still succeed.
        .unauthorized => if (token != null) switch (getBodyWithTokenResult(arena, io, url, null)) {
            .ok => |body| body,
            else => null,
        } else null,
        .failed => null,
    };
}

fn defaultPortForScheme(scheme: []const u8) ?u16 {
    if (std.ascii.eqlIgnoreCase(scheme, "https")) return 443;
    if (std.ascii.eqlIgnoreCase(scheme, "http")) return 80;
    return null;
}

fn sameOrigin(a: std.Uri, b: std.Uri) bool {
    if (!std.ascii.eqlIgnoreCase(a.scheme, b.scheme)) return false;
    const pa = a.port orelse (defaultPortForScheme(a.scheme) orelse return false);
    const pb = b.port orelse (defaultPortForScheme(b.scheme) orelse return false);
    if (pa != pb) return false;
    var ha_buf: [std.Io.net.HostName.max_len]u8 = undefined;
    var hb_buf: [std.Io.net.HostName.max_len]u8 = undefined;
    const ha = (a.host orelse return false).toRaw(&ha_buf) catch return false;
    const hb = (b.host orelse return false).toRaw(&hb_buf) catch return false;
    return std.ascii.eqlIgnoreCase(ha, hb);
}

fn getBodyWithToken(arena: Allocator, io: std.Io, url: []const u8, token: ?[]const u8) ?[]const u8 {
    return switch (getBodyWithTokenResult(arena, io, url, token)) {
        .ok => |body| body,
        .unauthorized, .failed => null,
    };
}

const isRedirectStatus = @import("http_client_bridge.zig").isRedirectStatus;

fn getBodyWithTokenResult(arena: Allocator, io: std.Io, url: []const u8, token: ?[]const u8) BodyResult {
    const origin_uri = std.Uri.parse(url) catch return .failed;
    if (defaultPortForScheme(origin_uri.scheme) == null) return .failed;
    const bearer = if (token) |t| std.fmt.allocPrint(arena, "Bearer {s}", .{t}) catch return .failed else null;
    var client: std.http.Client = .{ .allocator = arena, .io = io };
    defer client.deinit();
    var cur_url: []const u8 = url;
    var hops: usize = 0;
    while (true) {
        const cur_uri = std.Uri.parse(cur_url) catch return .failed;
        if (defaultPortForScheme(cur_uri.scheme) == null) return .failed;
        const send_auth = bearer != null and sameOrigin(origin_uri, cur_uri);
        var req = client.request(.GET, cur_uri, .{
            .keep_alive = false,
            .redirect_behavior = .unhandled,
            .headers = .{
                .user_agent = .{ .override = "sushi" },
                .accept_encoding = .{ .override = "identity" },
                .authorization = if (send_auth) .{ .override = bearer.? } else .omit,
            },
        }) catch return .failed;
        defer req.deinit();
        req.sendBodiless() catch return .failed;
        var head_buf: [8 * 1024]u8 = undefined;
        var response = req.receiveHead(&head_buf) catch return .failed;
        if (isRedirectStatus(response.head.status)) {
            if (hops >= 5) return .failed;
            const loc = response.head.location orelse return .failed;
            cur_url = (http_head.resolveUrl(arena, cur_url, loc) catch return .failed) orelse return .failed;
            hops += 1;
            continue;
        }
        if (response.head.status == .unauthorized and send_auth) return .unauthorized;
        if (response.head.status != .ok) return .failed;
        var transfer_buf: [64]u8 = undefined;
        const reader = response.reader(&transfer_buf);
        var body = std.ArrayList(u8).empty;
        reader.appendRemaining(arena, &body, .limited(4 * 1024 * 1024)) catch return .failed;
        return .{ .ok = body.items };
    }
}

fn readSmall(arena: Allocator, io: std.Io, dir: []const u8, name: []const u8) ?[]const u8 {
    const path = std.fmt.allocPrint(arena, "{s}/{s}", .{ dir, name }) catch return null;
    return std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(4 * 1024 * 1024)) catch null;
}

// ── The answer, kept for a day ──────────────────────────────────────────

const day_s: i64 = 24 * 60 * 60;
const retry_s: i64 = 60 * 60;

/// What Hugging Face last said a repo's revision is.
const CacheEntry = struct { repo: []const u8, checked_at: i64, revision: []const u8 };
const Cache = struct { packs: []const CacheEntry = &.{} };

fn cachePath(buf: []u8) ?[]const u8 {
    const home = std.c.getenv("HOME") orelse return null;
    return std.fmt.bufPrint(buf, "{s}/.sushi/pack-update-check.json", .{std.mem.span(home)}) catch null;
}

fn readCache(arena: Allocator, io: std.Io, path: []const u8) Cache {
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(1024 * 1024)) catch return .{};
    return std.json.parseFromSliceLeaky(Cache, arena, text, .{ .ignore_unknown_fields = true }) catch .{};
}

var cache_mu: std.c.pthread_mutex_t = .{};

/// Replaces or adds one repo's entry; the watch threads and `sushi list` share the file.
fn remember(arena: Allocator, io: std.Io, path: []const u8, entry: CacheEntry) void {
    _ = std.c.pthread_mutex_lock(&cache_mu);
    defer _ = std.c.pthread_mutex_unlock(&cache_mu);
    var keep = std.ArrayList(CacheEntry).empty;
    for (readCache(arena, io, path).packs) |e| {
        if (!std.mem.eql(u8, e.repo, entry.repo)) keep.append(arena, e) catch return;
    }
    keep.append(arena, entry) catch return;
    update.writeJsonAtomic(arena, io, path, Cache{ .packs = keep.items }) catch |err| log.debug("[pack-update] cache write: {t}\n", .{err});
}

/// Seconds remaining before a cached check at `checked_at` expires, or null when a fresh check is due.
fn remainingWait(checked_at: i64, now: i64) ?i64 {
    if (now < checked_at) return null;
    const age: u64 = @as(u64, @bitCast(now)) -% @as(u64, @bitCast(checked_at));
    if (age >= @as(u64, @intCast(day_s))) return null;
    return day_s - @as(i64, @intCast(age));
}

/// An answer is reused for a day; one stamped in the future (a clock set back) is not.
fn due(checked_at: i64, now: i64) bool {
    return remainingWait(checked_at, now) == null;
}

const Fetch = *const fn (Allocator, std.Io, []const u8) ?[]const u8;

pub const Env = struct {
    cache_path: ?[]const u8,
    now: i64,
    fetch: Fetch = fetchRemoteConfig,
};

const Remote = struct { revision: ?[]const u8, wait_s: i64 };

/// The repo's published revision: the cached answer while it is under a day old, else a fresh look that is cached.
/// `wait_s` is how long until it is worth looking again.
fn remoteRevision(arena: Allocator, io: std.Io, repo: []const u8, env: Env) Remote {
    if (env.cache_path) |path| for (readCache(arena, io, path).packs) |e| {
        if (std.mem.eql(u8, e.repo, repo)) {
            if (remainingWait(e.checked_at, env.now)) |wait_s| return .{ .revision = e.revision, .wait_s = wait_s };
        }
    };
    const rev = revisionOf(arena, env.fetch(arena, io, repo) orelse return .{ .revision = null, .wait_s = retry_s }) orelse return .{ .revision = null, .wait_s = retry_s };
    if (env.cache_path) |path| remember(arena, io, path, .{ .repo = repo, .checked_at = env.now, .revision = rev });
    return .{ .revision = rev, .wait_s = day_s };
}

pub const Look = struct { status: Status, wait_s: i64 };

pub fn lookWith(arena: Allocator, io: std.Io, known: []const Known, pack_path: []const u8, env: Env) Look {
    const folder = std.fs.path.basename(std.mem.trimEnd(u8, pack_path, "/"));
    const target = resolveTarget(arena, known, folder, readSmall(arena, io, pack_path, ".sushi-pull.json")) orelse return .{ .status = .unknown, .wait_s = day_s };
    const local = revisionOf(arena, readSmall(arena, io, pack_path, "config.json") orelse return .{ .status = .unknown, .wait_s = retry_s });
    const remote = remoteRevision(arena, io, target.repo, env);
    return .{ .status = decide(arena, local, remote.revision, target) catch .unknown, .wait_s = remote.wait_s };
}

/// Where a local pack stands against its Hugging Face repo, asking at most once a day per repo. Never throws: any
/// failure is `.unknown`.
pub fn look(arena: Allocator, io: std.Io, known: []const Known, pack_path: []const u8) Look {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    return lookWith(arena, io, known, pack_path, .{ .cache_path = cachePath(&buf), .now = std.Io.Timestamp.now(io, .real).toSeconds() });
}

pub fn checkPack(arena: Allocator, io: std.Io, known: []const Known, pack_path: []const u8) Status {
    return look(arena, io, known, pack_path).status;
}

// ── The server's look: after a load, then once a day (the answer is kept across restarts) ──

const slot_meta_cap = 384;

const Slot = struct {
    id: FolderId = .unset,
    path: [std.fs.max_path_bytes]u8 = undefined,
    path_len: usize = 0,
    meta: [slot_meta_cap]u8 = undefined,
    meta_len: usize = 0,
    /// A watch thread reads this slot's path: its row may be cleared, its folder may not.
    watched: bool = false,
};

/// The folder's filesystem identity, never its spelling; a path that names no folder has none.
fn folderId(io: std.Io, pack_path: []const u8) ?FolderId {
    if (pack_path.len == 0 or pack_path.len > std.fs.max_path_bytes) return null;
    return FolderId.of(io, pack_path) catch null;
}

var mu: std.c.pthread_mutex_t = .{};
var enabled = false;
var auto_on = std.atomic.Value(bool).init(true);
var server_io: std.Io = undefined;
var server_known: []const Known = &.{};
var slots: std.ArrayListUnmanaged(Slot) = .empty;

/// The slot for `id`, else an empty one, adding one when every slot holds another folder: a row is never dropped.
/// Caller holds `mu`.
fn slotForLocked(id: *const FolderId) ?usize {
    var hole: ?usize = null;
    for (slots.items, 0..) |*s, i| {
        if (s.path_len == 0) {
            if (hole == null) hole = i;
        } else if (s.id.eql(id)) return i;
    }
    if (hole) |i| return i;
    slots.append(std.heap.page_allocator, .{}) catch |err| {
        log.debug("[pack-update] no slot for {s}: {t}\n", .{ std.fs.path.basename(id.bytes()), err });
        return null;
    };
    return slots.items.len - 1;
}

var wake_mu: std.Io.Mutex = .init;
var wake_cond: std.Io.Condition = .init;
var wake_ready = std.atomic.Value(bool).init(false);
var wake_io: std.Io = undefined;
const max_sleep_s: i64 = 60 * 60;

/// Called once at serve start: `on` is false under `--no-update-check`, `auto` is the settings file's choice;
/// `known` outlives the process.
fn watchAbi(ptr: [*]const u8, len: usize) callconv(.c) void {
    watch(ptr[0..len]);
}

pub fn configure(io: std.Io, on: bool, auto: bool, known: []const Known) void {
    _ = std.c.pthread_mutex_lock(&mu);
    server_io = io;
    server_known = known;
    enabled = on;
    _ = std.c.pthread_mutex_unlock(&mu);
    wake_io = io;
    wake_ready.store(true, .release);
    runtime_state.shared().pack_watch_fn = if (on) watchAbi else null;
    setAuto(auto);
}

/// The settings page flips this; each watch thread waits on `wake_cond` so toggles apply immediately.
pub fn setAuto(on: bool) void {
    if (wake_ready.load(.acquire)) {
        const io = wake_io;
        wake_mu.lockUncancelable(io);
        auto_on.store(on, .release);
        wake_cond.broadcast(io);
        wake_mu.unlock(io);
    } else {
        auto_on.store(on, .release);
    }
}

pub fn autoOn() bool {
    return auto_on.load(.acquire);
}

/// Whether a loop wakes into a look; a `next_at` more than a day ahead is a clock set back.
fn looksNow(on: bool, now: i64, next_at: i64) bool {
    if (!on) return false;
    if (now >= next_at) return true;
    const rem: u64 = @as(u64, @bitCast(next_at)) -% @as(u64, @bitCast(now));
    return rem > @as(u64, @intCast(day_s));
}

/// Seconds until the next wake, or null to park while automatic checks are off.
/// Capped at 1 h so wall-clock jumps and suspend/resume still re-check promptly.
fn nextWatchSleepSecs(on: bool, now: i64, next_at: i64) ?i64 {
    if (!on) return null;
    if (looksNow(true, now, next_at)) return 0;
    const rem: u64 = @as(u64, @bitCast(next_at)) -% @as(u64, @bitCast(now));
    return std.math.clamp(@as(i64, @intCast(rem)), 1, max_sleep_s);
}

/// False under `--no-update-check`.
pub fn checksOn() bool {
    _ = std.c.pthread_mutex_lock(&mu);
    defer _ = std.c.pthread_mutex_unlock(&mu);
    return enabled;
}

/// Whether the server may ask Hugging Face on its own: off under `--no-update-check` and under the settings'
/// `pack_update_check: false`. A request the user makes (Check, Download) asks either way.
pub fn autoChecksOn() bool {
    return checksOn() and autoOn();
}

/// Starts watching a loaded pack's folder (once per folder) on a detached thread: never the inference thread.
pub fn watch(pack_path: []const u8) void {
    _ = std.c.pthread_mutex_lock(&mu);
    defer _ = std.c.pthread_mutex_unlock(&mu);
    if (!enabled) return;
    const id = folderId(server_io, pack_path) orelse return;
    for (slots.items) |*s| if (s.path_len != 0 and s.watched and s.id.eql(&id)) return;
    const i = slotForLocked(&id) orelse return;
    var s = &slots.items[i];
    if (s.path_len == 0) {
        @memcpy(s.path[0..pack_path.len], pack_path);
        s.path_len = pack_path.len;
        s.id = id;
    }
    s.watched = true;
    const t = std.Thread.spawn(.{}, watchLoop, .{i}) catch |err| {
        s.watched = false;
        if (s.meta_len == 0) {
            s.path_len = 0;
            s.id = .unset;
        }
        log.debug("[pack-update] watch thread: {t}\n", .{err});
        return;
    };
    t.detach();
}

/// Sleeps until the next due look (at most 1 h) or parks indefinitely while off; `setAuto` wakes it at once.
fn watchLoop(i: usize) void {
    var next_at: i64 = 0;
    while (true) {
        _ = std.c.pthread_mutex_lock(&mu);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = path_buf[0..slots.items[i].path_len];
        @memcpy(path, slots.items[i].path[0..path.len]);
        const io = server_io;
        const known = server_known;
        _ = std.c.pthread_mutex_unlock(&mu);

        const now = std.Io.Timestamp.now(io, .real).toSeconds();
        if (looksNow(autoOn(), now, next_at)) {
            var arena_state: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
            defer arena_state.deinit();
            const l = look(arena_state.allocator(), io, known, path);
            record(io, path, l.status);
            if (l.status == .available) log.info("[pack-update] {s}: revision {s} is available (you have {s}): run `{s}`\n", .{ std.fs.path.basename(path), l.status.available.latest, l.status.available.local, l.status.available.command });
            next_at = now +| @max(l.wait_s, 60);
        }
        wake_mu.lockUncancelable(io);
        const sleep_s = nextWatchSleepSecs(autoOn(), std.Io.Timestamp.now(io, .real).toSeconds(), next_at);
        if (sleep_s) |s| {
            if (s > 0) wake_cond.waitTimeout(io, &wake_mu, .{ .duration = .{ .raw = .fromSeconds(s), .clock = .awake } }) catch {};
        } else {
            wake_cond.waitUncancelable(io, &wake_mu);
        }
        wake_mu.unlock(io);
    }
}

/// Publishes what a look found for the pack at `pack_path`, for `rowFragment`. A row with nothing to say
/// (`.current`, `.unknown`) frees the folder's slot; a watched folder keeps the slot its thread reads.
pub fn record(io: std.Io, pack_path: []const u8, st: Status) void {
    const id = folderId(io, pack_path) orelse return;
    var tmp: [slot_meta_cap]u8 = undefined;
    var w = std.Io.Writer.fixed(&tmp);
    const n = if (metaFragment(&w, st)) |_| w.buffered().len else |_| 0;
    _ = std.c.pthread_mutex_lock(&mu);
    defer _ = std.c.pthread_mutex_unlock(&mu);
    if (n == 0) {
        for (slots.items) |*s| {
            if (s.path_len == 0 or !s.id.eql(&id)) continue;
            s.meta_len = 0;
            if (!s.watched) {
                s.path_len = 0;
                s.id = .unset;
            }
        }
        return;
    }
    const i = slotForLocked(&id) orelse return;
    var s = &slots.items[i];
    if (s.path_len == 0) {
        @memcpy(s.path[0..pack_path.len], pack_path);
        s.path_len = pack_path.len;
        s.id = id;
    }
    @memcpy(s.meta[0..n], tmp[0..n]);
    s.meta_len = n;
}

/// The `,"pack_update":{...}` fragment for the `/v1/models` row of the pack at `pack_path`; empty when the last
/// look found no update or none has answered. Caller frees.
pub fn rowFragment(io: std.Io, allocator: Allocator, pack_path: []const u8) Allocator.Error![]u8 {
    const id = folderId(io, pack_path) orelse return allocator.dupe(u8, "");
    _ = std.c.pthread_mutex_lock(&mu);
    defer _ = std.c.pthread_mutex_unlock(&mu);
    for (slots.items) |*s| {
        if (s.path_len != 0 and s.id.eql(&id)) return allocator.dupe(u8, s.meta[0..s.meta_len]);
    }
    return allocator.dupe(u8, "");
}

const testing = std.testing;

/// Tests only: the table is process-global, so each test starts and ends with no row.
fn resetSlotsForTest() void {
    _ = std.c.pthread_mutex_lock(&mu);
    defer _ = std.c.pthread_mutex_unlock(&mu);
    slots.clearRetainingCapacity();
}

const test_known = [_]Known{
    .{ .name = "alpha", .tag = "2.75bpw", .repo = "beamster/Alpha-Sushi-STQ-2.75bpw", .is_default = true },
    .{ .name = "alpha", .tag = "4bpw", .repo = "beamster/Alpha-Sushi-4bpw", .is_default = false },
    .{ .name = "beta", .tag = "1.75bpw", .repo = "beamster/Beta-1017-Sushi-1.75bpw", .is_default = true },
};

test "revision: a config without pack_revision is legacy 1.0, a stamped one carries its id" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    try testing.expectEqualStrings("1.0", revisionOf(a, "{\"model_type\":\"beta_arch\"}").?);
    try testing.expectEqualStrings("2.0", revisionOf(a, "{\"model_type\":\"x\",\"pack_revision\":{\"id\":\"2.0\",\"unstamped\":[\"a\"]}}").?);
    try testing.expectEqualStrings("1.0", revisionOf(a, "{\"pack_revision\":{\"unstamped\":[]}}").?);
    try testing.expect(revisionOf(a, "<html>not json") == null);
}

test "revision: dotted numbers compare per segment, so 1.10 is above 1.9" {
    try testing.expectEqual(std.math.Order.gt, compareRevisions("2.0", "1.0").?);
    try testing.expectEqual(std.math.Order.gt, compareRevisions("1.10", "1.9").?);
    try testing.expectEqual(std.math.Order.eq, compareRevisions("2", "2.0").?);
    try testing.expectEqual(std.math.Order.lt, compareRevisions("1.0", "1.0.1").?);
    try testing.expect(compareRevisions("2.x", "1.0") == null);
    try testing.expect(compareRevisions("", "1.0") == null);
}

test "target: the manifest's repo wins, else the folder's name picks the published pack" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const by_name = resolveTarget(a, &test_known, "Beta-1017-Sushi-1.75bpw", null).?;
    try testing.expectEqualStrings("beamster/Beta-1017-Sushi-1.75bpw", by_name.repo);
    try testing.expectEqualStrings("beta", by_name.pull);
    const lower = resolveTarget(a, &test_known, "beta-1017-sushi-1.75bpw", null).?;
    try testing.expectEqualStrings("beta", lower.pull);
    const tagged = resolveTarget(a, &test_known, "my-copy", "{\"repo\":\"beamster/Alpha-Sushi-4bpw\"}").?;
    try testing.expectEqualStrings("alpha:4bpw", tagged.pull);
    const unlisted = resolveTarget(a, &test_known, "my-copy", "{\"repo\":\"beamster/Other-Pack\"}").?;
    try testing.expectEqualStrings("beamster/Other-Pack", unlisted.pull);
    try testing.expect(resolveTarget(a, &test_known, "my-copy", null) == null);
    try testing.expect(resolveTarget(a, &test_known, "my-copy", "{\"other\":1}") == null);
    const fallthrough = resolveTarget(a, &test_known, "Alpha-Sushi-4bpw", "not json").?;
    try testing.expectEqualStrings("alpha:4bpw", fallthrough.pull);
}

test "target and decide: malicious or non-beamster repo strings in manifest or target are rejected" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const bad_repos = [_][]const u8{
        "beamster/foo; rm -rf /",
        "beamster/..",
        "beamster/.",
        "beamster/a..b",
        "beamster/foo\nrm -rf /",
        "beamster/foo\rbar",
        "beamster/foo\"bar",
        "beamster/foo'bar",
        "beamster/$(id)",
        "beamster/`id`",
        "beamster/a b",
        "beamster/a/b",
        "other/Pack",
        "beamster/",
        "plain-name",
    };

    for (bad_repos) |bad| {
        const manifest = try std.json.Stringify.valueAlloc(a, .{ .repo = bad }, .{});
        // Rejected both for unknown folders and even when folder basename matches a known pack.
        try testing.expect(resolveTarget(a, &test_known, "my-copy", manifest) == null);
        try testing.expect(resolveTarget(a, &test_known, "Alpha-Sushi-4bpw", manifest) == null);
        // `decide` refuses to format a pull command for an invalid repo.
        try testing.expect((try decide(a, "1.0", "2.0", .{ .repo = bad, .pull = bad })) == .unknown);
        try testing.expect((try decide(a, "1.0", "2.0", .{ .repo = bad, .pull = "beta" })) == .unknown);
    }

    for ([_][]const u8{
        "beamster/foo; rm -rf /",
        "beamster/..",
        "beamster/.",
        "beamster/a..b",
        "beamster/foo\nrm -rf /",
        "beamster/foo\rbar",
        "beamster/foo\"bar",
        "beamster/foo'bar",
        "beamster/$(id)",
        "beamster/`id`",
        "beamster/a b",
        "beamster/a/b",
        "other/Pack",
        "beamster/",
        "-flag",
        "alpha:4bpw;id",
        "alpha::4bpw",
        "",
    }) |bad_pull| {
        try testing.expect((try decide(a, "1.0", "2.0", .{ .repo = "beamster/Valid-Pack", .pull = bad_pull })) == .unknown);
    }

    // Valid beamster/<repo> packs and aliases continue to work.
    const valid = resolveTarget(a, &test_known, "my-copy", "{\"repo\":\"beamster/Valid-Pack_1.0\"}").?;
    try testing.expectEqualStrings("beamster/Valid-Pack_1.0", valid.repo);
    try testing.expectEqualStrings("beamster/Valid-Pack_1.0", valid.pull);
    const up = try decide(a, "1.0", "2.0", valid);
    try testing.expectEqualStrings("sushi pull beamster/Valid-Pack_1.0", up.available.command);
}

test "decide: only a higher remote claims an update; a missing side claims nothing" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const t: Target = .{ .repo = "beamster/X", .pull = "beta" };
    const up = try decide(a, "1.0", "2.0", t);
    try testing.expectEqualStrings("2.0", up.available.latest);
    try testing.expectEqualStrings("1.0", up.available.local);
    try testing.expectEqualStrings("sushi pull beta", up.available.command);
    try testing.expect((try decide(a, "2.0", "2.0", t)) == .current);
    try testing.expect((try decide(a, "2.0", "1.0", t)) == .current);
    try testing.expect((try decide(a, null, "2.0", t)) == .unknown);
    try testing.expect((try decide(a, "1.0", null, t)) == .unknown);
    try testing.expect((try decide(a, "1.0", "garbage", t)) == .unknown);
}

test "rows: the list line and the /v1/models fragment appear for an update only" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const up = try decide(a, "1.0", "2.0", .{ .repo = "beamster/X", .pull = "beta" });
    var buf: [512]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try listLine(&w, up.available);
    try testing.expectEqualStrings("update available: 2.0 (you have 1.0) — sushi pull beta\n", w.buffered());
    w = std.Io.Writer.fixed(&buf);
    try metaFragment(&w, up);
    try testing.expectEqualStrings(",\"pack_update\":{\"current\":\"1.0\",\"latest\":\"2.0\",\"command\":\"sushi pull beta\",\"repo\":\"beamster/X\"}", w.buffered());
    w = std.Io.Writer.fixed(&buf);
    try metaFragment(&w, .current);
    try metaFragment(&w, .unknown);
    try testing.expectEqual(@as(usize, 0), w.buffered().len);
}

var test_fetches: usize = 0;
var test_body: ?[]const u8 = null;

fn countingFetch(_: Allocator, _: std.Io, _: []const u8) ?[]const u8 {
    test_fetches += 1;
    return test_body;
}

fn tmpCachePath(tmp: *testing.TmpDir, arena: Allocator) ![]const u8 {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    return std.fmt.allocPrint(arena, "{s}/.sushi/pack-update-check.json", .{dir});
}

test "cache: Hugging Face is asked once a day per repo, across restarts, and a failed look is retried within the hour" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmpCachePath(&tmp, a);
    const io = testing.io;
    test_fetches = 0;
    test_body = "{\"pack_revision\":{\"id\":\"2.0\"}}";
    const at = struct {
        fn env(p: []const u8, now: i64) Env {
            return .{ .cache_path = p, .now = now, .fetch = countingFetch };
        }
    }.env;

    const first = remoteRevision(a, io, "o/a", at(path, 1_000));
    try testing.expectEqualStrings("2.0", first.revision.?);
    try testing.expectEqual(day_s, first.wait_s);
    try testing.expectEqual(@as(usize, 1), test_fetches);

    // A restart an hour later reads the cache and waits out the rest of the day.
    const again = remoteRevision(a, io, "o/a", at(path, 1_000 + 3_600));
    try testing.expectEqualStrings("2.0", again.revision.?);
    try testing.expectEqual(day_s - 3_600, again.wait_s);
    try testing.expectEqual(@as(usize, 1), test_fetches);

    // Another repo has its own entry; the first stays.
    _ = remoteRevision(a, io, "o/b", at(path, 1_000 + 3_600));
    try testing.expectEqual(@as(usize, 2), test_fetches);
    _ = remoteRevision(a, io, "o/a", at(path, 1_000 + 7_200));
    try testing.expectEqual(@as(usize, 2), test_fetches);

    // A day on, it asks again.
    test_body = "{\"pack_revision\":{\"id\":\"2.1\"}}";
    const next = remoteRevision(a, io, "o/a", at(path, 1_000 + day_s));
    try testing.expectEqualStrings("2.1", next.revision.?);
    try testing.expectEqual(@as(usize, 3), test_fetches);

    // No answer claims nothing, leaves the cache alone and is retried within the hour.
    test_body = null;
    const down = remoteRevision(a, io, "o/a", at(path, 1_000 + 2 * day_s));
    try testing.expect(down.revision == null);
    try testing.expectEqual(retry_s, down.wait_s);
    try testing.expectEqualStrings("2.1", remoteRevision(a, io, "o/a", at(path, 1_000 + day_s + 5)).revision.?);

    // A clock set back does not hold a stale answer.
    test_body = "{\"pack_revision\":{\"id\":\"3.0\"}}";
    try testing.expectEqualStrings("3.0", remoteRevision(a, io, "o/a", at(path, 10)).revision.?);
}

test "cache: a missing or unreadable file is an empty cache, and no path means no cache" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmpCachePath(&tmp, a);
    try testing.expectEqual(@as(usize, 0), readCache(a, testing.io, path).packs.len);
    try tmp.dir.createDirPath(testing.io, ".sushi");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = ".sushi/pack-update-check.json", .data = "not json" });
    try testing.expectEqual(@as(usize, 0), readCache(a, testing.io, path).packs.len);
    test_fetches = 0;
    test_body = "{}";
    const r = remoteRevision(a, testing.io, "o/a", .{ .cache_path = null, .now = 5, .fetch = countingFetch });
    try testing.expectEqualStrings("1.0", r.revision.?);
    _ = remoteRevision(a, testing.io, "o/a", .{ .cache_path = null, .now = 6, .fetch = countingFetch });
    try testing.expectEqual(@as(usize, 2), test_fetches);
}

test "look: a pack's status comes from the cached remote revision" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmpCachePath(&tmp, a);
    try tmp.dir.createDirPath(testing.io, "beta-pack");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "beta-pack/config.json", .data = "{\"pack_revision\":{\"id\":\"1.0\"}}" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "beta-pack/.sushi-pull.json", .data = "{\"repo\":\"beamster/Beta-1017-Sushi-1.75bpw\"}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const pack = try std.fmt.allocPrint(a, "{s}/beta-pack", .{buf[0..try tmp.dir.realPath(testing.io, &buf)]});
    test_fetches = 0;
    test_body = "{\"pack_revision\":{\"id\":\"2.0\"}}";
    const env: Env = .{ .cache_path = path, .now = 50, .fetch = countingFetch };
    const l = lookWith(a, testing.io, &test_known, pack, env);
    try testing.expectEqualStrings("2.0", l.status.available.latest);
    try testing.expectEqualStrings("sushi pull beta", l.status.available.command);
    test_body = null;
    const cached = lookWith(a, testing.io, &test_known, pack, env);
    try testing.expectEqualStrings("2.0", cached.status.available.latest);
    try testing.expectEqual(@as(usize, 1), test_fetches);
}

test "toggle: the published switch gates the watch loop's look" {
    defer setAuto(true);
    try testing.expect(autoOn());
    try testing.expect(looksNow(autoOn(), 100, 100));
    setAuto(false);
    try testing.expect(!autoOn());
    try testing.expect(!looksNow(autoOn(), 1_000_000, 0));
    setAuto(true);
    try testing.expect(looksNow(autoOn(), 1_000_000, 0));
    try testing.expect(!looksNow(true, 99, 100));
    try testing.expect(looksNow(true, 100, 100 + 2 * day_s));
}

test "pack update: a ninth folder recorded still reaches its row" {
    const io = testing.io;
    var paths: [9][]u8 = undefined;
    for (&paths, 0..) |*p, i| p.* = try std.fmt.allocPrint(testing.allocator, "/packs/pack-{d}", .{i});
    defer for (paths) |p| testing.allocator.free(p);
    defer resetSlotsForTest();
    const up: Status = .{ .available = .{ .local = "1.0", .latest = "2.0", .command = "sushi pull x", .repo = "org/x" } };
    // Every folder finished a download (`.current`) and is then published with an update: more than the eight
    // published packs, so a `.current` that holds a slot hides a ninth folder's row.
    for (paths) |p| {
        record(io, p, .current);
        record(io, p, up);
    }
    for (paths, 0..) |p, i| {
        const row = try rowFragment(io, testing.allocator, p);
        defer testing.allocator.free(row);
        if (row.len == 0) {
            std.debug.print("folder {d}'s available update has no row\n", .{i});
            return error.SlotDropped;
        }
    }
}

test "pack update: a finished update clears the row of the folder loaded under another spelling" {
    const io = testing.io;
    // The loaded entry's path as the registry walked it, and the catalog spelling a finished pull records under.
    const loaded = "/packs/./beamster/Pack";
    const recorded = "/packs/beamster/Pack";
    defer resetSlotsForTest();
    record(io, loaded, .{ .available = .{ .local = "1.0", .latest = "2.0", .command = "sushi pull x", .repo = "beamster/Pack" } });
    record(io, recorded, .current);
    // A finished pull leaves the pack at the published revision: its /v1/models row stops naming an update.
    const row = try rowFragment(io, testing.allocator, loaded);
    defer testing.allocator.free(row);
    try testing.expectEqual(@as(usize, 0), row.len);
}

test "pack update: two spellings of one pack folder are one slot" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "Pack-Sushi-3bpw");
    try tmp.dir.createDirPath(io, "Other-Sushi-3bpw");
    var p: [std.fs.max_path_bytes]u8 = undefined;
    const root = p[0..try tmp.dir.realPath(io, &p)];
    const given = try std.fmt.allocPrint(testing.allocator, "{s}/Pack-Sushi-3bpw", .{root});
    defer testing.allocator.free(given);
    record(io, given, .{ .available = .{ .local = "1.0", .latest = "2.0", .command = "sushi pull x", .repo = "org/x" } });
    defer record(io, given, .current);
    const slashed = try std.fmt.allocPrint(testing.allocator, "{s}//Pack-Sushi-3bpw/", .{root});
    defer testing.allocator.free(slashed);
    const got = try rowFragment(io, testing.allocator, slashed);
    defer testing.allocator.free(got);
    try testing.expect(got.len > 0);
    const elsewhere = try std.fmt.allocPrint(testing.allocator, "{s}/Other-Sushi-3bpw", .{root});
    defer testing.allocator.free(elsewhere);
    const none = try rowFragment(io, testing.allocator, elsewhere);
    defer testing.allocator.free(none);
    try testing.expectEqual(@as(usize, 0), none.len);
    // Another case is the same folder only where the volume folds case.
    if (tmp.dir.access(io, "pack-sushi-3bpw", .{})) |_| {
        const folded = try std.fmt.allocPrint(testing.allocator, "{s}/pack-sushi-3bpw", .{root});
        defer testing.allocator.free(folded);
        const same = try rowFragment(io, testing.allocator, folded);
        defer testing.allocator.free(same);
        try testing.expect(same.len > 0);
    } else |_| {}
}

test "pack update: nextWatchSleepSecs parks when off, caps at 1 h when waiting, and wakes immediately when due" {
    try testing.expectEqual(@as(?i64, null), nextWatchSleepSecs(false, 1000, 2000));
    try testing.expectEqual(@as(?i64, 0), nextWatchSleepSecs(true, 2000, 2000));
    try testing.expectEqual(@as(?i64, 0), nextWatchSleepSecs(true, 1000, 1000 + day_s + 1));
    try testing.expectEqual(@as(?i64, 45), nextWatchSleepSecs(true, 1000, 1045));
    try testing.expectEqual(@as(?i64, max_sleep_s), nextWatchSleepSecs(true, 1000, 1000 + day_s));
}

fn bindLoopbackForTest() !struct { fd: c_int, port: u16 } {
    const fd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    errdefer _ = std.c.close(fd);
    var addr: std.c.sockaddr.in = .{ .port = 0, .addr = std.mem.nativeToBig(u32, 0x7f000001) };
    var len: std.c.socklen_t = @sizeOf(@TypeOf(addr));
    if (std.c.bind(fd, @ptrCast(&addr), len) != 0) return error.BindFailed;
    if (std.c.listen(fd, 4) != 0) return error.ListenFailed;
    if (std.c.getsockname(fd, @ptrCast(&addr), &len) != 0) return error.SocknameFailed;
    return .{ .fd = fd, .port = std.mem.bigToNative(u16, addr.port) };
}

test "pack update: cross-origin redirect strips Authorization while same-origin redirect preserves it" {
    const a = testing.allocator;
    const io = testing.io;
    const origin_srv = try bindLoopbackForTest();
    defer _ = std.c.close(origin_srv.fd);
    const target_srv = try bindLoopbackForTest();
    defer _ = std.c.close(target_srv.fd);

    const Capture = struct {
        fd: c_int,
        response: []const u8,
        req_buf: [2048]u8 = undefined,
        req_len: usize = 0,
        fn serveOne(self: *@This()) void {
            const c = std.c.accept(self.fd, null, null);
            if (c < 0) return;
            defer _ = std.c.close(c);
            while (self.req_len < self.req_buf.len) {
                const n = std.c.read(c, self.req_buf[self.req_len..].ptr, self.req_buf.len - self.req_len);
                if (n <= 0) break;
                self.req_len += @intCast(n);
                if (std.mem.indexOf(u8, self.req_buf[0..self.req_len], "\r\n\r\n") != null) break;
            }
            var off: usize = 0;
            while (off < self.response.len) {
                const w = std.c.write(c, self.response[off..].ptr, self.response.len - off);
                if (w <= 0) break;
                off += @intCast(w);
            }
        }
        fn headers(self: *const @This()) []const u8 {
            return self.req_buf[0..self.req_len];
        }
    };

    // 1. Cross-origin redirect (origin_srv -> target_srv, distinct port = distinct origin) MUST strip Authorization.
    const redirect_resp = try std.fmt.allocPrint(a, "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{d}/config.json\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", .{target_srv.port});
    defer a.free(redirect_resp);
    const ok_resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 30\r\nConnection: close\r\n\r\n{\"pack_revision\":{\"id\":\"2.0\"}}";

    var cap_origin: Capture = .{ .fd = origin_srv.fd, .response = redirect_resp };
    var cap_target: Capture = .{ .fd = target_srv.fd, .response = ok_resp };
    const t1 = try std.Thread.spawn(.{}, Capture.serveOne, .{&cap_origin});
    const t2 = try std.Thread.spawn(.{}, Capture.serveOne, .{&cap_target});

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const start_url = try std.fmt.allocPrint(arena_state.allocator(), "http://127.0.0.1:{d}/repo/resolve/main/config.json", .{origin_srv.port});
    const body = getBodyWithToken(arena_state.allocator(), io, start_url, "hf_secret_test_token") orelse return error.TestExpectedBody;
    t1.join();
    t2.join();

    try testing.expectEqualStrings("{\"pack_revision\":{\"id\":\"2.0\"}}", body);
    try testing.expect(std.mem.indexOf(u8, cap_origin.headers(), "Bearer hf_secret_test_token") != null);
    try testing.expect(std.mem.indexOf(u8, cap_target.headers(), "hf_secret_test_token") == null);
    try testing.expect(@import("http_head.zig").value(cap_target.headers(), "authorization") == null);

    // 2. Same-origin relative redirect MUST still carry Authorization.
    const same_redir = "HTTP/1.1 302 Found\r\nLocation: /final/config.json\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    var cap_hop1: Capture = .{ .fd = origin_srv.fd, .response = same_redir };
    var cap_hop2: Capture = .{ .fd = origin_srv.fd, .response = ok_resp };
    const t3 = try std.Thread.spawn(.{}, struct {
        fn run(h1: *Capture, h2: *Capture) void {
            h1.serveOne();
            h2.serveOne();
        }
    }.run, .{ &cap_hop1, &cap_hop2 });
    const same_body = getBodyWithToken(arena_state.allocator(), io, start_url, "hf_secret_test_token") orelse return error.TestExpectedBody;
    t3.join();
    try testing.expectEqualStrings("{\"pack_revision\":{\"id\":\"2.0\"}}", same_body);
    try testing.expect(std.mem.indexOf(u8, cap_hop2.headers(), "Bearer hf_secret_test_token") != null);
}

test "M-09: resolveHfToken returns null when HOME and HF_* are all unset instead of reading /tmp" {
    const got = try resolveHfToken(testing.allocator, testing.io, .{});
    try testing.expectEqual(@as(?[]u8, null), got);
}

test "pack update: due, remoteRevision, and watch sleep handle extreme i64 timestamps without overflow" {
    const min_i64 = std.math.minInt(i64);
    const max_i64 = std.math.maxInt(i64);

    try testing.expect(due(min_i64, 1_700_000_000));
    try testing.expect(due(max_i64, 1_700_000_000));
    try testing.expect(due(min_i64, max_i64));
    try testing.expect(!due(max_i64 - 100, max_i64));
    try testing.expectEqual(@as(?i64, day_s - 100), remainingWait(max_i64 - 100, max_i64));

    try testing.expect(looksNow(true, min_i64, max_i64));
    try testing.expect(looksNow(true, max_i64, min_i64));
    try testing.expectEqual(@as(?i64, 0), nextWatchSleepSecs(true, min_i64, max_i64));
    try testing.expectEqual(@as(?i64, 0), nextWatchSleepSecs(true, max_i64, min_i64));
    try testing.expectEqual(@as(?i64, 100), nextWatchSleepSecs(true, max_i64 - 100, max_i64));

    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmpCachePath(&tmp, a);
    try tmp.dir.createDirPath(testing.io, ".sushi");

    // 1) Malformed cache with minInt(i64) triggers a fresh fetch without panicking.
    const min_json = try std.fmt.allocPrint(a, "{{\"packs\":[{{\"repo\":\"beamster/X\",\"checked_at\":{d},\"revision\":\"1.0\"}}]}}", .{min_i64});
    try tmp.dir.writeFile(testing.io, .{ .sub_path = ".sushi/pack-update-check.json", .data = min_json });
    test_fetches = 0;
    test_body = "{\"pack_revision\":{\"id\":\"2.0\"}}";
    const from_min = remoteRevision(a, testing.io, "beamster/X", .{ .cache_path = path, .now = 1_700_000_000, .fetch = countingFetch });
    try testing.expectEqualStrings("2.0", from_min.revision.?);
    try testing.expectEqual(@as(usize, 1), test_fetches);

    // 2) Malformed cache with maxInt(i64) also triggers a fresh fetch without panicking.
    const max_json = try std.fmt.allocPrint(a, "{{\"packs\":[{{\"repo\":\"beamster/X\",\"checked_at\":{d},\"revision\":\"1.0\"}}]}}", .{max_i64});
    try tmp.dir.writeFile(testing.io, .{ .sub_path = ".sushi/pack-update-check.json", .data = max_json });
    const from_max = remoteRevision(a, testing.io, "beamster/X", .{ .cache_path = path, .now = 1_700_000_000, .fetch = countingFetch });
    try testing.expectEqualStrings("2.0", from_max.revision.?);
    try testing.expectEqual(@as(usize, 2), test_fetches);

    // 3) Cached entry near maxInt(i64) when now == maxInt(i64) computes wait_s without overflowing `checked_at + day_s`.
    const near_max_json = try std.fmt.allocPrint(a, "{{\"packs\":[{{\"repo\":\"beamster/X\",\"checked_at\":{d},\"revision\":\"2.5\"}}]}}", .{max_i64 - 100});
    try tmp.dir.writeFile(testing.io, .{ .sub_path = ".sushi/pack-update-check.json", .data = near_max_json });
    const cached_near_max = remoteRevision(a, testing.io, "beamster/X", .{ .cache_path = path, .now = max_i64, .fetch = countingFetch });
    try testing.expectEqualStrings("2.5", cached_near_max.revision.?);
    try testing.expectEqual(day_s - 100, cached_near_max.wait_s);
    try testing.expectEqual(@as(usize, 2), test_fetches);
}

test "issue #1601: pack update retries anonymously when HF token gets HTTP 401 on a public repo" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = testing.io;

    const srv_addr = std.Io.net.IpAddress.parseIp4("127.0.0.1", 0) catch unreachable;
    var server = try srv_addr.listen(io, .{ .reuse_address = true });
    defer server.deinit(io);
    const port = server.socket.address.getPort();

    const Stub = struct {
        s: *std.Io.net.Server,
        io_ctx: std.Io,
        stop: std.atomic.Value(bool) = .init(false),
        hits: std.atomic.Value(u32) = .init(0),
        anon_hits: std.atomic.Value(u32) = .init(0),

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                var stream = self.s.accept(self.io_ctx) catch break;
                defer stream.close(self.io_ctx);
                if (self.stop.load(.acquire)) break;
                var rbuf: [2048]u8 = undefined;
                var reader = stream.reader(self.io_ctx, &rbuf);
                var req_buf: [2048]u8 = undefined;
                var len: usize = 0;
                while (len < req_buf.len) {
                    const line = reader.interface.takeDelimiter('\n') catch break orelse break;
                    const take = @min(line.len, req_buf.len - len);
                    @memcpy(req_buf[len..][0..take], line[0..take]);
                    len += take;
                    if (line.len == 0 or (line.len == 1 and line[0] == '\r')) break;
                }
                if (len == 0) continue;
                _ = self.hits.fetchAdd(1, .monotonic);
                const req = req_buf[0..len];
                const has_auth = std.mem.indexOf(u8, req, "Bearer expired-tok") != null;
                const has_any_auth = std.mem.indexOf(u8, req, "Authorization:") != null or
                    std.mem.indexOf(u8, req, "authorization:") != null;
                if (!has_any_auth) _ = self.anon_hits.fetchAdd(1, .monotonic);
                const resp: []const u8 = if (std.mem.indexOf(u8, req, "/redir-start") != null)
                    "HTTP/1.1 302 Found\r\nLocation: /beamster/Pub/resolve/main/config.json\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                else if (has_auth)
                    "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                else if (std.mem.indexOf(u8, req, "/beamster/Priv/") != null)
                    "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                else
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 26\r\nConnection: close\r\n\r\n{\"pack_revision\":{\"id\":1}}";
                var wbuf: [256]u8 = undefined;
                var writer = stream.writer(self.io_ctx, &wbuf);
                writer.interface.writeAll(resp) catch {};
                writer.interface.flush() catch {};
            }
        }
    };

    var stub: Stub = .{ .s = &server, .io_ctx = io };
    const th = try std.Thread.spawn(.{}, Stub.run, .{&stub});
    defer {
        stub.stop.store(true, .release);
        const wake = std.Io.net.IpAddress.parseIp4("127.0.0.1", port) catch unreachable;
        if (std.Io.net.IpAddress.connect(&wake, io, .{ .mode = .stream })) |ws| ws.close(io) else |_| {}
        th.join();
    }

    // 1. Direct 401 with expired token -> automatic anonymous retry succeeds on public repo without Authorization header.
    const pub_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/beamster/Pub/resolve/main/config.json", .{port});
    const got_pub = getBodyWithFallback(a, io, pub_url, "expired-tok") orelse return error.TestExpectedBody;
    try testing.expectEqualStrings("{\"pack_revision\":{\"id\":1}}", got_pub);
    try testing.expectEqual(@as(u32, 2), stub.hits.load(.monotonic));
    try testing.expectEqual(@as(u32, 1), stub.anon_hits.load(.monotonic));

    // 2. Same-origin 302 -> 401 with expired token -> automatic anonymous retry succeeds.
    const redir_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/redir-start", .{port});
    const got_redir = getBodyWithFallback(a, io, redir_url, "expired-tok") orelse return error.TestExpectedBody;
    try testing.expectEqualStrings("{\"pack_revision\":{\"id\":1}}", got_redir);

    // 3. Private repo (401 auth -> 403 anon) returns null cleanly.
    const priv_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/beamster/Priv/resolve/main/config.json", .{port});
    try testing.expectEqual(@as(?[]const u8, null), getBodyWithFallback(a, io, priv_url, "expired-tok"));
}

test "pack_update: 304 Not Modified without Location is not treated as a redirect" {
    try testing.expect(isRedirectStatus(.moved_permanently));
    try testing.expect(isRedirectStatus(.found));
    try testing.expect(isRedirectStatus(.see_other));
    try testing.expect(isRedirectStatus(.temporary_redirect));
    try testing.expect(isRedirectStatus(.permanent_redirect));
    try testing.expect(!isRedirectStatus(.not_modified));
    try testing.expect(!isRedirectStatus(.multiple_choice));
    try testing.expect(!isRedirectStatus(.use_proxy));
    try testing.expect(!isRedirectStatus(.ok));

    const a = testing.allocator;
    const io = testing.io;
    const srv = try bindLoopbackForTest();
    defer _ = std.c.close(srv.fd);

    const Srv = struct {
        fd: c_int,
        hits: std.atomic.Value(u32) = .init(0),
        fn run(self: *@This()) void {
            const c = std.c.accept(self.fd, null, null);
            if (c < 0) return;
            defer _ = std.c.close(c);
            var req: [1024]u8 = undefined;
            _ = std.c.read(c, &req, req.len);
            _ = self.hits.fetchAdd(1, .monotonic);
            const resp = "HTTP/1.1 304 Not Modified\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n";
            var off: usize = 0;
            while (off < resp.len) {
                const w = std.c.write(c, resp[off..].ptr, resp.len - off);
                if (w <= 0) break;
                off += @intCast(w);
            }
        }
    };
    var state: Srv = .{ .fd = srv.fd };
    const th = try std.Thread.spawn(.{}, Srv.run, .{&state});
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const url = try std.fmt.allocPrint(arena_state.allocator(), "http://127.0.0.1:{d}/config.json", .{srv.port});
    const res = getBodyWithTokenResult(arena_state.allocator(), io, url, null);
    th.join();
    try testing.expect(res == .failed);
    try testing.expectEqual(@as(u32, 1), state.hits.load(.monotonic));
}

test "web_fetch: classifyIp6 reserves 2001:2::/48, 2001:10::/28, 2001:20::/28, 2001:30::/28, and 3fff::/20" {
    const wft = @import("web_fetch_types.zig");
    const parseIp6 = struct {
        fn f(s: []const u8) [16]u8 {
            return (std.Io.net.IpAddress.parseIp6(s, 0) catch unreachable).ip6.bytes;
        }
    }.f;

    // Reserved prefixes and boundaries
    for ([_][]const u8{
        "2001:2::",
        "2001:2::1",
        "2001:2:0:ffff:ffff:ffff:ffff:ffff",
        "2001:10::",
        "2001:10::1",
        "2001:1f:ffff::1",
        "2001:20::",
        "2001:20::1",
        "2001:2f:ffff::1",
        "2001:30::",
        "2001:30::1",
        "2001:3f:ffff::1",
        "3fff::",
        "3fff::1",
        "3fff:0fff:ffff:ffff:ffff:ffff:ffff:ffff",
        // Existing reserved prefixes stay reserved
        "2001:db8::1",
        "2001::1",
    }) |addr| {
        try testing.expectEqual(wft.HostClass.reserved, wft.classifyIp6(parseIp6(addr)));
    }

    // Neighboring public addresses stay public
    for ([_][]const u8{
        "2001:2:1::1",
        "2001:f:ffff::1",
        "2001:40::1",
        "2001:4860:4860::8888",
        "3fff:1000::1",
        "2606:4700:4700::1111",
    }) |addr| {
        try testing.expectEqual(wft.HostClass.public, wft.classifyIp6(parseIp6(addr)));
    }
}

fn testGzipMember(allocator: Allocator, payload: []const u8) ![]u8 {
    // Emit a valid RFC 1952 gzip member using stored deflate block(s) (no external tools needed).
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    // Header: ID1 ID2 CM FLG MTIME(4) XFL OS
    try out.appendSlice(allocator, &.{ 0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff });
    var pos: usize = 0;
    while (true) {
        const rem = payload.len - pos;
        const n: u16 = @intCast(@min(rem, 0xffff));
        const is_final: u8 = if (pos + n == payload.len) 1 else 0;
        try out.append(allocator, is_final);
        var len_buf: [2]u8 = undefined;
        std.mem.writeInt(u16, &len_buf, n, .little);
        try out.appendSlice(allocator, &len_buf);
        std.mem.writeInt(u16, &len_buf, ~n, .little);
        try out.appendSlice(allocator, &len_buf);
        try out.appendSlice(allocator, payload[pos .. pos + n]);
        pos += n;
        if (is_final == 1) break;
    }
    var trailer: [8]u8 = undefined;
    std.mem.writeInt(u32, trailer[0..4], std.hash.Crc32.hash(payload), .little);
    std.mem.writeInt(u32, trailer[4..8], @truncate(payload.len), .little);
    try out.appendSlice(allocator, &trailer);
    return out.toOwnedSlice(allocator);
}

fn testZlibPayload(allocator: Allocator, payload: []const u8) ![]u8 {
    // RFC 1950 zlib wrapper around stored deflate block(s).
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, &.{ 0x78, 0x01 });
    var pos: usize = 0;
    while (true) {
        const rem = payload.len - pos;
        const n: u16 = @intCast(@min(rem, 0xffff));
        const is_final: u8 = if (pos + n == payload.len) 1 else 0;
        try out.append(allocator, is_final);
        var len_buf: [2]u8 = undefined;
        std.mem.writeInt(u16, &len_buf, n, .little);
        try out.appendSlice(allocator, &len_buf);
        std.mem.writeInt(u16, &len_buf, ~n, .little);
        try out.appendSlice(allocator, &len_buf);
        try out.appendSlice(allocator, payload[pos .. pos + n]);
        pos += n;
        if (is_final == 1) break;
    }
    var adler_buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &adler_buf, std.hash.Adler32.hash(payload), .big);
    try out.appendSlice(allocator, &adler_buf);
    return out.toOwnedSlice(allocator);
}

test "http_client_bridge: MultiGzipReader decodes concatenated RFC 1952 gzip members" {
    const bridge = @import("http_client_bridge.zig");
    const a = testing.allocator;

    const m1 = try testGzipMember(a, "member-one-");
    defer a.free(m1);
    const m_empty = try testGzipMember(a, "");
    defer a.free(m_empty);
    const m2 = try testGzipMember(a, "member-two!");
    defer a.free(m2);

    const combined = try std.mem.concat(a, u8, &.{ m1, m_empty, m2 });
    defer a.free(combined);

    const window = try a.alloc(u8, std.compress.flate.max_window_len);
    defer a.free(window);

    // Full multi-member decode (including empty intermediate member).
    var in: std.Io.Reader = .fixed(combined);
    var gz: bridge.MultiGzipReader = .init(&in, window);
    var out = std.ArrayList(u8).empty;
    defer out.deinit(a);
    try gz.reader.appendRemaining(a, &out, .limited(1024));
    try testing.expectEqualStrings("member-one-member-two!", out.items);

    // Enforces output size cap across concatenated members.
    var in_cap: std.Io.Reader = .fixed(combined);
    var gz_cap: bridge.MultiGzipReader = .init(&in_cap, window);
    var out_cap = std.ArrayList(u8).empty;
    defer out_cap.deinit(a);
    const expectError = @import("test_expect.zig").expectError;
    try expectError(error.StreamTooLong, gz_cap.reader.appendRemaining(a, &out_cap, .limited(15)));
    try testing.expectEqual(@as(usize, 15), out_cap.items.len);
    try testing.expectEqualStrings("member-one-memb", out_cap.items);

    // Single member + non-gzip trailing bytes stops cleanly after member 1.
    const padded = try std.mem.concat(a, u8, &.{ m1, "ZZ" });
    defer a.free(padded);
    var in_pad: std.Io.Reader = .fixed(padded);
    var gz_pad: bridge.MultiGzipReader = .init(&in_pad, window);
    var out_pad = std.ArrayList(u8).empty;
    defer out_pad.deinit(a);
    try gz_pad.reader.appendRemaining(a, &out_pad, .limited(1024));
    try testing.expectEqualStrings("member-one-", out_pad.items);

    // Concatenated dynamic Huffman (btype=2) + fixed Huffman (btype=1) + stored member
    // exercises alignBitsForward() when EOB does not land on a byte boundary.
    const dyn_part = " da,ihhe,d\n,7c83bacgh69a7g. .73h48i:a;:f.30ieg;0dc2d119i:b,47d2c7j 918g.cb\nh;jchd2i4 1f11g\ni.\n c9 f7,hf42i .7h\n0;;bhb:02";
    const dyn_raw = dyn_part ++ dyn_part ++ dyn_part;
    const dyn_gz = [_]u8{ 0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0xff, 0xe5, 0xcd, 0xdb, 0x11, 0x03, 0x21, 0x08, 0x00, 0xc0, 0x7f, 0xab, 0xa0, 0x00, 0x87, 0x11, 0x75, 0x82, 0x8f, 0x6a, 0x14, 0x4e, 0xe1, 0xfa, 0x2f, 0x20, 0xe9, 0x23, 0x0d, 0xec, 0x82, 0xae, 0xe8, 0x66, 0x4f, 0xd4, 0x10, 0x59, 0x5a, 0xd9, 0x4b, 0xae, 0x7d, 0xfa, 0xe2, 0x8b, 0x80, 0x5c, 0xac, 0x36, 0x1f, 0x6b, 0x8e, 0x83, 0x25, 0xf9, 0x73, 0x67, 0x52, 0xc9, 0x4a, 0xd4, 0x7d, 0xec, 0x58, 0x59, 0xb3, 0xf0, 0x0b, 0x9d, 0xda, 0x45, 0xd9, 0xc1, 0xe6, 0x2b, 0xa6, 0xd9, 0x2b, 0xd0, 0x21, 0xba, 0xc1, 0x31, 0x80, 0x74, 0x38, 0x1c, 0xed, 0xd4, 0xec, 0x3f, 0xce, 0x42, 0x9a, 0x73, 0xdb, 0x1e, 0x29, 0xc3, 0x9f, 0xbd, 0x5f, 0x73, 0x86, 0xe0, 0xe3, 0x68, 0x01, 0x00, 0x00 };
    const fix_raw = "abc123";
    const fix_gz = [_]u8{ 0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0xff, 0x4b, 0x4c, 0x4a, 0x36, 0x34, 0x32, 0x06, 0x00, 0x5c, 0xbb, 0x02, 0xcf, 0x06, 0x00, 0x00, 0x00 };
    const mixed = try std.mem.concat(a, u8, &.{ &dyn_gz, &fix_gz, m2 });
    defer a.free(mixed);
    var in_mixed: std.Io.Reader = .fixed(mixed);
    var gz_mixed: bridge.MultiGzipReader = .init(&in_mixed, window);
    var out_mixed = std.ArrayList(u8).empty;
    defer out_mixed.deinit(a);
    // Read via tiny 3-byte limit calls to cover partial reads across member boundaries.
    var step_buf: [3]u8 = undefined;
    while (true) {
        var sw: std.Io.Writer = .fixed(&step_buf);
        const n = gz_mixed.reader.stream(&sw, .limited(step_buf.len)) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        try out_mixed.appendSlice(a, step_buf[0..n]);
    }
    try testing.expectEqualStrings(dyn_raw ++ fix_raw ++ "member-two!", out_mixed.items);

    // Member larger than the 64 KiB window buffer followed by a second member.
    const big_raw = try a.alloc(u8, 70 * 1024);
    defer a.free(big_raw);
    for (big_raw, 0..) |*b, i| b.* = @intCast(i % 251);
    const big_m = try testGzipMember(a, big_raw);
    defer a.free(big_m);
    const big_combo = try std.mem.concat(a, u8, &.{ big_m, &fix_gz });
    defer a.free(big_combo);
    var in_big: std.Io.Reader = .fixed(big_combo);
    var gz_big: bridge.MultiGzipReader = .init(&in_big, window);
    var out_big = std.ArrayList(u8).empty;
    defer out_big.deinit(a);
    try gz_big.reader.appendRemaining(a, &out_big, .limited(128 * 1024));
    try testing.expectEqual(big_raw.len + fix_raw.len, out_big.items.len);
    try testing.expectEqualSlices(u8, big_raw, out_big.items[0..big_raw.len]);
    try testing.expectEqualStrings(fix_raw, out_big.items[big_raw.len..]);

    // Truncated 2nd member (1-byte 0x1f and 3-byte 0x1f 0x8b 0x08) must fail with ReadFailed.
    for ([_][]const u8{ &.{0x1f}, &.{ 0x1f, 0x8b, 0x08 } }) |trunc_tail| {
        const trunc = try std.mem.concat(a, u8, &.{ m1, trunc_tail });
        defer a.free(trunc);
        var in_trunc: std.Io.Reader = .fixed(trunc);
        var gz_trunc: bridge.MultiGzipReader = .init(&in_trunc, window);
        var out_trunc = std.ArrayList(u8).empty;
        defer out_trunc.deinit(a);
        try expectError(error.ReadFailed, gz_trunc.reader.appendRemaining(a, &out_trunc, .limited(1024)));
    }
}

test "http_client_bridge: handleWebResponse decodes multi-member gzip, deflate, identity, and 304 without Location" {
    const bridge = @import("http_client_bridge.zig");
    const a = testing.allocator;
    const io = testing.io;

    const m1 = try testGzipMember(a, "hello ");
    defer a.free(m1);
    const m2 = try testGzipMember(a, "world");
    defer a.free(m2);
    const gz_body = try std.mem.concat(a, u8, &.{ m1, m2 });
    defer a.free(gz_body);
    const zlib_body = try testZlibPayload(a, "deflated-ok");
    defer a.free(zlib_body);

    const gz_hdr = try std.fmt.allocPrint(a, "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Encoding: gzip\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{gz_body.len});
    defer a.free(gz_hdr);
    const gz_resp = try std.mem.concat(a, u8, &.{ gz_hdr, gz_body });
    defer a.free(gz_resp);

    const deflate_hdr = try std.fmt.allocPrint(a, "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Encoding: deflate\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{zlib_body.len});
    defer a.free(deflate_hdr);
    const deflate_resp = try std.mem.concat(a, u8, &.{ deflate_hdr, zlib_body });
    defer a.free(deflate_resp);

    // Chunked response splitting the second member's 0x1f | 0x8b magic across chunks.
    const chunk1_len = m1.len + 1;
    const chunk2_len = m2.len - 1;
    const chunked_resp = try std.fmt.allocPrint(
        a,
        "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Encoding: gzip\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{x}\r\n{s}{s}\r\n{x}\r\n{s}\r\n0\r\n\r\n",
        .{ chunk1_len, m1, m2[0..1], chunk2_len, m2[1..] },
    );
    defer a.free(chunked_resp);
    const trunc_gz_len = m1.len + 3;
    const trunc_gz_resp = try std.fmt.allocPrint(
        a,
        "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Encoding: gzip\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}\x1f\x8b\x08",
        .{ trunc_gz_len, m1 },
    );
    defer a.free(trunc_gz_resp);

    const id_resp = "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 8\r\nConnection: close\r\n\r\nidentity";
    const not_mod_resp = "HTTP/1.1 304 Not Modified\r\nContent-Encoding: gzip\r\nLocation: http://127.0.0.1/ignored\r\nConnection: close\r\n\r\n";
    const no_content_resp = "HTTP/1.1 204 No Content\r\nContent-Encoding: gzip\r\nConnection: close\r\n\r\n";
    const multi_choice_resp = "HTTP/1.1 300 Multiple Choices\r\nContent-Type: text/plain\r\nContent-Length: 7\r\nConnection: close\r\n\r\nchoices";
    const redir_missing_loc = "HTTP/1.1 302 Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";

    const cases = [_]struct {
        resp: []const u8,
        want_status: u16,
        want_body: []const u8,
        want_fail_substr: ?[]const u8 = null,
        want_truncated: bool = false,
        max_bytes: usize = 1024,
    }{
        .{ .resp = gz_resp, .want_status = 200, .want_body = "hello world" },
        .{ .resp = gz_resp, .want_status = 200, .want_body = "hello wo", .want_truncated = true, .max_bytes = 8 },
        .{ .resp = chunked_resp, .want_status = 200, .want_body = "hello world" },
        .{ .resp = trunc_gz_resp, .want_status = 0, .want_body = "", .want_fail_substr = "failed" },
        .{ .resp = deflate_resp, .want_status = 200, .want_body = "deflated-ok" },
        .{ .resp = id_resp, .want_status = 200, .want_body = "identity" },
        .{ .resp = not_mod_resp, .want_status = 304, .want_body = "" },
        .{ .resp = no_content_resp, .want_status = 204, .want_body = "" },
        .{ .resp = multi_choice_resp, .want_status = 300, .want_body = "choices" },
        .{ .resp = redir_missing_loc, .want_status = 0, .want_body = "", .want_fail_substr = "redirected without a Location" },
    };

    const Srv = struct {
        fd: c_int,
        resp: []const u8,
        fn run(self: *@This()) void {
            const c = std.c.accept(self.fd, null, null);
            if (c < 0) return;
            defer _ = std.c.close(c);
            var req: [1024]u8 = undefined;
            _ = std.c.read(c, &req, req.len);
            var off: usize = 0;
            while (off < self.resp.len) {
                const w = std.c.write(c, self.resp[off..].ptr, self.resp.len - off);
                if (w <= 0) break;
                off += @intCast(w);
            }
        }
    };

    for (cases) |tc| {
        const srv = try bindLoopbackForTest();
        defer _ = std.c.close(srv.fd);
        var state: Srv = .{ .fd = srv.fd, .resp = tc.resp };
        const th = try std.Thread.spawn(.{}, Srv.run, .{&state});
        defer th.join();

        var client: std.http.Client = .{ .allocator = a, .io = io };
        defer client.deinit();
        const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/test", .{srv.port});
        defer a.free(url);
        var req = try client.request(.GET, try std.Uri.parse(url), .{
            .keep_alive = false,
            .redirect_behavior = .unhandled,
            .headers = .{ .accept_encoding = .{ .override = "gzip, deflate" } },
        });
        defer req.deinit();
        try req.sendBodiless();
        var response = try req.receiveHead(&.{});
        const hop = try bridge.handleWebResponse(a, url, &response, tc.max_bytes, 5);
        switch (hop) {
            .done => |res| {
                defer res.deinit(a);
                if (tc.want_fail_substr) |needle| {
                    try testing.expect(res == .fail);
                    try testing.expect(std.mem.indexOf(u8, res.fail, needle) != null);
                } else {
                    try testing.expect(res == .page);
                    try testing.expectEqual(tc.want_status, res.page.status);
                    try testing.expectEqualStrings(tc.want_body, res.page.body);
                    try testing.expectEqual(tc.want_truncated, res.page.truncated);
                }
            },
            .redirect => |next| {
                a.free(next);
                return error.TestUnexpectedResult;
            },
        }
    }
}
