//! A pack's revision against the one published on Hugging Face. `config.json` carries `pack_revision.id`; a config
//! without it is a legacy pack, revision 1.0. `sushi list` and the server ask and say "update available" only when
//! the remote revision is higher; an answer that never arrived claims nothing either way.

const std = @import("std");
const io_util = @import("io_util.zig");
const log = @import("log.zig");
const runtime_state = @import("runtime_state.zig");
const hf_pull = @import("hf_pull.zig");
const update = @import("update.zig");
const download_progress = @import("download_progress.zig");
const FolderId = @import("folder_identity.zig").FolderId;

const Allocator = std.mem.Allocator;

pub const legacy_revision = "1.0";

/// One published pack: what `sushi pull` accepts for it and the repo it comes from.
pub const Known = struct {
    name: []const u8,
    tag: []const u8,
    repo: []const u8,
    is_default: bool,
};

/// The revision a `config.json` declares: `pack_revision.id`, else the legacy 1.0. Null when it is not JSON.
pub fn revisionOf(arena: Allocator, config_json: []const u8) ?[]const u8 {
    const Doc = struct { pack_revision: ?struct { id: []const u8 = "" } = null };
    const doc = std.json.parseFromSliceLeaky(Doc, arena, config_json, .{ .ignore_unknown_fields = true }) catch return null;
    const rev = doc.pack_revision orelse return legacy_revision;
    return if (rev.id.len == 0) legacy_revision else rev.id;
}

const max_segments = 8;

fn segments(text: []const u8, out: *[max_segments]u32) ?usize {
    if (text.len == 0) return null;
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, text, '.');
    while (it.next()) |part| {
        if (n == max_segments) return null;
        out[n] = std.fmt.parseInt(u32, part, 10) catch return null;
        n += 1;
    }
    return n;
}

/// Dotted numbers compared segment by segment, a missing segment being 0. Null when either is not dotted numbers.
pub fn compareRevisions(a: []const u8, b: []const u8) ?std.math.Order {
    var sa: [max_segments]u32 = undefined;
    var sb: [max_segments]u32 = undefined;
    const na = segments(a, &sa) orelse return null;
    const nb = segments(b, &sb) orelse return null;
    for (0..@max(na, nb)) |i| {
        const x = if (i < na) sa[i] else 0;
        const y = if (i < nb) sb[i] else 0;
        if (x != y) return std.math.order(x, y);
    }
    return .eq;
}

pub const Target = struct {
    repo: []const u8,
    /// What follows `sushi pull`.
    pull: []const u8,
};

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

/// `repo` is the Hugging Face repo of the published pack, which the web page's Available list shows the update under.
pub const Available = struct { local: []const u8, latest: []const u8, command: []const u8, repo: []const u8 = "" };

pub const Status = union(enum) {
    unknown,
    current,
    available: Available,
};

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

/// The line `sushi list` prints for a pack with an update.
pub fn listLine(w: *std.Io.Writer, a: Available) std.Io.Writer.Error!void {
    try w.print("update available: {s} (you have {s}) — {s}\n", .{ a.latest, a.local, a.command });
}

/// `,"pack_update":{...}` for a `/v1/models` row's `meta`; empty unless an update exists.
pub fn metaFragment(w: *std.Io.Writer, st: Status) std.Io.Writer.Error!void {
    const a = switch (st) {
        .available => |a| a,
        else => return,
    };
    try w.writeAll(",\"pack_update\":");
    try std.json.Stringify.value(.{ .current = a.local, .latest = a.latest, .command = a.command, .repo = a.repo }, .{}, w);
}

// ── Hugging Face credentials ────────────────────────────────────────────

/// The process environment a Hugging Face token is resolved from; a test passes its own.
pub const HfEnv = struct {
    token: ?[]const u8 = null,
    token_path: ?[]const u8 = null,
    hf_home: ?[]const u8 = null,
    home: ?[]const u8 = null,

    pub fn fromProcess() HfEnv {
        const get = struct {
            fn f(name: [:0]const u8) ?[]const u8 {
                return if (std.c.getenv(name.ptr)) |v| std.mem.span(v) else null;
            }
        }.f;
        return .{ .token = get("HF_TOKEN"), .token_path = get("HF_TOKEN_PATH"), .hf_home = get("HF_HOME"), .home = io_util.homeDir() };
    }
};

/// The token `sushi pull` and `sushi list` send: `HF_TOKEN`, else the file `hf auth login` wrote (`HF_TOKEN_PATH`,
/// else `$HF_HOME/token`, else `~/.cache/huggingface/token`; the first one set is the only one read). Blank is none.
pub fn resolveHfToken(allocator: Allocator, io: std.Io, env: HfEnv) !?[]u8 {
    if (env.token) |t| {
        const v = std.mem.trim(u8, t, " \t\r\n");
        if (v.len > 0) return try allocator.dupe(u8, v);
    }
    const path = (try hfTokenPath(allocator, env)) orelse return null;
    defer allocator.free(path);
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(4096)) catch return null;
    defer allocator.free(raw);
    const v = std.mem.trim(u8, raw, " \t\r\n");
    return if (v.len == 0) null else try allocator.dupe(u8, v);
}

fn hfTokenPath(allocator: Allocator, env: HfEnv) !?[]u8 {
    if (env.token_path) |p| if (p.len > 0) return try allocator.dupe(u8, p);
    if (env.hf_home) |h| if (h.len > 0) return try std.fmt.allocPrint(allocator, "{s}/token", .{h});
    const home = env.home orelse return null;
    if (home.len == 0) return null;
    return try std.fmt.allocPrint(allocator, "{s}/.cache/huggingface/token", .{home});
}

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

fn getBody(arena: Allocator, io: std.Io, url: []const u8) ?[]const u8 {
    const token = resolveHfToken(arena, io, HfEnv.fromProcess()) catch null;
    return getBodyWithToken(arena, io, url, token);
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
    const origin_uri = std.Uri.parse(url) catch return null;
    if (defaultPortForScheme(origin_uri.scheme) == null) return null;
    const bearer = if (token) |t| std.fmt.allocPrint(arena, "Bearer {s}", .{t}) catch return null else null;
    var client: std.http.Client = .{ .allocator = arena, .io = io };
    defer client.deinit();
    var cur_url: []const u8 = url;
    var hops: usize = 0;
    while (true) {
        const cur_uri = std.Uri.parse(cur_url) catch return null;
        if (defaultPortForScheme(cur_uri.scheme) == null) return null;
        const send_auth = bearer != null and sameOrigin(origin_uri, cur_uri);
        var req = client.request(.GET, cur_uri, .{
            .keep_alive = false,
            .redirect_behavior = .unhandled,
            .headers = .{
                .user_agent = .{ .override = "sushi" },
                .accept_encoding = .{ .override = "identity" },
                .authorization = if (send_auth) .{ .override = bearer.? } else .omit,
            },
        }) catch return null;
        defer req.deinit();
        req.sendBodiless() catch return null;
        var head_buf: [8 * 1024]u8 = undefined;
        var response = req.receiveHead(&head_buf) catch return null;
        if (response.head.status.class() == .redirect) {
            if (hops >= 5) return null;
            const loc = response.head.location orelse return null;
            cur_url = (@import("repl_tools.zig").resolveUrl(arena, cur_url, loc) catch return null) orelse return null;
            hops += 1;
            continue;
        }
        if (response.head.status != .ok) return null;
        var transfer_buf: [64]u8 = undefined;
        const reader = response.reader(&transfer_buf);
        var body = std.ArrayList(u8).empty;
        reader.appendRemaining(arena, &body, .limited(4 * 1024 * 1024)) catch return null;
        return body.items;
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

/// An answer is reused for a day; one stamped in the future (a clock set back) is not.
fn due(checked_at: i64, now: i64) bool {
    return now < checked_at or now - checked_at >= day_s;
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
        if (std.mem.eql(u8, e.repo, repo) and !due(e.checked_at, env.now)) return .{ .revision = e.revision, .wait_s = e.checked_at + day_s - env.now };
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
    return on and (now >= next_at or next_at - now > day_s);
}

/// Seconds until the next wake, or null to park while automatic checks are off.
/// Capped at 1 h so wall-clock jumps and suspend/resume still re-check promptly.
fn nextWatchSleepSecs(on: bool, now: i64, next_at: i64) ?i64 {
    if (!on) return null;
    if (looksNow(true, now, next_at)) return 0;
    return std.math.clamp(next_at - now, 1, max_sleep_s);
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
            next_at = now + @max(l.wait_s, 60);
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
