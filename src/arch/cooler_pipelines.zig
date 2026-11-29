//! The engine's pipeline manifest for a Cooler load (`src/pipeline_manifest.zig`), for every arch: which manifest a load
//! starts from, what it makes ahead of the warm, and the manifest it leaves behind, rewritten after a request that made a
//! pipeline the warm did not. An arch names its scope (`coolerPipelineScope`: the pack and what selects its kernels).
//! Every case is one `[pipelines]` line.
const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const io_util = @import("../io_util.zig");
const device = @import("sushi_exl3").device;
const load_clock = @import("../load_clock.zig");
const manifest = @import("../pipeline_manifest.zig");

const cache = mlx.engine.pipeline_cache;
const registry = mlx.engine.pipeline_registry;

/// Variables of the shared kernels that select which ones the engine makes or what their source says.
const recipe_env = [_][*:0]const u8{
    "SUSHI_EXL3_GEMM_WIN",
    "SUSHI_EXL3_WIN_ALIGN",
    "SUSHI_EXL3_SWIGLU_MAXABS",
    "SUSHI_FORCE_GPU_FAMILY_FALLBACK",
    "MLX_METAL_GPU_ARCH",
    "MLX_ENABLE_TF32",
};

pub fn addRecipeEnv(d: *manifest.Digest) void {
    for (recipe_env) |name| if (std.c.getenv(name)) |v| d.add(std.mem.span(name), std.mem.span(v));
}

var cached_build_key: ?[16]u8 = null;

pub fn buildKey(a: std.mem.Allocator, io: std.Io) ![16]u8 {
    if (!@import("builtin").is_test) {
        if (cached_build_key) |k| return k;
    }
    var d: manifest.Digest = .{};
    var arch_buf: [64]u8 = undefined;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    try manifest.addBuild(&d, a, io, device.archName(&arch_buf), try mlx.engine.metallibPath(&path_buf));
    const key = d.hex();
    if (!@import("builtin").is_test) cached_build_key = key;
    return key;
}

pub const Case = enum { off, none, unreadable, other_build, same };

/// A test's directory, in place of the process's root.
pub var root_hook: ?std.Io.Dir = null;

/// The root directory the process was given (`manifest.setRootFromHome`), made if it is missing. `reason` names why
/// there is none: nothing derives a default, so a process that was not given one keeps no manifest.
pub fn openRoot(io: std.Io, reason: *[]const u8) ?std.Io.Dir {
    if (root_hook) |dir| return dir;
    const path = manifest.configuredRoot() orelse {
        reason.* = "no manifest root was given";
        return null;
    };
    return std.Io.Dir.cwd().createDirPathOpen(io, path, .{}) catch |e| {
        reason.* = @errorName(e);
        return null;
    };
}

pub fn threadCount() usize {
    return @min(std.Thread.getCpuCount() catch 4, 8);
}

pub const Plan = struct {
    a: std.mem.Allocator,
    io: std.Io,
    root: ?std.Io.Dir,
    key: manifest.Key,
    key_ms: u64,
    found: manifest.Lookup,
    case: Case,
    why: []const u8 = "",
    threads: usize,
    /// Whether `root` came from the process's root path (`openRoot`), which a later write opens again.
    from_path: bool = false,
    /// Whether `root` is a handle this plan opened, which it closes.
    owns_root: bool = false,
    /// What the last `settle` spent making pipelines ahead, and how many it made.
    made_ns: u64 = 0,
    made_count: u64 = 0,
    /// Whether `archive.bin` beside this key's manifest loaded cleanly and how many recipes it covered.
    archive_loaded: bool = false,
    archive_recipes: usize = 0,
    /// `pipeline_registry.recipes().len` captured at `begin` so non-marker recipes compiled before `await` are caught.
    begin_len: usize = 0,
    /// `pipeline_registry.generation` captured right after `await` settled, so warm loads with 0 new recipes skip disk rewrite.
    settled_gen: u64 = 0,
    /// True when `await` accepted an early marker or pre-await recipe not already present in the manifest on disk.
    manifest_dirty: bool = false,
    /// In-flight async preload state between `startAsync` and `await`.
    async_job: ?*cache.Job = null,
    async_archive: ?cache.Archive = null,
    async_t0: u64 = 0,
    async_started: bool = false,
    /// Sequence token linking this `Plan` to `active_envelope` so `deinit()` clears it without clobbering a newer load.
    envelope_seq: u64 = 0,

    pub fn deinit(p: *Plan) void {
        if (p.envelope_seq != 0) {
            if (active_envelope) |e| if (e.seq == p.envelope_seq) {
                active_envelope = null;
            };
            p.envelope_seq = 0;
        }
        if (p.async_job) |job| {
            cache.abort(job);
            p.async_job = null;
        }
        if (p.async_archive) |arch| {
            arch.release();
            p.async_archive = null;
        }
        p.found.deinit();
        // A path-made root is opened again by every later write and shape: this handle is the load's own.
        if (p.owns_root) p.root.?.close(p.io);
    }

    /// Launches pipeline creation on worker threads without blocking, so weight I/O can overlap with Metal pipeline loading.
    /// Must be paired with `await()` (or `deinit()` on error).
    pub fn startAsync(p: *Plan) void {
        if (p.async_started) return;
        p.async_started = true;
        var dir_buf: [manifest.Key.dir_len]u8 = undefined;
        const dir = p.key.dirName(&dir_buf);
        const recipes: []const manifest.Recipe = switch (p.found) {
            .same, .other => |l| l.recipes,
            else => &.{},
        };
        if (recipes.len == 0) return;
        if (p.case == .same and p.from_path) {
            if (manifest.configuredRoot()) |root_path| {
                var path_buf: [std.fs.max_path_bytes]u8 = undefined;
                if (manifest.archivePath(&path_buf, root_path, p.key)) |apath| {
                    if (std.c.access(apath.ptr, std.c.F_OK) == 0) {
                        if (cache.openArchive(apath)) |a| {
                            p.async_archive = a;
                            p.archive_loaded = true;
                            p.archive_recipes = recipes.len;
                        } else |_| {
                            log.warn("[pipelines] binary archive {s} unreadable ({s}); building from sushi.metallib\n", .{ dir, cache.lastMetalError() });
                        }
                    }
                } else |_| {}
            }
        }
        p.async_t0 = load_clock.now();
        p.async_job = cache.startWithArchive(recipes, p.threads, p.async_archive) catch |e| {
            log.warn("[pipelines] manifest {s}: the workers did not start ({s}); the warm forwards run and rebuild it\n", .{ dir, @errorName(e) });
            if (p.async_archive) |a| {
                a.release();
                p.async_archive = null;
            }
            p.case = .unreadable;
            return;
        };
    }

    /// Waits for `startAsync()` workers (calling `startAsync()` first if not yet started), installs preloaded
    /// pipelines into `stock`, and settles markers. True when every pipeline of this build's manifest succeeded.
    pub fn await(p: *Plan) bool {
        if (!p.async_started) p.startAsync();
        // A later warm adds to a manifest only where a complete one stands: the one found, or the one `store` writes.
        last = null;
        active_envelope = null;
        p.envelope_seq = 0;
        // Every way out settles the markers: this manifest's if it is trusted, and none of an earlier load's.
        var trusted = false;
        const recipes: []const manifest.Recipe = switch (p.found) {
            .same, .other => |l| l.recipes,
            else => &.{},
        };
        if (p.case == .same) {
            const pre_await = registry.recipes();
            if (p.begin_len < pre_await.len) {
                for (pre_await[p.begin_len..]) |r| {
                    if (r.kind == .marker) continue;
                    var in_file = false;
                    for (recipes) |f| if (f.eql(r)) {
                        in_file = true;
                        break;
                    };
                    if (!in_file) {
                        p.manifest_dirty = true;
                        break;
                    }
                }
            }
        }
        defer {
            registry.settleMarkers(trusted);
            p.settled_gen = registry.generation;
            if (trusted) {
                for (registry.recipes()) |r| if (r.kind == .marker) {
                    var in_file = false;
                    for (recipes) |f| if (f.eql(r)) {
                        in_file = true;
                        break;
                    };
                    if (!in_file) {
                        p.manifest_dirty = true;
                        break;
                    }
                };
            } else if (p.case == .same and recipes.len == 0 and registry.recipes().len > 0) {
                p.manifest_dirty = true;
            }
            if (last) |*l| {
                l.written_gen = if (p.manifest_dirty) null else registry.generation;
            }
            if (p.root) |root| {
                const seq = next_envelope_seq.fetchAdd(1, .monotonic);
                p.envelope_seq = seq;
                active_envelope = .{
                    .seq = seq,
                    .io = p.io,
                    .root = root,
                    .from_path = p.from_path,
                    .key = p.key,
                    .trusted_warm = trusted,
                };
            }
        }
        settled_scope = if (p.root != null) p.key.scope else null;
        var dir_buf: [manifest.Key.dir_len]u8 = undefined;
        const dir = p.key.dirName(&dir_buf);
        if (p.async_job) |job| {
            p.async_job = null;
            const archive_used = p.async_archive != null;
            defer if (p.async_archive) |a| {
                a.release();
                p.async_archive = null;
            };
            const report = cache.finish(job);
            // What the archive holds is what it served, never the manifest's count: a manifest a request wrote again
            // (`requestEnded`) names a recipe the archive was not written with, and `store` writes the archive whole.
            if (report.archive_missed > 0) p.archive_loaded = false;
            const wall = load_clock.now() - p.async_t0;
            p.made_ns = wall;
            p.made_count = report.made;
            const wall_ms = wall / std.time.ns_per_ms;
            if (report.failed > 0) {
                log.warn("[pipelines] manifest {s}: {d} of {d} recipes did not make ({s}); not trusted, the warm forwards run and rebuild it\n", .{ dir, report.failed, recipes.len, report.firstError() });
                p.archive_loaded = false;
                p.case = .unreadable;
                return false;
            }
            trusted = p.case == .same;
            if (p.case == .same) {
                // Every recipe of the file made, so every one is a pipeline of this process: a manifest rewritten
                // after a late warm keeps the ones this load never launched.
                for (recipes) |r| registry.record(r);
                remember(p);
                var missed_buf: [64]u8 = undefined;
                const from: []const u8 = if (!archive_used) "" else if (report.archive_missed == 0) " (binary archive)" else std.fmt.bufPrint(&missed_buf, " (binary archive, {d} not in it)", .{report.archive_missed}) catch " (binary archive)";
                log.info("[pipelines] made {d} pipelines from the manifest {s}{s} on {d} threads in {d} ms; an arch may skip its warm forwards (key {d} ms)\n", .{ report.made, dir, from, p.threads, wall_ms, p.key_ms });
                return true;
            }
            log.info("[pipelines] manifest of another build, recompiled {d} on {d} threads in {d} ms; the warm forwards run and the manifest {s} is rewritten (key {d} ms)\n", .{ report.made, p.threads, wall_ms, dir, p.key_ms });
            return false;
        }
        if (recipes.len > 0) return false;
        switch (p.case) {
            .none => log.info("[pipelines] no manifest; the warm forwards run and write {s} (key {d} ms)\n", .{ dir, p.key_ms }),
            .unreadable => log.warn("[pipelines] manifest unreadable ({s}); the warm forwards run and rebuild it (key {d} ms)\n", .{ p.why, p.key_ms }),
            else => log.info("[pipelines] manifest off ({s}); the warm forwards run\n", .{p.why}),
        }
        return false;
    }

    /// Makes the pipelines of the manifest found, on worker threads. True when it made every pipeline of this build's
    /// manifest: an arch may then skip the warm forwards it runs only to make them.
    pub fn settle(p: *Plan) bool {
        p.startAsync();
        return p.await();
    }

    /// After a complete warm: writes the manifest and binary archive only when changed, and removes older builds of
    /// this scope. A failure is a warning, not a failed load.
    pub fn store(p: *Plan) void {
        const root = p.root orelse return;
        const total = registry.recipes().len;
        const manifest_needed = p.case != .same or registry.generation != p.settled_gen or p.manifest_dirty;
        const archive_needed = p.from_path and (!p.archive_loaded or total > p.archive_recipes);
        // A manifest found whole and left as it was still has the older builds of its scope removed.
        if (!manifest_needed and !archive_needed) {
            remember(p);
            return pruneOlder(p, root);
        }
        var dir_buf: [manifest.Key.dir_len]u8 = undefined;
        const dir = p.key.dirName(&dir_buf);
        if (manifest_needed) {
            if (!write(p.a, p.io, root, p.key)) {
                if (last) |*l| l.written_gen = null;
                return;
            }
            p.manifest_dirty = false;
            p.settled_gen = registry.generation;
            log.info("[pipelines] manifest {s} written: {d} recipes\n", .{ dir, total });
        }
        remember(p);
        pruneOlder(p, root);
        if (archive_needed) {
            if (writeArchiveForKey(p.io, p.key, dir)) |n| {
                p.archive_loaded = true;
                p.archive_recipes = total;
                if (last) |*l| {
                    l.archive_loaded = true;
                    l.archive_recipes = total;
                }
                _ = n;
            }
        }
    }
};

fn pruneOlder(p: *const Plan, root: std.Io.Dir) void {
    var removed: std.ArrayList([manifest.Key.dir_len]u8) = .empty;
    defer removed.deinit(p.a);
    manifest.prune(p.a, p.io, root, p.key, &removed) catch |e| log.warn("[pipelines] older manifests not removed: {s}\n", .{@errorName(e)});
    for (removed.items) |name| log.info("[pipelines] removed the manifest {s} of an older build\n", .{name});
}

fn writeArchiveForKey(io: std.Io, key: manifest.Key, dir: []const u8) ?usize {
    const root_path = manifest.configuredRoot() orelse return null;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const apath = manifest.archivePath(&path_buf, root_path, key) catch return null;
    const t0 = load_clock.now();
    if (cache.writeArchive(io, registry.recipes(), apath)) |n| {
        log.info("[pipelines] binary archive {s} written: {d} pipelines in {d} ms\n", .{ dir, n, (load_clock.now() - t0) / std.time.ns_per_ms });
        var want: usize = 0;
        for (registry.recipes()) |r| want += @intFromBool(r.kind == .stock or r.kind == .stock_flags);
        if (n < want) log.warn("[pipelines] binary archive {s}: {d} pipelines were not added; every load makes them from sushi.metallib and writes the archive again\n", .{ dir, want - n });
        return n;
    } else |e| {
        log.warn("[pipelines] binary archive {s} not written ({s}: {s})\n", .{ dir, @errorName(e), cache.lastMetalError() });
        return null;
    }
}

const OpenedRoot = struct { dir: std.Io.Dir, owned: bool };

fn reopenRoot(io: std.Io) ?OpenedRoot {
    var reason: []const u8 = "";
    const dir = openRoot(io, &reason) orelse return null;
    return .{ .dir = dir, .owned = root_hook == null };
}

/// Where this load's manifest lives once it holds a complete warm, for a warm that runs after the load's own (the
/// vision tower's). A root made from the process's path is opened again at each write, so a root removed and made
/// again is never a stale handle.
var last: ?struct {
    a: std.mem.Allocator,
    io: std.Io,
    root: std.Io.Dir,
    from_path: bool,
    key: manifest.Key,
    written_gen: ?u64 = null,
    archive_loaded: bool = false,
    archive_recipes: usize = 0,
} = null;

/// The scope of the manifest the load in progress settled, which its warm keys its markers by; null when no manifest
/// can hold them (no root, or no scope).
var settled_scope: ?[16]u8 = null;

var next_envelope_seq = std.atomic.Value(u64).init(1);

/// Settled manifest context for cached static-bill plan envelopes. `trusted_warm` is true ONLY when `await()`
/// succeeded on a `.same` manifest with zero failed pipelines. Scoped strictly to its `Plan` (`deinit` clears it).
var active_envelope: ?struct {
    seq: u64,
    io: std.Io,
    root: std.Io.Dir,
    from_path: bool,
    key: manifest.Key,
    trusted_warm: bool,
} = null;

/// TEST-ONLY: in `builtin.is_test` builds, cached plan envelopes stay disabled by default so dry-probe and
/// fault-injection tests never silently skip probes. Tests exercising envelope caching opt in explicitly.
pub var plan_envelope_for_test: bool = false;

/// TEST-ONLY: forces the `SUSHI_VERIFY_PLAN=1` bypass guard on in unit tests without mutating process env.
pub var verify_plan_for_test: bool = false;

/// True when `SUSHI_VERIFY_PLAN=1` is set (forces full dry probes, never reading cached envelopes).
pub fn verifyPlanEnabled() bool {
    if (comptime builtin.is_test) if (verify_plan_for_test) return true;
    return io_util.diagEnvOn("SUSHI_VERIFY_PLAN");
}

/// Active manifest key of the load in progress (between `Plan.await()` and `Plan.deinit()`), or null when no load
/// manifest is active. Never falls back to a previously loaded model's `last` manifest.
pub fn activeManifestKey() ?manifest.Key {
    return if (active_envelope) |e| e.key else null;
}

/// True when a warm load may read a verified cached plan envelope (trusted `.same` manifest hit, `SUSHI_VERIFY_PLAN`
/// not set, and outside `builtin.is_test` unless explicitly opted in).
pub fn planEnvelopeReadAllowed() bool {
    if (comptime builtin.is_test) if (!plan_envelope_for_test) return false;
    if (verifyPlanEnabled()) return false;
    const env = active_envelope orelse return false;
    return env.trusted_warm;
}

fn planEnvelopeWriteAllowed() bool {
    if (comptime builtin.is_test) if (!plan_envelope_for_test) return false;
    return active_envelope != null;
}

/// Loads and verifies a cached static-bill plan envelope for `(arch, envelope_key)` beside the active manifest.
/// Returns null on cold loads, `SUSHI_VERIFY_PLAN=1`, default test builds, missing files, or any corruption/mismatch.
pub fn loadPlanEnvelope(a: std.mem.Allocator, arch: []const u8, envelope_key: [32]u8) ?manifest.LoadedPlanEnvelope {
    if (!planEnvelopeReadAllowed()) return null;
    const env = active_envelope orelse return null;
    const opened: ?OpenedRoot = if (env.from_path) reopenRoot(env.io) else .{ .dir = env.root, .owned = false };
    const root = opened orelse return null;
    defer if (root.owned) root.dir.close(env.io);
    return manifest.readPlanEnvelope(a, env.io, root.dir, env.key, arch, envelope_key) catch null;
}

/// Atomically writes `env` beside the active manifest. Failures are warnings, never fatal load errors.
pub fn savePlanEnvelope(a: std.mem.Allocator, env: manifest.PlanEnvelope) void {
    if (!planEnvelopeWriteAllowed()) return;
    const active = active_envelope orelse return;
    const opened: ?OpenedRoot = if (active.from_path) reopenRoot(active.io) else .{ .dir = active.root, .owned = false };
    const root = opened orelse return;
    defer if (root.owned) root.dir.close(active.io);
    manifest.writePlanEnvelope(a, active.io, root.dir, active.key, env) catch |e| {
        log.warn("[plan] cached envelope for {s} not written: {s}\n", .{ env.arch, @errorName(e) });
    };
}

/// Collects a `wide_cache` map (`usize -> plan_region.Need`) into a deterministically sorted slice for serialization.
pub fn collectWideEntries(a: std.mem.Allocator, map: anytype) ![]manifest.WideEntry {
    var list: std.ArrayList(manifest.WideEntry) = .empty;
    errdefer list.deinit(a);
    var it = map.iterator();
    while (it.next()) |e| {
        if (list.items.len >= manifest.max_envelope_wide_entries) break;
        try list.append(a, .{
            .rows = e.key_ptr.*,
            .need = .{ .scratch = e.value_ptr.scratch, .host = e.value_ptr.host },
        });
    }
    std.mem.sort(manifest.WideEntry, list.items, {}, struct {
        fn less(_: void, x: manifest.WideEntry, y: manifest.WideEntry) bool {
            return x.rows < y.rows;
        }
    }.less);
    return list.toOwnedSlice(a);
}

/// Populates a `wide_cache` map (`usize -> plan_region.Need`) from decoded envelope entries.
pub fn restoreWideEntries(a: std.mem.Allocator, map: anytype, entries: []const manifest.WideEntry) !void {
    for (entries) |w| {
        const rows = std.math.cast(usize, w.rows) orelse continue;
        try map.put(a, rows, .{ .scratch = w.need.scratch, .host = w.need.host });
    }
}

pub fn settledScope() ?[16]u8 {
    return settled_scope;
}

/// The key the load's manifest is written under, once it holds a complete warm.
pub fn writtenKey() ?manifest.Key {
    return if (last) |l| l.key else null;
}

fn remember(p: *const Plan) void {
    last = if (p.root) |root| .{
        .a = p.a,
        .io = p.io,
        .root = root,
        .from_path = p.from_path,
        .key = p.key,
        .written_gen = registry.generation,
        .archive_loaded = p.archive_loaded,
        .archive_recipes = p.archive_recipes,
    } else null;
}

fn write(a: std.mem.Allocator, io: std.Io, root: std.Io.Dir, key: manifest.Key) bool {
    if (registry.lost > 0) {
        log.warn("[pipelines] manifest not written: {d} recipes could not be kept\n", .{registry.lost});
        return false;
    }
    manifest.write(a, io, root, key, registry.recipes()) catch |e| {
        log.warn("[pipelines] manifest not written: {s}\n", .{@errorName(e)});
        return false;
    };
    return true;
}

/// The model whose manifest this is unloaded: no manifest is rewritten until a load settles the next, and a marker
/// recorded meanwhile (a vision tower's) is that load's.
pub fn modelUnloaded() void {
    last = null;
    settled_scope = null;
    active_envelope = null;
    registry.manifestClosed();
}

/// A test's directory is gone with the test: nothing is rewritten after it.
pub fn forget() void {
    last = null;
    active_envelope = null;
}

/// Pipelines made after the load's manifest was settled or written: the manifest of the load's key, written again with
/// them. A load with no manifest root writes nothing.
pub fn rewriteLate() void {
    rewriteLateImpl(false);
}

/// Called at the end of `warmLoadWith` when an arch owns its own manifest (DeepSeek-V4.1): skips disk I/O when nothing
/// changed and `archive.bin` already covers every recipe; otherwise writes the complete manifest and binary archive once.
pub fn finalizeLate() void {
    rewriteLateImpl(true);
}

fn rewriteLateImpl(with_archive: bool) void {
    const l = &(last orelse return);
    const total = registry.recipes().len;
    const archive_needed = with_archive and l.from_path and (!l.archive_loaded or total > l.archive_recipes);
    const manifest_needed = l.written_gen == null or registry.generation != l.written_gen.?;
    if (with_archive and !manifest_needed and !archive_needed) return;
    const opened: ?OpenedRoot = if (l.from_path) reopenRoot(l.io) else .{ .dir = l.root, .owned = false };
    const root = opened orelse {
        log.warn("[pipelines] manifest not written: the manifest root did not open\n", .{});
        return;
    };
    defer if (root.owned) root.dir.close(l.io);
    var dir_buf: [manifest.Key.dir_len]u8 = undefined;
    const dir = l.key.dirName(&dir_buf);
    if (!with_archive or manifest_needed) {
        if (!write(l.a, l.io, root.dir, l.key)) return;
        l.written_gen = registry.generation;
        log.info("[pipelines] manifest {s} written again with a later warm: {d} recipes\n", .{ dir, total });
    }
    if (archive_needed) {
        if (writeArchiveForKey(l.io, l.key, dir) != null) {
            l.archive_loaded = true;
            l.archive_recipes = total;
        }
    }
}

/// Looks up this key's manifest. A problem with the directory or the
/// file is a case, never an error.
pub fn begin(a: std.mem.Allocator, io: std.Io, root: ?std.Io.Dir, why_no_root: []const u8, key: manifest.Key, key_ms: u64) Plan {
    var plan: Plan = .{ .a = a, .io = io, .root = root, .key = key, .key_ms = key_ms, .found = .none, .case = .off, .why = why_no_root, .threads = threadCount(), .begin_len = registry.recipes().len };
    const dir = root orelse return plan;
    plan.found = manifest.lookup(a, io, dir, key) catch |e| {
        plan.why = @errorName(e);
        plan.found = .none;
        return plan;
    };
    switch (plan.found) {
        .none => plan.case = .none,
        .unreadable => |u| {
            plan.case = .unreadable;
            plan.why = u.reason;
        },
        .same => plan.case = .same,
        .other => plan.case = .other_build,
    }
    return plan;
}

/// The plan of a load whose scope is `scope` (an arch's `coolerPipelineScope`), or none with the reason.
pub fn beginScope(a: std.mem.Allocator, io: std.Io, scope: anyerror![16]u8) Plan {
    const none: manifest.Key = .{ .scope = @splat('0'), .build = @splat('0') };
    const t0 = load_clock.now();
    const s = scope catch |e| return begin(a, io, null, @errorName(e), none, 0);
    const build = buildKey(a, io) catch |e| return begin(a, io, null, @errorName(e), none, 0);
    const key_ms = (load_clock.now() - t0) / std.time.ns_per_ms;
    var reason: []const u8 = "";
    const root = openRoot(io, &reason);
    var plan = begin(a, io, root, reason, .{ .scope = s, .build = build }, key_ms);
    plan.from_path = root != null;
    plan.owns_root = root != null and root_hook == null;
    return plan;
}

/// The plan of a load of `config` whose arch names its scope (`coolerPipelineScope`); null for an arch without one.
pub fn beginFor(a: std.mem.Allocator, io: std.Io, config: *const @import("../model.zig").ModelConfig) ?Plan {
    const tag = @import("config.zig").tagOf(config) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime @hasDecl(@import("registry.zig").Mod(t), "coolerPipelineScope"))
            beginScope(a, io, @import("registry.zig").Mod(t).coolerPipelineScope(config))
        else
            null,
    };
}

/// Late pipelines a manifest has: a request that made more rewrites it (`rewriteLate`), so the next load makes them.
var late_written: u64 = 0;

/// A request ended: the manifest takes what it compiled late.
pub fn requestEnded() void {
    const late = mlx.engine.latePipelines();
    if (late == late_written) return;
    late_written = late;
    rewriteLate();
}

test "pipelines: a load that leaves its manifest as it found it still removes the older builds of its scope but the newest" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const scope: [16]u8 = @splat('a');
    const mine: manifest.Key = .{ .scope = scope, .build = @splat('3') };
    const older: manifest.Key = .{ .scope = scope, .build = @splat('1') };
    const old: manifest.Key = .{ .scope = scope, .build = @splat('2') };
    for ([_]manifest.Key{ older, old, mine }, 1..) |k, second| {
        try manifest.write(a, io, tmp.dir, k, &.{});
        try manifest.setWrittenForTest(io, tmp.dir, k, @intCast(second * 1000));
    }
    var p = begin(a, io, tmp.dir, "", mine, 0);
    defer p.deinit();
    defer forget();
    try std.testing.expectEqual(Case.same, p.case);
    p.settled_gen = registry.generation;
    p.store();
    var buf: [manifest.Key.dir_len]u8 = undefined;
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, older.dirName(&buf), .{}));
    for ([_]manifest.Key{ old, mine }) |k| try tmp.dir.access(io, k.dirName(&buf), .{});
}

test "pipelines: a recipe a request compiled late and wrote into the manifest is in archive.bin once the next load has made it" {
    const t = std.testing;
    const metal = @import("../metal.zig");
    const stock = mlx.engine.stock_kernels;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var home_buf: [std.fs.max_path_bytes]u8 = undefined;
    try manifest.setRootFromHome(home_buf[0..try tmp.dir.realPath(t.io, &home_buf)]);
    defer manifest.clearRootForTest();
    defer forget();
    const scope: [16]u8 = @splat('b');
    const early: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedbfloat16", .key = "rms_loopedbfloat16" };
    const late: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedfloat16", .key = "rms_loopedfloat16" };

    // A cold load stores its warm's recipe; a request that compiles one late writes it into the manifest.
    registry.resetForTest();
    var key: manifest.Key = undefined;
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expect(!p.settle());
        registry.record(early);
        p.store();
        key = writtenKey() orelse return error.NoManifestWritten;
        registry.record(late);
        rewriteLate();
    }

    // The next process's load: the manifest names both, and it leaves an archive that holds both.
    registry.resetForTest();
    for ([_]manifest.Recipe{ early, late }) |r| stock.forget(r.key);
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expectEqual(Case.same, p.case);
        try t.expect(p.settle());
        p.store();
    }
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const arch = try cache.openArchive(try manifest.archivePath(&path_buf, manifest.configuredRoot().?, key));
    defer arch.release();
    const dev = try metal.device();
    const lib = try stock.lib(dev);
    for ([_][:0]const u8{ "rms_loopedbfloat16", "rms_loopedfloat16" }) |function| {
        const held = dev.pipelineFromArchive(arch, lib, function, &.{}, &.{}, true) catch |e| {
            std.debug.print("archive.bin does not hold {s}\n", .{function});
            return e;
        };
        held.release();
    }
}

test "pipelines: unchanged warm reload skips manifest rewrite, while new recipes or markers rewrite it" {
    const t = std.testing;
    const stock = mlx.engine.stock_kernels;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var home_buf: [std.fs.max_path_bytes]u8 = undefined;
    try manifest.setRootFromHome(home_buf[0..try tmp.dir.realPath(t.io, &home_buf)]);
    defer manifest.clearRootForTest();
    defer forget();

    const scope: [16]u8 = @splat('c');
    const r1: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedbfloat16", .key = "rms_loopedbfloat16" };
    const r2: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedfloat16", .key = "rms_loopedfloat16" };
    const sentinel_sec: i96 = 1_000_000;

    // 1. Cold load writes manifest.bin + archive.bin with r1 and marker m1.
    registry.resetForTest();
    var key: manifest.Key = undefined;
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expect(!p.settle());
        registry.record(r1);
        registry.recordMarker("warm", "m1");
        p.store();
        key = writtenKey() orelse return error.NoManifestWritten;
    }

    var dir_buf: [manifest.Key.dir_len]u8 = undefined;
    var path_buf: [64]u8 = undefined;
    const rel_manifest = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ key.dirName(&dir_buf), manifest.file_name });
    var root_dir = try std.Io.Dir.cwd().openDir(t.io, manifest.configuredRoot().?, .{ .iterate = true });
    defer root_dir.close(t.io);

    // 2. Unchanged warm reload: manifest.bin mtime stays at the sentinel (NOT rewritten).
    try manifest.setWrittenForTest(t.io, root_dir, key, @intCast(sentinel_sec));
    const mtime_before = (try root_dir.statFile(t.io, rel_manifest, .{})).mtime.toSeconds();
    try t.expectEqual(sentinel_sec, mtime_before);
    registry.resetForTest();
    stock.forget(r1.key);
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expectEqual(Case.same, p.case);
        try t.expect(p.settle());
        p.store();
    }
    try t.expectEqual(sentinel_sec, (try root_dir.statFile(t.io, rel_manifest, .{})).mtime.toSeconds());

    // 3. Adding a new recipe during warm DOES rewrite manifest.bin.
    registry.resetForTest();
    stock.forget(r1.key);
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expect(p.settle());
        registry.record(r2);
        p.store();
    }
    try t.expect((try root_dir.statFile(t.io, rel_manifest, .{})).mtime.toSeconds() != sentinel_sec);
    {
        var found = try manifest.lookup(t.allocator, t.io, root_dir, key);
        defer found.deinit();
        try t.expect(found == .same);
        var has_r2 = false;
        for (found.same.recipes) |r| if (r.eql(r2)) {
            has_r2 = true;
        };
        try t.expect(has_r2);
    }

    // 4. Adding a new warm marker after settle DOES rewrite manifest.bin.
    try manifest.setWrittenForTest(t.io, root_dir, key, @intCast(sentinel_sec));
    registry.resetForTest();
    for ([_]manifest.Recipe{ r1, r2 }) |r| stock.forget(r.key);
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expect(p.settle());
        registry.recordMarker("warm", "m2");
        p.store();
    }
    try t.expect((try root_dir.statFile(t.io, rel_manifest, .{})).mtime.toSeconds() != sentinel_sec);

    // 5. Adding an early marker BEFORE settle (unseen on disk) DOES rewrite manifest.bin.
    try manifest.setWrittenForTest(t.io, root_dir, key, @intCast(sentinel_sec));
    registry.resetForTest();
    for ([_]manifest.Recipe{ r1, r2 }) |r| stock.forget(r.key);
    registry.recordMarker("vision tower", "early-m3");
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expect(p.settle());
        p.store();
    }
    try t.expect((try root_dir.statFile(t.io, rel_manifest, .{})).mtime.toSeconds() != sentinel_sec);
    {
        var found = try manifest.lookup(t.allocator, t.io, root_dir, key);
        defer found.deinit();
        try t.expect(found == .same);
        var has_m3 = false;
        for (found.same.recipes) |r| if (r.kind == .marker and std.mem.eql(u8, r.key, "early-m3")) {
            has_m3 = true;
        };
        try t.expect(has_m3);
    }

    // 6. A non-marker recipe recorded between `beginScope` and `await` (unseen on disk) DOES rewrite manifest.bin.
    const r3: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedfloat32", .key = "rms_loopedfloat32" };
    try manifest.setWrittenForTest(t.io, root_dir, key, @intCast(sentinel_sec));
    registry.resetForTest();
    for ([_]manifest.Recipe{ r1, r2, r3 }) |r| stock.forget(r.key);
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        p.startAsync();
        registry.record(r3);
        try t.expect(p.await());
        try t.expect(p.manifest_dirty);
        p.store();
    }
    try t.expect((try root_dir.statFile(t.io, rel_manifest, .{})).mtime.toSeconds() != sentinel_sec);
    {
        var found = try manifest.lookup(t.allocator, t.io, root_dir, key);
        defer found.deinit();
        try t.expect(found == .same);
        var has_r3 = false;
        for (found.same.recipes) |r| if (r.eql(r3)) {
            has_r3 = true;
        };
        try t.expect(has_r3);
    }
}

test "pipelines: failed store write does not publish writtenKey, and empty same manifest with early marker marks dirty" {
    const t = std.testing;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    defer forget();
    defer registry.resetForTest();
    const key: manifest.Key = .{ .scope = @splat('e'), .build = @splat('1') };

    // 1. Cold load whose `write` fails (`registry.lost > 0`) must NOT remember `last` / publish `writtenKey()`.
    registry.resetForTest();
    registry.lost = 1;
    {
        var p = begin(t.allocator, t.io, tmp.dir, "", key, 0);
        defer p.deinit();
        try t.expect(!p.settle());
        p.store();
        try t.expect(writtenKey() == null);
    }
    var missing = try manifest.lookup(t.allocator, t.io, tmp.dir, key);
    defer missing.deinit();
    try t.expect(missing == .none);

    // 2. Empty `.same` manifest on disk: an early marker recorded before `await` marks `manifest_dirty` and writes.
    registry.resetForTest();
    try manifest.write(t.allocator, t.io, tmp.dir, key, &.{});
    registry.recordMarker("vision tower", "early-empty");
    {
        var p = begin(t.allocator, t.io, tmp.dir, "", key, 0);
        defer p.deinit();
        try t.expectEqual(Case.same, p.case);
        try t.expect(!p.settle());
        try t.expect(p.manifest_dirty);
        p.store();
    }
    var written = try manifest.lookup(t.allocator, t.io, tmp.dir, key);
    defer written.deinit();
    try t.expect(written == .same);
    var has_early = false;
    for (written.same.recipes) |r| if (r.kind == .marker and std.mem.eql(u8, r.key, "early-empty")) {
        has_early = true;
    };
    try t.expect(has_early);
}

test "pipelines: plan envelope cache obeys cold/warm trust, test default-off, verify-plan bypass, and corrupt fallback" {
    const t = std.testing;
    const stock = mlx.engine.stock_kernels;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var home_buf: [std.fs.max_path_bytes]u8 = undefined;
    try manifest.setRootFromHome(home_buf[0..try tmp.dir.realPath(t.io, &home_buf)]);
    defer manifest.clearRootForTest();
    defer forget();
    defer registry.resetForTest();
    defer plan_envelope_for_test = false;
    defer verify_plan_for_test = false;

    const scope: [16]u8 = @splat('f');
    const r1: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedbfloat16", .key = "rms_loopedbfloat16" };
    var env_key: [32]u8 = undefined;
    for (&env_key, 0..) |*b, i| b.* = @intCast(i + 0x31);
    const wide = [_]manifest.WideEntry{.{ .rows = 2048, .need = .{ .scratch = 32 << 20, .host = 2 << 20 } }};
    const env: manifest.PlanEnvelope = .{
        .arch = "test_arch",
        .key = env_key,
        .narrow = .{ .scratch = 8 << 20, .host = 1 << 20 },
        .encode = .{ .scratch = 4 << 20, .host = 512 << 10 },
        .wide = &wide,
    };

    // 1. Cold load: read is disallowed even with opt-in, while write stores the envelope beside manifest.bin.
    registry.resetForTest();
    plan_envelope_for_test = true;
    var key: manifest.Key = undefined;
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expect(!p.settle());
        try t.expect(!planEnvelopeReadAllowed());
        try t.expect(loadPlanEnvelope(t.allocator, "test_arch", env_key) == null);
        savePlanEnvelope(t.allocator, env);
        registry.record(r1);
        p.store();
        key = writtenKey() orelse return error.NoManifestWritten;
    }

    // 2. Trusted warm load: test default-off returns null; opt-in hits; verify_plan bypass returns null; corrupt returns null.
    registry.resetForTest();
    stock.forget(r1.key);
    {
        var p = beginScope(t.allocator, t.io, scope);
        defer p.deinit();
        try t.expectEqual(Case.same, p.case);
        try t.expect(p.settle());

        plan_envelope_for_test = false;
        try t.expect(!planEnvelopeReadAllowed());
        try t.expect(loadPlanEnvelope(t.allocator, "test_arch", env_key) == null);

        plan_envelope_for_test = true;
        try t.expect(planEnvelopeReadAllowed());
        var loaded = loadPlanEnvelope(t.allocator, "test_arch", env_key) orelse return error.ExpectedEnvelopeHit;
        defer loaded.deinit(t.allocator);
        try t.expectEqual(env.narrow, loaded.narrow);
        try t.expectEqual(env.encode, loaded.encode);
        try t.expectEqual(@as(usize, 1), loaded.wide.len);
        try t.expectEqual(wide[0], loaded.wide[0]);

        // SUSHI_VERIFY_PLAN bypass forces a miss.
        verify_plan_for_test = true;
        try t.expect(!planEnvelopeReadAllowed());
        try t.expect(loadPlanEnvelope(t.allocator, "test_arch", env_key) == null);
        verify_plan_for_test = false;

        // Corrupt sidecar on disk cleanly returns null (silent fallback).
        var root_dir = try std.Io.Dir.cwd().openDir(t.io, manifest.configuredRoot().?, .{});
        defer root_dir.close(t.io);
        var dir_buf: [manifest.Key.dir_len]u8 = undefined;
        var file_buf: [manifest.envelope_file_name_len]u8 = undefined;
        var rel_buf: [manifest.Key.dir_len + 1 + manifest.envelope_file_name_len]u8 = undefined;
        const rel = try std.fmt.bufPrint(&rel_buf, "{s}/{s}", .{ key.dirName(&dir_buf), manifest.planEnvelopeFileName(&file_buf, env_key) });
        try root_dir.writeFile(t.io, .{ .sub_path = rel, .data = "truncated" });
        try t.expect(loadPlanEnvelope(t.allocator, "test_arch", env_key) == null);
    }

    // 3. Once `Plan.deinit()` runs (even without `modelUnloaded()`/`forget()`, while `writtenKey()` stays live for
    // `rewriteLate()`), `active_envelope` and `activeManifestKey()` are cleared so a subsequent load without a
    // manifest Plan can never read or write into the previous model's envelope directory.
    try t.expect(writtenKey() != null);
    try t.expect(activeManifestKey() == null);
    try t.expect(!planEnvelopeReadAllowed());
    try t.expect(loadPlanEnvelope(t.allocator, "test_arch", env_key) == null);
    var env2 = env;
    env2.key[0] ^= 0xff;
    savePlanEnvelope(t.allocator, env2);
    {
        var root_dir = try std.Io.Dir.cwd().openDir(t.io, manifest.configuredRoot().?, .{});
        defer root_dir.close(t.io);
        try t.expectError(error.EnvelopeMissing, manifest.readPlanEnvelope(t.allocator, t.io, root_dir, key, "test_arch", env2.key));
    }
}
