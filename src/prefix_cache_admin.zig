//! The SSD prefix cache's admin surface: `GET /v1/prefix-cache` lists the namespaces on disk and which
//! loaded model owns each, `POST /v1/prefix-cache/clear` empties one model's tier or deletes the namespaces
//! no loaded model uses. The scan and the stale delete are filesystem-only and run on the connection thread;
//! a model's clear goes through its `DiskTier` on the inference thread, the tier's sole owner.
const std = @import("std");
const http = @import("http.zig");
const log = @import("log.zig");
const disk_placement = @import("disk_placement_client.zig");
const prefix_store = @import("prefix_store_client.zig");
const model_registry_mod = @import("model_registry.zig");
const prefix_cache_mod = @import("prefix_cache_client.zig");
const prefix_cache_ops = @import("prefix_cache_ops.zig");
const http_conn = @import("http_conn.zig");
const server_state = @import("server_state.zig");
const expectError = @import("test_expect.zig").expectError;

pub const ns_name_len = prefix_cache_ops.ns_name_len;
pub const isNamespaceName = prefix_cache_ops.isNamespaceName;
pub const namespaceId = prefix_cache_ops.namespaceId;
pub const namespaceOfRoot = prefix_cache_ops.namespaceOfRoot;
pub const Namespace = prefix_cache_ops.Namespace;
pub const scanNamespace = prefix_cache_ops.scanNamespace;
pub const scan = prefix_cache_ops.scan;
pub const Deleted = prefix_cache_ops.Deleted;
pub const deleteUnused = prefix_cache_ops.deleteUnused;
pub const deleteNamespaces = prefix_cache_ops.deleteNamespaces;
pub const deleteUnusedKvp = prefix_cache_ops.deleteUnusedKvp;
pub const ClearOutcome = prefix_cache_ops.ClearOutcome;
pub const ClearTier = prefix_cache_ops.ClearTier;
pub const ClearRequest = prefix_cache_ops.ClearRequest;
pub const runClear = prefix_cache_ops.runClear;

// ── HTTP ──

const Loaded = struct { id: []const u8, entry: *model_registry_mod.LoadedModel, snap: model_registry_mod.DiskStats.Snapshot, ready: bool };

/// This process's models with an SSD tier: a model holds its namespace while it loads, serves and evicts, so a
/// clear never takes it from under a load or an eviction. Entry pointers stay valid while the server runs (stubs stay
/// registered).
fn loadedTiers(allocator: std.mem.Allocator, registry: *model_registry_mod.ModelRegistry) ![]Loaded {
    var list = std.ArrayList(Loaded).empty;
    errdefer list.deinit(allocator);
    registry.mutex.lockUncancelable(registry.io);
    defer registry.mutex.unlock(registry.io);
    var it = registry.entries.valueIterator();
    while (it.next()) |p| {
        const e = p.*;
        switch (e.state) {
            .loading, .ready, .evicting => {},
            .unloaded, .error_state => continue,
        }
        const snap = e.disk_stats.snapshot();
        if (snap.namespace == 0) continue;
        try list.append(allocator, .{ .id = e.id, .entry = e, .snap = snap, .ready = e.state == .ready });
    }
    return list.toOwnedSlice(allocator);
}

/// This process's models with any clearable cache state (SSD namespace, RAM `HotPrefixCache`, or `VisionEmbCache`).
/// Used by `scope == "all"` so RAM-only and vision-only loaded models are cleared alongside SSD-backed ones.
fn loadedClearableModels(allocator: std.mem.Allocator, registry: *model_registry_mod.ModelRegistry) ![]Loaded {
    var list = std.ArrayList(Loaded).empty;
    errdefer list.deinit(allocator);
    registry.mutex.lockUncancelable(registry.io);
    defer registry.mutex.unlock(registry.io);
    var it = registry.entries.valueIterator();
    while (it.next()) |p| {
        const e = p.*;
        switch (e.state) {
            .loading, .ready, .evicting => {},
            .unloaded, .error_state => continue,
        }
        const snap = e.disk_stats.snapshot();
        if (snap.namespace == 0 and e.prefix_cache == null and e.vision_encoder == null and e.handle == null) continue;
        try list.append(allocator, .{ .id = e.id, .entry = e, .snap = snap, .ready = e.state == .ready });
    }
    return list.toOwnedSlice(allocator);
}

fn ownerOf(loaded: []const Loaded, id: u64) ?Loaded {
    for (loaded) |l| if (l.snap.namespace == id) return l;
    return null;
}

fn resolvedUsedBytes(n: Namespace, owner: ?Loaded) u64 {
    const o = owner orelse return n.bytes;
    return if (o.ready or o.snap.used > 0) o.snap.used else n.bytes;
}

pub fn renderList(
    allocator: std.mem.Allocator,
    root: []const u8,
    volume: ?disk_placement.VolumeSpace,
    volume_name: ?[]const u8,
    volume_path: []const u8,
    namespaces: []const Namespace,
    loaded: []const Loaded,
    live_elsewhere: []const bool,
) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    const w = &out.writer;
    const esc_root = try http.jsonEscape(allocator, root);
    defer allocator.free(esc_root);
    try w.print("{{\"root\":{s},\"volume\":", .{esc_root});
    if (volume) |v| {
        const esc_name = if (volume_name) |name| try http.jsonEscape(allocator, name) else try allocator.dupe(u8, "null");
        defer allocator.free(esc_name);
        const esc_path = try http.jsonEscape(allocator, volume_path);
        defer allocator.free(esc_path);
        try w.print("{{\"name\":{s},\"path\":{s},\"free_bytes\":{d},\"total_bytes\":{d}}}", .{ esc_name, esc_path, v.free, v.total });
    } else try w.writeAll("null");
    var total: u64 = 0;
    var total_logical: u64 = 0;
    var total_kvp: u64 = 0;
    for (namespaces) |n| {
        const owner = ownerOf(loaded, n.id);
        const used_bytes = resolvedUsedBytes(n, owner);
        const logical_bytes = @max(n.logical_bytes, used_bytes);
        total +|= used_bytes;
        total_logical +|= logical_bytes;
        total_kvp +|= n.kvp_bytes;
    }
    try w.print(",\"total_bytes\":{d},\"total_logical_bytes\":{d},\"total_kvp_bytes\":{d},\"namespaces\":[", .{ total, total_logical, total_kvp });
    for (namespaces, 0..) |n, i| {
        const owner = ownerOf(loaded, n.id);
        const used_bytes = resolvedUsedBytes(n, owner);
        const logical_bytes = @max(n.logical_bytes, used_bytes);
        const other = live_elsewhere[i] and owner == null;
        try w.print("{s}{{\"id\":\"{s}\",\"bytes\":{d},\"logical_bytes\":{d},\"kvp_bytes\":{d},\"entries\":{d},\"newest_mtime\":{d},", .{
            if (i == 0) "" else ",", n.nameBuf(), used_bytes, logical_bytes, n.kvp_bytes, n.entries, @divTrunc(n.newest_ns, std.time.ns_per_s),
        });
        if (owner) |o| {
            const esc_id = try http.jsonEscape(allocator, o.id);
            defer allocator.free(esc_id);
            try w.print("\"model\":{s},\"stale\":false,\"held_by_other_process\":false,\"tier\":{{\"used_bytes\":{d},\"cap_bytes\":{d},\"entries\":{d},\"written_bytes\":{d}}}}}", .{
                esc_id, used_bytes, o.snap.budget, o.snap.entries, o.snap.written,
            });
        } else {
            try w.print("\"model\":null,\"stale\":{},\"held_by_other_process\":{},\"tier\":null}}", .{ !other, other });
        }
    }
    try w.writeAll("]}");
    return out.toOwnedSlice();
}

fn cacheRoot(allocator: std.mem.Allocator) ![]u8 {
    return disk_placement.defaultBaseDir(allocator);
}

pub fn handleList(allocator: std.mem.Allocator, stream: *http_conn.Conn) !void {
    const registry = server_state.shared().global_registry orelse {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", http.not_ready_message, 503);
        return;
    };
    const root = cacheRoot(allocator) catch {
        try http_conn.sendErrorResponse(allocator, stream, "500 Internal Server Error", "internal_error", "No cache directory", 500);
        return;
    };
    defer allocator.free(root);
    const loaded = try loadedTiers(allocator, registry);
    defer allocator.free(loaded);
    const namespaces = try scan(allocator, stream.io, root);
    defer allocator.free(namespaces);
    const other = try allocator.alloc(bool, namespaces.len);
    defer allocator.free(other);
    for (namespaces, other) |n, *o| {
        o.* = false;
        if (ownerOf(loaded, n.id) != null) continue;
        const nb = n.nameBuf();
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = std.fmt.bufPrint(&buf, "{s}/{s}", .{ root, nb }) catch continue;
        o.* = disk_placement.namespaceIsLive(stream.io, path);
    }
    const volume_info = try disk_placement.cacheVolume(allocator);
    defer volume_info.deinit(allocator);
    const body = try renderList(allocator, root, volume_info.space, volume_info.name, volume_info.path, namespaces, loaded, other);
    defer allocator.free(body);
    try http_conn.sendResponse(stream, "200 OK", "application/json", body);
}

const Scope = enum { model, stale, all, namespace, kvp };

/// The `id` of a namespace-scope clear: a namespace folder name.
fn clearNamespaceId(obj: std.json.ObjectMap) ?u64 {
    const v = obj.get("id") orelse return null;
    return if (v == .string) namespaceId(v.string) else null;
}

/// The `model` field of a model-scope clear. Empty and `sushi` mean the default model to the registry, so a
/// missing or non-string field must not reach it.
fn clearModelId(obj: std.json.ObjectMap) ?[]const u8 {
    const m = obj.get("model") orelse return null;
    return if (m == .string and m.string.len > 0) m.string else null;
}

pub fn parseScope(name: []const u8) ?Scope {
    return std.meta.stringToEnum(Scope, name);
}

pub fn parseTier(name: []const u8) ?ClearTier {
    return std.meta.stringToEnum(ClearTier, name);
}

/// Parses optional `"tier"` from a clear request JSON object: absent defaults to `.all`;
/// non-string or unknown values return `null` (caller responds HTTP 400).
pub fn clearTierOf(obj: std.json.ObjectMap) ?ClearTier {
    const val = obj.get("tier") orelse return .all;
    if (val != .string) return null;
    return parseTier(val.string);
}

/// SSD-only scopes (`namespace`, `stale`, `kvp`) never touch RAM and reject `tier: "ram"`.
pub fn tierAllowedForScope(scope: Scope, tier: ClearTier) bool {
    return !(tier == .ram and (scope == .namespace or scope == .stale or scope == .kvp));
}

pub fn handleClear(allocator: std.mem.Allocator, stream: *http_conn.Conn, request_body: []const u8) !void {
    const sch = server_state.shared().global_scheduler orelse {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", http.not_ready_message, 503);
        return;
    };
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, request_body, .{}) catch {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Body must be JSON", 400);
        return;
    };
    defer parsed.deinit();
    const obj = if (parsed.value == .object) parsed.value.object else {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Body must be a JSON object", 400);
        return;
    };
    const scope_name = if (obj.get("scope")) |s| (if (s == .string) s.string else "") else "";
    const scope = parseScope(scope_name) orelse {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "scope must be \"model\", \"namespace\", \"stale\", \"all\" or \"kvp\"", 400);
        return;
    };
    const tier = clearTierOf(obj) orelse {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "tier must be \"ram\", \"ssd\" or \"all\"", 400);
        return;
    };
    if (!tierAllowedForScope(scope, tier)) {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "tier \"ram\" is only valid for scope \"model\" or \"all\"", 400);
        return;
    }
    const root = cacheRoot(allocator) catch {
        try http_conn.sendErrorResponse(allocator, stream, "500 Internal Server Error", "internal_error", "No cache directory", 500);
        return;
    };
    defer allocator.free(root);

    var model_freed: u64 = 0;
    var model_ram_freed: u64 = 0;
    var model_vision_freed: u64 = 0;
    var model_entries: u32 = 0;
    var busy = std.ArrayList([]const u8).empty;
    defer busy.deinit(allocator);
    var namespace_result: ?Deleted = null;

    if (scope == .namespace) {
        const ns = clearNamespaceId(obj) orelse {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "id must be a 16-digit lowercase hex namespace name", 400);
            return;
        };
        const loaded = try loadedTiers(allocator, sch.registry);
        defer allocator.free(loaded);
        if (ownerOf(loaded, ns) != null) {
            try http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "namespace_in_use", "A loaded model uses this namespace; clear it with scope \"model\"", 409);
            return;
        }
        namespace_result = deleteNamespaces(allocator, stream.io, root, &.{}, ns);
        const r = namespace_result.?;
        if (r.namespaces == 0 and r.skipped_live == 0 and r.refused_links == 0) {
            try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "namespace_not_found", "No such namespace in the cache", 404);
            return;
        }
    }

    if (scope == .model) {
        const id = clearModelId(obj) orelse {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "model must be a model id", 400);
            return;
        };
        const entry = sch.registry.resolveEntry(id) catch |err| {
            const no_default = err == error.NoDefaultModel;
            try http_conn.sendErrorResponse(allocator, stream, if (no_default) "503 Service Unavailable" else "404 Not Found", if (no_default) "no_model" else "model_not_found", if (no_default) http.no_model_message else "Unknown model id", if (no_default) 503 else 404);
            return;
        };
        const r = sch.prefixAdmin(.{ .entry = entry, .tier = tier }) catch {
            try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", http.shutting_down_type, http.shutting_down_message, 503);
            return;
        };
        switch (r.outcome) {
            .not_loaded => {
                try http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "model_not_loaded", "The model is not loaded or has no prefix or vision cache; use scope \"stale\" to delete the caches of unloaded models", 409);
                return;
            },
            .busy => {
                try http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "model_busy", "A request is using the model; retry when it finishes", 409);
                return;
            },
            .cleared => {
                model_freed = r.freed_bytes;
                model_ram_freed = r.ram_freed_bytes;
                model_vision_freed = r.vision_freed_bytes;
                model_entries = r.entries_removed;
            },
        }
    }

    if (scope == .all) {
        const loaded = try loadedClearableModels(allocator, sch.registry);
        defer allocator.free(loaded);
        for (loaded) |l| {
            // A model mid-load or mid-eviction is left alone, as a busy one is.
            if (!l.ready) {
                try busy.append(allocator, l.id);
                continue;
            }
            const r = sch.prefixAdmin(.{ .entry = l.entry, .tier = tier }) catch break;
            switch (r.outcome) {
                .cleared => {
                    model_freed +|= r.freed_bytes;
                    model_ram_freed +|= r.ram_freed_bytes;
                    model_vision_freed +|= r.vision_freed_bytes;
                    model_entries += r.entries_removed;
                },
                .busy => try busy.append(allocator, l.id),
                .not_loaded => {},
            }
        }
    }

    if (scope == .kvp) {
        const loaded = try loadedTiers(allocator, sch.registry);
        defer allocator.free(loaded);
        for (loaded) |l| {
            if (!l.ready) {
                try busy.append(allocator, l.id);
                continue;
            }
            const r = sch.prefixAdmin(.{ .entry = l.entry, .action = .clear_kvp }) catch break;
            switch (r.outcome) {
                .cleared => {
                    model_freed +|= r.freed_bytes;
                    model_entries += r.entries_removed;
                },
                .busy => try busy.append(allocator, l.id),
                .not_loaded => {},
            }
        }
    }

    var stale: Deleted = namespace_result orelse .{};
    if (scope == .kvp) {
        const loaded = try loadedTiers(allocator, sch.registry);
        defer allocator.free(loaded);
        var keep = try allocator.alloc(u64, loaded.len);
        defer allocator.free(keep);
        for (loaded, 0..) |l, i| keep[i] = l.snap.namespace;
        stale = deleteUnusedKvp(allocator, stream.io, root, keep);
    }
    if (scope == .stale or (scope == .all and tier != .ram)) {
        const loaded = try loadedTiers(allocator, sch.registry);
        defer allocator.free(loaded);
        var keep = try allocator.alloc(u64, loaded.len);
        defer allocator.free(keep);
        for (loaded, 0..) |l, i| keep[i] = l.snap.namespace;
        stale = deleteUnused(allocator, stream.io, root, keep);
    }

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;
    try w.print("{{\"scope\":\"{s}\",\"tier\":\"{s}\",\"freed_bytes\":{d},\"model_freed_bytes\":{d},\"ram_freed_bytes\":{d},\"vision_freed_bytes\":{d},\"model_entries_removed\":{d},\"stale_freed_bytes\":{d},\"stale_namespaces_removed\":{d},\"skipped_live_namespaces\":{d},\"refused_symlinks\":{d},\"busy_models\":[", .{
        @tagName(scope), @tagName(tier), model_freed +| stale.bytes, model_freed, model_ram_freed, model_vision_freed, model_entries, stale.bytes, stale.namespaces, stale.skipped_live, stale.refused_links,
    });
    for (busy.items, 0..) |id, i| {
        const esc = try http.jsonEscape(allocator, id);
        defer allocator.free(esc);
        try w.print("{s}{s}", .{ if (i == 0) "" else ",", esc });
    }
    try w.writeAll("]}");
    log.info("[prefix-cache-admin] clear scope={s} tier={s}: freed {d} MB (ram {d} MB, vision {d} MB)\n", .{
        @tagName(scope), @tagName(tier), (model_freed +| stale.bytes) >> 20, model_ram_freed >> 20, model_vision_freed >> 20,
    });
    try http_conn.sendResponse(stream, "200 OK", "application/json", out.written());
}

// ── Tests ──

const testing = std.testing;

fn filler(comptime n: usize) *const [n]u8 {
    const bytes: [n]u8 = @splat('f');
    return &bytes;
}

fn put(tmp: *testing.TmpDir, io: std.Io, rel: []const u8, data: []const u8) !void {
    if (std.fs.path.dirname(rel)) |d| try tmp.dir.createDirPath(io, d);
    try tmp.dir.writeFile(io, .{ .sub_path = rel, .data = data });
}

fn tmpRoot(tmp: *testing.TmpDir, io: std.Io, buf: []u8) ![]const u8 {
    return buf[0..try tmp.dir.realPath(io, buf)];
}

fn zpath(buf: []u8, comptime fmt: []const u8, args: anytype) ![:0]u8 {
    return std.fmt.bufPrintSentinel(buf, fmt, args, 0);
}

test "prefix cache admin: isNamespaceName: only a 16-digit lowercase hex name is a namespace" {
    try testing.expect(isNamespaceName("0123456789abcdef"));
    try testing.expect(!isNamespaceName("0123456789ABCDEF"));
    try testing.expect(!isNamespaceName("0123456789abcde"));
    try testing.expect(!isNamespaceName("0123456789abcdeg"));
    try testing.expect(!isNamespaceName("models"));
    try testing.expectEqual(@as(u64, 0xabc), namespaceId("0000000000000abc").?);
}

test "prefix cache admin: namespaceOfRoot: a private root belongs to the namespace above it" {
    try testing.expectEqual(@as(u64, 0xabc), namespaceOfRoot("/c/0000000000000abc", false));
    try testing.expectEqual(@as(u64, 0xabc), namespaceOfRoot("/c/0000000000000abc/p1-0", true));
    try testing.expectEqual(@as(u64, 0), namespaceOfRoot("/c/other", false));
}

test "prefix cache admin: scan: sizes, entries and newest mtime per namespace; a hard link counts once; other directories are not namespaces" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    try put(&tmp, io, "00000000000000a1/e1/meta.json", "{}");
    try put(&tmp, io, "00000000000000a1/e1/c0.safetensors", filler(1000));
    try put(&tmp, io, "00000000000000a1/e2/meta.json", "{}");
    try put(&tmp, io, "00000000000000a1/e3/c0.safetensors", filler(50));
    try put(&tmp, io, "00000000000000a1/p9-0/e1/meta.json", "{}");
    try put(&tmp, io, "notes/e1/meta.json", "{}");
    try put(&tmp, io, "00000000000000b2/e1/meta.json", "{}");

    var sbuf: [1024]u8 = undefined;
    const src = try zpath(&sbuf, "{s}/00000000000000a1/e1/c0.safetensors", .{base});
    var dbuf: [1024]u8 = undefined;
    const dst = try zpath(&dbuf, "{s}/00000000000000a1/e2/c0.safetensors", .{base});
    try testing.expectEqual(@as(c_int, 0), std.c.link(src, dst));

    const found = try scan(testing.allocator, io, base);
    defer testing.allocator.free(found);
    try testing.expectEqual(@as(usize, 2), found.len);
    try testing.expectEqual(@as(u64, 0xa1), found[0].id);
    try testing.expectEqual(@as(u64, 1000 + 50 + 3 * 2), found[0].bytes);
    try testing.expectEqual(@as(u32, 3), found[0].entries);
    try testing.expect(found[0].newest_ns > 0);
    try testing.expectEqual(@as(u32, 1), found[1].entries);
}

test "prefix cache admin: scan lists a namespace's entries, bytes and newest manifest alike on plain files and on the content-addressed layer, and leaves a live layer as it was" {
    try @import("tensor.zig").requireGpu();
    const io = testing.io;
    const kv_disk_cache = @import("kv_disk_client.zig");
    const KVCache = @import("kv_cache.zig").KVCache;
    const s = @import("tensor.zig").gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try @import("kv_disk_cache_fixtures_test.zig").fillCache(&cache, s, 2, 600, 8, 0.0, .float32);

    const name = "00000000000000b2";
    var tier = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, name, 0, 128);
    tier.ssd_first = true;
    tier.armTestSpace(1 << 40, 1 << 41);
    tier.enableBackgroundWriter();
    // Two records diverging at 520: the second hard-links the four whole chunks they share.
    for (0..2) |k| {
        var tokens: [600]u32 = undefined;
        for (&tokens, 0..) |*tk, i| tk.* = @intCast(if (i < 520) i + 7 else i + 7 + 10_000 * k);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    }
    tier.drainWriter();
    defer tier.deinit();
    const layer = scanNamespace(testing.allocator, io, base, 0xb2);
    try testing.expectEqual(@as(u32, 2), layer.entries);
    try testing.expectEqual(tier.diskBytes(), layer.bytes);
    try testing.expect(layer.logical_bytes >= tier.total_bytes);
    try testing.expect(layer.newest_ns > 0);

    // The scan read the live layer without changing it: the tier keeps writing and reopens whole.
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*tk, i| tk.* = @intCast(i + 50_000);
    _ = try tier.appendCommit(cache.entries, 600, cache.config, &tokens, false, null, s);
    tier.drainWriter();
    try testing.expectEqual(@as(u32, 3), scanNamespace(testing.allocator, io, base, 0xb2).entries);
    tier.deinit();
    tier = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, name, 0, 128);
    try testing.expectEqual(@as(usize, 3), tier.entryCount());
}

test "prefix cache admin: deleteUnused: keeps the named namespaces and non-cache directories, refuses a symlink out of the root, skips a held root" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    try put(&tmp, io, "root/00000000000000a1/e1/meta.json", "{}");
    try put(&tmp, io, "root/00000000000000a1/e1/c0.safetensors", filler(500));
    try put(&tmp, io, "root/00000000000000b2/e1/c0.safetensors", filler(300));
    try put(&tmp, io, "root/00000000000000c3/e1/c0.safetensors", filler(100));
    try put(&tmp, io, "root/notes/keep.txt", "mine");
    try put(&tmp, io, "outside/precious.bin", "do not delete");

    var lbuf: [1024]u8 = undefined;
    const target = try zpath(&lbuf, "{s}/outside", .{base});
    var link_buf: [1024]u8 = undefined;
    const link = try zpath(&link_buf, "{s}/root/00000000000000d4", .{base});
    try testing.expectEqual(@as(c_int, 0), std.c.symlink(target, link));

    var rbuf: [1024]u8 = undefined;
    const root = try std.fmt.bufPrint(&rbuf, "{s}/root", .{base});
    var held_buf: [1024]u8 = undefined;
    const held_path = try std.fmt.bufPrint(&held_buf, "{s}/00000000000000c3", .{root});
    const held = (try disk_placement.lockRoot(io, held_path)).?;
    defer held.close(io);

    const res = deleteUnused(testing.allocator, io, root, &.{0xa1});
    try testing.expectEqual(@as(u32, 1), res.namespaces);
    try testing.expectEqual(@as(u64, 300), res.bytes);
    try testing.expectEqual(@as(u32, 1), res.skipped_live);
    try testing.expectEqual(@as(u32, 1), res.refused_links);
    try tmp.dir.access(io, "root/00000000000000a1/e1/meta.json", .{});
    try tmp.dir.access(io, "root/00000000000000c3/e1/c0.safetensors", .{});
    try tmp.dir.access(io, "root/notes/keep.txt", .{});
    try tmp.dir.access(io, "outside/precious.bin", .{});
    try expectError(error.FileNotFound, tmp.dir.access(io, "root/00000000000000b2", .{}));
}

test "prefix cache admin: clearModelId: a model-scope clear names its model, a missing or non-string one is refused" {
    const parse = struct {
        fn run(arena: std.mem.Allocator, body: []const u8) !std.json.ObjectMap {
            return (try std.json.parseFromSliceLeaky(std.json.Value, arena, body, .{})).object;
        }
    }.run;
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    try testing.expectEqualStrings("m", clearModelId(try parse(a, "{\"scope\":\"model\",\"model\":\"m\"}")).?);
    try testing.expect(clearModelId(try parse(a, "{\"scope\":\"model\"}")) == null);
    try testing.expect(clearModelId(try parse(a, "{\"scope\":\"model\",\"model\":null}")) == null);
    try testing.expect(clearModelId(try parse(a, "{\"scope\":\"model\",\"model\":5}")) == null);
    try testing.expect(clearModelId(try parse(a, "{\"scope\":\"model\",\"model\":\"\"}")) == null);
}

test "prefix cache admin: deleteUnused: a namespace whose private root another process holds is skipped whole" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    try put(&tmp, io, "root/00000000000000c3/e1/c0.safetensors", filler(100));
    try put(&tmp, io, "root/00000000000000c3/p999-0/e1/c0.safetensors", filler(100));
    var rbuf: [1024]u8 = undefined;
    const root = try std.fmt.bufPrint(&rbuf, "{s}/root", .{base});
    var held_buf: [1024]u8 = undefined;
    const held_path = try std.fmt.bufPrint(&held_buf, "{s}/00000000000000c3/p999-0", .{root});
    const held = (try disk_placement.lockRoot(io, held_path)).?;
    defer held.close(io);

    const res = deleteUnused(testing.allocator, io, root, &.{});
    try testing.expectEqual(@as(u32, 0), res.namespaces);
    try testing.expectEqual(@as(u32, 1), res.skipped_live);
    try tmp.dir.access(io, "root/00000000000000c3/p999-0/e1/c0.safetensors", .{});
    try tmp.dir.access(io, "root/00000000000000c3/e1/c0.safetensors", .{});
}

test "prefix cache admin: deleteNamespaces: one namespace by id; a held, symlinked or absent one is not deleted" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    try put(&tmp, io, "root/00000000000000a1/e1/c0.safetensors", filler(100));
    try put(&tmp, io, "root/00000000000000b2/e1/c0.safetensors", filler(200));
    try put(&tmp, io, "root/00000000000000c3/p9-0/e1/c0.safetensors", filler(300));
    var rbuf: [1024]u8 = undefined;
    const root = try std.fmt.bufPrint(&rbuf, "{s}/root", .{base});

    var held_buf: [1024]u8 = undefined;
    const held_path = try std.fmt.bufPrint(&held_buf, "{s}/00000000000000c3/p9-0", .{root});
    const held = (try disk_placement.lockRoot(io, held_path)).?;
    defer held.close(io);

    const one = deleteNamespaces(testing.allocator, io, root, &.{}, 0xb2);
    try testing.expectEqual(@as(u32, 1), one.namespaces);
    try testing.expectEqual(@as(u64, 200), one.bytes);
    try tmp.dir.access(io, "root/00000000000000a1/e1/c0.safetensors", .{});
    try expectError(error.FileNotFound, tmp.dir.access(io, "root/00000000000000b2", .{}));

    const live = deleteNamespaces(testing.allocator, io, root, &.{}, 0xc3);
    try testing.expectEqual(@as(u32, 0), live.namespaces);
    try testing.expectEqual(@as(u32, 1), live.skipped_live);
    try tmp.dir.access(io, "root/00000000000000c3/p9-0/e1/c0.safetensors", .{});

    const none = deleteNamespaces(testing.allocator, io, root, &.{}, 0xdd);
    try testing.expectEqual(@as(u32, 0), none.namespaces + none.skipped_live + none.refused_links);
}

test "prefix cache admin: clearNamespaceId: only a namespace folder name names a namespace" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const parse = struct {
        fn run(arena: std.mem.Allocator, body: []const u8) !std.json.ObjectMap {
            return (try std.json.parseFromSliceLeaky(std.json.Value, arena, body, .{})).object;
        }
    }.run;
    try testing.expectEqual(@as(?u64, 0xa1), clearNamespaceId(try parse(a, "{\"id\":\"00000000000000a1\"}")));
    try testing.expectEqual(@as(?u64, null), clearNamespaceId(try parse(a, "{}")));
    try testing.expectEqual(@as(?u64, null), clearNamespaceId(try parse(a, "{\"id\":5}")));
    try testing.expectEqual(@as(?u64, null), clearNamespaceId(try parse(a, "{\"id\":\"../etc\"}")));
}

test "prefix cache admin: a namespace this process's model holds is owned while it loads, serves or evicts, never while unloaded" {
    const reg = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 4, 0, null);
    defer reg.deinit();
    const Case = struct { id: []const u8, state: model_registry_mod.LoadState, ns: u64, owned: bool };
    const cases = [_]Case{
        .{ .id = "loading", .state = .loading, .ns = 0xa1, .owned = true },
        .{ .id = "ready", .state = .ready, .ns = 0xb2, .owned = true },
        .{ .id = "evicting", .state = .evicting, .ns = 0xc3, .owned = true },
        .{ .id = "unloaded", .state = .unloaded, .ns = 0xd4, .owned = false },
        .{ .id = "failed", .state = .error_state, .ns = 0xe5, .owned = false },
    };
    for (cases) |c| {
        const e = try reg.registerStub(c.id, c.id, 10);
        e.state = c.state;
        e.disk_stats.publish(.{ .namespace = c.ns });
    }
    defer for (cases) |c| {
        reg.entries.get(c.id).?.state = .unloaded;
    };
    // A namespace clear answers 409 for an owned one, and the stale sweep keeps it.
    const held = try loadedTiers(testing.allocator, reg);
    defer testing.allocator.free(held);
    for (cases) |c| {
        errdefer std.debug.print("\n{s}: owned {}\n", .{ c.id, ownerOf(held, c.ns) != null });
        try testing.expectEqual(c.owned, ownerOf(held, c.ns) != null);
    }
}

test "prefix cache admin: renderList: a loaded model's namespace carries its tier, the rest are stale or held elsewhere" {
    const ns = [_]Namespace{ .{ .id = 0xa1, .bytes = 10, .entries = 1, .newest_ns = 5 * std.time.ns_per_s }, .{ .id = 0xb2, .bytes = 20 }, .{ .id = 0xc3 } };
    var entry: model_registry_mod.LoadedModel = undefined;
    const loaded = [_]Loaded{.{ .id = "m", .entry = &entry, .snap = .{ .budget = 100, .used = 10, .entries = 1, .written = 77, .namespace = 0xa1 }, .ready = true }};
    const body = try renderList(testing.allocator, "/cache", .{ .free = 9, .total = 99 }, "test-volume", "/cache", &ns, &loaded, &.{ false, false, true });
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try testing.expectEqual(@as(i64, 30), root.get("total_bytes").?.integer);
    try testing.expectEqual(@as(i64, 9), root.get("volume").?.object.get("free_bytes").?.integer);
    try testing.expectEqualStrings("test-volume", root.get("volume").?.object.get("name").?.string);
    try testing.expectEqualStrings("/cache", root.get("volume").?.object.get("path").?.string);
    const rows = root.get("namespaces").?.array.items;
    try testing.expectEqualStrings("m", rows[0].object.get("model").?.string);
    try testing.expectEqual(@as(i64, 77), rows[0].object.get("tier").?.object.get("written_bytes").?.integer);
    try testing.expectEqual(@as(i64, 5), rows[0].object.get("newest_mtime").?.integer);
    try testing.expect(rows[1].object.get("stale").?.bool);
    try testing.expect(!rows[2].object.get("stale").?.bool);
    try testing.expect(rows[2].object.get("held_by_other_process").?.bool);
}

test "prefix cache admin: renderList (#1365): physical tier.used_bytes backs bytes and total_bytes while preserving logical_bytes" {
    const gib: u64 = 1024 * 1024 * 1024;
    const ns = [_]Namespace{
        // Loaded tier: content-addressed dedup holds 184 GiB physical vs 437 GiB logical on a 400 GiB cap.
        .{ .id = 0xa1, .bytes = 190 * gib, .logical_bytes = 437 * gib, .entries = 12, .newest_ns = 9 * std.time.ns_per_s },
        // Stale namespace: no loaded owner -> uses scanned physical bytes and preserves logical_bytes.
        .{ .id = 0xb2, .bytes = 12 * gib, .logical_bytes = 28 * gib, .entries = 3 },
        // Non-deduplicated stale namespace where logical_bytes was unset (0) -> floors at used_bytes.
        .{ .id = 0xc3, .bytes = 4 * gib, .entries = 1 },
    };
    var entry: model_registry_mod.LoadedModel = undefined;
    const loaded = [_]Loaded{.{
        .id = "DeepSeek-V4.1",
        .entry = &entry,
        .snap = .{ .budget = 400 * gib, .used = 184 * gib, .entries = 12, .written = 500 * gib, .namespace = 0xa1 },
        .ready = true,
    }};
    const body = try renderList(testing.allocator, "/cache", .{ .free = 1000 * gib, .total = 2000 * gib }, "Data", "/cache", &ns, &loaded, &.{ false, false, false });
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try testing.expectEqual(@as(i64, @intCast((184 + 12 + 4) * gib)), root.get("total_bytes").?.integer);
    try testing.expectEqual(@as(i64, @intCast((437 + 28 + 4) * gib)), root.get("total_logical_bytes").?.integer);
    const rows = root.get("namespaces").?.array.items;
    try testing.expectEqual(@as(i64, @intCast(184 * gib)), rows[0].object.get("bytes").?.integer);
    try testing.expectEqual(@as(i64, @intCast(437 * gib)), rows[0].object.get("logical_bytes").?.integer);
    try testing.expectEqual(@as(i64, @intCast(184 * gib)), rows[0].object.get("tier").?.object.get("used_bytes").?.integer);
    try testing.expectEqual(@as(i64, @intCast(12 * gib)), rows[1].object.get("bytes").?.integer);
    try testing.expectEqual(@as(i64, @intCast(28 * gib)), rows[1].object.get("logical_bytes").?.integer);
    try testing.expectEqual(@as(i64, @intCast(4 * gib)), rows[2].object.get("bytes").?.integer);
    try testing.expectEqual(@as(i64, @intCast(4 * gib)), rows[2].object.get("logical_bytes").?.integer);
}

test "prefix cache admin: renderList (#1365): loading owner falls back to scanned bytes when snap.used is 0, while empty ready owner stays 0" {
    const gib: u64 = 1024 * 1024 * 1024;
    const ns = [_]Namespace{
        // Loading owner whose DiskStats snapshot has not yet published used bytes: fall back to scanned physical bytes.
        .{ .id = 0xa1, .bytes = 50 * gib, .logical_bytes = 90 * gib, .entries = 4 },
        // Loading owner whose DiskStats snapshot already published used bytes: prefer live snap.used.
        .{ .id = 0xb2, .bytes = 35 * gib, .logical_bytes = 70 * gib, .entries = 3 },
        // Ready owner whose cache is genuinely empty: stay 0 even if directory metadata scanned non-zero.
        .{ .id = 0xc3, .bytes = 64, .logical_bytes = 64, .entries = 0 },
    };
    var e1: model_registry_mod.LoadedModel = undefined;
    var e2: model_registry_mod.LoadedModel = undefined;
    var e3: model_registry_mod.LoadedModel = undefined;
    const loaded = [_]Loaded{
        .{ .id = "loading-unpub", .entry = &e1, .snap = .{ .budget = 200 * gib, .used = 0, .entries = 0, .namespace = 0xa1 }, .ready = false },
        .{ .id = "loading-pub", .entry = &e2, .snap = .{ .budget = 200 * gib, .used = 30 * gib, .entries = 3, .namespace = 0xb2 }, .ready = false },
        .{ .id = "ready-empty", .entry = &e3, .snap = .{ .budget = 200 * gib, .used = 0, .entries = 0, .namespace = 0xc3 }, .ready = true },
    };
    const body = try renderList(testing.allocator, "/cache", null, null, "/cache", &ns, &loaded, &.{ false, false, false });
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try testing.expectEqual(@as(i64, @intCast((50 + 30) * gib)), root.get("total_bytes").?.integer);
    const rows = root.get("namespaces").?.array.items;
    try testing.expectEqual(@as(i64, @intCast(50 * gib)), rows[0].object.get("bytes").?.integer);
    try testing.expectEqual(@as(i64, @intCast(50 * gib)), rows[0].object.get("tier").?.object.get("used_bytes").?.integer);
    try testing.expectEqual(@as(i64, @intCast(30 * gib)), rows[1].object.get("bytes").?.integer);
    try testing.expectEqual(@as(i64, @intCast(30 * gib)), rows[1].object.get("tier").?.object.get("used_bytes").?.integer);
    try testing.expectEqual(@as(i64, 0), rows[2].object.get("bytes").?.integer);
    try testing.expectEqual(@as(i64, 0), rows[2].object.get("tier").?.object.get("used_bytes").?.integer);
}

test "prefix cache admin: clearDisk: the index, the files and the budget agree, and the tier takes a new write afterwards" {
    try @import("tensor.zig").requireGpu();
    const io = testing.io;
    const kv_disk_cache = @import("kv_disk_client.zig");
    const KVCache = @import("kv_cache.zig").KVCache;
    const s = @import("tensor.zig").gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var hc = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "00000000000000a1", 0, 128);
    defer hc.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try @import("prefix_cache_helpers_test.zig").testFillCache(&cache, s, 1, 600);
    _ = try hc.commit(&cache, &tokens, false);
    hc.flushPendingDisk(s);
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    const before = scanNamespace(testing.allocator, io, base, 0xa1);
    try testing.expect(before.bytes > 0);

    hc.clearDisk();
    try testing.expectEqual(@as(usize, 0), hc.disk.?.entryCount());
    try testing.expectEqual(@as(u64, 0), hc.disk.?.total_bytes);
    try testing.expectEqual(@as(u64, 0), scanNamespace(testing.allocator, io, base, 0xa1).bytes);
    // What the tier reports holding on the volume (`used_bytes`): no journal of the records the clear dropped. The
    // layer's folder keeps one named record, its snapshot's state record, which that count leaves out.
    try testing.expectEqual(@as(u64, 0), hc.disk.?.diskBytes());
    try testing.expectEqual(prefix_store.state_record_bytes, hc.disk.?.fs.vfs.physicalBytes());

    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 900);
    _ = try hc.commit(&cache, &tokens, false);
    hc.flushPendingDisk(s);
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    try testing.expect(hc.disk.?.total_bytes > 0);
    try testing.expect(scanNamespace(testing.allocator, io, base, 0xa1).bytes > 0);
}

test "a stale clear never deletes the root a tier opens while the clear holds its namespace" {
    const io = testing.io;
    const kv_disk_cache = @import("kv_disk_client.zig");
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    try put(&tmp, io, "root/00000000000000a1/e0/meta.json", "{}");
    var rbuf: [1024]u8 = undefined;
    const root = try std.fmt.bufPrint(&rbuf, "{s}/root", .{base});

    const Gate = struct {
        var gate_held: std.Io.Event = .unset;
        var opener_ready: std.Io.Event = .unset;
        fn hook(hook_io: std.Io) void {
            gate_held.set(hook_io);
            opener_ready.waitUncancelable(hook_io);
            std.Io.sleep(hook_io, .fromMilliseconds(2), .awake) catch {};
        }
    };
    Gate.gate_held.reset();
    Gate.opener_ready.reset();
    prefix_cache_ops.setDeleteGateHookForTest(Gate.hook);
    defer prefix_cache_ops.setDeleteGateHookForTest(null);

    const Opener = struct {
        root: []const u8,
        tier: ?kv_disk_cache.DiskTier = null,
        open_err: ?anyerror = null,
        fn run(self: *@This()) void {
            Gate.gate_held.waitUncancelable(testing.io);
            Gate.opener_ready.set(testing.io);
            self.tier = kv_disk_cache.DiskTier.init(testing.allocator, testing.io, self.root, "00000000000000a1", 0, 128) catch |e| {
                self.open_err = e;
                return;
            };
        }
    };
    var op: Opener = .{ .root = root };
    const t = try std.Thread.spawn(.{}, Opener.run, .{&op});
    const res = deleteUnused(testing.allocator, io, root, &.{});
    t.join();
    defer if (op.tier) |*tr| tr.deinit();
    if (op.open_err) |e| return e;
    // The opener must have reached its open while the clear ran: a test that never raced proves nothing.
    const tier = &(op.tier orelse return error.OpenerMissedTheClear);
    try testing.expectEqual(@as(u32, 1), res.namespaces);
    // The tier owns a root that exists, and a second tier on the namespace takes a private root, not a second lock on it.
    const gone = if (std.Io.Dir.cwd().access(io, tier.root, .{})) |_| false else |_| true;
    try testing.expect(!gone);
    var second = try kv_disk_cache.DiskTier.init(testing.allocator, io, root, "00000000000000a1", 0, 128);
    defer second.deinit();
    try testing.expect(second.private_root);
}

test "prefix_cache_admin: a clear drops the tier's held restore points, which are the load's host line and never on the static bill's parked line" {
    const io = testing.io;
    const a = testing.allocator;
    const kv_disk_cache = @import("kv_disk_client.zig");
    const ledger = @import("billing/ledger.zig");
    const static_bill = @import("billing/static_bill.zig");

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &pbuf);

    const reg = try model_registry_mod.ModelRegistry.init(a, io, null, 3, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("admin-sync", base, 1);
    entry.state = .ready;
    var l: ledger.Ledger = .{};
    l.setBudget(1 << 30);
    var cfg: @import("model.zig").ModelConfig = .{};
    cfg.static_ledger = &l;
    entry.config = &cfg;
    defer {
        if (entry.prefix_cache) |*hc| hc.deinit();
        entry.prefix_cache = null;
        entry.config = null;
        entry.state = .unloaded;
    }

    entry.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(a, 0, 0);
    entry.prefix_cache.?.disk = try kv_disk_cache.DiskTier.init(a, io, base, "00000000000000b1", 1 << 30, 128);

    const d = &entry.prefix_cache.?.disk.?;
    try d.held.append(a, .{
        .id = 0,
        .pos = 512,
        .bytes = try a.dupe(u8, "held-point-payload"),
    });
    d.held_bytes = d.held.items[0].bytes.len;
    static_bill.syncParked(entry);
    try testing.expectEqual(@as(u64, 0), l.of(.parked));

    var req: ClearRequest = .{ .entry = entry, .action = .clear };
    runClear(io, &req);
    try testing.expectEqual(ClearOutcome.cleared, req.outcome);
    try testing.expectEqual(@as(u64, 0), l.of(.parked));
    try testing.expectEqual(@as(u64, 0), d.held_bytes);
    try testing.expectEqual(@as(usize, 0), d.held.items.len);
}

test "prefix_cache_admin: a clear waits for every reader of a page sidecar, the listing counts its bytes, and the clear then deletes it" {
    try @import("tensor.zig").requireGpu();
    const io = testing.io;
    const a = testing.allocator;
    const kv_disk_cache = @import("kv_disk_client.zig");
    const KVCache = @import("kv_cache.zig").KVCache;
    const ledger = @import("billing/ledger.zig");
    const kv_store = @import("kv_offload_client.zig").store;
    const governor = @import("ssd_io_governor.zig");
    const s = @import("tensor.zig").gpuStream();

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &pbuf);

    const reg = try model_registry_mod.ModelRegistry.init(a, io, null, 3, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("admin-kvp", base, 1);
    entry.state = .ready;
    var l: ledger.Ledger = .{};
    l.setBudget(1 << 30);
    var cfg: @import("model.zig").ModelConfig = .{};
    cfg.static_ledger = &l;
    entry.config = &cfg;
    defer {
        if (entry.prefix_cache) |*hc| hc.deinit();
        entry.prefix_cache = null;
        entry.config = null;
        entry.state = .unloaded;
    }
    entry.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(a, 4, 0);
    entry.prefix_cache.?.disk = try kv_disk_cache.DiskTier.init(a, io, base, "00000000000000c1", 1 << 30, 128);
    const hc = &entry.prefix_cache.?;
    const d = &hc.disk.?;

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var cache = try KVCache.init(a, 1);
    defer cache.deinit();
    try @import("prefix_cache_helpers_test.zig").testFillCache(&cache, s, 1, 600);
    _ = try hc.commit(&cache, &tokens, false);
    hc.flushPendingDisk(s);
    try testing.expectEqual(@as(usize, 1), d.entryCount());
    const id = d.entries.items[0].id;
    const plain = scanNamespace(a, io, base, 0xc1).bytes;

    // The offload engine seals a 12-page sidecar for it; the tier adopts it.
    {
        var gov: governor.Governor = .{};
        var st = try kv_store.Store.open(a, d.root, .{ .page_bytes = 4096, .layers = 1, .max_pages = 32, .gov = &gov });
        defer st.close();
        const delta = try st.createDelta(0, 1, null, 0);
        defer delta.destroy();
        var page: [4096]u8 = @splat(0x3C);
        for (0..12) |p| {
            var crc: [1]u32 = undefined;
            const w = try delta.appendPages(&[_][]const u8{&page}, &crc, true);
            delta.commit(0, @intCast(p), w.first_file_idx, crc[0]);
        }
        _ = try delta.seal(id);
    }
    try d.adoptSealedKvp(id, null, 0, 0);
    const with_kvp = scanNamespace(a, io, base, 0xc1).bytes;
    try testing.expect(with_kvp >= plain + 12 * 4096); // the listing counts the sidecar

    var r1 = try d.openKvpBase(id);
    var r2 = try d.openKvpBase(id);
    var req: ClearRequest = .{ .entry = entry, .action = .clear };
    runClear(io, &req);
    try testing.expectEqual(ClearOutcome.busy, req.outcome);
    try testing.expectEqual(@as(usize, 1), d.entryCount());
    d.closeKvpBase(&r1);
    req = .{ .entry = entry, .action = .clear };
    runClear(io, &req); // one reader is still in
    try testing.expectEqual(ClearOutcome.busy, req.outcome);
    d.closeKvpBase(&r2);
    req = .{ .entry = entry, .action = .clear };
    runClear(io, &req);
    try testing.expectEqual(ClearOutcome.cleared, req.outcome);
    try testing.expectEqual(@as(usize, 0), d.entryCount());
    try testing.expectEqual(@as(u64, 0), d.kvp_live_bytes);
    try testing.expect(req.freed_bytes >= 12 * 4096);
    try testing.expectEqual(@as(u64, 0), scanNamespace(a, io, base, 0xc1).bytes);
}

test "prefix cache admin: kvp scope parses, the listing carries kvp bytes, and deleteUnusedKvp removes only sidecars of unused namespaces" {
    const io = testing.io;
    const a = testing.allocator;
    try testing.expectEqual(Scope.kvp, parseScope("kvp").?);

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    // Namespace a1 (kept): entry + shared sidecar + private-root sidecar. b2 (unused): entry + sidecars.
    try put(&tmp, io, "root/00000000000000a1/e1/meta.json", "{}");
    try put(&tmp, io, "root/00000000000000a1/kvp/e1.kvp", filler(100));
    try put(&tmp, io, "root/00000000000000a1/p7-0/kvp/e1.kvp", filler(40));
    try put(&tmp, io, "root/00000000000000b2/e1/meta.json", "{}");
    try put(&tmp, io, "root/00000000000000b2/kvp/e1.kvp", filler(200));
    try put(&tmp, io, "root/00000000000000b2/p9-0/kvp/e1.kvp", filler(60));

    var rbuf: [1024]u8 = undefined;
    const root = try std.fmt.bufPrint(&rbuf, "{s}/root", .{base});

    const found = try scan(a, io, root);
    defer a.free(found);
    try testing.expectEqual(@as(usize, 2), found.len);
    // Biggest first: b2 (2+200+60) before a1 (2+100+40).
    try testing.expectEqual(@as(u64, 0xb2), found[0].id);
    try testing.expectEqual(@as(u64, 260), found[0].kvp_bytes);
    try testing.expectEqual(@as(u64, 0xa1), found[1].id);
    try testing.expectEqual(@as(u64, 140), found[1].kvp_bytes);

    const live = [_]bool{ false, false };
    const body = try renderList(a, root, null, null, root, found, &.{}, &live);
    defer a.free(body);
    const t_kvp = std.mem.indexOf(u8, body, "\"total_kvp_bytes\":400") orelse return error.MissingTotalKvpBytes;
    _ = t_kvp;
    try testing.expect(std.mem.indexOf(u8, body, "\"kvp_bytes\":260") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"kvp_bytes\":140") != null);

    const res = deleteUnusedKvp(a, io, root, &.{0xa1});
    try testing.expectEqual(@as(u32, 1), res.namespaces);
    try testing.expectEqual(@as(u64, 260), res.bytes);
    try testing.expectEqual(@as(u32, 0), res.refused_links);

    // The unused namespace keeps its entry; only its sidecars are gone. The kept one is untouched.
    try tmp.dir.access(io, "root/00000000000000b2/e1/meta.json", .{});
    try expectError(error.FileNotFound, tmp.dir.access(io, "root/00000000000000b2/kvp", .{}));
    try expectError(error.FileNotFound, tmp.dir.access(io, "root/00000000000000b2/p9-0/kvp", .{}));
    try tmp.dir.access(io, "root/00000000000000a1/kvp/e1.kvp", .{});
    try tmp.dir.access(io, "root/00000000000000a1/p7-0/kvp/e1.kvp", .{});
    try testing.expectEqual(@as(u64, 0), scanNamespace(a, io, root, 0xb2).kvp_bytes);
}

test "prefix_cache_admin (M-03): clear empties disk+RAM, RAM-only, and VisionEmbCache, updates gauges/Line.parked, and stays atomic on .busy" {
    const io = testing.io;
    const a = testing.allocator;
    const kv_disk_cache = @import("kv_disk_client.zig");
    const ledger = @import("billing/ledger.zig");
    const static_bill = @import("billing/static_bill.zig");
    const media_types = @import("media_types.zig");
    const vision_emb_cache = @import("vision_emb_cache.zig");

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &pbuf);

    const reg = try model_registry_mod.ModelRegistry.init(a, io, null, 6, 0, null);
    defer reg.deinit();

    // Helper to append a host-only RAM entry with zero GPU arrays.
    const addRamEntry = struct {
        fn run(alloc: std.mem.Allocator, hc: *prefix_cache_mod.HotPrefixCache, id: u64, bytes: u64) !void {
            const toks = try alloc.dupe(u32, &.{ 10, 20, 30 });
            try hc.entries.append(alloc, .{
                .id = id,
                .tokens = toks,
                .has_tools = false,
                .quant_config = .dense,
                .kv_bytes = bytes,
                .last_used = id,
                .snapshot = .{ .entries = &.{}, .step = 0, .allocator = alloc, .config = .dense },
            });
            hc.current_kv_bytes += bytes;
        }
    }.run;

    // 1. loadedClearableModels vs loadedTiers: RAM-only and vision-only models appear in clearable models but not disk tiers.
    {
        const e_disk = try reg.registerStub("m-disk", "m-disk", 1);
        e_disk.state = .ready;
        e_disk.disk_stats.publish(.{ .namespace = 0x11 });

        const e_ram = try reg.registerStub("m-ram-only", "m-ram-only", 1);
        e_ram.state = .ready;
        e_ram.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(a, 4, 1 << 20);

        var ve_only = media_types.VisionEncoder{
            .allocator = a,
            .s = .{ .ctx = null },
            .emb_cache = vision_emb_cache.VisionEmbCache.init(a, 1 << 20),
        };
        defer ve_only.emb_cache.deinit();
        const e_vis = try reg.registerStub("m-vis-only", "m-vis-only", 1);
        e_vis.state = .ready;
        e_vis.vision_encoder = &ve_only;

        const e_plain = try reg.registerStub("m-none", "m-none", 1);
        e_plain.state = .ready;

        defer {
            e_disk.state = .unloaded;
            if (e_ram.prefix_cache) |*hc| hc.deinit();
            e_ram.prefix_cache = null;
            e_ram.state = .unloaded;
            e_vis.vision_encoder = null;
            e_vis.state = .unloaded;
            e_plain.state = .unloaded;
        }

        const tiers = try loadedTiers(a, reg);
        defer a.free(tiers);
        try testing.expectEqual(@as(usize, 1), tiers.len);
        try testing.expectEqualStrings("m-disk", tiers[0].id);

        const clearable = try loadedClearableModels(a, reg);
        defer a.free(clearable);
        try testing.expectEqual(@as(usize, 3), clearable.len);
    }

    // 2. Disk + RAM + Vision clear: frees all three, resets last_restored_*, updates hot_gauge, syncs Line.parked to 0.
    {
        const entry = try reg.registerStub("m-both", "m-both", 1);
        entry.state = .ready;
        var l: ledger.Ledger = .{};
        defer l.letGo();
        l.setBudget(1 << 30);
        var cfg: @import("model.zig").ModelConfig = .{};
        cfg.static_ledger = &l;
        entry.config = &cfg;

        var ve = media_types.VisionEncoder{
            .allocator = a,
            .s = .{ .ctx = null },
            .emb_cache = vision_emb_cache.VisionEmbCache.init(a, 1 << 20),
        };
        defer ve.emb_cache.deinit();
        entry.vision_encoder = &ve;

        entry.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(a, 4, 1 << 20);
        entry.prefix_cache.?.disk = try kv_disk_cache.DiskTier.init(a, io, base, "00000000000000d1", 1 << 30, 128);
        defer {
            entry.hot_gauge.reset(a);
            if (entry.prefix_cache) |*hc| hc.deinit();
            entry.prefix_cache = null;
            entry.vision_encoder = null;
            entry.config = null;
            entry.state = .unloaded;
        }

        const hc = &entry.prefix_cache.?;
        const d = &hc.disk.?;
        try put(&tmp, io, "00000000000000d1/kvp/e7.kvp", filler(4096));
        try d.entries.append(a, .{
            .id = 7,
            .tokens = &.{},
            .kv_len = 0,
            .has_tools = false,
            .quant = .dense,
            .bytes = 4096,
            .kvp_bytes = 4096,
            .chunk_bytes = &.{},
            .ssm_positions = &.{},
            .ssm_bytes = &.{},
            .last_used = 1,
        });
        d.kvp_live_bytes = 4096;
        try addRamEntry(a, hc, 42, 4096);
        hc.last_restored_entry_id = 42;
        hc.last_restored_snapshot_gen = 5;
        hc.last_restored_live = true;
        entry.hot_gauge.publish(a, io, hc);

        const img_bytes = try a.alloc(u8, 2048);
        @memset(img_bytes, 0xaa);
        ve.emb_cache.putOwned(vision_emb_cache.keyEncoded(2, 2, "both-img"), 2, 2, 1, img_bytes);
        static_bill.syncParked(entry);
        try testing.expectEqual(@as(u64, 4096), l.of(.parked));
        try testing.expectEqual(@as(u64, 2048), l.of(.parked_host));
        try testing.expectEqual(@as(u64, 4096), entry.hot_gauge.resident.load(.monotonic));

        // 2a. Atomic `.busy` when refcount > 0: leaves disk, RAM, and VisionEmbCache untouched.
        entry.refcount.store(1, .release);
        var busy_ref: ClearRequest = .{ .entry = entry, .action = .clear };
        runClear(io, &busy_ref);
        try testing.expectEqual(ClearOutcome.busy, busy_ref.outcome);
        try testing.expectEqual(@as(u64, 0), busy_ref.freed_bytes);
        try testing.expectEqual(@as(u64, 0), busy_ref.ram_freed_bytes);
        try testing.expectEqual(@as(u64, 0), busy_ref.vision_freed_bytes);
        try testing.expectEqual(@as(usize, 1), d.entryCount());
        try testing.expectEqual(@as(usize, 1), hc.entryCount());
        try testing.expectEqual(@as(u64, 2048), ve.emb_cache.total_bytes);
        entry.refcount.store(0, .release);

        // 2b. Atomic `.busy` when disk kvp is pinned: leaves disk, RAM, and VisionEmbCache untouched.
        try d.pinKvpEntry(7);
        var busy_pin: ClearRequest = .{ .entry = entry, .action = .clear };
        runClear(io, &busy_pin);
        try testing.expectEqual(ClearOutcome.busy, busy_pin.outcome);
        try testing.expectEqual(@as(usize, 1), d.entryCount());
        try testing.expectEqual(@as(usize, 1), hc.entryCount());
        try testing.expectEqual(@as(u64, 4096), hc.residentBytes());
        try testing.expectEqual(@as(u64, 2048), ve.emb_cache.total_bytes);
        d.unpinKvpEntry(7);

        // 2c. Unpinned & idle: full clear succeeds across disk, RAM, VisionEmbCache, hot_gauge, and Line.parked.
        var ok_req: ClearRequest = .{ .entry = entry, .action = .clear };
        runClear(io, &ok_req);
        try testing.expectEqual(ClearOutcome.cleared, ok_req.outcome);
        try testing.expect(ok_req.freed_bytes >= 1024);
        try testing.expectEqual(@as(u64, 4096), ok_req.ram_freed_bytes);
        try testing.expectEqual(@as(u64, 2048), ok_req.vision_freed_bytes);
        try testing.expectEqual(@as(u32, 2), ok_req.entries_removed);
        try testing.expectEqual(@as(usize, 0), d.entryCount());
        try testing.expectEqual(@as(usize, 0), hc.entryCount());
        try testing.expectEqual(@as(u64, 0), hc.residentBytes());
        try testing.expectEqual(@as(u64, 0), hc.last_restored_entry_id);
        try testing.expectEqual(@as(u64, 0), hc.last_restored_snapshot_gen);
        try testing.expect(!hc.last_restored_live);
        try testing.expectEqual(@as(u64, 0), entry.hot_gauge.resident.load(.monotonic));
        try testing.expectEqual(@as(u64, 0), ve.emb_cache.total_bytes);
        try testing.expectEqual(@as(usize, 0), ve.emb_cache.count());
        try testing.expectEqual(@as(u64, 0), l.of(.parked));
        try testing.expectEqual(@as(u64, 0), l.of(.parked_host));
    }

    // 3. RAM-only (`disk == null`) clear succeeds on `.clear`, syncs Line.parked == 0, while `.set_cap`/`.clear_kvp` stay `.not_loaded`.
    {
        const entry = try reg.registerStub("m-ram-clear", "m-ram-clear", 1);
        entry.state = .ready;
        var l: ledger.Ledger = .{};
        defer l.letGo();
        l.setBudget(1 << 30);
        var cfg: @import("model.zig").ModelConfig = .{};
        cfg.static_ledger = &l;
        entry.config = &cfg;
        entry.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(a, 4, 1 << 20);
        defer {
            entry.hot_gauge.reset(a);
            if (entry.prefix_cache) |*hc| hc.deinit();
            entry.prefix_cache = null;
            entry.config = null;
            entry.state = .unloaded;
        }
        const hc = &entry.prefix_cache.?;
        try addRamEntry(a, hc, 99, 8192);
        entry.hot_gauge.publish(a, io, hc);
        static_bill.syncParked(entry);
        try testing.expectEqual(@as(u64, 8192), l.of(.parked));

        var cap_req: ClearRequest = .{ .entry = entry, .action = .set_cap, .cap_bytes = 1 << 20 };
        runClear(io, &cap_req);
        try testing.expectEqual(ClearOutcome.not_loaded, cap_req.outcome);

        var kvp_req: ClearRequest = .{ .entry = entry, .action = .clear_kvp };
        runClear(io, &kvp_req);
        try testing.expectEqual(ClearOutcome.not_loaded, kvp_req.outcome);
        try testing.expectEqual(@as(usize, 1), hc.entryCount());

        var req: ClearRequest = .{ .entry = entry, .action = .clear };
        runClear(io, &req);
        try testing.expectEqual(ClearOutcome.cleared, req.outcome);
        try testing.expectEqual(@as(u64, 0), req.freed_bytes);
        try testing.expectEqual(@as(u64, 8192), req.ram_freed_bytes);
        try testing.expectEqual(@as(u64, 0), req.vision_freed_bytes);
        try testing.expectEqual(@as(u32, 1), req.entries_removed);
        try testing.expectEqual(@as(usize, 0), hc.entryCount());
        try testing.expectEqual(@as(u64, 0), entry.hot_gauge.resident.load(.monotonic));
        try testing.expectEqual(@as(u64, 0), l.of(.parked));
    }

    // 4. Vision-only (`prefix_cache == null`, `vision_encoder != null`) clears VisionEmbCache and drops Line.parked_host to 0.
    {
        const entry = try reg.registerStub("m-vision-clear", "m-vision-clear", 1);
        entry.state = .ready;
        var l: ledger.Ledger = .{};
        defer l.letGo();
        l.setBudget(1 << 30);
        var cfg: @import("model.zig").ModelConfig = .{};
        cfg.static_ledger = &l;
        entry.config = &cfg;
        var ve = media_types.VisionEncoder{
            .allocator = a,
            .s = .{ .ctx = null },
            .emb_cache = vision_emb_cache.VisionEmbCache.init(a, 1 << 20),
        };
        defer ve.emb_cache.deinit();
        entry.vision_encoder = &ve;
        defer {
            entry.vision_encoder = null;
            entry.config = null;
            entry.state = .unloaded;
        }
        const img_bytes = try a.alloc(u8, 4096);
        @memset(img_bytes, 0xcd);
        ve.emb_cache.putOwned(vision_emb_cache.keyEncoded(4, 4, "vis-only"), 4, 4, 1, img_bytes);
        static_bill.syncParked(entry);
        try testing.expectEqual(@as(u64, 4096), l.of(.parked_host));

        var req: ClearRequest = .{ .entry = entry, .action = .clear };
        runClear(io, &req);
        try testing.expectEqual(ClearOutcome.cleared, req.outcome);
        try testing.expectEqual(@as(u64, 0), req.freed_bytes);
        try testing.expectEqual(@as(u64, 0), req.ram_freed_bytes);
        try testing.expectEqual(@as(u64, 4096), req.vision_freed_bytes);
        try testing.expectEqual(@as(u64, 0), ve.emb_cache.total_bytes);
        try testing.expectEqual(@as(usize, 0), ve.emb_cache.count());
        try testing.expectEqual(@as(u64, 0), l.of(.parked_host));
    }
}

test "prefix_cache_admin: ClearTier parsing rejects non-string/invalid values and SSD-only scopes reject ram" {
    const a = testing.allocator;
    const Case = struct { json: []const u8, want: ?ClearTier };
    for ([_]Case{
        .{ .json = "{\"scope\":\"all\"}", .want = .all },
        .{ .json = "{\"scope\":\"all\",\"tier\":\"all\"}", .want = .all },
        .{ .json = "{\"scope\":\"all\",\"tier\":\"ram\"}", .want = .ram },
        .{ .json = "{\"scope\":\"all\",\"tier\":\"ssd\"}", .want = .ssd },
        .{ .json = "{\"scope\":\"all\",\"tier\":123}", .want = null },
        .{ .json = "{\"scope\":\"all\",\"tier\":null}", .want = null },
        .{ .json = "{\"scope\":\"all\",\"tier\":true}", .want = null },
        .{ .json = "{\"scope\":\"all\",\"tier\":\"\"}", .want = null },
        .{ .json = "{\"scope\":\"all\",\"tier\":\"memory\"}", .want = null },
    }) |c| {
        const p = try std.json.parseFromSlice(std.json.Value, a, c.json, .{});
        defer p.deinit();
        try testing.expectEqual(c.want, clearTierOf(p.value.object));
    }

    try testing.expect(tierAllowedForScope(.model, .ram));
    try testing.expect(tierAllowedForScope(.model, .ssd));
    try testing.expect(tierAllowedForScope(.model, .all));
    try testing.expect(tierAllowedForScope(.all, .ram));
    try testing.expect(tierAllowedForScope(.all, .ssd));
    try testing.expect(tierAllowedForScope(.all, .all));
    try testing.expect(!tierAllowedForScope(.namespace, .ram));
    try testing.expect(tierAllowedForScope(.namespace, .ssd));
    try testing.expect(tierAllowedForScope(.namespace, .all));
    try testing.expect(!tierAllowedForScope(.stale, .ram));
    try testing.expect(tierAllowedForScope(.stale, .ssd));
    try testing.expect(tierAllowedForScope(.stale, .all));
    try testing.expect(!tierAllowedForScope(.kvp, .ram));
    try testing.expect(tierAllowedForScope(.kvp, .ssd));
    try testing.expect(tierAllowedForScope(.kvp, .all));
}

test "prefix_cache_admin: runClear tier .ram and .ssd clear only their targeted tier" {
    const io = testing.io;
    const a = testing.allocator;
    const kv_disk_cache = @import("kv_disk_client.zig");
    const ledger = @import("billing/ledger.zig");
    const static_bill = @import("billing/static_bill.zig");
    const media_types = @import("media_types.zig");
    const vision_emb_cache = @import("vision_emb_cache.zig");

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &pbuf);

    const reg = try model_registry_mod.ModelRegistry.init(a, io, null, 4, 0, null);
    defer reg.deinit();

    const addRamEntry = struct {
        fn run(alloc: std.mem.Allocator, hc: *prefix_cache_mod.HotPrefixCache, id: u64, bytes: u64) !void {
            const toks = try alloc.dupe(u32, &.{ 10, 20, 30 });
            try hc.entries.append(alloc, .{
                .id = id,
                .tokens = toks,
                .has_tools = false,
                .quant_config = .dense,
                .kv_bytes = bytes,
                .last_used = id,
                .snapshot = .{ .entries = &.{}, .step = 0, .allocator = alloc, .config = .dense },
            });
            hc.current_kv_bytes += bytes;
        }
    }.run;

    const entry = try reg.registerStub("m-tiered", "m-tiered", 1);
    entry.state = .ready;
    var l: ledger.Ledger = .{};
    defer l.letGo();
    l.setBudget(1 << 30);
    var cfg: @import("model.zig").ModelConfig = .{};
    cfg.static_ledger = &l;
    entry.config = &cfg;

    var ve = media_types.VisionEncoder{
        .allocator = a,
        .s = .{ .ctx = null },
        .emb_cache = vision_emb_cache.VisionEmbCache.init(a, 1 << 20),
    };
    defer ve.emb_cache.deinit();
    entry.vision_encoder = &ve;

    entry.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(a, 4, 1 << 20);
    entry.prefix_cache.?.disk = try kv_disk_cache.DiskTier.init(a, io, base, "00000000000000d2", 1 << 30, 128);
    defer {
        entry.hot_gauge.reset(a);
        if (entry.prefix_cache) |*hc| hc.deinit();
        entry.prefix_cache = null;
        entry.vision_encoder = null;
        entry.config = null;
        entry.state = .unloaded;
    }

    const hc = &entry.prefix_cache.?;
    const d = &hc.disk.?;
    try put(&tmp, io, "00000000000000d2/kvp/e9.kvp", filler(4096));
    try d.entries.append(a, .{
        .id = 9,
        .tokens = &.{},
        .kv_len = 0,
        .has_tools = false,
        .quant = .dense,
        .bytes = 4096,
        .kvp_bytes = 4096,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 1,
    });
    d.kvp_live_bytes = 4096;
    try addRamEntry(a, hc, 51, 4096);
    entry.hot_gauge.publish(a, io, hc);
    const img_bytes = try a.alloc(u8, 2048);
    @memset(img_bytes, 0xbb);
    ve.emb_cache.putOwned(vision_emb_cache.keyEncoded(2, 2, "tiered-img"), 2, 2, 1, img_bytes);
    static_bill.syncParked(entry);

    // 1. tier == .ram clears RAM + VisionEmbCache while leaving SSD entries and pinned kvp intact.
    hc.last_restored_entry_id = 51;
    hc.last_restored_disk_id = 9;
    hc.last_restored_held = true;
    try d.pinKvpEntry(9);
    var ram_req: ClearRequest = .{ .entry = entry, .action = .clear, .tier = .ram };
    runClear(io, &ram_req);
    try testing.expectEqual(ClearOutcome.cleared, ram_req.outcome);
    try testing.expectEqual(@as(u64, 0), ram_req.freed_bytes);
    try testing.expectEqual(@as(u64, 4096), ram_req.ram_freed_bytes);
    try testing.expectEqual(@as(u64, 2048), ram_req.vision_freed_bytes);
    try testing.expectEqual(@as(u32, 1), ram_req.entries_removed);
    try testing.expectEqual(@as(usize, 0), hc.entryCount());
    try testing.expectEqual(@as(u64, 0), hc.last_restored_entry_id);
    try testing.expectEqual(@as(?u64, 9), hc.last_restored_disk_id);
    try testing.expect(hc.last_restored_held);
    try testing.expectEqual(@as(u64, 0), entry.hot_gauge.resident.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), ve.emb_cache.total_bytes);
    try testing.expectEqual(@as(u64, 0), l.of(.parked));
    try testing.expectEqual(@as(u64, 0), l.of(.parked_host));
    try testing.expectEqual(@as(usize, 1), d.entryCount());

    // 2. tier == .ssd respects pinned kvp (.busy) and leaves newly added RAM/vision untouched on clear,
    // while clearing last_restored_disk_id/held and resetting surviving RAM entries' disk_sync to .none.
    try addRamEntry(a, hc, 52, 6144);
    hc.entries.items[0].disk_sync = .{ .persisted = .{ .disk_id = 9 } };
    hc.last_restored_entry_id = 52;
    hc.last_restored_live = true;
    entry.hot_gauge.publish(a, io, hc);
    const img_bytes2 = try a.alloc(u8, 1024);
    @memset(img_bytes2, 0xcc);
    ve.emb_cache.putOwned(vision_emb_cache.keyEncoded(2, 2, "tiered-img-2"), 2, 2, 1, img_bytes2);
    static_bill.syncParked(entry);

    var ssd_busy: ClearRequest = .{ .entry = entry, .action = .clear, .tier = .ssd };
    runClear(io, &ssd_busy);
    try testing.expectEqual(ClearOutcome.busy, ssd_busy.outcome);
    try testing.expectEqual(@as(usize, 1), d.entryCount());
    d.unpinKvpEntry(9);

    var ssd_req: ClearRequest = .{ .entry = entry, .action = .clear, .tier = .ssd };
    runClear(io, &ssd_req);
    try testing.expectEqual(ClearOutcome.cleared, ssd_req.outcome);
    try testing.expect(ssd_req.freed_bytes >= 1024);
    try testing.expectEqual(@as(u64, 0), ssd_req.ram_freed_bytes);
    try testing.expectEqual(@as(u64, 0), ssd_req.vision_freed_bytes);
    try testing.expectEqual(@as(u32, 1), ssd_req.entries_removed);
    try testing.expectEqual(@as(usize, 0), d.entryCount());
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expectEqual(@as(u64, 6144), hc.residentBytes());
    try testing.expectEqual(@as(u64, 6144), entry.hot_gauge.resident.load(.monotonic));
    try testing.expectEqual(@as(u64, 52), hc.last_restored_entry_id);
    try testing.expect(hc.last_restored_live);
    try testing.expectEqual(@as(?u64, null), hc.last_restored_disk_id);
    try testing.expect(!hc.last_restored_held);
    try testing.expect(hc.entries.items[0].disk_sync == .none);
    try testing.expectEqual(@as(u64, 1024), ve.emb_cache.total_bytes);
    try testing.expectEqual(@as(u64, 6144), l.of(.parked));
    try testing.expectEqual(@as(u64, 1024), l.of(.parked_host));
}
