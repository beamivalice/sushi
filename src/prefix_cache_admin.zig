//! The SSD prefix cache's admin surface: `GET /v1/prefix-cache` lists the namespaces on disk and which
//! loaded model owns each, `POST /v1/prefix-cache/clear` empties one model's tier or deletes the namespaces
//! no loaded model uses. The scan and the stale delete are filesystem-only and run on the connection thread;
//! a model's clear goes through its `DiskTier` on the inference thread, the tier's sole owner.
const std = @import("std");
const http = @import("http.zig");
const log = @import("log.zig");
const disk_placement = @import("disk_placement.zig");
const prefix_store = @import("prefix/store.zig");
const model_registry_mod = @import("model_registry.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const prefix_policy = @import("prefix_policy.zig");
const http_conn = @import("http_conn.zig");
const server_state = @import("server_state.zig");
const expectError = @import("test_expect.zig").expectError;

pub const ns_name_len = disk_placement.ns_name_len;
pub const isNamespaceName = disk_placement.isNamespaceName;
pub const namespaceId = disk_placement.namespaceId;
pub const namespaceOfRoot = disk_placement.namespaceOfRoot;

pub const Namespace = struct {
    id: u64,
    bytes: u64 = 0,
    kvp_bytes: u64 = 0,
    /// Complete entries (a directory holding `meta.json`).
    entries: u32 = 0,
    /// Newest `meta.json` mtime, unix nanoseconds; 0 with no entry.
    newest_ns: i128 = 0,

    pub fn nameBuf(self: Namespace) [ns_name_len]u8 {
        var b: [ns_name_len]u8 = undefined;
        _ = std.fmt.bufPrint(&b, "{x:0>16}", .{self.id}) catch unreachable;
        return b;
    }
};

/// Bytes and entries under one tier root (`e<id>` directories), a hard-linked file counted once. A content-addressed
/// layer (`v/`) lists the same way (`scanLayer`).
fn scanRoot(allocator: std.mem.Allocator, io: std.Io, root_abs: []const u8, seen: *disk_placement.InodeSet, out: *Namespace) void {
    var d = std.Io.Dir.openDirAbsolute(io, root_abs, .{ .iterate = true }) catch return;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch null) |dent| {
        if (dent.kind != .directory) continue;
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        if (std.mem.eql(u8, dent.name, "v")) {
            scanLayer(allocator, io, root_abs, out);
            continue;
        }
        if (dent.name.len < 2) continue;
        const sub = std.fmt.bufPrint(&buf, "{s}/{s}", .{ root_abs, dent.name }) catch continue;
        switch (dent.name[0]) {
            'e' => {
                out.bytes +|= disk_placement.dirBytes(io, sub, seen);
                var meta_buf: [std.fs.max_path_bytes]u8 = undefined;
                const meta_path = std.fmt.bufPrint(&meta_buf, "{s}/meta.json", .{sub}) catch continue;
                const meta = std.Io.Dir.cwd().statFile(io, meta_path, .{}) catch continue;
                out.entries += 1;
                out.newest_ns = @max(out.newest_ns, meta.mtime.nanoseconds);
            },
            'p' => scanRoot(allocator, io, sub, seen, out),
            // The page-offload sidecar (`kvp/e<id>.kvp` + `.kvi`): plain files on the same volume the cap is measured
            // on. Not entries (the index names those), but bytes: a clear frees them and the listing reports them.
            'k' => if (std.mem.eql(u8, dent.name, "kvp")) {
                const kb = disk_placement.dirBytes(io, sub, seen);
                out.bytes +|= kb;
                out.kvp_bytes +|= kb;
            },
            else => {},
        }
    }
}

/// A content-addressed layer's `e<id>` records as `scanRoot` lists plain ones: their files' sizes, a linked file
/// once, and an entry per manifest. Read without opening the layer for writes, since a live tier may hold it.
fn scanLayer(allocator: std.mem.Allocator, io: std.Io, root_abs: []const u8, out: *Namespace) void {
    const v = prefix_store.Store.open(allocator, io, root_abs, .{ .read_only = true }) catch return;
    defer v.close();
    const top = v.iterate(allocator, "") catch return;
    defer prefix_store.Store.freeEntries(allocator, top);
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(allocator);
    for (top) |d| {
        if (!d.is_dir or d.name.len < 2 or d.name[0] != 'e') continue;
        const files = v.iterate(allocator, d.name) catch continue;
        defer prefix_store.Store.freeEntries(allocator, files);
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        for (files) |f| {
            if (f.is_dir) continue;
            const st = v.stat(std.fmt.bufPrint(&buf, "{s}/{s}", .{ d.name, f.name }) catch continue) orelse continue;
            if (st.nlink > 1 and (seen.fetchPut(allocator, st.ino, {}) catch null) != null) continue;
            out.bytes +|= st.size;
        }
        const meta = v.stat(std.fmt.bufPrint(&buf, "{s}/meta.json", .{d.name}) catch continue) orelse continue;
        out.entries += 1;
        out.newest_ns = @max(out.newest_ns, meta.mtime_ns);
    }
}

pub fn scanNamespace(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, id: u64) Namespace {
    var ns: Namespace = .{ .id = id };
    var seen = disk_placement.InodeSet.init(allocator);
    defer seen.deinit();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/{x:0>16}", .{ base_abs, id }) catch return ns;
    scanRoot(allocator, io, path, &seen, &ns);
    return ns;
}

/// Every namespace directory under `base_abs`, biggest first. A symlink is not a namespace.
pub fn scan(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8) ![]Namespace {
    var list = std.ArrayList(Namespace).empty;
    errdefer list.deinit(allocator);
    var base = std.Io.Dir.openDirAbsolute(io, base_abs, .{ .iterate = true }) catch return list.toOwnedSlice(allocator);
    defer base.close(io);
    var it = base.iterate();
    while (it.next(io) catch null) |dent| {
        if (dent.kind != .directory) continue;
        const id = namespaceId(dent.name) orelse continue;
        try list.append(allocator, scanNamespace(allocator, io, base_abs, id));
    }
    std.mem.sort(Namespace, list.items, {}, struct {
        fn gt(_: void, a: Namespace, b: Namespace) bool {
            return a.bytes > b.bytes;
        }
    }.gt);
    return list.toOwnedSlice(allocator);
}

pub const Deleted = struct {
    namespaces: u32 = 0,
    bytes: u64 = 0,
    /// Namespaces another process's live tier holds the lock of.
    skipped_live: u32 = 0,
    /// Namespace-named symlinks, left alone.
    refused_links: u32 = 0,
};

/// Deletes every namespace directory whose id is not in `keep`. Each namespace's gate and root lock are held across its
/// delete, so a tier that loads meanwhile waits for the gate and then takes a fresh root, and one another process holds
/// is skipped.
pub fn deleteUnused(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, keep: []const u64) Deleted {
    return deleteNamespaces(allocator, io, base_abs, keep, null);
}

var delete_gate_hook_for_test: ?*const fn (std.Io) void = null;

/// `deleteUnused`, narrowed to the one namespace `only` when given.
pub fn deleteNamespaces(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, keep: []const u64, only: ?u64) Deleted {
    var res: Deleted = .{};
    var base = std.Io.Dir.openDirAbsolute(io, base_abs, .{ .iterate = true }) catch return res;
    defer base.close(io);
    var it = base.iterate();
    while (it.next(io) catch null) |dent| {
        const id = namespaceId(dent.name) orelse continue;
        if (only) |o| if (o != id) continue;
        if (dent.kind == .sym_link) {
            res.refused_links += 1;
            continue;
        }
        if (dent.kind != .directory) continue;
        if (std.mem.indexOfScalar(u64, keep, id) != null) continue;
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = std.fmt.bufPrint(&buf, "{s}/{s}", .{ base_abs, dent.name }) catch continue;
        // The root's own lock is inside the tree deleted below: the gate is what keeps a tier from opening in it meanwhile.
        const gate = disk_placement.lockNamespaceGate(io, base_abs, dent.name) catch |err| {
            log.warn("[prefix-cache-admin] could not take the gate of {s}: {s}\n", .{ path, @errorName(err) });
            continue;
        };
        defer gate.close(io);
        const lock = (disk_placement.lockRoot(io, path) catch continue) orelse {
            res.skipped_live += 1;
            continue;
        };
        defer lock.close(io);
        if (disk_placement.privateRootIsLive(io, path)) {
            res.skipped_live += 1;
            continue;
        }
        const bytes = scanNamespace(allocator, io, base_abs, id).bytes;
        if (comptime @import("builtin").is_test) if (delete_gate_hook_for_test) |hook| hook(io);
        base.deleteTree(io, dent.name) catch |err| {
            log.warn("[prefix-cache-admin] could not delete {s}: {s}\n", .{ path, @errorName(err) });
            continue;
        };
        res.namespaces += 1;
        res.bytes +|= bytes;
    }
    return res;
}

/// Deletes only the `kvp/` page-offload sidecars of every namespace whose id is not in `keep`, under the same
/// gate + root + liveness protocol as `deleteNamespaces`, so a tier that loads meanwhile waits and a live one is
/// skipped. Entries (`e*/`) and everything else in the namespace stay.
pub fn deleteUnusedKvp(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, keep: []const u64) Deleted {
    var res: Deleted = .{};
    var base = std.Io.Dir.openDirAbsolute(io, base_abs, .{ .iterate = true }) catch return res;
    defer base.close(io);
    var it = base.iterate();
    while (it.next(io) catch null) |dent| {
        const id = namespaceId(dent.name) orelse continue;
        if (dent.kind == .sym_link) {
            res.refused_links += 1;
            continue;
        }
        if (dent.kind != .directory) continue;
        if (std.mem.indexOfScalar(u64, keep, id) != null) continue;
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = std.fmt.bufPrint(&buf, "{s}/{s}", .{ base_abs, dent.name }) catch continue;
        const gate = disk_placement.lockNamespaceGate(io, base_abs, dent.name) catch |err| {
            log.warn("[prefix-cache-admin] could not take the gate of {s}: {s}\n", .{ path, @errorName(err) });
            continue;
        };
        defer gate.close(io);
        const lock = (disk_placement.lockRoot(io, path) catch continue) orelse {
            res.skipped_live += 1;
            continue;
        };
        defer lock.close(io);
        if (disk_placement.privateRootIsLive(io, path)) {
            res.skipped_live += 1;
            continue;
        }
        const kvp_bytes = scanNamespace(allocator, io, base_abs, id).kvp_bytes;
        if (kvp_bytes == 0) continue;
        // Scan the namespace for its shared `kvp/` and each private root's `p*/kvp/` sidecar.
        var ns_dir = std.Io.Dir.openDirAbsolute(io, path, .{ .iterate = true }) catch continue;
        defer ns_dir.close(io);
        var nit = ns_dir.iterate();
        var any_failed = false;
        while (nit.next(io) catch null) |ndent| {
            if (ndent.kind != .directory) continue;
            const is_shared = std.mem.eql(u8, ndent.name, "kvp");
            const is_private = disk_placement.isPrivateRootName(ndent.name);
            if (!is_shared and !is_private) continue;
            if (is_private) {
                var pk_buf: [std.fs.max_path_bytes]u8 = undefined;
                const rel = std.fmt.bufPrint(&pk_buf, "{s}/kvp", .{ndent.name}) catch continue;
                ns_dir.deleteTree(io, rel) catch |err| {
                    if (err != error.FileNotFound) {
                        any_failed = true;
                        log.warn("[prefix-cache-admin] could not delete {s}/{s}/kvp: {s}\n", .{ path, ndent.name, @errorName(err) });
                    }
                };
            } else {
                ns_dir.deleteTree(io, ndent.name) catch |err| {
                    if (err != error.FileNotFound) {
                        any_failed = true;
                        log.warn("[prefix-cache-admin] could not delete {s}/kvp: {s}\n", .{ path, @errorName(err) });
                    }
                };
            }
        }
        const remaining = if (any_failed) scanNamespace(allocator, io, base_abs, id).kvp_bytes else 0;
        const freed = kvp_bytes -| remaining;
        if (freed > 0) {
            res.namespaces += 1;
            res.bytes +|= freed;
        }
    }
    return res;
}

pub const ClearOutcome = enum { cleared, busy, not_loaded };

pub const ClearRequest = struct {
    entry: *model_registry_mod.LoadedModel,
    action: enum { clear, set_cap, clear_kvp } = .clear,
    /// `set_cap`: the new operator ceiling; the tier re-derives its budget and evicts down to it.
    cap_bytes: u64 = 0,
    /// `set_cap`: when set, published atomically onto `entry.config.prefix_cache` on the inference thread.
    disk_ask: ?prefix_policy.DiskCacheAsk = null,
    outcome: ClearOutcome = .not_loaded,
    freed_bytes: u64 = 0,
    entries_removed: u32 = 0,
    shutdown: bool = false,
    done: bool = false,
    done_mu: std.Io.Mutex = .init,
    done_cond: std.Io.Condition = .init,
};

/// Inference thread. A model with a request holding it is busy: the clear is refused rather than queued behind it.
pub fn runClear(io: std.Io, req: *ClearRequest) void {
    defer {
        req.done_mu.lockUncancelable(io);
        req.done = true;
        req.done_cond.broadcast(io);
        req.done_mu.unlock(io);
    }
    const entry = req.entry;
    if (entry.state != .ready) return;
    const turn = @import("arch/handle.zig").turnFor(entry.handle, entry.config);
    defer turn.end();
    const hc = if (entry.prefix_cache) |*h| h else return;
    if (hc.disk == null) return;
    const d = &hc.disk.?;
    if (req.action == .set_cap) {
        const entries = d.entryCount();
        d.operator_cap = req.cap_bytes;
        d.refreshDiskBudget();
        if (req.disk_ask) |ask| if (entry.config) |c| {
            c.prefix_cache.setDiskAsk(ask);
        };
        @import("billing/static_bill.zig").syncParked(entry);
        req.entries_removed = @intCast(entries -| d.entryCount());
        req.outcome = .cleared;
        return;
    }
    if (req.action == .clear_kvp) {
        const ns_dir = if (d.private_root) std.fs.path.dirname(d.root) orelse d.root else d.root;
        const base = std.fs.path.dirname(ns_dir) orelse ns_dir;
        const before = scanNamespace(entry.allocator, io, base, namespaceOfRoot(d.root, d.private_root));
        if (d.kvp_live_bytes == 0 and before.kvp_bytes == 0) {
            req.outcome = .cleared;
            return;
        }
        if (entry.refcount.load(.acquire) > 0 or d.kvpAnyPinned()) {
            req.outcome = .busy;
            return;
        }
        req.entries_removed = @intCast(d.entryCount());
        hc.clearDisk();
        @import("billing/static_bill.zig").syncParked(entry);
        const after = scanNamespace(entry.allocator, io, base, namespaceOfRoot(d.root, d.private_root));
        req.freed_bytes = before.bytes -| after.bytes;
        req.outcome = .cleared;
        return;
    }
    if (entry.refcount.load(.acquire) > 0) {
        req.outcome = .busy;
        return;
    }
    // A restore reading a page sidecar in place holds its entry: the clear waits for every such reader, however many.
    if (d.kvpAnyPinned()) {
        req.outcome = .busy;
        return;
    }
    const ns_dir = if (d.private_root) std.fs.path.dirname(d.root) orelse d.root else d.root;
    const base = std.fs.path.dirname(ns_dir) orelse ns_dir;
    const before = scanNamespace(entry.allocator, io, base, namespaceOfRoot(d.root, d.private_root));
    req.entries_removed = @intCast(d.entryCount());
    hc.clearDisk();
    @import("billing/static_bill.zig").syncParked(entry);
    const after = scanNamespace(entry.allocator, io, base, namespaceOfRoot(d.root, d.private_root));
    req.freed_bytes = before.bytes -| after.bytes;
    req.outcome = .cleared;
}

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

fn ownerOf(loaded: []const Loaded, id: u64) ?Loaded {
    for (loaded) |l| if (l.snap.namespace == id) return l;
    return null;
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
    var total_kvp: u64 = 0;
    for (namespaces) |n| {
        total +|= n.bytes;
        total_kvp +|= n.kvp_bytes;
    }
    try w.print(",\"total_bytes\":{d},\"total_kvp_bytes\":{d},\"namespaces\":[", .{ total, total_kvp });
    for (namespaces, 0..) |n, i| {
        const owner = ownerOf(loaded, n.id);
        const other = live_elsewhere[i] and owner == null;
        try w.print("{s}{{\"id\":\"{s}\",\"bytes\":{d},\"kvp_bytes\":{d},\"entries\":{d},\"newest_mtime\":{d},", .{
            if (i == 0) "" else ",", n.nameBuf(), n.bytes, n.kvp_bytes, n.entries, @divTrunc(n.newest_ns, std.time.ns_per_s),
        });
        if (owner) |o| {
            const esc_id = try http.jsonEscape(allocator, o.id);
            defer allocator.free(esc_id);
            try w.print("\"model\":{s},\"stale\":false,\"held_by_other_process\":false,\"tier\":{{\"used_bytes\":{d},\"cap_bytes\":{d},\"entries\":{d},\"written_bytes\":{d}}}}}", .{
                esc_id, o.snap.used, o.snap.budget, o.snap.entries, o.snap.written,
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
    const registry = server_state.global_registry orelse {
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

pub fn handleClear(allocator: std.mem.Allocator, stream: *http_conn.Conn, request_body: []const u8) !void {
    const sch = server_state.global_scheduler orelse {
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
    const root = cacheRoot(allocator) catch {
        try http_conn.sendErrorResponse(allocator, stream, "500 Internal Server Error", "internal_error", "No cache directory", 500);
        return;
    };
    defer allocator.free(root);

    var model_freed: u64 = 0;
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
        const r = sch.prefixAdmin(.{ .entry = entry }) catch {
            try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", http.shutting_down_type, http.shutting_down_message, 503);
            return;
        };
        switch (r.outcome) {
            .not_loaded => {
                try http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "model_not_loaded", "The model is not loaded or has no SSD prefix cache; use scope \"stale\" to delete the caches of unloaded models", 409);
                return;
            },
            .busy => {
                try http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "model_busy", "A request is using the model; retry when it finishes", 409);
                return;
            },
            .cleared => {
                model_freed = r.freed_bytes;
                model_entries = r.entries_removed;
            },
        }
    }

    if (scope == .all) {
        const loaded = try loadedTiers(allocator, sch.registry);
        defer allocator.free(loaded);
        for (loaded) |l| {
            // A model mid-load or mid-eviction is left alone, as a busy one is.
            if (!l.ready) {
                try busy.append(allocator, l.id);
                continue;
            }
            const r = sch.prefixAdmin(.{ .entry = l.entry }) catch break;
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
    if (scope == .stale or scope == .all) {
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
    try w.print("{{\"scope\":\"{s}\",\"freed_bytes\":{d},\"model_freed_bytes\":{d},\"model_entries_removed\":{d},\"stale_freed_bytes\":{d},\"stale_namespaces_removed\":{d},\"skipped_live_namespaces\":{d},\"refused_symlinks\":{d},\"busy_models\":[", .{
        @tagName(scope), model_freed +| stale.bytes, model_freed, model_entries, stale.bytes, stale.namespaces, stale.skipped_live, stale.refused_links,
    });
    for (busy.items, 0..) |id, i| {
        const esc = try http.jsonEscape(allocator, id);
        defer allocator.free(esc);
        try w.print("{s}{s}", .{ if (i == 0) "" else ",", esc });
    }
    try w.writeAll("]}");
    log.info("[prefix-cache-admin] clear scope={s}: freed {d} MB\n", .{ @tagName(scope), (model_freed +| stale.bytes) >> 20 });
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
    try @import("mlx.zig").requireGpu();
    const io = testing.io;
    const kv_disk_cache = @import("kv_disk_cache.zig");
    const KVCache = @import("kv_cache.zig").KVCache;
    const s = @import("mlx.zig").gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try kv_disk_cache.fillCache(&cache, s, 2, 600, 8, 0.0, .float32);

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
    try testing.expect(layer.bytes >= tier.total_bytes);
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

test "prefix cache admin: clearDisk: the index, the files and the budget agree, and the tier takes a new write afterwards" {
    try @import("mlx.zig").requireGpu();
    const io = testing.io;
    const kv_disk_cache = @import("kv_disk_cache.zig");
    const KVCache = @import("kv_cache.zig").KVCache;
    const s = @import("mlx.zig").gpuStream();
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
    try prefix_cache_mod.testFillCache(&cache, s, 1, 600);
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
    const kv_disk_cache = @import("kv_disk_cache.zig");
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
    delete_gate_hook_for_test = Gate.hook;
    defer delete_gate_hook_for_test = null;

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
    const kv_disk_cache = @import("kv_disk_cache.zig");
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
    try @import("mlx.zig").requireGpu();
    const io = testing.io;
    const a = testing.allocator;
    const kv_disk_cache = @import("kv_disk_cache.zig");
    const KVCache = @import("kv_cache.zig").KVCache;
    const ledger = @import("billing/ledger.zig");
    const kv_store = @import("kv_offload/store.zig");
    const governor = @import("ssd_io_governor.zig");
    const s = @import("mlx.zig").gpuStream();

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
    try prefix_cache_mod.testFillCache(&cache, s, 1, 600);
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
