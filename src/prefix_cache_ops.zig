//! Pure engine/filesystem operations for SSD prefix cache namespace inspection, stale deletion,
//! and inference-thread clearing. Kept free of HTTP and `server_state` imports so the `engine`
//! compile unit can run `ClearRequest` without pulling the host HTTP stack.
const std = @import("std");
const log = @import("log.zig");
const disk_placement = @import("disk_placement.zig");
const prefix_store = @import("prefix/store.zig");
const model_registry_mod = @import("model_registry.zig");
const prefix_policy = @import("prefix_policy.zig");
const split = @import("unit_split.zig");
const engine_call = @import("engine_call.zig");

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
    if (comptime split.call_engine_extern) return engine_call.prefixOpsScanNamespace(allocator, io, base_abs, id);
    return scanNamespaceImpl(allocator, io, base_abs, id);
}

pub fn scanNamespaceImpl(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, id: u64) Namespace {
    var ns: Namespace = .{ .id = id };
    var seen = disk_placement.InodeSet.init(allocator);
    defer seen.deinit();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/{x:0>16}", .{ base_abs, id }) catch return ns;
    scanRoot(allocator, io, path, &seen, &ns);
    return ns;
}

/// Every namespace directory under `base_abs`, biggest first. A symlink is not a namespace.
pub fn scan(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8) anyerror![]Namespace {
    if (comptime split.call_engine_extern) return engine_call.prefixOpsScan(allocator, io, base_abs);
    return scanImpl(allocator, io, base_abs);
}

pub fn scanImpl(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8) anyerror![]Namespace {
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
    std.mem.sortUnstable(Namespace, list.items, {}, struct {
        fn gt(_: void, a: Namespace, b: Namespace) bool {
            return if (a.bytes != b.bytes) a.bytes > b.bytes else a.id < b.id;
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
    if (comptime split.call_engine_extern) return engine_call.prefixOpsDeleteUnused(allocator, io, base_abs, keep);
    return deleteUnusedImpl(allocator, io, base_abs, keep);
}

pub fn deleteUnusedImpl(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, keep: []const u64) Deleted {
    return deleteNamespacesImpl(allocator, io, base_abs, keep, null);
}

pub var delete_gate_hook_for_test: ?*const fn (std.Io) void = null;

/// `deleteUnused`, narrowed to the one namespace `only` when given.
pub fn deleteNamespaces(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, keep: []const u64, only: ?u64) Deleted {
    if (comptime split.call_engine_extern) return engine_call.prefixOpsDeleteNamespaces(allocator, io, base_abs, keep, only);
    return deleteNamespacesImpl(allocator, io, base_abs, keep, only);
}

pub fn deleteNamespacesImpl(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, keep: []const u64, only: ?u64) Deleted {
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
    if (comptime split.call_engine_extern) return engine_call.prefixOpsDeleteUnusedKvp(allocator, io, base_abs, keep);
    return deleteUnusedKvpImpl(allocator, io, base_abs, keep);
}

pub fn deleteUnusedKvpImpl(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, keep: []const u64) Deleted {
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
