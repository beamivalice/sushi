//! Pure engine/filesystem operations for SSD prefix cache namespace inspection, stale deletion,
//! and inference-thread clearing. Kept free of HTTP and `server_state` imports so the `engine`
//! compile unit can run `ClearRequest` without pulling the host HTTP stack.
const std = @import("std");
const builtin = @import("builtin");
const log = @import("log.zig");
const timeline = @import("timeline_trace.zig");
const kv_offload_types = @import("kv_offload/types.zig");
const disk_placement = @import("disk_placement_client.zig");
const prefix_store = @import("prefix_store_client.zig");
const prefix_cache_ops_types = @import("prefix_cache_ops_types.zig");
const arch_sched_parked = @import("arch/sched_parked.zig");
const split = @import("unit_split.zig");
const scheduler_call = @import("scheduler_call.zig");
const billing_call = @import("billing/engine_call.zig");

extern "c" fn malloc_zone_pressure_relief(zone: ?*anyopaque, goal: usize) usize;

fn releaseHostMallocMagazines() void {
    if (comptime builtin.os.tag == .macos) {
        _ = malloc_zone_pressure_relief(null, 0);
    }
}

pub const ns_name_len = disk_placement.ns_name_len;
pub const isNamespaceName = disk_placement.isNamespaceName;
pub const namespaceId = disk_placement.namespaceId;
pub const namespaceOfRoot = disk_placement.namespaceOfRoot;

pub const Namespace = prefix_cache_ops_types.Namespace;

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
                const eb = disk_placement.dirBytes(io, sub, seen);
                out.bytes +|= eb;
                out.logical_bytes +|= eb;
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
                out.logical_bytes +|= kb;
                out.kvp_bytes +|= kb;
            },
            else => {},
        }
    }
}

/// A content-addressed layer's physical footprint (`bytesBeyondEmpty`) plus logical entry sizes, a linked file
/// once, and an entry per manifest. Read without opening the layer for writes, since a live tier may hold it.
fn scanLayer(allocator: std.mem.Allocator, io: std.Io, root_abs: []const u8, out: *Namespace) void {
    const v = prefix_store.Store.open(allocator, io, root_abs, .{ .read_only = true }) catch return;
    defer v.close();
    out.bytes +|= v.bytesBeyondEmpty();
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
            out.logical_bytes +|= st.size;
        }
        const meta = v.stat(std.fmt.bufPrint(&buf, "{s}/meta.json", .{d.name}) catch continue) orelse continue;
        out.entries += 1;
        out.newest_ns = @max(out.newest_ns, meta.mtime_ns);
    }
}

pub fn scanNamespace(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, id: u64) Namespace {
    if (comptime split.call_scheduler_extern) return scheduler_call.prefixOpsScanNamespace(allocator, io, base_abs, id);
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
    if (comptime split.call_scheduler_extern) return scheduler_call.prefixOpsScan(allocator, io, base_abs);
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

pub const Deleted = prefix_cache_ops_types.Deleted;

/// Deletes every namespace directory whose id is not in `keep`. Each namespace's gate and root lock are held across its
/// delete, so a tier that loads meanwhile waits for the gate and then takes a fresh root, and one another process holds
/// is skipped.
pub fn deleteUnused(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, keep: []const u64) Deleted {
    if (comptime split.call_scheduler_extern) return scheduler_call.prefixOpsDeleteUnused(allocator, io, base_abs, keep);
    return deleteUnusedImpl(allocator, io, base_abs, keep);
}

pub fn deleteUnusedImpl(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, keep: []const u64) Deleted {
    return deleteNamespacesImpl(allocator, io, base_abs, keep, null);
}

pub const DeleteGateHookForTestFn = *const fn (std.Io) void;
pub inline fn setDeleteGateHookForTest(cb: ?DeleteGateHookForTestFn) void {
    @import("test_seam_cells.zig").state().prefix_cache_delete_gate_hook = if (cb) |f| @ptrCast(f) else null;
}
inline fn getDeleteGateHookForTest() ?DeleteGateHookForTestFn {
    const raw = @import("test_seam_cells.zig").state().prefix_cache_delete_gate_hook orelse return null;
    return @ptrCast(@alignCast(raw));
}

/// `deleteUnused`, narrowed to the one namespace `only` when given.
pub fn deleteNamespaces(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, keep: []const u64, only: ?u64) Deleted {
    if (comptime split.call_scheduler_extern) return scheduler_call.prefixOpsDeleteNamespaces(allocator, io, base_abs, keep, only);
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
        if (comptime @import("build_options").test_seams) if (getDeleteGateHookForTest()) |hook| hook(io);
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
    if (comptime split.call_scheduler_extern) return scheduler_call.prefixOpsDeleteUnusedKvp(allocator, io, base_abs, keep);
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

pub const ClearOutcome = prefix_cache_ops_types.ClearOutcome;
pub const ClearTier = prefix_cache_ops_types.ClearTier;
pub const ClearRequest = prefix_cache_ops_types.ClearRequest;

fn syncParked(entry: *@import("model_registry.zig").LoadedModel) void {
    if (comptime split.call_model_load_billing_extern)
        billing_call.staticBillSyncParked(entry)
    else
        @import("module_root").model_load_billing_backend.static_bill.syncParked(entry);
}

fn emitPrefixCompactSnapshot(entry: *@import("model_registry.zig").LoadedModel) void {
    if (!timeline.enabled()) return;
    var extra: timeline.MemSnapshotExtra = .{ .active_reqs = 0 };
    if (entry.config) |cfg| {
        if (cfg.static_ledger) |l| {
            const snap = l.snapshot();
            extra.ledger_committed = snap.committed;
            extra.ledger_budget = snap.budget;
            extra.kv_bytes = snap.of(.state) +| snap.of(.kv_slab);
            extra.parked_bytes = snap.classBytes(.parked);
            extra.vision_attach = snap.of(.vision_attach);
            timeline.recordMemSnapshotFull("prefix_compact", extra);
            return;
        }
    }
    extra.kv_bytes = kv_offload_types.slab_bytes.load(.monotonic);
    if (entry.prefix_cache) |*hc| {
        var hot_parked: u64 = 0;
        for (hc.entries.items) |*e| {
            if (e.checkout == null) hot_parked +|= e.kv_bytes;
        }
        extra.parked_bytes = hot_parked;
    }
    if (entry.vision_encoder) |v| {
        if (v.isAttached()) extra.vision_attach = v.attachBytes();
    }
    timeline.recordMemSnapshotFull("prefix_compact", extra);
}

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

    if (req.action == .set_cap or req.action == .clear_kvp) {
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
            syncParked(entry);
            emitPrefixCompactSnapshot(entry);
            req.entries_removed = @intCast(entries -| d.entryCount());
            req.outcome = .cleared;
            return;
        }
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
        syncParked(entry);
        emitPrefixCompactSnapshot(entry);
        const after = scanNamespace(entry.allocator, io, base, namespaceOfRoot(d.root, d.private_root));
        req.freed_bytes = before.bytes -| after.bytes;
        req.outcome = .cleared;
        return;
    }

    // `.clear`: proceed whenever RAM/SSD prefix cache, vision embedding cache, or arch-owned parked state is present.
    const hc_opt: ?*@import("prefix_cache_client.zig").HotPrefixCache = if (entry.prefix_cache) |*h| h else null;
    const arch_parked_before = arch_sched_parked.parkedStateBytes(entry);
    if (hc_opt == null and entry.vision_encoder == null and arch_parked_before == 0) return;

    // A single clear can target only RAM, only SSD, or both (`tier` from the admin API).
    const clear_ram = req.tier != .ssd;
    const clear_disk = req.tier != .ram;

    // Atomic `.busy` gates BEFORE any arch-parked, RAM, VisionEmbCache, or disk mutation.
    if (entry.refcount.load(.acquire) > 0) {
        req.outcome = .busy;
        return;
    }
    if (clear_disk) {
        if (hc_opt) |hc| {
            if (hc.disk) |*d| {
                // A restore reading a page sidecar in place holds its entry: the clear waits for every such reader, however many.
                if (d.kvpAnyPinned()) {
                    req.outcome = .busy;
                    return;
                }
            }
        }
    }

    var disk_freed: u64 = 0;
    var ram_freed: u64 = 0;
    var vision_freed: u64 = 0;
    var entries_removed: u32 = 0;

    // Snapshot pre-clear disk usage before `releaseParked` so any transient live flush wiped by `clearDisk`
    // is not counted as pre-existing disk bytes or entries.
    var disk_before_bytes: u64 = 0;
    var disk_entries_before: u32 = 0;
    if (clear_disk) {
        if (hc_opt) |hc| {
            if (hc.disk) |*d| {
                const ns_dir = if (d.private_root) std.fs.path.dirname(d.root) orelse d.root else d.root;
                const base = std.fs.path.dirname(ns_dir) orelse ns_dir;
                const ns_id = namespaceOfRoot(d.root, d.private_root);
                disk_before_bytes = scanNamespace(entry.allocator, io, base, ns_id).bytes;
                disk_entries_before = @intCast(d.entryCount());
            }
        }
    }

    // Discard arch-owned parked seats / live state (DSv4.1, Hy4.1) without flushing to SSD when clearing RAM,
    // so `tier: .ram` never mutates or resurrects SSD entries (even after a prior `tier: .ssd` clear) and
    // `tier: .all` avoids staging SSD writes right before `clearDisk`. Under `tier: .ssd`, parked RAM seats
    // remain valid (`prefix_controller.pointOnDisk` and `kv_disk_persist.restoredSegmentSourceIn` both verify
    // against live `DiskTier.entries`, so invalidated disk IDs leave zero dangling SSD references).
    if (clear_ram and entry.handle != null) {
        arch_sched_parked.releaseParked(entry, .{ .bytes = std.math.maxInt(u64), .flush_to_disk = false });
        ram_freed +|= arch_parked_before -| arch_sched_parked.parkedStateBytes(entry);
    }

    if (hc_opt) |hc| {
        if (clear_disk) {
            if (hc.disk) |*d| {
                const ns_dir = if (d.private_root) std.fs.path.dirname(d.root) orelse d.root else d.root;
                const base = std.fs.path.dirname(ns_dir) orelse ns_dir;
                const ns_id = namespaceOfRoot(d.root, d.private_root);
                entries_removed +|= disk_entries_before;
                hc.clearDisk();
                const after = scanNamespace(entry.allocator, io, base, ns_id);
                disk_freed = disk_before_bytes -| after.bytes;
            }
        }
        if (clear_ram) {
            const ram_before = hc.residentBytes();
            const ram_entries_before = hc.entryCount();
            hc.clearRamEntries("admin clear");
            ram_freed +|= ram_before -| hc.residentBytes();
            entries_removed +|= @intCast(ram_entries_before -| hc.entryCount());
        }
        const seated: u64 = if (hc.seats_ram_enabled) arch_sched_parked.parkedBesideLive(entry) else 0;
        entry.hot_gauge.publishWithExtra(entry.allocator, io, hc, seated);
        if (clear_ram) {
            if (comptime !@import("build_options").host_tier) @import("tensor.zig").engine.trim();
        }
    } else if (ram_freed > 0) {
        if (comptime !@import("build_options").host_tier) @import("tensor.zig").engine.trim();
    }
    if (clear_ram) {
        if (entry.vision_encoder) |ve| {
            vision_freed = ve.emb_cache.clear();
            if (vision_freed > 0) releaseHostMallocMagazines();
        }
    }
    syncParked(entry);
    emitPrefixCompactSnapshot(entry);

    req.freed_bytes = disk_freed;
    req.ram_freed_bytes = ram_freed;
    req.vision_freed_bytes = vision_freed;
    req.entries_removed = entries_removed;
    req.outcome = .cleared;
}
