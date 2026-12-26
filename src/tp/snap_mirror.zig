//! Epoch-stamped TP prefix-cache snapshot tracker (rank 0) and follower mirror (`SnapMirror`).
//! Keyed strictly by `EpochedSnapId` (never raw `u64`):
//!   (a) `restore` / `canRestore` reject any snapshot whose `epoch != current_epoch`, so stale RAM
//!       prefix entries after a `#1230` TP reconnect fall back cleanly instead of sending dead IDs.
//!   (b) `resetAll` unconditionally drains (`deinit`) every follower entry on `.reset_cache` or
//!       teardown so follower Metal buffers never leak across reconnects.
//! Pure leaf (`std` + `contract.zig`).
const std = @import("std");
const contract = @import("contract.zig");
const expectError = @import("../test_expect.zig").expectError;
const testing = std.testing;

const Allocator = std.mem.Allocator;
pub const TpSessionEpoch = contract.TpSessionEpoch;
pub const EpochedSnapId = contract.EpochedSnapId;

const SnapRef = struct {
    total: u32 = 0,
    full: u32 = 0,
};

pub const SnapAction = enum { none, lean, free };

/// Thread-safe rank-0 refcount tracker for follower-mirrored prefix snapshots.
/// Every lookup, retain, lean, and release requires an `EpochedSnapId`; operations for
/// non-matching epochs never emit RPC actions onto a newer TP session.
pub const SnapTracker = struct {
    mu: std.c.pthread_mutex_t = .{},
    next_id: u64 = 1,
    refs: std.AutoHashMapUnmanaged(EpochedSnapId, SnapRef) = .empty,

    pub fn reserve(self: *SnapTracker, allocator: Allocator, epoch: TpSessionEpoch) error{ InvalidTpEpoch, OutOfMemory }!EpochedSnapId {
        if (!epoch.isValid()) return error.InvalidTpEpoch;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const id = self.next_id;
        self.next_id +%= 1;
        if (self.next_id == 0) self.next_id = 1;
        const snap: EpochedSnapId = .{ .epoch = epoch, .id = id };
        try self.refs.put(allocator, snap, .{ .total = 1, .full = 1 });
        return snap;
    }

    pub fn cancel(self: *SnapTracker, snap: EpochedSnapId) void {
        if (!snap.isValid()) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        _ = self.refs.remove(snap);
    }

    pub fn retain(self: *SnapTracker, snap: EpochedSnapId, is_lean: bool) void {
        if (!snap.isValid()) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.refs.getPtr(snap)) |entry| {
            entry.total += 1;
            if (!is_lean) entry.full += 1;
        }
    }

    pub fn markLean(self: *SnapTracker, snap: EpochedSnapId, current_epoch: TpSessionEpoch) SnapAction {
        if (!snap.matches(current_epoch)) return .none;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const entry = self.refs.getPtr(snap) orelse return .none;
        if (entry.full == 0) return .none;
        entry.full -= 1;
        return if (entry.full == 0) .lean else .none;
    }

    pub fn release(self: *SnapTracker, snap: EpochedSnapId, is_lean: bool, current_epoch: TpSessionEpoch) SnapAction {
        if (!snap.isValid()) return .none;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const entry = self.refs.getPtr(snap) orelse return .none;
        entry.total -|= 1;
        const dropped_full = !is_lean and entry.full > 0;
        if (dropped_full) entry.full -= 1;
        const is_live_epoch = snap.matches(current_epoch);
        if (entry.total == 0) {
            _ = self.refs.remove(snap);
            return if (is_live_epoch) .free else .none;
        }
        if (dropped_full and entry.full == 0) return if (is_live_epoch) .lean else .none;
        return .none;
    }

    pub fn canRestore(self: *SnapTracker, snap: EpochedSnapId, current_epoch: TpSessionEpoch) bool {
        if (!snap.matches(current_epoch)) return false;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.refs.contains(snap);
    }

    pub fn resetAll(self: *SnapTracker) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.refs.clearRetainingCapacity();
    }

    pub fn count(self: *SnapTracker) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.refs.count();
    }

    pub fn deinit(self: *SnapTracker, allocator: Allocator) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.refs.deinit(allocator);
        self.refs = .empty;
    }

    pub fn deinitForTest(self: *SnapTracker, allocator: Allocator) void {
        self.refs.deinit(allocator);
        self.* = .{};
    }
};

/// Follower-side RAM snapshot mirror keyed strictly by `EpochedSnapId`.
/// Owns every stored `Entry` and unconditionally calls `Entry.deinit` on `resetAll`,
/// replacement, removal, and `deinit`.
pub fn SnapMirror(comptime Entry: type) type {
    comptime {
        if (!@hasDecl(Entry, "deinit")) {
            @compileError("SnapMirror(" ++ @typeName(Entry) ++ "): Entry must define `pub fn deinit`");
        }
    }
    return struct {
        const Self = @This();

        entries: std.AutoHashMapUnmanaged(EpochedSnapId, Entry) = .empty,

        fn deinitEntry(entry: *Entry, allocator: Allocator) void {
            const params = @typeInfo(@TypeOf(Entry.deinit)).@"fn".param_types;
            if (comptime params.len == 2) {
                entry.deinit(allocator);
            } else {
                entry.deinit();
            }
        }

        pub fn ensureUnusedCapacity(self: *Self, allocator: Allocator, additional: u32) !void {
            try self.entries.ensureUnusedCapacity(allocator, additional);
        }

        pub fn put(self: *Self, allocator: Allocator, snap: EpochedSnapId, entry: Entry) error{ InvalidTpEpoch, OutOfMemory }!void {
            if (!snap.isValid()) return error.InvalidTpEpoch;
            try self.entries.ensureUnusedCapacity(allocator, 1);
            self.putAssumeCapacity(allocator, snap, entry);
        }

        pub fn putAssumeCapacity(self: *Self, allocator: Allocator, snap: EpochedSnapId, entry: Entry) void {
            std.debug.assert(snap.isValid());
            if (self.entries.fetchPutAssumeCapacity(snap, entry)) |prev| {
                var old = prev.value;
                deinitEntry(&old, allocator);
            }
        }

        /// Returns a mutable pointer to the mirrored entry ONLY when `snap.matches(current_epoch)`.
        pub fn restore(self: *Self, snap: EpochedSnapId, current_epoch: TpSessionEpoch) ?*Entry {
            if (!snap.matches(current_epoch)) return null;
            return self.entries.getPtr(snap);
        }

        /// Returns a const pointer to the mirrored entry ONLY when `snap.matches(current_epoch)`.
        pub fn restoreConst(self: *const Self, snap: EpochedSnapId, current_epoch: TpSessionEpoch) ?*const Entry {
            if (!snap.matches(current_epoch)) return null;
            return self.entries.getPtr(snap);
        }

        pub fn removeAndDeinit(self: *Self, allocator: Allocator, snap: EpochedSnapId) bool {
            if (!snap.isValid()) return false;
            if (self.entries.fetchRemove(snap)) |kv| {
                var doomed = kv.value;
                deinitEntry(&doomed, allocator);
                return true;
            }
            return false;
        }

        /// Unconditionally drains and deinits every entry (retaining map capacity for reuse).
        pub fn resetAll(self: *Self, allocator: Allocator) void {
            var it = self.entries.valueIterator();
            while (it.next()) |val| deinitEntry(val, allocator);
            self.entries.clearRetainingCapacity();
        }

        pub fn deinit(self: *Self, allocator: Allocator) void {
            self.resetAll(allocator);
            self.entries.deinit(allocator);
            self.entries = .empty;
        }

        pub fn count(self: *const Self) usize {
            return self.entries.count();
        }
    };
}

test "snap_mirror: SnapTracker rejects invalid/prior epochs and suppresses stale RPC actions" {
    const a = testing.allocator;
    var tr: SnapTracker = .{};
    defer tr.deinitForTest(a);

    try expectError(error.InvalidTpEpoch, tr.reserve(a, .invalid));

    const e1 = TpSessionEpoch.invalid.next();
    const e2 = e1.next();

    const s1 = try tr.reserve(a, e1);
    try testing.expect(s1.matches(e1));
    try testing.expect(tr.canRestore(s1, e1));
    try testing.expect(!tr.canRestore(s1, e2));
    try testing.expect(!tr.canRestore(s1, .invalid));

    // After epoch bumps to e2, markLean and release of e1 entries emit .none (never stale RPCs)
    // while release still cleans up tracker refcount storage.
    try testing.expectEqual(SnapAction.none, tr.markLean(s1, e2));
    try testing.expectEqual(@as(usize, 1), tr.count());
    try testing.expectEqual(SnapAction.none, tr.release(s1, false, e2));
    try testing.expectEqual(@as(usize, 0), tr.count());

    // Live e2 entries emit exact .lean and .free actions.
    const s2 = try tr.reserve(a, e2);
    tr.retain(s2, false);
    try testing.expectEqual(SnapAction.none, tr.markLean(s2, e2));
    try testing.expectEqual(SnapAction.lean, tr.release(s2, false, e2));
    try testing.expectEqual(SnapAction.free, tr.release(s2, true, e2));
    try testing.expectEqual(@as(usize, 0), tr.count());

    // resetAll drops live entries so canRestore fails cleanly.
    const s3 = try tr.reserve(a, e2);
    try testing.expect(tr.canRestore(s3, e2));
    tr.resetAll();
    try testing.expectEqual(@as(usize, 0), tr.count());
    try testing.expect(!tr.canRestore(s3, e2));
}

test "snap_mirror: SnapMirror rejects prior-epoch restores and unconditionally drains all buffers on resetAll" {
    const a = testing.allocator;

    const MockBuf = struct {
        tag: u32,
        deinits: *usize,
        buf: []u8,

        pub fn deinit(self: *@This(), alloc: Allocator) void {
            self.deinits.* += 1;
            if (self.buf.len > 0) alloc.free(self.buf);
            self.buf = &.{};
        }
    };

    var deinits: usize = 0;
    var mirror: SnapMirror(MockBuf) = .{};
    defer mirror.deinit(a);

    const e1 = TpSessionEpoch.invalid.next();
    const e2 = e1.next();
    const k1: EpochedSnapId = .{ .epoch = e1, .id = 1 };
    const k2: EpochedSnapId = .{ .epoch = e1, .id = 2 };

    try expectError(error.InvalidTpEpoch, mirror.put(a, .none, .{ .tag = 0, .deinits = &deinits, .buf = &.{} }));

    try mirror.put(a, k1, .{ .tag = 10, .deinits = &deinits, .buf = try a.alloc(u8, 64) });
    try mirror.put(a, k2, .{ .tag = 20, .deinits = &deinits, .buf = try a.alloc(u8, 64) });
    try testing.expectEqual(@as(usize, 2), mirror.count());

    // Same epoch restores cleanly; bumped epoch (e2) or invalid epoch is rejected cleanly.
    try testing.expectEqual(@as(u32, 10), mirror.restore(k1, e1).?.tag);
    try testing.expectEqual(@as(?*MockBuf, null), mirror.restore(k1, e2));
    try testing.expectEqual(@as(?*MockBuf, null), mirror.restore(k1, .invalid));

    // Overwriting an existing key deinits the displaced buffer immediately (0 leaks).
    try mirror.put(a, k1, .{ .tag = 11, .deinits = &deinits, .buf = try a.alloc(u8, 32) });
    try testing.expectEqual(@as(usize, 1), deinits);
    try testing.expectEqual(@as(u32, 11), mirror.restore(k1, e1).?.tag);

    // resetAll unconditionally drains every entry on .reset_cache / reconnect.
    mirror.resetAll(a);
    try testing.expectEqual(@as(usize, 0), mirror.count());
    try testing.expectEqual(@as(usize, 3), deinits);
    try testing.expectEqual(@as(?*MockBuf, null), mirror.restore(k1, e1));

    // New session e2 populates cleanly and deinit drains on exit.
    const k3: EpochedSnapId = .{ .epoch = e2, .id = 1 };
    try mirror.put(a, k3, .{ .tag = 30, .deinits = &deinits, .buf = try a.alloc(u8, 16) });
    try testing.expectEqual(@as(u32, 30), mirror.restore(k3, e2).?.tag);
    try testing.expect(mirror.removeAndDeinit(a, k3));
    try testing.expectEqual(@as(usize, 4), deinits);
    try testing.expect(!mirror.removeAndDeinit(a, k3));
}
