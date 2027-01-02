//! The SSD tier's background writer for the content-addressed VFS (`prefix_vfs.zig`). The inference thread keeps the
//! device->host readback and hands one writer thread staged VFS op tickets; no tensor handle crosses. Ops land in FIFO
//! order by `OpSink` steps (`hashBlocks`, `appendBlocks`, `fillBlocks`, then on the final part `journalRecord` and
//! `publish`), so an entry's `meta.json` (enqueued last) is the last to land. A file larger than half the permit
//! arrives in parts of one ticket, the last publishing. A host-byte permit bounds staged bytes; an epoch fence drops
//! staged ops for a path prefix about to be removed and aborts their tickets.

const std = @import("std");
const log = @import("log.zig");
const timeline = @import("timeline_trace.zig");
const io_util = @import("io_util.zig");
const err_name = @import("err_name.zig");
const write_stats = @import("disk_write_stats.zig");

/// One staged VFS op, or one part of a multi-part ticket; `path` and the ticket are owned by the queue once accepted.
pub const Blob = struct {
    path: []u8,
    epoch: u64,
    part: Part = .whole,
    kind: write_stats.Kind,
    host_bytes: u64,
    logical_bytes: u64,
    /// Cleared once published so `freeBlob` aborts only tickets that did not publish.
    op: ?QueuedOp,
};

/// FIFO ring of staged blobs: `popFront` is O(1) instead of an O(n) shift. `fence`, `fenceTicket` and
/// `dropStagedBlobLocked` compact it in one `at(keep).* = at(i).*` pass (then set `len`), keeping the FIFO order
/// of the survivors.
const BlobQueue = struct {
    buf: []Blob = &.{},
    head: usize = 0,
    len: usize = 0,

    fn at(self: *const BlobQueue, i: usize) *Blob {
        std.debug.assert(i < self.len);
        return &self.buf[(self.head + i) % self.buf.len];
    }

    fn push(self: *BlobQueue, a: std.mem.Allocator, b: Blob) std.mem.Allocator.Error!void {
        if (self.len == self.buf.len) try self.grow(a, if (self.buf.len == 0) 8 else self.buf.len * 2);
        self.buf[(self.head + self.len) % self.buf.len] = b;
        self.len += 1;
    }

    fn popFront(self: *BlobQueue) ?Blob {
        if (self.len == 0) return null;
        const b = self.buf[self.head];
        self.head = if (self.head + 1 == self.buf.len) 0 else self.head + 1;
        self.len -= 1;
        return b;
    }

    fn grow(self: *BlobQueue, a: std.mem.Allocator, capacity: usize) std.mem.Allocator.Error!void {
        const bigger = try a.alloc(Blob, capacity);
        for (0..self.len) |i| bigger[i] = self.at(i).*;
        a.free(self.buf);
        self.buf = bigger;
        self.head = 0;
    }

    fn clearRetainingCapacity(self: *BlobQueue) void {
        self.head = 0;
        self.len = 0;
    }

    fn deinit(self: *BlobQueue, a: std.mem.Allocator) void {
        a.free(self.buf);
        self.* = .{};
    }
};

/// Landed bytes of one op, kept until `takeLanding` reads them.
pub const Landing = struct { ticket: u64, bytes: u64 };
pub const MAX_LANDINGS: usize = 1024;

/// The content-addressed layer's side of an op. The sink owns the ticket's payload; the writer sequences
/// the steps on its thread (or the caller's, `landNow`) and calls exactly one of `publish` and `abort`.
pub const OpSink = struct {
    ctx: *anyopaque,
    /// Hash the next part of the payload; it holds no lock another thread's file operation waits on.
    hashBlocks: *const fn (ctx: *anyopaque, ticket: u64) err_name.Result(void),
    /// Place the hashed blocks the index lacks at the end of the active pack. Returns the pack bytes placed. The
    /// blocks are unreferenced until `journalRecord`, so a stop here leaves no visible file.
    appendBlocks: *const fn (ctx: *anyopaque, ticket: u64) err_name.Result(u64),
    /// Write the placed blocks; it holds no lock another thread's file operation waits on.
    fillBlocks: *const fn (ctx: *anyopaque, ticket: u64) err_name.Result(void),
    /// Append the ticket's journal record. Returns the journal bytes appended.
    journalRecord: *const fn (ctx: *anyopaque, ticket: u64) err_name.Result(u64),
    /// Make the op visible to `stat`.
    publish: *const fn (ctx: *anyopaque, ticket: u64) void,
    /// Release the ticket without publishing it; blocks already appended are reclaimed as dead.
    abort: *const fn (ctx: *anyopaque, ticket: u64) void,
};

comptime {
    err_name.assertNoRawErrors(OpSink);
}

/// `host_bytes` is what the staged payload holds in RAM (the permit); `logical_bytes` is the safetensors file's size.
pub const Op = struct { ticket: u64, host_bytes: u64, logical_bytes: u64 };

const QueuedOp = struct { sink: OpSink, ticket: u64 };

/// A file staged in parts: each part hashes and appends its blocks; `.whole` and `.last` journal and publish.
pub const Part = enum { whole, first, middle, last };

pub const DEFAULT_PERMIT_BYTES: u64 = 1024 * 1024 * 1024;
pub const MIN_PERMIT_BYTES: u64 = 128 * 1024 * 1024;

/// The permit on a host with `ram` bytes (0 = unknown: the cap): a 128th of it, floor to cap. The SSD
/// drains a prefill chunk's blob before the next is built, and admission bills the whole permit, so on a
/// small Mac a larger one is context taken from every request.
pub fn permitForRam(ram: u64) u64 {
    if (ram == 0) return DEFAULT_PERMIT_BYTES;
    return std.math.clamp(ram / 128, MIN_PERMIT_BYTES, DEFAULT_PERMIT_BYTES);
}

/// One op the writer could not land; the tier invalidates the entry it belonged to.
/// `path` is owned by whoever takes it out of `takeFailures`; the error name is copied inline
/// so it never aliases a worker thread's `err_name.last_tls` across later failures or thread exit.
pub const Failure = struct {
    path: []u8,
    err_name_buf: [128]u8 = @splat(0),
    err_name_len: usize = 0,

    pub fn init(path: []u8, ename: []const u8) Failure {
        var f: Failure = .{ .path = path };
        const n = @min(ename.len, f.err_name_buf.len);
        @memcpy(f.err_name_buf[0..n], ename[0..n]);
        f.err_name_len = n;
        return f;
    }

    pub fn errName(self: *const Failure) []const u8 {
        return self.err_name_buf[0..self.err_name_len];
    }
};

/// Where an injected failure strikes. See `Writer.fail_at`.
pub const FailAt = enum { write, submit };

/// Failed paths kept for attribution; past this `unattributed_failure` is raised.
pub const MAX_RECORDED_FAILURES: usize = 256;
/// Multi-part tickets tracked as broken without heap allocation, so OOM cannot drop a failure mark.
const MAX_BROKEN_TICKETS: usize = 64;

const BrokenTicket = struct {
    ticket: u64,
    aborted: bool = false,
};

pub const Writer = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    work: std.Io.Condition = .init,
    done: std.Io.Condition = .init,
    /// FIFO of staged blobs; `popFront` is O(1) (a ring, not a shift).
    queue: BlobQueue = .{},
    /// Queued blobs per path, counted so `isPending` is O(1). Keys are clones owned by this map; a path's
    /// key exists only while its count is nonzero.
    pending_paths: std.StringHashMapUnmanaged(u32) = .empty,
    /// False once an allocation failure lost a count: `isPending` then scans the queue instead of trusting it.
    pending_paths_exact: bool = true,
    pending_bytes: u64 = 0,
    inflight_bytes: u64 = 0,
    /// Valid while `inflight_path != null`; the blob owns the memory.
    inflight_path: ?[]const u8 = null,
    /// Ticket currently running in `landOp`, and a ticket whose queued tail was fenced while its head ran.
    inflight_ticket: ?u64 = null,
    abort_inflight_ticket: ?u64 = null,
    /// Ticket whose in-flight abort lost the race to `.whole`/`.last` `publish` (consumed by `fenceTicket`
    /// so it returns `false` instead of reporting a published op as aborted). Only written when
    /// `inflight_aborted and published`, so subsequent unrelated publishes cannot clobber it. Protected by `mutex`.
    abort_published_ticket: ?u64 = null,
    permit_bytes: u64 = DEFAULT_PERMIT_BYTES,
    epoch: u64 = 1,
    running: bool = false,
    /// Test-only: hold the queue so submission order can be inspected.
    paused: bool = false,
    deinited: bool = false,
    thread: ?std.Thread = null,
    /// Failed ops since the last `takeFailures`.
    failures: std.ArrayList(Failure) = .empty,
    /// A failure that could not be recorded; read-and-clear via `takeUnattributed`.
    unattributed_failure: bool = false,
    /// Test-only: every op whose path contains this substring fails like a full volume. Owned.
    fail_substr: ?[]u8 = null,
    fail_at: FailAt = .write,
    /// Where written, stored and failed bytes are reported, by kind. Null in a bare writer.
    stats: ?*write_stats.Stats = null,
    /// Diagnostics / test bars. Written under the mutex.
    files_written: u64 = 0,
    bytes_written: u64 = 0,
    files_dropped: u64 = 0,
    write_errors: u64 = 0,
    /// Failed attempts to record a landed ticket in `landings` (e.g. OOM). Under `mutex`.
    landing_record_failures: u64 = 0,
    /// Time the producer spent blocked on the permit.
    waited_ns: u64 = 0,
    /// Most host bytes staged and in flight at once.
    peak_bytes: u64 = 0,
    /// Multi-part tickets whose earlier or submit-failed part dropped: remaining parts of the same ticket
    /// are dropped without publishing. Fixed-size table (zero allocation, so OOM cannot clear a mark).
    broken_tickets: [MAX_BROKEN_TICKETS]u64 = @splat(0),
    broken_used: [MAX_BROKEN_TICKETS]bool = @splat(false),
    broken_aborted: [MAX_BROKEN_TICKETS]bool = @splat(false),
    /// Spill list used once all `MAX_BROKEN_TICKETS` inline slots hold active broken tickets.
    broken_overflow: std.ArrayList(BrokenTicket) = .empty,
    /// Serializes the pack and journal appends of the writer thread with `landNow` and synchronous VFS mutations.
    land_mutex: std.Io.Mutex = .init,
    /// Test-only opt-in: record per-ticket landed bytes into `landings` for `takeLanding`. Off in production so
    /// the hot write loop does not shift/allocate a 1,024-entry list nobody reads.
    record_landings: bool = false,
    /// Landed bytes per op since `takeLanding` read them; the oldest go past `MAX_LANDINGS`.
    landings: std.ArrayList(Landing) = .empty,
    room_waiting_for_test: std.atomic.Value(u32) = .init(0),

    pub fn init(allocator: std.mem.Allocator, io: std.Io) Writer {
        return .{ .allocator = allocator, .io = io };
    }

    pub fn start(self: *Writer) !void {
        self.mutex.lockUncancelable(self.io);
        if (self.running) {
            self.mutex.unlock(self.io);
            return;
        }
        self.running = true;
        self.mutex.unlock(self.io);
        self.thread = std.Thread.spawn(.{}, loop, .{self}) catch |err| {
            self.mutex.lockUncancelable(self.io);
            self.running = false;
            self.mutex.unlock(self.io);
            return err;
        };
    }

    /// Drain, stop the thread, free anything left. Safe to call twice.
    pub fn deinit(self: *Writer) void {
        self.mutex.lockUncancelable(self.io);
        if (self.deinited) {
            self.mutex.unlock(self.io);
            return;
        }
        self.deinited = true;
        // Lift a pause and wake both condvars before stopping the loop, or `drain` parks forever.
        self.running = false;
        self.paused = false;
        self.work.broadcast(self.io);
        self.done.broadcast(self.io);
        self.mutex.unlock(self.io);
        if (self.thread) |t| t.join();
        self.thread = null;
        self.mutex.lockUncancelable(self.io);
        for (0..self.queue.len) |qi| {
            const b = self.queue.at(qi);
            if (b.part != .whole) if (b.op) |o| {
                if (self.isBrokenAbortedLocked(o.ticket)) {
                    b.op = null;
                } else {
                    self.markBrokenTicketLocked(o.ticket);
                    self.markBrokenAbortedLocked(o.ticket);
                }
            };
            self.freeBlob(b);
        }
        self.queue.clearRetainingCapacity();
        self.pending_bytes = 0;
        self.queue.deinit(self.allocator);
        var pit = self.pending_paths.keyIterator();
        while (pit.next()) |k| self.allocator.free(k.*);
        self.pending_paths.deinit(self.allocator);
        for (self.failures.items) |f| self.allocator.free(f.path);
        self.failures.deinit(self.allocator);
        self.landings.deinit(self.allocator);
        if (self.fail_substr) |fs| self.allocator.free(fs);
        self.fail_substr = null;
        self.broken_used = @splat(false);
        self.broken_aborted = @splat(false);
        self.broken_overflow.deinit(self.allocator);
        self.broken_overflow = .empty;
        self.inflight_ticket = null;
        self.abort_inflight_ticket = null;
        self.abort_published_ticket = null;
        self.mutex.unlock(self.io);
    }

    fn noteWritten(self: *Writer, kind: write_stats.Kind, n: usize) void {
        if (self.stats) |st| st.recordWritten(kind, n);
    }

    fn noteStored(self: *Writer, kind: write_stats.Kind, n: u64) void {
        if (self.stats) |st| st.recordStored(kind, n);
    }

    fn noteFailed(self: *Writer, n: usize) void {
        if (self.stats) |st| st.recordFailed(n);
    }

    fn freeBlob(self: *Writer, b: *Blob) void {
        if (b.op) |o| o.sink.abort(o.sink.ctx, o.ticket);
        self.allocator.free(b.path);
    }

    /// Stage one op of the content-addressed layer behind the ops already queued. Takes ownership of
    /// `path` and of the ticket on every path, including errors (a dropped ticket is aborted).
    pub fn submitOp(self: *Writer, path: []u8, sink: OpSink, op: Op, kind: write_stats.Kind) void {
        self.submitOpPart(path, sink, op, .whole, kind);
    }

    /// `submitOp` for one part of a ticket held in parts (`Vfs.holdPart`): each part appends its blocks, the
    /// last also journals and publishes. A part that cannot land drops the rest of its file.
    pub fn submitOpPart(self: *Writer, path: []u8, sink: OpSink, op: Op, part: Part, kind: write_stats.Kind) void {
        self.stage(.{
            .path = path,
            .epoch = 0,
            .part = part,
            .kind = kind,
            .host_bytes = op.host_bytes,
            .logical_bytes = op.logical_bytes,
            .op = .{ .sink = sink, .ticket = op.ticket },
        });
    }

    /// Caller holds the mutex. One more queued blob for `path`.
    fn trackPathLocked(self: *Writer, path: []const u8) void {
        // The queue holds only the blob just pushed, so tracking is empty and can be exact again.
        if (self.queue.len == 1) self.pending_paths_exact = true;
        if (!self.pending_paths_exact) return;
        const gop = self.pending_paths.getOrPut(self.allocator, path) catch {
            self.invalidatePathTrackingLocked();
            return;
        };
        if (!gop.found_existing) {
            // The key must outlive the map entry: clone it, since a `Blob` frees its `path` on dequeue.
            gop.key_ptr.* = self.allocator.dupe(u8, path) catch {
                _ = self.pending_paths.remove(path);
                self.invalidatePathTrackingLocked();
                return;
            };
            gop.value_ptr.* = 1;
            return;
        }
        gop.value_ptr.* += 1;
    }

    /// Caller holds the mutex. An allocation failure lost a count: free every key now (they would otherwise be
    /// pinned until `deinit`) and fall back to scanning the queue until it next empties.
    fn invalidatePathTrackingLocked(self: *Writer) void {
        var it = self.pending_paths.keyIterator();
        while (it.next()) |k| self.allocator.free(k.*);
        self.pending_paths.clearRetainingCapacity();
        self.pending_paths_exact = false;
    }

    /// Caller holds the mutex. With the queue empty `pending_paths` is empty too, so exact counting resumes and
    /// `isPending` is O(1) again after a transient allocation failure.
    fn restoreExactPathsIfIdleLocked(self: *Writer) void {
        if (self.queue.len == 0) self.pending_paths_exact = true;
    }

    /// Caller holds the mutex. One fewer queued blob for `path`; frees the key at zero.
    fn untrackPathLocked(self: *Writer, path: []const u8) void {
        if (!self.pending_paths_exact) return;
        const kv = self.pending_paths.getEntry(path) orelse return;
        if (kv.value_ptr.* > 1) {
            kv.value_ptr.* -= 1;
            return;
        }
        const key = kv.key_ptr.*;
        _ = self.pending_paths.remove(path);
        self.allocator.free(key);
    }

    /// Caller holds the mutex. Is a queued blob for `path`?
    fn pathQueuedLocked(self: *const Writer, path: []const u8) bool {
        if (self.pending_paths_exact) return self.pending_paths.contains(path);
        for (0..self.queue.len) |qi| {
            if (std.mem.eql(u8, self.queue.at(qi).path, path)) return true;
        }
        return false;
    }

    /// Caller holds the mutex. Drops a blob that failed to enter the queue, coordinating multi-part broken state
    /// and abort-once semantics with any in-flight or queued sibling parts.
    fn dropStagedBlobLocked(self: *Writer, blob: *Blob) void {
        const cost = blob.host_bytes;
        const part = blob.part;
        if (part != .whole) if (blob.op) |o| {
            const ticket = o.ticket;
            const inflight = self.inflight_ticket != null and ticket == self.inflight_ticket.?;
            if (part == .last) {
                // No further parts will arrive: discard earlier queued parts of this ticket and clear broken state.
                // Single-pass compaction: surviving blobs keep their FIFO order.
                var qi: usize = 0;
                var keep: usize = 0;
                while (qi < self.queue.len) : (qi += 1) {
                    const cur = self.queue.at(qi).*;
                    if (cur.op) |qo| if (qo.ticket == ticket) {
                        self.untrackPathLocked(cur.path);
                        var earlier = cur;
                        self.pending_bytes -|= earlier.host_bytes;
                        self.noteFailed(earlier.host_bytes);
                        earlier.op = null;
                        self.freeBlob(&earlier);
                        self.files_dropped += 1;
                        continue;
                    };
                    if (keep != qi) self.queue.at(keep).* = cur;
                    keep += 1;
                }
                self.queue.len = keep;
                self.restoreExactPathsIfIdleLocked();
                const already_aborted = self.isBrokenAbortedLocked(ticket);
                self.clearBrokenTicketLocked(ticket);
                if (inflight) {
                    self.abort_inflight_ticket = ticket;
                    blob.op = null;
                } else if (already_aborted) {
                    blob.op = null;
                }
                self.done.broadcast(self.io);
            } else {
                self.markBrokenTicketLocked(ticket);
                if (inflight) {
                    self.abort_inflight_ticket = ticket;
                    blob.op = null;
                } else if (self.isBrokenAbortedLocked(ticket)) {
                    blob.op = null;
                } else {
                    self.markBrokenAbortedLocked(ticket);
                }
            }
        };
        self.noteFailed(cost);
        self.freeBlob(blob);
        self.files_dropped += 1;
    }

    fn stage(self: *Writer, staged: Blob) void {
        var blob = staged;
        const cost = blob.host_bytes;
        std.debug.assert(!self.deinited);
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (!self.running) {
            // No writer: dropping is correct, the index file rides the same queue.
            self.dropStagedBlobLocked(&blob);
            return;
        }
        if (self.injectedLocked(blob.path, .submit)) {
            log.warn("  [disk-cache] background write failed: {s} ({s})\n", .{ "InjectedSubmitFailure", blob.path });
            self.noteFailureLocked(blob.path, "InjectedSubmitFailure");
            self.dropStagedBlobLocked(&blob);
            return;
        }
        self.waitForRoomLocked(cost);
        if (!self.running) {
            self.dropStagedBlobLocked(&blob);
            return;
        }
        blob.epoch = self.epoch;
        self.queue.push(self.allocator, blob) catch |err| {
            self.noteFailureLocked(blob.path, @errorName(err));
            self.dropStagedBlobLocked(&blob);
            return;
        };
        self.trackPathLocked(blob.path);
        self.pending_bytes += cost;
        self.peak_bytes = @max(self.peak_bytes, self.pending_bytes + self.inflight_bytes);
        self.work.signal(self.io);
    }

    /// Caller holds the mutex. Any remaining part of multi-part `ticket` is dropped without publishing.
    fn markBrokenTicketLocked(self: *Writer, ticket: u64) void {
        if (self.isBrokenTicketLocked(ticket)) return;
        for (&self.broken_used, 0..) |*used, i| {
            if (!used.*) {
                self.broken_tickets[i] = ticket;
                used.* = true;
                self.broken_aborted[i] = false;
                return;
            }
        }
        self.broken_overflow.append(self.allocator, .{ .ticket = ticket }) catch {
            log.warn("  [disk-cache] failed to record overflow broken ticket {d}\n", .{ticket});
        };
    }

    fn isBrokenTicketLocked(self: *const Writer, ticket: u64) bool {
        for (self.broken_used, self.broken_tickets) |used, t| {
            if (used and t == ticket) return true;
        }
        for (self.broken_overflow.items) |entry| {
            if (entry.ticket == ticket) return true;
        }
        return false;
    }

    fn isBrokenAbortedLocked(self: *const Writer, ticket: u64) bool {
        for (self.broken_used, self.broken_tickets, self.broken_aborted) |used, t, ab| {
            if (used and t == ticket) return ab;
        }
        for (self.broken_overflow.items) |entry| {
            if (entry.ticket == ticket) return entry.aborted;
        }
        return false;
    }

    fn markBrokenAbortedLocked(self: *Writer, ticket: u64) void {
        for (self.broken_used, self.broken_tickets, &self.broken_aborted) |used, t, *ab| {
            if (used and t == ticket) {
                ab.* = true;
                return;
            }
        }
        for (self.broken_overflow.items) |*entry| {
            if (entry.ticket == ticket) {
                entry.aborted = true;
                return;
            }
        }
    }

    /// Caller holds the mutex: forget a broken multi-part ticket once its last part is gone.
    fn clearBrokenTicketLocked(self: *Writer, ticket: u64) void {
        for (&self.broken_used, self.broken_tickets, &self.broken_aborted) |*used, t, *ab| {
            if (used.* and t == ticket) {
                used.* = false;
                ab.* = false;
            }
        }
        var i: usize = 0;
        while (i < self.broken_overflow.items.len) {
            if (self.broken_overflow.items[i].ticket == ticket) {
                _ = self.broken_overflow.swapRemove(i);
            } else {
                i += 1;
            }
        }
    }

    /// Block until `n` more staged bytes fit under the permit. Called before an op's host bytes
    /// are allocated, so the bytes staged plus the one being built never pass the permit as long
    /// as no part does (a larger file is staged in parts, `partBytes`); the single producer keeps
    /// that room until its `submitOpPart`.
    pub fn waitForRoom(self: *Writer, n: usize) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (!self.running) return;
        self.waitForRoomLocked(n);
    }

    fn waitForRoomLocked(self: *Writer, n: usize) void {
        if (!self.overPermitLocked(n)) return;
        const sw = io_util.Stopwatch.init(self.io);
        if (comptime @import("build_options").test_seams) _ = self.room_waiting_for_test.fetchAdd(1, .acq_rel);
        defer if (comptime @import("build_options").test_seams) {
            _ = self.room_waiting_for_test.fetchSub(1, .acq_rel);
        };
        while (self.running and self.overPermitLocked(n)) self.done.waitUncancelable(self.io, &self.mutex);
        self.waited_ns += sw.read();
    }

    fn overPermitLocked(self: *const Writer, n: usize) bool {
        return (self.pending_bytes +| self.inflight_bytes +| n) > self.permit_bytes and
            (self.queue.len > 0 or self.inflight_path != null);
    }

    pub fn waitedNs(self: *Writer) u64 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.waited_ns;
    }

    /// The largest part one file stages at once: a file past it goes in parts.
    pub fn partBytes(self: *const Writer) u64 {
        return @max(self.permit_bytes / 2, 1);
    }

    pub fn peakBytes(self: *Writer) u64 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.peak_bytes;
    }

    /// Wait until the ops staged for `path_prefix` have been landed (or dropped); null = all.
    pub fn drainPrefix(self: *Writer, path_prefix: ?[]const u8) void {
        const pre = path_prefix orelse {
            self.drain();
            return;
        };
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.running) {
            var waiting = false;
            if (self.inflight_path) |p| {
                if (std.mem.startsWith(u8, p, pre)) waiting = true;
            }
            if (!waiting) {
                for (0..self.queue.len) |qi| {
                    if (std.mem.startsWith(u8, self.queue.at(qi).path, pre)) {
                        waiting = true;
                        break;
                    }
                }
            }
            if (!waiting) return;
            self.done.waitUncancelable(self.io, &self.mutex);
        }
    }

    /// Caller holds the mutex. Is the write in flight one for `path_prefix` (null = any)?
    fn inflightUnder(self: *const Writer, path_prefix: ?[]const u8) bool {
        const pre = path_prefix orelse return true;
        const p = self.inflight_path orelse return true;
        return std.mem.startsWith(u8, p, pre);
    }

    /// Non-blocking twin of `drainPrefix`: is any op for `path_prefix` still staged or in flight?
    pub fn pendingPrefix(self: *Writer, path_prefix: []const u8) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.inflight_path) |p| {
            if (std.mem.startsWith(u8, p, path_prefix)) return true;
        }
        for (0..self.queue.len) |qi| {
            if (std.mem.startsWith(u8, self.queue.at(qi).path, path_prefix)) return true;
        }
        return false;
    }

    /// Wait until every staged op has been landed (or dropped).
    pub fn drain(self: *Writer) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.running and (self.queue.len > 0 or self.inflight_path != null)) {
            self.done.waitUncancelable(self.io, &self.mutex);
        }
    }

    /// Epoch fence: staged ops for `path_prefix` (null = everything) are discarded and aborted rather than
    /// landed, and a write in flight for it is waited out, so the caller can remove the directory. A write in
    /// flight for another path is not waited for.
    pub fn fence(self: *Writer, path_prefix: ?[]const u8) void {
        self.mutex.lockUncancelable(self.io);
        if (path_prefix == null) self.epoch += 1;
        var deferred_ticket: ?u64 = null;
        // Single pass: survivors are moved down in order, so the FIFO order of the rest is unchanged.
        var i: usize = 0;
        var keep: usize = 0;
        while (i < self.queue.len) : (i += 1) {
            const cur = self.queue.at(i).*;
            const doomed = if (path_prefix) |pre| std.mem.startsWith(u8, cur.path, pre) else true;
            if (!doomed) {
                if (keep != i) self.queue.at(keep).* = cur;
                keep += 1;
                continue;
            }
            self.untrackPathLocked(cur.path);
            self.pending_bytes -|= cur.host_bytes;
            var owned = cur;
            self.noteFailed(owned.host_bytes);
            if (owned.op) |o| {
                if (owned.part != .whole) {
                    const inflight = self.inflight_ticket != null and o.ticket == self.inflight_ticket.?;
                    const already_aborted = self.isBrokenAbortedLocked(o.ticket);
                    if (owned.part == .first or owned.part == .middle) {
                        self.markBrokenTicketLocked(o.ticket);
                    } else if (owned.part == .last) {
                        self.clearBrokenTicketLocked(o.ticket);
                    }
                    // Defer aborting a ticket whose earlier part is in flight so `landOp` does not fail with UnknownTicket.
                    if (inflight) {
                        self.abort_inflight_ticket = o.ticket;
                        deferred_ticket = o.ticket;
                        owned.op = null;
                    } else if (already_aborted) {
                        owned.op = null;
                    } else if (owned.part != .last) {
                        self.markBrokenAbortedLocked(o.ticket);
                    }
                }
            }
            self.freeBlob(&owned);
            self.files_dropped += 1;
        }
        self.queue.len = keep;
        self.restoreExactPathsIfIdleLocked();
        self.done.broadcast(self.io);
        while (self.running and self.inflight_path != null and (self.inflightUnder(path_prefix) or (deferred_ticket != null and self.inflight_ticket == deferred_ticket))) self.done.waitUncancelable(self.io, &self.mutex);
        self.mutex.unlock(self.io);
    }

    /// Discards any queued parts of `ticket`, waits if a part of `ticket` is currently in flight, clears its
    /// broken-ticket entry, and ensures `ticket` is aborted at most once. Returns `true` if the writer aborted
    /// `ticket`, `false` if the caller must still call `abortTicket(ticket)`.
    pub fn fenceTicket(self: *Writer, ticket: u64) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var aborted = self.isBrokenAbortedLocked(ticket);
        var abort_sink: ?OpSink = null;
        var removed = false;
        var i: usize = 0;
        var keep: usize = 0;
        while (i < self.queue.len) : (i += 1) {
            const cur = self.queue.at(i).*;
            const match = if (cur.op) |o| o.ticket == ticket else false;
            if (!match) {
                if (keep != i) self.queue.at(keep).* = cur;
                keep += 1;
                continue;
            }
            self.untrackPathLocked(cur.path);
            var owned = cur;
            self.pending_bytes -|= owned.host_bytes;
            self.noteFailed(owned.host_bytes);
            if (owned.op) |o| {
                if (abort_sink == null) abort_sink = o.sink;
                owned.op = null;
            }
            self.freeBlob(&owned);
            self.files_dropped += 1;
            removed = true;
        }
        self.queue.len = keep;
        self.restoreExactPathsIfIdleLocked();
        const inflight = self.inflight_ticket != null and self.inflight_ticket.? == ticket;
        if (inflight) {
            self.abort_inflight_ticket = ticket;
            if (self.abort_published_ticket == ticket) self.abort_published_ticket = null;
            while (self.inflight_ticket != null and self.inflight_ticket.? == ticket) {
                self.done.waitUncancelable(self.io, &self.mutex);
            }
            if (self.abort_published_ticket == ticket) {
                self.abort_published_ticket = null;
                aborted = false;
            } else {
                aborted = true;
            }
        } else if (!aborted) {
            if (abort_sink) |s| {
                s.abort(s.ctx, ticket);
                aborted = true;
            }
        }
        self.clearBrokenTicketLocked(ticket);
        if (removed) self.done.broadcast(self.io);
        return aborted;
    }

    /// Is a write to `path` still queued or in flight? Read-only on the queue.
    pub fn isPending(self: *Writer, path: []const u8) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.inflight_path) |p| {
            if (std.mem.eql(u8, p, path)) return true;
        }
        return self.pathQueuedLocked(path);
    }

    /// Test-only: hold / release the writer thread.
    pub fn setPaused(self: *Writer, v: bool) void {
        self.mutex.lockUncancelable(self.io);
        self.paused = v;
        self.work.broadcast(self.io);
        self.mutex.unlock(self.io);
    }

    /// Test-only: the staged paths in write order, duped into `a`. Caller frees each item.
    pub fn stagedPaths(self: *Writer, out: *std.ArrayList([]const u8), a: std.mem.Allocator) !void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        for (0..self.queue.len) |qi| {
            try out.ensureUnusedCapacity(a, 1);
            out.appendAssumeCapacity(try a.dupe(u8, self.queue.at(qi).path));
        }
    }

    pub fn pendingBytes(self: *Writer) u64 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.pending_bytes + self.inflight_bytes;
    }

    /// Hand over every failure recorded since the last call; the caller owns the slice and each `path`.
    pub fn takeFailures(self: *Writer) []Failure {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.failures.toOwnedSlice(self.allocator) catch blk: {
            self.unattributed_failure = true;
            break :blk &[_]Failure{};
        };
    }

    /// Read-and-clear: did a failure go unrecorded since the last call?
    pub fn takeUnattributed(self: *Writer) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const v = self.unattributed_failure;
        self.unattributed_failure = false;
        return v;
    }

    /// Test-only: fail every op whose path contains `substr` (null clears), the way an ENOSPC does.
    pub fn injectFailure(self: *Writer, substr: ?[]const u8, at: FailAt) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.fail_substr) |fs| self.allocator.free(fs);
        self.fail_substr = if (substr) |sub| (self.allocator.dupe(u8, sub) catch null) else null;
        self.fail_at = at;
    }

    /// Caller holds the mutex.
    fn injectedLocked(self: *Writer, path: []const u8, at: FailAt) bool {
        if (self.fail_at != at) return false;
        const fs = self.fail_substr orelse return false;
        return std.mem.indexOf(u8, path, fs) != null;
    }

    /// Count + record one failed op. Caller must NOT hold the mutex.
    fn noteFailure(self: *Writer, path: []const u8, ename: []const u8) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.noteFailureLocked(path, ename);
    }

    fn noteFailureLocked(self: *Writer, path: []const u8, ename: []const u8) void {
        self.write_errors += 1;
        if (self.failures.items.len >= MAX_RECORDED_FAILURES) {
            self.unattributed_failure = true;
            return;
        }
        const p = self.allocator.dupe(u8, path) catch {
            self.unattributed_failure = true;
            return;
        };
        self.failures.append(self.allocator, Failure.init(p, ename)) catch {
            self.allocator.free(p);
            self.unattributed_failure = true;
        };
    }

    pub fn writeErrorCount(self: *Writer) u64 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.write_errors;
    }

    pub fn permitBytesPtr(self: *Writer) *u64 {
        return &self.permit_bytes;
    }

    pub fn filesWritten(self: *Writer) u64 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.files_written;
    }

    pub fn landingRecordFailures(self: *Writer) u64 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.landing_record_failures;
    }

    /// Caller holds the mutex.
    fn recordLandingLocked(self: *Writer, ticket: u64, bytes: u64) void {
        if (!self.record_landings) return;
        for (self.landings.items) |*l| if (l.ticket == ticket) {
            l.bytes += bytes;
            return;
        };
        if (self.landings.items.len >= MAX_LANDINGS) _ = self.landings.orderedRemove(0);
        self.landings.append(self.allocator, .{ .ticket = ticket, .bytes = bytes }) catch |err| {
            self.landing_record_failures += 1;
            if (shouldWarnFailure(self.landing_record_failures)) {
                log.warn("  [disk-cache] recording landed bytes for ticket {d} failed ({s}, failures={d})\n", .{
                    ticket,
                    @errorName(err),
                    self.landing_record_failures,
                });
            }
        };
    }

    /// The pack and journal bytes op `ticket` landed, once; null if unknown or already taken.
    pub fn takeLanding(self: *Writer, ticket: u64) ?u64 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        for (self.landings.items, 0..) |l, i| {
            if (l.ticket != ticket) continue;
            _ = self.landings.orderedRemove(i);
            return l.bytes;
        }
        return null;
    }

    /// Land `ticket` on the calling thread, serialized with the writer thread. Returns the landed bytes; on error
    /// the ticket is aborted.
    pub fn landNow(self: *Writer, sink: OpSink, ticket: u64, kind: write_stats.Kind) !u64 {
        self.land_mutex.lockUncancelable(self.io);
        const landed = landSteps(sink, ticket);
        self.land_mutex.unlock(self.io);
        const n = landed catch |err| {
            sink.abort(sink.ctx, ticket);
            return err;
        };
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.noteStored(kind, n);
        self.recordLandingLocked(ticket, n);
        return n;
    }

    /// Hash, place and write the part's blocks, then (`finish`: a whole file or its last part) journal and publish.
    fn landOp(self: *Writer, op: QueuedOp, finish: bool) !u64 {
        // Hashing and the pack write run outside `land_mutex`: a synchronous mutation of the inference thread waits
        // only for the placing and the journal record.
        const tl_on = timeline.enabled();
        const t_hash = if (tl_on) timeline.nowNs() else 0;
        try op.sink.hashBlocks(op.sink.ctx, op.ticket).unwrap();
        if (tl_on) {
            const now = timeline.nowNs();
            if (now > t_hash) timeline.recordCpuSpan("cpu.kvp_hash", now - t_hash, -1);
        }
        self.land_mutex.lockUncancelable(self.io);
        const appended = op.sink.appendBlocks(op.sink.ctx, op.ticket);
        self.land_mutex.unlock(self.io);
        const pack = try appended.unwrap();
        const t_fill = if (tl_on) timeline.nowNs() else 0;
        try op.sink.fillBlocks(op.sink.ctx, op.ticket).unwrap();
        if (tl_on) {
            const now = timeline.nowNs();
            if (now > t_fill) timeline.recordSsdSpan("ssd.kvp_write", now - t_fill, -1, pack);
        }
        if (!finish) return pack;
        self.land_mutex.lockUncancelable(self.io);
        defer self.land_mutex.unlock(self.io);
        return pack + try finishSteps(op.sink, op.ticket);
    }

    fn loop(self: *Writer) void {
        while (true) {
            self.mutex.lockUncancelable(self.io);
            while (self.running and (self.paused or self.queue.len == 0)) self.work.waitUncancelable(self.io, &self.mutex);
            if (!self.running and self.queue.len == 0) {
                self.mutex.unlock(self.io);
                return;
            }
            var blob = self.queue.popFront().?;
            self.untrackPathLocked(blob.path);
            self.restoreExactPathsIfIdleLocked();
            const cost = blob.host_bytes;
            self.pending_bytes -|= cost;
            self.inflight_bytes = cost;
            self.inflight_path = blob.path;
            self.inflight_ticket = if (blob.op) |o| o.ticket else null;
            self.mutex.unlock(self.io);

            // Re-read the epoch under the lock, immediately before the write.
            const op = blob.op.?;
            self.mutex.lockUncancelable(self.io);
            const live_epoch = self.epoch;
            const inject = self.injectedLocked(blob.path, .write);
            const broken = blob.part != .whole and self.isBrokenTicketLocked(op.ticket);
            const aborted_before = self.abort_inflight_ticket != null and self.abort_inflight_ticket.? == op.ticket;
            self.mutex.unlock(self.io);

            var dropped = false;
            var landed: u64 = 0;
            var landed_ticket: ?u64 = null;
            const finish = blob.part == .whole or blob.part == .last;
            if (broken or aborted_before or blob.epoch != live_epoch) {
                dropped = true;
            } else if (inject) {
                log.warn("  [disk-cache] background write failed: {s} ({s})\n", .{ "InjectedWriteFailure", blob.path });
                self.noteFailure(blob.path, "InjectedWriteFailure");
                dropped = true;
            } else if (self.landOp(op, finish)) |n| {
                landed = n;
                landed_ticket = op.ticket;
                blob.op = null;
                if (finish) noteLanding();
            } else |err| {
                const ename = err_name.format(err);
                log.warn("  [disk-cache] background write failed: {s} ({s})\n", .{ ename, blob.path });
                self.noteFailure(blob.path, ename);
                dropped = true;
            }

            self.mutex.lockUncancelable(self.io);
            const published = finish and !dropped and blob.op == null;
            const inflight_aborted = self.inflight_ticket != null and self.abort_inflight_ticket == self.inflight_ticket;
            if (inflight_aborted) {
                self.abort_inflight_ticket = null;
                // Once `.whole`/`.last` has published, `OpSink`'s publish-xor-abort contract forbids
                // calling `sink.abort` or counting the published op as dropped.
                if (published) {
                    self.abort_published_ticket = op.ticket;
                } else {
                    dropped = true;
                }
            }
            if ((blob.part == .first or blob.part == .middle) and dropped and !inflight_aborted) {
                self.markBrokenTicketLocked(op.ticket);
            }
            if (dropped) {
                if (blob.part != .whole) {
                    if (self.isBrokenAbortedLocked(op.ticket)) {
                        blob.op = null;
                    } else {
                        if (blob.op == null) blob.op = op;
                        if (blob.part != .last) self.markBrokenAbortedLocked(op.ticket);
                    }
                }
                self.files_dropped += 1;
                self.noteFailed(cost);
            } else {
                if (finish) self.files_written += 1;
                self.bytes_written += landed;
                self.noteWritten(blob.kind, blob.logical_bytes);
                if (landed_ticket) |t| {
                    self.noteStored(blob.kind, landed);
                    self.recordLandingLocked(t, landed);
                }
            }
            if (blob.part == .last) self.clearBrokenTicketLocked(op.ticket);
            self.inflight_bytes = 0;
            self.inflight_path = null;
            self.inflight_ticket = null;
            self.freeBlob(&blob);
            self.done.broadcast(self.io);
            self.mutex.unlock(self.io);
        }
    }
};

/// Rate-limit failure warnings: log on the first failure, powers of two up to 1024, then every 1024th.
fn shouldWarnFailure(count: u64) bool {
    if (count == 0) return false;
    if (count <= 1024) return (count & (count - 1)) == 0;
    return count % 1024 == 0;
}

/// Journal then publish: after this the op is visible. Returns the journal bytes.
fn finishSteps(sink: OpSink, ticket: u64) !u64 {
    const journal = try sink.journalRecord(sink.ctx, ticket).unwrap();
    sink.publish(sink.ctx, ticket);
    return journal;
}

/// All steps of a synchronous op.
fn landSteps(sink: OpSink, ticket: u64) !u64 {
    try sink.hashBlocks(sink.ctx, ticket).unwrap();
    const pack = try sink.appendBlocks(sink.ctx, ticket).unwrap();
    try sink.fillBlocks(sink.ctx, ticket).unwrap();
    return pack + try finishSteps(sink, ticket);
}

var landings: std.atomic.Value(u64) = .init(0);

const CRASH_AFTER_UNINIT: u64 = std.math.maxInt(u64);
/// `CRASH_AFTER_UNINIT` = not read yet, `0` = disabled, `1..maxInt(u64)-1` = armed count.
var crash_after_val: std.atomic.Value(u64) = .init(CRASH_AFTER_UNINIT);

pub fn parseCrashAfter(raw: ?[*:0]const u8) ?u64 {
    const v = raw orelse return null;
    const k = std.fmt.parseInt(u64, std.mem.span(v), 10) catch return null;
    return if (k == 0) null else k;
}

/// Test seam, `SUSHI_TEST_CRASH_AFTER_LANDINGS=k`: the process is killed once the writer has landed k ops,
/// so a crash test can cut it between two landings.
fn noteLanding() void {
    var target = crash_after_val.load(.acquire);
    if (target == CRASH_AFTER_UNINIT) {
        const parsed = parseCrashAfter(std.c.getenv("SUSHI_TEST_CRASH_AFTER_LANDINGS")) orelse 0;
        target = if (parsed == CRASH_AFTER_UNINIT) 0 else parsed;
        crash_after_val.store(target, .release);
    }
    const n = landings.fetchAdd(1, .monotonic) + 1;
    if (target != 0 and target == n) _ = std.c.kill(std.c.getpid(), .KILL);
}

// ── Tests ──

const testing = std.testing;
const StatKind = write_stats.Kind;

const FakeSink = struct {
    io: std.Io,
    mu: std.Io.Mutex = .init,
    published: std.ArrayList(u64) = .empty,
    aborted: std.ArrayList(u64) = .empty,
    /// New block bytes a ticket appends to the pack (index = ticket), and the bytes of its journal record.
    blocks: [32]u64 = @splat(1000),
    journal: u64 = 100,
    pack_bytes: u64 = 0,
    journal_bytes: u64 = 0,
    fail_append: ?u64 = null,
    fail_journal: ?u64 = null,
    land_ns: u64 = 0,
    fill_ns: u64 = 0,
    filling: std.atomic.Value(bool) = .init(false),
    /// While set, fillBlocks holds its op in flight until a test clears it.
    hold: std.atomic.Value(bool) = .init(false),
    aborted_while_filling: std.atomic.Value(bool) = .init(false),
    in_land: std.atomic.Value(bool) = .init(false),
    overlapped: std.atomic.Value(bool) = .init(false),

    fn init(io: std.Io) FakeSink {
        return .{ .io = io };
    }

    fn deinit(self: *FakeSink) void {
        self.published.deinit(testing.allocator);
        self.aborted.deinit(testing.allocator);
    }

    fn sink(self: *FakeSink) OpSink {
        return .{ .ctx = self, .hashBlocks = hashBlocks, .appendBlocks = appendBlocks, .fillBlocks = fillBlocks, .journalRecord = journalRecord, .publish = publish, .abort = abort };
    }

    /// The steps the writer's lock covers: placing the blocks, and the journal record with its publish.
    fn enter(self: *FakeSink) void {
        if (self.in_land.swap(true, .acq_rel)) self.overlapped.store(true, .release);
    }

    fn hashBlocks(_: *anyopaque, _: u64) err_name.Result(void) {
        return .of({});
    }
    fn fillBlocks(ctx: *anyopaque, ticket: u64) err_name.Result(void) {
        const self: *FakeSink = @ptrCast(@alignCast(ctx));
        if (self.fill_ns == 0 and !self.hold.load(.acquire)) return .of({});
        self.filling.store(true, .release);
        while (self.hold.load(.acquire)) std.Io.sleep(self.io, .fromMilliseconds(1), .real) catch {};
        if (self.fill_ns > 0) std.Io.sleep(self.io, .fromNanoseconds(@intCast(self.fill_ns)), .real) catch {};
        self.filling.store(false, .release);
        // Mirror `prefix_vfs.Vfs.fillBlocks`: aborting a ticket while its earlier part fills fails with UnknownTicket.
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (std.mem.indexOfScalar(u64, self.aborted.items, ticket) != null) return .fail(error.UnknownTicket);
        return .of({});
    }

    fn appendBlocks(ctx: *anyopaque, ticket: u64) err_name.Result(u64) {
        const self: *FakeSink = @ptrCast(@alignCast(ctx));
        self.enter();
        defer self.in_land.store(false, .release);
        if (self.land_ns > 0) std.Io.sleep(self.io, .fromNanoseconds(@intCast(self.land_ns)), .real) catch {};
        if (self.fail_append == ticket) return .fail(error.InjectedAppend);
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.pack_bytes += self.blocks[ticket];
        return .of(self.blocks[ticket]);
    }

    fn journalRecord(ctx: *anyopaque, ticket: u64) err_name.Result(u64) {
        const self: *FakeSink = @ptrCast(@alignCast(ctx));
        self.enter();
        if (self.fail_journal == ticket) {
            self.in_land.store(false, .release);
            return .fail(error.InjectedJournal);
        }
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.journal_bytes += self.journal;
        return .of(self.journal);
    }

    fn publish(ctx: *anyopaque, ticket: u64) void {
        const self: *FakeSink = @ptrCast(@alignCast(ctx));
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.published.append(testing.allocator, ticket) catch unreachable;
        self.in_land.store(false, .release);
    }

    fn abort(ctx: *anyopaque, ticket: u64) void {
        const self: *FakeSink = @ptrCast(@alignCast(ctx));
        if (self.filling.load(.acquire)) self.aborted_while_filling.store(true, .release);
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.aborted.append(testing.allocator, ticket) catch unreachable;
    }

    fn isVisible(self: *FakeSink, ticket: u64) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return std.mem.indexOfScalar(u64, self.published.items, ticket) != null;
    }
};

fn opPath(name: []const u8) ![]u8 {
    return std.fmt.allocPrint(testing.allocator, "v/e1/{s}", .{name});
}

fn submitFakeOp(w: *Writer, fake: *FakeSink, name: []const u8, ticket: u64, host: u64, kind: StatKind) !void {
    w.submitOp(try opPath(name), fake.sink(), .{ .ticket = ticket, .host_bytes = host, .logical_bytes = host }, kind);
}

test "kv_disk_writer: the permit scales with host RAM between its floor and its cap" {
    const gib: u64 = 1 << 30;
    try testing.expectEqual(@as(u64, 256 << 20), permitForRam(32 * gib));
    try testing.expectEqual(@as(u64, 512 << 20), permitForRam(64 * gib));
    try testing.expectEqual(DEFAULT_PERMIT_BYTES, permitForRam(128 * gib));
    try testing.expectEqual(DEFAULT_PERMIT_BYTES, permitForRam(512 * gib));
    try testing.expectEqual(MIN_PERMIT_BYTES, permitForRam(8 * gib));
    try testing.expectEqual(DEFAULT_PERMIT_BYTES, permitForRam(0));
}

test "kv_disk_writer: a PAUSED writer deinits without blocking" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var w = Writer.init(testing.allocator, testing.io);
    try w.start();
    w.setPaused(true);
    try submitFakeOp(&w, &fake, "held.bin", 1, 4096, .kv);
    try testing.expect(w.pendingBytes() > 0);
    w.deinit();
    try testing.expect(w.thread == null);
    w.deinit();
}

test "kv_disk_writer: queue allocation failure invalidates persistence" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    var writer = Writer.init(failing.allocator(), testing.io);
    defer writer.deinit();
    writer.running = true;
    const path = try testing.allocator.dupe(u8, "e1/c000000.safetensors");
    writer.submitOp(path, fake.sink(), .{ .ticket = 1, .host_bytes = 11, .logical_bytes = 11 }, .kv);

    try testing.expectEqual(@as(u64, 1), writer.writeErrorCount());
    try testing.expect(writer.takeUnattributed());
    try testing.expectEqual(@as(u64, 0), writer.pendingBytes());
    try testing.expectEqualSlices(u64, &.{1}, fake.aborted.items);
}

test "kv_disk_writer: a prefix fence keeps the FIFO order of the survivors and its pending path counts" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var w = Writer.init(testing.allocator, testing.io);
    try w.start();
    defer w.deinit();
    w.setPaused(true);

    try submitFakeOp(&w, &fake, "c000000", 1, 16, .kv);
    w.submitOp(try testing.allocator.dupe(u8, "v/e2/meta.json"), fake.sink(), .{ .ticket = 2, .host_bytes = 16, .logical_bytes = 16 }, .meta);
    try submitFakeOp(&w, &fake, "c000000", 3, 16, .kv);
    try submitFakeOp(&w, &fake, "qsa.safetensors", 4, 16, .qsa);

    // Two queued ops for one path: pending, and one key counting both.
    try testing.expect(w.isPending("v/e1/c000000"));
    try testing.expectEqual(@as(?u32, 2), w.pending_paths.get("v/e1/c000000"));
    try testing.expectEqual(@as(usize, 3), w.pending_paths.count());

    w.fence("v/e1/");

    // Only the non-doomed blob survives, and the path counts forget the fenced paths.
    try testing.expect(!w.isPending("v/e1/c000000"));
    try testing.expect(!w.pendingPrefix("v/e1/"));
    try testing.expect(w.isPending("v/e2/meta.json"));
    try testing.expectEqual(@as(usize, 1), w.pending_paths.count());
    try testing.expectEqual(@as(u64, 3), w.files_dropped);

    var staged: std.ArrayList([]const u8) = .empty;
    defer {
        for (staged.items) |p| testing.allocator.free(p);
        staged.deinit(testing.allocator);
    }
    try w.stagedPaths(&staged, testing.allocator);
    try testing.expectEqual(@as(usize, 1), staged.items.len);
    try testing.expectEqualStrings("v/e2/meta.json", staged.items[0]);

    w.fence(null);
    try testing.expectEqual(@as(usize, 0), w.pending_paths.count());
    for (staged.items) |p| testing.allocator.free(p);
    staged.clearRetainingCapacity();
    try w.stagedPaths(&staged, testing.allocator);
    try testing.expectEqual(@as(usize, 0), staged.items.len);
    try testing.expectEqual(@as(u64, 0), w.pendingBytes());
}

test "kv_disk_writer: a ticket fence compacts in one pass and keeps the FIFO order of the rest" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var w = Writer.init(testing.allocator, testing.io);
    try w.start();
    defer w.deinit();
    w.setPaused(true);

    // Ticket 7 arrives in parts, interleaved with whole ops of other tickets.
    w.submitOpPart(try opPath("part.a"), fake.sink(), .{ .ticket = 7, .host_bytes = 16, .logical_bytes = 16 }, .first, .kv);
    try submitFakeOp(&w, &fake, "keep.1", 8, 16, .kv);
    w.submitOpPart(try opPath("part.b"), fake.sink(), .{ .ticket = 7, .host_bytes = 16, .logical_bytes = 16 }, .middle, .kv);
    try submitFakeOp(&w, &fake, "keep.2", 9, 16, .kv);
    w.submitOpPart(try opPath("part.c"), fake.sink(), .{ .ticket = 7, .host_bytes = 16, .logical_bytes = 16 }, .last, .kv);
    try submitFakeOp(&w, &fake, "keep.3", 10, 16, .kv);

    try testing.expect(w.fenceTicket(7));
    try testing.expectEqual(@as(usize, 3), w.pending_paths.count());

    var staged: std.ArrayList([]const u8) = .empty;
    defer {
        for (staged.items) |p| testing.allocator.free(p);
        staged.deinit(testing.allocator);
    }
    try w.stagedPaths(&staged, testing.allocator);
    try testing.expectEqual(@as(usize, 3), staged.items.len);
    try testing.expectEqualStrings("v/e1/keep.1", staged.items[0]);
    try testing.expectEqualStrings("v/e1/keep.2", staged.items[1]);
    try testing.expectEqualStrings("v/e1/keep.3", staged.items[2]);
    try testing.expectEqualSlices(u64, &.{7}, fake.aborted.items);
}

test "kv_disk_writer: BlobQueue keeps FIFO order across ring wrap-around and grow" {
    const a = testing.allocator;
    var q: BlobQueue = .{};
    defer q.deinit(a);
    const mk = struct {
        fn blob(n: u64) Blob {
            return .{ .path = &.{}, .epoch = n, .kind = .kv, .host_bytes = 0, .logical_bytes = 0, .op = null };
        }
    }.blob;
    for (0..8) |i| try q.push(a, mk(i));
    for (0..5) |i| try testing.expectEqual(@as(u64, i), q.popFront().?.epoch);
    for (8..13) |i| try q.push(a, mk(i)); // head is 5: these wrap past the end of the 8-slot ring
    try testing.expect(q.head != 0);
    try testing.expectEqual(@as(usize, 8), q.len);
    try q.push(a, mk(13)); // full: grow while wrapped linearizes in FIFO order
    try testing.expectEqual(@as(usize, 0), q.head);
    try testing.expectEqual(@as(usize, 9), q.len);
    for (0..9) |i| try testing.expectEqual(@as(u64, 5 + i), q.at(i).epoch);
}

test "kv_disk_writer: a fence over a wrapped ring keeps the survivors in FIFO order" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var w = Writer.init(testing.allocator, testing.io);
    defer w.deinit();
    w.running = true; // no thread: the test pops by hand

    const first = [8][]const u8{ "p0", "p1", "p2", "p3", "p4", "k0", "d1", "k2" };
    for (first, 0..) |n, i| try submitFakeOp(&w, &fake, n, i + 1, 16, .kv);
    try testing.expectEqual(@as(usize, 8), w.queue.len);
    for (0..5) |_| {
        var b = w.queue.popFront().?;
        w.untrackPathLocked(b.path);
        w.pending_bytes -|= b.host_bytes;
        b.op = null;
        w.freeBlob(&b);
    }
    const wrapped = [5][]const u8{ "d3", "k4", "d5", "k6", "d7" };
    for (wrapped, 0..) |n, i| try submitFakeOp(&w, &fake, n, 20 + i, 16, .kv);
    try testing.expect(w.queue.head != 0);
    try testing.expectEqual(@as(usize, 8), w.queue.len);

    // Fence out "d*" blobs on both sides of the wrap point; the survivors keep their FIFO order.
    w.fence("v/e1/d");
    try testing.expectEqual(@as(usize, 4), w.queue.len);
    try testing.expectEqual(@as(usize, 4), w.pending_paths.count());
    const want = [4][]const u8{ "v/e1/k0", "v/e1/k2", "v/e1/k4", "v/e1/k6" };
    for (want, 0..) |wp, i| try testing.expectEqualStrings(wp, w.queue.at(i).path);
    try testing.expectEqual(@as(u64, 4), w.files_dropped);
    w.fence(null);
}

test "kv_disk_writer: a path-tracking allocation failure frees the keys and exact counting resumes once the queue empties" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var failing = testing.FailingAllocator.init(testing.allocator, .{});
    var w = Writer.init(failing.allocator(), testing.io);
    defer w.deinit();
    w.running = true;

    try submitFakeOp(&w, &fake, "one", 1, 16, .kv);
    try testing.expect(w.pending_paths_exact);
    try testing.expectEqual(@as(usize, 1), w.pending_paths.count());

    // The next allocation (tracking the second path) fails: every key is freed now, lookups scan the queue.
    failing.fail_index = failing.alloc_index;
    try submitFakeOp(&w, &fake, "two", 2, 16, .kv);
    try testing.expect(!w.pending_paths_exact);
    try testing.expectEqual(@as(usize, 0), w.pending_paths.count());
    try testing.expect(w.isPending("v/e1/one"));
    try testing.expect(w.isPending("v/e1/two"));
    try testing.expect(!w.isPending("v/e1/three"));

    // While inexact, more submissions are scanned, not counted.
    failing.fail_index = std.math.maxInt(usize);
    try submitFakeOp(&w, &fake, "three", 3, 16, .kv);
    try testing.expect(!w.pending_paths_exact);
    try testing.expect(w.isPending("v/e1/three"));

    // Dequeue (as the writer thread does) until empty: exactness returns.
    for (0..3) |_| {
        var b = w.queue.popFront().?;
        w.untrackPathLocked(b.path);
        w.restoreExactPathsIfIdleLocked();
        w.pending_bytes -|= b.host_bytes;
        b.op = null;
        w.freeBlob(&b);
    }
    try testing.expect(w.pending_paths_exact);
    try submitFakeOp(&w, &fake, "four", 4, 16, .kv);
    try testing.expect(w.pending_paths_exact);
    try testing.expectEqual(@as(usize, 1), w.pending_paths.count());
    try testing.expect(w.isPending("v/e1/four"));
    try testing.expect(!w.isPending("v/e1/one"));

    // A fence that empties the queue also restores exactness after a fresh failure.
    failing.fail_index = failing.alloc_index;
    try submitFakeOp(&w, &fake, "five", 5, 16, .kv);
    try testing.expect(!w.pending_paths_exact);
    try testing.expectEqual(@as(usize, 0), w.pending_paths.count());
    failing.fail_index = std.math.maxInt(usize);
    w.fence(null);
    try testing.expect(w.pending_paths_exact);
    try testing.expect(!w.isPending("v/e1/four"));
}

test "kv_disk_writer: a landed op leaves the pending path counts empty" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var w = Writer.init(testing.allocator, testing.io);
    try w.start();
    defer w.deinit();

    // The same path staged twice: one key, two counts, gone once both land.
    try submitFakeOp(&w, &fake, "meta.json", 1, 16, .meta);
    try submitFakeOp(&w, &fake, "meta.json", 2, 16, .meta);
    w.drain();
    try testing.expect(!w.isPending("v/e1/meta.json"));
    try testing.expectEqual(@as(usize, 0), w.pending_paths.count());
    try testing.expectEqual(@as(usize, 2), fake.published.items.len);
}

test "kv_disk_writer: landed ops count under their kind, a rewrite counts its full bytes again" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var stats: write_stats.Stats = .{};
    var w = Writer.init(testing.allocator, testing.io);
    w.stats = &stats;
    try w.start();
    defer w.deinit();

    const plan = [_]struct { name: []const u8, len: u64, kind: StatKind }{
        .{ .name = "c000000.safetensors", .len = 4000, .kind = .kv },
        .{ .name = "s0000128.safetensors", .len = 300, .kind = .ssm },
        .{ .name = "qsa.safetensors", .len = 200, .kind = .qsa },
        .{ .name = "qsa.safetensors", .len = 260, .kind = .qsa },
        .{ .name = "spec.safetensors", .len = 90, .kind = .spec },
        .{ .name = "r0000128.safetensors", .len = 70, .kind = .ring },
        .{ .name = "meta.json", .len = 11, .kind = .meta },
    };
    for (plan, 1..) |p, t| try submitFakeOp(&w, &fake, p.name, t, p.len, p.kind);
    w.drain();
    const s = stats.snapshot();
    try testing.expectEqual(@as(u64, 4000), s.written[@backingInt(StatKind.kv)]);
    try testing.expectEqual(@as(u64, 300), s.written[@backingInt(StatKind.ssm)]);
    try testing.expectEqual(@as(u64, 460), s.written[@backingInt(StatKind.qsa)]);
    try testing.expectEqual(@as(u64, 90), s.written[@backingInt(StatKind.spec)]);
    try testing.expectEqual(@as(u64, 70), s.written[@backingInt(StatKind.ring)]);
    try testing.expectEqual(@as(u64, 11), s.written[@backingInt(StatKind.meta)]);
    try testing.expectEqual(@as(u64, 0), s.failed);
    try testing.expectEqual(w.bytes_written, s.totalStored());
}

test "kv_disk_writer: a failed, dropped or fenced op lands in failed, never in written" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var stats: write_stats.Stats = .{};
    var w = Writer.init(testing.allocator, testing.io);
    w.stats = &stats;

    try submitFakeOp(&w, &fake, "c000000.safetensors", 1, 50, .kv);
    try testing.expectEqual(@as(u64, 50), stats.snapshot().failed);

    try w.start();
    defer w.deinit();
    w.injectFailure("c000001", .write);
    try submitFakeOp(&w, &fake, "c000001.safetensors", 2, 1000, .kv);
    w.drain();
    w.injectFailure("c000002", .submit);
    try submitFakeOp(&w, &fake, "c000002.safetensors", 3, 700, .kv);
    w.injectFailure(null, .write);

    w.setPaused(true);
    try submitFakeOp(&w, &fake, "r0000128.safetensors", 4, 400, .ring);
    w.fence("v/e1/");
    w.setPaused(false);
    w.drain();

    const s = stats.snapshot();
    try testing.expectEqual(@as(u64, 50 + 1000 + 700 + 400), s.failed);
    try testing.expectEqual(@as(u64, 0), s.totalWritten());
}

test "kv_disk_writer op: visible only once published, in FIFO order" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var w = Writer.init(testing.allocator, testing.io);
    try w.start();
    defer w.deinit();

    w.setPaused(true);
    try submitFakeOp(&w, &fake, "c000000", 1, 4096, .kv);
    try submitFakeOp(&w, &fake, "mid.bin", 2, 64, .meta);
    try submitFakeOp(&w, &fake, "c000001", 3, 4096, .kv);

    try testing.expect(!fake.isVisible(1) and !fake.isVisible(3));
    try testing.expect(w.isPending("v/e1/c000000") and w.isPending("v/e1/c000001"));
    try testing.expect(w.pendingPrefix("v/e1/"));
    var staged: std.ArrayList([]const u8) = .empty;
    defer {
        for (staged.items) |p| testing.allocator.free(p);
        staged.deinit(testing.allocator);
    }
    try w.stagedPaths(&staged, testing.allocator);
    try testing.expectEqual(@as(usize, 3), staged.items.len);
    try testing.expectEqualStrings("v/e1/c000000", staged.items[0]);
    try testing.expectEqualStrings("v/e1/c000001", staged.items[2]);

    w.setPaused(false);
    w.drainPrefix("v/e1/");
    try testing.expectEqualSlices(u64, &.{ 1, 2, 3 }, fake.published.items);
    try testing.expect(!w.isPending("v/e1/c000000") and !w.pendingPrefix("v/e1/"));
    w.drain();
    try testing.expectEqual(@as(u64, 3), w.filesWritten());
}

test "kv_disk_writer op: a fenced op never becomes visible and its ticket is released" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var w = Writer.init(testing.allocator, testing.io);
    var stats: write_stats.Stats = .{};
    w.stats = &stats;
    try w.start();
    defer w.deinit();

    w.setPaused(true);
    try submitFakeOp(&w, &fake, "c000000", 1, 4096, .kv);
    w.submitOp(try std.fmt.allocPrint(testing.allocator, "v/e2/c000000", .{}), fake.sink(), .{ .ticket = 2, .host_bytes = 512, .logical_bytes = 512 }, .kv);
    w.fence("v/e1/");
    w.setPaused(false);
    w.drain();

    try testing.expectEqualSlices(u64, &.{2}, fake.published.items);
    try testing.expectEqualSlices(u64, &.{1}, fake.aborted.items);
    try testing.expectEqual(@as(u64, 4096), stats.snapshot().failed);
    try testing.expectEqual(@as(u64, 1), w.files_dropped);

    // A whole-writer fence also discards what an older epoch staged.
    w.setPaused(true);
    try submitFakeOp(&w, &fake, "c000001", 3, 100, .kv);
    w.fence(null);
    w.setPaused(false);
    w.drain();
    try testing.expect(!fake.isVisible(3));
    try testing.expectEqualSlices(u64, &.{ 1, 3 }, fake.aborted.items);
}

test "kv_disk_writer op: injected failures report errors and release the ticket" {
    inline for (.{ FailAt.write, FailAt.submit }) |at| {
        var fake = FakeSink.init(testing.io);
        defer fake.deinit();
        var stats: write_stats.Stats = .{};
        var w = Writer.init(testing.allocator, testing.io);
        w.stats = &stats;
        try w.start();
        defer w.deinit();
        w.injectFailure("bad", at);
        const names = [_][]const u8{ "c000000", "bad000", "c000002" };
        for (names, 1..) |n, t| try submitFakeOp(&w, &fake, n, t, 700, .kv);
        w.drain();
        const fails = w.takeFailures();
        defer {
            for (fails) |f| testing.allocator.free(f.path);
            testing.allocator.free(fails);
        }
        try testing.expectEqual(@as(usize, 1), fails.len);
        try testing.expectEqualStrings("bad000", std.fs.path.basename(fails[0].path));
        try testing.expectEqual(@as(u64, 1), w.writeErrorCount());
        try testing.expectEqual(@as(u64, 1), w.files_dropped);
        try testing.expectEqual(@as(u64, 2), w.filesWritten());
        try testing.expectEqual(@as(u64, 700), stats.snapshot().failed);
        try testing.expect(!fake.isVisible(2));
        try testing.expect(fake.isVisible(1) and fake.isVisible(3));
    }
}

test "kv_disk_writer op: a sink error in either step drops the op, releases the ticket and counts a failure" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    fake.fail_append = 1;
    fake.fail_journal = 2;
    var stats: write_stats.Stats = .{};
    var w = Writer.init(testing.allocator, testing.io);
    w.stats = &stats;
    try w.start();
    defer w.deinit();
    try submitFakeOp(&w, &fake, "c000000", 1, 300, .kv);
    try submitFakeOp(&w, &fake, "c000001", 2, 200, .kv);
    try submitFakeOp(&w, &fake, "c000002", 3, 100, .kv);
    w.drain();

    try testing.expectEqualSlices(u64, &.{3}, fake.published.items);
    try testing.expectEqualSlices(u64, &.{ 1, 2 }, fake.aborted.items);
    try testing.expectEqual(@as(u64, 2), w.writeErrorCount());
    try testing.expectEqual(@as(u64, 500), stats.snapshot().failed);
    const fails = w.takeFailures();
    defer {
        for (fails) |f| testing.allocator.free(f.path);
        testing.allocator.free(fails);
    }
    try testing.expectEqualStrings("InjectedAppend", fails[0].errName());
    try testing.expectEqualStrings("InjectedJournal", fails[1].errName());
}

test "kv_disk_writer op: the permit bounds the host bytes staged ops hold" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    fake.land_ns = 200_000;
    var w = Writer.init(testing.allocator, testing.io);
    w.permit_bytes = 64 * 1024;
    try w.start();
    defer w.deinit();
    for (0..12) |i| {
        try submitFakeOp(&w, &fake, "p", i + 1, 16 * 1024, .kv);
        try testing.expect(w.pendingBytes() <= w.permit_bytes + 16 * 1024);
    }
    w.drain();
    try testing.expectEqual(@as(usize, 12), fake.published.items.len);

    w.setPaused(true);
    for (0..4) |i| try submitFakeOp(&w, &fake, "q", 13 + i, 16 * 1024, .kv);
    const Waiter = struct {
        fn run(wr: *Writer, got: *std.atomic.Value(bool)) void {
            wr.waitForRoom(16 * 1024);
            got.store(true, .release);
        }
    };
    var got = std.atomic.Value(bool).init(false);
    {
        const t = try std.Thread.spawn(.{}, Waiter.run, .{ &w, &got });
        defer {
            w.setPaused(false);
            t.join();
        }
        var waiting: @import("test_wait.zig").Bounded = .{ .what = "the waiter to block on the permit" };
        while (w.room_waiting_for_test.load(.acquire) == 0) try waiting.tick();
        try testing.expect(!got.load(.acquire));
    }
    try testing.expect(got.load(.acquire));
}

test "kv_disk_writer op: a ticket's landed bytes equal the pack and journal growth it caused, counted as stored" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    fake.blocks[1] = 5000;
    fake.blocks[2] = 0;
    fake.blocks[3] = 777;
    var stats: write_stats.Stats = .{};
    var w = Writer.init(testing.allocator, testing.io);
    w.stats = &stats;
    w.record_landings = true;
    try w.start();
    defer w.deinit();
    try submitFakeOp(&w, &fake, "qsa.safetensors", 1, 9000, .qsa);
    try submitFakeOp(&w, &fake, "qsa.safetensors", 2, 9000, .qsa);
    try submitFakeOp(&w, &fake, "s0000128", 3, 2000, .ssm);
    w.drain();

    try testing.expectEqual(@as(?u64, 5100), w.takeLanding(1));
    try testing.expectEqual(@as(?u64, 100), w.takeLanding(2));
    try testing.expectEqual(@as(?u64, 877), w.takeLanding(3));
    try testing.expectEqual(@as(?u64, null), w.takeLanding(3));
    const s = stats.snapshot();
    try testing.expectEqual(@as(u64, 5200), s.stored[@backingInt(StatKind.qsa)]);
    try testing.expectEqual(@as(u64, 877), s.stored[@backingInt(StatKind.ssm)]);
    try testing.expectEqual(fake.pack_bytes + fake.journal_bytes, s.totalStored());
    try testing.expectEqual(w.bytes_written, s.totalStored());
    try testing.expectEqual(@as(u64, 18000), s.written[@backingInt(StatKind.qsa)]);
    try testing.expectEqual(@as(u64, 2000), s.written[@backingInt(StatKind.ssm)]);
}

test "kv_disk_writer op: a file staged in parts appends each part, publishes at the last, and a dropped part drops the rest" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    fake.blocks[1] = 300;
    var stats: write_stats.Stats = .{};
    var w = Writer.init(testing.allocator, testing.io);
    w.stats = &stats;
    w.record_landings = true;
    try w.start();
    defer w.deinit();
    for ([_]Part{ .first, .middle, .last }) |part| {
        w.submitOpPart(try opPath("s0000128"), fake.sink(), .{ .ticket = 1, .host_bytes = 64, .logical_bytes = 64 }, part, .ssm);
    }
    w.drain();
    try testing.expectEqualSlices(u64, &.{1}, fake.published.items);
    try testing.expectEqual(@as(usize, 0), fake.aborted.items.len);
    try testing.expectEqual(@as(?u64, 3 * 300 + 100), w.takeLanding(1));
    try testing.expectEqual(@as(u64, 3 * 300 + 100), stats.snapshot().stored[@backingInt(StatKind.ssm)]);
    try testing.expectEqual(@as(u64, 3 * 64), stats.snapshot().written[@backingInt(StatKind.ssm)]);

    fake.fail_append = 2;
    for ([_]Part{ .first, .middle, .last }) |part| {
        w.submitOpPart(try opPath("s0000256"), fake.sink(), .{ .ticket = 2, .host_bytes = 64, .logical_bytes = 64 }, part, .ssm);
    }
    w.drain();
    try testing.expect(!fake.isVisible(2));
    try testing.expect(std.mem.indexOfScalar(u64, fake.aborted.items, 2) != null);
    try testing.expectEqual(@as(u64, 3 * 64), stats.snapshot().failed);
    try testing.expectEqual(@as(u64, 3 * 64), stats.snapshot().written[@backingInt(StatKind.ssm)]);
}

test "kv_disk_writer op: a fence waits out only the op in flight on its own path" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var w = Writer.init(testing.allocator, testing.io);
    try w.start();
    defer w.deinit();

    // The op is held in flight until the test lets it go; a fence that wrongly waits on it is freed by the watchdog
    // after 2 s, and the op then lands, so the checks below fail instead of hanging.
    fake.hold.store(true, .release);
    w.submitOp(try opPath("c000000"), fake.sink(), .{ .ticket = 1, .host_bytes = 4096, .logical_bytes = 4096 }, .kv);
    while (!fake.filling.load(.acquire)) std.Io.sleep(testing.io, .fromMilliseconds(1), .real) catch {};
    const watchdog = try std.Thread.spawn(.{}, struct {
        fn run(f: *FakeSink) void {
            var waited: u32 = 0;
            while (f.hold.load(.acquire) and waited < 2000) : (waited += 1) std.Io.sleep(f.io, .fromMilliseconds(1), .real) catch {};
            f.hold.store(false, .release);
        }
    }.run, .{&fake});
    w.fence("v/e2/");
    const pending = w.isPending("v/e1/c000000");
    const visible = fake.isVisible(1);
    fake.hold.store(false, .release);
    watchdog.join();
    try testing.expect(pending);
    try testing.expect(!visible);
    w.fence("v/e1/c000000");
    try testing.expect(fake.isVisible(1));
    try testing.expect(!w.isPending("v/e1/c000000"));
}

test "kv_disk_writer op: landNow lands on the caller, serialized with the writer thread" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    fake.land_ns = 100_000;
    // A queued op fills its blocks outside the lock, and a caller's op lands in that window.
    fake.fill_ns = 2_000_000;
    var stats: write_stats.Stats = .{};
    var w = Writer.init(testing.allocator, testing.io);
    w.stats = &stats;
    w.record_landings = true;

    // No thread needed: a synchronous op lands before the call returns.
    const n = try w.landNow(fake.sink(), 1, .meta);
    try testing.expectEqual(@as(u64, 1100), n);
    try testing.expect(fake.isVisible(1));
    try testing.expectEqual(@as(?u64, 1100), w.takeLanding(1));
    try testing.expectEqual(@as(u64, 1100), stats.snapshot().stored[@backingInt(StatKind.meta)]);
    try testing.expectEqual(@as(u64, 0), stats.snapshot().totalWritten());

    try w.start();
    defer w.deinit();
    for (0..8) |i| try submitFakeOp(&w, &fake, "c", 2 + i, 64, .kv);
    while (!fake.filling.load(.acquire)) std.atomic.spinLoopHint();
    for (0..4) |i| _ = try w.landNow(fake.sink(), 10 + i, .meta);
    w.drain();
    try testing.expect(!fake.overlapped.load(.acquire));
    try testing.expectEqual(@as(usize, 13), fake.published.items.len);
}

test "kv_disk_writer op: deinit lands what a started writer holds and releases what a stopped one drops" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var w = Writer.init(testing.allocator, testing.io);
    try w.start();
    w.setPaused(true);
    try submitFakeOp(&w, &fake, "c", 1, 64, .kv);
    w.deinit();
    try testing.expectEqualSlices(u64, &.{1}, fake.published.items);
    try testing.expectEqual(@as(usize, 0), fake.aborted.items.len);
    // A writer that never started drops it.
    var idle = Writer.init(testing.allocator, testing.io);
    defer idle.deinit();
    try submitFakeOp(&idle, &fake, "c", 2, 64, .kv);
    try testing.expectEqualSlices(u64, &.{2}, fake.aborted.items);
}

test "kv_disk_writer: the crash seam counts the ops a tier lands" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var w = Writer.init(testing.allocator, testing.io);
    defer w.deinit();
    const before = landings.load(.monotonic);
    try w.start();
    try submitFakeOp(&w, &fake, "c000000.safetensors", 1, 64, .kv);
    try submitFakeOp(&w, &fake, "c000001.safetensors", 2, 64, .kv);
    w.drain();
    try testing.expectEqual(before + 2, landings.load(.monotonic));
}

test "parseCrashAfter: a positive count arms the seam, anything else leaves it off" {
    try testing.expectEqual(@as(?u64, null), parseCrashAfter(null));
    try testing.expectEqual(@as(?u64, null), parseCrashAfter(""));
    try testing.expectEqual(@as(?u64, null), parseCrashAfter("0"));
    try testing.expectEqual(@as(?u64, null), parseCrashAfter("x3"));
    try testing.expectEqual(@as(?u64, 17), parseCrashAfter("17"));
}

test "kv_disk_writer op: drain and fence wait for zero-host-byte ops in flight" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var w = Writer.init(testing.allocator, testing.io);
    try w.start();
    defer w.deinit();
    defer fake.hold.store(false, .release);

    // 1) drain() must wait for a 0-host-byte op currently in flight.
    fake.hold.store(true, .release);
    w.submitOp(try opPath("zero0"), fake.sink(), .{ .ticket = 1, .host_bytes = 0, .logical_bytes = 0 }, .meta);
    {
        var waiting: @import("test_wait.zig").Bounded = .{ .what = "zero-byte op 1 to enter fillBlocks" };
        while (!fake.filling.load(.acquire)) try waiting.tick();
    }
    var drained = std.atomic.Value(bool).init(false);
    const drainer = try std.Thread.spawn(.{}, struct {
        fn run(wr: *Writer, flag: *std.atomic.Value(bool)) void {
            wr.drain();
            flag.store(true, .release);
        }
    }.run, .{ &w, &drained });
    std.Io.sleep(testing.io, .fromMilliseconds(10), .real) catch {};
    const escaped_drain = drained.load(.acquire);
    fake.hold.store(false, .release);
    drainer.join();
    try testing.expect(!escaped_drain);
    try testing.expect(fake.isVisible(1));

    // 2) fence() on the same prefix must also wait for a 0-host-byte op in flight.
    fake.hold.store(true, .release);
    w.submitOp(try opPath("zero1"), fake.sink(), .{ .ticket = 2, .host_bytes = 0, .logical_bytes = 0 }, .meta);
    {
        var waiting: @import("test_wait.zig").Bounded = .{ .what = "zero-byte op 2 to enter fillBlocks" };
        while (!fake.filling.load(.acquire)) try waiting.tick();
    }
    var fenced = std.atomic.Value(bool).init(false);
    const fencer = try std.Thread.spawn(.{}, struct {
        fn run(wr: *Writer, flag: *std.atomic.Value(bool)) void {
            wr.fence("v/e1/");
            flag.store(true, .release);
        }
    }.run, .{ &w, &fenced });
    std.Io.sleep(testing.io, .fromMilliseconds(10), .real) catch {};
    const escaped_fence = fenced.load(.acquire);
    fake.hold.store(false, .release);
    fencer.join();
    try testing.expect(!escaped_fence);
    try testing.expect(fake.isVisible(2));
}

test "kv_disk_writer op: a submit-failed middle part prevents .first and .last of the same ticket from publishing" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var w = Writer.init(testing.allocator, testing.io);
    try w.start();
    defer w.deinit();

    w.setPaused(true);
    w.submitOpPart(try opPath("big.safetensors"), fake.sink(), .{ .ticket = 7, .host_bytes = 64, .logical_bytes = 64 }, .first, .ssm);
    w.injectFailure("big.safetensors", .submit);
    w.submitOpPart(try opPath("big.safetensors"), fake.sink(), .{ .ticket = 7, .host_bytes = 64, .logical_bytes = 64 }, .middle, .ssm);
    w.injectFailure(null, .submit);
    w.submitOpPart(try opPath("big.safetensors"), fake.sink(), .{ .ticket = 7, .host_bytes = 64, .logical_bytes = 64 }, .last, .ssm);
    w.setPaused(false);
    w.drain();

    try testing.expect(!fake.isVisible(7));
    try testing.expect(std.mem.indexOfScalar(u64, fake.aborted.items, 7) != null);
}

test "kv_disk_writer: overPermitLocked saturates large n and waitForRoom exits when deinit stops the writer" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var w = Writer.init(testing.allocator, testing.io);
    w.permit_bytes = 1024;
    try w.start();
    defer w.deinit();

    w.setPaused(true);
    try submitFakeOp(&w, &fake, "hold", 1, 1024, .kv);
    // Must not overflow u64 in overPermitLocked.
    w.mutex.lockUncancelable(testing.io);
    const over = w.overPermitLocked(std.math.maxInt(usize));
    w.mutex.unlock(testing.io);
    try testing.expect(over);

    // A thread waiting on room must wake and exit when deinit stops the writer.
    var exited = std.atomic.Value(bool).init(false);
    const waiter = try std.Thread.spawn(.{}, struct {
        fn run(wr: *Writer, done: *std.atomic.Value(bool)) void {
            wr.waitForRoom(1024);
            done.store(true, .release);
        }
    }.run, .{ &w, &exited });
    var waiter_joined = false;
    defer if (!waiter_joined) {
        w.deinit();
        waiter.join();
    };
    {
        var waiting: @import("test_wait.zig").Bounded = .{ .what = "waitForRoom to block" };
        while (w.room_waiting_for_test.load(.acquire) == 0) try waiting.tick();
    }
    w.deinit();
    waiter.join();
    waiter_joined = true;
    try testing.expect(exited.load(.acquire));
}

test "kv_disk_writer op: fencing a multi-part file while its first part fills waits before aborting the ticket" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var w = Writer.init(testing.allocator, testing.io);
    try w.start();
    defer w.deinit();
    defer fake.hold.store(false, .release);

    // Hold part 1 in fillBlocks while part 2 is still queued for the same ticket.
    fake.hold.store(true, .release);
    w.submitOpPart(try opPath("c000000"), fake.sink(), .{ .ticket = 1, .host_bytes = 64, .logical_bytes = 64 }, .first, .kv);
    w.submitOpPart(try opPath("c000000"), fake.sink(), .{ .ticket = 1, .host_bytes = 64, .logical_bytes = 64 }, .last, .kv);
    var filling: @import("test_wait.zig").Bounded = .{ .what = "part 1 to enter fillBlocks" };
    while (!fake.filling.load(.acquire)) try filling.tick();

    const Releaser = struct {
        fn run(f: *FakeSink) void {
            std.Io.sleep(f.io, .fromMilliseconds(10), .real) catch {};
            f.hold.store(false, .release);
        }
    };
    const rel = try std.Thread.spawn(.{}, Releaser.run, .{&fake});
    w.fence("v/e1/");
    rel.join();

    try testing.expect(!fake.aborted_while_filling.load(.acquire));
    try testing.expectEqual(@as(u64, 0), w.writeErrorCount());
    const fails = w.takeFailures();
    defer {
        for (fails) |f| testing.allocator.free(f.path);
        testing.allocator.free(fails);
    }
    try testing.expectEqual(@as(usize, 0), fails.len);
    try testing.expectEqual(@as(usize, 0), fake.published.items.len);
    try testing.expectEqualSlices(u64, &.{1}, fake.aborted.items);
}

test "kv_disk_writer op: stopping the writer wakes a producer parked on the permit and drops its op" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var w = Writer.init(testing.allocator, testing.io);
    defer w.deinit();
    w.permit_bytes = 64;
    w.running = true;
    // Queue one blob filling the permit with no writer thread draining it.
    try submitFakeOp(&w, &fake, "c000000", 1, 64, .kv);

    var done_flag = std.atomic.Value(bool).init(false);
    const Producer = struct {
        fn run(wr: *Writer, f: *FakeSink, flag: *std.atomic.Value(bool)) void {
            wr.submitOp(opPath("c000001") catch unreachable, f.sink(), .{ .ticket = 2, .host_bytes = 64, .logical_bytes = 64 }, .kv);
            flag.store(true, .release);
        }
    };
    const prod = try std.Thread.spawn(.{}, Producer.run, .{ &w, &fake, &done_flag });
    var prod_joined = false;
    defer if (!prod_joined) {
        w.fence(null);
        w.mutex.lockUncancelable(testing.io);
        w.running = false;
        w.done.broadcast(testing.io);
        w.mutex.unlock(testing.io);
        prod.join();
    };
    var parked: @import("test_wait.zig").Bounded = .{ .what = "producer to park on the permit" };
    while (w.room_waiting_for_test.load(.acquire) == 0) try parked.tick();

    // Signal stop while the queue still holds ticket 1 (over permit).
    w.mutex.lockUncancelable(testing.io);
    w.running = false;
    w.done.broadcast(testing.io);
    w.mutex.unlock(testing.io);

    var woke: @import("test_wait.zig").Bounded = .{ .what = "producer to wake after stop", .limit_ms = 500 };
    while (!done_flag.load(.acquire)) try woke.tick();
    prod.join();
    prod_joined = true;
    try testing.expectEqualSlices(u64, &.{2}, fake.aborted.items);
    w.deinit();
    try testing.expectEqualSlices(u64, &.{ 2, 1 }, fake.aborted.items);
}

test "kv_disk_writer op: a submit-failed middle part while .first is in flight defers abort past fillBlocks" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var w = Writer.init(testing.allocator, testing.io);
    try w.start();
    defer w.deinit();
    defer fake.hold.store(false, .release);

    fake.hold.store(true, .release);
    w.submitOpPart(try opPath("big.safetensors"), fake.sink(), .{ .ticket = 9, .host_bytes = 64, .logical_bytes = 64 }, .first, .ssm);
    var filling: @import("test_wait.zig").Bounded = .{ .what = "part 1 of ticket 9 to enter fillBlocks" };
    while (!fake.filling.load(.acquire)) try filling.tick();

    // While .first is in fillBlocks, .middle fails submit and .last is queued: abort must wait for .first.
    w.injectFailure("big.safetensors", .submit);
    w.submitOpPart(try opPath("big.safetensors"), fake.sink(), .{ .ticket = 9, .host_bytes = 64, .logical_bytes = 64 }, .middle, .ssm);
    w.injectFailure(null, .submit);
    w.submitOpPart(try opPath("big.safetensors"), fake.sink(), .{ .ticket = 9, .host_bytes = 64, .logical_bytes = 64 }, .last, .ssm);

    fake.hold.store(false, .release);
    w.drain();

    try testing.expect(!fake.aborted_while_filling.load(.acquire));
    try testing.expect(!fake.isVisible(9));
    // Only the injected submit failure should be recorded — no spurious UnknownTicket write failure.
    const fails = w.takeFailures();
    defer {
        for (fails) |f| testing.allocator.free(f.path);
        testing.allocator.free(fails);
    }
    try testing.expectEqual(@as(usize, 1), fails.len);
    try testing.expectEqualStrings("InjectedSubmitFailure", fails[0].errName());
    try testing.expectEqualSlices(u64, &.{9}, fake.aborted.items);
}

test "kv_disk_writer: multi-part abort-once, broken_tickets cleanup, fenceTicket, and inflight abort accounting" {
    // 1) Submit-failed .last drops earlier queued parts, aborts once, and does not leak broken_tickets.
    {
        var fake = FakeSink.init(testing.io);
        defer fake.deinit();
        var stats: write_stats.Stats = .{};
        var w = Writer.init(testing.allocator, testing.io);
        w.stats = &stats;
        try w.start();
        defer w.deinit();

        w.setPaused(true);
        w.submitOpPart(try opPath("part.safetensors"), fake.sink(), .{ .ticket = 11, .host_bytes = 64, .logical_bytes = 64 }, .first, .ssm);
        w.injectFailure("part.safetensors", .submit);
        w.submitOpPart(try opPath("part.safetensors"), fake.sink(), .{ .ticket = 11, .host_bytes = 64, .logical_bytes = 64 }, .last, .ssm);
        w.injectFailure(null, .submit);
        w.setPaused(false);
        w.drain();

        try testing.expectEqualSlices(u64, &.{11}, fake.aborted.items);
        try testing.expect(!w.isBrokenTicketLocked(11));
        try testing.expectEqual(@as(u64, 128), stats.snapshot().failed);
        try testing.expectEqual(@as(u64, 0), stats.snapshot().totalWritten());
    }

    // 2) Interleaved fenced multi-part tickets abort exactly once each.
    {
        var fake = FakeSink.init(testing.io);
        defer fake.deinit();
        var w = Writer.init(testing.allocator, testing.io);
        try w.start();
        defer w.deinit();

        w.setPaused(true);
        w.submitOpPart(try opPath("a.safetensors"), fake.sink(), .{ .ticket = 1, .host_bytes = 32, .logical_bytes = 32 }, .first, .kv);
        w.submitOpPart(try opPath("b.safetensors"), fake.sink(), .{ .ticket = 2, .host_bytes = 32, .logical_bytes = 32 }, .first, .kv);
        w.submitOpPart(try opPath("a.safetensors"), fake.sink(), .{ .ticket = 1, .host_bytes = 32, .logical_bytes = 32 }, .last, .kv);
        w.submitOpPart(try opPath("b.safetensors"), fake.sink(), .{ .ticket = 2, .host_bytes = 32, .logical_bytes = 32 }, .last, .kv);
        w.fence("v/e1/");
        w.setPaused(false);
        w.drain();

        try testing.expectEqualSlices(u64, &.{ 1, 2 }, fake.aborted.items);
        try testing.expect(!w.isBrokenTicketLocked(1));
        try testing.expect(!w.isBrokenTicketLocked(2));
    }

    // 3) Fencing while .first is in flight counts .first as dropped/failed (never written) and does not leak broken_tickets.
    {
        var fake = FakeSink.init(testing.io);
        defer fake.deinit();
        var stats: write_stats.Stats = .{};
        var w = Writer.init(testing.allocator, testing.io);
        w.stats = &stats;
        try w.start();
        defer w.deinit();
        defer fake.hold.store(false, .release);

        fake.hold.store(true, .release);
        w.submitOpPart(try opPath("c000000"), fake.sink(), .{ .ticket = 5, .host_bytes = 64, .logical_bytes = 64 }, .first, .kv);
        w.submitOpPart(try opPath("c000000"), fake.sink(), .{ .ticket = 5, .host_bytes = 64, .logical_bytes = 64 }, .last, .kv);
        var filling: @import("test_wait.zig").Bounded = .{ .what = "part 1 of ticket 5 to enter fillBlocks" };
        while (!fake.filling.load(.acquire)) try filling.tick();

        const Releaser = struct {
            fn run(f: *FakeSink) void {
                std.Io.sleep(f.io, .fromMilliseconds(10), .real) catch {};
                f.hold.store(false, .release);
            }
        };
        const rel = try std.Thread.spawn(.{}, Releaser.run, .{&fake});
        w.fence("v/e1/");
        rel.join();

        try testing.expectEqualSlices(u64, &.{5}, fake.aborted.items);
        try testing.expect(!w.isBrokenTicketLocked(5));
        try testing.expectEqual(@as(u64, 0), stats.snapshot().totalWritten());
        try testing.expectEqual(@as(u64, 128), stats.snapshot().failed);
        try testing.expectEqual(@as(u64, 0), w.bytes_written);
    }

    // 4) fenceTicket aborts an in-flight partial ticket once and clears broken_tickets; landings off by default.
    {
        var fake = FakeSink.init(testing.io);
        defer fake.deinit();
        var w = Writer.init(testing.allocator, testing.io);
        try w.start();
        defer w.deinit();
        defer fake.hold.store(false, .release);

        // Landings list stays empty when record_landings == false (default).
        try submitFakeOp(&w, &fake, "c000001", 3, 64, .kv);
        w.drain();
        try testing.expectEqual(@as(?u64, null), w.takeLanding(3));

        fake.hold.store(true, .release);
        w.submitOpPart(try opPath("c000002"), fake.sink(), .{ .ticket = 4, .host_bytes = 64, .logical_bytes = 64 }, .first, .kv);
        var filling: @import("test_wait.zig").Bounded = .{ .what = "part 1 of ticket 4 to enter fillBlocks" };
        while (!fake.filling.load(.acquire)) try filling.tick();

        const Releaser = struct {
            fn run(f: *FakeSink) void {
                std.Io.sleep(f.io, .fromMilliseconds(10), .real) catch {};
                f.hold.store(false, .release);
            }
        };
        const rel = try std.Thread.spawn(.{}, Releaser.run, .{&fake});
        try testing.expect(w.fenceTicket(4));
        rel.join();

        try testing.expectEqualSlices(u64, &.{4}, fake.aborted.items);
        try testing.expect(!w.isBrokenTicketLocked(4));
        // A ticket the writer never saw returns false so the caller knows to abort it in the VFS.
        try testing.expect(!w.fenceTicket(99));
    }
}

test "kv_disk_writer: recordLandingLocked allocation failure increments landing_record_failures without losing stored stats" {
    var fake = FakeSink.init(testing.io);
    defer fake.deinit();
    var stats: write_stats.Stats = .{};
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    var w = Writer.init(failing.allocator(), testing.io);
    defer w.deinit();
    w.stats = &stats;
    w.record_landings = true;

    const n1 = try w.landNow(fake.sink(), 1, .meta);
    try testing.expectEqual(@as(u64, 1100), n1);
    try testing.expectEqual(@as(u64, 1100), stats.snapshot().totalStored());
    try testing.expectEqual(@as(?u64, null), w.takeLanding(1));
    try testing.expectEqual(@as(u64, 1), w.landingRecordFailures());

    const n2 = try w.landNow(fake.sink(), 2, .kv);
    try testing.expectEqual(@as(u64, 1100), n2);
    try testing.expectEqual(@as(u64, 2200), stats.snapshot().totalStored());
    try testing.expectEqual(@as(u64, 2), w.landingRecordFailures());
}

test "kv_disk_writer: fenceTicket racing in-flight .last part preserves publish-xor-abort contract" {
    const a = testing.allocator;
    const io = testing.io;

    const SinkState = struct {
        writer: *Writer,
        io: std.Io,
        in_fill: std.atomic.Value(bool) = .init(false),
        publish_count: std.atomic.Value(u32) = .init(0),
        abort_count: std.atomic.Value(u32) = .init(0),
        part_calls: std.atomic.Value(u32) = .init(0),

        fn hashBlocks(_: *anyopaque, _: u64) err_name.Result(void) {
            return .of({});
        }
        fn appendBlocks(_: *anyopaque, _: u64) err_name.Result(u64) {
            return .of(64);
        }
        fn fillBlocks(raw: *anyopaque, ticket: u64) err_name.Result(void) {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const call_n = self.part_calls.fetchAdd(1, .acq_rel);
            if (call_n == 1) {
                self.in_fill.store(true, .release);
                var wait: @import("test_wait.zig").Bounded = .{ .what = "fenceTicket to arm abort_inflight_ticket" };
                while (true) {
                    self.writer.mutex.lockUncancelable(self.io);
                    const armed = self.writer.abort_inflight_ticket == ticket;
                    self.writer.mutex.unlock(self.io);
                    if (armed) break;
                    wait.tick() catch |e| return .fail(e);
                }
            }
            return .of({});
        }
        fn journalRecord(_: *anyopaque, _: u64) err_name.Result(u64) {
            return .of(32);
        }
        fn publish(raw: *anyopaque, _: u64) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            _ = self.publish_count.fetchAdd(1, .acq_rel);
        }
        fn abort(raw: *anyopaque, _: u64) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            _ = self.abort_count.fetchAdd(1, .acq_rel);
        }
    };

    var stats: write_stats.Stats = .{};
    var writer = Writer.init(a, io);
    writer.stats = &stats;
    writer.record_landings = true;
    defer writer.deinit();
    try writer.start();

    var state: SinkState = .{ .writer = &writer, .io = io };
    const sink: OpSink = .{
        .ctx = &state,
        .hashBlocks = SinkState.hashBlocks,
        .appendBlocks = SinkState.appendBlocks,
        .fillBlocks = SinkState.fillBlocks,
        .journalRecord = SinkState.journalRecord,
        .publish = SinkState.publish,
        .abort = SinkState.abort,
    };

    const ticket: u64 = 77;
    writer.submitOpPart(try a.dupe(u8, "/cache/e1/c000000.safetensors"), sink, .{ .ticket = ticket, .host_bytes = 128, .logical_bytes = 128 }, .first, .kv);
    writer.submitOpPart(try a.dupe(u8, "/cache/e1/c000000.safetensors"), sink, .{ .ticket = ticket, .host_bytes = 128, .logical_bytes = 128 }, .last, .kv);

    var wait: @import("test_wait.zig").Bounded = .{ .what = ".last part to enter fillBlocks" };
    while (!state.in_fill.load(.acquire)) try wait.tick();

    const fenced_aborted = writer.fenceTicket(ticket);
    writer.drain();

    const pub_n = state.publish_count.load(.acquire);
    const ab_n = state.abort_count.load(.acquire);
    try testing.expectEqual(@as(u32, 1), pub_n);
    try testing.expectEqual(@as(u32, 0), ab_n);
    try testing.expect(!fenced_aborted);
    try testing.expectEqual(@as(u64, 1), writer.filesWritten());
    try testing.expectEqual(@as(u64, 0), writer.files_dropped);
}

test "kv_disk_writer: lazy eviction-time staged write survives immediate caller buffer free and shutdown drain lands bit-exact" {
    const a = testing.allocator;
    const io = testing.io;
    const prefix_store = @import("prefix/store.zig");

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [512]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    const vfs = try prefix_store.Store.open(a, io, root, .{});
    defer vfs.close();

    var stats: write_stats.Stats = .{};
    var writer = Writer.init(a, io);
    writer.stats = &stats;
    defer writer.deinit();
    try writer.start();

    // Pause the background writer so staged eviction writes remain queued AFTER the caller
    // destroys its RAM entry buffers — catching any dangling pointer / UAF immediately.
    writer.setPaused(true);

    const sink: OpSink = .{
        .ctx = vfs,
        .hashBlocks = prefix_store.Store.opHashBlocks,
        .appendBlocks = prefix_store.Store.opAppendBlocks,
        .fillBlocks = prefix_store.Store.opFillBlocks,
        .journalRecord = prefix_store.Store.opJournalRecord,
        .publish = prefix_store.Store.opPublish,
        .abort = prefix_store.Store.opAbort,
    };

    // Simulate staging two evicted/shutdown entries and IMMEDIATELY poisoning + freeing the caller's RAM buffers.
    try vfs.mkdirp("e1");
    try vfs.mkdirp("e2");
    const paths = [_][]const u8{ "e1/c000000.safetensors", "e2/c000000.safetensors" };
    var expected: [2][4096]u8 = undefined;
    for (0..2) |idx| {
        const ram_buf = try a.alloc(u8, expected[idx].len);
        for (ram_buf, 0..) |*b, i| {
            b.* = @truncate((idx + 1) * 73 + i * 17);
        }
        @memcpy(&expected[idx], ram_buf);

        const seg_bytes = try a.dupe(u8, ram_buf);
        errdefer a.free(seg_bytes);
        const segs = try a.alloc(prefix_store.Segment, 1);
        segs[0] = .{ .bytes = seg_bytes };
        const ticket = try vfs.hold(paths[idx], .replace, .{ .kind = .kv, .segments = segs });

        // Immediately overwrite and free the caller's RAM buffer (simulating `freeEntryOwnedState` on eviction).
        @memset(ram_buf, 0xAA);
        a.free(ram_buf);

        writer.submitOp(
            try std.fmt.allocPrint(a, "{s}/{s}", .{ root, paths[idx] }),
            sink,
            .{ .ticket = ticket.id, .host_bytes = ticket.size, .logical_bytes = ticket.size },
            .kv,
        );
    }

    try testing.expectEqual(@as(u64, 0), writer.filesWritten());
    try testing.expect(writer.pendingBytes() > 0);

    // Resume and drain (as on graceful server shutdown): both staged files must land bit-exact with 0 errors.
    writer.setPaused(false);
    writer.drain();

    try testing.expectEqual(@as(u64, 2), writer.filesWritten());
    try testing.expectEqual(@as(u64, 0), writer.writeErrorCount());
    try testing.expectEqual(@as(u64, 0), writer.pendingBytes());

    for (0..2) |idx| {
        const got = try vfs.readBytes(a, paths[idx]);
        defer a.free(got);
        try testing.expectEqualSlices(u8, &expected[idx], got);
    }
}

test "kv_disk_writer: broken tickets beyond MAX_BROKEN_TICKETS never un-poison earlier tickets" {
    var w = Writer.init(testing.allocator, testing.io);
    defer w.deinit();

    w.mutex.lockUncancelable(testing.io);
    defer w.mutex.unlock(testing.io);
    const total = MAX_BROKEN_TICKETS + 16;
    for (1..total + 1) |ticket| {
        w.markBrokenTicketLocked(@intCast(ticket));
    }
    w.markBrokenAbortedLocked(1);
    w.markBrokenAbortedLocked(total);
    for (1..total + 1) |ticket| {
        try testing.expect(w.isBrokenTicketLocked(@intCast(ticket)));
    }
    try testing.expect(w.isBrokenAbortedLocked(1));
    try testing.expect(w.isBrokenAbortedLocked(total));

    w.clearBrokenTicketLocked(1);
    w.clearBrokenTicketLocked(total);
    try testing.expect(!w.isBrokenTicketLocked(1));
    try testing.expect(!w.isBrokenTicketLocked(total));
    for (2..total) |ticket| {
        try testing.expect(w.isBrokenTicketLocked(@intCast(ticket)));
    }
}
