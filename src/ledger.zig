//! The ledger: one line for each owner of the memory Sushi Cooler holds, and one budget. The bill is the sum of the
//! lines, and an owner allocates only what it first reserved here, so the bill and the allocation are one number
//! (docs/bill_redesign.md#memory-map). Pure: the host tier builds it. Any thread may read or reserve.
const std = @import("std");

pub const Line = enum {
    /// What the loader maps: the pack's tensors and the weights a load builds.
    weights,
    /// The expert stream: slabs, bounce, union workspace, kept scales.
    slots,
    /// What a load makes on the engine and keeps: tables, maps, kernel configs' arrays.
    static,
    pipelines,
    /// The scratch arena and the host ring.
    arena,
    /// Metal's own overhead: the one named constant.
    margin,
    /// The state of the conversations being served, at its reserved capacity.
    state,
    /// The state of finished conversations still in memory: admission may flush it and take its room.
    parked,
    /// Host memory that follows a load.
    host,
    /// A request's decoded pixels, host memory that follows the request: given back when it ends.
    media,
};

const lines = std.enums.values(Line).len;

/// What `reserve` refused: the ask against what was committed under what budget.
pub const Refusal = struct { line: Line, asked: u64, committed: u64, budget: u64 };

pub const Snapshot = struct {
    budget: u64,
    committed: u64,
    by_line: [lines]u64,

    pub fn of(s: Snapshot, line: Line) u64 {
        return s.by_line[@backingInt(line)];
    }

    /// What the load holds whatever its requests: every line but `state`, `media` and `parked`.
    pub fn modelBill(s: Snapshot) u64 {
        return s.committed -| s.of(.state) -| s.of(.media) -| s.of(.parked);
    }

    /// What admission may take back, by what it waits for.
    pub const Freed = enum { parked, running };

    /// The bytes `freed` gives back: the parked state, and with the running requests' their `state` and `media`.
    pub fn freeable(s: Snapshot, freed: Freed) u64 {
        return switch (freed) {
            .parked => s.of(.parked),
            .running => s.of(.parked) +| s.of(.state) +| s.of(.media),
        };
    }

    /// The room a request of this load has once `freed` is given back.
    pub fn roomAfter(s: Snapshot, freed: Freed) u64 {
        return s.budget -| (s.committed -| s.freeable(freed));
    }
};

pub const Ledger = struct {
    /// Mutable seqlock + accounting fields grouped into one aligned block so writers stay packed
    /// together while read-mostly sealed admission fields below occupy a single separate cache line.
    const Mutable = struct {
        /// Even when quiescent, odd while a writer updates `limit`/`total`/`by_line` so `snapshot()` never observes a torn
        /// line total or a mid-`replace` dip.
        seq: std.atomic.Value(u64) = .init(0),
        /// No budget until a load sets one.
        limit: std.atomic.Value(u64) = .init(std.math.maxInt(u64)),
        total: std.atomic.Value(u64) = .init(0),
        /// The most `total` has been since the ledger opened.
        high: std.atomic.Value(u64) = .init(0),
        by_line: [lines]std.atomic.Value(u64) = @splat(.init(0)),
        seen: std.atomic.Value(u64) = .init(0),
        /// Physically-allocated live request GPU bytes currently resident in `gpu_mem.activeBytes()` for this ledger's
        /// running slots (published by the scheduler). Clamped to `of(.state)` in `computeUnseenLocked` so live request
        /// allocations already counted in `gpu_mem.activeBytes()` are never double-counted in `promisedActive`, while
        /// unallocated `.state` reservations stay protected in `unseen`.
        live_seen: std.atomic.Value(u64) = .init(0),
        unseen: std.atomic.Value(u64) = .init(0),
        /// True once `holdWhole` has published this ledger into `unseen_total`; cleared on `letGo`.
        held_whole: std.atomic.Value(bool) = .init(false),
    };

    mut: Mutable align(2 * std.atomic.cache_line) = .{},

    // Read-mostly sealed admission fields packed together on a single separate cache line.
    /// What the load's requests hold at its fixed chunk and KV width: set once, when the chunk is fixed, and the only
    /// terms any reader of a request's bill on this load takes.
    terms: ?RequestTerms align(std.atomic.cache_line) = null,
    /// The context its lines hold (`contextFor` over the room the model bill leaves), fixed once at the seal and
    /// recomputed on `cede` / `restoreCeded` (always >= `served_context`); 0 before the seal.
    context: std.atomic.Value(u32) = .init(0),
    /// Model bill committed at the seal (`bill.sum()`, including `bill.host = heldPointsBill`).
    model_bill_bytes: std.atomic.Value(u64) = .init(0),
    /// Sealed served context (`ctx.tokens`), guaranteed to stay <= `context` across any `cede`.
    served_context: std.atomic.Value(u32) = .init(0),
    /// Context ceiling (`bills.ledgerWindow(config)`) used by `contextFor` when recomputing `context`.
    window: std.atomic.Value(u32) = .init(0),
    /// Non-cedable budget floor fixed at the seal (`@min(budget, model_bill + max(1, max_concurrent) * terms.at(ctx))`).
    /// Defaults to `maxInt(u64)` before `sealFloor`, so an unsealed ledger never cedes.
    floor: std.atomic.Value(u64) = .init(std.math.maxInt(u64)),

    fn writeLock(l: *Ledger) u64 {
        while (true) {
            const s = l.mut.seq.load(.seq_cst);
            if (s & 1 != 0) {
                std.atomic.spinLoopHint();
                continue;
            }
            if (l.mut.seq.cmpxchgWeak(s, s + 1, .seq_cst, .seq_cst) == null) return s + 1;
            std.atomic.spinLoopHint();
        }
    }

    fn writeUnlock(l: *Ledger, odd: u64) void {
        l.mut.seq.store(odd + 1, .seq_cst);
    }

    /// The budget a load fixes when it ends.
    pub fn setBudget(l: *Ledger, bytes: u64) void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        l.mut.limit.store(bytes, .seq_cst);
    }

    pub fn budget(l: *const Ledger) u64 {
        return l.mut.limit.load(.acquire);
    }

    pub fn committed(l: *const Ledger) u64 {
        return l.mut.total.load(.acquire);
    }

    /// The most the ledger has held committed at once: the peak of the quantity `committed` reads now.
    pub fn peak(l: *const Ledger) u64 {
        return l.mut.high.load(.acquire);
    }

    /// Caller holds `writeLock`.
    fn storeTotal(l: *Ledger, bytes: u64) void {
        l.mut.total.store(bytes, .seq_cst);
        if (bytes > l.mut.high.load(.monotonic)) l.mut.high.store(bytes, .release);
    }

    /// What may still be reserved.
    pub fn room(l: *const Ledger) u64 {
        const s = l.snapshot();
        return s.budget -| s.committed;
    }

    pub fn of(l: *const Ledger, line: Line) u64 {
        return l.mut.by_line[@backingInt(line)].load(.acquire);
    }

    /// Commits `bytes` to `line`, or refuses with nothing changed when the bill would pass the budget. An owner
    /// reserves before it allocates and allocates exactly what it reserved.
    pub fn reserve(l: *Ledger, line: Line, bytes: u64, refused: ?*Refusal) error{OverBudget}!void {
        return l.reserveMany(&.{.{ line, bytes }}, refused);
    }

    /// Commits every `(line, bytes)` pair in one step, or refuses with nothing changed when any would pass the budget.
    pub fn reserveMany(l: *Ledger, items: []const struct { Line, u64 }, refused: ?*Refusal) error{OverBudget}!void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        var vals: [lines]u64 = undefined;
        for (&vals, &l.mut.by_line) |*v, *line| v.* = line.load(.monotonic);
        const limit = l.mut.limit.load(.monotonic);
        var have = l.mut.total.load(.monotonic);
        for (items) |it| {
            if (it[1] > limit -| have) {
                if (refused) |out| out.* = .{ .line = it[0], .asked = it[1], .committed = have, .budget = limit };
                return error.OverBudget;
            }
            have += it[1];
            vals[@backingInt(it[0])] += it[1];
        }
        for (vals, &l.mut.by_line) |v, *line| {
            if (line.load(.monotonic) != v) line.store(v, .seq_cst);
        }
        l.storeTotal(have);
    }

    /// Gives back what a `reserve` committed, once the owner has freed it.
    pub fn release(l: *Ledger, line: Line, bytes: u64) void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        const idx = @backingInt(line);
        const prev_line = l.mut.by_line[idx].load(.monotonic);
        std.debug.assert(prev_line >= bytes);
        const prev_total = l.mut.total.load(.monotonic);
        std.debug.assert(prev_total >= bytes);
        const next_line = prev_line - bytes;
        l.mut.by_line[idx].store(next_line, .seq_cst);
        l.mut.total.store(prev_total - bytes, .seq_cst);
        if (line == .state) l.dropLiveSeenLocked(bytes, next_line);
    }

    /// Bytes already held go under `to` as `bytes`, the lines in `from` given back, in one step: a request's end parks
    /// what its state holds. No budget check: the storage exists, so a bill it passes refuses the next reserve.
    pub fn replace(l: *Ledger, from: []const struct { Line, u64 }, to: Line, bytes: u64) void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        var vals: [lines]u64 = undefined;
        for (&vals, &l.mut.by_line) |*v, *line| v.* = line.load(.monotonic);
        var tot = l.mut.total.load(.monotonic);
        var dropped_state: u64 = 0;
        for (from) |f| {
            const idx = @backingInt(f[0]);
            std.debug.assert(vals[idx] >= f[1]);
            vals[idx] -= f[1];
            std.debug.assert(tot >= f[1]);
            tot -= f[1];
            if (f[0] == .state) dropped_state +|= f[1];
        }
        vals[@backingInt(to)] += bytes;
        tot += bytes;
        for (vals, &l.mut.by_line) |v, *line| {
            if (line.load(.monotonic) != v) line.store(v, .seq_cst);
        }
        l.storeTotal(tot);
        if (dropped_state > 0) l.dropLiveSeenLocked(dropped_state, vals[@backingInt(Line.state)]);
    }

    /// Replaces `line`'s value with `bytes` atomically under the seqlock, adjusting `total` by the delta.
    /// Returns true if the line changed.
    pub fn setLine(l: *Ledger, line: Line, bytes: u64) bool {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        const idx = @backingInt(line);
        const prev = l.mut.by_line[idx].load(.monotonic);
        if (prev == bytes) return false;
        const prev_total = l.mut.total.load(.monotonic);
        std.debug.assert(prev_total >= prev);
        l.mut.by_line[idx].store(bytes, .seq_cst);
        l.storeTotal(prev_total - prev + bytes);
        if (line == .state and bytes < prev) l.dropLiveSeenLocked(prev - bytes, bytes);
        return true;
    }

    /// Drops every `(line, bytes)` in `from` and sets `to` to `bytes` atomically in one step.
    /// Unlike `replace`, `to`'s previous value is read under the lock so concurrent `.parked` updates cannot race.
    pub fn replaceLine(l: *Ledger, from: []const struct { Line, u64 }, to: Line, bytes: u64) void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        var vals: [lines]u64 = undefined;
        for (&vals, &l.mut.by_line) |*v, *line| v.* = line.load(.monotonic);
        var tot = l.mut.total.load(.monotonic);
        var dropped_state: u64 = 0;
        for (from) |f| {
            const idx = @backingInt(f[0]);
            std.debug.assert(vals[idx] >= f[1]);
            vals[idx] -= f[1];
            std.debug.assert(tot >= f[1]);
            tot -= f[1];
            if (f[0] == .state) dropped_state +|= f[1];
        }
        const to_idx = @backingInt(to);
        std.debug.assert(tot >= vals[to_idx]);
        tot = tot - vals[to_idx] + bytes;
        vals[to_idx] = bytes;
        for (vals, &l.mut.by_line) |v, *line| {
            if (line.load(.monotonic) != v) line.store(v, .seq_cst);
        }
        l.storeTotal(tot);
        if (dropped_state > 0) l.dropLiveSeenLocked(dropped_state, vals[@backingInt(Line.state)]);
    }

    /// Fixes the non-cedable seal floor and recomputation inputs (D90 amendment). Must be called at `static_bill.seal`
    /// once `terms` and the model bill are committed.
    pub fn sealFloor(l: *Ledger, model_bill_bytes: u64, served_context: u32, window: u32, floor: u64) void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        l.model_bill_bytes.store(model_bill_bytes, .seq_cst);
        l.served_context.store(served_context, .seq_cst);
        l.window.store(window, .seq_cst);
        l.floor.store(@min(l.mut.limit.load(.monotonic), floor), .seq_cst);
    }

    const CedeState = struct {
        limit: u64,
        total: u64,
        parked: u64,
        floor: u64,
        seen: u64,
        held_whole: bool,
    };

    fn readCedeState(l: *const Ledger) CedeState {
        while (true) {
            const before = l.mut.seq.load(.seq_cst);
            if (before & 1 != 0) {
                std.atomic.spinLoopHint();
                continue;
            }
            const st: CedeState = .{
                .limit = l.mut.limit.load(.seq_cst),
                .total = l.mut.total.load(.seq_cst),
                .parked = l.mut.by_line[@backingInt(Line.parked)].load(.seq_cst),
                .floor = l.floor.load(.seq_cst),
                .seen = l.mut.seen.load(.seq_cst),
                .held_whole = l.mut.held_whole.load(.seq_cst),
            };
            if (l.mut.seq.load(.seq_cst) == before) return st;
            std.atomic.spinLoopHint();
        }
    }

    /// Single atomic seqlock view of all donor-cede and residency-pricing quantities on this ledger.
    /// Ensures `budget`, `floor`, `post_cede_limit`, `cedable_now`, `cedable_after_parked`, and `post_cede_unseen` are
    /// mutually consistent even under concurrent `reserveMany` / `replaceLine` / `cede`.
    pub const CedeSnapshot = struct {
        budget: u64,
        /// Non-cedable seal floor, clamped to `budget` (equals `budget` before `sealFloor`).
        floor: u64,
        /// Remaining ledger limit after ceding excess above `@max(floor, committed -| parked)` when `held_whole`, else 0.
        post_cede_limit: u64,
        cedable_now: u64,
        cedable_after_parked: u64,
        post_cede_unseen: u64,

        /// Post-cede unseen bytes above `base` (e.g. `LoadedModel.bytes_resident`), guaranteeing
        /// `base + postCedeUnseenFor(base) >= post_cede_limit >= floor` even when `l.seen > base`.
        pub fn postCedeUnseenFor(self: CedeSnapshot, base: u64) u64 {
            return self.post_cede_limit -| base;
        }
    };

    pub fn cedeSnapshot(l: *const Ledger) CedeSnapshot {
        const st = l.readCedeState();
        const eff_floor = @min(st.limit, st.floor);
        const post_cede_limit = if (st.held_whole) @min(st.limit, @max(st.floor, st.total -| st.parked)) else 0;
        return .{
            .budget = st.limit,
            .floor = eff_floor,
            .post_cede_limit = post_cede_limit,
            .cedable_now = st.limit -| @max(st.floor, st.total),
            .cedable_after_parked = st.limit -| @max(st.floor, st.total -| st.parked),
            .post_cede_unseen = if (st.held_whole) post_cede_limit -| st.seen else 0,
        };
    }

    /// The engine-seen active GPU bytes captured at `holdWhole`, or `0` before `holdWhole` / after `letGo`.
    pub fn seenBytes(l: *const Ledger) u64 {
        const st = l.readCedeState();
        return if (st.held_whole) st.seen else 0;
    }

    /// The sealed non-cedable floor (`maxInt(u64)` before `sealFloor`).
    pub fn floorBytes(l: *const Ledger) u64 {
        return l.readCedeState().floor;
    }

    /// Room above `@max(floor, committed)` that can be ceded right now without flushing parked state.
    pub fn cedableNow(l: *const Ledger) u64 {
        return l.cedeSnapshot().cedable_now;
    }

    /// Room above `@max(floor, committed -| parked)` that can be ceded once parked state is flushed (D86).
    pub fn cedableAfterParked(l: *const Ledger) u64 {
        return l.cedeSnapshot().cedable_after_parked;
    }

    /// Post-cede unseen budget bytes above `seen` once parked state is flushed and excess above `@max(floor, committed -| parked)`
    /// is ceded: `(@min(limit, @max(floor, total -| parked))) -| seen`, or `0` when not `held_whole`.
    /// Read atomically under the seqlock so registry pricing does not double-subtract `.parked` (which `LoadedModel.bytes_resident`
    /// does not include) and preserves the seal floor when `.parked > 0`.
    pub fn postCedeUnseen(l: *const Ledger) u64 {
        return l.cedeSnapshot().post_cede_unseen;
    }

    /// Caller holds `writeLock`.
    fn updateContextLocked(l: *Ledger, next_limit: u64) void {
        const terms = l.terms orelse return;
        const window = l.window.load(.monotonic);
        if (window == 0) return;
        const served_context = l.served_context.load(.monotonic);
        const next_ctx = contextFor(next_limit -| l.model_bill_bytes.load(.monotonic), terms, window);
        std.debug.assert(next_ctx >= served_context);
        l.context.store(@max(next_ctx, served_context), .release);
    }

    /// Atomically cedes up to `want` bytes above `@max(floor, committed)` under the seqlock (D90 amendment).
    /// Updates `limit`, recomputes `l.context` (guaranteed >= `served_context`), and updates `l.unseen` / `unseen_total`
    /// in one critical section so concurrent `reserveMany` never races `cede`. Returns the exact bytes ceded.
    pub fn cede(l: *Ledger, want: u64) u64 {
        if (want == 0) return 0;
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        const limit = l.mut.limit.load(.monotonic);
        const total = l.mut.total.load(.monotonic);
        const avail = limit -| @max(l.floor.load(.monotonic), total);
        const given = @min(want, avail);
        if (given == 0) return 0;
        const next_limit = limit - given;
        l.mut.limit.store(next_limit, .seq_cst);
        l.updateContextLocked(next_limit);
        if (l.mut.held_whole.load(.monotonic)) {
            l.setUnseenLocked(l.computeUnseenLocked());
        }
        return given;
    }

    /// Atomically restores `bytes` previously ceded by `cede()` (e.g. via `errdefer` if an incoming load fails
    /// before sealing), recomputing `l.context` and updating `l.unseen` / `unseen_total`.
    pub fn restoreCeded(l: *Ledger, bytes: u64) void {
        if (bytes == 0) return;
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        const next_limit = l.mut.limit.load(.monotonic) +| bytes;
        l.mut.limit.store(next_limit, .seq_cst);
        l.updateContextLocked(next_limit);
        if (l.mut.held_whole.load(.monotonic)) {
            l.setUnseenLocked(l.computeUnseenLocked());
        }
    }

    /// The load holds its budget whole from its seal (D90): `seen` is what the engine's active count holds of its
    /// model bill there. Every reading outside it then counts the rest (`unseenBeside`).
    pub fn holdWhole(l: *Ledger, seen: u64) void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        l.mut.held_whole.store(true, .seq_cst);
        l.mut.seen.store(seen, .seq_cst);
        l.mut.live_seen.store(0, .seq_cst);
        l.setUnseenLocked(l.computeUnseenLocked());
    }

    /// Records physically-allocated live request GPU bytes currently resident in `gpu_mem.activeBytes()` for this
    /// ledger's running slots, updating `unseen` / `unseen_total` atomically under the seqlock. Clamped to `of(.state)`
    /// in `computeUnseenLocked` so unallocated reservations remain protected in `unseen` while allocated live state
    /// is never double-counted in `promisedActive`.
    pub fn setLiveSeen(l: *Ledger, bytes: u64) void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        l.mut.live_seen.store(bytes, .seq_cst);
        if (!l.mut.held_whole.load(.monotonic)) return;
        l.setUnseenLocked(l.computeUnseenLocked());
    }

    pub fn liveSeen(l: *const Ledger) u64 {
        return l.mut.live_seen.load(.acquire);
    }

    /// What of the budget the engine's active count does not show now: the budget less the model bill it counts,
    /// the parked state its pool holds, and physically-allocated live request bytes (clamped to `.state`).
    /// Call after `parked` moves; safe from any thread.
    pub fn publish(l: *Ledger) void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        if (!l.mut.held_whole.load(.monotonic)) return;
        l.setUnseenLocked(l.computeUnseenLocked());
    }

    /// What this load adds to a reading outside it (`unseenBeside`).
    pub fn unseenNow(l: *const Ledger) u64 {
        return l.mut.unseen.load(.acquire);
    }

    /// The load ends: readings count it no more.
    pub fn letGo(l: *Ledger) void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        l.mut.held_whole.store(false, .seq_cst);
        l.mut.live_seen.store(0, .seq_cst);
        l.floor.store(std.math.maxInt(u64), .seq_cst);
        l.setUnseenLocked(0);
    }

    /// Caller holds `writeLock`.
    fn computeUnseenLocked(l: *const Ledger) u64 {
        const limit = l.mut.limit.load(.monotonic);
        const seen = l.mut.seen.load(.monotonic);
        const parked = l.mut.by_line[@backingInt(Line.parked)].load(.monotonic);
        const state = l.mut.by_line[@backingInt(Line.state)].load(.monotonic);
        const live = @min(l.mut.live_seen.load(.monotonic), state);
        return limit -| seen -| parked -| live;
    }

    /// Caller holds `writeLock`. Adjusts `live_seen` when `.state` drops so stale live allocations never leak
    /// into subsequent reservations or under-count `unseen`.
    fn dropLiveSeenLocked(l: *Ledger, dropped_state: u64, next_state: u64) void {
        const prev_live = l.mut.live_seen.load(.monotonic);
        const next_live = @min(prev_live -| dropped_state, next_state);
        if (next_live == prev_live) return;
        l.mut.live_seen.store(next_live, .seq_cst);
        if (l.mut.held_whole.load(.monotonic)) l.setUnseenLocked(l.computeUnseenLocked());
    }

    // Caller holds `writeLock`, serializing `l.mut.unseen` against concurrent `publish`/`letGo` so `unseen_total`
    // can never double-add or double-subtract. The sum moves first on a rise and last on a fall, so `unseenBeside`
    // errs high between the two.
    fn setUnseenLocked(l: *Ledger, bytes: u64) void {
        const was = l.mut.unseen.load(.monotonic);
        if (bytes > was) {
            _ = unseen_total.fetchAdd(bytes - was, .acq_rel);
            l.mut.unseen.store(bytes, .release);
        } else if (bytes < was) {
            l.mut.unseen.store(bytes, .release);
            _ = unseen_total.fetchSub(was - bytes, .acq_rel);
        }
    }

    pub fn snapshot(l: *const Ledger) Snapshot {
        while (true) {
            const before = l.mut.seq.load(.seq_cst);
            if (before & 1 != 0) {
                std.atomic.spinLoopHint();
                continue;
            }
            var s: Snapshot = .{
                .budget = l.mut.limit.load(.seq_cst),
                .committed = l.mut.total.load(.seq_cst),
                .by_line = undefined,
            };
            for (&s.by_line, &l.mut.by_line) |*out, *line| out.* = line.load(.seq_cst);
            if (l.mut.seq.load(.seq_cst) == before) return s;
            std.atomic.spinLoopHint();
        }
    }
};

/// What every load on the ledger holds of its budget past the engine's active count (`Ledger.publish`).
var unseen_total: std.atomic.Value(u64) = .init(0);

/// What a memory reading adds to the active bytes for the loads on the ledger, each at its whole budget (D90): all of
/// them but `reader`'s own, whose bills read its lines.
pub fn unseenBeside(reader: ?*const Ledger) u64 {
    const own = if (reader) |r| r.mut.unseen.load(.acquire) else 0;
    return unseen_total.load(.acquire) -| own;
}

/// What a load holds from its end, by owner (docs/bill_redesign.md part 4): fixed at the seal, committed on the load's
/// ledger before its first request.
pub const ModelBill = struct {
    weights: u64 = 0,
    slots: u64 = 0,
    static: u64 = 0,
    pipelines: u64 = 0,
    arena: u64 = 0,
    host: u64 = 0,
    margin: u64 = 0,

    const owners = [_]struct { Line, []const u8 }{
        .{ .weights, "weights" }, .{ .slots, "slots" }, .{ .static, "static" }, .{ .pipelines, "pipelines" },
        .{ .arena, "arena" },     .{ .host, "host" },   .{ .margin, "margin" },
    };

    pub fn sum(m: ModelBill) u64 {
        var total: u64 = 0;
        inline for (owners) |o| total +|= @field(m, o[1]);
        return total;
    }

    /// Commits every line, or none when the bill passes the budget.
    pub fn reserveOn(m: ModelBill, l: *Ledger, refused: ?*Refusal) error{OverBudget}!void {
        var items: [owners.len]struct { Line, u64 } = undefined;
        inline for (owners, 0..) |o, i| items[i] = .{ o[0], @field(m, o[1]) };
        try l.reserveMany(&items, refused);
    }
};

/// A request's bill in closed form over its reach (prompt, reply and speculative rows): its state `s` at `per_token` a
/// token plus a block whatever the reach (`fixed`), the restore points it keeps (`points`), and a copy of that state it
/// may keep beside it, at most `copy_cap` (the restore point a writer stages). When `persist_from > 0`, requests shorter
/// than `persist_from` tokens neither keep checkpoints nor stage disk-writer copies, so they pay `s` alone. The arch
/// states each term as an upper bound of what its storage holds at that reach; its forwards run on the load's arena (D97).
pub const RequestTerms = struct {
    per_token: u64,
    fixed: u64 = 0,
    points: u64 = 0,
    copy_cap: u64 = 0,
    persist_from: u64 = 0,

    pub fn at(t: RequestTerms, reach: u64) u64 {
        const s = t.per_token *| reach +| t.fixed;
        if (reach < t.persist_from) return s;
        return s +| t.points +| @min(s, t.copy_cap);
    }
};

/// The context a load serves: the most tokens whose `RequestTerms.at` fits `room`, capped by the model's window; 0 when
/// not one token fits. `room` is the budget less the model bill. With `free = room - points`, the state `s` and its copy
/// take `s + min(s, copy_cap)`: `s` reaches `free - copy_cap` once `free` holds two caps, else `free / 2`. Below
/// `persist_from`, neither `points` nor `copy_cap` applies, so `s` alone fits `(room - fixed) / per_token`.
pub fn contextFor(room: u64, t: RequestTerms, window: u32) u32 {
    std.debug.assert(t.per_token > 0);
    if (room < t.at(0)) return 0;
    const full: u64 = if (room < t.points) 0 else blk: {
        const free = room - t.points;
        const state = if (free / 2 >= t.copy_cap) free - t.copy_cap else free / 2;
        break :blk if (state < t.fixed) 0 else (state - t.fixed) / t.per_token;
    };
    if (full >= t.persist_from) return @intCast(@min(full, window));
    const below = @min((room - t.fixed) / t.per_token, t.persist_from - 1);
    return @intCast(@min(below, window));
}

/// What admission does with a request whose bill is `need`, decided on the ledger's lines alone.
pub const Verdict = enum {
    admit,
    /// It fits once the parked conversations' state is released.
    release_parked,
    /// It fits once the running requests end.
    wait,
    refuse,
};

pub fn decide(s: Snapshot, need: u64) Verdict {
    const fits = struct {
        fn without(snap: Snapshot, ask: u64, freed: u64) bool {
            return (snap.committed -| freed) +| ask <= snap.budget;
        }
    }.without;
    if (fits(s, need, 0)) return .admit;
    if (s.of(.parked) > 0 and fits(s, need, s.freeable(.parked))) return .release_parked;
    if (s.of(.state) > 0 and fits(s, need, s.freeable(.running))) return .wait;
    return .refuse;
}

/// Advisory check read after the ledger admits: true when instantaneous free RAM is below what the request reserves
/// (memory outside this server may need to be compressed or swapped by macOS). Logs a warning only; never refuses a
/// request that fits the ledger's budget (#109).
pub fn freeRamBelowNeed(free_ram: u64, need: u64) bool {
    return need > free_ram;
}

/// `/props` `memory.ledger`: each line, the budget and what is committed.
pub fn writeJson(s: Snapshot, w: *std.Io.Writer) std.Io.Writer.Error!void {
    try w.writeAll("{\"lines\":{");
    for (std.enums.values(Line), 0..) |line, i| try w.print("{s}\"{t}\":{d}", .{ if (i == 0) "" else ",", line, s.of(line) });
    try w.print("}},\"budget\":{d},\"committed\":{d}}}", .{ s.budget, s.committed });
}

test "the bill is the sum of its lines, and a reserve past the budget is refused with its numbers and changes nothing" {
    const t = std.testing;
    var l: Ledger = .{};
    try l.reserve(.weights, 1 << 40, null);
    l.release(.weights, 1 << 40);
    l.setBudget(1000);
    try l.reserve(.weights, 600, null);
    try l.reserve(.arena, 150, null);
    try l.reserve(.state, 200, null);
    try t.expectEqual(@as(u64, 950), l.committed());
    try t.expectEqual(@as(u64, 50), l.room());
    var why: Refusal = undefined;
    try t.expectError(error.OverBudget, l.reserve(.state, 51, &why));
    try t.expectEqual(Refusal{ .line = .state, .asked = 51, .committed = 950, .budget = 1000 }, why);
    try t.expectEqual(@as(u64, 950), l.committed());
    try t.expectEqual(@as(u64, 200), l.of(.state));
    try l.reserve(.state, 50, null);
    const s = l.snapshot();
    var sum: u64 = 0;
    for (s.by_line) |b| sum += b;
    try t.expectEqual(s.committed, sum);
    try t.expectEqual(@as(u64, 250), s.of(.state));
}

test "reserves racing from several threads never pass the budget, and each one that was granted is counted" {
    const t = std.testing;
    var l: Ledger = .{};
    l.setBudget(1000 * 7);
    var granted = std.atomic.Value(u64).init(0);
    const Worker = struct {
        fn run(ledger: *Ledger, count: *std.atomic.Value(u64)) void {
            for (0..500) |_| {
                ledger.reserve(.state, 7, null) catch continue;
                _ = count.fetchAdd(1, .acq_rel);
            }
        }
    };
    var threads: [4]std.Thread = undefined;
    for (&threads) |*th| th.* = try std.Thread.spawn(.{}, Worker.run, .{ &l, &granted });
    for (threads) |th| th.join();
    try t.expectEqual(@as(u64, 1000), granted.load(.acquire));
    try t.expectEqual(@as(u64, 7000), l.committed());
    try t.expectEqual(@as(u64, 7000), l.of(.state));
}

test "the ledger keeps the most it ever committed: a release lowers the sum, never the peak" {
    const t = std.testing;
    var l: Ledger = .{};
    l.setBudget(1000);
    try l.reserve(.weights, 600, null);
    try l.reserve(.state, 300, null);
    l.release(.state, 300);
    try t.expectEqual(@as(u64, 600), l.committed());
    try t.expectEqual(@as(u64, 900), l.peak());
    // Every way the sum rises moves it: a replace, a line set, a line replaced.
    l.replace(&.{}, .parked, 350);
    try t.expectEqual(@as(u64, 950), l.peak());
    try t.expect(l.setLine(.parked, 100));
    try t.expectEqual(@as(u64, 950), l.peak());
    try t.expect(l.setLine(.media, 280));
    try t.expectEqual(@as(u64, 980), l.peak());
    l.replaceLine(&.{.{ .media, 280 }}, .parked, 400);
    try t.expectEqual(@as(u64, 1000), l.committed());
    try t.expectEqual(@as(u64, 1000), l.peak());
    // A refused reserve commits nothing.
    try t.expectError(error.OverBudget, l.reserve(.state, 1, null));
    try t.expectEqual(@as(u64, 1000), l.peak());
}

test "the model bill is the sum of its lines, committed whole or not at all" {
    const t = std.testing;
    const bill: ModelBill = .{ .weights = 600, .slots = 50, .static = 30, .pipelines = 5, .arena = 70, .host = 15, .margin = 10 };
    try t.expectEqual(@as(u64, 780), bill.sum());
    var l: Ledger = .{};
    l.setBudget(779);
    var why: Refusal = undefined;
    try t.expectError(error.OverBudget, bill.reserveOn(&l, &why));
    try t.expectEqual(@as(u64, 0), l.committed());
    for (std.enums.values(Line)) |line| try t.expectEqual(@as(u64, 0), l.of(line));
    l.setBudget(1000);
    try bill.reserveOn(&l, null);
    try t.expectEqual(@as(u64, 780), l.committed());
    try t.expectEqual(@as(u64, 600), l.of(.weights));
    try t.expectEqual(@as(u64, 70), l.of(.arena));
    try t.expectEqual(@as(u64, 15), l.of(.host));
    try t.expectEqual(@as(u64, 10), l.of(.margin));
}

test "the context is the room less the request's fixed terms over its rate a token, capped by the window, and a request at it fits" {
    const t = std.testing;
    const terms: RequestTerms = .{ .per_token = 100, .fixed = 3500, .points = 500 };
    try t.expectEqual(@as(u64, 100 * 7 + 4000), terms.at(7));
    // (10,000 - 4,000) / 100.
    try t.expectEqual(@as(u32, 60), contextFor(10_000, terms, 1 << 20));
    try t.expect(terms.at(contextFor(10_000, terms, 1 << 20)) <= 10_000);
    try t.expect(terms.at(contextFor(10_000, terms, 1 << 20) + 1) > 10_000);
    try t.expectEqual(@as(u32, 60), contextFor(10_099, terms, 1 << 20));
    try t.expectEqual(@as(u32, 32), contextFor(10_000, terms, 32));
    // Not one token beside the fixed terms.
    try t.expectEqual(@as(u32, 0), contextFor(4_099, terms, 1 << 20));
    try t.expectEqual(@as(u32, 0), contextFor(100, terms, 1 << 20));
    try t.expectEqual(@as(u32, std.math.maxInt(u32)), contextFor(std.math.maxInt(u64), .{ .per_token = 1 }, std.math.maxInt(u32)));
}

fn lineSnapshot(budget: u64, held: []const struct { Line, u64 }) Snapshot {
    var s: Snapshot = .{ .budget = budget, .committed = 0, .by_line = @splat(0) };
    for (held) |h| {
        s.by_line[@backingInt(h[0])] += h[1];
        s.committed += h[1];
    }
    return s;
}

test "admission decides on the ledger's lines: admit, release the parked state, wait behind the running requests, or refuse" {
    const t = std.testing;
    const idle = lineSnapshot(1000, &.{.{ .weights, 600 }});
    try t.expectEqual(Verdict.admit, decide(idle, 400));
    try t.expectEqual(Verdict.refuse, decide(idle, 401));
    const parked = lineSnapshot(1000, &.{ .{ .weights, 600 }, .{ .parked, 300 } });
    try t.expectEqual(Verdict.admit, decide(parked, 100));
    try t.expectEqual(Verdict.release_parked, decide(parked, 101));
    try t.expectEqual(Verdict.release_parked, decide(parked, 400));
    try t.expectEqual(Verdict.refuse, decide(parked, 401));
    const running = lineSnapshot(1000, &.{ .{ .weights, 600 }, .{ .state, 200 }, .{ .parked, 100 } });
    try t.expectEqual(Verdict.admit, decide(running, 100));
    try t.expectEqual(Verdict.release_parked, decide(running, 200));
    try t.expectEqual(Verdict.wait, decide(running, 201));
    try t.expectEqual(Verdict.wait, decide(running, 400));
    try t.expectEqual(Verdict.refuse, decide(running, 401));
    // A running image request's pixels are given back at its end beside its state: a wait counts both.
    const image = lineSnapshot(1000, &.{ .{ .weights, 600 }, .{ .state, 200 }, .{ .media, 100 } });
    try t.expectEqual(Verdict.wait, decide(image, 350));
    try t.expectEqual(Verdict.refuse, decide(image, 401));
    try t.expectEqual(@as(u64, 400), image.roomAfter(.running));
    try t.expectEqual(@as(u64, 100), image.roomAfter(.parked));
    // A budget the model bill already passes refuses every request.
    try t.expectEqual(Verdict.refuse, decide(lineSnapshot(500, &.{.{ .weights, 600 }}), 0));
}

test "a load on the ledger holds its budget whole: a reading outside it counts what the engine does not show, less its parked state, and its own reading counts none of it" {
    const t = std.testing;
    var a: Ledger = .{};
    var b: Ledger = .{};
    defer a.letGo();
    defer b.letGo();
    const base = unseenBeside(null);
    a.setBudget(1000);
    try a.reserve(.weights, 600, null);
    a.holdWhole(550);
    try t.expectEqual(base + 450, unseenBeside(null));
    try t.expectEqual(base, unseenBeside(&a));
    b.setBudget(300);
    b.holdWhole(100);
    try t.expectEqual(base + 650, unseenBeside(null));
    try t.expectEqual(base + 200, unseenBeside(&a));
    try t.expectEqual(base + 450, unseenBeside(&b));
    // A request's end parks what its state holds, in the pool the active count reads.
    try a.reserve(.state, 300, null);
    a.replace(&.{.{ .state, 300 }}, .parked, 120);
    a.publish();
    try t.expectEqual(base + 330 + 200, unseenBeside(null));
    a.release(.parked, 120);
    a.publish();
    try t.expectEqual(base + 650, unseenBeside(null));
    a.letGo();
    try t.expectEqual(base + 200, unseenBeside(null));
}

test "free RAM check flags when instantaneous free RAM is below a request's reservation" {
    const t = std.testing;
    try t.expect(!freeRamBelowNeed(1000, 1000));
    try t.expect(freeRamBelowNeed(999, 1000));
    try t.expect(freeRamBelowNeed(0, 1));
    try t.expect(!freeRamBelowNeed(0, 0));
    try t.expect(!freeRamBelowNeed(std.math.maxInt(u64), 0));
}

test "a request's end puts what its state holds under another line in one step, past the budget only by bytes already held" {
    const t = std.testing;
    var l: Ledger = .{};
    l.setBudget(1000);
    try l.reserve(.weights, 600, null);
    try l.reserve(.parked, 100, null);
    try l.reserve(.state, 250, null);
    l.replace(&.{ .{ .state, 250 }, .{ .parked, 100 } }, .parked, 180);
    try t.expectEqual(@as(u64, 780), l.committed());
    try t.expectEqual(@as(u64, 0), l.of(.state));
    try t.expectEqual(@as(u64, 180), l.of(.parked));
    // Held past the budget: the line says so, and the next reserve is refused.
    l.replace(&.{.{ .parked, 180 }}, .parked, 450);
    try t.expectEqual(@as(u64, 1050), l.committed());
    try t.expectError(error.OverBudget, l.reserve(.state, 1, null));
}

test "the ledger's JSON lists every line, the budget and what is committed" {
    const t = std.testing;
    var buf: [512]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try writeJson(lineSnapshot(1000, &.{ .{ .weights, 600 }, .{ .arena, 70 }, .{ .parked, 30 } }), &w);
    try t.expectEqualStrings("{\"lines\":{\"weights\":600,\"slots\":0,\"static\":0,\"pipelines\":0,\"arena\":70,\"margin\":0,\"state\":0,\"parked\":30,\"host\":0,\"media\":0},\"budget\":1000,\"committed\":700}", w.buffered());
}

test "a request at the context its room gives fits the room, and one token more does not, whatever its terms and its copy's cap" {
    const t = std.testing;
    const per_tokens = [_]u64{ 1, 7, 100, 10_838, 1 << 20 };
    const fixeds = [_]u64{ 0, 3, 14_810_838 };
    const pointss = [_]u64{ 0, 5, 1_000_000 };
    const caps = [_]u64{ 0, 1, 4096, 1_073_741_824 };
    const persists = [_]u64{ 0, 1, 512, 4096 };
    const window: u32 = 1 << 30;
    for (per_tokens) |per_token| for (fixeds) |fixed| for (pointss) |points| for (caps) |cap| for (persists) |persist_from| {
        const terms: RequestTerms = .{
            .per_token = per_token,
            .fixed = fixed,
            .points = points,
            .copy_cap = cap,
            .persist_from = persist_from,
        };
        var room: u64 = 0;
        while (room < 1 << 36) : (room += room / 3 + 1) {
            const ctx = contextFor(room, terms, window);
            if (ctx == 0) {
                // Not even a request of one token: nothing fits, or it is the first that does not.
                try t.expect(room < terms.at(0) or terms.at(1) > room);
                continue;
            }
            try t.expect(terms.at(ctx) <= room);
            try t.expect(ctx == window or terms.at(@as(u64, ctx) + 1) > room);
        }
    };
    // Room for two caps: the state is the free room less one cap, (10,000 - 500 - 3,000 - 3,500) / 100.
    const capped: RequestTerms = .{ .per_token = 100, .fixed = 3500, .points = 500, .copy_cap = 3000 };
    try t.expectEqual(@as(u32, 30), contextFor(10_000, capped, window));
    // Short of two caps the copy is the state itself: 2 * 2,000 beside no points.
    try t.expectEqual(@as(u32, 20), contextFor(4_000, .{ .per_token = 100, .copy_cap = 3000 }, window));
    try t.expectEqual(@as(u32, 0), contextFor(capped.at(0) - 1, capped, window));
    // Below persist_from, points and copy_cap are omitted; at persist_from they engage cleanly.
    const gated: RequestTerms = .{ .per_token = 100, .fixed = 3500, .points = 500, .copy_cap = 3000, .persist_from = 512 };
    try t.expectEqual(@as(u64, 3500 + 100 * 134), gated.at(134));
    try t.expectEqual(@as(u64, 3500 + 100 * 511), gated.at(511));
    try t.expectEqual(@as(u64, 3500 + 100 * 512 + 500 + 3000), gated.at(512));
    try t.expectEqual(@as(u32, 511), contextFor(gated.at(512) - 1, gated, window));
    try t.expectEqual(@as(u32, 512), contextFor(gated.at(512), gated, window));
}

test "snapshot never observes a torn line sum or a mid-replace dip under concurrent replace, reserve and release" {
    const t = std.testing;
    var l: Ledger = .{};
    l.setBudget(10_000);
    try l.reserve(.weights, 6_000, null);
    try l.reserve(.parked, 2_000, null);

    var stop = std.atomic.Value(bool).init(false);
    var torn = std.atomic.Value(u64).init(0);
    var dipped = std.atomic.Value(u64).init(0);

    const Writer = struct {
        fn run(ledger: *Ledger, done: *std.atomic.Value(bool)) void {
            var i: u64 = 0;
            while (i < 50_000) : (i += 1) {
                const state_b: u64 = 1_500;
                ledger.reserve(.state, state_b, null) catch continue;
                // Swap (state + parked) -> parked of the same total 2_000: committed must NEVER dip below 8_000!
                ledger.replace(&.{ .{ .state, state_b }, .{ .parked, 2_000 } }, .parked, 2_000);
            }
            done.store(true, .release);
        }
    };
    const Reader = struct {
        fn run(ledger: *const Ledger, done: *const std.atomic.Value(bool), torn_out: *std.atomic.Value(u64), dipped_out: *std.atomic.Value(u64)) void {
            while (!done.load(.acquire)) {
                const s = ledger.snapshot();
                var sum: u64 = 0;
                for (s.by_line) |b| sum += b;
                if (sum != s.committed) _ = torn_out.fetchAdd(1, .monotonic);
                if (s.committed < 8_000) _ = dipped_out.fetchAdd(1, .monotonic);
            }
        }
    };

    const w = try std.Thread.spawn(.{}, Writer.run, .{ &l, &stop });
    var readers: [3]std.Thread = undefined;
    for (&readers) |*r| r.* = try std.Thread.spawn(.{}, Reader.run, .{ &l, &stop, &torn, &dipped });
    w.join();
    for (readers) |r| r.join();

    try t.expectEqual(@as(u64, 0), torn.load(.acquire));
    try t.expectEqual(@as(u64, 0), dipped.load(.acquire));
    try t.expectEqual(@as(u64, 8_000), l.committed());
    try t.expectEqual(@as(u64, 2_000), l.of(.parked));
}

test "concurrent setLine, replaceLine and publish never underflow total or global unseen_total" {
    const t = std.testing;
    const base_unseen = unseenBeside(null);
    var l: Ledger = .{};
    l.setBudget(20_000);
    try l.reserve(.weights, 6_000, null);
    l.holdWhole(6_000);
    defer l.letGo();

    var stop = std.atomic.Value(bool).init(false);
    var torn = std.atomic.Value(u64).init(0);

    const Syncer = struct {
        fn run(ledger: *Ledger, done: *const std.atomic.Value(bool)) void {
            var i: u64 = 0;
            while (!done.load(.acquire)) : (i += 1) {
                const parked: u64 = (i % 5) * 500;
                _ = ledger.setLine(.parked, parked);
                ledger.publish();
            }
        }
    };
    const Requester = struct {
        fn run(ledger: *Ledger, done: *std.atomic.Value(bool)) void {
            defer done.store(true, .release);
            var i: u64 = 0;
            while (i < 25_000) : (i += 1) {
                ledger.reserveMany(&.{ .{ .state, 1_500 }, .{ .media, 500 } }, null) catch continue;
                ledger.replaceLine(&.{ .{ .state, 1_500 }, .{ .media, 500 } }, .parked, (i % 4) * 500);
                ledger.publish();
            }
        }
    };
    const Reader = struct {
        fn run(ledger: *const Ledger, done: *const std.atomic.Value(bool), torn_out: *std.atomic.Value(u64)) void {
            while (!done.load(.acquire)) {
                const s = ledger.snapshot();
                var sum: u64 = 0;
                for (s.by_line) |b| sum += b;
                if (sum != s.committed) _ = torn_out.fetchAdd(1, .monotonic);
            }
        }
    };

    const req = try std.Thread.spawn(.{}, Requester.run, .{ &l, &stop });
    var syncer: ?std.Thread = null;
    var reader: ?std.Thread = null;
    errdefer {
        stop.store(true, .release);
        if (reader) |r| r.join();
        if (syncer) |s| s.join();
        req.join();
    }
    syncer = try std.Thread.spawn(.{}, Syncer.run, .{ &l, &stop });
    reader = try std.Thread.spawn(.{}, Reader.run, .{ &l, &stop, &torn });
    req.join();
    syncer.?.join();
    reader.?.join();

    try t.expectEqual(@as(u64, 0), torn.load(.acquire));
    const s = l.snapshot();
    var sum: u64 = 0;
    for (s.by_line) |b| sum += b;
    try t.expectEqual(s.committed, sum);
    try t.expectEqual(@as(u64, 6_000), s.of(.weights));
    try t.expectEqual(@as(u64, 0), s.of(.state));
    try t.expectEqual(@as(u64, 0), s.of(.media));
    l.letGo();
    try t.expectEqual(base_unseen, unseenBeside(null));
}

test "sealFloor, cedableNow/AfterParked, atomic cede and restoreCeded preserve floor and context >= served_context" {
    const t = std.testing;
    const base_unseen = unseenBeside(null);

    var l: Ledger = .{};
    defer l.letGo();
    const terms: RequestTerms = .{ .per_token = 10, .fixed = 500 };
    l.terms = terms;
    // Budget 120_000, model bill 50_000, served_context = 2_000 (terms.at(2000) = 20_500), max_concurrent = 2:
    // floor = min(120_000, 50_000 + 2 * 20_500) = 91_000; cedable = 29_000.
    l.setBudget(120_000);
    try l.reserve(.weights, 50_000, null);
    l.context.store(contextFor(70_000, terms, 2_000), .release);
    try t.expectEqual(@as(u32, 2_000), l.context.load(.acquire));

    // Unsealed ledger (before `sealFloor`) never cedes.
    try t.expectEqual(@as(u64, 0), l.cedableNow());
    try t.expectEqual(@as(u64, 0), l.cedableAfterParked());
    try t.expectEqual(@as(u64, 0), l.cede(10_000));

    const floor: u64 = 50_000 + 2 * terms.at(2_000);
    l.sealFloor(50_000, 2_000, 2_000, floor);
    l.holdWhole(50_000);
    try t.expectEqual(base_unseen + 70_000, unseenBeside(null));
    try t.expectEqual(@as(u64, 29_000), l.cedableNow());
    try t.expectEqual(@as(u64, 29_000), l.cedableAfterParked());

    // Parked state above floor shrinks `cedableNow` while `cedableAfterParked` stays at full excess above floor.
    try l.reserve(.parked, 50_000, null); // total = 100_000 > floor (91_000)
    l.publish();
    try t.expectEqual(base_unseen + 20_000, unseenBeside(null));
    try t.expectEqual(@as(u64, 20_000), l.cedableNow());
    try t.expectEqual(@as(u64, 29_000), l.cedableAfterParked());

    // Running request `.state` is never cedable even in `cedableAfterParked`.
    try l.reserve(.state, 5_000, null); // total = 105_000, total - parked = 55_000 <= floor
    try t.expectEqual(@as(u64, 15_000), l.cedableNow());
    try t.expectEqual(@as(u64, 29_000), l.cedableAfterParked());

    // Clear `.state` and flush `.parked` -> full 29_000 becomes immediately cedable.
    l.release(.state, 5_000);
    l.release(.parked, 50_000);
    l.publish();
    try t.expectEqual(@as(u64, 29_000), l.cedableNow());

    // Requesting more than available (50_000 > 29_000) cedes only down to `floor`, preserving `context >= served_context`.
    const given = l.cede(50_000);
    try t.expectEqual(@as(u64, 29_000), given);
    try t.expectEqual(floor, l.budget());
    try t.expectEqual(@as(u64, 0), l.cedableNow());
    try t.expectEqual(@as(u64, 0), l.cedableAfterParked());
    try t.expect(l.context.load(.acquire) >= 2_000);
    try t.expectEqual(base_unseen + (floor - 50_000), unseenBeside(null));

    // A further cede is a no-op; `restoreCeded` restores budget, context, and `unseenBeside` cleanly.
    try t.expectEqual(@as(u64, 0), l.cede(1_000));
    l.restoreCeded(given);
    try t.expectEqual(@as(u64, 120_000), l.budget());
    try t.expectEqual(@as(u64, 29_000), l.cedableNow());
    try t.expectEqual(@as(u32, 2_000), l.context.load(.acquire));
    try t.expectEqual(base_unseen + 70_000, unseenBeside(null));
}

test "cede + reserveMany concurrent stress: committed never exceeds budget and unseen_total stays exact" {
    const t = std.testing;
    const base_unseen = unseenBeside(null);

    var l: Ledger = .{};
    const terms: RequestTerms = .{ .per_token = 1, .fixed = 100 };
    l.terms = terms;
    l.setBudget(20_000);
    try l.reserve(.weights, 6_000, null);
    l.context.store(contextFor(14_000, terms, 1_000), .release);
    l.sealFloor(6_000, 1_000, 1_000, 8_200);
    l.holdWhole(6_000);

    var stop = std.atomic.Value(bool).init(false);
    var violations = std.atomic.Value(u64).init(0);

    const Ceder = struct {
        fn run(ledger: *Ledger, done: *const std.atomic.Value(bool)) void {
            var i: u64 = 0;
            while (!done.load(.acquire)) : (i += 1) {
                const given = ledger.cede(1_500 + (i % 7) * 500);
                if (given > 0) ledger.restoreCeded(given);
            }
        }
    };
    const Requester = struct {
        fn run(ledger: *Ledger, done: *std.atomic.Value(bool)) void {
            defer done.store(true, .release);
            var i: u64 = 0;
            while (i < 20_000) : (i += 1) {
                const want: u64 = 1_000 + (i % 5) * 1_000;
                ledger.reserveMany(&.{ .{ .state, want }, .{ .media, 200 } }, null) catch continue;
                ledger.release(.state, want);
                ledger.release(.media, 200);
            }
        }
    };
    const Checker = struct {
        fn run(ledger: *const Ledger, done: *const std.atomic.Value(bool), bad: *std.atomic.Value(u64)) void {
            while (!done.load(.acquire)) {
                const s = ledger.snapshot();
                if (s.committed > s.budget or s.budget < 8_200 or ledger.context.load(.acquire) < 1_000) {
                    _ = bad.fetchAdd(1, .monotonic);
                }
            }
        }
    };

    const req = try std.Thread.spawn(.{}, Requester.run, .{ &l, &stop });
    var ceder: ?std.Thread = null;
    var checker: ?std.Thread = null;
    errdefer {
        stop.store(true, .release);
        if (checker) |c| c.join();
        if (ceder) |c| c.join();
        req.join();
    }
    ceder = try std.Thread.spawn(.{}, Ceder.run, .{ &l, &stop });
    checker = try std.Thread.spawn(.{}, Checker.run, .{ &l, &stop, &violations });
    req.join();
    ceder.?.join();
    checker.?.join();

    try t.expectEqual(@as(u64, 0), violations.load(.acquire));
    try t.expectEqual(@as(u64, 20_000), l.budget());
    try t.expectEqual(@as(u64, 6_000), l.committed());
    l.letGo();
    try t.expectEqual(base_unseen, unseenBeside(null));
}

test "postCedeUnseen preserves seal floor when parked > 0 and tracks active state atomically" {
    const t = std.testing;
    const base_unseen = unseenBeside(null);

    var l: Ledger = .{};
    defer l.letGo();
    const terms: RequestTerms = .{ .per_token = 1, .fixed = 1 };
    l.terms = terms;
    // Budget 121, seen = 50, floor = 60 -> post-cede unseen MUST stay 10 (60 - 50) regardless of parked!
    l.setBudget(121);
    try l.reserve(.weights, 50, null);
    l.sealFloor(50, 4, 4, 60);
    // Before holdWhole: postCedeUnseen is 0.
    try t.expectEqual(@as(u64, 0), l.postCedeUnseen());

    l.holdWhole(50);
    try t.expectEqual(@as(u64, 10), l.postCedeUnseen());

    // Park 10 bytes: total = 60, unseenNow = 61, cedableAfterParked = 61.
    // Old `unseenNow -| cedableAfterParked` wrongly yielded 0 (double-subtracting parked); postCedeUnseen stays 10!
    try l.reserve(.parked, 10, null);
    l.publish();
    try t.expectEqual(@as(u64, 61), l.unseenNow());
    try t.expectEqual(@as(u64, 61), l.cedableAfterParked());
    try t.expectEqual(@as(u64, 10), l.postCedeUnseen());

    // Park 30 more bytes (total = 90 > floor): postCedeUnseen still stays 10.
    try l.reserve(.parked, 30, null);
    l.publish();
    try t.expectEqual(@as(u64, 10), l.postCedeUnseen());

    // Add active request `.state = 25` (total - parked = 75 > floor 60): postCedeUnseen rises to 75 - 50 = 25.
    try l.reserve(.state, 25, null);
    try t.expectEqual(@as(u64, 25), l.postCedeUnseen());

    // Unsealed ledger (before sealFloor / after letGo + re-holdWhole without sealFloor) counts full budget - seen.
    l.release(.state, 25);
    l.release(.parked, 40);
    l.letGo();
    try t.expectEqual(@as(u64, 0), l.postCedeUnseen());
    l.holdWhole(50);
    try t.expectEqual(@as(u64, 71), l.postCedeUnseen());
    // Atomic cedeSnapshot agrees with every scalar accessor and clamps unsealed floor to budget.
    const unsealed = l.cedeSnapshot();
    try t.expectEqual(@as(u64, 121), unsealed.budget);
    try t.expectEqual(@as(u64, 121), unsealed.floor);
    try t.expectEqual(@as(u64, 0), unsealed.cedable_now);
    try t.expectEqual(@as(u64, 0), unsealed.cedable_after_parked);
    try t.expectEqual(@as(u64, 71), unsealed.post_cede_unseen);
    l.letGo();
    try t.expectEqual(base_unseen, unseenBeside(null));
}

test "live_seen deducts physically-allocated state from unseen, clamps to .state, and resets on release/replaceLine/letGo" {
    const t = std.testing;
    const base_unseen = unseenBeside(null);

    var l: Ledger = .{};
    defer l.letGo();
    l.setBudget(100);
    try l.reserve(.weights, 40, null);
    l.holdWhole(40);
    try t.expectEqual(@as(u64, 60), l.unseenNow());

    // Reserve 25 on .state without allocating yet: unseen stays 60.
    try l.reserve(.state, 25, null);
    try t.expectEqual(@as(u64, 60), l.unseenNow());

    // Publishing 15 allocated live bytes drops unseen by 15 -> 45.
    l.setLiveSeen(15);
    try t.expectEqual(@as(u64, 45), l.unseenNow());
    try t.expectEqual(base_unseen + 45, unseenBeside(null));

    // Publishing above .state (e.g. 50 > 25) clamps to .state (25) -> unseen = 100 - 40 - 25 = 35.
    l.setLiveSeen(50);
    try t.expectEqual(@as(u64, 35), l.unseenNow());

    // Ending the request via replaceLine drops live_seen and restores unseen = 100 - 40 - 10(parked) = 50.
    l.replaceLine(&.{.{ .state, 25 }}, .parked, 10);
    l.publish();
    try t.expectEqual(@as(u64, 0), l.liveSeen());
    try t.expectEqual(@as(u64, 50), l.unseenNow());
    try t.expectEqual(base_unseen + 50, unseenBeside(null));

    // Direct release(.state, ...) also drops live_seen immediately without requiring publish().
    try l.reserve(.state, 20, null);
    l.setLiveSeen(20);
    try t.expectEqual(@as(u64, 30), l.unseenNow());
    l.release(.state, 20);
    try t.expectEqual(@as(u64, 0), l.liveSeen());
    try t.expectEqual(@as(u64, 50), l.unseenNow());

    l.letGo();
    try t.expectEqual(base_unseen, unseenBeside(null));
}

test "ledger randomized state machine preserves sum == committed, budget >= floor, context >= served_context, and unseen_total with setLiveSeen" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;
    var prng = std.Random.DefaultPrng.init(0x109_0002);
    const rng = prng.random();
    const base_unseen = unseenBeside(null);

    for (0..500) |_| {
        var l: Ledger = .{};
        defer l.letGo();

        const terms: RequestTerms = .{
            .per_token = rng.intRangeAtMost(u64, 1024, 1 << 20),
            .fixed = rng.intRangeAtMost(u64, 0, 512 * MiB),
            .points = if (rng.boolean()) rng.intRangeAtMost(u64, 0, 2 * GiB) else 0,
            .copy_cap = if (rng.boolean()) rng.intRangeAtMost(u64, 0, 2 * GiB) else 0,
            .persist_from = if (rng.boolean()) rng.intRangeAtMost(u64, 0, 8192) else 0,
        };
        l.terms = terms;

        const model_bill = rng.intRangeAtMost(u64, 1 * GiB, 64 * GiB);
        const room = rng.intRangeAtMost(u64, terms.at(1), 128 * GiB);
        const budget = model_bill +| room;
        const window: u32 = rng.intRangeAtMost(u32, 1, 1_048_576);
        const fits = contextFor(room, terms, window);
        if (fits == 0) continue;
        const served_ctx = rng.intRangeAtMost(u32, 1, fits);
        const max_conc: u64 = rng.intRangeAtMost(u64, 1, 8);
        const floor = @min(budget, model_bill +| max_conc *| terms.at(served_ctx));
        const seen = rng.intRangeAtMost(u64, 0, model_bill);

        l.setBudget(budget);
        try l.reserve(.weights, model_bill, null);
        l.context.store(fits, .release);
        l.sealFloor(model_bill, served_ctx, window, floor);
        l.holdWhole(seen);

        var ceded_total: u64 = 0;
        var active_state: u64 = 0;
        var active_media: u64 = 0;

        for (0..40) |_| {
            switch (rng.intRangeAtMost(u8, 0, 6)) {
                0 => {
                    const st = rng.intRangeAtMost(u64, 1, 8 * GiB);
                    const md = if (rng.boolean()) rng.intRangeAtMost(u64, 0, 2 * GiB) else 0;
                    if (l.reserveMany(&.{ .{ .state, st }, .{ .media, md } }, null)) |_| {
                        active_state += st;
                        active_media += md;
                    } else |_| {}
                },
                1 => {
                    if (active_state > 0 or active_media > 0) {
                        const rel_s = if (active_state > 0) rng.intRangeAtMost(u64, 1, active_state) else 0;
                        const rel_m = if (active_media > 0) rng.intRangeAtMost(u64, 0, active_media) else 0;
                        const next_parked = rng.intRangeAtMost(u64, 0, 8 * GiB);
                        l.replaceLine(&.{ .{ .state, rel_s }, .{ .media, rel_m } }, .parked, next_parked);
                        l.publish();
                        active_state -= rel_s;
                        active_media -= rel_m;
                    }
                },
                2 => {
                    _ = l.setLine(.parked, rng.intRangeAtMost(u64, 0, 16 * GiB));
                    l.publish();
                },
                3 => ceded_total += l.cede(rng.intRangeAtMost(u64, 0, 64 * GiB)),
                4 => if (ceded_total > 0) {
                    const back = rng.intRangeAtMost(u64, 1, ceded_total);
                    l.restoreCeded(back);
                    ceded_total -= back;
                },
                5 => l.setLiveSeen(if (active_state > 0) rng.intRangeAtMost(u64, 0, active_state +| 2 * GiB) else 0),
                else => {
                    const cs = l.cedeSnapshot();
                    const snap = l.snapshot();
                    var sum: u64 = 0;
                    for (snap.by_line) |b| sum += b;
                    try t.expectEqual(snap.committed, sum);
                    try t.expect(l.context.load(.acquire) >= served_ctx);
                    try t.expect(cs.budget >= cs.floor);
                },
            }
        }
        l.letGo();
        try t.expectEqual(base_unseen, unseenBeside(null));
    }
}

test "Ledger isolates read-mostly sealed admission terms from mutable seqlock counters" {
    const t = std.testing;
    const cl = std.atomic.cache_line;

    try t.expect(@alignOf(Ledger) >= cl);
    const mut_base = @offsetOf(Ledger, "mut");
    const sealed_line = @offsetOf(Ledger, "terms") / cl;
    // All read-mostly sealed fields stay compactly packed on a single cache line.
    inline for (.{ "terms", "context", "model_bill_bytes", "served_context", "window", "floor" }) |sealed_field| {
        try t.expectEqual(sealed_line, @offsetOf(Ledger, sealed_field) / cl);
    }
    // No mutable seqlock field shares that cache line.
    inline for (.{ "seq", "limit", "total", "high", "by_line", "seen", "live_seen", "unseen", "held_whole" }) |mut_field| {
        try t.expect(sealed_line != (mut_base + @offsetOf(Ledger.Mutable, mut_field)) / cl);
    }
}
