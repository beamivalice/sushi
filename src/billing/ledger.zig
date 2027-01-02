//! The ledger: one line for each owner of the memory Sushi Cooler holds, and one budget. The bill is the sum of the
//! lines, and an owner allocates only what it first reserved here, so the bill and the allocation are one number
//! (docs/bill_redesign.md#memory-map). Pure: the host tier builds it. Any thread may read or reserve.
const std = @import("std");
const shared_cell = @import("../shared_cell.zig");

pub const LineClass = enum {
    /// Fixed per-load memory committed at seal and held for the load's lifetime.
    model_fixed,
    /// Parked conversation state that admission may flush for room.
    parked,
    /// Transient per-request memory freed once running requests complete.
    request_live,
};

pub const Line = enum {
    /// What the loader maps: the pack's tensors and the weights a load builds.
    weights,
    /// The expert stream: slabs, bounce, union workspace, kept scales.
    slots,
    /// The SSD KV-offload slab pool (`kv_offload` pinned-tail + LRU frames): one fixed block per load, never `pipelines`.
    kv_slab,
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
    /// Finished work parked in host RAM (cached vision embeddings): admission may flush it like `.parked`, but it is not
    /// an engine allocation, so unlike `.parked` it never shrinks `unseen` (the GPU reading a load still promises).
    parked_host,
    /// Host memory that follows a load.
    host,
    /// A request's decoded pixels, host memory that follows the request: given back when it ends.
    media,
    /// Dynamic vision tower weights transiently attached during image/video encoding (single-charged, released on detach).
    vision_attach,

    /// Total exhaustive partition of every ledger line; adding a `Line` variant fails to compile until classified.
    pub fn class(self: Line) LineClass {
        return switch (self) {
            .weights, .slots, .kv_slab, .static, .pipelines, .arena, .margin, .host => .model_fixed,
            .parked, .parked_host => .parked,
            .state, .media, .vision_attach => .request_live,
        };
    }
};

const lines = std.enums.values(Line).len;

/// The load ends or fails: its ledger goes with it.
pub fn close(config: anytype) void {
    const l = config.static_ledger orelse return;
    config.static_ledger = null;
    l.letGo();
    std.heap.c_allocator.destroy(l);
}

/// What `reserve` refused: the ask against what was committed under what budget.
pub const Refusal = struct { line: Line, asked: u64, committed: u64, budget: u64 };

/// Pure evaluation parameters for architecture `ledger_terms_env` hooks (Rank-0 leaf type;
/// derived from `billing/policy.BillingEnv` with zero import cycles).
pub const TermsEnv = struct {
    ctx_size: u32 = 0,
    mtp_flag: ?bool = null,
    mtp_head_kv_quant: bool = false,
    /// The SSD tier's writer-permit bytes the evaluating machine would serve with (`prefix_policy.permitForRam`);
    /// null reads the live process value.
    disk_writer_permit_bytes: ?u64 = null,
};

/// Scoped idempotent lease representing a single reserved `(line, bytes)` hold on a `Ledger`.
/// Calling `release(l)` more than once is a guaranteed no-op (`self.bytes = 0`), eliminating
/// double-release `release_underflows` by construction.
pub const RequestLease = struct {
    line: Line,
    bytes: u64 = 0,

    pub fn acquire(l: *Ledger, line: Line, bytes: u64, refused: ?*Refusal) error{OverBudget}!RequestLease {
        if (bytes == 0) return .{ .line = line, .bytes = 0 };
        try l.reserve(line, bytes, refused);
        return .{ .line = line, .bytes = bytes };
    }

    pub fn isActive(self: RequestLease) bool {
        return self.bytes > 0;
    }

    pub fn release(self: *RequestLease, l: *Ledger) void {
        const n = self.bytes;
        if (n == 0) return;
        self.bytes = 0;
        l.release(self.line, n);
    }
};

pub const Reservation = struct {
    /// The load's terms at the request's reach (prompt and max_tokens), device.
    reach: u64,
    projection: u64 = 0,
    /// The rows its images' encode writes, device.
    encode: u64 = 0,
    /// Its images' decoded pixels, host.
    media: u64 = 0,
    /// Dynamic vision tower peak attach bytes when `media != null and config.vision_dynamic`, single-charged on `Line.vision_attach`.
    vision_attach: u64 = 0,

    /// What goes on the ledger's `state` line.
    pub fn state(r: Reservation) u64 {
        return r.reach +| r.encode +| r.projection;
    }

    /// Full single-request need assuming `vision_attach` is not yet held (used by worst-case `roomAfter(.running)` checks).
    pub fn total(r: Reservation) u64 {
        return r.state() +| r.media +| r.vision_attach;
    }

    /// Incremental bytes needed against live snapshot `s` (single-charges `vision_attach` when already held on `Line.vision_attach`).
    pub fn additionalNeed(r: Reservation, s: Snapshot) u64 {
        const attach_need: u64 = if (r.vision_attach > 0 and s.of(.vision_attach) == 0) r.vision_attach else 0;
        return r.state() +| r.media +| attach_need;
    }

    pub fn take(r: Reservation, l: *Ledger, why: *Refusal) error{OverBudget}!void {
        try l.takeReservation(r, why);
    }

    pub fn give(r: Reservation, l: *Ledger) void {
        l.giveReservation(r);
    }
};

pub const Snapshot = struct {
    budget: u64,
    committed: u64,
    by_line: [lines]u64,

    pub fn of(s: Snapshot, line: Line) u64 {
        return s.by_line[@backingInt(line)];
    }

    /// Sum of every line in `target_class`.
    pub fn classBytes(s: Snapshot, comptime target_class: LineClass) u64 {
        var total: u64 = 0;
        inline for (std.enums.values(Line)) |line| {
            if (comptime line.class() == target_class) total +|= s.of(line);
        }
        return total;
    }

    /// What the load holds whatever its requests: every `.model_fixed` line (`committed` less `.parked` and `.request_live`).
    pub fn modelBill(s: Snapshot) u64 {
        var non_fixed: u64 = 0;
        inline for (std.enums.values(Line)) |line| {
            switch (comptime line.class()) {
                .model_fixed => {},
                .parked, .request_live => non_fixed +|= s.of(line),
            }
        }
        return s.committed -| non_fixed;
    }

    /// What admission may take back, by what it waits for.
    pub const Freed = enum { parked, running };

    /// The bytes `freed` gives back: `.parked`, and with `.running` every `.request_live` line as well.
    pub fn freeable(s: Snapshot, freed: Freed) u64 {
        var total: u64 = 0;
        inline for (std.enums.values(Line)) |line| {
            switch (comptime line.class()) {
                .model_fixed => {},
                .parked => total +|= s.of(line),
                .request_live => if (freed == .running) {
                    total +|= s.of(line);
                },
            }
        }
        return total;
    }

    /// The room a request of this load has once `freed` is given back.
    pub fn roomAfter(s: Snapshot, freed: Freed) u64 {
        return s.budget -| (s.committed -| s.freeable(freed));
    }
};

pub const Ledger = struct {
    /// Mutable seqlock + accounting fields grouped into one aligned block so writers stay packed
    /// together while read-mostly sealed admission fields below occupy a single separate cache line.
    pub const Mutable = struct {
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
        /// The full ledger budget published into `held_budget_total` while `held_whole` is true; 0 otherwise.
        held_budget: std.atomic.Value(u64) = .init(0),
        /// Count of `release` calls that asked for more bytes than their line held. Each is clamped to what the line
        /// held, so a mis-sized release can never wrap `total` or `by_line` and brick admission.
        release_underflows: std.atomic.Value(u64) = .init(0),
        /// Reference count of active admission / attach holders sharing `Line.vision_attach` (protected by `writeLock`).
        vision_attach_holders: std.atomic.Value(u32) = .init(0),
    };

    /// Open-phase state held from `static_bill.open` until `static_bill.seal` commits the model bill.
    /// Open-only rooms (`mount_room`, `room`) are physically absent once sealed.
    pub const OpenState = struct {
        /// Machine GPU room (`budgetFor(before) -| held`) recorded at `static_bill.open` for transient wide-arena mount
        /// safety before `ArenaHost.mount` frees replaced tail-aliased decoder slabs; null when unset (pure unit tests).
        mount_room: ?u64 = null,
        /// Ledger room (`budget - held - margin - host`) recorded at `openLedger` before `planRecord` so budget-bounded
        /// `planReachForRoom` can cap dry-probe reach to coarse buckets that fit `room`; null when unset.
        room: ?u64 = null,
        /// True when no prior Cooler model owned the shared wide arena at `static_bill.open` (`before.held.arena == 0`),
        /// matching `ArenaHost.mount`'s `allow_alias = (self.wide_baseline == null)` gate.
        sole_arena: bool = true,
    };

    /// Sealed-phase state committed atomically by `sealFloor` (and reset atomically to `.open` by `letGo`).
    /// Unsealed ledgers cannot hold a floor or cede budget.
    pub const SealedState = struct {
        /// Model bill committed at the seal (`bill.sum()`, including `bill.host = modelHostBill`).
        model_bill_bytes: u64,
        /// Non-cedable budget floor fixed at the seal (`@min(budget, model_bill + max(1, max_concurrent) * terms.at(ctx))`).
        floor: u64,
        /// Sealed served context (`ctx.tokens`), guaranteed to stay <= `context` across any `cede`.
        served_context: u32,
        /// Context ceiling (`bills.ledgerWindow(config)`) used by `contextFor` when recomputing `context`.
        window: u32,
        /// Preserved sole-arena ownership flag from `OpenState` (read post-seal by `settings_api.streamingPlanFor`).
        sole_arena: bool = true,
    };

    pub const Phase = union(enum) {
        open: OpenState,
        sealed: SealedState,
    };

    /// Atomic-word storage for `Phase` so lock-free readers under the seqlock (`readPhase`, `readCedeState`)
    /// never perform non-atomic loads or switch on a concurrently-mutated `union(enum)` tag.
    const PhaseSlot = struct {
        // words[0]: bit 0 = is_sealed, bit 1 = sole_arena, bit 2 = has_mount_room, bit 3 = has_room
        // words[1]: open => mount_room orelse 0; sealed => model_bill_bytes
        // words[2]: open => room orelse 0;       sealed => floor
        // words[3]: open => 0;                   sealed => served_context | (window << 32)
        words: [4]std.atomic.Value(u64),

        const bit_sealed: u64 = 1 << 0;
        const bit_sole_arena: u64 = 1 << 1;
        const bit_has_mount_room: u64 = 1 << 2;
        const bit_has_room: u64 = 1 << 3;

        fn encode(p: Phase) [4]u64 {
            return switch (p) {
                .open => |o| .{
                    (if (o.sole_arena) bit_sole_arena else 0) |
                        (if (o.mount_room != null) bit_has_mount_room else 0) |
                        (if (o.room != null) bit_has_room else 0),
                    o.mount_room orelse 0,
                    o.room orelse 0,
                    0,
                },
                .sealed => |s| .{
                    bit_sealed | (if (s.sole_arena) bit_sole_arena else 0),
                    s.model_bill_bytes,
                    s.floor,
                    @as(u64, s.served_context) | (@as(u64, s.window) << 32),
                },
            };
        }

        fn decode(raw: [4]u64) Phase {
            const flags = raw[0];
            const sole = (flags & bit_sole_arena) != 0;
            if ((flags & bit_sealed) != 0) {
                return .{ .sealed = .{
                    .model_bill_bytes = raw[1],
                    .floor = raw[2],
                    .served_context = @truncate(raw[3]),
                    .window = @truncate(raw[3] >> 32),
                    .sole_arena = sole,
                } };
            }
            return .{ .open = .{
                .mount_room = if ((flags & bit_has_mount_room) != 0) raw[1] else null,
                .room = if ((flags & bit_has_room) != 0) raw[2] else null,
                .sole_arena = sole,
            } };
        }

        fn init(p: Phase) PhaseSlot {
            const raw = encode(p);
            return .{ .words = .{
                .init(raw[0]),
                .init(raw[1]),
                .init(raw[2]),
                .init(raw[3]),
            } };
        }

        fn loadLocked(self: *const PhaseSlot) Phase {
            return decode(.{
                self.words[0].load(.monotonic),
                self.words[1].load(.monotonic),
                self.words[2].load(.monotonic),
                self.words[3].load(.monotonic),
            });
        }

        fn storeLocked(self: *PhaseSlot, p: Phase) void {
            const raw = encode(p);
            for (&self.words, raw) |*w, v| w.store(v, .seq_cst);
        }

        fn loadRawSeqCst(self: *const PhaseSlot) [4]u64 {
            return .{
                self.words[0].load(.seq_cst),
                self.words[1].load(.seq_cst),
                self.words[2].load(.seq_cst),
                self.words[3].load(.seq_cst),
            };
        }

        fn floorFromRaw(w0: u64, w2: u64) u64 {
            return if ((w0 & bit_sealed) != 0) w2 else std.math.maxInt(u64);
        }
    };

    mut: Mutable align(2 * std.atomic.cache_line) = .{},

    // Read-mostly sealed admission fields packed together on a single separate cache line.
    /// What the load's requests hold at its fixed chunk and KV width: set once, when the chunk is fixed, and the only
    /// terms any reader of a request's bill on this load takes.
    terms: ?RequestTerms align(std.atomic.cache_line) = null,
    /// The context its lines hold (`contextFor` over the room the model bill leaves), fixed once at the seal and
    /// recomputed on `cede` / `restoreCeded` (always >= `served_context`); 0 before the seal.
    context: std.atomic.Value(u32) = .init(0),
    /// Lifecycle phase (`open` vs `sealed`), serialized by `writeLock` and read lock-free via atomic words under the seqlock.
    phase: PhaseSlot = PhaseSlot.init(.{ .open = .{} }),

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
        if (l.mut.held_whole.load(.monotonic)) {
            l.setHeldBudgetLocked(bytes);
            l.setUnseenLocked(l.computeUnseenLocked());
        }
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
            if (have > limit or it[1] > limit - have) {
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

    /// Atomically reserves a `Reservation` (`.state`, `.media`, and single-charged `.vision_attach` when `r.vision_attach > 0`).
    fn takeReservation(l: *Ledger, r: Reservation, refused: ?*Refusal) error{OverBudget}!void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        var vals: [lines]u64 = undefined;
        for (&vals, &l.mut.by_line) |*v, *line| v.* = line.load(.monotonic);
        const limit = l.mut.limit.load(.monotonic);
        var have = l.mut.total.load(.monotonic);
        const holders = l.mut.vision_attach_holders.load(.monotonic);
        const attach_add: u64 = if (r.vision_attach > 0 and holders == 0 and vals[@backingInt(Line.vision_attach)] == 0) r.vision_attach else 0;
        const items = [_]struct { Line, u64 }{
            .{ .state, r.state() },
            .{ .media, r.media },
            .{ .vision_attach, attach_add },
        };
        for (items) |it| {
            if (it[1] == 0) continue;
            if (have > limit or it[1] > limit - have) {
                if (refused) |out| out.* = .{ .line = it[0], .asked = it[1], .committed = have, .budget = limit };
                return error.OverBudget;
            }
            have += it[1];
            vals[@backingInt(it[0])] += it[1];
        }
        for (vals, &l.mut.by_line) |v, *line| {
            if (line.load(.monotonic) != v) line.store(v, .seq_cst);
        }
        if (r.vision_attach > 0) l.mut.vision_attach_holders.store(holders + 1, .seq_cst);
        l.storeTotal(have);
    }

    /// Atomically releases a `Reservation` (`.state`, `.media`, and decrements the shared `vision_attach` holder count).
    fn giveReservation(l: *Ledger, r: Reservation) void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        var vals: [lines]u64 = undefined;
        for (&vals, &l.mut.by_line) |*v, *line| v.* = line.load(.monotonic);
        var tot = l.mut.total.load(.monotonic);
        var dropped_state: u64 = 0;
        for ([_]struct { Line, u64 }{ .{ .state, r.state() }, .{ .media, r.media } }) |it| {
            const idx = @backingInt(it[0]);
            const prev_line = vals[idx];
            const actual = @min(prev_line, it[1]);
            if (actual != it[1]) _ = l.mut.release_underflows.fetchAdd(1, .monotonic);
            vals[idx] = prev_line - actual;
            tot -|= actual;
            if (it[0] == .state) dropped_state +|= actual;
        }
        if (r.vision_attach > 0) {
            const holders = l.mut.vision_attach_holders.load(.monotonic);
            if (holders > 0) {
                const next = holders - 1;
                l.mut.vision_attach_holders.store(next, .seq_cst);
                if (next == 0) {
                    const vidx = @backingInt(Line.vision_attach);
                    tot -|= vals[vidx];
                    vals[vidx] = 0;
                }
            }
        }
        for (vals, &l.mut.by_line) |v, *line| {
            if (line.load(.monotonic) != v) line.store(v, .seq_cst);
        }
        l.storeTotal(tot);
        if (dropped_state > 0) l.dropLiveSeenLocked(dropped_state, vals[@backingInt(Line.state)]);
    }

    /// Single-charged dynamic vision attach reservation: charges `bytes` on `Line.vision_attach` only when no
    /// holder is active (`holders == 0`); concurrent callers increment the refcount at 0 extra charge.
    pub fn acquireVisionAttach(l: *Ledger, bytes: u64, refused: ?*Refusal) error{OverBudget}!void {
        if (bytes == 0) return;
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        const holders = l.mut.vision_attach_holders.load(.monotonic);
        const vidx = @backingInt(Line.vision_attach);
        if (holders > 0 or l.mut.by_line[vidx].load(.monotonic) > 0) {
            l.mut.vision_attach_holders.store(holders + 1, .seq_cst);
            return;
        }
        const limit = l.mut.limit.load(.monotonic);
        const have = l.mut.total.load(.monotonic);
        if (have > limit or bytes > limit - have) {
            if (refused) |out| out.* = .{ .line = .vision_attach, .asked = bytes, .committed = have, .budget = limit };
            return error.OverBudget;
        }
        l.mut.by_line[vidx].store(bytes, .seq_cst);
        l.mut.vision_attach_holders.store(1, .seq_cst);
        l.storeTotal(have + bytes);
    }

    /// Releases one dynamic vision attach hold; clears `Line.vision_attach` down to 0 when the last holder exits.
    pub fn releaseVisionAttach(l: *Ledger) void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        const holders = l.mut.vision_attach_holders.load(.monotonic);
        if (holders == 0) return;
        const next = holders - 1;
        l.mut.vision_attach_holders.store(next, .seq_cst);
        if (next == 0) {
            const vidx = @backingInt(Line.vision_attach);
            const prev = l.mut.by_line[vidx].load(.monotonic);
            if (prev > 0) {
                l.mut.by_line[vidx].store(0, .seq_cst);
                l.storeTotal(l.mut.total.load(.monotonic) -| prev);
            }
        }
    }

    /// Gives back what a `reserve` committed, once the owner has freed it. A release larger than the line holds is
    /// clamped to what it holds (and counted in `release_underflows`): no arithmetic here can wrap `u64` past zero.
    pub fn release(l: *Ledger, line: Line, bytes: u64) void {
        l.releaseMany(&.{.{ line, bytes }});
    }

    /// Gives back every `(line, bytes)` pair atomically under one seqlock critical section so readers never observe
    /// a torn release (e.g. `.state` cleared while `.media` is still non-zero). Any item larger than its line holds
    /// is clamped and counted in `release_underflows`.
    pub fn releaseMany(l: *Ledger, items: []const struct { Line, u64 }) void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        var vals: [lines]u64 = undefined;
        for (&vals, &l.mut.by_line) |*v, *line| v.* = line.load(.monotonic);
        var tot = l.mut.total.load(.monotonic);
        var dropped_state: u64 = 0;
        for (items) |it| {
            const idx = @backingInt(it[0]);
            const prev_line = vals[idx];
            const actual = @min(prev_line, it[1]);
            if (actual != it[1]) {
                _ = l.mut.release_underflows.fetchAdd(1, .monotonic);
            }
            vals[idx] = prev_line - actual;
            tot -|= actual;
            if (it[0] == .state) dropped_state +|= actual;
        }
        for (vals, &l.mut.by_line) |v, *line| {
            if (line.load(.monotonic) != v) line.store(v, .seq_cst);
        }
        l.storeTotal(tot);
        if (dropped_state > 0) l.dropLiveSeenLocked(dropped_state, vals[@backingInt(Line.state)]);
    }

    /// How many `release` calls asked for more than their line held.
    pub fn releaseUnderflows(l: *const Ledger) u64 {
        return l.mut.release_underflows.load(.monotonic);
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
        if (line == .state and bytes < prev) {
            l.dropLiveSeenLocked(prev - bytes, bytes);
        } else if (line == .parked and l.mut.held_whole.load(.monotonic)) {
            l.setUnseenLocked(l.computeUnseenLocked());
        }
        return true;
    }

    /// Drops every `(line, bytes)` in `from` and sets `to` to `bytes` atomically in one step.
    /// Unlike `replace`, `to`'s previous value is read under the lock so concurrent `.parked` updates cannot race.
    pub fn replaceLine(l: *Ledger, from: []const struct { Line, u64 }, to: Line, bytes: u64) void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        var vals: [lines]u64 = undefined;
        for (&vals, &l.mut.by_line) |*v, *line| v.* = line.load(.monotonic);
        const parked_before = vals[@backingInt(Line.parked)];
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
        const parked_changed = vals[@backingInt(Line.parked)] != parked_before;
        if (dropped_state > 0) l.dropLiveSeenLocked(dropped_state, vals[@backingInt(Line.state)]);
        if (parked_changed and l.mut.held_whole.load(.monotonic)) l.setUnseenLocked(l.computeUnseenLocked());
    }

    /// Atomically reads the current `Phase` via atomic words under the seqlock (zero torn-union UB).
    pub fn readPhase(l: *const Ledger) Phase {
        while (true) {
            const before = l.mut.seq.load(.seq_cst);
            if (before & 1 != 0) {
                std.atomic.spinLoopHint();
                continue;
            }
            const raw = l.phase.loadRawSeqCst();
            if (l.mut.seq.load(.seq_cst) == before) return PhaseSlot.decode(raw);
            std.atomic.spinLoopHint();
        }
    }

    pub fn isSealed(l: *const Ledger) bool {
        return l.readPhase() == .sealed;
    }

    /// Sets open-phase ledger room (no-op once sealed).
    pub fn setOpenRoom(l: *Ledger, room_opt: ?u64) void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        var p = l.phase.loadLocked();
        switch (p) {
            .open => |*o| {
                o.room = room_opt;
                l.phase.storeLocked(p);
            },
            .sealed => {},
        }
    }

    /// Sets open-phase transient GPU mount room (no-op once sealed).
    pub fn setOpenMountRoom(l: *Ledger, mount_room_opt: ?u64) void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        var p = l.phase.loadLocked();
        switch (p) {
            .open => |*o| {
                o.mount_room = mount_room_opt;
                l.phase.storeLocked(p);
            },
            .sealed => {},
        }
    }

    /// Records whether this load owned the shared wide arena exclusively at open.
    pub fn setOpenSoleArena(l: *Ledger, sole: bool) void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        var p = l.phase.loadLocked();
        switch (p) {
            .open => |*o| o.sole_arena = sole,
            .sealed => |*s| s.sole_arena = sole,
        }
        l.phase.storeLocked(p);
    }

    pub fn openRoom(l: *const Ledger) ?u64 {
        return switch (l.readPhase()) {
            .open => |o| o.room,
            .sealed => null,
        };
    }

    pub fn openMountRoom(l: *const Ledger) ?u64 {
        return switch (l.readPhase()) {
            .open => |o| o.mount_room,
            .sealed => null,
        };
    }

    pub fn openSoleArena(l: *const Ledger) bool {
        return switch (l.readPhase()) {
            .open => |o| o.sole_arena,
            .sealed => |s| s.sole_arena,
        };
    }

    pub fn modelBillBytes(l: *const Ledger) u64 {
        return switch (l.readPhase()) {
            .open => 0,
            .sealed => |s| s.model_bill_bytes,
        };
    }

    pub fn servedContext(l: *const Ledger) u32 {
        return switch (l.readPhase()) {
            .open => 0,
            .sealed => |s| s.served_context,
        };
    }

    pub fn windowTokens(l: *const Ledger) u32 {
        return switch (l.readPhase()) {
            .open => 0,
            .sealed => |s| s.window,
        };
    }

    /// Transitions `phase` to `.sealed` and fixes the non-cedable seal floor and recomputation inputs (D90 amendment).
    /// Must be called at `static_bill.seal` once `terms` and the model bill are committed.
    pub fn sealFloor(l: *Ledger, model_bill_bytes: u64, served_context: u32, window: u32, floor: u64) void {
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        const sole = switch (l.phase.loadLocked()) {
            .open => |o| o.sole_arena,
            .sealed => |s| s.sole_arena,
        };
        l.phase.storeLocked(.{ .sealed = .{
            .model_bill_bytes = model_bill_bytes,
            .floor = @min(l.mut.limit.load(.monotonic), floor),
            .served_context = served_context,
            .window = window,
            .sole_arena = sole,
        } });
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
            const phase_w0 = l.phase.words[0].load(.seq_cst);
            const phase_w2 = l.phase.words[2].load(.seq_cst);
            const limit = l.mut.limit.load(.seq_cst);
            const total = l.mut.total.load(.seq_cst);
            const parked = l.mut.by_line[@backingInt(Line.parked)].load(.seq_cst) +|
                l.mut.by_line[@backingInt(Line.parked_host)].load(.seq_cst);
            const seen = l.mut.seen.load(.seq_cst);
            const held_whole = l.mut.held_whole.load(.seq_cst);
            if (l.mut.seq.load(.seq_cst) == before) {
                return .{
                    .limit = limit,
                    .total = total,
                    .parked = parked,
                    .floor = PhaseSlot.floorFromRaw(phase_w0, phase_w2),
                    .seen = seen,
                    .held_whole = held_whole,
                };
            }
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
        const s = switch (l.phase.loadLocked()) {
            .open => return,
            .sealed => |sealed| sealed,
        };
        if (s.window == 0) return;
        const next_ctx = contextFor(next_limit -| s.model_bill_bytes, terms, s.window);
        std.debug.assert(next_ctx >= s.served_context);
        l.context.store(@max(next_ctx, s.served_context), .release);
    }

    /// Atomically cedes up to `want` bytes above `@max(floor, committed)` under the seqlock (D90 amendment).
    /// Updates `limit`, recomputes `l.context` (guaranteed >= `served_context`), and updates `l.unseen` / `unseen_total`
    /// in one critical section so concurrent `reserveMany` never races `cede`. Returns the exact bytes ceded.
    pub fn cede(l: *Ledger, want: u64) u64 {
        if (want == 0) return 0;
        const odd = l.writeLock();
        defer l.writeUnlock(odd);
        const s = switch (l.phase.loadLocked()) {
            .open => return 0,
            .sealed => |sealed| sealed,
        };
        const limit = l.mut.limit.load(.monotonic);
        const total = l.mut.total.load(.monotonic);
        const avail = limit -| @max(s.floor, total);
        const given = @min(want, avail);
        if (given == 0) return 0;
        const next_limit = limit - given;
        l.mut.limit.store(next_limit, .seq_cst);
        l.updateContextLocked(next_limit);
        if (l.mut.held_whole.load(.monotonic)) {
            l.setHeldBudgetLocked(next_limit);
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
            l.setHeldBudgetLocked(next_limit);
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
        l.setHeldBudgetLocked(l.mut.limit.load(.monotonic));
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
        l.phase.storeLocked(.{ .open = .{} });
        l.setHeldBudgetLocked(0);
        l.setUnseenLocked(0);
    }

    /// Caller holds `writeLock`.
    fn computeUnseenLocked(l: *const Ledger) u64 {
        const limit = l.mut.limit.load(.monotonic);
        const seen = l.mut.seen.load(.monotonic);
        // Engine-resident parked bytes only: `.parked_host` is not in the active bytes `seen` was read from.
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
            _ = unseen_total_cell.get().fetchAdd(bytes - was, .acq_rel);
            l.mut.unseen.store(bytes, .release);
        } else if (bytes < was) {
            l.mut.unseen.store(bytes, .release);
            _ = unseen_total_cell.get().fetchSub(was - bytes, .acq_rel);
        }
    }

    fn setHeldBudgetLocked(l: *Ledger, bytes: u64) void {
        const was = l.mut.held_budget.load(.monotonic);
        if (bytes > was) {
            _ = held_budget_total_cell.get().fetchAdd(bytes - was, .acq_rel);
            l.mut.held_budget.store(bytes, .release);
        } else if (bytes < was) {
            l.mut.held_budget.store(bytes, .release);
            _ = held_budget_total_cell.get().fetchSub(was - bytes, .acq_rel);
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
pub const unseen_total_cell = shared_cell.SharedOwned(.shared_cells, std.atomic.Value(u64), "billing_ledger_unseen_total", .init(0));

/// Sum of full ledger budgets across every live `held_whole` static ledger.
pub const held_budget_total_cell = shared_cell.SharedOwned(.shared_cells, std.atomic.Value(u64), "billing_ledger_held_budget_total", .init(0));

/// What a memory reading adds to the active bytes for the loads on the ledger, each at its whole budget (D90): all of
/// them but `reader`'s own, whose bills read its lines.
pub fn unseenBeside(reader: ?*const Ledger) u64 {
    const own = if (reader) |r| r.mut.unseen.load(.acquire) else 0;
    return unseen_total_cell.get().load(.acquire) -| own;
}

/// Sum of full budgets across every live static ledger other than `reader`.
pub fn heldBudgetBeside(reader: ?*const Ledger) u64 {
    const own = if (reader) |r| r.mut.held_budget.load(.acquire) else 0;
    return held_budget_total_cell.get().load(.acquire) -| own;
}

/// What a load holds from its end, by owner (docs/bill_redesign.md part 4): fixed at the seal, committed on the load's
/// ledger before its first request.
pub const ModelBill = struct {
    weights: u64 = 0,
    slots: u64 = 0,
    kv_slab: u64 = 0,
    static: u64 = 0,
    pipelines: u64 = 0,
    arena: u64 = 0,
    host: u64 = 0,
    margin: u64 = 0,

    const fixed_line_count = blk: {
        var n: usize = 0;
        for (std.enums.values(Line)) |line| {
            if (line.class() == .model_fixed) n += 1;
        }
        break :blk n;
    };

    comptime {
        for (std.enums.values(Line)) |line| {
            const name = @tagName(line);
            switch (line.class()) {
                .model_fixed => {
                    if (!@hasField(ModelBill, name)) {
                        @compileError("ModelBill is missing field for model_fixed Line." ++ name);
                    }
                    if (@FieldType(ModelBill, name) != u64) {
                        @compileError("ModelBill." ++ name ++ " must have type u64");
                    }
                },
                .parked, .request_live => {
                    if (@hasField(ModelBill, name)) {
                        @compileError("ModelBill must not carry non-fixed Line." ++ name);
                    }
                },
            }
        }
        for (@typeInfo(ModelBill).@"struct".field_names) |field_name| {
            const matched: ?Line = for (std.enums.values(Line)) |line| {
                if (std.mem.eql(u8, @tagName(line), field_name)) break line;
            } else null;
            const line = matched orelse {
                @compileError("ModelBill field '" ++ field_name ++ "' does not match any Line variant");
            };
            if (line.class() != .model_fixed) {
                @compileError("ModelBill field '" ++ field_name ++ "' is not LineClass.model_fixed");
            }
        }
    }

    pub fn sum(m: ModelBill) u64 {
        var total: u64 = 0;
        inline for (std.enums.values(Line)) |line| {
            switch (comptime line.class()) {
                .model_fixed => total +|= @field(m, @tagName(line)),
                .parked, .request_live => {},
            }
        }
        return total;
    }

    /// Commits every line, or none when the bill passes the budget.
    pub fn reserveOn(m: ModelBill, l: *Ledger, refused: ?*Refusal) error{OverBudget}!void {
        var items: [fixed_line_count]struct { Line, u64 } = undefined;
        comptime var idx: usize = 0;
        inline for (std.enums.values(Line)) |line| {
            switch (comptime line.class()) {
                .model_fixed => {
                    items[idx] = .{ line, @field(m, @tagName(line)) };
                    idx += 1;
                },
                .parked, .request_live => {},
            }
        }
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
            const after = snap.committed -| freed;
            return after <= snap.budget and ask <= snap.budget - after;
        }
    }.without;
    if (fits(s, need, 0)) return .admit;
    if (s.classBytes(.parked) > 0 and fits(s, need, s.freeable(.parked))) return .release_parked;
    if (s.classBytes(.request_live) > 0 and fits(s, need, s.freeable(.running))) return .wait;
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

/// What a warm turn already holds. A RAM hot-cache restore hands the slot the entry's KV
/// buffers without allocating another copy, so `available` is already net of them.
pub const WarmPrefix = struct {
    ablated: bool = false,
    /// Prompt rows the hot cache restored. 0 = cold.
    matched_tokens: u64 = 0,
    /// Tokens of capacity the restored buffers hold (`KVCache.residentCapacityTokens`).
    capacity_tokens: u64 = 0,
    /// Did the restore check out its entry (`prefix_cache.upFrontTakeEligible`, or `checkoutRestored`)?
    will_donate: bool = false,
    mtp_on: bool = false,
    /// Recurrent checkpoints a request keeps for the prefix cache.
    checkpoints: u32 = 0,
    /// The prefill moves each checkpoint to SSD as it is produced and frees the RAM copy.
    released: bool = false,
    /// The request takes a thought point mid-decode: one more checkpoint state, held to its commit.
    thought: bool = false,

    pub fn creditedRows(self: WarmPrefix, reserved: u64) u64 {
        if (!self.will_donate) return 0;
        if (self.matched_tokens == 0) return 0;
        return @min(self.capacity_tokens, reserved);
    }

    pub fn grows(self: WarmPrefix, seq: u64) bool {
        if (!self.will_donate or self.matched_tokens == 0) return false;
        return seq > self.capacity_tokens;
    }

    pub fn decodeOutgrows(self: WarmPrefix, seq: u64, reserved: u64) bool {
        if (self.matched_tokens == 0) return false;
        return seq <= self.capacity_tokens and reserved > self.capacity_tokens;
    }
};

comptime {
    var snap: Snapshot = .{ .budget = 10_000, .committed = 0, .by_line = @splat(0) };
    var expected_fixed: u64 = 0;
    var expected_parked: u64 = 0;
    var expected_live: u64 = 0;
    for (std.enums.values(Line), 0..) |line, i| {
        const val: u64 = @as(u64, 1) << @intCast(i);
        snap.by_line[@backingInt(line)] = val;
        snap.committed += val;
        switch (line.class()) {
            .model_fixed => expected_fixed += val,
            .parked => expected_parked += val,
            .request_live => expected_live += val,
        }
    }
    if (snap.modelBill() != expected_fixed) @compileError("Snapshot.modelBill must equal sum of LineClass.model_fixed lines");
    if (snap.freeable(.parked) != expected_parked) @compileError("Snapshot.freeable(.parked) must equal sum of LineClass.parked lines");
    if (snap.freeable(.running) != expected_parked + expected_live) @compileError("Snapshot.freeable(.running) must equal parked + request_live lines");
    if (snap.modelBill() + snap.freeable(.running) != snap.committed) @compileError("Line.class() must partition Snapshot.committed");
}
