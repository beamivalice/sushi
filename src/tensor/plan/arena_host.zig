//! Unified D97 static-arena lifecycle (per-model narrow arena + shared wide arena), tail-aliasing mount, and RAII
//! narrow/wide execution guards.
//!
//! Eliminates per-architecture copy-paste across all Cooler architectures:
//! - `mount` allocates this load's dedicated per-model narrow arena AND mounts the shared wide arena + optional
//!   resident-gated tail-aliasing with full errdefer rollback (`releaseAliasedLayers` + `narrowArenaDestroy` + `arenaRelease`).
//! - `deinit` ALWAYS unaliases expert layers, destroys the per-model narrow arena, and releases the shared wide arena
//!   holder refcount when `has_arena` is set.
//! - `beginWide()` returns an RAII `WideGuard` whose `deinit()` calls `abortWide()` AND `releaseAliasLease()` on
//!   any early error/abort, and whose `finish()` unwinds the lease if `endWide()` fails while keeping it held across
//!   consecutive successful wide chunks/encodes.
//! - `beginNarrow()` runs on this load's dedicated per-model narrow arena (`beginNarrowOn`), releasing any held tail
//!   alias lease first when not suspended, and returns an RAII `NarrowGuard` that aborts on early exit.
const std = @import("std");
const builtin = @import("builtin");
const shared_cell = @import("../../shared_cell.zig");
const log = @import("../../log.zig");
const core = @import("../core.zig");
const pool_class = @import("../pool_class.zig");
const expert_stream = @import("../../expert_stream.zig");
const plan_api = @import("plan_api.zig");
const region = @import("plan_region.zig");

pub const BorrowMode = enum { all_from_borrow, within_wide };
pub const WideLease = enum { lease, unaliased };

/// Test hook: allow serving `planBuild` to alias decoder slabs even on a resident load so tiny-fixture tests can
/// exercise lent-route paths without artificially forcing SSD streaming.
pub var force_alias_for_test: bool = false;

/// Returns `engine` for tail-aliasing only when experts stream from SSD (`!resident`), or under a test hook.
/// A resident load holds every routed expert in RAM ("routes read no SSD") and already fits the full wide arena
/// inside its static-bill budget; aliasing a resident layer's slabs into the wide arena tail forces SSD reads on
/// wide prefill and a synchronous SSD refill on the next decode tick.
pub fn aliasEngineForServing(engine: ?*expert_stream.Engine) ?*expert_stream.Engine {
    return aliasEngineForServingWith(expert_stream.Engine, engine, false);
}

/// Same as `aliasEngineForServing`, additionally honoring an arch-local `force_alias_for_test` flag in test builds.
pub fn aliasEngineForServingWith(comptime AliasEngine: type, engine: ?*AliasEngine, extra_force: bool) ?*AliasEngine {
    const eng = engine orelse return null;
    if (!eng.plan.resident) return eng;
    if (comptime builtin.is_test) if (force_alias_for_test or extra_force) return eng;
    return null;
}

/// Logs the standard static-arena ready summary after `ArenaHost.mount`.
pub fn logArenaReady(log_tag: []const u8, layout: region.Layout, narrow_bytes: u64, wide_rows: usize) void {
    log.info("{s} arena ready: wide scratch {d} KB, host ring {d} KB x {d}; own narrow {d} KB (wide chunk {d})\n", .{
        log_tag,
        layout.g >> 10,
        layout.h >> 10,
        layout.replicas,
        narrow_bytes >> 10,
        wide_rows,
    });
}

/// Process-wide shared wide-arena tail-alias borrower state (type-erased so production `ArenaHost`
/// shares one canonical slot across all architecture `.o` units).
const SharedTailState = struct {
    owner: ?*anyopaque = null,
    host: ?*anyopaque = null,
};
pub const shared_tail_cell = shared_cell.Shared(SharedTailState, "arena_shared_tail", .{});

/// Production `ArenaHost` wired to `tensor/core.zig`, `plan_api.zig`, and `expert_stream.Engine`.
pub const ArenaHost = Host(core, plan_api, expert_stream.Engine);

/// Parameterized D97 arena host so host-tier unit tests can exercise every fault/rollback path with mock backends
/// without linking MLX, while production code uses `ArenaHost`.
pub fn Host(comptime Core: type, comptime Plan: type, comptime AliasEngine: type) type {
    return struct {
        const Self = @This();
        const is_prod = (Core == core and Plan == plan_api and AliasEngine == expert_stream.Engine);
        var test_tail_state: SharedTailState = .{};

        inline fn tailState() *SharedTailState {
            return if (comptime is_prod) shared_tail_cell.get() else &test_tail_state;
        }

        inline fn sharedTailOwner() ?*AliasEngine {
            const p = tailState().owner orelse return null;
            return @ptrCast(@alignCast(p));
        }

        inline fn setSharedTailOwner(v: ?*AliasEngine) void {
            tailState().owner = if (v) |p| @ptrCast(p) else null;
        }

        inline fn sharedTailHost() ?*Self {
            const p = tailState().host orelse return null;
            return @ptrCast(@alignCast(p));
        }

        inline fn setSharedTailHost(v: ?*Self) void {
            tailState().host = if (v) |p| @ptrCast(p) else null;
        }

        fn unaliasSharedTail() !void {
            const owner_eng = sharedTailOwner() orelse return;
            // Migrate the live owner back onto owned pool slabs BEFORE clearing shared-tail bookkeeping or unbinding
            // the tail, so an OOM during owned-slab allocation leaves the owner cleanly aliased and untouched.
            try owner_eng.unaliasToOwnedPools();
            setSharedTailOwner(null);
            if (sharedTailHost()) |owner_host| {
                owner_host.alias_engine = null;
                owner_host.keep_g = null;
                owner_host.alias_bytes = 0;
                setSharedTailHost(null);
            }
            Core.arenaUnbindTail();
        }

        has_arena: bool = false,
        narrow_arena: ?*Core.NarrowArena = null,
        wide_baseline: ?region.Layout = null,
        wide_baseline_bytes: u64 = 0,
        alias_engine: ?*AliasEngine = null,
        keep_g: ?u64 = null,
        alias_bytes: u64 = 0,

        /// Dedicated per-model narrow arena layout (`[narrow_host_ring x 2 | narrow_scratch]`).
        pub fn narrowLayoutFor(narrow: region.Need, alignment: u64, guard: u64) region.Layout {
            const n = region.withNarrowHeadroom(narrow, alignment);
            return .{
                .g = n.scratch,
                .h = n.host,
                .replicas = 2,
                .alignment = alignment,
                .guard = guard,
            };
        }

        /// Combined shared wide arena layout for narrow + wide/encode envelopes, including any mounted tail-alias reservation.
        pub fn layoutFor(
            self: *const Self,
            narrow: region.Need,
            wide: region.Need,
            alignment: u64,
            guard: u64,
        ) region.Layout {
            const n = region.withNarrowHeadroom(narrow, alignment);
            const w = region.withWideHeadroom(wide, alignment);
            var l: region.Layout = .{
                .g = @max(n.scratch, w.scratch),
                .h = @max(n.host, w.host),
                .replicas = 2,
                .alignment = alignment,
                .guard = guard,
            };
            if (self.keep_g) |keep| {
                l.keep = keep;
                l.g = @max(l.g, keep + self.alias_bytes);
            }
            return l;
        }

        /// Exact Metal bytes this load adds to `gpu_mem.engineHeld().arena` for `(narrow, wide)`:
        /// its own per-model narrow arena (page-rounded) plus the exact delta on the shared wide arena
        /// relative to what was already held before this load mounted (0 when an already-resident model's
        /// shared wide arena covers `wide`).
        pub fn billedArenaBytes(
            self: *const Self,
            narrow: region.Need,
            wide: region.Need,
            alignment: u64,
            guard: u64,
        ) u64 {
            const page: u64 = @max(pool_class.page_bytes, std.heap.pageSize());
            const nl = narrowLayoutFor(narrow, alignment, guard);
            const narrow_bytes: u64 = if (nl.arenaBytes() > 0) std.mem.alignForward(u64, nl.arenaBytes(), page) else 0;
            const wl = self.layoutFor(narrow, wide, alignment, guard);
            const base_wide: ?region.Layout = if (self.has_arena) self.wide_baseline else Core.arenaLayout();
            const base_bytes: u64 = if (self.has_arena) self.wide_baseline_bytes else Core.wideArenaTotal();
            const wide_delta: u64 = if (base_wide) |bw| blk: {
                if (wl.g <= bw.g and wl.h <= bw.h) break :blk 0;
                var merged = wl;
                merged.g = @max(wl.g, bw.g);
                merged.h = @max(wl.h, bw.h);
                break :blk std.mem.alignForward(u64, @max(merged.arenaBytes(), 1), page) -| base_bytes;
            } else std.mem.alignForward(u64, @max(wl.arenaBytes(), 1), page);
            return narrow_bytes + wide_delta;
        }

        /// Exact Metal bytes held by this load's per-model narrow arena (0 if unmounted).
        pub fn narrowBytes(self: *const Self) u64 {
            return if (self.narrow_arena) |na| Core.narrowArenaBytes(na) else 0;
        }

        /// True when at least one expert layer is aliased into the arena's page-aligned tail.
        pub fn aliased(self: *const Self) bool {
            return self.alias_engine != null;
        }

        /// True while the tail past `Layout.keep` is currently leased to the GPU.
        pub fn leaseHeld(_: *const Self) bool {
            return Core.arenaLeaseHeld();
        }

        /// Allocates this load's dedicated per-model narrow arena and mounts the shared wide static arena covering
        /// `narrow` and `wide` envelopes, optionally aliasing eligible expert stream layers (`borrow_from..`) into a
        /// page-aligned tail past narrow scratch (`Layout.keep`). `.within_wide` only aliases layers that fit inside
        /// `wide_g - keep` without growing the arena. Any failure rolls back narrow arena, aliased layers, and the
        /// shared wide arena refcount cleanly.
        pub fn mount(
            self: *Self,
            narrow: region.Need,
            wide: region.Need,
            alignment: u64,
            guard: u64,
            engine: ?*AliasEngine,
            mode: BorrowMode,
        ) !void {
            if (self.has_arena or self.narrow_arena != null or self.alias_engine != null) self.deinit();
            self.keep_g = null;
            self.alias_bytes = 0;
            self.alias_engine = null;
            self.wide_baseline = Core.arenaLayout();
            self.wide_baseline_bytes = Core.wideArenaTotal();

            const narrow_l = narrowLayoutFor(narrow, alignment, guard);
            if (narrow_l.arenaBytes() > 0) {
                self.narrow_arena = try Core.narrowArenaCreate(narrow_l);
            }
            errdefer {
                if (self.narrow_arena) |na| {
                    Core.narrowArenaDestroy(na) catch {};
                    self.narrow_arena = null;
                }
                self.wide_baseline = null;
                self.wide_baseline_bytes = 0;
            }

            const base_l = self.layoutFor(narrow, wide, alignment, guard);
            // Tail aliasing is only claimed by the first load creating the shared wide arena. Any second load
            // (streamed or resident) beside an already-mounted wide arena falls back cleanly to unaliased sharing
            // (or unaliases the existing tail owner first if it needs to grow the shared wide arena).
            const allow_alias = self.wide_baseline == null;
            if (allow_alias) if (engine) |eng| if (eng.borrow_from < eng.layers.len) {
                const narrow_g = region.withNarrowHeadroom(narrow, alignment).scratch;
                const page: u64 = @max(std.heap.pageSize(), std.heap.page_size_max);
                const h_bytes = base_l.h * base_l.replicas;
                const tail_off = std.mem.alignForward(u64, h_bytes + narrow_g, page);
                const keep = tail_off - h_bytes;
                const budget: ?u64 = switch (mode) {
                    .all_from_borrow => null,
                    .within_wide => base_l.g -| keep,
                };
                const ap = eng.aliasPlan(eng.borrow_from, budget);
                if (ap.total_bytes > 0) {
                    self.keep_g = keep;
                    self.alias_bytes = ap.total_bytes;
                    errdefer {
                        self.keep_g = null;
                        self.alias_bytes = 0;
                    }
                    try Core.arenaFor(self.layoutFor(narrow, wide, alignment, guard));
                    self.has_arena = true;
                    errdefer {
                        Core.arenaRelease() catch {};
                        self.has_arena = false;
                    }
                    const tail = try Core.arenaBindTail();
                    errdefer Core.arenaUnbindTail();
                    const installed = eng.installAliasedLayers(eng.borrow_from, tail) catch |e| {
                        eng.releaseAliasedLayers();
                        return e;
                    };
                    if (installed > 0) {
                        self.alias_engine = eng;
                        setSharedTailOwner(eng);
                        setSharedTailHost(self);
                        return;
                    }
                    // No layer was aliased: unbind and drop the keep-mapped arena, then fall back to an unaliased
                    // arena so `Layout.keep` is never left stranded without an alias owner to manage its lease.
                    Core.arenaUnbindTail();
                    Core.arenaRelease() catch {};
                    self.has_arena = false;
                    self.keep_g = null;
                    self.alias_bytes = 0;
                }
            };
            if (self.wide_baseline) |bw| {
                if (bw.keep != null and (base_l.g > bw.g or base_l.h > bw.h)) {
                    try unaliasSharedTail();
                }
            }
            try Core.arenaFor(base_l);
            self.has_arena = true;
        }

        /// Unaliases any tail-aliased expert layers (returning any held lease and unbinding the tail claim first),
        /// destroys this host's per-model narrow arena, and releases this host's shared wide arena holder refcount.
        /// Safe to call on an unmounted host and idempotent.
        pub fn deinit(self: *Self) void {
            if (self.alias_engine) |eng| {
                if (sharedTailOwner() == eng) setSharedTailOwner(null);
                if (sharedTailHost() == self) setSharedTailHost(null);
                eng.releaseAliasedLayers();
                Core.arenaUnbindTail();
                self.alias_engine = null;
            } else if (sharedTailHost() == self) {
                setSharedTailHost(null);
            }
            if (self.narrow_arena) |na| {
                Core.narrowArenaDestroy(na) catch |e| {
                    if (Core == core) log.warn("[plan] the narrow arena stays: {t}\n", .{e});
                };
                self.narrow_arena = null;
            }
            if (self.has_arena) {
                Core.arenaRelease() catch |e| {
                    if (Core == core) log.warn("[plan] the arena stays: {t}\n", .{e});
                };
                self.has_arena = false;
            }
            self.wide_baseline = null;
            self.wide_baseline_bytes = 0;
            self.keep_g = null;
            self.alias_bytes = 0;
        }

        /// Acquires the wide-arena tail lease when aliased (either owned by this host or by a co-resident tail owner).
        pub fn acquireAliasLease(self: *const Self) !void {
            if (self.alias_engine orelse sharedTailOwner()) |eng| try eng.acquireAliasLease();
        }

        /// Returns the wide-arena tail lease and refills aliased expert layers when aliased; no-op when unaliased.
        pub fn releaseAliasLease(self: *const Self) !void {
            if (self.alias_engine orelse sharedTailOwner()) |eng| try eng.releaseAliasLease();
        }

        fn beginNarrowCore(self: *const Self) !void {
            if (self.narrow_arena) |na| return Core.beginNarrowOn(na);
            return Core.beginNarrow();
        }

        /// Begins a planned wide execution on the shared wide arena, acquiring the tail alias lease if aliased.
        /// Refused immediately (without touching any tail lease) if another execution is active or suspended.
        /// Always pair with `defer wide.deinit();` and call `try wide.finish();` on the success path:
        /// any early exit automatically runs `abortWide()` followed by `releaseAliasLease()`.
        pub fn beginWide(self: *const Self) !WideGuard {
            return self.beginWideBand(0);
        }

        /// `beginWide` placing scratch asks of at most `band_limit` bytes in the region's top band (`Split`).
        pub fn beginWideBand(self: *const Self, band_limit: u64) !WideGuard {
            return self.beginWideBandWith(band_limit, .lease);
        }

        /// `beginWideBand` with explicit tail-lease policy: `.unaliased` skips `acquireAliasLease()` and relies on
        /// the arena's `Layout.keep` ceiling so any ask past the unaliased prefix fails with `PlanNeedsLease`
        /// instead of touching borrowed expert slabs.
        pub fn beginWideBandWith(self: *const Self, band_limit: u64, lease: WideLease) !WideGuard {
            if (Plan.current().mode != .off or Core.isSuspended()) {
                try Core.beginWideBand(band_limit);
                return Core.refusing("an execution begun inside a recording or another execution", error.TensorUnsupported);
            }
            switch (lease) {
                .lease => {
                    try self.acquireAliasLease();
                    errdefer self.releaseAliasLease() catch {};
                    try Core.beginWideBand(band_limit);
                    return .{ .host = self, .active = true, .release_on_abort = true };
                },
                .unaliased => {
                    const had_lease = self.leaseHeld();
                    errdefer if (had_lease) self.releaseAliasLease() catch {};
                    try Core.beginWideBand(band_limit);
                    return .{ .host = self, .active = true, .release_on_abort = had_lease };
                },
            }
        }

        /// Begins a planned narrow execution on this host's dedicated per-model narrow arena, ALWAYS releasing any
        /// held tail alias lease first when no outer execution is suspended.
        /// Always pair with `defer narrow.deinit();` and call `try narrow.finish();` on the success path.
        pub fn beginNarrow(self: *const Self) !NarrowGuard {
            if (Plan.current().mode != .off) {
                try self.beginNarrowCore();
                return Core.refusing("an execution begun inside a recording or another execution", error.TensorUnsupported);
            }
            if (!Core.isSuspended()) try self.releaseAliasLease();
            try self.beginNarrowCore();
            return .{ .active = true };
        }

        /// RAII guard for a wide arena execution. Keeps the tail lease held across consecutive successful wide
        /// executions (`finish()` succeeds), and ALWAYS releases the tail lease on abort (`deinit()` while active)
        /// or on `endWide()` failure.
        pub const WideGuard = struct {
            host: *const Self,
            active: bool = false,
            release_on_abort: bool = true,

            /// Commits the wide execution (`endWide`). On `endWide` failure (e.g. `PlanEscape`), releases the tail
            /// lease when held/acquired so a failed execution never leaves expert layers stuck borrowed.
            pub fn finish(self: *WideGuard) !void {
                if (!self.active) return;
                self.active = false;
                errdefer if (self.release_on_abort) self.host.releaseAliasLease() catch {};
                try Core.endWide();
            }

            /// Explicitly aborts the wide execution and releases any held tail lease. Idempotent.
            pub fn abort(self: *WideGuard) void {
                self.deinit();
            }

            /// Unwinds an unfinished wide execution (`abortWide` first so `plan.arenaActive()` clears, then
            /// `releaseAliasLease` if a lease was held/acquired). No-op after `finish()` or prior `abort()`/`deinit()`.
            pub fn deinit(self: *WideGuard) void {
                if (!self.active) return;
                self.active = false;
                Core.abortWide();
                if (self.release_on_abort) self.host.releaseAliasLease() catch {};
            }
        };

        /// RAII guard for a narrow arena execution.
        pub const NarrowGuard = struct {
            active: bool = false,

            pub fn finish(self: *NarrowGuard) !void {
                if (!self.active) return;
                self.active = false;
                try Core.endNarrow();
            }

            pub fn abort(self: *NarrowGuard) void {
                self.deinit();
            }

            pub fn deinit(self: *NarrowGuard) void {
                if (!self.active) return;
                self.active = false;
                Core.abortNarrow();
            }
        };
    };
}
