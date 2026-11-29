//! Unified D97 static-arena lifecycle, tail-aliasing mount, and RAII narrow/wide execution guards.
//!
//! Eliminates the per-architecture copy-paste bug class across DS41, Qwen4, and Hy4-Flash:
//! - `mount` performs the single canonical D97 arena allocation + optional resident-gated tail-aliasing with full
//!   errdefer rollback (`releaseAliasedLayers` + `arenaRelease`).
//! - `deinit` ALWAYS unaliases expert layers and releases the arena holder refcount when `has_arena` is set.
//! - `beginWide()` returns an RAII `WideGuard` whose `deinit()` calls `abortWide()` AND `releaseAliasLease()` on
//!   any early error/abort, and whose `finish()` unwinds the lease if `endWide()` fails while keeping it held across
//!   consecutive successful wide chunks/encodes.
//! - `beginNarrow()` ALWAYS releases any held tail alias lease before calling `beginNarrow()`, and returns an RAII
//!   `NarrowGuard` that aborts on early exit.
const std = @import("std");
const builtin = @import("builtin");
const log = @import("../../log.zig");
const core = @import("../core.zig");
const expert_stream = @import("../../expert_stream.zig");
const plan_api = @import("plan_api.zig");
const region = @import("plan_region.zig");

pub const BorrowMode = enum { all_from_borrow, within_wide };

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

/// Production `ArenaHost` wired to `tensor/core.zig`, `plan_api.zig`, and `expert_stream.Engine`.
pub const ArenaHost = Host(core, plan_api, expert_stream.Engine);

/// Parameterized D97 arena host so host-tier unit tests can exercise every fault/rollback path with mock backends
/// without linking MLX, while production code uses `ArenaHost`.
pub fn Host(comptime Core: type, comptime Plan: type, comptime AliasEngine: type) type {
    return struct {
        const Self = @This();

        has_arena: bool = false,
        alias_engine: ?*AliasEngine = null,
        keep_g: ?u64 = null,
        alias_bytes: u64 = 0,

        /// Combined arena layout for narrow + wide/encode envelopes, including any mounted tail-alias reservation.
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

        /// True when at least one expert layer is aliased into the arena's page-aligned tail.
        pub fn aliased(self: *const Self) bool {
            return self.alias_engine != null;
        }

        /// True while the tail past `Layout.keep` is currently leased to the GPU.
        pub fn leaseHeld(_: *const Self) bool {
            return Core.arenaLeaseHeld();
        }

        /// Allocates the shared static arena covering `narrow` and `wide` envelopes, optionally aliasing eligible
        /// expert stream layers (`borrow_from..`) into a page-aligned tail past narrow scratch (`Layout.keep`).
        /// `.within_wide` only aliases layers that fit inside `wide_g - keep` without growing the arena.
        /// Any failure rolls back both aliased layers and the arena refcount cleanly.
        pub fn mount(
            self: *Self,
            narrow: region.Need,
            wide: region.Need,
            alignment: u64,
            guard: u64,
            engine: ?*AliasEngine,
            mode: BorrowMode,
        ) !void {
            if (self.has_arena or self.alias_engine != null) self.deinit();
            self.keep_g = null;
            self.alias_bytes = 0;
            self.alias_engine = null;
            const base_l = self.layoutFor(narrow, wide, alignment, guard);
            if (engine) |eng| if (eng.borrow_from < eng.layers.len) {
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
            try Core.arenaFor(base_l);
            self.has_arena = true;
        }

        /// Unaliases any tail-aliased expert layers (returning any held lease and unbinding the tail claim first)
        /// and releases this host's arena holder refcount. Safe to call on an unmounted host and idempotent.
        pub fn deinit(self: *Self) void {
            if (self.alias_engine) |eng| {
                eng.releaseAliasedLayers();
                Core.arenaUnbindTail();
                self.alias_engine = null;
            }
            if (self.has_arena) {
                Core.arenaRelease() catch |e| {
                    if (Core == core) log.warn("[plan] the arena stays: {t}\n", .{e});
                };
                self.has_arena = false;
            }
            self.keep_g = null;
            self.alias_bytes = 0;
        }

        /// Acquires the wide-arena tail lease when aliased; no-op when unaliased.
        pub fn acquireAliasLease(self: *const Self) !void {
            if (self.alias_engine) |eng| try eng.acquireAliasLease();
        }

        /// Returns the wide-arena tail lease and refills aliased expert layers when aliased; no-op when unaliased.
        pub fn releaseAliasLease(self: *const Self) !void {
            if (self.alias_engine) |eng| try eng.releaseAliasLease();
        }

        /// Begins a planned wide execution on the arena, acquiring the tail alias lease if aliased.
        /// Always pair with `defer wide.deinit();` and call `try wide.finish();` on the success path:
        /// any early exit automatically runs `abortWide()` followed by `releaseAliasLease()`.
        pub fn beginWide(self: *const Self) !WideGuard {
            if (Plan.session.mode != .off) {
                try Core.beginWide();
                return Core.refusing("an execution begun inside a recording or another execution", error.TensorUnsupported);
            }
            try self.acquireAliasLease();
            errdefer self.releaseAliasLease() catch {};
            try Core.beginWide();
            return .{ .host = self, .active = true };
        }

        /// Begins a planned narrow execution on the arena, ALWAYS releasing any held tail alias lease first.
        /// Always pair with `defer narrow.deinit();` and call `try narrow.finish();` on the success path.
        pub fn beginNarrow(self: *const Self) !NarrowGuard {
            if (Plan.session.mode != .off) {
                try Core.beginNarrow();
                return Core.refusing("an execution begun inside a recording or another execution", error.TensorUnsupported);
            }
            try self.releaseAliasLease();
            try Core.beginNarrow();
            return .{ .active = true };
        }

        /// RAII guard for a wide arena execution. Keeps the tail lease held across consecutive successful wide
        /// executions (`finish()` succeeds), and ALWAYS releases the tail lease on abort (`deinit()` while active)
        /// or on `endWide()` failure.
        pub const WideGuard = struct {
            host: *const Self,
            active: bool = false,

            /// Commits the wide execution (`endWide`). On `endWide` failure (e.g. `PlanEscape`), releases the tail
            /// lease so a failed execution never leaves expert layers stuck borrowed.
            pub fn finish(self: *WideGuard) !void {
                if (!self.active) return;
                self.active = false;
                errdefer self.host.releaseAliasLease() catch {};
                try Core.endWide();
            }

            /// Explicitly aborts the wide execution and releases any held tail lease. Idempotent.
            pub fn abort(self: *WideGuard) void {
                self.deinit();
            }

            /// Unwinds an unfinished wide execution (`abortWide` first so `plan.arenaActive()` clears, then
            /// `releaseAliasLease`). No-op after `finish()` or prior `abort()`/`deinit()`.
            pub fn deinit(self: *WideGuard) void {
                if (!self.active) return;
                self.active = false;
                Core.abortWide();
                self.host.releaseAliasLease() catch {};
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
