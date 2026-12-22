//! Canonical narrow-vs-wide & drafter arena dispatch gate shared across all 4 Cooler architectures
//! (`dsv41`, `mistral5`, `qwen4`, `step5`).
//!
//! Unifies:
//! - `ExecKind` (`.narrow` vs `.wide`) and `narrowForwardFits` so every arch gates narrow arena entry
//!   identically on row width, KV quantization match, and vision-splice absence;
//! - `ArenaGuard` / `enterArena` so forwards, drafters (`runDraftLimit`, `runDraftBatch`, `runSyncCommitted`),
//!   and verify/finish paths (`runVerify`, `runFinishVerify`) never bypass the D97 arena onto a sealed pool;
//! - `logArenaRefusal` distinguishing narrow vs wide refusals consistently when `core.refused_wide` latches.
const std = @import("std");
const log = @import("../../log.zig");
const core = @import("../core.zig");
const arena_host = @import("arena_host.zig");

pub const ExecKind = enum { narrow, wide };

/// Parameters governing whether a forward / verify / sync call fits on the per-model narrow arena.
pub const ForwardGate = struct {
    rows: usize,
    max_narrow: usize,
    kv_matches: bool = true,
    has_vision: bool = false,
};

/// Canonical narrow-vs-wide predicate shared across all Cooler architectures.
pub fn narrowForwardFits(gate: ForwardGate) bool {
    if (gate.has_vision or !gate.kv_matches) return false;
    return gate.rows >= 1 and gate.rows <= gate.max_narrow;
}

/// Maps `gate` to `.narrow` when it fits the per-model narrow envelope and `.wide` otherwise.
pub fn execKindFor(gate: ForwardGate) ExecKind {
    return if (narrowForwardFits(gate)) .narrow else .wide;
}

/// Unified RAII guard over either `HostType.NarrowGuard` or `HostType.WideGuard`.
/// Always pair with `defer guard.deinit();` and call `try guard.finish();` on success.
pub fn ArenaGuard(comptime HostType: type) type {
    return struct {
        const Self = @This();

        inner: union(enum) {
            none,
            narrow: HostType.NarrowGuard,
            wide: HostType.WideGuard,
        } = .none,

        pub fn activeKind(self: *const Self) ?ExecKind {
            return switch (self.inner) {
                .none => null,
                .narrow => .narrow,
                .wide => .wide,
            };
        }

        pub fn isActive(self: *const Self) bool {
            return self.inner != .none;
        }

        pub fn finish(self: *Self) !void {
            switch (self.inner) {
                .none => {},
                .narrow => |*g| {
                    defer self.inner = .none;
                    try g.finish();
                },
                .wide => |*g| {
                    defer self.inner = .none;
                    try g.finish();
                },
            }
        }

        pub fn abort(self: *Self) void {
            self.deinit();
        }

        pub fn deinit(self: *Self) void {
            switch (self.inner) {
                .none => {},
                .narrow => |*g| g.deinit(),
                .wide => |*g| g.deinit(),
            }
            self.inner = .none;
        }
    };
}

/// Production guard backed by `arena_host.ArenaHost`.
pub const Guard = ArenaGuard(arena_host.ArenaHost);

/// Enters either the narrow arena (`.narrow`) or the shared wide arena with optional `band_limit` (`.wide`)
/// on any `arena_host.Host(...)` instance.
pub fn enterArenaOn(
    comptime HostType: type,
    host: *const HostType,
    kind: ExecKind,
    band_limit: u64,
) !ArenaGuard(HostType) {
    return switch (kind) {
        .narrow => .{ .inner = .{ .narrow = try host.beginNarrow() } },
        .wide => .{ .inner = .{ .wide = try host.beginWideBand(band_limit) } },
    };
}

/// Production entry helper on `arena_host.ArenaHost`.
pub fn enterArena(host: *const arena_host.ArenaHost, kind: ExecKind, band_limit: u64) !Guard {
    return enterArenaOn(arena_host.ArenaHost, host, kind, band_limit);
}

/// Formats a narrow or wide arena refusal message into `buf`. Pure helper for unit tests and logging.
pub fn formatArenaRefusal(
    buf: []u8,
    log_tag: []const u8,
    rows: usize,
    at: usize,
    region_rows: usize,
    refused: core.WideRefusal,
) std.fmt.BufPrintError![]const u8 {
    if (refused.narrow) {
        return std.fmt.bufPrint(
            buf,
            "{s} a narrow execution of {d} rows at {d} asked {d} KB of the narrow region's {s}, past the {d} KB the load holds",
            .{
                log_tag,
                rows,
                at,
                refused.asked >> 10,
                if (refused.host) "host ring" else "scratch",
                refused.room >> 10,
            },
        );
    }
    return std.fmt.bufPrint(
        buf,
        "{s} a forward of {d} rows at {d} asked {d} KB of the region's {s}, past the {d} KB the load holds (measured at {d}-row chunks)",
        .{
            log_tag,
            rows,
            at,
            refused.asked >> 10,
            if (refused.host) "host ring" else "scratch",
            refused.room >> 10,
            region_rows,
        },
    );
}

/// Logs a narrow or wide arena overflow refusal when `core.refused_wide` is latched and returns `true`.
pub fn logArenaRefusal(log_tag: []const u8, rows: usize, at: usize, region_rows: usize) bool {
    const r = core.refusedWide() orelse return false;
    var buf: [384]u8 = undefined;
    if (formatArenaRefusal(&buf, log_tag, rows, at, region_rows, r)) |line| {
        log.err("{s}\n", .{line});
    } else |_| {
        log.err("{s} {s} execution refused: asked {d} KB past {d} KB\n", .{
            log_tag,
            if (r.narrow) "narrow" else "wide",
            r.asked >> 10,
            r.room >> 10,
        });
    }
    return true;
}

test "plan dispatch: narrowForwardFits and execKindFor gate rows, KV match, and vision uniformly" {
    const t = std.testing;
    try t.expect(narrowForwardFits(.{ .rows = 1, .max_narrow = 1 }));
    try t.expectEqual(ExecKind.narrow, execKindFor(.{ .rows = 1, .max_narrow = 1 }));
    try t.expect(!narrowForwardFits(.{ .rows = 0, .max_narrow = 16 }));
    try t.expect(!narrowForwardFits(.{ .rows = 2, .max_narrow = 1 }));
    try t.expectEqual(ExecKind.wide, execKindFor(.{ .rows = 2, .max_narrow = 1 }));
    try t.expect(narrowForwardFits(.{ .rows = 16, .max_narrow = 16 }));
    try t.expect(!narrowForwardFits(.{ .rows = 17, .max_narrow = 16 }));
    try t.expect(!narrowForwardFits(.{ .rows = 1, .max_narrow = 16, .kv_matches = false }));
    try t.expect(!narrowForwardFits(.{ .rows = 1, .max_narrow = 16, .has_vision = true }));
    try t.expectEqual(ExecKind.wide, execKindFor(.{ .rows = 1, .max_narrow = 16, .kv_matches = false }));
    try t.expectEqual(ExecKind.wide, execKindFor(.{ .rows = 1, .max_narrow = 16, .has_vision = true }));
}

test "plan dispatch: formatArenaRefusal distinguishes narrow vs wide scratch and host ring refusals" {
    const t = std.testing;
    var buf: [384]u8 = undefined;
    const narrow_s = try formatArenaRefusal(&buf, "[plan]", 9, 42, 512, .{ .asked = 4096 << 10, .room = 2048 << 10, .host = false, .narrow = true });
    try t.expectEqualStrings(
        "[plan] a narrow execution of 9 rows at 42 asked 4096 KB of the narrow region's scratch, past the 2048 KB the load holds",
        narrow_s,
    );
    const narrow_h = try formatArenaRefusal(&buf, "[plan]", 4, 10, 512, .{ .asked = 512 << 10, .room = 256 << 10, .host = true, .narrow = true });
    try t.expectEqualStrings(
        "[plan] a narrow execution of 4 rows at 10 asked 512 KB of the narrow region's host ring, past the 256 KB the load holds",
        narrow_h,
    );
    const wide_s = try formatArenaRefusal(&buf, "[plan]", 64, 128, 512, .{ .asked = 8192 << 10, .room = 4096 << 10, .host = false, .narrow = false });
    try t.expectEqualStrings(
        "[plan] a forward of 64 rows at 128 asked 8192 KB of the region's scratch, past the 4096 KB the load holds (measured at 512-row chunks)",
        wide_s,
    );
}

test "plan dispatch: enterArenaOn dispatches narrow and wide guards with clean finish and abort unwind" {
    const t = std.testing;
    const MockHost = struct {
        narrow_begins: *usize,
        narrow_finishes: *usize,
        narrow_aborts: *usize,
        wide_begins: *usize,
        wide_finishes: *usize,
        wide_aborts: *usize,
        last_band: *u64,

        pub const NarrowGuard = struct {
            finishes: *usize,
            aborts: *usize,
            active: bool = true,
            pub fn finish(self: *@This()) !void {
                if (!self.active) return;
                self.active = false;
                self.finishes.* += 1;
            }
            pub fn deinit(self: *@This()) void {
                if (!self.active) return;
                self.active = false;
                self.aborts.* += 1;
            }
        };

        pub const WideGuard = struct {
            finishes: *usize,
            aborts: *usize,
            active: bool = true,
            pub fn finish(self: *@This()) !void {
                if (!self.active) return;
                self.active = false;
                self.finishes.* += 1;
            }
            pub fn deinit(self: *@This()) void {
                if (!self.active) return;
                self.active = false;
                self.aborts.* += 1;
            }
        };

        pub fn beginNarrow(self: *const @This()) !NarrowGuard {
            self.narrow_begins.* += 1;
            return .{ .finishes = self.narrow_finishes, .aborts = self.narrow_aborts };
        }

        pub fn beginWideBand(self: *const @This(), band_limit: u64) !WideGuard {
            self.wide_begins.* += 1;
            self.last_band.* = band_limit;
            return .{ .finishes = self.wide_finishes, .aborts = self.wide_aborts };
        }
    };

    var nb: usize = 0;
    var nf: usize = 0;
    var na: usize = 0;
    var wb: usize = 0;
    var wf: usize = 0;
    var wa: usize = 0;
    var band: u64 = 0;
    const host: MockHost = .{
        .narrow_begins = &nb,
        .narrow_finishes = &nf,
        .narrow_aborts = &na,
        .wide_begins = &wb,
        .wide_finishes = &wf,
        .wide_aborts = &wa,
        .last_band = &band,
    };

    {
        var g = try enterArenaOn(MockHost, &host, .narrow, 123);
        defer g.deinit();
        try t.expectEqual(@as(?ExecKind, .narrow), g.activeKind());
        try g.finish();
        try t.expect(!g.isActive());
    }
    try t.expectEqual(@as(usize, 1), nb);
    try t.expectEqual(@as(usize, 1), nf);
    try t.expectEqual(@as(usize, 0), na);

    {
        var g = try enterArenaOn(MockHost, &host, .wide, 4096);
        defer g.deinit();
        try t.expectEqual(@as(?ExecKind, .wide), g.activeKind());
        try t.expectEqual(@as(u64, 4096), band);
        // Drop without finish -> must abort cleanly.
    }
    try t.expectEqual(@as(usize, 1), wb);
    try t.expectEqual(@as(usize, 0), wf);
    try t.expectEqual(@as(usize, 1), wa);
}
