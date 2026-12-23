//! Opt-in inner-stage repeat hook (`SUSHI_REP_STAGE` / `SUSHI_REP_N`).
//!
//! Default OFF uses one cached atomic load per scope.
//! When active, `enter(stage)` wraps idempotent inner prefill compute dispatches so
//! `core.dispatch` / `core.dispatchGroups` re-issue each dispatch `N` times in-place
//! without a host wait. Device barriers protect shared destinations between copies.
//!
//! Never wrap stages that accumulate into in-place residual buffers, increment atomic
//! counters, or mutate recurrent KV/SSM state without a scratch target.
const std = @import("std");
const kernel_cells = @import("kernel_cells.zig");
const route = @import("tensor/route.zig");

pub const max_repeat_n: u32 = route.max_repeat_n;

pub const Stage = enum(u4) {
    // dsv41
    indexer = 0,
    attn_sparse = 1,
    routed = 2,
    // mistral5
    dsa_index = 3,
    dsa_attend = 4,
    gdp = 5,
    router = 6,
    // qwen4 (qwen4_moe + qwen4_exp parity)
    qsa_index = 7,
    qsa_select = 8,
    qsa_attend = 9,
    gdn = 10,
    hc_prefill = 11,
};

pub fn stageBit(stage: Stage) u16 {
    return @as(u16, 1) << @backingInt(stage);
}

pub fn parseStageName(raw: []const u8) ?Stage {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0) return null;
    inline for (@typeInfo(Stage).@"enum".field_names, @typeInfo(Stage).@"enum".field_values) |name, val| {
        if (std.ascii.eqlIgnoreCase(s, name)) return @fromBackingInt(@intCast(val));
    }
    return null;
}

/// Parses `SUSHI_REP_STAGE` as a single stage name or comma-separated list (`all` enables all).
/// Empty, `0`, `off`, or `none` returns `0` (disabled).
pub fn parseStageMask(raw: ?[]const u8) u16 {
    const v = std.mem.trim(u8, raw orelse return 0, " \t\r\n");
    if (v.len == 0 or std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "none")) {
        return 0;
    }
    var mask: u16 = 0;
    var it = std.mem.splitScalar(u8, v, ',');
    while (it.next()) |tok| {
        const trimmed = std.mem.trim(u8, tok, " \t\r\n");
        if (trimmed.len == 0) continue;
        if (std.ascii.eqlIgnoreCase(trimmed, "all")) {
            return (@as(u16, 1) << @typeInfo(Stage).@"enum".field_names.len) - 1;
        }
        if (parseStageName(trimmed)) |st| {
            mask |= stageBit(st);
        }
    }
    return mask;
}

/// Parses `SUSHI_REP_N` (default `1`, clamped to `1..max_repeat_n`).
pub fn parseRepeatN(raw: ?[]const u8) u32 {
    const v = std.mem.trim(u8, raw orelse return 1, " \t\r\n");
    if (v.len == 0) return 1;
    const n = std.fmt.parseInt(u32, v, 10) catch return 1;
    if (n <= 1) return 1;
    return @min(n, max_repeat_n);
}

pub fn effectiveRepeatCount(mask: u16, n: u32, stage: Stage) u32 {
    if (n <= 1 or (mask & stageBit(stage)) == 0) return 1;
    return @min(n, max_repeat_n);
}

// Encoded atomic state (process-wide cell in `shared_cells.o` so `-Dunits` units share one state):
//   0 => uninitialized
//   1 => disabled (fast path)
//   else => (mask << 8) | n   (n in 2..=64, mask != 0)
fn stateCell() *std.atomic.Value(u32) {
    return &kernel_cells.rep_stage_state_cell.get().cached_state;
}

fn encodeState(mask: u16, n: u32) u32 {
    if (mask == 0 or n <= 1) return 1;
    const clamped = @min(n, max_repeat_n);
    return (@as(u32, mask) << 8) | clamped;
}

fn loadState() u32 {
    const cell = stateCell();
    const s = cell.load(.acquire);
    if (s != 0) return s;
    const stage_raw = std.c.getenv("SUSHI_REP_STAGE");
    const n_raw = std.c.getenv("SUSHI_REP_N");
    const mask = parseStageMask(if (stage_raw) |p| std.mem.span(p) else null);
    const n = parseRepeatN(if (n_raw) |p| std.mem.span(p) else null);
    const enc = encodeState(mask, n);
    cell.store(enc, .release);
    return enc;
}

pub inline fn enabled() bool {
    return loadState() > 1;
}

pub inline fn repeatCount(stage: Stage) u32 {
    const s = loadState();
    if (s <= 1) return 1;
    const mask: u16 = @truncate(s >> 8);
    if ((mask & stageBit(stage)) == 0) return 1;
    return s & 0xff;
}

pub const Guard = struct {
    active: bool,
    prev: u32,

    pub inline fn end(self: Guard) void {
        if (self.active) {
            @branchHint(.unlikely);
            _ = route.setRepStage(self.prev);
        }
    }
};

/// Enters a repeat scope for `stage`. No dispatch changes when `SUSHI_REP_STAGE` is off or doesn't match.
pub inline fn enter(stage: Stage) Guard {
    const n = repeatCount(stage);
    if (n <= 1) return .{ .active = false, .prev = 1 };
    return enterSlow(n);
}

/// Enters a repeat scope with an explicit count (used when a caller already queried `repeatCount`).
pub inline fn enterCount(n: u32) Guard {
    if (n <= 1) return .{ .active = false, .prev = 1 };
    return enterSlow(@min(n, max_repeat_n));
}

fn enterSlow(n: u32) Guard {
    @branchHint(.unlikely);
    return .{ .active = true, .prev = route.setRepStage(n) };
}

pub fn setStateForTest(mask: u16, n: u32) u32 {
    return stateCell().swap(encodeState(mask, n), .acq_rel);
}

pub fn restoreStateForTest(prev: u32) void {
    stateCell().store(prev, .release);
}

test "rep_stage: parses single, comma-separated, case-insensitive, and disabled env values" {
    const t = std.testing;
    try t.expectEqual(@as(u16, 0), parseStageMask(null));
    try t.expectEqual(@as(u16, 0), parseStageMask(""));
    try t.expectEqual(@as(u16, 0), parseStageMask("0"));
    try t.expectEqual(@as(u16, 0), parseStageMask("off"));
    try t.expectEqual(@as(u16, 0), parseStageMask("none"));
    try t.expectEqual(@as(u16, 0), parseStageMask("unknown_stage"));

    try t.expectEqual(stageBit(.indexer), parseStageMask("indexer"));
    try t.expectEqual(stageBit(.qsa_select), parseStageMask(" QSA_SELECT "));
    const multi = parseStageMask("dsa_index, gdp, router, bogus");
    try t.expectEqual(stageBit(.dsa_index) | stageBit(.gdp) | stageBit(.router), multi);

    const all_mask = parseStageMask("all");
    inline for (@typeInfo(Stage).@"enum".field_values) |val| {
        const st: Stage = @fromBackingInt(@intCast(val));
        try t.expect((all_mask & stageBit(st)) != 0);
    }

    // All 12 distinct stage names map cleanly (router is shared between mistral5 & qwen4).
    const names = [_][]const u8{
        "indexer",    "attn_sparse", "routed",
        "dsa_index",  "dsa_attend",  "gdp",
        "router",     "qsa_index",   "qsa_select",
        "qsa_attend", "gdn",         "hc_prefill",
    };
    for (names) |name| {
        try t.expect(parseStageName(name) != null);
    }
}

test "rep_stage: repeat count parsing, clamping, and guard scoping" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 1), parseRepeatN(null));
    try t.expectEqual(@as(u32, 1), parseRepeatN(""));
    try t.expectEqual(@as(u32, 1), parseRepeatN("0"));
    try t.expectEqual(@as(u32, 1), parseRepeatN("-5"));
    try t.expectEqual(@as(u32, 1), parseRepeatN("abc"));
    try t.expectEqual(@as(u32, 1), parseRepeatN("1"));
    try t.expectEqual(@as(u32, 5), parseRepeatN("5"));
    try t.expectEqual(max_repeat_n, parseRepeatN("999"));

    try t.expectEqual(@as(u32, 1), effectiveRepeatCount(0, 5, .indexer));
    try t.expectEqual(@as(u32, 1), effectiveRepeatCount(stageBit(.indexer), 1, .indexer));
    try t.expectEqual(@as(u32, 5), effectiveRepeatCount(stageBit(.indexer), 5, .indexer));
    try t.expectEqual(@as(u32, 1), effectiveRepeatCount(stageBit(.indexer), 5, .routed));

    const prev_state = setStateForTest(stageBit(.qsa_index) | stageBit(.hc_prefill), 5);
    defer restoreStateForTest(prev_state);
    try t.expect(enabled());
    try t.expectEqual(@as(u32, 5), repeatCount(.qsa_index));
    try t.expectEqual(@as(u32, 5), repeatCount(.hc_prefill));
    try t.expectEqual(@as(u32, 1), repeatCount(.qsa_attend));

    const g_off = enter(.qsa_attend);
    try t.expect(!g_off.active);
    g_off.end();

    const g_on = enter(.qsa_index);
    try t.expect(g_on.active);
    try t.expectEqual(@as(u32, 5), route.setRepStage(5));
    g_on.end();
    try t.expectEqual(@as(u32, 1), route.setRepStage(1));
}

test "rep_stage: dry planning and nested error unwind" {
    const plan = @import("tensor/plan/plan_api.zig");
    const saved = plan.current().*;
    defer plan.current().* = saved;
    const prev = route.setRepStage(1);
    defer _ = route.setRepStage(prev);
    {
        const outer = enterCount(3);
        defer outer.end();
        const Probe = struct {
            fn fail() error{Stop}!void {
                const inner = enterCount(6);
                defer inner.end();
                return error.Stop;
            }
        };
        try @import("test_expect.zig").expectError(error.Stop, Probe.fail());
        try std.testing.expectEqual(3, route.setRepStage(3));
    }
    plan.current().* = .{ .mode = .dry };
    const dry = enterCount(64);
    defer dry.end();
    try std.testing.expectEqual(1, route.setRepStage(1));
}

test "rep_stage: suppressed during plan.Mode.real capture" {
    const plan = @import("tensor/plan/plan_api.zig");
    const saved = plan.current().*;
    defer plan.current().* = saved;
    const prev = route.setRepStage(1);
    defer _ = route.setRepStage(prev);
    plan.current().* = .{ .mode = .real };
    const real = enterCount(16);
    defer real.end();
    try std.testing.expectEqual(@as(u32, 1), route.setRepStage(1));
}
