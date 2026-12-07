//! Speculative-decoding totals the metrics endpoints export: per drafting mode, the rounds run, tokens
//! drafted and accepted, rounds that drafted nothing, and (a block drafter) how many verifier rows each round
//! carried. They are the sums of the per-request figures `[spec-stats]` logs, added once when a request
//! ends, so the decode loop pays nothing. One `process` for the server; counting does not need `--metrics`.

const std = @import("std");
const spec_kind = @import("spec_kind.zig");

/// What drafted for a request: block drafters (`dspark`, `dfly2`), MTP heads (`mtp`), or legacy DFlash2 (`dflash`).
pub const Mode = enum {
    none,
    dspark,
    mtp,
    dflash,
    dfly2,

    /// A block drafter's mode (DSpark, DFly2): its rounds keep the verifier rows they carried.
    pub fn block(m: Mode) bool {
        return m == .dspark or m == .dfly2;
    }

    /// Maps a drafter `spec_kind.Kind` 1:1 to its telemetry/Prometheus mode label.
    pub fn fromKind(k: spec_kind.Kind) Mode {
        return switch (k) {
            .mtp => .mtp,
            .dspark => .dspark,
            .dfly2 => .dfly2,
            .dflash2 => .dflash,
        };
    }

    /// The speculation paradigm this telemetry mode belongs to.
    pub fn paradigm(m: Mode) spec_kind.SpecParadigm {
        return switch (m) {
            .none => .none,
            .mtp => .autoregressive_mtp,
            .dspark, .dfly2 => .parallel_block,
            .dflash => .legacy_dflash,
        };
    }
};
const exported = @typeInfo(Mode).@"enum".field_names[1..];
const mode_count = exported.len;

const block_drafter_names: []const u8 = blk: {
    var out: []const u8 = "";
    for (@typeInfo(Mode).@"enum".field_names, 0..) |name, value| {
        if (!@as(Mode, @fromBackingInt(@intCast(value))).block()) continue;
        if (out.len != 0) out = out ++ ", ";
        out = out ++ name;
    }
    break :blk out;
};

/// Verifier rows a round can carry: the largest block draft plus the always-committed token, plus a zero bucket.
pub const rows_cap = 18;

/// One request's speculative figures.
pub const Totals = struct {
    /// Rounds that ran a draft and one verify forward.
    rounds: u64 = 0,
    drafted: u64 = 0,
    /// Drafted tokens the verifier kept; the always-committed first token of a round is not counted.
    accepted: u64 = 0,
    /// A block drafter: rounds with one verifier row (inside `rounds`). MTP: planner ticks that ran without a draft (outside it).
    /// A grouped block-drafter request can tick plain slots without ever running a round, so `plain` may be non-zero while `rounds == 0`.
    plain: u64 = 0,

    pub fn acceptance(self: Totals) f64 {
        if (self.drafted == 0) return 0;
        return @as(f64, @floatFromInt(self.accepted)) / @as(f64, @floatFromInt(self.drafted));
    }
};

/// Drafts a mode proposed: its own count when it keeps one, else every round at the draft cap.
pub fn proposed(counted: u64, rounds: u64, cap: u64) u64 {
    return if (counted > 0) counted else rounds * cap;
}

const Counter = std.atomic.Value(u64);

const ModeStats = struct {
    requests: Counter = Counter.init(0),
    rounds: Counter = Counter.init(0),
    drafted: Counter = Counter.init(0),
    accepted: Counter = Counter.init(0),
    plain: Counter = Counter.init(0),
    rows: [rows_cap]Counter = @splat(Counter.init(0)),
};

pub const ModeSnapshot = struct {
    requests: u64 = 0,
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    plain: u64 = 0,
    /// Rounds by verifier rows (the block drafters only: `Mode.block()`).
    rows: [rows_cap]u64 = @splat(0),
};

pub const Snapshot = struct {
    /// Indexed by `Mode` minus one (`none` is not exported).
    modes: [mode_count]ModeSnapshot = @splat(.{}),
};

pub const Stats = struct {
    modes: [mode_count]ModeStats = @splat(.{}),

    /// Adds one finished request. `rows[r]` is the number of its rounds that carried `r` verifier rows.
    /// A request counts when it ran a round or ticked a plain slot: a grouped block-drafter request can
    /// finish with `rounds == 0` and `plain > 0`, and its plain ticks are still speculation worth exporting.
    pub fn record(self: *Stats, mode: Mode, t: Totals, rows: []const u32) void {
        if (mode == .none or (t.rounds == 0 and t.plain == 0)) return;
        const m = &self.modes[@backingInt(mode) - 1];
        _ = m.requests.fetchAdd(1, .monotonic);
        _ = m.rounds.fetchAdd(t.rounds, .monotonic);
        _ = m.drafted.fetchAdd(t.drafted, .monotonic);
        _ = m.accepted.fetchAdd(t.accepted, .monotonic);
        _ = m.plain.fetchAdd(t.plain, .monotonic);
        for (rows[0..@min(rows.len, rows_cap)], 0..) |n, r| if (n > 0) {
            _ = m.rows[r].fetchAdd(n, .monotonic);
        };
    }

    pub fn snapshot(self: *const Stats) Snapshot {
        var s: Snapshot = .{};
        for (&s.modes, &self.modes) |*dst, *src| {
            dst.requests = src.requests.load(.monotonic);
            dst.rounds = src.rounds.load(.monotonic);
            dst.drafted = src.drafted.load(.monotonic);
            dst.accepted = src.accepted.load(.monotonic);
            dst.plain = src.plain.load(.monotonic);
            for (&dst.rows, &src.rows) |*d, *c| d.* = c.load(.monotonic);
        }
        return s;
    }
};

pub var process: Stats = .{};

pub fn writePrometheus(snap: Snapshot, w: *std.Io.Writer) !void {
    inline for (.{
        .{ "sushi:spec_requests_total", "Requests that ran speculative work (a round or a plain tick), by drafting mode", "requests" },
        .{ "sushi:spec_rounds_total", "Speculative rounds (one verify forward each), by drafting mode", "rounds" },
        .{ "sushi:spec_drafted_tokens_total", "Tokens drafted for verification, by drafting mode", "drafted" },
        .{ "sushi:spec_accepted_tokens_total", "Drafted tokens the verifier accepted, by drafting mode", "accepted" },
        .{ "sushi:spec_plain_rounds_total", "Rounds that carried no draft where the engine counts them, by drafting mode", "plain" },
    }) |m| {
        try w.print("# HELP {s} {s}\n# TYPE {s} counter\n", .{ m[0], m[1], m[0] });
        inline for (exported, 0..) |name, i| try w.print("{s}{{mode=\"{s}\"}} {d}\n", .{ m[0], name, @field(snap.modes[i], m[2]) });
        try w.writeAll("\n");
    }
    try w.print("# HELP sushi:spec_rows_total Speculative rounds by verifier rows carried ({s})\n# TYPE sushi:spec_rows_total counter\n", .{block_drafter_names});
    inline for (exported, 0..) |name, i| {
        for (snap.modes[i].rows, 0..) |n, r| if (n > 0) try w.print("sushi:spec_rows_total{{mode=\"{s}\",rows=\"{d}\"}} {d}\n", .{ name, r, n });
    }
    try w.writeAll("\n");
}

/// `"speculative":{...}` as one member of the `/metrics.json` object; `rows` appears for a mode that reports it.
pub fn writeJson(snap: Snapshot, w: *std.Io.Writer) !void {
    try w.writeAll("\"speculative\":{");
    inline for (exported, 0..) |name, i| {
        const m = snap.modes[i];
        try w.print("{s}\"{s}\":{{\"requests\":{d},\"rounds\":{d},\"drafted\":{d},\"accepted\":{d},\"plain_rounds\":{d}", .{ if (i == 0) "" else ",", name, m.requests, m.rounds, m.drafted, m.accepted, m.plain });
        var first = true;
        for (m.rows, 0..) |n, r| if (n > 0) {
            try w.print("{s}\"{d}\":{d}", .{ if (first) ",\"rows\":{" else ",", r, n });
            first = false;
        };
        if (!first) try w.writeAll("}");
        try w.writeAll("}");
    }
    try w.writeAll("}");
}

const testing = std.testing;

test "Stats: a request lands in its mode, and a request with no rounds and no plain is not counted" {
    var s: Stats = .{};
    s.record(.mtp, .{ .rounds = 10, .drafted = 30, .accepted = 21, .plain = 2 }, &.{});
    s.record(.mtp, .{ .rounds = 4, .drafted = 8, .accepted = 5 }, &.{});
    s.record(.dspark, .{ .rounds = 3, .drafted = 12, .accepted = 6, .plain = 1 }, &.{ 0, 0, 1, 2 });
    s.record(.dspark, .{ .rounds = 2, .drafted = 8, .accepted = 7 }, &.{ 0, 0, 0, 2 });
    s.record(.dflash, .{}, &.{});
    s.record(.none, .{ .rounds = 9 }, &.{});
    const snap = s.snapshot();
    const mtp = snap.modes[@backingInt(Mode.mtp) - 1];
    try testing.expectEqual(@as(u64, 2), mtp.requests);
    try testing.expectEqual(@as(u64, 14), mtp.rounds);
    try testing.expectEqual(@as(u64, 38), mtp.drafted);
    try testing.expectEqual(@as(u64, 26), mtp.accepted);
    try testing.expectEqual(@as(u64, 2), mtp.plain);
    const dspark = snap.modes[@backingInt(Mode.dspark) - 1];
    try testing.expectEqual(@as(u64, 2), dspark.requests);
    try testing.expectEqual(@as(u64, 1), dspark.rows[2]);
    try testing.expectEqual(@as(u64, 4), dspark.rows[3]);
    try testing.expectEqual(@as(u64, 0), snap.modes[@backingInt(Mode.dflash) - 1].requests);
}

test "Stats: a grouped plain-only request is recorded, and one with nothing at all is not" {
    var s: Stats = .{};
    // A grouped block-drafter request that ticked plain slots and never ran a round.
    s.record(.dspark, .{ .plain = 5 }, &.{});
    s.record(.dfly2, .{ .rounds = 0, .plain = 0 }, &.{});
    const snap = s.snapshot();
    const dspark = snap.modes[@backingInt(Mode.dspark) - 1];
    try testing.expectEqual(@as(u64, 1), dspark.requests);
    try testing.expectEqual(@as(u64, 0), dspark.rounds);
    try testing.expectEqual(@as(u64, 5), dspark.plain);
    const dfly2 = snap.modes[@backingInt(Mode.dfly2) - 1];
    try testing.expectEqual(@as(u64, 0), dfly2.requests);
    try testing.expectEqual(@as(u64, 0), dfly2.plain);
    // The plain ticks reach both exported surfaces, not just `[spec-stats]`.
    var buf: [8192]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try writePrometheus(snap, &w);
    try testing.expect(std.mem.indexOf(u8, w.buffered(), "sushi:spec_requests_total{mode=\"dspark\"} 1\n") != null);
    try testing.expect(std.mem.indexOf(u8, w.buffered(), "sushi:spec_plain_rounds_total{mode=\"dspark\"} 5\n") != null);
}

test "the Prometheus and JSON renderings carry every counter of every mode" {
    var snap: Snapshot = .{};
    for (&snap.modes, 1..) |*m, i| m.* = .{ .requests = i, .rounds = 10 * i, .drafted = 100 * i, .accepted = 1000 * i, .plain = 7 * i };
    snap.modes[@backingInt(Mode.dspark) - 1].rows[3] = 42;
    snap.modes[@backingInt(Mode.dfly2) - 1].rows[5] = 9;
    var buf: [8192]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try writePrometheus(snap, &w);
    const prom = w.buffered();
    for ([_][]const u8{
        "sushi:spec_requests_total{mode=\"dspark\"} 1\n",
        "sushi:spec_rounds_total{mode=\"mtp\"} 20\n",
        "sushi:spec_drafted_tokens_total{mode=\"dflash\"} 300\n",
        "sushi:spec_accepted_tokens_total{mode=\"mtp\"} 2000\n",
        "sushi:spec_plain_rounds_total{mode=\"dspark\"} 7\n",
        "sushi:spec_rows_total{mode=\"dspark\",rows=\"3\"} 42\n",
        // Hy4-Flash's DFly2 under its own mode, never DSpark's.
        "sushi:spec_requests_total{mode=\"dfly2\"} 4\n",
        "sushi:spec_rows_total{mode=\"dfly2\",rows=\"5\"} 9\n",
    }) |want| try testing.expect(std.mem.indexOf(u8, prom, want) != null);
    try testing.expect(std.mem.indexOf(u8, prom, "rows=\"2\"") == null);
    var json_buf: [4096]u8 = undefined;
    var jw: std.Io.Writer = .fixed(&json_buf);
    try jw.writeAll("{");
    try writeJson(snap, &jw);
    try jw.writeAll("}");
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, jw.buffered(), .{});
    defer parsed.deinit();
    const spec = parsed.value.object.get("speculative").?.object;
    const mtp = spec.get("mtp").?.object;
    try testing.expectEqual(@as(i64, 2), mtp.get("requests").?.integer);
    try testing.expectEqual(@as(i64, 200), mtp.get("drafted").?.integer);
    try testing.expectEqual(@as(i64, 2000), mtp.get("accepted").?.integer);
    try testing.expectEqual(@as(i64, 14), mtp.get("plain_rounds").?.integer);
    try testing.expect(mtp.get("rows") == null);
    try testing.expectEqual(@as(i64, 42), spec.get("dspark").?.object.get("rows").?.object.get("3").?.integer);
    try testing.expectEqual(@as(i64, 9), spec.get("dfly2").?.object.get("rows").?.object.get("5").?.integer);
}

test "the rows metric's help names both block drafters" {
    var snap: Snapshot = .{};
    snap.modes[@backingInt(Mode.dfly2) - 1].rows[2] = 5;
    var buf: [8192]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try writePrometheus(snap, &w);
    const prom = w.buffered();
    try testing.expect(std.mem.indexOf(u8, prom, "sushi:spec_rows_total{mode=\"dfly2\",rows=\"2\"} 5") != null);
    try testing.expect(std.mem.indexOf(u8, prom, "carried (dspark, dfly2)\n") != null);
}

test "proposed: the counted drafts when there are any, else the rounds at their cap" {
    try testing.expectEqual(@as(u64, 21), proposed(21, 10, 4));
    try testing.expectEqual(@as(u64, 40), proposed(0, 10, 4));
}

test "Totals: acceptance is accepted over drafted, and zero with nothing drafted" {
    try testing.expectEqual(@as(f64, 0.75), (Totals{ .rounds = 2, .drafted = 8, .accepted = 6 }).acceptance());
    try testing.expectEqual(@as(f64, 0), (Totals{ .rounds = 2 }).acceptance());
}

test "Mode maps 1:1 with spec_kind.Kind and SpecParadigm" {
    try testing.expectEqual(Mode.mtp, Mode.fromKind(.mtp));
    try testing.expectEqual(Mode.dspark, Mode.fromKind(.dspark));
    try testing.expectEqual(Mode.dfly2, Mode.fromKind(.dfly2));
    try testing.expectEqual(Mode.dflash, Mode.fromKind(.dflash2));
    try testing.expectEqual(spec_kind.SpecParadigm.none, Mode.none.paradigm());
    try testing.expectEqual(spec_kind.SpecParadigm.autoregressive_mtp, Mode.mtp.paradigm());
    try testing.expectEqual(spec_kind.SpecParadigm.parallel_block, Mode.dspark.paradigm());
    try testing.expectEqual(spec_kind.SpecParadigm.parallel_block, Mode.dfly2.paradigm());
    try testing.expectEqual(spec_kind.SpecParadigm.legacy_dflash, Mode.dflash.paradigm());
}
