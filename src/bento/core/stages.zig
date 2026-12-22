const std = @import("std");
const host = @import("tensor_host");
const timeline = host.timeline;
const use_shared = @hasDecl(host, "shared_cell") and @hasDecl(host, "unit_split") and host.unit_split.units_enabled;

pub const Stage = enum { read, hessian, prep, target, factor, wait, scale, feedback, search, pack };

const count = std.enums.values(Stage).len;

pub const Stages = struct {
    ns: [count]u64 = @splat(0),
    /// The part of each stage spent blocked on the GPU; the rest is host time.
    blocked: [count]u64 = @splat(0),

    pub fn add(self: *Stages, stage: Stage, ns: u64) void {
        _ = @atomicRmw(u64, &self.ns[@intFromEnum(stage)], .Add, ns, .monotonic);
    }

    pub fn get(self: *const Stages, stage: Stage) u64 {
        return self.ns[@intFromEnum(stage)];
    }

    pub fn total(self: *const Stages) u64 {
        var sum: u64 = 0;
        for (self.ns) |v| sum += v;
        return sum;
    }

    pub fn merge(self: *Stages, other: *const Stages) void {
        for (other.ns, 0..) |v, i| _ = @atomicRmw(u64, &self.ns[i], .Add, v, .monotonic);
        for (other.blocked, 0..) |v, i| _ = @atomicRmw(u64, &self.blocked[i], .Add, v, .monotonic);
    }

    pub fn write(self: *const Stages, w: *std.Io.Writer) std.Io.Writer.Error!void {
        for (std.enums.values(Stage), 0..) |stage, i| {
            try w.print("{s}{s} {d:.1}s", .{ if (i == 0) "" else ", ", @tagName(stage), @as(f64, @floatFromInt(self.get(stage))) / 1e9 });
            const b = self.blocked[i];
            if (b > 0) try w.print(" (GPU {d:.1}s)", .{@as(f64, @floatFromInt(b)) / 1e9});
        }
    }
};

/// This thread's time blocked on GPU results; a lap charges its share to `Stages.blocked`.
pub const gpu_wait_ns_cell = if (use_shared)
    host.shared_cell.SharedThreadLocalOwned(.bento_codecs, u64, "bento_stages_gpu_wait_ns", 0)
else
    struct {
        threadlocal var storage: u64 = 0;
        pub inline fn get() *u64 {
            return &storage;
        }
        pub inline fn keep() void {}
    };

/// Active encoder layer on this thread for timeline attribution (`-1` when outside a trunk layer).
pub const current_layer_cell = if (use_shared)
    host.shared_cell.SharedThreadLocalOwned(.bento_codecs, i32, "bento_stages_current_layer", -1)
else
    struct {
        threadlocal var storage: i32 = -1;
        pub inline fn get() *i32 {
            return &storage;
        }
        pub inline fn keep() void {}
    };

pub inline fn currentLayer() i32 {
    return current_layer_cell.get().*;
}

pub const LayerScope = struct {
    prev: i32,

    pub fn enter(layer: i32) LayerScope {
        const slot = current_layer_cell.get();
        const prev = slot.*;
        slot.* = layer;
        return .{ .prev = prev };
    }

    pub fn exit(self: LayerScope) void {
        current_layer_cell.get().* = self.prev;
    }
};

pub fn waitedSince(t0: u64) void {
    gpu_wait_ns_cell.get().* += nowNs() - t0;
}

pub fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub const Lap = struct {
    last: u64,
    last_blocked: u64,
    stages: ?*Stages,
    /// `CLOCK_UPTIME_RAW` timestamp of the lap start when `timeline.enabled()` is true (0 otherwise).
    trace_ts: u64 = 0,
    layer: i32 = -1,

    pub fn start(stages: ?*Stages) Lap {
        const trace_on = stages != null and timeline.enabled();
        return .{
            .last = if (stages != null) nowNs() else 0,
            .last_blocked = gpu_wait_ns_cell.get().*,
            .stages = stages,
            .trace_ts = if (trace_on) timeline.nowNs() else 0,
            .layer = if (trace_on) current_layer_cell.get().* else -1,
        };
    }

    /// Restart the lap without charging any stage: the time between was charged elsewhere.
    pub fn skip(self: *Lap) void {
        if (self.stages != null) {
            self.last = nowNs();
            if (timeline.enabled()) self.trace_ts = timeline.nowNs();
        }
        self.last_blocked = gpu_wait_ns_cell.get().*;
    }

    pub fn mark(self: *Lap, stage: Stage) void {
        const s = self.stages orelse return;
        const now = nowNs();
        const dur_ns = now - self.last;
        const wait_now = gpu_wait_ns_cell.get().*;
        const blocked_delta = wait_now - self.last_blocked;
        s.add(stage, dur_ns);
        _ = @atomicRmw(u64, &s.blocked[@intFromEnum(stage)], .Add, blocked_delta, .monotonic);
        if (timeline.enabled()) {
            const end_ts = timeline.nowNs();
            const start_ts = if (self.trace_ts != 0) self.trace_ts else (end_ts -| dur_ns);
            const trace_dur = if (self.trace_ts != 0) end_ts -| self.trace_ts else dur_ns;
            const layer = if (self.layer >= 0) self.layer else current_layer_cell.get().*;
            timeline.recordBentoStage(@tagName(stage), layer, start_ts, trace_dur, blocked_delta, 0);
            self.trace_ts = end_ts;
        }
        self.last = now;
        self.last_blocked = wait_now;
    }
};

test "stages: laps land in their stage and total sums them" {
    var s = Stages{};
    var lap = Lap.start(&s);
    lap.mark(.scale);
    try std.testing.expectEqual(s.get(.scale), s.total());
    try std.testing.expectEqual(@as(u64, 0), s.get(.search));
    var other = Stages{};
    other.add(.search, 7);
    s.merge(&other);
    try std.testing.expectEqual(s.get(.scale) + 7, s.total());
    var none = Lap.start(null);
    none.mark(.read);
}

test "stages: Lap.mark emits bento.stage timeline spans with layer and gpu_blocked_ns when enabled" {
    const t = std.testing;
    var tmp_dir = t.tmpDir(.{});
    defer tmp_dir.cleanup();

    var path_buf: [512]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp_dir.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(dir_path);
    const slice = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/stages.jsonl", .{dir_path});
    path_buf[slice.len] = 0;
    const full: [*:0]const u8 = path_buf[0..slice.len :0];

    // Disabled path records nothing and never touches trace_ts.
    timeline.closeForTest();
    var disabled_stages = Stages{};
    var disabled_lap = Lap.start(&disabled_stages);
    try t.expectEqual(@as(u64, 0), disabled_lap.trace_ts);
    disabled_lap.mark(.prep);

    try timeline.openPathForTest(full);
    defer timeline.closeForTest();

    var s = Stages{};
    const saved_wait = gpu_wait_ns_cell.get().*;
    defer gpu_wait_ns_cell.get().* = saved_wait;
    {
        const scope = LayerScope.enter(7);
        defer scope.exit();
        var lap = Lap.start(&s);
        try t.expect(lap.trace_ts > 0);
        gpu_wait_ns_cell.get().* += 123_456;
        lap.mark(.search);
        lap.skip();
        lap.mark(.pack);
    }
    try t.expectEqual(@as(i32, -1), currentLayer());
    timeline.flush();

    try t.expectEqual(@as(u64, 0), timeline.droppedCount());
    const data = try tmp_dir.dir.readFileAlloc(io, "stages.jsonl", t.allocator, .limited(64 * 1024));
    defer t.allocator.free(data);

    var it = std.mem.tokenizeScalar(u8, data, '\n');
    const line0 = it.next() orelse return error.MissingLine;
    const line1 = it.next() orelse return error.MissingLine;
    try t.expect(it.next() == null);

    const p0 = try std.json.parseFromSlice(std.json.Value, t.allocator, line0, .{});
    defer p0.deinit();
    const o0 = p0.value.object;
    try t.expectEqual(@as(i64, 1), o0.get("v").?.integer);
    try t.expectEqualStrings("cpu", o0.get("lane").?.string);
    try t.expectEqualStrings("bento.stage", o0.get("event").?.string);
    try t.expectEqualStrings("bento", o0.get("tid").?.string);
    try t.expectEqual(@as(i64, 7), o0.get("layer").?.integer);
    try t.expectEqualStrings("search", o0.get("meta").?.object.get("stage").?.string);
    try t.expectEqual(@as(i64, 123_456), o0.get("meta").?.object.get("gpu_blocked_ns").?.integer);

    const p1 = try std.json.parseFromSlice(std.json.Value, t.allocator, line1, .{});
    defer p1.deinit();
    const o1 = p1.value.object;
    try t.expectEqualStrings("pack", o1.get("meta").?.object.get("stage").?.string);
    try t.expectEqual(@as(i64, 0), o1.get("meta").?.object.get("gpu_blocked_ns").?.integer);
    try t.expectEqual(@as(i64, 7), o1.get("layer").?.integer);
}
