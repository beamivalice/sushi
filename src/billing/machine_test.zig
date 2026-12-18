// Unit tests for src/billing/machine.zig.
const std = @import("std");
const device = @import("sushi_device");
const model_mod = @import("../model.zig");
const metrics = @import("../status.zig");
const gpu_mem = @import("../gpu_mem.zig");
const ledger_mod = @import("ledger.zig");
const launch_state = @import("../runtime_state.zig");
const machine = @import("machine.zig");
const expectError = @import("../test_expect.zig").expectError;
const gpu_floor_bytes = machine.gpuFloorBytes();
const wired_floor_logged = machine.wired_floor_logged;
const wired_limit_mb_override = machine.wiredLimitMbOverride();
const bill_margin_override = machine.billMarginOverride();
const static_ceiling_override = machine.staticCeilingOverride();
const testing = std.testing;
const BILL_FIT_MB_PER_BUFFER = machine.BILL_FIT_MB_PER_BUFFER;
const BillMarginSource = machine.BillMarginSource;
const Ceiling = machine.Ceiling;
const DEFAULT_BILL_MARGIN_BYTES = machine.DEFAULT_BILL_MARGIN_BYTES;
const FitReadings = machine.FitReadings;
const GPU_FLOOR_SLACK_BYTES = machine.GPU_FLOOR_SLACK_BYTES;
const MEASURED_G17_BILL_MARGIN_BYTES = machine.MEASURED_G17_BILL_MARGIN_BYTES;
const RawMemoryReadings = machine.RawMemoryReadings;
const SettleBudget = machine.SettleBudget;
const SettleEnd = machine.SettleEnd;
const Settled = machine.Settled;
const SushiAvailable = machine.SushiAvailable;
const WIRED_MARGIN_REFUSAL_MAX = machine.WIRED_MARGIN_REFUSAL_MAX;
const billMarginBytes = machine.billMarginBytes;
const billMarginFor = machine.billMarginFor;
const billMarginNow = machine.billMarginNow;
const cadenceInflightBytes = machine.cadenceInflightBytes;
const ceilingNow = machine.ceilingNow;
const ceilingNowStatic = machine.ceilingNowStatic;
const ceilingOffline = machine.ceilingOffline;
const currentGpuMemoryCeiling = machine.currentGpuMemoryCeiling;
const effectiveAvailableBytes = machine.effectiveAvailableBytes;
const effectiveSushiAvailableBytes = machine.effectiveSushiAvailableBytes;
const gpuCeilingWithWiredFloor = machine.gpuCeilingWithWiredFloor;
const gpuFloorFrom = machine.gpuFloorFrom;
const idleGpuFloor = machine.idleGpuFloor;
const memInsufficientForLoad = machine.memInsufficientForLoad;
const mlxCacheLimitBytes = machine.mlxCacheLimitBytes;
const mlxDefaultMbPerBuffer = machine.mlxDefaultMbPerBuffer;
const mlxDefaultOpsPerBuffer = machine.mlxDefaultOpsPerBuffer;
const mlxPerBufferFromEnv = machine.mlxPerBufferFromEnv;
const parseWiredMarginGib = machine.parseWiredMarginGib;
const physicalMemoryCeiling = machine.physicalMemoryCeiling;
const promisedActive = machine.promisedActive;
const settleAvailableBytes = machine.settleAvailableBytes;
const settle_poll_ms = machine.settle_poll_ms;
const settle_stall_ms = machine.settle_stall_ms;
const settle_total_ms = machine.settle_total_ms;
const standardWiredLimitMb = machine.standardWiredLimitMb;
const sushiAvailable = machine.sushiAvailable;
const wireLimitMbFor = machine.wireLimitMbFor;
const wireLimitsCommand = machine.wireLimitsCommand;
const wireLimitsNow = machine.wireLimitsNow;
const wiredLimitBytes = machine.wiredLimitBytes;
const wiredLimitFloor = machine.wiredLimitFloor;
const wiredMarginRefusal = machine.wiredMarginRefusal;
const wiredUnplannedBytes = machine.wiredUnplannedBytes;

test "a load with no model resident lowers a GPU floor other processes have released, never raises it" {
    const t = std.testing;
    const mb: u64 = 1 << 20;
    try t.expectEqual(16 * mb, idleGpuFloor(98_355 * mb, 16 * mb, 0, 0));
    try t.expectEqual(620 * mb, idleGpuFloor(620 * mb, 4_000 * mb, 0, 0));
    try t.expectEqual(98_355 * mb, idleGpuFloor(98_355 * mb, 0, 0, 0));
}

test "the declared ceiling reads the safety margin at call time: the saved value, the default, and the launch flag over both" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    const limit_was = wired_limit_mb_override.*;
    const floor_was = gpu_floor_bytes.load(.monotonic);
    const logged_was = wired_floor_logged.load(.monotonic);
    const flag_was = launch_state.shared().wired_margin_flag_bytes;
    defer {
        wired_limit_mb_override.* = limit_was;
        gpu_floor_bytes.store(floor_was, .monotonic);
        wired_floor_logged.store(logged_was, .monotonic);
        launch_state.shared().wired_margin_flag_bytes = flag_was;
        launch_state.setWiredMarginFile(null);
    }
    wired_limit_mb_override.* = 120_000;
    gpu_floor_bytes.store(0, .monotonic);
    wired_floor_logged.store(true, .monotonic);
    launch_state.shared().wired_margin_flag_bytes = null;
    const status = @import("../status.zig");
    const total_was = status.shared().total_mem_override;
    const static_was = static_ceiling_override.*;
    defer {
        status.shared().total_mem_override = total_was;
        static_ceiling_override.* = static_was;
    }
    status.shared().total_mem_override = 128 * gib;
    static_ceiling_override.* = 100 * gib;
    const limit = wiredLimitBytes();
    try t.expectEqual(limit - GPU_FLOOR_SLACK_BYTES, ceilingNow().floor().?);
    launch_state.setWiredMarginFile(8);
    try t.expectEqual(limit - 8 * gib, ceilingNow().floor().?);
    launch_state.setWiredMarginFile(2);
    try t.expectEqual(limit - 2 * gib, ceilingNow().floor().?);
    // An explicit saved margin of 0 resolves to 0 (auto: GPU floor + 512 MiB slack).
    launch_state.setWiredMarginFile(0);
    try t.expectEqual(@as(u64, 0), launch_state.wiredMarginBytes());
    launch_state.shared().wired_margin_flag_bytes = 4 * gib;
    try t.expectEqual(limit - 4 * gib, ceilingNow().floor().?);
}

test "static and default ceilings both default wired margin to 0 GiB (auto: floor + 512 MB slack), unless overridden" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    const limit_was = wired_limit_mb_override.*;
    const floor_was = gpu_floor_bytes.load(.monotonic);
    const logged_was = wired_floor_logged.load(.monotonic);
    const flag_was = launch_state.shared().wired_margin_flag_bytes;
    defer {
        wired_limit_mb_override.* = limit_was;
        gpu_floor_bytes.store(floor_was, .monotonic);
        wired_floor_logged.store(logged_was, .monotonic);
        launch_state.shared().wired_margin_flag_bytes = flag_was;
        launch_state.setWiredMarginFile(null);
    }
    wired_limit_mb_override.* = 123_000;
    gpu_floor_bytes.store(0, .monotonic);
    wired_floor_logged.store(true, .monotonic);
    launch_state.shared().wired_margin_flag_bytes = null;
    launch_state.setWiredMarginFile(null);
    const status = @import("../status.zig");
    const total_was = status.shared().total_mem_override;
    const static_was = static_ceiling_override.*;
    defer {
        status.shared().total_mem_override = total_was;
        static_ceiling_override.* = static_was;
    }
    status.shared().total_mem_override = 128 * gib;
    static_ceiling_override.* = 123_000 << 20;
    const limit = wiredLimitBytes();

    const dyn = ceilingNow();
    const st = ceilingNowStatic();
    try t.expectEqual(@as(u64, 0), dyn.margin);
    try t.expectEqual(@as(u64, 0), st.margin);
    try t.expectEqual(limit - GPU_FLOOR_SLACK_BYTES, dyn.planning());
    try t.expectEqual(limit - GPU_FLOOR_SLACK_BYTES, st.planning());

    // Explicit flag overrides both.
    launch_state.shared().wired_margin_flag_bytes = 2 * gib;
    try t.expectEqual(limit - 2 * gib, ceilingNow().planning());
    try t.expectEqual(limit - 2 * gib, ceilingNowStatic().planning());
}

test "a margin of 0 plans to the declared limit less the floor and the 512 MB slack" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    const limit_was = wired_limit_mb_override.*;
    const floor_was = gpu_floor_bytes.load(.monotonic);
    const logged_was = wired_floor_logged.load(.monotonic);
    const flag_was = launch_state.shared().wired_margin_flag_bytes;
    defer {
        wired_limit_mb_override.* = limit_was;
        gpu_floor_bytes.store(floor_was, .monotonic);
        wired_floor_logged.store(logged_was, .monotonic);
        launch_state.shared().wired_margin_flag_bytes = flag_was;
        launch_state.setWiredMarginFile(null);
    }
    wired_limit_mb_override.* = 120_000;
    gpu_floor_bytes.store(0, .monotonic);
    wired_floor_logged.store(true, .monotonic);
    const status = @import("../status.zig");
    const total_was = status.shared().total_mem_override;
    const static_was = static_ceiling_override.*;
    defer {
        status.shared().total_mem_override = total_was;
        static_ceiling_override.* = static_was;
    }
    status.shared().total_mem_override = 128 * gib;
    static_ceiling_override.* = 100 * gib;
    const limit = wiredLimitBytes();

    launch_state.setWiredMarginFile(8);
    launch_state.shared().wired_margin_flag_bytes = 0;
    const c = ceilingNow();
    try t.expectEqual(@as(u64, 0), c.margin);
    try t.expectEqual(GPU_FLOOR_SLACK_BYTES, c.unplanned);
    try t.expectEqualStrings("the 512 MB slack", c.unplannedName());
    try t.expectEqual(limit - GPU_FLOOR_SLACK_BYTES, c.floor().?);
    var buf: [WIRED_MARGIN_REFUSAL_MAX]u8 = undefined;
    try t.expect(wiredMarginRefusal(&buf, c) == null);

    gpu_floor_bytes.store(620 << 20, .monotonic);
    const c2 = ceilingNow();
    try t.expectEqual(@as(u64, (620 << 20) + GPU_FLOOR_SLACK_BYTES), c2.unplanned);
    try t.expectEqual(limit - ((620 << 20) + GPU_FLOOR_SLACK_BYTES), c2.floor().?);

    launch_state.shared().wired_margin_flag_bytes = null;
    try t.expectEqual(@as(u64, 8 * gib), launch_state.wiredMarginBytes());
}

test "the wired-margin refusal reaches the operator whole, the 512 MB slack's case included" {
    const t = std.testing;
    const mib: u64 = 1 << 20;
    const c: Ceiling = .{
        .declared = 300 * mib,
        .total_ram = 32 << 30,
        .margin = 0,
        .gpu_floor = 0,
        .unplanned = GPU_FLOOR_SLACK_BYTES,
        .working_set = 24 << 30,
    };
    try t.expectEqual(@as(u64, 0), c.floor().?);
    var buf: [WIRED_MARGIN_REFUSAL_MAX]u8 = undefined;
    const why = wiredMarginRefusal(&buf, c) orelse return error.TestExpectedRefusal;
    errdefer std.debug.print("the boot refusal: {s}\n", .{why});
    try t.expect(std.mem.indexOf(u8, why, "the 512 MB slack keeps 512 MB unplanned") != null);
    try t.expect(std.mem.endsWith(u8, why, "raise the limit"));
}

test "the wired-margin refusal's longest case fits the buffer its callers hold" {
    const t = std.testing;
    const mib: u64 = 1 << 20;
    const declared = 999_999 * mib;
    const c: Ceiling = .{
        .declared = declared,
        .total_ram = declared,
        .margin = 32 << 30,
        .gpu_floor = declared - GPU_FLOOR_SLACK_BYTES,
        .unplanned = declared,
        .working_set = 24 << 30,
    };
    try t.expectEqual(@as(u64, 0), c.floor().?);
    var buf: [WIRED_MARGIN_REFUSAL_MAX]u8 = undefined;
    const why = wiredMarginRefusal(&buf, c) orelse return error.TestExpectedRefusal;
    errdefer std.debug.print("the longest boot refusal: {d} bytes: {s}\n", .{ why.len, why });
    try t.expect(WIRED_MARGIN_REFUSAL_MAX > 192);
    try t.expect(std.mem.indexOf(u8, why, "the GPU memory other processes hold, plus 512 MB, keeps 999999 MB unplanned") != null);
    try t.expect(std.mem.endsWith(u8, why, "raise the limit"));
}

test "a GPU floor of 0 still keeps the 512 MB slack unplanned" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    const mb: u64 = 1 << 20;
    const cases = [_]struct { margin: u64, floor: u64, unplanned: u64 }{
        .{ .margin = 0, .floor = 0, .unplanned = 512 * mb },
        .{ .margin = 0, .floor = 300 * mb, .unplanned = 812 * mb },
        .{ .margin = 0, .floor = 2 * gib, .unplanned = 2 * gib + 512 * mb },
        .{ .margin = gib, .floor = 0, .unplanned = gib },
        .{ .margin = gib, .floor = 300 * mb, .unplanned = gib },
        .{ .margin = gib, .floor = 2 * gib, .unplanned = 2 * gib + 512 * mb },
        .{ .margin = 8 * gib, .floor = 0, .unplanned = 8 * gib },
        .{ .margin = 8 * gib, .floor = 2 * gib, .unplanned = 8 * gib },
    };
    for (cases) |c| try t.expectEqual(c.unplanned, wiredUnplannedBytes(c.margin, c.floor));
}

test "the bill plans the non-MLX GPU floor and the command-buffer size" {
    const t = std.testing;
    const mb: u64 = 1 << 20;
    // An idle reading: 28.96 GB in use, 28.28 active + 0.06 cache -> a 0.62 GB floor.
    try t.expectEqual(@as(u64, 620 * mb), gpuFloorFrom(28_960 * mb, 28_280 * mb, 60 * mb));
    try t.expectEqual(@as(u64, 0), gpuFloorFrom(0, 28_280 * mb, 0));
    try t.expectEqual(@as(u64, 0), gpuFloorFrom(100 * mb, 200 * mb, 0));
    // Default margin (0 = auto) leaves floor + 512 MiB slack; an explicit margin keeps at least that margin.
    const gib: u64 = 1 << 30;
    try t.expectEqual(GPU_FLOOR_SLACK_BYTES, wiredUnplannedBytes(launch_state.WIRED_LIMIT_MARGIN_BYTES, 0));
    try t.expectEqual(256 * mb + GPU_FLOOR_SLACK_BYTES, wiredUnplannedBytes(launch_state.WIRED_LIMIT_MARGIN_BYTES, 256 * mb));
    try t.expectEqual(gib, wiredUnplannedBytes(gib, 0));
    try t.expectEqual(gib, wiredUnplannedBytes(gib, 256 * mb));
    try t.expectEqual(620 * mb + GPU_FLOOR_SLACK_BYTES, wiredUnplannedBytes(gib, 620 * mb));
    // The default cadence bills nothing extra; 1000 MB bills about 1.07 GB.
    try t.expectEqual(@as(u64, 0), cadenceInflightBytes(BILL_FIT_MB_PER_BUFFER));
    try t.expectEqual(@as(u64, 0), cadenceInflightBytes(40));
    try t.expectEqual(@as(u64, 950 * mb * 9 / 8), cadenceInflightBytes(1000));
    // MLX's table and env reading.
    try t.expectEqual(@as(u64, 50), mlxDefaultMbPerBuffer(.s));
    try t.expectEqual(@as(u64, 50), mlxDefaultMbPerBuffer(.d));
    try t.expectEqual(@as(u64, 40), mlxDefaultMbPerBuffer(.g));
    try t.expectEqual(@as(u64, 20), mlxDefaultOpsPerBuffer(.p));
    try t.expectEqual(@as(u64, 1000), mlxPerBufferFromEnv("1000", 50));
    try t.expectEqual(@as(u64, 50), mlxPerBufferFromEnv("0", 50));
    try t.expectEqual(@as(u64, 50), mlxPerBufferFromEnv("lots", 50));
    try t.expectEqual(@as(u64, 50), mlxPerBufferFromEnv(null, 50));
}

test "the wire limits read now from this Mac's sysctls" {
    const now = wireLimitsNow();
    // Every Apple-silicon Mac has both user-wire limits; the GPU limit reads 0 until declared.
    try std.testing.expect(now.global_user_bytes > 0 and now.user_bytes > 0);
}

test "the standard GPU limit is the Mac's RAM less 4 GiB, in MiB" {
    try std.testing.expectEqual(@as(u64, 45056), standardWiredLimitMb(48 << 30));
    try std.testing.expectEqual(@as(u64, 126976), standardWiredLimitMb(128 << 30));
    try std.testing.expectEqual(@as(u64, 0), standardWiredLimitMb(0));
}

test "raising the GPU limit always raises both user-wire limits to match, never below the need" {
    var buf: [192]u8 = undefined;
    // iogpu.wired_limit_mb counts MiB: the user-wire limits get the same amount in bytes.
    try std.testing.expectEqualStrings("sudo sysctl iogpu.wired_limit_mb=125000 vm.global_user_wire_limit=131072000000 vm.user_wire_limit=131072000000", wireLimitsCommand(&buf, 125000));
    try std.testing.expectEqual(@as(u64, 86100), wireLimitMbFor(84 << 30));
    try std.testing.expectEqual(@as(u64, 125000), wireLimitMbFor(125000 << 20));
}

test "parseWiredMarginGib accepts 0..32 and names a bad value" {
    const t = std.testing;
    try t.expectEqual(@as(u64, 1) << 30, try parseWiredMarginGib("1"));
    try t.expectEqual(@as(u64, 8) << 30, try parseWiredMarginGib("8"));
    try t.expectEqual(@as(u64, 6) << 30, try parseWiredMarginGib("6"));
    try t.expectEqual(@as(u64, 2) << 30, try parseWiredMarginGib("2"));
    try t.expectEqual(@as(u64, 32) << 30, try parseWiredMarginGib("32"));
    try t.expectEqual(@as(u64, 0), try parseWiredMarginGib("0"));
    try expectError(error.InvalidWiredMargin, parseWiredMarginGib("33"));
    try expectError(error.InvalidWiredMargin, parseWiredMarginGib("nope"));
    try expectError(error.InvalidWiredMargin, parseWiredMarginGib(""));
}

test "physicalMemoryCeiling caps the static GPU max by real free RAM (#64 docker OOM)" {
    const GB: u64 = 1 << 30;
    const static_max: u64 = 115 * GB; // Metal max_recommended_working_set_size, 128 GB Mac

    // Idle: MLX holds 26 GB (active) + 5 GB (reclaimable cache), ~84 GB free.
    // 31 + 84 = 115 ⇒ the static device max still binds — NO regression when the
    // machine is uncontended (auto-context stays generous).
    try testing.expectEqual(static_max, physicalMemoryCeiling(static_max, 31 * GB, 84 * GB));

    // #64: a docker-compose stack (firecrawl/rabbitmq/postgres/playwright) holds
    // ~45 GB. MLX holds 26 GB, only ~35 GB is physically free. The static max is
    // BLIND to docker, but the ceiling must collapse to 26 + 35 = 61 GB — otherwise
    // a large MoE prefill is admitted and Metal throws an uncatchable OOM.
    try testing.expectEqual(@as(u64, 61 * GB), physicalMemoryCeiling(static_max, 26 * GB, 35 * GB));

    // Saturating add: a bogus/huge footprint reading can never wrap to a tiny ceiling.
    try testing.expectEqual(static_max, physicalMemoryCeiling(static_max, std.math.maxInt(u64), GB));
}

test "mlxCacheLimitBytes: RAM-proportional cap, 2 GB floor, 8 GB ceiling" {
    const GB: u64 = 1 << 30;
    // MLX's own default is min(1.5 x working_set, 0.95 x RAM) — ~121 GB on a
    // 128 GB Mac (`backend/metal/allocator.cpp`), i.e. it will not trim until
    // the machine is already dead. RAM/16 keeps the pool big enough for
    // step-to-step buffer reuse without letting it become the footprint.
    try testing.expectEqual(8 * GB, mlxCacheLimitBytes(128 * GB));
    try testing.expectEqual(4 * GB, mlxCacheLimitBytes(64 * GB));
    try testing.expectEqual(2 * GB, mlxCacheLimitBytes(32 * GB)); // 2 GB exactly
    try testing.expectEqual(2 * GB, mlxCacheLimitBytes(16 * GB)); // floor
    try testing.expectEqual(2 * GB, mlxCacheLimitBytes(8 * GB)); // floor
    // Ceiling holds above 128 GB (Mac Studio / M3 Ultra 512 GB).
    try testing.expectEqual(8 * GB, mlxCacheLimitBytes(512 * GB));
    // A failed `hw.memsize` read is 0 — never clamp on bad data.
    try testing.expectEqual(@as(u64, 0), mlxCacheLimitBytes(0));
}

test "the MLX buffer pool is inside `available` by construction, so a refusal cannot buy it back" {
    // `currentGpuMemoryCeiling` adds the pool to the footprint before the physical minimum, so on
    // the physical arm `available` is `cache_bytes + free_system` and a clear moves it by zero.
    const t = std.testing;
    const wired: u64 = 120 << 30;
    const active: u64 = 71_310 << 20;
    const pool: u64 = 8_268 << 20;
    const free_system: u64 = 12_546 << 20;
    const ceiling = physicalMemoryCeiling(wired, active + pool, free_system);
    try t.expect(ceiling < wired); // the physical arm, as on the box
    try t.expectEqual(pool + free_system, ceiling - active);
    const cleared = physicalMemoryCeiling(wired, active, free_system + pool);
    try t.expectEqual(ceiling, cleared);
}

/// One wait of a load that has waited before for nothing.
fn settleFresh(first: ?u64, needed: u64, reader: anytype) Settled {
    var budget: SettleBudget = .{};
    return settleAvailableBytes(first, needed, &budget, reader);
}

test "the settle wait is bounded on every reading shape, and a figure that was read short is never dropped for an unread one" {
    const gib: u64 = 1 << 30;
    const Fake = struct {
        seq: []const ?u64,
        i: usize = 0,
        pub fn read(f: *@This()) ?u64 {
            const v = f.seq[@min(f.i, f.seq.len - 1)];
            f.i += 1;
            return v;
        }
        pub fn sleep(_: *@This(), _: u64) void {}
        pub fn freeRamBinds(_: *@This()) bool {
            return true;
        }
        pub fn shutdownAsked(_: *@This()) bool {
            return false;
        }
    };
    const stall_polls = settle_stall_ms / settle_poll_ms;
    const total_polls = settle_total_ms / settle_poll_ms;
    // A reading that drops stalls the wait, which ends on the last (lowest) reading.
    var drop_seq: [stall_polls + 2]?u64 = undefined;
    for (&drop_seq, 0..) |*v, i| v.* = if (i < stall_polls) 60 * gib else 200 * gib;
    var drop = Fake{ .seq = &drop_seq };
    const dropped = settleFresh(69 * gib, 100 * gib, &drop);
    try testing.expectEqual(@as(?u64, 60 * gib), dropped.avail);
    try testing.expectEqual(SettleEnd.stalled, dropped.end);
    try testing.expectEqual(@as(usize, stall_polls), drop.i);
    // A reading that swings up and down rises at every other poll and never stalls: the total cap ends it.
    var swing_seq: [total_polls + 8]?u64 = undefined;
    for (&swing_seq, 0..) |*v, i| v.* = if (i % 2 == 0) 60 * gib else 70 * gib;
    var swing = Fake{ .seq = &swing_seq };
    const swung = settleFresh(69 * gib, 100 * gib, &swing);
    try testing.expectEqual(SettleEnd.capped, swung.end);
    try testing.expectEqual(settle_total_ms, swung.waited_ms);
    try testing.expectEqual(@as(usize, total_polls), swing.i);
    // A short figure, then a read that fails: the preflight still refuses on the figure it read.
    var lost = Fake{ .seq = &.{ 80 * gib, null } };
    const after = settleFresh(69 * gib, 100 * gib, &lost);
    try testing.expectEqual(@as(?u64, 80 * gib), after.avail);
    try testing.expectEqual(SettleEnd.unread, after.end);
    try testing.expect(memInsufficientForLoad(10 * gib, after.avail, 100 * gib));
}

test "the waits one load makes for memory together never outlast settle_total_ms" {
    const gib: u64 = 1 << 30;
    // Memory that creeps up a byte a poll and never reaches the need: each wait ends only at the total cap.
    const Creep = struct {
        at: u64 = 20 * (1 << 30),
        pub fn read(f: *@This()) ?u64 {
            f.at += 1;
            return f.at;
        }
        pub fn sleep(_: *@This(), _: u64) void {}
        pub fn freeRamBinds(_: *@This()) bool {
            return true;
        }
        pub fn shutdownAsked(_: *@This()) bool {
            return false;
        }
    };
    var reader = Creep{};
    var budget: SettleBudget = .{};
    const first = settleAvailableBytes(reader.at, 100 * gib, &budget, &reader);
    const second = settleAvailableBytes(reader.at, 90 * gib, &budget, &reader);
    errdefer std.debug.print("a load's two waits: {d} ms then {d} ms, {d} ms spent against {d}\n", .{ first.waited_ms, second.waited_ms, budget.spent_ms, settle_total_ms });
    try testing.expectEqual(SettleEnd.capped, first.end);
    try testing.expectEqual(settle_total_ms, first.waited_ms);
    // The second wait begins with the budget spent: it sleeps no more, and says it is the load's limit, for the figure it waited for.
    try testing.expectEqual(SettleEnd.capped, second.end);
    try testing.expectEqual(@as(u64, 0), second.waited_ms);
    try testing.expectEqual(settle_total_ms, budget.spent_ms);
    var buf: [320]u8 = undefined;
    try testing.expectEqualStrings(
        "waited 0.0 s (60.0 s in all this load) while memory was released: 20.00 GB read of 90.00 GB needed (began at 20.00 GB), the wait reached its limit while free memory was still rising (0.0 s without a rise)",
        second.giveUpLine(&buf),
    );
}

test "load preflight waits for a prior process's memory to come back, and only while it does" {
    const gib: u64 = 1 << 30;
    const stall_polls = settle_stall_ms / settle_poll_ms;
    const Fake = struct {
        seq: []const u64,
        i: usize = 0,
        slept_ms: u64 = 0,
        free_binds: bool = true,
        pub fn read(f: *@This()) u64 {
            const v = f.seq[@min(f.i, f.seq.len - 1)];
            f.i += 1;
            return v;
        }
        pub fn sleep(f: *@This(), ms: u64) void {
            f.slept_ms += ms;
        }
        pub fn freeRamBinds(f: *@This()) bool {
            return f.free_binds;
        }
        pub fn shutdownAsked(_: *@This()) bool {
            return false;
        }
    };
    var rising = Fake{ .seq = &.{ 80 * gib, 95 * gib, 110 * gib } };
    const rose = settleFresh(69 * gib, 100 * gib, &rising);
    try testing.expectEqual(@as(?u64, 110 * gib), rose.avail);
    try testing.expectEqual(SettleEnd.enough, rose.end);
    try testing.expectEqual(3 * settle_poll_ms, rising.slept_ms);
    // A reading flat from the first poll waits `settle_stall_ms`, then gives up on it.
    var short_seq: [stall_polls + 1]u64 = undefined;
    for (&short_seq, 0..) |*v, i| v.* = if (i < stall_polls) 70 * gib else 200 * gib;
    var short = Fake{ .seq = &short_seq };
    const flat = settleFresh(70 * gib, 100 * gib, &short);
    try testing.expectEqual(@as(?u64, 70 * gib), flat.avail);
    try testing.expectEqual(SettleEnd.stalled, flat.end);
    try testing.expectEqual(settle_stall_ms, short.slept_ms);
    // A bound read as exhausted waits as any short figure does; an unread one ends the wait.
    var exhausted = Fake{ .seq = &.{0} };
    const spent = settleFresh(0, 100 * gib, &exhausted);
    try testing.expectEqual(@as(?u64, 0), spent.avail);
    try testing.expectEqual(settle_stall_ms, exhausted.slept_ms);
    try testing.expectEqual(@as(?u64, null), settleFresh(null, 100 * gib, &exhausted).avail);
    var never = Fake{ .seq = &.{200 * gib} };
    try testing.expectEqual(@as(?u64, 120 * gib), settleFresh(120 * gib, 100 * gib, &never).avail);
    try testing.expectEqual(@as(usize, 0), never.i);
    // A reading a GPU limit binds (the working set, a declared wired limit) cannot rise by waiting.
    var limit = Fake{ .seq = &.{200 * gib}, .free_binds = false };
    const bound = settleFresh(70 * gib, 100 * gib, &limit);
    try testing.expectEqual(@as(?u64, 70 * gib), bound.avail);
    try testing.expectEqual(SettleEnd.limit, bound.end);
    try testing.expectEqual(@as(usize, 0), limit.i);
}

test "load preflight's wait ends within a poll of a shutdown, however the reading keeps rising" {
    const gib: u64 = 1 << 30;
    const Fake = struct {
        reads: u64 = 0,
        slept_ms: u64 = 0,
        /// The poll whose read a shutdown request lands on; a request already asked is 0.
        asked_at: u64,
        pub fn read(f: *@This()) u64 {
            f.reads += 1;
            return 40 * gib + f.reads * gib / 8;
        }
        pub fn sleep(f: *@This(), ms: u64) void {
            f.slept_ms += ms;
        }
        pub fn freeRamBinds(_: *@This()) bool {
            return true;
        }
        pub fn shutdownAsked(f: *@This()) bool {
            return f.reads >= f.asked_at;
        }
    };
    var mid = Fake{ .asked_at = 3 };
    const ended = settleFresh(40 * gib, 100 * gib, &mid);
    try testing.expectEqual(SettleEnd.shutdown, ended.end);
    try testing.expectEqual(3 * settle_poll_ms, mid.slept_ms);
    try testing.expectEqual(@as(?u64, 40 * gib + 3 * gib / 8), ended.avail);
    // Asked before the wait began: it never sleeps.
    var first = Fake{ .asked_at = 0 };
    const none = settleFresh(40 * gib, 100 * gib, &first);
    try testing.expectEqual(SettleEnd.shutdown, none.end);
    try testing.expectEqual(@as(u64, 0), first.slept_ms);
    // A reading that already reached the need is not a shutdown's to refuse.
    var enough = Fake{ .asked_at = 0 };
    try testing.expectEqual(SettleEnd.enough, settleFresh(120 * gib, 100 * gib, &enough).end);
}

test "load preflight keeps waiting through the flat stretches of a release that comes back in bursts" {
    const gib: u64 = 1 << 30;
    const Fake = struct {
        seq: []const u64,
        i: usize = 0,
        pub fn read(f: *@This()) u64 {
            const v = f.seq[@min(f.i, f.seq.len - 1)];
            f.i += 1;
            return v;
        }
        pub fn sleep(_: *@This(), _: u64) void {}
        pub fn freeRamBinds(_: *@This()) bool {
            return true;
        }
        pub fn shutdownAsked(_: *@This()) bool {
            return false;
        }
    };
    // 28 GB read, flat for 8 s (16 polls), a burst to 40, flat for 6 s (12 polls), then the last burst past the 51 GB need.
    var seq: [31]u64 = undefined;
    for (&seq, 0..) |*v, i| v.* = if (i < 16) 28 * gib else if (i < 29) 40 * gib else 52 * gib;
    var release = Fake{ .seq = &seq };
    const settled = settleFresh(28 * gib, 51 * gib, &release);
    try testing.expectEqual(@as(?u64, 52 * gib), settled.avail);
    try testing.expectEqual(SettleEnd.enough, settled.end);
    // A flat stretch past the bound is where it gives up, and the line says what it read and for how long.
    var flat_seq: [64]u64 = undefined;
    for (&flat_seq) |*v| v.* = 28 * gib;
    var flat = Fake{ .seq = &flat_seq };
    const gave_up = settleFresh(28 * gib, 51 * gib, &flat);
    try testing.expectEqual(SettleEnd.stalled, gave_up.end);
    var buf: [256]u8 = undefined;
    try testing.expectEqualStrings(
        "waited 10.0 s (10.0 s in all this load) while memory was released: 28.00 GB read of 51.00 GB needed (began at 28.00 GB), free memory stopped rising (10.0 s without a rise)",
        gave_up.giveUpLine(&buf),
    );
    try testing.expectEqualStrings("", settled.giveUpLine(&buf));
}

test "a load beside buffers past a bound reads that bound as 0 and is refused; only a figure never read admits it" {
    const gib: u64 = 1 << 30;
    // 12 GiB active past a declared floor of 8 GiB, under a 94 GiB working set, with 88 GiB of RAM free.
    const past_floor = sushiAvailable(88 * gib, 0, 94 * gib, 12 * gib, 8 * gib);
    try testing.expectEqual(@as(?u64, 0), past_floor.bytes);
    try testing.expectEqual(SushiAvailable.Bound.wired_limit, past_floor.bound());
    try testing.expect(memInsufficientForLoad(gib, past_floor.bytes, 2 * gib));
    // Past Metal's working set with no declared limit: the GPU bound.
    const past_gpu = sushiAvailable(88 * gib, 0, 40 * gib, 40 * gib, null);
    try testing.expectEqual(SushiAvailable.Bound.gpu_limit, past_gpu.bound());
    try testing.expect(memInsufficientForLoad(gib, past_gpu.bytes, 2 * gib));
    // No RAM reading, no working set, no declared limit: nothing to refuse by.
    const unread = sushiAvailable(0, 0, 0, 12 * gib, null);
    try testing.expectEqual(@as(?u64, null), unread.bytes);
    try testing.expect(!memInsufficientForLoad(gib, unread.bytes, 2 * gib));
    // A failed RAM query leaves the working set to bound the load.
    try testing.expectEqual(@as(?u64, 28 * gib), sushiAvailable(0, 0, 40 * gib, 12 * gib, null).bytes);
}

test "Sushi quant memory subtracts existing resident buffers from the GPU limit" {
    const gib: u64 = 1 << 30;
    try testing.expectEqual(@as(?u64, 54 * gib), effectiveSushiAvailableBytes(88 * gib, 0, 94 * gib, 40 * gib, null));
    try testing.expectEqual(@as(?u64, 30 * gib), effectiveSushiAvailableBytes(30 * gib, 0, 94 * gib, 40 * gib, null));
    try testing.expectEqual(@as(?u64, 0), effectiveSushiAvailableBytes(88 * gib, 0, 40 * gib, 40 * gib, null));
    try testing.expectEqual(@as(?u64, 88 * gib), effectiveSushiAvailableBytes(88 * gib, 0, 0, 40 * gib, null));
}

test "under a declared wired limit the load preflight reads the free RAM when it is below the limit's floor, never past the working set" {
    const gib: u64 = 1 << 30;
    // 32 GB box, iogpu.wired_limit_mb raised, other apps holding RAM: the free RAM is what a load can have now.
    try testing.expectEqual(@as(?u64, 25 * gib), effectiveSushiAvailableBytes(25 * gib, 0, 29 * gib, 0, 28 * gib));
    try testing.expectEqual(@as(?u64, 15 * gib), effectiveSushiAvailableBytes(15 * gib, 0, 29 * gib, 10 * gib, 28 * gib));
    // A resident load of 20 GB that today's floor reading admitted with 12 GB free, to fail its warm, is refused.
    try testing.expect(memInsufficientForLoad(18 * gib, effectiveSushiAvailableBytes(12 * gib, 0, 29 * gib, 0, 28 * gib), 20 * gib));
    // More free RAM than the floor does not raise it: the declared limit is the ceiling, resident buffers off it.
    try testing.expectEqual(@as(?u64, 28 * gib), effectiveSushiAvailableBytes(40 * gib, 0, 29 * gib, 0, 28 * gib));
    try testing.expectEqual(@as(?u64, 18 * gib), effectiveSushiAvailableBytes(40 * gib, 0, 29 * gib, 10 * gib, 28 * gib));
    // A floor above the working set never raises the cap.
    try testing.expectEqual(@as(?u64, 29 * gib), effectiveSushiAvailableBytes(40 * gib, 0, 29 * gib, 0, 31 * gib));
}

test "the load preflight never reads more than the wired-limit ceiling its requests are admitted under" {
    const mb: u64 = 1 << 20;
    // 128 GB box, iogpu.wired_limit_mb=125000, a 98,355 MB GPU floor: the ceiling is 26,133 MB.
    // Free RAM above it is not GPU room, or a 46 GB load passes and pins a 1-token context.
    const ceiling = wiredLimitFloor(125_000 * mb, 128 << 30, wiredUnplannedBytes(1 << 30, 98_355 * mb)).?;
    try testing.expectEqual(@as(u64, 26_133 * mb), ceiling);
    try testing.expectEqual(@as(?u64, ceiling), effectiveSushiAvailableBytes(118 << 30, 0, 125_000 * mb, 0, ceiling));
}

test "effectiveAvailableBytes is capped by the GPU working-set limit" {
    const GB: u64 = 1024 * 1024 * 1024;
    try std.testing.expectEqual(@as(?u64, 36 * GB), effectiveAvailableBytes(98 * GB, 0, 36 * GB));
    try std.testing.expect(memInsufficientForLoad(70 * GB, effectiveAvailableBytes(98 * GB, 0, 36 * GB), 71 * GB));
}

test "an MLX load whose free-RAM query failed is bounded by the working set; only no figure at all admits it" {
    const GB: u64 = 1024 * 1024 * 1024;
    // The two calls GLM's BF16 DFlash2 fallback makes: the figure, then the rule.
    try std.testing.expectEqual(@as(?u64, 36 * GB), effectiveAvailableBytes(0, 0, 36 * GB));
    try std.testing.expect(memInsufficientForLoad(30 * GB, effectiveAvailableBytes(0, 0, 36 * GB), 40 * GB));
    try std.testing.expectEqual(@as(?u64, null), effectiveAvailableBytes(0, 0, 0));
    try std.testing.expect(!memInsufficientForLoad(30 * GB, effectiveAvailableBytes(0, 0, 0), 40 * GB));
}

test "effectiveAvailableBytes prefers the per-process jetsam headroom when present" {
    const GB: u64 = 1024 * 1024 * 1024;
    try std.testing.expectEqual(@as(?u64, 6 * GB), effectiveAvailableBytes(4 * GB, 6 * GB, 0)); // iOS: proc wins
    try std.testing.expectEqual(@as(?u64, 4 * GB), effectiveAvailableBytes(4 * GB, 0, 0)); // macOS: proc query = 0 → host
}

test "owner ruling: any declared iogpu.wired_limit_mb keeps the unplanned margin under it, at, under and over 75% of RAM, and raising it never lowers the ceiling" {
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    const ram: u64 = 32 << 30;
    const margin: u64 = 1 << 30;
    const default_mb: u64 = ram * 75 / 100 / MiB; // 24,576 MiB on a 32 GB Mac
    const footprint: u64 = 2 << 30;
    var prev_quiet: u64 = 0;
    for ([_]u64{ 20_000, default_mb - 1, default_mb, default_mb + 1, 28_000 }) |mb| {
        const limit = mb * MiB;
        const floor = wiredLimitFloor(limit, ram, margin).?;
        // The working set tracks the sysctl (`[mem] ceiling 26976 MB from iogpu.wired_limit_mb=28000 (working set 28000 MB`).
        const quiet = gpuCeilingWithWiredFloor(limit, footprint, 28 << 30, floor);
        const busy = gpuCeilingWithWiredFloor(limit, footprint, 3 << 30, floor);
        errdefer std.debug.print("limit {d} MiB: floor {d} MiB, quiet ceiling {d} MiB, busy ceiling {d} MiB (prev quiet {d} MiB)\n", .{ mb, floor / MiB, quiet / MiB, busy / MiB, prev_quiet / MiB });
        // engine-memory-admission #61: a command buffer fails past the limit less the GPU memory MLX does not own;
        // flags.md: --wired-margin-gib is the headroom under iogpu.wired_limit_mb.
        try t.expect(quiet <= limit - margin);
        // #110 / CHANGELOG: under a declared limit other apps' memory no longer shrinks what a request may use.
        try t.expectEqual(quiet, busy);
        // Raising the declared limit never lowers what a request may use.
        try t.expect(quiet >= prev_quiet);
        prev_quiet = quiet;
    }
}

test "a --wired-margin-gib at or past the declared limit never gives back the whole limit, and is refused at boot" {
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    const ram: u64 = 32 * GiB;
    const limit: u64 = 28_000 * MiB; // this M1's iogpu.wired_limit_mb
    const footprint: u64 = 2 * GiB;
    var prev: u64 = std.math.maxInt(u64);
    for ([_]u64{ 1, 26, 27, 28, 32 }) |margin_gib| {
        const margin = margin_gib * GiB;
        const floor = wiredLimitFloor(limit, ram, margin).?;
        const ceiling = gpuCeilingWithWiredFloor(limit, footprint, 28 * GiB, floor);
        errdefer std.debug.print("--wired-margin-gib {d} under iogpu.wired_limit_mb=28000: floor {d} MiB, ceiling {d} MiB (prev {d} MiB)\n", .{ margin_gib, floor / MiB, ceiling / MiB, prev / MiB });
        // engine-memory-admission: under a declared limit the ceiling IS the limit less the margin.
        try t.expect(ceiling <= limit -| margin);
        // A larger margin never leaves a request more room.
        try t.expect(ceiling <= prev);
        prev = ceiling;
        // One at or past the limit leaves none, and the launch refuses it by name.
        var buf: [WIRED_MARGIN_REFUSAL_MAX]u8 = undefined;
        const c: Ceiling = .{ .declared = limit, .total_ram = ram, .margin = margin, .unplanned = margin, .working_set = limit };
        try t.expectEqual(margin >= limit, wiredMarginRefusal(&buf, c) != null);
    }
    var buf: [WIRED_MARGIN_REFUSAL_MAX]u8 = undefined;
    try t.expect(wiredMarginRefusal(&buf, .{ .declared = null, .total_ram = ram, .margin = 32 * GiB, .unplanned = 32 * GiB, .working_set = limit }) == null);
}

test "RawMemoryReadings: cedeShortfall captures D91/OS-free saturation deficits and Pass 1 extra_others" {
    const t = std.testing;

    // 1. D91 saturation: donor has B=120, floor=60, seen=50, active state=10 -> gpu_active=60, unseen=70,
    //    promised_active=130 > ceiling=120 (saturation deficit D=10). Cedable=60, incoming needs 50.
    const d91: RawMemoryReadings = .{
        .ceiling = .{ .working_set = 120, .total_ram = 128 },
        .promised_active = 130,
        .unseen = 70,
        .os_free = 120,
    };
    // Before ceding, preflight room clamps to 0; naive `target - room_now` would ask 50 and fail by 10!
    try t.expectEqual(@as(u64, 0), d91.project(0).preflightAvailable().bytes.?);
    try t.expect(d91.feasibleWithCedable(50, 60, true));
    const ask_d91 = d91.cedeShortfall(50, 0);
    try t.expectEqual(@as(u64, 60), ask_d91);
    const after_d91 = d91.project(ask_d91);
    try t.expectEqual(@as(u64, 50), after_d91.preflightAvailable().bytes.?);
    try t.expect(after_d91.ceiling.runtime(after_d91.active, after_d91.free) -| after_d91.active >= 50);

    // 2. OS-free saturation: os_free=100 < unseen=110 (saturation deficit D=10), cedable=60, target=50.
    const os_sat: RawMemoryReadings = .{
        .ceiling = .{ .working_set = 120, .total_ram = 128 },
        .promised_active = 120,
        .unseen = 110,
        .os_free = 100,
    };
    try t.expectEqual(@as(u64, 0), os_sat.project(0).preflightAvailable().bytes.?);
    try t.expect(os_sat.feasibleWithCedable(50, 60, false));
    const ask_os = os_sat.cedeShortfall(50, 0);
    try t.expectEqual(@as(u64, 60), ask_os);
    try t.expectEqual(@as(u64, 50), os_sat.project(ask_os).preflightAvailable().bytes.?);

    // 3. Pass 1 extra_others (`mlx_cache + engine_before.held.free = 5`): shortfall rises by 5 so
    //    parked flush runs BEFORE weight allocation instead of under-budgeting `static_bill.open`.
    const with_pool: RawMemoryReadings = .{
        .ceiling = .{ .working_set = 120, .total_ram = 128 },
        .promised_active = 100,
        .unseen = 50,
        .os_free = 120,
    };
    try t.expectEqual(@as(u64, 30), with_pool.cedeShortfall(50, 0));
    try t.expectEqual(@as(u64, 35), with_pool.cedeShortfall(50, 5));
}

test "cadenceInflightBytes saturates instead of overflowing on huge MLX_MAX_MB_PER_BUFFER" {
    const t = std.testing;
    const sat = std.math.maxInt(u64) / 8;
    try t.expectEqual(sat, cadenceInflightBytes(std.math.maxInt(u64)));
    // Past 2^64 / (9 * 2^20) (~1.95e12) where `* 9` overflows, and past 2^44 where `* (1 << 20)` overflows.
    try t.expectEqual(sat, cadenceInflightBytes(2_000_000_000_000));
    try t.expectEqual(sat, cadenceInflightBytes(20_000_000_000_000));
    try t.expect(sat >= cadenceInflightBytes(1_000_000_000_000));
}

test "S6 billMarginFor: measured G17 Max/Ultra drops to 128 MiB while <=32 GiB and unmeasured GPUs keep 256 MiB" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const os: device.Os = .{ .major = 27, .minor = 0 };

    // Measured M5 Ultra (applegpu_g17d, 256 GiB) and M5 Max (applegpu_g17s, 64 / 128 GiB).
    const g17d = billMarginFor(device.Profile.from("applegpu_g17d", os, false), 256 * GiB);
    try t.expectEqual(MEASURED_G17_BILL_MARGIN_BYTES, g17d.bytes);
    try t.expectEqual(BillMarginSource.measured_g17d, g17d.source);

    const g17s_128 = billMarginFor(device.Profile.from("applegpu_g17s", os, false), 128 * GiB);
    try t.expectEqual(MEASURED_G17_BILL_MARGIN_BYTES, g17s_128.bytes);
    try t.expectEqual(BillMarginSource.measured_g17s, g17s_128.source);

    const g17s_64 = billMarginFor(device.Profile.from("applegpu_g17s", os, false), 64 * GiB);
    try t.expectEqual(MEASURED_G17_BILL_MARGIN_BYTES, g17s_64.bytes);
    try t.expectEqual(BillMarginSource.measured_g17s, g17s_64.source);

    // 32 GiB and smaller Macs ALWAYS keep conservative 256 MiB (even if paired with G17).
    for ([_][]const u8{ "applegpu_g13c", "applegpu_g14s", "applegpu_g16s", "applegpu_g17s", "applegpu_g17d" }) |arch| {
        for ([_]u64{ 16 * GiB, 24 * GiB, 32 * GiB }) |ram| {
            const m = billMarginFor(device.Profile.from(arch, os, false), ram);
            try t.expectEqual(DEFAULT_BILL_MARGIN_BYTES, m.bytes);
            try t.expectEqual(BillMarginSource.conservative_tight_ram, m.source);
        }
    }

    // Unmeasured generations (M1/M2/M3/M4, future untested G18, unknown arch), base/mobile G17 classes, and unread RAM (0) keep 256 MiB.
    for ([_][]const u8{ "applegpu_g13c", "applegpu_g13d", "applegpu_g14s", "applegpu_g15d", "applegpu_g16s", "applegpu_g16d", "applegpu_g17g", "applegpu_g17p", "applegpu_g17c", "applegpu_g17", "applegpu_g18d", "" }) |arch| {
        const m = billMarginFor(device.Profile.from(arch, os, false), 128 * GiB);
        try t.expectEqual(DEFAULT_BILL_MARGIN_BYTES, m.bytes);
        try t.expectEqual(BillMarginSource.conservative_unmeasured, m.source);
    }
    const zero_ram = billMarginFor(device.Profile.from("applegpu_g17d", os, false), 0);
    try t.expectEqual(DEFAULT_BILL_MARGIN_BYTES, zero_ram.bytes);
    try t.expectEqual(BillMarginSource.conservative_unmeasured, zero_ram.source);

    // Override seam works and restores cleanly.
    const saved = bill_margin_override.*;
    defer bill_margin_override.* = saved;
    bill_margin_override.* = 192 << 20;
    try t.expectEqual(@as(u64, 192 << 20), billMarginBytes());
    try t.expectEqual(BillMarginSource.override, billMarginNow().source);
    bill_margin_override.* = null;
    try t.expect(billMarginBytes() == MEASURED_G17_BILL_MARGIN_BYTES or billMarginBytes() == DEFAULT_BILL_MARGIN_BYTES);
}

test "ceilingOffline matches wired limit floor and working set without live GPU reads" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const c_decl = ceilingOffline(240 * GiB, 256 * GiB, 240 * GiB, 0, 0);
    try t.expectEqual(@as(?u64, 240 * GiB - GPU_FLOOR_SLACK_BYTES), c_decl.floor());
    try t.expectEqual(240 * GiB - GPU_FLOOR_SLACK_BYTES, c_decl.planning());

    const c_undecl = ceilingOffline(null, 32 * GiB, 24 * GiB, 0, 0);
    try t.expectEqual(@as(?u64, null), c_undecl.floor());
    try t.expectEqual(24 * GiB, c_undecl.planning());
}

test "RawMemoryReadings.project preserves exhausted-to-0 OS/process free RAM without treating it as unread" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;

    // 1. OS free RAM succeeds (25 GiB) while unseen ledger holds 30 GiB and GPU working set still has 80 GiB room:
    //    projected free RAM saturates to 0 and MUST bind preflightAvailable() to 0 (never jump to 80 GiB!).
    const sat_os: RawMemoryReadings = .{
        .ceiling = .{ .working_set = 100 * GiB, .declared = 90 * GiB, .total_ram = 128 * GiB, .unplanned = GiB },
        .promised_active = 20 * GiB,
        .unseen = 30 * GiB,
        .os_free = 25 * GiB,
    };
    const proj_sat = sat_os.project(0);
    try t.expectEqual(@as(u64, 0), proj_sat.free);
    try t.expect(proj_sat.free_known);
    const av_sat = proj_sat.preflightAvailable();
    try t.expectEqual(@as(?u64, 0), av_sat.free);
    try t.expectEqual(@as(?u64, 0), av_sat.bytes);
    try t.expectEqual(SushiAvailable.Bound.free_ram, av_sat.bound());
    try t.expect(!sat_os.feasibleWithCedable(10 * GiB, 0, false));
    try t.expect(!sat_os.feasibleWithCedable(10 * GiB, 0, true));

    // Monotonic boundary: 1 byte above held gives 1 byte available; at held gives 0 (never jumps to GPU room).
    var edge = sat_os;
    edge.os_free = 30 * GiB + 1;
    try t.expectEqual(@as(?u64, 1), edge.project(0).preflightAvailable().bytes);
    edge.os_free = 30 * GiB;
    try t.expectEqual(@as(?u64, 0), edge.project(0).preflightAvailable().bytes);

    // 2. Per-process jetsam headroom (`proc_free > 0`) saturating to 0 MUST NOT fall through to host `os_free`.
    const sat_proc: RawMemoryReadings = .{
        .ceiling = .{ .working_set = 100 * GiB },
        .promised_active = 20 * GiB,
        .unseen = 30 * GiB,
        .os_free = 50 * GiB,
        .proc_free = 25 * GiB,
    };
    const av_proc = sat_proc.project(0).preflightAvailable();
    try t.expectEqual(@as(?u64, 0), av_proc.free);
    try t.expectEqual(@as(?u64, 0), av_proc.bytes);
    try t.expectEqual(SushiAvailable.Bound.free_ram, av_proc.bound());

    // 3. Unread OS free query (`os_free == 0`) stays unread (`free == null`) even when donor parked_reclaim > 0.
    const unread_os: RawMemoryReadings = .{
        .ceiling = .{ .working_set = 100 * GiB },
        .promised_active = 20 * GiB,
        .unseen = 10 * GiB,
        .os_free = 0,
    };
    const proj_unread = unread_os.project(15 * GiB);
    try t.expectEqual(@as(u64, 0), proj_unread.free);
    try t.expect(!proj_unread.free_known);
    const av_unread = proj_unread.preflightAvailable();
    try t.expectEqual(@as(?u64, null), av_unread.free);
    try t.expectEqual(@as(?u64, 95 * GiB), av_unread.bytes);

    // 4. Hand-built FitReadings omitting `.free` preserves unread `.free == null` default behavior.
    const literal: FitReadings = .{ .ceiling = .{ .working_set = 40 * GiB }, .active = 12 * GiB };
    try t.expectEqual(@as(?u64, null), literal.preflightAvailable().free);
    try t.expectEqual(@as(?u64, 28 * GiB), literal.preflightAvailable().bytes);
}

test "physicalMemoryCeiling and feasibleWithCedable treat unread free_system == 0 as unknown working_set" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    // Unread OS query (free_system == 0) falls back to working_set_limit instead of collapsing to mlx_footprint.
    try t.expectEqual(@as(u64, 96 * GiB), physicalMemoryCeiling(96 * GiB, 16 * GiB, 0));
    try t.expectEqual(@as(u64, 96 * GiB), (Ceiling{ .working_set = 96 * GiB }).runtimeWithFree(16 * GiB, null));
    // Known exhausted 0 (free_known == true after subtracting unseen) still caps at footprint.
    try t.expectEqual(@as(u64, 16 * GiB), (Ceiling{ .working_set = 96 * GiB }).runtimeWithFree(16 * GiB, 0));

    const unread: RawMemoryReadings = .{
        .ceiling = .{ .working_set = 96 * GiB, .total_ram = 128 * GiB },
        .promised_active = 0,
        .cache = 0,
        .unseen = 0,
        .os_free = 0,
    };
    try t.expect(unread.feasibleWithCedable(30 * GiB, 0, true));
}

test "RawMemoryReadings: iOS proc_free > os_free stays consistent across cedeShortfall, feasibleWithCedable, and runtimeWithFree" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const raw: RawMemoryReadings = .{
        .ceiling = .{ .declared = null, .total_ram = 512 * GiB, .unplanned = 16 * GiB, .working_set = 154 * GiB },
        .promised_active = 99 * GiB,
        .cache = 9 * GiB,
        .unseen = 11 * GiB,
        .lent = 3 * GiB,
        .os_free = 5 * GiB,
        .proc_free = 56 * GiB,
    };
    const target = 75 * GiB;
    const cedable = 83 * GiB;
    try t.expect(raw.feasibleWithCedable(target, cedable, true));
    const ask = raw.cedeShortfall(target, 0);
    const after = raw.project(@min(ask, cedable));
    const fit_room = after.ceiling.runtimeWithFree(after.active +| after.cache, after.effectiveFree()) -| after.active;
    try t.expect(fit_room >= target);
    try t.expect(after.preflightAvailable().bytes.? >= target);
}

test "promisedActive avoids double-counting physically-allocated static-ledger .state once live_seen is published" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const base_unseen = ledger_mod.unseenBeside(null);
    var l_a: ledger_mod.Ledger = .{};
    defer l_a.letGo();

    l_a.setBudget(80 * GiB);
    try l_a.reserve(.weights, 40 * GiB, null);
    l_a.terms = .{ .per_token = 1024 };
    l_a.sealFloor(40 * GiB, 1024, 65536, 60 * GiB);
    l_a.holdWhole(40 * GiB);
    try l_a.reserve(.state, 20 * GiB, null);
    // Before physical allocation, unallocated .state stays protected in unseen.
    try t.expectEqual(@as(u64, 40 * GiB), l_a.unseenNow());

    const saved_active = gpu_mem.shared().active_bytes_override;
    const saved_cache = gpu_mem.shared().cache_bytes_override;
    const saved_ceil = static_ceiling_override.*;
    const saved_wired = wired_limit_mb_override.*;
    const saved_avail = metrics.shared().available_mem_override;
    defer {
        gpu_mem.shared().active_bytes_override = saved_active;
        gpu_mem.shared().cache_bytes_override = saved_cache;
        static_ceiling_override.* = saved_ceil;
        wired_limit_mb_override.* = saved_wired;
        metrics.shared().available_mem_override = saved_avail;
    }

    // Once Model A allocates 20 GiB of live KV/state (already in gpu_mem.activeBytes()), live_seen deducts it from unseen.
    l_a.setLiveSeen(20 * GiB);
    try t.expectEqual(@as(u64, 20 * GiB), l_a.unseenNow());

    gpu_mem.shared().active_bytes_override = 80 * GiB; // Model A weights (40) + Model A live KV (20) + Model B weights (20)
    gpu_mem.shared().cache_bytes_override = 0;
    static_ceiling_override.* = 115 * GiB;
    wired_limit_mb_override.* = 0;
    metrics.shared().available_mem_override = 35 * GiB;

    var cfg_b = model_mod.ModelConfig{ .model_type = "mimo_v2" };
    const promised = promisedActive(gpu_mem.activeBytes(), &cfg_b);
    const ceil = currentGpuMemoryCeiling(gpu_mem.activeBytes());
    const avail_b = ceil -| promised;
    try t.expectEqual(@as(u64, 100 * GiB), promised);
    try t.expectEqual(@as(u64, 15 * GiB), avail_b);
    l_a.letGo();
    try t.expectEqual(base_unseen, ledger_mod.unseenBeside(null));
}

test "wireCap ignores user_wire_margin when declared wired_limit outranks user_wire" {
    const t = std.testing;
    const mib: u64 = 1 << 20;
    const gib: u64 = 1 << 30;
    const limits: machine.BudgetLimits = .{
        .wired_limit = 34_000 * mib,
        .ceiling = 34_000 * mib,
        .ceiling_name = "iogpu.wired_limit_mb",
        .margin = 512 * mib,
        .user_wire = 30_537_217_474,
        .user_wire_name = "vm.global_user_wire_limit",
        .user_wire_margin = gib,
    };
    try t.expectEqual(@as(u64, std.math.maxInt(u64)), limits.wireCap());
    const ceiling_cap = limits.ceiling -| limits.margin;
    try t.expectEqual(ceiling_cap, @min(ceiling_cap, limits.wireCap()));

    // Undeclared wired_limit still enforces user_wire - user_wire_margin.
    var undeclared = limits;
    undeclared.wired_limit = 0;
    try t.expectEqual(undeclared.user_wire - gib, undeclared.wireCap());

    // Declared wired_limit strictly below user_wire also keeps user_wire - user_wire_margin.
    var below = limits;
    below.wired_limit = 20_000 * mib;
    try t.expectEqual(below.user_wire - gib, below.wireCap());
}

test "wiredLimitMbThatFits uses 4 GiB floor on <= 36 GiB Macs and 12 GB floor above" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    // 32 GiB Mac: 26 GiB fits within 32 - 4 = 28 GiB; 30 GiB does not.
    try t.expect(machine.wiredLimitMbThatFits(26 * gib, 0, 32 * gib) != null);
    try t.expectEqual(@as(?u64, null), machine.wiredLimitMbThatFits(30 * gib, 0, 32 * gib));
    // 36 GiB Mac: 30 GiB fits within 36 - 4 = 32 GiB; 34 GiB does not.
    try t.expect(machine.wiredLimitMbThatFits(30 * gib, 0, 36 * gib) != null);
    try t.expectEqual(@as(?u64, null), machine.wiredLimitMbThatFits(34 * gib, 0, 36 * gib));
    // 128 GiB Mac: keeps 12 GB floor (118 GiB rejected).
    try t.expectEqual(@as(?u64, null), machine.wiredLimitMbThatFits(118 * gib, 0, 128 * gib));
}
