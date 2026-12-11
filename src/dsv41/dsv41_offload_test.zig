//! GPU hardware verification suite for the DeepSeek-V4.1 SSD KV-offload runtime
//! (`test-dsv41-kv-offload`). Eight focused tests over the packed-FP4 compressed-KV
//! slab path (head_dim=512, group=16, 56 rows per 16 KiB slab):
//! 1. Bit-exactness on the direct-LUT path vs stock `qat.unpackPicks`.
//! 2. Real SSD spillover + eviction round-trip on the Split-CB path.
//! 3. Seamless direct-LUT -> Split-CB transition once the pool fills.
//! 4. DSpark verify rollback via mid-slab `truncateLayer`.
//! 5. Multi-slot (c=4) isolation under eviction pressure.
//! 6. `plan.Mode.dry` no-op + governor coexistence (P0 succeeds, P1 yields).
//! 7. Host snapshot bridge (`readRowsHost` / `writeRowsHost`) round-trip.
//! 8. Prefill direct-LUT + Split-CB prefill spillover + dryOn host-op guards.
//! 9. c=4 Direct-LUT -> Split-CB transition, 16-row wide prefill, SSD spillover,
//!    and mid-slab truncate isolation across slots.
//!
//! Bit-exactness note: `qat.unpackPicks` reads row 0 for invalid picks (`t < 0`
//! or `t == nc` alias), whereas the slab kernel masks invalid picks to zero rows
//! with `ids = -1`. Comparisons therefore assert 0-byte diffs on every *valid*
//! pick and assert the documented zero/-1 masking on invalid picks.
const std = @import("std");
const testing = std.testing;
const api = @import("../tensor/api.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const governor_mod = @import("../ssd_io_governor.zig");
const mlx = @import("../mlx.zig");
const kv_offload = @import("../kv_offload/mod.zig");
const cfg_mod = @import("dsv41_config.zig");
const sc_mod = @import("dsv41_scope.zig");
const qat_mod = @import("dsv41_qat.zig");
const offload = @import("dsv41_offload.zig");

const Scope = sc_mod.Scope;
const A = sc_mod.A;
const ci = sc_mod.ci;

const HEAD_DIM: usize = 512;
const GROUP: usize = 16;
const CODES_BYTES: usize = HEAD_DIM / 2;
const SCALES_BYTES: usize = HEAD_DIM / GROUP;
const RPS: usize = 56;
const MODE: qat_mod.Qat = .fp4_e4m3;
const KV_SRC: u8 = 0;

fn miniCfg() cfg_mod.Config {
    var c: cfg_mod.Config = .{};
    c.head_dim = HEAD_DIM;
    c.index_topk = 64;
    c.layers = 4;
    c.kv_sources = 0b1111;
    return c;
}

fn io_() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

fn wipeDir(path: []const u8) void {
    std.Io.Dir.cwd().deleteTree(io_(), path) catch {};
}

fn tmpPath(alloc: std.mem.Allocator, name: []const u8) ![]u8 {
    return std.fmt.allocPrint(alloc, "/tmp/sushi_dsv41_offload_test_{s}_{d}", .{ name, std.c.getpid() });
}

fn freshDir(path: []const u8) !void {
    wipeDir(path);
    try @import("../io_util.zig").makeDirPath(io_(), path);
}

/// Compact admission geometry: requiredSlabs(c=1,headroom=2) = 1*4*3+1*16*1+2 = 30;
/// c=4 = 4*4*3+4*16*1+2 = 114.
fn geometry() kv_offload.PageGeometry {
    return .{
        .page_bytes = 16384,
        .page_tokens = @intCast(RPS),
        .offloaded_layers = 4,
        .pinned_tail_slabs_per_layer = 3,
        .max_unique_pages_per_window = 16,
        .max_pinned_windows = 1,
    };
}

fn makeRt(dir: []const u8, gov: *governor_mod.Governor, n_slabs: u32, max_slots: u8, allow_direct: bool, max_window_rows: u32) !*offload.Runtime {
    return offload.Runtime.create(testing.allocator, .{
        .cfg = miniCfg(),
        .geometry = geometry(),
        .n_slabs = n_slabs,
        .max_slots = max_slots,
        .max_pages = 4096,
        .dir = dir,
        .lru_headroom_slabs = 2,
        .flush_watermark_percent = 50,
        .max_window_rows = max_window_rows,
        .prefill_entries = 64,
        .keep_unsealed_tails = 2,
        .gov = gov,
        .register_cooler_hooks = false,
        .allow_direct_lut = allow_direct,
    });
}

fn gpuOn() !mlx.mlx_stream {
    try mlx.requireGpu();
    mlx.engine.enabled = true;
    return mlx.engine.stream();
}

fn gpuOff(was: bool) void {
    mlx.engine.enabled = was;
}

const PackedRows = struct { codes: []u8, scales: []u8 };

fn makePacked(alloc: std.mem.Allocator, seed: u64, n_rows: usize) !PackedRows {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const codes = try alloc.alloc(u8, n_rows * CODES_BYTES);
    errdefer alloc.free(codes);
    const scales = try alloc.alloc(u8, n_rows * SCALES_BYTES);
    errdefer alloc.free(scales);
    for (codes) |*b| b.* = rnd.int(u8);
    for (0..n_rows) |r| {
        for (0..SCALES_BYTES) |i| {
            scales[r * SCALES_BYTES + i] = @intCast(0x38 + ((r * 7 + i * 3 + @as(usize, @intCast(seed & 0xFF))) % 0x38));
        }
    }
    return .{ .codes = codes, .scales = scales };
}

fn codesArr(sc: *Scope, codes: []const u8, n_rows: usize) !A {
    return sc.keep(try mlx.newData(codes.ptr, &.{ ci(n_rows), ci(CODES_BYTES) }, .uint8));
}

fn scalesArr(sc: *Scope, scales: []const u8, n_rows: usize) !A {
    return sc.keep(try mlx.newData(scales.ptr, &.{ ci(n_rows), ci(SCALES_BYTES) }, .uint8));
}

fn hostBf16(sc: *Scope, rows: A) ![]const u16 {
    const r = try sc.contiguous(rows);
    try mlx.check(mlx.mlx_array_eval(r));
    const p = mlx.mlx_array_data_bfloat16(r) orelse return error.HostRead;
    const out = try testing.allocator.alloc(u16, mlx.mlx_array_size(r));
    @memcpy(out, p[0..out.len]);
    return out;
}

fn expectRowsEqual(got: []const u16, want: []const u16) !void {
    try testing.expectEqual(want.len, got.len);
    var diffs: usize = 0;
    for (got, want) |g, w| {
        if (g != w) diffs += 1;
    }
    if (diffs != 0) std.debug.print("dsv41-offload: {d}/{d} BF16 words differ\n", .{ diffs, got.len });
    try testing.expectEqual(@as(usize, 0), diffs);
}

/// Valid picks must be 0-byte identical vs stock qat (rows + ids); invalid picks
/// (`t < 0` or `t >= nc`) are masked to ids=-1 + zero rows by the slab kernel
/// while qat reads row 0 (documented divergence, asserted explicitly).
fn expectParity(rt: *offload.Runtime, sc: *Scope, slot: u8, codes_arr: A, scales_arr: A, picks: []const i32, shape: [2]c_int, nc: usize) !void {
    try expectParityMode(rt, sc, slot, codes_arr, scales_arr, picks, shape, nc, false);
}

fn expectParityMode(rt: *offload.Runtime, sc: *Scope, slot: u8, codes_arr: A, scales_arr: A, picks: []const i32, shape: [2]c_int, nc: usize, is_prefill: bool) !void {
    const topk = try sc.ints(picks, &shape);
    const got = try rt.unpackPicks(sc, slot, KV_SRC, topk, nc, MODE, GROUP, .bfloat16, is_prefill);
    const ref = try qat_mod.unpackPicks(sc, codes_arr, scales_arr, topk, MODE, GROUP, .bfloat16);
    const got_rows = try hostBf16(sc, got.rows);
    defer testing.allocator.free(got_rows);
    const ref_rows = try hostBf16(sc, ref.rows);
    defer testing.allocator.free(ref_rows);
    const got_ids = try sc_mod.hostI32(got.ids);
    const ref_ids = try sc_mod.hostI32(ref.ids);
    try testing.expectEqual(ref_ids.len, got_ids.len);
    try testing.expectEqual(ref_rows.len, got_rows.len);
    for (picks, 0..) |t, i| {
        if (t < 0 or @as(usize, @intCast(t)) >= nc) {
            try testing.expectEqual(@as(i32, -1), got_ids[i]);
            for (got_rows[i * HEAD_DIM ..][0..HEAD_DIM]) |v| try testing.expectEqual(@as(u16, 0), v);
            continue;
        }
        try testing.expectEqualSlices(u16, ref_rows[i * HEAD_DIM ..][0..HEAD_DIM], got_rows[i * HEAD_DIM ..][0..HEAD_DIM]);
        try testing.expectEqual(ref_ids[i], got_ids[i]);
        try testing.expectEqual(@as(i32, @intCast(i)), got_ids[i]);
    }
}

fn appendPacked(rt: *offload.Runtime, sc: *Scope, slot: u8, codes: []const u8, scales: []const u8, n_rows: usize, start_row: usize) !void {
    const ca = try codesArr(sc, codes, n_rows);
    const sa = try scalesArr(sc, scales, n_rows);
    try rt.appendComp(sc, slot, KV_SRC, ca, sa, start_row);
    try sc_mod.evalAll(&.{ca});
}

fn appendPackedChunked(rt: *offload.Runtime, sc: *Scope, slot: u8, codes: []const u8, scales: []const u8, n_rows: usize, chunk: usize) !void {
    var start: usize = 0;
    while (start < n_rows) : (start += chunk) {
        const end = @min(start + chunk, n_rows);
        try appendPacked(rt, sc, slot, codes[start * CODES_BYTES .. end * CODES_BYTES], scales[start * SCALES_BYTES .. end * SCALES_BYTES], end - start, start);
    }
}

fn sleepMs(ms: u64) void {
    io_().sleep(.fromMilliseconds(@intCast(ms)), .awake) catch {};
}

// ── Test 1: Bit-exactness (direct LUT) ───────────────────────────────────────

test "dsv41 offload: direct LUT unpackPicks is bit-exact vs stock qat (200 rows, 4 slabs, mixed picks)" {
    const was_pre = mlx.engine.enabled;
    _ = was_pre;
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer gpuOff(was);
    const s = gpuOn() catch unreachable;
    _ = s;
    var sc = Scope.plain(testing.allocator, mlx.engine.stream());
    defer sc.deinit();

    const dir = try tmpPath(testing.allocator, "t1");
    defer testing.allocator.free(dir);
    defer wipeDir(dir);
    try freshDir(dir);

    var gov: governor_mod.Governor = .{};
    const rt = try makeRt(dir, &gov, 64, 1, true, 64);
    defer rt.destroy();
    const slot = try rt.allocSlot();
    defer rt.freeSlot(slot);

    const n_rows: usize = 200;
    const pk = try makePacked(testing.allocator, 0xD541_0001, n_rows);
    defer testing.allocator.free(pk.codes);
    defer testing.allocator.free(pk.scales);
    const ca = try codesArr(&sc, pk.codes, n_rows);
    const sa = try scalesArr(&sc, pk.scales, n_rows);
    try appendPackedChunked(rt, &sc, slot, pk.codes, pk.scales, n_rows, 56);

    const picks = [_]i32{ 0, 55, 56, 199, 199, 0, -1, @intCast(n_rows), -5, @intCast(n_rows + 7), 1, 112, 57, 199, -1, 42 };
    const before = rt.counters().direct_lut_hits;
    try expectParity(rt, &sc, slot, ca, sa, &picks, .{ 2, 8 }, n_rows);
    try testing.expect(rt.counters().direct_lut_hits > before);
    try testing.expectEqual(@as(u64, 0), rt.counters().worker_errors);
}

// ── Test 2: Split-CB SSD spillover (~43 slabs through a 32-slab pool) ───────

test "dsv41 offload: Split-CB spillover round-trips cold evicted rows bit-exactly (2400 rows, 32 slabs)" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer gpuOff(was);
    const eng_scope = api.enter(mlx.engine.stream());
    defer eng_scope.end();
    var sc = Scope.plain(testing.allocator, mlx.engine.stream());
    defer sc.deinit();

    const dir = try tmpPath(testing.allocator, "t2");
    defer testing.allocator.free(dir);
    defer wipeDir(dir);
    try freshDir(dir);

    var gov: governor_mod.Governor = .{};
    const rt = try makeRt(dir, &gov, 32, 1, false, 64);
    defer rt.destroy();
    const slot = try rt.allocSlot();
    defer rt.freeSlot(slot);

    const n_rows: usize = 2400;
    const pk = try makePacked(testing.allocator, 0xD541_0002, n_rows);
    defer testing.allocator.free(pk.codes);
    defer testing.allocator.free(pk.scales);
    const ca = try codesArr(&sc, pk.codes, n_rows);
    const sa = try scalesArr(&sc, pk.scales, n_rows);
    try appendPackedChunked(rt, &sc, slot, pk.codes, pk.scales, n_rows, 112);
    try rt.flushEpoch();
    _ = rt.manager.flushAll(5000);

    const st0 = rt.stats();
    try testing.expect(st0.pwrites > 0);
    try testing.expect(st0.evictions > 0);

    // Cold rows (page 0..) + recent tail rows in one window.
    const picks = [_]i32{ 0, 1, 55, 56, 111, 112, 500, 1000, 1500, 2000, 2300, 2399, -1, @intCast(n_rows), 7, 7 };
    try expectParity(rt, &sc, slot, ca, sa, &picks, .{ 2, 8 }, n_rows);
    const st1 = rt.stats();
    try testing.expect(st1.preads > 0);
    try testing.expectEqual(@as(u64, 0), rt.counters().worker_errors);
}

// ── Test 3: Direct-LUT -> Split-CB transition under pool pressure ───────────

test "dsv41 offload: direct LUT transitions seamlessly to Split-CB past pool capacity (32 slabs)" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer gpuOff(was);
    const eng_scope = api.enter(mlx.engine.stream());
    defer eng_scope.end();
    var sc = Scope.plain(testing.allocator, mlx.engine.stream());
    defer sc.deinit();

    const dir = try tmpPath(testing.allocator, "t3");
    defer testing.allocator.free(dir);
    defer wipeDir(dir);
    try freshDir(dir);

    var gov: governor_mod.Governor = .{};
    const rt = try makeRt(dir, &gov, 32, 1, true, 64);
    defer rt.destroy();
    const slot = try rt.allocSlot();
    defer rt.freeSlot(slot);

    const n_rows: usize = 2400;
    const pk = try makePacked(testing.allocator, 0xD541_0003, n_rows);
    defer testing.allocator.free(pk.codes);
    defer testing.allocator.free(pk.scales);
    const ca = try codesArr(&sc, pk.codes, n_rows);
    const sa = try scalesArr(&sc, pk.scales, n_rows);
    // Append row-by-page so shouldTransition() observes the filling pool mid-stream.
    try appendPackedChunked(rt, &sc, slot, pk.codes, pk.scales, n_rows, 56);
    try testing.expect(rt.counters().direct_to_ssd_transitions >= 1);
    try rt.flushEpoch();
    _ = rt.manager.flushAll(5000);

    const picks = [_]i32{ 0, 55, 56, 100, 1000, 1500, 2000, 2399, 2399, 0, -1, @intCast(n_rows), 117, 232 };
    try expectParity(rt, &sc, slot, ca, sa, &picks, .{ 2, 7 }, n_rows);
    try testing.expectEqual(@as(u64, 0), rt.counters().worker_errors);
}

// ── Test 4: DSpark verify rollback (mid-slab truncate) ───────────────────────

test "dsv41 offload: truncateLayer rollback at mid-slab row 118 keeps prefix and accepts fresh rows" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer gpuOff(was);
    const eng_scope = api.enter(mlx.engine.stream());
    defer eng_scope.end();
    var sc = Scope.plain(testing.allocator, mlx.engine.stream());
    defer sc.deinit();

    const dir = try tmpPath(testing.allocator, "t4");
    defer testing.allocator.free(dir);
    defer wipeDir(dir);
    try freshDir(dir);

    var gov: governor_mod.Governor = .{};
    const rt = try makeRt(dir, &gov, 32, 1, false, 64);
    defer rt.destroy();
    const slot = try rt.allocSlot();
    defer rt.freeSlot(slot);

    const pk_v1 = try makePacked(testing.allocator, 0xD541_0004, 150);
    defer testing.allocator.free(pk_v1.codes);
    defer testing.allocator.free(pk_v1.scales);
    const ca1 = try codesArr(&sc, pk_v1.codes, 150);
    const sa1 = try scalesArr(&sc, pk_v1.scales, 150);
    try appendPackedChunked(rt, &sc, slot, pk_v1.codes, pk_v1.scales, 150, 56);
    try rt.flushEpoch();

    try rt.truncateLayer(slot, KV_SRC, 118);

    const pk_v2 = try makePacked(testing.allocator, 0xD541_0014, 32);
    defer testing.allocator.free(pk_v2.codes);
    defer testing.allocator.free(pk_v2.scales);
    try appendPacked(rt, &sc, slot, pk_v2.codes, pk_v2.scales, 32, 118);

    // Expected stream: rows 0..117 from v1, rows 118..149 from v2.
    const exp_codes = try testing.allocator.alloc(u8, 150 * CODES_BYTES);
    defer testing.allocator.free(exp_codes);
    const exp_scales = try testing.allocator.alloc(u8, 150 * SCALES_BYTES);
    defer testing.allocator.free(exp_scales);
    @memcpy(exp_codes[0 .. 118 * CODES_BYTES], pk_v1.codes[0 .. 118 * CODES_BYTES]);
    @memcpy(exp_codes[118 * CODES_BYTES ..], pk_v2.codes);
    @memcpy(exp_scales[0 .. 118 * SCALES_BYTES], pk_v1.scales[0 .. 118 * SCALES_BYTES]);
    @memcpy(exp_scales[118 * SCALES_BYTES ..], pk_v2.scales);
    const ca2 = try codesArr(&sc, exp_codes, 150);
    const sa2 = try scalesArr(&sc, exp_scales, 150);
    _ = ca1;
    _ = sa1;
    const picks = [_]i32{ 0, 55, 56, 111, 112, 117, 118, 119, 148, 149, 149, 117 };
    try expectParity(rt, &sc, slot, ca2, sa2, &picks, .{ 3, 4 }, 150);
    try testing.expectEqual(@as(u64, 0), rt.counters().worker_errors);
}

// ── Test 5: Multi-slot isolation (c=4) under eviction pressure ──────────────

test "dsv41 offload: four concurrent slots stay isolated under eviction pressure (c=4)" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer gpuOff(was);
    const eng_scope = api.enter(mlx.engine.stream());
    defer eng_scope.end();
    var sc = Scope.plain(testing.allocator, mlx.engine.stream());
    defer sc.deinit();

    const dir = try tmpPath(testing.allocator, "t5");
    defer testing.allocator.free(dir);
    defer wipeDir(dir);
    try freshDir(dir);

    var gov: governor_mod.Governor = .{};
    // Admission for c=4 requires 114 slabs; 120 keeps pressure with headroom.
    const rt = try makeRt(dir, &gov, 120, 4, false, 64);
    defer rt.destroy();

    const n_rows: usize = 900; // ~17 slabs/slot, 68 total vs 120 pool
    var slots: [4]u8 = undefined;
    var pks: [4]PackedRows = undefined;
    var cas: [4]A = undefined;
    var sas: [4]A = undefined;
    for (0..4) |s| {
        slots[s] = try rt.allocSlot();
        pks[s] = try makePacked(testing.allocator, 0xD541_0100 + @as(u64, @intCast(s)), n_rows);
        cas[s] = try codesArr(&sc, pks[s].codes, n_rows);
        sas[s] = try scalesArr(&sc, pks[s].scales, n_rows);
    }
    defer for (slots) |sl| rt.freeSlot(sl);
    defer for (pks) |pk| {
        testing.allocator.free(pk.codes);
        testing.allocator.free(pk.scales);
    };

    // Interleave appends so evictions interleave across slots.
    for (0..4) |s| try appendPackedChunked(rt, &sc, slots[s], pks[s].codes, pks[s].scales, n_rows, 224);
    try rt.flushEpoch();
    _ = rt.manager.flushAll(5000);

    const picks = [_]i32{ 0, 55, 56, 111, 112, 300, 600, 899, 899, 0, 224, 448 };
    for (0..4) |s| try expectParity(rt, &sc, slots[s], cas[s], sas[s], &picks, .{ 3, 4 }, n_rows);
    try testing.expectEqual(@as(u64, 0), rt.counters().worker_errors);
}

// ── Test 6: Dry-mode no-op + governor coexistence ────────────────────────────

test "dsv41 offload: plan.Mode.dry is a strict no-op and governor expert reads yield prefetch without blocking P0" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer gpuOff(was);
    const eng_scope = api.enter(mlx.engine.stream());
    defer eng_scope.end();
    var sc = Scope.plain(testing.allocator, mlx.engine.stream());
    defer sc.deinit();

    const dir = try tmpPath(testing.allocator, "t6");
    defer testing.allocator.free(dir);
    defer wipeDir(dir);
    try freshDir(dir);

    var gov: governor_mod.Governor = .{};
    const rt = try makeRt(dir, &gov, 32, 1, false, 64);
    defer rt.destroy();
    const slot = try rt.allocSlot();
    defer rt.freeSlot(slot);

    const n0: usize = 112;
    const pk = try makePacked(testing.allocator, 0xD541_0006, n0);
    defer testing.allocator.free(pk.codes);
    defer testing.allocator.free(pk.scales);
    const ca = try codesArr(&sc, pk.codes, n0);
    const sa = try scalesArr(&sc, pk.scales, n0);
    try appendPackedChunked(rt, &sc, slot, pk.codes, pk.scales, n0, 56);
    try rt.flushEpoch();

    // Non-dry baseline read so jobs_resolved/preads are non-zero before dry mode.
    const base_picks = [_]i32{ 0, 55, 56, 111 };
    try expectParity(rt, &sc, slot, ca, sa, &base_picks, .{ 2, 2 }, n0);
    try rt.flushEpoch();

    const c0 = rt.counters();
    const st0 = rt.stats();

    // Dry recording: appendComp/unpackPicks must not touch jobs, preads or pwrites.
    var rec = plan_api.Recorder.begin(testing.allocator);
    defer rec.deinit();
    var drv: plan_api.Driver = .{ .gpa = testing.allocator };
    defer drv.deinit();
    {
        try api.core_mod.beginRecording(.{ .dry = .{ .driver = &drv, .fill = .zeros } }, &rec);
        defer api.core_mod.endRecording() catch {};
        var dsc = sc.child();
        defer dsc.deinit();
        const dca = try codesArr(&dsc, pk.codes[0 .. 16 * CODES_BYTES], 16);
        const dsa = try scalesArr(&dsc, pk.scales[0 .. 16 * SCALES_BYTES], 16);
        try rt.appendComp(&dsc, slot, KV_SRC, dca, dsa, n0);
        const topk = try dsc.ints(&base_picks, &.{ 2, 2 });
        const out = try rt.unpackPicks(&dsc, slot, KV_SRC, topk, n0, MODE, GROUP, .bfloat16, false);
        const sh = mlx.getShape(out.rows);
        try testing.expectEqual(@as(c_int, 4), sh[0]);
        try testing.expectEqual(@as(c_int, @intCast(HEAD_DIM)), sh[1]);
    }
    var tr = try rec.end();
    tr.deinit();

    try testing.expectEqual(c0.jobs_resolved, rt.counters().jobs_resolved);
    try testing.expectEqual(st0.preads, rt.stats().preads);
    try testing.expectEqual(st0.pwrites, rt.stats().pwrites);
    try testing.expectEqual(@as(u64, 0), rt.counters().worker_errors);

    // Governor coexistence: hold an expert read (P0-class). P0 fetches still
    // succeed bit-exactly; the worker's Phase-1 prefetch yields (skipped counter).
    const skipped0 = rt.counters().prefetches_skipped_expert;
    gov.enterExpertRead();
    defer gov.exitExpertRead();
    try testing.expect(!gov.canIssuePwrite());
    try expectParity(rt, &sc, slot, ca, sa, &base_picks, .{ 2, 2 }, n0);
    try rt.flushEpoch();

    // The worker increments the skip counter after jobs_resolved; poll briefly.
    var waited: usize = 0;
    while (rt.counters().prefetches_skipped_expert <= skipped0 and waited < 200) : (waited += 1) sleepMs(5);
    try testing.expect(rt.counters().prefetches_skipped_expert > skipped0);
    try testing.expectEqual(@as(u64, 0), rt.counters().worker_errors);
}

// ── Test 7: Host snapshot bridge (readRowsHost / writeRowsHost) ─────────────

test "dsv41 offload: host snapshot bridge round-trips 2000+ spilled rows into a second slot bit-identically" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer gpuOff(was);
    const eng_scope = api.enter(mlx.engine.stream());
    defer eng_scope.end();
    var sc = Scope.plain(testing.allocator, mlx.engine.stream());
    defer sc.deinit();

    const dir = try tmpPath(testing.allocator, "t7");
    defer testing.allocator.free(dir);
    defer wipeDir(dir);
    try freshDir(dir);

    var gov: governor_mod.Governor = .{};
    const rt = try makeRt(dir, &gov, 64, 2, false, 64);
    defer rt.destroy();
    const slot0 = try rt.allocSlot();
    defer rt.freeSlot(slot0);
    const slot1 = try rt.allocSlot();
    defer rt.freeSlot(slot1);

    const n_rows: usize = 2100;
    const pk = try makePacked(testing.allocator, 0xD541_0007, n_rows);
    defer testing.allocator.free(pk.codes);
    defer testing.allocator.free(pk.scales);
    const ca = try codesArr(&sc, pk.codes, n_rows);
    const sa = try scalesArr(&sc, pk.scales, n_rows);
    try appendPackedChunked(rt, &sc, slot0, pk.codes, pk.scales, n_rows, 112);
    try rt.flushEpoch();
    _ = rt.manager.flushAll(5000);
    try testing.expect(rt.stats().pwrites > 0);

    const snap_codes = try testing.allocator.alloc(u8, n_rows * CODES_BYTES);
    defer testing.allocator.free(snap_codes);
    const snap_scales = try testing.allocator.alloc(u8, n_rows * SCALES_BYTES);
    defer testing.allocator.free(snap_scales);
    try rt.readRowsHost(slot0, KV_SRC, n_rows, snap_codes, snap_scales);
    try testing.expectEqualSlices(u8, pk.codes, snap_codes);
    try testing.expectEqualSlices(u8, pk.scales, snap_scales);

    try rt.writeRowsHost(slot1, KV_SRC, n_rows, snap_codes, snap_scales);

    const picks = [_]i32{ 0, 55, 56, 111, 112, 500, 1000, 1500, 2000, 2099, 2099, 0 };
    try expectParity(rt, &sc, slot0, ca, sa, &picks, .{ 3, 4 }, n_rows);
    try expectParity(rt, &sc, slot1, ca, sa, &picks, .{ 3, 4 }, n_rows);
    try testing.expectEqual(@as(u64, 0), rt.counters().worker_errors);
}

// ── Test 8: Prefill direct-LUT, Split-CB prefill spillover, dryOn host ops ────

test "dsv41_offload: prefill direct-LUT, Split-CB prefill spillover, and dryOn host ops" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer gpuOff(was);
    const eng_scope = api.enter(mlx.engine.stream());
    defer eng_scope.end();
    var sc = Scope.plain(testing.allocator, mlx.engine.stream());
    defer sc.deinit();

    const dir = try tmpPath(testing.allocator, "t8");
    defer testing.allocator.free(dir);
    defer wipeDir(dir);
    try freshDir(dir);

    // (a) Direct-LUT mode: is_prefill=true must still take the zero-event direct
    // path (bit-exact vs stock qat, direct_lut_hits up, no worker job resolved).
    {
        var gov: governor_mod.Governor = .{};
        const rt = try makeRt(dir, &gov, 64, 1, true, 64);
        defer rt.destroy();
        const slot = try rt.allocSlot();
        defer rt.freeSlot(slot);

        const n_rows: usize = 200;
        const pk = try makePacked(testing.allocator, 0xD541_0008, n_rows);
        defer testing.allocator.free(pk.codes);
        defer testing.allocator.free(pk.scales);
        const ca = try codesArr(&sc, pk.codes, n_rows);
        const sa = try scalesArr(&sc, pk.scales, n_rows);
        try appendPackedChunked(rt, &sc, slot, pk.codes, pk.scales, n_rows, 56);

        // Direct-LUT mode never sub-tiles prefill (full DS4.1 span of 16).
        try testing.expectEqual(@as(usize, 16), rt.maxPrefillSubSpan(64, n_rows));

        const jobs0 = rt.counters().jobs_resolved;
        const hits0 = rt.counters().direct_lut_hits;
        const picks = [_]i32{ 0, 55, 56, 199, 199, 0, -1, @intCast(n_rows), 1, 199 };
        try expectParityMode(rt, &sc, slot, ca, sa, &picks, .{ 2, 5 }, n_rows, true);
        try testing.expect(rt.counters().direct_lut_hits > hits0);
        try testing.expectEqual(jobs0, rt.counters().jobs_resolved);
        try testing.expectEqual(@as(u64, 0), rt.counters().worker_errors);
    }

    // (b) Split-CB mode (allow_direct_lut=false): is_prefill=true resolves via
    // the worker into the prefill slab, bit-exactly, across SSD-spilled pages
    // AND the still-unsealed tail pages, with worker jobs + pwrites observed.
    {
        var gov: governor_mod.Governor = .{};
        const rt = try makeRt(dir, &gov, 32, 1, false, 64);
        defer rt.destroy();
        const slot = try rt.allocSlot();
        defer rt.freeSlot(slot);

        const n_rows: usize = 2400;
        const pk = try makePacked(testing.allocator, 0xD541_0009, n_rows);
        defer testing.allocator.free(pk.codes);
        defer testing.allocator.free(pk.scales);
        const ca = try codesArr(&sc, pk.codes, n_rows);
        const sa = try scalesArr(&sc, pk.scales, n_rows);
        try appendPackedChunked(rt, &sc, slot, pk.codes, pk.scales, n_rows, 112);
        try rt.flushEpoch();
        _ = rt.manager.flushAll(5000);
        try testing.expect(rt.stats().pwrites > 0);
        // Decoupled caps: prefill_slab_cap=64 bounds unique pages, while
        // prefill_phys_cap = max(64, 16*64) = 1024 bounds topk elements, so a
        // 16-row sub-tile fits the phys buffer. But 2400 rows = 43 pages and
        // the 32-slab pool leaves usable=32-12-2=18 slabs, page_budget =
        // min(64,18)=18 < 43 pages, so the worst-case page bound
        // page_budget/64 = 0 -> clamped 1 row per sub-span here.
        try testing.expectEqual(@as(usize, 1), rt.maxPrefillSubSpan(64, n_rows));

        const jobs0 = rt.counters().jobs_resolved;
        const pwrites0 = rt.stats().pwrites;
        // Cold spilled rows (pages 0..) + unsealed tail rows (last pages) in one window.
        const picks = [_]i32{ 0, 55, 56, 111, 112, 1000, 2000, 2390, 2399, -1 };
        try expectParityMode(rt, &sc, slot, ca, sa, &picks, .{ 2, 5 }, n_rows, true);
        try testing.expect(rt.counters().jobs_resolved > jobs0);
        try testing.expect(rt.stats().pwrites > 0);
        try testing.expect(rt.stats().pwrites >= pwrites0);
        try testing.expectEqual(@as(u64, 0), rt.counters().worker_errors);
    }

    // (c) dryOn (plan.Mode.dry + core.dry_makes, as warmEngineDry runs it): the
    // host row ops are clean no-ops -- readRowsHost zero-fills WITHOUT a manager
    // fetch (no PageNotOnDisk, not even on a slot with nothing appended), and
    // writeRowsHost/truncateLayer/resetSlot mutate no live pool state.
    {
        var gov: governor_mod.Governor = .{};
        const rt = try makeRt(dir, &gov, 64, 2, false, 64);
        defer rt.destroy();
        const slot = try rt.allocSlot();
        defer rt.freeSlot(slot);
        const slot1 = try rt.allocSlot();
        defer rt.freeSlot(slot1);

        // Live baseline on the SAME slot: 112 appended rows, read back bit-exactly.
        const n_rows: usize = 112;
        const pk = try makePacked(testing.allocator, 0xD541_000A, n_rows);
        defer testing.allocator.free(pk.codes);
        defer testing.allocator.free(pk.scales);
        const ca = try codesArr(&sc, pk.codes, n_rows);
        const sa = try scalesArr(&sc, pk.scales, n_rows);
        try appendPackedChunked(rt, &sc, slot, pk.codes, pk.scales, n_rows, 56);
        try rt.flushEpoch();
        const snap_codes = try testing.allocator.alloc(u8, n_rows * CODES_BYTES);
        defer testing.allocator.free(snap_codes);
        const snap_scales = try testing.allocator.alloc(u8, n_rows * SCALES_BYTES);
        defer testing.allocator.free(snap_scales);
        try rt.readRowsHost(slot, KV_SRC, n_rows, snap_codes, snap_scales);
        try testing.expectEqualSlices(u8, pk.codes, snap_codes);
        try testing.expectEqualSlices(u8, pk.scales, snap_scales);

        const errs0 = rt.counters().worker_errors;
        const jobs0 = rt.counters().jobs_resolved;
        const st0 = rt.stats();

        // warmEngineDry shape: DryMakesGuard (dry_makes=true) + DryStage recording
        // (beginRecording .dry) so api.core_mod.dryOn() is true for the host ops.
        const dry_prev = api.core_mod.dry_makes;
        api.core_mod.dry_makes = true;
        defer api.core_mod.dry_makes = dry_prev;
        var rec = plan_api.Recorder.begin(testing.allocator);
        defer rec.deinit();
        var drv: plan_api.Driver = .{ .gpa = testing.allocator };
        defer drv.deinit();
        {
            try api.core_mod.beginRecording(.{ .dry = .{ .driver = &drv, .fill = .zeros } }, &rec);
            defer api.core_mod.endRecording() catch {};
            try testing.expect(api.core_mod.dryOn());

            const dry_codes = try testing.allocator.alloc(u8, n_rows * CODES_BYTES);
            defer testing.allocator.free(dry_codes);
            const dry_scales = try testing.allocator.alloc(u8, n_rows * SCALES_BYTES);
            defer testing.allocator.free(dry_scales);
            @memset(dry_codes, 0xAB);
            @memset(dry_scales, 0xCD);
            // Zero-filled despite the live rows on this slot (a missing guard
            // returns the real bytes here).
            try rt.readRowsHost(slot, KV_SRC, n_rows, dry_codes, dry_scales);
            for (dry_codes) |b| try testing.expectEqual(@as(u8, 0), b);
            for (dry_scales) |b| try testing.expectEqual(@as(u8, 0), b);

            // The warmEngineDry crash shape: a slot with nothing appended -- live
            // the fetch is PageNotOnDisk; under dryOn it must zero-fill cleanly.
            const dry_codes1 = try testing.allocator.alloc(u8, n_rows * CODES_BYTES);
            defer testing.allocator.free(dry_codes1);
            const dry_scales1 = try testing.allocator.alloc(u8, n_rows * SCALES_BYTES);
            defer testing.allocator.free(dry_scales1);
            @memset(dry_codes1, 0xAB);
            @memset(dry_scales1, 0xCD);
            try rt.readRowsHost(slot1, KV_SRC, n_rows, dry_codes1, dry_scales1);
            for (dry_codes1) |b| try testing.expectEqual(@as(u8, 0), b);
            for (dry_scales1) |b| try testing.expectEqual(@as(u8, 0), b);

            // No-ops: must not truncate/seal/append anything in the live pool.
            try rt.writeRowsHost(slot, KV_SRC, n_rows, pk.codes, pk.scales);
            try rt.truncateLayer(slot, KV_SRC, 0);
            try rt.resetSlot(slot);
        }
        var tr = try rec.end();
        tr.deinit();

        try testing.expectEqual(errs0, rt.counters().worker_errors);
        try testing.expectEqual(jobs0, rt.counters().jobs_resolved);
        try testing.expectEqual(st0.preads, rt.stats().preads);
        try testing.expectEqual(st0.pwrites, rt.stats().pwrites);

        // Live pool state untouched by the dry host ops: the baseline rows are
        // still there, bit-exact, after dry mode ends.
        @memset(snap_codes, 0);
        @memset(snap_scales, 0);
        try rt.readRowsHost(slot, KV_SRC, n_rows, snap_codes, snap_scales);
        try testing.expectEqualSlices(u8, pk.codes, snap_codes);
        try testing.expectEqualSlices(u8, pk.scales, snap_scales);
        const base_picks = [_]i32{ 0, 55, 56, 111 };
        try expectParity(rt, &sc, slot, ca, sa, &base_picks, .{ 2, 2 }, n_rows);
        try testing.expectEqual(@as(u64, 0), rt.counters().worker_errors);
    }
}

// ── Test 9: c=4 transition + 16-row wide Split-CB prefill + truncate isolation ──

test "dsv41 offload: c=4 multi-slot Direct-LUT to Split-CB transition, 16-row Split-CB prefill, and SSD spillover parity" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer gpuOff(was);
    const eng_scope = api.enter(mlx.engine.stream());
    defer eng_scope.end();
    var sc = Scope.plain(testing.allocator, mlx.engine.stream());
    defer sc.deinit();

    const dir = try tmpPath(testing.allocator, "t9");
    defer testing.allocator.free(dir);
    defer wipeDir(dir);
    try freshDir(dir);

    var gov: governor_mod.Governor = .{};
    // Tight pool vs admission (c=4 needs 114 slabs; 120/16KiB): four slots
    // appending distinct streams exhaust direct-LUT headroom and force the
    // transition, SSD spill and evictions. Direct-LUT starts ON.
    const rt = try makeRt(dir, &gov, 120, 4, true, 64);
    defer rt.destroy();

    const n_rows: usize = 2400; // 43 pages/slot, 172 total vs 120 pool
    var slots: [4]u8 = undefined;
    var pks: [4]PackedRows = undefined;
    var cas: [4]A = undefined;
    var sas: [4]A = undefined;
    for (0..4) |s| {
        slots[s] = try rt.allocSlot();
        pks[s] = try makePacked(testing.allocator, 0xD541_0900 + @as(u64, @intCast(s)), n_rows);
        cas[s] = try codesArr(&sc, pks[s].codes, n_rows);
        sas[s] = try scalesArr(&sc, pks[s].scales, n_rows);
    }
    defer for (slots) |sl| rt.freeSlot(sl);
    defer for (pks) |pk| {
        testing.allocator.free(pk.codes);
        testing.allocator.free(pk.scales);
    };

    // Interleave appends (one page at a time) so the multi-slot headroom check
    // in appendComp observes pool pressure mid-stream and transitions cleanly.
    for (0..4) |s| try appendPackedChunked(rt, &sc, slots[s], pks[s].codes, pks[s].scales, n_rows, 56);
    try testing.expect(rt.counters().direct_to_ssd_transitions >= 1);
    try rt.flushEpoch();
    _ = rt.manager.flushAll(5000);
    try testing.expect(rt.stats().pwrites > 0);
    try testing.expect(rt.stats().evictions > 0);

    // Wide Split-CB prefill: decoupled phys cap admits 16 rows x topk=64 =
    // 1024 elems; total_pages(2400)=43 <= page_budget=min(64, usable=
    // 120-48-2=70)=64, so the span is phys-bounded at 16.
    try testing.expectEqual(@as(usize, 16), rt.maxPrefillSubSpan(64, n_rows));
    const preads0 = rt.stats().preads;
    const wide_picks = [_]i32{ 0, 55, 56, 111, 112, 500, 1000, 1500, 2000, 2300, 2399, -1, @intCast(n_rows), 7, 7, 2399 };
    // Shape [1,16]: one full 16-row prefill sub-tile in a single job.
    try expectParityMode(rt, &sc, slots[0], cas[0], sas[0], &wide_picks, .{ 1, 16 }, n_rows, true);
    try testing.expect(rt.stats().preads > preads0);

    // Bit-exact parity across all 4 slots on the post-transition Split-CB path.
    const picks = [_]i32{ 0, 55, 56, 111, 112, 500, 1000, 1500, 2000, 2399, -1, @intCast(n_rows) };
    for (0..4) |s| try expectParity(rt, &sc, slots[s], cas[s], sas[s], &picks, .{ 3, 4 }, n_rows);

    // Mid-slab truncate on slot 2 only (row 118, mid page 2), then fresh rows
    // from a distinct stream; slots 0, 1, 3 must stay bit-identical.
    try rt.truncateLayer(slots[2], KV_SRC, 118);
    const pk_v2 = try makePacked(testing.allocator, 0xD541_0902, 32);
    defer testing.allocator.free(pk_v2.codes);
    defer testing.allocator.free(pk_v2.scales);
    try appendPacked(rt, &sc, slots[2], pk_v2.codes, pk_v2.scales, 32, 118);

    const exp_codes = try testing.allocator.alloc(u8, 150 * CODES_BYTES);
    defer testing.allocator.free(exp_codes);
    const exp_scales = try testing.allocator.alloc(u8, 150 * SCALES_BYTES);
    defer testing.allocator.free(exp_scales);
    @memcpy(exp_codes[0 .. 118 * CODES_BYTES], pks[2].codes[0 .. 118 * CODES_BYTES]);
    @memcpy(exp_codes[118 * CODES_BYTES ..], pk_v2.codes);
    @memcpy(exp_scales[0 .. 118 * SCALES_BYTES], pks[2].scales[0 .. 118 * SCALES_BYTES]);
    @memcpy(exp_scales[118 * SCALES_BYTES ..], pk_v2.scales);
    const ca2 = try codesArr(&sc, exp_codes, 150);
    const sa2 = try scalesArr(&sc, exp_scales, 150);
    const trunc_picks = [_]i32{ 0, 55, 56, 111, 112, 117, 118, 119, 148, 149, 149, 117 };
    try expectParity(rt, &sc, slots[2], ca2, sa2, &trunc_picks, .{ 3, 4 }, 150);

    for ([_]usize{ 0, 1, 3 }) |s| try expectParity(rt, &sc, slots[s], cas[s], sas[s], &picks, .{ 3, 4 }, n_rows);
    try testing.expectEqual(@as(u64, 0), rt.counters().worker_errors);
}
