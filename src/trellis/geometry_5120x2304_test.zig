//! DeepSeek-V4.1-Flash STQ kernels at the pack's own geometry, synthetic: the rate-group chain at 5120 -> 2304 -> 5120
//! over PAIR1 groups at n24/26 and the mixed class (gate/up n32, down n26), and the shared expert as a one-expert
//! chain, each scored against a dense f64 product of the host tile decode, the f32 truth. The real-pack cases are
//! `src/dsv41/dsv41_stq_real_test.zig`.
const std = @import("std");
const mlx = @import("tensor_host").tensor;
const exl3 = @import("sushi_trellis_sources").format;
const kernels = @import("expert_trellis_kernels.zig");
const rate_groups = @import("rate_groups.zig");
const root = @import("root.zig");
const bench = @import("synth.zig");
const truth = @import("f32_truth.zig");

const relRms = truth.relRms;
const toF32 = truth.toF32;
const activations = truth.activations;
const reshaped = truth.reshaped;
const routedErr = truth.routedErr;
const Dense = truth.Dense;
const LIMIT = truth.LIMIT;
const PAIR1: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };

const Group = struct { n: [3]u32, experts: u32 };

// A 16-row batch runs the decode arm the 5-row verify block does.
const GEOMETRY_ROW_COUNTS = [_]usize{ 1, 5, 17 };

test "dsv41 geometry: the grouped chain at 5120x2304 over n24, n26 and a mixed class holds the f32-truth bar" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    kernels.setDecodeParams(PAIR1);
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xd54e);
    const rnd = prng.random();
    // The pack's two largest classes and its mixed one; every rate's bit layout is held at 512x256 by rate_groups.zig.
    const groups = [_]Group{
        .{ .n = .{ 26, 26, 26 }, .experts = 1 },
        .{ .n = .{ 24, 24, 24 }, .experts = 1 },
        .{ .n = .{ 32, 32, 26 }, .experts = 1 },
    };
    const hidden: usize = 5120;
    const inter: usize = 2304;
    var banks: [groups.len]root.Bank = undefined;
    var dense: [groups.len]Dense = undefined;
    for (groups, 0..) |g, i| {
        banks[i] = try bench.makeBank(rnd, hidden, inter, g.n, g.experts, 0.0126, 1.03);
    }
    for (groups, 0..) |g, i| {
        dense[i] = try Dense.of(alloc, banks[i], 0, hidden, inter, g.n, PAIR1);
    }
    var rb = try rate_groups.Ragged.init(s, &banks);
    defer rb.deinit();
    defer for (&banks) |*b| bench.freeBank(b);
    for (GEOMETRY_ROW_COUNTS) |rows| {
        const err = try routedErr(alloc, s, &rb, &dense, rnd, hidden, inter, rows, 3, 4);
        const routed_i8 = rows > kernels.DECODE_ROWS_MAX and rate_groups.rateGroupsInt8Serves(&rb, PAIR1) and
            root.policy.routedInt8PrefillOn(root.device.current().class, rb.tile_major, @intCast(rows), rb.policyExperts(), 3, kernels.int8MoeOverride());
        const bar: f64 = if (routed_i8) 0.025 else 0.005;
        if (err >= bar) std.debug.print("dsv41 geometry rows {d}: relRms {d}\n", .{ rows, err });
        try t.expect(err < bar);
    }
}

test "dsv41 geometry: the shared expert as a one-expert fused chain gives a row the same bytes at every decode width and holds the f32-truth bar" {
    try sharedChainCase(5120, 2304);
    // The tiny serving pack's geometry.
    try sharedChainCase(256, 128);
}

fn sharedChainCase(hidden: usize, inter: usize) !void {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const dec = exl3.Decode.tabled(.spec1, .w15);
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x5a4e);
    const rnd = prng.random();
    var bank = try bench.makeBank(rnd, hidden, inter, .{ 64, 64, 64 }, 1, 0.0126, 1.03);
    defer bench.freeBank(&bank);
    const dense = try Dense.of(alloc, bank, 0, hidden, inter, .{ 64, 64, 64 }, dec);
    // The one-row arm and the verify block's (`GEOMETRY_ROW_COUNTS`).
    const widths = [_]usize{ 1, 5 };
    const most = widths[widths.len - 1];
    const act = try activations(alloc, rnd, most, hidden, 4);
    defer _ = mlx.mlx_array_free(act.x);
    const zeros: [most]u32 = @splat(0);
    const unit: [most]f32 = @splat(1);
    // Each row count takes the first rows of one draw: the truth is computed once per row, for every width and dtype.
    const want_all = try alloc.alloc(f64, most * hidden);
    for (0..most) |r| try dense.run(alloc, act.vals[r * hidden ..][0..hidden], hidden, inter, LIMIT, want_all[r * hidden ..][0..hidden]);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        var first: ?[]f32 = null;
        for (widths) |rows| {
            var xs = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xs);
            try mlx.check(mlx.mlx_slice(&xs, act.x, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(rows), @intCast(hidden) }, 2, &[_]c_int{ 1, 1 }, 2, s));
            var xr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xr);
            try mlx.check(mlx.mlx_astype(&xr, xs, dt, s));
            const x3 = try reshaped(s, xr, &.{ 1, @intCast(rows), @intCast(hidden) });
            defer _ = mlx.mlx_array_free(x3);
            const ids = mlx.mlx_array_new_data(&zeros, &[_]c_int{ 1, @intCast(rows), 1 }, 3, .uint32);
            defer _ = mlx.mlx_array_free(ids);
            const sc = mlx.mlx_array_new_data(&unit, &[_]c_int{ 1, @intCast(rows), 1 }, 3, .float32);
            defer _ = mlx.mlx_array_free(sc);
            const y = try root.moeClamped(s, x3, bank, ids, sc, dec, LIMIT);
            defer _ = mlx.mlx_array_free(y);
            var cy = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cy);
            const got = try toF32(s, y, &cy);
            for (got) |v| try t.expect(std.math.isFinite(v));
            const want = want_all[0..got.len];
            const err = relRms(got, want);
            if (err >= 0.005) std.debug.print("dsv41 shared chain rows {d}: relRms {d}\n", .{ rows, err });
            try t.expect(err < 0.005);
            if (first) |f| {
                if (!std.mem.eql(u8, std.mem.sliceAsBytes(f[0..hidden]), std.mem.sliceAsBytes(got[0..hidden]))) std.debug.print("dsv41 shared chain {s}: row 0 at {d} rows differs from its serial row\n", .{ @tagName(dt), rows });
                try t.expectEqualSlices(u8, std.mem.sliceAsBytes(f[0..hidden]), std.mem.sliceAsBytes(got[0..hidden]));
            } else first = try alloc.dupe(f32, got);
        }
    }
}

test "exl3 prefill fast path: bit-exact parity at L=4096 on 5120x512, 5120x640, and 5120x1152" {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const prev_i8 = kernels.int8MoeForcePtr().*;
    defer kernels.int8MoeForcePtr().* = prev_i8;
    kernels.int8MoeForcePtr().* = false;
    const prev_fast = kernels.prefill_fast_override;
    defer kernels.prefill_fast_override = prev_fast;
    kernels.setDecodeParams(PAIR1);
    defer kernels.setDecodeParams(.mul1);

    const hidden: usize = 5120;
    const sdec = exl3.Decode.tabled(.spec1, .w15);
    const Sub = struct { rows: usize, limit: c_int, with_sentinel: bool };
    const ShapeCase = struct { inter: usize, topk: usize, subs: []const Sub };
    const shape_cases = [_]ShapeCase{
        // Share the 5120x640 banks, tile-major copy, shared expert, and activation draw across L=4096 and rows=35.
        .{ .inter = 640, .topk = 6, .subs = &.{
            .{ .rows = 4096, .limit = 0, .with_sentinel = false },
            .{ .rows = 35, .limit = 0, .with_sentinel = true },
        } },
        .{ .inter = 512, .topk = 8, .subs = &.{
            .{ .rows = 4096, .limit = 10, .with_sentinel = true },
        } },
        .{ .inter = 1152, .topk = 6, .subs = &.{
            .{ .rows = 4096, .limit = -10, .with_sentinel = false },
        } },
    };

    for (shape_cases, 0..) |sc, ci| {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        var prng = std.Random.DefaultPrng.init(0xF457_0001 + ci * 97);
        const rnd = prng.random();

        const groups = [_]Group{
            .{ .n = .{ 56, 56, 56 }, .experts = 4 },
            .{ .n = .{ 48, 48, 48 }, .experts = 4 },
            .{ .n = .{ 40, 40, 40 }, .experts = 4 },
        };
        const n_experts: u32 = 12;
        var banks: [groups.len]root.Bank = undefined;
        for (groups, 0..) |g, i| {
            banks[i] = try bench.makeBank(rnd, hidden, sc.inter, g.n, g.experts, 0.0126, 1.03);
        }
        defer for (&banks) |*b| bench.freeBank(b);

        var rb_pack = try rate_groups.Ragged.init(s, &banks);
        defer rb_pack.deinit();
        var rb = try rate_groups.tileMajorCopy(s, &rb_pack);
        defer rb.deinit();

        var sbank = try bench.makeBank(rnd, hidden, sc.inter, .{ 80, 80, 80 }, 1, 0.0126, 1.03);
        defer bench.freeBank(&sbank);
        const se: rate_groups.SharedExpert = .{ .bank = sbank, .dec = sdec };

        const max_rows = sc.subs[0].rows;
        const xh = try alloc.alloc(u16, max_rows * hidden);
        for (xh) |*v| v.* = @truncate(@as(u32, @bitCast((rnd.float(f32) * 2 - 1) * 0.5)) >> 16);
        const x_full = try @import("host_side.zig").made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(max_rows), @intCast(hidden) }, 2, .bfloat16));
        defer _ = mlx.mlx_array_free(x_full);

        const max_slots = max_rows * sc.topk;
        const ids_buf = try alloc.alloc(u32, max_slots);
        const sc_buf = try alloc.alloc(f32, max_slots);
        for (0..max_rows) |r| {
            const row = ids_buf[r * sc.topk ..][0..sc.topk];
            var seen_mask: u16 = 0;
            var k: usize = 0;
            while (k < sc.topk) {
                const pick = rnd.uintLessThan(u32, n_experts);
                const bit = @as(u16, 1) << @intCast(pick);
                if ((seen_mask & bit) != 0) continue;
                seen_mask |= bit;
                row[k] = pick;
                k += 1;
            }
        }
        for (sc_buf) |*v| v.* = 0.05 + rnd.float(f32) * 0.2;

        for (sc.subs) |sub| {
            const nslots = sub.rows * sc.topk;
            const ids_sub = if (sub.with_sentinel) blk: {
                const copy = try alloc.dupe(u32, ids_buf[0..nslots]);
                for (0..sub.rows) |r| {
                    if (r % 17 == 0) copy[r * sc.topk + sc.topk - 1] = n_experts + 3;
                }
                break :blk copy;
            } else ids_buf[0..nslots];
            const sc_sub = if (sub.with_sentinel) blk: {
                const copy = try alloc.dupe(f32, sc_buf[0..nslots]);
                for (copy, 0..) |*v, idx| {
                    if (ids_sub[idx] >= n_experts) v.* = 0.0;
                }
                break :blk copy;
            } else sc_buf[0..nslots];

            var x_slice = mlx.mlx_array_new();
            const use_slice = sub.rows != max_rows;
            defer if (use_slice) {
                _ = mlx.mlx_array_free(x_slice);
            };
            if (use_slice) {
                try mlx.check(mlx.mlx_slice(&x_slice, x_full, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(sub.rows), @intCast(hidden) }, 2, &[_]c_int{ 1, 1 }, 2, s));
            }
            const x = if (use_slice) x_slice else x_full;

            const slots = try @import("host_side.zig").made(mlx.mlx_array_new_data(ids_sub.ptr, &[_]c_int{@intCast(nslots)}, 1, .uint32));
            defer _ = mlx.mlx_array_free(slots);
            const scores = try @import("host_side.zig").made(mlx.mlx_array_new_data(sc_sub.ptr, &[_]c_int{@intCast(nslots)}, 1, .float32));
            defer _ = mlx.mlx_array_free(scores);

            kernels.prefill_fast_override = false;
            const y_base = (try rate_groups.moePrefillSharedFusedEarly(s, x, &rb, slots, scores, @intCast(sc.topk), sub.limit, se, null)).?;
            defer _ = mlx.mlx_array_free(y_base);

            kernels.prefill_fast_override = true;
            const y_fast = (try rate_groups.moePrefillSharedFusedEarly(s, x, &rb, slots, scores, @intCast(sc.topk), sub.limit, se, null)).?;
            defer _ = mlx.mlx_array_free(y_fast);

            const ev = mlx.mlx_vector_array_new_data(&.{ y_base, y_fast }, 2);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));

            const base_p = mlx.mlx_array_data_float32(y_base) orelse return error.TestUnexpectedResult;
            const fast_p = mlx.mlx_array_data_float32(y_fast) orelse return error.TestUnexpectedResult;
            try std.testing.expectEqualSlices(f32, base_p[0 .. sub.rows * hidden], fast_p[0 .. sub.rows * hidden]);
        }
    }
}
