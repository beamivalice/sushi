//! DeepSeek-V4.1 (`dsv41`) pure-Metal GPU correctness suite for `litegpu-test`.
//!
//! Covers:
//! - `dsv41_gate` (SIMD router logits, bf16 & f32, multi-row L=1,3,16,17,32 + row independence + width invariance)
//! - `sushi_router_pf_nax` (shared NAX 64x64 router logits, full-tile + boundary TG-staged + non-multiple BK + row independence)
//! - `dsv41_attn_nax_kt32` (multi-tile KT=32 NAX attention over window + compressed KV with N_KV >= 133, OT=f32 plain & OT=bf16 EPI inverse-RoPE)
//! - `dsv41_index_scores_fp4` (2x K-half tiled 8 KiB TG packed FP4 indexer scores: MXFP4/NVFP4, bf16/f32 weights, non-multiple nb, G=2/6/32/128, bit-exact)
const std = @import("std");
const h = @import("harness.zig");
const math = @import("math.zig");

const Context = h.Context;

fn cpuMatmulBf16ToF32(x_bf16: []const u16, w_bf16: []const u16, out: []f32, L: usize, E: usize, D: usize) void {
    for (0..L) |l| {
        for (0..E) |e| {
            var acc: f64 = 0.0;
            const xr = x_bf16[l * D ..][0..D];
            const wr = w_bf16[e * D ..][0..D];
            for (0..D) |k| {
                acc += @as(f64, math.bf16BitsToF32(xr[k])) * @as(f64, math.bf16BitsToF32(wr[k]));
            }
            out[l * E + e] = @floatCast(acc);
        }
    }
}

fn cpuMatmulF32(x: []const f32, w: []const f32, out: []f32, L: usize, E: usize, D: usize) void {
    for (0..L) |l| {
        for (0..E) |e| {
            var acc: f64 = 0.0;
            const xr = x[l * D ..][0..D];
            const wr = w[e * D ..][0..D];
            for (0..D) |k| acc += @as(f64, xr[k]) * @as(f64, wr[k]);
            out[l * E + e] = @floatCast(acc);
        }
    }
}

fn runGateSimdOnce(
    ctx: *Context,
    dt: h.Dtype,
    x_bytes: []const u8,
    w_bytes: []const u8,
    L: usize,
    E: usize,
    D: usize,
    out_host: []f32,
) !void {
    const sgs: i32 = 4;
    const res = try ctx.resolveCatalog(
        "dsv41_gate",
        &.{ .{ .name = "x", .dtype = dt }, .{ .name = "w", .dtype = dt } },
        &.{.float32},
        &.{.{ .name = "SGS", .value = .{ .int = sgs } }},
    );
    const pipe = try ctx.pipelineFromResolved(&res);
    defer pipe.release();

    const bx = try ctx.allocInput(x_bytes.len);
    defer bx.release();
    @memcpy(bx.payloadBytes(), x_bytes);
    const bw = try ctx.allocInput(w_bytes.len);
    defer bw.release();
    @memcpy(bw.payloadBytes(), w_bytes);
    const bout = try ctx.allocOutput(L * E * @sizeOf(f32));
    defer bout.release();

    const x_shape = [_]i32{ @intCast(L), @intCast(D) };
    const w_shape = [_]i32{ @intCast(E), @intCast(D) };

    const pass = ctx.dev.begin();
    pass.pipeline(pipe);
    Context.bindBuffer(pass, bx, 0);
    pass.bytes(std.mem.sliceAsBytes(&x_shape), 1);
    Context.bindBuffer(pass, bw, 2);
    pass.bytes(std.mem.sliceAsBytes(&w_shape), 3);
    Context.bindBuffer(pass, bout, 4);
    pass.dispatchGroups(
        .{ .x = if (L == 1) E else @min(E, 384), .y = 1, .z = 1 },
        .{ .x = 32, .y = @intCast(sgs), .z = 1 },
    );
    _ = try ctx.commitAndVerify(pass, &.{ bx, bw, bout });
    @memcpy(out_host, bout.payloadConstAs(f32));
}

fn testGateSimd(ctx: *Context) !void {
    const a = ctx.alloc();
    const D: usize = 256;
    const E: usize = 72;
    const max_L: usize = 32;

    var rng = math.Rng.init(0xD541_0001);
    const x_bf = try a.alloc(u16, max_L * D);
    const w_bf = try a.alloc(u16, E * D);
    for (x_bf) |*v| v.* = rng.nextBf16(0.5);
    for (w_bf) |*v| v.* = rng.nextBf16(0.5);

    const ref_all = try a.alloc(f32, max_L * E);
    cpuMatmulBf16ToF32(x_bf, w_bf, ref_all, max_L, E, D);

    const row0_l1 = try a.alloc(f32, E);
    for ([_]usize{ 1, 3, 16, 17, 32 }) |L| {
        const got = try a.alloc(f32, L * E);
        try runGateSimdOnce(
            ctx,
            .bfloat16,
            std.mem.sliceAsBytes(x_bf[0 .. L * D]),
            std.mem.sliceAsBytes(w_bf),
            L,
            E,
            D,
            got,
        );
        try ctx.expectStats(math.compareF32(got, ref_all[0 .. L * E], 5e-4, 5e-4), "dsv41_gate bf16 vs f32 ref");
        if (L == 1) {
            @memcpy(row0_l1, got[0..E]);
        } else {
            // Width invariance: row 0 at L=3,16,17,32 must match L=1 bit-for-bit.
            try ctx.expectEqualBytes(std.mem.sliceAsBytes(got[0..E]), std.mem.sliceAsBytes(row0_l1), "dsv41_gate width invariance row0");
        }
    }

    // Row-independence for 1 < L < 16 (L=3): mutating row 1 must not move row 0 or row 2.
    const x_mut = try a.dupe(u16, x_bf[0 .. 3 * D]);
    for (x_mut[D .. 2 * D], 0..) |*v, k| v.* = math.f32ToBf16Bits(if (k % 2 == 0) 64.0 else -64.0);
    const got_base = try a.alloc(f32, 3 * E);
    const got_mut = try a.alloc(f32, 3 * E);
    try runGateSimdOnce(ctx, .bfloat16, std.mem.sliceAsBytes(x_bf[0 .. 3 * D]), std.mem.sliceAsBytes(w_bf), 3, E, D, got_base);
    try runGateSimdOnce(ctx, .bfloat16, std.mem.sliceAsBytes(x_mut), std.mem.sliceAsBytes(w_bf), 3, E, D, got_mut);
    try ctx.expectEqualBytes(std.mem.sliceAsBytes(got_mut[0..E]), std.mem.sliceAsBytes(got_base[0..E]), "dsv41_gate row-indep row0");
    try ctx.expectEqualBytes(std.mem.sliceAsBytes(got_mut[2 * E .. 3 * E]), std.mem.sliceAsBytes(got_base[2 * E .. 3 * E]), "dsv41_gate row-indep row2");

    // Exercise grid-stride expert loop (`e += n_tgs` when E > gate_max_tgs = 384) at L = 17.
    const E_wide: usize = 400;
    const w_wide = try a.alloc(u16, E_wide * D);
    for (w_wide) |*v| v.* = rng.nextBf16(0.5);
    const ref_wide = try a.alloc(f32, 17 * E_wide);
    cpuMatmulBf16ToF32(x_bf[0 .. 17 * D], w_wide, ref_wide, 17, E_wide, D);
    const got_wide = try a.alloc(f32, 17 * E_wide);
    try runGateSimdOnce(ctx, .bfloat16, std.mem.sliceAsBytes(x_bf[0 .. 17 * D]), std.mem.sliceAsBytes(w_wide), 17, E_wide, D, got_wide);
    try ctx.expectStats(math.compareF32(got_wide, ref_wide, 5e-4, 5e-4), "dsv41_gate bf16 E=400 grid-stride");

    // Also verify f32x f32 path (L=17).
    const x_f32 = try a.alloc(f32, 17 * D);
    const w_f32 = try a.alloc(f32, E * D);
    for (x_f32) |*v| v.* = rng.nextF32(0.5);
    for (w_f32) |*v| v.* = rng.nextF32(0.5);
    const ref_f32 = try a.alloc(f32, 17 * E);
    cpuMatmulF32(x_f32, w_f32, ref_f32, 17, E, D);
    const got_f32 = try a.alloc(f32, 17 * E);
    try runGateSimdOnce(ctx, .float32, std.mem.sliceAsBytes(x_f32), std.mem.sliceAsBytes(w_f32), 17, E, D, got_f32);
    try ctx.expectStats(math.compareF32(got_f32, ref_f32, 1e-4, 1e-4), "dsv41_gate f32 vs f32 ref");

    // Multi-SG non-multiple-of-1024 K-tail check (D=1288, E=72): all 4 SGs active + partial tail;
    // verify L=1 (nr==1) vs L=9 (nr==8 + tail nr==1) bit-exact row0 invariance and tolerance vs ref.
    {
        const Dt: usize = 1288;
        const Et: usize = 72;
        const xt = try a.alloc(u16, 9 * Dt);
        const wt = try a.alloc(u16, Et * Dt);
        for (xt) |*v| v.* = rng.nextBf16(0.5);
        for (wt) |*v| v.* = rng.nextBf16(0.5);
        const ref9 = try a.alloc(f32, 9 * Et);
        cpuMatmulBf16ToF32(xt, wt, ref9, 9, Et, Dt);
        const got1 = try a.alloc(f32, Et);
        const got9 = try a.alloc(f32, 9 * Et);
        try runGateSimdOnce(ctx, .bfloat16, std.mem.sliceAsBytes(xt[0..Dt]), std.mem.sliceAsBytes(wt), 1, Et, Dt, got1);
        try runGateSimdOnce(ctx, .bfloat16, std.mem.sliceAsBytes(xt), std.mem.sliceAsBytes(wt), 9, Et, Dt, got9);
        try ctx.expectStats(math.compareF32(got9, ref9, 5e-4, 5e-4), "dsv41_gate bf16 D1288 L9 vs f32 ref");
        try ctx.expectEqualBytes(std.mem.sliceAsBytes(got9[0..Et]), std.mem.sliceAsBytes(got1), "dsv41_gate D1288 multi-SG width invariance row0");
    }

    // Realistic decode shape (L=12, D=5120, E=384 bf16): single dispatch each for L=1 and L=12;
    // verify tolerance vs f64 ref AND bit-exact L=1 vs L=12 row0 invariance across all 4 SGs.
    {
        const L12: usize = 12;
        const D12: usize = 5120;
        const E12: usize = 384;
        const x12 = try a.alloc(u16, L12 * D12);
        const w12 = try a.alloc(u16, E12 * D12);
        for (x12) |*v| v.* = rng.nextBf16(0.5);
        for (w12) |*v| v.* = rng.nextBf16(0.5);
        const ref12 = try a.alloc(f32, L12 * E12);
        cpuMatmulBf16ToF32(x12, w12, ref12, L12, E12, D12);
        const got1 = try a.alloc(f32, E12);
        const got12 = try a.alloc(f32, L12 * E12);
        try runGateSimdOnce(ctx, .bfloat16, std.mem.sliceAsBytes(x12[0..D12]), std.mem.sliceAsBytes(w12), 1, E12, D12, got1);
        try runGateSimdOnce(ctx, .bfloat16, std.mem.sliceAsBytes(x12), std.mem.sliceAsBytes(w12), L12, E12, D12, got12);
        try ctx.expectStats(math.compareF32(got12, ref12, 5e-4, 5e-4), "dsv41_gate bf16 L12 D5120 E384 vs f32 ref");
        try ctx.expectEqualBytes(std.mem.sliceAsBytes(got12[0..E12]), std.mem.sliceAsBytes(got1), "dsv41_gate D5120 multi-SG width invariance row0");
    }
}

fn runGateNaxOnce(
    ctx: *Context,
    x_bf: []const u16,
    w_bf: []const u16,
    L: usize,
    E: usize,
    D: usize,
    out_host: []f32,
) !void {
    const res = try ctx.resolveCatalog(
        "sushi_router_pf_nax",
        &.{ .{ .name = "x", .dtype = .bfloat16 }, .{ .name = "w", .dtype = .bfloat16 } },
        &.{.float32},
        &.{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }},
    );
    const pipe = try ctx.pipelineFromResolved(&res);
    defer pipe.release();

    const bx = try ctx.allocInputSlice(u16, x_bf);
    defer bx.release();
    const bw = try ctx.allocInputSlice(u16, w_bf);
    defer bw.release();
    const bout = try ctx.allocOutput(L * E * @sizeOf(f32));
    defer bout.release();

    const x_shape = [_]i32{ @intCast(L), @intCast(D) };
    const w_shape = [_]i32{ @intCast(E), @intCast(D) };

    const pass = ctx.dev.begin();
    pass.pipeline(pipe);
    Context.bindBuffer(pass, bx, 0);
    pass.bytes(std.mem.sliceAsBytes(&x_shape), 1);
    Context.bindBuffer(pass, bw, 2);
    pass.bytes(std.mem.sliceAsBytes(&w_shape), 3);
    Context.bindBuffer(pass, bout, 4);
    pass.dispatchGroups(
        .{ .x = (E + 63) / 64, .y = (L + 63) / 64, .z = 1 },
        .{ .x = 128, .y = 1, .z = 1 },
    );
    _ = try ctx.commitAndVerify(pass, &.{ bx, bw, bout });
    @memcpy(out_host, bout.payloadConstAs(f32));
}

fn testGateLogitsNax(ctx: *Context) !void {
    const a = ctx.alloc();
    const D: usize = 256;
    const E: usize = 72; // 64 full-tile + 8 boundary columns
    const max_L: usize = 64;

    var rng = math.Rng.init(0xD541_0002);
    const x_bf = try a.alloc(u16, max_L * D);
    const w_bf = try a.alloc(u16, E * D);
    for (x_bf) |*v| v.* = rng.nextBf16(0.5);
    for (w_bf) |*v| v.* = rng.nextBf16(0.5);

    const ref_all = try a.alloc(f32, max_L * E);
    cpuMatmulBf16ToF32(x_bf, w_bf, ref_all, max_L, E, D);

    const row0_l1 = try a.alloc(f32, E);
    const rows_l3 = try a.alloc(f32, 3 * E);

    for ([_]usize{ 1, 3, 16, 17, 32, 64 }) |L| {
        const got = try a.alloc(f32, L * E);
        try runGateNaxOnce(ctx, x_bf[0 .. L * D], w_bf, L, E, D, got);
        try ctx.expectStats(math.compareF32(got, ref_all[0 .. L * E], 5e-4, 5e-4), "sushi_router_pf_nax vs f32 ref");
        if (L == 1) {
            @memcpy(row0_l1, got[0..E]);
        } else {
            // Width invariance across boundary TG-staged tiles AND full 64x64 direct-device tiles.
            try ctx.expectEqualBytes(std.mem.sliceAsBytes(got[0..E]), std.mem.sliceAsBytes(row0_l1), "sushi_router_pf_nax width invariance row0");
        }
        if (L == 3) {
            @memcpy(rows_l3, got[0 .. 3 * E]);
        } else if (L > 3) {
            try ctx.expectEqualBytes(std.mem.sliceAsBytes(got[0 .. 3 * E]), std.mem.sliceAsBytes(rows_l3), "sushi_router_pf_nax width invariance rows 0..2");
        }
    }

    // Row independence for 1 < L < 16 (L=3): heavily perturb row 1 and verify rows 0 & 2 are bit-identical.
    const x_mut = try a.dupe(u16, x_bf[0 .. 3 * D]);
    for (x_mut[D .. 2 * D], 0..) |*v, k| v.* = math.f32ToBf16Bits(if (k % 2 == 0) 96.0 else -96.0);
    const got_mut = try a.alloc(f32, 3 * E);
    try runGateNaxOnce(ctx, x_mut, w_bf, 3, E, D, got_mut);
    try ctx.expectEqualBytes(std.mem.sliceAsBytes(got_mut[0..E]), std.mem.sliceAsBytes(rows_l3[0..E]), "sushi_router_pf_nax row-indep row0");
    try ctx.expectEqualBytes(std.mem.sliceAsBytes(got_mut[2 * E .. 3 * E]), std.mem.sliceAsBytes(rows_l3[2 * E .. 3 * E]), "sushi_router_pf_nax row-indep row2");

    // Non-multiple-of-64 D tail (D=136, E=64, L=17) forces boundary TG-staged K-tail path.
    const D2: usize = 136;
    const E2: usize = 64;
    const L2: usize = 17;
    const x2 = try a.alloc(u16, L2 * D2);
    const w2 = try a.alloc(u16, E2 * D2);
    for (x2) |*v| v.* = rng.nextBf16(0.5);
    for (w2) |*v| v.* = rng.nextBf16(0.5);
    const ref2 = try a.alloc(f32, L2 * E2);
    cpuMatmulBf16ToF32(x2, w2, ref2, L2, E2, D2);
    const got2 = try a.alloc(f32, L2 * E2);
    try runGateNaxOnce(ctx, x2, w2, L2, E2, D2, got2);
    try ctx.expectStats(math.compareF32(got2, ref2, 5e-4, 5e-4), "sushi_router_pf_nax D=136 tail vs f32 ref");
}

fn cpuAttnKt32Ref(
    a: std.mem.Allocator,
    q_bf: []const u16,
    keys_bf: []const u16,
    comp_bf: []const u16,
    topk: []const i32,
    sink_bf: []const u16,
    freqs: []const f32,
    L: usize,
    H: usize,
    D: usize,
    wp: usize,
    window: usize,
    K: usize,
    nc: usize,
    scale: f32,
    epi: bool,
    pos0: usize,
    rd: usize,
    out_f32: []f32,
) !void {
    const scores = try a.alloc(f64, window + K);
    const kv_ptrs = try a.alloc([]const u16, window + K);
    defer a.free(scores);
    defer a.free(kv_ptrs);

    for (0..L) |l| {
        const c1 = wp + l;
        const c0 = if (c1 + 1 > window) c1 + 1 - window else 0;
        const nw = c1 - c0 + 1;

        var n_valid: usize = 0;
        for (0..nw) |t| {
            kv_ptrs[n_valid] = keys_bf[(c0 + t) * D ..][0..D];
            n_valid += 1;
        }
        for (0..K) |k_i| {
            const cid = topk[l * K + k_i];
            if (cid >= 0 and @as(usize, @intCast(cid)) < nc) {
                kv_ptrs[n_valid] = comp_bf[@as(usize, @intCast(cid)) * D ..][0..D];
                n_valid += 1;
            }
        }

        for (0..H) |h_i| {
            const qr = q_bf[(l * H + h_i) * D ..][0..D];
            var max_s: f64 = @floatCast(math.bf16BitsToF32(sink_bf[h_i]));
            for (0..n_valid) |j| {
                var dot: f64 = 0.0;
                const kr = kv_ptrs[j];
                for (0..D) |d| {
                    dot += @as(f64, math.bf16BitsToF32(qr[d])) * @as(f64, math.bf16BitsToF32(kr[d]));
                }
                const s_val = dot * @as(f64, scale);
                scores[j] = s_val;
                if (s_val > max_s) max_s = s_val;
            }
            var lsum: f64 = @exp(@as(f64, math.bf16BitsToF32(sink_bf[h_i])) - max_s);
            for (0..n_valid) |j| {
                scores[j] = @exp(scores[j] - max_s);
                lsum += scores[j];
            }
            const inv = 1.0 / lsum;
            const dst = out_f32[(l * H + h_i) * D ..][0..D];
            for (0..D) |d| {
                var acc: f64 = 0.0;
                for (0..n_valid) |j| {
                    acc += scores[j] * @as(f64, math.bf16BitsToF32(kv_ptrs[j][d]));
                }
                dst[d] = @floatCast(acc * inv);
            }
            if (epi and rd > 0) {
                // Match kernel epilogue: round to bf16 before inverse RoPE on tail RD channels, then round to bf16.
                for (0..D) |d| dst[d] = math.roundBf16(dst[d]);
                const head = D - rd;
                const pos_f: f64 = @floatFromInt(pos0 + l);
                var p: usize = 0;
                while (p < rd / 2) : (p += 1) {
                    const theta = pos_f * @as(f64, freqs[p]);
                    const cs: f64 = @cos(theta);
                    const sn: f64 = -@sin(theta);
                    const x1: f64 = dst[head + 2 * p];
                    const x2: f64 = dst[head + 2 * p + 1];
                    dst[head + 2 * p] = math.roundBf16(@floatCast(x1 * cs - x2 * sn));
                    dst[head + 2 * p + 1] = math.roundBf16(@floatCast(x1 * sn + x2 * cs));
                }
            }
        }
    }
}

fn testAttnNaxKt32(ctx: *Context) !void {
    const a = ctx.alloc();
    const L: usize = 4;
    const H: usize = 16;
    const D: usize = 256;
    const wp: usize = 96; // Phase 1: nw = 97..100 (4 KT=32 tiles!)
    const window: usize = 128;
    const nc: usize = 48;
    const K: usize = 40; // Phase 2: 2 KT=32 tiles with valid_mask tail & sentinels -> N_KV >= 133!
    const keys_total = wp + L;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const rd: usize = 64;
    const pos0: usize = 7;

    var rng = math.Rng.init(0xD541_0003);
    const q_bf = try a.alloc(u16, L * H * D);
    const keys_bf = try a.alloc(u16, keys_total * D);
    const comp_bf = try a.alloc(u16, nc * D);
    const sink_bf = try a.alloc(u16, H);
    const topk = try a.alloc(i32, L * K);
    const freqs = try a.alloc(f32, rd / 2);

    for (q_bf) |*v| v.* = rng.nextBf16(0.4);
    for (keys_bf) |*v| v.* = rng.nextBf16(0.4);
    for (comp_bf) |*v| v.* = rng.nextBf16(0.4);
    for (sink_bf) |*v| v.* = rng.nextBf16(0.3);
    for (0..L) |l| {
        for (0..K) |k_i| {
            // Mix valid compressed rows across [0, nc) plus -1 sentinels on tail lanes to test valid_mask.
            topk[l * K + k_i] = if (k_i >= K - 4 and (k_i & 1) == 1) -1 else @intCast((l * 13 + k_i * 7) % nc);
        }
    }
    for (freqs, 0..) |*f, i| {
        const exp_v = -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(rd));
        f.* = @floatCast(std.math.pow(f64, 10000.0, exp_v));
    }

    const bq = try ctx.allocInputSlice(u16, q_bf);
    defer bq.release();
    const bkeys = try ctx.allocInputSlice(u16, keys_bf);
    defer bkeys.release();
    const bcomp = try ctx.allocInputSlice(u16, comp_bf);
    defer bcomp.release();
    const btopk = try ctx.allocInputSlice(i32, topk);
    defer btopk.release();
    const bsink = try ctx.allocInputSlice(u16, sink_bf);
    defer bsink.release();
    const bscal = try ctx.allocInputSlice(f32, &.{scale});
    defer bscal.release();
    const bfreqs = try ctx.allocInputSlice(f32, freqs);
    defer bfreqs.release();

    const q_shape = [_]i32{ @intCast(L), @intCast(H), @intCast(D) };
    const ins = [_]h.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "keys", .dtype = .bfloat16 },
        .{ .name = "comp", .dtype = .bfloat16 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .bfloat16 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
        .{ .name = "freqs", .dtype = .float32 },
    };

    // Arm 1: OT=f32, EPI=0 — catches any missing intra-loop / cross-tile barrier across 6 KT=32 tiles.
    {
        const meta_v = [_]i32{ @intCast(wp), @intCast(window), @intCast(K), @intCast(nc), 0, @intCast(L), 0 };
        const bmeta = try ctx.allocInputSlice(i32, &meta_v);
        defer bmeta.release();
        const bout = try ctx.allocOutput(L * H * D * @sizeOf(f32));
        defer bout.release();

        const res = try ctx.resolveCatalog("dsv41_attn_nax_kt32", &ins, &.{.float32}, &.{
            .{ .name = "D", .value = .{ .int = @intCast(D) } },
            .{ .name = "HB", .value = .{ .int = 16 } },
            .{ .name = "NSG", .value = .{ .int = 8 } },
            .{ .name = "KT", .value = .{ .int = 32 } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "OT", .value = .{ .dtype = .float32 } },
            .{ .name = "EPI", .value = .{ .int = 0 } },
            .{ .name = "RD", .value = .{ .int = 0 } },
            .{ .name = "QAT", .value = .{ .int = 0 } },
            .{ .name = "GIN", .value = .{ .int = @intCast(H * D) } },
        });
        const pipe = try ctx.pipelineFromResolved(&res);
        defer pipe.release();

        if (pipe.static_tg_mem == 0 or pipe.static_tg_mem > 32 * 1024) {
            ctx.setFail("unexpected static_tg_mem={d}B for dsv41_attn_nax_kt32", .{pipe.static_tg_mem});
            return error.InvalidPipelineMeta;
        }

        const pass = ctx.dev.begin();
        pass.pipeline(pipe);
        Context.bindBuffer(pass, bq, 0);
        pass.bytes(std.mem.sliceAsBytes(&q_shape), 1);
        Context.bindBuffer(pass, bkeys, 2);
        Context.bindBuffer(pass, bcomp, 3);
        Context.bindBuffer(pass, btopk, 4);
        Context.bindBuffer(pass, bsink, 5);
        Context.bindBuffer(pass, bmeta, 6);
        Context.bindBuffer(pass, bscal, 7);
        Context.bindBuffer(pass, bfreqs, 8);
        Context.bindBuffer(pass, bout, 9);
        pass.dispatchGroups(.{ .x = H / 16, .y = L, .z = 1 }, .{ .x = 256, .y = 1, .z = 1 });
        _ = try ctx.commitAndVerify(pass, &.{ bq, bkeys, bcomp, btopk, bsink, bmeta, bscal, bfreqs, bout });

        const ref = try a.alloc(f32, L * H * D);
        try cpuAttnKt32Ref(a, q_bf, keys_bf, comp_bf, topk, sink_bf, freqs, L, H, D, wp, window, K, nc, scale, false, 0, 0, ref);
        try ctx.expectStats(math.compareF32(bout.payloadConstAs(f32), ref, 5e-4, 1e-3), "dsv41_attn_nax_kt32 OT=f32 multi-tile");
    }

    // Arm 2: OT=bf16, EPI=1, RD=64 — verifies fused inverse-RoPE epilogue + bf16 store.
    {
        const meta_v = [_]i32{ @intCast(wp), @intCast(window), @intCast(K), @intCast(nc), @intCast(pos0), @intCast(L), 0 };
        const bmeta = try ctx.allocInputSlice(i32, &meta_v);
        defer bmeta.release();
        const bout = try ctx.allocOutput(L * H * D * @sizeOf(u16));
        defer bout.release();

        const res = try ctx.resolveCatalog("dsv41_attn_nax_kt32", &ins, &.{.bfloat16}, &.{
            .{ .name = "D", .value = .{ .int = @intCast(D) } },
            .{ .name = "HB", .value = .{ .int = 16 } },
            .{ .name = "NSG", .value = .{ .int = 8 } },
            .{ .name = "KT", .value = .{ .int = 32 } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "EPI", .value = .{ .int = 1 } },
            .{ .name = "RD", .value = .{ .int = @intCast(rd) } },
            .{ .name = "QAT", .value = .{ .int = 0 } },
            .{ .name = "GIN", .value = .{ .int = @intCast(H * D) } },
        });
        const pipe = try ctx.pipelineFromResolved(&res);
        defer pipe.release();

        const pass = ctx.dev.begin();
        pass.pipeline(pipe);
        Context.bindBuffer(pass, bq, 0);
        pass.bytes(std.mem.sliceAsBytes(&q_shape), 1);
        Context.bindBuffer(pass, bkeys, 2);
        Context.bindBuffer(pass, bcomp, 3);
        Context.bindBuffer(pass, btopk, 4);
        Context.bindBuffer(pass, bsink, 5);
        Context.bindBuffer(pass, bmeta, 6);
        Context.bindBuffer(pass, bscal, 7);
        Context.bindBuffer(pass, bfreqs, 8);
        Context.bindBuffer(pass, bout, 9);
        pass.dispatchGroups(.{ .x = H / 16, .y = L, .z = 1 }, .{ .x = 256, .y = 1, .z = 1 });
        _ = try ctx.commitAndVerify(pass, &.{ bq, bkeys, bcomp, btopk, bsink, bmeta, bscal, bfreqs, bout });

        const ref = try a.alloc(f32, L * H * D);
        try cpuAttnKt32Ref(a, q_bf, keys_bf, comp_bf, topk, sink_bf, freqs, L, H, D, wp, window, K, nc, scale, true, pos0, rd, ref);
        try ctx.expectStats(math.compareBf16Bits(bout.payloadConstAs(u16), ref, 8e-3, 1.5e-2), "dsv41_attn_nax_kt32 OT=bf16 EPI=1");
    }
}

fn testAttnSplitNax(ctx: *Context) !void {
    const a = ctx.alloc();
    const H = 16;
    const D = 512;
    const S = 2;
    const N = 70;
    const q = try a.alloc(u16, H * D);
    const ring = try a.alloc(u16, N * D);
    const acc = try a.alloc(f32, H * S * D);
    var sums: [H * S]f32 = @splat(0);
    const maxima: [H * S]f32 = @splat(0);
    @memset(q, 0);
    @memset(acc, 0);
    // Each slice contributes to the score. A match scores zero, a miss underflows
    // exp(-256) exactly. The two splits each include two full tiles and a tail.
    for (0..H) |head| {
        for (0..8) |g| q[head * D + g * 64 + head] = math.f32ToBf16Bits(1);
    }
    for (0..N) |t| {
        const row = ring[t * D ..][0..D];
        const match = if (t % (N / S) < H) t % (H / 2) else t % H;
        for (row, 0..) |*v, d| {
            const col = d % 64;
            const x: f32 = if (col < H) (if (match == col) 0 else -32) else @floatFromInt((t + d) % 97);
            v.* = math.f32ToBf16Bits(x);
        }
        const part = match * S + t / (N / S);
        sums[part] += 1;
        for (row, 0..) |v, d| acc[part * D + d] += math.bf16BitsToF32(v);
    }

    const res = try ctx.resolveCatalog("dsv41_attn_split_nax", &.{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "ring", .dtype = .bfloat16 },
        .{ .name = "comp", .dtype = .bfloat16 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
    }, &.{ .float32, .float32, .float32 }, &.{
        .{ .name = "D", .value = .{ .int = D } },
        .{ .name = "HB", .value = .{ .int = H } },
        .{ .name = "NSG", .value = .{ .int = 8 } },
        .{ .name = "KT", .value = .{ .int = 16 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    });
    const pipe = try ctx.pipelineFromResolved(&res);
    defer pipe.release();
    if (pipe.static_tg_mem == 0 or pipe.static_tg_mem > 8192) {
        ctx.setFail("dsv41_attn_split_nax static_tg_mem={d}B", .{pipe.static_tg_mem});
        return error.InvalidPipelineMeta;
    }
    const bq = try ctx.allocInputSlice(u16, q);
    defer bq.release();
    const br = try ctx.allocInputSlice(u16, ring);
    defer br.release();
    const ids = try ctx.allocInputSlice(i32, &.{-1});
    defer ids.release();
    const meta = try ctx.allocInputSlice(i32, &.{ N - 1, 0, 0, N, N, 0, 0 });
    defer meta.release();
    const scale = try ctx.allocInputSlice(f32, &.{1});
    defer scale.release();
    const ba = try ctx.allocOutput(acc.len * 4);
    defer ba.release();
    const bm = try ctx.allocOutput(maxima.len * 4);
    defer bm.release();
    const bl = try ctx.allocOutput(sums.len * 4);
    defer bl.release();
    const pass = ctx.dev.begin();
    pass.pipeline(pipe);
    Context.bindBuffer(pass, bq, 0);
    pass.bytes(std.mem.sliceAsBytes(&[_]i32{ 1, H, D }), 1);
    Context.bindBuffer(pass, br, 2);
    Context.bindBuffer(pass, br, 3);
    Context.bindBuffer(pass, ids, 4);
    Context.bindBuffer(pass, meta, 5);
    Context.bindBuffer(pass, scale, 6);
    Context.bindBuffer(pass, ba, 7);
    Context.bindBuffer(pass, bm, 8);
    Context.bindBuffer(pass, bl, 9);
    pass.dispatchGroups(.{ .x = 1, .y = 1, .z = S }, .{ .x = 256, .y = 1, .z = 1 });
    _ = try ctx.commitAndVerify(pass, &.{ bq, br, ids, meta, scale, ba, bm, bl });
    try ctx.expectEqualBytes(std.mem.sliceAsBytes(ba.payloadConstAs(f32)), std.mem.sliceAsBytes(acc), "split pacc");
    try ctx.expectEqualBytes(std.mem.sliceAsBytes(bm.payloadConstAs(f32)), std.mem.sliceAsBytes(&maxima), "split pm");
    try ctx.expectEqualBytes(std.mem.sliceAsBytes(bl.payloadConstAs(f32)), std.mem.sliceAsBytes(&sums), "split pl");
}

// Each query selects one score column. Scores are either the slot's maximum
// or -256 (zero weight), so partial sums are exact even through the NAX P·V.
fn testAttnMs4(ctx: *Context) !void {
    const H = 32;
    const D = 512;
    const S = 2;
    const L = 6;
    const OG = 4;
    const RD = 64;
    const a = ctx.alloc();
    const acc = try a.alloc(f32, L * H * S * D);
    @memset(acc, 0);
    var sums: [L * H * S]f32 = @splat(0);
    var maxima: [L * H * S]f32 = @splat(-std.math.inf(f32));
    const ref = try a.alloc(f32, L * H * D);
    var inputs: [15]h.GuardedBuffer = undefined;
    var count: usize = 0;
    defer for (inputs[0..count]) |b| b.release();
    inputs[0] = try ctx.allocInput(L * H * D * 2);
    count += 1;
    const q = inputs[0].payloadAs(u16);
    @memset(q, 0);
    var meta: [L][9]i32 = undefined;
    var freqs: [RD / 2]f32 = undefined;
    for (&freqs, 0..) |*f, j| f.* = @as(f32, @floatFromInt(j + 1)) / 1024;
    var first: usize = 0;
    for (0..4) |slot| {
        const rows = 1 + slot % 2;
        const cap = 48 + slot;
        const window = 31 + slot * 3;
        const p0 = 127 + slot * 16;
        const K = 45 + slot;
        const nc = 55 + slot;
        const peak: f32 = @floatFromInt(slot + 1);
        const ring = try ctx.allocInput(cap * D * 2);
        inputs[count] = ring;
        count += 1;
        const comp = try ctx.allocInput(nc * D * 2);
        inputs[count] = comp;
        count += 1;
        const ids = try ctx.allocInput(rows * K * 4);
        inputs[count] = ids;
        count += 1;
        for ([_]h.GuardedBuffer{ ring, comp }, 0..) |b, kind| {
            for (b.payloadAs(u16), 0..) |*v, j| {
                const t = j / D;
                const d = j % D;
                const value: f32 = if (d < H)
                    (if ((t * (d + 1) + d) % 37 < 10) -256 else peak)
                else
                    @floatFromInt((t * 13 + d * 7 + slot * 19 + kind * 31) % 127);
                v.* = math.f32ToBf16Bits(value);
            }
        }
        for (ids.payloadAs(i32), 0..) |*v, j| v.* = if (j % 11 == 0) -1 else @intCast((j * 7 + slot * 5) % nc);
        for (0..rows) |r| {
            const pos = p0 + r;
            const row = first + r;
            meta[row] = .{ @intCast(pos), L, @intCast(K), @intCast(window), @intCast(cap), @intCast(nc), 4, @intCast(slot), @intCast(r) };
            const n = window + @min(K, (pos + 1) / 4);
            for (0..H) |head| {
                const col = (slot * 2 + r + head) % H;
                q[(row * H + head) * D + col] = math.f32ToBf16Bits(1);
                const base = (row * H + head) * S;
                const per = H / OG;
                const dst = ref[((head / per * L + row) * per + head % per) * D ..][0..D];
                @memset(dst, 0);
                var total: f32 = 0;
                for (0..n) |t| {
                    const key = if (t < window)
                        ring.payloadConstAs(u16)[((pos + 1 - window + t) % cap) * D ..][0..D]
                    else blk: {
                        const id = ids.payloadConstAs(i32)[r * K + t - window];
                        if (id < 0) continue;
                        break :blk comp.payloadConstAs(u16)[@as(usize, @intCast(id)) * D ..][0..D];
                    };
                    if (math.bf16BitsToF32(key[col]) != peak) continue;
                    const part = base + t / ((n + S - 1) / S);
                    maxima[part] = peak;
                    sums[part] += 1;
                    total += 1;
                    for (key, 0..) |v, d| {
                        acc[part * D + d] += math.bf16BitsToF32(v);
                        dst[d] += math.bf16BitsToF32(v);
                    }
                }
                for (dst) |*x| x.* /= total + @exp(-peak);
                for (freqs, 0..) |f, j| {
                    const theta = f * @as(f32, @floatFromInt(pos));
                    const d = D - RD + 2 * j;
                    const x = dst[d];
                    dst[d] = x * @cos(theta) + dst[d + 1] * @sin(theta);
                    dst[d + 1] = dst[d + 1] * @cos(theta) - x * @sin(theta);
                }
            }
        }
        first += rows;
    }
    inputs[13] = try ctx.allocInputSlice(i32, @as(*const [L * 9]i32, @ptrCast(&meta)));
    count += 1;
    inputs[14] = try ctx.allocInputSlice(f32, &.{1});
    count += 1;
    const ba = try ctx.allocOutput(acc.len * 4);
    defer ba.release();
    const bm = try ctx.allocOutput(maxima.len * 4);
    defer bm.release();
    const bl = try ctx.allocOutput(sums.len * 4);
    defer bl.release();
    const split = try ctx.resolveCatalog("dsv41_attn_split_nax_ms4", &.{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "ring0", .dtype = .bfloat16 },
        .{ .name = "comp0", .dtype = .bfloat16 },
        .{ .name = "topk0", .dtype = .int32 },
        .{ .name = "ring1", .dtype = .bfloat16 },
        .{ .name = "comp1", .dtype = .bfloat16 },
        .{ .name = "topk1", .dtype = .int32 },
        .{ .name = "ring2", .dtype = .bfloat16 },
        .{ .name = "comp2", .dtype = .bfloat16 },
        .{ .name = "topk2", .dtype = .int32 },
        .{ .name = "ring3", .dtype = .bfloat16 },
        .{ .name = "comp3", .dtype = .bfloat16 },
        .{ .name = "topk3", .dtype = .int32 },
        .{ .name = "rows", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
    }, &.{ .float32, .float32, .float32 }, &.{
        .{ .name = "D", .value = .{ .int = D } },
        .{ .name = "HB", .value = .{ .int = 16 } },
        .{ .name = "NSG", .value = .{ .int = 8 } },
        .{ .name = "KT", .value = .{ .int = 16 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    });
    const pipe = try ctx.pipelineFromResolved(&split);
    defer pipe.release();
    if (pipe.static_tg_mem == 0 or pipe.static_tg_mem > 8192) return error.InvalidPipelineMeta;
    const pass = ctx.dev.begin();
    pass.pipeline(pipe);
    Context.bindBuffer(pass, inputs[0], 0);
    pass.bytes(std.mem.sliceAsBytes(&[_]i32{ L, H, D }), 1);
    for (inputs[1..], 2..) |b, i| Context.bindBuffer(pass, b, i);
    Context.bindBuffer(pass, ba, 16);
    Context.bindBuffer(pass, bm, 17);
    Context.bindBuffer(pass, bl, 18);
    pass.dispatchGroups(.{ .x = H / 16, .y = L, .z = S }, .{ .x = 256, .y = 1, .z = 1 });
    _ = try ctx.commitAndVerify(pass, &(inputs ++ [_]h.GuardedBuffer{ ba, bm, bl }));
    try ctx.expectEqualBytes(std.mem.sliceAsBytes(ba.payloadConstAs(f32)), std.mem.sliceAsBytes(acc), "ms4 pacc");
    try ctx.expectEqualBytes(std.mem.sliceAsBytes(bl.payloadConstAs(f32)), std.mem.sliceAsBytes(&sums), "ms4 pl");
    try ctx.expectStats(math.compareF32(bm.payloadConstAs(f32), &maxima, 1e-6, 0), "ms4 pm");

    const sink = try ctx.allocInputSlice(f32, &@as([H]f32, @splat(0)));
    defer sink.release();
    const bf = try ctx.allocInputSlice(f32, &freqs);
    defer bf.release();
    const out = try ctx.allocOutput(ref.len * 4);
    defer out.release();
    const merge = try ctx.resolveCatalog("dsv41_attn_merge_span_ms4", &.{
        .{ .name = "pacc", .dtype = .float32 },
        .{ .name = "pm", .dtype = .float32 },
        .{ .name = "pl", .dtype = .float32 },
        .{ .name = "sink", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "freqs", .dtype = .float32 },
    }, &.{.float32}, &.{
        .{ .name = "D", .value = .{ .int = D } },
        .{ .name = "RD", .value = .{ .int = RD } },
        .{ .name = "QAT", .value = .{ .int = 0 } },
        .{ .name = "OG", .value = .{ .int = OG } },
        .{ .name = "OT", .value = .{ .dtype = .float32 } },
    });
    const mp = try ctx.pipelineFromResolved(&merge);
    defer mp.release();
    const m = ctx.dev.begin();
    m.pipeline(mp);
    Context.bindBuffer(m, ba, 0);
    Context.bindBuffer(m, bm, 1);
    m.bytes(std.mem.sliceAsBytes(&[_]i32{ L, H, S }), 2);
    Context.bindBuffer(m, bl, 3);
    Context.bindBuffer(m, sink, 4);
    Context.bindBuffer(m, inputs[13], 5);
    Context.bindBuffer(m, bf, 6);
    Context.bindBuffer(m, out, 7);
    m.dispatchGroups(.{ .x = 1, .y = H, .z = L }, .{ .x = D / 2, .y = 1, .z = 1 });
    _ = try ctx.commitAndVerify(m, &.{ ba, bm, bl, sink, inputs[13], bf, out });
    try ctx.expectStats(math.compareF32(out.payloadConstAs(f32), ref, 1e-4, 2e-6), "ms4 grouped inverse RoPE");
}

fn fp4ScaleOf(b: u8, mode: i32) f32 {
    if (mode == 1) {
        const clamped: u32 = @min(@max(@as(u32, b), 1), 254);
        return @bitCast(clamped << 23);
    }
    const e: u32 = (@as(u32, b) >> 3) & 15;
    const m: u32 = @as(u32, b) & 7;
    if (e == 0) return @as(f32, @floatFromInt(m)) * 0.001953125;
    return @bitCast(((e + 120) << 23) | (m << 20));
}

fn ftzF32(x: f32) f32 {
    return if (@abs(x) < std.math.floatMin(f32)) 0.0 else x;
}

fn cpuIndexScoresFp4Ref(
    q: []const f32,
    codes: []const u8,
    scales: []const u8,
    w_dt: h.Dtype,
    w_bytes: []align(4) const u8,
    wscale: f32,
    p0: usize,
    ratio: usize,
    L: usize,
    nb: usize,
    ih: usize,
    ihd: usize,
    group: usize,
    mode: i32,
    out: []f32,
) void {
    const e2m1 = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    const w_bf = if (w_dt == .bfloat16) std.mem.bytesAsSlice(u16, w_bytes) else &[_]u16{};
    const w_f32 = if (w_dt == .float32) std.mem.bytesAsSlice(f32, w_bytes) else &[_]f32{};

    for (0..L) |l| {
        const seen = (p0 + l + 1) / ratio;
        for (0..nb) |n| {
            const kc = codes[n * (ihd / 2) ..][0 .. ihd / 2];
            const ks = scales[n * (ihd / group) ..][0 .. ihd / group];
            var dots: [32]f32 = @splat(0.0);
            for (0..ihd) |j| {
                const byte = kc[j / 2];
                const code: u8 = if ((j & 1) != 0) byte >> 4 else byte & 15;
                const mag = ftzF32(e2m1[code & 7] * fp4ScaleOf(ks[j / group], mode));
                const kv: f32 = if ((code & 8) != 0) -mag else mag;
                for (0..ih) |h_i| {
                    const qv = q[(l * ih + h_i) * ihd + j];
                    dots[h_i] = ftzF32(@mulAdd(f32, qv, kv, dots[h_i]));
                }
            }
            var s: f32 = 0.0;
            for (0..ih) |h_i| {
                const wv: f32 = if (w_dt == .bfloat16) math.bf16BitsToF32(w_bf[l * ih + h_i]) else w_f32[l * ih + h_i];
                const relu: f32 = @max(dots[h_i], 0.0);
                s = ftzF32(@mulAdd(f32, ftzF32(wv * wscale), relu, s));
            }
            out[l * nb + n] = if (n < seen) s else -std.math.inf(f32);
        }
    }
}

fn runIndexScoresFp4Case(
    ctx: *Context,
    rng: *math.Rng,
    L: usize,
    nb: usize,
    ih: usize,
    ihd: usize,
    group: usize,
    mode: i32,
    w_dt: h.Dtype,
    p0: usize,
    ratio: usize,
    label: []const u8,
) !void {
    const a = ctx.alloc();
    const q = try a.alloc(f32, L * ih * ihd);
    const codes = try a.alloc(u8, nb * (ihd / 2));
    const scales = try a.alloc(u8, nb * (ihd / group));
    for (q) |*v| v.* = math.roundBf16(rng.nextF32(1.5));
    for (codes, 0..) |*b, i| {
        // Cover all 16 FP4 nibbles deterministically (including -0.0 code 8) alongside random bytes.
        b.* = if (i < 16) @as(u8, @intCast(((i * 5 + 8) & 15) << 4 | (i & 15))) else @truncate(rng.nextU32());
    }
    for (scales, 0..) |*s, i| {
        if (mode == 1) {
            // UE8M0 exponents around 2^-6..2^5 plus clamped 0 edge byte on multi-group cases
            // (single-group ihd==group stays normal so GPU FTZ doesn't collapse whole rows to 0).
            s.* = switch (i % 19) {
                0 => if (ihd > group) 0 else 124,
                1 => 121,
                else => @intCast(121 + (rng.nextU32() % 12)),
            };
        } else {
            // NVFP4 E4M3 scales including zero byte (e=0, m=0) and normal finite values.
            s.* = if (i % 17 == 0) 0 else @intCast(1 + (rng.nextU32() % 96));
        }
    }

    const w_bytes = try a.alignedAlloc(u8, .@"4", L * ih * (if (w_dt == .bfloat16) @as(usize, 2) else 4));
    if (w_dt == .bfloat16) {
        for (std.mem.bytesAsSlice(u16, w_bytes)) |*v| v.* = rng.nextBf16(1.0);
    } else {
        for (std.mem.bytesAsSlice(f32, w_bytes)) |*v| v.* = rng.nextF32(1.0);
    }
    const wscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(ihd))) / @sqrt(@as(f32, @floatFromInt(ih)));

    const ref = try a.alloc(f32, L * nb);
    cpuIndexScoresFp4Ref(q, codes, scales, w_dt, w_bytes, wscale, p0, ratio, L, nb, ih, ihd, group, mode, ref);

    const res = try ctx.resolveCatalog(
        "dsv41_index_scores_fp4",
        &.{
            .{ .name = "q", .dtype = .float32 },
            .{ .name = "codes", .dtype = .uint8 },
            .{ .name = "scales", .dtype = .uint8 },
            .{ .name = "w", .dtype = w_dt },
            .{ .name = "meta", .dtype = .int32 },
            .{ .name = "wsc", .dtype = .float32 },
        },
        &.{.float32},
        &.{
            .{ .name = "IH", .value = .{ .int = @intCast(ih) } },
            .{ .name = "IHD", .value = .{ .int = @intCast(ihd) } },
            .{ .name = "G", .value = .{ .int = @intCast(group) } },
            .{ .name = "MODE", .value = .{ .int = mode } },
        },
    );
    const pipe = try ctx.pipelineFromResolved(&res);
    defer pipe.release();
    // 2x K-half tiling must keep TG SRAM <= 8 KiB (4+ TG/32 KiB slice on Apple10).
    if (pipe.static_tg_mem == 0 or pipe.static_tg_mem > 8192) {
        ctx.setFail("dsv41_index_scores_fp4 static_tg_mem={d}B (> 8192B)", .{pipe.static_tg_mem});
        return error.InvalidPipelineMeta;
    }

    const bq = try ctx.allocInputSlice(f32, q);
    defer bq.release();
    const bcodes = try ctx.allocInputSlice(u8, codes);
    defer bcodes.release();
    const bscales = try ctx.allocInputSlice(u8, scales);
    defer bscales.release();
    const bw = try ctx.allocInput(w_bytes.len);
    defer bw.release();
    @memcpy(bw.payloadBytes(), w_bytes);
    const meta = [_]i32{ @intCast(p0), @intCast(ratio) };
    const bmeta = try ctx.allocInputSlice(i32, &meta);
    defer bmeta.release();
    const bwsc = try ctx.allocInputSlice(f32, &.{wscale});
    defer bwsc.release();
    const bout = try ctx.allocOutput(L * nb * @sizeOf(f32));
    defer bout.release();

    const codes_shape = [_]i32{ @intCast(nb), @intCast(ihd / 2) };
    const pass = ctx.dev.begin();
    pass.pipeline(pipe);
    Context.bindBuffer(pass, bq, 0);
    Context.bindBuffer(pass, bcodes, 1);
    pass.bytes(std.mem.sliceAsBytes(&codes_shape), 2);
    Context.bindBuffer(pass, bscales, 3);
    Context.bindBuffer(pass, bw, 4);
    Context.bindBuffer(pass, bmeta, 5);
    Context.bindBuffer(pass, bwsc, 6);
    Context.bindBuffer(pass, bout, 7);
    pass.dispatchGroups(.{ .x = (nb + 255) / 256, .y = L, .z = 1 }, .{ .x = 256, .y = 1, .z = 1 });
    _ = try ctx.commitAndVerify(pass, &.{ bq, bcodes, bscales, bw, bmeta, bwsc, bout });

    try ctx.expectEqualBytes(
        std.mem.sliceAsBytes(bout.payloadConstAs(f32)),
        std.mem.sliceAsBytes(ref),
        label,
    );
}

fn testIndexScoresFp4(ctx: *Context) !void {
    var rng = math.Rng.init(0xD541_0005);
    // Production 2x K-half shape with non-multiple-of-256 nb (2 TGs, tail TG has 212 inactive lanes).
    try runIndexScoresFp4Case(ctx, &rng, 4, 300, 32, 128, 32, 1, .bfloat16, 280, 1, "index_scores_fp4 prod MXFP4 bf16");
    // NVFP4 + f32 weights + ratio=2 + single partial TG (100 active, 156 inactive).
    try runIndexScoresFp4Case(ctx, &rng, 3, 100, 32, 128, 32, 2, .float32, 160, 2, "index_scores_fp4 NVFP4 f32");
    // Single K-half path (IHD <= 64).
    try runIndexScoresFp4Case(ctx, &rng, 2, 77, 8, 32, 32, 1, .bfloat16, 70, 1, "index_scores_fp4 single-half IHD32");
    // Asymmetric 2x K-half (64 + 32 = 96; verifies k_len1 == 32 without OOB ks[3]).
    try runIndexScoresFp4Case(ctx, &rng, 2, 65, 16, 96, 32, 1, .bfloat16, 60, 1, "index_scores_fp4 asym IHD96");
    // Split-scale even group G=2 across both K-halves.
    try runIndexScoresFp4Case(ctx, &rng, 2, 40, 8, 128, 2, 1, .bfloat16, 36, 1, "index_scores_fp4 split-scale G2");
    // Non-power-of-2 group G=6 (IHD=12).
    try runIndexScoresFp4Case(ctx, &rng, 2, 20, 4, 12, 6, 2, .float32, 18, 1, "index_scores_fp4 non-pow2 G6");
    // Whole-row single group G=128 >= K_HALF.
    try runIndexScoresFp4Case(ctx, &rng, 2, 33, 16, 128, 128, 1, .bfloat16, 30, 1, "index_scores_fp4 full-row G128");
}

pub const cases = [_]h.TestCase{
    .{ .suite = "dsv41", .name = "dsv41/gate_simd", .run = testGateSimd },
    .{ .suite = "dsv41", .name = "dsv41/gate_logits_nax", .run = testGateLogitsNax },
    .{ .suite = "dsv41", .name = "dsv41/attn_split_nax_ms4", .run = testAttnMs4 },
    .{ .suite = "dsv41", .name = "dsv41/attn_split_nax", .run = testAttnSplitNax },
    .{ .suite = "dsv41", .name = "dsv41/attn_nax_kt32", .run = testAttnNaxKt32 },
    .{ .suite = "dsv41", .name = "dsv41/index_scores_fp4", .run = testIndexScoresFp4 },
};

pub const suite: h.SuiteSpec = .{
    .name = "dsv41",
    .description = "DeepSeek-V4.1 router gate (SIMD + NAX), split/KT=32 NAX attention, and FP4 indexer scores",
    .cases = &cases,
};
