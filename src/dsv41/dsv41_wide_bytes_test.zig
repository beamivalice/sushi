//! Tests for `dsv41_wide_bytes.zig` (separated so `dsv41_wide_bytes.zig` stays strictly below `dsv41_config.zig`).
const std = @import("std");
const sushi_trellis = @import("sushi_trellis");
const fp8_block = @import("../fp8_block.zig");
const fp8_int8_nax = @import("../fp8_int8_nax.zig");
const pool_class = @import("../tensor/pool_class.zig");
const cfg_mod = @import("dsv41_config.zig");
const wb = @import("dsv41_wide_bytes.zig");

const Tally = wb.Tally;
const act = wb.act;
const i32b = wb.i32b;
const direct_planes = wb.direct_planes;
const trunkInt8Active = wb.trunkInt8Active;
const decodedTrunkWeight = wb.decodedTrunkWeight;
const decodedSharedWeight = wb.decodedSharedWeight;
const prepPeakBytes = wb.prepPeakBytes;
const stqProjPeak = wb.stqProjPeak;
const attention = wb.attention;
const routed = wb.routed;
const fusedChain = wb.fusedChain;
const combinedChain = wb.combinedChain;
const fusedHeads = wb.fusedHeads;
const sharedOps = wb.sharedOps;
const sharedOpsPeak = wb.sharedOpsPeak;
const bytes = wb.bytes;
const ablatedBytes = wb.ablatedBytes;
const joinedProjectionBytes = wb.joinedProjectionBytes;
const joinedProjectionSpanBound = wb.joinedProjectionSpanBound;

test "dsv41 wide attention prices one grouped head buffer across prefill spans" {
    const c = try cfg_mod.releaseStqForTest();
    const rows = 8192;
    const input_bytes = rows * (2 * 1280 + 2 * 512 + 64 * 512) * 2 + 2 * pool_class.page_bytes;
    const head_bytes = rows * 64 * 512 * 2;
    const oa_bytes = pool_class.poolBytes(@intCast(rows * 8 * 1024 * 2));
    const wo_b_out = pool_class.poolBytes(@intCast(rows * 5120 * 2));
    const wo_a_i8 = trunkInt8Active(&c);
    const wo_a_dec = decodedTrunkWeight(&c, rows, 4096, 1024, 8);
    const wo_b_dec = decodedTrunkWeight(&c, rows, 8 * 1024, 5120, 1);
    const wo_a_fused_i8 = wo_a_i8 and wo_a_dec > 0;
    const wo_a_peak = stqProjPeak(prepPeakBytes(wo_a_i8, rows, 64 * 512), wo_a_dec, oa_bytes, wo_a_fused_i8);
    const wo_b_peak = (if (wo_a_fused_i8) oa_bytes else 2 * oa_bytes) + stqProjPeak(prepPeakBytes(wo_a_i8, rows, 8 * 1024), wo_b_dec, wo_b_out, wo_a_i8 and wo_b_dec > 0);
    try std.testing.expectEqual(@as(u64, input_bytes + head_bytes + @max(wo_a_peak, wo_b_peak)), attention(&c, 0, rows, 0));
    // Below DENSE_I8_FAST_MIN_ROWS (32), decoded dense does not run; on release STQ with INT8 fast active,
    // L >= 32 bills 1-byte decoded int8 weight while routed still dominates attention for L >= 1024.
    try std.testing.expectEqual(@as(u64, 0), decodedTrunkWeight(&c, @as(u64, @intCast(sushi_trellis.kernels.DENSE_I8_FAST_MIN_ROWS)) - 1, 8 * 1024, 5120, 1));
    if (trunkInt8Active(&c) and sushi_trellis.kernels.denseI8FastEnabled()) {
        try std.testing.expectEqual(pool_class.poolBytes(8 * 1024 * 5120), decodedTrunkWeight(&c, 512, 8 * 1024, 5120, 1));
    } else {
        try std.testing.expectEqual(@as(u64, 0), decodedTrunkWeight(&c, 512, 8 * 1024, 5120, 1));
    }
    for ([_]u64{ 1024, 2048, 8192 }) |L| {
        try std.testing.expect(attention(&c, 0, L, 0) < routed(&c, L, c.rate_groups));
    }
    // At small wide prefill widths (L = 33..128) under dense INT8 fast, attention bills the 40 MiB decoded int8 weight
    // scratch of `wq_b` (`1280 * 32768`) and `wo_b` (`8192 * 5120`), so `bytes(&c, L, L)` never under-bills `decodeDenseI8`.
    if (trunkInt8Active(&c) and sushi_trellis.kernels.denseI8FastEnabled()) {
        const dec_40m = pool_class.poolBytes(8 * 1024 * 5120);
        for ([_]u64{ 33, 64, 96, 128 }) |L| {
            try std.testing.expect(attention(&c, 0, L, 0) > dec_40m);
            try std.testing.expect(bytes(&c, L, L) >= attention(&c, 0, L, 0));
        }
    }
}

test "dsv41 wide routed prices trunk_dec sharedGemm decoded f16 weight in fusedChain and combinedChain" {
    const L: u64 = @intCast(sushi_trellis.trunk_gemm.DECODED_MIN_ROWS);

    var fused_cfg = try cfg_mod.releaseStqForTest();
    fused_cfg.top_k = 1;
    fused_cfg.spill_pools = false;
    fused_cfg.rate_groups = 1;
    const D: u64 = fused_cfg.dim;
    const I: u64 = fused_cfg.moe_inter;
    const was_i8 = sushi_trellis.kernels.int8PrefillForcePtr().*;
    defer sushi_trellis.kernels.int8PrefillForcePtr().* = was_i8;
    const was_moe = sushi_trellis.kernels.int8MoeForcePtr().*;
    defer sushi_trellis.kernels.int8MoeForcePtr().* = was_moe;
    const was_fast = sushi_trellis.kernels.denseI8FastForcePtr().*;
    defer sushi_trellis.kernels.denseI8FastForcePtr().* = was_fast;
    const expected_dec = pool_class.poolBytes(@intCast(D * I * 2));
    const expected_i8_dec = pool_class.poolBytes(@intCast(D * I));
    const min_i8: u64 = @intCast(sushi_trellis.kernels.DENSE_I8_FAST_MIN_ROWS);
    // With NAX + dense INT8 fast active (default), both trunk and shared expert bill 1-byte decoded int8 scratch from
    // L >= DENSE_I8_FAST_MIN_ROWS (32); disabling dense_i8_fast drops both to zero-scratch on-the-fly INT8, and
    // without NAX or with INT8 disabled, both keep 2-byte FP16 decoded scratch from L >= DECODED_MIN_ROWS (1024).
    {
        const nax = sushi_trellis.device.forceMatrix(true);
        defer nax.end();
        sushi_trellis.kernels.int8PrefillForcePtr().* = true;
        sushi_trellis.kernels.denseI8FastForcePtr().* = true;
        sushi_trellis.kernels.int8MoeForcePtr().* = false;
        try std.testing.expectEqual(expected_i8_dec, decodedSharedWeight(&fused_cfg, L, D * I));
        try std.testing.expectEqual(expected_i8_dec, decodedTrunkWeight(&fused_cfg, L, I, D, 1));
        try std.testing.expectEqual(expected_i8_dec, decodedSharedWeight(&fused_cfg, min_i8, D * I));
        try std.testing.expectEqual(@as(u64, 0), decodedSharedWeight(&fused_cfg, min_i8 - 1, D * I));
        try std.testing.expectEqual(@as(u64, 0), decodedSharedWeight(&fused_cfg, L, 2 * sushi_trellis.trunk_gemm.DECODED_MAX_WEIGHTS + 1));
        sushi_trellis.kernels.int8MoeForcePtr().* = true;
        try std.testing.expectEqual(expected_i8_dec, decodedSharedWeight(&fused_cfg, L, D * I));
        try std.testing.expectEqual(expected_i8_dec, decodedTrunkWeight(&fused_cfg, L, I, D, 1));
        sushi_trellis.kernels.denseI8FastForcePtr().* = false;
        try std.testing.expectEqual(@as(u64, 0), decodedSharedWeight(&fused_cfg, L, D * I));
        try std.testing.expectEqual(@as(u64, 0), decodedTrunkWeight(&fused_cfg, L, I, D, 1));
        sushi_trellis.kernels.denseI8FastForcePtr().* = true;
        const no_nax = sushi_trellis.device.forceMatrix(false);
        defer no_nax.end();
        try std.testing.expectEqual(expected_dec, decodedSharedWeight(&fused_cfg, L, D * I));
        try std.testing.expectEqual(expected_dec, decodedTrunkWeight(&fused_cfg, L, I, D, 1));
    }
    sushi_trellis.kernels.int8PrefillForcePtr().* = false;
    sushi_trellis.kernels.int8MoeForcePtr().* = false;
    try std.testing.expectEqual(expected_dec, decodedSharedWeight(&fused_cfg, L, D * I));
    try std.testing.expectEqual(@as(u64, 0), decodedSharedWeight(&fused_cfg, L - 1, D * I));
    try std.testing.expectEqual(@as(u64, 0), decodedSharedWeight(&fused_cfg, L, sushi_trellis.trunk_gemm.DECODED_MAX_WEIGHTS + 1));

    var no_trunk = fused_cfg;
    no_trunk.trunk_dec = null;
    try std.testing.expectEqual(@as(u64, 0), decodedSharedWeight(&no_trunk, L, D * I));
    const fused_with = fusedChain(&fused_cfg, L, 1);
    const fused_without = fusedChain(&no_trunk, L, 1);
    // Without `trunk_dec`, `prep_sg` (`4 * L * D * 2 + L * I * 2`) already exceeds `gate_up`/`mid`/`down`/`reduce`
    // at p = 1, top_k = 1, so enabling `trunk_dec` raises the peak by the exact decoded f16 weight size.
    try std.testing.expectEqual(fused_without + expected_dec, fused_with);
    try std.testing.expectEqual(fusedChain(&no_trunk, L - 1, 1), fusedChain(&fused_cfg, L - 1, 1));

    // 2. `combinedChain` (`p > direct_planes`, resident, top_k = 1, wide shared intermediate D = 4096, I = 16384):
    // `sharedExpert` routes `shared[2]` (`I -> D`) through `Stq.apply` (`decoded_max_weights = 1 << 27`), so its
    // `prepared` (`[L, I]`) + decoded f16 `[D, I]` weight peak exceeds `routed_peak` at L = DECODED_MIN_ROWS.
    var comb_cfg = fused_cfg;
    comb_cfg.dim = 4096;
    comb_cfg.moe_inter = 16384;
    comb_cfg.rate_groups = @intCast(direct_planes + 1);
    var comb_no_trunk = comb_cfg;
    comb_no_trunk.trunk_dec = null;
    var shared_t: Tally = .{};
    const comb_n = L * comb_cfg.top_k;
    shared_t.t(1, comb_n * i32b);
    shared_t.t(1, comb_n * 4);
    sharedOps(&shared_t, &comb_cfg, L);
    const expected_comb_shared_peak = shared_t.bytes +
        pool_class.poolBytes(@intCast(L * comb_cfg.moe_inter * act)) +
        pool_class.poolBytes(@intCast(@as(u64, comb_cfg.dim) * comb_cfg.moe_inter * 2));
    try std.testing.expectEqual(expected_comb_shared_peak, combinedChain(&comb_cfg, L, direct_planes + 1));
    try std.testing.expect(combinedChain(&comb_cfg, L, direct_planes + 1) > combinedChain(&comb_no_trunk, L, direct_planes + 1));
}

test "dsv41 wide bytes prices mxfp8 INT8 scratch for wq_a/wkv, wq_b, and sharedExpert when trunk_dec is null" {
    const prev_ref = fp8_block.shared().reference_route;
    const prev_ov = fp8_int8_nax.shared().mxfp8_override;
    const prev_max = fp8_int8_nax.shared().mxfp8_max_m;
    const prev_wmax = fp8_int8_nax.shared().mxfp8_wide_n_max_m;
    defer {
        fp8_block.shared().reference_route = prev_ref;
        fp8_int8_nax.shared().mxfp8_override = prev_ov;
        fp8_int8_nax.shared().mxfp8_max_m = prev_max;
        fp8_int8_nax.shared().mxfp8_wide_n_max_m = prev_wmax;
    }
    fp8_block.shared().reference_route = false;
    fp8_int8_nax.shared().mxfp8_override = null;
    fp8_int8_nax.shared().mxfp8_max_m = std.math.maxInt(usize);
    fp8_int8_nax.shared().mxfp8_wide_n_max_m = std.math.maxInt(usize);

    var c = try cfg_mod.releaseStqForTest();
    c.trunk_dec = null;
    c.expert_dec = null;
    const L: u64 = 256;
    if (!fp8_int8_nax.takesMxfp8(@intCast(L))) return;

    // 1. `sharedOpsPeak` adds `scratchBytes(L, moe_inter)` to `shared_bytes` when `shared[2]` takes INT8.
    var shared_t: Tally = .{};
    sharedOps(&shared_t, &c, L);
    const down_scratch = fp8_int8_nax.scratchBytes(L, c.moe_inter);
    try std.testing.expect(down_scratch > 0);
    try std.testing.expectEqual(shared_t.bytes + down_scratch, sharedOpsPeak(&c, L, 0, shared_t.bytes));
    // With `reference_route = true`, INT8 scratch drops back to 0.
    fp8_block.shared().reference_route = true;
    try std.testing.expectEqual(shared_t.bytes, sharedOpsPeak(&c, L, 0, shared_t.bytes));
    fp8_block.shared().reference_route = false;

    // 2. Narrow-head config where `wq_a/wkv` INT8 scratch dominates attention peak.
    var narrow = c;
    narrow.heads = 2;
    narrow.head_dim = 64;
    narrow.q_lora = 128;
    narrow.o_groups = 1;
    narrow.o_lora = 64;
    narrow.dim = 4096;
    narrow.ratios = @splat(0);
    const attn_int8 = attention(&narrow, 0, L, 0);
    fp8_block.shared().reference_route = true;
    const attn_ref = attention(&narrow, 0, L, 0);
    try std.testing.expect(attn_int8 >= attn_ref);
    const wq_a_peak = pool_class.poolBytes(@intCast(L * narrow.q_lora * act)) +
        pool_class.poolBytes(@intCast(L * narrow.head_dim * act)) +
        fp8_int8_nax.scratchBytes(L, narrow.dim);
    try std.testing.expect(attn_int8 >= wq_a_peak);
}

test "dsv41 wide bytes bills decodedTrunkWeight when a trunk projection is not 128-aligned" {
    const L: u64 = @intCast(sushi_trellis.trunk_gemm.DECODED_MIN_ROWS);
    const was_i8 = sushi_trellis.kernels.int8PrefillForcePtr().*;
    defer sushi_trellis.kernels.int8PrefillForcePtr().* = was_i8;
    const nax = sushi_trellis.device.forceMatrix(true);
    defer nax.end();

    const base = try cfg_mod.releaseStqForTest();

    // 1. Non-128-aligned `o_lora` (960) with `o_groups = 1`: both `wo_a` (`out = 960`) and `wo_b` (`in = 960`)
    // decline INT8 and bill FP16 `prepared` + `decodedTrunkWeight`, matching `int8_prefill_force = false`.
    var unaligned_o = base;
    unaligned_o.o_groups = 1;
    unaligned_o.o_lora = 960;
    const wo_a_in: u64 = @as(u64, unaligned_o.heads) * unaligned_o.head_dim / unaligned_o.o_groups;
    sushi_trellis.kernels.int8PrefillForcePtr().* = true;
    try std.testing.expectEqual(
        pool_class.poolBytes(@intCast(wo_a_in * unaligned_o.o_lora * 2)),
        decodedTrunkWeight(&unaligned_o, L, wo_a_in, unaligned_o.o_lora, unaligned_o.o_groups),
    );
    try std.testing.expectEqual(
        pool_class.poolBytes(@intCast(@as(u64, unaligned_o.o_lora) * unaligned_o.dim * 2)),
        decodedTrunkWeight(&unaligned_o, L, unaligned_o.o_lora, unaligned_o.dim, 1),
    );
    const attn_i8 = attention(&unaligned_o, 0, L, 0);
    sushi_trellis.kernels.int8PrefillForcePtr().* = false;
    try std.testing.expectEqual(attention(&unaligned_o, 0, L, 0), attn_i8);

    // 2. Non-128-aligned `o_lora` (960) with `o_groups = 8`: `wo_a` (`out = 960`) bills 2-byte FP16 decoded weight while
    // `wo_b` (`in = 7680`, `out = 5120`, both 128-aligned) stays on INT8 and bills 1-byte decoded int8 weight (0 when dense_i8_fast is off).
    var split_o = base;
    split_o.o_lora = 960;
    const was_fast = sushi_trellis.kernels.denseI8FastForcePtr().*;
    defer sushi_trellis.kernels.denseI8FastForcePtr().* = was_fast;
    sushi_trellis.kernels.int8PrefillForcePtr().* = true;
    sushi_trellis.kernels.denseI8FastForcePtr().* = true;
    const split_wo_a_in: u64 = @as(u64, split_o.heads) * split_o.head_dim / split_o.o_groups;
    try std.testing.expectEqual(
        pool_class.poolBytes(@intCast(@as(u64, split_o.heads) * split_o.head_dim * split_o.o_lora * 2)),
        decodedTrunkWeight(&split_o, L, split_wo_a_in, split_o.o_lora, split_o.o_groups),
    );
    try std.testing.expectEqual(
        pool_class.poolBytes(@intCast(@as(u64, split_o.o_groups) * split_o.o_lora * split_o.dim)),
        decodedTrunkWeight(&split_o, L, @as(u64, split_o.o_groups) * split_o.o_lora, split_o.dim, 1),
    );
    sushi_trellis.kernels.denseI8FastForcePtr().* = false;
    try std.testing.expectEqual(@as(u64, 0), decodedTrunkWeight(&split_o, L, @as(u64, split_o.o_groups) * split_o.o_lora, split_o.dim, 1));
    sushi_trellis.kernels.denseI8FastForcePtr().* = was_fast;

    // 3. Non-128-aligned `moe_inter` (2240) or `dim` (5056): `sharedOpsPeak` bills FP16 `prepared` + `down_dec`.
    for ([_][2]u32{ .{ 5120, 2240 }, .{ 5056, 2304 } }) |pair| {
        var unaligned_s = base;
        unaligned_s.dim = pair[0];
        unaligned_s.moe_inter = pair[1];
        const D: u64 = unaligned_s.dim;
        const I: u64 = unaligned_s.moe_inter;
        var st: Tally = .{};
        sharedOps(&st, &unaligned_s, L);
        sushi_trellis.kernels.int8PrefillForcePtr().* = true;
        const want = st.bytes + pool_class.poolBytes(@intCast(L * I * act)) + @max(
            pool_class.poolBytes(@intCast(D * I * 2)),
            pool_class.poolBytes(@intCast(L * D * act)),
        );
        try std.testing.expectEqual(want, sharedOpsPeak(&unaligned_s, L, 0, st.bytes));
        sushi_trellis.kernels.int8PrefillForcePtr().* = false;
        try std.testing.expectEqual(sharedOpsPeak(&unaligned_s, L, 0, st.bytes), want);
    }
}

test "dsv41 wide bytes covers hoisted FP4 dequantCompFp4 (128 MiB) and full-span joined picks at long context" {
    const c = try cfg_mod.releaseStqForTest();
    // Find a ratio=2 encoder layer with fusedHeads active (e.g. layer 2 on release config: index_topk=512).
    var r2_layer: ?usize = null;
    for (0..c.layers) |li| {
        if (c.ratios[li] == 2) {
            r2_layer = li;
            break;
        }
    }
    const li = r2_layer orelse return error.SkipZigTest;
    try std.testing.expect(fusedHeads(&c));

    // At L=1024, seq=262144 (p0=261120), ratio=2: nc=131072 <= default_hoist_fp4_max_nc and
    // L * K = 1024 * 512 = 524288 == 4 * nc -> dequantCompFp4 allocates [131072, 512] bf16 = 128 MiB
    // live alongside q + heads + fullSpanHeads joined picks ([1024, 512] i32 = 2 MiB)!
    const L: u64 = 1024;
    const seq: u64 = 262144;
    const p0: u64 = seq - L;
    const nc: u64 = seq / c.ratios[li];
    const hoist_bytes = pool_class.poolBytes(@intCast(nc * c.head_dim * act));
    const joined_bytes = pool_class.poolBytes(@intCast(L * c.index_topk * i32b));
    const q_bytes = pool_class.poolBytes(@intCast(L * c.heads * c.head_dim * act));
    const attn_peak = attention(&c, li, L, p0);
    // Past `default_hoist_fp4_max_nc`, `hoist_bytes` stays monotonically capped at `nc_eff` so request-level
    // upper bounds never drop below earlier chunks (Lean: `JoinedVerifyAndMonotonicity.repairedHoistRawBytes_mono_and_covers`).
    const attn_past = attention(&c, li, L, seq + 2 - L);
    try std.testing.expect(attn_peak >= 2 * q_bytes + hoist_bytes + joined_bytes);
    try std.testing.expect(attn_past >= attn_peak);
}

test "dsv41 wide bytes: hoist_bytes stays monotone across L=18, 256, 512, 1024 cutoffs (CE-2)" {
    // Anchor witnesses for `JoinedVerifyAndMonotonicity.repairedHoistRawBytes_mono_and_covers`.
    const c = try cfg_mod.releaseStqForTest();
    const cases = [_]struct { rows: u64, cliff_seq: u64, past_seq: u64 }{
        .{ .rows = 18, .cliff_seq = 4608, .past_seq = 4610 },
        .{ .rows = 256, .cliff_seq = 65536, .past_seq = 66048 },
        .{ .rows = 512, .cliff_seq = 131072, .past_seq = 132096 },
        .{ .rows = 1024, .cliff_seq = 262144, .past_seq = 262146 },
    };
    for (cases) |tc| {
        try std.testing.expect(bytes(&c, tc.rows, tc.past_seq) >= bytes(&c, tc.rows, tc.cliff_seq));
        try std.testing.expect(ablatedBytes(&c, tc.rows, tc.past_seq) >= ablatedBytes(&c, tc.rows, tc.cliff_seq));
    }
}

test "dsv41 wide bytes: joinedProjectionSpanBound covers unbalanced splits and saves >35.875 MiB at 32x16" {
    // Anchor witnesses for `PoolClass.sum_joinedProjectionBytes_linear_bound` and `spans_overcount_savings_32`.
    const c = try cfg_mod.releaseStqForTest();
    // Unbalanced witnesses from `PoolClass.joinedProjectionBytes_unbalanced_exceeds_balanced`:
    try std.testing.expect(joinedProjectionSpanBound(&c, 2, 6, 5) >= joinedProjectionBytes(&c, 5) + joinedProjectionBytes(&c, 1));
    try std.testing.expect(joinedProjectionSpanBound(&c, 4, 16, 15) >= joinedProjectionBytes(&c, 13) + 3 * joinedProjectionBytes(&c, 1));
    try std.testing.expect(joinedProjectionSpanBound(&c, 4, 32, 16) >= joinedProjectionBytes(&c, 16) + joinedProjectionBytes(&c, 14) + 2 * joinedProjectionBytes(&c, 1));
    // Release 32-slot x 32-row savings vs naive `32 * joinedProjectionBytes(c, 16)`:
    const naive_32 = 32 * joinedProjectionBytes(&c, 16);
    const tight_32 = joinedProjectionSpanBound(&c, 32, 32, 16);
    try std.testing.expect(tight_32 <= 32 * 131072 + 32 * 86016);
    try std.testing.expect(naive_32 - tight_32 >= 37_617_664);
    // Non-5120 dim fallback (`dim = 256`) still strictly covers `[16, 1]`.
    var narrow = c;
    narrow.dim = 256;
    try std.testing.expect(joinedProjectionSpanBound(&narrow, 2, 17, 16) >= joinedProjectionBytes(&narrow, 16) + joinedProjectionBytes(&narrow, 1));
}

test "dsv41 wide bytes prices engram.wkv decodeDenseI8 across L=32..256 and trunk_decoded_max_weights boundaries" {
    const was_i8 = sushi_trellis.kernels.int8PrefillForcePtr().*;
    defer sushi_trellis.kernels.int8PrefillForcePtr().* = was_i8;
    const was_fast = sushi_trellis.kernels.denseI8FastForcePtr().*;
    defer sushi_trellis.kernels.denseI8FastForcePtr().* = was_fast;
    const nax = sushi_trellis.device.forceMatrix(true);
    defer nax.end();

    const c = try cfg_mod.releaseStqForTest();
    const engram_in: u64 = @as(u64, c.engram.cols()) * c.engram.head_dim; // 6144
    const engram_out: u64 = (@as(u64, c.hc_mult) + 1) * c.dim; // 25600
    const wkv_weights: u64 = engram_in * engram_out; // 157,286,400 in (1<<26, 2*(1<<27)]
    const min_i8: u64 = @intCast(sushi_trellis.kernels.DENSE_I8_FAST_MIN_ROWS);
    const min_f16: u64 = @intCast(sushi_trellis.trunk_gemm.DECODED_MIN_ROWS);
    const cap: u64 = cfg_mod.trunk_decoded_max_weights;
    try std.testing.expectEqual(@as(u64, 1 << 27), cap);
    try std.testing.expect(wkv_weights > (1 << 26) and wkv_weights <= 2 * cap);

    sushi_trellis.kernels.int8PrefillForcePtr().* = true;
    sushi_trellis.kernels.denseI8FastForcePtr().* = true;

    // 1. Below DENSE_I8_FAST_MIN_ROWS (L = 31), decodeDenseI8 does not run.
    try std.testing.expectEqual(@as(u64, 0), decodedTrunkWeight(&c, min_i8 - 1, engram_in, engram_out, 1));

    // 2. Across L = 32, 33, 64, 128, 256, `engram.wkv` allocates a 152 MiB decoded int8 bank and `bytes` covers it.
    const wkv_dec_bytes = pool_class.poolBytes(@intCast(wkv_weights));
    for ([_]u64{ 32, 33, 64, 128, 256 }) |L| {
        try std.testing.expectEqual(wkv_dec_bytes, decodedTrunkWeight(&c, L, engram_in, engram_out, 1));
        const kv_out = pool_class.poolBytes(@intCast(L * engram_out * act));
        const wkv_peak = stqProjPeak(prepPeakBytes(true, L, engram_in), wkv_dec_bytes, kv_out, true);
        // Layer 1 has Engram; disabling engram drops the peak below `wkv_peak` at small widths L = 32..256.
        var no_eng = c;
        no_eng.engram.n = 0;
        const with_eng = bytes(&c, L, L);
        const without_eng = bytes(&no_eng, L, L);
        try std.testing.expect(with_eng > wkv_peak);
        try std.testing.expect(with_eng > without_eng);
    }

    // 3. Exact INT8 decoded-weight boundary `(1 << 26, 2 * (1 << 27)]`:
    // `8192 * 8192 = 1 << 26` and `16384 * 16384 = 2 * (1 << 27)` are billed; `16384 * (16384 + 128)` drops to 0.
    try std.testing.expectEqual(pool_class.poolBytes(1 << 26), decodedTrunkWeight(&c, min_i8, 8192, 8192, 1));
    try std.testing.expectEqual(pool_class.poolBytes(2 * cap), decodedTrunkWeight(&c, min_i8, 16384, 16384, 1));
    try std.testing.expectEqual(@as(u64, 0), decodedTrunkWeight(&c, min_i8, 16384, 16384 + 128, 1));

    // 4. FP16 decoded-weight boundary `(1 << 26, 1 << 27]` when INT8 prefill is off:
    // `8192 * 16384 = 1 << 27` is billed at DECODED_MIN_ROWS; `engram.wkv` (157.3M > 1<<27) is not.
    sushi_trellis.kernels.int8PrefillForcePtr().* = false;
    try std.testing.expectEqual(pool_class.poolBytes(cap * 2), decodedTrunkWeight(&c, min_f16, 8192, 16384, 1));
    try std.testing.expectEqual(@as(u64, 0), decodedTrunkWeight(&c, min_f16, engram_in, engram_out, 1));
}

test "dsv41 wide bytes prices hoisted PreIdx across L=512, 1024, 8192 and index_stream_tile=65536 boundary" {
    const c = try cfg_mod.releaseStqForTest();
    try std.testing.expectEqual(@as(u64, 65536), wb.index_stream_tile);
    // Layer 2 is a ratio=2 index source (`index_heads = 32, index_head_dim = 128`).
    const li: usize = 2;
    try std.testing.expect(c.isIndexSource(li));
    try std.testing.expectEqual(@as(u32, 2), c.ratios[li]);
    const idx_out: u64 = @as(u64, c.index_heads) * c.index_head_dim;

    for ([_]u64{ 512, 1024, 8192 }) |L| {
        const raw_q = pool_class.poolBytes(@intCast(L * idx_out * act));
        const q_all = pool_class.poolBytes(@intCast(L * idx_out * 4));
        const wts_all = pool_class.poolBytes(@intCast(L * c.index_heads * act));
        const idx_i8 = trunkInt8Active(&c) and c.q_lora % 128 == 0 and idx_out % 128 == 0;
        const idx_dec = decodedTrunkWeight(&c, L, c.q_lora, idx_out, 1);
        const iw_peak = stqProjPeak(prepPeakBytes(idx_i8, L, c.q_lora), idx_dec, raw_q, idx_i8 and idx_dec > 0);
        const pre_q_peak = @max(iw_peak, raw_q + q_all);
        const attn_peak = attention(&c, li, L, L);
        try std.testing.expect(attn_peak >= pre_q_peak);
        try std.testing.expect(attn_peak >= q_all + wts_all);
    }

    // `index_stream_tile = 65536` boundary: crossing `nb = 65536` -> `65537` enables running top-k buffers in `spanBytes`
    // while `keys` stays capped at `65536` and `hoist_bytes` stays monotone.
    const L_tile: u64 = 512;
    const seq_at_tile: u64 = wb.index_stream_tile * c.ratios[li];
    const seq_past_tile: u64 = (wb.index_stream_tile + 1) * c.ratios[li];
    const attn_at = attention(&c, li, L_tile, seq_at_tile - L_tile);
    const attn_past = attention(&c, li, L_tile, seq_past_tile - L_tile);
    try std.testing.expect(attn_past > attn_at);
}
