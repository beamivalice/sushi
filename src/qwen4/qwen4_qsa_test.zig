//! Cross-tier QSA integration tests (kept outside the 4-tier QSA DAG so lower tiers stay
//! strictly acyclic with zero upward imports).

const std = @import("std");
const testing = std.testing;
const trunk_mod = @import("../trunk.zig");
const mlx = @import("../tensor.zig");
const mlx_pages = @import("../tensor_pages.zig");
const attn_kernels = @import("../attn_kernels.zig");
const kv_quant = @import("../kv_quant.zig");
const test_support = @import("../test_support.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_exp = @import("qwen4_exp.zig");
const qwen4_mtp = @import("qwen4_mtp.zig");
const qwen4_store = @import("qwen4_store.zig");
const qwen4_state = @import("qwen4_state.zig");
const qwen4_test_support = @import("qwen4_test_support.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const qwen4_qsa_select = @import("qwen4_qsa_select.zig");
const qwen4_qsa_gather = @import("qwen4_qsa_gather.zig");
const qwen4_qsa_attn = @import("qwen4_qsa_attn.zig");
const qwen4_qsa = @import("qwen4_qsa.zig");
const expectError = @import("../test_expect.zig").expectError;

const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;
const FullAttnWeights = trunk_mod.FullAttnWeights;
const KVCache = trunk_mod.KVCache;
const KvPrefixView = trunk_mod.KvPrefixView;
const DenseKVView = trunk_mod.DenseKVView;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const Qwen4Mtp = qwen4_mtp.Qwen4Mtp;
const Qwen4TestSlot = qwen4_test_support.Qwen4TestSlot;
const rollbackRowToAccepted = qwen4_test_support.rollbackRowToAccepted;
const attn256QsaMask = qwen4_test_support.attn256QsaMask;

const testTrunk = test_support.testTrunk;
const attn256MaxDiff = test_support.attn256MaxDiff;
const attn256RandBf16 = test_support.attn256RandBf16;
const attn256Reference = test_support.attn256Reference;
const testRandUniformBf16 = test_support.testRandUniformBf16;
const testRandWeightBf16 = test_support.testRandWeightBf16;

const QSA_RING_ROWS = qwen4_qsa_state.QSA_RING_ROWS;
const QsaHeadMarkSet = qwen4_qsa_state.QsaHeadMarkSet;
const capBufAppend = qwen4_qsa_state.capBufAppend;
const ssmFreeQsaState = qwen4_qsa_state.ssmFreeQsaState;
const qsaHistoryRows = qwen4_qsa_state.qsaHistoryRows;
const qsaLeftoverAt = qwen4_qsa_state.qsaLeftoverAt;
const qsaTestAppendPool = qwen4_qsa_state.qsaTestAppendPool;
const qsaTestMeanBlocks = qwen4_qsa_state.qsaTestMeanBlocks;
const qsaAppendKeys = qwen4_qsa_state.qsaAppendKeys;
const qsaAppendPooled = qwen4_qsa_state.qsaAppendPooled;
const qsaAccel = qwen4_qsa_state.qsaAccel;
const qsaAccelConst = qwen4_qsa_state.qsaAccelConst;
const qsaAccelSlot = qwen4_qsa_state.qsaAccelSlot;
const ssmSnapshot = trunk_mod.ssmSnapshot;
const ssmSnapshotDeinit = trunk_mod.ssmSnapshotDeinit;
const ssmRestore = trunk_mod.ssmRestore;

const QsaPoolTestTrunk = qwen4_qsa_select.QsaPoolTestTrunk;
const qsaPoolTestKeys = qwen4_qsa_select.qsaPoolTestKeys;
const qsaPoolBitMismatches = qwen4_qsa_select.qsaPoolBitMismatches;
const qsaAllBlocksVisible = qwen4_qsa_select.qsaAllBlocksVisible;
const qsaRandScoresF32 = qwen4_qsa_select.qsaRandScoresF32;
const qsaTieBiasForTest = qwen4_qsa_select.qsaTieBiasForTest;
const qsaVisSheetForTest = qwen4_qsa_select.qsaVisSheetForTest;
const qsaSelectCfgBuilds = qwen4_qsa_select.qsaSelectCfgBuilds;

const QsaBlockFixture = qwen4_qsa_gather.QsaBlockFixture;
const fusedSdpa256Masked = qwen4_qsa_gather.fusedSdpa256Masked;
const gatherQsa256 = qwen4_qsa_gather.gatherQsa256;
const gatherQsa256Packed = qwen4_qsa_gather.gatherQsa256Packed;
const qsaNaxEnabled = qwen4_qsa_gather.qsaNaxEnabled;
const qsaNaxAssertNoWorseThanStock = qwen4_qsa_gather.qsaNaxAssertNoWorseThanStock;
const qsaNaxPaired = qwen4_qsa_gather.qsaNaxPaired;
const qsaGatherGroups = qwen4_qsa_gather.qsaGatherGroups;
const qsaNaxTgBytes = qwen4_qsa_gather.qsaNaxTgBytes;
const attn256SliceLastDim = qwen4_qsa_gather.attn256SliceLastDim;
const attn256Contiguous = qwen4_qsa_gather.attn256Contiguous;
const attn256ReferenceRows = qwen4_qsa_gather.attn256ReferenceRows;

const qsaAttnCacheFixture = qwen4_qsa_attn.qsaAttnCacheFixture;
const qsaBoostLastTileK = qwen4_qsa_attn.qsaBoostLastTileK;
const qsaDecodeGatherAttn = qwen4_qsa_attn.qsaDecodeGatherAttn;
const qsaMaskFromBlocks = qwen4_qsa_attn.qsaMaskFromBlocks;
const qsaVerifyBlocksHost = qwen4_qsa_attn.qsaVerifyBlocksHost;
const qsaBatchedGatherAttn = qwen4_qsa_attn.qsaBatchedGatherAttn;
const qsaBatchedGatherOn = qwen4_qsa_attn.qsaBatchedGatherOn;
const qsaPackedGatherServes = qwen4_qsa_attn.qsaPackedGatherServes;

const qsaNaxOsOk = trunk_mod.qsaNaxOsOk;
const verifyQmmNaxAvailable = trunk_mod.verifyQmmNaxAvailable;
const qwen4_mod = qwen4_exp;

const test_request_end: usize = 1 << 20;

test "a short Flash-Next request's QSA pooled bank holds no more tokens' blocks than its bill's history rows" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const bills_policy = @import("../billing/policy.zig");
    const bills_ledger = @import("../billing/ledger_plan.zig");
    const cfg = @import("../billing/fixtures_test.zig").qwen4ExpOomConfig();
    const ctx = bills_ledger.getEffectiveContextLength(&cfg);
    // A cold 300-token prompt in one chunk (no reservation), one reply token: 75 blocks of 128-wide BF16 keys, grown as
    // the engine bounds the request (`reserveQsaHistoryWithHead`).
    const seq: c_int = 300;
    var chunk = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(chunk);
    try mlx.check(mlx.mlx_ones(&chunk, &[_]c_int{ 1, @divTrunc(seq, 4), 128 }, 3, .bfloat16, s));
    var buf: mlx_pages.InPlace = .none;
    var view: mlx.mlx_array = .{ .ctx = null };
    defer buf.deinit();
    defer _ = mlx.mlx_array_free(view);
    var count: c_int = 0;
    try capBufAppend(s, &buf, &view, &count, chunk, 1, .{ .end = @intCast(seq + 1) }, 4);
    const blocks: u64 = @intCast(mlx.getShape(buf.array)[1]);
    const state_rows = @max(bills_policy.cacheCapacityTokens(&cfg, @intCast(seq), 1, 2048, ctx, 0, null), @as(u64, @intCast(seq)));
    try testing.expect(blocks * 4 <= state_rows);
}

test "qwen4 MTP head: a clamp below the raw ring is named, not an emptied history" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    var xfm = testTrunk("qwen4_exp");
    xfm.s = s;
    xfm.allocator = t.allocator;

    const hd: c_int = 16;
    const ratio: c_int = 4;
    // The live warm turn: the head commits at L, the trunk restores at its checkpoint
    // (SSM_SNAPSHOT_BACKOFF below the prompt end, plus the tokens this turn generated), and
    // `qwen4MtpAdopt` clamps the head to that. The gap is wider than the ring and mid-block.
    const L: c_int = 200;
    const want: c_int = 43;
    try t.expect(L - want > QSA_RING_ROWS and @mod(want, ratio) != 0);

    var prng = std.Random.DefaultPrng.init(0x4D7F_1105);
    const keys = try attn256RandBf16(prng.random(), &[_]c_int{ 1, L, hd }, s);
    defer _ = mlx.mlx_array_free(keys);

    var live: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = ratio };
    defer ssmFreeQsaState(&live);
    try qsaTestAppendPool(&xfm, &live, keys, 0, s);

    // What `commitWithState` stores for the head, and what `qwen4MtpAdopt` seeds it back from.
    var head_aux = ssmSnapshot(&live, s);
    defer ssmSnapshotDeinit(&head_aux);

    const head_cache = try KVCache.init(t.allocator, 1);
    var head: Qwen4Mtp = undefined;
    head.cache = head_cache;
    head.entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    head.qsa_marks = .{};
    head.seq_offset = 0;
    head.pos_base = 0;
    qwen4_state.of(&xfm).mtp = head;
    const m = &qwen4_state.of(&xfm).mtp.?;
    defer {
        ssmFreeQsaState(&m.entry);
        m.qsa_marks.deinit();
        m.cache.deinit();
    }

    try ssmRestore(&m.entry, &head_aux, s);
    m.seq_offset = @intCast(L);
    m.cache.step = @intCast(L);
    try expectError(error.MtpHeadQsaRingGap, qwen4_mtp.qwen4MtpTruncate(&xfm, @intCast(want)));

    // The guard is not the ring: a clamp the ring CAN serve still trims, and the append after
    // it re-pools from that leftover exactly as a full bank would.
    const near: c_int = L - 5;
    try t.expect(@mod(near, ratio) != 0);
    try ssmRestore(&m.entry, &head_aux, s);
    m.seq_offset = @intCast(L);
    m.cache.step = @intCast(L);
    try qwen4_mtp.qwen4MtpTruncate(&xfm, @intCast(near));
    try t.expectEqual(near, m.entry.qsa_hist_rows);
    {
        var again = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(again);
        try mlx.check(mlx.mlx_slice(&again, keys, &[_]c_int{ 0, near, 0 }, 3, &[_]c_int{ 1, L, hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        try qsaTestAppendPool(&xfm, &m.entry, again, near, s);
    }
    const n_blocks = @divTrunc(L, ratio);
    const ref = try qsaTestMeanBlocks(keys, 0, n_blocks, ratio, s);
    defer _ = mlx.mlx_array_free(ref);
    try t.expectEqual(n_blocks, qsaAccelConst(&m.entry).pooled_blocks);
    try t.expectEqual(@as(f32, 0.0), try attn256MaxDiff(m.entry.qsa_pooled, ref, s));
}

test "qwen4 MTP head: a warm clamp restores exactly from the leftover marked at the trunk's checkpoint" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    var xfm = testTrunk("qwen4_exp");
    xfm.s = s;
    xfm.allocator = t.allocator;

    const hd: c_int = 16;
    const ratio: c_int = 4;
    // The live warm turn: the trunk checkpoints at a stride boundary and at its always-on
    // backoff position, and the head runs on to L (prompt end plus the generated tail). Both
    // clamps are mid-block and more than QSA_RING_ROWS below the head's committed length —
    // the second is the live gap (SSM_SNAPSHOT_BACKOFF 30 + 124 generated).
    const L: c_int = 400;
    const cp_lo: c_int = 46;
    const cp_hi: c_int = L - 154;
    inline for (.{ cp_lo, cp_hi }) |cp| {
        try t.expect(L - cp > QSA_RING_ROWS and @mod(cp, ratio) != 0);
    }

    var prng = std.Random.DefaultPrng.init(0x51A_C0DE);
    const keys = try attn256RandBf16(prng.random(), &[_]c_int{ 1, L, hd }, s);
    defer _ = mlx.mlx_array_free(keys);

    const head_cache = try KVCache.init(t.allocator, 1);
    var head: Qwen4Mtp = undefined;
    head.cache = head_cache;
    head.entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = ratio };
    head.qsa_marks = .{};
    head.seq_offset = 0;
    head.pos_base = 0;
    qwen4_state.of(&xfm).mtp = head;
    const m = &qwen4_state.of(&xfm).mtp.?;
    defer {
        ssmFreeQsaState(&m.entry);
        m.qsa_marks.deinit();
        m.cache.deinit();
    }

    // The head appends in chunks and the trunk checkpoints at the end of each, exactly as the
    // prefill loop does: the mark is taken while the ring still ends at that row.
    var from: c_int = 0;
    inline for (.{ cp_lo, cp_hi, L }) |to| {
        var chunk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(chunk);
        try mlx.check(mlx.mlx_slice(&chunk, keys, &[_]c_int{ 0, from, 0 }, 3, &[_]c_int{ 1, to, hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        try qsaTestAppendPool(&xfm, &m.entry, chunk, from, s);
        m.seq_offset = @intCast(to);
        if (to != L) try qwen4_mtp.qwen4MtpMarkQsaLeftover(&xfm, @intCast(to));
        from = to;
    }

    // What `commitWithState` stores for the head, and what `qwen4MtpAdopt` seeds it back from.
    var head_aux = ssmSnapshot(&m.entry, s);
    defer ssmSnapshotDeinit(&head_aux);
    var committed_marks = QsaHeadMarkSet.share(qwen4_mtp.qwen4MtpMarks(&xfm));
    defer committed_marks.deinit();
    try t.expectEqual(@as(usize, 2), committed_marks.len);

    inline for (.{ cp_hi, cp_lo }) |want| {
        // A head that appended straight to `want` — the state the clamp must reproduce.
        var refe: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = ratio };
        defer ssmFreeQsaState(&refe);
        {
            var upto = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(upto);
            try mlx.check(mlx.mlx_slice(&upto, keys, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, want, hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try qsaTestAppendPool(&xfm, &refe, upto, 0, s);
        }

        try ssmRestore(&m.entry, &head_aux, s);
        m.qsa_marks.deinit();
        m.qsa_marks = QsaHeadMarkSet.share(committed_marks.slice());
        m.seq_offset = @intCast(L);
        m.cache.step = @intCast(L);
        try qwen4_mtp.qwen4MtpTruncate(&xfm, @intCast(want));

        try t.expectEqual(@as(usize, @intCast(want)), m.seq_offset);
        try t.expectEqual(want, m.entry.qsa_hist_rows);
        try t.expectEqual(@mod(want, ratio), mlx.getShape(m.entry.aux_state)[1]);
        const ref_lv = try qsaLeftoverAt(refe.aux_state, qsaHistoryRows(&refe), want, ratio, s);
        defer _ = mlx.mlx_array_free(ref_lv);
        try t.expectEqual(@as(f32, 0.0), try attn256MaxDiff(m.entry.aux_state, ref_lv, s));
        try t.expectEqual(@divTrunc(want, ratio), mlx.getShape(m.entry.qsa_pooled)[1]);
        try t.expectEqual(@as(f32, 0.0), try attn256MaxDiff(m.entry.qsa_pooled, refe.qsa_pooled, s));

        // ...and the leftover is live: the next append re-pools through it to the full bank.
        {
            var rest = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rest);
            try mlx.check(mlx.mlx_slice(&rest, keys, &[_]c_int{ 0, want, 0 }, 3, &[_]c_int{ 1, L, hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try qsaTestAppendPool(&xfm, &m.entry, rest, want, s);
        }
        const full = try qsaTestMeanBlocks(keys, 0, @divTrunc(L, ratio), ratio, s);
        defer _ = mlx.mlx_array_free(full);
        try t.expectEqual(@divTrunc(L, ratio), qsaAccelConst(&m.entry).pooled_blocks);
        try t.expectEqual(@as(f32, 0.0), try attn256MaxDiff(m.entry.qsa_pooled, full, s));
    }
}

test "qwen4 MTP head: a clamp whose retained ring is shorter than the kept leftover is not resliced" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    var xfm = testTrunk("qwen4_exp");
    xfm.s = s;
    xfm.allocator = t.allocator;

    const hd: c_int = 16;
    const ratio: c_int = 4;
    // The band a live head's own ring can hold and still not serve: a clamp of nearly the
    // whole ring leaves fewer rows than a mid-block `keep` needs re-pooled. Its low end
    // (`QSA_RING_ROWS - ratio + 1`) the ring still serves — the same clamp must be exact
    // either way.
    const keep: c_int = 199;
    try t.expect(@mod(keep, ratio) == ratio - 1);

    var prng = std.Random.DefaultPrng.init(0xBA4D_0007);
    var drop_tail: c_int = QSA_RING_ROWS - ratio + 1;
    while (drop_tail <= QSA_RING_ROWS) : (drop_tail += 1) {
        const L: c_int = keep + drop_tail;
        const keys = try attn256RandBf16(prng.random(), &[_]c_int{ 1, L, hd }, s);
        defer _ = mlx.mlx_array_free(keys);
        const ref_pooled = try qsaTestMeanBlocks(keys, 0, @divTrunc(keep, ratio), ratio, s);
        defer _ = mlx.mlx_array_free(ref_pooled);
        const full = try qsaTestMeanBlocks(keys, 0, @divTrunc(L, ratio), ratio, s);
        defer _ = mlx.mlx_array_free(full);
        const ref_lv = try qsaLeftoverAt(keys, L, keep, ratio, s);
        defer _ = mlx.mlx_array_free(ref_lv);

        for ([_]bool{ true, false }) |with_mark| {
            const head_cache = try KVCache.init(t.allocator, 1);
            var head: Qwen4Mtp = undefined;
            head.cache = head_cache;
            head.entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = ratio };
            head.qsa_marks = .{};
            head.seq_offset = 0;
            head.pos_base = 0;
            qwen4_state.of(&xfm).mtp = head;
            const m = &qwen4_state.of(&xfm).mtp.?;
            defer {
                ssmFreeQsaState(&m.entry);
                m.qsa_marks.deinit();
                m.cache.deinit();
            }

            // The head runs live to L — its ring and capacity buffer are its own, the state a
            // commit-time trim clamps — and the trunk checkpoints at `keep` on the way.
            var from: c_int = 0;
            for ([_]c_int{ keep, L }) |to| {
                var chunk = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(chunk);
                try mlx.check(mlx.mlx_slice(&chunk, keys, &[_]c_int{ 0, from, 0 }, 3, &[_]c_int{ 1, to, hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                try qsaTestAppendPool(&xfm, &m.entry, chunk, from, s);
                m.seq_offset = @intCast(to);
                if (to == keep and with_mark) try qwen4_mtp.qwen4MtpMarkQsaLeftover(&xfm, @intCast(keep));
                from = to;
            }
            m.cache.step = @intCast(L);
            try t.expectEqual(QSA_RING_ROWS, mlx.getShape(m.entry.aux_state)[1]);

            const ring_serves = QSA_RING_ROWS - drop_tail >= @mod(keep, ratio);
            if (!with_mark and !ring_serves) {
                try expectError(error.MtpHeadQsaRingGap, qwen4_mtp.qwen4MtpTruncate(&xfm, @intCast(keep)));
                continue;
            }
            try qwen4_mtp.qwen4MtpTruncate(&xfm, @intCast(keep));
            try t.expectEqual(keep, m.entry.qsa_hist_rows);
            try t.expect(mlx.getShape(m.entry.aux_state)[1] >= @mod(keep, ratio));
            const got_lv = try qsaLeftoverAt(m.entry.aux_state, qsaHistoryRows(&m.entry), keep, ratio, s);
            defer _ = mlx.mlx_array_free(got_lv);
            try t.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got_lv, ref_lv, s));
            try t.expectEqual(@as(f32, 0.0), try attn256MaxDiff(m.entry.qsa_pooled, ref_pooled, s));

            // ...and the leftover is live: the append after the clamp re-pools through it.
            {
                var rest = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(rest);
                try mlx.check(mlx.mlx_slice(&rest, keys, &[_]c_int{ 0, keep, 0 }, 3, &[_]c_int{ 1, L, hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                try qsaTestAppendPool(&xfm, &m.entry, rest, keep, s);
            }
            try t.expectEqual(@divTrunc(L, ratio), qsaAccelConst(&m.entry).pooled_blocks);
            try t.expectEqual(@as(f32, 0.0), try attn256MaxDiff(m.entry.qsa_pooled, full, s));
        }
    }
}

test "rollback fixture preserves the separate final state at full acceptance" {
    const allocator = testing.allocator;
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    for ([_]u32{ 0, 1, 2 }) |accepted| {
        const slot = try Qwen4TestSlot.init(allocator, 1);
        defer slot.deinit(allocator);
        const entry = &slot.entries[0];
        _ = mlx.mlx_array_free(entry.ssm_state);
        entry.ssm_state = mlx.mlx_array_new_data(&[_]f32{33}, &.{ 1, 1, 1, 1 }, 4, .float32);
        entry.spec_state_seq = mlx.mlx_array_new_data(&[_]f32{ 11, 22, -999 }, &.{ 3, 1, 1, 1, 1 }, 5, .float32);
        try rollbackRowToAccepted(slot, accepted, 3, 0, 0, s);
        try mlx.check(mlx.mlx_array_eval(entry.ssm_state));
        const values = mlx.mlx_array_data_float32(entry.ssm_state) orelse return error.Unreadable;
        try testing.expectEqual(@as(f32, @floatFromInt((accepted + 1) * 11)), values[0]);
    }
}

test "qsa pooled keys: the pooled bank after prefill, decode and verify is bit-identical with the kernel on and off" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer qwen4_qsa_select.qsa_pool_rope_fused_override = null;
    var tr: QsaPoolTestTrunk = undefined;
    try tr.init(s, true);
    defer tr.deinit();
    var prng = std.Random.DefaultPrng.init(0xB4_2CE);
    const rnd = prng.random();
    const none: mlx.mlx_array = .{ .ctx = null };
    var fa: FullAttnWeights = .{ .q_w = none, .q_s = none, .q_b = none, .k_w = none, .k_s = none, .k_b = none, .v_w = none, .v_s = none, .v_b = none, .o_w = none, .o_s = none, .o_b = none, .q_norm = none, .k_norm = none };
    fa.idx_k_norm = try testRandUniformBf16(rnd, &[_]c_int{128}, 0.25, 1.75, s);
    defer _ = mlx.mlx_array_free(fa.idx_k_norm);
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    cache.bound(test_request_end);
    var seq_off: usize = 0;
    var ctx: ForwardCtx = .{ .cache = &cache, .moe_seq_offset = &seq_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    // A 37-row prefill leaves a 1-row tail; 36 is block-aligned, so its later 4-row verifies read strided views.
    const widths = [_][]const c_int{ &.{ 37, 1, 1, 1, 3, 3, 3, 5, 5, 5, 5, 1, 2 }, &.{ 36, 4, 4, 1, 1, 1, 1, 5, 3, 3, 5, 4 } };
    for ([_]c_int{ 0, 262_101, 999_937 }) |pos_base| for (widths) |seq| {
        var arms: [2]SSMCacheEntry = @splat(.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_ext = qsaAccelSlot(.{ .end_rows = test_request_end }) });
        defer for (&arms) |*e| ssmFreeQsaState(e);
        const launched = qwen4_qsa_select.qsa_pool_rope_dispatches;
        var offset: c_int = 0;
        for (seq) |w| {
            const qk = try qsaPoolTestKeys(rnd, 1, 1, w, -1, 0.5, .bfloat16, s);
            defer _ = mlx.mlx_array_free(qk);
            var qk3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qk3);
            const wide = try attn256RandBf16(rnd, &[_]c_int{ 1, w, 4 * 128 }, s);
            defer _ = mlx.mlx_array_free(wide);
            var raw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(raw);
            try mlx.check(mlx.mlx_reshape(&raw, qk, &[_]c_int{ 1, w, 128 }, 3, s));
            const parts = [_]mlx.mlx_array{ wide, raw };
            const vec = mlx.mlx_vector_array_new_data(&parts, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_concatenate_axis(&qk3, vec, 2, s));
            for (&arms, [_]bool{ true, false }) |*e, fused| {
                qwen4_qsa_select.qsa_pool_rope_fused_override = fused;
                const m = try qwen4_qsa.qsaMaskFromQk(&tr.t, &ctx, qk3, &fa, e, offset, pos_base, 1, w, 0);
                if (m.ctx != null) _ = mlx.mlx_array_free(m);
            }
            offset += w;
        }
        try testing.expect(qwen4_qsa_select.qsa_pool_rope_dispatches > launched);
        try testing.expectEqual(@as(c_int, @divTrunc(offset, 4)), mlx.getShape(arms[0].qsa_pooled)[1]);
        try testing.expectEqual(@as(usize, 0), try qsaPoolBitMismatches(arms[0].qsa_pooled, arms[1].qsa_pooled, s));
    };
}

test "qsa mask: the all-visible skip must not hand a NULL sheet to an mlx op (kv just past the budget)" {
    // `mlx_logical_and(&blk_sel, picked, vis3)` in the nb > block_topk arm passed the null
    // all-visible sheet straight to mlx-c and killed the process. At decode width all-visible
    // is always true, so every generated token past kv = (block_topk + 1) * ratio crashed.
    // Bar: where the predicate claims all-visible, the real sheet is all-true and the null-sheet
    // arm produces the same mask.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ratio: c_int = 4;
    const batch: c_int = 1;
    var prng = std.Random.DefaultPrng.init(0x2068_B0DE);
    const rnd = prng.random();

    const eqFlag = struct {
        fn f(a: mlx.mlx_array, b: mlx.mlx_array, st: mlx.mlx_stream) !mlx.mlx_array {
            var eq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(eq);
            try mlx.check(mlx.mlx_equal(&eq, a, b, st));
            var all = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(all);
            try mlx.check(mlx.mlx_all(&all, eq, false, st));
            return all;
        }
    }.f;

    var checked_skip: usize = 0;
    // 2049..2051 sit just below the selection boundary; 2052 is the first kv that can crash.
    for ([_]c_int{ 2049, 2052, 2068, 2100, 4100 }) |kv| {
        // `nb` is the complete-block count, floor(kv/ratio).
        const nb = @divTrunc(kv, ratio);
        const tie = try qsaTieBiasForTest(s, nb);
        defer _ = mlx.mlx_array_free(tie);
        for ([_]c_int{ 1, 31, 1024 }) |seq_len| {
            if (seq_len > kv) continue;
            const offset = kv - seq_len;
            if (!qsaAllBlocksVisible(offset, nb, ratio)) continue;
            const topk_buf = [_]c_int{ nb, nb + 4, nb - 1, nb - 8, 512 };
            const scores = try qsaRandScoresF32(rnd, &[_]c_int{ batch, seq_len, nb });
            defer _ = mlx.mlx_array_free(scores);
            const sheet = try qsaVisSheetForTest(s, offset, seq_len, nb, ratio);
            defer _ = mlx.mlx_array_free(sheet);
            var ones = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ones);
            try mlx.check(mlx.mlx_ones(&ones, &[_]c_int{ 1, seq_len, nb }, 3, .bool_, s));

            var flags: [topk_buf.len + 1]mlx.mlx_array = @splat(.{ .ctx = null });
            var n_flags: usize = 0;
            defer for (flags[0..n_flags]) |f| {
                _ = mlx.mlx_array_free(f);
            };
            flags[n_flags] = try eqFlag(sheet, ones, s);
            n_flags += 1;

            for (topk_buf) |block_topk| {
                if (block_topk <= 0) continue;
                const ref = try qwen4_qsa.qsaSelectMaskOps(std.testing.allocator, s, scores, sheet, tie, offset, seq_len, kv, nb, ratio, block_topk, batch);
                defer _ = mlx.mlx_array_free(ref);
                const null_vis = mlx.mlx_array{ .ctx = null };
                const got = try qwen4_qsa.qsaSelectMaskOps(std.testing.allocator, s, scores, null_vis, tie, offset, seq_len, kv, nb, ratio, block_topk, batch);
                defer _ = mlx.mlx_array_free(got);
                flags[n_flags] = try eqFlag(got, ref, s);
                n_flags += 1;
                checked_skip += 1;
            }
            const fvec = mlx.mlx_vector_array_new_data(&flags, n_flags);
            defer _ = mlx.mlx_vector_array_free(fvec);
            try mlx.check(mlx.mlx_eval(fvec));
            for (flags[0..n_flags]) |f| {
                var ok = false;
                try mlx.check(mlx.mlx_array_item_bool(&ok, f));
                try std.testing.expect(ok);
            }
        }
    }
    errdefer std.debug.print("[qsa-boundary] all-visible skip exercised in {d} cases\n", .{checked_skip});
    try std.testing.expect(checked_skip >= 8);
}

test "qsa selection: the mask arm and the gather path use ONE tie rule" {
    // Two selection paths with two different tie rules would let two slots with identical
    // scores attend different blocks. The signal: the mask arm now dispatches the select kernel.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    const batch: c_int = 1;
    // All-visible at width S needs S <= (kv % ratio) + 1, so kv must not be a multiple of ratio.
    const seq_len: c_int = 4;
    const kv: c_int = 4099;
    const nb = @divTrunc(kv, ratio);
    // 511 so this test owns a config key no other test builds.
    const block_topk: c_int = 511;
    var prng = std.Random.DefaultPrng.init(0x71E5_10FF);
    const rnd = prng.random();

    const scores = try qsaRandScoresF32(rnd, &[_]c_int{ batch, seq_len, nb });
    defer _ = mlx.mlx_array_free(scores);
    const tie = try qsaTieBiasForTest(s, nb);
    defer _ = mlx.mlx_array_free(tie);
    const offset = kv - seq_len;
    try std.testing.expect(qsaAllBlocksVisible(offset, nb, ratio));
    const null_vis = mlx.mlx_array{ .ctx = null };

    const before = qsaSelectCfgBuilds();
    const got = try qwen4_qsa.qsaSelectMaskOps(ta, s, scores, null_vis, tie, offset, seq_len, kv, nb, ratio, block_topk, batch);
    defer _ = mlx.mlx_array_free(got);
    try mlx.check(mlx.mlx_array_eval(got));
    // A build, not a hit: this key is unique to this test, so the counter moving IS the dispatch.
    try std.testing.expect(qsaSelectCfgBuilds() > before);

    try std.testing.expectEqual(@as(usize, 4), @as(usize, @intCast(mlx.mlx_array_ndim(got))));
    const gsh = mlx.getShape(got);
    try std.testing.expectEqual(batch, gsh[0]);
    try std.testing.expectEqual(seq_len, gsh[2]);
    try std.testing.expectEqual(kv, gsh[3]);

    // With the kernel off both arms fall to the chain: still one rule.
    qwen4_qsa_select.qsa_select_kernel_override = false;
    defer qwen4_qsa_select.qsa_select_kernel_override = null;
    const chain = try qwen4_qsa.qsaSelectMaskOps(ta, s, scores, null_vis, tie, offset, seq_len, kv, nb, ratio, block_topk, batch);
    defer _ = mlx.mlx_array_free(chain);
    try mlx.check(mlx.mlx_array_eval(chain));
    try std.testing.expectEqual(kv, mlx.getShape(chain)[3]);
}

test "qsa visibility skip: bit-identical selection where it is an identity, and a REAL difference where it is not" {
    // Where every block is visible the two arms must agree bit for bit; where they are not,
    // the arms must differ (else a blanket "always skip" would pass).
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    var t = testTrunk("qwen4_exp");
    t.s = s;
    t.allocator = testing.allocator;
    qwen4_state.of(&t).qsa_consts = .{};
    defer qwen4_state.of(&t).qsa_consts.deinit();

    const ratio: c_int = 4;
    const nb: c_int = 24;
    const block_topk: c_int = 8;
    const rows: c_int = 6;
    var prng = std.Random.DefaultPrng.init(0x5EED_9E11);
    const rnd = prng.random();
    var sc_buf: [@as(usize, @intCast(rows)) * @as(usize, @intCast(nb))]f32 = undefined;
    for (&sc_buf) |*v| v.* = if (rnd.boolean()) 0.0 else rnd.float(f32) * 4.0;
    const sc_shape = [_]c_int{ 1, rows, nb };
    const scores = mlx.mlx_array_new_data(&sc_buf, &sc_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(scores);
    const none = mlx.mlx_array{ .ctx = null };

    const row0_all: c_int = nb * ratio - 1;
    try testing.expect(qsaAllBlocksVisible(row0_all, nb, ratio));
    const a = try qwen4_qsa.qsaChunkSelect(&t, scores, none, row0_all, rows, nb, ratio, block_topk, block_topk, true);
    defer _ = mlx.mlx_array_free(a);
    const b = try qwen4_qsa.qsaChunkSelect(&t, scores, none, row0_all, rows, nb, ratio, block_topk, block_topk, false);
    defer _ = mlx.mlx_array_free(b);
    try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(a, b, s));

    // One row earlier is not all-visible: the two arms must disagree.
    const row0_partial: c_int = 4;
    try testing.expect(!qsaAllBlocksVisible(row0_partial, nb, ratio));
    const c = try qwen4_qsa.qsaChunkSelect(&t, scores, none, row0_partial, rows, nb, ratio, block_topk, block_topk, true);
    defer _ = mlx.mlx_array_free(c);
    const d = try qwen4_qsa.qsaChunkSelect(&t, scores, none, row0_partial, rows, nb, ratio, block_topk, block_topk, false);
    defer _ = mlx.mlx_array_free(d);
    try testing.expect(try attn256MaxDiff(c, d, s) > 0.0);

    // The `nb <= block_topk` arm takes the same skip.
    var ar = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ar);
    try mlx.check(mlx.mlx_arange(&ar, 0, @floatFromInt(nb), 1.0, .int32, s));
    var canonical = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(canonical);
    try mlx.check(mlx.mlx_reshape(&canonical, ar, &[_]c_int{ 1, 1, nb }, 3, s));
    const e = try qwen4_qsa.qsaChunkSelect(&t, scores, canonical, row0_all, rows, nb, ratio, nb, nb, true);
    defer _ = mlx.mlx_array_free(e);
    const f = try qwen4_qsa.qsaChunkSelect(&t, scores, canonical, row0_all, rows, nb, ratio, nb, nb, false);
    defer _ = mlx.mlx_array_free(f);
    try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(e, f, s));
}

test "fusedSdpa256Masked: QSA bool-mask parity vs composed 'array' SDPA (GQA, ragged tiles, kv chunking)" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    attn_kernels.shared().fused256_override = true;
    defer attn_kernels.shared().fused256_override = null;
    var prng = std.Random.DefaultPrng.init(0x45a45a);
    const rnd = prng.random();

    const q_shape = [_]c_int{ 1, 6, 70, 256 };
    const kv_shape = [_]c_int{ 1, 2, 193, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    const mask = try attn256QsaMask(rnd, 70, 193);
    defer _ = mlx.mlx_array_free(mask);
    const scale: f32 = 1.0 / 16.0;

    const fused = (try fusedSdpa256Masked(s, q, k, v, scale, mask)) orelse return error.FusedDeclined;
    defer _ = mlx.mlx_array_free(fused);
    const ref = try attn256Reference(q, k, v, scale, "array", mask, s);
    defer _ = mlx.mlx_array_free(ref);
    try std.testing.expect(try attn256MaxDiff(fused, ref, s) < 0.005);

    // Wrong mask shape declines.
    const bad_shape = [_]c_int{ 1, 1, 70, 192 };
    const bad = try attn256RandBf16(rnd, &bad_shape, s);
    defer _ = mlx.mlx_array_free(bad);
    try std.testing.expect((try fusedSdpa256Masked(s, q, k, v, scale, bad)) == null);
}

test "fusedSdpa256Masked: an unaligned last-axis slice declines and the fallback reads exactly; aligned is bit-identical to a contiguous copy" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    attn_kernels.shared().fused256_override = true;
    defer attn_kernels.shared().fused256_override = null;
    var prng = std.Random.DefaultPrng.init(0x5E7_5E7);
    const rnd = prng.random();

    const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 6, 70, 256 }, s);
    defer _ = mlx.mlx_array_free(q);
    const k_pad = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, 193, 264 }, s);
    defer _ = mlx.mlx_array_free(k_pad);
    const v_pad = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, 193, 264 }, s);
    defer _ = mlx.mlx_array_free(v_pad);
    try mlx.check(mlx.mlx_array_eval(k_pad));
    try mlx.check(mlx.mlx_array_eval(v_pad));
    const mask = try attn256QsaMask(rnd, 70, 193);
    defer _ = mlx.mlx_array_free(mask);
    const scale: f32 = 1.0 / 16.0;

    const k = try attn256SliceLastDim(k_pad, 3, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256SliceLastDim(v_pad, 3, s);
    defer _ = mlx.mlx_array_free(v);
    try std.testing.expect((try fusedSdpa256Masked(s, q, k, v, scale, mask)) == null);
    const ref = try attn256Reference(q, k, v, scale, "array", mask, s);
    defer _ = mlx.mlx_array_free(ref);
    const kc = try attn256Contiguous(k, s);
    defer _ = mlx.mlx_array_free(kc);
    const vc = try attn256Contiguous(v, s);
    defer _ = mlx.mlx_array_free(vc);
    const on_copy = (try fusedSdpa256Masked(s, q, kc, vc, scale, mask)) orelse return error.FusedDeclined;
    defer _ = mlx.mlx_array_free(on_copy);
    try std.testing.expect(try attn256MaxDiff(on_copy, ref, s) < 0.005);

    const k_al = try attn256SliceLastDim(k_pad, 0, s);
    defer _ = mlx.mlx_array_free(k_al);
    const v_al = try attn256SliceLastDim(v_pad, 0, s);
    defer _ = mlx.mlx_array_free(v_al);
    const fast = (try fusedSdpa256Masked(s, q, k_al, v_al, scale, mask)) orelse return error.FusedDeclined;
    defer _ = mlx.mlx_array_free(fast);
    const kac = try attn256Contiguous(k_al, s);
    defer _ = mlx.mlx_array_free(kac);
    const vac = try attn256Contiguous(v_al, s);
    defer _ = mlx.mlx_array_free(vac);
    const twin = (try fusedSdpa256Masked(s, q, kac, vac, scale, mask)) orelse return error.FusedDeclined;
    defer _ = mlx.mlx_array_free(twin);
    try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(fast, twin, s));
}

test "gatherQsa256 NAX: online softmax rescale across 32-key tiles vs f32 gather-softmax" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaNaxOsOk()) return error.SkipZigTest;
    qwen4_qsa_gather.qsa_nax_override = true;
    defer qwen4_qsa_gather.qsa_nax_override = null;
    if (!qsaNaxEnabled()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    qwen4_qsa_gather.qsaGatherOverridePtr().* = true;
    defer qwen4_qsa_gather.qsaGatherOverridePtr().* = null;
    var prng = std.Random.DefaultPrng.init(0xc0ff);
    const rnd = prng.random();
    const qL: c_int = 40;
    const kL: c_int = 203;
    const kb: c_int = 512;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, kL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k0 = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k0);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
    defer fx.deinit();
    const k = try qsaBoostLastTileK(q, k0, fx.blocks, 4, s);
    defer _ = mlx.mlx_array_free(k);
    const scale: f32 = 1.0 / 16.0;
    try qsaNaxAssertNoWorseThanStock(s, q, k, v, scale, fx.blocks, 4, 4.9e-4);
}

test "gatherQsa256 NAX: a GQA-8 tile pairs two adjacent queries (odd counts, 8k keys) and GQA-12 does not" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaNaxOsOk()) return error.SkipZigTest;
    qwen4_qsa_gather.qsa_nax_override = true;
    defer qwen4_qsa_gather.qsa_nax_override = null;
    if (!qsaNaxEnabled()) return error.SkipZigTest;

    // The launch geometry: GQA 8 pairs, GQA 12 keeps one query a threadgroup.
    try testing.expect(qsaNaxPaired(8, 512, false));
    try testing.expect(!qsaNaxPaired(8, 512, true));
    try testing.expect(!qsaNaxPaired(12, 512, false));
    try testing.expectEqual(@as(c_int, 21), qsaGatherGroups(41, true));
    try testing.expectEqual(@as(c_int, 41), qsaGatherGroups(41, false));
    try testing.expectEqual(@as(usize, 2 * 2 * 8 * 32 * 4), qsaNaxTgBytes(false));
    try testing.expect(qsaNaxTgBytes(true) > qsaNaxTgBytes(false));

    const s = mlx.gpuStream();
    qwen4_qsa_gather.qsaGatherOverridePtr().* = true;
    defer qwen4_qsa_gather.qsaGatherOverridePtr().* = null;
    var prng = std.Random.DefaultPrng.init(0x8a8a);
    const rnd = prng.random();
    const kb: c_int = 512;
    // 41 rows: the last tile holds one query (its row 8..15 half has no second query). 16 and 17 rows
    // cross the 16-row tile boundary; 17/17 exercises complete==0 and ntail in {1,2,3}; 8192 keys deep selection.
    for ([_][3]c_int{ .{ 17, 17, 16 }, .{ 41, 101, 16 }, .{ 16, 2153, 16 }, .{ 17, 8192, 16 } }) |dims| {
        const qL = dims[0];
        const kL = dims[1];
        const hq = dims[2];
        const q = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, qL, 256 }, s);
        defer _ = mlx.mlx_array_free(q);
        const k = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
        defer _ = mlx.mlx_array_free(v);
        var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
        defer fx.deinit();
        try qsaNaxAssertNoWorseThanStock(s, q, k, v, 1.0 / 16.0, fx.blocks, 4, 4.9e-4);
        try testing.expect(qwen4_qsa_gather.qsa_gather_used_nax);
        try testing.expect(qwen4_qsa_gather.qsa_gather_used_pair);
    }

    // Completely disjoint adjacent block lists in PAIR mode (row 0 picks blocks 0..7, row 1 picks 8..15,
    // so step 0 is all -INFINITY for row 1 and step 1 is all -INFINITY for row 0).
    {
        const qL: c_int = 17;
        const kL: c_int = 256;
        const kb_d: c_int = 8;
        const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 16, qL, 256 }, s);
        defer _ = mlx.mlx_array_free(q);
        const k = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
        defer _ = mlx.mlx_array_free(v);
        var bhost: [17 * 8]i32 = undefined;
        for (0..17) |r| {
            const base: i32 = if ((r & 1) == 0) 0 else 8;
            for (0..8) |j| bhost[r * 8 + j] = base + @as(i32, @intCast(j));
        }
        const blks = try mlx.newData(&bhost, &[_]c_int{ 1, qL, kb_d }, .int32);
        defer _ = mlx.mlx_array_free(blks);
        try qsaNaxAssertNoWorseThanStock(s, q, k, v, 1.0 / 16.0, blks, 4, 4.9e-4);
        try testing.expect(qwen4_qsa_gather.qsa_gather_used_nax);
        try testing.expect(qwen4_qsa_gather.qsa_gather_used_pair);
    }

    // GQA 12 (Flash-Next 24/2) and GQA 16 (32/2) do not pair and match stock/f32 reference.
    for ([_]c_int{ 24, 32 }) |hq| {
        const qL24: c_int = 41;
        const kL24: c_int = 2153;
        const q24 = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, qL24, 256 }, s);
        defer _ = mlx.mlx_array_free(q24);
        const k24 = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL24, 256 }, s);
        defer _ = mlx.mlx_array_free(k24);
        const v24 = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL24, 256 }, s);
        defer _ = mlx.mlx_array_free(v24);
        var fx24 = try QsaBlockFixture.build(rnd, qL24, kL24, kb, 4);
        defer fx24.deinit();
        try qsaNaxAssertNoWorseThanStock(s, q24, k24, v24, 1.0 / 16.0, fx24.blocks, 4, 4.9e-4);
        try testing.expect(qwen4_qsa_gather.qsa_gather_used_nax);
        try testing.expect(!qwen4_qsa_gather.qsa_gather_used_pair);
    }
}

test "qsaScoreFusedDispatch NAX: partial slabs and odd row counts bit-equal to composed across KDIM 128 and 256" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    const qsel = @import("qwen4_qsa_select.zig");
    const s = mlx.gpuStream();
    // A prior probe can route the one-row case to the separately tested SIMD warp.
    const narrow = qsel.qsa_score_nax_narrow_override;
    defer qsel.qsa_score_nax_narrow_override = narrow;
    qsel.qsa_score_nax_narrow_override = false;
    var prng = std.Random.DefaultPrng.init(0x5C04);
    const rnd = prng.random();
    const strides3 = [_]c_int{ 1, 1, 1 };
    const strides4 = [_]c_int{ 1, 1, 1, 1 };
    for ([_]c_int{ 128, 256 }) |kdim| {
        // Compute the NAX-backed composed reference once at full width (129x701) so slicing stays on
        // MLX's NAX matmul path even at tiny rows=1 / nb=1 where standalone matmul uses scalar GEMV.
        const q_full = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, 129, kdim }, s);
        defer _ = mlx.mlx_array_free(q_full);
        const pool_full = try attn256RandBf16(rnd, &[_]c_int{ 1, 701, kdim }, s);
        defer _ = mlx.mlx_array_free(pool_full);
        const k32t_full = try qsel.qsaScoreK32tFromPooled(s, pool_full);
        defer _ = mlx.mlx_array_free(k32t_full);
        const want_full = try qsel.qsaScoreSheetComposed(s, q_full, k32t_full);
        defer _ = mlx.mlx_array_free(want_full);
        for ([_][2]c_int{ .{ 1, 1 }, .{ 17, 63 }, .{ 17, 65 }, .{ 129, 701 } }) |geo| {
            const rows = geo[0];
            const nb = geo[1];
            var q = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q);
            try mlx.check(mlx.mlx_slice(&q, q_full, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, 4, rows, kdim }, 4, &strides4, 4, s));
            var pooled = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(pooled);
            try mlx.check(mlx.mlx_slice(&pooled, pool_full, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, nb, kdim }, 3, &strides3, 3, s));
            var want = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(want);
            try mlx.check(mlx.mlx_slice(&want, want_full, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, rows, nb }, 3, &strides3, 3, s));
            const got = try qsel.qsaScoreFusedDispatch(s, q, pooled);
            defer _ = mlx.mlx_array_free(got);
            try testing.expectEqual(@as(f32, 0), try attn256MaxDiff(got, want, s));
        }
    }
}

test "gatherQsa256: block-gathered QSA parity vs composed 'array' SDPA over the expanded mask (gqa 12, sentinel rows)" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    qwen4_qsa_gather.qsaGatherOverridePtr().* = true;
    defer qwen4_qsa_gather.qsaGatherOverridePtr().* = null;
    qwen4_qsa_gather.qsa_nax_override = false;
    defer qwen4_qsa_gather.qsa_nax_override = null;
    var prng = std.Random.DefaultPrng.init(0x9a7e);
    const rnd = prng.random();

    // qwen4_exp geometry (24/2 heads, hd 256, ratio 4) with a tiny block
    // budget so the chunk's rows cross from "every block fits" to top-k.
    const qL: c_int = 40;
    const kL: c_int = 101;
    const kb: c_int = 6;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, kL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
    defer fx.deinit();
    const scale: f32 = 1.0 / 16.0;

    const ref = try attn256Reference(q, k, v, scale, "array", fx.mask, s);
    defer _ = mlx.mlx_array_free(ref);
    const out = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(out);
    try std.testing.expect(!qwen4_qsa_gather.qsa_gather_used_nax);
    try std.testing.expect(try attn256MaxDiff(out, ref, s) < 0.005);

    // The production expansion (fallback arm + fixture trace) is the same mask.
    const expanded = try qsaMaskFromBlocks(s, fx.blocks, kL, 4);
    defer _ = mlx.mlx_array_free(expanded);
    var ours32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ours32);
    try mlx.check(mlx.mlx_astype(&ours32, expanded, .float32, s));
    var ref32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref32);
    try mlx.check(mlx.mlx_astype(&ref32, fx.mask, .float32, s));
    try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(ours32, ref32, s));

    // Kill switch declines; so does a non-int32 selection.
    qwen4_qsa_gather.qsaGatherOverridePtr().* = false;
    try std.testing.expect((try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) == null);
    qwen4_qsa_gather.qsaGatherOverridePtr().* = true;
    try std.testing.expect((try gatherQsa256(s, q, k, v, scale, ours32, 4)) == null);
}

test "qsa batched gather S=1: N=1 is byte-identical to solo, N=2 matches per-slot solos" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    qwen4_qsa_gather.qsaDecodeGatherOverridePtr().* = true;
    defer qwen4_qsa_gather.qsaDecodeGatherOverridePtr().* = null;
    qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = true;
    defer qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = null;
    var prng = std.Random.DefaultPrng.init(0xb07a);
    const rnd = prng.random();
    const ratio: c_int = 4;
    const kb: c_int = 3;
    const hq: c_int = 4;
    const hkv: c_int = 2;
    const hd: c_int = 64;
    const scale: f32 = 1.0 / 8.0;

    const kL0: c_int = 50;
    const kL1: c_int = 36;
    const q0 = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, 1, hd }, s);
    defer _ = mlx.mlx_array_free(q0);
    const q1 = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, 1, hd }, s);
    defer _ = mlx.mlx_array_free(q1);
    const k0 = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kL0, hd }, s);
    defer _ = mlx.mlx_array_free(k0);
    const v0 = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kL0, hd }, s);
    defer _ = mlx.mlx_array_free(v0);
    const k1 = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kL1, hd }, s);
    defer _ = mlx.mlx_array_free(k1);
    const v1 = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kL1, hd }, s);
    defer _ = mlx.mlx_array_free(v1);
    var fx0 = try QsaBlockFixture.build(rnd, 1, kL0, kb, ratio);
    defer fx0.deinit();
    var fx1 = try QsaBlockFixture.build(rnd, 1, kL1, kb, ratio);
    defer fx1.deinit();
    const view0 = DenseKVView.borrowed(k0, v0);
    const view1 = DenseKVView.borrowed(k1, v1);

    const solo0 = (try qsaDecodeGatherAttn(s, q0, &view0, fx0.blocks, ratio, scale)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(solo0);
    var one_view = [_]DenseKVView{view0};
    const bat1 = try qsaBatchedGatherAttn(ta, s, q0, &one_view, &.{fx0.blocks}, &.{}, ratio, scale, &.{}, 0);
    defer _ = mlx.mlx_array_free(bat1);
    try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(bat1, solo0, s));

    var q_n2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_n2);
    const qparts = [_]mlx.mlx_array{ q0, q1 };
    const qvec = mlx.mlx_vector_array_new_data(&qparts, 2);
    defer _ = mlx.mlx_vector_array_free(qvec);
    try mlx.check(mlx.mlx_concatenate_axis(&q_n2, qvec, 0, s));
    var views = [_]DenseKVView{ view0, view1 };
    const blks = [_]mlx.mlx_array{ fx0.blocks, fx1.blocks };
    const bat2 = try qsaBatchedGatherAttn(ta, s, q_n2, &views, &blks, &.{}, ratio, scale, &.{}, 0);
    defer _ = mlx.mlx_array_free(bat2);
    const solo1 = (try qsaDecodeGatherAttn(s, q1, &view1, fx1.blocks, ratio, scale)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(solo1);
    var want = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want);
    const wparts = [_]mlx.mlx_array{ solo0, solo1 };
    const wvec = mlx.mlx_vector_array_new_data(&wparts, 2);
    defer _ = mlx.mlx_vector_array_free(wvec);
    try mlx.check(mlx.mlx_concatenate_axis(&want, wvec, 0, s));
    try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(bat2, want, s));
}

test "qsa batched gather mixed group: a mask-only slot matches its solo masked SDPA" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    qwen4_qsa_gather.qsaDecodeGatherOverridePtr().* = true;
    defer qwen4_qsa_gather.qsaDecodeGatherOverridePtr().* = null;
    qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = true;
    defer qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = null;
    var prng = std.Random.DefaultPrng.init(0x51a0);
    const rnd = prng.random();
    const ratio: c_int = 4;
    const kb: c_int = 3;
    const hq: c_int = 4;
    const hkv: c_int = 2;
    const hd: c_int = 64;
    const scale: f32 = 1.0 / 8.0;
    const kL0: c_int = 50;
    const kL1: c_int = 36;
    const q0 = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, 1, hd }, s);
    defer _ = mlx.mlx_array_free(q0);
    const q1 = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, 1, hd }, s);
    defer _ = mlx.mlx_array_free(q1);
    const k0 = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kL0, hd }, s);
    defer _ = mlx.mlx_array_free(k0);
    const v0 = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kL0, hd }, s);
    defer _ = mlx.mlx_array_free(v0);
    const k1 = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kL1, hd }, s);
    defer _ = mlx.mlx_array_free(k1);
    const v1 = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kL1, hd }, s);
    defer _ = mlx.mlx_array_free(v1);
    var fx0 = try QsaBlockFixture.build(rnd, 1, kL0, kb, ratio);
    defer fx0.deinit();
    var fx1 = try QsaBlockFixture.build(rnd, 1, kL1, kb, ratio);
    defer fx1.deinit();
    const view0 = DenseKVView.borrowed(k0, v0);
    const view1 = DenseKVView.borrowed(k1, v1);
    const solo0 = (try qsaDecodeGatherAttn(s, q0, &view0, fx0.blocks, ratio, scale)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(solo0);
    const solo1 = try attn256Reference(q1, k1, v1, scale, "array", fx1.mask, s);
    defer _ = mlx.mlx_array_free(solo1);
    var q_n2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_n2);
    const qparts = [_]mlx.mlx_array{ q0, q1 };
    const qvec = mlx.mlx_vector_array_new_data(&qparts, 2);
    defer _ = mlx.mlx_vector_array_free(qvec);
    try mlx.check(mlx.mlx_concatenate_axis(&q_n2, qvec, 0, s));
    var views = [_]DenseKVView{ view0, view1 };
    const blks = [_]mlx.mlx_array{ fx0.blocks, .{ .ctx = null } };
    const masks = [_]mlx.mlx_array{ .{ .ctx = null }, fx1.mask };
    const bat = try qsaBatchedGatherAttn(ta, s, q_n2, &views, &blks, &masks, ratio, scale, &.{}, 0);
    defer _ = mlx.mlx_array_free(bat);
    var want = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want);
    const wparts = [_]mlx.mlx_array{ solo0, solo1 };
    const wvec = mlx.mlx_vector_array_new_data(&wparts, 2);
    defer _ = mlx.mlx_vector_array_free(wvec);
    try mlx.check(mlx.mlx_concatenate_axis(&want, wvec, 0, s));
    try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(bat, want, s));
}

test "qsaBatchedAttn: the kill switch refuses the gather arm" {
    try mlx.requireGpu();
    var xfm_bytes: [@sizeOf(Trunk)]u8 align(@alignOf(Trunk)) = @splat(0);
    const xfm: *Trunk = @ptrCast(&xfm_bytes);
    xfm.allocator = std.testing.allocator;
    var q4_bytes: [@sizeOf(qwen4_mod.Qwen4State)]u8 align(@alignOf(qwen4_mod.Qwen4State)) = @splat(0);
    qwen4_state.of(xfm).model = @ptrCast(&q4_bytes);
    var cache_bytes: [@sizeOf(KVCache)]u8 align(@alignOf(KVCache)) = @splat(0);
    const cache: *KVCache = @ptrCast(&cache_bytes);
    var off: usize = 0;
    var ctx: ForwardCtx = .{ .cache = cache, .moe_seq_offset = &off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var slot: ForwardCtx = .{ .cache = cache, .moe_seq_offset = &off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    const slots = [_]*ForwardCtx{&slot};
    const dummy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dummy);

    const prev_g = qwen4_qsa_gather.qsaBatchedGatherOverridePtr().*;
    defer qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = prev_g;
    qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = false;
    try std.testing.expect((try qwen4_qsa.qsaBatchedAttn(xfm, &ctx, &slots, dummy, 0, 4, 1.0)) == null);
}

test "qsaBatchedAttn: an M-RoPE slot takes the gather arm, byte-identical to the same slot without positions" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const prev_d = qwen4_qsa_gather.qsaDecodeGatherOverridePtr().*;
    defer qwen4_qsa_gather.qsaDecodeGatherOverridePtr().* = prev_d;
    qwen4_qsa_gather.qsaDecodeGatherOverridePtr().* = true;
    const prev_b = qwen4_qsa_gather.qsaBatchedGatherOverridePtr().*;
    defer qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = prev_b;
    qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = true;
    var prng = std.Random.DefaultPrng.init(0x3b0e);
    const rnd = prng.random();
    const ratio: c_int = 4;
    const kb: c_int = 3;
    const hq: c_int = 4;
    const hkv: c_int = 2;
    const hd: c_int = 64;
    const kls = [_]c_int{ 50, 36 };

    var xfm_bytes: [@sizeOf(Trunk)]u8 align(@alignOf(Trunk)) = @splat(0);
    const xfm: *Trunk = @ptrCast(&xfm_bytes);
    xfm.allocator = ta;
    xfm.s = s;
    xfm.config.indexer_compress_ratio = @intCast(ratio);
    var q4_bytes: [@sizeOf(qwen4_mod.Qwen4State)]u8 align(@alignOf(qwen4_mod.Qwen4State)) = @splat(0);
    qwen4_state.of(xfm).model = @ptrCast(&q4_bytes);

    var caches: [2]KVCache = undefined;
    var fxs: [2]QsaBlockFixture = undefined;
    var offs: [2]usize = undefined;
    var ctxs: [2]ForwardCtx = undefined;
    var qs: [2]mlx.mlx_array = undefined;
    for (0..2) |i| {
        caches[i] = try KVCache.init(ta, 1);
        caches[i].bound(test_request_end);
        const k = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kls[i], hd }, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kls[i], hd }, s);
        defer _ = mlx.mlx_array_free(v);
        var view = try caches[i].update(0, k, v, s, 128);
        view.deinit();
        fxs[i] = try QsaBlockFixture.build(rnd, 1, kls[i], kb, ratio);
        offs[i] = @intCast(kls[i]);
        ctxs[i] = .{ .cache = &caches[i], .moe_seq_offset = &offs[i], .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
        qwen4_state.ctxOf(&ctxs[i]).qsa_blocks = fxs[i].blocks;
        qs[i] = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, 1, hd }, s);
    }
    defer for (0..2) |i| {
        caches[i].deinit();
        fxs[i].deinit();
        _ = mlx.mlx_array_free(qs[i]);
    };
    var q_n2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_n2);
    const qvec = mlx.mlx_vector_array_new_data(&qs, 2);
    defer _ = mlx.mlx_vector_array_free(qvec);
    try mlx.check(mlx.mlx_concatenate_axis(&q_n2, qvec, 0, s));

    const slots = [_]*ForwardCtx{ &ctxs[0], &ctxs[1] };
    const plain = (try qwen4_qsa.qsaBatchedAttn(xfm, &ctxs[0], &slots, q_n2, 0, 1, 0.125)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(plain);
    const pos = [_]i32{ 0, 1, 2 };
    qwen4_state.ctxOf(&ctxs[1]).mrope_pos = &pos;
    const with_pos = (try qwen4_qsa.qsaBatchedAttn(xfm, &ctxs[0], &slots, q_n2, 0, 1, 0.125)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(with_pos);
    try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(with_pos, plain, s));
}

test "qsaBatchedGatherOn matches the arm's switches" {
    const prev_b = qwen4_qsa_gather.qsaBatchedGatherOverridePtr().*;
    const prev_g = qwen4_qsa_gather.qsaGatherOverridePtr().*;
    const prev_d = qwen4_qsa_gather.qsaDecodeGatherOverridePtr().*;
    const prev_v = qwen4_qsa_attn.qsaVerifyGatherOverridePtr().*;
    defer {
        qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = prev_b;
        qwen4_qsa_gather.qsaGatherOverridePtr().* = prev_g;
        qwen4_qsa_gather.qsaDecodeGatherOverridePtr().* = prev_d;
        qwen4_qsa_attn.qsaVerifyGatherOverridePtr().* = prev_v;
    }
    qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = true;
    qwen4_qsa_gather.qsaGatherOverridePtr().* = true;
    qwen4_qsa_gather.qsaDecodeGatherOverridePtr().* = true;
    qwen4_qsa_attn.qsaVerifyGatherOverridePtr().* = true;
    try std.testing.expect(qsaBatchedGatherOn(1));
    try std.testing.expect(qsaBatchedGatherOn(4));
    qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = false;
    try std.testing.expect(!qsaBatchedGatherOn(1));
    qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = true;
    qwen4_qsa_gather.qsaGatherOverridePtr().* = false;
    try std.testing.expect(!qsaBatchedGatherOn(1));
    qwen4_qsa_gather.qsaGatherOverridePtr().* = true;
    qwen4_qsa_gather.qsaDecodeGatherOverridePtr().* = false;
    try std.testing.expect(!qsaBatchedGatherOn(1));
    try std.testing.expect(qsaBatchedGatherOn(4));
    qwen4_qsa_gather.qsaDecodeGatherOverridePtr().* = true;
    qwen4_qsa_attn.qsaVerifyGatherOverridePtr().* = false;
    try std.testing.expect(qsaBatchedGatherOn(1));
    try std.testing.expect(!qsaBatchedGatherOn(4));
    qwen4_qsa_attn.qsaVerifyGatherOverridePtr().* = true;
    const prev_st = qwen4_common.shared().qwen4_standin_override;
    defer qwen4_common.shared().qwen4_standin_override = prev_st;
    qwen4_common.shared().qwen4_standin_override = .{ .attn_qsa = true };
    try std.testing.expect(!qsaBatchedGatherOn(1));
    qwen4_common.shared().qwen4_standin_override = .{ .attn_sdpa = true };
    try std.testing.expect(!qsaBatchedGatherOn(1));
    qwen4_common.shared().qwen4_standin_override = .{};
    try std.testing.expect(qsaBatchedGatherOn(1));
}

test "qsa packed gather: prefill widths read the packed cache as precisely as the gather over its dense rebuild" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    var prng = std.Random.DefaultPrng.init(0x9A7E_D0A1);
    const rnd = prng.random();
    qwen4_qsa_gather.qsaGatherOverridePtr().* = true;
    defer qwen4_qsa_gather.qsaGatherOverridePtr().* = null;
    defer qwen4_qsa_gather.qsa_nax_override = null;

    const cases = [_]struct { s: c_int, kv: c_int, kb: c_int, bits: u8 }{
        .{ .s = 16, .kv = 66001, .kb = 512, .bits = 8 },
        .{ .s = 64, .kv = 16385, .kb = 512, .bits = 4 },
        .{ .s = 512, .kv = 12345, .kb = 512, .bits = 8 },
        .{ .s = 128, .kv = 12347, .kb = 512, .bits = 6 },
        // Fewer visible blocks than the budget: the INT_MAX pads must never be read.
        .{ .s = 128, .kv = 4097, .kb = 2048, .bits = 4 },
        .{ .s = 128, .kv = 4099, .kb = 2048, .bits = 6 },
        // A first chunk: the early rows see every block they have, then cross nb > kb (520 > 512) within the chunk.
        .{ .s = 2081, .kv = 2081, .kb = 512, .bits = 8 },
    };
    const q_pool = try testRandWeightBf16(rnd, &[_]c_int{ 1, 24, 2081, 256 }, s);
    defer _ = mlx.mlx_array_free(q_pool);
    const k_pool = try testRandWeightBf16(rnd, &[_]c_int{ 1, 2, 66001, 256 }, s);
    defer _ = mlx.mlx_array_free(k_pool);
    const v_pool = try testRandWeightBf16(rnd, &[_]c_int{ 1, 2, 66001, 256 }, s);
    defer _ = mlx.mlx_array_free(v_pool);
    const bit_specs = [_]struct { bits: u8, max_kv: c_int }{
        .{ .bits = 8, .max_kv = 66001 },
        .{ .bits = 6, .max_kv = 12347 },
        .{ .bits = 4, .max_kv = 16385 },
    };
    var caches: [bit_specs.len]KVCache = undefined;
    var views: [bit_specs.len]DenseKVView = undefined;
    var caches_made: usize = 0;
    var views_made: usize = 0;
    defer {
        for (views[0..views_made]) |*v| v.deinit();
        for (caches[0..caches_made]) |*cc| cc.deinit();
    }
    for (bit_specs, 0..) |bs, bi| {
        caches[bi] = try KVCache.initWithConfig(ta, 1, kv_quant.KVQuantConfig.affine(bs.bits));
        caches_made += 1;
        caches[bi].bound(test_request_end);
        views[bi] = try qsaAttnCacheFixture(ta, s, k_pool, v_pool, bs.max_kv, @divTrunc(bs.max_kv, 2), kv_quant.KVQuantConfig.affine(bs.bits), &caches[bi]);
        views_made += 1;
    }
    const H = struct {
        fn toF32(st: mlx.mlx_stream, a: mlx.mlx_array) !mlx.mlx_array {
            var ac = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ac);
            try mlx.check(mlx.mlx_contiguous(&ac, a, false, st));
            var a32 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(a32);
            try mlx.check(mlx.mlx_astype(&a32, ac, .float32, st));
            return a32;
        }
        fn metrics(a32: mlx.mlx_array, b32: mlx.mlx_array) !struct { max_diff: f32, cosine: f32, ref_bar: f32 } {
            const ad = mlx.mlx_array_data_float32(a32) orelse return error.InvalidDtype;
            const bd = mlx.mlx_array_data_float32(b32) orelse return error.InvalidDtype;
            const n = mlx.mlx_array_size(a32);
            if (n != mlx.mlx_array_size(b32)) return error.ShapeMismatch;
            var max_d: f32 = 0;
            var max_ref: f32 = 0;
            var dot: f64 = 0;
            var na: f64 = 0;
            var nb: f64 = 0;
            for (0..n) |i| {
                const av = ad[i];
                const bv = bd[i];
                if (std.math.isNan(av) or std.math.isNan(bv)) return .{ .max_diff = std.math.nan(f32), .cosine = std.math.nan(f32), .ref_bar = 0 };
                max_d = @max(max_d, @abs(av - bv));
                max_ref = @max(max_ref, @abs(bv));
                dot += @as(f64, av) * @as(f64, bv);
                na += @as(f64, av) * @as(f64, av);
                nb += @as(f64, bv) * @as(f64, bv);
            }
            if (na == 0 or nb == 0) return error.ZeroNorm;
            return .{
                .max_diff = max_d,
                .cosine = @floatCast(dot / (@sqrt(na) * @sqrt(nb))),
                .ref_bar = 2.0 * max_ref * 0.00390625 + 1.0e-6,
            };
        }
    };
    const nax_ok = verifyQmmNaxAvailable() and qsaNaxOsOk();

    for (cases) |c| {
        var q = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q);
        try mlx.check(mlx.mlx_slice(&q, q_pool, &.{ 0, 0, 0, 0 }, 4, &.{ 1, 24, c.s, 256 }, 4, &.{ 1, 1, 1, 1 }, 4, s));
        const blocks_host = try qsaVerifyBlocksHost(ta, rnd, c.s, c.kv, c.kb, ratio);
        defer ta.free(blocks_host);
        const blocks = mlx.mlx_array_new_data(blocks_host.ptr, &[_]c_int{ 1, c.s, c.kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(blocks);
        const mask = try qsaMaskFromBlocks(s, blocks, c.kv, ratio);
        defer _ = mlx.mlx_array_free(mask);
        const bi: usize = switch (c.bits) {
            8 => 0,
            6 => 1,
            4 => 2,
            else => unreachable,
        };
        var prefix = try KvPrefixView.init(s, views[bi], c.kv);
        defer prefix.deinit();
        const view = &prefix.view;
        const scale: f32 = 1.0 / 16.0;
        const ref = try attn256ReferenceRows(q, view.kArr(), view.vArr(), scale, mask, 64, s);
        defer _ = mlx.mlx_array_free(ref);
        const ref32 = try H.toF32(s, ref);
        defer _ = mlx.mlx_array_free(ref32);

        const nax_arms: []const bool = if (nax_ok) &.{ false, true } else &.{false};
        var old32s: [2]mlx.mlx_array = @splat(.{ .ctx = null });
        var got32s: [2]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (0..nax_arms.len) |ai| {
            if (old32s[ai].ctx != null) _ = mlx.mlx_array_free(old32s[ai]);
            if (got32s[ai].ctx != null) _ = mlx.mlx_array_free(got32s[ai]);
        };
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        _ = mlx.mlx_vector_array_append_value(ev, ref32);

        for (nax_arms, 0..) |nax, ai| {
            qwen4_qsa_gather.qsa_nax_override = nax;
            const old = (try gatherQsa256(s, q, view.kArr(), view.vArr(), scale, blocks, ratio)) orelse return error.GatherDeclined;
            defer _ = mlx.mlx_array_free(old);
            try std.testing.expectEqual(nax, qwen4_qsa_gather.qsa_gather_used_nax);
            const got = (try gatherQsa256Packed(s, q, view, scale, blocks, ratio)) orelse return error.PackedGatherDeclined;
            defer _ = mlx.mlx_array_free(got);
            try std.testing.expectEqual(nax, qwen4_qsa_gather.qsa_gather_used_nax);
            old32s[ai] = try H.toF32(s, old);
            got32s[ai] = try H.toF32(s, got);
            _ = mlx.mlx_vector_array_append_value(ev, old32s[ai]);
            _ = mlx.mlx_vector_array_append_value(ev, got32s[ai]);
        }
        try mlx.check(mlx.mlx_eval(ev));

        for (nax_arms, 0..) |nax, ai| {
            const om = try H.metrics(old32s[ai], ref32);
            const gm = try H.metrics(got32s[ai], ref32);
            errdefer std.debug.print("[qsa-packed-gather] nax={} S={d} kv={d} kb={d} bits={d}: max diff {d:.6} (dense rebuild {d:.6}) cos {d:.7} (bar {d:.6})\n", .{ nax, c.s, c.kv, c.kb, c.bits, gm.max_diff, om.max_diff, gm.cosine, gm.ref_bar });
            try std.testing.expect(gm.cosine > 0.99999);
            try std.testing.expect(gm.max_diff <= gm.ref_bar);
            try std.testing.expect(gm.max_diff <= 1.5 * om.max_diff + 1.0e-6);
        }
    }
}

test "qsa packed gather: serves while each packed row is staged at most 4 times (the measured crossover)" {
    // kb 512 blocks of 4: every query row stages 2048 selected keys.
    try std.testing.expect(qsaPackedGatherServes(64, 32768, 512, 4));
    try std.testing.expect(qsaPackedGatherServes(256, 131072, 512, 4));
    try std.testing.expect(!qsaPackedGatherServes(128, 32768, 512, 4));
    try std.testing.expect(!qsaPackedGatherServes(64, 8192, 512, 4));
    try std.testing.expect(!qsaPackedGatherServes(8192, 65536, 512, 4));
    // Above QSA_DENSE_REBUILD_MAX_KV, packed gather always serves so prefill never dequantizes long KV dense.
    try std.testing.expect(qsaPackedGatherServes(4096, 131_072, 512, 4));
    try std.testing.expect(qsaPackedGatherServes(4096, 1_048_576, 512, 4));
}

test "qsaBatchedAttn: allocation failure after views does not deinit uninitialized DenseKVView entries" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const prev_b = qwen4_qsa_gather.qsaBatchedGatherOverridePtr().*;
    defer qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = prev_b;
    qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = true;

    // Simulate reused non-zero heap memory for `views` (alloc 1) and OOM on `blks` (alloc 2).
    const PoisonFailAlloc = struct {
        backing: std.mem.Allocator,
        count: usize = 0,
        fn alloc(ctx_ptr: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            self.count += 1;
            if (self.count == 2) return null;
            const ptr = self.backing.rawAlloc(len, alignment, ret_addr) orelse return null;
            @memset(ptr[0..len], 0x01);
            return ptr;
        }
        fn resize(ctx_ptr: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            return self.backing.rawResize(memory, alignment, new_len, ret_addr);
        }
        fn remap(ctx_ptr: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            return self.backing.rawRemap(memory, alignment, new_len, ret_addr);
        }
        fn free(ctx_ptr: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            self.backing.rawFree(memory, alignment, ret_addr);
        }
        const vtable: std.mem.Allocator.VTable = .{ .alloc = alloc, .resize = resize, .remap = remap, .free = free };
    };
    var pf: PoisonFailAlloc = .{ .backing = testing.allocator };

    var xfm_bytes: [@sizeOf(Trunk)]u8 align(@alignOf(Trunk)) = @splat(0);
    const xfm: *Trunk = @ptrCast(&xfm_bytes);
    xfm.s = s;
    xfm.config.indexer_compress_ratio = 4;
    xfm.allocator = .{ .ptr = &pf, .vtable = &PoisonFailAlloc.vtable };
    var q4_bytes: [@sizeOf(@import("qwen4_exp.zig").Qwen4State)]u8 align(@alignOf(@import("qwen4_exp.zig").Qwen4State)) = @splat(0);
    qwen4_state.of(xfm).model = @ptrCast(&q4_bytes);
    var cache_bytes: [@sizeOf(KVCache)]u8 align(@alignOf(KVCache)) = @splat(0);
    const cache: *KVCache = @ptrCast(&cache_bytes);
    var off: usize = 0;
    var ctx: ForwardCtx = .{ .cache = cache, .moe_seq_offset = &off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var slot: ForwardCtx = .{ .cache = cache, .moe_seq_offset = &off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var dummy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dummy);
    try mlx.check(mlx.mlx_zeros(&dummy, &[_]c_int{1}, 1, .int32, s));
    qwen4_state.ctxOf(&slot).qsa_blocks = dummy;
    const slots = [_]*ForwardCtx{&slot};

    try expectError(error.OutOfMemory, qwen4_qsa.qsaBatchedAttn(xfm, &ctx, &slots, dummy, 0, 1, 1.0));
}

test "VerifyRollback: restoring after a verify ring swap preserves qsa_key_buf contents for qsaResliceToKeep" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    var xfm = testTrunk("qwen4_exp");
    xfm.allocator = testing.allocator;
    xfm.s = s;
    xfm.config.num_hidden_layers = 1;
    xfm.config.indexer_compress_ratio = 32;
    xfm.config.indexer_head_dim = 8;
    xfm.config.indexer_n_heads = 2;

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    var entries = [_]SSMCacheEntry{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false }};
    defer qwen4_qsa_state.ssmFreeQsaState(&entries[0]);
    entries[0].qsa_ratio = 32;
    qsaAccel(&entries[0]).reserve_rows = 512;
    qsaAccel(&entries[0]).end_rows = 512;

    // Pre-allocate fixed QSA ring buffers (primary + alt) as a Cooler load does.
    {
        const w = core.widePhase();
        defer w.end();
        try qwen4_store.ensureQsaLayerFixed(&entries[0], 1, 8, 2, 32, 512, &xfm.config, true, s);
    }
    try testing.expect(qsaAccelConst(&entries[0]).key_buf.array.ctx != null);
    try testing.expect(qsaAccelConst(&entries[0]).key_alt.array.ctx != null);

    // Seed 256 distinct raw key rows: row r filled with f32(r + 1).
    const hd: usize = 8;
    const n_init: usize = @intCast(QSA_RING_ROWS);
    const init_vals = try testing.allocator.alloc(f32, n_init * hd);
    defer testing.allocator.free(init_vals);
    for (0..n_init) |r| {
        const v: f32 = @floatFromInt(r + 1);
        for (0..hd) |c| init_vals[r * hd + c] = v;
    }
    const k_init_f32 = try mlx.newData(init_vals.ptr, &[_]c_int{ 1, @intCast(n_init), @intCast(hd) }, .float32);
    defer _ = mlx.mlx_array_free(k_init_f32);
    var k_init = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_init);
    try mlx.check(mlx.mlx_astype(&k_init, k_init_f32, .bfloat16, s));

    // Seed 8 pooled blocks matching the 256 rows so `VerifyRollback` takes the `reslice_buf` fast path.
    const n_blks: usize = n_init / 32;
    var p_vals: [n_blks * hd]f32 = undefined;
    for (0..n_blks) |b| {
        const v: f32 = @floatFromInt(b + 10);
        for (0..hd) |c| p_vals[b * hd + c] = v;
    }
    const p_init_f32 = try mlx.newData(&p_vals, &[_]c_int{ 1, @intCast(n_blks), @intCast(hd) }, .float32);
    defer _ = mlx.mlx_array_free(p_init_f32);
    var p_init = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(p_init);
    try mlx.check(mlx.mlx_astype(&p_init, p_init_f32, .bfloat16, s));

    {
        const w = core.widePhase();
        defer w.end();
        try qsaAppendKeys(&xfm, &entries[0], k_init, 0);
        try qsaAppendPooled(&xfm, &entries[0], p_init, 0);
        entries[0].qsa_hist_rows = @intCast(n_init);
    }

    var off: usize = n_init;
    var ctx: ForwardCtx = .{
        .cache = &cache,
        .moe_seq_offset = &off,
        .ssm_entries = &entries,
        .capture_hidden = null,
        .vision_embeddings = null,
    };

    // Capture rollback snapshot (holds a view into qsa_key_buf, making it non-sole).
    var rb = try Trunk.VerifyRollback.capture(&xfm, &ctx);
    defer rb.deinit();

    // Simulate verify appending 4 rows (triggers ring shift + swap to qsa_key_alt).
    const n_ver: usize = 4;
    var ver_vals: [n_ver * hd]f32 = undefined;
    for (0..n_ver) |r| {
        const v: f32 = @floatFromInt(1000 + r);
        for (0..hd) |c| ver_vals[r * hd + c] = v;
    }
    const k_ver_f32 = try mlx.newData(&ver_vals, &[_]c_int{ 1, @intCast(n_ver), @intCast(hd) }, .float32);
    defer _ = mlx.mlx_array_free(k_ver_f32);
    var k_ver = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_ver);
    try mlx.check(mlx.mlx_astype(&k_ver, k_ver_f32, .bfloat16, s));

    {
        const w = core.widePhase();
        defer w.end();
        try qsaAppendKeys(&xfm, &entries[0], k_ver, @intCast(n_init));
        entries[0].qsa_hist_rows = @intCast(n_init + n_ver);
    }

    // Roll back verify completely (0 accepted).
    rb.restore();
    try testing.expectEqual(@as(c_int, @intCast(n_blks)), qwen4_qsa_state.qsaAccelConst(&entries[0]).pooled_blocks);
    try testing.expect(entries[0].qsa_pooled.ctx != null);

    // Downstream qsaResliceToKeep slices entry.qsa_key_buf: must still hold rows [1..256], NOT shifted [5..256, 1000..1003].
    {
        const w = core.widePhase();
        defer w.end();
        try testing.expect(try qwen4_qsa_state.qsaResliceToKeep(&entries[0], @intCast(n_init), s));
    }
    var out_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_f32);
    try mlx.check(mlx.mlx_astype(&out_f32, entries[0].aux_state, .float32, s));
    try mlx.check(mlx.mlx_array_eval(out_f32));
    const got = mlx.mlx_array_data_float32(out_f32).?[0 .. n_init * hd];
    try testing.expectApproxEqAbs(@as(f32, 1.0), got[0], 0.01);
    try testing.expectApproxEqAbs(@as(f32, @floatFromInt(n_init)), got[(n_init - 1) * hd], 0.01);

    // `ssmFreeQsaState` must also release `qsa_key_alt` and `qsa_pooled_alt` (no VRAM leak on teardown).
    qwen4_qsa_state.ssmFreeQsaState(&entries[0]);
    try testing.expect(qsaAccelConst(&entries[0]).key_buf.array.ctx == null);
    try testing.expect(qsaAccelConst(&entries[0]).key_alt.array.ctx == null);
    try testing.expect(qsaAccelConst(&entries[0]).pooled_buf.array.ctx == null);
    try testing.expect(qsaAccelConst(&entries[0]).pooled_alt.array.ctx == null);
}

test "R2L-02: VerifyRollback.capture and restore preserve QsaEntryAccel.loop_extra extra_kv and extra_ssm" {
    const s = mlx.gpuStream();
    const a = testing.allocator;

    var xfm = testTrunk("qwen4_exp");
    xfm.allocator = a;
    xfm.s = s;
    xfm.config.num_hidden_layers = 2;
    xfm.config.indexer_compress_ratio = 4;
    xfm.config.indexer_head_dim = 8;
    xfm.config.indexer_n_heads = 2;

    var cache = try KVCache.init(a, 2);
    defer cache.deinit();
    cache.entries[0].initialized = true;
    cache.entries[0].offset = 16;
    cache.step = 16;

    var entries = [_]SSMCacheEntry{
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_hist_rows = 16 },
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true },
    };
    defer for (&entries) |*e| {
        if (e.conv_state.ctx != null) _ = mlx.mlx_array_free(e.conv_state);
        if (e.ssm_state.ctx != null) _ = mlx.mlx_array_free(e.ssm_state);
        qwen4_qsa_state.ssmFreeQsaState(e);
    };

    // Layer 0 (QSA): attach loop_extra (T=2 -> 1 extra pass) with extra_kv at offset=16 and extra_ssm at qsa_hist_rows=16.
    const le_qsa = try qwen4_qsa_state.ensureLoopLayerExtra(&entries[0], a, 1, .dense);
    le_qsa.extra_kv.?.entries[0].initialized = true;
    le_qsa.extra_kv.?.entries[0].offset = 16;
    le_qsa.extra_kv.?.step = 16;
    le_qsa.extra_ssm[0].qsa_ratio = 4;
    le_qsa.extra_ssm[0].qsa_hist_rows = 16;
    le_qsa.extra_ssm[0].qsa_pooled = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&le_qsa.extra_ssm[0].qsa_pooled, &[_]c_int{ 1, 4, 8 }, 3, .bfloat16, s));

    // Layer 1 (GDN): attach loop_extra (T=2 -> 1 extra pass) with initialized GDN extra_ssm.
    const le_gdn = try qwen4_qsa_state.ensureLoopLayerExtra(&entries[1], a, 1, null);
    le_gdn.extra_ssm[0].initialized = true;
    le_gdn.extra_ssm[0].conv_state = mlx.mlx_array_new();
    le_gdn.extra_ssm[0].ssm_state = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&le_gdn.extra_ssm[0].conv_state, &[_]c_int{ 1, 2, 4 }, 3, .bfloat16, s));
    try mlx.check(mlx.mlx_ones(&le_gdn.extra_ssm[0].ssm_state, &[_]c_int{ 1, 2, 4, 4 }, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(le_gdn.extra_ssm[0].conv_state));
    try mlx.check(mlx.mlx_array_eval(le_gdn.extra_ssm[0].ssm_state));

    var off: usize = 16;
    var ctx: ForwardCtx = .{
        .cache = &cache,
        .moe_seq_offset = &off,
        .ssm_entries = &entries,
        .capture_hidden = null,
        .vision_embeddings = null,
    };

    // 1. Capture + deinit without restore (commit path) must not leak.
    {
        var rb_commit = try Trunk.VerifyRollback.capture(&xfm, &ctx);
        rb_commit.deinit();
    }

    // 2. Capture, advance both pass-0 and loop_extra, then restore.
    var rb = try Trunk.VerifyRollback.capture(&xfm, &ctx);
    defer rb.deinit();

    cache.entries[0].offset = 20;
    cache.step = 20;
    entries[0].qsa_hist_rows = 20;
    off = 20;
    le_qsa.extra_kv.?.entries[0].offset = 20;
    le_qsa.extra_kv.?.step = 20;
    le_qsa.extra_ssm[0].qsa_hist_rows = 20;
    _ = mlx.mlx_array_free(le_qsa.extra_ssm[0].qsa_pooled);
    le_qsa.extra_ssm[0].qsa_pooled = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&le_qsa.extra_ssm[0].qsa_pooled, &[_]c_int{ 1, 5, 8 }, 3, .bfloat16, s));

    _ = mlx.mlx_array_free(le_gdn.extra_ssm[0].conv_state);
    le_gdn.extra_ssm[0].conv_state = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&le_gdn.extra_ssm[0].conv_state, &[_]c_int{ 1, 2, 4 }, 3, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(le_gdn.extra_ssm[0].conv_state));

    rb.restore();
    try testing.expectEqual(@as(usize, 16), cache.entries[0].offset);
    try testing.expectEqual(@as(c_int, 16), entries[0].qsa_hist_rows);
    try testing.expectEqual(@as(usize, 16), le_qsa.extra_kv.?.entries[0].offset);
    try testing.expectEqual(@as(usize, 16), le_qsa.extra_kv.?.step);
    try testing.expectEqual(@as(c_int, 16), le_qsa.extra_ssm[0].qsa_hist_rows);
    try testing.expectEqual(@as(c_int, 4), mlx.getShape(le_qsa.extra_ssm[0].qsa_pooled)[1]);
    try testing.expect(le_gdn.extra_ssm[0].conv_state.ctx != null);
    try testing.expect(le_gdn.extra_ssm[0].ssm_state.ctx != null);
    var sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_sum(&sum, le_gdn.extra_ssm[0].conv_state, false, s));
    try mlx.check(mlx.mlx_array_eval(sum));
    var sum_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum_f32);
    try mlx.check(mlx.mlx_astype(&sum_f32, sum, .float32, s));
    try mlx.check(mlx.mlx_array_eval(sum_f32));
    var val: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&val, sum_f32));
    try testing.expectApproxEqAbs(@as(f32, 8.0), val, 1e-3);
}

test "qwen4AttnWith: Cooler batched unpadded per-slot SDPA matches solo across ragged KV lengths (S=1 and S>1)" {
    try mlx.requireGpu();
    const qwen4_attn = @import("qwen4_attn.zig");

    const N: usize = 3;
    const hidden: c_int = 64;
    const hq: c_int = 8;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const init_kvs = [N]c_int{ 7, 13, 5 };

    {
        const s = mlx.engine.stream();
        const scope = mlx.engine.enter(s);
        defer scope.end();

        var prng = std.Random.DefaultPrng.init(0x1668_A77A);
        const rnd = prng.random();

        var dummy_cache = try KVCache.init(testing.allocator, 0);
        defer dummy_cache.deinit();
        var xfm = std.mem.zeroInit(Trunk, .{
            .s = s,
            .allocator = testing.allocator,
            .cache = dummy_cache,
            .config = .{ .model_type = "qwen4_exp" },
        });
        defer xfm.clearQkAngleCache();
        xfm.config.num_hidden_layers = 1;
        xfm.config.hidden_size = @intCast(hidden);
        xfm.config.num_attention_heads = @intCast(hq);
        xfm.config.num_key_value_heads = @intCast(hkv);
        xfm.config.head_dim = @intCast(hd);
        xfm.config.query_pre_attn_scalar = @intCast(hd);
        xfm.config.partial_rotary_factor = 0.25;
        xfm.config.rope_theta = 10000.0;
        xfm.config.rms_norm_eps = 1e-6;
        xfm.config.attn_output_gate = true;
        var q4_bytes: [@sizeOf(qwen4_exp.Qwen4State)]u8 align(@alignOf(qwen4_exp.Qwen4State)) = @splat(0);
        qwen4_state.of(&xfm).model = @ptrCast(&q4_bytes);

        const q_w = try testRandWeightBf16(rnd, &[_]c_int{ hidden, hq * hd * 2 }, s);
        defer _ = mlx.mlx_array_free(q_w);
        const k_w = try testRandWeightBf16(rnd, &[_]c_int{ hidden, hkv * hd }, s);
        defer _ = mlx.mlx_array_free(k_w);
        const v_w = try testRandWeightBf16(rnd, &[_]c_int{ hidden, hkv * hd }, s);
        defer _ = mlx.mlx_array_free(v_w);
        const o_w = try testRandWeightBf16(rnd, &[_]c_int{ hq * hd, hidden }, s);
        defer _ = mlx.mlx_array_free(o_w);
        const q_norm = try testRandUniformBf16(rnd, &[_]c_int{hd}, 0.5, 1.5, s);
        defer _ = mlx.mlx_array_free(q_norm);
        const k_norm = try testRandUniformBf16(rnd, &[_]c_int{hd}, 0.5, 1.5, s);
        defer _ = mlx.mlx_array_free(k_norm);

        const none: mlx.mlx_array = .{ .ctx = null };
        const fa = FullAttnWeights{
            .q_w = q_w,
            .q_s = none,
            .q_b = none,
            .k_w = k_w,
            .k_s = none,
            .k_b = none,
            .v_w = v_w,
            .v_s = none,
            .v_b = none,
            .o_w = o_w,
            .o_s = none,
            .o_b = none,
            .q = .{ .dense = q_w },
            .k = .{ .dense = k_w },
            .v = .{ .dense = v_w },
            .o = .{ .dense = o_w },
            .q_norm = q_norm,
            .k_norm = k_norm,
        };

        var solo_caches: [N]KVCache = undefined;
        var bat_caches: [N]KVCache = undefined;
        var solo_entries: [N]SSMCacheEntry = undefined;
        var bat_entries: [N]SSMCacheEntry = undefined;
        var solo_offs: [N]usize = undefined;
        var bat_offs: [N]usize = undefined;
        for (0..N) |i| {
            solo_caches[i] = try KVCache.init(testing.allocator, 1);
            solo_caches[i].bound(64);
            bat_caches[i] = try KVCache.init(testing.allocator, 1);
            bat_caches[i].bound(64);
            solo_entries[i] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
            bat_entries[i] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
            const k0 = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, init_kvs[i], hd }, s);
            defer _ = mlx.mlx_array_free(k0);
            const v0 = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, init_kvs[i], hd }, s);
            defer _ = mlx.mlx_array_free(v0);
            var sv = try solo_caches[i].update(0, k0, v0, s, 64);
            sv.deinit();
            var bv = try bat_caches[i].update(0, k0, v0, s, 64);
            bv.deinit();
            solo_offs[i] = @intCast(init_kvs[i]);
            bat_offs[i] = @intCast(init_kvs[i]);
        }
        defer for (0..N) |i| {
            solo_caches[i].deinit();
            bat_caches[i].deinit();
            ssmFreeQsaState(&solo_entries[i]);
            ssmFreeQsaState(&bat_entries[i]);
        };

        // Cover both decode width (S=1) and multi-row causal width (S=3).
        for ([_]c_int{ 1, 3 }) |seq_len| {
            var x_slots: [N]mlx.mlx_array = @splat(.{ .ctx = null });
            defer for (x_slots) |a| {
                if (a.ctx != null) _ = mlx.mlx_array_free(a);
            };
            var solo_outs: [N]mlx.mlx_array = @splat(.{ .ctx = null });
            defer for (solo_outs) |a| {
                if (a.ctx != null) _ = mlx.mlx_array_free(a);
            };
            var slot_ctxs: [N]ForwardCtx = undefined;
            var slot_ptrs: [N]*ForwardCtx = undefined;
            var off_buf: [N]i32 = undefined;
            for (0..N) |i| {
                x_slots[i] = try attn256RandBf16(rnd, &[_]c_int{ 1, seq_len, hidden }, s);
                var sctx: ForwardCtx = .{
                    .cache = &solo_caches[i],
                    .moe_seq_offset = &solo_offs[i],
                    .ssm_entries = null,
                    .capture_hidden = null,
                    .vision_embeddings = null,
                };
                solo_outs[i] = try qwen4_attn.qwen4AttnWith(&xfm, &sctx, x_slots[i], &fa, &solo_entries[i], 0, @intCast(solo_offs[i]), 0, 1, seq_len, seq_len > 1);
                solo_offs[i] += @intCast(seq_len);

                slot_ctxs[i] = .{
                    .cache = &bat_caches[i],
                    .moe_seq_offset = &bat_offs[i],
                    .ssm_entries = null,
                    .capture_hidden = null,
                    .vision_embeddings = null,
                };
                slot_ptrs[i] = &slot_ctxs[i];
                off_buf[i] = @intCast(bat_offs[i]);
            }

            const x_bat = try Trunk.concatAxis0(s, &x_slots);
            defer _ = mlx.mlx_array_free(x_bat);
            const off_shape = [_]c_int{@intCast(N)};
            const rope_offs = try mlx.newData(&off_buf, &off_shape, .int32);
            defer _ = mlx.mlx_array_free(rope_offs);
            var scratch_off: usize = bat_offs[0];
            var bctx: ForwardCtx = .{
                .cache = &bat_caches[0],
                .moe_seq_offset = &scratch_off,
                .ssm_entries = null,
                .capture_hidden = null,
                .vision_embeddings = null,
                .batch_slots = &slot_ptrs,
                .batch_rope_offsets = rope_offs,
            };

            const bat_out = try qwen4_attn.qwen4AttnWith(&xfm, &bctx, x_bat, &fa, &bat_entries[0], 0, 0, 0, @intCast(N), seq_len, seq_len > 1);
            defer _ = mlx.mlx_array_free(bat_out);
            for (0..N) |i| {
                bat_offs[i] += @intCast(seq_len);
                try testing.expect(qwen4_state.ctxOfConst(&slot_ctxs[i]).qsa_mask.ctx == null);
                try testing.expect(qwen4_state.ctxOfConst(&slot_ctxs[i]).qsa_blocks.ctx == null);
            }
            try testing.expect(qwen4_state.ctxOfConst(&bctx).qsa_mask.ctx == null);
            try testing.expect(qwen4_state.ctxOfConst(&bctx).qsa_blocks.ctx == null);

            const want = try Trunk.concatAxis0(s, &solo_outs);
            defer _ = mlx.mlx_array_free(want);
            try testing.expect((try attn256MaxDiff(bat_out, want, s)) <= 2e-2);
        }
    }
}

test "issue #1053: ensureQsaLayerFixed detaches shared key_buf/key_alt and qsaInstallRing/capBufAppend refuse held buffers inside active arena" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    var xfm = testTrunk("qwen4_exp");
    xfm.allocator = testing.allocator;
    xfm.s = s;
    xfm.config.num_hidden_layers = 1;
    xfm.config.indexer_compress_ratio = 4;
    xfm.config.indexer_head_dim = 8;
    xfm.config.indexer_n_heads = 2;

    var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4 };
    defer qwen4_qsa_state.ssmFreeQsaState(&entry);
    qwen4_qsa_state.reserveQsaHistory((&entry)[0..1], .{ .reserve = 64, .end = 64 });

    {
        const w = core.widePhase();
        defer w.end();
        try qwen4_store.ensureQsaLayerFixed(&entry, 1, 8, 2, 4, 64, &xfm.config, true, s);
    }
    const acc = qwen4_qsa_state.qsaAccel(&entry);
    const key_ptr0 = mlx.engine.storePointer(acc.key_buf.array);
    const alt_ptr0 = mlx.engine.storePointer(acc.key_alt.array);

    // Pin external views on BOTH key_buf and key_alt (simulating hot-cache snapshot + verify capture).
    var ext_key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ext_key);
    try mlx.check(mlx.mlx_array_set(&ext_key, acc.key_buf.array));
    var ext_alt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ext_alt);
    try mlx.check(mlx.mlx_array_set(&ext_alt, acc.key_alt.array));

    // 1. Inside an active arena WITHOUT detaching first, qsaInstallRing and capBufAppend MUST refuse
    //    with FixedBlocksHeld without mutating key_buf or escaping any arena store.
    {
        try core.beginWide();
        errdefer core.abortWide();
        {
            var k_chunk = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_chunk);
            try mlx.check(mlx.mlx_ones(&k_chunk, &[_]c_int{ 1, 4, 8 }, 3, .bfloat16, s));
            try expectError(error.FixedBlocksHeld, qwen4_qsa_state.qsaInstallRing(&xfm, &entry, k_chunk, s, false));
            _ = core.takeRefusal();
            try expectError(error.FixedBlocksHeld, qwen4_qsa_state.capBufAppend(s, &acc.key_buf, &entry.aux_state, &acc.key_rows, k_chunk, 1, .{ .reserve = 256, .end = 256 }, 1));
            _ = core.takeRefusal();
        }
        try core.endWide();
    }
    try testing.expectEqual(key_ptr0, mlx.engine.storePointer(acc.key_buf.array));
    try testing.expectEqual(alt_ptr0, mlx.engine.storePointer(acc.key_alt.array));

    // 2. ensureQsaLayerFixed detaches non-sole key_buf AND key_alt upfront under widePhase().
    {
        const w = core.widePhase();
        defer w.end();
        try qwen4_store.ensureQsaLayerFixed(&entry, 1, 8, 2, 4, 64, &xfm.config, true, s);
    }
    try testing.expect(mlx.engine.storePointer(acc.key_buf.array) != key_ptr0);
    try testing.expect(mlx.engine.storePointer(acc.key_alt.array) != alt_ptr0);
    try testing.expect(try mlx.engine.soleWithView(acc.key_buf.array, entry.aux_state));
    try testing.expect(try mlx.engine.sole(acc.key_alt.array));

    // 3. Subsequent qsaInstallRing inside an active arena succeeds strictly in-place with 0 escapes.
    {
        try core.beginWide();
        errdefer core.abortWide();
        {
            var k_chunk = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_chunk);
            try mlx.check(mlx.mlx_ones(&k_chunk, &[_]c_int{ 1, 4, 8 }, 3, .bfloat16, s));
            try qwen4_qsa_state.qsaInstallRing(&xfm, &entry, k_chunk, s, false);
        }
        try core.endWide();
    }
    try testing.expectEqual(@as(c_int, 4), acc.key_rows);
    var probe = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(probe);
    try mlx.check(mlx.mlx_add(&probe, entry.aux_state, entry.aux_state, s));
    try mlx.check(mlx.mlx_array_eval(probe));
}

test "issue #1053: rollbackQsaAux fallback refuses inside active narrow arena without escaping" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4, .qsa_hist_rows = 8 };
    defer qwen4_qsa_state.ssmFreeQsaState(&entry);
    {
        const w = core.widePhase();
        defer w.end();
        entry.aux_state = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&entry.aux_state, &[_]c_int{ 1, 8, 8 }, 3, .bfloat16, s));
        entry.qsa_pooled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&entry.qsa_pooled, &[_]c_int{ 1, 2, 8 }, 3, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(entry.aux_state));
        try mlx.check(mlx.mlx_array_eval(entry.qsa_pooled));
    }
    // Deliberately leave `acc.key_buf` missing / `acc.key_rows == 0` so `qsaResliceToKeep` returns false
    // and `rollbackQsaAux` reaches its fallback path.
    const aux_ptr0 = mlx.engine.storePointer(entry.aux_state);
    const pooled_ptr0 = mlx.engine.storePointer(entry.qsa_pooled);

    {
        const ssm_cache = @import("../ssm_cache.zig");
        try core.beginNarrow();
        errdefer core.abortNarrow();
        try expectError(
            error.FixedBlocksHeld,
            ssm_cache.ssmRollbackFromCaptureWith(&entry, 1, 4, s, &qwen4_qsa_state.ssm_hooks),
        );
        _ = core.takeRefusal();
        try core.endNarrow();
    }
    // Original persistent buffers remain untouched and bindable (never poisoned with escaped arena stores).
    try testing.expectEqual(aux_ptr0, mlx.engine.storePointer(entry.aux_state));
    try testing.expectEqual(pooled_ptr0, mlx.engine.storePointer(entry.qsa_pooled));
    var sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, entry.aux_state, entry.aux_state, s));
    try mlx.check(mlx.mlx_array_eval(sum));
}

test "splithunt3: qwen4 QSA gather & NAX kernels must guard zero sum_score (1.0f / sum_score -> NaN on finite BF16 overflow)" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    // Finite BF16 Q=+1e20, K=-1e20 (both valid normal BF16 < 3.39e38), V=1.0:
    // dot(Q, K) = -256e40 overflows f32 to -Inf -> max_score stays -3e38/-FLT_MAX -> exp2(-Inf - max_score) = 0 ->
    // sum_score = 0.0f -> unguarded `1.0f / sum_score = +Inf` -> `O * inv = 0 * +Inf = NaN`!
    const hq: c_int = 8;
    const hkv: c_int = 1;
    const hd: c_int = 256;
    const qL: c_int = 16;
    const kL: c_int = 64;
    const kb: c_int = 4;
    const ratio: c_int = 4;
    const scale: f32 = 1.0 / 16.0;

    const q_f32 = try testing.allocator.alloc(f32, @as(usize, hq * qL * hd));
    defer testing.allocator.free(q_f32);
    @memset(q_f32, 1.0e20);
    const k_f32 = try testing.allocator.alloc(f32, @as(usize, hkv * kL * hd));
    defer testing.allocator.free(k_f32);
    @memset(k_f32, -1.0e20);
    const v_f32 = try testing.allocator.alloc(f32, @as(usize, hkv * kL * hd));
    defer testing.allocator.free(v_f32);
    @memset(v_f32, 1.0);
    var blk_i32: [@as(usize, qL * kb)]i32 = undefined;
    for (0..@as(usize, qL)) |qi| {
        for (0..@as(usize, kb)) |bi| blk_i32[qi * @as(usize, kb) + bi] = @intCast(bi);
    }

    const q_shape = [_]c_int{ 1, hq, qL, hd };
    const kv_shape = [_]c_int{ 1, hkv, kL, hd };
    const blk_shape = [_]c_int{ 1, qL, kb };
    const q_raw = mlx.mlx_array_new_data(q_f32.ptr, &q_shape, 4, .float32);
    defer _ = mlx.mlx_array_free(q_raw);
    const k_raw = mlx.mlx_array_new_data(k_f32.ptr, &kv_shape, 4, .float32);
    defer _ = mlx.mlx_array_free(k_raw);
    const v_raw = mlx.mlx_array_new_data(v_f32.ptr, &kv_shape, 4, .float32);
    defer _ = mlx.mlx_array_free(v_raw);

    var q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q);
    var k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k);
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_astype(&q, q_raw, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&k, k_raw, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&v, v_raw, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(q));
    try mlx.check(mlx.mlx_array_eval(k));
    try mlx.check(mlx.mlx_array_eval(v));
    const blocks = mlx.mlx_array_new_data(&blk_i32, &blk_shape, 3, .int32);
    defer _ = mlx.mlx_array_free(blocks);
    try mlx.check(mlx.mlx_array_eval(blocks));

    // Exercise both NAX (qsa_nax.metal:664 `1.0f / sum_s[i]`) and SIMD (qwen4_qsa_gather.zig:330/820 `1.0f / sum_score`).
    for ([_]bool{ true, false }) |want_nax| {
        qwen4_qsa_gather.qsa_nax_override = want_nax;
        defer qwen4_qsa_gather.qsa_nax_override = null;
        qwen4_qsa_gather.qsaGatherOverridePtr().* = true;
        defer qwen4_qsa_gather.qsaGatherOverridePtr().* = null;
        qwen4_qsa_gather.qsa_gather_min_kv_override = 1;
        defer qwen4_qsa_gather.qsa_gather_min_kv_override = null;

        const out = (try qwen4_qsa_gather.gatherQsa256(s, q, k, v, scale, blocks, ratio)) orelse return error.GatherDeclined;
        defer _ = mlx.mlx_array_free(out);
        var out_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out_f32);
        try mlx.check(mlx.mlx_astype(&out_f32, out, .float32, s));
        try mlx.check(mlx.mlx_array_eval(out_f32));
        const data = mlx.mlx_array_data_float32(out_f32).?[0..mlx.mlx_array_size(out_f32)];
        for (data) |val| try testing.expect(std.math.isFinite(val));
    }
}

test "DenseKVView.Storage: exhaustive borrowed, owned_dense, and deferred_affine teardown (CPU)" {
    const Tracker = struct {
        freed: [16]usize = @splat(0),
        count: usize = 0,

        fn record(self: *@This(), arr: mlx.mlx_array) void {
            self.freed[self.count] = @intFromPtr(arr.ctx);
            self.count += 1;
        }
    };
    const fake = struct {
        fn arr(tag: usize) mlx.mlx_array {
            return .{ .ctx = @ptrFromInt(tag) };
        }
    }.arr;

    // 1. borrowed -> 0 frees, idempotent.
    {
        var tr = Tracker{};
        var v = DenseKVView.borrowed(fake(0x1100), fake(0x1200));
        try testing.expect(!v.hasQuantTriple() and !v.isDeferred());
        v.deinitWith(&tr, Tracker.record);
        v.deinitWith(&tr, Tracker.record);
        try testing.expectEqual(@as(usize, 0), tr.count);
    }

    // 2. owned_dense -> 2 frees once, transitions to empty borrowed.
    {
        var tr = Tracker{};
        var v = DenseKVView.ownedDense(fake(0x2100), fake(0x2200));
        v.deinitWith(&tr, Tracker.record);
        v.deinitWith(&tr, Tracker.record);
        try testing.expectEqual(@as(usize, 2), tr.count);
        try testing.expectEqualSlices(usize, &.{ 0x2100, 0x2200 }, tr.freed[0..2]);
        try testing.expect(v.storage == .borrowed and v.kArr().ctx == null);
    }

    // 3. deferred_affine (owned dense + owned 6-tensor affine triples) -> all 8 handles freed once.
    {
        var tr = Tracker{};
        var v = DenseKVView{
            .storage = .{ .deferred_affine = .{
                .triples = .{
                    .k_q = fake(0x3100),
                    .k_scales = fake(0x3200),
                    .k_biases = fake(0x3300),
                    .v_q = fake(0x3400),
                    .v_scales = fake(0x3500),
                    .v_biases = fake(0x3600),
                    .owns_handles = true,
                },
                .dense = .{ .k = fake(0x3700), .v = fake(0x3800) },
                .owns_dense = true,
            } },
            .scheme = .affine,
            .bits = 8,
            .group_size = 64,
        };
        try testing.expect(v.hasQuantTriple() and !v.isDeferred());
        v.deinitWith(&tr, Tracker.record);
        v.deinitWith(&tr, Tracker.record);
        try testing.expectEqual(@as(usize, 8), tr.count);
        try testing.expectEqualSlices(usize, &.{ 0x3700, 0x3800, 0x3100, 0x3200, 0x3300, 0x3400, 0x3500, 0x3600 }, tr.freed[0..8]);
        try testing.expect(v.storage == .borrowed);
    }

    // 4. deferred_affine (deferred sym_i8 with borrowed triples) -> 0 frees, idempotent.
    {
        var tr = Tracker{};
        var v = DenseKVView{
            .storage = .{ .deferred_affine = .{
                .triples = .{
                    .k_q = fake(0x4100),
                    .k_scales = fake(0x4200),
                    .v_q = fake(0x4300),
                    .v_scales = fake(0x4400),
                    .owns_handles = false,
                },
                .dense = null,
            } },
            .scheme = .sym_i8,
            .bits = 8,
            .group_size = 16,
        };
        try testing.expect(v.hasQuantTriple() and v.isDeferred());
        v.deinitWith(&tr, Tracker.record);
        v.deinitWith(&tr, Tracker.record);
        try testing.expectEqual(@as(usize, 0), tr.count);
        try testing.expect(v.storage == .borrowed);
    }
}
