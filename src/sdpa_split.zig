//! Pure MLX-free chunk planner for hd-256 causal verify SDPA splitting.
//!
//! MLX's and Cooler's `sdpa_vector` kernels serve `q_len <= 8` (`vector_rows`) AND `q_len * gqa <= 32`.
//! Any causal verify block (`q_len <= 9`) exceeding either wall falls back to the unfused op chain
//! (`attentionChain`) unless split into vector-sized row chunks over prefix key slices `k[0..k_end]`.
const std = @import("std");
const testing = std.testing;

/// Max query rows MLX/Cooler `sdpa_vector` accepts in a single dispatch.
pub const VECTOR_MAX_ROWS: c_int = 8;
/// Max `q_len * gqa` MLX/Cooler `sdpa_vector` accepts in a single dispatch.
pub const VECTOR_MAX_Q_GQA: c_int = 32;
/// Widest speculative verify block served by the causal split (`mtp.MAX_DEPTH + 1 = 9`).
pub const SPLIT_MAX_Q_LEN: c_int = 9;

pub const Chunk = struct {
    r0: c_int,
    r1: c_int,
    k_end: c_int,
    causal: bool,
};

pub const Plan = struct {
    group: c_int,
    chunks: [SPLIT_MAX_Q_LEN]Chunk = undefined,
    len: usize = 0,

    pub fn slice(self: *const Plan) []const Chunk {
        return self.chunks[0..self.len];
    }
};

/// Returns the vector-kernel row group size `min(8, floor(32 / gqa))` when an hd-256 causal
/// verify block (`2 <= q_len <= 9`) exceeds `sdpa_vector`'s envelope and would otherwise fall
/// back to unfused attention, or `null` when a single vector dispatch already serves (`q_len <= group`),
/// when `gqa > 32` (even a 1-row chunk cannot use `sdpa_vector`), or outside the split envelope.
pub fn causalSplitGroup(batch: c_int, hq: c_int, hkv: c_int, q_len: c_int, k_len: c_int, head_dim: c_int) ?c_int {
    if (batch != 1 or head_dim != 256) return null;
    if (hq <= 0 or hkv <= 0 or @rem(hq, hkv) != 0) return null;
    if (q_len < 2 or q_len > SPLIT_MAX_Q_LEN or k_len < q_len) return null;
    const gqa: c_int = @divExact(hq, hkv);
    if (gqa > VECTOR_MAX_Q_GQA) return null;
    const group: c_int = @min(VECTOR_MAX_ROWS, @divTrunc(VECTOR_MAX_Q_GQA, gqa));
    if (q_len <= group) return null;
    return group;
}

/// Builds the exact chunk schedule for an hd-256 causal verify block, or `null` when no split applies.
/// Every chunk `[r0, r1)` uses keys `[0, k_end)` where `k_end = k_len - (q_len - r1)`, preserving
/// exact bottom-right causal visibility for every query row while keeping every chunk inside
/// `sdpa_vector`'s `(c_len <= 8, c_len * gqa <= 32)` envelope. Single-row chunks need no causal mask.
pub fn planCausalSplit(batch: c_int, hq: c_int, hkv: c_int, q_len: c_int, k_len: c_int, head_dim: c_int) ?Plan {
    const group = causalSplitGroup(batch, hq, hkv, q_len, k_len, head_dim) orelse return null;
    var plan: Plan = .{ .group = group };
    var r0: c_int = 0;
    while (r0 < q_len) : (r0 += group) {
        const r1: c_int = @min(r0 + group, q_len);
        const k_end: c_int = k_len - (q_len - r1);
        plan.chunks[plan.len] = .{
            .r0 = r0,
            .r1 = r1,
            .k_end = k_end,
            .causal = (r1 - r0) > 1,
        };
        plan.len += 1;
    }
    return plan;
}

test "sdpa_split: GQA=8 splits qL=5..9 into <=4-row sdpa_vector chunks and declines qL<=4" {
    // GQA=8 (16/2, hd=256): vector serves qL=1..4 (4*8=32 <= 32); qL=5..9 must split with group=4.
    for ([_]c_int{ 1, 2, 3, 4 }) |qL| {
        try testing.expectEqual(@as(?c_int, null), causalSplitGroup(1, 16, 2, qL, 512, 256));
    }
    try testing.expectEqual(@as(?c_int, null), causalSplitGroup(1, 16, 2, 10, 512, 256));

    const kL: c_int = 512;
    const expected_counts = [_]usize{ 2, 2, 2, 2, 3 }; // qL = 5, 6, 7, 8, 9
    for (expected_counts, 0..) |want_n, idx| {
        const qL: c_int = @intCast(5 + idx);
        const plan = planCausalSplit(1, 16, 2, qL, kL, 256) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(c_int, 4), plan.group);
        try testing.expectEqual(want_n, plan.slice().len);
        var covered: c_int = 0;
        for (plan.slice()) |ch| {
            const cL = ch.r1 - ch.r0;
            try testing.expectEqual(covered, ch.r0);
            try testing.expect(cL >= 1 and cL <= VECTOR_MAX_ROWS);
            try testing.expect(cL * 8 <= VECTOR_MAX_Q_GQA);
            try testing.expectEqual(cL > 1, ch.causal);
            // Every row j in chunk [r0, r1) sees exact causal prefix [0 .. (kL - qL) + r0 + j].
            var j: c_int = 0;
            while (j < cL) : (j += 1) {
                const chunk_vis = (ch.k_end - cL) + j;
                const full_vis = (kL - qL) + (ch.r0 + j);
                try testing.expectEqual(full_vis, chunk_vis);
            }
            covered = ch.r1;
        }
        try testing.expectEqual(qL, covered);
        try testing.expectEqual(kL, plan.slice()[plan.len - 1].k_end);
    }

    // Spot-check qL=5 -> (0..4, k_end=511, causal) + (4..5, k_end=512, non-causal)
    const p5 = planCausalSplit(1, 16, 2, 5, 512, 256).?;
    try testing.expectEqual(Chunk{ .r0 = 0, .r1 = 4, .k_end = 511, .causal = true }, p5.chunks[0]);
    try testing.expectEqual(Chunk{ .r0 = 4, .r1 = 5, .k_end = 512, .causal = false }, p5.chunks[1]);

    // Spot-check qL=9 -> 4 + 4 + 1
    const p9 = planCausalSplit(1, 16, 2, 9, 512, 256).?;
    try testing.expectEqual(Chunk{ .r0 = 0, .r1 = 4, .k_end = 507, .causal = true }, p9.chunks[0]);
    try testing.expectEqual(Chunk{ .r0 = 4, .r1 = 8, .k_end = 511, .causal = true }, p9.chunks[1]);
    try testing.expectEqual(Chunk{ .r0 = 8, .r1 = 9, .k_end = 512, .causal = false }, p9.chunks[2]);

    // Zero-prefix boundary (kL == qL): GQA=8 qL=5, kL=5 -> (0..4, k_end=4, causal) + (4..5, k_end=5, non-causal).
    const p5_zero = planCausalSplit(1, 16, 2, 5, 5, 256).?;
    try testing.expectEqual(@as(usize, 2), p5_zero.len);
    try testing.expectEqual(Chunk{ .r0 = 0, .r1 = 4, .k_end = 4, .causal = true }, p5_zero.chunks[0]);
    try testing.expectEqual(Chunk{ .r0 = 4, .r1 = 5, .k_end = 5, .causal = false }, p5_zero.chunks[1]);

    // Max-chunk capacity boundary: GQA=32, qL=9, kL=9 -> exactly 9 single-row non-causal chunks (fills [SPLIT_MAX_Q_LEN]).
    const p32_9 = planCausalSplit(1, 32, 1, 9, 9, 256).?;
    try testing.expectEqual(@as(c_int, 1), p32_9.group);
    try testing.expectEqual(@as(usize, SPLIT_MAX_Q_LEN), p32_9.len);
    for (p32_9.slice(), 0..) |ch, i| {
        const row: c_int = @intCast(i);
        try testing.expectEqual(Chunk{ .r0 = row, .r1 = row + 1, .k_end = row + 1, .causal = false }, ch);
    }
}

test "sdpa_split: GQA=6 preserves 5-row split, GQA<=4 splits only at qL=9, and invalid/out-of-envelope shapes decline" {
    // GQA=6 (24/4): vector serves 1..5 (5*6=30 <= 32), qL=6..9 split into 5 + (1..4).
    try testing.expectEqual(@as(?c_int, null), causalSplitGroup(1, 24, 4, 5, 193, 256));
    const p6 = planCausalSplit(1, 24, 4, 6, 193, 256).?;
    try testing.expectEqual(@as(c_int, 5), p6.group);
    try testing.expectEqual(@as(usize, 2), p6.len);
    try testing.expectEqual(Chunk{ .r0 = 0, .r1 = 5, .k_end = 192, .causal = true }, p6.chunks[0]);
    try testing.expectEqual(Chunk{ .r0 = 5, .r1 = 6, .k_end = 193, .causal = false }, p6.chunks[1]);

    // GQA=4 (16/4) and GQA=3 (6/2): vector serves 1..8, only qL=9 exceeds vector_rows=8.
    try testing.expectEqual(@as(?c_int, null), causalSplitGroup(1, 16, 4, 8, 193, 256));
    const p4_9 = planCausalSplit(1, 16, 4, 9, 193, 256).?;
    try testing.expectEqual(@as(c_int, 8), p4_9.group);
    try testing.expectEqual(@as(usize, 2), p4_9.len);
    try testing.expectEqual(Chunk{ .r0 = 0, .r1 = 8, .k_end = 192, .causal = true }, p4_9.chunks[0]);
    try testing.expectEqual(Chunk{ .r0 = 8, .r1 = 9, .k_end = 193, .causal = false }, p4_9.chunks[1]);

    // GQA=16 (32/2): group=2; GQA=32 (32/1): group=1; GQA=64 (>32): declined (even 1 row exceeds vector wall).
    try testing.expectEqual(@as(?c_int, 2), causalSplitGroup(1, 32, 2, 3, 64, 256));
    try testing.expectEqual(@as(?c_int, 1), causalSplitGroup(1, 32, 1, 2, 64, 256));
    try testing.expectEqual(@as(?c_int, null), causalSplitGroup(1, 64, 1, 2, 64, 256));

    // Envelope rejections: batch != 1, hd != 256, k < q, non-divisible heads, zero heads.
    try testing.expectEqual(@as(?c_int, null), causalSplitGroup(2, 16, 2, 5, 64, 256));
    try testing.expectEqual(@as(?c_int, null), causalSplitGroup(1, 16, 2, 5, 64, 128));
    try testing.expectEqual(@as(?c_int, null), causalSplitGroup(1, 16, 2, 7, 5, 256));
    try testing.expectEqual(@as(?c_int, null), causalSplitGroup(1, 15, 2, 5, 64, 256));
    try testing.expectEqual(@as(?c_int, null), causalSplitGroup(1, 16, 0, 5, 64, 256));
}
