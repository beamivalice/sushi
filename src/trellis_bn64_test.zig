const std = @import("std");
const exl3 = @import("sushi_trellis");
const metallib_common = @import("tensor/metallib_trellis_common.zig");

test "exl3 bm64 Class.d PAIR1 prefetch preserves NAX fragment order" {
    const t = std.testing;
    try t.expectEqual(exl3.policy.MoeI8Schedule.bm16_bn128, exl3.policy.moeI8ScheduleFor(17, 384, 8, true, .d));
    try t.expectEqual(exl3.policy.MoeI8Schedule.bm16_bn128, exl3.policy.moeI8ScheduleFor(768, 384, 8, true, .d));
    try t.expectEqual(exl3.policy.MoeI8Schedule.bm64_bn64_4sg, exl3.policy.moeI8ScheduleFor(769, 384, 8, true, .d));
    try t.expectEqual(exl3.policy.MoeI8Schedule.bm64_bn32, exl3.policy.moeI8ScheduleFor(769, 384, 8, false, .d));
    try t.expectEqual(exl3.policy.MoeI8Schedule.bm16_bn128, exl3.policy.moeI8ScheduleFor(128, 384, 8, false, .d));
    try t.expectEqual([2]usize{ 1024, 1025 }, exl3.policy.moeI8CutoverWarmRowsFor(4096, 384, 6, .d));
    try t.expectEqual([2]usize{ 819, 820 }, exl3.policy.moeI8CutoverWarmRowsFor(4096, 512, 10, .d));
    try t.expectEqual([2]usize{ 0, 0 }, exl3.policy.moeI8CutoverWarmRowsFor(4096, 384, 6, .c));

    const raw = exl3.rate_groups_kernels.MOE_GEMM_I8_BN64_SOURCE;
    const gen = exl3.kernels_source_f16;
    for ([_][]const u8{ exl3.moe_i8_bn64.RESIDENT_4SG_SOURCE, gen.foldResidentGemm(raw, true) }) |src| {
        try t.expect(std.mem.indexOf(u8, src, "threadgroup uint bT_tg[2][4][4][4][32]") != null);
        const prefetch = std.mem.indexOf(u8, src, "bT_tg[nxt]") orelse return error.MissingPrefetch;
        const active = std.mem.indexOf(u8, src, "if (active)") orelse return error.MissingCompute;
        try t.expect(prefetch < active);
        try t.expectEqual(3, std.mem.count(u8, src, "threadgroup_barrier("));
        try t.expect(std.mem.indexOf(u8, src, "(KB & 1u) != 0u && run_end < end") != null);
        inline for (.{ "t0.x", "t0.y", "t1.x", "t1.y" }, 0..) |word, i| {
            const store = std.fmt.comptimePrint("[sub][sg][{d}][lane] = {s}", .{ i, word });
            try t.expectEqual(2, std.mem.count(u8, src, store));
            inline for (0..4) |sg| {
                const load = std.fmt.comptimePrint("bp[{d}] = bT_tg[buf][sub][{d}][{d}][lane]", .{ sg % 2 * 4 + i, sg, i });
                try t.expect(std.mem.indexOf(u8, src, load) != null);
            }
        }
    }
}

test "exl3 PAIR1 single-rate and mixed-rate metallib headers keep vector half2 sum" {
    const t = std.testing;
    const fc_hdr = try metallib_common.buildCodecHeader(t.allocator, .{ .fc_nhw = true });
    defer t.allocator.free(fc_hdr);
    const mixed_hdr = try metallib_common.buildCodecHeader(t.allocator, .{ .mixed_rate = true });
    defer t.allocator.free(mixed_hdr);
    try t.expect(std.mem.indexOf(u8, fc_hdr, "return h.xz + h.yw;") != null);
    try t.expect(std.mem.indexOf(u8, mixed_hdr, "return h.xz + h.yw;") != null);
    const jit_hdr = comptime exl3.kernel_source.codebookHelpers(.pair1, .w16);
    try t.expect(std.mem.indexOf(u8, jit_hdr, "return h.xz + h.yw;") != null);
    const g2 = try exl3.kernels_source_fused.pairPreparedGroupedTextAlloc(t.allocator, 2);
    defer t.allocator.free(g2);
    const g2_lr = try exl3.kernels_source_fused.pairPreparedGroupedTextForAlloc(t.allocator, 2, true);
    defer t.allocator.free(g2_lr);
    const d2 = try exl3.kernels_source_fused.downPreparedGroupedTextAlloc(t.allocator, 2);
    defer t.allocator.free(d2);
    for ([_][]const u8{
        exl3.kernels_source_fused.PAIR_GEMV_PREPARED_SOURCE,
        exl3.kernels_source_fused.DOWN_PREPARED_SOURCE,
        g2,
        g2_lr,
        d2,
    }) |source| {
        try t.expect(std.mem.indexOf(u8, source, "const float2 sum = fma(x, w, float2(") != null);
    }
}
