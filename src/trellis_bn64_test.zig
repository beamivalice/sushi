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

fn fnPtrInfo(comptime PtrT: type) std.builtin.Type.Fn {
    const unwrapped = switch (@typeInfo(PtrT)) {
        .optional => |o| o.child,
        else => PtrT,
    };
    return @typeInfo(@typeInfo(unwrapped).pointer.child).@"fn";
}

test "S2-1b: FillWaitHook and StagedReadyAbiFn use callconv(.c) C-ABI signatures" {
    const t = std.testing;
    const cells = @import("expert_io_tp_cells.zig");
    const tp_call = @import("expert_io_tp_call.zig");
    const err_name = @import("err_name.zig");

    const has_ready_fn = comptime fnPtrInfo(@FieldType(cells.FillWaitHook, "has_ready"));
    try t.expectEqual(std.builtin.CallingConvention.c, has_ready_fn.attrs.@"callconv");
    try t.expectEqual(@as(usize, 2), has_ready_fn.param_types.len);
    try t.expectEqual(bool, has_ready_fn.return_type.?);

    const yield_tick_fn = comptime fnPtrInfo(@FieldType(cells.FillWaitHook, "yield_tick"));
    try t.expectEqual(std.builtin.CallingConvention.c, yield_tick_fn.attrs.@"callconv");
    try t.expectEqual(@as(usize, 3), yield_tick_fn.param_types.len);
    try t.expectEqual(bool, yield_tick_fn.return_type.?);

    const overshoot_fn = comptime fnPtrInfo(@FieldType(cells.FillWaitHook, "note_overshoot"));
    try t.expectEqual(std.builtin.CallingConvention.c, overshoot_fn.attrs.@"callconv");
    try t.expectEqual(@as(usize, 2), overshoot_fn.param_types.len);
    try t.expectEqual(void, overshoot_fn.return_type.?);

    const staged_fn = comptime fnPtrInfo(tp_call.StagedReadyAbiFn);
    try t.expectEqual(std.builtin.CallingConvention.c, staged_fn.attrs.@"callconv");
    try t.expectEqual(@as(usize, 2), staged_fn.param_types.len);
    try t.expectEqual(err_name.CResult, staged_fn.return_type.?);
}

test "S2-1c: PackCatalogView.shardSizeFn uses callconv(.c) C-ABI signature" {
    const t = std.testing;
    const pm = @import("pipeline_manifest.zig");
    const shard_fn = comptime fnPtrInfo(@FieldType(pm.PackCatalogView, "shardSizeFn"));
    try t.expectEqual(std.builtin.CallingConvention.c, shard_fn.attrs.@"callconv");
    try t.expectEqual(@as(usize, 4), shard_fn.param_types.len);
    try t.expectEqual(bool, shard_fn.return_type.?);

    const Dummy = struct {
        fn sizeFn(_: *const anyopaque, ptr: [*]const u8, len: usize, out: *u64) callconv(.c) bool {
            if (std.mem.eql(u8, ptr[0..len], "hit.safetensors")) {
                out.* = 4096;
                return true;
            }
            return false;
        }
    };
    var dummy: u8 = 0;
    const view: pm.PackCatalogView = .{
        .ctx = &dummy,
        .dir_path = "/tmp",
        .index_raw = null,
        .shardSizeFn = &Dummy.sizeFn,
    };
    try t.expectEqual(@as(?u64, 4096), view.shardSize("hit.safetensors"));
    try t.expectEqual(@as(?u64, null), view.shardSize("miss.safetensors"));
}

test "S3-3: engram_store_types.PrefetchVTable callbacks all use callconv(.c)" {
    const t = std.testing;
    const est = @import("engram_store_types.zig");
    inline for (@typeInfo(est.PrefetchVTable).@"struct".field_types) |ft| {
        const finfo = comptime fnPtrInfo(ft);
        try t.expectEqual(std.builtin.CallingConvention.c, finfo.attrs.@"callconv");
    }
}

test "S4-6: Trellis LoraDownFn and FillStages callbacks use callconv(.c) and extern CabiResult" {
    const t = std.testing;
    const down_fn = comptime fnPtrInfo(exl3.rate_groups.LoraDownFn);
    try t.expectEqual(std.builtin.CallingConvention.c, down_fn.attrs.@"callconv");
    try t.expectEqual(@as(usize, 4), down_fn.param_types.len);
    try t.expectEqual(std.builtin.Type.ContainerLayout.@"extern", @typeInfo(down_fn.return_type.?).@"struct".layout);

    const scales_fn = comptime fnPtrInfo(@FieldType(exl3.rate_groups.FillStages, "scales"));
    try t.expectEqual(std.builtin.CallingConvention.c, scales_fn.attrs.@"callconv");
    try t.expectEqual(@as(usize, 2), scales_fn.param_types.len);
    try t.expectEqual(std.builtin.Type.ContainerLayout.@"extern", @typeInfo(scales_fn.return_type.?).@"struct".layout);

    const group_fn = comptime fnPtrInfo(@FieldType(exl3.rate_groups.FillStages, "group"));
    try t.expectEqual(std.builtin.CallingConvention.c, group_fn.attrs.@"callconv");
    try t.expectEqual(@as(usize, 2), group_fn.param_types.len);
    try t.expectEqual(std.builtin.Type.ContainerLayout.@"extern", @typeInfo(group_fn.return_type.?).@"struct".layout);

    try t.expectEqual(exl3.rate_groups.CabiResult, exl3.rate_groups.CallbackResult(void));
    const CabiRes = exl3.rate_groups.CabiResult;
    try CabiRes.success().unwrap();
    try @import("test_expect.zig").expectError(error.OutOfMemory, CabiRes.fail(error.OutOfMemory).unwrap());
    const err_name = @import("err_name.zig");
    err_name.clearLast();
    defer err_name.clearLast();
    const unmapped = CabiRes.fail(error.S46UnmappedTrellisCallbackError).unwrap();
    try @import("test_expect.zig").expectError(error.EngineFailed, unmapped);
    try t.expectEqualStrings("S46UnmappedTrellisCallbackError", err_name.last());
}

test "S4-7: bento/codecs/quantize.zig gates test overrides with build_options.test_seams, not builtin.is_test" {
    const t = std.testing;
    const src = @embedFile("bento/codecs/quantize.zig");
    const svh_idx = std.mem.indexOf(u8, src, "pub fn svhRefitEnabled() bool") orelse return error.TestUnexpectedResult;
    const gsc_idx = std.mem.indexOf(u8, src, "pub fn gScaleV2Enabled() bool") orelse return error.TestUnexpectedResult;
    const svh_body = src[svh_idx..@min(src.len, svh_idx + 200)];
    const gsc_body = src[gsc_idx..@min(src.len, gsc_idx + 200)];
    try t.expect(std.mem.indexOf(u8, svh_body, "builtin.is_test") == null);
    try t.expect(std.mem.indexOf(u8, svh_body, "build_options.test_seams") != null);
    try t.expect(std.mem.indexOf(u8, gsc_body, "builtin.is_test") == null);
    try t.expect(std.mem.indexOf(u8, gsc_body, "build_options.test_seams") != null);
}
