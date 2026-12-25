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

test "V4-03: layer_weights loads 5-D pair_major trellis_pm ungrouped and grouped on non-Cooler and Cooler streams" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const lw = @import("layer_weights.zig");
    const mlx = @import("tensor.zig");
    const model_mod = @import("model.zig");
    const model_weights = @import("model_weights.zig");
    const expectError = @import("test_expect.zig").expectError;

    const putHost = struct {
        fn put(weights: *model_weights.Weights, name: []const u8, data: []const u16, shape: []const c_int, dt: mlx.mlx_dtype) !void {
            const arr = mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), dt);
            errdefer _ = mlx.mlx_array_free(arr);
            const key = try weights.allocator.dupe(u8, name);
            errdefer weights.allocator.free(key);
            try weights.map.put(key, arr);
        }
    }.put;

    // 1. Ungrouped 5-D pair_major trellis_pm: [E=2, OT/2=4, IT=8, 2, n=48]
    {
        var cfg: model_mod.ModelConfig = .{
            .hidden_size = 128,
            .moe_intermediate_size = 128,
            .num_experts = 2,
            .num_experts_per_tok = 1,
            .expert_layout = .trellis_k4,
            .expert_quant_rate = .{ .n = 48 },
            .expert_tile_order = .pair_major,
        };
        var w = model_weights.Weights.init(alloc);
        defer w.deinit();

        const pm_shape = [_]c_int{ 2, 4, 8, 2, 48 };
        const pm_data = try alloc.alloc(u16, 2 * 4 * 8 * 2 * 48);
        defer alloc.free(pm_data);
        for (pm_data, 0..) |*v, i| v.* = @truncate(i +% 7);

        const scale_shape = [_]c_int{ 2, 128 };
        const scale_data = try alloc.alloc(u16, 2 * 128);
        defer alloc.free(scale_data);
        @memset(scale_data, 0x3c00);

        try putHost(&w, "model.layers.0.mlp.gate.weight", scale_data, &scale_shape, .bfloat16);
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| {
            var kb: [128]u8 = undefined;
            try putHost(&w, try std.fmt.bufPrint(&kb, "model.layers.0.mlp.switch_mlp.{s}.trellis_pm", .{proj}), pm_data, &pm_shape, .uint16);
            try putHost(&w, try std.fmt.bufPrint(&kb, "model.layers.0.mlp.switch_mlp.{s}.suh", .{proj}), scale_data, &scale_shape, .float16);
            try putHost(&w, try std.fmt.bufPrint(&kb, "model.layers.0.mlp.switch_mlp.{s}.svh", .{proj}), scale_data, &scale_shape, .float16);
        }

        var idx = try lw.TrellisLayerIndex.build(alloc, &w, "model");
        defer idx.deinit();
        var buf: [256]u8 = undefined;
        var bank = try lw.loadSwitchMlpBankIndexed(&w, &buf, "model", 0, true, &cfg, .{ .ctx = null }, &idx);
        defer if (bank.ragged) |*rb| rb.deinit();
        try testing.expect(bank.ragged == null);
        try testing.expectEqualSlices(c_int, &pm_shape, mlx.getShape(bank.gate_w));
        try testing.expectEqualSlices(c_int, &pm_shape, mlx.getShape(bank.up_w));
        try testing.expectEqualSlices(c_int, &pm_shape, mlx.getShape(bank.down_w));

        // Tile-order mismatch (pair_major tensors under .pack config) must be refused.
        var pack_cfg = cfg;
        pack_cfg.expert_tile_order = .pack;
        try expectError(error.TrellisGeometry, lw.loadSwitchMlpBankIndexed(&w, &buf, "model", 0, true, &pack_cfg, .{ .ctx = null }, &idx));
    }

    // 1b. Tile-order mismatch (.pack tensors under .pair_major config) must also be refused.
    {
        var cfg: model_mod.ModelConfig = .{
            .hidden_size = 128,
            .moe_intermediate_size = 128,
            .num_experts = 2,
            .num_experts_per_tok = 1,
            .expert_layout = .trellis_k4,
            .expert_quant_rate = .{ .n = 48 },
            .expert_tile_order = .pair_major,
        };
        var w = model_weights.Weights.init(alloc);
        defer w.deinit();

        const pack_shape = [_]c_int{ 2, 8, 8, 48 };
        const pack_data = try alloc.alloc(u16, 2 * 8 * 8 * 48);
        defer alloc.free(pack_data);
        @memset(pack_data, 0);
        const scale_shape = [_]c_int{ 2, 128 };
        const scale_data = try alloc.alloc(u16, 2 * 128);
        defer alloc.free(scale_data);
        @memset(scale_data, 0x3c00);

        try putHost(&w, "model.layers.0.mlp.gate.weight", scale_data, &scale_shape, .bfloat16);
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| {
            var kb: [128]u8 = undefined;
            try putHost(&w, try std.fmt.bufPrint(&kb, "model.layers.0.mlp.switch_mlp.{s}.trellis", .{proj}), pack_data, &pack_shape, .uint16);
            try putHost(&w, try std.fmt.bufPrint(&kb, "model.layers.0.mlp.switch_mlp.{s}.suh", .{proj}), scale_data, &scale_shape, .float16);
            try putHost(&w, try std.fmt.bufPrint(&kb, "model.layers.0.mlp.switch_mlp.{s}.svh", .{proj}), scale_data, &scale_shape, .float16);
        }

        var idx = try lw.TrellisLayerIndex.build(alloc, &w, "model");
        defer idx.deinit();
        var buf: [256]u8 = undefined;
        try expectError(error.TrellisGeometry, lw.loadSwitchMlpBankIndexed(&w, &buf, "model", 0, true, &cfg, .{ .ctx = null }, &idx));
    }

    // 2. Grouped 5-D pair_major g0.trellis_pm + g1.trellis_pm via loadSwitchMlpBankIndexed (Cooler raggedOwned)
    {
        const st = mlx.engine.stream();
        defer _ = mlx.mlx_stream_free(st);
        var cfg: model_mod.ModelConfig = .{
            .hidden_size = 256,
            .moe_intermediate_size = 128,
            .num_experts = 3,
            .num_experts_per_tok = 1,
            .expert_layout = .trellis_k4,
            .expert_quant_rate = .{ .n = 64 },
            .expert_tile_order = .pair_major,
        };
        var w = model_weights.Weights.init(alloc);
        defer w.deinit();

        const router_data = try alloc.alloc(u16, 3 * 256);
        defer alloc.free(router_data);
        @memset(router_data, 0);
        try putHost(&w, "model.layers.0.mlp.gate.weight", router_data, &.{ 3, 256 }, .bfloat16);

        const group_e = [_]usize{ 1, 2 };
        const group_rates = [_][3]usize{ .{ 32, 48, 64 }, .{ 48, 64, 32 } };
        for (0..2) |g| {
            const e = group_e[g];
            const projs = [_]struct { name: []const u8, in_d: usize, out_d: usize }{
                .{ .name = "gate_proj", .in_d = 256, .out_d = 128 },
                .{ .name = "up_proj", .in_d = 256, .out_d = 128 },
                .{ .name = "down_proj", .in_d = 128, .out_d = 256 },
            };
            for (projs, 0..) |pr, pi| {
                const n = group_rates[g][pi];
                const it = pr.in_d / 16;
                const ot = pr.out_d / 16;
                const t_data = try alloc.alloc(u16, e * (ot / 2) * it * 2 * n);
                defer alloc.free(t_data);
                @memset(t_data, @intCast(g * 10 + pi + 1));
                const s_in = try alloc.alloc(u16, e * pr.in_d);
                defer alloc.free(s_in);
                @memset(s_in, 0x3c00);
                const s_out = try alloc.alloc(u16, e * pr.out_d);
                defer alloc.free(s_out);
                @memset(s_out, 0x3c00);

                const t_shape = [_]c_int{ @intCast(e), @intCast(ot / 2), @intCast(it), 2, @intCast(n) };
                const in_shape = [_]c_int{ @intCast(e), @intCast(pr.in_d) };
                const out_shape = [_]c_int{ @intCast(e), @intCast(pr.out_d) };
                var kb: [128]u8 = undefined;
                try putHost(&w, try std.fmt.bufPrint(&kb, "model.layers.0.mlp.switch_mlp.{s}.g{d}.trellis_pm", .{ pr.name, g }), t_data, &t_shape, .uint16);
                try putHost(&w, try std.fmt.bufPrint(&kb, "model.layers.0.mlp.switch_mlp.{s}.g{d}.suh", .{ pr.name, g }), s_in, &in_shape, .float16);
                try putHost(&w, try std.fmt.bufPrint(&kb, "model.layers.0.mlp.switch_mlp.{s}.g{d}.svh", .{ pr.name, g }), s_out, &out_shape, .float16);
            }
        }

        var idx = try lw.TrellisLayerIndex.build(alloc, &w, "model");
        defer idx.deinit();
        var buf: [256]u8 = undefined;
        var bank = try lw.loadSwitchMlpBankIndexed(&w, &buf, "model", 0, true, &cfg, st, &idx);
        defer bank.ragged.?.deinit();

        const rb = bank.ragged.?;
        try testing.expect(rb.tile_major);
        try testing.expectEqual(@as(usize, 2), rb.count);
        try testing.expectEqual(@as(u32, 3), rb.experts);
        try testing.expectEqual(@as(c_int, 256), rb.hidden);
        try testing.expectEqual(@as(c_int, 128), rb.inter);
        try testing.expectEqual([3]u32{ 32, 48, 64 }, rb.rates[0]);
        try testing.expectEqual([3]u32{ 48, 64, 32 }, rb.rates[1]);
        // Canonical 4-D [E, IT, OT, n] views match Cooler raggedOwned & prefill GEMM contracts.
        try testing.expectEqualSlices(c_int, &.{ 1, 16, 8, 32 }, mlx.getShape(rb.views[0].gate.trellis));
        try testing.expectEqualSlices(c_int, &.{ 2, 16, 8, 64 }, mlx.getShape(rb.views[1].up.trellis));
        try testing.expectEqualSlices(c_int, &.{ 2, 8, 16, 32 }, mlx.getShape(rb.views[1].down.trellis));
        try mlx.check(mlx.mlx_array_eval(rb.views[1].down.trellis));
        try testing.expectEqual(@as(u16, 13), mlx.mlx_array_data_uint16(rb.views[1].down.trellis).?[0]);
    }

    // 3. Direct Ragged.init succeeds on valid 2-group 5-D pair_major banks and rejects mixed/malformed shapes.
    {
        const st = mlx.engine.stream();
        defer _ = mlx.mlx_stream_free(st);

        // Positive 2-group 5-D pair_major Ragged.init path under dry recording (host-safe, no GPU required).
        {
            const api = @import("tensor/api.zig");
            const plan = @import("tensor/plan/plan_api.zig");
            var rec = plan.Recorder.begin(alloc);
            defer rec.deinit();
            var drv: plan.Driver = .{ .gpa = alloc };
            defer drv.deinit();
            try api.core_mod.beginRecording(.{ .dry = .{ .driver = &drv, .fill = .zeros } }, &rec);
            defer api.core_mod.endRecording() catch unreachable;

            const g0_g = try api.zeros(&.{ 1, 4, 16, 2, 32 }, .uint16);
            defer api.free(g0_g);
            const g0_u = try api.zeros(&.{ 1, 4, 16, 2, 48 }, .uint16);
            defer api.free(g0_u);
            const g0_d = try api.zeros(&.{ 1, 8, 8, 2, 64 }, .uint16);
            defer api.free(g0_d);
            const g1_g = try api.zeros(&.{ 2, 4, 16, 2, 48 }, .uint16);
            defer api.free(g1_g);
            const g1_u = try api.zeros(&.{ 2, 4, 16, 2, 64 }, .uint16);
            defer api.free(g1_u);
            const g1_d = try api.zeros(&.{ 2, 8, 8, 2, 32 }, .uint16);
            defer api.free(g1_d);
            const s1_h = try api.zeros(&.{ 1, 256 }, .float16);
            defer api.free(s1_h);
            const s1_i = try api.zeros(&.{ 1, 128 }, .float16);
            defer api.free(s1_i);
            const s2_h = try api.zeros(&.{ 2, 256 }, .float16);
            defer api.free(s2_h);
            const s2_i = try api.zeros(&.{ 2, 128 }, .float16);
            defer api.free(s2_i);

            const bank0: exl3.Bank = .{
                .gate = .{ .trellis = g0_g, .suh = s1_h, .svh = s1_i },
                .up = .{ .trellis = g0_u, .suh = s1_h, .svh = s1_i },
                .down = .{ .trellis = g0_d, .suh = s1_i, .svh = s1_h },
            };
            const bank1: exl3.Bank = .{
                .gate = .{ .trellis = g1_g, .suh = s2_h, .svh = s2_i },
                .up = .{ .trellis = g1_u, .suh = s2_h, .svh = s2_i },
                .down = .{ .trellis = g1_d, .suh = s2_i, .svh = s2_h },
            };
            var rb = try exl3.Ragged.init(st, &.{ bank0, bank1 });
            defer rb.deinit();
            try testing.expect(rb.tile_major);
            try testing.expectEqual(@as(usize, 2), rb.count);
            try testing.expectEqual(@as(u32, 3), rb.experts);
            try testing.expectEqual(@as(c_int, 256), rb.hidden);
            try testing.expectEqual(@as(c_int, 128), rb.inter);
            try testing.expectEqual([3]u32{ 32, 48, 64 }, rb.rates[0]);
            try testing.expectEqual([3]u32{ 48, 64, 32 }, rb.rates[1]);
            try testing.expectEqualSlices(c_int, &.{ 1, 16, 8, 32 }, mlx.getShape(rb.views[0].gate.trellis));
            try testing.expectEqualSlices(c_int, &.{ 2, 8, 16, 32 }, mlx.getShape(rb.views[1].down.trellis));
        }

        const t5_data = try alloc.alloc(u16, 1 * 4 * 8 * 2 * 32);
        defer alloc.free(t5_data);
        @memset(t5_data, 0);
        const t4_data = try alloc.alloc(u16, 1 * 8 * 8 * 32);
        defer alloc.free(t4_data);
        @memset(t4_data, 0);
        const sc_data = try alloc.alloc(u16, 1 * 128);
        defer alloc.free(sc_data);
        @memset(sc_data, 0x3c00);

        const t5 = mlx.mlx_array_new_data(t5_data.ptr, &[_]c_int{ 1, 4, 8, 2, 32 }, 5, .uint16);
        defer _ = mlx.mlx_array_free(t5);
        const t5_bad = mlx.mlx_array_new_data(t5_data.ptr, &[_]c_int{ 1, 2, 8, 4, 32 }, 5, .uint16);
        defer _ = mlx.mlx_array_free(t5_bad);
        const t4 = mlx.mlx_array_new_data(t4_data.ptr, &[_]c_int{ 1, 8, 8, 32 }, 4, .uint16);
        defer _ = mlx.mlx_array_free(t4);
        const sc = mlx.mlx_array_new_data(sc_data.ptr, &[_]c_int{ 1, 128 }, 2, .float16);
        defer _ = mlx.mlx_array_free(sc);

        const p5: exl3.Proj = .{ .trellis = t5, .suh = sc, .svh = sc };
        const p5_bad: exl3.Proj = .{ .trellis = t5_bad, .suh = sc, .svh = sc };
        const p4: exl3.Proj = .{ .trellis = t4, .suh = sc, .svh = sc };
        const b5: exl3.Bank = .{ .gate = p5, .up = p5, .down = p5 };
        const b4: exl3.Bank = .{ .gate = p4, .up = p4, .down = p4 };
        const b_bad: exl3.Bank = .{ .gate = p5_bad, .up = p5_bad, .down = p5_bad };

        try expectError(error.BadTrellisShape, exl3.Ragged.init(st, &.{ b5, b4 }));
        try expectError(error.BadTrellisShape, exl3.Ragged.init(st, &.{b_bad}));

        // Bad rate (n=33, odd) and mismatched down projection shape on 5-D pair_major bank.
        const t5_odd_data = try alloc.alloc(u16, 1 * 4 * 8 * 2 * 33);
        defer alloc.free(t5_odd_data);
        @memset(t5_odd_data, 0);
        const t5_odd = mlx.mlx_array_new_data(t5_odd_data.ptr, &[_]c_int{ 1, 4, 8, 2, 33 }, 5, .uint16);
        defer _ = mlx.mlx_array_free(t5_odd);
        const p5_odd: exl3.Proj = .{ .trellis = t5_odd, .suh = sc, .svh = sc };
        try expectError(error.BadTrellisShape, exl3.Ragged.init(st, &.{.{ .gate = p5_odd, .up = p5, .down = p5 }}));

        const t5_wide_data = try alloc.alloc(u16, 1 * 8 * 8 * 2 * 32);
        defer alloc.free(t5_wide_data);
        @memset(t5_wide_data, 0);
        const t5_wide = mlx.mlx_array_new_data(t5_wide_data.ptr, &[_]c_int{ 1, 8, 8, 2, 32 }, 5, .uint16);
        defer _ = mlx.mlx_array_free(t5_wide);
        const p5_wide: exl3.Proj = .{ .trellis = t5_wide, .suh = sc, .svh = sc };
        try expectError(error.BadTrellisShape, exl3.Ragged.init(st, &.{.{ .gate = p5, .up = p5, .down = p5_wide }}));
    }
}

test "V4-09: shardStampAgrees rejects out-of-table rates for pair1 w16 and std1 w15" {
    const t = std.testing;
    const expectError = @import("test_expect.zig").expectError;
    const parseSpec = struct {
        fn run(allocator: std.mem.Allocator, raw: []const u8) !exl3.Spec {
            const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
            defer parsed.deinit();
            return exl3.parseExpertQuant(parsed.value.object);
        }
    }.run;

    const pair1_spec = try parseSpec(t.allocator,
        \\{"expert_quant":{"format":"stq","codebook":"pair1","window":16,"k":3,"codebook_table":"pair1-w16-v1","codebook_digest":"c089b4eb"}}
    );
    try exl3.shardStampAgrees(pair1_spec, "1.5", "pair1", "16");
    try exl3.shardStampAgrees(pair1_spec, "3", "pair1", "16");
    try expectError(error.TrellisShardStampMismatch, exl3.shardStampAgrees(pair1_spec, "1", "pair1", "16"));
    try expectError(error.TrellisShardStampMismatch, exl3.shardStampAgrees(pair1_spec, "1.375", "pair1", "16"));

    const std1_spec = try parseSpec(t.allocator,
        \\{"expert_quant":{"format":"stq","codebook":"std1","window":15,"k":3,"codebook_table":"std1","codebook_digest":"c5dba171"}}
    );
    try exl3.shardStampAgrees(std1_spec, "1.5", "std1", "15");
    try exl3.shardStampAgrees(std1_spec, "3", "std1", "15");
    try expectError(error.TrellisShardStampMismatch, exl3.shardStampAgrees(std1_spec, "1", "std1", "15"));
    try expectError(error.TrellisShardStampMismatch, exl3.shardStampAgrees(std1_spec, "1.375", "std1", "15"));

    const mcg_spec = try parseSpec(t.allocator,
        \\{"expert_quant":{"format":"exl3","codebook":"mcg","window":16,"k":3}}
    );
    try exl3.shardStampAgrees(mcg_spec, "1", "mcg", "16");
    try expectError(error.TrellisShardStampMismatch, exl3.shardStampAgrees(mcg_spec, "3.5", "mcg", "16"));
}

test "V4-33: TrellisLayerIndex.build rejects underscored and noncanonical layer numbers" {
    const t = std.testing;
    const alloc = t.allocator;
    const lw = @import("layer_weights.zig");
    const mlx = @import("tensor.zig");
    const model_weights = @import("model_weights.zig");

    var w = model_weights.Weights.init(alloc);
    defer w.deinit();

    const raw: [16]u16 = @splat(0);
    const shape = [_]c_int{ 1, 16 };
    for ([_][]const u8{
        "model.layers.12.mlp.switch_mlp.gate_proj.suh",
        "model.layers.1_2.mlp.switch_mlp.gate_proj.suh",
        "model.layers.12_.mlp.switch_mlp.gate_proj.suh",
        "model.layers.012.mlp.switch_mlp.gate_proj.suh",
        "model.layers.+12.mlp.switch_mlp.gate_proj.suh",
    }) |name| {
        const arr = mlx.mlx_array_new_data(&raw, &shape, 2, .float16);
        errdefer _ = mlx.mlx_array_free(arr);
        const key = try w.allocator.dupe(u8, name);
        errdefer w.allocator.free(key);
        try w.map.put(key, arr);
    }

    var idx = try lw.TrellisLayerIndex.build(alloc, &w, "model");
    defer idx.deinit();

    const entries = idx.layerEntries(12);
    try t.expectEqual(@as(usize, 1), entries.len);
    try t.expectEqualStrings("model.layers.12.mlp.switch_mlp.gate_proj.suh", entries[0].key);
}
