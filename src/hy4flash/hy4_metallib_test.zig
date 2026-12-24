//! Metallib resolution and PSO specialization checks for Hy4.1-Flash kernels.
const std = @import("std");
const testing = std.testing;
const api = @import("../tensor/api.zig");
const kcfg = @import("hy4_row.zig");

test "hy4 norm: FC-folded sushi_hy4_rms resolves all 64 f32/bf16 combinations to one metallib function, rejects invalid dtypes, and holds full PSO occupancy" {
    try api.requireGpu();
    const catalog = @import("../metallib_catalog.zig");
    const metal = @import("../metal.zig");
    const stock = @import("../tensor/stock.zig");
    const dev = try metal.device();
    const lib = try stock.lib(dev);
    const dts = [_]catalog.Dtype{ .float32, .bfloat16 };

    var res_a: catalog.Resolved = undefined;
    var res_b: catalog.Resolved = undefined;
    var prev_hash: [1024]u8 = undefined;
    var prev_len: usize = 0;
    for (dts) |tx| for (dts) |ty| for (dts) |tz| for (dts) |tw| for (dts) |thp| for (dts) |ot| {
        const ins = [_]catalog.RuntimeInput{
            .{ .name = "x", .dtype = tx },
            .{ .name = "y", .dtype = ty },
            .{ .name = "z", .dtype = tz },
            .{ .name = "w", .dtype = tw },
            .{ .name = "hs", .dtype = thp },
            .{ .name = "post", .dtype = thp },
        };
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "T", .value = .{ .dtype = tx } },
            .{ .name = "TY", .value = .{ .dtype = ty } },
            .{ .name = "TZ", .value = .{ .dtype = tz } },
            .{ .name = "OT", .value = .{ .dtype = ot } },
            .{ .name = "HC", .value = .{ .int = 0 } },
            .{ .name = "D", .value = .{ .int = 3072 } },
            .{ .name = "EPS", .value = .{ .int = kcfg.bits(1e-5) } },
            .{ .name = "ADD", .value = .{ .boolean = false } },
            .{ .name = "YROW", .value = .{ .boolean = false } },
            .{ .name = "MUL", .value = .{ .boolean = false } },
        };
        try testing.expect(catalog.resolve("sushi_hy4_rms", &ins, &.{ot}, &targs, &res_a));
        try testing.expectEqualStrings("sushi_k_sushi_hy4_rms__u8_u8_u8_u8_u8_u8__u8", res_a.fnName());
        if (prev_len > 0) try testing.expect(!std.mem.eql(u8, prev_hash[0..prev_len], res_a.hashKey()));
        @memcpy(prev_hash[0..res_a.hashKey().len], res_a.hashKey());
        prev_len = res_a.hashKey().len;
    };

    // Reject float16, mismatched T vs x, and mismatched hs vs post.
    const bad_f16_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .float16 },
        .{ .name = "y", .dtype = .float32 },
        .{ .name = "z", .dtype = .float32 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "hs", .dtype = .float32 },
        .{ .name = "post", .dtype = .float32 },
    };
    const base_targs = [_]catalog.RuntimeTarg{
        .{ .name = "T", .value = .{ .dtype = .float32 } },
        .{ .name = "TY", .value = .{ .dtype = .float32 } },
        .{ .name = "TZ", .value = .{ .dtype = .float32 } },
        .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "D", .value = .{ .int = 3072 } },
        .{ .name = "EPS", .value = .{ .int = kcfg.bits(1e-5) } },
        .{ .name = "ADD", .value = .{ .boolean = true } },
        .{ .name = "YROW", .value = .{ .boolean = false } },
        .{ .name = "MUL", .value = .{ .boolean = false } },
    };
    try testing.expect(!catalog.resolve("sushi_hy4_rms", &bad_f16_ins, &.{.bfloat16}, &base_targs, &res_b));
    var bad_t_targs = base_targs;
    bad_t_targs[0].value = .{ .dtype = .float16 };
    try testing.expect(!catalog.resolve("sushi_hy4_rms", &bad_f16_ins, &.{.bfloat16}, &bad_t_targs, &res_b));
    const mismatch_hp_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .float32 },
        .{ .name = "y", .dtype = .float32 },
        .{ .name = "z", .dtype = .float32 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "hs", .dtype = .float32 },
        .{ .name = "post", .dtype = .bfloat16 },
    };
    try testing.expect(!catalog.resolve("sushi_hy4_rms", &mismatch_hp_ins, &.{.bfloat16}, &base_targs, &res_b));

    // Specialize PSO on release shapes (plain f32->bf16 and expand HC=4 f32+f32->f32) and check occupancy.
    const ok_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .float32 },
        .{ .name = "y", .dtype = .float32 },
        .{ .name = "z", .dtype = .float32 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "hs", .dtype = .float32 },
        .{ .name = "post", .dtype = .float32 },
    };
    for ([_]struct { ot: catalog.Dtype, hc: i32, add: bool }{
        .{ .ot = .bfloat16, .hc = 0, .add = false },
        .{ .ot = .float32, .hc = 4, .add = true },
    }) |c| {
        var targs = base_targs;
        targs[3].value = .{ .dtype = c.ot };
        targs[4].value = .{ .int = c.hc };
        targs[7].value = .{ .boolean = c.add };
        try testing.expect(catalog.resolve("sushi_hy4_rms", &ok_ins, &.{c.ot}, &targs, &res_b));
        var fbuf: [512]u8 = undefined;
        const fname = try std.fmt.bufPrintSentinel(&fbuf, "{s}", .{res_b.fnName()}, 0);
        var flags: [catalog.max_fc_bools]metal.Flag = undefined;
        for (res_b.flagSlice(), 0..) |f, i| flags[i] = .{ .index = f.index, .value = f.value };
        var ints: [catalog.max_fc_ints]metal.IntConstant = undefined;
        for (res_b.intSlice(), 0..) |ic, i| ints[i] = .{ .index = ic.index, .value = ic.value };
        const pso = try dev.pipelineOfConstants(lib, fname, flags[0..res_b.n_flags], ints[0..res_b.n_ints]);
        try testing.expect(pso.max_threads >= 1024);
    }
}
