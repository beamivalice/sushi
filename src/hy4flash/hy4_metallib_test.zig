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

test "hy4 metallib: engram_heads and hc_ident resolve live f32/bf16 dtypes and reject trimmed dead variants" {
    const catalog = @import("../metallib_catalog.zig");
    var res: catalog.Resolved = undefined;

    inline for (.{ 4, 16 }) |nh| {
        var ins: [1 + nh]catalog.RuntimeInput = undefined;
        ins[0] = .{ .name = "x", .dtype = .float32 };
        inline for (0..nh) |i| {
            ins[1 + i] = .{ .name = std.fmt.comptimePrint("w{d}", .{i}), .dtype = .bfloat16 };
        }
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "T", .value = .{ .dtype = .float32 } },
            .{ .name = "D", .value = .{ .int = 96 } },
            .{ .name = "NH", .value = .{ .int = nh } },
            .{ .name = "EPS", .value = .{ .int = kcfg.bits(1e-5) } },
        };
        try testing.expect(catalog.resolve("sushi_hy4_engram_heads", &ins, &.{.float32}, &targs, &res));
        inline for (0..nh) |i| ins[1 + i].dtype = .float32;
        try testing.expect(catalog.resolve("sushi_hy4_engram_heads", &ins, &.{.float32}, &targs, &res));

        ins[0].dtype = .bfloat16;
        const bad_targs = [_]catalog.RuntimeTarg{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "D", .value = .{ .int = 96 } },
            .{ .name = "NH", .value = .{ .int = nh } },
            .{ .name = "EPS", .value = .{ .int = kcfg.bits(1e-5) } },
        };
        try testing.expect(!catalog.resolve("sushi_hy4_engram_heads", &ins, &.{.float32}, &bad_targs, &res));
    }

    const ident_targs = [_]catalog.RuntimeTarg{
        .{ .name = "TG", .value = .{ .int = 256 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "ZW", .value = .{ .int = 8 } },
        .{ .name = "T", .value = .{ .dtype = .float32 } },
    };
    const f32_bf16 = [_]catalog.Dtype{ .float32, .bfloat16 };
    for (f32_bf16) |wdt| {
        const norm_ins = [_]catalog.RuntimeInput{
            .{ .name = "z", .dtype = .float32 },
            .{ .name = "x", .dtype = .float32 },
            .{ .name = "w", .dtype = wdt },
            .{ .name = "eps", .dtype = .float32 },
        };
        try testing.expect(catalog.resolve("hc_ident_norm", &norm_ins, &.{ .float32, .float32, .float32 }, &ident_targs, &res));
        try testing.expect(catalog.resolve("hc_ident_head", &norm_ins, &.{ .float32, .float32 }, &ident_targs, &res));
    }
    const f16_norm_ins = [_]catalog.RuntimeInput{
        .{ .name = "z", .dtype = .float32 },
        .{ .name = "x", .dtype = .float32 },
        .{ .name = "w", .dtype = .float16 },
        .{ .name = "eps", .dtype = .float32 },
    };
    try testing.expect(!catalog.resolve("hc_ident_norm", &f16_norm_ins, &.{ .float32, .float32, .float32 }, &ident_targs, &res));
    try testing.expect(!catalog.resolve("hc_ident_head", &f16_norm_ins, &.{ .float32, .float32 }, &ident_targs, &res));

    const exp_targs = [_]catalog.RuntimeTarg{.{ .name = "HC", .value = .{ .int = 4 } }};
    for (f32_bf16) |ydt| {
        const exp_ins = [_]catalog.RuntimeInput{
            .{ .name = "h", .dtype = .float32 },
            .{ .name = "y", .dtype = ydt },
            .{ .name = "post", .dtype = .float32 },
        };
        try testing.expect(catalog.resolve("hc_ident_expand", &exp_ins, &.{.float32}, &exp_targs, &res));
    }
    const f16_exp_ins = [_]catalog.RuntimeInput{
        .{ .name = "h", .dtype = .float32 },
        .{ .name = "y", .dtype = .float16 },
        .{ .name = "post", .dtype = .float32 },
    };
    try testing.expect(!catalog.resolve("hc_ident_expand", &f16_exp_ins, &.{.float32}, &exp_targs, &res));

    const mix_targs = [_]catalog.RuntimeTarg{
        .{ .name = "TG", .value = .{ .int = 256 } },
        .{ .name = "R", .value = .{ .int = 1 } },
        .{ .name = "M", .value = .{ .int = 4 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
    };
    for (f32_bf16) |ydt| {
        const mix_ins = [_]catalog.RuntimeInput{
            .{ .name = "h", .dtype = .float32 },
            .{ .name = "y", .dtype = ydt },
            .{ .name = "post", .dtype = .float32 },
            .{ .name = "fn", .dtype = .float32 },
            .{ .name = "scale", .dtype = .float32 },
            .{ .name = "base", .dtype = .float32 },
            .{ .name = "eps", .dtype = .float32 },
        };
        try testing.expect(catalog.resolve("hc_ident_mix_expand", &mix_ins, &.{ .float32, .float32 }, &mix_targs, &res));
    }
    const f16_mix_ins = [_]catalog.RuntimeInput{
        .{ .name = "h", .dtype = .float32 },
        .{ .name = "y", .dtype = .float16 },
        .{ .name = "post", .dtype = .float32 },
        .{ .name = "fn", .dtype = .float32 },
        .{ .name = "scale", .dtype = .float32 },
        .{ .name = "base", .dtype = .float32 },
        .{ .name = "eps", .dtype = .float32 },
    };
    try testing.expect(!catalog.resolve("hc_ident_mix_expand", &f16_mix_ins, &.{ .float32, .float32 }, &mix_targs, &res));
}
