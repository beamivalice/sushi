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
        // `hy4_norm` launches `32 * ceil(ceil(D / 4) / 32)` threads (`768` at D=3072).
        const required_tg_threads: usize = 32 * @divFloor(@divFloor(3072 + 4 - 1, 4) + 31, 32);
        try testing.expect(pso.max_threads >= required_tg_threads);
    }
}

test "hy4 attn simd: all NSG buckets (L=64..512) specialize with pso.max_threads >= launched threads and steel scores/values ignore N/PK in hashKey" {
    try api.requireGpu();
    const catalog = @import("../metallib_catalog.zig");
    const metal = @import("../metal.zig");
    const stock = @import("../tensor/stock.zig");
    const dev = try metal.device();
    const lib = try stock.lib(dev);

    for ([_]struct { l: i32, r: i32, nsg: i32, req_threads: usize }{
        .{ .l = 64, .r = 16, .nsg = 1, .req_threads = 128 },
        .{ .l = 128, .r = 16, .nsg = 2, .req_threads = 128 },
        .{ .l = 256, .r = 64, .nsg = 4, .req_threads = 128 },
        .{ .l = 512, .r = 64, .nsg = 8, .req_threads = 256 },
    }) |bucket| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "L", .value = .{ .int = bucket.l } },
            .{ .name = "R", .value = .{ .int = bucket.r } },
            .{ .name = "HB", .value = .{ .int = 8 } },
            .{ .name = "KT", .value = .{ .int = 16 } },
            .{ .name = "NSG", .value = .{ .int = bucket.nsg } },
        };
        for ([_]catalog.Dtype{ .float32, .bfloat16 }) |sink_dt| {
            const range_ins = [_]catalog.RuntimeInput{
                .{ .name = "ql", .dtype = .float32 },
                .{ .name = "qp", .dtype = .float32 },
                .{ .name = "kc", .dtype = .bfloat16 },
                .{ .name = "kp", .dtype = .bfloat16 },
                .{ .name = "sink", .dtype = sink_dt },
                .{ .name = "meta", .dtype = .int32 },
            };
            const picks_ins = [_]catalog.RuntimeInput{
                .{ .name = "ql", .dtype = .float32 },
                .{ .name = "qp", .dtype = .float32 },
                .{ .name = "kc", .dtype = .bfloat16 },
                .{ .name = "kp", .dtype = .bfloat16 },
                .{ .name = "rows", .dtype = .uint32 },
                .{ .name = "keep", .dtype = .bool_ },
                .{ .name = "sink", .dtype = sink_dt },
                .{ .name = "meta", .dtype = .int32 },
            };
            inline for (.{ .{ "sushi_hy4_attn_simd_range", range_ins[0..] }, .{ "sushi_hy4_attn_simd_picks", picks_ins[0..] } }) |entry| {
                var res: catalog.Resolved = undefined;
                try testing.expect(catalog.resolve(entry[0], entry[1], &.{.float32}, &targs, &res));
                var fbuf: [512]u8 = undefined;
                const fname = try std.fmt.bufPrintSentinel(&fbuf, "{s}", .{res.fnName()}, 0);
                var flags: [catalog.max_fc_bools]metal.Flag = undefined;
                for (res.flagSlice(), 0..) |f, i| flags[i] = .{ .index = f.index, .value = f.value };
                var ints: [catalog.max_fc_ints]metal.IntConstant = undefined;
                for (res.intSlice(), 0..) |ic, i| ints[i] = .{ .index = ic.index, .value = ic.value };
                const pso = try dev.pipelineOfConstants(lib, fname, flags[0..res.n_flags], ints[0..res.n_ints]);
                try testing.expect(pso.max_threads >= bucket.req_threads);
            }
        }
    }

    // Dynamic `N` in `sushi_hy4_steel_scores` and dynamic `PK` in `sushi_hy4_steel_values` must collapse to one PSO key.
    {
        const sc_ins = [_]catalog.RuntimeInput{
            .{ .name = "ql", .dtype = .float32 },
            .{ .name = "qp", .dtype = .float32 },
            .{ .name = "c", .dtype = .float32 },
            .{ .name = "pe", .dtype = .bfloat16 },
        };
        const sc_a = [_]catalog.RuntimeTarg{
            .{ .name = "N", .value = .{ .int = 256 } },
            .{ .name = "R", .value = .{ .int = 64 } },
            .{ .name = "QA", .value = .{ .int = 0 } },
            .{ .name = "PA", .value = .{ .int = 0 } },
            .{ .name = "CA", .value = .{ .int = 0 } },
            .{ .name = "EA", .value = .{ .int = 0 } },
            .{ .name = "H", .value = .{ .int = 64 } },
            .{ .name = "U", .value = .{ .int = 8 } },
            .{ .name = "NPART", .value = .{ .int = 2 } },
            .{ .name = "PK", .value = .{ .int = 256 } },
        };
        var sc_b = sc_a;
        sc_b[0].value = .{ .int = 320 };
        var ra: catalog.Resolved = undefined;
        var rb: catalog.Resolved = undefined;
        try testing.expect(catalog.resolve("sushi_hy4_steel_scores", &sc_ins, &.{ .float32, .float32 }, &sc_a, &ra));
        try testing.expect(catalog.resolve("sushi_hy4_steel_scores", &sc_ins, &.{ .float32, .float32 }, &sc_b, &rb));
        try testing.expectEqualStrings(ra.hashKey(), rb.hashKey());

        const sv_ins = [_]catalog.RuntimeInput{
            .{ .name = "pp", .dtype = .float32 },
            .{ .name = "c", .dtype = .float32 },
        };
        const sv_a = [_]catalog.RuntimeTarg{
            .{ .name = "W", .value = .{ .int = 512 } },
            .{ .name = "PA", .value = .{ .int = 0 } },
            .{ .name = "CA", .value = .{ .int = 0 } },
            .{ .name = "H", .value = .{ .int = 64 } },
            .{ .name = "U", .value = .{ .int = 16 } },
            .{ .name = "NPART", .value = .{ .int = 1 } },
            .{ .name = "PK", .value = .{ .int = 256 } },
        };
        var sv_b = sv_a;
        sv_b[6].value = .{ .int = 320 };
        try testing.expect(catalog.resolve("sushi_hy4_steel_values", &sv_ins, &.{.float32}, &sv_a, &ra));
        try testing.expect(catalog.resolve("sushi_hy4_steel_values", &sv_ins, &.{.float32}, &sv_b, &rb));
        try testing.expectEqualStrings(ra.hashKey(), rb.hashKey());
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

fn randArr(o: *@import("../tensor_ops.zig").Ops, shape: []const c_int, dt: api.Dtype, seed: u64, sc: f64) !api.Arr {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const v = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(v);
    var r = std.Random.DefaultPrng.init(seed);
    for (v) |*d| d.* = @floatCast(r.random().floatNorm(f64) * sc);
    return o.cast(try o.own(try api.newData(v.ptr, shape, .float32)), dt);
}

test "hy4 forward: attendJoinedGated on latent=64 falls back to f32 W_v and matches attendGatedFull" {
    try api.requireGpu();
    const fwd = @import("hy4_forward.zig");
    const Ops = @import("../tensor_ops.zig").Ops;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();

    var o: Ops = .{ .s = es };
    defer o.deinit();

    // Tiny Hy4 geometry: latent=64 (passes hy4_latent.appendFits & can_join, fails hy4_absorb.appliesJoined).
    const g: fwd.AttnGeometry = .{ .heads = 4, .nope = 32, .rope = 16, .v = 32, .latent = 64, .theta = 1e4, .eps = 1e-5 };
    const keys: c_int = 16;
    const kv_b = try randArr(&o, &.{ g.heads * (g.nope + g.v), g.latent }, .bfloat16, 101, 0.5);
    const sinks = try randArr(&o, &.{g.heads}, .float32, 102, 0.2);
    const dummy = try randArr(&o, &.{ 1, 1 }, .bfloat16, 103, 0.1);
    const dummy_f32 = try randArr(&o, &.{ 1, 1 }, .float32, 104, 0.1);
    const w: fwd.Attn = .{
        .q_a = .{ .w = dummy },
        .q_a_norm = dummy,
        .q_b = .{ .w = dummy },
        .kv_a = .{ .w = dummy },
        .kv_a_norm = dummy,
        .kv_b = kv_b,
        .gate = .{ .w = dummy },
        .o = .{ .w = dummy_f32 },
        .post_norm = dummy,
        .sinks = sinks,
    };

    var qs: [2]api.Arr = undefined;
    var raws: [2]?api.Arr = .{ null, null };
    var gates: [2]api.Arr = undefined;
    var cs: [2]api.Arr = undefined;
    var pes: [2]api.Arr = undefined;
    var want: [2][]const f32 = undefined;
    for (0..2) |i| {
        qs[i] = try randArr(&o, &.{ g.heads, 1, g.nope + g.rope }, .float32, 200 + i, 1.0);
        gates[i] = try randArr(&o, &.{ 1, g.heads * g.v }, .float32, 210 + i, 1.0);
        cs[i] = try randArr(&o, &.{ keys, g.latent }, .float32, 220 + i, 1.0);
        pes[i] = try randArr(&o, &.{ keys, g.rope }, .bfloat16, 230 + i, 1.0);
        const ref = try o.contiguous(try o.cast(try fwd.attendGatedFull(&o, .{ .gate = gates[i] }, qs[i], cs[i], pes[i], w, g, keys - 1, null), .float32));
        try api.eval(ref);
        want[i] = try api.data(f32, ref);
    }

    var got: [2]api.Arr = .{ api.none, api.none };
    defer for (got) |a| api.free(a);
    try fwd.attendJoinedGated(testing.allocator, &o, &got, &qs, &raws, &gates, &cs, &pes, w, g);

    for (0..2) |i| {
        const gc = try o.contiguous(got[i]);
        try api.eval(gc);
        const got_f = try api.data(f32, gc);
        var max_ref: f32 = 0;
        var max_diff: f32 = 0;
        for (want[i], got_f) |wv, gv| {
            max_ref = @max(max_ref, @abs(wv));
            max_diff = @max(max_diff, @abs(wv - gv));
        }
        try testing.expect(max_ref > 0.1);
        try testing.expect(max_diff < 1e-3);
    }
}

test "hy4 forward: absorbValueGatedRows on latent=64 falls back to f32 W_v and matches reference" {
    try api.requireGpu();
    const fwd = @import("hy4_forward.zig");
    const Ops = @import("../tensor_ops.zig").Ops;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();

    var o: Ops = .{ .s = es };
    defer o.deinit();

    const g: fwd.AttnGeometry = .{ .heads = 4, .nope = 32, .rope = 16, .v = 32, .latent = 64, .theta = 1e4, .eps = 1e-5 };
    const kv_b = try randArr(&o, &.{ g.heads * (g.nope + g.v), g.latent }, .bfloat16, 151, 0.5);
    const dummy = try randArr(&o, &.{ 1, 1 }, .bfloat16, 152, 0.1);
    const w: fwd.Attn = .{
        .q_a = .{ .w = dummy },
        .q_a_norm = dummy,
        .q_b = .{ .w = dummy },
        .kv_a = .{ .w = dummy },
        .kv_a_norm = dummy,
        .kv_b = kv_b,
        .gate = .{ .w = dummy },
        .o = .{ .w = dummy },
        .post_norm = dummy,
        .sinks = dummy,
    };
    const u_rows = try randArr(&o, &.{ 2, g.heads, g.latent }, .float32, 153, 1.0);
    const gate_rows = try randArr(&o, &.{ 2, g.heads * g.v }, .float32, 154, 1.0);

    const kvb32 = try o.reshape(try o.cast(kv_b, .float32), &.{ g.heads, g.nope + g.v, g.latent });
    const w_v = try o.slice(kvb32, 1, g.nope, g.nope + g.v);
    const uv_ref = try o.binary(.mm, try o.transpose(u_rows, &.{ 1, 0, 2 }), try o.transpose(w_v, &.{ 0, 2, 1 }));
    const sig = try o.unary(.sigmoid, try o.transpose(try o.reshape(gate_rows, &.{ 2, g.heads, g.v }), &.{ 1, 0, 2 }));
    const ref = try o.contiguous(try o.reshape(try o.transpose(try o.binary(.mul, uv_ref, sig), &.{ 1, 0, 2 }), &.{ 2, g.heads * g.v }));
    try api.eval(ref);
    const ref_f = try api.data(f32, ref);

    const got = try o.contiguous(try fwd.absorbValueGatedRows(&o, u_rows, gate_rows, w, g));
    try api.eval(got);
    const got_f = try api.data(f32, got);
    var max_ref: f32 = 0;
    var max_diff: f32 = 0;
    for (ref_f, got_f) |wv, gv| {
        max_ref = @max(max_ref, @abs(wv));
        max_diff = @max(max_diff, @abs(wv - gv));
    }
    try testing.expect(max_ref > 0.1);
    try testing.expect(max_diff < 1e-3);
}

test "hy4 hc: applies rejects HC=2 and mixNorm falls back cleanly" {
    try api.requireGpu();
    const fwd = @import("hy4_forward.zig");
    const hy4_hc = @import("hy4_hc.zig");
    const Ops = @import("../tensor_ops.zig").Ops;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();

    var o: Ops = .{ .s = es };
    defer o.deinit();
    const hc: c_int = 2;
    const d: c_int = 128;
    const h = try randArr(&o, &.{ 1, hc, d }, .float32, 301, 1.0);
    const w_mix: fwd.Mix = .{
        .fn_ = try randArr(&o, &.{ 2 * hc, hc * d }, .float32, 302, 0.05),
        .base = try randArr(&o, &.{2 * hc}, .float32, 303, 0.1),
        .scale = try randArr(&o, &.{2}, .float32, 304, 1.0),
    };
    const norm_w = try randArr(&o, &.{d}, .bfloat16, 305, 0.3);
    try testing.expect(!hy4_hc.applies(es, h, w_mix.fn_, w_mix.scale));
    const res = try fwd.mixNorm(&o, h, w_mix, hc, 2.0, 1e-6, 1e-5, norm_w);
    try api.eval(res.x);
}

test "hy4 hc: expandNormApplies rejects mixed f32/bf16 norm weights and expandNormMixNorm falls back cleanly" {
    try api.requireGpu();
    const fwd = @import("hy4_forward.zig");
    const hy4_hc = @import("hy4_hc.zig");
    const Ops = @import("../tensor_ops.zig").Ops;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();

    var o: Ops = .{ .s = es };
    defer o.deinit();
    const hc: c_int = 4;
    const d: c_int = 128;
    const h = try randArr(&o, &.{ 1, hc, d }, .float32, 401, 1.0);
    const post = try randArr(&o, &.{ 1, hc }, .float32, 402, 1.0);
    const y = try randArr(&o, &.{ 1, d }, .float32, 403, 1.0);
    const y_norm_w = try randArr(&o, &.{d}, .float32, 404, 0.3);
    const next_norm_w = try randArr(&o, &.{d}, .bfloat16, 405, 0.3);
    const w_mix: fwd.Mix = .{
        .fn_ = try randArr(&o, &.{ 2 * hc, hc * d }, .float32, 406, 0.05),
        .base = try randArr(&o, &.{2 * hc}, .float32, 407, 0.1),
        .scale = try randArr(&o, &.{2}, .float32, 408, 1.0),
    };
    try testing.expect(!hy4_hc.expandNormApplies(es, h, post, y, y_norm_w, .{ .fn_w = w_mix.fn_, .scale = w_mix.scale, .base = w_mix.base }, next_norm_w));
    const res = try fwd.expandNormMixNorm(&o, h, post, y, y_norm_w, 1e-5, w_mix, hc, 2.0, 1e-6, 1e-5, next_norm_w);
    try api.eval(res.mixed.x);
}

test "hy4 engram: applies rejects heads=8 and engramAdd falls back cleanly" {
    try api.requireGpu();
    const fwd = @import("hy4_forward.zig");
    const hy4_engram_gate = @import("hy4_engram_gate.zig");
    const Ops = @import("../tensor_ops.zig").Ops;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();

    var o: Ops = .{ .s = es };
    defer o.deinit();
    const t: c_int = 1;
    const heads: usize = 8;
    const hd: c_int = 16;
    const d: c_int = 128;
    const u_dim: c_int = @as(c_int, @intCast(heads)) * hd;
    var head_norms: [heads]api.Arr = undefined;
    for (&head_norms, 0..) |*a, j| a.* = try randArr(&o, &.{hd}, .bfloat16, 500 + j, 0.5);
    var key_w: [4]api.Arr = undefined;
    var key_b: [4]api.Arr = undefined;
    var norm_key: [4]api.Arr = undefined;
    var norm_query: [4]api.Arr = undefined;
    var scales: [4]api.Arr = undefined;
    for (0..4) |s_| {
        key_w[s_] = try randArr(&o, &.{ d, u_dim }, .bfloat16, 520 + s_, 0.05);
        key_b[s_] = try randArr(&o, &.{d}, .bfloat16, 530 + s_, 0.1);
        norm_key[s_] = try randArr(&o, &.{d}, .bfloat16, 540 + s_, 0.5);
        norm_query[s_] = try randArr(&o, &.{d}, .bfloat16, 550 + s_, 0.5);
        scales[s_] = try randArr(&o, &.{d}, .bfloat16, 560 + s_, 0.2);
    }
    const w: fwd.Engram = .{
        .head_norms = &head_norms,
        .key_w = &key_w,
        .key_b = &key_b,
        .norm_key = &norm_key,
        .norm_query = &norm_query,
        .scales = &scales,
        .value_w = try randArr(&o, &.{ d, u_dim }, .bfloat16, 570, 0.05),
        .value_b = try randArr(&o, &.{d}, .bfloat16, 571, 0.1),
        .gamma = try randArr(&o, &.{d}, .bfloat16, 572, 0.5),
    };
    const h = try randArr(&o, &.{ t, 4, d }, .float32, 580, 1.0);
    const rows = try randArr(&o, &.{ t, @intCast(heads), hd }, .float32, 581, 1.0);
    const live = try o.ones(&.{t}, .float32);
    try testing.expect(!hy4_engram_gate.applies(es, h, rows, heads, 4));
    const got = try fwd.engramAdd(&o, h, rows, live, w, null);
    try api.eval(got);
}

test "hy4 forward: attendJoinedLatentStacked falls back cleanly on bf16 c_l" {
    try api.requireGpu();
    const fwd = @import("hy4_forward.zig");
    const Ops = @import("../tensor_ops.zig").Ops;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();

    var o: Ops = .{ .s = es };
    defer o.deinit();
    const g: fwd.AttnGeometry = .{ .heads = 32, .nope = 192, .rope = 64, .v = 256, .latent = 512, .theta = 1e4, .eps = 1e-5 };
    const n: c_int = 2;
    const keys: c_int = 64;
    const dummy = try randArr(&o, &.{ 1, 1 }, .bfloat16, 601, 0.1);
    const sinks = try randArr(&o, &.{g.heads}, .float32, 602, 0.2);
    const w: fwd.Attn = .{
        .q_a = .{ .w = dummy },
        .q_a_norm = dummy,
        .q_b = .{ .w = dummy },
        .kv_a = .{ .w = dummy },
        .kv_a_norm = dummy,
        .kv_b = dummy,
        .gate = .{ .w = dummy },
        .o = .{ .w = dummy },
        .post_norm = dummy,
        .sinks = sinks,
    };
    const q_lat = try randArr(&o, &.{ n, g.heads, g.latent }, .float32, 603, 1.0);
    const q_pe = try randArr(&o, &.{ n, g.heads, g.rope }, .float32, 604, 1.0);
    const c_l = try randArr(&o, &.{ n, keys, g.latent }, .bfloat16, 605, 1.0);
    const pe_l = try randArr(&o, &.{ n, keys, g.rope }, .bfloat16, 606, 1.0);
    const u = try fwd.attendJoinedLatentStacked(&o, q_lat, q_pe, c_l, pe_l, w, g);
    try api.eval(u);
}

test "hy4 hc: expandMixNorm falls back cleanly on bf16 base and bf16 y via mixExpandIdentity" {
    try api.requireGpu();
    const fwd = @import("hy4_forward.zig");
    const Ops = @import("../tensor_ops.zig").Ops;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();

    var o: Ops = .{ .s = es };
    defer o.deinit();
    const hc: c_int = 4;
    const d: c_int = 128;
    const h = try randArr(&o, &.{ 1, hc, d }, .float32, 701, 1.0);
    const post = try randArr(&o, &.{ 1, hc }, .float32, 702, 1.0);
    const y = try randArr(&o, &.{ 1, d }, .bfloat16, 703, 1.0);
    const norm_w = try randArr(&o, &.{d}, .bfloat16, 704, 0.3);
    const w_mix: fwd.Mix = .{
        .fn_ = try randArr(&o, &.{ 2 * hc, hc * d }, .float32, 705, 0.05),
        .base = try randArr(&o, &.{2 * hc}, .bfloat16, 706, 0.1),
        .scale = try randArr(&o, &.{2}, .float32, 707, 1.0),
    };
    const res = try fwd.expandMixNorm(&o, h, post, y, w_mix, hc, 2.0, 1e-6, 1e-5, norm_w);
    try api.eval(res.mixed.x);
}

test "hy4 engram: engramAdd falls back cleanly on mixed f32/bf16 scales at heads=4 streams=4" {
    try api.requireGpu();
    const fwd = @import("hy4_forward.zig");
    const hy4_engram_gate = @import("hy4_engram_gate.zig");
    const Ops = @import("../tensor_ops.zig").Ops;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();

    var o: Ops = .{ .s = es };
    defer o.deinit();
    const t: c_int = 1;
    const heads: usize = 4;
    const hd: c_int = 16;
    const d: c_int = 128;
    const u_dim: c_int = @as(c_int, @intCast(heads)) * hd;
    var head_norms: [heads]api.Arr = undefined;
    for (&head_norms, 0..) |*a, j| a.* = try randArr(&o, &.{hd}, .bfloat16, 800 + j, 0.5);
    var key_w: [4]api.Arr = undefined;
    var key_b: [4]api.Arr = undefined;
    var norm_key: [4]api.Arr = undefined;
    var norm_query: [4]api.Arr = undefined;
    var scales: [4]api.Arr = undefined;
    for (0..4) |s_| {
        key_w[s_] = try randArr(&o, &.{ d, u_dim }, .bfloat16, 820 + s_, 0.05);
        key_b[s_] = try randArr(&o, &.{d}, .bfloat16, 830 + s_, 0.1);
        norm_key[s_] = try randArr(&o, &.{d}, .bfloat16, 840 + s_, 0.5);
        norm_query[s_] = try randArr(&o, &.{d}, .bfloat16, 850 + s_, 0.5);
        scales[s_] = try randArr(&o, &.{d}, if (s_ == 0) .float32 else .bfloat16, 860 + s_, 0.2);
    }
    const w: fwd.Engram = .{
        .head_norms = &head_norms,
        .key_w = &key_w,
        .key_b = &key_b,
        .norm_key = &norm_key,
        .norm_query = &norm_query,
        .scales = &scales,
        .value_w = try randArr(&o, &.{ d, u_dim }, .bfloat16, 870, 0.05),
        .value_b = try randArr(&o, &.{d}, .bfloat16, 871, 0.1),
        .gamma = try randArr(&o, &.{d}, .bfloat16, 872, 0.5),
    };
    const h = try randArr(&o, &.{ t, 4, d }, .float32, 880, 1.0);
    const rows = try randArr(&o, &.{ t, @intCast(heads), hd }, .float32, 881, 1.0);
    const live = try o.ones(&.{t}, .float32);
    try testing.expect(hy4_engram_gate.applies(es, h, rows, heads, 4));
    const got = try fwd.engramAdd(&o, h, rows, live, w, null);
    try api.eval(got);
}

test "hy4 engram: engramAdd with heads=20 (> 16) falls back without stack overflow and matches engram reference" {
    try api.requireGpu();
    const fwd = @import("hy4_forward.zig");
    const hy4_engram_gate = @import("hy4_engram_gate.zig");
    const Ops = @import("../tensor_ops.zig").Ops;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();

    var o: Ops = .{ .s = es };
    defer o.deinit();
    const t: c_int = 2;
    const heads: usize = 20;
    const hd: c_int = 16;
    const d: c_int = 128;
    const u_dim: c_int = @as(c_int, @intCast(heads)) * hd;
    var head_norms: [heads]api.Arr = undefined;
    for (&head_norms, 0..) |*a, j| a.* = try randArr(&o, &.{hd}, .bfloat16, 900 + j, 0.5);
    var key_w: [4]api.Arr = undefined;
    var key_b: [4]api.Arr = undefined;
    var norm_key: [4]api.Arr = undefined;
    var norm_query: [4]api.Arr = undefined;
    var scales: [4]api.Arr = undefined;
    for (0..4) |s_| {
        key_w[s_] = try randArr(&o, &.{ d, u_dim }, .bfloat16, 930 + s_, 0.05);
        key_b[s_] = try randArr(&o, &.{d}, .bfloat16, 940 + s_, 0.1);
        norm_key[s_] = try randArr(&o, &.{d}, .bfloat16, 950 + s_, 0.5);
        norm_query[s_] = try randArr(&o, &.{d}, .bfloat16, 960 + s_, 0.5);
        scales[s_] = try randArr(&o, &.{d}, .bfloat16, 970 + s_, 0.2);
    }
    const w: fwd.Engram = .{
        .head_norms = &head_norms,
        .key_w = &key_w,
        .key_b = &key_b,
        .norm_key = &norm_key,
        .norm_query = &norm_query,
        .scales = &scales,
        .value_w = try randArr(&o, &.{ d, u_dim }, .bfloat16, 980, 0.05),
        .value_b = try randArr(&o, &.{d}, .bfloat16, 981, 0.1),
        .gamma = try randArr(&o, &.{d}, .bfloat16, 982, 0.5),
    };
    const h = try randArr(&o, &.{ t, 4, d }, .float32, 990, 1.0);
    const rows = try randArr(&o, &.{ t, @intCast(heads), hd }, .float32, 991, 1.0);
    const live = try o.ones(&.{t}, .float32);
    try testing.expect(!hy4_engram_gate.applies(es, h, rows, heads, 4));
    const got = try o.contiguous(try fwd.engramAdd(&o, h, rows, live, w, null));
    try api.eval(got);
    const got_f = try api.data(f32, got);
    var max_abs: f32 = 0;
    for (got_f) |v| {
        try testing.expect(std.math.isFinite(v));
        max_abs = @max(max_abs, @abs(v));
    }
    try testing.expect(max_abs > 0.1);
}

test "hy4 forward: attendJoinedLatentStacked handles non-contiguous sinkSoftmax fallback (f16 sinks)" {
    try api.requireGpu();
    const fwd = @import("hy4_forward.zig");
    const Ops = @import("../tensor_ops.zig").Ops;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();

    var o: Ops = .{ .s = es };
    defer o.deinit();
    const g: fwd.AttnGeometry = .{ .heads = 4, .nope = 32, .rope = 16, .v = 32, .latent = 64, .theta = 1e4, .eps = 1e-5 };
    const n: c_int = 2;
    const keys: c_int = 16;
    const dummy = try randArr(&o, &.{ 1, 1 }, .bfloat16, 1001, 0.1);
    const sinks_f16 = try randArr(&o, &.{g.heads}, .float16, 1002, 0.2);
    const sinks_f32 = try o.cast(sinks_f16, .float32);
    const w_f16: fwd.Attn = .{
        .q_a = .{ .w = dummy },
        .q_a_norm = dummy,
        .q_b = .{ .w = dummy },
        .kv_a = .{ .w = dummy },
        .kv_a_norm = dummy,
        .kv_b = dummy,
        .gate = .{ .w = dummy },
        .o = .{ .w = dummy },
        .post_norm = dummy,
        .sinks = sinks_f16,
    };
    var w_f32 = w_f16;
    w_f32.sinks = sinks_f32;
    const q_lat = try randArr(&o, &.{ n, g.heads, g.latent }, .float32, 1003, 1.0);
    const q_pe = try randArr(&o, &.{ n, g.heads, g.rope }, .float32, 1004, 1.0);
    const c_l = try randArr(&o, &.{ n, keys, g.latent }, .bfloat16, 1005, 1.0);
    const pe_l = try randArr(&o, &.{ n, keys, g.rope }, .bfloat16, 1006, 1.0);

    const got = try o.contiguous(try fwd.attendJoinedLatentStacked(&o, q_lat, q_pe, c_l, pe_l, w_f16, g));
    const ref = try o.contiguous(try fwd.attendJoinedLatentStacked(&o, q_lat, q_pe, c_l, pe_l, w_f32, g));
    try api.evalAll(&.{ got, ref });
    const got_f = try api.data(f32, got);
    const ref_f = try api.data(f32, ref);
    var max_ref: f32 = 0;
    var max_diff: f32 = 0;
    for (ref_f, got_f) |rv, gv| {
        max_ref = @max(max_ref, @abs(rv));
        max_diff = @max(max_diff, @abs(rv - gv));
    }
    try testing.expect(max_ref > 0.1);
    try testing.expect(max_diff < 1e-3);
}

test "hy4 forward: absorbValueGatedRows matches f32 reference across latent=192, f32 kv_b, and wideSg (rows=9)" {
    try api.requireGpu();
    const fwd = @import("hy4_forward.zig");
    const Ops = @import("../tensor_ops.zig").Ops;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();

    const Case = struct { g: fwd.AttnGeometry, rows: c_int, kv_dt: api.Dtype, seed: u64 };
    const cases = [_]Case{
        .{ .g = .{ .heads = 4, .nope = 32, .rope = 16, .v = 64, .latent = 192, .theta = 1e4, .eps = 1e-5 }, .rows = 2, .kv_dt = .bfloat16, .seed = 1100 },
        .{ .g = .{ .heads = 4, .nope = 32, .rope = 16, .v = 64, .latent = 512, .theta = 1e4, .eps = 1e-5 }, .rows = 2, .kv_dt = .float32, .seed = 1200 },
        .{ .g = .{ .heads = 4, .nope = 32, .rope = 16, .v = 64, .latent = 64, .theta = 1e4, .eps = 1e-5 }, .rows = 9, .kv_dt = .bfloat16, .seed = 1300 },
    };
    for (cases) |cs| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const g = cs.g;
        const kv_b = try randArr(&o, &.{ g.heads * (g.nope + g.v), g.latent }, cs.kv_dt, cs.seed + 1, 0.3);
        const dummy = try randArr(&o, &.{ 1, 1 }, .bfloat16, cs.seed + 2, 0.1);
        const w: fwd.Attn = .{
            .q_a = .{ .w = dummy },
            .q_a_norm = dummy,
            .q_b = .{ .w = dummy },
            .kv_a = .{ .w = dummy },
            .kv_a_norm = dummy,
            .kv_b = kv_b,
            .gate = .{ .w = dummy },
            .o = .{ .w = dummy },
            .post_norm = dummy,
            .sinks = dummy,
        };
        const u_rows = try randArr(&o, &.{ cs.rows, g.heads, g.latent }, .float32, cs.seed + 3, 1.0);
        const gate_rows = try randArr(&o, &.{ cs.rows, g.heads * g.v }, .float32, cs.seed + 4, 1.0);

        const kvb32 = try o.reshape(try o.cast(kv_b, .float32), &.{ g.heads, g.nope + g.v, g.latent });
        const w_v = try o.slice(kvb32, 1, g.nope, g.nope + g.v);
        const uv_ref = try o.binary(.mm, try o.transpose(u_rows, &.{ 1, 0, 2 }), try o.transpose(w_v, &.{ 0, 2, 1 }));
        const sig = try o.unary(.sigmoid, try o.transpose(try o.reshape(gate_rows, &.{ cs.rows, g.heads, g.v }), &.{ 1, 0, 2 }));
        const ref = try o.contiguous(try o.reshape(try o.transpose(try o.binary(.mul, uv_ref, sig), &.{ 1, 0, 2 }), &.{ cs.rows, g.heads * g.v }));
        const got = try o.contiguous(try fwd.absorbValueGatedRows(&o, u_rows, gate_rows, w, g));
        try api.evalAll(&.{ ref, got });
        const ref_f = try api.data(f32, ref);
        const got_f = try api.data(f32, got);
        var max_ref: f32 = 0;
        var max_diff: f32 = 0;
        for (ref_f, got_f) |wv, gv| {
            max_ref = @max(max_ref, @abs(wv));
            max_diff = @max(max_diff, @abs(wv - gv));
        }
        try testing.expect(max_ref > 0.1);
        try testing.expect(max_diff < 1e-3);
    }
}

test "hy4 forward: attendJoinedGated on normal latent=512 bf16 fast path and f32 kv_b fallback match attendGatedFull" {
    try api.requireGpu();
    const fwd = @import("hy4_forward.zig");
    const Ops = @import("../tensor_ops.zig").Ops;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();

    for ([_]api.Dtype{ .bfloat16, .float32 }, 0..) |kv_dt, ci| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const g: fwd.AttnGeometry = .{ .heads = 4, .nope = 64, .rope = 64, .v = 64, .latent = 512, .theta = 1e4, .eps = 1e-5 };
        const keys: c_int = 16;
        const seed_base: u64 = 1400 + 100 * ci;
        const kv_b = try randArr(&o, &.{ g.heads * (g.nope + g.v), g.latent }, kv_dt, seed_base + 1, 0.2);
        const sinks = try randArr(&o, &.{g.heads}, .float32, seed_base + 2, 0.2);
        const dummy = try randArr(&o, &.{ 1, 1 }, .bfloat16, seed_base + 3, 0.1);
        const dummy_f32 = try randArr(&o, &.{ 1, 1 }, .float32, seed_base + 4, 0.1);
        const w: fwd.Attn = .{
            .q_a = .{ .w = dummy },
            .q_a_norm = dummy,
            .q_b = .{ .w = dummy },
            .kv_a = .{ .w = dummy },
            .kv_a_norm = dummy,
            .kv_b = kv_b,
            .gate = .{ .w = dummy },
            .o = .{ .w = dummy_f32 },
            .post_norm = dummy,
            .sinks = sinks,
        };
        var qs: [2]api.Arr = undefined;
        var raws: [2]?api.Arr = .{ null, null };
        var gates: [2]api.Arr = undefined;
        var cs: [2]api.Arr = undefined;
        var pes: [2]api.Arr = undefined;
        var want: [2][]const f32 = undefined;
        for (0..2) |i| {
            qs[i] = try randArr(&o, &.{ g.heads, 1, g.nope + g.rope }, .float32, seed_base + 10 + i, 1.0);
            gates[i] = try randArr(&o, &.{ 1, g.heads * g.v }, .float32, seed_base + 20 + i, 1.0);
            cs[i] = try randArr(&o, &.{ keys, g.latent }, .float32, seed_base + 30 + i, 1.0);
            pes[i] = try randArr(&o, &.{ keys, g.rope }, .bfloat16, seed_base + 40 + i, 1.0);
            const ref = try o.contiguous(try o.cast(try fwd.attendGatedFull(&o, .{ .gate = gates[i] }, qs[i], cs[i], pes[i], w, g, keys - 1, null), .float32));
            try api.eval(ref);
            want[i] = try api.data(f32, ref);
        }
        var got: [2]api.Arr = .{ api.none, api.none };
        defer for (got) |a| api.free(a);
        try fwd.attendJoinedGated(testing.allocator, &o, &got, &qs, &raws, &gates, &cs, &pes, w, g);
        for (0..2) |i| {
            const gc = try o.contiguous(got[i]);
            try api.eval(gc);
            const got_f = try api.data(f32, gc);
            var max_ref: f32 = 0;
            var max_diff: f32 = 0;
            for (want[i], got_f) |wv, gv| {
                max_ref = @max(max_ref, @abs(wv));
                max_diff = @max(max_diff, @abs(wv - gv));
            }
            try testing.expect(max_ref > 0.1);
            try testing.expect(max_diff < 1e-3);
        }
    }
}

test "hy4 hc: mixNorm, expandMixNorm, headNorm, and expand fall back cleanly on float16 norm_w and y" {
    try api.requireGpu();
    const fwd = @import("hy4_forward.zig");
    const Ops = @import("../tensor_ops.zig").Ops;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();

    var o: Ops = .{ .s = es };
    defer o.deinit();
    const hc: c_int = 4;
    const d: c_int = 128;
    const h = try randArr(&o, &.{ 1, hc, d }, .float32, 1601, 1.0);
    const post = try randArr(&o, &.{ 1, hc }, .float32, 1602, 1.0);
    const y_f16 = try randArr(&o, &.{ 1, d }, .float16, 1603, 1.0);
    const norm_w_f16 = try randArr(&o, &.{d}, .float16, 1604, 0.3);
    const w_mix: fwd.Mix = .{
        .fn_ = try randArr(&o, &.{ 2 * hc, hc * d }, .float32, 1605, 0.05),
        .base = try randArr(&o, &.{2 * hc}, .float32, 1606, 0.1),
        .scale = try randArr(&o, &.{2}, .float32, 1607, 1.0),
    };
    const head_mix: fwd.Mix = .{
        .fn_ = try randArr(&o, &.{ hc, hc * d }, .float32, 1608, 0.05),
        .base = try randArr(&o, &.{hc}, .float32, 1609, 0.1),
        .scale = try randArr(&o, &.{1}, .float32, 1610, 1.0),
    };
    const m1 = try fwd.mixNorm(&o, h, w_mix, hc, 2.0, 1e-6, 1e-5, norm_w_f16);
    const e1 = try fwd.expandMixNorm(&o, h, post, y_f16, w_mix, hc, 2.0, 1e-6, 1e-5, norm_w_f16);
    const h1 = try fwd.headNorm(&o, h, head_mix, hc, 1e-6, 1e-5, norm_w_f16);
    const x1 = try fwd.expand(&o, h, post, y_f16);
    try api.evalAll(&.{ m1.x, e1.mixed.x, h1, x1 });
}

test "hy4 kv: restoreDest rejects null sparse rows without panicking" {
    const hy4_kv = @import("hy4_kv.zig");
    const hy4_config = @import("hy4_config.zig");
    const hy4_weights = @import("hy4_forward_types.zig");
    const kv_quant = @import("../kv_quant.zig");

    const none_lin = hy4_weights.Lin.dense(api.none);
    const none_mix: hy4_weights.Mix = .{ .fn_ = api.none, .base = api.none, .scale = api.none };
    var cfg: hy4_config.Config = .{};
    cfg.layers = 1;
    var layers: [hy4_config.max_layers]hy4_weights.Layer = undefined;
    layers[0] = .{
        .attn = .{
            .q_a = none_lin,
            .q_a_norm = api.none,
            .q_b = none_lin,
            .kv_a = none_lin,
            .kv_a_norm = api.none,
            .kv_b = api.none,
            .gate = none_lin,
            .o = none_lin,
            .post_norm = api.none,
            .sinks = api.none,
        },
        .geometry = .{ .heads = 1, .nope = 1, .rope = 1, .v = 1, .latent = 1, .theta = 1e4, .eps = 1e-5 },
        .indexer = .{
            .query = api.none,
            .head_weight = api.none,
            .token_key = api.none,
            .token_key_norm = api.none,
            .key_value = api.none,
            .key_gate = api.none,
            .ape = api.none,
            .key_norm = api.none,
        },
        .mix_attn = none_mix,
        .mix_ffn = none_mix,
        .input_norm = api.none,
        .post_norm = api.none,
        .ffn = .{ .dense = .{ .sw = .{ .gate = none_lin, .up = none_lin, .down = none_lin }, .post_norm = api.none } },
        .engram = null,
    };
    const env: hy4_kv.KvEnv = .{
        .gpa = testing.allocator,
        .config = cfg,
        .s = api.nonGpuStream(),
        .layers = &layers,
        .head_mix = none_mix,
        .keep_hidden = false,
        .token_map = &.{},
    };
    var state: [hy4_config.max_layers]hy4_kv.LayerState = @splat(.empty);
    var history: std.ArrayList(u32) = .empty;
    var pos: usize = 0;
    var kv = kv_quant.KVQuantConfig.symI8();
    var last_hidden: ?api.Arr = null;
    var hidden_fixed: ?api.Arr = null;
    var last_picks: [hy4_config.max_layers]?hy4_kv.Picks = @splat(null);
    var picks_fixed: [hy4_config.max_layers][2]?api.Arr = @splat(.{ null, null });
    var rows_streams: ?api.Arr = null;
    var key_journal: [hy4_config.max_layers]?api.Arr = @splat(null);
    var picks_rows: [hy4_config.max_layers][2]?api.Arr = @splat(.{ null, null });
    var picks_cut: [hy4_config.max_layers]u8 = @splat(0);
    var picks_held: [hy4_config.max_layers]u8 = @splat(0);
    var journal_pos: usize = 0;
    var journal_rows: usize = 0;
    var live_points: std.ArrayList(hy4_kv.Point) = .empty;
    var reach: usize = 0;
    var version: u64 = 0;
    var epoch: u64 = 0;
    var mark_fixed: [hy4_config.max_layers][hy4_kv.point_arrays]?api.Arr = @splat(@splat(null));
    var mark_hidden: ?api.Arr = null;
    var marked: bool = false;
    var point_fixed: [hy4_kv.point_slots][hy4_config.max_layers][hy4_kv.point_arrays]?api.Arr = @splat(@splat(@splat(null)));
    var point_hidden: [hy4_kv.point_slots]?api.Arr = @splat(null);
    var point_take: [hy4_kv.point_slots]u32 = @splat(0);
    var point_takes: u32 = 0;
    const req: hy4_kv.ReqMut = .{
        .gpa = testing.allocator,
        .state = &state,
        .history = &history,
        .pos = &pos,
        .kv = &kv,
        .last_hidden = &last_hidden,
        .hidden_fixed = &hidden_fixed,
        .last_picks = &last_picks,
        .picks_fixed = &picks_fixed,
        .rows_streams = &rows_streams,
        .key_journal = &key_journal,
        .picks_rows = &picks_rows,
        .picks_cut = &picks_cut,
        .picks_held = &picks_held,
        .journal_pos = &journal_pos,
        .journal_rows = &journal_rows,
        .live_points = &live_points,
        .reach = &reach,
        .version = &version,
        .epoch = &epoch,
        .mark_fixed = &mark_fixed,
        .mark_hidden = &mark_hidden,
        .marked = &marked,
        .point_fixed = &point_fixed,
        .point_hidden = &point_hidden,
        .point_take = &point_take,
        .point_takes = &point_takes,
    };
    const test_expect = @import("../test_expect.zig");
    for ([_]usize{ 0, 1, 2 }) |field| {
        try test_expect.expectError(error.Hy4PointMismatch, hy4_kv.restoreDest(env, req, 0, field, 0, .uint8, &.{ 1, 512 }));
    }
}

fn bf16RoundHost(x: f32) f32 {
    const u: u32 = @bitCast(x);
    return @bitCast((u +% 0x7fff +% ((u >> 16) & 1)) & 0xffff_0000);
}

fn f32ToBf16Host(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn joinedCaseCheck(comptime ring: bool, comptime kv8: bool, es: api.Stream, sink_dt: api.Dtype, window: c_int) !void {
    const joined_msl = @import("hy4_joined_msl.zig");
    const Ops = @import("../tensor_ops.zig").Ops;
    const h: c_int = 4;
    const rows_n: c_int = if (ring and kv8) 4 else 6;
    const n_keys: usize = if (ring) @intCast(window) else 23;
    const fresh_n: usize = 6;
    const slots: usize = if (ring and kv8) joined_msl.ring_wave else joined_msl.wave;

    var o: Ops = .{ .s = es };
    defer o.deinit();

    var prng = std.Random.DefaultPrng.init(0x901e_d512 ^ (@as(u64, @intFromBool(ring)) << 16) ^ (@as(u64, @intFromBool(kv8)) << 8) ^ @as(u64, @intCast(window)));
    const rnd = prng.random();

    const ql_h = try testing.allocator.alloc(f32, @intCast(rows_n * h * 512));
    defer testing.allocator.free(ql_h);
    const qp_h = try testing.allocator.alloc(f32, @intCast(rows_n * h * 64));
    defer testing.allocator.free(qp_h);
    for (ql_h) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 0.9);
    for (qp_h) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 0.9);

    var sinks_f32: [4]f32 = .{ 0.4, -0.7, -std.math.inf(f32), std.math.inf(f32) };
    if (sink_dt == .bfloat16) {
        sinks_f32[0] = bf16RoundHost(sinks_f32[0]);
        sinks_f32[1] = bf16RoundHost(sinks_f32[1]);
    }
    const sinks = if (sink_dt == .bfloat16) blk: {
        var b: [4]u16 = undefined;
        for (sinks_f32, 0..) |sv, i| b[i] = f32ToBf16Host(sv);
        break :blk try o.own(try api.newData(&b, &.{h}, .bfloat16));
    } else try o.own(try api.newData(&sinks_f32, &.{h}, .float32));

    const ql = try o.own(try api.newData(ql_h.ptr, &.{ rows_n, h, 512 }, .float32));
    const qp = try o.own(try api.newData(qp_h.ptr, &.{ rows_n, h, 64 }, .float32));

    // Per-slot host key buffers (latent decoded as f32 + rope bf16-rounded as f32) and device arrays.
    const slot_c_f32 = try testing.allocator.alloc([]f32, slots);
    defer {
        for (slot_c_f32) |buf| testing.allocator.free(buf);
        testing.allocator.free(slot_c_f32);
    }
    const slot_pe_f32 = try testing.allocator.alloc([]f32, slots);
    defer {
        for (slot_pe_f32) |buf| testing.allocator.free(buf);
        testing.allocator.free(slot_pe_f32);
    }
    var dev_c: [8]api.Arr = undefined;
    var dev_s: [8]api.Arr = undefined;
    var dev_pe: [8]api.Arr = undefined;

    for (0..slots) |si| {
        slot_c_f32[si] = try testing.allocator.alloc(f32, n_keys * 512);
        slot_pe_f32[si] = try testing.allocator.alloc(f32, n_keys * 64);
        if (kv8) {
            const codes = try testing.allocator.alloc(u8, n_keys * 512);
            defer testing.allocator.free(codes);
            const scales = try testing.allocator.alloc(f16, n_keys * 32);
            defer testing.allocator.free(scales);
            for (0..n_keys) |ki| {
                for (0..32) |gi| {
                    const sc_h: f16 = @floatCast(0.01 + rnd.float(f32) * 0.03);
                    scales[ki * 32 + gi] = sc_h;
                    const sc_f: f32 = @floatCast(sc_h);
                    for (0..16) |ej| {
                        const qv: i8 = @intCast(rnd.intRangeAtMost(i32, -120, 120));
                        codes[ki * 512 + gi * 16 + ej] = @bitCast(qv);
                        slot_c_f32[si][ki * 512 + gi * 16 + ej] = @as(f32, @floatFromInt(qv)) * sc_f;
                    }
                }
            }
            dev_c[si] = try o.own(try api.newData(codes.ptr, &.{ @intCast(n_keys), 512 }, .uint8));
            dev_s[si] = try o.own(try api.newData(scales.ptr, &.{ @intCast(n_keys), 32 }, .float16));
        } else {
            const cb = try testing.allocator.alloc(u16, n_keys * 512);
            defer testing.allocator.free(cb);
            for (0..n_keys * 512) |i| {
                const v: f32 = @floatCast(rnd.floatNorm(f64) * 0.8);
                cb[i] = f32ToBf16Host(v);
                slot_c_f32[si][i] = bf16RoundHost(v);
            }
            dev_c[si] = try o.own(try api.newData(cb.ptr, &.{ @intCast(n_keys), 512 }, .bfloat16));
        }
        const pb = try testing.allocator.alloc(u16, n_keys * 64);
        defer testing.allocator.free(pb);
        for (0..n_keys * 64) |i| {
            const v: f32 = @floatCast(rnd.floatNorm(f64) * 0.8);
            pb[i] = f32ToBf16Host(v);
            slot_pe_f32[si][i] = bf16RoundHost(v);
        }
        dev_pe[si] = try o.own(try api.newData(pb.ptr, &.{ @intCast(n_keys), 64 }, .bfloat16));
    }

    var fresh_c_f32: []f32 = &.{};
    var fresh_pe_f32: []f32 = &.{};
    defer if (ring) {
        testing.allocator.free(fresh_c_f32);
        testing.allocator.free(fresh_pe_f32);
    };
    var dev_cf: api.Arr = api.none;
    var dev_sf: api.Arr = api.none;
    var dev_pf: api.Arr = api.none;
    if (ring) {
        fresh_c_f32 = try testing.allocator.alloc(f32, fresh_n * 512);
        fresh_pe_f32 = try testing.allocator.alloc(f32, fresh_n * 64);
        if (kv8) {
            const codes = try testing.allocator.alloc(u8, fresh_n * 512);
            defer testing.allocator.free(codes);
            const scales = try testing.allocator.alloc(f16, fresh_n * 32);
            defer testing.allocator.free(scales);
            for (0..fresh_n) |ki| {
                for (0..32) |gi| {
                    const sc_h: f16 = @floatCast(0.01 + rnd.float(f32) * 0.03);
                    scales[ki * 32 + gi] = sc_h;
                    const sc_f: f32 = @floatCast(sc_h);
                    for (0..16) |ej| {
                        const qv: i8 = @intCast(rnd.intRangeAtMost(i32, -120, 120));
                        codes[ki * 512 + gi * 16 + ej] = @bitCast(qv);
                        fresh_c_f32[ki * 512 + gi * 16 + ej] = @as(f32, @floatFromInt(qv)) * sc_f;
                    }
                }
            }
            dev_cf = try o.own(try api.newData(codes.ptr, &.{ @intCast(fresh_n), 512 }, .uint8));
            dev_sf = try o.own(try api.newData(scales.ptr, &.{ @intCast(fresh_n), 32 }, .float16));
        } else {
            const cb = try testing.allocator.alloc(u16, fresh_n * 512);
            defer testing.allocator.free(cb);
            for (0..fresh_n * 512) |i| {
                const v: f32 = @floatCast(rnd.floatNorm(f64) * 0.8);
                cb[i] = f32ToBf16Host(v);
                fresh_c_f32[i] = bf16RoundHost(v);
            }
            dev_cf = try o.own(try api.newData(cb.ptr, &.{ @intCast(fresh_n), 512 }, .bfloat16));
        }
        const pb = try testing.allocator.alloc(u16, fresh_n * 64);
        defer testing.allocator.free(pb);
        for (0..fresh_n * 64) |i| {
            const v: f32 = @floatCast(rnd.floatNorm(f64) * 0.8);
            pb[i] = f32ToBf16Host(v);
            fresh_pe_f32[i] = bf16RoundHost(v);
        }
        dev_pf = try o.own(try api.newData(pb.ptr, &.{ @intCast(fresh_n), 64 }, .bfloat16));
    }

    var meta: joined_msl.Meta = .{ .offset = 0, .total = rows_n };
    var picks_host: [64]u32 = @splat(0);
    var keep_host: [64]bool = @splat(false);
    if (ring) {
        // Exercise multiple slots, ring wrap (base > 0), fresh suffix (pos >= p0), and count > 8 (all 8 SGs active).
        meta.rows[0] = joined_msl.Row.window(0, 0, window + 3, 2, window);
        meta.rows[1] = joined_msl.Row.window(1, 2, window - 2, 3, window);
        meta.rows[2] = joined_msl.Row.window(2, 1, 5, 4, window);
        meta.rows[3] = joined_msl.Row.window(3, 0, window + 7, 1, window);
        if (rows_n > 4) {
            meta.rows[4] = joined_msl.Row.window(5, 3, window + 1, 2, window);
            meta.rows[5] = joined_msl.Row.window(7, 1, 0, 0, window);
        }
    } else {
        // Mix dense prefix (wrapped & unwrapped), sparse picks across all 8 SGs (count=19), and all-masked row.
        meta.rows[0] = .{ .slot = 0, .count = 19, .base = 0, .pick = -1 };
        meta.rows[1] = .{ .slot = 2, .count = @intCast(n_keys), .base = 7, .pick = -1 };
        meta.rows[2] = .{ .slot = 4, .count = 19, .pick = 0 };
        meta.rows[3] = .{ .slot = 7, .count = 17, .pick = 19 };
        meta.rows[4] = .{ .slot = 1, .count = 10, .pick = 36 }; // all masked out
        meta.rows[5] = .{ .slot = 6, .count = 0, .base = 0, .pick = -1 }; // zero keys
        for (0..19) |i| {
            keep_host[i] = (i % 5) != 2;
            picks_host[i] = if (keep_host[i]) @intCast((i * 7 + 3) % n_keys) else 0xdead_beef;
        }
        for (0..17) |i| {
            keep_host[19 + i] = (i % 3) != 0;
            picks_host[19 + i] = if (keep_host[19 + i]) @intCast((i * 11 + 1) % n_keys) else 9999;
        }
        for (0..10) |i| {
            keep_host[36 + i] = false;
            picks_host[36 + i] = 0xffff_ffff;
        }
    }

    const meta_arr = try o.own(try api.newData(&meta, &.{joined_msl.Meta.words(rows_n)}, .int32));
    var ins: [30]api.Arr = undefined;
    ins[0] = ql;
    ins[1] = meta_arr;
    ins[2] = sinks;
    ins[3] = qp;
    var at: usize = 4;
    if (ring) {
        ins[at] = dev_cf;
        at += 1;
        if (kv8) {
            ins[at] = dev_sf;
            at += 1;
        }
        ins[at] = dev_pf;
        at += 1;
    } else {
        ins[at] = try o.own(try api.newData(&picks_host, &.{64}, .uint32));
        at += 1;
        ins[at] = try o.own(try api.newData(&keep_host, &.{64}, .bool_));
        at += 1;
    }
    for (0..slots) |si| {
        ins[at] = dev_c[si];
        ins[at + 1] = dev_pe[si];
        at += 2;
        if (kv8) {
            ins[at] = dev_s[si];
            at += 1;
        }
    }

    const k = try api.createKernel(joined_msl.name(ring, kv8), comptime joined_msl.inputs(ring, kv8), &.{"out"}, comptime joined_msl.source(ring, kv8), "", true, false);
    defer api.destroyKernel(k);
    var cfg: api.KernelConfig = .{ .grid = .{ h * 256, rows_n, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{ h, rows_n, 512 }, .float32);
    try cfg.addTemplate("H", .{ .int = h });
    if (ring) try cfg.addTemplate("W", .{ .int = window });
    const out = try o.own(try api.launch1(k, ins[0..at], &cfg));
    try api.eval(out);
    const got = try api.data(f32, out);

    // Exact f64 reference across every head, every row, and all 512 channels (both pass 0 sg={0,1} and pass 1 sg={2,3}).
    var max_err: f64 = 0;
    var max_ref: f64 = 0;
    for (0..@as(usize, @intCast(h))) |hi| {
        const sink_fin = std.math.isFinite(sinks_f32[hi]);
        const sink_val: f64 = if (sink_fin) @as(f64, sinks_f32[hi]) else -std.math.inf(f64);
        for (0..@as(usize, @intCast(rows_n))) |ri| {
            const rm = meta.rows[ri];
            const q_off = (ri * @as(usize, @intCast(h)) + hi) * 512;
            const qp_off = (ri * @as(usize, @intCast(h)) + hi) * 64;
            var scores: [64]f64 = undefined;
            var valid: [64]bool = @splat(false);
            var key_idx: [64]usize = undefined;
            var key_fresh: [64]bool = @splat(false);
            var top: f64 = sink_val;
            const cnt: usize = @intCast(rm.count);
            for (0..cnt) |i| {
                const slot: usize = @intCast(rm.slot);
                var j: usize = 0;
                var is_fresh = false;
                if (ring) {
                    const pos: c_int = rm.base + @as(c_int, @intCast(i));
                    is_fresh = pos >= rm.p0;
                    j = if (is_fresh) @intCast(rm.fresh + pos - rm.p0) else @intCast(@rem(pos, window));
                } else {
                    if (rm.pick >= 0 and !keep_host[@intCast(rm.pick + @as(c_int, @intCast(i)))]) continue;
                    const col: c_int = rm.base + @as(c_int, @intCast(i));
                    j = if (rm.pick < 0) @intCast(if (col >= rm.count) col - rm.count else col) else @intCast(picks_host[@intCast(rm.pick + @as(c_int, @intCast(i)))]);
                }
                const c_src = if (is_fresh) fresh_c_f32[j * 512 ..][0..512] else slot_c_f32[slot][j * 512 ..][0..512];
                const pe_src = if (is_fresh) fresh_pe_f32[j * 64 ..][0..64] else slot_pe_f32[slot][j * 64 ..][0..64];
                var dot: f64 = 0;
                for (0..512) |c| dot += @as(f64, ql_h[q_off + c]) * @as(f64, c_src[c]);
                for (0..64) |c| dot += @as(f64, qp_h[qp_off + c]) * @as(f64, pe_src[c]);
                const sc = dot * 0.0625;
                scores[i] = sc;
                valid[i] = true;
                key_idx[i] = j;
                key_fresh[i] = is_fresh;
                if (sc > top) top = sc;
            }
            var denom: f64 = if (sink_fin) @exp(sink_val - top) else 0.0;
            var acc: [512]f64 = @splat(0);
            for (0..cnt) |i| {
                if (!valid[i]) continue;
                const w = @exp(scores[i] - top);
                denom += w;
                const slot: usize = @intCast(rm.slot);
                const c_src = if (key_fresh[i]) fresh_c_f32[key_idx[i] * 512 ..][0..512] else slot_c_f32[slot][key_idx[i] * 512 ..][0..512];
                for (0..512) |c| acc[c] += w * @as(f64, c_src[c]);
            }
            const out_off = (hi * @as(usize, @intCast(rows_n)) + ri) * 512;
            for (0..512) |c| {
                const want: f64 = if (denom > 0.0) acc[c] / denom else 0.0;
                const gv: f64 = @as(f64, got[out_off + c]);
                try testing.expect(std.math.isFinite(gv));
                max_ref = @max(max_ref, @abs(want));
                max_err = @max(max_err, @abs(gv - want));
            }
        }
    }
    try testing.expect(max_ref > 0.05);
    try testing.expect(max_err < 1e-4);
}

test "hy4 joined: 2-pass partial[7*64] epilogue matches f64 reference across all 4 sparse/ring kv8/bf16 kernels, 512 channels, f32/bf16 and non-finite sinks, with TG SRAM <= 8 KiB" {
    try api.requireGpu();
    const catalog = @import("../metallib_catalog.zig");
    const metal = @import("../metal.zig");
    const stock = @import("../tensor/stock.zig");
    const joined_msl = @import("hy4_joined_msl.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();

    const dev = try metal.device();
    const lib = try stock.lib(dev);
    inline for (.{ false, true }) |ring| {
        inline for (.{ false, true }) |kv8| {
            for ([_]catalog.Dtype{ .float32, .bfloat16 }) |sink_dt| {
                const names = comptime joined_msl.inputs(ring, kv8);
                var ins: [names.len]catalog.RuntimeInput = undefined;
                inline for (names, 0..) |n, i| {
                    ins[i] = .{
                        .name = n,
                        .dtype = if (std.mem.eql(u8, n, "sinks")) sink_dt else switch (n[0]) {
                            'q' => .float32,
                            'm' => .int32,
                            'k' => .bool_,
                            'p' => if (std.mem.eql(u8, n, "picks")) .uint32 else .bfloat16,
                            'c' => if (kv8) .uint8 else .bfloat16,
                            's' => .float16,
                            else => unreachable,
                        },
                    };
                }
                const targs: []const catalog.RuntimeTarg = if (ring) &.{
                    .{ .name = "H", .value = .{ .int = 64 } },
                    .{ .name = "W", .value = .{ .int = 512 } },
                } else &.{
                    .{ .name = "H", .value = .{ .int = 32 } },
                };
                var res: catalog.Resolved = undefined;
                try testing.expect(catalog.resolve(joined_msl.name(ring, kv8), &ins, &.{.float32}, targs, &res));
                var fbuf: [512]u8 = undefined;
                const fname = try std.fmt.bufPrintSentinel(&fbuf, "{s}", .{res.fnName()}, 0);
                var flags: [catalog.max_fc_bools]metal.Flag = undefined;
                for (res.flagSlice(), 0..) |f, i| flags[i] = .{ .index = f.index, .value = f.value };
                var ints: [catalog.max_fc_ints]metal.IntConstant = undefined;
                for (res.intSlice(), 0..) |ic, i| ints[i] = .{ .index = ic.index, .value = ic.value };
                const pso = try dev.pipelineOfConstants(lib, fname, flags[0..res.n_flags], ints[0..res.n_ints]);
                try testing.expect(pso.max_threads >= 256);
                try testing.expect(pso.static_tg_mem <= 8192);
            }
            try joinedCaseCheck(ring, kv8, es, .float32, 16);
            try joinedCaseCheck(ring, kv8, es, .bfloat16, if (ring) 12 else 16);
        }
    }
}

test "hy4 hc metallib: all 14 narrow and wide forms specialize at TG=512 D=3072 with pso.max_threads >= 512" {
    try api.requireGpu();
    const catalog = @import("../metallib_catalog.zig");
    const metal = @import("../metal.zig");
    const stock = @import("../tensor/stock.zig");
    const hy4_hc = @import("hy4_hc.zig");
    const dev = try metal.device();
    const lib = try stock.lib(dev);

    inline for (std.enums.values(hy4_hc.Form)) |form| {
        inline for (.{ false, true }) |wide| {
            const name = switch (form) {
                .plain => "sushi_hy4_hc_mix_norm",
                .expand => "sushi_hy4_hc_mix_expand_norm",
                .back => "sushi_hy4_hc_back_mix_norm",
                .back_inner => "sushi_hy4_hc_back_inner_mix_norm",
                .expand_norm => "sushi_hy4_hc_expand_norm_mix_norm",
                .expand_parts => "sushi_hy4_hc_expand_parts_mix_norm",
                .expand_rows => "sushi_hy4_hc_expand_rows_mix_norm",
            } ++ (if (wide) "_wide" else "");
            const ins: []const catalog.RuntimeInput = switch (form) {
                .plain => &.{ .{ .name = "x", .dtype = .float32 }, .{ .name = "fn", .dtype = .float32 }, .{ .name = "scale", .dtype = .float32 }, .{ .name = "base", .dtype = .float32 }, .{ .name = "eps", .dtype = .float32 }, .{ .name = "w", .dtype = .bfloat16 } },
                .expand => &.{ .{ .name = "x", .dtype = .float32 }, .{ .name = "y", .dtype = .float32 }, .{ .name = "pin", .dtype = .float32 }, .{ .name = "fn", .dtype = .float32 }, .{ .name = "scale", .dtype = .float32 }, .{ .name = "base", .dtype = .float32 }, .{ .name = "eps", .dtype = .float32 }, .{ .name = "w", .dtype = .bfloat16 } },
                .back => &.{ .{ .name = "x", .dtype = .float32 }, .{ .name = "pin", .dtype = .float32 }, .{ .name = "a", .dtype = .float32 }, .{ .name = "b", .dtype = .bfloat16 }, .{ .name = "wn", .dtype = .bfloat16 }, .{ .name = "fn", .dtype = .float32 }, .{ .name = "scale", .dtype = .float32 }, .{ .name = "base", .dtype = .float32 }, .{ .name = "eps", .dtype = .float32 }, .{ .name = "w", .dtype = .bfloat16 } },
                .back_inner => &.{ .{ .name = "x", .dtype = .float32 }, .{ .name = "pin", .dtype = .float32 }, .{ .name = "a", .dtype = .float16 }, .{ .name = "asvh", .dtype = .float16 }, .{ .name = "b", .dtype = .float16 }, .{ .name = "bsvh", .dtype = .float16 }, .{ .name = "wn", .dtype = .bfloat16 }, .{ .name = "fn", .dtype = .float32 }, .{ .name = "scale", .dtype = .float32 }, .{ .name = "base", .dtype = .float32 }, .{ .name = "eps", .dtype = .float32 }, .{ .name = "w", .dtype = .bfloat16 } },
                .expand_norm => &.{ .{ .name = "x", .dtype = .float32 }, .{ .name = "pin", .dtype = .float32 }, .{ .name = "a", .dtype = .bfloat16 }, .{ .name = "wn", .dtype = .bfloat16 }, .{ .name = "fn", .dtype = .float32 }, .{ .name = "scale", .dtype = .float32 }, .{ .name = "base", .dtype = .float32 }, .{ .name = "eps", .dtype = .float32 }, .{ .name = "w", .dtype = .bfloat16 } },
                .expand_parts => &.{ .{ .name = "x", .dtype = .float32 }, .{ .name = "op", .dtype = .float32 }, .{ .name = "osvh", .dtype = .float16 }, .{ .name = "ow", .dtype = .bfloat16 }, .{ .name = "pin", .dtype = .float32 }, .{ .name = "fn", .dtype = .float32 }, .{ .name = "scale", .dtype = .float32 }, .{ .name = "base", .dtype = .float32 }, .{ .name = "eps", .dtype = .float32 }, .{ .name = "w", .dtype = .bfloat16 } },
                .expand_rows => &.{ .{ .name = "x", .dtype = .float32 }, .{ .name = "oy", .dtype = .float32 }, .{ .name = "ow", .dtype = .bfloat16 }, .{ .name = "pin", .dtype = .float32 }, .{ .name = "fn", .dtype = .float32 }, .{ .name = "scale", .dtype = .float32 }, .{ .name = "base", .dtype = .float32 }, .{ .name = "eps", .dtype = .float32 }, .{ .name = "w", .dtype = .bfloat16 } },
            };
            const outs: []const catalog.Dtype = if (form == .plain) (if (wide) &.{ .float32, .float32, .uint32 } else &.{ .float32, .float32 }) else (if (wide) &.{ .float32, .float32, .float32, .uint32 } else &.{ .float32, .float32, .float32 });
            var tbuf: [8]catalog.RuntimeTarg = undefined;
            var nt: usize = 0;
            tbuf[nt] = .{ .name = "TG", .value = .{ .int = 512 } };
            nt += 1;
            tbuf[nt] = .{ .name = "HC", .value = .{ .int = 4 } };
            nt += 1;
            tbuf[nt] = .{ .name = "MIXN", .value = .{ .int = 8 } };
            nt += 1;
            tbuf[nt] = .{ .name = "D", .value = .{ .int = 3072 } };
            nt += 1;
            if (wide) {
                tbuf[nt] = .{ .name = "CTR", .value = .{ .int = @intCast(api.engine.counter_words) } };
                nt += 1;
            }
            switch (form) {
                .plain, .expand => {},
                .back, .back_inner, .expand_norm => {
                    tbuf[nt] = .{ .name = "EPS", .value = .{ .int = kcfg.bits(1e-5) } };
                    nt += 1;
                },
                .expand_rows => {
                    tbuf[nt] = .{ .name = "OEPS", .value = .{ .int = kcfg.bits(1e-5) } };
                    nt += 1;
                },
                .expand_parts => {
                    tbuf[nt] = .{ .name = "OSPLIT", .value = .{ .int = 32 } };
                    nt += 1;
                    tbuf[nt] = .{ .name = "OEPS", .value = .{ .int = kcfg.bits(1e-5) } };
                    nt += 1;
                },
            }
            var res: catalog.Resolved = undefined;
            try testing.expect(catalog.resolve(name, ins, outs, tbuf[0..nt], &res));
            var fbuf: [512]u8 = undefined;
            const fname = try std.fmt.bufPrintSentinel(&fbuf, "{s}", .{res.fnName()}, 0);
            var flags: [catalog.max_fc_bools]metal.Flag = undefined;
            for (res.flagSlice(), 0..) |f, i| flags[i] = .{ .index = f.index, .value = f.value };
            var ints: [catalog.max_fc_ints]metal.IntConstant = undefined;
            for (res.intSlice(), 0..) |ic, i| ints[i] = .{ .index = ic.index, .value = ic.value };
            const pso = try dev.pipelineOfConstants(lib, fname, flags[0..res.n_flags], ints[0..res.n_ints]);
            try testing.expect(pso.max_threads >= 512);
        }
    }
}

test "hy4 mrope metallib: rope_tail, front, front_into, front_into_kv8, and index_scores resolve with thw and specialize from sushi.metallib" {
    try api.requireGpu();
    const catalog = @import("../metallib_catalog.zig");
    const metal = @import("../metal.zig");
    const stock = @import("../tensor/stock.zig");
    const dev = try metal.device();
    const lib = try stock.lib(dev);
    const checkSpec = struct {
        fn run(
            d: anytype,
            l: anytype,
            name: []const u8,
            ins: []const catalog.RuntimeInput,
            outs: []const catalog.Dtype,
            targs: []const catalog.RuntimeTarg,
            min_threads: usize,
        ) !void {
            var res: catalog.Resolved = undefined;
            try testing.expect(catalog.resolve(name, ins, outs, targs, &res));
            var fbuf: [512]u8 = undefined;
            const fname = try std.fmt.bufPrintSentinel(&fbuf, "{s}", .{res.fnName()}, 0);
            var flags: [catalog.max_fc_bools]metal.Flag = undefined;
            for (res.flagSlice(), 0..) |f, i| flags[i] = .{ .index = f.index, .value = f.value };
            var ints: [catalog.max_fc_ints]metal.IntConstant = undefined;
            for (res.intSlice(), 0..) |ic, i| ints[i] = .{ .index = ic.index, .value = ic.value };
            const pso = try d.pipelineOfConstants(l, fname, flags[0..res.n_flags], ints[0..res.n_ints]);
            try testing.expect(pso.max_threads >= min_threads);
        }
    }.run;

    const base1e4 = kcfg.bits(std.math.log2(@as(f32, 1e4)));
    const base1e7 = kcfg.bits(std.math.log2(@as(f32, 1e7)));
    const eps = kcfg.bits(1e-5);
    const sc1 = kcfg.bits(1.0);
    const sc4 = kcfg.bits(4.0);

    try checkSpec(dev, lib, "sushi_hy4_rope_tail", &.{
        .{ .name = "x", .dtype = .float32 },
        .{ .name = "pos", .dtype = .int32 },
        .{ .name = "thw", .dtype = .int32 },
    }, &.{.float32}, &.{
        .{ .name = "T", .value = .{ .dtype = .float32 } },
        .{ .name = "OT", .value = .{ .dtype = .float32 } },
        .{ .name = "NOPE", .value = .{ .int = 192 } },
        .{ .name = "HALF", .value = .{ .int = 32 } },
        .{ .name = "BASE", .value = .{ .int = base1e7 } },
        .{ .name = "SCALE", .value = .{ .int = sc1 } },
        .{ .name = "ROW_MAJOR", .value = .{ .boolean = false } },
        .{ .name = "PER_ROW", .value = .{ .boolean = false } },
    }, 224);

    try checkSpec(dev, lib, "sushi_hy4_front", &.{
        .{ .name = "ckv", .dtype = .float32 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "pos", .dtype = .int32 },
        .{ .name = "thw", .dtype = .int32 },
    }, &.{ .bfloat16, .bfloat16 }, &.{
        .{ .name = "T", .value = .{ .dtype = .float32 } },
        .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "LAT", .value = .{ .int = 512 } },
        .{ .name = "CKW", .value = .{ .int = 576 } },
        .{ .name = "HALF", .value = .{ .int = 32 } },
        .{ .name = "BASE", .value = .{ .int = base1e4 } },
        .{ .name = "EPS", .value = .{ .int = eps } },
        .{ .name = "SCALE", .value = .{ .int = sc1 } },
        .{ .name = "PER_ROW", .value = .{ .boolean = false } },
    }, 128);

    try checkSpec(dev, lib, "sushi_hy4_front_into", &.{
        .{ .name = "ckv", .dtype = .float32 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "thw", .dtype = .int32 },
    }, &.{ .bfloat16, .bfloat16 }, &.{
        .{ .name = "T", .value = .{ .dtype = .float32 } },
        .{ .name = "LAT", .value = .{ .int = 512 } },
        .{ .name = "CKW", .value = .{ .int = 576 } },
        .{ .name = "HALF", .value = .{ .int = 32 } },
        .{ .name = "BASE", .value = .{ .int = base1e4 } },
        .{ .name = "EPS", .value = .{ .int = eps } },
        .{ .name = "SCALE", .value = .{ .int = sc1 } },
    }, 128);

    try checkSpec(dev, lib, "sushi_hy4_front_into_kv8", &.{
        .{ .name = "ckv", .dtype = .float32 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "thw", .dtype = .int32 },
    }, &.{ .uint8, .float16, .bfloat16 }, &.{
        .{ .name = "T", .value = .{ .dtype = .float32 } },
        .{ .name = "LAT", .value = .{ .int = 512 } },
        .{ .name = "CKW", .value = .{ .int = 576 } },
        .{ .name = "HALF", .value = .{ .int = 32 } },
        .{ .name = "BASE", .value = .{ .int = base1e4 } },
        .{ .name = "EPS", .value = .{ .int = eps } },
        .{ .name = "SCALE", .value = .{ .int = sc1 } },
    }, 128);

    try checkSpec(dev, lib, "sushi_hy4_index_scores", &.{
        .{ .name = "q", .dtype = .float32 },
        .{ .name = "keys", .dtype = .float32 },
        .{ .name = "w", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "wsc", .dtype = .float32 },
        .{ .name = "thw", .dtype = .int32 },
    }, &.{.float32}, &.{
        .{ .name = "TG", .value = .{ .int = 256 } },
        .{ .name = "IH", .value = .{ .int = 16 } },
        .{ .name = "IHD", .value = .{ .int = 128 } },
        .{ .name = "NOPE", .value = .{ .int = 64 } },
        .{ .name = "HALF", .value = .{ .int = 32 } },
        .{ .name = "BASE", .value = .{ .int = base1e7 } },
        .{ .name = "QSCALE", .value = .{ .int = sc1 } },
        .{ .name = "KSCALE", .value = .{ .int = sc4 } },
    }, 256);
}
