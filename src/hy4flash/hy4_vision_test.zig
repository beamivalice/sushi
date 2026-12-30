//! Zero-MLX tests for Hy4.1-flash vision (`hy4_vision`, `hy4_encode_plan`, `hy4_media`),
//! `VisionStages` leak-safety (#1446), and `vision_emb_cache` LRU hit/miss integration.
const std = @import("std");
const testing = std.testing;
const api = @import("../tensor/api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const matmul = @import("../tensor/matmul.zig");
const vision_emb_cache = @import("../vision_emb_cache.zig");
const hy4_config = @import("hy4_config.zig");
const hy4_census = @import("hy4_census.zig");
const hy4_ledger = @import("hy4_ledger.zig");
const hy4_vision = @import("hy4_vision.zig");
const hy4_encode_plan = @import("hy4_encode_plan.zig");
const hy4_media = @import("hy4_media.zig");

test "hy4 vision: fillPositionsGrid SIMD matches scalar bit-for-bit" {
    const a = testing.allocator;
    const scalar = struct {
        fn run(edge: u32, ys: []const hy4_vision.Tap, xs: []const hy4_vision.Tap, idx: []u32, wts: []f32) void {
            const n = ys.len * xs.len;
            for (0..ys.len) |i| for (0..xs.len) |j| {
                const p = i * xs.len + j;
                const y = ys[i];
                const x = xs[j];
                const corners = [4][2]u32{ .{ y.lo, x.lo }, .{ y.lo, x.hi }, .{ y.hi, x.lo }, .{ y.hi, x.hi } };
                const weights = [4]f32{ (1 - y.t) * (1 - x.t), (1 - y.t) * x.t, y.t * (1 - x.t), y.t * x.t };
                for (corners, weights, 0..) |c, wt, k| {
                    idx[k * n + p] = 1 + c[0] * edge + c[1];
                    wts[k * n + p] = wt;
                }
            };
        }
    }.run;

    const Case = struct { edge: u32, gh: u32, gw: u32 };
    for ([_]Case{
        .{ .edge = 16, .gh = 0, .gw = 8 },
        .{ .edge = 16, .gh = 1, .gw = 1 },
        .{ .edge = 16, .gh = 3, .gw = 7 },
        .{ .edge = 16, .gh = 8, .gw = 8 },
        .{ .edge = 32, .gh = 11, .gw = 17 },
        .{ .edge = 32, .gh = 15, .gw = 31 },
    }) |c| {
        const ys = try hy4_vision.axis(a, c.gh, c.edge);
        defer a.free(ys);
        const xs = try hy4_vision.axis(a, c.gw, c.edge);
        defer a.free(xs);
        const n = @as(usize, c.gh) * c.gw;
        const want_i = try a.alloc(u32, 4 * n);
        defer a.free(want_i);
        const want_w = try a.alloc(f32, 4 * n);
        defer a.free(want_w);
        const got_i = try a.alloc(u32, 4 * n);
        defer a.free(got_i);
        const got_w = try a.alloc(f32, 4 * n);
        defer a.free(got_w);
        scalar(c.edge, ys, xs, want_i, want_w);
        try hy4_vision.fillPositionsGrid(a, c.edge, ys, xs, got_i, got_w);
        try testing.expectEqualSlices(u32, want_i, got_i);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_w), std.mem.sliceAsBytes(got_w));
    }
}

test "hy4 vision: positionEdge validates class-token plus square grid" {
    try testing.expectEqual(@as(?u32, null), hy4_vision.positionEdge(0));
    try testing.expectEqual(@as(?u32, null), hy4_vision.positionEdge(1));
    try testing.expectEqual(@as(?u32, 3), hy4_vision.positionEdge(10));
    try testing.expectEqual(@as(?u32, null), hy4_vision.positionEdge(11));
    try testing.expectEqual(@as(?u32, 32), hy4_vision.positionEdge(32 * 32 + 1));
    try testing.expectEqual(@as(?u32, 64), hy4_vision.positionEdge(64 * 64 + 1));
}

test "hy4 vision: encodeHeldBytes accounts for BF16 split-K NAX partials and matches empty grid" {
    const v: hy4_config.Vision = .{
        .hidden = 1152,
        .inter = 4304,
        .heads = 16,
        .layers = 27,
        .patch = 16,
        .merge = 2,
        .out_hidden = 3072,
    };
    try testing.expectEqual(@as(u32, 128), hy4_vision.attn_query_rows);
    try testing.expectEqual(@as(u32, 2048), hy4_vision.mlp_chunk_rows);
    try testing.expectEqual(@as(u64, 0), try hy4_vision.encodeHeldBytes(v, 64, 0, 0));
    const held = try hy4_vision.encodeHeldBytes(v, hy4_vision.attn_query_rows, 32, 32);
    const parts = matmul.splitKNaxPartialsBytesMost(64, 3072, 1152 * 4);
    try testing.expect(held >= parts);
    try testing.expect(held > 0);
    // Sub-cell grids (`cells == 0`, e.g. 1x1 with merge=2) must never divide by zero.
    try testing.expect((try hy4_vision.encodeHeldBytes(v, hy4_vision.attn_query_rows, 1, 1)) > 0);
    // Full 4.19MP (128x128 patches = 16,384) chunked encode Replay sums per-pool-class high-water
    // marks across embed (~402 MiB), attention (~946 MiB), chunked MLP (~1,258 MiB), and chunked
    // merger (~1,650 MiB total = 1.61 GiB), down ~3x from >4.5 GiB pre-M-06 while strictly covering
    // attention `flat` + chunked MLP/merger pool classes.
    const held_4mp = try hy4_vision.encodeHeldBytes(v, hy4_vision.attn_query_rows, 128, 128);
    try testing.expect(held_4mp > (1400 << 20) and held_4mp < (1900 << 20));
    try testing.expect(held_4mp > held);
}

test "hy4 vision: Stages clear resets handles safely without double-free (#1446)" {
    var slots = [_]api.Arr{ api.empty(), api.empty() };
    var st: hy4_vision.Stages = .{ .embed = api.empty(), .blocks = &slots };
    st.clear();
    try testing.expect(st.embed == null);
    for (st.blocks) |b| try testing.expect(b.ctx == null);
    st.deinit();
    st.deinit();
}

test "hy4 vision: imageRows and media probeGrids cover all cell classes" {
    try testing.expectEqual(@as(usize, 4 * (6 + 1)), hy4_media.imageRows(2, 8, 12));
    var c = try hy4_config.parseText(hy4_config.release_file);
    _ = &c;
    const v = c.vision.?;
    var t: hy4_vision.Tower = undefined;
    t.v = v;
    t.attn_rows = hy4_vision.attn_query_rows;
    const m = v.merge;
    const most: u64 = 1024;
    const grids = try hy4_encode_plan.probeGrids(testing.allocator, &t, most);
    defer testing.allocator.free(grids);
    try testing.expect(grids.len > 0);
    for (grids) |g| {
        try testing.expect(@as(u64, g.h) * g.w <= most);
        try testing.expectEqual(@as(u32, 0), g.h % m);
        try testing.expectEqual(@as(u32, 0), g.w % m);
    }
    var seen_vec = false;
    var seen_max = false;
    for (grids) |g| {
        if (g.w == m and g.h / m == 1) seen_vec = true;
        if (@as(u64, g.h) * g.w == most) seen_max = true;
    }
    try testing.expect(seen_vec and seen_max);
}

test "hy4 vision: vision_emb_cache LRU hit, miss, and content-key separation" {
    var cache = vision_emb_cache.VisionEmbCache.init(testing.allocator, 1024 * 1024);
    defer cache.deinit();
    const px_a = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const px_b = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 9 };
    const k_a = vision_emb_cache.keyDecoded(16, 16, &px_a);
    const k_b = vision_emb_cache.keyDecoded(16, 16, &px_b);
    const k_enc = vision_emb_cache.keyEncoded(16, 16, &px_a);
    try testing.expect(!std.mem.eql(u8, &k_a, &k_b));
    try testing.expect(!std.mem.eql(u8, &k_a, &k_enc));
    try testing.expect(cache.get(k_a) == null);

    const payload = [_]u8{ 0x10, 0x20, 0x30, 0x40 };
    cache.putCopy(k_a, 1, 1, 10, &payload);
    const hit = cache.get(k_a) orelse return error.ExpectedCacheHit;
    try testing.expectEqual(@as(u32, 1), hit.rows);
    try testing.expectEqualSlices(u8, &payload, hit.bytes);
    try testing.expect(cache.get(k_b) == null);
    try testing.expect(cache.get(k_enc) == null);
}

test "hy4 vision: census accepts FAST8 .scales and rejects invalid vit tensors" {
    const c = try hy4_config.parseText(hy4_config.release_config);
    const accepted = [_][]const u8{
        "vit.layers.0.self_attn.q_proj.scales",
        "vit.layers.0.self_attn.k_proj.scales",
        "vit.layers.0.self_attn.v_proj.scales",
        "vit.layers.0.self_attn.o_proj.scales",
        "vit.layers.26.mlp.dense_h_to_4h.scales",
        "vit.layers.26.mlp.dense_4h_to_h.scales",
        "vit.embeddings.position_embedding.weight",
        "vit.perceive.proj.0.weight",
    };
    for (accepted) |name| {
        try testing.expectEqual(hy4_census.Role.vision, (try hy4_census.roleOf(&c, name)).role);
    }
    try testing.expect(hy4_census.isVisionFast8Scale("vit.layers.0.mlp.dense_4h_to_h.scales"));
    try testing.expect(!hy4_census.isVisionFast8Scale("vit.perceive.proj.0.scales"));

    const rejected = [_][]const u8{
        "vit.layers.27.self_attn.q_proj.scales",
        "vit.layers.0.input_layernorm.scales",
        "vit.layers.0.self_attn.q_proj.bias.scales",
        "vit.embeddings.position_embedding.scales",
        "vit.perceive.proj.0.scales",
        "vit.perceive.proj.2.scales",
        "vit.unknown.weight",
    };
    for (rejected) |name| {
        try @import("../test_expect.zig").expectError(error.UnknownHy4Tensor, hy4_census.roleOf(&c, name));
    }
}

test "hy4 vision: ledger bills exact BF16 and FAST8 resident bytes" {
    const c = try hy4_config.parseText(hy4_config.release_config);
    const v = c.vision.?;
    const bf16_bytes = hy4_ledger.visionResidentBytesDefault(v, .bf16);
    const fast8_bytes = hy4_ledger.visionResidentBytesDefault(v, .fast8);
    try testing.expectEqual(@as(u64, 933_258_720), bf16_bytes);
    try testing.expectEqual(@as(u64, 530_127_552), fast8_bytes);
    try testing.expectEqual(@as(u64, 403_131_168), bf16_bytes - fast8_bytes);
    try testing.expect(hy4_ledger.encodeArenaBytesFor(&c, v, 1024, .fast8) > 0);
    try testing.expect(hy4_ledger.encodeArenaBytesFor(&c, v, 1024, .bf16) > 0);
}

fn testSm64Sign(k: usize) f32 {
    var z: u64 = @as(u64, k) +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z ^= z >> 31;
    return if ((z & 1) != 0) -1.0 else 1.0;
}

fn testFwht128(x: *[128]f32) void {
    inline for (.{ 1, 2, 4, 8, 16, 32, 64 }) |stride| {
        const V = @Vector(stride, f32);
        var j: usize = 0;
        while (j < 128) : (j += 2 * stride) {
            const a: V = x[j..][0..stride].*;
            const b: V = x[j + stride ..][0..stride].*;
            x[j..][0..stride].* = a + b;
            x[j + stride ..][0..stride].* = a - b;
        }
    }
}

fn encodeTestFast8Basis(a: std.mem.Allocator, w_basis: []const f32, basis_rows: usize, k: usize, k_pad: usize) !struct { codes: []i8, scales: []f16 } {
    const groups = k_pad / 128;
    const signs = try a.alloc(f32, k_pad);
    defer a.free(signs);
    for (signs, 0..) |*s, col| s.* = testSm64Sign(col);

    const codes = try a.alloc(i8, basis_rows * k_pad);
    errdefer a.free(codes);
    const scales = try a.alloc(f16, groups * basis_rows);
    errdefer a.free(scales);
    const inv_sqrt128: f32 = 0.08838834764831845;
    for (0..basis_rows) |row| {
        const w_row = w_basis[row * k ..][0..k];
        const c_row = codes[row * k_pad ..][0..k_pad];
        for (0..groups) |g| {
            const col0 = g * 128;
            var blk: [128]f32 = undefined;
            for (0..128) |i| {
                const col = col0 + i;
                const val: f32 = if (col < k) w_row[col] else 0.0;
                blk[i] = val * signs[col];
            }
            testFwht128(&blk);
            var peak: f32 = 0.0;
            for (&blk) |*v| {
                v.* *= inv_sqrt128;
                peak = @max(peak, @abs(v.*));
            }
            const sc: f16 = if (peak == 0) 0 else @floatCast(@max(peak / 127.0, 0x1p-14));
            scales[g * basis_rows + row] = sc;
            const inv_sc: f32 = if (sc == 0) 1.0 else @as(f32, @floatCast(sc));
            for (0..128) |i| {
                const z = blk[i] / inv_sc;
                const q = @min(@round(@abs(z)), 127.0);
                c_row[col0 + i] = @intFromFloat(if (z < 0) -q else q);
            }
        }
    }
    return .{ .codes = codes, .scales = scales };
}

fn prewarmVisionLinearProjPipelines() void {
    const manifest = @import("../pipeline_manifest.zig");
    const metal = @import("../metal.zig");
    const nax_gate = @import("../nax_gate.zig");
    const pipeline_cache = @import("../tensor/pipeline_cache.zig");
    const resolve_abi = @import("../metallib_resolve_abi.zig");

    const max_custom = 16;
    const max_recipes = max_custom + 2;
    var resolved: [max_custom]resolve_abi.Resolved = undefined;
    var flags: [max_recipes][resolve_abi.max_fc_bools]metal.Flag = undefined;
    var ints: [max_recipes][resolve_abi.max_fc_ints]metal.IntConstant = undefined;
    var recipes: [max_recipes]manifest.Recipe = undefined;
    var n_custom: usize = 0;
    var n_recipes: usize = 0;

    const addCustom = struct {
        fn call(
            name: []const u8,
            ins: []const resolve_abi.RuntimeInput,
            outs: []const resolve_abi.Dtype,
            targs: []const resolve_abi.RuntimeTarg,
            res_buf: *[max_custom]resolve_abi.Resolved,
            flag_buf: *[max_recipes][resolve_abi.max_fc_bools]metal.Flag,
            int_buf: *[max_recipes][resolve_abi.max_fc_ints]metal.IntConstant,
            rec_buf: *[max_recipes]manifest.Recipe,
            ci: *usize,
            ri: *usize,
        ) void {
            if (ci.* >= max_custom or ri.* >= max_recipes) return;
            const res = &res_buf[ci.*];
            if (!resolve_abi.resolve(name, ins, outs, targs, res)) return;
            const fslot = &flag_buf[ri.*];
            for (res.flagSlice(), 0..) |f, i| fslot[i] = .{ .index = f.index, .value = f.value };
            const islot = &int_buf[ri.*];
            for (res.intSlice(), 0..) |c, i| islot[i] = .{ .index = c.index, .value = c.value };
            rec_buf[ri.*] = .{
                .kind = .stock_flags,
                .function = res.fnName(),
                .key = res.hashKey(),
                .flags = fslot[0..res.n_flags],
                .ints = islot[0..res.n_ints],
            };
            ci.* += 1;
            ri.* += 1;
        }
    }.call;

    const act_in = [_]resolve_abi.RuntimeInput{.{ .name = "x", .dtype = .float32 }};
    const gemv_in = [_]resolve_abi.RuntimeInput{
        .{ .name = "x", .dtype = .float32 },
        .{ .name = "w", .dtype = .int8 },
        .{ .name = "sc", .dtype = .float16 },
    };
    const nax_in = [_]resolve_abi.RuntimeInput{
        .{ .name = "xq", .dtype = .int8 },
        .{ .name = "xs", .dtype = .float32 },
        .{ .name = "w", .dtype = .int8 },
        .{ .name = "sc", .dtype = .float16 },
        .{ .name = "M_size", .dtype = .int32, .scalar = true },
    };
    const sk_in = [_]resolve_abi.RuntimeInput{.{ .name = "partials", .dtype = .float32 }};
    const t_f32 = [_]resolve_abi.RuntimeTarg{.{ .name = "T", .value = .{ .dtype = .float32 } }};

    addCustom("sushi_fast8_rotate_a16", &act_in, &.{.float32}, &t_f32, &resolved, &flags, &ints, &recipes, &n_custom, &n_recipes);
    addCustom("sushi_fast8_quant_a8", &act_in, &.{ .int8, .float32 }, &t_f32, &resolved, &flags, &ints, &recipes, &n_custom, &n_recipes);

    for ([_]struct { nr: i32, bm_v: i32 }{
        .{ .nr = 1, .bm_v = 1 },
        .{ .nr = 1, .bm_v = 4 },
        .{ .nr = 4, .bm_v = 1 },
        .{ .nr = 2, .bm_v = 4 },
    }) |g| {
        const targs = [_]resolve_abi.RuntimeTarg{
            .{ .name = "T", .value = .{ .dtype = .float32 } },
            .{ .name = "OT", .value = .{ .dtype = .float32 } },
            .{ .name = "G", .value = .{ .int = 128 } },
            .{ .name = "NR", .value = .{ .int = g.nr } },
            .{ .name = "BM_V", .value = .{ .int = g.bm_v } },
            .{ .name = "GROUPED", .value = .{ .boolean = false } },
        };
        addCustom("sushi_fast8_gemv_w8a16", &gemv_in, &.{.float32}, &targs, &resolved, &flags, &ints, &recipes, &n_custom, &n_recipes);
    }

    if (nax_gate.verifyQmmNaxAvailable()) {
        for ([_]struct { bn: i32, split_k: bool }{
            .{ .bn = 32, .split_k = false },
            .{ .bn = 64, .split_k = false },
            .{ .bn = 32, .split_k = true },
        }) |v| {
            const targs = [_]resolve_abi.RuntimeTarg{
                .{ .name = "T", .value = .{ .dtype = .float32 } },
                .{ .name = "G", .value = .{ .int = 128 } },
                .{ .name = "BN", .value = .{ .int = v.bn } },
                .{ .name = "GROUPED", .value = .{ .boolean = false } },
                .{ .name = "SPLIT_K", .value = .{ .boolean = v.split_k } },
            };
            addCustom("sushi_fast8_nax_verify", &nax_in, &.{.float32}, &targs, &resolved, &flags, &ints, &recipes, &n_custom, &n_recipes);
        }
        for ([_]struct { bm: i32, aligned_mn: bool, split_k: bool }{
            .{ .bm = 32, .aligned_mn = true, .split_k = false },
            .{ .bm = 64, .aligned_mn = true, .split_k = false },
            .{ .bm = 32, .aligned_mn = false, .split_k = false },
            .{ .bm = 64, .aligned_mn = false, .split_k = false },
            .{ .bm = 32, .aligned_mn = true, .split_k = true },
            .{ .bm = 64, .aligned_mn = true, .split_k = true },
        }) |p| {
            const targs = [_]resolve_abi.RuntimeTarg{
                .{ .name = "T", .value = .{ .dtype = .float32 } },
                .{ .name = "G", .value = .{ .int = 128 } },
                .{ .name = "BN", .value = .{ .int = 64 } },
                .{ .name = "BM", .value = .{ .int = p.bm } },
                .{ .name = "ALIGNED_MN", .value = .{ .boolean = p.aligned_mn } },
                .{ .name = "HEAD", .value = .{ .boolean = false } },
                .{ .name = "GROUPED", .value = .{ .boolean = false } },
                .{ .name = "SPLIT_K", .value = .{ .boolean = p.split_k } },
            };
            addCustom("sushi_fast8_nax_prefill", &nax_in, &.{.float32}, &targs, &resolved, &flags, &ints, &recipes, &n_custom, &n_recipes);
        }
        const sk_targs = [_]resolve_abi.RuntimeTarg{
            .{ .name = "T", .value = .{ .dtype = .float32 } },
            .{ .name = "SK", .value = .{ .int = 8 } },
        };
        addCustom("sushi_fast8_splitk_reduce", &sk_in, &.{.float32}, &sk_targs, &resolved, &flags, &ints, &recipes, &n_custom, &n_recipes);

        const sk_fn = "steel_gemm_splitk_nax_nt_bfloat16_float32_bm64_bn64_bk256_wm2_wn2";
        for ([_]struct { align_n: bool, key: []const u8 }{
            .{ .align_n = true, .key = sk_fn ++ "_align_M_t_align_N_t_align_K_n" },
            .{ .align_n = false, .key = sk_fn ++ "_align_M_t_align_N_n_align_K_n" },
        }) |s| {
            flags[n_recipes][0] = .{ .index = 200, .value = true };
            flags[n_recipes][1] = .{ .index = 201, .value = s.align_n };
            recipes[n_recipes] = .{
                .kind = .stock_flags,
                .function = sk_fn,
                .key = s.key,
                .flags = flags[n_recipes][0..2],
            };
            n_recipes += 1;
        }
    }

    if (n_recipes == 0) return;
    const job = pipeline_cache.start(recipes[0..n_recipes], n_recipes) catch return;
    _ = pipeline_cache.finish(job);
}

test "hy4 vision: linearProj FAST8 GPU parity on K=1152, N=4304, and padded K=4304->4352" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);

    // Build all cold FAST8 + BF16 Split-K NAX pipelines in parallel across CPU threads
    // instead of stalling serially on Metal PSO specialization inside evalAll.
    prewarmVisionLinearProjPipelines();

    const a = testing.allocator;
    var rng = std.Random.DefaultPrng.init(0x5649_5338);
    const r = rng.random();

    const Shape = struct { name: []const u8, n: usize, k: usize, k_pad: usize };
    const shapes = [_]Shape{
        .{ .name = "attn_qkv_o", .n = 1152, .k = 1152, .k_pad = 1152 },
        .{ .name = "mlp_h_to_4h", .n = 4304, .k = 1152, .k_pad = 1152 },
        .{ .name = "mlp_4h_to_h_padded", .n = 1152, .k = 4304, .k_pad = 4352 },
    };
    const ms = [_]usize{ 1, 4, 8, 32, 64 };
    // Encode a prime-sized bank of distinct random rows (with full-width FWHT128 + K padding)
    // and tile across the release N dimension so Debug CPU encoding stays fast without weakening
    // tile-edge, scale-layout ([groups, N]), or padding coverage.
    const basis_rows: usize = 61;

    var max_k: usize = 0;
    for (shapes) |sh| max_k = @max(max_k, sh.k);
    const x_pool = try a.alloc(f32, 64 * max_k);
    defer a.free(x_pool);
    for (x_pool) |*v| v.* = r.float(f32) * 2.0 - 1.0;

    for (shapes) |sh| {
        const groups = sh.k_pad / 128;
        const w_basis_f32 = try a.alloc(f32, basis_rows * sh.k);
        defer a.free(w_basis_f32);
        const w_basis_bf16 = try a.alloc(u16, basis_rows * sh.k);
        defer a.free(w_basis_bf16);
        for (w_basis_f32, w_basis_bf16) |*wf, *wb| {
            const raw = (r.float(f32) * 2.0 - 1.0) * 0.05;
            const u: u32 = @bitCast(raw);
            const lsb = (u >> 16) & 1;
            const bits: u16 = @intCast((u +% (0x7fff + lsb)) >> 16);
            wb.* = bits;
            wf.* = @bitCast(@as(u32, bits) << 16);
        }
        const enc_basis = try encodeTestFast8Basis(a, w_basis_f32, basis_rows, sh.k, sh.k_pad);
        defer a.free(enc_basis.codes);
        defer a.free(enc_basis.scales);

        const w_bf16 = try a.alloc(u16, sh.n * sh.k);
        defer a.free(w_bf16);
        const codes = try a.alloc(i8, sh.n * sh.k_pad);
        defer a.free(codes);
        const scales = try a.alloc(f16, groups * sh.n);
        defer a.free(scales);

        for (0..sh.n) |row| {
            const ri = (row * 13 + (row >> 5)) % basis_rows;
            @memcpy(w_bf16[row * sh.k ..][0..sh.k], w_basis_bf16[ri * sh.k ..][0..sh.k]);
            @memcpy(codes[row * sh.k_pad ..][0..sh.k_pad], enc_basis.codes[ri * sh.k_pad ..][0..sh.k_pad]);
        }
        for (0..groups) |g| {
            const src_sc = enc_basis.scales[g * basis_rows ..][0..basis_rows];
            const dst_sc = scales[g * sh.n ..][0..sh.n];
            for (dst_sc, 0..) |*sc, row| sc.* = src_sc[(row * 13 + (row >> 5)) % basis_rows];
        }

        const scope = api.enter(api.stream());
        defer scope.end();
        const w_ref = try api.newData(w_bf16.ptr, &.{ @intCast(sh.n), @intCast(sh.k) }, .bfloat16);
        defer api.free(w_ref);
        const w_i8 = try api.newData(codes.ptr, &.{ @intCast(sh.n), @intCast(sh.k_pad) }, .int8);
        defer api.free(w_i8);
        const sc_f16 = try api.newData(scales.ptr, &.{ @intCast(groups), @intCast(sh.n) }, .float16);
        defer api.free(sc_f16);

        // Cover W8A16 GEMV (M=1, 4) and NAX W8A8 (M=8, 32, 64) in one batched evalAll per shape.
        // Evaluate the BF16 reference once at M=64 and slice rows for smaller M to avoid
        // compiling 7 extra BF16 GEMV/Split-K PSOs and 26 redundant M=1 mmByRow dispatches.
        var o: Ops = .{ .s = api.stream() };
        defer o.deinit();
        const x_all = try o.own(try api.newData(x_pool.ptr, &.{ 64, @intCast(sh.k) }, .float32));
        const y_ref_64 = try hy4_vision.linearProj(&o, x_all, w_ref, api.empty());
        var y_fast8s: [ms.len]api.Arr = undefined;
        var to_eval: [ms.len + 1]api.Arr = undefined;
        for (ms, 0..) |m, mi| {
            const x = if (m == 64) x_all else try o.slice(x_all, 0, 0, @intCast(m));
            y_fast8s[mi] = try hy4_vision.linearProj(&o, x, w_i8, sc_f16);
            to_eval[mi] = y_fast8s[mi];
        }
        to_eval[ms.len] = y_ref_64;
        try api.evalAll(&to_eval);

        const want_all = try api.data(f32, y_ref_64);
        for (ms, 0..) |m, mi| {
            const got = try api.data(f32, y_fast8s[mi]);
            const want = want_all[0 .. m * sh.n];
            try testing.expectEqual(want.len, got.len);

            var dot: f64 = 0;
            var aa: f64 = 0;
            var bb: f64 = 0;
            var err2: f64 = 0;
            var max_err: f64 = 0;
            for (got, want) |g, ref| {
                const dg: f64 = g;
                const dr: f64 = ref;
                dot += dg * dr;
                aa += dg * dg;
                bb += dr * dr;
                err2 += (dg - dr) * (dg - dr);
                max_err = @max(max_err, @abs(dg - dr));
            }
            const cosine = dot / @sqrt(aa * bb);
            const rel_l2 = @sqrt(err2 / bb);
            try testing.expect(cosine > 0.999);
            try testing.expect(rel_l2 < 0.03);
            try testing.expect(std.math.isFinite(max_err));
        }
    }
}

/// Zig-spec-compliant Allocator wrapper that returns `addr % 4 == 1` for 1-byte-aligned requests
/// (`alignment == .@"1"`, e.g. `allocator.alloc(u8, ...)`), while honoring all `alignment > 1` requests.
const OddByteAllocator = struct {
    child: std.mem.Allocator,

    fn allocator(self: *OddByteAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{
            .alloc = allocFn,
            .resize = resizeFn,
            .remap = remapFn,
            .free = freeFn,
        } };
    }

    fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *OddByteAllocator = @ptrCast(@alignCast(ctx));
        if (alignment == .@"1") {
            const raw = self.child.rawAlloc(len + 1, .@"4", ret_addr) orelse return null;
            return raw + 1;
        }
        return self.child.rawAlloc(len, alignment, ret_addr);
    }

    fn resizeFn(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize, _: usize) bool {
        return false;
    }

    fn remapFn(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize, _: usize) ?[*]u8 {
        return null;
    }

    fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *OddByteAllocator = @ptrCast(@alignCast(ctx));
        if (alignment == .@"1") {
            const base = memory.ptr - 1;
            self.child.rawFree(base[0 .. memory.len + 1], .@"4", ret_addr);
            return;
        }
        self.child.rawFree(memory, alignment, ret_addr);
    }
};

test "hy4 vision: decodeImage handles 1-byte-aligned allocator and rejects truncated rgb slices" {
    const a = testing.allocator;
    const chat = @import("../text_chat.zig").chat;
    const vp: chat.VisionPreproc = .{
        .mode = .hy4flash,
        .patch = 16,
        .tps = 1,
        .merge = 2,
        .min_pixels = hy4_config.vision_min_pixels,
        .max_pixels = hy4_config.vision_max_pixels,
    };

    const rgb = try a.alloc(u8, 32 * 32 * 3);
    defer a.free(rgb);
    for (rgb, 0..) |*px, i| px.* = @intCast((i * 37 + 13) & 0xff);

    // 1-byte-aligned output buffer (addr % 4 == 1) must succeed without unaligned @alignCast UB/panic
    // and match the reference normal-allocator byte payload identically.
    var odd: OddByteAllocator = .{ .child = a };
    const odd_alloc = odd.allocator();
    const img_odd = hy4_media.decodeImage(odd_alloc, rgb, 32, 32, vp) orelse return error.DecodeFailed;
    defer odd_alloc.free(img_odd.pixels);
    try testing.expectEqual(@as(usize, 1), @intFromPtr(img_odd.pixels.ptr) % 4);

    const img_ref = hy4_media.decodeImage(a, rgb, 32, 32, vp) orelse return error.DecodeFailed;
    defer a.free(img_ref.pixels);
    try testing.expectEqual(img_ref.width, img_odd.width);
    try testing.expectEqual(img_ref.height, img_odd.height);
    try testing.expectEqual(img_ref.grid_h, img_odd.grid_h);
    try testing.expectEqual(img_ref.grid_w, img_odd.grid_w);
    try testing.expectEqualSlices(u8, img_ref.pixels, img_odd.pixels);

    // Truncated rgb slice (rgb.len < src_h * src_w * 3), zero dims, and dim overflow must return null cleanly.
    try testing.expect(hy4_media.decodeImage(a, rgb[0 .. 32 * 32 * 3 - 1], 32, 32, vp) == null);
    try testing.expect(hy4_media.decodeImage(a, &.{}, 32, 32, vp) == null);
    try testing.expect(hy4_media.decodeImage(a, rgb, 0, 32, vp) == null);
    try testing.expect(hy4_media.decodeImage(a, rgb, 32, 0, vp) == null);
    try testing.expect(hy4_media.decodeImage(a, &.{}, std.math.maxInt(u32), std.math.maxInt(u32), vp) == null);
}

test "hy4 vision: towerForward VisionStages owns independent refs across o.deinit, reuse, and mid-block error" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);

    const types = @import("hy4_forward_types.zig");
    const a = testing.allocator;
    const scope = api.enter(api.stream());
    defer scope.end();

    const v: hy4_config.Vision = .{
        .hidden = 8,
        .inter = 16,
        .heads = 2,
        .layers = 2,
        .patch = 2,
        .merge = 2,
        .out_hidden = 4,
    };

    const ones_8: [8]f32 = @splat(1.0);
    const zeros_8: [8]f32 = @splat(0.0);
    const zeros_16: [16]f32 = @splat(0.0);
    const zeros_32: [32]f32 = @splat(0.0);
    const zeros_4: [4]f32 = @splat(0.0);
    const pos_data: [5 * 8]f32 = @splat(0.01);
    const patch_w_bf16: [8 * 12]u16 = @splat(0x3c00); // ~0.0078125 in bf16
    const w8x8_bf16: [8 * 8]u16 = @splat(0x3c00);
    const w16x8_bf16: [16 * 8]u16 = @splat(0x3c00);
    const w8x16_bf16: [8 * 16]u16 = @splat(0x3c00);
    const w32x32_bf16: [32 * 32]u16 = @splat(0x3c00);
    const w4x32_bf16: [4 * 32]u16 = @splat(0x3c00);
    const patches_data: [4 * 12]f32 = @splat(0.25);
    const bad_i8_data: [8 * 128]i8 = @splat(0);

    const norm_w = try api.newData(&ones_8, &.{8}, .float32);
    defer api.free(norm_w);
    const bias_8 = try api.newData(&zeros_8, &.{8}, .float32);
    defer api.free(bias_8);
    const bias_16 = try api.newData(&zeros_16, &.{16}, .float32);
    defer api.free(bias_16);
    const bias_32 = try api.newData(&zeros_32, &.{32}, .float32);
    defer api.free(bias_32);
    const bias_4 = try api.newData(&zeros_4, &.{4}, .float32);
    defer api.free(bias_4);
    const pos = try api.newData(&pos_data, &.{ 5, 8 }, .float32);
    defer api.free(pos);
    const patch_w = try api.newData(&patch_w_bf16, &.{ 8, 12 }, .bfloat16);
    defer api.free(patch_w);
    const w8x8 = try api.newData(&w8x8_bf16, &.{ 8, 8 }, .bfloat16);
    defer api.free(w8x8);
    const w16x8 = try api.newData(&w16x8_bf16, &.{ 16, 8 }, .bfloat16);
    defer api.free(w16x8);
    const w8x16 = try api.newData(&w8x16_bf16, &.{ 8, 16 }, .bfloat16);
    defer api.free(w8x16);
    const w32x32 = try api.newData(&w32x32_bf16, &.{ 32, 32 }, .bfloat16);
    defer api.free(w32x32);
    const w4x32 = try api.newData(&w4x32_bf16, &.{ 4, 32 }, .bfloat16);
    defer api.free(w4x32);
    const patches = try api.newData(&patches_data, &.{ 4, 12 }, .float32);
    defer api.free(patches);
    const bad_i8 = try api.newData(&bad_i8_data, &.{ 8, 128 }, .int8);
    defer api.free(bad_i8);

    const good_block: types.VisionBlock = .{
        .norm1_w = norm_w,
        .norm1_b = bias_8,
        .q = .{ .w = w8x8 },
        .q_b = bias_8,
        .k = .{ .w = w8x8 },
        .k_b = bias_8,
        .v = .{ .w = w8x8 },
        .v_b = bias_8,
        .o = .{ .w = w8x8 },
        .o_b = bias_8,
        .norm2_w = norm_w,
        .norm2_b = bias_8,
        .fc1 = .{ .w = w16x8 },
        .fc1_b = bias_16,
        .fc2 = .{ .w = w8x16 },
        .fc2_b = bias_8,
    };
    var blocks = [_]types.VisionBlock{ good_block, good_block };
    var tower: hy4_vision.Tower = .{
        .gpa = a,
        .v = v,
        .edge = 2,
        .patch = patch_w,
        .patch_b = bias_8,
        .pos = pos,
        .blocks = &blocks,
        .merge_norm = norm_w,
        .merge = w32x32,
        .merge_b = bias_32,
        .out = w4x32,
        .out_b = bias_4,
        .newline = bias_4,
        .attn_rows = 4,
    };

    const dr0 = api.core_mod.doubleReleases();
    var stage_slots = [_]api.Arr{ api.empty(), api.empty() };
    var st: hy4_vision.Stages = .{ .blocks = &stage_slots };
    defer st.deinit();

    // 1. Run towerForward, then o.deinit() BEFORE reading & freeing st: zero UAF, zero double-releases.
    {
        var o: Ops = .{ .s = api.stream() };
        defer o.deinit();
        const out = try hy4_vision.towerForward(&tower, &o, patches, 2, 2, &st);
        try api.eval(out);
    }
    try testing.expect(st.embed != null and st.embed.?.ctx != null);
    try testing.expect(st.blocks[0].ctx != null);
    try testing.expect(st.blocks[1].ctx != null);
    try testing.expect(api.core_mod.of(st.embed.?).live);
    try testing.expect(api.core_mod.of(st.blocks[0]).live);
    try testing.expect(api.core_mod.of(st.blocks[1]).live);
    const embed_vals = try api.data(f32, st.embed.?);
    const blk0_vals = try api.data(f32, st.blocks[0]);
    const blk1_vals = try api.data(f32, st.blocks[1]);
    try testing.expectEqual(@as(usize, 4 * 8), embed_vals.len);
    try testing.expectEqual(@as(usize, 4 * 8), blk0_vals.len);
    try testing.expectEqual(@as(usize, 4 * 8), blk1_vals.len);
    for (embed_vals) |x| try testing.expect(std.math.isFinite(x));
    for (blk0_vals) |x| try testing.expect(std.math.isFinite(x));
    for (blk1_vals) |x| try testing.expect(std.math.isFinite(x));
    try testing.expectEqual(dr0, api.core_mod.doubleReleases());

    // 2. Reuse the populated Stages across a second towerForward without calling st.deinit() first.
    {
        var o2: Ops = .{ .s = api.stream() };
        defer o2.deinit();
        const out2 = try hy4_vision.towerForward(&tower, &o2, patches, 2, 2, &st);
        try api.eval(out2);
    }
    try testing.expect(st.embed != null and st.embed.?.ctx != null);
    try testing.expect(st.blocks[0].ctx != null);
    try testing.expect(st.blocks[1].ctx != null);

    // 2b. Reusing populated Stages into an early Hy4VisionGrid error releases old refs cleanly.
    {
        var o_grid: Ops = .{ .s = api.stream() };
        defer o_grid.deinit();
        try @import("../test_expect.zig").expectError(
            error.Hy4VisionGrid,
            hy4_vision.towerForward(&tower, &o_grid, patches, 0, 2, &st),
        );
    }
    try testing.expect(st.embed == null);
    try testing.expect(st.blocks[0].ctx == null);
    try testing.expect(st.blocks[1].ctx == null);
    try testing.expectEqual(dr0, api.core_mod.doubleReleases());

    // 3. Mid-block error cleanup: block 0 populates st.embed & st.blocks[0], block 1 fails on missing FAST8 scales.
    tower.blocks[1].q = .{ .w = bad_i8, .sc = api.none };
    {
        var o3: Ops = .{ .s = api.stream() };
        defer o3.deinit();
        try @import("../test_expect.zig").expectError(
            error.Hy4VisionTensorFormat,
            hy4_vision.towerForward(&tower, &o3, patches, 2, 2, &st),
        );
    }
    try testing.expect(st.embed == null);
    try testing.expect(st.blocks[0].ctx == null);
    try testing.expect(st.blocks[1].ctx == null);
    st.deinit();
    try testing.expectEqual(dr0, api.core_mod.doubleReleases());

    // 4. Merger error cleanup after ALL blocks populated st: towerMerger fails on bad FAST8 merge weight.
    tower.blocks[1].q = .{ .w = w8x8 };
    tower.merge = bad_i8;
    {
        var o4: Ops = .{ .s = api.stream() };
        defer o4.deinit();
        try @import("../test_expect.zig").expectError(
            error.Hy4VisionTensorFormat,
            hy4_vision.towerForward(&tower, &o4, patches, 2, 2, &st),
        );
    }
    try testing.expect(st.embed == null);
    try testing.expect(st.blocks[0].ctx == null);
    try testing.expect(st.blocks[1].ctx == null);
    st.deinit();
    try testing.expectEqual(dr0, api.core_mod.doubleReleases());
}

test "hy4 vision: dynamic attach/encode/detach 5x loop is zero-leak, bit-exact with resident, and compiles 0 late PSOs" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    cooler_pipelines.clearWarmedVisionKeysForTest();
    defer cooler_pipelines.clearWarmedVisionKeysForTest();

    const a = testing.allocator;
    const io = testing.io;
    const model_mod = @import("../model.zig");
    const mw = @import("../model_weights.zig");
    const metal = @import("../metal.zig");
    const hy4_load = @import("hy4_load.zig");

    const v: hy4_config.Vision = .{
        .hidden = 128,
        .inter = 256,
        .heads = 4,
        .layers = 2,
        .patch = 2,
        .merge = 2,
        .out_hidden = 128,
    };
    var cfg: model_mod.ModelConfig = .{ .model_type = "hy_v4_flash", .has_vision = true, .vision_dynamic = true };
    cfg.setOwnConfig(hy4_config.Config{
        .dim = 128,
        .layers = 1,
        .vocab = 256,
        .vision = v,
    });

    // Write a compact BF16 Hy4.1-Flash vision shard to a temp directory.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const TSpec = struct { name: []const u8, shape: []const u64, bf16: bool };
    const feat: u64 = 3 * @as(u64, v.patch) * v.patch;
    const merge_in: u64 = @as(u64, v.hidden) * v.merge * v.merge;
    var specs: std.ArrayList(TSpec) = .empty;
    defer specs.deinit(a);
    var name_arena = std.heap.ArenaAllocator.init(a);
    defer name_arena.deinit();
    const na = name_arena.allocator();

    try specs.appendSlice(a, &.{
        .{ .name = "vit.embeddings.patch_embedding.weight", .shape = &.{ v.hidden, feat }, .bf16 = true },
        .{ .name = "vit.embeddings.patch_embedding.bias", .shape = &.{v.hidden}, .bf16 = false },
        .{ .name = "vit.embeddings.position_embedding.weight", .shape = &.{ 5, v.hidden }, .bf16 = false },
        .{ .name = "vit.perceive.norm.weight", .shape = &.{v.hidden}, .bf16 = false },
        .{ .name = "vit.perceive.proj.0.weight", .shape = &.{ merge_in, merge_in }, .bf16 = true },
        .{ .name = "vit.perceive.proj.0.bias", .shape = &.{merge_in}, .bf16 = false },
        .{ .name = "vit.perceive.proj.2.weight", .shape = &.{ v.out_hidden, merge_in }, .bf16 = true },
        .{ .name = "vit.perceive.proj.2.bias", .shape = &.{v.out_hidden}, .bf16 = false },
        .{ .name = "vit.perceive.image_newline", .shape = &.{v.out_hidden}, .bf16 = false },
    });
    for (0..v.layers) |li| {
        const layer_specs = [_]TSpec{
            .{ .name = try std.fmt.allocPrint(na, "vit.layers.{d}.input_layernorm.weight", .{li}), .shape = &.{v.hidden}, .bf16 = false },
            .{ .name = try std.fmt.allocPrint(na, "vit.layers.{d}.input_layernorm.bias", .{li}), .shape = &.{v.hidden}, .bf16 = false },
            .{ .name = try std.fmt.allocPrint(na, "vit.layers.{d}.self_attn.q_proj.weight", .{li}), .shape = &.{ v.hidden, v.hidden }, .bf16 = true },
            .{ .name = try std.fmt.allocPrint(na, "vit.layers.{d}.self_attn.q_proj.bias", .{li}), .shape = &.{v.hidden}, .bf16 = false },
            .{ .name = try std.fmt.allocPrint(na, "vit.layers.{d}.self_attn.k_proj.weight", .{li}), .shape = &.{ v.hidden, v.hidden }, .bf16 = true },
            .{ .name = try std.fmt.allocPrint(na, "vit.layers.{d}.self_attn.k_proj.bias", .{li}), .shape = &.{v.hidden}, .bf16 = false },
            .{ .name = try std.fmt.allocPrint(na, "vit.layers.{d}.self_attn.v_proj.weight", .{li}), .shape = &.{ v.hidden, v.hidden }, .bf16 = true },
            .{ .name = try std.fmt.allocPrint(na, "vit.layers.{d}.self_attn.v_proj.bias", .{li}), .shape = &.{v.hidden}, .bf16 = false },
            .{ .name = try std.fmt.allocPrint(na, "vit.layers.{d}.self_attn.o_proj.weight", .{li}), .shape = &.{ v.hidden, v.hidden }, .bf16 = true },
            .{ .name = try std.fmt.allocPrint(na, "vit.layers.{d}.self_attn.o_proj.bias", .{li}), .shape = &.{v.hidden}, .bf16 = false },
            .{ .name = try std.fmt.allocPrint(na, "vit.layers.{d}.post_attention_layernorm.weight", .{li}), .shape = &.{v.hidden}, .bf16 = false },
            .{ .name = try std.fmt.allocPrint(na, "vit.layers.{d}.post_attention_layernorm.bias", .{li}), .shape = &.{v.hidden}, .bf16 = false },
            .{ .name = try std.fmt.allocPrint(na, "vit.layers.{d}.mlp.dense_h_to_4h.weight", .{li}), .shape = &.{ v.inter, v.hidden }, .bf16 = true },
            .{ .name = try std.fmt.allocPrint(na, "vit.layers.{d}.mlp.dense_h_to_4h.bias", .{li}), .shape = &.{v.inter}, .bf16 = false },
            .{ .name = try std.fmt.allocPrint(na, "vit.layers.{d}.mlp.dense_4h_to_h.weight", .{li}), .shape = &.{ v.hidden, v.inter }, .bf16 = true },
            .{ .name = try std.fmt.allocPrint(na, "vit.layers.{d}.mlp.dense_4h_to_h.bias", .{li}), .shape = &.{v.hidden}, .bf16 = false },
        };
        try specs.appendSlice(a, &layer_specs);
    }

    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    var payload: std.ArrayList(u8) = .empty;
    defer payload.deinit(a);
    try hdr.append(a, '{');
    for (specs.items, 0..) |sp, idx| {
        if (idx > 0) try hdr.append(a, ',');
        var elems: usize = 1;
        for (sp.shape) |d| elems *= @intCast(d);
        const start = payload.items.len;
        if (sp.bf16) {
            for (0..elems) |ei| {
                const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((ei + idx * 7) % 11)) - 5)) * 0.02;
                const b: u16 = @truncate(@as(u32, @bitCast(f)) >> 16);
                try payload.appendSlice(a, std.mem.asBytes(&b));
            }
        } else {
            const is_norm = std.mem.indexOf(u8, sp.name, "norm.weight") != null;
            for (0..elems) |ei| {
                const f: f32 = if (is_norm) 1.0 else @as(f32, @floatFromInt(@as(i32, @intCast((ei + idx * 3) % 7)) - 3)) * 0.01;
                try payload.appendSlice(a, std.mem.asBytes(&f));
            }
        }
        const end = payload.items.len;
        try hdr.appendSlice(a, try std.fmt.allocPrint(na, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ sp.name, if (sp.bf16) "BF16" else "F32" }));
        for (sp.shape, 0..) |d, di| {
            if (di > 0) try hdr.append(a, ',');
            try hdr.appendSlice(a, try std.fmt.allocPrint(na, "{d}", .{d}));
        }
        try hdr.appendSlice(a, try std.fmt.allocPrint(na, "],\"data_offsets\":[{d},{d}]}}", .{ start, end }));
    }
    try hdr.append(a, '}');
    const shard = try a.alloc(u8, 8 + hdr.items.len + payload.items.len);
    defer a.free(shard);
    std.mem.writeInt(u64, shard[0..8], hdr.items.len, .little);
    @memcpy(shard[8..][0..hdr.items.len], hdr.items);
    @memcpy(shard[8 + hdr.items.len ..], payload.items);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = shard });

    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const model_dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];

    // Deterministic input patches for a 4x4 grid (4 merged cells -> 2x(2+1)=6 rows? exact 4 rows + 2 newlines).
    const grid_h: u32 = 4;
    const grid_w: u32 = 4;
    const n_patches: usize = @as(usize, grid_h) * grid_w;
    const patch_f32 = try a.alloc(f32, n_patches * @as(usize, @intCast(feat)));
    defer a.free(patch_f32);
    for (patch_f32, 0..) |*p, i| p.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.05;

    // 1. Cold dry PSO warmup before sealing (0 SSD I/O).
    {
        var dry = try hy4_media.initDryTowerForPlan(a, cfg);
        dry.deinit();
    }

    // 2. Resident reference encode (baseline bit-exact oracle).
    const ref_bytes: []u8 = blk: {
        var res_w = try hy4_load.loadVisionWeightsUnpinned(io, a, model_dir, &cfg);
        defer res_w.deinit();
        var res_tower = try hy4_vision.Tower.init(a, v, &res_w);
        defer res_tower.deinit();
        const scope = api.enter(api.stream());
        defer scope.end();
        const p_arr = try api.newData(patch_f32.ptr, &.{ @intCast(n_patches), @intCast(feat) }, .float32);
        defer api.free(p_arr);
        var o: Ops = .{ .s = api.stream() };
        defer o.deinit();
        const out = try hy4_vision.towerForward(&res_tower, &o, p_arr, grid_h, grid_w, null);
        try api.eval(out);
        const raw = try api.data(u8, out);
        break :blk try a.dupe(u8, raw);
    };
    defer a.free(ref_bytes);

    // Settle baseline and seal Metal pipelines before the 5x dynamic loop.
    api.engine.close();
    metal.commitResident();
    api.engine.trim();

    api.engine.seal(true);
    defer api.engine.seal(false);

    const regions0 = mw.ownedRegionCount();
    const owned0 = model_mod.shared().owned_bytes.load(.monotonic);
    const mapped0 = api.core_mod.mappedTotal();
    const pool0 = api.core_mod.poolTotal();
    const late0 = api.engine.latePipelines();

    // 3. 5x dynamic attach (with D97 pool closed `.refuse`!) -> encode -> bit-exact parity -> deterministic zero-leak detach!
    for (0..5) |_| {
        try api.core_mod.closePool(.refuse);
        var dyn = hy4_media.attachTower(io, a, model_dir, cfg) catch |err| {
            api.core_mod.closePool(.open) catch {};
            return err;
        };
        try api.core_mod.closePool(.open);
        {
            const scope = api.enter(api.stream());
            defer scope.end();
            const p_arr = try api.newData(patch_f32.ptr, &.{ @intCast(n_patches), @intCast(feat) }, .float32);
            defer api.free(p_arr);
            var o: Ops = .{ .s = api.stream() };
            defer o.deinit();
            const out = try hy4_vision.towerForward(&dyn.tower, &o, p_arr, grid_h, grid_w, null);
            try api.eval(out);
            const raw = try api.data(u8, out);
            try testing.expectEqualSlices(u8, ref_bytes, raw);
        }
        // Exact VisionEncoder.detachTower sequence.
        api.engine.close();
        dyn.deinit();
        metal.commitResident();
        api.engine.trim();

        try testing.expectEqual(regions0, mw.ownedRegionCount());
        try testing.expectEqual(owned0, model_mod.shared().owned_bytes.load(.monotonic));
        try testing.expectEqual(mapped0, api.core_mod.mappedTotal());
        try testing.expectEqual(pool0, api.core_mod.poolTotal());
        try testing.expectEqual(late0, api.engine.latePipelines());
    }
}

test "hy4 vision: warmPatchShape aligns non-GEMV patch counts to merge cell multiples" {
    const gemv_cells: u32 = 8;
    for ([_]u32{ 1, 2, 3 }) |merge| {
        const cell = merge * merge;
        for (0..gemv_cells) |i| {
            const s = hy4_vision.warmPatchShape(i, gemv_cells, merge);
            try testing.expectEqual(@as(u32, @intCast(i + 1)), s.cells);
            try testing.expectEqual(s.cells * cell, s.n);
        }
        for (0..8) |k| {
            const s = hy4_vision.warmPatchShape(gemv_cells + k, gemv_cells, merge);
            try testing.expect(s.cells >= 1);
            try testing.expectEqual(s.cells * cell, s.n);
            try testing.expectEqual(@as(u32, 0), s.n % cell);
        }
    }
    const m3_first = hy4_vision.warmPatchShape(gemv_cells, gemv_cells, 3);
    try testing.expectEqual(@as(u32, 1), m3_first.cells);
    try testing.expectEqual(@as(u32, 9), m3_first.n);
    const m3_60 = hy4_vision.warmPatchShape(gemv_cells + 2, gemv_cells, 3);
    try testing.expectEqual(@as(u32, 7), m3_60.cells);
    try testing.expectEqual(@as(u32, 63), m3_60.n);
}

test "hy4 vision: selectWarmBlock covers mixed per-projection codec combinations" {
    var seen_bf16: u6 = 0;
    var seen_fast8: u6 = 0;
    // Block 0: all fast8 except fc2 (bit 5).
    try testing.expect(hy4_vision.selectWarmBlock(&seen_bf16, &seen_fast8, 0b011111));
    // Block 1: identical mask adds no new (slot, codec) pair.
    try testing.expect(!hy4_vision.selectWarmBlock(&seen_bf16, &seen_fast8, 0b011111));
    // Block 2: same q (bit 0 = fast8), but fc2 (bit 5) is now fast8 and k (bit 1) is bf16 -> MUST be selected!
    try testing.expect(hy4_vision.selectWarmBlock(&seen_bf16, &seen_fast8, 0b111101));
    // Block 3: covers remaining bf16 bits (0, 2, 3, 4).
    try testing.expect(hy4_vision.selectWarmBlock(&seen_bf16, &seen_fast8, 0b000000));
    try testing.expectEqual(std.math.maxInt(u6), seen_bf16);
    try testing.expectEqual(std.math.maxInt(u6), seen_fast8);
    // Fully covered: no further block selected.
    try testing.expect(!hy4_vision.selectWarmBlock(&seen_bf16, &seen_fast8, 0b101010));
}
