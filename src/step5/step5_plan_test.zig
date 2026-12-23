//! Step-5-Preview D97 static-bill plan, envelope/scope/warm-marker collision resistance,
//! wide image splice probe & OOB rejection, zero-double-billed `qkv_packed`, CPU `EmbedGather`,
//! and SSD prefetch ranking tests.
const std = @import("std");
const testing = std.testing;
const mlx = @import("../tensor.zig");
const api = @import("../tensor/api.zig");
const test_support = @import("../test_support.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const core = @import("../tensor/core.zig");
const kv_quant = @import("../kv_quant.zig");
const manifest = @import("../pipeline_manifest.zig");
const arch = @import("arch.zig");
const step5_config = @import("step5_config.zig");
const step5_fixtures = @import("step5_fixtures.zig");
const step5_model = @import("step5_model.zig");
const step5_plan = @import("step5_plan.zig");
const step5_state = @import("step5_state.zig");
const step5_stq = @import("step5_stq.zig");
const step5_held = @import("step5_held.zig");
const fwd = @import("step5_forward.zig");
const expectError = @import("../test_expect.zig").expectError;

const Tiny = struct {
    pack: model_weights.Weights,
    config: step5_config.Config,
    cpu: mlx.mlx_stream,

    fn openOn(s: ?mlx.mlx_stream) !Tiny {
        try mlx.requireGpu();
        const dir = std.mem.span(std.c.getenv("STEP5_BF16_TINY") orelse return error.SkipZigTest);
        const a = testing.allocator;
        var t: Tiny = .{
            .pack = model_weights.Weights.init(a),
            .config = undefined,
            .cpu = mlx.engine.stream(),
        };
        errdefer _ = mlx.mlx_stream_free(t.cpu);
        errdefer t.pack.deinit();
        const path = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
        defer a.free(path);
        const es = s orelse mlx.engine.stream();
        const was = mlx.engine.enabled;
        const was_own = mlx.engine.ownWeights();
        mlx.engine.enabled = true;
        mlx.engine.setOwnWeights(true);
        defer {
            mlx.engine.setOwnWeights(was_own);
            mlx.engine.enabled = was;
        }
        const sc = mlx.engine.enter(es);
        defer sc.end();
        try model_weights.loadSafetensorsFile(a, &t.pack, path.ptr, es, true);
        const io = std.Io.Threaded.global_single_threaded.io();
        var d = try std.Io.Dir.openDirAbsolute(io, dir, .{});
        defer d.close(io);
        const text = try d.readFileAlloc(io, "config.json", a, .limited(1 << 20));
        defer a.free(text);
        t.config = try step5_config.parseText(text);
        return t;
    }

    fn open() !Tiny {
        return openOn(null);
    }

    fn close(t: *Tiny) void {
        t.pack.deinit();
        _ = mlx.mlx_stream_free(t.cpu);
    }
};

fn fillPrompt(c: *const step5_config.Config, buf: []u32, seed: usize) void {
    for (buf, 0..) |*d, i| {
        var v: u32 = @intCast(((i + seed * 29) * 97 + 5) % c.vocab_size);
        if (c.vision_config != null and v == c.image_token_id) v = (v + 1) % c.vocab_size;
        d.* = v;
    }
}

test "step5 plan: coolerPipelineScope, archWarmMarker, and envelopeKey distinguish quant, vision, resident, drop, and prefetch" {
    const own = try step5_config.parseText(step5_fixtures.config);
    const kv = kv_quant.KVQuantConfig.engine_default;
    const base_cfg = (model_mod.ModelConfig{
        .model_type = "step5_vl",
        .vocab_size = own.vocab_size,
        .has_vision = true,
        .keeps_tower = true,
        .expert_streaming = true,
        .expert_layout = .trellis_k4,
        .expert_tile_order = .pair_major,
        .trunk_quant_rate = .{ .n = 80 }, // K5
        .expert_quant_rate = .{ .n = 40 }, // K2.5
        .expert_quant_rates = (@as(u128, 1) << 32) | (@as(u128, 1) << 40),
        .expert_quant_codebook = .pair1,
        .expert_quant_window = .w16,
        .expert_quant_table = 0,
        .expert_resident = false,
        .drop_expert = 0,
    }).withOwnConfig(own);

    const base_scope = arch.coolerPipelineScope(&base_cfg);
    const base_mark = arch.archWarmMarker(base_scope, &base_cfg, 4, kv, &.{ 80, 80 });

    // K5 vs K6 trunk_quant_rate.
    {
        var k6 = base_cfg;
        k6.trunk_quant_rate = .{ .n = 96 };
        try testing.expect(!std.mem.eql(u8, &base_scope, &arch.coolerPipelineScope(&k6)));
        try testing.expect(!std.mem.eql(u8, &base_mark, &arch.archWarmMarker(base_scope, &k6, 4, kv, &.{ 80, 80 })));
        try testing.expect(!std.mem.eql(u8, &base_mark, &arch.archWarmMarker(base_scope, &base_cfg, 4, kv, &.{ 80, 96 })));
    }
    // expert_quant_rate / rates / codebook / window / table.
    {
        var c1 = base_cfg;
        c1.expert_quant_rate = .{ .n = 48 };
        try testing.expect(!std.mem.eql(u8, &base_scope, &arch.coolerPipelineScope(&c1)));
        try testing.expect(!std.mem.eql(u8, &base_mark, &arch.archWarmMarker(base_scope, &c1, 4, kv, &.{ 80, 80 })));

        var c2 = base_cfg;
        c2.expert_quant_rates = (@as(u128, 1) << 32);
        try testing.expect(!std.mem.eql(u8, &base_scope, &arch.coolerPipelineScope(&c2)));

        var c3 = base_cfg;
        c3.expert_quant_codebook = .spec1;
        try testing.expect(!std.mem.eql(u8, &base_scope, &arch.coolerPipelineScope(&c3)));

        var c4 = base_cfg;
        c4.expert_quant_window = .w15;
        try testing.expect(!std.mem.eql(u8, &base_scope, &arch.coolerPipelineScope(&c4)));

        var c5 = base_cfg;
        c5.expert_quant_table = 1;
        try testing.expect(!std.mem.eql(u8, &base_scope, &arch.coolerPipelineScope(&c5)));
    }
    // expert_resident & drop_expert & ssd_prefetch.
    {
        var c_res = base_cfg;
        c_res.expert_resident = true;
        try testing.expect(!std.mem.eql(u8, &base_scope, &arch.coolerPipelineScope(&c_res)));
        try testing.expect(!std.mem.eql(u8, &base_mark, &arch.archWarmMarker(base_scope, &c_res, 4, kv, &.{ 80, 80 })));

        var c_drop = base_cfg;
        c_drop.drop_expert = 4;
        // `drop_expert` does not specialize compiled MSL shaders (shared scope), while `archWarmMarker` tracks it.
        try testing.expectEqualSlices(u8, &base_scope, &arch.coolerPipelineScope(&c_drop));
        try testing.expect(!std.mem.eql(u8, &base_mark, &arch.archWarmMarker(base_scope, &c_drop, 4, kv, &.{ 80, 80 })));

        var c_pf = base_cfg;
        c_pf.overrides.ssd_prefetch = 0;
        var c_pf_on = base_cfg;
        c_pf_on.overrides.ssd_prefetch = 50;
        try testing.expect(!std.mem.eql(u8, &arch.coolerPipelineScope(&c_pf), &arch.coolerPipelineScope(&c_pf_on)));
    }
    // vision_config.{mlp_inter, quant.{bits, group}}.
    {
        var c_mlp = base_cfg;
        step5_config.ofMut(&c_mlp).?.vision_config.?.mlp_inter = 4096;
        try testing.expect(!std.mem.eql(u8, &base_scope, &arch.coolerPipelineScope(&c_mlp)));
        try testing.expect(!std.mem.eql(u8, &base_mark, &arch.archWarmMarker(base_scope, &c_mlp, 4, kv, &.{ 80, 80 })));

        var c_vq = base_cfg;
        step5_config.ofMut(&c_vq).?.vision_config.?.quant = .{ .bits = 8, .group = 64 };
        try testing.expect(!std.mem.eql(u8, &base_scope, &arch.coolerPipelineScope(&c_vq)));
        try testing.expect(!std.mem.eql(u8, &base_mark, &arch.archWarmMarker(base_scope, &c_vq, 4, kv, &.{ 80, 80 })));

        var c_vq2 = c_vq;
        step5_config.ofMut(&c_vq2).?.vision_config.?.quant = .{ .bits = 8, .group = 128 };
        try testing.expect(!std.mem.eql(u8, &arch.coolerPipelineScope(&c_vq), &arch.coolerPipelineScope(&c_vq2)));
    }

    // EnvelopeKeyInput differentiation: optional vision encode, vision quant, trunk/expert rates, drafter, and streaming.
    const mk: manifest.Key = .{ .scope = base_scope, .build = @splat('a') };
    const env_base: step5_plan.EnvelopeKeyInput = .{
        .manifest_key = mk,
        .reach = 2048,
        .joined = 4,
        .kv = kv,
        .encode = .{ .max_patches = 64, .vision = own.vision_config.? },
        .image_id = own.image_token_id,
    };
    const k0 = step5_plan.envelopeKey(env_base);
    {
        var e1 = env_base;
        e1.encode.?.vision.mlp_inter += 64;
        try testing.expect(!std.mem.eql(u8, &k0, &step5_plan.envelopeKey(e1)));

        var e2 = env_base;
        e2.encode.?.vision.quant = .{ .bits = 8, .group = 64 };
        try testing.expect(!std.mem.eql(u8, &k0, &step5_plan.envelopeKey(e2)));

        var e3 = env_base;
        e3.trunk_rates_hash = @splat('1');
        try testing.expect(!std.mem.eql(u8, &k0, &step5_plan.envelopeKey(e3)));

        var e4 = env_base;
        e4.expert_rates_hash = @splat('2');
        try testing.expect(!std.mem.eql(u8, &k0, &step5_plan.envelopeKey(e4)));

        var e5 = env_base;
        e5.prefetch_lead_rows = 1;
        try testing.expect(!std.mem.eql(u8, &k0, &step5_plan.envelopeKey(e5)));

        var e6 = env_base;
        e6.image_id += 1;
        try testing.expect(!std.mem.eql(u8, &k0, &step5_plan.envelopeKey(e6)));

        var e7 = env_base;
        e7.mtp_layers = 3;
        e7.keep_hidden = true;
        try testing.expect(!std.mem.eql(u8, &k0, &step5_plan.envelopeKey(e7)));

        var e8 = env_base;
        e8.streaming.cache_bias_on = true;
        try testing.expect(!std.mem.eql(u8, &k0, &step5_plan.envelopeKey(e8)));
    }

    // N392-03: envelopeKeyFor invalidates when engine.cache_bias toggles from 0 to > 0.
    {
        const expert_stream = @import("../expert_stream_types.zig");
        var m: step5_model.Model = undefined;
        m.config = .{};
        m.keep_hidden = false;
        m.serves_requests = false;
        m.streamed = true;
        m.embed_gpu = null;
        m.embed_gather = null;
        m.lm_head = .{};
        m.quant = .{};
        m.prefetch_lead_rows = 0;
        m.stq_experts = @splat(null);
        var eng: expert_stream.Engine = undefined;
        eng.layers = &.{};
        eng.geometry = .{ .layers = 2, .experts = 64, .hidden = 64, .intermediate = 64, .trellis_n = 40 };
        eng.plan = .{ .slots_per_layer = 16, .expert_bytes = 0, .cache_bytes = 0, .workspace_bytes = 0, .bounce_bytes = 0, .layer_bytes = 0, .prefill_peak_bytes = 0, .resident = false };
        eng.cache_bias = 0;
        eng.borrow_from = std.math.maxInt(u16);
        m.experts = &eng;
        const ek0 = step5_plan.envelopeKeyFor(mk, &m, 2048, null, kv, false, 0, 4, false);
        eng.cache_bias = 0.5;
        const ek1 = step5_plan.envelopeKeyFor(mk, &m, 2048, null, kv, false, 0, 4, false);
        try testing.expect(!std.mem.eql(u8, &ek0, &ek1));
    }
}

test "step5 plan: coveringProbes includes image_rows probes only when vision_config is present and verify probes when drafts=true" {
    const vl = try step5_config.parseText(step5_fixtures.config);
    const vl_probes = try step5_plan.coveringProbes(testing.allocator, &vl, 256, 64, 16, false, false);
    defer testing.allocator.free(vl_probes);
    var vl_img_probes: usize = 0;
    for (vl_probes) |sp| if (sp.image_rows > 0) {
        vl_img_probes += 1;
    };
    try testing.expect(vl_img_probes >= 2);

    var text_only = vl;
    text_only.vision_config = null;
    const tx_probes = try step5_plan.coveringProbes(testing.allocator, &text_only, 256, 64, 16, false, false);
    defer testing.allocator.free(tx_probes);
    for (tx_probes) |sp| try testing.expectEqual(@as(u32, 0), sp.image_rows);

    const mtp_probes = try step5_plan.coveringProbes(testing.allocator, &vl, 256, 64, 16, true, true);
    defer testing.allocator.free(mtp_probes);
    var has_verify_all = false;
    var has_replay_none = false;
    for (mtp_probes) |sp| {
        if (sp.phase == .forward and sp.rows == 4 and sp.readout == .all and sp.keep_hidden) has_verify_all = true;
        if (sp.phase == .forward and sp.rows == 3 and sp.readout == .none and sp.keep_hidden) has_replay_none = true;
    }
    try testing.expect(has_verify_all);
    try testing.expect(has_replay_none);
}

test "step5 plan: dry recording is fill-invariant and arena execution matches pool with zero closed-pool asks (STEP5_BF16_TINY)" {
    try mlx.requireGpu();
    step5_held.releaseHeld();
    const was = mlx.engine.enabled;
    const was_own = mlx.engine.ownWeights();
    defer {
        mlx.engine.setOwnWeights(was_own);
        test_support.restoreEngine(was);
    }
    mlx.engine.enabled = true;
    mlx.engine.setOwnWeights(true);
    defer {
        mlx.engine.close();
        mlx.engine.trim();
    }

    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var tiny = try Tiny.openOn(es);
    defer tiny.close();
    var m = try step5_model.Model.initWith(testing.allocator, tiny.config, &tiny.pack, es, .{});
    defer m.deinit();

    const reach: usize = 64;
    const kv = kv_quant.KVQuantConfig.engine_default;

    // 1. Dry recording determinism across zeros vs ramp (narrow decode, wide prefill, and wide image splice!).
    {
        var p_narrow = try step5_plan.recordChecked(m, testing.allocator, .{ .rows = 1, .readout = .last, .kv = kv, .n = 7 }, reach);
        p_narrow.deinit();
        var p_wide = try step5_plan.recordChecked(m, testing.allocator, .{ .rows = 12, .readout = .last, .kv = kv, .n = 11, .phase = .wide }, reach);
        p_wide.deinit();
        var p_img = try step5_plan.recordChecked(m, testing.allocator, .{ .rows = 12, .readout = .last, .kv = kv, .n = 11, .phase = .wide, .image_rows = 4 }, reach);
        p_img.deinit();
    }

    // 2. Build arena & compare planned run (0 closed-pool asks) against un-planned pool run.
    var ids: [24]u32 = undefined;
    fillPrompt(&tiny.config, &ids, 7);

    m.own.kv = kv;
    m.reset();
    try m.reserveFor(reach);
    const ref_pre = try m.forwardServed(ids[0..12], null, .last);
    _ = mlx.mlx_array_free(ref_pre);
    const ref_dec = try m.forwardServed(ids[12..13], null, .last);
    defer _ = mlx.mlx_array_free(ref_dec);

    var o: Ops = .{ .s = es };
    defer o.deinit();
    const ref_c = try o.contiguous(try o.cast(ref_dec, .float32));
    try mlx.check(mlx.mlx_array_eval(ref_c));
    const ref_host = try testing.allocator.dupe(f32, (mlx.mlx_array_data_float32(ref_c) orelse return error.HostRead)[0..mlx.mlx_array_size(ref_c)]);
    defer testing.allocator.free(ref_host);

    const plans = try step5_plan.build(m, testing.allocator, reach, kv, 12);
    m.plans = plans;
    m.own.kv = kv;
    m.reset();
    try m.reserveFor(reach);

    const got_dec = blk: {
        try core.closePool(.census);
        defer core.closePool(.open) catch {};
        const asks_before = core.stats().closed_asks;
        const got_pre = try step5_plan.run(m, ids[0..12], null, .last);
        _ = mlx.mlx_array_free(got_pre);
        const dec = try step5_plan.run(m, ids[12..13], null, .last);
        errdefer _ = mlx.mlx_array_free(dec);
        try mlx.check(mlx.mlx_array_eval(dec));
        try testing.expectEqual(asks_before, core.stats().closed_asks);
        break :blk dec;
    };
    defer _ = mlx.mlx_array_free(got_dec);

    const got_c = try o.contiguous(try o.cast(got_dec, .float32));
    try mlx.check(mlx.mlx_array_eval(got_c));
    const got_slice = (mlx.mlx_array_data_float32(got_c) orelse return error.HostRead)[0..mlx.mlx_array_size(got_c)];
    for (ref_host, got_slice) |a, b| try testing.expect(@abs(a - b) <= 1e-4);
}

test "step5 plan: image splice runs on wide arena, rejects OOB offset+count, and decodes post-image narrow (STEP5_BF16_TINY)" {
    try mlx.requireGpu();
    const held = try step5_held.acquire(.bf16_openLight);
    const ld = held.ld;
    const m = step5_state.ofConst(ld.xfm).model.?;
    const es = ld.xfm.s;
    const h = m.config.hidden_size;
    const img_id = m.config.image_token_id;

    // 1. OOB splice rejection (`vr.offset + img_count > n_img`) returns `Step5ImageSpliceMismatch`.
    {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const short_rows = try o.zeros(&.{ 1, 2, @intCast(h) }, .bfloat16);
        try expectError(
            error.Step5ImageSpliceMismatch,
            m.embedRowsWith(&.{ 0, img_id, img_id }, .{ .rows = short_rows, .offset = 1 }),
        );
    }

    // 2. Valid BF16 `[1, 4, H]` splice at non-zero offset = 1 with 2 image tokens runs cleanly on the wide arena,
    //    advances `vision_splice_offset`, and a subsequent generated `image_token_id` runs narrow (no splice).
    {
        const own = m.lendOwn();
        defer own.end();
        m.reset();
    }
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const rows_bf16 = try o.zeros(&.{ 1, 3, @intCast(h) }, .bfloat16);
    var ctx = ld.xfm.defaultCtx();
    ctx.vision_embeddings = rows_bf16;
    ctx.vision_splice_offset = 1;
    ctx.cache.end_tokens = 32;

    var prompt: [10]i32 = undefined;
    for (&prompt, 0..) |*d, i| d.* = @intCast((i * 17 + 1) % m.config.vocab_size);
    prompt[6] = @intCast(img_id);
    prompt[7] = @intCast(img_id);
    const prompt_arr = mlx.mlx_array_new_data(&prompt, &[_]c_int{ 1, 10 }, 2, .int32);
    defer _ = mlx.mlx_array_free(prompt_arr);
    const lg1 = try ld.xfm.forwardWith(&ctx, prompt_arr);
    defer _ = mlx.mlx_array_free(lg1);
    try mlx.check(mlx.mlx_array_eval(lg1));
    try testing.expectEqual(@as(usize, 3), ctx.vision_splice_offset);

    // Next token is `image_token_id`, past all 3 image rows (`offset == 3 == n_img`): runs narrow text decode cleanly!
    const tok = [_]i32{@intCast(img_id)};
    const tok_arr = mlx.mlx_array_new_data(&tok, &[_]c_int{ 1, 1 }, 2, .int32);
    defer _ = mlx.mlx_array_free(tok_arr);
    const lg2 = try ld.xfm.forwardWith(&ctx, tok_arr);
    defer _ = mlx.mlx_array_free(lg2);
    try mlx.check(mlx.mlx_array_eval(lg2));
    try testing.expectEqual(@as(usize, 3), ctx.vision_splice_offset);
}

test "step5 plan: qkv_packed drops originals on GPU with kernels_on=false fallback intact, and skips packing on CPU (STEP5_BF16_TINY)" {
    try mlx.requireGpu();
    step5_held.releaseHeld();
    const was = mlx.engine.enabled;
    defer test_support.restoreEngine(was);

    // 1. GPU stream: qkv_packed is built in an owned region, originals q/k/v_proj.weight are dropped from `pack`,
    //    and `kernels_on=false` fallback still works via zero-copy slices.
    {
        const was_own = mlx.engine.ownWeights();
        defer mlx.engine.setOwnWeights(was_own);
        mlx.engine.enabled = true;
        mlx.engine.setOwnWeights(true);
        defer {
            mlx.engine.close();
            mlx.engine.trim();
        }
        const es = mlx.engine.stream();
        const scope = mlx.engine.enter(es);
        defer scope.end();
        var tiny = try Tiny.openOn(es);
        defer tiny.close();
        var m = try step5_model.Model.init(testing.allocator, tiny.config, &tiny.pack, es);
        defer m.deinit();

        for (0..tiny.config.num_hidden_layers) |l| {
            try testing.expect(m.layers[l].attn.qkv != null);
            var buf: [128]u8 = undefined;
            for ([_][]const u8{ "q_proj", "k_proj", "v_proj" }) |proj| {
                const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.{s}.weight", .{ l, proj });
                try testing.expect(tiny.pack.get(name) == null);
            }
        }

        // Verify both fused (`kernels_on = true`) and fallback (`kernels_on = false`, using zero-copy slices of qkv_packed) match closely.
        const prev_k = fwd.kernels_on;
        defer fwd.kernels_on = prev_k;
        var ids = [_]u32{ 1, 2, 3, 4 };
        var o: Ops = .{ .s = es };
        defer o.deinit();

        fwd.kernels_on = true;
        var req_gpu = m.newRequest(.dense);
        defer req_gpu.deinit();
        const lg_gpu = try step5_model.forwardImpl(m, &o, &req_gpu, &ids, .{ .all_logits = false });
        const gc = try o.contiguous(try o.cast(lg_gpu, .float32));
        try mlx.check(mlx.mlx_array_eval(gc));
        const gpu_vals = try testing.allocator.dupe(f32, (mlx.mlx_array_data_float32(gc) orelse return error.HostRead)[0..mlx.mlx_array_size(gc)]);
        defer testing.allocator.free(gpu_vals);

        fwd.kernels_on = false;
        var req_ref = m.newRequest(.dense);
        defer req_ref.deinit();
        const lg_ref = try step5_model.forwardImpl(m, &o, &req_ref, &ids, .{ .all_logits = false });
        const rc = try o.contiguous(try o.cast(lg_ref, .float32));
        try mlx.check(mlx.mlx_array_eval(rc));
        const ref_vals = (mlx.mlx_array_data_float32(rc) orelse return error.HostRead)[0..mlx.mlx_array_size(rc)];
        var sq_diff: f64 = 0;
        var sq_ref: f64 = 0;
        var arg_g: usize = 0;
        var arg_r: usize = 0;
        for (gpu_vals, ref_vals, 0..) |a, b, i| {
            const d: f64 = @as(f64, a) - @as(f64, b);
            sq_diff += d * d;
            sq_ref += @as(f64, b) * @as(f64, b);
            if (a > gpu_vals[arg_g]) arg_g = i;
            if (b > ref_vals[arg_r]) arg_r = i;
        }
        try testing.expectApproxEqAbs(@as(f64, 0.0), @sqrt(sq_diff) / @max(@sqrt(sq_ref), 1e-6), 5e-2);
        try testing.expectEqual(arg_r, arg_g);
    }

    // 2. Non-GPU stream: qkv_packed is NOT allocated and original q/k/v_proj.weight remain untouched in `pack`.
    {
        const was_own = mlx.engine.ownWeights();
        defer mlx.engine.setOwnWeights(was_own);
        mlx.engine.enabled = true;
        mlx.engine.setOwnWeights(true);
        defer {
            mlx.engine.close();
            mlx.engine.trim();
        }
        const es = mlx.engine.stream();
        const scope = mlx.engine.enter(es);
        defer scope.end();
        var tiny = try Tiny.openOn(es);
        defer tiny.close();
        var m = try step5_model.Model.init(testing.allocator, tiny.config, &tiny.pack, api.nonGpuStream());
        defer m.deinit();
        for (0..tiny.config.num_hidden_layers) |l| {
            try testing.expect(m.layers[l].attn.qkv == null);
            var buf: [128]u8 = undefined;
            const q_name = try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.q_proj.weight", .{l});
            try testing.expect(tiny.pack.get(q_name) != null);
        }
    }
}

test "step5 plan: rankStep5Picks ranks sigmoid+bias+penalty descending and skips NaNs" {
    const logits = [_]f32{ 0.0, 2.0, std.math.nan(f32), -2.0, 1.0 };
    const bias = [_]f32{ 0.5, 0.0, 10.0, 2.0, 0.0 };
    const pen = [_]f32{ 0.0, -0.5, 0.0, 0.0, 0.25 };
    // Scores:
    // e=0: sigmoid(0) + 0.5 + 0 = 1.0
    // e=1: sigmoid(2) + 0 - 0.5 ≈ 0.3808
    // e=2: NaN -> skipped
    // e=3: sigmoid(-2) + 2.0 + 0 ≈ 2.1192
    // e=4: sigmoid(1) + 0 + 0.25 ≈ 0.9811
    var out: [5]u16 = undefined;
    var best: [5]f32 = undefined;
    step5_model.rankStep5Picks(&logits, &bias, &pen, &out, &best);
    try testing.expectEqual(@as(u16, 3), out[0]);
    try testing.expectEqual(@as(u16, 0), out[1]);
    try testing.expectEqual(@as(u16, 4), out[2]);
    try testing.expectEqual(@as(u16, 1), out[3]);
    try testing.expectEqual(std.math.maxInt(u16), out[4]);
    try testing.expect(best[4] == -std.math.inf(f32));
}

test "step5 plan: CPU stream wires EmbedGather for STQ embed_tokens bank" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    defer {
        mlx.engine.close();
        mlx.engine.trim();
    }
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const cpu = api.nonGpuStream();

    // Minimal 1-layer all-dense Step-5 config on the 128 grid (`trunk_stq.load` requires in % 128 == 0 and out % 128 == 0).
    const cfg = try step5_config.parseText(
        \\{"model_type":"step5","vocab_size":128,"hidden_size":128,"intermediate_size":128,"num_hidden_layers":1,
        \\ "rms_norm_eps":1e-5,"max_position_embeddings":256,"bos_token_id":0,"eos_token_id":[1],
        \\ "num_attention_heads":2,"num_attention_groups":1,"head_dim":64,"sliding_window":8,
        \\ "layer_types":["sliding_attention"],"rope_theta":10000.0,"use_moe":false,"use_head_wise_attn_gate":false}
    );
    const quant = try step5_stq.parseQuantText(testing.allocator,
        \\{"trunk_quant":{"format":"stq","k":4,"codebook":"spec1","window":15,"codebook_table":"spec1-w15","codebook_digest":"37f72431"}}
    );

    var w = model_weights.Weights.init(testing.allocator);
    defer w.deinit();

    const putZeros = struct {
        fn add(wt: *model_weights.Weights, _: api.Stream, name: []const u8, shape: []const c_int, dt: api.Dtype) !void {
            const arr = try api.zeros(shape, dt);
            errdefer api.free(arr);
            const k = try testing.allocator.dupe(u8, name);
            errdefer testing.allocator.free(k);
            try wt.map.put(k, arr);
        }
    }.add;

    // One-bank STQ embed_tokens: 3D [dim/16=8, vocab/16=8, n=64] U16 + 1D suh [128] F16 + 1D svh [128] F16.
    try putZeros(&w, es, "model.embed_tokens.trellis", &.{ 8, 8, 64 }, .uint16);
    try putZeros(&w, es, "model.embed_tokens.suh", &.{128}, .float16);
    try putZeros(&w, es, "model.embed_tokens.svh", &.{128}, .float16);
    try putZeros(&w, es, "model.norm.weight", &.{128}, .float32);
    try putZeros(&w, es, "lm_head.weight", &.{ 128, 128 }, .bfloat16);
    try putZeros(&w, es, "model.layers.0.input_layernorm.weight", &.{128}, .float32);
    try putZeros(&w, es, "model.layers.0.post_attention_layernorm.weight", &.{128}, .float32);
    try putZeros(&w, es, "model.layers.0.self_attn.q_proj.weight", &.{ 128, 128 }, .bfloat16);
    try putZeros(&w, es, "model.layers.0.self_attn.k_proj.weight", &.{ 64, 128 }, .bfloat16);
    try putZeros(&w, es, "model.layers.0.self_attn.v_proj.weight", &.{ 64, 128 }, .bfloat16);
    try putZeros(&w, es, "model.layers.0.self_attn.o_proj.weight", &.{ 128, 128 }, .bfloat16);
    try putZeros(&w, es, "model.layers.0.self_attn.q_norm.weight", &.{64}, .float32);
    try putZeros(&w, es, "model.layers.0.self_attn.k_norm.weight", &.{64}, .float32);
    try putZeros(&w, es, "model.layers.0.mlp.gate_proj.weight", &.{ 128, 128 }, .bfloat16);
    try putZeros(&w, es, "model.layers.0.mlp.up_proj.weight", &.{ 128, 128 }, .bfloat16);
    try putZeros(&w, es, "model.layers.0.mlp.down_proj.weight", &.{ 128, 128 }, .bfloat16);

    var m = try step5_model.Model.initWith(testing.allocator, cfg, &w, cpu, .{ .quant = quant });
    defer m.deinit();
    try testing.expect(m.embed_gpu == null);
    try testing.expect(m.embed_gather != null);
    try testing.expect(m.layers[0].attn.qkv == null);

    const emb = try m.embedRows(&.{ 0, 5, 127 });
    defer api.free(emb);
    try testing.expectEqualSlices(c_int, &.{ 3, 128 }, api.getShape(emb));
    try expectError(error.TokenOutOfRange, m.embedRows(&.{ 0, 128 }));
}

test "step5 plan: joinedRowsCap matches step5_sched.coolerRows and step5_plan.joinedRows across resident and streamed configs" {
    const step5_bill = @import("step5_bill.zig");
    const step5_sched = @import("step5_sched.zig");
    const own = try step5_config.parseText(step5_fixtures.config);
    var cfg = (model_mod.ModelConfig{
        .model_type = "step5_vl",
        .vocab_size = own.vocab_size,
        .expert_streaming = true,
        .expert_layout = .trellis_k4,
    }).withOwnConfig(own);

    // 1. Streamed with multi-row working-set headroom: joined decode allowed up to joinedRowsCap.
    cfg.expert_resident = false;
    cfg.expert_cache_slots = 64;
    try testing.expectEqual(step5_bill.joinedRowsCap(&cfg), @as(u64, step5_sched.coolerRows(&cfg).rows));
    try testing.expectEqual(step5_bill.joinedRowsCap(&cfg), @as(u64, step5_plan.joinedRows(&cfg)));
    try testing.expect(step5_bill.joinedRowsCap(&cfg) > 1);

    // 2. Streamed below multi-row working-set headroom: joined decode disabled (coolerRows == 1, joinedRowsCap == 1).
    cfg.expert_cache_slots = 53;
    try testing.expectEqual(@as(u64, 1), step5_bill.joinedRowsCap(&cfg));
    try testing.expectEqual(@as(usize, 1), step5_sched.coolerRows(&cfg).rows);
    try testing.expectEqual(@as(usize, 1), step5_plan.joinedRows(&cfg));

    // 3. Resident: joined decode allowed up to joinedRowsCap regardless of cache_slots.
    cfg.expert_resident = true;
    cfg.expert_cache_slots = 0;
    try testing.expectEqual(step5_bill.joinedRowsCap(&cfg), @as(u64, step5_sched.coolerRows(&cfg).rows));
    try testing.expectEqual(step5_bill.joinedRowsCap(&cfg), @as(u64, step5_plan.joinedRows(&cfg)));
    try testing.expect(step5_bill.joinedRowsCap(&cfg) > 1);

    // 4. Host-tier `step5_bill.{affineSplitKPartialsBytes,denseSplitKNaxPartialsBytes}` match `tensor/{quantized,matmul}`
    //    across small-M (`M <= 64`), high-K `M > 64` Step-5 vision downsamplers, and narrow-N quantized shapes.
    const quantized = @import("../tensor/quantized.zig");
    const matmul = @import("../tensor/matmul.zig");
    for ([_][4]usize{
        .{ 2704, 1536, 1536, 64 },
        .{ 2704, 4608, 1536, 64 },
        .{ 2704, 6144, 1536, 128 },
        .{ 676, 3072, 13824, 64 }, // Step-5 9d -> 2d high-K downsampler (m > 64)
        .{ 169, 6144, 27648, 64 }, // Step-5 18d -> 4d high-K downsampler (m > 64)
        .{ 256, 1024, 8192, 64 }, // m > 64, m/n <= 2048 high-K (Class.d part_size=2048)
        .{ 256, 576, 7168, 64 }, // narrow-N DS4.1 wkv_a above m=64 (NAX split-K capped at m <= 64)
        .{ 448, 576, 7168, 64 }, // narrow-N DS4.1 wkv_a at m=448
        .{ 256, 512, 5120, 64 }, // narrow-N Qwen4 k/v_proj above m=64
        .{ 169, 4096, 1536, 64 },
        .{ 64, 4096, 1536, 64 },
        .{ 16, 256, 256, 64 },
    }) |s| {
        try testing.expectEqual(
            @as(u64, quantized.partialsBytesMost(s[0], s[1], s[2], s[3], 2)),
            step5_bill.affineSplitKPartialsBytes(s[0], s[1], s[2], s[3], 2),
        );
        try testing.expectEqual(
            @as(u64, matmul.splitKNaxPartialsBytesMost(s[0], s[1], s[2])),
            step5_bill.denseSplitKNaxPartialsBytes(s[0], s[1], s[2]),
        );
    }
    // Verify high-K `m > 64` Step-5 BF16 downsamplers are billed (not zeroed by the `m <= 64` small-M cap).
    try testing.expectEqual(@as(u64, 4 * 676 * 3072 * 4), step5_bill.denseSplitKNaxPartialsBytes(676, 3072, 13824));
    try testing.expectEqual(@as(u64, 7 * 169 * 6144 * 4), step5_bill.denseSplitKNaxPartialsBytes(169, 6144, 27648));
    // Verify narrow-N quantized `splitOfNax` is capped at `m <= 64` (only SIMD split=2 remains at m=256/448,
    // staying strictly below the probed `m=64` NAX peak rather than spiking 2x-2.5x above it).
    const m64_wkv = quantized.partialsBytesMost(64, 576, 7168, 64, 2);
    try testing.expectEqual(@as(usize, 16 * 64 * 576 * 4), m64_wkv);
    try testing.expectEqual(@as(usize, 2 * 256 * 576 * 2), quantized.partialsBytesMost(256, 576, 7168, 64, 2));
    try testing.expectEqual(@as(usize, 2 * 448 * 576 * 2), quantized.partialsBytesMost(448, 576, 7168, 64, 2));
    try testing.expect(quantized.partialsBytesMost(256, 576, 7168, 64, 2) < m64_wkv);
    try testing.expect(quantized.partialsBytesMost(448, 576, 7168, 64, 2) < m64_wkv);
}

test "step5 bill: prefillChunkCost honors chunkTransientFloor on release config when keeps_tower is set" {
    const bills_policy = @import("../billing/policy.zig");
    const step5_bill = @import("step5_bill.zig");
    const io = std.Io.Threaded.global_single_threaded.io();
    var config = try @import("../model_parse.zig").parseConfigText(io, testing.allocator, "", step5_fixtures.config);
    defer config.deinit(testing.allocator);

    config.keeps_tower = false;
    try testing.expectEqual(
        bills_policy.prefillTransientReserveAtKv(&config, 8, 512, 0) +| bills_policy.chunkGrowthBytes(&config, 8, 512, 0, .{}),
        bills_policy.prefillChunkCost(&config, 8, 512, 0, .{}),
    );

    config.keeps_tower = true;
    const floor = step5_bill.visionEncodeArenaFloor(&config);
    try testing.expect(floor > 0);
    // At chunk 512, the vision encode arena floor dominates the text prefill transient.
    try testing.expectEqual(
        floor +| bills_policy.chunkGrowthBytes(&config, 8, 512, 0, .{}),
        bills_policy.prefillChunkCost(&config, 8, 512, 0, .{}),
    );
    // At wider chunks (4096), total chunk cost exceeds the vision encode floor.
    try testing.expect(bills_policy.prefillChunkCost(&config, 8, 4096, 0, .{}) > floor);
}

test "step5 bill: visionEncodeArenaFloor and warmFloorChunkBytes bound the live measured D97 encode arena (STEP5_BF16_TINY)" {
    try mlx.requireGpu();
    const bills_policy = @import("../billing/policy.zig");
    const step5_bill = @import("step5_bill.zig");
    const s = try step5_held.acquire(.bf16_vision);
    const m = step5_state.ofConst(s.ld.xfm).model.?;
    const p = m.plans.?;
    try testing.expect(s.ld.config.keeps_tower);
    try testing.expect(p.encode.scratch > 0);

    const encode_arena = p.billedArenaBytesWith(p.encode);
    const chunk512_arena = p.billedArenaBytesWith(try step5_plan.regionAt(m, p, 512));
    const floor = step5_bill.visionEncodeArenaFloor(&s.ld.config);
    const warm_floor = bills_policy.warmFloorChunkBytes(&s.ld.config);
    errdefer std.debug.print(
        "step5 tiny vision arena: encode_arena={d} B (p.encode scratch={d} host={d}, narrow={d}), chunk512_arena={d} B, floor={d} B, warm_floor={d} B\n",
        .{ encode_arena, p.encode.scratch, p.encode.host, p.host.narrowBytes(), chunk512_arena, floor, warm_floor },
    );
    try testing.expect(floor >= encode_arena);
    try testing.expect(warm_floor >= chunk512_arena);

    var no_vis = s.ld.config;
    no_vis.keeps_tower = false;
    try testing.expectEqual(@as(u64, 0), step5_bill.visionEncodeArenaFloor(&no_vis));
}

test "step5 streamed prefill split: keep_acc_live mirrors live prefillSplitAsync in dry and live (N392-04)" {
    for ([_]bool{ false, true }) |use_split| {
        for ([_]c_int{ 511, 512, 4096 }) |rows| {
            for ([_]bool{ false, true }) |on_engine| {
                for ([_]bool{ false, true }) |has_drop| {
                    for ([_]bool{ false, true }) |warm_cache_only| {
                        const keep = step5_model.Model.prefillSplitKeepAccLive(use_split, rows, on_engine, has_drop, warm_cache_only);
                        try testing.expectEqual(keep, step5_model.Model.prefillSplitAsync(use_split, rows, on_engine, false, has_drop, warm_cache_only));
                        try testing.expect(!step5_model.Model.prefillSplitAsync(use_split, rows, on_engine, true, has_drop, warm_cache_only));
                    }
                }
            }
        }
    }
}

test "step5 plan: joined decode, draftBatch, and joined-groups verify cover 9..16 BF16 NAX and <=8 SIMD arms (N392-06)" {
    const group_policy = @import("../group_spec_policy.zig");
    const exl3 = @import("sushi_trellis");
    const bf16_cap: usize = @intCast(exl3.project_rows.ROWS_NAX_BF16_MAX);
    const simd_cap: usize = @intCast(exl3.project_rows.PROJECT_ROWS_MAX);
    try testing.expectEqual(bf16_cap, step5_plan.group_probe_bf16_cap);

    // 1. Joined-groups verify (mtp_layers=3 -> cap_w=4, joined=32, slots=8): must pick both INT8 NAX (sum=32)
    //    and a <=16-row BF16 NAX template (sum<=16).
    var templates: [step5_plan.max_group_templates][group_policy.max_rows]u16 = undefined;
    const n_tpl = step5_plan.groupWidthTemplates(3, 32, 8, &templates);
    try testing.expect(n_tpl > 0);
    const picks = group_policy.selectGroupProbeTemplates(templates[0..n_tpl], 8, step5_plan.group_probe_bf16_cap);
    var has_int8 = false;
    var has_bf16 = false;
    for (picks.sums[0..picks.len]) |s| {
        if (s > bf16_cap) has_int8 = true;
        if (s <= bf16_cap) has_bf16 = true;
    }
    try testing.expect(has_int8);
    try testing.expect(has_bf16);

    // 2. Plain joined decode: joined=32 covers INT8 NAX (32), BF16 NAX (16), and SIMD (8) without duplicates;
    //    joined=16 covers BF16 NAX (16) and SIMD (8); joined=8 covers SIMD (8) only.
    var plain_buf: [8]usize = undefined;
    const w32 = step5_plan.plainJoinedProbeWidths(32, fwd.max_joined_slots, &plain_buf);
    try testing.expectEqualSlices(usize, &.{ 16, 32, 8 }, w32);
    const w32_wide = step5_plan.plainJoinedProbeWidths(32, 32, &plain_buf);
    try testing.expectEqualSlices(usize, &.{ 32, 16, 8 }, w32_wide);
    const w16 = step5_plan.plainJoinedProbeWidths(16, fwd.max_joined_slots, &plain_buf);
    try testing.expectEqualSlices(usize, &.{ 16, 8 }, w16);
    const w8 = step5_plan.plainJoinedProbeWidths(8, fwd.max_joined_slots, &plain_buf);
    try testing.expectEqualSlices(usize, &.{8}, w8);

    // 3. draftBatch clamped widths: when slots*(n_use+1) crosses BF16 (16) and SIMD (8) cliffs,
    //    both clamped arms are probed without duplicates.
    var clamp_buf: [2]usize = undefined;
    // 4 slots x (3+1)=16 -> crosses SIMD (8) only -> simd_w = 8/4 - 1 = 1.
    try testing.expectEqualSlices(usize, &.{1}, step5_plan.draftBatchClampedWidths(4, 3, &clamp_buf));
    // 6 slots x (3+1)=24 -> crosses BF16 (16) -> bf16_w = 16/6 - 1 = 1; SIMD 8/6 - 1 = 0 (skipped).
    try testing.expectEqualSlices(usize, &.{1}, step5_plan.draftBatchClampedWidths(6, 3, &clamp_buf));
    // 3 slots x (5+1)=18 -> bf16_w = 16/3 - 1 = 4, simd_w = 8/3 - 1 = 1 (both emitted!).
    try testing.expectEqualSlices(usize, &.{ 4, 1 }, step5_plan.draftBatchClampedWidths(3, 5, &clamp_buf));
    // 2 slots x (3+1)=8 <= simd_cap -> no extra clamped probes needed.
    try testing.expect(2 * (3 + 1) <= simd_cap);
    try testing.expectEqualSlices(usize, &.{}, step5_plan.draftBatchClampedWidths(2, 3, &clamp_buf));
}

fn putZeroOwned(w: *model_weights.Weights, a: std.mem.Allocator, name: []const u8, shape: []const c_int, dt: mlx.mlx_dtype) !void {
    var elems: usize = 1;
    for (shape) |d| elems *= @intCast(d);
    const elem_bytes: usize = if (dt == .float32) 4 else 2;
    const n_bytes = elems * elem_bytes;
    var region: ?*model_weights.MappedRegion = try model_weights.ownedRegion(n_bytes);
    errdefer if (region) |r| model_weights.destroyRegion(r);
    @memset(region.?.ptr[0..n_bytes], 0);
    const arr = try model_weights.wrapOwned(&region, shape, dt);
    errdefer _ = mlx.mlx_array_free(arr);
    try w.map.put(try a.dupe(u8, name), arr);
}

fn makeSyntheticStep5Weights(a: std.mem.Allocator, cfg: step5_config.Config) !model_weights.Weights {
    var w = model_weights.Weights.init(a);
    errdefer w.deinit();
    const V: c_int = @intCast(cfg.vocab_size);
    const H: c_int = @intCast(cfg.hidden_size);
    const I: c_int = @intCast(cfg.intermediate_size);
    const Q: c_int = @intCast(cfg.num_attention_heads * cfg.head_dim);
    const KV: c_int = @intCast(cfg.num_attention_groups * cfg.head_dim);
    const HD: c_int = @intCast(cfg.head_dim);

    try putZeroOwned(&w, a, "model.embed_tokens.weight", &.{ V, H }, .bfloat16);
    try putZeroOwned(&w, a, "model.norm.weight", &.{H}, .float32);
    try putZeroOwned(&w, a, "lm_head.weight", &.{ V, H }, .bfloat16);

    for ([_]usize{ 0, 1 }) |l| {
        var buf: [96]u8 = undefined;
        try putZeroOwned(&w, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.input_layernorm.weight", .{l}), &.{H}, .float32);
        try putZeroOwned(&w, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.post_attention_layernorm.weight", .{l}), &.{H}, .float32);
        try putZeroOwned(&w, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.q_proj.weight", .{l}), &.{ Q, H }, .bfloat16);
        try putZeroOwned(&w, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.k_proj.weight", .{l}), &.{ KV, H }, .bfloat16);
        try putZeroOwned(&w, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.v_proj.weight", .{l}), &.{ KV, H }, .bfloat16);
        try putZeroOwned(&w, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.o_proj.weight", .{l}), &.{ H, Q }, .bfloat16);
        try putZeroOwned(&w, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.q_norm.weight", .{l}), &.{HD}, .float32);
        try putZeroOwned(&w, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.k_norm.weight", .{l}), &.{HD}, .float32);
        try putZeroOwned(&w, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.gate_proj.weight", .{l}), &.{ I, H }, .bfloat16);
        try putZeroOwned(&w, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.up_proj.weight", .{l}), &.{ I, H }, .bfloat16);
        try putZeroOwned(&w, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.down_proj.weight", .{l}), &.{ H, I }, .bfloat16);
    }
    try putZeroOwned(&w, a, "model.layers.1.enorm.weight", &.{H}, .float32);
    try putZeroOwned(&w, a, "model.layers.1.hnorm.weight", &.{H}, .float32);
    try putZeroOwned(&w, a, "model.layers.1.eh_proj.weight", &.{ H, 2 * H }, .bfloat16);
    try putZeroOwned(&w, a, "model.layers.1.transformer.shared_head.norm.weight", &.{H}, .float32);
    try putZeroOwned(&w, a, "model.layers.1.transformer.shared_head.output.weight", &.{ V, H }, .bfloat16);
    return w;
}

fn syntheticStep5Config() step5_config.Config {
    return .{
        .vocab_size = 64,
        .hidden_size = 192,
        .intermediate_size = 256,
        .num_hidden_layers = 1,
        .num_nextn_predict_layers = 1,
        .max_position_embeddings = 128,
        .num_attention_heads = 2,
        .num_attention_groups = 1,
        .head_dim = 192,
        .sliding_window = 32,
        .use_head_wise_attn_gate = false,
        .use_moe = false,
        .sparse_config = .{ .enabled = false },
    };
}

test "R4P-05 step5_plan: runDraftLimit and runDraftBatch on KV mismatch run inside wide arena under sealed pool" {
    try mlx.requireGpu();
    const step5_mtp = @import("step5_mtp.zig");
    step5_held.releaseHeld();
    const was = mlx.engine.enabled;
    const was_own = mlx.engine.ownWeights();
    defer {
        mlx.engine.setOwnWeights(was_own);
        test_support.restoreEngine(was);
    }
    mlx.engine.enabled = true;
    mlx.engine.setOwnWeights(true);
    defer {
        mlx.engine.close();
        mlx.engine.trim();
    }

    const es = mlx.engine.stream();
    const cfg = syntheticStep5Config();
    var w = try makeSyntheticStep5Weights(testing.allocator, cfg);
    defer w.deinit();

    const scope = mlx.engine.enter(es);
    defer scope.end();

    const m = try step5_model.Model.init(testing.allocator, cfg, &w, es);
    defer m.deinit();
    var drafter = (try step5_mtp.Drafter.init(testing.allocator, &cfg, &w, .{}, es)).?;
    defer drafter.deinit();
    m.keep_hidden = true;

    const plan_kv = kv_quant.KVQuantConfig.affine(8);
    const alt_kv = kv_quant.KVQuantConfig.dense;
    const p = try step5_plan.record(m, testing.allocator, 64, &drafter, plan_kv, null, 0);
    defer {
        m.plans = null;
        p.destroy(testing.allocator);
    }
    m.plans = p;
    try step5_plan.makeArena(m, p, 32);

    var req0 = try step5_model.Request.init(testing.allocator, 0);
    defer req0.deinit();
    var req1 = try step5_model.Request.init(testing.allocator, 0);
    defer req1.deinit();
    req0.kv = alt_kv;
    req1.kv = alt_kv;

    var h0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h0);
    try mlx.check(mlx.mlx_zeros(&h0, &[_]c_int{ 1, @intCast(cfg.hidden_size) }, 2, .float32, es));
    try mlx.check(mlx.mlx_array_eval(h0));
    var h1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h1);
    try mlx.check(mlx.mlx_zeros(&h1, &[_]c_int{ 1, @intCast(cfg.hidden_size) }, 2, .float32, es));
    try mlx.check(mlx.mlx_array_eval(h1));

    for ([_]*step5_model.Request{ &req0, &req1 }, [_]mlx.mlx_array{ h0, h1 }) |rq, hl| {
        const lent = m.lend(rq);
        defer lent.end();
        try m.reserveFor(32);
        try m.makeRequestLogits(rq);
        _ = try m.ensureMtpState(rq, drafter.num_layers);
        rq.last_hidden = hl;
    }
    defer {
        req0.last_hidden = null;
        req1.last_hidden = null;
    }

    const prev_gate = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(prev_gate) catch {};
    const ref0 = core.testPtrs().pool_refusals.*;

    {
        const lent = m.lend(&req0);
        defer lent.end();
        var drafted = try step5_plan.runDraftLimit(m, &drafter, 5, 1);
        defer drafted.deinit();
    }

    var batch_out: [2]step5_mtp.Draft = undefined;
    try step5_plan.runDraftBatch(m, &drafter, &.{ &req0, &req1 }, &.{ 5, 6 }, 1, &batch_out);
    defer for (&batch_out) |*b| b.deinit();
    try testing.expectEqual(ref0, core.testPtrs().pool_refusals.*);
}

test "R4P-06 step5_plan: runSyncCommitted on KV mismatch and ids.len > verify_rows_max runs inside wide arena under sealed pool" {
    try mlx.requireGpu();
    const step5_mtp = @import("step5_mtp.zig");
    step5_held.releaseHeld();
    const was = mlx.engine.enabled;
    const was_own = mlx.engine.ownWeights();
    defer {
        mlx.engine.setOwnWeights(was_own);
        test_support.restoreEngine(was);
    }
    mlx.engine.enabled = true;
    mlx.engine.setOwnWeights(true);
    defer {
        mlx.engine.close();
        mlx.engine.trim();
    }

    const es = mlx.engine.stream();
    const cfg = syntheticStep5Config();
    var w = try makeSyntheticStep5Weights(testing.allocator, cfg);
    defer w.deinit();

    const scope = mlx.engine.enter(es);
    defer scope.end();

    const m = try step5_model.Model.init(testing.allocator, cfg, &w, es);
    defer m.deinit();
    var drafter = (try step5_mtp.Drafter.init(testing.allocator, &cfg, &w, .{}, es)).?;
    defer drafter.deinit();
    m.keep_hidden = true;

    const plan_kv = kv_quant.KVQuantConfig.affine(8);
    const alt_kv = kv_quant.KVQuantConfig.dense;
    const p = try step5_plan.record(m, testing.allocator, 64, &drafter, plan_kv, null, 0);
    defer {
        m.plans = null;
        p.destroy(testing.allocator);
    }
    m.plans = p;
    try step5_plan.makeArena(m, p, 32);

    // Case 1: KV mismatch (alt_kv != plan_kv)
    var req_kv = try step5_model.Request.init(testing.allocator, 0);
    defer req_kv.deinit();
    req_kv.kv = alt_kv;
    const mtp_kv = blk: {
        const lent = m.lend(&req_kv);
        defer lent.end();
        try m.reserveFor(32);
        break :blk try m.ensureMtpState(&req_kv, drafter.num_layers);
    };

    // Case 2: matching KV but ids.len > verify_rows_max
    var req_wide = try step5_model.Request.init(testing.allocator, 0);
    defer req_wide.deinit();
    req_wide.kv = plan_kv;
    const mtp_wide = blk: {
        const lent = m.lend(&req_wide);
        defer lent.end();
        try m.reserveFor(32);
        break :blk try m.ensureMtpState(&req_wide, drafter.num_layers);
    };

    var h2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h2);
    try mlx.check(mlx.mlx_zeros(&h2, &[_]c_int{ 2, @intCast(cfg.hidden_size) }, 2, .float32, es));
    try mlx.check(mlx.mlx_array_eval(h2));

    const wide_n: usize = @as(usize, @intCast(fwd.verify_rows_max)) + 2;
    const wide_ids = try testing.allocator.alloc(u32, wide_n);
    defer testing.allocator.free(wide_ids);
    for (wide_ids, 0..) |*id, i| id.* = @intCast((i + 1) % cfg.vocab_size);
    var h_wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_wide);
    try mlx.check(mlx.mlx_zeros(&h_wide, &[_]c_int{ @intCast(wide_n), @intCast(cfg.hidden_size) }, 2, .float32, es));
    try mlx.check(mlx.mlx_array_eval(h_wide));

    const prev_gate = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(prev_gate) catch {};
    const ref0 = core.testPtrs().pool_refusals.*;

    try step5_plan.runSyncCommitted(m, &drafter, mtp_kv, &.{ 1, 2 }, h2);
    try step5_plan.runSyncCommitted(m, &drafter, mtp_wide, wide_ids, h_wide);
    try testing.expectEqual(ref0, core.testPtrs().pool_refusals.*);
}

test "R4P-09 step5_plan: envelopeKeyFor invalidates on expert_plan.pick_tolerance toggle" {
    const expert_stream = @import("../expert_stream_types.zig");
    const expert_plan = @import("../expert_plan.zig");
    const saved_tol = expert_plan.shared().pick_tolerance;
    defer expert_plan.shared().pick_tolerance = saved_tol;

    var m: step5_model.Model = undefined;
    m.config = .{};
    m.keep_hidden = false;
    m.serves_requests = false;
    m.streamed = true;
    m.embed_gpu = null;
    m.embed_gather = null;
    m.lm_head = .{};
    m.quant = .{};
    m.prefetch_lead_rows = 0;
    m.stq_experts = @splat(null);
    var eng: expert_stream.Engine = undefined;
    eng.layers = &.{};
    eng.geometry = .{ .layers = 2, .experts = 64, .hidden = 64, .intermediate = 64, .trellis_n = 40 };
    eng.plan = .{ .slots_per_layer = 16, .expert_bytes = 0, .cache_bytes = 0, .workspace_bytes = 0, .bounce_bytes = 0, .layer_bytes = 0, .prefill_peak_bytes = 0, .resident = false };
    eng.cache_bias = 0.5;
    eng.borrow_from = std.math.maxInt(u16);
    m.experts = &eng;

    const mk: manifest.Key = .{ .scope = @splat('s'), .build = @splat('5') };
    const kv = kv_quant.KVQuantConfig.engine_default;

    expert_plan.shared().pick_tolerance = 0;
    const k0 = step5_plan.envelopeKeyFor(mk, &m, 2048, null, kv, false, 0, 4, false);
    expert_plan.shared().pick_tolerance = 0.1;
    const k1 = step5_plan.envelopeKeyFor(mk, &m, 2048, null, kv, false, 0, 4, false);
    try testing.expect(!std.mem.eql(u8, &k0, &k1));
}

test "R5A-02c step5_plan: runDraftBatch falls back to serial when p.joined < 4 instead of narrow host WideFull" {
    try mlx.requireGpu();
    const step5_mtp = @import("step5_mtp.zig");
    step5_held.releaseHeld();
    const was = mlx.engine.enabled;
    const was_own = mlx.engine.ownWeights();
    defer {
        mlx.engine.setOwnWeights(was_own);
        test_support.restoreEngine(was);
    }
    mlx.engine.enabled = true;
    mlx.engine.setOwnWeights(true);
    defer {
        mlx.engine.close();
        mlx.engine.trim();
    }

    const es = mlx.engine.stream();
    const cfg = syntheticStep5Config();
    var w = try makeSyntheticStep5Weights(testing.allocator, cfg);
    defer w.deinit();

    const scope = mlx.engine.enter(es);
    defer scope.end();

    const m = try step5_model.Model.init(testing.allocator, cfg, &w, es);
    defer m.deinit();
    var drafter = (try step5_mtp.Drafter.init(testing.allocator, &cfg, &w, .{}, es)).?;
    defer drafter.deinit();
    m.keep_hidden = true;

    const plan_kv = kv_quant.KVQuantConfig.affine(8);
    const p = try step5_plan.record(m, testing.allocator, 64, &drafter, plan_kv, null, 2);
    defer {
        m.plans = null;
        p.destroy(testing.allocator);
    }
    m.plans = p;
    try step5_plan.makeArena(m, p, 32);

    var reqs: [6]step5_model.Request = undefined;
    var made: usize = 0;
    defer for (reqs[0..made]) |*r| r.deinit();
    var ptrs: [6]*step5_model.Request = undefined;
    var hs: [6]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (hs) |h| if (h.ctx != null) {
        _ = mlx.mlx_array_free(h);
    };
    for (0..6) |i| {
        reqs[i] = try step5_model.Request.init(testing.allocator, 0);
        made = i + 1;
        reqs[i].kv = plan_kv;
        ptrs[i] = &reqs[i];
        hs[i] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&hs[i], &[_]c_int{ 1, @intCast(cfg.hidden_size) }, 2, .float32, es));
        try mlx.check(mlx.mlx_array_eval(hs[i]));
        const lent = m.lend(&reqs[i]);
        defer lent.end();
        try m.reserveFor(64);
        try m.makeRequestLogits(&reqs[i]);
        _ = try m.ensureMtpState(&reqs[i], drafter.num_layers);
        reqs[i].last_hidden = hs[i];
    }
    defer for (&reqs) |*r| {
        r.last_hidden = null;
    };

    const prev_gate = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(prev_gate) catch {};
    const ref0 = core.testPtrs().pool_refusals.*;

    var batch_out: [6]step5_mtp.Draft = undefined;
    const t1s = [_]u32{ 5, 6, 7, 8, 9, 10 };
    try step5_plan.runDraftBatch(m, &drafter, &ptrs, &t1s, drafter.num_layers, &batch_out);
    defer for (&batch_out) |*b| b.deinit();
    try testing.expectEqual(ref0, core.testPtrs().pool_refusals.*);
}

test "tensor api: null/non-Cooler guards, unary/binary promotion, floor_divide, sumAxis, fastRope, and prefix_compat latch" {
    try mlx.requireGpu();
    step5_held.releaseHeld();
    const was_en = mlx.engine.enabled;
    defer test_support.restoreEngine(was_en);

    // Build a small Cooler u8 array for metadata and prefix_compat checks.
    const u8_one = blk: {
        const v = [_]u8{7};
        break :blk try mlx.newData(&v, &.{1}, .uint8);
    };
    defer _ = mlx.mlx_array_free(u8_one);
    try testing.expect(api.isOurs(u8_one));

    mlx.engine.enabled = true;
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    defer {
        api.engine.close();
        api.engine.trim();
    }

    // 1. Null boundary safety.
    try testing.expectEqual(@as(usize, 0), api.getShape(api.none).len);
    try testing.expectEqual(@as(usize, 0), api.ndim(api.none));
    try testing.expectEqual(@as(usize, 0), api.size(api.none));
    try testing.expect(!api.isAvailable(api.none));
    try expectError(error.TensorNull, api.eval(api.none));
    try expectError(error.TensorNull, api.data(f32, api.none));
    try api.evalAll(&.{api.none});
    try api.asyncEval(&.{api.none});

    // 2. data(T, a) divisibility and alignment guards.
    const u8_arr = try api.newData(&[_]u8{ 1, 2, 3, 4, 5 }, &.{5}, .uint8);
    defer api.free(u8_arr);
    try expectError(error.TensorDtype, api.data(u32, u8_arr));
    const odd_slice = try api.slice(u8_arr, &.{1}, &.{5}, &.{1});
    defer api.free(odd_slice);
    try expectError(error.TensorDtype, api.data(u32, odd_slice));

    // 3. unary float promotion on int32 inputs and bool refusal on .negative.
    const i_in = try api.newData(&[_]i32{ 0, 1, 4 }, &.{3}, .int32);
    defer api.free(i_in);
    const sq = try api.unary(.sqrt, i_in);
    defer api.free(sq);
    try testing.expectEqual(api.Dtype.float32, api.dtype(sq));
    const sq_v = try api.data(f32, sq);
    try testing.expectApproxEqAbs(@as(f32, 0.0), sq_v[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 1.0), sq_v[1], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 2.0), sq_v[2], 1e-5);

    const ex = try api.unary(.exp, i_in);
    defer api.free(ex);
    try testing.expectEqual(api.Dtype.float32, api.dtype(ex));
    try testing.expectApproxEqAbs(@as(f32, 1.0), (try api.data(f32, ex))[0], 1e-5);

    const b_arr = try api.newData(&[_]bool{ true, false }, &.{2}, .bool_);
    defer api.free(b_arr);
    try expectError(error.TensorDtype, api.unary(.negative, b_arr));

    // 4. binary promotion + floor_divide signed/unsigned/float/bool edge cases.
    const si_a = try api.newData(&[_]i32{ -7, 7, -6, -7 }, &.{4}, .int32);
    defer api.free(si_a);
    const si_b = try api.newData(&[_]i32{ 3, -3, 3, -3 }, &.{4}, .int32);
    defer api.free(si_b);
    const fd_i = try api.binary(.floor_divide, si_a, si_b);
    defer api.free(fd_i);
    try testing.expectEqual(api.Dtype.int32, api.dtype(fd_i));
    try testing.expectEqualSlices(i32, &.{ -3, -3, -2, 2 }, try api.data(i32, fd_i));

    const ui_a = try api.newData(&[_]u32{ 7, 6 }, &.{2}, .uint32);
    defer api.free(ui_a);
    const ui_b = try api.newData(&[_]u32{ 3, 3 }, &.{2}, .uint32);
    defer api.free(ui_b);
    const fd_u = try api.binary(.floor_divide, ui_a, ui_b);
    defer api.free(fd_u);
    try testing.expectEqual(api.Dtype.uint32, api.dtype(fd_u));
    try testing.expectEqualSlices(u32, &.{ 2, 2 }, try api.data(u32, fd_u));

    const f_a = try api.newData(&[_]f32{ -7.0, 7.0 }, &.{2}, .float32);
    defer api.free(f_a);
    const f_b = try api.newData(&[_]f32{ 3.0, -3.0 }, &.{2}, .float32);
    defer api.free(f_b);
    const fd_f = try api.binary(.floor_divide, f_a, f_b);
    defer api.free(fd_f);
    try testing.expectEqual(api.Dtype.float32, api.dtype(fd_f));
    const fd_fv = try api.data(f32, fd_f);
    try testing.expectEqual(@as(f32, -3.0), fd_fv[0]);
    try testing.expectEqual(@as(f32, -3.0), fd_fv[1]);

    // int32 / int32 true divide promotes to float32; floor_divide on bool is refused.
    const td = try api.binary(.divide, si_a, si_b);
    defer api.free(td);
    try testing.expectEqual(api.Dtype.float32, api.dtype(td));
    try expectError(error.TensorDtype, api.binary(.floor_divide, b_arr, b_arr));

    // 5. sumAxis dtype promotion (bool/u8 -> i32/u32), negative axis, keepdims.
    const u8_mat = try api.newData(&[_]u8{ 200, 100, 50, 250 }, &.{ 2, 2 }, .uint8);
    defer api.free(u8_mat);
    const sum_keep = try api.sumAxis(u8_mat, -1, true);
    defer api.free(sum_keep);
    try testing.expectEqual(api.Dtype.uint32, api.dtype(sum_keep));
    try testing.expectEqualSlices(c_int, &.{ 2, 1 }, api.getShape(sum_keep));
    try testing.expectEqualSlices(u32, &.{ 300, 300 }, try api.data(u32, sum_keep));

    const sum_drop = try api.sumAxis(b_arr, -1, false);
    defer api.free(sum_drop);
    try testing.expectEqual(api.Dtype.int32, api.dtype(sum_drop));
    try testing.expectEqual(@as(usize, 0), api.getShape(sum_drop).len);
    try testing.expectEqualSlices(i32, &.{1}, try api.data(i32, sum_drop));

    // 6. fastRope validation and set self-assignment / copy.
    try expectError(error.TensorUnsupported, api.fastRope(f_a, 2, false, null, 1.0, 0, api.none));
    try expectError(error.TensorUnsupported, api.fastRope(f_a, 2, false, 10000.0, 1.0, 0, f_b));
    try expectError(error.TensorShape, api.fastRope(f_a, 0, false, 10000.0, 1.0, 0, api.none));

    var self_arr = try api.copy(f_a);
    defer api.free(self_arr);
    try api.set(&self_arr, self_arr);
    try testing.expectEqualSlices(f32, &.{ -7.0, 7.0 }, try api.data(f32, self_arr));

    // 7. prefix_compat error-latch clearing/preservation and boundary array metadata.
    try testing.expectEqual(@as(usize, 0), api.getShape(api.none).len);
    try testing.expectEqual(@as(usize, 0), api.ndim(api.none));
    try testing.expectEqual(api.Dtype.float32, api.dtype(api.none));
    try testing.expectEqual(@as(usize, 0), api.size(api.none));
    try testing.expectEqual(@as(usize, 0), api.itemsize(api.none));
    try testing.expectEqualSlices(c_int, &.{1}, api.getShape(u8_one));
    try testing.expectEqual(@as(usize, 1), api.ndim(u8_one));
    try testing.expectEqual(api.Dtype.uint8, api.dtype(u8_one));
    try testing.expectEqual(@as(usize, 1), api.size(u8_one));
    try testing.expectEqual(@as(usize, 1), api.itemsize(u8_one));

    const P = api.prefix_compat;
    try testing.expectEqual(@as(usize, 0), P.getShape(api.none).len);
    try testing.expectEqual(@as(usize, 0), P.mlx_array_size(api.none));
    try testing.expectEqual(api.Dtype.float32, P.mlx_array_dtype(api.none));
    try testing.expectEqual(api.Dtype.uint8, P.mlx_array_dtype(u8_one));
    try testing.expectEqualSlices(c_int, &.{1}, P.getShape(u8_one));
    try testing.expectEqual(@as(usize, 1), P.mlx_array_size(u8_one));
    try testing.expectEqual(mlx.memoryRefusals(), P.memoryRefusals());

    try testing.expect(!P.errorPending());
    mlx.latchErrorForTest("synthetic prefix_compat latch test");
    try testing.expect(P.errorPending());
    // When had_error == true, dropLatchedErrorUnless must preserve the pre-existing latch.
    P.dropLatchedErrorUnless(true);
    try testing.expect(P.errorPending());
    // When had_error == false, dropLatchedErrorUnless must clear the newly latched error.
    P.dropLatchedErrorUnless(false);
    try testing.expect(!P.errorPending());
    try testing.expect(!mlx.errorPending());
}

test "step5 stq: step5_embed.Gather uses shared butterfly Hadamard rowFromId with parity and eliminates duplicate embed PSOs" {
    const exl3 = @import("sushi_trellis");
    const step5_embed = @import("step5_embed.zig");
    const step5_metallib = @import("metallib.zig");

    // Live Drift #1: Step-5 shares `exl3.stq_embed.Gather` and has zero duplicate `step5_embed_*` PSOs.
    try testing.expect(step5_embed.Gather == exl3.stq_embed.Gather);
    try testing.expect(std.mem.indexOf(u8, step5_embed.ROW_FROM_ID_SOURCE, "metal::popcount") != null);
    for (step5_metallib.specs) |sp| {
        try testing.expect(!std.mem.startsWith(u8, sp.name, "step5_embed_"));
    }

    try mlx.requireGpu();
    step5_held.releaseHeld();
    const was = mlx.engine.isEnabled();
    defer test_support.restoreEngine(was);
    mlx.engine.enabled = true;
    defer {
        mlx.engine.close();
        mlx.engine.trim();
    }

    const es = mlx.gpuStream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x57e5e4b);
    const dim: usize = 256;
    const vocab: usize = 512;
    const tb = try exl3.trunk.TestBank.init(arena.allocator(), prng.random(), dim, vocab, 64);
    const tensors = try tb.tensors();
    defer for (tensors) |arr| {
        _ = mlx.mlx_array_free(arr);
    };

    var o: Ops = .{ .s = es };
    defer o.deinit();
    const w = try o.reshape(tensors[0], &.{ 1, @intCast(dim / 16), @intCast(vocab / 16), 64 });
    const suh = try o.reshape(tensors[1], &.{ 1, @intCast(dim) });
    const svh = try o.reshape(tensors[2], &.{ 1, @intCast(vocab) });
    const dec = exl3.format.Decode.tabled(.spec1, .w15);
    const bank: step5_stq.Bank = .{ .w = w, .suh = suh, .svh = svh, .dec = dec };

    var host = try step5_stq.EmbedGather.of(a, bank);
    defer host.deinit(a);
    const gpu: step5_embed.Gather = .{ .bank = bank };

    const ids = [_]u32{ 0, 1, 63, 127, 128, 129, 255, 384, 511 };
    const host_out = try a.alloc(f32, ids.len * dim);
    defer a.free(host_out);
    try host.rows(a, &ids, host_out);

    const gpu_rows_arr = try o.own(try gpu.rows(a, es, &ids));
    const gpu_rows = (try api.data(f32, gpu_rows_arr))[0 .. ids.len * dim];
    try testing.expectEqualSlices(u32, @ptrCast(host_out), @ptrCast(gpu_rows));

    for (ids, 0..) |tid, idx| {
        var ro: Ops = .{ .s = es };
        defer ro.deinit();
        const id_arr = if (idx % 2 == 0)
            try ro.own(try mlx.newData(&[_]u32{tid}, &.{1}, .uint32))
        else
            try ro.own(try mlx.newData(&[_]i32{@intCast(tid)}, &.{1}, .int32));
        const got_arr = try ro.own(try gpu.rowFromId(es, id_arr));
        const got = (try api.data(f32, got_arr))[0..dim];
        const want = host_out[idx * dim ..][0..dim];
        var max_diff: f32 = 0;
        for (want, got) |wv, gv| {
            const d = @abs(wv - gv);
            if (d > max_diff) max_diff = d;
        }
        try testing.expect(max_diff < 1e-4);
    }

    const bad_suh_f32 = try o.zeros(&.{ 1, @intCast(dim) }, .float32);
    const bad_gpu: step5_embed.Gather = .{ .bank = .{ .w = w, .suh = bad_suh_f32, .svh = svh, .dec = dec } };
    try expectError(error.BadTrellisShape, bad_gpu.rows(a, es, &.{0}));
    try expectError(error.TokenOutOfRange, gpu.rows(a, es, &.{ 0, vocab }));
}

test "step5 stq: streamed STQ matches resident STQ byte-for-byte across decode, multi-group, and wide prefill (STEP5_STQ_TINY)" {
    const dir_ptr = std.c.getenv("STEP5_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(dir_ptr);
    try api.requireGpu();

    const step5_load = @import("step5_load.zig");
    const model_parse = @import("../model_parse.zig");
    const expert_plan = @import("../expert_plan_types.zig");
    const expert_stream = @import("../expert_stream_types.zig");

    @import("../test_rest.zig").releaseHeld();
    const was = api.engine.isEnabled();
    const was_own = api.engine.ownWeights();
    defer {
        api.engine.setOwnWeights(was_own);
        test_support.restoreEngine(was);
    }
    api.engine.enabled = true;
    api.engine.setOwnWeights(true);
    defer {
        api.engine.close();
        api.engine.trim();
    }

    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();

    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var cfg = try model_parse.parseConfig(io, a, dir);
    defer cfg.deinit(a);
    const own = @import("step5_config.zig").of(&cfg) orelse return error.Step5ConfigMissing;
    const quant = try @import("step5_stq.zig").readQuant(io, a, dir);
    if (quant.expert) |dec| try @import("sushi_trellis").kernels.prepareGemmNax(dec, .tile_major, es);
    if (quant.trunk) |dec| try @import("sushi_trellis").kernels.prepareGemmNax(dec, .pack, es);

    // 1. Resident STQ baseline (`moeStqRouted`, rounds routed sum to BF16).
    cfg.expert_streaming = false;
    var w_res = (try step5_load.weights(io, a, dir, &cfg, false)) orelse return error.Step5ExpertLayout;
    defer w_res.deinit();
    var m_res = try step5_model.Model.initWith(a, own, &w_res, es, .{ .quant = quant });
    defer m_res.deinit();

    // 2. Streamed STQ geometry & per-expert byte size (`Model.initWith` mutates its weights map on pack/drop).
    cfg.expert_streaming = true;
    const per_exp = (try expert_plan.expertBillFor(a, dir, cfg.expertGeometry(), .trellis_k4)).expert_bytes;

    const runLogitsBits = struct {
        fn run(alloc: std.mem.Allocator, mdl: *step5_model.Model, eng: ?*expert_stream.Engine, ids: []const u32) ![]u32 {
            mdl.reset();
            if (eng) |e| e.beginForward();
            defer if (eng) |e| e.finishForward(ids.len);
            const logits = try mdl.forwardReadout(ids, .all);
            defer api.free(logits);
            const c = try api.contiguous(logits);
            defer api.free(c);
            const n = api.size(c);
            const raw = (try api.data(f32, c))[0..n];
            const out = try alloc.alloc(u32, n);
            for (raw, out) |v, *d| d.* = @bitCast(v);
            return out;
        }
    }.run;

    const ids_1 = [_]u32{7};
    const ids_4 = [_]u32{ 3, 19, 42, 107 };
    var ids_20: [20]u32 = undefined;
    for (&ids_20, 0..) |*id, i| id.* = @intCast((i * 17 + 5) % own.vocab_size);

    const res_1 = try runLogitsBits(a, m_res, null, &ids_1);
    defer a.free(res_1);
    const res_4 = try runLogitsBits(a, m_res, null, &ids_4);
    defer a.free(res_4);
    const res_20 = try runLogitsBits(a, m_res, null, &ids_20);
    defer a.free(res_20);

    // Case A: Single-group streamed (`slots = 4 < 8`, exercises Branch 2 on 1-row decode & Branch 1/3 on 20-row prefill).
    {
        var w_str = (try step5_load.weights(io, a, dir, &cfg, false)) orelse return error.Step5ExpertLayout;
        defer w_str.deinit();
        const cache_bytes = 4 * @as(u64, cfg.expertLayerCount()) * per_exp;
        var eng = try expert_stream.Engine.initWithOptions(a, dir, cfg.expertGeometry(), cache_bytes, es, .{ .layout = .trellis_k4, .tile_major = true });
        defer eng.deinit();
        try testing.expect(!eng.plan.resident);
        var m_str = try step5_model.Model.initWith(a, own, &w_str, es, .{ .experts = &eng, .quant = quant });
        defer m_str.deinit();

        const str_1 = try runLogitsBits(a, m_str, &eng, &ids_1);
        defer a.free(str_1);
        try testing.expectEqualSlices(u32, res_1, str_1);

        const str_20 = try runLogitsBits(a, m_str, &eng, &ids_20);
        defer a.free(str_20);
        try testing.expectEqualSlices(u32, res_20, str_20);
    }

    // Case B: Tight cache (`slots = 2 < 8`) forcing multi-group accumulation (`n_groups > 1`, Branch 3) on 4-row batch.
    {
        var w_str = (try step5_load.weights(io, a, dir, &cfg, false)) orelse return error.Step5ExpertLayout;
        defer w_str.deinit();
        const cache_bytes = 2 * @as(u64, cfg.expertLayerCount()) * per_exp;
        var eng = try expert_stream.Engine.initWithOptions(a, dir, cfg.expertGeometry(), cache_bytes, es, .{ .layout = .trellis_k4, .tile_major = true });
        defer eng.deinit();
        try testing.expect(!eng.plan.resident);
        try testing.expect(eng.slotsPerLayer() <= 2);
        var m_str = try step5_model.Model.initWith(a, own, &w_str, es, .{ .experts = &eng, .quant = quant });
        defer m_str.deinit();

        const str_4 = try runLogitsBits(a, m_str, &eng, &ids_4);
        defer a.free(str_4);
        try testing.expectEqualSlices(u32, res_4, str_4);
    }
}
