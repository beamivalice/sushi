const std = @import("std");
const model = @import("mistral5_model.zig");
const native = @import("mistral5_sched.zig");
const sched = @import("../arch/sched.zig");
const Trunk = @import("../trunk.zig").Trunk;
const Slot = @import("../scheduler/state.zig").Slot;
const idx_mod = @import("mistral5_index.zig");
const expectError = @import("../test_expect.zig").expectError;
const needsScores = @import("mistral5_mtp.zig").needsScores;

comptime {
    if (@import("build_options").host_tier) {
        @import("forward_exports.zig").exportForwardOnly();
        @import("arch.zig").exportUpperHooks();
    }
}

test "mistral5 draft score boundary includes the step and every slot" {
    var a: model.Request = .{};
    var b: model.Request = .{};
    a.cache = .{ .pos = 1 };
    b.cache = .{ .pos = idx_mod.topk - 1 };
    try std.testing.expect(!needsScores(&.{ &a, &b }, 1));
    try std.testing.expect(needsScores(&.{ &a, &b }, 2));
}

test "mistral5 packed prefill caps each joined span at the chunk and group limits" {
    var xfm: Trunk = undefined;
    xfm.arch = .mistral5;
    xfm.arch_state = .{};
    xfm.config = .{ .model_type = "mistral5", .static_prefill_chunk = 512 };
    const mistral5_state = @import("mistral5_state.zig");
    var m: model.Model = undefined;
    m.stream = null;
    mistral5_state.of(&xfm).model = @ptrCast(&m);
    try std.testing.expectEqual(64, native.packedMaxTokens(&xfm));
    xfm.config.static_prefill_chunk = 12;
    try std.testing.expectEqual(12, native.packedMaxTokens(&xfm));
    var loaded: @import("../model_registry.zig").LoadedModel = undefined;
    loaded.config = &xfm.config;
    loaded.handle = @import("../arch/handle.zig").handleOf(&xfm);
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &loaded);
    var prompt: [13]u32 = @splat(1);
    slot.full_prompt = &prompt;
    slot.request = try sched.NativeRequest.create(.mistral5, std.testing.allocator, model.Request{});
    defer if (slot.request) |*r| r.deinit();
    try std.testing.expect(!native.packedPrefillEligible(&sched.slotViewConst(&slot)));
    slot.full_prompt = prompt[0..12];
    try std.testing.expect(native.packedPrefillEligible(&sched.slotViewConst(&slot)));
    slot.cached_tokens = 1;
    try std.testing.expect(!native.packedPrefillEligible(&sched.slotViewConst(&slot)));
    slot.cached_tokens = 0;
    slot.media_start = 0;
    try std.testing.expect(!native.packedPrefillEligible(&sched.slotViewConst(&slot)));
    slot.media_start = null;
    slot.vision_embeddings = @import("../tensor/api.zig").none;
    try std.testing.expect(!native.packedPrefillEligible(&sched.slotViewConst(&slot)));
    slot.vision_embeddings = null;
    var driver: @TypeOf(slot.prefillDriver().?.*) = undefined;
    driver.state = .{ .restore = .{ .target = null, .rec = .none } };
    driver.hot_matched = 0;
    slot.setPrefillDriver(&driver);
    try std.testing.expect(!native.packedPrefillEligible(&sched.slotViewConst(&slot)));
    driver.state = .{ .restore = null };
    try std.testing.expect(native.packedPrefillEligible(&sched.slotViewConst(&slot)));
    xfm.config.pinned_prefill_chunk = 10;
    try std.testing.expect(!native.packedPrefillEligible(&sched.slotViewConst(&slot)));
    xfm.config.pinned_prefill_chunk = 0;
    xfm.config.interleave_prefill_chunk = 8;
    try std.testing.expect(!native.packedPrefillEligible(&sched.slotViewConst(&slot)));
}

test "mistral5 packed prefill keeps unequal spans independent and rejects overflow before forwarding" {
    var a: model.Request = .{ .limit = 5 };
    var b: model.Request = .{ .limit = 7 };
    var layout: native.PackedLayout = .{ .limit = 12 };
    try expectError(error.Mistral5ContextExceeded, layout.append(&a, 0, 6));
    try expectError(error.Mistral5ContextExceeded, layout.append(&a, 4, 2));
    try expectError(error.Mistral5ContextExceeded, layout.append(&a, std.math.maxInt(usize), 1));
    try std.testing.expectEqual(0, try layout.append(&a, 0, 5));
    try expectError(error.InvalidMistral5Input, layout.append(&a, 0, 1));
    try expectError(error.PackedPrefillUnsupported, layout.append(&b, 0, 8));
    try std.testing.expectEqual(5, try layout.append(&b, 0, 7));
    try std.testing.expectEqual(12, layout.total);
    try std.testing.expect(layout.groups[0].req == &a and layout.groups[0].rows == 5);
    try std.testing.expect(layout.groups[1].req == &b and layout.groups[1].rows == 7);
}

test "mistral5 packed prefill honors streamed expert capacity and cache-dependent routing" {
    var xfm: Trunk = undefined;
    xfm.arch = .mistral5;
    xfm.arch_state = .{};
    const M5Config = @import("mistral5_config.zig").Config;
    const mistral5_state = @import("mistral5_state.zig");
    const c = try M5Config.parseParamsJson(std.testing.allocator, @import("mistral5_fixtures.zig").flash_config);
    xfm.config = .{ .model_type = "mistral_large5", .expert_streaming = true, .expert_cache_slots = 128 };
    M5Config.set(&xfm.config, c);
    defer if (M5Config.ofMut(&xfm.config)) |mc| mc.deinit(std.testing.allocator);
    var m: model.Model = undefined;
    var stream: @import("mistral5_stream.zig").StreamEngine = undefined;
    stream.bias_ctrl = @import("../expert_bias/controller.zig").BiasController.init(std.testing.allocator, .{
        .layers = 0,
        .experts = 0,
        .score_kind = .signed_logit_with_bias,
        .load_env_profile = false,
        .use_disk_cache = false,
    });
    defer stream.bias_ctrl.deinit();
    m.stream = &stream;
    mistral5_state.of(&xfm).model = @ptrCast(&m);
    try std.testing.expect(native.packedMaxTokens(&xfm) >= 2);
    try std.testing.expectEqual(native.coolerRows(&xfm.config).rows, native.packedMaxTokens(&xfm));
    stream.bias_ctrl.target_delta = 0.1;
    try std.testing.expectEqual(0, native.packedMaxTokens(&xfm));
    stream.bias_ctrl.target_delta = 0;
    xfm.config.expert_cache_slots = 2;
    try std.testing.expectEqual(0, native.packedMaxTokens(&xfm));
}

const prefix = @import("mistral5_prefix.zig");

test "mistral5 prefix sidecar binding isolates concurrent slots and ignores failed captures" {
    var rt: @import("mistral5_offload.zig").Runtime = undefined;
    rt.max_slots = 2;
    rt.slot_free = @splat(false);
    rt.slot_req_gen = @splat(1);
    var m: model.Model = undefined;
    m.kv_offload = &rt;
    m.sidecar_slots = @splat(.{});
    m.restore_slots = @splat(.{});
    m.s = .{};
    const mistral5_state = @import("mistral5_state.zig");
    var xfm: Trunk = undefined;
    xfm.arch = .mistral5;
    xfm.arch_state = .{};
    mistral5_state.of(&xfm).model = @ptrCast(&m);
    xfm.config = .{ .model_type = "mistral5", .kv_offload_active = true };
    var loaded: @import("../model_registry.zig").LoadedModel = undefined;
    loaded.config = &xfm.config;
    loaded.handle = @import("../arch/handle.zig").handleOf(&xfm);
    var slots: [2]Slot = undefined;
    for (&slots, 0..) |*slot, i| {
        slot.* = Slot.initForTest(std.testing.io, std.testing.allocator, &loaded);
        slot.request = try sched.NativeRequest.create(.mistral5, std.testing.allocator, model.Request{ .offload_slot = @intCast(i) });
    }
    defer for (&slots) |*slot| {
        if (slot.request) |*req| {
            if (req.as(.mistral5, model.Request)) |r| r.offload_rt = null;
            req.deinit();
        }
    };
    for (&slots, 0..) |*slot, i| {
        var v = sched.slotView(slot, @intCast(i));
        _ = native.restoreTarget(&v, &xfm) orelse return error.MissingTarget;
    }
    for (&slots, 0..) |*slot, i| {
        var v = sched.slotView(slot, @intCast(i));
        native.restoreResume(&v, &xfm);
        slot.request.?.as(.mistral5, model.Request).?.last_kvp_restored_entry = i + 1;
        native.restoreEnd(&v, &xfm);
    }
    var tier: @import("../kv_disk_client.zig").DiskTier = undefined;
    for (&slots, 0..) |*slot, i| {
        try std.testing.expect(try prefix.restoreKvOffloadSidecar(&xfm, &slot.cache, null, null, &tier, i + 1, 0, 0, .{}));
    }
    var ctx: @import("../trunk.zig").ForwardCtx = undefined;
    ctx.arch_ctx = .{};
    for (&slots, 0..) |*slot, i| {
        const r = slot.request.?.as(.mistral5, model.Request).?;
        r.spec = .{ .gdp_count = 0, .dsa_count = 0 };
        r.cache = .{ .spec = r.spec, .pos = i + 1 };
        ctx.cache = &slot.cache;
        mistral5_state.ctxOf(&ctx).request = r;
        var cp = (try prefix.captureCheckpoint(std.testing.allocator, &xfm, &ctx, i + 1, true)).?;
        cp.deinit(std.testing.allocator);
    }
    try expectError(error.Mistral5CachePositionMismatch, prefix.captureCheckpoint(std.testing.allocator, &xfm, &ctx, 3, true));
    const a = @intFromPtr(&slots[0].cache);
    const b = @intFromPtr(&slots[1].cache);
    try std.testing.expectEqual(0, m.lookupSidecarSlot(a).?);
    try std.testing.expectEqual(1, m.lookupSidecarSlot(b).?);
    try std.testing.expectEqual(2, m.sidecar_slots[1].captured_pos);
    rt.slot_free[0] = true;
    try std.testing.expectEqual(null, m.lookupSidecarSlot(a));
    rt.slot_free[0] = false;
    rt.slot_req_gen[0] += 1;
    try std.testing.expectEqual(null, m.lookupSidecarSlot(a));
    try std.testing.expectEqual(1, m.lookupSidecarSlot(b).?);
    m.bindSidecarSlot(b, null, 0);
    try std.testing.expectEqual(null, m.lookupSidecarSlot(b));
    rt.next_req_gen = std.math.maxInt(u32);
    try expectError(error.SlotGenerationExhausted, rt.allocSlot());
}

test "mistral5 RAM-only prefix cache under kv_offload_active retains offloaded KV and bills full checkpointReserve" {
    const M5Config = @import("mistral5_config.zig").Config;
    const mistral5_state = @import("mistral5_state.zig");
    var c = try M5Config.parseParamsJson(std.testing.allocator, @import("mistral5_fixtures.zig").config);
    defer c.deinit(std.testing.allocator);
    var cfg: @import("../model.zig").ModelConfig = .{ .model_type = "mistral5", .kv_offload_active = true };
    M5Config.set(&cfg, c);
    cfg.prefix_cache.stamped = true;
    cfg.prefix_cache.plan.disk.mode = .off;
    cfg.prefix_cache.plan.ram.enabled = true;
    cfg.stream_mtp_head = false;
    const state = @import("mistral5_state.zig");
    const launch_state = @import("../runtime_state.zig");
    const saved_cp_max = launch_state.shared().ssm_checkpoint_max;
    defer launch_state.shared().ssm_checkpoint_max = saved_cp_max;
    launch_state.shared().ssm_checkpoint_max = 16;
    // Two whole points and the fixed state of the lean ones a RAM-only prefill holds below them.
    const full = 2 * state.bytesForConfig(&c, 128, false) + (prefix.entry_checkpoint_cap - 1) * state.Spec.fromConfig(&c).fixedBytes();
    try std.testing.expectEqual(full, prefix.checkpointReserve(&cfg, 128, 0));

    // `--ssm-checkpoint-max` narrows the lean point reserve (1 => 0 lean points, 4 => 3 lean points).
    launch_state.shared().ssm_checkpoint_max = 1;
    try std.testing.expectEqual(2 * state.bytesForConfig(&c, 128, false), prefix.checkpointReserve(&cfg, 128, 0));
    launch_state.shared().ssm_checkpoint_max = 4;
    try std.testing.expectEqual(
        2 * state.bytesForConfig(&c, 128, false) + 3 * state.Spec.fromConfig(&c).fixedBytes(),
        prefix.checkpointReserve(&cfg, 128, 0),
    );
    launch_state.shared().ssm_checkpoint_max = 16;

    // Non-offload RAM+SSD does NOT over-bill lean prefill points when the disk tier is active;
    // when the disk tier is declined, it falls back to RAM-only billing (including lean points).
    var ram_ssd = cfg;
    ram_ssd.kv_offload_active = false;
    ram_ssd.prefix_cache.plan.disk = .{ .mode = .cap, .bytes = 20 << 30, .source = .flag };
    ram_ssd.prefix_cache.setRamActive(true);
    try std.testing.expectEqual(2 * state.bytesForConfig(&c, 128, false), prefix.checkpointReserve(&ram_ssd, 128, 0));
    ram_ssd.prefix_cache.setDiskDeclined(true);
    try std.testing.expectEqual(full, prefix.checkpointReserve(&ram_ssd, 128, 0));

    const api = @import("../tensor/api.zig");
    const plan = @import("../tensor/plan/plan_api.zig");
    const a = std.testing.allocator;
    var rec = plan.Recorder.begin(a);
    defer rec.deinit();
    var drv: plan.Driver = .{ .gpa = a };
    defer drv.deinit();
    try api.core_mod.beginRecording(.{ .dry = .{ .driver = &drv, .fill = .zeros } }, &rec);
    defer api.core_mod.endRecording() catch unreachable;

    var rt: @import("mistral5_offload.zig").Runtime = undefined;
    rt.slot_req_gen = @splat(1);
    var m: model.Model = undefined;
    m.s = .{};
    m.kv_offload = &rt;
    m.sidecar_slots = @splat(.{});
    m.own = .{ .spec = .{ .gdp_count = 0, .dsa_count = 1 }, .offload_rt = @ptrCast(&rt), .offload_slot = 0 };
    m.own.cache = .{ .spec = m.own.spec, .pos = 1, .capacity = 1, .offload_kv = true };
    m.own.cache.dsa[0].index = try api.zeros(&.{ 1, 132 }, .uint8);
    defer api.free(m.own.cache.dsa[0].index);
    var xfm: Trunk = undefined;
    xfm.config = cfg;
    xfm.arch_state = .{};
    mistral5_state.of(&xfm).model = @ptrCast(&m);
    var cache = try @import("../trunk.zig").KVCache.init(a, 0);
    defer cache.deinit();
    var ctx: @import("../trunk.zig").ForwardCtx = undefined;
    ctx.cache = &cache;
    ctx.arch_ctx = .{};
    const Case = struct { ram: bool, ssd: bool, keep_kv: bool };
    for ([_]Case{
        .{ .ram = true, .ssd = false, .keep_kv = true },
        .{ .ram = true, .ssd = true, .keep_kv = false },
        .{ .ram = false, .ssd = false, .keep_kv = false },
    }) |case| {
        xfm.config.prefix_cache.setRamActive(case.ram);
        var cp = (try prefix.captureCheckpoint(a, &xfm, &ctx, 1, case.ssd)).?;
        defer cp.deinit(a);
        try std.testing.expectEqual(case.keep_kv, cp.layers[0].conv_state.ctx != null);
        try std.testing.expect(cp.layers[0].ssm_state.ctx != null);
    }
}

test "mistral5 group copy-drafting respects copyArm and drafterFixedRows" {
    var gen: @import("../generate.zig").Generator = undefined;
    gen.drafter_copy = true;
    gen.opts = .{};
    gen.drafter_diag = .off;
    gen.drafter_policy = .{ .range = .{ .min_rows = 1, .max_rows = 8 } };
    gen.sampling = .{ .temperature = 0 };
    var ids: [@import("../mtp_lookup.zig").NGRAM - 1]u32 = @splat(1);
    gen.prompt_ids_owned = &ids;
    gen.generated_ids = .empty;
    const device = @import("sushi_device");
    const drafter = @import("mistral5_drafter.zig");
    const range = gen.drafter_policy.range;
    var xfm: Trunk = undefined;
    xfm.config = .{};
    xfm.arch_state = .{};
    const M5Config = @import("mistral5_config.zig").Config;
    var m5_cfg = std.mem.zeroes(M5Config);
    m5_cfg.pack = .{ .expert_format = .pair1 };
    m5_cfg.moe.expert_hidden_dim = 7168;
    M5Config.set(&xfm.config, m5_cfg);
    {
        const scope = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
        defer scope.end();
        const flash_arm = drafter.Hooks.copyArm(&xfm) orelse return error.MissingCopyArm;
        try std.testing.expectEqual(@as(usize, 4), flash_arm.exact_rows);
        try std.testing.expectEqual(@as(usize, 3), flash_arm.block);
        try std.testing.expect(!native.slotCopyEligible(&gen, false, false));
        try std.testing.expectEqual(@as(?usize, 3), drafter.rounds.drafterFixedRows(gen.sampling, range, false, false));

        M5Config.ofMut(&xfm.config).?.moe.expert_hidden_dim = 4096;
        const nano_arm = drafter.Hooks.copyArm(&xfm) orelse return error.MissingCopyArm;
        try std.testing.expectEqual(@as(usize, 8), nano_arm.exact_rows);
        try std.testing.expectEqual(@as(usize, 7), nano_arm.block);
        M5Config.ofMut(&xfm.config).?.moe.expert_hidden_dim = 7168;
    }
    const scope = device.withProfile(device.simdOnly());
    defer scope.end();
    const arm = drafter.Hooks.copyArm(&xfm) orelse return error.MissingCopyArm;
    try std.testing.expectEqual(8, arm.exact_rows);
    try std.testing.expectEqual(7, arm.block);
    try std.testing.expect(native.slotCopyEligible(&gen, false, true));
    gen.sampling = .{ .temperature = 0.7, .seed = 1 };
    try std.testing.expectEqual(@as(?usize, 3), drafter.rounds.drafterFixedRows(gen.sampling, range, false, true));
    try std.testing.expect(!native.slotCopyEligible(&gen, false, true));
    try std.testing.expect(native.slotCopyEligible(&gen, true, true));
}

test "mistral5 ragged G17 exact rows exclude the first sorted width" {
    const exact = @import("mistral5_mtp.zig").exactLosslessRowsG17;
    try std.testing.expectEqual(8, exact(25, 8));
    try std.testing.expectEqual(7, exact(8, 8));
    try std.testing.expectEqual(1, exact(2, 8));
    try std.testing.expectEqual(0, exact(1, 8));
}

test "mistral5 ragged G17 verification and copy stay below the NAX cutover" {
    const device = @import("sushi_device");
    const Hooks = @import("mistral5_drafter.zig").Hooks;
    const lossless = @import("mistral5_lossless_kernels.zig");
    const M5Config = @import("mistral5_config.zig").Config;
    var xfm: Trunk = undefined;
    xfm.config = .{};
    M5Config.set(&xfm.config, std.mem.zeroes(M5Config));
    const c = M5Config.ofMut(&xfm.config).?;
    c.pack = .{ .expert_format = .mxfp4 };
    c.moe.top_k = 8;
    {
        const scope = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
        defer scope.end();
        const rows: usize = if (lossless.naxMinRows() == 8) 7 else 8;
        try std.testing.expectEqual(rows, Hooks.exactVerifyRows(&xfm));
        try std.testing.expect(Hooks.widthExact(&xfm));
        try std.testing.expectEqual(rows - 1, Hooks.stageBlock(&xfm));
        const arm = Hooks.copyArm(&xfm) orelse return error.MissingCopyArm;
        try std.testing.expectEqual(rows, arm.exact_rows);
        try std.testing.expectEqual(rows - 1, arm.block);

        // Synthetic fanouts exercise the 512-pair boundary independently of row count.
        c.moe.top_k = 128;
        try std.testing.expectEqual(4, Hooks.exactVerifyRows(&xfm));
        c.moe.top_k = 257;
        try std.testing.expect(!Hooks.widthExact(&xfm));
        try std.testing.expectEqual(null, Hooks.copyArm(&xfm));
        try std.testing.expectEqual(0, Hooks.stageBlock(&xfm));
        // Hybrid probes take the stricter of PAIR1 and ragged G17 limits.
        c.pack = .{ .expert_format = .pair1, .hybrid_probe = true };
        c.moe.top_k = 8;
        c.moe.expert_hidden_dim = 4096;
        try std.testing.expectEqual(rows, Hooks.exactVerifyRows(&xfm));
        c.moe.expert_hidden_dim = 7168;
        try std.testing.expectEqual(@as(usize, 4), Hooks.exactVerifyRows(&xfm));
        c.moe.top_k = 257;
        try std.testing.expectEqual(@as(usize, 1), Hooks.exactVerifyRows(&xfm));
        try std.testing.expect(!Hooks.widthExact(&xfm));

        // Raw MXFP4 (pack == null) stays uncapped through max_rows.
        c.pack = null;
        c.moe.top_k = 8;
        try std.testing.expectEqual(@as(usize, 8), Hooks.exactVerifyRows(&xfm));
        c.pack = .{ .expert_format = .mxfp4 };
    }
    const scope = device.withProfile(device.simdOnly());
    defer scope.end();
    try std.testing.expectEqual(8, Hooks.exactVerifyRows(&xfm));
}

test "mistral5 shortlist coarseGeometry admits v*d >= 2^32 and specs use 64-bit offsets" {
    const shortlist = @import("mistral5_shortlist.zig");
    try std.testing.expect(shortlist.coarseGeometry(524_289, 8192));

    var saw_build = false;
    var saw_rerank = false;
    var saw_g1 = false;
    var saw_bf16 = false;
    var saw_rerank_batch = false;
    for (shortlist.specs) |spec| {
        try std.testing.expect(std.mem.indexOf(u8, spec.source, "w[v*d") == null);
        try std.testing.expect(std.mem.indexOf(u8, spec.source, "w+v*d") == null);
        try std.testing.expect(std.mem.indexOf(u8, spec.source, "codes[v*") == null);
        if (std.mem.eql(u8, spec.name, "sushi_m5_build_coarse2")) {
            saw_build = true;
            try std.testing.expect(std.mem.indexOf(u8, spec.source, "size_t(v)*size_t(d)") != null);
            try std.testing.expect(std.mem.indexOf(u8, spec.source, "size_t(v)*size_t(d/32)") != null);
            try std.testing.expect(std.mem.indexOf(u8, spec.source, "size_t(j/4)*size_t(n)+size_t(v)") != null);
        } else if (std.mem.eql(u8, spec.name, "sushi_m5_fast8_rerank")) {
            saw_rerank = true;
            try std.testing.expect(std.mem.indexOf(u8, spec.source, "size_t(v)*size_t(d)") != null);
            try std.testing.expect(std.mem.indexOf(u8, spec.source, "size_t(j/128)*size_t(w_shape[0])+size_t(v)") != null);
        } else if (std.mem.eql(u8, spec.name, "sushi_m5_build_coarse2_g1")) {
            saw_g1 = true;
            try std.testing.expect(std.mem.indexOf(u8, spec.source, "w+size_t(v)*w_shape[1]") != null);
            try std.testing.expect(std.mem.indexOf(u8, spec.source, "size_t(v)*4u*size_t(G)") != null);
        } else if (std.mem.eql(u8, spec.name, "sushi_m5_build_coarse2_bf16")) {
            saw_bf16 = true;
            try std.testing.expect(std.mem.indexOf(u8, spec.source, "w+size_t(v)*d") != null);
            try std.testing.expect(std.mem.indexOf(u8, spec.source, "size_t(v)*size_t(d/32)") != null);
        } else if (std.mem.eql(u8, spec.name, "sushi_m5_fast8_rerank_batch")) {
            saw_rerank_batch = true;
            try std.testing.expect(std.mem.indexOf(u8, spec.source, "size_t(row)*size_t(w_shape[1])") != null);
        }
    }
    try std.testing.expect(saw_build and saw_rerank and saw_g1 and saw_bf16 and saw_rerank_batch);
}

test "mistral5 bindRows reserves upfront, rejects mid-request mismatches, and reports rowCaps" {
    if (comptime @import("build_options").host_tier) return error.SkipZigTest;
    const api = @import("../tensor/api.zig");
    try api.requireGpu();
    const scope = api.enter(api.stream());
    defer scope.end();
    const a = std.testing.allocator;
    const m5_state = @import("mistral5_state.zig");
    const prefix_arch = @import("../arch/prefix.zig");
    var m: model.Model = undefined;
    m.s = api.stream();
    m.kv_offload = null;
    var r: m5_state.Request = .{ .limit = 64, .spec = .{ .gdp_count = 0, .dsa_count = 0 } };
    defer r.deinit();
    var xfm: Trunk = undefined;
    xfm.arch = .mistral5;
    xfm.config = .{ .model_type = "mistral5" };
    xfm.arch_state = .{};
    xfm.cooler_budget = .{};
    defer api.engine.forgetSlot(&xfm.cooler_budget);
    m5_state.of(&xfm).model = @ptrCast(&m);
    var cache = try @import("../trunk.zig").KVCache.init(a, 0);
    defer cache.deinit();
    var moe_offset: usize = 0;
    var ctx: @import("../trunk.zig").ForwardCtx = .{ .cache = &cache, .moe_seq_offset = &moe_offset, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    m5_state.ctxOf(&ctx).request = &r;
    for ([_][2]usize{ .{ 0, 0 }, .{ 48, 48 }, .{ 100, 64 } }) |c| {
        try prefix_arch.bindRows(&xfm, &ctx, c[0]);
        try std.testing.expectEqual(c[1], r.cache.capacity);
        try std.testing.expect(!xfm.cooler_budget.wide);
        try std.testing.expect(xfm.cooler_budget.cap == null);
        var room: @import("../trunk.zig").Room = .{};
        try prefix_arch.rowCaps(&xfm, &ctx, &room.rows);
        try std.testing.expectEqual(@as(u32, @intCast(c[1])), room.rows[0]);
    }
    // Mid-request position drift must fail instead of silently growing the cache.
    cache.step = 12;
    try expectError(error.Mistral5CachePositionMismatch, prefix_arch.bindRows(&xfm, &ctx, 48));
    // Open verify at a matching position must also fail.
    cache.step = 4;
    r.cache.pos = 4;
    try r.beginVerify(&.{1});
    defer r.dropVerify();
    try expectError(error.Mistral5CachePositionMismatch, prefix_arch.bindRows(&xfm, &ctx, 48));
}

test "mistral5 captureCheckpoint and bindRows enforce live headroom cap over stale pool_free and unwind" {
    if (comptime @import("build_options").host_tier) return error.SkipZigTest;
    const api = @import("../tensor/api.zig");
    try api.requireGpu();
    const was_enabled = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    const scope = api.enter(api.stream());
    defer scope.end();

    const bills_machine = @import("../billing/machine.zig");
    const bills_policy = @import("../billing/policy.zig");
    const gpu_mem = @import("../gpu_mem.zig");
    const MiB: u64 = 1 << 20;
    const wired_was = bills_machine.wiredLimitMbOverride().*;
    const act_was = gpu_mem.shared().active_bytes_override;
    const free_was = gpu_mem.shared().engine_free_override;
    defer {
        bills_machine.wiredLimitMbOverride().* = wired_was;
        gpu_mem.shared().active_bytes_override = act_was;
        gpu_mem.shared().engine_free_override = free_was;
        api.engine.budget(std.math.maxInt(u64)) catch {};
    }
    bills_machine.wiredLimitMbOverride().* = 10 * 1024;
    gpu_mem.shared().engine_free_override = 0;

    const a = std.testing.allocator;
    const m5_state = @import("mistral5_state.zig");
    const prefix_arch = @import("../arch/prefix.zig");
    var m: model.Model = undefined;
    m.s = api.stream();
    m.kv_offload = null;
    m.sidecar_slots = @splat(.{});
    var r: m5_state.Request = .{ .limit = 8192, .spec = .{ .gdp_count = 0, .dsa_count = 1 } };
    defer r.deinit();
    var xfm: Trunk = undefined;
    xfm.arch = .mistral5;
    xfm.config = .{ .model_type = "mistral5" };
    xfm.arch_state = .{};
    xfm.cooler_budget = .{};
    defer api.engine.forgetSlot(&xfm.cooler_budget);
    m5_state.of(&xfm).model = @ptrCast(&m);
    var cache = try @import("../trunk.zig").KVCache.init(a, 0);
    defer cache.deinit();
    var moe_offset: usize = 0;
    var ctx: @import("../trunk.zig").ForwardCtx = .{ .cache = &cache, .moe_seq_offset = &moe_offset, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    m5_state.ctxOf(&ctx).request = &r;

    gpu_mem.shared().active_bytes_override = 0;
    const base_room = bills_policy.headroomNow(&xfm.config, 0).bound();
    try std.testing.expect(base_room >= 8 * MiB);

    // Seed 4 MiB of stale free pool buffers (simulating a wide prefill chunk that just returned).
    {
        const scratch = try api.zeros(&.{1 << 20}, .float32);
        try api.evalAll(&.{scratch});
        api.free(scratch);
    }
    try std.testing.expect(api.engine.poolFree() >= 4 * MiB);

    // With 2 MiB of live headroom, binding 512 rows must evict stale pool_free.
    gpu_mem.shared().active_bytes_override = base_room - 2 * MiB;
    try std.testing.expectEqual(@as(u64, 2 * MiB), bills_policy.headroomNow(&xfm.config, 0).bound());
    try prefix_arch.bindRows(&xfm, &ctx, 1024);
    try std.testing.expect(api.engine.poolFree() < 4 * MiB);
    try std.testing.expect(!xfm.cooler_budget.wide and xfm.cooler_budget.cap == null);

    // Seed stale pool_free again and capture the entire bound prefix under the same cap.
    try std.testing.expectEqual(512, r.cache.capacity);
    r.cache.pos = r.cache.capacity;
    cache.step = r.cache.pos;
    {
        const scratch = try api.zeros(&.{1 << 20}, .float32);
        try api.evalAll(&.{scratch});
        api.free(scratch);
    }
    try std.testing.expect(api.engine.poolFree() >= 4 * MiB);
    var cp = (try prefix.captureCheckpoint(a, &xfm, &ctx, cache.step, false)).?;
    defer cp.deinit(a);
    try std.testing.expect(api.engine.poolFree() < 4 * MiB);
    try std.testing.expect(!xfm.cooler_budget.wide and xfm.cooler_budget.cap == null);

    // Under a 64 KiB headroom, both captureCheckpoint and growing bindRows refuse with PoolOverBudget and unwind.
    gpu_mem.shared().active_bytes_override = base_room - 64 * 1024;
    try std.testing.expectEqual(@as(u64, 64 * 1024), bills_policy.headroomNow(&xfm.config, 0).bound());
    try expectError(error.PoolOverBudget, prefix.captureCheckpoint(a, &xfm, &ctx, cache.step, false));
    try std.testing.expect(!xfm.cooler_budget.wide and xfm.cooler_budget.cap == null);
    try expectError(error.PoolOverBudget, prefix_arch.bindRows(&xfm, &ctx, 4096));
    try std.testing.expect(!xfm.cooler_budget.wide and xfm.cooler_budget.cap == null);
}

test "mistral5 dynamic vision: hasVisionWeights, visionAttachBytes (FAST8 vs BF16), TP2 rank>0 skip, and MediaVTable hooks" {
    const t = std.testing;
    const a = t.allocator;
    const arch_mod = @import("arch.zig");
    const media_mod = @import("mistral5_media.zig");
    const load_mod = @import("mistral5_load.zig");
    const cfg_mod = @import("mistral5_config.zig");
    const fixtures = @import("mistral5_fixtures.zig");
    const arch_media = @import("../arch/media.zig");
    const vtable = @import("../arch/vtable.zig");
    const vtable_builder = @import("../arch/vtable_builder.zig");
    const CheckpointCatalog = @import("../checkpoint_catalog.zig").CheckpointCatalog;
    const ModelConfig = @import("../model.zig").ModelConfig;
    const budget = @import("../billing/budget.zig");

    // 1. MediaVTable dynamic hooks: host table registers zero-I/O hooks, full table registers all 4 dynamic hooks.
    const host_vt = vtable.get(.mistral5);
    try t.expect(host_vt.config.facts.tp_vision_rank0_only);
    try t.expect(host_vt.media.dynamic_vision != null);
    const full_vt = comptime vtable_builder.build(.mistral5, arch_mod, &.{});
    const full_dv = full_vt.media.dynamic_vision orelse return error.TestUnexpectedResult;
    try t.expect(full_dv.attach_tower != null);
    try t.expect(full_dv.init_dry_tower_for_plan != null);
    try t.expect(full_vt.media.tower_make_media != null);
    try t.expect(full_vt.media.tower_encode_into != null);
    try t.expect(full_vt.media.tower_writes_media != null);

    // 2. Parse Nano-95B and Flash-422B configs and verify hasVisionWeights + visionAttachBytes (FAST8 vs BF16).
    for (
        [_][]const u8{ fixtures.config, fixtures.flash_config },
        [_]u64{ 1_697_013_760, 1_724_968_960 },
        [_]u64{ 3_339_231_232, 3_394_281_472 },
    ) |json, raw_fast8, raw_bf16| {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        var mc: ModelConfig = .{};
        try arch_mod.parseConfig(&mc, parsed.value.object, parsed.value.object);
        try t.expect(mc.has_vision);
        try t.expect(media_mod.claims(&mc));

        // Text-only checkpoint (vision weights missing): degrades cleanly.
        var empty_cat = CheckpointCatalog{ .arena = .init(a), .dir_path = "", .has_index = true };
        defer empty_cat.deinit();
        try empty_cat.weight_map.put(empty_cat.arena.allocator(), "tok_embeddings.weight", "s.safetensors");
        try t.expect(!arch_media.hasVisionWeights(&empty_cat, &mc));
        try t.expectEqual(@as(?u64, null), arch_media.visionAttachBytes(&empty_cat, &mc, false));
        try t.expectEqual(@as(?u64, null), arch_media.visionAttachBytes(&empty_cat, &mc, true));

        // Checkpoint with BF16 vision weights: ~3.34 GB (Nano) / ~3.39 GB (Flash).
        var bf16_cat = CheckpointCatalog{ .arena = .init(a), .dir_path = "", .has_index = true };
        defer bf16_cat.deinit();
        try bf16_cat.weight_map.put(bf16_cat.arena.allocator(), "vision_encoder.patch_conv.weight", "v.safetensors");
        try t.expect(arch_media.hasVisionWeights(&bf16_cat, &mc));
        const bf16_bytes = arch_media.visionAttachBytes(&bf16_cat, &mc, false) orelse return error.TestUnexpectedResult;
        try t.expect(bf16_bytes >= raw_bf16 and bf16_bytes < raw_bf16 + (1 << 20));
        // vision_bf16 flag does not change pre-packed on-disk BF16 footprint.
        try t.expectEqual(bf16_bytes, arch_media.visionAttachBytes(&bf16_cat, &mc, true).?);

        // Checkpoint with FAST8 vision weights (detected via scales or pack.vision_codec): ~1.70 GB / ~1.72 GB.
        var fast8_cat = CheckpointCatalog{ .arena = .init(a), .dir_path = "", .has_index = true };
        defer fast8_cat.deinit();
        try fast8_cat.weight_map.put(fast8_cat.arena.allocator(), "vision_encoder.patch_conv.weight", "v.safetensors");
        try fast8_cat.weight_map.put(fast8_cat.arena.allocator(), "vision_encoder.transformer.layers.0.attention.wq.scales", "v.safetensors");
        try t.expect(arch_media.hasVisionWeights(&fast8_cat, &mc));
        const fast8_bytes = arch_media.visionAttachBytes(&fast8_cat, &mc, false) orelse return error.TestUnexpectedResult;
        try t.expect(fast8_bytes >= raw_fast8 and fast8_bytes < raw_fast8 + (1 << 20));
        try t.expect(fast8_bytes * 2 > bf16_bytes - (100 << 20) and fast8_bytes < bf16_bytes);

        // Also detect FAST8 from pack.vision_codec when only patch_conv is in weight_map.
        var mc_fast8 = mc;
        cfg_mod.Config.ofMut(&mc_fast8).?.pack = .{ .vision_codec = .fast8 };
        try t.expectEqual(fast8_bytes, arch_media.visionAttachBytes(&bf16_cat, &mc_fast8, false).?);

        // 3. TP2 (tp_vision_rank0_only = true): rank 0 gets full attach bytes, rank > 0 skips dynamic vision cleanly.
        var tp_r0 = mc_fast8;
        tp_r0.tp = .{ .rank = 0, .size = 2 };
        try t.expectEqual(fast8_bytes, arch_media.visionAttachBytes(&fast8_cat, &tp_r0, false).?);

        var tp_r1 = mc_fast8;
        tp_r1.tp = .{ .rank = 1, .size = 2 };
        tp_r1.vision_dynamic = true;
        tp_r1.vision_attach_bytes = 0;
        try t.expectEqual(@as(?u64, 0), arch_media.visionAttachBytes(&fast8_cat, &tp_r1, false));
        // Streaming vision resolution on TP2 rank 1 yields vision.on = false, dynamic = false, attach_bytes = 0.
        const r1_vis = try budget.resolveStreamedVision(
            64 << 30,
            &tp_r1,
            .{ .trunk = 8 << 30, .mtp = 0, .vision = 0 },
            8 << 20,
            true,
        );
        try t.expect(!r1_vis.cost.on);
        try t.expect(!r1_vis.cost.dynamic);
        try t.expectEqual(@as(u64, 0), r1_vis.cost.attach_bytes);
        // Full-resident adoptLoaded propagates cleared dynamic vision state from rank 1 trunk config.
        var dst_r1 = tp_r1;
        dst_r1.keeps_tower = false;
        dst_r1.vision_dynamic = true;
        dst_r1.vision_attach_bytes = fast8_bytes;
        var loaded_r1 = tp_r1;
        loaded_r1.keeps_tower = false;
        loaded_r1.vision_dynamic = false;
        loaded_r1.vision_attach_bytes = 0;
        arch_mod.adoptLoaded(&dst_r1, &loaded_r1);
        try t.expect(!dst_r1.keeps_tower);
        try t.expect(!dst_r1.vision_dynamic);
        try t.expectEqual(@as(u64, 0), dst_r1.vision_attach_bytes);

        // Direct attach / visionWeights on TP2 rank > 0 rejects cleanly with MissingVisionWeights.
        try expectError(error.MissingVisionWeights, load_mod.visionWeights(t.io, a, "/nonexistent", &tp_r1));
        try expectError(error.MissingVisionWeights, media_mod.attachTower(t.io, a, "/nonexistent", tp_r1));
        try expectError(error.MissingVisionWeights, media_mod.initDryTowerForPlan(a, tp_r1));
    }

    // 4. Missing vision weights in disk index map to MissingVisionWeights (zero GPU needed).
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(t.io, .{
            .sub_path = "consolidated.safetensors.index.json",
            .data = "{\"weight_map\":{\"tok_embeddings.weight\":\"t.safetensors\"}}",
        });
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir_path = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
        const parsed = try std.json.parseFromSlice(std.json.Value, a, fixtures.config, .{});
        defer parsed.deinit();
        var mc: ModelConfig = .{};
        try arch_mod.parseConfig(&mc, parsed.value.object, parsed.value.object);
        try expectError(error.MissingVisionWeights, load_mod.visionWeights(t.io, a, dir_path, &mc));
    }
}

test "mistral5 expert_bias: dual-router ExpertBiasSpec (Nano vs Flash vs hybridProbe), unified scale, and router bias shapes" {
    const t = std.testing;
    const a = t.allocator;
    const arch_mod = @import("arch.zig");
    const M5Config = @import("mistral5_config.zig").Config;
    const fixtures = @import("mistral5_fixtures.zig");
    const moe_mod = @import("mistral5_moe.zig");
    const contract = @import("../expert_bias/contract.zig");
    const preset = @import("../expert_bias/preset.zig");
    const ModelConfig = @import("../model.zig").ModelConfig;

    comptime contract.verifyBound(arch_mod.ExpertBiasSpec, arch_mod.expert_bias_token);
    try t.expect(arch_mod.expert_bias_token.isValid());
    try t.expectEqualStrings("mistral5", arch_mod.expert_bias_token.arch);
    try t.expectEqual(preset.CacheBiasScale.unified, arch_mod.cache_bias_scale);
    try t.expectEqual(preset.CacheBiasScale.unified, arch_mod.expert_bias_token.preset_scale);
    // The arch streams outside the shared engine, so a draft round finds its rows' controller by this hook.
    try t.expect(arch_mod.runtime_traits.cache_bias_ctrl != null);

    // Unparsed config (no OwnConfig) yields null.
    const bare_cfg: ModelConfig = .{ .model_type = "mistral5" };
    try t.expectEqual(@as(?contract.RouterScoreKind, null), arch_mod.ExpertBiasSpec.routerScoreKind(&bare_cfg));

    // Nano (`router_bias_space: "score"`) -> .positive_score_with_bias.
    const nano_own = try M5Config.parseParamsJson(a, fixtures.config);
    var nano_cfg: ModelConfig = .{ .model_type = "mistral5" };
    M5Config.set(&nano_cfg, nano_own);
    defer if (M5Config.ofMut(&nano_cfg)) |mc| mc.deinit(a);
    try t.expect(M5Config.ofPtr(&nano_cfg).?.moe.bias_on_score);
    try t.expectEqual(contract.RouterScoreKind.positive_score_with_bias, arch_mod.ExpertBiasSpec.routerScoreKind(&nano_cfg).?);

    // Flash (`router_bias_space: "logit"`) -> .signed_logit_with_bias.
    const flash_own = try M5Config.parseParamsJson(a, fixtures.flash_config);
    var flash_cfg: ModelConfig = .{ .model_type = "mistral_large5" };
    M5Config.set(&flash_cfg, flash_own);
    defer if (M5Config.ofMut(&flash_cfg)) |mc| mc.deinit(a);
    try t.expect(!M5Config.ofPtr(&flash_cfg).?.moe.bias_on_score);
    try t.expectEqual(contract.RouterScoreKind.signed_logit_with_bias, arch_mod.ExpertBiasSpec.routerScoreKind(&flash_cfg).?);

    // hybridProbe() -> null regardless of bias_on_score.
    var probe_own = try M5Config.parseParamsJson(a, fixtures.config);
    probe_own.pack = .{ .hybrid_probe = true };
    var probe_cfg: ModelConfig = .{ .model_type = "mistral5" };
    M5Config.set(&probe_cfg, probe_own);
    defer if (M5Config.ofMut(&probe_cfg)) |mc| mc.deinit(a);
    try t.expect(M5Config.ofPtr(&probe_cfg).?.hybridProbe());
    try t.expectEqual(@as(?contract.RouterScoreKind, null), arch_mod.ExpertBiasSpec.routerScoreKind(&probe_cfg));

    // Router bias shape validation: Nano accepts [E] and [2*E]; Flash accepts ONLY [E]. A bias per row fits its own row count only.
    try t.expect(moe_mod.routerBiasShapeFits(&.{512}, 512, true, 2));
    try t.expect(moe_mod.routerBiasShapeFits(&.{1024}, 512, true, 2));
    try t.expect(!moe_mod.routerBiasShapeFits(&.{1023}, 512, true, 2));
    try t.expect(moe_mod.routerBiasShapeFits(&.{ 2, 1024 }, 512, true, 2));
    try t.expect(!moe_mod.routerBiasShapeFits(&.{ 2, 1024 }, 512, true, 3));
    try t.expect(!moe_mod.routerBiasShapeFits(&.{ 2, 1024 }, 512, true, 0));
    try t.expect(moe_mod.routerBiasShapeFits(&.{512}, 512, false, 2));
    try t.expect(moe_mod.routerBiasShapeFits(&.{ 2, 512 }, 512, false, 2));
    try t.expect(!moe_mod.routerBiasShapeFits(&.{1024}, 512, false, 2));
}

test "mistral5 expert_bias: BiasController v4 key separation (Nano vs Flash), fillPackedBias (Nano), and fillLogitShiftBias (Flash)" {
    const t = std.testing;
    const a = t.allocator;
    const stream_mod = @import("mistral5_stream.zig");
    const moe_mod = @import("mistral5_moe.zig");
    const bias_auto = @import("../expert_bias/bias_auto.zig");
    const ctrl_mod = @import("../expert_bias/controller.zig");
    const math = @import("../expert_bias/math.zig");
    const preset = @import("../expert_bias/preset.zig");

    // 1. v4 key separation between Nano (.positive_score_with_bias) and Flash (.signed_logit_with_bias) + disk cross-rejection.
    const k_nano = stream_mod.StreamEngine.biasAutoKey("/nonexistent/m5", .positive_score_with_bias, 36, 512, 4096);
    const k_nano_slash = stream_mod.StreamEngine.biasAutoKey("/nonexistent/m5///", .positive_score_with_bias, 36, 512, 4096);
    const k_flash = stream_mod.StreamEngine.biasAutoKey("/nonexistent/m5", .signed_logit_with_bias, 36, 512, 4096);
    try t.expectEqual(k_nano, k_nano_slash);
    try t.expect(k_nano != k_flash);

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
    var file_buf: [std.fs.max_path_bytes]u8 = undefined;
    const file_slice = try std.fmt.bufPrint(file_buf[0 .. file_buf.len - 1], "{s}/{x}.json", .{ dir_path, k_nano });
    file_buf[file_slice.len] = 0;
    const file_path: [:0]const u8 = file_buf[0..file_slice.len :0];
    const ratios = [_]f32{ 0.75, 1.25 };
    try bias_auto.saveProfileToV4(file_path, &ratios, 2, 128, .positive_score_with_bias);
    const loaded_nano = bias_auto.loadProfileFromV4(a, file_path, 2, 128, .positive_score_with_bias).?;
    defer a.free(loaded_nano);
    try t.expectEqual(@as(usize, 2), loaded_nano.len);
    // Loading a Nano profile as Flash (.signed_logit_with_bias) must be rejected.
    try t.expectEqual(@as(?[]f32, null), bias_auto.loadProfileFromV4(a, file_path, 2, 128, .signed_logit_with_bias));

    // 2. Nano BiasController: auto bounds strictly [verylow=0.20, high=1.20], never max=2.00; warmup suppresses Adaptive + sampling.
    var nano_ctrl = ctrl_mod.BiasController.init(a, .{
        .layers = 2,
        .experts = 8,
        .score_kind = .positive_score_with_bias,
        .scale = preset.CacheBiasScale.unified,
        .target_delta = preset.CacheBiasScale.unified.medium,
        .label = "auto",
        .auto_calibrate = true,
        .adaptive = true,
        .load_env_profile = false,
        .use_disk_cache = false,
    });
    defer nano_ctrl.deinit();
    try t.expectEqual(@as(f32, 0.70), nano_ctrl.adaptive.?.target);
    try t.expectEqual(@as(f32, 0.20), nano_ctrl.adaptive.?.floor);
    try t.expectEqual(@as(f32, 1.20), nano_ctrl.adaptive.?.ceiling);
    nano_ctrl.setWarmup(true);
    try t.expect(!nano_ctrl.shouldSample(0, false));
    try t.expectEqual(@as(?f32, null), nano_ctrl.onDecodeForward(1, 0, 10));
    nano_ctrl.setWarmup(false);
    for (0..bias_auto.Adaptive.adjust_every * 20) |_| {
        _ = nano_ctrl.onDecodeForward(1, 0, 10);
    }
    try t.expect(nano_ctrl.target_delta <= preset.CacheBiasScale.unified.high);
    try t.expect(nano_ctrl.target_delta < preset.CacheBiasScale.unified.max);

    // 3. Nano fillPackedBias with realistic p95-p05=0.27 bias spread and -inf dropped expert.
    const n_nano = 20;
    var nano_bias: [n_nano]f32 = undefined;
    var nano_scores: [n_nano]f32 = undefined;
    var nano_cached: [n_nano]i32 = @splat(-1);
    for (0..n_nano) |i| {
        // Linear spread from -0.135 to +0.135 (p95 - p05 ~= 0.27), with e=19 dropped (-inf).
        nano_bias[i] = if (i == n_nano - 1) -std.math.inf(f32) else -0.135 + 0.015 * @as(f32, @floatFromInt(i));
        nano_scores[i] = 1.0 / (1.0 + @exp(-(-1.0 + 0.15 * @as(f32, @floatFromInt(i)))));
    }
    nano_cached[0] = 0;
    nano_cached[5] = 1;
    var scratch: [n_nano]f32 = undefined;
    const b0 = math.biasAnchorQ05(&nano_bias, &scratch);
    var packed_buf: [2 * n_nano]f32 = undefined;
    const delta: f32 = preset.CacheBiasScale.unified.medium;
    math.fillPackedBias(&nano_cached, &nano_bias, b0, delta, &packed_buf);
    // Cached experts keep exact (bias, 1.0); -inf expert stays (-inf, 1.0) with zero NaN.
    try t.expectEqual(nano_bias[0], packed_buf[0]);
    try t.expectEqual(@as(f32, 1.0), packed_buf[n_nano + 0]);
    try t.expectEqual(nano_bias[5], packed_buf[5]);
    try t.expectEqual(@as(f32, 1.0), packed_buf[n_nano + 5]);
    try t.expect(std.math.isNegativeInf(packed_buf[n_nano - 1]));
    try t.expectEqual(@as(f32, 1.0), packed_buf[2 * n_nano - 1]);
    // Every expert's packed fma(score, mult, eff_bias) matches applyScoreBias bit-accurately.
    for (0..n_nano) |e| {
        const from_packed = @mulAdd(f32, nano_scores[e], packed_buf[n_nano + e], packed_buf[e]);
        const from_apply = math.applyScoreBias(nano_scores[e], nano_bias[e], b0, nano_cached[e] >= 0, delta, .positive_score_with_bias);
        if (std.math.isFinite(nano_bias[e])) {
            try t.expectApproxEqAbs(from_apply, from_packed, 1e-6);
        } else {
            try t.expect(std.math.isNegativeInf(from_packed));
            try t.expect(std.math.isNegativeInf(from_apply));
        }
    }
    // Critical delta gap for Nano is a finite positive inverse.
    const nano_gap = math.criticalDeltaGap(&nano_scores, &nano_bias, b0, .positive_score_with_bias).?;
    try t.expect(nano_gap > 0.0 and nano_gap <= math.max_critical_delta);

    // 4. Flash fillLogitShiftBias on realistic deeply negative logits (-18.74) with cached/uncached/-inf experts.
    const flash_logits = [_]f32{ -18.74, -18.10, -19.50, -17.80, -18.40 };
    const flash_bias = [_]f32{ 0.12, -0.08, 0.05, 0.20, -std.math.inf(f32) };
    const flash_cached = [_]i32{ 0, -1, -1, -1, -1 };
    var flash_out: [flash_logits.len]f32 = undefined;
    math.fillLogitShiftBias(&flash_cached, &flash_bias, delta, &flash_out);
    // Cached expert 0 stays untouched; uncached finite experts shift by exactly -delta; -inf stays -inf.
    try t.expectEqual(flash_bias[0], flash_out[0]);
    try t.expectApproxEqAbs(flash_bias[1] - delta, flash_out[1], 1e-6);
    try t.expectApproxEqAbs(flash_bias[3] - delta, flash_out[3], 1e-6);
    try t.expect(std.math.isNegativeInf(flash_out[4]));
    for (0..flash_logits.len) |e| {
        const from_shifted = flash_logits[e] + flash_out[e];
        const from_apply = math.applyScoreBias(flash_logits[e], flash_bias[e], 0.0, flash_cached[e] >= 0, delta, .signed_logit_with_bias);
        if (std.math.isFinite(flash_bias[e])) {
            try t.expectApproxEqAbs(from_apply, from_shifted, 1e-6);
        } else {
            try t.expect(std.math.isNegativeInf(from_shifted));
        }
    }
    // Critical delta gap for Flash equals exact (top1_key - top2_key) in logit+bias space.
    const flash_gap = math.criticalDeltaGap(&flash_logits, &flash_bias, 0.0, .signed_logit_with_bias).?;
    try t.expectApproxEqAbs(@as(f32, (-17.80 + 0.20) - (-18.10 - 0.08)), flash_gap, 1e-5);

    // 5. Non-multiple-of-4 Nano scalar-tail parity (`E = 13`) matching m5_route_row_impl<16, false>.
    const n_tail = 13;
    var tail_bias: [n_tail]f32 = undefined;
    var tail_scores: [n_tail]f32 = undefined;
    var tail_cached: [n_tail]i32 = @splat(-1);
    for (0..n_tail) |i| {
        tail_bias[i] = if (i == 12) -std.math.inf(f32) else -0.06 + 0.012 * @as(f32, @floatFromInt(i));
        tail_scores[i] = 1.0 / (1.0 + @exp(-(-0.8 + 0.2 * @as(f32, @floatFromInt(i)))));
    }
    tail_cached[2] = 0;
    tail_cached[9] = 1;
    var tail_scratch: [n_tail]f32 = undefined;
    const tail_b0 = math.biasAnchorQ05(&tail_bias, &tail_scratch);
    var tail_packed: [2 * n_tail]f32 = undefined;
    math.fillPackedBias(&tail_cached, &tail_bias, tail_b0, preset.CacheBiasScale.unified.high, &tail_packed);
    try t.expect(moe_mod.routerBiasShapeFits(&.{2 * n_tail}, n_tail, true, 1));
    try t.expect(!moe_mod.routerBiasShapeFits(&.{2 * n_tail}, n_tail, false, 1));
    for (0..n_tail) |e| {
        const from_packed = @mulAdd(f32, tail_scores[e], tail_packed[n_tail + e], tail_packed[e]);
        const from_apply = math.applyScoreBias(tail_scores[e], tail_bias[e], tail_b0, tail_cached[e] >= 0, preset.CacheBiasScale.unified.high, .positive_score_with_bias);
        if (std.math.isFinite(tail_bias[e])) {
            try t.expectApproxEqAbs(from_apply, from_packed, 1e-6);
        } else {
            try t.expect(std.math.isNegativeInf(from_packed));
        }
    }
}

test "mistral5 macro prefill eligibility guards reject resident, TP, kv-offload, vision, verify, and env opt-out" {
    const t = std.testing;
    const macro = @import("mistral5_macro.zig");
    const stream_mod = @import("mistral5_stream.zig");
    const W = @import("mistral5_weights.zig");
    const api = @import("../tensor/api.zig");
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const prev_env = if (std.c.getenv("SUSHI_MISTRAL5_MACRO_PREFILL")) |p|
        try t.allocator.dupeSentinel(u8, std.mem.span(p), 0)
    else
        null;
    defer {
        if (prev_env) |v| {
            _ = c_env.setenv("SUSHI_MISTRAL5_MACRO_PREFILL", v, 1);
            t.allocator.free(v);
        } else _ = c_env.unsetenv("SUSHI_MISTRAL5_MACRO_PREFILL");
    }
    _ = c_env.unsetenv("SUSHI_MISTRAL5_MACRO_PREFILL");

    var xfm: Trunk = undefined;
    xfm.arch = .mistral5;
    xfm.config = .{ .model_type = "mistral5", .expert_streaming = true, .expert_resident = false };
    xfm.arch_state = .{};
    xfm.imatrix = null;

    var blocks = [_]W.BlockW{.{
        .attention_connection = .{ .read_logit = api.none, .write_logit = api.none, .retention_logit = api.none },
        .attention_norm = api.none,
        .attention = .{ .gdp = undefined },
        .ffn = .{ .moe = .{
            .shortcut_moe_pre_norm = null,
            .shortcut_read_logit = null,
            .gate = .{ .weight = api.none },
            .router_biases = api.none,
            .routed_expert_down_proj = .{ .weight = api.none },
            .routed_expert_norm = api.none,
            .routed_expert_up_proj = .{ .weight = api.none },
            .shared_experts = .{ .w1 = .{ .weight = api.none }, .w2 = .{ .weight = api.none } },
            .bank = .{ .streamed = 0 },
        } },
    }};

    var dummy_stream: stream_mod.StreamEngine = undefined;
    var dummy_offload: @import("mistral5_offload.zig").Runtime = undefined;
    var m: model.Model = undefined;
    m.shard = .{};
    m.stream = &dummy_stream;
    m.kv_offload = null;
    m.config = .{
        .dim = 3072,
        .n_sublayers = 2,
        .n_blocks = 1,
        .head_dim = 256,
        .hidden_dim = 3072,
        .n_heads = 16,
        .n_kv_heads = 1,
        .norm_eps = 1e-5,
        .vocab_size = 262144,
        .max_pos = 1024,
        .clamp_scale = 16.0,
        .unemb_fp32 = true,
        .wide_res = .{},
        .gdp = .{},
        .dsa = .{},
        .moe = .{ .num_experts = 128, .top_k = 8, .latent_dim = 768, .expert_hidden_dim = 1024 },
        .mtp = null,
    };
    m.weights = .{
        .tok_embeddings = .{ .weight = api.none },
        .output = .{ .weight = api.none },
        .norm = api.none,
        .read_logit = api.none,
        .blocks = &blocks,
        .has_vision = false,
    };

    var r: model.Request = .{};
    var cache = try @import("../trunk.zig").KVCache.init(t.allocator, 0);
    defer cache.deinit();
    var moe_off: usize = 0;
    var ctx: @import("../trunk.zig").ForwardCtx = .{
        .cache = &cache,
        .moe_seq_offset = &moe_off,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };

    try t.expect(macro.eligible(&xfm, &m, &r, &ctx));

    // Resident load or null StreamEngine disables macro prefill.
    m.stream = null;
    try t.expect(!macro.eligible(&xfm, &m, &r, &ctx));
    m.stream = &dummy_stream;
    xfm.config.expert_resident = true;
    try t.expect(!macro.eligible(&xfm, &m, &r, &ctx));
    xfm.config.expert_resident = false;

    // TP2 disables macro prefill.
    m.shard.size = 2;
    try t.expect(!macro.eligible(&xfm, &m, &r, &ctx));
    m.shard.size = 1;

    // `--kv-offload on` (model or request offload runtime) disables macro prefill.
    r.offload_rt = @ptrCast(&dummy_offload);
    try t.expect(!macro.eligible(&xfm, &m, &r, &ctx));
    r.offload_rt = null;
    m.kv_offload = &dummy_offload;
    try t.expect(!macro.eligible(&xfm, &m, &r, &ctx));
    m.kv_offload = null;

    // Verify, vision, hidden capture, and non-streamed MoE disable macro prefill.
    r.verify = .{ .mark_pos = 0, .hidden = api.none, .n = 1 };
    try t.expect(!macro.eligible(&xfm, &m, &r, &ctx));
    r.verify = null;
    ctx.vision_embeddings = api.none;
    try t.expect(!macro.eligible(&xfm, &m, &r, &ctx));
    ctx.vision_embeddings = null;
    var cap_h: api.Arr = api.none;
    ctx.capture_hidden = &cap_h;
    try t.expect(!macro.eligible(&xfm, &m, &r, &ctx));
    ctx.capture_hidden = null;
    ctx.capture_ssm_seq = true;
    try t.expect(!macro.eligible(&xfm, &m, &r, &ctx));
    ctx.capture_ssm_seq = false;
    blocks[0].ffn.moe.bank = .{ .dense = .{ .w1 = api.none, .w1_scale = api.none, .w2 = api.none, .w2_scale = api.none } };
    try t.expect(!macro.eligible(&xfm, &m, &r, &ctx));
    blocks[0].ffn.moe.bank = .{ .streamed = 0 };

    // Env opt-out disables macro prefill.
    _ = c_env.setenv("SUSHI_MISTRAL5_MACRO_PREFILL", "0", 1);
    try t.expect(!macro.eligible(&xfm, &m, &r, &ctx));
    _ = c_env.setenv("SUSHI_MISTRAL5_MACRO_PREFILL", "1", 1);
    try t.expect(macro.eligible(&xfm, &m, &r, &ctx));
}

test "mistral5 macro prefill bufferFootprint and chunksForBudget price wide streams and latent rings" {
    const t = std.testing;
    const macro = @import("mistral5_macro.zig");
    const macro_prefill = @import("../macro_prefill.zig");

    // Flash-422B: dim=5632, latent_dim=1536, top_k=10, base_step=512.
    const fp_flash = macro.bufferFootprint(512, 5632, 1536, 10);
    try t.expectEqual(@as(u64, 0), fp_flash.fixed);
    const want_flash =
        macro_prefill.poolBytes(512 * 3 * 5632 * 4) +
        macro_prefill.poolBytes(512 * 1536 * 2) +
        macro_prefill.poolBytes(512 * 1536 * 4) +
        macro_prefill.poolBytes(512 * 10 * 4) +
        macro_prefill.poolBytes(512 * 10 * 4);
    try t.expectEqual(want_flash, fp_flash.per_chunk);

    // Nano-95B: dim=3072, latent_dim=768, top_k=8, base_step=512.
    const fp_nano = macro.bufferFootprint(512, 3072, 768, 8);
    try t.expectEqual(@as(u64, 0), fp_nano.fixed);
    try t.expect(fp_nano.per_chunk < fp_flash.per_chunk);

    const scratch: u64 = 128 << 20;
    const ceiling: u64 = 32 << 30;
    // base_step < MIN_BASE_STEP (512) never widens.
    try t.expectEqual(@as(usize, 1), macro.chunksForBudget(ceiling, ceiling, 256, 5632, 1536, 10, scratch));
    // Budget transitions cleanly across 1, 2, 3, MAX_CHUNKS.
    const base_need = scratch + macro.HEADROOM_MARGIN;
    try t.expectEqual(@as(usize, 1), macro.chunksForBudget(base_need + fp_flash.per_chunk, ceiling, 512, 5632, 1536, 10, scratch));
    try t.expectEqual(@as(usize, 2), macro.chunksForBudget(base_need + 2 * fp_flash.per_chunk, ceiling, 512, 5632, 1536, 10, scratch));
    try t.expectEqual(@as(usize, 3), macro.chunksForBudget(base_need + 3 * fp_flash.per_chunk, ceiling, 512, 5632, 1536, 10, scratch));
    try t.expectEqual(macro.MAX_CHUNKS, macro.chunksForBudget(base_need + (macro.MAX_CHUNKS + 4) * fp_flash.per_chunk, ceiling, 512, 5632, 1536, 10, scratch));
    // Uncapped ceiling (0) returns MAX_CHUNKS.
    try t.expectEqual(macro.MAX_CHUNKS, macro.chunksForBudget(0, 0, 512, 5632, 1536, 10, scratch));
    // Insufficient headroom below scratch + margin falls back to 1.
    try t.expectEqual(@as(usize, 1), macro.chunksForBudget(scratch, ceiling, 512, 5632, 1536, 10, scratch));

    // `offledgerScratchReserve` must return the real non-zero 1-chunk scratch reserve (never 0 via `base_keep == 0`).
    const flash_cfg: @import("mistral5_config.zig").Config = .{
        .dim = 5632,
        .n_sublayers = 92,
        .n_blocks = 52,
        .head_dim = 256,
        .hidden_dim = 22528,
        .n_heads = 32,
        .n_kv_heads = 1,
        .norm_eps = 1e-5,
        .vocab_size = 262144,
        .max_pos = 1048576,
        .clamp_scale = 16.0,
        .unemb_fp32 = true,
        .wide_res = .{},
        .gdp = .{ .n_v_heads = 64, .n_qk_heads = 64 },
        .dsa = .{},
        .num_gdp_blocks = 40,
        .num_dsa_blocks = 12,
        .num_moe_blocks = 52,
        .moe = .{ .num_experts = 512, .top_k = 10, .latent_dim = 1536, .expert_hidden_dim = 7168 },
        .mtp = null,
    };
    const r512 = macro.offledgerScratchReserve(&flash_cfg, .{ .pair1_h = 7168 }, 512, 0);
    const r2048 = macro.offledgerScratchReserve(&flash_cfg, .{ .pair1_h = 7168 }, 2048, 0);
    try t.expect(r512 > (256 << 20));
    try t.expect(r2048 > r512);
}

test "mistral5_stream collectGroupedHitsFirst deduplicates across chunks with cached hits first" {
    const t = std.testing;
    const stream_mod = @import("mistral5_stream.zig");
    const c0 = [_]u32{ 4, 2, 7, 4 };
    const c1 = [_]u32{ 2, 5, 1 };
    const c2 = [_]u32{ 7, 3, 5, 1 };
    const chunks = [_][]const u32{ &c0, &c1, &c2 };
    const cached = [_]bool{ false, true, false, false, false, false, false, true };
    var seen: [8]bool = @splat(false);
    var out: [8]u16 = undefined;
    const n = try stream_mod.collectGroupedHitsFirst(&chunks, 8, &cached, &seen, &out);
    try t.expectEqualSlices(u16, &.{ 7, 1, 4, 2, 5, 3 }, out[0..n]);

    // Rejects out-of-range expert ID in any chunk.
    const bad = [_]u32{ 1, 8 };
    try expectError(error.ExpertOutOfRange, stream_mod.collectGroupedHitsFirst(&.{ &c0, &bad }, 8, &cached, &seen, &out));
}

test "mistral5 macro prefill pickGroup, K=16 boundary, resolveMacroWidth, and narrowed checkpoint grid" {
    const t = std.testing;
    const macro = @import("mistral5_macro.zig");
    const macro_math = @import("../macro_prefill_math.zig");

    // `pickGroup` clamps `at.chunks` to MAX_CHUNKS, handles base_step=0 and max_rows caps,
    // and keeps `rows` a multiple of `base_step` with `base_step % sub == 0`.
    const Uncapped = struct {
        k: usize,
        pub fn chunks(self: @This(), _: usize) usize {
            return self.k;
        }
    };
    try t.expectEqual(macro.Group{ .sub = 0, .rows = 0 }, macro.pickGroup(0, 16384, Uncapped{ .k = 16 }));
    // Uncapped fake returning 32 must still clamp to MAX_CHUNKS (16): 16 * 1024 = 16384 (not 32768).
    const TightExcept1024 = struct {
        pub fn chunks(_: @This(), sub: usize) usize {
            return if (sub == 1024) 32 else 1;
        }
    };
    try t.expectEqual(macro.Group{ .sub = 1024, .rows = 16384 }, macro.pickGroup(4096, 32768, TightExcept1024{}));
    // `base_step = 8192`: halves down to 2048 (16 * 2048 = 32768) or 1024 (16 * 1024 = 16384).
    try t.expectEqual(macro.Group{ .sub = 1024, .rows = 16384 }, macro.pickGroup(8192, 32768, TightExcept1024{}));
    // `max_rows` (e.g. SUSHI_MISTRAL5_MACRO_MAX_ROWS=8192) caps rows cleanly; max_rows == base_step disables grouping.
    try t.expectEqual(macro.Group{ .sub = 1024, .rows = 8192 }, macro.pickGroup(4096, 8192, TightExcept1024{}));
    try t.expectEqual(macro.Group{ .sub = 4096, .rows = 4096 }, macro.pickGroup(4096, 4096, TightExcept1024{}));
    // `base_step = 512` never halves below NARROW_SUB (1024).
    try t.expectEqual(macro.Group{ .sub = 512, .rows = 2048 }, macro.pickGroup(512, 2048, Uncapped{ .k = 16 }));

    // `resolveMacroWidth` handles 0, exact K=16 (16384 @ 1024), partial K=7 (6660 @ 1024), and > MAX_CHUNKS fallback.
    try t.expectEqual(@as(usize, 0), macro.resolveMacroWidth(0, 1024));
    try t.expectEqual(@as(usize, 1024), macro.resolveMacroWidth(16384, 1024));
    try t.expectEqual(@as(usize, 1024), macro.resolveMacroWidth(6660, 1024));
    try t.expectEqual(@as(usize, 1025), macro.resolveMacroWidth(16385, 1024));

    // Exact K=16 (16384 @ sub=1024) with cp_grid=4096 and cp_grid=8192: interior `is_point` fires
    // ONLY on exact grid boundaries (never dropped, never duplicated on final span).
    var buf: [macro.MAX_CHUNKS]macro_math.ChunkSpan = undefined;
    {
        const spans = try macro_math.partitionChunks(16384, 1024, 0, 4096, macro.MAX_CHUNKS, &buf);
        try t.expectEqual(@as(usize, 16), spans.len);
        var pts: [4]usize = undefined;
        var n_pts: usize = 0;
        for (spans) |sp| {
            if (sp.is_point) {
                pts[n_pts] = sp.absEnd();
                n_pts += 1;
            }
        }
        try t.expectEqualSlices(usize, &.{ 4096, 8192, 12288 }, pts[0..n_pts]);
        try t.expect(!spans[15].is_point and spans[15].is_last);
    }
    {
        const spans = try macro_math.partitionChunks(16384, 1024, 0, 8192, macro.MAX_CHUNKS, &buf);
        try t.expectEqual(@as(usize, 16), spans.len);
        var pts: [4]usize = undefined;
        var n_pts: usize = 0;
        for (spans) |sp| {
            if (sp.is_point) {
                pts[n_pts] = sp.absEnd();
                n_pts += 1;
            }
        }
        try t.expectEqualSlices(usize, &.{8192}, pts[0..n_pts]);
    }
    // Partial prompt 6660 with sub=1024, cp_grid=4096 -> 6 x 1024 + 516 (K=7), single interior point at 4096.
    {
        const spans = try macro_math.partitionChunks(6660, 1024, 0, 4096, macro.MAX_CHUNKS, &buf);
        try t.expectEqual(@as(usize, 7), spans.len);
        try t.expectEqual(@as(usize, 516), spans[6].len);
        try t.expect(spans[3].is_point and spans[3].absEnd() == 4096);
        for (spans, 0..) |sp, k| {
            if (k != 3) try t.expect(!sp.is_point);
        }
    }
    // K=17 overflows MAX_CHUNKS cleanly.
    try expectError(error.TooManyChunks, macro_math.partitionChunks(16385, 1024, 0, 4096, macro.MAX_CHUNKS, &buf));
}

test "mistral5 bounded DSA reservation and verify boundary" {
    const t = std.testing;
    var r: model.Request = .{ .limit = 1_048_576, .spec = .{ .gdp_count = 0, .dsa_count = 0 } };
    const end = 1_000_035;
    const types = @import("mistral5_types.zig");
    try r.reserve(types.reserveGoal(0, 0, r.limit, end));
    try t.expectEqual(512, r.cache.capacity);
    try r.reserve(r.reserveGoal(35, end));
    try t.expectEqual(547, r.cache.capacity);
    try r.cache.advance(35);
    try t.expectEqual(547, r.reserveGoal(36, end));
    // Lower end bound must never drop reserveGoal below needed when already covered.
    try t.expectEqual(547, types.reserveGoal(545, 547, r.limit, 540));
    try r.cache.advance(512);
    try t.expectEqual(600, r.reserveGoal(548, 600));
    try t.expectEqual(2048, r.reserveGoal(548, end));
    // Stepped growth past 2048 -> 4096 -> 8192 -> 12288 respects limit and end bounds.
    try t.expectEqual(4096, types.reserveGoal(2049, 2048, r.limit, end));
    try t.expectEqual(8192, types.reserveGoal(4097, 4096, r.limit, end));
    try t.expectEqual(12288, types.reserveGoal(8193, 8192, r.limit, end));
    try t.expectEqual(r.limit + 1, types.reserveGoal(r.limit + 1, 8192, r.limit, end));
    try r.beginVerify(&.{ 1, 2 });
    try expectError(error.Mistral5VerifyOpen, r.reserve(550));
    try r.reserve(r.reserveGoal(549, end));
    try t.expectEqual(549, r.cache.capacity);
    try t.expectEqual(547, r.cache.pos);
    // Recorded verify round cannot grow even at the mark boundary.
    r.verify.?.recorded = true;
    try expectError(error.Mistral5VerifyOpen, r.reserve(550));
    r.abortVerify();
    // MTP layout mismatch on an already-allocated cache is rejected cleanly.
    r.mtp_enabled = true;
    try expectError(error.Mistral5CacheLayoutMismatch, r.reserve(550));
    r.mtp_enabled = false;
    r.cache.deinit();
}

test "mistral5 shard writer releases partial entries" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, @import("mistral5_macro.zig").testShardAdd, .{});
}

test "mistral5 DSA plane growth keeps committed rows across failure and retry" {
    const state = @import("mistral5_state.zig");
    const api = @import("../tensor/api.zig");
    const t = std.testing;
    const Host = struct {
        const Plane = struct {
            cap: usize = 0,
            data: [8]u8 = @splat(0),
        };
        planes: [16]Plane = @splat(.{}),
        next: usize = 0,
        fail_at: usize = 3,
        live: usize = 0,
        peak: usize = 0,

        fn plane(a: api.Arr) *Plane {
            return @ptrCast(@alignCast(a.ctx.?));
        }
        pub fn rowCount(_: *@This(), a: api.Arr) usize {
            return if (a.ctx == null) 0 else plane(a).cap;
        }
        pub fn alloc(h: *@This(), n: c_int, _: c_int) !api.Arr {
            if (h.next == h.fail_at) return error.OutOfMemory;
            defer h.next += 1;
            h.planes[h.next] = .{ .cap = @intCast(n), .data = @splat(0) };
            h.live += 1;
            h.peak = @max(h.peak, h.live);
            return .{ .ctx = &h.planes[h.next] };
        }
        pub fn copy(_: *@This(), dst: api.Arr, src: api.Arr, n: usize) !void {
            @memcpy(plane(dst).data[0..n], plane(src).data[0..n]);
        }
        pub fn finish(_: *@This()) !void {}
        pub fn free(h: *@This(), a: api.Arr) void {
            if (a.ctx == null) return;
            const p = plane(a);
            p.cap = 0;
            @memset(&p.data, 0xff);
            h.live -= 1;
        }
    };
    for ([_]bool{ false, true }) |offload| {
        var h: Host = .{};
        var c: state.Cache = .{ .spec = .{ .gdp_count = 1, .dsa_count = 1 }, .pos = 4, .capacity = 4, .mtp = true, .offload_kv = offload };
        var old: [4]Host.Plane = @splat(.{ .cap = 4, .data = @splat(7) });
        c.gdp[0].state.ctx = &c;
        for (c.dsaSlice(), 0..) |*d, i| {
            d.index.ctx = &old[2 * i];
            if (!offload) d.kv.ctx = &old[2 * i + 1];
        }
        const count: usize = if (offload) 2 else 4;
        h.live = count;
        h.fail_at = count - 1;
        try expectError(error.OutOfMemory, c.growRows(8, offload, &h));
        try t.expectEqual(count, h.live);
        try t.expectEqual(4, c.capacity);
        try t.expectEqual(4, c.pos);
        try t.expect(c.mixed_capacity);
        for (c.dsaConst(), 0..) |d, i| {
            try t.expectEqual(7, Host.plane(d.index).data[3 - i]);
            if (!offload) try t.expectEqual(7, Host.plane(d.kv).data[3 - i]);
        }
        // Retry at same target skips already-grown layer 0 (allocates only layer 1).
        const allocs_before_retry = h.next;
        h.fail_at = 99;
        try c.growRows(8, offload, &h);
        try t.expectEqual(allocs_before_retry + (if (offload) @as(usize, 1) else 2), h.next);
        try t.expectEqual(8, c.capacity);
        try t.expect(!c.mixed_capacity);
        try t.expectEqual(count, h.live);
        try t.expect(h.peak <= count + count / 2);
        try t.expect(c.gdp[0].state.ctx == @as(*anyopaque, &c));
        for (c.dsaConst(), 0..) |d, i| {
            try t.expectEqual(offload, d.kv.ctx == null);
            for ([_]api.Arr{ d.kv, d.index }) |a| {
                if (a.ctx == null) continue;
                try t.expectEqual(@as(usize, 8), Host.plane(a).cap);
                try t.expectEqual(7, Host.plane(a).data[3 - i]);
                try t.expectEqual(0, Host.plane(a).data[4 - i]);
            }
        }
    }

    // Partial failure at 8 followed by retry at smaller target 6 re-uniformizes all layers cleanly.
    {
        var h: Host = .{};
        var c: state.Cache = .{ .spec = .{ .gdp_count = 1, .dsa_count = 1 }, .pos = 4, .capacity = 4, .mtp = true, .offload_kv = false };
        var old: [4]Host.Plane = @splat(.{ .cap = 4, .data = @splat(5) });
        for (c.dsaSlice(), 0..) |*d, i| {
            d.index.ctx = &old[2 * i];
            d.kv.ctx = &old[2 * i + 1];
        }
        h.live = 4;
        h.fail_at = 3;
        try expectError(error.OutOfMemory, c.growRows(8, false, &h));
        try t.expectEqual(@as(usize, 8), Host.plane(c.dsa[0].kv).cap);
        try t.expectEqual(@as(usize, 4), Host.plane(c.dsa[1].kv).cap);
        h.fail_at = 99;
        try c.growRows(6, false, &h);
        try t.expectEqual(@as(usize, 6), c.capacity);
        try t.expect(!c.mixed_capacity);
        try t.expectEqual(@as(usize, 4), h.live);
        for (c.dsaConst(), 0..) |d, i| {
            try t.expectEqual(@as(usize, 6), Host.plane(d.kv).cap);
            try t.expectEqual(@as(usize, 6), Host.plane(d.index).cap);
            try t.expectEqual(@as(u8, 5), Host.plane(d.kv).data[3 - i]);
            try t.expectEqual(@as(u8, 5), Host.plane(d.index).data[3 - i]);
        }
    }

    // Offload transitions at pos=0: true->false rolls back KV on mid-loop failure without leaking;
    // false->true at same capacity drops KV with zero index reallocations; pos!=0 mismatch errors.
    {
        var h: Host = .{};
        var c: state.Cache = .{ .spec = .{ .gdp_count = 0, .dsa_count = 2 }, .pos = 0, .capacity = 4, .mtp = false, .offload_kv = true };
        var old: [2]Host.Plane = @splat(.{ .cap = 4, .data = @splat(0) });
        for (c.dsaSlice(), 0..) |*d, i| d.index.ctx = &old[i];
        h.live = 2;
        h.fail_at = 3; // layer 0 kv+idx succeed (0,1), layer 1 kv succeeds (2), layer 1 idx fails (3)
        try expectError(error.OutOfMemory, c.growRows(8, false, &h));
        try t.expect(c.offload_kv);
        try t.expectEqual(@as(usize, 4), c.capacity);
        try t.expectEqual(@as(usize, 2), h.live);
        for (c.dsaConst()) |d| try t.expect(d.kv.ctx == null);
        // Retry succeeds and reuses layer 0's already-grown index plane (3 allocs: L0 kv, L1 kv, L1 idx).
        const allocs_before = h.next;
        h.fail_at = 99;
        try c.growRows(8, false, &h);
        try t.expectEqual(allocs_before + 3, h.next);
        try t.expect(!c.offload_kv);
        try t.expectEqual(@as(usize, 8), c.capacity);
        try t.expectEqual(@as(usize, 4), h.live);

        // Switching back false->true at same capacity=8 performs zero allocations and drops KV.
        const allocs_before_off = h.next;
        try c.growRows(8, true, &h);
        try t.expectEqual(allocs_before_off, h.next);
        try t.expect(c.offload_kv);
        try t.expectEqual(@as(usize, 2), h.live);
        for (c.dsaConst()) |d| try t.expect(d.kv.ctx == null);

        c.pos = 1;
        try expectError(error.Mistral5CacheLayoutMismatch, c.growRows(8, false, &h));
    }
}

test "mistral5 mixed_capacity cache reports exact residentBytes and never donates oversized layers" {
    const state = @import("mistral5_state.zig");
    const api = @import("../tensor/api.zig");
    const plan = @import("../tensor/plan/plan_api.zig");
    const t = std.testing;
    const a = t.allocator;

    var rec = plan.Recorder.begin(a);
    defer rec.deinit();
    var drv: plan.Driver = .{ .gpa = a };
    defer drv.deinit();
    try api.core_mod.beginRecording(.{ .dry = .{ .driver = &drv, .fill = .zeros } }, &rec);
    defer api.core_mod.endRecording() catch unreachable;

    const spec: state.Spec = .{ .gdp_count = 1, .dsa_count = 1, .gdp_heads = 1, .trunk_fp8_kv = true, .mtp_fp8_kv = false };
    var r: state.Request = .{ .spec = spec, .dim = 4, .mtp_enabled = true, .limit = 64 };
    defer r.deinit();
    try r.reserve(4);
    r.cache.gdp[0].cold = false;
    r.hidden = try api.zeros(&.{ 1, 4 }, .bfloat16);
    r.cache.pos = 4;

    // Simulate a partial growRows(8) failure after layer 0 already grew to 8 while layer 1 stayed at 4.
    const big_kv = api.core_mod.handle(try api.ops_mod.reserve(&.{ 8, spec.kvWidth(0) }, .uint8));
    const big_idx = api.core_mod.handle(try api.ops_mod.reserve(&.{ 8, state.index_width }, .uint8));
    api.free(r.cache.dsa[0].kv);
    api.free(r.cache.dsa[0].index);
    r.cache.dsa[0].kv = big_kv;
    r.cache.dsa[0].index = big_idx;
    r.cache.mixed_capacity = true;

    const want_bytes = spec.fixedBytes() + 8 * @as(u64, @intCast(spec.kvWidth(0) + state.index_width)) + 4 * @as(u64, @intCast(spec.kvWidth(1) + state.index_width));
    try t.expectEqual(want_bytes, r.cache.residentBytes());

    var cp = try prefix.captureLeanRequest(a, &r, 4);
    defer cp.deinit(a);
    try prefix.attachRowsFromRequest(a, &r, &cp, true, true);
    try t.expect(!cp.lean);
    // Layer 0 was 8 rows (> n=4), so donate must slice exact 4 rows instead of donating 8.
    try t.expectEqual(@as(c_int, 4), api.getShape(cp.layers[1].conv_state)[0]);
    try t.expectEqual(@as(c_int, 4), api.getShape(cp.layers[1].ssm_state)[0]);
    // MTP layer (slot 1) commits pos - 1 = 3 rows.
    try t.expectEqual(@as(c_int, 3), api.getShape(cp.layers[2].conv_state)[0]);
    try t.expectEqual(@as(c_int, 3), api.getShape(cp.layers[2].ssm_state)[0]);
    try t.expect(!r.cache.mixed_capacity);
    try t.expectEqual(@as(usize, 0), r.cache.capacity);
}

test "mistral5 beginGroupVerify grows stepped capacity before opening verify boundary" {
    const state = @import("mistral5_state.zig");
    const drafter = @import("mistral5_drafter.zig");
    const api = @import("../tensor/api.zig");
    const plan = @import("../tensor/plan/plan_api.zig");
    const t = std.testing;
    const a = t.allocator;

    var rec = plan.Recorder.begin(a);
    defer rec.deinit();
    var drv: plan.Driver = .{ .gpa = a };
    defer drv.deinit();
    try api.core_mod.beginRecording(.{ .dry = .{ .driver = &drv, .fill = .zeros } }, &rec);
    defer api.core_mod.endRecording() catch unreachable;

    var m: model.Model = undefined;
    m.s = api.stream();
    m.kv_offload = null;
    m.mtp_enabled = false;
    var r: state.Request = .{ .limit = 1_048_576, .end_tokens = 1_000_035, .spec = .{ .gdp_count = 0, .dsa_count = 0 } };
    defer r.deinit();
    try r.reserve(547);
    r.cache.pos = 547;

    var xfm: Trunk = undefined;
    xfm.arch = .mistral5;
    xfm.config = .{ .model_type = "mistral5" };
    xfm.arch_state = .{};
    xfm.cooler_budget = .{};
    state.of(&xfm).model = @ptrCast(&m);

    var cache = try @import("../trunk.zig").KVCache.init(a, 0);
    defer cache.deinit();
    cache.step = 547;
    var moe_offset: usize = 0;
    var ctx: @import("../trunk.zig").ForwardCtx = .{
        .cache = &cache,
        .moe_seq_offset = &moe_offset,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };
    state.ctxOf(&ctx).request = &r;

    try drafter.beginGroupVerify(&xfm, &ctx, &.{ 1, 2, 3, 4 });
    defer r.abortVerify();
    try t.expect(r.verify != null);
    try t.expectEqual(@as(usize, 2048), r.cache.capacity);
    try t.expectEqual(@as(usize, 547), r.cache.pos);
}
