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
    driver.lookup = .{ .target = null, .rec = .none };
    driver.job = null;
    driver.hot_matched = 0;
    slot.setPrefillDriver(&driver);
    try std.testing.expect(!native.packedPrefillEligible(&sched.slotViewConst(&slot)));
    driver.lookup = null;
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
    stream.cache_bias = 0;
    m.stream = &stream;
    mistral5_state.of(&xfm).model = @ptrCast(&m);
    try std.testing.expect(native.packedMaxTokens(&xfm) >= 2);
    try std.testing.expectEqual(native.coolerRows(&xfm.config).rows, native.packedMaxTokens(&xfm));
    stream.cache_bias = 0.1;
    try std.testing.expectEqual(0, native.packedMaxTokens(&xfm));
    stream.cache_bias = 0;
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

    // With 2 MiB of live headroom, bindRows (~708 KiB) must evict stale pool_free rather than stack on top.
    gpu_mem.shared().active_bytes_override = base_room - 2 * MiB;
    try std.testing.expectEqual(@as(u64, 2 * MiB), bills_policy.headroomNow(&xfm.config, 0).bound());
    try prefix_arch.bindRows(&xfm, &ctx, 1024);
    try std.testing.expect(api.engine.poolFree() < 4 * MiB);
    try std.testing.expect(!xfm.cooler_budget.wide and xfm.cooler_budget.cap == null);

    // Seed 4 MiB of stale pool_free again and verify captureCheckpoint (~708 KiB) stays inside the 2 MiB cap.
    r.cache.pos = 1024;
    cache.step = 1024;
    {
        const scratch = try api.zeros(&.{1 << 20}, .float32);
        try api.evalAll(&.{scratch});
        api.free(scratch);
    }
    try std.testing.expect(api.engine.poolFree() >= 4 * MiB);
    var cp = (try prefix.captureCheckpoint(a, &xfm, &ctx, 1024, false)).?;
    defer cp.deinit(a);
    try std.testing.expect(api.engine.poolFree() < 4 * MiB);
    try std.testing.expect(!xfm.cooler_budget.wide and xfm.cooler_budget.cap == null);

    // Under a 64 KiB headroom, both captureCheckpoint and growing bindRows refuse with PoolOverBudget and unwind.
    gpu_mem.shared().active_bytes_override = base_room - 64 * 1024;
    try std.testing.expectEqual(@as(u64, 64 * 1024), bills_policy.headroomNow(&xfm.config, 0).bound());
    try expectError(error.PoolOverBudget, prefix.captureCheckpoint(a, &xfm, &ctx, 1024, false));
    try std.testing.expect(!xfm.cooler_budget.wide and xfm.cooler_budget.cap == null);
    try expectError(error.PoolOverBudget, prefix_arch.bindRows(&xfm, &ctx, 4096));
    try std.testing.expect(!xfm.cooler_budget.wide and xfm.cooler_budget.cap == null);
}
