const std = @import("std");
const qwen4_config = @import("qwen4_config.zig");
const arch_handle = @import("../arch/handle.zig");
const trunk_mod = @import("../trunk.zig");
const qwen4_qsa_gather = @import("qwen4_qsa_gather.zig");
const qwen4_qsa_attn = @import("qwen4_qsa_attn.zig");
const model_mod = @import("../model.zig");
const model_registry_mod = @import("../model_registry.zig");
const Trunk = trunk_mod.Trunk;
const KVCache = trunk_mod.KVCache;
const ModelConfig = model_mod.ModelConfig;
const expert_plan = @import("../expert_plan.zig");
const LoadedModel = model_registry_mod.LoadedModel;
const slot_admission = @import("../slot_admission.zig");
const MAX_BATCH_GROUP = sched_policy.MAX_BATCH_GROUP;
const configBatchesDecode = slot_admission.configBatchesDecode;
const batchGroupCap = slot_admission.batchGroupCap;
const batchedKvKeepCount = sched_policy.batchedKvKeepCount;
const sched_policy = @import("../sched_policy.zig");
const groupKeepCount = sched_policy.groupKeepCount;
const groupCtxMax = slot_admission.groupCtxMax;
const batchKvLenOf = slot_admission.batchKvLenOf;
const batchKvLenOfWith = slot_admission.batchKvLenOfWith;
const fillGroupPadWasteKvLens = slot_admission.fillGroupPadWasteKvLens;
const AdmitCand = sched_policy.AdmitCand;
const admitPendingTick = sched_policy.admitPendingTick;
const MemoryBill = slot_admission.MemoryBill;
const memoryAdmitCount = slot_admission.memoryAdmitCount;
const model_load_settings = @import("../model_load/settings.zig");
const streaming_budget = @import("../billing/budget.zig");
const applyModelSettings = model_load_settings.applyModelSettings;
const resolveSsdBudget = streaming_budget.resolveSsdBudget;
const testing = std.testing;
const scheduler_mod = @import("../scheduler.zig");
const Scheduler = scheduler_mod.Scheduler;
const Slot = scheduler_mod.Slot;

test "a non-qwen4 checkpoint never engages streaming: the flag is dropped, the per-model setting warns" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    var moe = model_mod.ModelConfig{
        .model_type = "not_a_served_arch",
        .num_hidden_layers = 48,
        .num_experts = 512,
        .num_experts_per_tok = 10,
        .hidden_size = 2560,
        .moe_intermediate_size = 640,
    };
    applyModelSettings(&moe, .{ .ssd_budget_gb = 60 });
    try t.expectEqual(@as(u32, 60), moe.overrides.ssd_budget_gb);
    try t.expect(!moe.supportsExpertStreaming());

    const from_setting = resolveSsdBudget(0, moe.overrides.ssd_budget_gb, moe.supportsExpertStreaming());
    try t.expectEqual(@as(u64, 0), from_setting.bytes);
    try t.expect(from_setting.setting_ignored);
    const from_flag = resolveSsdBudget(60 * GiB, 0, moe.supportsExpertStreaming());
    try t.expectEqual(@as(u64, 0), from_flag.bytes);
    try t.expect(!from_flag.setting_ignored);

    try t.expect(!expert_plan.expertStreamingEngaged(
        moe.supportsExpertStreaming(),
        moe.expertStreamingRequired(),
        from_flag.bytes,
    ));
    try t.expect(!moe.expert_streaming);

    var q4 = moe;
    q4.model_type = "qwen4_exp";
    try t.expect(!q4.expertStreamingRequired());
    try t.expect(!expert_plan.expertStreamingEngaged(q4.supportsExpertStreaming(), q4.expertStreamingRequired(), 0));
    try t.expectEqual(60 * GiB, resolveSsdBudget(60 * GiB, 0, q4.supportsExpertStreaming()).bytes);
    try t.expect(expert_plan.expertStreamingEngaged(
        q4.supportsExpertStreaming(),
        q4.expertStreamingRequired(),
        resolveSsdBudget(0, q4.overrides.ssd_budget_gb, q4.supportsExpertStreaming()).bytes,
    ));
}

test "a resident qwen4_exp decodes rows of one forward without padding; a streamed one keeps the padded batch" {
    const cooler_side = @import("../cooler_side.zig");
    const hw_cap: usize = @intCast(@import("sushi_exl3").project_rows.rowsMax(.{ .exact = true, .wide = true }));
    var cfg = std.mem.zeroes(model_mod.ModelConfig);
    cfg.model_type = "qwen4_exp";
    try testing.expect(qwen4_config.supportsBatchedRows(&cfg));
    // Legacy MLX load stays capped at 16 rows on NAX (8 on SIMD).
    try testing.expectEqual(@min(hw_cap, @as(usize, @intCast(@import("qwen4_common.zig").MLX_JOINED_MAX_ROWS))), batchGroupCap(&cfg));
    // Cooler STQ load widens to full hardware joined-row cap (64 on M5 NAX, 16 on SIMD).
    cfg.expert_layout = .exl3_k4;
    cfg.expert_quant_codebook = .spec1;
    cooler_side.forTest(&cfg, true);
    try testing.expectEqual(hw_cap, batchGroupCap(&cfg));
    // A streamed Qwen4 pack has no joined rows: Cooler stays at 1 row while MLX keeps the padded batch.
    cfg.expert_streaming = true;
    try testing.expect(!qwen4_config.supportsBatchedRows(&cfg));
    try testing.expectEqual(@as(usize, 1), batchGroupCap(&cfg));
    cooler_side.forTest(&cfg, false);
    try testing.expectEqual(MAX_BATCH_GROUP, batchGroupCap(&cfg));
}

test "a 137k stream beside two fresh sub-agents stays one group on the gather bill" {
    const prev_b = qwen4_qsa_gather.qsa_batched_gather_override;
    const prev_g = qwen4_qsa_gather.qsa_gather_override;
    const prev_d = qwen4_qsa_gather.qsa_decode_gather_override;
    defer {
        qwen4_qsa_gather.qsa_batched_gather_override = prev_b;
        qwen4_qsa_gather.qsa_gather_override = prev_g;
        qwen4_qsa_gather.qsa_decode_gather_override = prev_d;
    }
    qwen4_qsa_gather.qsa_batched_gather_override = true;
    qwen4_qsa_gather.qsa_gather_override = true;
    qwen4_qsa_gather.qsa_decode_gather_override = true;
    var q4 = model_mod.ModelConfig{ .model_type = "qwen4_exp", .indexer_budget = 2048, .indexer_compress_ratio = 4 };
    const lens = [_]usize{ 10, 12, 137_000 };
    var caches: [3]KVCache = undefined;
    var built: usize = 0;
    defer for (caches[0..built]) |*c| c.deinit();
    var ptrs: [3]*const KVCache = undefined;
    for (lens, 0..) |len, i| {
        caches[i] = try KVCache.init(testing.allocator, 32);
        built += 1;
        caches[i].entries[3].initialized = true;
        caches[i].entries[3].offset = len;
        ptrs[i] = &caches[i];
    }
    var billed: [3]u32 = undefined;
    fillGroupPadWasteKvLens(&ptrs, &q4, 1, &billed);
    try testing.expectEqual(@as(u32, 2052), billed[2]);
    try testing.expectEqual(@as(usize, 2), batchedKvKeepCount(&billed));
    try testing.expectEqual(@as(u32, 137_000), groupCtxMax(&ptrs));
    try testing.expectEqual(@as(usize, 3), groupKeepCount(&billed, groupCtxMax(&ptrs)));
    // Below the context floor the serial forward is cheap and the plain cap splits the stream off.
    caches[2].entries[3].offset = 100_000;
    try testing.expectEqual(@as(usize, 2), groupKeepCount(&billed, groupCtxMax(&ptrs)));
}

test "batchKvLenOf bills qwen4 selected length when the gather arm is on" {
    const prev = qwen4_qsa_gather.qsa_batched_gather_override;
    defer qwen4_qsa_gather.qsa_batched_gather_override = prev;
    qwen4_qsa_gather.qsa_batched_gather_override = true;
    var q4 = model_mod.ModelConfig{
        .model_type = "qwen4_exp",
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
    };
    var cache = try KVCache.init(testing.allocator, 32);
    defer cache.deinit();
    cache.entries[3].initialized = true;
    cache.entries[3].offset = 162_000;
    try testing.expectEqual(@as(u32, 2052), batchKvLenOf(&cache, &q4));
    qwen4_qsa_gather.qsa_batched_gather_override = false;
    try testing.expectEqual(@as(u32, 162_000), batchKvLenOf(&cache, &q4));
    var unserved = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    cache.step = 162_000;
    cache.entries[0].initialized = true;
    cache.entries[0].offset = 162_000;
    qwen4_qsa_gather.qsa_batched_gather_override = true;
    try testing.expectEqual(@as(u32, 162_000), batchKvLenOf(&cache, &unserved));
}

test "batchKvLenOf bills raw when the gather switch for that width is off" {
    const prev_b = qwen4_qsa_gather.qsa_batched_gather_override;
    const prev_g = qwen4_qsa_gather.qsa_gather_override;
    const prev_d = qwen4_qsa_gather.qsa_decode_gather_override;
    const prev_v = qwen4_qsa_attn.qsa_verify_gather_override;
    defer {
        qwen4_qsa_gather.qsa_batched_gather_override = prev_b;
        qwen4_qsa_gather.qsa_gather_override = prev_g;
        qwen4_qsa_gather.qsa_decode_gather_override = prev_d;
        qwen4_qsa_attn.qsa_verify_gather_override = prev_v;
    }
    qwen4_qsa_gather.qsa_batched_gather_override = true;
    qwen4_qsa_gather.qsa_gather_override = true;
    qwen4_qsa_gather.qsa_decode_gather_override = true;
    qwen4_qsa_attn.qsa_verify_gather_override = true;
    var q4 = model_mod.ModelConfig{
        .model_type = "qwen4_exp",
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
    };
    var cache = try KVCache.init(testing.allocator, 32);
    defer cache.deinit();
    cache.entries[3].initialized = true;
    cache.entries[3].offset = 162_000;
    try testing.expectEqual(@as(u32, 2052), batchKvLenOfWith(&cache, &q4, 1));
    try testing.expectEqual(@as(u32, 2052), batchKvLenOfWith(&cache, &q4, 4));
    qwen4_qsa_gather.qsa_batched_gather_override = false;
    try testing.expectEqual(@as(u32, 162_000), batchKvLenOfWith(&cache, &q4, 1));
    qwen4_qsa_gather.qsa_batched_gather_override = true;
    qwen4_qsa_gather.qsa_gather_override = false;
    try testing.expectEqual(@as(u32, 162_000), batchKvLenOfWith(&cache, &q4, 1));
    qwen4_qsa_gather.qsa_gather_override = true;
    qwen4_qsa_gather.qsa_decode_gather_override = false;
    try testing.expectEqual(@as(u32, 162_000), batchKvLenOfWith(&cache, &q4, 1));
    try testing.expectEqual(@as(u32, 2052), batchKvLenOfWith(&cache, &q4, 4));
    qwen4_qsa_gather.qsa_decode_gather_override = true;
    qwen4_qsa_attn.qsa_verify_gather_override = false;
    try testing.expectEqual(@as(u32, 2052), batchKvLenOfWith(&cache, &q4, 1));
    try testing.expectEqual(@as(u32, 162_000), batchKvLenOfWith(&cache, &q4, 4));
}

test "a 300k slot beside a 1k slot groups on the sparse bill" {
    const prev_b = qwen4_qsa_gather.qsa_batched_gather_override;
    const prev_g = qwen4_qsa_gather.qsa_gather_override;
    const prev_d = qwen4_qsa_gather.qsa_decode_gather_override;
    defer {
        qwen4_qsa_gather.qsa_batched_gather_override = prev_b;
        qwen4_qsa_gather.qsa_gather_override = prev_g;
        qwen4_qsa_gather.qsa_decode_gather_override = prev_d;
    }
    qwen4_qsa_gather.qsa_batched_gather_override = true;
    qwen4_qsa_gather.qsa_gather_override = true;
    qwen4_qsa_gather.qsa_decode_gather_override = true;
    var q4 = model_mod.ModelConfig{
        .model_type = "qwen4_exp",
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
    };
    var caches: [2]KVCache = undefined;
    var built: usize = 0;
    defer for (caches[0..built]) |*c| c.deinit();
    caches[0] = try KVCache.init(testing.allocator, 32);
    built = 1;
    caches[0].entries[3].initialized = true;
    caches[0].entries[3].offset = 300_000;
    caches[1] = try KVCache.init(testing.allocator, 32);
    built = 2;
    caches[1].entries[3].initialized = true;
    caches[1].entries[3].offset = 1_000;
    const ptrs = [_]*const KVCache{ &caches[0], &caches[1] };
    var billed: [2]u32 = undefined;
    fillGroupPadWasteKvLens(&ptrs, &q4, 1, &billed);
    try testing.expectEqual(@as(u32, 2052), billed[0]);
    try testing.expectEqual(@as(u32, 1_000), billed[1]);
    var billed_asc = billed;
    std.mem.sort(u32, &billed_asc, {}, std.sort.asc(u32));
    try testing.expectEqual(@as(usize, 2), batchedKvKeepCount(&billed_asc));
}

test "S>=2 pad-waste floor is max of gather and verify mins" {
    const prev_b = qwen4_qsa_gather.qsa_batched_gather_override;
    const prev_g = qwen4_qsa_gather.qsa_gather_override;
    const prev_v = qwen4_qsa_attn.qsa_verify_gather_override;
    const prev_gm = qwen4_qsa_gather.qsa_gather_min_kv_override;
    const prev_vm = qwen4_qsa_attn.qsa_verify_gather_min_kv_override;
    defer {
        qwen4_qsa_gather.qsa_batched_gather_override = prev_b;
        qwen4_qsa_gather.qsa_gather_override = prev_g;
        qwen4_qsa_attn.qsa_verify_gather_override = prev_v;
        qwen4_qsa_gather.qsa_gather_min_kv_override = prev_gm;
        qwen4_qsa_attn.qsa_verify_gather_min_kv_override = prev_vm;
    }
    qwen4_qsa_gather.qsa_batched_gather_override = true;
    qwen4_qsa_gather.qsa_gather_override = true;
    qwen4_qsa_attn.qsa_verify_gather_override = true;
    qwen4_qsa_gather.qsa_gather_min_kv_override = 20_000;
    qwen4_qsa_attn.qsa_verify_gather_min_kv_override = 16_384;
    var q4 = model_mod.ModelConfig{
        .model_type = "qwen4_exp",
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
    };
    var cache = try KVCache.init(testing.allocator, 32);
    defer cache.deinit();
    cache.entries[3].initialized = true;
    cache.entries[3].offset = 18_000;
    try testing.expectEqual(@as(u32, 18_000), batchKvLenOfWith(&cache, &q4, 4));
    cache.entries[3].offset = 162_000;
    try testing.expectEqual(@as(u32, 2052), batchKvLenOfWith(&cache, &q4, 4));
}

test "batchedEffectiveKvLen: qwen4 bills selected length, other archs keep raw kv" {
    var q4 = model_mod.ModelConfig{
        .model_type = "qwen4_exp",
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
    };
    const min_kv: u32 = 8192;
    try testing.expectEqual(@as(u32, 2052), q4.batchedEffectiveKvLen(162_000, true, min_kv));
    try testing.expectEqual(@as(u32, 2052), q4.batchedEffectiveKvLen(64_000, true, min_kv));
    try testing.expectEqual(@as(u32, 8000), q4.batchedEffectiveKvLen(8000, true, min_kv));
    try testing.expectEqual(@as(u32, 162_000), q4.batchedEffectiveKvLen(162_000, false, min_kv));
    var unserved = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    try testing.expectEqual(@as(u32, 162_000), unserved.batchedEffectiveKvLen(162_000, true, min_kv));

    const billed = [_]u32{
        q4.batchedEffectiveKvLen(16_384, true, min_kv),
        q4.batchedEffectiveKvLen(162_000, true, min_kv),
    };
    try testing.expectEqual(@as(usize, 2), batchedKvKeepCount(&billed));
    const raw_pair = [_]u32{ 16_384, 162_000 };
    try testing.expectEqual(@as(usize, 0), batchedKvKeepCount(&raw_pair));
    const other = [_]u32{ 1_000, 162_000 };
    try testing.expectEqual(@as(usize, 0), batchedKvKeepCount(&other));
}

test "a GDN trunk is batchable AND is not clamped by the server's concurrency gate" {
    // The two sites that decide "does this model batch?" must agree. They
    // disagreed once: the scheduler batched qwen4_exp while server.zig still
    // clamped --max-concurrent to 1 for anything with
    // full_attention_interval > 0, so asking for concurrency turned the
    // batched path OFF. Both now read ModelConfig.supportsBatchedGdnDecode.
    var cfg = std.mem.zeroes(model_mod.ModelConfig);
    cfg.model_type = "qwen4_exp";
    cfg.full_attention_interval = 4;
    try testing.expect(qwen4_config.supportsBatchedGdnDecode(&cfg));

    // The server's startup line, /props and /v1/models read this one predicate.
    try testing.expect(configBatchesDecode(&cfg));
}

test "supportsBatchedGdnDecode refuses every arch the batched GDN path does not model" {
    // A new arch on the shared moe forward must default to SERIAL, not ride
    // a kernel that never modelled its state.
    {
        var kda = std.mem.zeroes(model_mod.ModelConfig);
        kda.model_type = "glm5_next";
        kda.full_attention_interval = 4;
        kda.kda_vector_gate = true;
        try testing.expect(!qwen4_config.supportsBatchedGdnDecode(&kda));
    }
    {
        // Pure attention: not a GDN trunk at all, rides the standard kernel.
        var dense = std.mem.zeroes(model_mod.ModelConfig);
        dense.model_type = "not_a_served_arch";
        try testing.expect(!qwen4_config.supportsBatchedGdnDecode(&dense));
    }
    {
        // qwen4_exp: MoE, but every per-slot piece is on the SSMCacheEntry.
        var q4 = std.mem.zeroes(model_mod.ModelConfig);
        q4.model_type = "qwen4_exp";
        q4.full_attention_interval = 4;
        q4.num_experts = 256;
        q4.num_experts_per_tok = 8;
        try testing.expect(qwen4_config.supportsBatchedGdnDecode(&q4));
    }
}

test "admitPendingTick: per-slot exclusivity (qwen4 MTP slot) blocks only its own class" {
    const A: usize = 0xA0;
    var out: [16]usize = undefined;
    var verdicts: [16]sched_policy.AdmitVerdict = undefined;
    // An MTP candidate beside a live PLAIN slot on the same model admits.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        const active = [_]AdmitCand{.{ .model = A, .exclusive = false }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &active, &out, &verdicts));
    }
    // An MTP candidate beside a live MTP slot holds.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        const active = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 0), admitPendingTick(&cands, &active, &out, &verdicts));
    }
    // A plain candidate beside a live MTP slot admits.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = false }};
        const active = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &active, &out, &verdicts));
    }
}

test "admission combines Qwen and MiMo reservations in either order" {
    const Probe = struct {
        fn numbers(cfg: *const ModelConfig, _: usize, _: u32, _: trunk_mod.KVQuantConfig, _: bool, _: bool) MemoryBill {
            return .{ .needed = if (cfg.longCtxGated()) 8 else 7, .available = 10 };
        }
    };
    var qwen_cfg = ModelConfig{ .model_type = "qwen4_exp" };
    var mimo_cfg = ModelConfig{ .model_type = "mimo_v2" };
    var xfm: Trunk = undefined;
    var qwen: LoadedModel = undefined;
    qwen.config = &qwen_cfg;
    qwen.handle = arch_handle.fixtureHandle(&xfm);
    var mimo: LoadedModel = undefined;
    mimo.config = &mimo_cfg;
    mimo.handle = arch_handle.fixtureHandle(&xfm);
    var a = Slot.initForTest(std.testing.io, std.testing.allocator, &qwen);
    a.bindCtxForTest();
    a.model = &qwen;
    a.full_prompt = &.{};
    a.max_tokens = 1;
    a.cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense };
    a.vision_embeddings = null;
    a.enable_mtp = false;
    a.setMemoryHoldLogged(true);
    var b = a;
    b.model = &mimo;
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.services.admission.numbers = Probe.numbers;
    sch.pending = .empty;
    sch.decoding = .empty;
    sch.live_hold = .{};
    defer sch.pending.deinit(testing.allocator);
    try sch.pending.appendSlice(testing.allocator, &.{ &a, &b });
    try testing.expectEqual(@as(usize, 1), memoryAdmitCount(&sch, &.{ 0, 1 }));
    try testing.expectEqual(@as(usize, 1), memoryAdmitCount(&sch, &.{ 1, 0 }));
    try testing.expectEqual(@as(usize, 1), memoryAdmitCount(&sch, &.{0}));
    try testing.expectEqual(@as(usize, 1), memoryAdmitCount(&sch, &.{1}));
}

test "handoffHistory settles the MLX error latch and leaves no partial QSA banks on failure" {
    const mlx = @import("../mlx.zig");
    const qwen4_sched = @import("qwen4_sched.zig");
    const qsa_state = @import("qwen4_qsa_state.zig");
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    const hd: c_int = 8;

    var live: [2]trunk_mod.SSMCacheEntry = undefined;
    for (&live) |*e| {
        e.* = .{
            .conv_state = mlx.mlx_array_new(),
            .ssm_state = mlx.mlx_array_new(),
            .initialized = true,
            .qsa_ratio = 4,
            .qsa_hist_rows = 16,
            .aux_ext = qsa_state.qsaAccelSlot(.{ .key_rows = 0, .pooled_blocks = 4 }),
        };
        e.qsa_pooled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&e.qsa_pooled, &[_]c_int{ 1, 4, hd }, 3, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(e.qsa_pooled));
    }
    defer for (&live) |*e| {
        _ = mlx.mlx_array_free(e.conv_state);
        _ = mlx.mlx_array_free(e.ssm_state);
        qsa_state.ssmFreeQsaState(e);
    };

    var cps = [_]trunk_mod.SSMCheckpoint{try trunk_mod.captureSsmCheckpoint(testing.allocator, &live, 16, s)};
    defer cps[0].deinit(testing.allocator);

    var cfg = ModelConfig{ .model_type = "qwen4_exp" };
    var xfm = @import("../test_support.zig").testTrunk("qwen4_exp");
    xfm.s = s;
    var lm: LoadedModel = undefined;
    lm.config = &cfg;
    lm.handle = arch_handle.fixtureHandle(&xfm);
    var slot = Slot.initForTest(std.testing.io, testing.allocator, &lm);
    slot.ssm_entries = &live;

    mlx.armLatchingFaultForTest(4);
    defer {
        mlx.armLatchingFaultForTest(0);
        if (mlx.errorPending()) {
            var buf: [128]u8 = undefined;
            _ = mlx.takeError(&buf);
        }
    }
    var sv = @import("../arch/sched.zig").slotView(&slot, 0);
    qwen4_sched.handoffHistory(&sv, &cps);
    errdefer std.debug.print("handoffHistory failure: fired={} errorPending={} hasQsaPooled={}\n", .{ mlx.latchingFaultFiredForTest(), mlx.errorPending(), qsa_state.checkpointHasQsaPooled(&cps[0]) });
    try testing.expect(mlx.latchingFaultFiredForTest());
    try testing.expect(!mlx.errorPending());
    try testing.expect(!qsa_state.checkpointHasQsaPooled(&cps[0]));
}

test "releaseRequestState frees grouped Cooler slot SSM/QSA state, detaches group without re-exporting on repack, and drops cleanly" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const ta = testing.allocator;
    const cooler_side = @import("../cooler_side.zig");
    const mlx_pages = @import("../mlx_pages.zig");
    const qsa_state = @import("qwen4_qsa_state.zig");
    const qwen4_ssm_group = @import("qwen4_ssm_group.zig");
    const ssm_cache = @import("../ssm_cache.zig");
    const ForwardCtx = @import("../model_handle.zig").ForwardCtx;

    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    var cfg = ModelConfig{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 2,
        .full_attention_interval = 2,
        .expert_layout = .exl3_k4,
        .expert_quant_codebook = .spec1,
    };
    cooler_side.forTest(&cfg, true);

    var reg = try model_registry_mod.ModelRegistry.init(ta, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const model = try reg.registerStub("cooler-group-release", "/stub", 1);
    model.config = &cfg;
    defer model.config = null;

    var group: ssm_cache.PersistentSsmGroup = .{ .allocator = ta };
    defer group.deinit();
    const kinds = [_]ssm_cache.SsmMergeKind{
        .{ .linear = true, .ple = false },
        .{ .linear = false, .ple = false },
    };

    const makeEntries = struct {
        fn build(alloc: std.mem.Allocator, stream: mlx.mlx_stream, seed: f32) ![]trunk_mod.SSMCacheEntry {
            const entries = try alloc.alloc(trunk_mod.SSMCacheEntry, 2);
            errdefer alloc.free(entries);
            for (entries) |*e| e.* = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4 };
            const val = try mlx.newFloat(seed);
            defer _ = mlx.mlx_array_free(val);
            try mlx.check(mlx.mlx_full(&entries[0].conv_state, &.{ 1, 2, 4 }, 3, val, .float32, stream));
            try mlx.check(mlx.mlx_full(&entries[0].ssm_state, &.{ 1, 2, 4, 4 }, 4, val, .float32, stream));
            try mlx.check(mlx.mlx_array_eval(entries[0].conv_state));
            try mlx.check(mlx.mlx_array_eval(entries[0].ssm_state));
            entries[0].initialized = true;
            const acc = qsa_state.qsaAccel(&entries[1]);
            acc.pooled_buf = try mlx_pages.inPlaceBuffer(&.{ 1, 256, 128 }, .bfloat16, stream);
            acc.score_buf = try mlx_pages.inPlaceBuffer(&.{ 1, 1, 128, 256 }, .float32, stream);
            try mlx.check(mlx.mlx_array_eval(acc.pooled_buf.array));
            try mlx.check(mlx.mlx_array_eval(acc.score_buf.array));
            try mlx.check(mlx.mlx_slice(&entries[1].qsa_pooled, acc.pooled_buf.array, &.{ 0, 0, 0 }, 3, &.{ 1, 64, 128 }, 3, &.{ 1, 1, 1 }, 3, stream));
            entries[1].initialized = true;
            return entries;
        }
        fn free(alloc: std.mem.Allocator, entries: []trunk_mod.SSMCacheEntry) void {
            for (entries) |*e| {
                trunk_mod.ssmFreeSpecCapture(e);
                trunk_mod.ssm_cache.ssmFreeFixed(e);
                if (e.conv_state.ctx != null) _ = mlx.mlx_array_free(e.conv_state);
                if (e.ssm_state.ctx != null) _ = mlx.mlx_array_free(e.ssm_state);
                qsa_state.ssmFreeQsaState(e);
            }
            alloc.free(entries);
        }
    };

    var slot_a = Slot.initForTest(testing.io, ta, model);
    const entries_a = try makeEntries.build(ta, s, 1.0);
    slot_a.ssm_entries = entries_a;
    slot_a.bindCtxForTest();
    defer {
        slot_a.cache.deinit();
        makeEntries.free(ta, entries_a);
    }

    var slot_b = Slot.initForTest(testing.io, ta, model);
    const entries_b = try makeEntries.build(ta, s, 2.0);
    slot_b.ssm_entries = entries_b;
    slot_b.bindCtxForTest();
    defer {
        slot_b.cache.deinit();
        makeEntries.free(ta, entries_b);
    }

    var ctxs2 = [_]*ForwardCtx{ &slot_a.ctx, &slot_b.ctx };
    const bound = try qwen4_ssm_group.ssmBindTickState(ta, s, &group, &ctxs2, &kinds, true);
    try testing.expect(!bound.owned);
    try testing.expect(group.live);
    try testing.expectEqual(@as(usize, 2), group.n);
    try testing.expect(entries_a[0].group == &group);
    try testing.expect(entries_b[0].group == &group);

    // Releasing grouped slot A must eagerly free its per-slot SSM/QSA state, detach it from `group`,
    // and trim Cooler's pool while leaving sibling slot B's `group.layers` intact.
    scheduler_mod.releaseRequestState(&slot_a, "slot release");
    try testing.expect(entries_a[0].conv_state.ctx == null);
    try testing.expect(entries_a[0].ssm_state.ctx == null);
    try testing.expect(!entries_a[0].initialized);
    try testing.expect(entries_a[0].group == null);
    try testing.expectEqual(@as(u16, 0), entries_a[0].group_row);
    try testing.expectEqual(@as(u16, 0), entries_a[0].group_layer);
    try testing.expect(entries_a[1].qsa_pooled.ctx == null);
    try testing.expect(qsa_state.qsaAccelConst(&entries_a[1]).pooled_buf.array.ctx == null);
    try testing.expect(qsa_state.qsaAccelConst(&entries_a[1]).score_buf.array.ctx == null);
    try testing.expectEqual(@as(u64, 0), mlx.engine.poolFree());
    try testing.expect(group.live);
    try testing.expect(entries_b[0].group == &group);

    // Surviving sibling slot B repacks the group on its next tick; `ssmExportRow` must skip detached slot A
    // rather than materializing fresh conv/ssm buffers back onto the dead slot.
    var ctxs1 = [_]*ForwardCtx{&slot_b.ctx};
    const repacked = try qwen4_ssm_group.ssmBindTickState(ta, s, &group, &ctxs1, &kinds, true);
    try testing.expect(!repacked.owned);
    try testing.expectEqual(@as(usize, 1), group.n);
    try testing.expect(entries_b[0].group == &group);
    try testing.expect(entries_a[0].conv_state.ctx == null);
    try testing.expect(entries_a[0].ssm_state.ctx == null);
    try testing.expect(!entries_a[0].initialized);

    // Releasing the last remaining grouped member and then calling `ssmGroupDropMember` (mirroring `drainSlots`)
    // must match by `entries_b.ptr` and clear `group.layers` cleanly.
    scheduler_mod.releaseRequestState(&slot_b, "slot release");
    try testing.expect(entries_b[0].group == null);
    try testing.expect(qsa_state.qsaAccelConst(&entries_b[1]).pooled_buf.array.ctx == null);
    try qwen4_ssm_group.ssmGroupDropMember(&group, s, entries_b);
    try testing.expect(!group.live);
    try testing.expectEqual(@as(usize, 0), group.n);
}

test "qwen4 packed prefill admits cold and cached MTP text but rejects DFlash, LoopCD, vision and long tails" {
    const qwen4_sched = @import("qwen4_sched.zig");
    const qwen4_state = @import("qwen4_state.zig");
    const arch_sched = @import("../arch/sched.zig");
    const eligible = struct {
        fn check(s: *Slot) bool {
            const v = arch_sched.slotView(s, 0);
            return qwen4_sched.packedPrefillEligible(&v.asConst());
        }
    }.check;
    var xfm: Trunk = undefined;
    var lm: LoadedModel = undefined;
    var slot = arch_sched.testSlot(&xfm, &lm, .{ .model_type = "qwen4_exp" });
    lm.config = &xfm.config;
    xfm.expert_stream = null;
    xfm.arch_state = .{};
    var ids: [@import("../prefill_job.zig").PACKED_GROUP_MAX_TAIL + 1]u32 = undefined;
    slot.full_prompt = ids[0..5];
    slot.enable_mtp = true;
    slot.enable_drafter = false;
    slot.mtp = @import("../arch/drafter.zig").Drafter.of(.qwen4, &xfm);
    const offload = @import("qwen4_offload.zig");
    try testing.expect(offload.max_slots_cap >= @import("../kv_cache.zig").MAX_BATCH_ROWS);
    const rt = try testing.allocator.create(offload.Runtime);
    defer testing.allocator.destroy(rt);
    const ssm_cache = @import("../ssm_cache.zig");
    const qsa_state = @import("qwen4_qsa_state.zig");
    var bound_entries: [1]ssm_cache.SSMCacheEntry = .{.{ .conv_state = .{}, .ssm_state = .{}, .initialized = false }};
    qsa_state.qsaAccel(&bound_entries[0]).offload_bound = true;
    var long_ids: [2000]u32 = undefined;
    for ([_][]const u8{ "qwen4_moe", "qwen4_exp" }) |model_type| {
        xfm.config = .{ .model_type = model_type, .indexer_budget = 2048, .indexer_compress_ratio = 4 };
        try testing.expect(eligible(&slot));
        qwen4_state.of(&xfm).kv_offload = rt;
        // Short unbound prompts stay dense and ride packed prefill under `--kv-offload on`.
        try testing.expect(eligible(&slot));
        // Prompts crossing the offload deferral threshold or already bound stay off packed prefill.
        slot.full_prompt = long_ids[0..1921];
        slot.cached_tokens = 1900;
        try testing.expect(!eligible(&slot));
        slot.full_prompt = ids[0..5];
        slot.cached_tokens = 0;
        slot.ssm_entries = &bound_entries;
        try testing.expect(!eligible(&slot));
        slot.ssm_entries = null;
        qwen4_state.of(&xfm).kv_offload = null;
    }
    // Zero uncached suffix (cached_tokens >= full_prompt.len) must be rejected.
    slot.cached_tokens = 5;
    try testing.expect(!eligible(&slot));
    slot.cached_tokens = 9;
    try testing.expect(!eligible(&slot));
    slot.cached_tokens = 0;

    var lp: @import("qwen4_loop_rt.zig").LoopRuntime = undefined;
    lp.depth = 2;
    qwen4_state.of(&xfm).loop = &lp;
    try testing.expect(!eligible(&slot));
    qwen4_state.of(&xfm).loop = null;
    slot.vision_embeddings = .{ .ctx = null };
    try testing.expect(!eligible(&slot));
    slot.vision_embeddings = null;
    slot.full_prompt = &ids;
    try testing.expect(!eligible(&slot));
    slot.cached_tokens = 1;
    try testing.expect(eligible(&slot));
    var plans: @import("qwen4_plan.zig").Plans = .{ .gpa = testing.allocator, .reach = 4096, .ids_cap = 2048, .region_rows = 1024 };
    qwen4_state.of(&xfm).plans = &plans;
    // Real MTP slot (enable_mtp=true, enable_drafter=false) must be refused when Cooler plan lacks MTP.
    try testing.expect(!eligible(&slot));
    // Non-MTP slot is still admitted when Cooler plan lacks MTP.
    slot.enable_mtp = false;
    try testing.expect(eligible(&slot));
    slot.enable_mtp = true;

    plans.has_mtp = true;
    const small_cap = @import("../mtp.zig").MAX_DEPTH + 1;
    try testing.expect(!eligible(&slot));
    try testing.expectEqual(small_cap, qwen4_sched.packedMaxTokens(&xfm));
    plans.wide_hidden_all_fixed[0] = .{ .ctx = null };
    try testing.expect(!eligible(&slot));
    try testing.expectEqual(small_cap, qwen4_sched.packedMaxTokens(&xfm));
    plans.wide_hidden_all_fixed[1] = .{ .ctx = null };
    try testing.expect(eligible(&slot));
    try testing.expectEqual(@as(usize, 1024), qwen4_sched.packedMaxTokens(&xfm));
    plans.wide_hidden_all_fixed = @splat(null);
    slot.cached_tokens = ids.len - 5;
    try testing.expect(eligible(&slot));
}
