//! The bill tests that read the live GPU or need MLX. They run in the MLX tier; the rest of bills.zig and bills_machine.zig run in test-host.
const fixtures = @import("fixtures_test.zig");
const arch_prefix = @import("../arch/prefix.zig");
const arch_media = @import("../arch/media.zig");
const bills = @import("root.zig");
const bills_policy = @import("policy.zig");
const bills_ledger = @import("ledger_plan.zig");
const bills_mlx = @import("legacy_mlx.zig");
const bills_machine = @import("machine.zig");
const chat_mod = @import("../chat.zig");
const launch_state = @import("../server_state.zig");
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const request_media = @import("../request_media.zig");
const mtp_plan = @import("../mtp_plan.zig");
const slot_admission = @import("../slot_admission.zig");
const std = @import("std");
const test_note = @import("../test_note.zig");
const testing = std.testing;
const trunk = @import("../trunk.zig");
const expectError = @import("../test_expect.zig").expectError;

test "GLM serving memory bills one latent at the request's KV width and pooled index per token" {
    try test_note.needArchs(&.{"glm5"});
    const cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    const saved = launch_state.configured_kv_quant;
    defer launch_state.configured_kv_quant = saved;
    launch_state.configured_kv_quant = null;
    try std.testing.expectEqual(@as(u64, 8), bills_policy.defaultKvBits(&cfg));
    try std.testing.expectEqual(@as(u64, 11968), bills_policy.sessionBytesPerToken(&cfg, 16));
    // kv8: 11 layers x (512 codes + 8 BF16 scale/bias pairs) beside the BF16 pooled index.
    try std.testing.expectEqual(@as(u64, 11 * 544 + 704), bills_policy.sessionBytesPerToken(&cfg, 8));
    launch_state.configured_kv_quant = trunk.KVQuantConfig.dense;
    try std.testing.expectEqual(@as(u64, 16), bills_policy.defaultKvBits(&cfg));
    launch_state.configured_kv_quant = null;
    // kv8 retains 480 fewer growth bytes per token and adds the pending MLA layer's dequant and quantizer scratch.
    try std.testing.expectEqual(bills_mlx.prefillTransientReserveAtKv(&cfg, 16, 2048, 65536) + (2051 * 1024 + 2048 * 544), bills_mlx.prefillTransientReserveAtKv(&cfg, 8, 2048, 65536) + 65536 * 480);
    try std.testing.expect(bills_mlx.prefillNeededAtChunk(&cfg, 65536, 1024, 8, 2048, .{}) < bills_mlx.prefillNeededAtChunk(&cfg, 65536, 1024, 16, 2048, .{}));
    try std.testing.expectEqual(cfg.ssmCheckpointBytes() + cfg.qsaRingBytes(), bills_policy.slotRingBytes(&cfg, 16));
    try std.testing.expectEqual(@as(u64, 0), bills_policy.ctxSizingCacheReserve(&cfg));
    try std.testing.expectEqual(@as(u64, 704), bills_policy.statePerTokenBilled(&cfg));
    try std.testing.expectEqual(@as(u64, 0), cfg.layerKvBytes(0));
    try std.testing.expectEqual(@as(u64, 1024), cfg.layerKvBytes(3));
    try std.testing.expect(bills_mlx.prefillTransientReserveAtKv(&cfg, 16, 2048, 500000) < 6 * 1024 * 1024 * 1024);
}

test "a streamed GLM bills its fill peak per request and its latent at the KV width plus the pooled index per planned token" {
    try test_note.needArchs(&.{"glm5"});
    var cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    const saved = launch_state.configured_kv_quant;
    defer launch_state.configured_kv_quant = saved;
    var planned: [2]u64 = undefined;
    for ([_]trunk.KVQuantConfig{ .dense, trunk.KVQuantConfig.affine(8) }, [_]u64{ 16, 8 }, &planned) |kv, bits, *bytes| {
        launch_state.configured_kv_quant = kv;
        try std.testing.expectEqual(bits, bills_policy.defaultKvBits(&cfg));
        cfg.expert_streaming = false;
        const resident = bills_mlx.prefillNeededAtChunk(&cfg, 4096, 2048, bits, 2048, .{});
        cfg.expert_streaming = true;
        cfg.expert_fill_peak_bytes = 3 << 30;
        try std.testing.expectEqual(resident + (3 << 30), bills_mlx.prefillNeededAtChunk(&cfg, 4096, 2048, bits, 2048, .{}));
        bytes.* = bills_mlx.expertStreamingPlannedKvBytes(&cfg);
        try std.testing.expectEqual(bills_policy.sessionBytesPerToken(&cfg, bits) * bills_ledger.expertStreamingPlannedSeq(&cfg) + bills_policy.slotRingBytes(&cfg, bits), bytes.*);
    }
    try std.testing.expect(planned[1] < planned[0]);
}

test "GLM requests prefill at 2048 and step down a rung only where a chunk stops fitting" {
    try test_note.needArchs(&.{"glm5"});
    const t = std.testing;
    const cfg = try fixtures.glmAssistantFixture();
    const kv_bits: u64 = 8;
    try t.expect(cfg.perRequestPrefillChunk());
    try t.expectEqual(@as(u32, 2048), bills_mlx.chooseRequestPrefillChunk(&cfg, 4096, 256, kv_bits, 1 << 40, 2048, .{}));
    const unpinned = !bills_ledger.chunkBoundsOf(&cfg).max_given;
    try t.expectEqual(unpinned, bills_ledger.adaptivePrefillChunkEnabled(&cfg));

    // Release defaults: a 1M request is admitted with a 2048-row tail, and 2048 still fits there.
    const available: u64 = 115_904 * 1024 * 1024 - 104_350_000_000;
    const top: u64 = 1_048_576 - 256;
    try t.expectEqual(@as(u32, 2048), bills_mlx.chooseRequestPrefillChunk(&cfg, top, 256, kv_bits, available, 2048, .{}));
    var st: mtp_plan.AdaptiveWidthState = .{};
    const kv_top = bills_policy.sessionBytesPerToken(&cfg, kv_bits) * top;
    try t.expectEqual(@as(u32, 2048), bills_mlx.adaptivePrefillWidth(&cfg, kv_bits, top, available - kv_top, 2048, 2048, &st));

    // A tighter box: the top only fits at 1024 rows, and that tail's bill is what admits it.
    const at_2048 = bills_mlx.prefillNeededAtChunk(&cfg, top, 256, kv_bits, 2048, .{});
    try t.expectEqual(@as(u32, 1024), bills_mlx.chooseRequestPrefillChunk(&cfg, top, 256, kv_bits, at_2048 - 1, 2048, .{}));
    try t.expect(bills_mlx.prefillNeededAtChunk(&cfg, top, 256, kv_bits, 1024, .{}) <= at_2048 - 1);
    // Early chunks keep 2048; the chunk that no longer fits beside the KV steps down one rung.
    st = .{};
    try t.expectEqual(@as(u32, 2048), bills_mlx.adaptivePrefillWidth(&cfg, kv_bits, 4096, bills_mlx.prefillChunkCost(&cfg, kv_bits, 2048, 4096, .{}), 2048, 2048, &st));
    try t.expectEqual(@as(u32, 1024), bills_mlx.adaptivePrefillWidth(&cfg, kv_bits, top, bills_mlx.prefillChunkCost(&cfg, kv_bits, 2048, top, .{}) - 1, 2048, 2048, &st));
    // Once stepped down, a request never widens again.
    try t.expectEqual(@as(u32, 1024), bills_mlx.adaptivePrefillWidth(&cfg, kv_bits, top, available, 1024, 2048, &st));

    // A small box narrows from the first chunk.
    st = .{};
    try t.expectEqual(@as(u32, 512), bills_mlx.adaptivePrefillWidth(&cfg, kv_bits, 0, bills_mlx.prefillChunkCost(&cfg, kv_bits, 512, 0, .{}), 2048, 2048, &st));
}

test "GLM near the top of its context keeps fewer checkpoints at the start width instead of being refused" {
    try test_note.needArchs(&.{"glm5"});
    var cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    cfg.dflash.loaded = true;
    cfg.dflash.window_bytes = 5 * 8 * 128 * 4 * 2304;
    const saved = .{ launch_state.ssm_checkpoint_stride, launch_state.ssm_checkpoint_max };
    defer {
        launch_state.ssm_checkpoint_stride = saved[0];
        launch_state.ssm_checkpoint_max = saved[1];
    }
    launch_state.ssm_checkpoint_stride = 256;
    launch_state.ssm_checkpoint_max = 16;
    const seq: u64 = 1_040_000;
    const width: u64 = bills_ledger.rungWidth(&cfg, seq, cfg.prefillStartWidth(), false);
    // Free memory admits the prompt with its prompt-end checkpoint and one grid copy, no more.
    const Fits = struct {
        cfg: *const model_mod.ModelConfig,
        seq: u64,
        width: u64,
        available: u64,
        fn at(ctx: ?*anyopaque, n: u32) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            return bills_mlx.prefillNeededAtChunk(self.cfg, self.seq, 2048, 8, self.width, .{ .checkpoints = n }) <= self.available;
        }
    };
    var probe = Fits{ .cfg = &cfg, .seq = seq, .width = width, .available = bills_mlx.prefillNeededAtChunk(&cfg, seq, 2048, 8, width, .{ .checkpoints = 1 }) };
    const cap = arch_prefix.checkpointMax(&cfg, 16);
    try std.testing.expect(bills_mlx.prefillNeededAtChunk(&cfg, seq, 2048, 8, width, .{ .checkpoints = cap }) > probe.available);
    try std.testing.expectEqual(@as(?u32, 1), slot_admission.fewerCheckpointsToAdmit(cap, &probe, Fits.at));
    // The checkpoints yield to the width: the prefill still starts at the start width.
    try std.testing.expectEqual(@as(u32, @intCast(width)), bills_mlx.chooseRequestPrefillChunk(&cfg, seq, 2048, 8, probe.available, cfg.pinned_prefill_chunk, .{ .checkpoints = cap }));
    // Room for the prompt alone keeps none; less than that is refused for the prompt, not the hold.
    probe.available = bills_mlx.prefillNeededAtChunk(&cfg, seq, 2048, 8, width, .{ .checkpoints = 0 });
    try std.testing.expectEqual(@as(?u32, 0), slot_admission.fewerCheckpointsToAdmit(cap, &probe, Fits.at));
    probe.available -= 1;
    try std.testing.expectEqual(@as(?u32, null), slot_admission.fewerCheckpointsToAdmit(cap, &probe, Fits.at));
}

test "diskContextForLoad pins the served context, so the Allocating line names what /props and /v1/models name" {
    const t = std.testing;
    var cfg = fixtures.qwen4DeployedTestConfig();
    cfg.pinned_context = 0;
    const saved_ctx = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved_ctx;
    launch_state.server_config.max_context_size = 0;
    const ctx = bills.diskContextForLoad(&cfg);
    try t.expect(cfg.pinned_context != 0);
    try t.expectEqual(@as(u64, cfg.pinned_context), ctx);
    try t.expectEqual(@as(u64, bills_mlx.getEffectiveContextLength(&cfg)), ctx);
}

test "autoContextFor: the safety margin applies to MEMORY, never to the model's own max" {
    const original = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = original;
    launch_state.server_config.max_context_size = 0;

    // A tiny model whose `max_position_embeddings` is far below anything memory
    // could constrain: it must get its FULL declared context, un-margined.
    // (Regression: applying the margin AFTER the model-max clamp shaved context off a
    // 131,072-token checkpoint that fits in RAM with room to spare.)
    var small = model_mod.ModelConfig{};
    small.max_position_embeddings = 4096;
    small.num_attention_heads = 8;
    small.num_hidden_layers = 4;
    small.num_key_value_heads = 2;
    small.head_dim = 64;
    small.hidden_size = 512;
    small.intermediate_size = 1024;
    try testing.expectEqual(@as(u32, 4096), bills_mlx.autoContextFor(&small));

    // No declared max: fall back to the margined memory ceiling.
    var unbounded = small;
    unbounded.max_position_embeddings = 0;
    try testing.expect(bills_mlx.autoContextFor(&unbounded) > 0);
    const memory_ctx = bills_mlx.memoryContextAt(&unbounded, 96 << 30, 40 << 30);
    try testing.expectEqual(bills_policy.safeAutoContext(memory_ctx), bills_policy.autoContextFrom(memory_ctx, unbounded.contextCap(), 0));
}

test "an unpinned model with no --ctx-size still has a concrete effective context" {
    const original = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = original;
    launch_state.server_config.max_context_size = 0;
    try testing.expect(bills_mlx.getEffectiveContextLength(&model_mod.ModelConfig{}) > 0);
}

test "pinAutoContext is idempotent and a no-op under --ctx-size" {
    const original = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = original;

    var config = model_mod.ModelConfig{};
    config.max_position_embeddings = 131072;
    config.num_attention_heads = 8;
    config.num_hidden_layers = 42;
    config.num_key_value_heads = 2;
    config.head_dim = 256;

    launch_state.server_config.max_context_size = 0;
    const first = bills.pinAutoContext(&config);
    try testing.expect(first > 0);
    try testing.expectEqual(first, config.pinned_context);
    // Second call must not re-read memory and shift the value.
    try testing.expectEqual(first, bills.pinAutoContext(&config));

    // Explicit --ctx-size: never overwrite, always report the override.
    var manual = model_mod.ModelConfig{};
    manual.max_position_embeddings = 131072;
    launch_state.server_config.max_context_size = 8192;
    try testing.expectEqual(@as(u32, 8192), bills.pinAutoContext(&manual));
    try testing.expectEqual(@as(u32, 0), manual.pinned_context);
    try testing.expect(manual.pinned_prefill_chunk > 0);
}

test "getEffectiveContextLength computes safe default from GPU memory" {
    const original = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = original;

    launch_state.server_config.max_context_size = 0;
    var config = model_mod.ModelConfig{};
    config.max_position_embeddings = 131072;
    config.num_attention_heads = 8;
    config.num_hidden_layers = 42;
    config.num_key_value_heads = 2;
    config.head_dim = 256;
    // Should compute a value based on GPU memory, not hardcoded 16K
    const computed = bills_mlx.getEffectiveContextLength(&config);
    try testing.expect(computed > 0);
    try testing.expect(computed <= config.max_position_embeddings);

    // Explicit --ctx-size overrides the computed default
    launch_state.server_config.max_context_size = 32768;
    try testing.expectEqual(@as(u32, 32768), bills_mlx.getEffectiveContextLength(&config));
}

test "a second GLM admission leaves free the cache growth the first was admitted to allocate" {
    try test_note.needArchs(&.{"glm5"});
    var cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    cfg.pinned_context = 1_048_576;
    const gib: u64 = 1 << 30;
    const prompt: usize = 16;
    const max_tokens: u32 = 1_048_560;
    for ([_]u64{ 16, 8 }) |kv_bits| {
        const bill = bills.prefillAdmissionBill(&cfg, null, prompt, max_tokens, if (kv_bits == 16) trunk.KVQuantConfig.dense else trunk.KVQuantConfig.affine(8), false, null, .{});
        const nums = bills.prefillBillNumbersNow(&cfg, prompt, max_tokens, if (kv_bits == 16) trunk.KVQuantConfig.dense else trunk.KVQuantConfig.affine(8), false, false);
        const commit = bills_mlx.admissionCommitBytes(&cfg, prompt, max_tokens, kv_bits, bill.chunk, .{});
        try std.testing.expectEqual(commit, nums.commit);
        // What the request retains is most of its bill, and it is not resident at admission.
        try std.testing.expect(commit > bill.needed / 2 and commit <= bill.needed);
        // Headroom that admits A alone and, a tick later with A's growth unallocated, B.
        const headroom = bill.needed + gib;
        const b = slot_admission.MemoryBill{ .needed = bill.needed, .available = headroom };
        try std.testing.expectEqual(@as(usize, 1), slot_admission.admitsWithinMemory(&.{b}, true, 0));
        try std.testing.expectEqual(@as(usize, 0), slot_admission.admitsWithinMemory(&.{b}, true, commit));
    }
    // kv8 audit shape: one request's eventual state is 6.669 GiB.
    const kv8 = bills_mlx.admissionCommitBytes(&cfg, prompt, max_tokens, 8, 2048, .{});
    try std.testing.expect(kv8 > 6 * gib + gib * 2 / 3 and kv8 < 6 * gib + gib * 7 / 10);
    try std.testing.expect(bills_mlx.admissionCommitBytes(&cfg, prompt, max_tokens, 16, 2048, .{}) > kv8);
}

test "GPU memory readings are MLX's plus the engine's pool: tensors in use as active, free buffers as cache" {
    const core = @import("../tensor/core.zig");
    const mlx = @import("../mlx.zig");
    const gpu_mem = @import("../gpu_mem.zig");
    _ = @import("../metal.zig").device() catch return error.SkipZigTest;
    try core.sync();
    const mb = 1 << 20;
    const held = try core.fresh(.uint8, &.{24 * mb});
    const idle = try core.fresh(.uint8, &.{16 * mb});
    core.release(idle);
    try core.sync();
    defer core.release(held);
    var active: usize = 0;
    var cache: usize = 0;
    _ = mlx.mlx_get_active_memory(&active);
    _ = mlx.mlx_get_cache_memory(&cache);
    const pool = core.stats();
    try testing.expect(pool.pool_free >= 16 * mb);
    try testing.expect(pool.pool_bytes - pool.pool_free >= 24 * mb);
    try testing.expectEqual(active + (pool.pool_bytes - pool.pool_free), gpu_mem.activeBytes());
    try testing.expectEqual(cache + pool.pool_free, gpu_mem.cacheBytes());
}

test "GPU memory readings count a mapping the engine wraps as active, and a pass keeps its queue in use only while one is wrapped" {
    const core = @import("../tensor/core.zig");
    const metal = @import("../metal.zig");
    const gpu_mem = @import("../gpu_mem.zig");
    const mlx = @import("../mlx.zig");
    _ = metal.device() catch return error.SkipZigTest;
    const Region = struct {
        // The engine may call `release` once the test has returned: the span it is handed outlives the test.
        var span: [2]usize = undefined;
        fn release(payload: ?*anyopaque) callconv(.c) void {
            const at: *const [2]usize = @ptrCast(@alignCast(payload.?));
            _ = std.c.munmap(@ptrFromInt(at[0]), at[1]);
        }
    };
    const len = 4 * std.heap.pageSize();
    const mapped = std.c.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    try testing.expect(mapped != std.c.MAP_FAILED);
    Region.span = .{ @intFromPtr(mapped), len };
    try core.sync();
    if (core.stats().mapped_bytes != 0) return error.SkipZigTest;
    const idle = metal.touches;
    core.touch();
    try testing.expectEqual(idle, metal.touches);
    const before = gpu_mem.activeBytes();
    const t = try core.wrapMapped(@ptrCast(mapped), .uint8, &.{@intCast(len)}, &Region.span, Region.release);
    try testing.expectEqual(before + len, gpu_mem.activeBytes());
    core.touch();
    try testing.expectEqual(idle + 1, metal.touches);
    // The engine wires the mapping itself, so MLX's own wired limit gives those bytes up while it stands.
    const limit = mlx.maxRecommendedWorkingSet();
    if (limit > 0) try testing.expectEqual(@as(?usize, limit - len), mlx.applyWiredPolicy());
    core.release(t);
    try core.sync();
    try testing.expectEqual(before, gpu_mem.activeBytes());
    if (limit > 0) try testing.expectEqual(@as(?usize, limit), mlx.applyWiredPolicy());
}

test "a wrapped mapping MLX takes for an op is MLX's only for that op: MLX's active memory gives its bytes back with the result" {
    const core = @import("../tensor/core.zig");
    const metal = @import("../metal.zig");
    const mlx = @import("../mlx.zig");
    _ = metal.device() catch return error.SkipZigTest;
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const Region = struct {
        // The engine may call `release` once the test has returned: the span it is handed outlives the test.
        var span: [2]usize = undefined;
        fn release(payload: ?*anyopaque) callconv(.c) void {
            const at: *const [2]usize = @ptrCast(@alignCast(payload.?));
            _ = std.c.munmap(@ptrFromInt(at[0]), at[1]);
        }
    };
    const len = 64 * std.heap.pageSize();
    const mapped = std.c.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    try testing.expect(mapped != std.c.MAP_FAILED);
    Region.span = .{ @intFromPtr(mapped), len };
    const t = try core.wrapMapped(@ptrCast(mapped), .float32, &.{@intCast(len / 4)}, &Region.span, Region.release);
    // Runs once `x` is freed: takes back the lends MLX returned, so the mapping goes before the test returns.
    defer core.trim();
    const x = core.handle(t);
    defer _ = mlx.mlx_array_free(x);
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    var before: usize = 0;
    _ = mlx.mlx_get_active_memory(&before);
    const lends = core.stats().mapped_lends;
    {
        var sum = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sum);
        try mlx.check(mlx.mlx_add(&sum, x, x, gpu));
        try mlx.check(mlx.mlx_array_eval(sum));
    }
    // One lend an operand: the same mapping twice is two.
    try testing.expectEqual(lends + 2, core.stats().mapped_lends);
    // MLX lets a buffer go when the command buffer that read it has finished.
    _ = mlx.mlx_synchronize(gpu);
    var after: usize = 0;
    for (0..400) |_| {
        _ = mlx.mlx_get_active_memory(&after);
        if (after == before) break;
        std.Io.sleep(std.testing.io, .fromMilliseconds(5), .awake) catch {};
    }
    try testing.expectEqual(before, after);
}

test "GPU memory readings are MLX's alone while the engine has made no pool buffer" {
    const mlx = @import("../mlx.zig");
    const gpu_mem = @import("../gpu_mem.zig");
    if (mlx.engine.stats().pool_bytes != 0) return error.SkipZigTest;
    var active: usize = 0;
    var cache: usize = 0;
    _ = mlx.mlx_get_active_memory(&active);
    _ = mlx.mlx_get_cache_memory(&cache);
    try testing.expectEqual(@as(u64, 0), mlx.engine.poolTotal());
    try testing.expectEqual(@as(u64, 0), mlx.engine.poolFree());
    try testing.expectEqual(active, gpu_mem.activeBytes());
    try testing.expectEqual(cache, gpu_mem.cacheBytes());
}

test "the peak reading never sits under the active reading, right after a reset too" {
    const mlx = @import("../mlx.zig");
    const gpu_mem = @import("../gpu_mem.zig");
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var held = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(held);
    try mlx.check(mlx.mlx_zeros(&held, &[_]c_int{1 << 20}, 1, .float32, s));
    try mlx.check(mlx.mlx_array_eval(held));
    gpu_mem.resetPeak();
    try testing.expect(gpu_mem.peakBytes() >= gpu_mem.activeBytes());
}

test "the width the scheduler runs a request at is the one its admission bill was taken at, the engine holding free buffers" {
    const core = @import("../tensor/core.zig");
    _ = @import("../metal.zig").device() catch return error.SkipZigTest;
    var cfg = fixtures.qwen4DeployedTestConfig();
    @import("../cooler_side.zig").forTest(&cfg, true);
    // One free-RAM reading for the bill and the width: the machine's moves between them.
    const status = @import("../status.zig");
    status.available_mem_override = status.getAvailableMemBytes();
    defer status.available_mem_override = null;
    // Free buffers the engine keeps: the live headroom leaves them out, and so must the width the request runs at.
    try core.sync();
    const idle = try core.fresh(.uint8, &.{256 << 20});
    core.release(idle);
    try core.sync();
    for ([_]usize{ 4096, 65_536, 262_144 }) |prompt| {
        const bill = bills.prefillAdmissionBill(&cfg, null, prompt, 4096, trunk.KVQuantConfig.affine(8), false, null, .{});
        const width = bills.requestPrefillChunkNow(&cfg, prompt, 4096, trunk.KVQuantConfig.affine(8), false, 0, 0, false, false);
        try testing.expectEqual(bills.admissionAvailableNow(&cfg), bill.available);
        try testing.expectEqual(bills_mlx.requestPrefillPick(&cfg, prompt, 4096, 8, bill.available, false, .{}), width);
    }
}

test "a model loaded while decoder pools are lent pins its auto-context and prefill chunk with them in use, as admission reads them" {
    try @import("../mlx.zig").requireGpu();
    const status = @import("../status.zig");
    const avail_was = status.available_mem_override;
    status.available_mem_override = 1 << 40;
    defer status.available_mem_override = avail_was;
    var qwen = fixtures.qwen4ExpOomConfig();
    qwen.max_position_embeddings = 0;
    const Pin = struct { context: u32, chunk: u32, admission: u64 };
    const pin = struct {
        fn at(c: *const model_mod.ModelConfig) Pin {
            var fresh = c.*;
            fresh.pinned_prefill_chunk = 0;
            return .{ .chunk = bills_mlx.pinPrefillChunk(&fresh), .context = bills_mlx.computeMemoryContext(c), .admission = bills.admissionAvailableNow(c) };
        }
    }.at;
    const rest = pin(&qwen);
    // A lease that publishes all but 512 MiB of what admission holds free (`Engine.publishLent`).
    const lent = rest.admission -| (512 << 20);
    const lent_total = &@import("../expert_stream.zig").lent_total;
    _ = lent_total.fetchAdd(lent, .monotonic);
    defer _ = lent_total.fetchSub(lent, .monotonic);
    const now = pin(&qwen);
    errdefer std.debug.print("{d} B lent: at rest {any}, during the lease {any}\n", .{ lent, rest, now });
    try testing.expect(rest.admission - now.admission >= lent);
    try testing.expect(now.context < rest.context);
    try testing.expect(now.chunk < rest.chunk);
}

const ArchCfg = struct { name: []const u8, cfg: model_mod.ModelConfig };

/// Every served arch's bill config, on each engine an arch runs on: Qwen on MLX and Cooler, MiMo, MiMo-Flash's band
/// geometry, GLM with and without its DFlash2 assistant, DeepSeek on MLX and Cooler.
fn everyArchConfig(fx: *const fixtures.PinFx, glm_dflash: *const model_mod.ModelConfig, out: *[9]ArchCfg) []ArchCfg {
    var n: usize = 0;
    if (fixtures.archBuilt("qwen4")) {
        out[n] = .{ .name = "qwen-mlx", .cfg = fixtures.qwen4MeasuredTestConfig() };
        out[n + 1] = .{ .name = "qwen-cooler", .cfg = @import("../qwen4/qwen4_bill_test.zig").coolerFlashNext() };
        out[n + 2] = .{ .name = "qwen-pack", .cfg = fx.qwen };
        n += 3;
    }
    if (fixtures.archBuilt("mimo2")) {
        out[n] = .{ .name = "mimo", .cfg = fx.mimo };
        out[n + 1] = .{ .name = "mimo-flash", .cfg = fixtures.mimoV2FlashBillConfig() };
        n += 2;
    }
    if (fixtures.archBuilt("glm5")) {
        out[n] = .{ .name = "glm", .cfg = fx.glm };
        out[n + 1] = .{ .name = "glm-dflash", .cfg = glm_dflash.* };
        n += 2;
    }
    if (fixtures.archBuilt("dsv41")) {
        out[n] = .{ .name = "dsv-mlx", .cfg = fx.dsv };
        out[n].cfg.cooler.for_test = false;
        out[n + 1] = .{ .name = "dsv-cooler", .cfg = fx.dsv };
        out[n + 1].cfg.cooler.for_test = true;
        n += 2;
    }
    return out[0..n];
}

fn billSweepPoints(buf: *[96]u64, ctx: u64, chunk: u64, edge: u64) []const u64 {
    var n: usize = 0;
    const landmarks = [_]u64{
        1,          2,         3,         4,        8,        16,         32,         64,
        128,        255,       256,       257,      511,      512,        513,        1023,
        1024,       1025,      2047,      2048,     2049,     chunk -| 1, chunk,      chunk + 1,
        edge -| 2,  edge -| 1, edge,      edge + 1, edge + 2, ctx -| 512, ctx -| 257, ctx -| 256,
        ctx -| 255, ctx -| 64, ctx -| 16, ctx -| 2, ctx -| 1, ctx,
    };
    for (landmarks) |p| if (p >= 1 and p <= ctx) {
        buf[n] = p;
        n += 1;
    };
    var p: u64 = 1;
    while (p <= ctx and n < buf.len) : (p += @max(1, p / 3)) {
        buf[n] = p;
        n += 1;
    }
    std.mem.sort(u64, buf[0..n], {}, std.sort.asc(u64));
    var w: usize = 0;
    for (buf[0..n]) |v| {
        if (w == 0 or buf[w - 1] != v) {
            buf[w] = v;
            w += 1;
        }
    }
    return buf[0..w];
}

test "a request's prefill phase and its decode phase less the decode transient never fall as its prompt grows within a context, and the regrow alone falls only to nothing, every served arch on each engine, MTP on and off, the SSD tier on and off" {
    var fx = try fixtures.PinFx.init();
    defer fx.deinit();
    var glm_dflash = try fixtures.glmAssistantFixture();
    defer glm_dflash.deinit(testing.allocator);
    var buf: [9]ArchCfg = undefined;
    const cfgs = everyArchConfig(&fx, &glm_dflash, &buf);
    const edge = trunk.KVCache.RESERVE_MIN_TOKENS;
    var falls: u32 = 0;
    for ([_]bool{ false, true }) |tier| {
        const guard = fixtures.TierGuard.pin(false, if (tier) bills_policy.serverDiskAsk().bytes else 0);
        defer guard.restore();
        const Ctx = struct {
            cfgs: []const ArchCfg,
            start: usize,
            end: usize,
            tier: bool,
            edge: u64,
            falls: u32 = 0,

            fn run(ctx: *@This()) void {
                for (ctx.cfgs[ctx.start..ctx.end]) |*c| {
                    for ([_]bool{ false, true }) |mtp| for ([_]u64{ 512, 8192 }) |chunk| for ([_]u64{ 16_383, 32_768, 70_001, 262_144 }) |ctx_tokens| {
                        const warm: bills_policy.WarmPrefix = .{ .mtp_on = mtp };
                        var probe = c.cfg;
                        probe.pinned_context = @intCast(ctx_tokens);
                        var prev_prefill: u64 = 0;
                        var prev_common: u64 = 0;
                        var prev_regrow: u64 = 0;
                        var pts_buf: [96]u64 = undefined;
                        const ring_floor = bills_policy.ringCompactionBytes(&probe, 8);
                        const prices_own = bills.archBillsRequest(&probe);
                        for (billSweepPoints(&pts_buf, ctx_tokens, chunk, ctx.edge)) |p| {
                            const terms = bills.prefillRequestTerms(&probe, p, ctx_tokens - p, 8, chunk, warm);
                            // A ringed arch bills its rings' compaction at every prompt, which no prompt's capacity holds: that floor is not the regrow.
                            const regrow = (terms.decode_regrow_bytes -| ring_floor) * terms.uplift_16ths / 16;
                            // An arch that prices its own request has one bill, and no regrow.
                            var prefill: u64 = undefined;
                            var common: u64 = undefined;
                            if (prices_own) {
                                prefill = bills_mlx.prefillNeededAtChunk(&probe, p, @intCast(ctx_tokens - p), 8, chunk, warm);
                                common = prefill;
                            } else {
                                const phases = bills_mlx.requestPhasesForTerms(&probe, p, 8, chunk, warm, terms);
                                prefill = phases.prefill;
                                // What the decode phase holds past the terms both phases hold: the cache's regrow.
                                common = phases.decode - terms.decode_regrow_bytes * terms.uplift_16ths / 16;
                            }
                            if (prefill < prev_prefill or common < prev_common or (regrow < prev_regrow and regrow != 0)) {
                                ctx.falls += 1;
                                if (ctx.falls < 10) std.debug.print("{s} tier {} mtp {} chunk {d} ctx {d}: prompt {d} bills {d} B in the prefill and {d} B beside the decode transient, {d} and {d} B at the prompt before it, or its regrow falls from {d} to {d} B\n", .{ c.name, ctx.tier, mtp, chunk, ctx_tokens, p, prefill, common, prev_prefill, prev_common, prev_regrow, regrow });
                            }
                            prev_prefill = prefill;
                            prev_common = common;
                            prev_regrow = regrow;
                        }
                    };
                }
            }
        };
        const n_active = @min(@as(usize, 8), cfgs.len);
        if (n_active == 0) continue;
        var ctxs: [8]Ctx = undefined;
        var threads: [8]std.Thread = undefined;
        var spawned: usize = 0;
        for (0..n_active) |i| {
            const start = (cfgs.len * i) / n_active;
            const end = (cfgs.len * (i + 1)) / n_active;
            ctxs[i] = .{ .cfgs = cfgs, .start = start, .end = end, .tier = tier, .edge = edge };
            if (i + 1 < n_active) {
                if (std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]})) |th| {
                    threads[spawned] = th;
                    spawned += 1;
                } else |_| {
                    Ctx.run(&ctxs[i]);
                }
            }
        }
        ctxs[n_active - 1].run();
        for (threads[0..spawned]) |th| th.join();
        for (ctxs[0..n_active]) |c| falls += c.falls;
    }
    try testing.expectEqual(@as(u32, 0), falls);
}

test "the width the max-context search prices never narrows as the context grows, every served arch on each engine" {
    var fx = try fixtures.PinFx.init();
    defer fx.deinit();
    var glm_dflash = try fixtures.glmAssistantFixture();
    defer glm_dflash.deinit(testing.allocator);
    var buf: [9]ArchCfg = undefined;
    const cfgs = everyArchConfig(&fx, &glm_dflash, &buf);
    var narrows: u32 = 0;
    for (cfgs) |*c| for ([_]u32{ 0, 512, 2048 }) |pin| {
        var probe = c.cfg;
        probe.pinned_prefill_chunk = pin;
        var prev: u64 = 0;
        var ctx: u64 = 1;
        while (ctx <= 1 << 20) : (ctx += @max(1, ctx / 64)) {
            probe.pinned_context = @intCast(ctx);
            const w = bills_ledger.sushiContextWidth(&probe, @intCast(ctx));
            if (w < prev) {
                narrows += 1;
                if (narrows < 10) std.debug.print("{s} pin {d}: context {d} priced at width {d}, under {d} a shorter context priced\n", .{ c.name, pin, ctx, w, prev });
            }
            prev = w;
        }
    };
    try testing.expectEqual(@as(u32, 0), narrows);
}

const live_gpu = @import("../gpu_mem.zig");

/// One machine's readings for a live test: its RAM, declared wired limit and margin, the pages macOS can reclaim, and
/// the pool MLX and the engine hold beside the active bytes (none unless a test names one).
const Machine = struct {
    total: ?u64,
    wired_mb: ?u64,
    margin: ?u64,
    avail: ?u64,
    gpu_floor: u64,
    cache: ?usize = 0,

    fn pin(m: Machine) Machine {
        const status = @import("../status.zig");
        const was: Machine = .{ .total = status.total_mem_override, .wired_mb = bills_machine.wired_limit_mb_override.*, .margin = launch_state.wired_margin_flag_bytes, .avail = status.available_mem_override, .gpu_floor = bills_machine.gpu_floor_bytes.load(.monotonic), .cache = live_gpu.cache_bytes_override };
        status.total_mem_override = m.total;
        bills_machine.wired_limit_mb_override.* = m.wired_mb;
        launch_state.wired_margin_flag_bytes = m.margin;
        status.available_mem_override = m.avail;
        bills_machine.gpu_floor_bytes.store(m.gpu_floor, .monotonic);
        live_gpu.cache_bytes_override = m.cache;
        return was;
    }
};

test "a pinned machine's room is the one it names, whatever pool MLX holds beside its active bytes" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    var cfg = try model_parse.parseConfigFromJson(testing.allocator, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(testing.allocator);
    // A freed buffer goes to MLX's pool when its command buffer completes, on a thread no test orders.
    var z: mlx.mlx_array = .{};
    try mlx.check(mlx.mlx_zeros(&z, &[_]c_int{(2 << 30) / 4}, 1, .float32, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(z));
    _ = mlx.mlx_array_free(z);
    defer _ = mlx.mlx_clear_cache();
    var spins: usize = 0;
    while (live_gpu.cacheBytes() < 2 << 30 and spins < 10_000_000) : (spins += 1) std.Thread.yield() catch {};
    try testing.expect(live_gpu.cacheBytes() >= 2 << 30);
    const saved_static = bills_machine.static_ceiling_override.*;
    defer bills_machine.static_ceiling_override.* = saved_static;
    bills_machine.static_ceiling_override.* = 48 << 30;
    const was = (Machine{ .total = 64 << 30, .wired_mb = 0, .margin = 1 << 30, .avail = 4 << 30, .gpu_floor = 0 }).pin();
    defer _ = was.pin();
    try testing.expectEqual(@as(u64, 4 << 30), bills.admissionAvailableNow(&cfg));
}

test "a declared wired limit is the ceiling a request is admitted under on MiMo and GLM too, streamed or resident, and on an arch the engine does not serve" {
    const MiB: u64 = 1 << 20;
    const was = (Machine{ .total = 128 << 30, .wired_mb = 120_000, .margin = 1 << 30, .avail = 2 << 30, .gpu_floor = 0 }).pin();
    defer _ = was.pin();
    const floor = bills_machine.wiredLimitFloor(120_000 * MiB, 128 << 30, 1 << 30).?;
    const active: u64 = live_gpu.activeBytes();
    var mimo = model_mod.ModelConfig{ .model_type = "mimo_v2", .expert_streaming = true };
    var glm = model_mod.ModelConfig{ .model_type = "glm5_next", .fp8_block128_trunk = true };
    const other = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    try testing.expect(!mimo.longCtxGated());
    const cases = [_]*const model_mod.ModelConfig{ &mimo, &glm, &other };
    for (cases) |c| try testing.expectEqual(floor -| active, bills.admissionAvailableNow(c));
    mimo.expert_streaming = false;
    try testing.expectEqual(floor -| active, bills.admissionAvailableNow(&mimo));
    // Any declared limit is the ceiling, whatever its size against the RAM.
    bills_machine.wired_limit_mb_override.* = 98_304;
    glm.expert_streaming = false;
    try testing.expectEqual(bills_machine.wiredLimitFloor(98_304 * MiB, 128 << 30, 1 << 30).? -| active, bills.admissionAvailableNow(&glm));
}

test "#110: under a declared wired limit a Flash-Next request on MLX is admitted up to the limit, however little free RAM other apps leave" {
    var cfg = try model_parse.parseConfigFromJson(testing.allocator, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(testing.allocator);
    cfg.pinned_context = 262_144;
    const MiB: u64 = 1 << 20;
    // The reporter's M2 Ultra 64 GB: `iogpu.wired_limit_mb=59392 --wired-margin-gib 4`, 3,501 MB that macOS could still
    // reclaim beside the 42.8 GB pack (1.7.0's reading at margin 2: 1,453 MB available + 2,048).
    const was = (Machine{ .total = 64 << 30, .wired_mb = 59_392, .margin = 4 << 30, .avail = 3_501 * MiB, .gpu_floor = 340 * MiB }).pin();
    defer _ = was.pin();
    const kv4 = trunk.KVQuantConfig.affine(4);
    const active: u64 = live_gpu.activeBytes();
    try testing.expectEqual((55_296 * MiB) -| active, bills.admissionAvailableNow(&cfg));
    // The whole 262,144-token context, a 32,000-token reply in it, as asked at `--kv-quant 4`.
    const bill = bills.prefillAdmissionBill(&cfg, null, 262_144 - 32_000, 32_000, kv4, false, null, .{});
    errdefer std.debug.print("needed {d} MB, available {d} MB\n", .{ bill.needed >> 20, bill.available >> 20 });
    try testing.expect(bill.fits());
}

test "#110: with no declared wired limit a request is bounded by the working set and the RAM macOS can reclaim, as on 1.6.0" {
    var cfg = try model_parse.parseConfigFromJson(testing.allocator, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(testing.allocator);
    cfg.pinned_context = 262_144;
    const free: u64 = 2 << 30;
    const was = (Machine{ .total = null, .wired_mb = 0, .margin = 1 << 30, .avail = free, .gpu_floor = 0 }).pin();
    defer _ = was.pin();
    const active: u64 = live_gpu.activeBytes();
    const footprint = active + live_gpu.cacheBytes();
    try testing.expectEqual(@min(live_gpu.getGpuWorkingSetLimit(), footprint + free) -| active, bills.admissionAvailableNow(&cfg));
}

test "#109: admission under a declared wired limit reads the same room whatever free RAM moves to between requests" {
    var cfg = try model_parse.parseConfigFromJson(testing.allocator, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(testing.allocator);
    cfg.pinned_context = 208_896;
    const MiB: u64 = 1 << 20;
    const kv4 = trunk.KVQuantConfig.affine(4);
    // #109's readings between requests with nothing beside them (4.5, 3.2, 3.1, 2.1 and 1.7 GB free), on #110's
    // declared limit; its prompts of 156k-183k tokens with max_gen 52,769 at KV4, MTP on.
    var room: ?u64 = null;
    for ([_]u64{ 4_608, 3_277, 3_174, 2_150, 1_741 }) |free_mb| {
        const was = (Machine{ .total = 64 << 30, .wired_mb = 59_392, .margin = 4 << 30, .avail = free_mb * MiB, .gpu_floor = 340 * MiB }).pin();
        defer _ = was.pin();
        const available = bills.admissionAvailableNow(&cfg);
        try testing.expectEqual(room orelse available, available);
        room = available;
        for ([_]usize{ 156_000, 183_000 }) |prompt| {
            const bill = bills.prefillAdmissionBill(&cfg, null, prompt, 52_769, kv4, false, null, .{ .mtp_on = true });
            errdefer std.debug.print("free {d} MB: a {d}-token prompt needs {d} MB, available {d} MB\n", .{ free_mb, prompt, bill.needed >> 20, bill.available >> 20 });
            try testing.expect(bill.fits());
        }
    }
}

test "a 64 GB Mac at a declared 59,000 MB serves the 2.75 pack at kv8 to 262,144 with a 124K prompt, and an image at 131,072 and 262,144, whatever free RAM other apps leave" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    var cfg = try model_parse.parseConfigFromJson(testing.allocator, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(testing.allocator);
    cfg.expert_layout = .exl3_k4;
    cfg.gdn_state_f32 = false; // --qwen-gdn 16
    const MiB: u64 = 1 << 20;
    const saved = .{ trunk.Trunk.mtp_head_kv_quant_flag, launch_state.server_config.max_context_size, launch_state.configured_kv_quant, launch_state.configured_mtp, live_gpu.active_bytes_override };
    defer {
        trunk.Trunk.mtp_head_kv_quant_flag = saved[0];
        launch_state.server_config.max_context_size = saved[1];
        launch_state.configured_kv_quant = saved[2];
        launch_state.configured_mtp = saved[3];
        live_gpu.active_bytes_override = saved[4];
    }
    trunk.Trunk.mtp_head_kv_quant_flag = true;
    launch_state.server_config.max_context_size = 0; // no --ctx-size: the model's own
    const kv8 = trunk.KVQuantConfig.affine(8);
    launch_state.configured_kv_quant = kv8;
    launch_state.configured_mtp = true;
    // The booted pack: its resident bytes (trunk, vision tower, MTP head and its rerank copy) and the 1 GiB hot cache.
    live_gpu.active_bytes_override = 49_784_531_962 + (1 << 30);

    const vp = request_media.visionPreprocFromConfig(&cfg);
    const plan = arch_media.planImage(vp, 1536, 1536).?;
    const shot = [_]chat_mod.ImageData{.{ .pixels = &.{}, .width = plan.width, .height = plan.height, .grid_h = plan.grid_h, .grid_w = plan.grid_w }};
    const shot_rows = arch_media.imageRows(&cfg, vp.merge, plan.grid_h, plan.grid_w);

    var first: ?struct { bill: bills.AdmissionBill, image: u64, advertised: u32 } = null;
    // #109's readings (4.5, 3.2, 3.1, 2.1 and 1.7 GB free), the 64 GB user's 5.8 GB, and almost none.
    for ([_]u64{ 5_939, 4_608, 3_277, 3_174, 2_150, 1_741, 256 }) |free_mb| {
        const was = (Machine{ .total = 64 << 30, .wired_mb = 59_000, .margin = 1 << 30, .avail = free_mb * MiB, .gpu_floor = 340 * MiB }).pin();
        defer _ = was.pin();
        cfg.pinned_context = 0;
        const advertised = bills_mlx.getEffectiveContextLength(&cfg);
        const bill = bills.prefillAdmissionBill(&cfg, null, 124_000, 32_000, kv8, false, null, .{ .mtp_on = true });
        const image_bill = request_media.visionEncodeBill(&cfg, &shot, &.{}, shot_rows).bytes;
        errdefer std.debug.print("free {d} MB: advertised {d}; the 124K request needs {d} MB of {d} MB; the image encode needs {d} MB of {d} MB\n", .{ free_mb, advertised, bill.needed >> 20, bill.available >> 20, image_bill >> 20, request_media.visionEncodeAvailable(&cfg) >> 20 });
        try testing.expectEqual(bills.AdmissionVerdict.admit, bills.admissionVerdict(bill));
        try testing.expect(advertised >= 262_144);
        // The first chunk's width, asked with the headroom that admitted the request, on the pack's Cooler load: the
        // reservation's rows are its commit's, so the cache's first growth never steps the width below the admitted one.
        var cooler = cfg;
        cooler.cooler.for_test = true;
        cooler.expert_quant_codebook = .spec1;
        cooler.trunk_quant = null;
        cooler.quant_bits = 0;
        const chunk: u32 = @intCast(bill.chunk);
        const hold: trunk.Hold = .{
            .reserve = @import("../prefill_plan.zig").reservedPrefillTokens(&cooler, 124_000, 32_000, chunk, 0),
            .end = trunk.KVCache.requestEnd(124_000, 32_000, advertised, 0),
        };
        var st_ungrown: mtp_plan.AdaptiveWidthState = .{};
        var st_reserved: mtp_plan.AdaptiveWidthState = .{ .room = .{ .hold = hold } };
        const ungrown = bills_mlx.adaptivePrefillWidth(&cooler, 8, 0, bill.available, chunk, chunk, &st_ungrown);
        const reserved = bills_mlx.adaptivePrefillWidth(&cooler, 8, 0, bill.available, chunk, chunk, &st_reserved);
        errdefer std.debug.print("free {d} MB: admitted at {d} rows, first chunk {d} without the reservation's growth, {d} with it\n", .{ free_mb, chunk, ungrown, reserved });
        try testing.expectEqual(@as(u64, 0), bills_policy.chunkGrowthBytes(&cooler, 8, chunk, 0, .{ .hold = hold }));
        try testing.expectEqual(chunk, reserved);
        try testing.expectEqual(ungrown, reserved);
        // The context is the model's own, so the request is the whole window, as the user's client sent it.
        for ([_]u32{ 131_072, 262_144 }) |context| {
            cfg.pinned_context = context;
            const whole = bills.prefillAdmissionBill(&cfg, null, context - 32_000, 32_000, kv8, false, null, .{ .mtp_on = true });
            try testing.expect(whole.fits());
            try testing.expectEqual(@as(?request_media.MediaFault, null), request_media.towerFitFault(&cfg, &shot, &.{}, shot_rows, request_media.visionEncodeAvailable(&cfg)));
        }
        // The same verdict and the same figures at every reading.
        if (first) |f| {
            try testing.expectEqual(f.bill.needed, bill.needed);
            try testing.expectEqual(f.bill.available, bill.available);
            try testing.expectEqual(f.image, image_bill);
            try testing.expectEqual(f.advertised, advertised);
        } else first = .{ .bill = bill, .image = image_bill, .advertised = advertised };
    }
}

test "DeepSeek streamed under a declared wired limit reads the limit's floor as its headroom, however little free RAM other apps leave (#110)" {
    try test_note.needArchs(&.{"dsv41"});
    const dsv41_config = @import("../dsv41/dsv41_config.zig");
    var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    // A build without DeepSeek (`-Darchs`) has no field of its config to set.
    if (comptime fixtures.archBuilt("dsv41")) cfg.dsv41 = try dsv41_config.parseText(dsv41_config.release_config);
    cfg.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    cfg.max_position_embeddings = 1_048_576;
    cfg.cooler.for_test = true;
    cfg.expert_borrow_bytes = 0;
    const MiB: u64 = 1 << 20;
    // r-65's box, the owner's decision: a 128 GB M5 at iogpu.wired_limit_mb=125000 with the default 1 GiB margin and
    // 3 GB that macOS could still reclaim beside other apps. The declared limit is the user's contract for their room.
    const was = (Machine{ .total = 128 << 30, .wired_mb = 125_000, .margin = 1 << 30, .avail = 3_000 * MiB, .gpu_floor = 0 }).pin();
    defer _ = was.pin();
    const active: u64 = live_gpu.activeBytes() + live_gpu.lentBytes();
    try testing.expectEqual(bills_policy.liveHeadroomFrom(&cfg, 123_976 * MiB, active, 0, live_gpu.engineFree()), bills_policy.headroomNow(&cfg, 0).live);
}

test "a Qwen request commits the cache its admitted width reserves, not the default chunk's" {
    try test_note.needArchs(&.{"qwen4"});
    const cfg = fixtures.qwen4ExpOomConfig();
    const status = @import("../status.zig");
    const avail_was = status.available_mem_override;
    status.available_mem_override = 1 << 40;
    defer status.available_mem_override = avail_was;
    const kv8 = trunk.KVQuantConfig.affine(8);
    // A long prompt reserves its prompt, its reply and one chunk of the width it is admitted at.
    const seq: usize = 40_000;
    const bill = bills.prefillAdmissionBill(&cfg, null, seq, 4096, kv8, false, null, .{});
    try testing.expect(bill.chunk < @import("../settings_resolve.zig").chunk_rung_top);
    const nums = bills.prefillBillNumbersNow(&cfg, seq, 4096, kv8, false, false);
    try testing.expectEqual(bills_mlx.cacheCommitBytes(&cfg, seq, 4096, 8, bill.chunk, false), nums.commit);
}

test "owner ruling: #109 at a declared limit equal to the macOS default and under it: admission reads the same room whatever free RAM moves to" {
    var cfg = try model_parse.parseConfigFromJson(testing.allocator, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(testing.allocator);
    cfg.pinned_context = 208_896;
    const MiB: u64 = 1 << 20;
    // 64 GiB: 75% is 49,152 MiB; 40,000 is a limit lowered to keep room for other apps, as the #110 CHANGELOG advises.
    for ([_]u64{ 49_152, 40_000, 49_153 }) |wired_mb| {
        var room: ?u64 = null;
        for ([_]u64{ 4_608, 1_741 }) |free_mb| {
            const was = (Machine{ .total = 64 << 30, .wired_mb = wired_mb, .margin = 4 << 30, .avail = free_mb * MiB, .gpu_floor = 340 * MiB }).pin();
            defer _ = was.pin();
            const available = bills.admissionAvailableNow(&cfg);
            errdefer std.debug.print("iogpu.wired_limit_mb={d}, free {d} MB: admission reads {d} MB (first reading {?d} MB)\n", .{ wired_mb, free_mb, available >> 20, if (room) |r| r >> 20 else null });
            try testing.expectEqual(room orelse available, available);
            room = available;
        }
    }
}

/// What every load's runtime reads under a declared wired limit (owner ruling, #110): the limit's floor less its active
/// bytes, whatever free RAM other apps leave.
fn readsDeclaredFloor(cfg: *const model_mod.ModelConfig, machine: Machine, floor: u64) !void {
    const was = machine.pin();
    defer _ = was.pin();
    const active: u64 = live_gpu.activeBytes() + live_gpu.lentBytes();
    errdefer std.debug.print("{s} at iogpu.wired_limit_mb={?d}: headroom {d} MB, the floor less active {d} MB\n", .{ cfg.model_type, machine.wired_mb, bills_policy.headroomNow(cfg, 0).live >> 20, (floor -| active) >> 20 });
    try testing.expectEqual(bills_policy.liveHeadroomFrom(cfg, floor, active, 0, live_gpu.engineFree()), bills_policy.headroomNow(cfg, 0).live);
    // The load preflight reads the same Ceiling, whichever engine loads the model.
    try testing.expect(bills_machine.FitReadings.now().preflightAvailable().bytes.? <= floor -| active);
}

test "owner ruling: a declared iogpu.wired_limit_mb is the ceiling of every load, GLM and MiMo resident on MLX and DeepSeek resident included, at any size" {
    try test_note.needArchs(&.{"dsv41"});
    const MiB: u64 = 1 << 20;
    var glm = try model_parse.parseConfigFromJson(testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    defer glm.deinit(testing.allocator);
    const mimo = fixtures.mimoV2FlashBillConfig();
    const dsv41_config = @import("../dsv41/dsv41_config.zig");
    var dsv = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_resident = true };
    if (comptime fixtures.archBuilt("dsv41")) dsv.dsv41 = try dsv41_config.parseText(dsv41_config.release_config);
    dsv.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    dsv.max_position_embeddings = 1_048_576;
    // A 128 GB Mac whose owner lowered the limit under macOS's default 75% (98,304 MiB) to keep room for other apps,
    // 2 GB reclaimable; the default 1 GiB margin.
    const machine: Machine = .{ .total = 128 << 30, .wired_mb = 90_000, .margin = 1 << 30, .avail = 2_000 * MiB, .gpu_floor = 0 };
    for ([_]*const model_mod.ModelConfig{ &glm, &mimo, &dsv }) |cfg| try readsDeclaredFloor(cfg, machine, 88_976 * MiB);
}

// engine-memory-admission "One bills_machine.Ceiling per reading, the same for every load and arch" + "Under a declared
// iogpu.wired_limit_mb the ceiling IS the limit less --wired-margin-gib, however much RAM is free": a load's preflight
// is a reader of that Ceiling, so on a quiet box it reads no more than the floor, whichever engine loads the model.
test "under a declared wired limit every load's preflight reads at most the Ceiling's floor, an MLX load's included" {
    const MiB: u64 = 1 << 20;
    // The working set tracks the sysctl (`[mem] ceiling 26976 MB from iogpu.wired_limit_mb=28000 (working set 28000 MB`):
    // declare the limit this box's Metal reports, 40 GB of RAM free (a quiet box), the default 1 GiB margin.
    const ws = live_gpu.getGpuWorkingSetLimit();
    const was = (Machine{ .total = 64 << 30, .wired_mb = ws / MiB, .margin = 1 << 30, .avail = 40 << 30, .gpu_floor = 0 }).pin();
    defer _ = was.pin();
    const r = bills_machine.FitReadings.now();
    const floor = r.ceiling.floor().?;
    const got = r.preflightAvailable().bytes.?;
    errdefer std.debug.print("preflight: limit {d} MiB, floor {d} MiB, active {d} MiB; preflight {d} MiB\n", .{ ws / MiB, floor / MiB, r.active / MiB, got / MiB });
    try testing.expect(got <= floor);
}

// defaultBudgetLimits' doc: "the residency limit ... and the lower user-wire sysctl, each less what stays unplanned under
// it"; engine-memory-admission: "The ssd budget is admitted against ... a declared iogpu.wired_limit_mb's floor (less the
// unplanned margin) ...; never the raw declared limit". The RAM default's room is the Ceiling's floor at most.
test "a default ssd budget's limits plan against the Ceiling's floor: the GPU floor's margin and a limit past RAM" {
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    const streaming_budget = @import("budget.zig");
    const no_preflight = streaming_budget.NeedPlanner.fromStateless(struct {
        fn needAt(_: u64) ?u64 {
            return null;
        }
    }.needAt);
    const cases = [_]Machine{
        // This box: 28,000 MiB declared, default 1 GiB flag, a 3 GiB GPU floor (other apps' Metal): unplanned 3.5 GiB.
        .{ .total = 32 * GiB, .wired_mb = 28_000, .margin = GiB, .avail = 20 * GiB, .gpu_floor = 3 * GiB },
        // A limit declared past the RAM: the floor clamps at the RAM.
        .{ .total = 32 * GiB, .wired_mb = 40_000, .margin = GiB, .avail = 20 * GiB, .gpu_floor = 0 },
    };
    var bad: usize = 0;
    for (cases) |m| {
        const was = m.pin();
        defer _ = was.pin();
        const c = bills_machine.ceilingNow();
        const floor = c.floor().?;
        const limits = bills_machine.defaultBudgetLimits();
        const d = streaming_budget.ramDefaultBudget(.gb96, 0, 0, limits, no_preflight);
        const by_ceiling = limits.ceiling -| limits.margin;
        if (by_ceiling > floor or d.bytes > floor) {
            bad += 1;
            std.debug.print("budget: limit {d} MiB, RAM {d} MiB, flag margin {d} MiB, unplanned {d} MiB: floor {d} MiB, but the default's limits plan {d} MiB ({s} {d} MiB less margin {d} MiB) and the default is {d} MiB\n", .{ m.wired_mb.?, m.total.? / MiB, c.margin / MiB, c.unplanned / MiB, floor / MiB, by_ceiling / MiB, limits.ceiling_name, limits.ceiling / MiB, limits.margin / MiB, d.bytes / MiB });
        }
    }
    try testing.expectEqual(@as(usize, 0), bad);
}

// The commit's contract ("a margin at or past the declared limit refused at boot by name") and the brief's definition of
// the margin (the max of --wired-margin-gib and the GPU floor + 512 MB, `wiredUnplannedBytes`): a Ceiling whose floor is
// 0 is one the launch refuses, and one the launch admits has a floor above 0.
test "a Ceiling the unplanned margin leaves no floor is refused at boot, whatever made the margin" {
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    const cases = [_]Machine{
        // The flag alone past the limit: refused (the commit's case).
        .{ .total = 32 * GiB, .wired_mb = 28_000, .margin = 28 * GiB, .avail = 20 * GiB, .gpu_floor = 0 },
        // A lowered limit (any value declares, owner ruling) under the GPU floor + 512 MB, the flag at its default.
        .{ .total = 32 * GiB, .wired_mb = 2_048, .margin = GiB, .avail = 20 * GiB, .gpu_floor = 1_600 * MiB },
        // A limit declared past the RAM, the flag at the RAM: under the limit, past what the floor clamps to.
        .{ .total = 32 * GiB, .wired_mb = 40_000, .margin = 32 * GiB, .avail = 20 * GiB, .gpu_floor = 0 },
    };
    var bad: usize = 0;
    for (cases) |m| {
        const was = m.pin();
        defer _ = was.pin();
        const c = bills_machine.ceilingNow();
        var buf: [bills_machine.WIRED_MARGIN_REFUSAL_MAX]u8 = undefined;
        // As main.zig and `sushi kld` call it.
        const refused = bills_machine.wiredMarginRefusal(&buf, c) != null;
        const runtime = c.runtime(0, 20 * GiB);
        if ((c.floor().? == 0) != refused) {
            bad += 1;
            std.debug.print("boot: limit {d} MiB, RAM {d} MiB, flag {d} MiB, unplanned {d} MiB: floor {d} MiB, runtime ceiling {d} MiB, refused at boot: {}\n", .{ m.wired_mb.?, m.total.? / MiB, c.margin / MiB, c.unplanned / MiB, c.floor().? / MiB, runtime / MiB, refused });
        }
    }
    try testing.expectEqual(@as(usize, 0), bad);
}

// h20-1: one FitReadings reading takes one margin, its floor and its unplanned term on the same value, while a write of
// the margin races it.
test "a margin written while a load reads takes one margin per reading" {
    const t = std.testing;
    // The saved margin moves under no launch flag.
    const was = (Machine{ .total = 128 << 30, .wired_mb = 120_000, .margin = null, .avail = 20 << 30, .gpu_floor = 0 }).pin();
    defer _ = was.pin();
    defer launch_state.setWiredMarginFile(null);
    var stop = std.atomic.Value(bool).init(false);
    const Saver = struct {
        fn run(s: *std.atomic.Value(bool)) void {
            var g: u32 = 1;
            while (!s.load(.monotonic)) {
                launch_state.setWiredMarginFile(g);
                g = if (g == 1) 16 else 1;
            }
        }
    };
    const th = try std.Thread.spawn(.{}, Saver.run, .{&stop});
    var torn: usize = 0;
    var i: usize = 0;
    while (i < 200_000) : (i += 1) {
        const r = bills_machine.FitReadings.now();
        const c = r.ceiling;
        if (c.unplanned != bills_machine.wiredUnplannedBytes(c.margin, c.gpu_floor) or c.floor().? != bills_machine.wiredLimitFloor(c.declared, c.total_ram, bills_machine.wiredUnplannedBytes(c.margin, c.gpu_floor)).?) torn += 1;
    }
    stop.store(true, .monotonic);
    th.join();
    try t.expectEqual(@as(usize, 0), torn);
}

// The same reader beside a model already loaded (pure readings, as the bills tests build them): a 128 GB Mac at
// iogpu.wired_limit_mb=120000, 60 GiB of a first model active, 60 GiB of RAM free. The declared ceiling leaves the second
// load its floor less the active buffers (engine-memory-admission's owner rule: "the lesser of the limit's floor, less
// --wired-margin-gib or the GPU floor and the resident buffers, and the free RAM").
test "beside a loaded model an MLX load's preflight reads at most the declared floor less the active buffers" {
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    const limit: u64 = 120_000 * MiB;
    const floor = bills_machine.wiredLimitFloor(limit, 128 * GiB, GiB).?;
    const r = bills_machine.FitReadings{ .ceiling = .{ .declared = limit, .working_set = limit, .total_ram = 128 * GiB, .margin = GiB, .unplanned = GiB }, .active = 60 * GiB, .free = 60 * GiB };
    const got = r.preflightAvailable().bytes.?;
    errdefer std.debug.print("beside: floor {d} MiB less active {d} MiB = {d} MiB; preflight {d} MiB\n", .{ floor / MiB, r.active / MiB, (floor - r.active) / MiB, got / MiB });
    try testing.expect(got <= floor - r.active);
}

// The growth a request commits covers the cache the engine reserves at the width it runs at, which the scheduler re-asks
// after the eviction pass. Readings: no declared limit, a 64 GB Mac; admission reads `before` free, the eviction pass
// returns 8 GiB of hot cache and the re-ask reads that much more.
test "a Qwen request's growth commit covers the cache it reserves at the width the post-eviction re-ask runs it at" {
    try test_note.needArchs(&.{"qwen4"});
    const cfg = fixtures.qwen4ExpOomConfig();
    const MiB: u64 = 1 << 20;
    const saved_static = bills_machine.static_ceiling_override.*;
    defer bills_machine.static_ceiling_override.* = saved_static;
    bills_machine.static_ceiling_override.* = 48 << 30;
    const kv8 = trunk.KVQuantConfig.affine(8);
    const seq: usize = 40_000;
    var widened: usize = 0;
    var bad: usize = 0;
    var before: u64 = 2 << 30;
    while (before <= 24 << 30) : (before += 1 << 30) {
        const at_admit = (Machine{ .total = 64 << 30, .wired_mb = 0, .margin = 1 << 30, .avail = before, .gpu_floor = 0 }).pin();
        const nums = bills.prefillBillNumbersNow(&cfg, seq, 4096, kv8, false, false);
        const admitted = bills.requestPrefillChunkNow(&cfg, seq, 4096, kv8, false, 0, 0, false, false);
        _ = at_admit.pin();
        const after_pin = (Machine{ .total = 64 << 30, .wired_mb = 0, .margin = 1 << 30, .avail = before + (8 << 30), .gpu_floor = 0 }).pin();
        const reasked = bills.requestPrefillChunkNow(&cfg, seq, 4096, kv8, false, 0, 0, false, false);
        _ = after_pin.pin();
        if (reasked <= admitted) continue;
        widened += 1;
        const reserved = bills_mlx.cacheCommitBytes(&cfg, seq, 4096, 8, reasked, false);
        const commit = slot_admission.growthCommitAt(&cfg, seq, 4096, 8, nums.commit, slot_admission.postEvictionPrefillChunk(admitted, reasked), .{});
        if (commit < reserved) {
            bad += 1;
            std.debug.print("{d} MiB free at admission: commit {d} MiB at width {d}; the re-ask after 8 GiB evicted runs {d} rows and reserves {d} MiB (+{d} MiB uncommitted)\n", .{ before / MiB, commit / MiB, admitted, reasked, reserved / MiB, (reserved - commit) / MiB });
        }
    }
    errdefer std.debug.print("{d} readings widened, {d} under-committed\n", .{ widened, bad });
    try testing.expect(widened > 0);
    try testing.expectEqual(@as(usize, 0), bad);
}

test "static and default ceilings both default wired margin to 0 GiB (auto: 512 MiB slack) unless overridden across budgetFor, FitReadings, and defaultBudgetLimits" {
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    const static_bill = @import("static_bill.zig");
    const was = (Machine{ .total = 128 * GiB, .wired_mb = 123_000, .margin = null, .avail = 100 * GiB, .gpu_floor = 0 }).pin();
    defer _ = was.pin();
    launch_state.setWiredMarginFile(null);

    const before = static_bill.Before.now();
    const st_default = bills_machine.FitReadings.nowFor(true);
    const dyn_default = bills_machine.FitReadings.nowFor(false);
    try testing.expectEqual(@as(u64, 0), st_default.ceiling.margin);
    try testing.expectEqual(@as(u64, 0), dyn_default.ceiling.margin);
    try testing.expectEqual(st_default.ceiling.planning(), dyn_default.ceiling.planning());

    const st_limits = bills_machine.defaultBudgetLimitsFor(true);
    const dyn_limits = bills_machine.defaultBudgetLimitsFor(false);
    try testing.expectEqual(@as(u64, 512 * MiB), st_limits.margin);
    try testing.expectEqual(@as(u64, 512 * MiB), dyn_limits.margin);

    const budget_default = static_bill.budgetFor(before);
    const was_one = (Machine{ .total = 128 * GiB, .wired_mb = 123_000, .margin = GiB, .avail = 100 * GiB, .gpu_floor = 0 }).pin();
    defer _ = was_one.pin();
    const budget_one_gib = static_bill.budgetFor(before);
    try testing.expectEqual(@as(u64, 512 * MiB), budget_default - budget_one_gib);

    const was_two = (Machine{ .total = 128 * GiB, .wired_mb = 123_000, .margin = null, .avail = 100 * GiB, .gpu_floor = 0 }).pin();
    defer _ = was_two.pin();
    launch_state.setWiredMarginFile(2);
    defer launch_state.setWiredMarginFile(null);
    try testing.expectEqual(budget_one_gib - GiB, static_bill.budgetFor(before));
}

test "a served load whose memory sizes its prefill width below a given min refuses by name, before it serves" {
    const t = std.testing;
    const settings_resolve = @import("../settings_resolve.zig");
    const gpu_mem = @import("../gpu_mem.zig");
    const saved_launch = settings_resolve.launch;
    defer settings_resolve.launch = saved_launch;
    var cfg = fixtures.qwen4RequestTestConfig();
    settings_resolve.launch = .{ .prefill_chunk_min = 8192 };
    // The arch runs 8192 rows at a short prompt, so the bounds accept the min.
    const b = bills_ledger.chunkBoundsOf(&cfg);
    try t.expectEqual(@as(u32, 8192), b.min);
    // A small box: a declared 2048 MB ceiling less the 1 GiB margin, with 900 MB already held. Every live reading is
    // a seam, so the host tier never reads the GPU.
    const wired_was = bills_machine.wired_limit_mb_override.*;
    const active_was = gpu_mem.active_bytes_override;
    const cache_was = gpu_mem.cache_bytes_override;
    const static_was = bills_machine.static_ceiling_override.*;
    const margin_was = launch_state.wired_margin_flag_bytes;
    defer {
        bills_machine.wired_limit_mb_override.* = wired_was;
        gpu_mem.active_bytes_override = active_was;
        gpu_mem.cache_bytes_override = cache_was;
        bills_machine.static_ceiling_override.* = static_was;
        launch_state.wired_margin_flag_bytes = margin_was;
    }
    bills_machine.wired_limit_mb_override.* = 2048;
    gpu_mem.active_bytes_override = 900 << 20;
    gpu_mem.cache_bytes_override = 0;
    bills_machine.static_ceiling_override.* = 4 << 30;
    launch_state.wired_margin_flag_bytes = 1 << 30;
    const sized = bills_mlx.sizerPrefillChunkNow(&cfg);
    try t.expect(sized < b.min);
    // The refusal the load must give exists and names the min and the width that fits...
    const pick = bills_ledger.loadChunkWithin(b, sized);
    switch (pick) {
        .refused => |r| try t.expectEqual(b.min, r.min),
        .chunk => return error.TestUnexpectedResult,
    }
    bills.refuseLoadChunkBelowMin(&cfg) catch |e| {
        try t.expectEqual(error.PrefillChunkDoesNotFit, e);
        return;
    };
    return error.TestExpectedRefusal;
}

test "static bill: LoadedModel.deinit closes static_ledger and clears unseen_total without leaking" {
    const a = testing.allocator;
    const ledger = @import("ledger.zig");
    const model_registry = @import("../model_registry.zig");
    const ModelConfig = @import("../model.zig").ModelConfig;
    const before_unseen = ledger.unseenBeside(null);
    var lm = try a.create(model_registry.LoadedModel);
    lm.* = .{
        .allocator = a,
        .id = try a.dupe(u8, "test-leak"),
        .path = try a.dupe(u8, "/tmp/test-leak"),
        .bytes_on_disk = null,
        .arch_hint = .{},
        .config = try a.create(ModelConfig),
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = .init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    lm.config.?.* = .{};
    const l = try std.heap.c_allocator.create(ledger.Ledger);
    l.* = .{};
    l.setBudget(4 << 30);
    l.holdWhole(1 << 30);
    lm.config.?.static_ledger = l;
    try testing.expectEqual(before_unseen + (3 << 30), ledger.unseenBeside(null));
    lm.deinit();
    a.destroy(lm);
    try testing.expectEqual(before_unseen, ledger.unseenBeside(null));
}

test "static bill: HotPrefixCache RAM entries are billed as parked and evicted on release_parked while keeping checked-out entries" {
    const a = testing.allocator;
    const ledger = @import("ledger.zig");
    const static_bill = @import("static_bill.zig");
    const model_registry = @import("../model_registry.zig");
    const scheduler_mod = @import("../scheduler.zig");
    const pc = @import("../prefix_cache.zig");
    const ModelConfig = @import("../model.zig").ModelConfig;

    var cfg: ModelConfig = .{};
    var l: ledger.Ledger = .{};
    defer l.letGo();
    const budget: u64 = 100 << 20;
    l.setBudget(budget);
    l.terms = .{ .per_token = 1 << 20, .fixed = 0 };
    try l.reserve(.weights, 40 << 20, null);
    cfg.static_ledger = &l;

    var hc = pc.HotPrefixCache.initWithMem(a, 4, 0);
    errdefer hc.deinit();
    const tok1 = try a.dupe(u32, &.{ 1, 2, 3 });
    try hc.entries.append(a, .{
        .tokens = tok1,
        .has_tools = false,
        .snapshot = .{ .entries = &.{}, .step = 3, .allocator = a, .config = .dense },
        .last_used = 1,
        .quant_config = .dense,
        .kv_bytes = 35 << 20,
    });
    const tok2 = try a.dupe(u32, &.{ 4, 5, 6 });
    try hc.entries.append(a, .{
        .tokens = tok2,
        .has_tools = false,
        .snapshot = .{ .entries = &.{}, .step = 3, .allocator = a, .config = .dense },
        .last_used = 2,
        .quant_config = .dense,
        .kv_bytes = 15 << 20,
        .checkout = .{ .slot = 1, .kind = .whole },
    });
    hc.current_kv_bytes = 50 << 20;

    var lm: model_registry.LoadedModel = .{
        .allocator = a,
        .id = "qwen4-test",
        .path = "/tmp/qwen4-test",
        .bytes_on_disk = null,
        .arch_hint = .{},
        .config = &cfg,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = hc,
        .refcount = .init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    defer {
        lm.prefix_cache.?.deinit();
        lm.prefix_cache = null;
    }

    // Request ends: ledger must bill the 35 MiB non-checked-out RAM entry on `.parked` (ignoring the checked-out 15 MiB entry).
    try l.reserve(.state, 10 << 20, null);
    var slot = scheduler_mod.Slot.initForTest(testing.io, a, &lm);
    slot.ledger = .{ .reach = 10 << 20 };
    static_bill.requestEnded(&slot);
    try testing.expectEqual(@as(u64, 0), l.of(.state));
    try testing.expectEqual(@as(u64, 35 << 20), l.of(.parked));

    // Next request needs 40 MiB (committed 75 MiB + 40 MiB > 100 MiB budget, but fits once 35 MiB parked is released).
    // Note: checked-out entry must NOT be evicted!
    var slot2 = scheduler_mod.Slot.initForTest(testing.io, a, &lm);
    var prompt40: [32]u32 = @splat(1);
    slot2.full_prompt = &prompt40;
    slot2.max_tokens = 8;
    try static_bill.admit(&slot2);
    defer static_bill.requestEnded(&slot2);
    try testing.expectEqual(@as(u64, 0), l.of(.parked));
    try testing.expectEqual(@as(usize, 1), lm.prefix_cache.?.entries.items.len);
    try testing.expect(lm.prefix_cache.?.entries.items[0].checkout != null);
}

test "static bill: the SSD tier's held points are the load's host line, never `.parked`, so a request that fits beside a running one is admitted with them in RAM" {
    const a = testing.allocator;
    const ledger = @import("ledger.zig");
    const static_bill = @import("static_bill.zig");
    const model_registry = @import("../model_registry.zig");
    const scheduler_mod = @import("../scheduler.zig");
    const forward_refusal = @import("../forward_refusal.zig");
    const kv_disk_cache = @import("../kv_disk_cache.zig");
    const pc = @import("../prefix_cache.zig");
    const ModelConfig = @import("../model.zig").ModelConfig;

    var cfg: ModelConfig = .{};
    var l: ledger.Ledger = .{};
    defer l.letGo();
    l.setBudget(125 << 20);
    l.terms = .{ .per_token = 1 << 20, .fixed = 0 };
    try l.reserve(.weights, 40 << 20, null);
    try l.reserve(.host, 25 << 20, null);
    cfg.static_ledger = &l;

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

    var hc = pc.HotPrefixCache.initWithMem(a, 4, 0);
    var hc_owned = true;
    errdefer if (hc_owned) hc.deinit();
    hc.disk = try kv_disk_cache.DiskTier.init(a, testing.io, base, "bill-held-host-test", 128 << 20, 512);
    hc.disk.?.held_bytes = 25 << 20;

    hc_owned = false;
    var lm: model_registry.LoadedModel = .{
        .allocator = a,
        .id = "qwen4-test",
        .path = "/tmp/qwen4-test",
        .bytes_on_disk = null,
        .arch_hint = .{},
        .config = &cfg,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = hc,
        .refcount = .init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    defer {
        lm.prefix_cache.?.deinit();
        lm.prefix_cache = null;
    }

    // 40 MiB `.weights` + 25 MiB `.host` (modeling `bills.heldPointsBill`, wired on live loads in
    // `cooler_held_restore_test`) + 10 MiB running `.state` = 75 MiB of 125 MiB. The tier's 25 MiB of held points
    // add nothing to `.parked`, so a 40 MiB request fits (115 <= 125; double-billing on `.parked` would reach 140).
    try l.reserve(.state, 10 << 20, null);
    static_bill.syncParked(&lm);
    try testing.expectEqual(@as(u64, 25 << 20), l.of(.host));
    try testing.expectEqual(@as(u64, 0), l.of(.parked));

    var slot2 = scheduler_mod.Slot.initForTest(testing.io, a, &lm);
    var prompt40: [32]u32 = @splat(1);
    slot2.full_prompt = &prompt40;
    slot2.max_tokens = 8;
    _ = forward_refusal.take();
    defer _ = forward_refusal.take();
    try static_bill.admit(&slot2);
    defer static_bill.requestEnded(&slot2);
    try testing.expect(forward_refusal.take() == null);
    try testing.expectEqual(@as(u64, 25 << 20), l.of(.host));
    try testing.expectEqual(@as(u64, 0), l.of(.parked));
    try testing.expectEqual(@as(u64, 50 << 20), l.of(.state));
    try testing.expectEqual(@as(u64, 25 << 20), lm.prefix_cache.?.disk.?.held_bytes);
}

test "static bill: admitProtecting spares live-protected HotPrefixCache entry and returns must_wait" {
    const a = testing.allocator;
    const ledger = @import("ledger.zig");
    const static_bill = @import("static_bill.zig");
    const model_registry = @import("../model_registry.zig");
    const scheduler_mod = @import("../scheduler.zig");
    const forward_refusal = @import("../forward_refusal.zig");
    const pc = @import("../prefix_cache.zig");
    const ModelConfig = @import("../model.zig").ModelConfig;

    var cfg: ModelConfig = .{};
    var l: ledger.Ledger = .{};
    defer l.letGo();
    l.setBudget(100 << 20);
    l.terms = .{ .per_token = 1 << 20, .fixed = 0 };
    try l.reserve(.weights, 40 << 20, null);
    cfg.static_ledger = &l;

    var hc = pc.HotPrefixCache.initWithMem(a, 4, 0);
    var hc_owned = true;
    errdefer if (hc_owned) hc.deinit();
    try hc.entries.append(a, .{
        .id = 1,
        .tokens = try a.dupe(u32, &.{ 1, 2, 3 }),
        .has_tools = false,
        .snapshot = .{ .entries = &.{}, .step = 3, .allocator = a, .config = .dense },
        .last_used = 1,
        .quant_config = .dense,
        .kv_bytes = 10 << 20,
    });
    try hc.entries.append(a, .{
        .id = 2,
        .tokens = try a.dupe(u32, &.{ 4, 5, 6 }),
        .has_tools = false,
        .snapshot = .{ .entries = &.{}, .step = 3, .allocator = a, .config = .dense },
        .last_used = 2,
        .quant_config = .dense,
        .kv_bytes = 25 << 20,
    });
    hc.current_kv_bytes = 35 << 20;
    hc_owned = false;

    var lm: model_registry.LoadedModel = .{
        .allocator = a,
        .id = "qwen4-test",
        .path = "/tmp/qwen4-test",
        .bytes_on_disk = null,
        .arch_hint = .{},
        .config = &cfg,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = hc,
        .refcount = .init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    defer {
        lm.prefix_cache.?.deinit();
        lm.prefix_cache = null;
    }

    // Slot 1 is running with .state=10 MiB and restored entry id=2 (25 MiB, checkout=null).
    try l.reserve(.state, 10 << 20, null);
    static_bill.syncParked(&lm);
    try testing.expectEqual(@as(u64, 35 << 20), l.of(.parked));

    var slot2 = scheduler_mod.Slot.initForTest(testing.io, a, &lm);
    var prompt40: [32]u32 = @splat(9);
    slot2.full_prompt = &prompt40;
    slot2.max_tokens = 8;
    _ = forward_refusal.take();
    try expectError(error.PrefillDoesNotFit, static_bill.admitProtecting(&slot2, &.{2}));
    const why = forward_refusal.take() orelse return error.ExpectedRefusalText;
    try testing.expect(std.mem.indexOf(u8, why.text(), "Retry once the running request ends") != null);
    try testing.expectEqual(@as(usize, 1), lm.prefix_cache.?.entries.items.len);
    try testing.expectEqual(@as(u64, 2), lm.prefix_cache.?.entries.items[0].id);
    try testing.expectEqual(@as(u64, 25 << 20), l.of(.parked));
}

test "static bill: #109 admits in-budget requests when free RAM is below the reservation (including 0) and still refuses over-budget requests" {
    const a = testing.allocator;
    const ledger = @import("ledger.zig");
    const static_bill = @import("static_bill.zig");
    const model_registry = @import("../model_registry.zig");
    const scheduler_mod = @import("../scheduler.zig");
    const forward_refusal = @import("../forward_refusal.zig");
    const pc = @import("../prefix_cache.zig");
    const status = @import("../status.zig");
    const ModelConfig = @import("../model.zig").ModelConfig;

    const MiB: u64 = 1 << 20;
    const avail_was = status.available_mem_override;
    defer status.available_mem_override = avail_was;
    _ = forward_refusal.take();
    defer _ = forward_refusal.take();

    var cfg: ModelConfig = .{};
    var l: ledger.Ledger = .{};
    defer l.letGo();
    // Mirror #109 on a 64 GB Mac: budget 60,000 MiB, model weights 45,000 MiB (15,000 MiB room),
    // request needing 9,846 MiB while instantaneous free RAM reads 8,379 MiB or 0.
    l.setBudget(60_000 * MiB);
    l.terms = .{ .per_token = 1 * MiB, .fixed = 0 };
    try l.reserve(.weights, 45_000 * MiB, null);
    cfg.static_ledger = &l;

    const hc = pc.HotPrefixCache.initWithMem(a, 4, 0);
    var lm: model_registry.LoadedModel = .{
        .allocator = a,
        .id = "qwen4-test",
        .path = "/tmp/qwen4-test",
        .bytes_on_disk = null,
        .arch_hint = .{},
        .config = &cfg,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = hc,
        .refcount = .init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    defer {
        lm.prefix_cache.?.deinit();
        lm.prefix_cache = null;
    }

    var prompt64: [64]u32 = @splat(1);

    // 1. In-budget direct admit with free RAM below reservation (8,379 MiB < 9,846 MiB) and at 0 MiB.
    for ([_]u64{ 8_379 * MiB, 0 }) |free_ram| {
        status.available_mem_override = free_ram;
        var slot = scheduler_mod.Slot.initForTest(testing.io, a, &lm);
        slot.full_prompt = &prompt64;
        slot.max_tokens = 9_782; // reach = 64 + 9_782 = 9_846 -> 9_846 MiB
        try static_bill.admit(&slot);
        try testing.expect(slot.ledger != null);
        try testing.expectEqual(@as(u64, 9_846 * MiB), slot.ledger.?.total());
        try testing.expectEqual(@as(u64, 9_846 * MiB), l.of(.state));
        try testing.expect(forward_refusal.take() == null);
        static_bill.requestEnded(&slot);
        try testing.expect(slot.ledger == null);
        try testing.expectEqual(@as(u64, 0), l.of(.state));
    }

    // 2. In-budget admitProtecting after releasing parked state, with free RAM = 0.
    try lm.prefix_cache.?.entries.append(a, .{
        .id = 10,
        .tokens = try a.dupe(u32, &.{ 1, 2, 3 }),
        .has_tools = false,
        .snapshot = .{ .entries = &.{}, .step = 3, .allocator = a, .config = .dense },
        .last_used = 1,
        .quant_config = .dense,
        .kv_bytes = 8_000 * MiB,
    });
    lm.prefix_cache.?.current_kv_bytes = 8_000 * MiB;
    status.available_mem_override = 0;
    {
        var slot = scheduler_mod.Slot.initForTest(testing.io, a, &lm);
        slot.full_prompt = &prompt64;
        slot.max_tokens = 9_782;
        try static_bill.admitProtecting(&slot, &.{});
        defer static_bill.requestEnded(&slot);
        try testing.expect(slot.ledger != null);
        try testing.expectEqual(@as(u64, 9_846 * MiB), slot.ledger.?.total());
        try testing.expectEqual(@as(u64, 0), l.of(.parked));
        try testing.expectEqual(@as(u64, 9_846 * MiB), l.of(.state));
        try testing.expect(forward_refusal.take() == null);
    }

    // 3. Over-budget request (45,000 + 15,001 > 60,000) is STILL refused even with ample free RAM
    //    and even with parked state that cannot cover the shortfall.
    try lm.prefix_cache.?.entries.append(a, .{
        .id = 11,
        .tokens = try a.dupe(u32, &.{ 4, 5, 6 }),
        .has_tools = false,
        .snapshot = .{ .entries = &.{}, .step = 3, .allocator = a, .config = .dense },
        .last_used = 2,
        .quant_config = .dense,
        .kv_bytes = 5_000 * MiB,
    });
    lm.prefix_cache.?.current_kv_bytes = 5_000 * MiB;
    status.available_mem_override = 1 << 40;
    {
        var slot = scheduler_mod.Slot.initForTest(testing.io, a, &lm);
        slot.full_prompt = &prompt64;
        slot.max_tokens = 14_937; // reach = 64 + 14_937 = 15_001 -> 15_001 MiB > 15_000 MiB room
        try expectError(error.PrefillDoesNotFit, static_bill.admitProtecting(&slot, &.{}));
        try testing.expect(slot.ledger == null);
        try testing.expectEqual(@as(u64, 0), l.of(.state));
        const why = forward_refusal.take() orelse return error.ExpectedRefusalText;
        try testing.expect(std.mem.indexOf(u8, why.text(), "does not fit in this model's memory budget") != null);
    }
}

test "static bill: DSV4.1 admit + requestEnded keeps committed <= budget across 32 hot-cache commits with zero false alarms and still alarms on unbilled drift" {
    const a = testing.allocator;
    const ledger = @import("ledger.zig");
    const static_bill = @import("static_bill.zig");
    const model_registry = @import("../model_registry.zig");
    const scheduler_mod = @import("../scheduler.zig");
    const forward_refusal = @import("../forward_refusal.zig");
    const pc = @import("../prefix_cache.zig");
    const dsv41_bill = @import("../dsv41/dsv41_bill.zig");
    const dsv41_config = @import("../dsv41/dsv41_config.zig");
    const control_plane = @import("../scheduler/control_plane.zig");
    const server_state = @import("../server_state.zig");
    const ModelConfig = model_mod.ModelConfig;
    const MiB: u64 = 1 << 20;

    const saved_cp_max = server_state.ssm_checkpoint_max;
    const saved_cp_stride = server_state.ssm_checkpoint_stride;
    const saved_wt = pc.disk_write_through_override;
    const saved_alarms = static_bill.over_park_alarms_for_test;
    defer {
        server_state.ssm_checkpoint_max = saved_cp_max;
        server_state.ssm_checkpoint_stride = saved_cp_stride;
        pc.disk_write_through_override = saved_wt;
        static_bill.over_park_alarms_for_test = saved_alarms;
        _ = forward_refusal.take();
    }
    server_state.ssm_checkpoint_stride = 4096;
    pc.disk_write_through_override = false;

    const Scenario = struct { disk_on: bool, cp_max: u32 };
    const scenarios = [_]Scenario{
        .{ .disk_on = true, .cp_max = 0 },
        .{ .disk_on = true, .cp_max = 16 },
        .{ .disk_on = false, .cp_max = 0 },
        .{ .disk_on = false, .cp_max = 16 },
    };

    const lengths = [_]usize{ 1_024, 32_768, 136_000, 302_000 };
    var prompt_storage = try a.alloc(u32, 302_000);
    defer a.free(prompt_storage);
    for (prompt_storage, 0..) |*tok, i| tok.* = @intCast((i % 65_531) + 1);

    for (scenarios) |sc| {
        server_state.ssm_checkpoint_max = sc.cp_max;
        var cfg = ModelConfig{
            .model_type = "deepseek_v41",
            .expert_streaming = true,
            .stream_mtp_head = true,
            .max_concurrent = 8,
        };
        cfg.dsv41 = try dsv41_config.parseText(dsv41_config.release_config);
        cfg.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
        cfg.max_position_embeddings = 1_048_576;
        @import("../cooler_side.zig").forTest(&cfg, true);
        defer @import("../cooler_side.zig").forTest(&cfg, false);
        cfg.prefix_cache.plan.ram = .{ .enabled = true, .bytes = 16 << 30, .source = .flag };
        cfg.prefix_cache.plan.disk = if (sc.disk_on)
            .{ .mode = .cap, .bytes = 20 << 30, .source = .flag }
        else
            .{ .mode = .off, .bytes = 0, .source = .flag };
        cfg.prefix_cache.stamped = true;

        const c = &cfg.dsv41.?;
        const terms = dsv41_bill.ledgerTerms(&cfg, 16, 2048).?;
        const kept_cps = dsv41_bill.hotEntryCheckpointsKept(&cfg, 2048);
        try testing.expectEqual(@as(u64, 4), kept_cps);

        var l: ledger.Ledger = .{};
        defer l.letGo();
        l.terms = terms;
        const model_bill_bytes: u64 = 100 << 30;
        // Tight budget: fits 4 max-length requests beside the model bill, so 32 commits force admission-time eviction
        // while keeping sibling requests live.
        const budget: u64 = model_bill_bytes + 4 * terms.at(302_000);
        l.setBudget(budget);
        try l.reserve(.weights, model_bill_bytes, null);
        cfg.static_ledger = &l;
        defer cfg.static_ledger = null;

        const max_entries = control_plane.hotCacheMaxEntries(16 << 30, cfg.max_concurrent);
        try testing.expectEqual(@as(u32, 32), max_entries);
        var lm: model_registry.LoadedModel = .{
            .allocator = a,
            .id = "dsv41-ledger-test",
            .path = "/tmp/dsv41-ledger-test",
            .bytes_on_disk = null,
            .arch_hint = .{},
            .config = &cfg,
            .weights = null,
            .handle = null,
            .tokenizer = null,
            .chat_config = null,
            .vision_encoder = null,
            .drafter_path = "",
            .drafter_block_size = 0,
            .prefix_cache = pc.HotPrefixCache.initWithMem(a, max_entries, 16 << 30),
            .refcount = .init(0),
            .last_used_ns = 0,
            .bytes_resident = 0,
            .state = .ready,
            .error_name = null,
        };
        defer {
            lm.prefix_cache.?.deinit();
            lm.prefix_cache = null;
        }

        static_bill.over_park_alarms_for_test = 0;

        // Keep one concurrent sibling live throughout the 32-commit wave to verify `replaceLine` never overflows `budget`.
        var sibling = scheduler_mod.Slot.initForTest(testing.io, a, &lm);
        sibling.full_prompt = prompt_storage[0..136_000];
        sibling.max_tokens = 2_048;
        try static_bill.admit(&sibling);
        try testing.expect(l.committed() <= l.budget());

        for (0..32) |i| {
            const p_len = lengths[i % lengths.len];
            var slot = scheduler_mod.Slot.initForTest(testing.io, a, &lm);
            slot.full_prompt = prompt_storage[0..p_len];
            slot.max_tokens = 2_048;
            slot.completion_tokens = 512;
            try static_bill.admit(&slot);
            try testing.expect(l.committed() <= l.budget());

            // Model the full combined parked delta of a DSV4.1 RAM commit: 1 parked seat + `kept_cps` (4) full-state
            // checkpoints at `tokens = p_len + completion_tokens`.
            const tokens: u64 = p_len + slot.completion_tokens;
            const one_state = c.stateFixedBytes(cfg.drafterOn()) + tokens * c.stateBytesPerToken();
            const parked_delta = (1 + kept_cps) * one_state;
            const hc = &lm.prefix_cache.?;
            const entry_tokens = try a.dupe(u32, &.{ @intCast(i + 1), @intCast(p_len) });
            try hc.entries.append(a, .{
                .id = i + 1,
                .tokens = entry_tokens,
                .has_tools = false,
                .snapshot = .{ .entries = &.{}, .step = 2, .allocator = a, .config = .dense },
                .last_used = i + 1,
                .quant_config = .dense,
                .kv_bytes = parked_delta,
            });
            hc.current_kv_bytes += parked_delta;

            static_bill.requestEnded(&slot);
            try testing.expect(l.committed() <= l.budget());
            try testing.expectEqual(@as(u64, 0), static_bill.over_park_alarms_for_test);
        }

        static_bill.requestEnded(&sibling);
        try testing.expect(l.committed() <= l.budget());
        try testing.expectEqual(@as(u64, 0), static_bill.over_park_alarms_for_test);
    }

    // Real drift alarm: genuinely unbilled parked bytes past `r.state() + was` MUST still trip the alarm.
    server_state.ssm_checkpoint_max = 16;
    var drift_cfg = ModelConfig{
        .model_type = "deepseek_v41",
        .expert_streaming = true,
        .stream_mtp_head = true,
        .max_concurrent = 8,
    };
    drift_cfg.dsv41 = try dsv41_config.parseText(dsv41_config.release_config);
    drift_cfg.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    drift_cfg.max_position_embeddings = 1_048_576;
    @import("../cooler_side.zig").forTest(&drift_cfg, true);
    defer @import("../cooler_side.zig").forTest(&drift_cfg, false);
    drift_cfg.prefix_cache.plan.ram = .{ .enabled = true, .bytes = 16 << 30, .source = .flag };
    drift_cfg.prefix_cache.stamped = true;

    var drift_l: ledger.Ledger = .{};
    defer drift_l.letGo();
    drift_l.terms = dsv41_bill.ledgerTerms(&drift_cfg, 16, 2048).?;
    drift_l.setBudget(120 << 30);
    try drift_l.reserve(.weights, 100 << 30, null);
    drift_cfg.static_ledger = &drift_l;
    defer drift_cfg.static_ledger = null;

    var drift_lm: model_registry.LoadedModel = .{
        .allocator = a,
        .id = "dsv41-drift-test",
        .path = "/tmp/dsv41-drift-test",
        .bytes_on_disk = null,
        .arch_hint = .{},
        .config = &drift_cfg,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = pc.HotPrefixCache.initWithMem(a, 32, 16 << 30),
        .refcount = .init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    defer {
        drift_lm.prefix_cache.?.deinit();
        drift_lm.prefix_cache = null;
    }

    static_bill.over_park_alarms_for_test = 0;
    var bad_slot = scheduler_mod.Slot.initForTest(testing.io, a, &drift_lm);
    bad_slot.full_prompt = prompt_storage[0..16_384];
    bad_slot.max_tokens = 256;
    try static_bill.admit(&bad_slot);
    const unbilled_bytes = bad_slot.ledger.?.state() + 64 * MiB;
    try drift_lm.prefix_cache.?.entries.append(a, .{
        .id = 999,
        .tokens = try a.dupe(u32, &.{ 7, 8 }),
        .has_tools = false,
        .snapshot = .{ .entries = &.{}, .step = 2, .allocator = a, .config = .dense },
        .last_used = 1,
        .quant_config = .dense,
        .kv_bytes = unbilled_bytes,
    });
    drift_lm.prefix_cache.?.current_kv_bytes = unbilled_bytes;
    static_bill.requestEnded(&bad_slot);
    try testing.expectEqual(@as(u64, 1), static_bill.over_park_alarms_for_test);
}

test "static bill: aliased PageSlabs over a static arena tail are excluded from pipelinesSince and activeBytes, and roll back cleanly on teardown" {
    const core = @import("../tensor/core.zig");
    const expert_io = @import("../expert_io.zig");
    const gpu_mem = @import("../gpu_mem.zig");
    const metal = @import("../metal.zig");
    const mlx = @import("../mlx.zig");
    const static_bill = @import("static_bill.zig");
    try mlx.requireGpu();
    _ = metal.device() catch return error.SkipZigTest;
    if (core.arenaLayout() != null) return error.SkipZigTest;
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    _ = mlx.mlx_synchronize(gpu);
    core.close();

    const page: u64 = @max(std.heap.pageSize(), std.heap.page_size_max);
    const keep_bytes: u64 = page;
    const part0_len: usize = 10 << 20;
    const part1_len: usize = 6 << 20;
    const part1_needed: usize = part1_len - 1024; // non-page-multiple payload: Metal rounds allocatedSize up to part1_len
    const tail_bytes: u64 = @as(u64, part0_len) + @as(u64, part1_len);

    const before = static_bill.Before.now();
    const mapped_before = core.mappedTotal();
    const aliased_before = core.aliasedMappedTotal();
    const slabs_before = expert_io.slab_bytes.load(.monotonic);

    // 1. Mount a mapped static arena with a 16 MiB page-aligned tail past `Layout.keep`.
    try core.arenaFor(.{ .g = keep_bytes + tail_bytes, .h = page, .replicas = 2, .alignment = 256, .keep = keep_bytes });
    defer {
        core.close();
        core.arenaRelease() catch {};
    }
    const tail = try core.arenaBindTail();
    defer core.arenaUnbindTail();
    try testing.expect(tail.len >= tail_bytes);
    const metal_after_arena = gpu_mem.metalAllocated().metal;

    // 2. Alias two PageSlabs over the arena tail and import them via the engine path (`wrapMappedAliasedFillable`).
    //    Because both ranges lie inside the bound arena tail, Cooler borrows the arena's existing `metal.Buffer` at
    //    offset `Store.at` instead of calling `newBufferWithBytesNoCopy:` a second time (zero duplicate IOGPU wiring).
    const slab0 = try expert_io.PageSlab.createAliased(testing.allocator, @alignCast(tail[0..part0_len]));
    defer slab0.destroy();
    const slab1 = try expert_io.PageSlab.createAliased(testing.allocator, @alignCast(tail[part0_len..][0..part1_len]));
    defer slab1.destroy();

    var payload0: expert_io.ImportPayload = .{};
    var payload1: expert_io.ImportPayload = .{};
    const op0 = try expert_io.importSlab(slab0, &[_]c_int{@intCast(part0_len)}, .uint8, &payload0, .{ .engine = true });
    var op0_live = true;
    defer if (op0_live) {
        _ = mlx.mlx_array_free(op0.array);
        core.close();
    };
    const op1 = try expert_io.importSlab(slab1, &[_]c_int{@intCast(part1_needed)}, .uint8, &payload1, .{ .engine = true });
    var op1_live = true;
    defer if (op1_live) {
        _ = mlx.mlx_array_free(op1.array);
        core.close();
    };
    try testing.expect(op0.aliased and op1.aliased);
    core.close();

    // 3. While aliased slabs are live, borrowing the arena's `metal.Buffer` creates ZERO duplicate Metal bytes:
    //    `MTLDevice.currentAllocatedSize`, `aliasedMappedTotal`, `slab_bytes`, `mappedTotal`, `activeBytes`, and
    //    `pipelinesSince` all stay completely flat (issue #835: eliminates +6.5 GB IOGPU wired-limit double-charge).
    try testing.expectEqual(metal_after_arena, gpu_mem.metalAllocated().metal);
    try testing.expectEqual(slabs_before, expert_io.slab_bytes.load(.monotonic));
    try testing.expectEqual(mapped_before, core.mappedTotal());
    try testing.expectEqual(aliased_before, core.aliasedMappedTotal());
    try testing.expectEqual(aliased_before, gpu_mem.engineHeld().aliased);
    try testing.expectEqual(core.arenaTotal(), @as(u64, gpu_mem.activeBytes()) -| before.active);

    const bill = before.modelBill();
    errdefer std.debug.print("aliased static bill: arena={d} slots={d} pipelines={d} aliased={d}\n", .{ bill.arena, bill.slots, bill.pipelines, core.aliasedMappedTotal() });
    try testing.expectEqual(core.arenaTotal(), bill.arena);
    try testing.expectEqual(@as(u64, 0), bill.slots);
    try testing.expectEqual(bill.pipelines, before.pipelinesSince());
    try testing.expect(bill.pipelines < (1 << 20));

    // 4. Multi-model baseline taken while aliased slabs are live, followed by partial rollback and full teardown.
    const mid = static_bill.Before.now();
    try testing.expectEqual(@as(u64, 0), mid.pipelinesSince());

    _ = mlx.mlx_array_free(op1.array);
    op1_live = false;
    core.close();
    try testing.expectEqual(@as(u32, 1), payload1.released.load(.acquire));
    try testing.expectEqual(metal_after_arena, gpu_mem.metalAllocated().metal);
    try testing.expectEqual(aliased_before, core.aliasedMappedTotal());
    try testing.expectEqual(mapped_before, core.mappedTotal());
    try testing.expect(before.pipelinesSince() < (1 << 20));
    try testing.expect(mid.pipelinesSince() < (1 << 20));

    _ = mlx.mlx_array_free(op0.array);
    op0_live = false;
    core.close();
    try testing.expectEqual(@as(u32, 1), payload0.released.load(.acquire));
    try testing.expectEqual(metal_after_arena, gpu_mem.metalAllocated().metal);
    try testing.expectEqual(aliased_before, core.aliasedMappedTotal());
    try testing.expectEqual(mapped_before, core.mappedTotal());
}

test "bills: affine INT8 NAX zeros prefillDequantWeightBytes and bills quantized activation scratch on M5" {
    const affine_int8 = @import("../affine_int8_nax.zig");
    const nax_gate = @import("../nax_gate.zig");
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;

    var cfg = fixtures.qwen4DeployedTestConfig();
    cfg.quant_bits = 4;
    cfg.quant_group_size = 64;
    cfg.quant_mode = .affine;

    const saved = affine_int8.override;
    affine_int8.override = true;
    defer affine_int8.override = saved;

    // NAX INT8 eliminates the decoded BF16 weight copy at all forward widths.
    try testing.expectEqual(@as(u64, 0), bills_mlx.prefillDequantWeightBytes(&cfg));
    // Below MIN_M (256), no INT8 activation scratch is billed; at MIN_M (256+), activation scratch is billed.
    try testing.expectEqual(@as(u64, 0), bills_policy.affineInt8ScratchBytes(&cfg, 128));
    const scratch_256 = bills_policy.affineInt8ScratchBytes(&cfg, 256);
    try testing.expect(scratch_256 > 0);
    // MoE grouped scratch kicks in when sorted_rows / num_experts >= 16 (fwd >= 820 for top_k=10, E=512).
    const scratch_1024 = bills_policy.affineInt8ScratchBytes(&cfg, 1024);
    try testing.expect(scratch_1024 > bills_policy.affineInt8ScratchBytes(&cfg, 512) * 2);

    // Turning INT8 NAX off restores the DQ fallback weight bill and drops INT8 scratch to 0.
    affine_int8.override = false;
    try testing.expect(bills_mlx.prefillDequantWeightBytes(&cfg) > 0);
    try testing.expectEqual(@as(u64, 0), bills_policy.affineInt8ScratchBytes(&cfg, 256));
}

test "bills: Trunk-billed affine INT8 NAX covers gs={64,128} {4,5,6,8}-bit and excludes 3-bit/gs=32 in prefillNeededAtChunk" {
    const affine_int8 = @import("../affine_int8_nax.zig");
    const nax_gate = @import("../nax_gate.zig");
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;

    const saved = affine_int8.override;
    defer affine_int8.override = saved;

    // Covered Trunk-billed configs (Qwen4 GDN+MoE): gs in {64, 128}, bits in {4, 5, 6, 8}.
    for ([_]u32{ 64, 128 }) |gs| {
        for ([_]u32{ 4, 5, 6, 8 }) |bits| {
            var cfg = fixtures.qwen4DeployedTestConfig();
            cfg.quant_bits = bits;
            cfg.quant_group_size = gs;
            cfg.quant_mode = .affine;

            affine_int8.override = true;
            try testing.expect(bills_policy.affineInt8NaxCoversConfig(&cfg));
            try testing.expectEqual(@as(u64, 0), bills_mlx.prefillDequantWeightBytes(&cfg));
            const fwd_512 = bills_ledger.requestForwardRows(&cfg, 4096, 512, 0);
            const scratch_512 = bills_policy.affineInt8ScratchBytes(&cfg, fwd_512);
            const scratch_2048 = bills_policy.affineInt8ScratchBytes(&cfg, 2048);
            try testing.expect(scratch_512 > 0);
            try testing.expect(scratch_2048 > scratch_512);
            const fwd_on = bills_mlx.forwardWidthBytes(&cfg, 8, fwd_512, 4096, false);
            const need_on_512 = bills_mlx.prefillNeededAtChunk(&cfg, 4096, 0, 8, 512, .{});
            const need_on_2048 = bills_mlx.prefillNeededAtChunk(&cfg, 4096, 256, 8, 2048, .{});

            affine_int8.override = false;
            try testing.expect(!bills_policy.affineInt8NaxCoversConfig(&cfg));
            const dq_off = bills_mlx.prefillDequantWeightBytes(&cfg);
            try testing.expect(dq_off > scratch_2048);
            try testing.expectEqual(@as(u64, 0), bills_policy.affineInt8ScratchBytes(&cfg, fwd_512));
            try testing.expectEqual(fwd_on - scratch_512, bills_mlx.forwardWidthBytes(&cfg, 8, fwd_512, 4096, false));
            // Below PREFILL_DQ_GEMM_MIN_M (2048), DQ weight bytes are unbilled; at 2048+, DQ savings exceed scratch.
            try testing.expectEqual(need_on_512 - scratch_512, bills_mlx.prefillNeededAtChunk(&cfg, 4096, 0, 8, 512, .{}));
            try testing.expect(bills_mlx.prefillNeededAtChunk(&cfg, 4096, 256, 8, 2048, .{}) > need_on_2048);
        }
    }

    // Pure gs=128 halves xs scratch vs gs=64.
    {
        affine_int8.override = true;
        var cfg64 = fixtures.qwen4DeployedTestConfig();
        cfg64.quant_bits = 4;
        cfg64.quant_group_size = 64;
        cfg64.quant_mode = .affine;
        var cfg128 = cfg64;
        cfg128.quant_group_size = 128;
        try testing.expect(bills_policy.affineInt8ScratchBytes(&cfg128, 2048) < bills_policy.affineInt8ScratchBytes(&cfg64, 2048));
    }

    // MiMo-V2-Flash Trunk-billed config: (5, 128) and (6, 64) covered vs (3, 64), (2, 64), (4, 32) uncovered.
    {
        var mimo = fixtures.mimoV2FlashBillConfig();
        mimo.quant_mode = .affine;
        mimo.quant_bits = 5;
        mimo.quant_group_size = 128;
        affine_int8.override = true;
        try testing.expect(bills_policy.affineInt8NaxCoversConfig(&mimo));
        try testing.expectEqual(@as(u64, 0), bills_mlx.prefillDequantWeightBytes(&mimo));
        const mimo_scratch = bills_policy.affineInt8ScratchBytes(&mimo, 2048);
        try testing.expect(mimo_scratch > 0);
        const mimo_fwd = bills_mlx.forwardWidthBytes(&mimo, 8, 2048, 4096, false);
        const mimo_need = bills_mlx.prefillNeededAtChunk(&mimo, 4096, 256, 8, 2048, .{});

        for ([_]struct { bits: u32, gs: u32 }{
            .{ .bits = 3, .gs = 64 },
            .{ .bits = 2, .gs = 64 },
            .{ .bits = 4, .gs = 32 },
        }) |uncov| {
            mimo.quant_bits = uncov.bits;
            mimo.quant_group_size = uncov.gs;
            try testing.expect(!bills_policy.affineInt8NaxCoversConfig(&mimo));
            const dq = bills_mlx.prefillDequantWeightBytes(&mimo);
            try testing.expect(dq > mimo_scratch);
            try testing.expectEqual(@as(u64, 0), bills_policy.affineInt8ScratchBytes(&mimo, 2048));
            try testing.expectEqual(mimo_fwd - mimo_scratch, bills_mlx.forwardWidthBytes(&mimo, 8, 2048, 4096, false));
            try testing.expect(bills_mlx.prefillNeededAtChunk(&mimo, 4096, 256, 8, 2048, .{}) > mimo_need);
        }
    }
}

test "bills: prefillTransientReserve and prefillTransientReserveAtKv match forwardWidthBytes with exact NAX delta" {
    const affine_int8 = @import("../affine_int8_nax.zig");
    const nax_gate = @import("../nax_gate.zig");
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;

    var cfg = fixtures.qwen4DeployedTestConfig();
    cfg.quant_bits = 4;
    cfg.quant_group_size = 64;
    cfg.quant_mode = .affine;

    const saved = affine_int8.override;
    defer affine_int8.override = saved;

    for ([_]u64{ 512, 1024 }) |chunk| {
        affine_int8.override = false;
        const reserve_off = bills_mlx.prefillTransientReserve(&cfg, 8, chunk);
        const reserve_kv_off = bills_mlx.prefillTransientReserveAtKv(&cfg, 8, chunk, 65_536);
        const fw_off = bills_mlx.forwardWidthBytes(&cfg, 8, chunk, 65_536, false);

        affine_int8.override = true;
        const reserve_on = bills_mlx.prefillTransientReserve(&cfg, 8, chunk);
        const reserve_kv_on = bills_mlx.prefillTransientReserveAtKv(&cfg, 8, chunk, 65_536);
        const fw_on = bills_mlx.forwardWidthBytes(&cfg, 8, chunk, 65_536, false);
        const expected_scratch = bills_policy.affineInt8ScratchBytes(&cfg, chunk);

        try testing.expect(expected_scratch > 0);
        try testing.expectEqual(expected_scratch, fw_on - fw_off);
        try testing.expectEqual(expected_scratch, reserve_on - reserve_off);
        try testing.expectEqual(expected_scratch, reserve_kv_on - reserve_kv_off);
        try testing.expectEqual(reserve_kv_on - fw_on, reserve_kv_off - fw_off);
        try testing.expectEqual(reserve_on, bills_mlx.prefillTransientReserveAtKv(&cfg, 8, chunk, chunk));
    }
}

test "bills: mixed-quant 5-bit/gs=128 override is covered, 3-bit override keeps DQ reserve, and affine override in mxfp4 bills INT8 scratch" {
    const affine_int8 = @import("../affine_int8_nax.zig");
    const nax_gate = @import("../nax_gate.zig");
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;

    const saved = affine_int8.override;
    affine_int8.override = true;
    defer affine_int8.override = saved;

    // 5-bit / gs=128 override inside a 4-bit / gs=64 affine model is now INT8-NAX-covered (no DQ fallback).
    const covered_override_json =
        \\{
        \\  "model_type": "qwen4_exp",
        \\  "hidden_size": 2560,
        \\  "intermediate_size": 7040,
        \\  "num_hidden_layers": 4,
        \\  "full_attention_interval": 4,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 4,
        \\  "head_dim": 256,
        \\  "vocab_size": 151936,
        \\  "num_experts": 512,
        \\  "num_experts_per_tok": 10,
        \\  "moe_intermediate_size": 768,
        \\  "ple_layer_ids": [1],
        \\  "ngram_size": 3,
        \\  "heads_per_ngram": 8,
        \\  "ngram_vocab_size_base": 20000000,
        \\  "make_ngram_vocab_size_divisible_by": 128,
        \\  "indexer_n_heads": 4,
        \\  "indexer_head_dim": 128,
        \\  "indexer_budget": 2048,
        \\  "indexer_compress_ratio": 4,
        \\  "quantization": {
        \\    "bits": 4,
        \\    "group_size": 64,
        \\    "mode": "affine",
        \\    "language_model.model.layers.0.mlp.gate": { "bits": 5, "group_size": 128 }
        \\  }
        \\}
    ;
    const covered_cfg = try model_parse.parseConfigFromJson(testing.allocator, covered_override_json);
    try testing.expect(!covered_cfg.affine_prefill.has_dq_fallback);
    try testing.expect(bills_policy.affineInt8NaxCoversConfig(&covered_cfg));
    try testing.expectEqual(@as(u64, 0), bills_mlx.prefillDequantWeightBytes(&covered_cfg));

    // Uncovered 3-bit / gs=64 override keeps the DQ weight reserve.
    const mixed_dq_json =
        \\{
        \\  "model_type": "qwen4_exp",
        \\  "hidden_size": 2560,
        \\  "intermediate_size": 7040,
        \\  "num_hidden_layers": 4,
        \\  "full_attention_interval": 4,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 4,
        \\  "head_dim": 256,
        \\  "vocab_size": 151936,
        \\  "num_experts": 512,
        \\  "num_experts_per_tok": 10,
        \\  "moe_intermediate_size": 768,
        \\  "ple_layer_ids": [1],
        \\  "ngram_size": 3,
        \\  "heads_per_ngram": 8,
        \\  "ngram_vocab_size_base": 20000000,
        \\  "make_ngram_vocab_size_divisible_by": 128,
        \\  "indexer_n_heads": 4,
        \\  "indexer_head_dim": 128,
        \\  "indexer_budget": 2048,
        \\  "indexer_compress_ratio": 4,
        \\  "quantization": {
        \\    "bits": 4,
        \\    "group_size": 64,
        \\    "mode": "affine",
        \\    "language_model.model.layers.0.mlp.gate": { "bits": 3, "group_size": 64 }
        \\  }
        \\}
    ;
    var mixed_cfg = try model_parse.parseConfigFromJson(testing.allocator, mixed_dq_json);
    try testing.expect(mixed_cfg.affine_prefill.has_dq_fallback);
    try testing.expect(!bills_policy.affineInt8NaxCoversConfig(&mixed_cfg));
    try testing.expectEqual(
        3 * bills_policy.prefillFfnWidth(&mixed_cfg) * @as(u64, mixed_cfg.hidden_size) * 2,
        bills_mlx.prefillDequantWeightBytes(&mixed_cfg),
    );
    try testing.expect(bills_mlx.prefillDequantWeightBytes(&mixed_cfg) > 0);
    try testing.expect(bills_policy.affineInt8ScratchBytes(&mixed_cfg, 512) > 0);

    // Scanned profile uses the exact max DQ tensor size when NAX is active, and conservative full FFN when NAX is off.
    mixed_cfg.affine_prefill = .{
        .scanned = true,
        .has_int8_dense = true,
        .has_int8_moe = true,
        .has_dq_fallback = true,
        .max_int8_dense_in = 10_240,
        .max_int8_moe_in = 2560,
        .max_dq_weight_bytes = 5120 * 2560 * 2,
    };
    try testing.expect(!bills_policy.affineInt8NaxCoversConfig(&mixed_cfg));
    try testing.expectEqual(@as(u64, 3 * 5120 * 2560 * 2), bills_mlx.prefillDequantWeightBytes(&mixed_cfg));
    affine_int8.override = false;
    try testing.expectEqual(
        3 * bills_policy.prefillFfnWidth(&mixed_cfg) * @as(u64, mixed_cfg.hidden_size) * 2,
        bills_mlx.prefillDequantWeightBytes(&mixed_cfg),
    );
    affine_int8.override = true;

    const mxfp4_affine_override_json =
        \\{
        \\  "model_type": "qwen4_exp",
        \\  "hidden_size": 2560,
        \\  "intermediate_size": 7040,
        \\  "num_hidden_layers": 4,
        \\  "full_attention_interval": 4,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 4,
        \\  "head_dim": 256,
        \\  "vocab_size": 151936,
        \\  "num_experts": 512,
        \\  "num_experts_per_tok": 10,
        \\  "moe_intermediate_size": 768,
        \\  "ple_layer_ids": [1],
        \\  "ngram_size": 3,
        \\  "heads_per_ngram": 8,
        \\  "ngram_vocab_size_base": 20000000,
        \\  "make_ngram_vocab_size_divisible_by": 128,
        \\  "indexer_n_heads": 4,
        \\  "indexer_head_dim": 128,
        \\  "indexer_budget": 2048,
        \\  "indexer_compress_ratio": 4,
        \\  "quantization": {
        \\    "bits": 4,
        \\    "group_size": 32,
        \\    "mode": "mxfp4",
        \\    "language_model.model.layers.0.self_attn.q_proj": { "bits": 8, "group_size": 64 }
        \\  }
        \\}
    ;
    const mxfp4_cfg = try model_parse.parseConfigFromJson(testing.allocator, mxfp4_affine_override_json);
    try testing.expectEqual(model_mod.QuantMode.mxfp4, mxfp4_cfg.quant_mode);
    try testing.expect(mxfp4_cfg.affine_prefill.has_int8_dense);
    try testing.expect(!mxfp4_cfg.affine_prefill.has_dq_fallback);
    try testing.expect(!bills_policy.affineInt8NaxCoversConfig(&mxfp4_cfg));
    try testing.expectEqual(@as(u64, 0), bills_mlx.prefillDequantWeightBytes(&mxfp4_cfg));
    try testing.expect(bills_policy.affineInt8ScratchBytes(&mxfp4_cfg, 512) > 0);
}

test "bills: Qwen HC (K=10240) and grouped MoE +16 pad boundary billing on M5" {
    const affine_int8 = @import("../affine_int8_nax.zig");
    const nax_gate = @import("../nax_gate.zig");
    const pool = @import("../tensor/pool_class.zig").poolBytes;
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;

    const saved = affine_int8.override;
    affine_int8.override = true;
    defer affine_int8.override = saved;

    var cfg = fixtures.qwen4DeployedTestConfig();
    cfg.hc_count = 4;
    cfg.quant_bits = 4;
    cfg.quant_group_size = 64;
    cfg.quant_mode = .affine;

    var no_hc = cfg;
    no_hc.hc_count = 1;

    // Qwen HC down projects from hc_count * hidden_size = 4 * 2560 = 10240 (vs FFN width 7040).
    try testing.expectEqual(@as(u64, 10_240), bills_policy.maxDenseAffineInDim(&cfg));
    try testing.expectEqual(@as(u64, 7_040), bills_policy.maxDenseAffineInDim(&no_hc));
    var dense_hc = cfg;
    dense_hc.num_experts = 0;
    try testing.expectEqual(affine_int8.scratchBytes(8192, 10_240), bills_policy.affineInt8ScratchBytes(&dense_hc, 8192));
    try testing.expectEqual(
        @as(u64, 28_311_552),
        affine_int8.scratchBytes(8192, 10_240) - affine_int8.scratchBytes(8192, 7040),
    );
    try testing.expect(affine_int8.scratchBytes(8192, 10_240) > affine_int8.scratchBytes(8192, 7040) + 28_000_000);

    // Grouped MoE adds +16 row padding before rounding up to 64-row tiles, plus expert offsets.
    // fwd=1024, top_k=10, E=512 -> sorted_rows=10240 (exact multiple of 64) pads to rpad=10304 (+1,179,648 bytes).
    const dense_1024 = affine_int8.scratchBytes(1024, 10_240);
    const unpadded_moe_1024 = affine_int8.scratchBytes(10_240, 2560);
    const total_1024 = bills_policy.affineInt8ScratchBytes(&cfg, 1024);
    try testing.expectEqual(@as(u64, 1_179_648) + pool(512 * 4), total_1024 - (dense_1024 + unpadded_moe_1024));

    // Boundary where sorted_rows % 64 in 49..63 (fwd=825, sorted_rows=8250, % 64 == 58 -> rpad=8320 vs 8256).
    const dense_825 = affine_int8.scratchBytes(825, 10_240);
    const expected_825 = dense_825 + affine_int8.scratchBytes(8250 + 16, 2560) + pool(512 * 4);
    try testing.expectEqual(expected_825, bills_policy.affineInt8ScratchBytes(&cfg, 825));

    // At K=5056 (79*64), rpad jumping from 8256 to 8320 also crosses the 2560-page pool size class.
    var cfg_cross = cfg;
    cfg_cross.hc_count = 1;
    cfg_cross.hidden_size = 5056;
    const dense_cross = affine_int8.scratchBytes(825, bills_policy.maxDenseAffineInDim(&cfg_cross));
    const padded_cross = bills_policy.affineInt8ScratchBytes(&cfg_cross, 825);
    const unpadded_cross = dense_cross + affine_int8.scratchBytes(8250, 5056) + pool(512 * 4);
    try testing.expectEqual(dense_cross + affine_int8.scratchBytes(8250 + 16, 5056) + pool(512 * 4), padded_cross);
    try testing.expect(padded_cross > unpadded_cross);
}

test "bills: Trunk.init scans per-tensor affine quant and model_load.initTrunk propagates profile" {
    const affine_int8 = @import("../affine_int8_nax.zig");
    const mlx = @import("../mlx.zig");
    const load_weights = @import("../model_load/weights.zig");
    const nax_gate = @import("../nax_gate.zig");
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;

    const saved = affine_int8.override;
    affine_int8.override = true;
    defer affine_int8.override = saved;

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const putOnes = struct {
        fn f(weights: *model_weights.Weights, name: []const u8, shape: []const c_int, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !void {
            var arr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(arr);
            try mlx.check(mlx.mlx_ones(&arr, shape.ptr, @intCast(shape.len), dt, st));
            try mlx.check(mlx.mlx_array_eval(arr));
            const key = try weights.allocator.dupe(u8, name);
            errdefer weights.allocator.free(key);
            try weights.map.put(key, arr);
        }
    }.f;

    // Case 1: Wide 4-bit / gs=64 quantized lm_head (vocab=512 >= MIN_UNSHARED_N) -> INT8 NAX covered, DQ zero.
    {
        var weights = model_weights.Weights.init(testing.allocator);
        defer weights.deinit();
        try putOnes(&weights, "model.embed_tokens.weight", &.{ 512, 128 }, .bfloat16, s);
        try putOnes(&weights, "model.norm.weight", &.{128}, .bfloat16, s);
        try putOnes(&weights, "model.lm_head.weight", &.{ 512, 16 }, .uint32, s);
        try putOnes(&weights, "model.lm_head.scales", &.{ 512, 2 }, .bfloat16, s);
        try putOnes(&weights, "model.lm_head.biases", &.{ 512, 2 }, .bfloat16, s);

        var cfg = model_mod.ModelConfig{
            .model_type = "mimo_v2",
            .weight_prefix = "model",
            .expert_layout = .mxfp4_individual,
            .num_hidden_layers = 0,
            .hidden_size = 128,
            .vocab_size = 512,
            .quant_bits = 4,
            .quant_group_size = 64,
            .quant_mode = .affine,
            .has_final_norm = true,
            .norm_has_offset = false,
            .tie_word_embeddings = false,
        };
        var t = try load_weights.initTrunk(testing.io, testing.allocator, &cfg, &weights);
        defer t.deinit();

        try testing.expect(cfg.affine_prefill.scanned);
        try testing.expect(cfg.affine_prefill.has_int8_dense);
        try testing.expect(!cfg.affine_prefill.has_dq_fallback);
        try testing.expectEqual(@as(u64, 128), cfg.affine_prefill.max_int8_dense_in);
        try testing.expectEqual(@as(u32, 64), cfg.affine_prefill.min_int8_dense_gs);
        try testing.expect(cfg.affine_prefill.int8_dense_mask != 0);
        try testing.expect(bills_policy.affineInt8NaxCoversConfig(&cfg));
        try testing.expectEqual(@as(u64, 0), bills_mlx.prefillDequantWeightBytes(&cfg));
    }

    // Case 2: Uncovered 3-bit / gs=64 override on lm_head inside 4-bit model -> stamps has_dq_fallback and exact weight size.
    {
        var weights = model_weights.Weights.init(testing.allocator);
        defer weights.deinit();
        try putOnes(&weights, "model.embed_tokens.weight", &.{ 512, 128 }, .bfloat16, s);
        try putOnes(&weights, "model.norm.weight", &.{128}, .bfloat16, s);
        try putOnes(&weights, "model.lm_head.weight", &.{ 512, 12 }, .uint32, s);
        try putOnes(&weights, "model.lm_head.scales", &.{ 512, 2 }, .bfloat16, s);
        try putOnes(&weights, "model.lm_head.biases", &.{ 512, 2 }, .bfloat16, s);

        var cfg = model_mod.ModelConfig{
            .model_type = "mimo_v2",
            .weight_prefix = "model",
            .expert_layout = .mxfp4_individual,
            .num_hidden_layers = 0,
            .hidden_size = 128,
            .vocab_size = 512,
            .quant_bits = 4,
            .quant_group_size = 64,
            .quant_mode = .affine,
            .has_final_norm = true,
            .norm_has_offset = false,
            .tie_word_embeddings = false,
        };
        var t = try load_weights.initTrunk(testing.io, testing.allocator, &cfg, &weights);
        defer t.deinit();

        try testing.expect(cfg.affine_prefill.scanned);
        try testing.expect(!cfg.affine_prefill.has_int8_dense);
        try testing.expect(cfg.affine_prefill.has_dq_fallback);
        try testing.expectEqual(@as(u64, 512 * 128 * 2), cfg.affine_prefill.max_dq_weight_bytes);
        try testing.expect(!bills_policy.affineInt8NaxCoversConfig(&cfg));
        try testing.expectEqual(@as(u64, 3 * 512 * 128 * 2), bills_mlx.prefillDequantWeightBytes(&cfg));
    }

    // Case 3: Wide 5-bit / gs=128 lm_head -> INT8 NAX covered with min_int8_dense_gs == 128 (halved xs billing).
    {
        var weights = model_weights.Weights.init(testing.allocator);
        defer weights.deinit();
        try putOnes(&weights, "model.embed_tokens.weight", &.{ 512, 128 }, .bfloat16, s);
        try putOnes(&weights, "model.norm.weight", &.{128}, .bfloat16, s);
        try putOnes(&weights, "model.lm_head.weight", &.{ 512, 20 }, .uint32, s);
        try putOnes(&weights, "model.lm_head.scales", &.{ 512, 1 }, .bfloat16, s);
        try putOnes(&weights, "model.lm_head.biases", &.{ 512, 1 }, .bfloat16, s);

        var cfg = model_mod.ModelConfig{
            .model_type = "mimo_v2",
            .weight_prefix = "model",
            .expert_layout = .mxfp4_individual,
            .num_hidden_layers = 0,
            .hidden_size = 128,
            .vocab_size = 512,
            .quant_bits = 5,
            .quant_group_size = 128,
            .quant_mode = .affine,
            .has_final_norm = true,
            .norm_has_offset = false,
            .tie_word_embeddings = false,
        };
        var t = try load_weights.initTrunk(testing.io, testing.allocator, &cfg, &weights);
        defer t.deinit();

        try testing.expect(cfg.affine_prefill.scanned);
        try testing.expect(cfg.affine_prefill.has_int8_dense);
        try testing.expect(!cfg.affine_prefill.has_dq_fallback);
        try testing.expectEqual(@as(u32, 128), cfg.affine_prefill.min_int8_dense_gs);
        try testing.expect(bills_policy.affineInt8NaxCoversConfig(&cfg));
        try testing.expectEqual(@as(u64, 0), bills_mlx.prefillDequantWeightBytes(&cfg));
        try testing.expectEqual(affine_int8.scratchBytesForGroup(2048, 128, 128), bills_policy.affineInt8ScratchBytes(&cfg, 2048));
    }
}

test "issue #469: static_bill.open trims Cooler free pool before measuring heldSince" {
    try test_note.needArchs(&.{"qwen4"});
    const t = testing;
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const MiB: u64 = 1 << 20;
    const static_bill = @import("static_bill.zig");

    const was_en = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_en);

    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    mlx.engine.close();
    mlx.engine.trim();

    var cfg = try model_parse.parseConfigFromJson(t.allocator, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(t.allocator);
    const cooler_side = @import("../cooler_side.zig");
    cfg.expert_layout = .exl3_k4;
    cfg.expert_quant_codebook = .spec1;
    cooler_side.forTest(&cfg, true);
    try t.expect(cooler_side.onEngine(&cfg));
    cfg.expert_streaming = true;
    cfg.expert_memory_budget_tenths = 20; // 2.0 GiB budget

    const before = static_bill.Before.now();

    // Simulate dead temporary load-time Cooler buffers (e.g. from qwen4BuildDraftRerank / trunk_stq.fuse)
    // returned to the free pool right before static_bill.open.
    {
        var tmp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tmp);
        const shape = [_]c_int{ 4096, 2048 }; // 32 MiB f32
        try mlx.check(mlx.mlx_zeros(&tmp, &shape, 2, .float32, s));
        try mlx.check(mlx.mlx_array_eval(tmp));
        mlx.engine.close();
    }
    try t.expect(mlx.engine.stats().pool_free >= 32 * MiB);

    const room = try static_bill.open(&cfg, before);
    defer {
        static_bill.close(&cfg);
        mlx.engine.close();
        mlx.engine.trim();
    }

    // static_bill.open must have trimmed the dead 32 MiB free-pool buffer before measuring heldSince.
    try t.expectEqual(@as(u64, 0), mlx.engine.stats().pool_free);
    const budget = cfg.static_ledger.?.budget();
    const expected_min_room = budget -| bills_machine.billMarginBytes() -| bills_policy.heldPointsBill(&cfg) -| 4 * MiB;
    try t.expect(room >= expected_min_room);
}

test "issue #483: static_bill.budgetFor/budgetShortfall/open ignore trimmed pre-load free pool and never double-charge reused buffers" {
    try test_note.needArchs(&.{"qwen4"});
    const t = testing;
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const MiB: u64 = 1 << 20;
    const static_bill = @import("static_bill.zig");

    const was_en = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_en);

    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    mlx.engine.close();
    mlx.engine.trim();

    var cfg = try model_parse.parseConfigFromJson(t.allocator, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(t.allocator);
    const cooler_side = @import("../cooler_side.zig");
    cfg.expert_layout = .exl3_k4;
    cfg.expert_quant_codebook = .spec1;
    cooler_side.forTest(&cfg, true);
    cfg.expert_streaming = true;
    cfg.expert_memory_budget_tenths = 0; // RAM-ceiling budget so `budgetFor(before)` sets ledger budget directly

    const clean_before = static_bill.Before.now();
    try t.expectEqual(@as(u64, 0), clean_before.held.free);
    const clean_budget = static_bill.budgetFor(clean_before);

    // Case A: 8 MiB sits in Cooler `pool.free` BEFORE `Before.now()`.
    // `static_bill.open` trims `pool.free` to 0; neither `budgetFor` nor `budgetShortfall` may charge the trimmed bytes.
    {
        var tmp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tmp);
        const shape = [_]c_int{ 2048, 1024 }; // 8 MiB f32
        try mlx.check(mlx.mlx_zeros(&tmp, &shape, 2, .float32, s));
        try mlx.check(mlx.mlx_array_eval(tmp));
        mlx.engine.close();
    }
    const free_pre = mlx.engine.stats().pool_free;
    try t.expect(free_pre >= 8 * MiB);

    const before_a = static_bill.Before.now();
    try t.expectEqual(free_pre, before_a.held.free);

    _ = try static_bill.open(&cfg, before_a);
    const budget_after_trim = cfg.static_ledger.?.budget();
    const shortfall_after_trim = static_bill.budgetShortfall(before_a, clean_budget);
    const pool_free_after_open = mlx.engine.stats().pool_free;
    static_bill.close(&cfg);

    try t.expectEqual(@as(u64, 0), pool_free_after_open);
    try t.expectEqual(clean_budget, budget_after_trim);
    try t.expectEqual(@as(u64, 0), shortfall_after_trim);

    // Case B: 8 MiB in `pool.free` BEFORE `Before.now()` is REUSED into this load's live pool buffer.
    // Total memory charged (`(clean_budget - budget_b) + held_since`) must equal `free_pre` (1x), never 2x.
    {
        var tmp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tmp);
        const shape = [_]c_int{ 2048, 1024 }; // 8 MiB f32
        try mlx.check(mlx.mlx_zeros(&tmp, &shape, 2, .float32, s));
        try mlx.check(mlx.mlx_array_eval(tmp));
        mlx.engine.close();
    }
    const before_b = static_bill.Before.now();
    try t.expect(before_b.held.free >= 8 * MiB);
    try t.expectEqual(@as(u64, 0), before_b.held.pool);

    var reused = mlx.mlx_array_new();
    defer {
        _ = mlx.mlx_array_free(reused);
        mlx.engine.close();
        mlx.engine.trim();
    }
    {
        const shape = [_]c_int{ 2048, 1024 }; // 8 MiB f32 — reuses the free-pool buffer
        try mlx.check(mlx.mlx_zeros(&reused, &shape, 2, .float32, s));
        try mlx.check(mlx.mlx_array_eval(reused));
        mlx.engine.close();
    }
    const pool_free_after_reuse = mlx.engine.stats().pool_free;
    const held_since = before_b.heldSince();
    const budget_b = static_bill.budgetFor(before_b);
    const budget_drop = clean_budget -| budget_b;
    const total_charged = budget_drop + held_since;

    try t.expectEqual(@as(u64, 0), pool_free_after_reuse);
    try t.expectEqual(@as(u64, 0), budget_drop);
    try t.expectEqual(before_b.held.free, held_since);
    try t.expectEqual(before_b.held.free, total_charged);
}
