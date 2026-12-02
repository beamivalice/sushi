//! GLM-5.3's bill tests that read the live GPU: they run in the MLX tier, beside glm5_bill.zig's tests.
const std = @import("std");
const test_note = @import("../test_note.zig");
const model_parse = @import("../model_parse.zig");
const bills = @import("../bills.zig");
const bills_policy = @import("../bills_policy.zig");
const bills_mlx = @import("../bills_mlx.zig");
const bills_ledger = @import("../bills_ledger.zig");
const bills_server_state = @import("../server_state.zig");
const fixtures = @import("../bills_fixtures_test.zig");
const glm5_generate = @import("glm5_generate.zig");
const glm5_prefix = @import("glm5_prefix.zig");
const glm_bill = @import("glm5_bill.zig");

test "GLM admission bills the checkpoints and assistant window a request keeps; the context sizer reserves none of them" {
    var cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    cfg.dflash.loaded = true;
    cfg.dflash.window_bytes = 5 * 8 * 128 * 4 * 2304;
    cfg.dflash.capture_bytes_per_token = (5 * 4096 + 2 * 4096) * 2 + 5 * 8 * 128 * 4;
    const saved = .{ bills_server_state.prefix_cache_capacity, bills_server_state.ssm_checkpoint_stride, bills_server_state.ssm_checkpoint_max };
    const tiers = fixtures.TierGuard.pin(true, 0);
    defer tiers.restore();
    defer {
        bills_server_state.prefix_cache_capacity = saved[0];
        bills_server_state.ssm_checkpoint_stride = saved[1];
        bills_server_state.ssm_checkpoint_max = saved[2];
    }
    bills_server_state.ssm_checkpoint_stride = 256;
    bills_server_state.ssm_checkpoint_max = 16;
    const per_cp = cfg.ssmCheckpointBytes();
    try std.testing.expectEqual(@as(u64, 147_619_840), per_cp);
    bills_server_state.prefix_cache_capacity = 0;
    const off = bills_mlx.prefillNeededAtChunk(&cfg, 65536, 1024, 8, 2048, .{ .checkpoints = 8 });
    const sizer_off = bills_mlx.prefillTransientReserve(&cfg, 8, 2048);
    const ctx_off = bills_mlx.memoryContextAtChunk(&cfg, 8, 120 << 30, 100 << 30, 2048);
    const cap = glm5_prefix.checkpointMax(16);
    try std.testing.expectEqual(@as(u64, 0), glm_bill.glmPrefixStateBytes(&cfg, 65536, .{ .checkpoints = cap }));
    bills_server_state.prefix_cache_capacity = 32;
    // Every 8192-token grid point and the prompt end, thinned to the GLM cap; the newest
    // copy exists before each thin.
    const held = @as(u64, glm_bill.glmPrefillSchedule(65536, 0, cap).peak) * per_cp + cfg.dflash.window_bytes;
    try std.testing.expectEqual(held, glm_bill.glmPrefixStateBytes(&cfg, 65536, .{ .checkpoints = cap }));
    const on = bills_mlx.prefillNeededAtChunk(&cfg, 65536, 1024, 8, 2048, .{ .checkpoints = cap });
    try std.testing.expect(on - off >= held * 5 / 4 - 1 and on - off <= held * 5 / 4 + 1);
    // Fewer checkpoints hold fewer copies; none hold no window either.
    try std.testing.expectEqual(2 * per_cp + cfg.dflash.window_bytes, glm_bill.glmPrefixStateBytes(&cfg, 65536, .{ .checkpoints = 1 }));
    try std.testing.expectEqual(off, bills_mlx.prefillNeededAtChunk(&cfg, 65536, 1024, 8, 2048, .{}));
    // The advertised context and the RAM tier's clamp are sized as with the cache off.
    try std.testing.expectEqual(sizer_off, bills_mlx.prefillTransientReserve(&cfg, 8, 2048));
    try std.testing.expectEqual(@as(u64, 0), bills_policy.ctxSizingCacheReserve(&cfg));
    try std.testing.expectEqual(ctx_off, bills_mlx.memoryContextAtChunk(&cfg, 8, 120 << 30, 100 << 30, 2048));
    // A warm restore at 61440 captures only over its own span: the prompt-end checkpoint (the grid point 65536 is past the loop's end).
    try std.testing.expectEqual(per_cp, bills_ledger.retainedSsmCheckpointBytes(&cfg, 65536, 61440, 2048));
    try std.testing.expect(bills_mlx.prefillNeededAtChunk(&cfg, 65536, 1024, 8, 2048, .{ .matched_tokens = 61440, .checkpoints = cap }) < on);
}

test "GLM bills two KDA states, not eight, while its prefill moves each to SSD and frees the RAM copy" {
    var cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    cfg.dflash.loaded = true;
    cfg.dflash.window_bytes = 5 * 8 * 128 * 4 * 2304;
    const saved = .{ bills_server_state.prefix_cache_capacity, bills_server_state.ssm_checkpoint_stride, bills_server_state.ssm_checkpoint_max, bills_server_state.prefix_cache_disk_bytes, bills_server_state.prefix_cache_ram_enabled };
    defer {
        bills_server_state.prefix_cache_capacity = saved[0];
        bills_server_state.ssm_checkpoint_stride = saved[1];
        bills_server_state.ssm_checkpoint_max = saved[2];
        bills_server_state.prefix_cache_disk_bytes = saved[3];
        bills_server_state.prefix_cache_ram_enabled = saved[4];
    }
    bills_server_state.ssm_checkpoint_stride = 256;
    bills_server_state.ssm_checkpoint_max = 16;
    bills_server_state.prefix_cache_capacity = 32;
    bills_server_state.prefix_cache_disk_bytes = 12 << 30;
    bills_server_state.prefix_cache_ram_enabled = false;
    const per_cp = cfg.ssmCheckpointBytes();
    const window = cfg.dflash.window_bytes;
    const cap = glm5_prefix.checkpointMax(16);
    const keeps = bills_policy.WarmPrefix{ .checkpoints = cap };
    const releases = bills_policy.WarmPrefix{ .checkpoints = cap, .released = true };
    // 65,536 tokens capture 7 grid points and the prompt end: eight held before, two now.
    try std.testing.expectEqual(8 * per_cp + window, glm_bill.glmPrefixStateBytes(&cfg, 65536, keeps));
    try std.testing.expectEqual(2 * per_cp + window, glm_bill.glmPrefixStateBytes(&cfg, 65536, releases));
    // A prompt that captures one checkpoint holds one either way.
    try std.testing.expectEqual(per_cp + window, glm_bill.glmPrefixStateBytes(&cfg, 100, releases));
    // The commit after the response: the checkpoints it lists, its two newest still in RAM.
    try std.testing.expectEqual(8 * per_cp + window, glm_bill.glmCommitStateBytes(&cfg, 65536, keeps, 8));
    try std.testing.expectEqual(2 * per_cp + window, glm_bill.glmCommitStateBytes(&cfg, 65536, releases, 8));
    // Admission follows the storage: the difference is the six states that are no longer held (a 5/4 margin rides the checkpoints).
    const kept_bill = bills_mlx.prefillNeededAtChunk(&cfg, 65536, 1024, 8, 2048, keeps);
    const released_bill = bills_mlx.prefillNeededAtChunk(&cfg, 65536, 1024, 8, 2048, releases);
    try std.testing.expect(kept_bill - released_bill >= 6 * per_cp * 5 / 4 - 1 and kept_bill - released_bill <= 6 * per_cp * 5 / 4 + 1);
}

test "a thought point is one more checkpoint state in the bill: every Qwen request, a GLM request that keeps checkpoints" {

    try test_note.needArchs(&.{"qwen4"});
    const t = std.testing;
    const saved = .{ bills_server_state.prefix_cache_capacity, bills_server_state.ssm_checkpoint_stride, bills_server_state.ssm_checkpoint_max, bills_server_state.prefix_cache_disk_bytes, bills_server_state.prefix_cache_ram_enabled };
    defer {
        bills_server_state.prefix_cache_capacity = saved[0];
        bills_server_state.ssm_checkpoint_stride = saved[1];
        bills_server_state.ssm_checkpoint_max = saved[2];
        bills_server_state.prefix_cache_disk_bytes = saved[3];
        bills_server_state.prefix_cache_ram_enabled = saved[4];
    }
    bills_server_state.ssm_checkpoint_stride = 256;
    bills_server_state.ssm_checkpoint_max = 16;
    bills_server_state.prefix_cache_capacity = 32;
    bills_server_state.prefix_cache_disk_bytes = 12 << 30;
    bills_server_state.prefix_cache_ram_enabled = false;

    var qwen = try model_parse.parseConfigFromJson(t.allocator, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer qwen.deinit(t.allocator);
    qwen.expert_layout = .exl3_k4;
    const q_per = qwen.ssmCheckpointBytes();
    try t.expect(q_per > 0);
    try t.expectEqual(q_per, bills_policy.thoughtPointBytes(&qwen, .{ .thought = true }));
    try t.expectEqual(@as(u64, 0), bills_policy.thoughtPointBytes(&qwen, .{}));
    const q_terms = bills.prefillRequestTerms(&qwen, 4096, 1024, 8, 512, .{ .thought = true });
    try t.expectEqual(bills_ledger.retainedSsmCheckpointBytes(&qwen, 4096, 0, 512) + q_per, q_terms.checkpoint_bytes);
    try t.expectEqual(bills_ledger.retainedSsmCheckpointBytes(&qwen, 4096, 0, 512), bills.prefillRequestTerms(&qwen, 4096, 1024, 8, 512, .{}).checkpoint_bytes);
    bills_server_state.ssm_checkpoint_stride = 0;
    try t.expectEqual(@as(u64, 0), bills_policy.thoughtPointBytes(&qwen, .{ .thought = true }));
    bills_server_state.ssm_checkpoint_stride = 256;

    var glm = try model_parse.parseConfigFromJson(t.allocator, @embedFile("../fixtures/glm5_config.json"));
    defer glm.deinit(t.allocator);
    glm.dflash.loaded = true;
    const g_per = glm.ssmCheckpointBytes();
    try t.expectEqual(@as(u64, 147_619_840), g_per);
    try t.expectEqual(g_per, glm_bill.glmThoughtPointBytes(&glm, .{ .checkpoints = 8, .thought = true }));
    try t.expectEqual(g_per, glm_bill.glmThoughtPointBytes(&glm, .{ .checkpoints = 1, .released = true, .thought = true }));
    // A request that takes no thought point, keeps no checkpoints, or has no tier to take one bills nothing.
    try t.expectEqual(@as(u64, 0), glm_bill.glmThoughtPointBytes(&glm, .{ .checkpoints = 8 }));
    try t.expectEqual(@as(u64, 0), glm_bill.glmThoughtPointBytes(&glm, .{ .thought = true }));
    bills_server_state.prefix_cache_capacity = 0;
    bills_server_state.prefix_cache_disk_bytes = 0;
    try t.expectEqual(@as(u64, 0), glm_bill.glmThoughtPointBytes(&glm, .{ .checkpoints = 8, .thought = true }));
}

// ── Bill pins ──
// Each test pins one bill function's output on the committed fixture config of every served pack.

test "GLM admission bills the commit's row copy, so a long generation cannot commit above the ceiling, and the copy never costs a long prompt its checkpoints" {
    var cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    cfg.dflash.loaded = true;
    cfg.dflash.window_bytes = 5 * 8 * 128 * 4 * 2304;
    const saved = .{ bills_server_state.prefix_cache_capacity, bills_server_state.ssm_checkpoint_stride, bills_server_state.prefix_cache_disk_bytes, bills_server_state.prefix_cache_ram_enabled, bills_server_state.prefix_cache_mem_bytes };
    defer {
        bills_server_state.prefix_cache_capacity = saved[0];
        bills_server_state.ssm_checkpoint_stride = saved[1];
        bills_server_state.prefix_cache_disk_bytes = saved[2];
        bills_server_state.prefix_cache_ram_enabled = saved[3];
        bills_server_state.prefix_cache_mem_bytes = saved[4];
    }
    bills_server_state.ssm_checkpoint_stride = 256;
    bills_server_state.prefix_cache_capacity = 32;
    bills_server_state.prefix_cache_mem_bytes = glm_bill.PREFIX_CACHE_MEM_DEFAULT;
    const per_cp = cfg.ssmCheckpointBytes();
    const row_bytes = bills_policy.sessionBytesPerToken(&cfg, 8);
    const cap = glm5_prefix.checkpointMax(16);
    const Arm = struct { ram: bool, disk: u64 };
    for ([_]Arm{ .{ .ram = true, .disk = 0 }, .{ .ram = false, .disk = 12 << 30 }, .{ .ram = true, .disk = 12 << 30 } }) |arm| {
        const ram = arm.ram;
        bills_server_state.prefix_cache_ram_enabled = ram;
        bills_server_state.prefix_cache_disk_bytes = arm.disk;
        const staged: u64 = 0;
        for ([_]u64{ 64, 131_072, 900_000, 1_040_000 }) |seq| {
            const max_tokens: u32 = @intCast(bills_mlx.getEffectiveContextLength(&cfg) - seq);
            const oracle = glm5_generate.glmCaptureOracle(glm5_generate.glm_checkpoint_stride, glm5_generate.glm_capture_stride, cap, 0, seq, 2048);
            // Eight spread checkpoints below the newest, each at its real size.
            var positions: [8]usize = undefined;
            const bytes: [8]u64 = @splat(per_cp);
            for (&positions, 1..) |*p, i| p.* = if (i == 8) oracle.newest else @max(oracle.newest * i / 8 / 2048 * 2048, 4);
            const kept: usize = @min(@as(usize, oracle.events), 8);
            // What the commit copies: the RAM tier's rows within its budget, chosen before the copy.
            // The SSD tier copies none: its flush reads the request's own rows.
            const copied_len = if (!ram) 0 else glm5_prefix.glmCommitLenFor(
                .min_span_recency,
                bills_policy.resolvedPrefixCacheMem(),
                false,
                oracle.newest,
                row_bytes,
                cfg.dflash.window_bytes,
                positions[8 - kept ..],
                bytes[8 - kept ..],
            ) orelse 0;
            const commit_peak = glm_bill.glmCacheBytes(&cfg, seq, max_tokens, 8) + copied_len * row_bytes + @as(u64, @intCast(kept)) * per_cp + cfg.dflash.window_bytes + staged;
            const needed = bills_mlx.prefillNeededAtChunk(&cfg, seq, max_tokens, 8, 2048, .{ .checkpoints = cap });
            std.testing.expect(needed >= commit_peak) catch |e| {
                std.debug.print("ram={any} seq {d}: admitted {d} bytes, commit peaks at {d}\n", .{ ram, seq, needed, commit_peak });
                return e;
            };
            // A long prompt's checkpoints are priced by its prefill alone: the copy is smaller than its transient.
            const warm = bills_policy.WarmPrefix{ .checkpoints = cap };
            try std.testing.expect(glm_bill.glmCommitStateBytes(&cfg, seq, warm, 8) <= glm_bill.glm5TransientBytes(&cfg, seq, 2048, 8) +| glm_bill.glmPrefixStateBytes(&cfg, seq, warm));
            // SSD-only: checkpoints, window and the writer's staged bytes, no rows at any length.
            if (!ram) try std.testing.expectEqual(@as(u64, @min(oracle.events, cap)) * per_cp + cfg.dflash.window_bytes + staged, glm_bill.glmCommitStateBytes(&cfg, seq, warm, 8));
            // Both tiers: the RAM tier's copy; the disk tier adds no term of its own here.
            if (ram and arm.disk > 0) {
                bills_server_state.prefix_cache_disk_bytes = 0;
                const ram_only = glm_bill.glmCommitStateBytes(&cfg, seq, warm, 8);
                bills_server_state.prefix_cache_disk_bytes = arm.disk;
                try std.testing.expectEqual(ram_only, glm_bill.glmCommitStateBytes(&cfg, seq, warm, 8));
            }
        }
    }
}

test "GLM prefill bills the packed selection planes of its history" {
    const cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    const attention = @import("glm5_attention.zig");
    const short: u64 = 1 << 19;
    const long: u64 = 1 << 20;
    // Beyond selection planes, only the growing kv8 latent (544) and pooled index (64) scale with history.
    const growth = (long - short) * (544 + 64);
    const planes = try attention.selectionScratchBytes(long) - try attention.selectionScratchBytes(short);
    try std.testing.expectEqual(growth + planes, bills_mlx.prefillTransientReserveAtKv(&cfg, 8, 2048, long) - bills_mlx.prefillTransientReserveAtKv(&cfg, 8, 2048, short));
}

test "GLM DFlash2 reserve at prefill end fits the admission bill at every request shape" {
    const reserve = @import("glm5_dflash_reserve.zig");
    var cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    cfg.dflash.loaded = true;
    const mla_layers: usize = cfg.num_hidden_layers / cfg.full_attention_interval;
    const pool_row: usize = @as(usize, cfg.indexer_head_dim) * 2;
    const shapes = [_][2]u64{ .{ 16, std.math.maxInt(u32) }, .{ 18, 32 }, .{ 100, 920 }, .{ 1000, 24 }, .{ 1022, 2 }, .{ 2008, 2400 }, .{ 32768, 32768 }, .{ 131072, 4096 }, .{ 2008, std.math.maxInt(u32) }, .{ 500000, std.math.maxInt(u32) } };
    for ([_]u32{ 1024, 8192, 65536, 1048576 }) |ctx| {
        cfg.pinned_context = ctx;
        for ([_]u64{ 16, 8, 6 }) |kv_bits| {
            const latent_row: usize = if (kv_bits == 16) @as(usize, cfg.mla_kv_lora_rank) * 2 else @import("glm5_latent.zig").rowBytes(cfg.mla_kv_lora_rank, @intCast(kv_bits));
            const parts = glm_bill.latentPartBytes(cfg.mla_kv_lora_rank, if (kv_bits == 16) 0 else @intCast(kv_bits), 2);
            for (shapes) |shape| {
                const seq: usize = @intCast(shape[0]);
                if (seq >= ctx) continue;
                const max_tokens: u32 = @intCast(@min(shape[1], ctx - seq));
                const lc = try reserve.capacity(seq, &parts);
                const pc = try reserve.capacity(seq / 4, &.{pool_row});
                const p = try reserve.plan(seq, lc, pc, &parts, cfg.indexer_head_dim, 2, seq + max_tokens + 3);
                const held: u64 = mla_layers * (lc * latent_row + pc * pool_row) + cfg.ssmCheckpointBytes();
                try std.testing.expect(try reserve.statesPeak(mla_layers, p) <= glm_bill.dflashReserveBudget(&cfg, seq, max_tokens, kv_bits, held));
            }
        }
    }
}

test "GLM DFlash2 reserve fits the admission bill when max_tokens fills the advertised context" {
    const reserve = @import("glm5_dflash_reserve.zig");
    var cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    cfg.dflash.loaded = true;
    var mla_layers: usize = 0;
    for (0..cfg.num_hidden_layers) |l| mla_layers += @intFromBool(!cfg.isLinearLayer(@intCast(l)));
    const pool_row: usize = @as(usize, cfg.indexer_head_dim) * 2;
    for ([_]struct { bits: u64, ctx: u32 }{ .{ .bits = 8, .ctx = 1048576 }, .{ .bits = 6, .ctx = 1048576 }, .{ .bits = 16, .ctx = 524288 } }) |arm| {
        cfg.pinned_context = arm.ctx;
        const latent_row: usize = if (arm.bits == 16) @as(usize, cfg.mla_kv_lora_rank) * 2 else @import("glm5_latent.zig").rowBytes(cfg.mla_kv_lora_rank, @intCast(arm.bits));
        const parts = glm_bill.latentPartBytes(cfg.mla_kv_lora_rank, if (arm.bits == 16) 0 else @intCast(arm.bits), 2);
        for ([_]usize{ 16, 2008, 100000 }) |seq| {
            const max_tokens: u32 = @intCast(arm.ctx - seq);
            const lc = try reserve.capacity(seq, &parts);
            const pc = try reserve.capacity(seq / 4, &.{pool_row});
            const p = try reserve.plan(seq, lc, pc, &parts, cfg.indexer_head_dim, 2, seq + max_tokens + 3);
            const held: u64 = mla_layers * (lc * latent_row + pc * pool_row) + cfg.ssmCheckpointBytes();
            const peak = try reserve.statesPeak(mla_layers, p);
            // The generator's config copy is never pinned: it resolves its own, smaller context.
            var unpinned = cfg;
            unpinned.pinned_context = arm.ctx / 4;
            try std.testing.expect(peak <= glm_bill.dflashReserveBudget(&unpinned, seq, max_tokens, arm.bits, held));
        }
    }
}

test "GLM's DFlash2 reserve holds no more latent or pooled rows than its request bill's cache rows" {
    const reserve = @import("glm5_dflash_reserve.zig");
    var cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    defer cfg.deinit(std.testing.allocator);
    cfg.dflash.loaded = true;
    cfg.pinned_context = 1048576;
    var bad: usize = 0;
    for ([_]u64{ 16, 8, 6 }) |kv_bits| {
        const parts = glm_bill.latentPartBytes(cfg.mla_kv_lora_rank, if (kv_bits == 16) 0 else @intCast(kv_bits), 2);
        const pool_row: usize = @as(usize, cfg.indexer_head_dim) * 2;
        for ([_][2]usize{ .{ 1000, 1048 }, .{ 3000, 1096 }, .{ 2008, 2400 }, .{ 30000, 2768 } }) |shape| {
            const seq = shape[0];
            const max_tokens: u32 = @intCast(shape[1]);
            const lc = try reserve.capacity(seq, &parts);
            const pc = try reserve.capacity(seq / 4, &.{pool_row});
            const p = try reserve.plan(seq, lc, pc, &parts, cfg.indexer_head_dim, 2, seq + max_tokens + glm_bill.dflash_rows_past_end);
            const billed_rows = glm_bill.glmCacheRows(&cfg, seq, max_tokens, kv_bits);
            if (p.latent_capacity > billed_rows or p.pool_capacity * 4 > billed_rows) bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "a native GLM decode step's regrow, one buffer's old copy and tail, fits what the request's bill holds beyond its cache, at every prompt and reply" {
    var cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("../fixtures/glm5_config.json"));
    defer cfg.deinit(std.testing.allocator);
    cfg.dflash.loaded = false;
    // The pooled index grows a row per four tokens, so its row is a quarter of the latent buffers' widest part.
    const pool_row: u64 = @as(u64, cfg.indexer_head_dim) * 2 / 4;
    var short: usize = 0;
    for ([_]u32{ 1024, 65536, 1048576 }) |ctx| {
        cfg.pinned_context = ctx;
        for ([_]u64{ 16, 8, 6 }) |kv_bits| {
            const parts = glm_bill.latentPartBytes(cfg.mla_kv_lora_rank, if (kv_bits == 16) 0 else @intCast(kv_bits), 2);
            const row = @max(std.mem.max(u64, &parts), pool_row);
            for ([_][2]u64{ .{ 1, 4096 }, .{ 16, std.math.maxInt(u32) }, .{ 1000, 24 }, .{ 1023, 1 }, .{ 4000, 4000 }, .{ 32768, 32768 }, .{ 131072, 4096 }, .{ 500000, std.math.maxInt(u32) } }) |shape| {
                if (shape[0] >= ctx) continue;
                const max_tokens: u32 = @intCast(@min(shape[1], ctx - shape[0]));
                // Old copy and zero tail make up the grown buffer whole, at most the cache's final rows.
                const regrow = glm_bill.glmCacheRows(&cfg, shape[0], max_tokens, kv_bits) * row;
                const beyond = glm_bill.requestBill(&cfg, shape[0], max_tokens, kv_bits, 2048, .{}).? - glm_bill.glmCacheBytes(&cfg, shape[0], max_tokens, kv_bits) - bills_policy.slotRingBytes(&cfg, kv_bits);
                if (regrow > beyond) {
                    short += 1;
                    std.debug.print("ctx {d} kv{d} {d}+{d}: regrow {d} B, bill beyond the cache and its ring {d} B\n", .{ ctx, kv_bits, shape[0], max_tokens, regrow, beyond });
                }
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 0), short);
}

test "GLM affine INT8 NAX transient bill replaces A6 dense-once at 2048 and covers 512" {
    const t = std.testing;
    const affine_int8_nax = @import("../affine_int8_nax.zig");
    const glm5_model = @import("glm5_model.zig");
    var cfg = try model_parse.parseConfigFromJson(t.allocator, @embedFile("../fixtures/glm5_config.json"));
    defer cfg.deinit(t.allocator);

    const saved_override = affine_int8_nax.override;
    const saved_ref = glm5_model.reference_numerics;
    const saved_teacher = glm5_model.teacher;
    defer {
        affine_int8_nax.override = saved_override;
        glm5_model.reference_numerics = saved_ref;
        glm5_model.teacher = saved_teacher;
    }
    glm5_model.reference_numerics = false;
    glm5_model.teacher = false;

    const matrix_on = @import("sushi_exl3").device.forceMatrix(true);
    defer matrix_on.end();

    affine_int8_nax.override = true;
    const int8_2048 = try glm_bill.glm5AffinePrefillTransientBytes(&cfg, 2048, 2);
    const int8_512 = try glm_bill.glm5AffinePrefillTransientBytes(&cfg, 512, 2);
    const int8_128 = try glm_bill.glm5AffinePrefillTransientBytes(&cfg, 128, 2);
    const total_on_2048 = glm_bill.glm5TransientBytes(&cfg, 5000, 2048, 8);

    affine_int8_nax.override = false;
    const a6_2048 = try glm_bill.glm5AffinePrefillTransientBytes(&cfg, 2048, 2);
    const a6_512 = try glm_bill.glm5AffinePrefillTransientBytes(&cfg, 512, 2);
    const total_off_2048 = glm_bill.glm5TransientBytes(&cfg, 5000, 2048, 8);

    try t.expectEqual(@as(u64, 536_870_912), a6_2048);
    try t.expectEqual(@as(u64, 0), a6_512);
    try t.expect(int8_2048 > 0 and int8_2048 < a6_2048);
    try t.expect(int8_512 > 0 and int8_512 < int8_2048);
    try t.expectEqual(@as(u64, 0), int8_128);
    // Wave-3 producer fusion removes live BF16 SwiGLU, KDA norm-gate, and MLA qr buffers alongside A6 -> INT8.
    affine_int8_nax.override = true;
    const saved_2048 = glm_bill.glm5ProducerFusionSavedBytes(&cfg, 2048, 2);
    try t.expect(saved_2048 >= 50 * 1024 * 1024);
    try t.expectEqual((a6_2048 - int8_2048) + saved_2048, total_off_2048 - total_on_2048);
    affine_int8_nax.override = false;
    try t.expectEqual(@as(u64, 0), glm_bill.glm5ProducerFusionSavedBytes(&cfg, 2048, 2));

    // Tightened MLA-pending billing uses gs=128 halved xs and charges MLA q_lora + mla_v only on mla_pending
    // (1 of 2 pending layers on glm5_config.json), strictly below billing MLA on both pending layers.
    affine_int8_nax.override = true;
    const r: u64 = 2048;
    const hidden: u64 = cfg.hidden_size;
    const q_lora: u64 = cfg.mla_q_lora_rank;
    const kda_width: u64 = @as(u64, cfg.linear_num_value_heads) * cfg.linear_value_head_dim;
    const mla_v_width: u64 = @as(u64, cfg.num_attention_heads) * cfg.mla_v_head_dim;
    const ffn_k: u64 = @max(@as(u64, cfg.intermediate_size), @as(u64, cfg.moe_intermediate_size));
    const common = 2 * affine_int8_nax.scratchBytesForGroup(r, hidden, 128) + affine_int8_nax.scratchBytesForGroup(r, ffn_k, 128);
    const mla_extra = affine_int8_nax.scratchBytesForGroup(r, q_lora, 128) + affine_int8_nax.scratchBytesForGroup(r, mla_v_width, 128);
    const kda_extra = affine_int8_nax.scratchBytesForGroup(r, kda_width, 128);
    try t.expectEqual(2 * common + mla_extra + kda_extra, int8_2048);
    try t.expect(int8_2048 < 2 * (common + mla_extra));

    // FP8 trunk skips affine INT8 scratch; non-NAX GPU bills 0 for both arms.
    affine_int8_nax.override = true;
    var fp8_cfg = cfg;
    fp8_cfg.fp8_block128_trunk = true;
    try t.expectEqual(@as(u64, 0), try glm_bill.glm5AffinePrefillTransientBytes(&fp8_cfg, 2048, 2));

    const matrix_off = @import("sushi_exl3").device.forceMatrix(false);
    defer matrix_off.end();
    try t.expectEqual(@as(u64, 0), try glm_bill.glm5AffinePrefillTransientBytes(&cfg, 2048, 2));
}

test "GLM FP8 INT8 NAX scratch bill guards tail-merge cap cliffs, mla_v_width, and reference modes" {
    const t = std.testing;
    const fp8_block = @import("../fp8_block.zig");
    const fp8_int8_nax = @import("../fp8_int8_nax.zig");
    const glm5_model = @import("glm5_model.zig");
    var cfg = try model_parse.parseConfigFromJson(t.allocator, @embedFile("../fixtures/glm5_config.json"));
    defer cfg.deinit(t.allocator);
    cfg.fp8_block128_trunk = true;

    const saved_ov = fp8_int8_nax.block_override;
    const saved_max = fp8_int8_nax.block_max_m;
    const saved_ref_route = fp8_block.reference_route;
    const saved_ref_num = glm5_model.reference_numerics;
    const saved_teacher = glm5_model.teacher;
    defer {
        fp8_int8_nax.block_override = saved_ov;
        fp8_int8_nax.block_max_m = saved_max;
        fp8_block.reference_route = saved_ref_route;
        glm5_model.reference_numerics = saved_ref_num;
        glm5_model.teacher = saved_teacher;
    }
    fp8_int8_nax.block_override = null;
    fp8_block.reference_route = false;
    glm5_model.reference_numerics = false;
    glm5_model.teacher = false;

    const bf16_bytes: u64 = 576 * 1024 * 1024;
    {
        const matrix_on = @import("sushi_exl3").device.forceMatrix(true);
        defer matrix_on.end();

        try t.expect(fp8_int8_nax.takesBlock(256));
        fp8_int8_nax.block_max_m = std.math.maxInt(usize);
        const at_256 = glm_bill.glmFp8DequantScratchBytes(&cfg, 256, 2);
        const at_2048 = glm_bill.glmFp8DequantScratchBytes(&cfg, 2048, 2);
        try t.expect(at_256 > 0 and at_256 < 64 * 1024 * 1024);
        try t.expect(at_2048 > at_256 and at_2048 < bf16_bytes);

        // Widening MLA v_head_dim increases the billed INT8 scratch (`mla_v_width` is priced).
        var wide_mla = cfg;
        wide_mla.mla_v_head_dim = cfg.mla_v_head_dim * 2;
        try t.expect(glm_bill.glmFp8DequantScratchBytes(&wide_mla, 256, 2) > at_256);

        // Tail-merge cliff guard: a finite cap admitting 512 but not 512 + TAIL_MERGE_MAX retains BF16 dequant.
        fp8_int8_nax.block_max_m = 512;
        try t.expectEqual(bf16_bytes, glm_bill.glmFp8DequantScratchBytes(&cfg, 512, 2));
        fp8_int8_nax.block_max_m = std.math.maxInt(usize);

        // Reference and teacher modes must retain the full BF16 dequant bill.
        fp8_block.reference_route = true;
        try t.expectEqual(bf16_bytes, glm_bill.glmFp8DequantScratchBytes(&cfg, 2048, 2));
        fp8_block.reference_route = false;

        glm5_model.reference_numerics = true;
        try t.expectEqual(bf16_bytes, glm_bill.glmFp8DequantScratchBytes(&cfg, 2048, 2));
        glm5_model.reference_numerics = false;

        glm5_model.teacher = true;
        try t.expectEqual(bf16_bytes, glm_bill.glmFp8DequantScratchBytes(&cfg, 2048, 2));
        glm5_model.teacher = false;
    }
    {
        const matrix_off = @import("sushi_exl3").device.forceMatrix(false);
        defer matrix_off.end();
        try t.expect(!fp8_int8_nax.takesBlock(256));
        try t.expectEqual(bf16_bytes, glm_bill.glmFp8DequantScratchBytes(&cfg, 2048, 2));
        try t.expectEqual(@as(u64, 0), glm_bill.glm5ProducerFusionSavedBytes(&cfg, 2048, 2));
    }
}

test "GLM Wave-3 producer fusion reduces transient peak across affine and FP8 trunks and respects fallback gates" {
    const t = std.testing;
    const fp8_block = @import("../fp8_block.zig");
    const fp8_int8_nax = @import("../fp8_int8_nax.zig");
    const affine_int8_nax = @import("../affine_int8_nax.zig");
    const glm5_model = @import("glm5_model.zig");
    var cfg = try model_parse.parseConfigFromJson(t.allocator, @embedFile("../fixtures/glm5_config.json"));
    defer cfg.deinit(t.allocator);

    const saved_aff = affine_int8_nax.override;
    const saved_fp8 = fp8_int8_nax.block_override;
    const saved_fp8_max = fp8_int8_nax.block_max_m;
    const saved_gather_min = fp8_int8_nax.block_gather_min_avg_rows;
    const saved_ref_route = fp8_block.reference_route;
    const saved_ref_num = glm5_model.reference_numerics;
    const saved_teacher = glm5_model.teacher;
    defer {
        affine_int8_nax.override = saved_aff;
        fp8_int8_nax.block_override = saved_fp8;
        fp8_int8_nax.block_max_m = saved_fp8_max;
        fp8_int8_nax.block_gather_min_avg_rows = saved_gather_min;
        fp8_block.reference_route = saved_ref_route;
        glm5_model.reference_numerics = saved_ref_num;
        glm5_model.teacher = saved_teacher;
    }
    affine_int8_nax.override = null;
    fp8_int8_nax.block_override = null;
    fp8_int8_nax.block_max_m = std.math.maxInt(usize);
    fp8_int8_nax.block_gather_min_avg_rows = 8;
    fp8_block.reference_route = false;
    glm5_model.reference_numerics = false;
    glm5_model.teacher = false;

    const matrix_on = @import("sushi_exl3").device.forceMatrix(true);
    defer matrix_on.end();

    // Affine trunk: SwiGLU (2 * 2048 * 2048 * 2) + KDA gated (1 * 2048 * 8192 * 2) + MLA qr (1 * 2048 * 1536 * 2) = 54 MiB.
    const trunk_saved_2048: u64 = 54 * 1024 * 1024;
    const aff_saved_2048 = glm_bill.glm5ProducerFusionSavedBytes(&cfg, 2048, 2);
    const aff_saved_512 = glm_bill.glm5ProducerFusionSavedBytes(&cfg, 512, 2);
    try t.expectEqual(trunk_saved_2048, aff_saved_2048);
    try t.expectEqual(trunk_saved_2048 / 4, aff_saved_512);
    try t.expectEqual(@as(u64, 0), glm_bill.glm5ProducerFusionSavedBytes(&cfg, 128, 2));

    // FP8 trunk with non-FP8 routed experts (.bf16_individual, .exl3_k4) must get 0 routed-MoE credit.
    var fp8_bf16_exp = cfg;
    fp8_bf16_exp.fp8_block128_trunk = true;
    fp8_bf16_exp.expert_layout = .bf16_individual;
    try t.expectEqual(trunk_saved_2048, glm_bill.glm5ProducerFusionSavedBytes(&fp8_bf16_exp, 2048, 2));
    var fp8_exl3_exp = cfg;
    fp8_exl3_exp.fp8_block128_trunk = true;
    fp8_exl3_exp.expert_layout = .exl3_k4;
    try t.expectEqual(trunk_saved_2048, glm_bill.glm5ProducerFusionSavedBytes(&fp8_exl3_exp, 2048, 2));

    // FP8 trunk with .fp8_individual routed experts adds NET routed SwiGLU savings (BF16 act minus qa_act + offsets).
    var fp8_cfg = cfg;
    fp8_cfg.fp8_block128_trunk = true;
    fp8_cfg.expert_layout = .fp8_individual;
    const pool = @import("../tensor/pool_class.zig").poolBytes;
    const routed_2048: u64 = 2048 * @as(u64, fp8_cfg.num_experts_per_tok);
    const bf16_act: u64 = routed_2048 * @as(u64, fp8_cfg.moe_intermediate_size) * 2;
    const qa_act: u64 = fp8_int8_nax.scratchBytesBlock(routed_2048 + 16, fp8_cfg.moe_intermediate_size) +
        pool((@as(u64, fp8_cfg.num_experts) + 1) * 4);
    const want_fp8_saved = trunk_saved_2048 + 2 * (bf16_act -| qa_act);
    const fp8_saved_2048 = glm_bill.glm5ProducerFusionSavedBytes(&fp8_cfg, 2048, 2);
    try t.expectEqual(want_fp8_saved, fp8_saved_2048);
    try t.expect(fp8_saved_2048 > trunk_saved_2048 and fp8_saved_2048 < trunk_saved_2048 + 2 * bf16_act);

    // Tail-merge cliff guard: block_max_m admitting 512 but not 512 + TAIL_MERGE_MAX disables FP8 fusion credit.
    fp8_int8_nax.block_max_m = 512;
    try t.expectEqual(@as(u64, 0), glm_bill.glm5ProducerFusionSavedBytes(&fp8_cfg, 512, 2));
    fp8_int8_nax.block_max_m = std.math.maxInt(usize);
    // Gather avg-row guard: raising block_gather_min_avg_rows above 2048*top_k/E drops routed credit only.
    fp8_int8_nax.block_gather_min_avg_rows = 1000;
    try t.expectEqual(trunk_saved_2048, glm_bill.glm5ProducerFusionSavedBytes(&fp8_cfg, 2048, 2));
    fp8_int8_nax.block_gather_min_avg_rows = 8;

    // KDA FP8 scratch bills 4x s_hidden (1x shared q/k/v + 3x unshared fa/beta/ga).
    const s_hidden = fp8_int8_nax.scratchBytesBlock(2048, fp8_cfg.hidden_size);
    const kda_d: u64 = fp8_cfg.linear_key_head_dim;
    const kda_w: u64 = @as(u64, fp8_cfg.linear_num_value_heads) * kda_d;
    const kda_attn_min = 4 * s_hidden + 2 * fp8_int8_nax.scratchBytesBlock(2048, kda_d) + fp8_int8_nax.scratchBytesBlock(2048, kda_w);
    const ffn_min = s_hidden + fp8_int8_nax.scratchBytesBlock(2048, fp8_cfg.intermediate_size);
    try t.expect(glm_bill.glmFp8DequantScratchBytes(&fp8_cfg, 2048, 2) >= 2 * kda_attn_min + 2 * ffn_min);

    const fp8_transient_on = glm_bill.glm5TransientBytes(&fp8_cfg, 5000, 2048, 8);
    fp8_block.reference_route = true;
    try t.expectEqual(@as(u64, 0), glm_bill.glm5ProducerFusionSavedBytes(&fp8_cfg, 2048, 2));
    const fp8_transient_ref = glm_bill.glm5TransientBytes(&fp8_cfg, 5000, 2048, 8);
    try t.expect(fp8_transient_ref > fp8_transient_on + fp8_saved_2048);
    fp8_block.reference_route = false;

    // Reference numerics and teacher disable fusion savings on both trunks.
    glm5_model.reference_numerics = true;
    try t.expectEqual(@as(u64, 0), glm_bill.glm5ProducerFusionSavedBytes(&cfg, 2048, 2));
    try t.expectEqual(@as(u64, 0), glm_bill.glm5ProducerFusionSavedBytes(&fp8_cfg, 2048, 2));
    glm5_model.reference_numerics = false;
    glm5_model.teacher = true;
    try t.expectEqual(@as(u64, 0), glm_bill.glm5ProducerFusionSavedBytes(&cfg, 2048, 2));
    try t.expectEqual(@as(u64, 0), glm_bill.glm5ProducerFusionSavedBytes(&fp8_cfg, 2048, 2));
}
