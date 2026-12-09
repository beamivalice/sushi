// Unit tests for src/billing/ledger_plan.zig.
const std = @import("std");
const arch_config = @import("../arch/config.zig");
const settings_resolve = @import("../settings_resolve.zig");
const cooler_side = @import("../cooler_side.zig");
const model_mod = @import("../model.zig");
const launch_state = @import("../server_state.zig");
const ledger_plan = @import("ledger_plan.zig");
const testing = std.testing;
const ChunkBounds = ledger_plan.ChunkBounds;
const checkpointStrideBase = ledger_plan.checkpointStrideBase;
const chunkBeforeLoad = ledger_plan.chunkBeforeLoad;
const chunkBelowMinLine = ledger_plan.chunkBelowMinLine;
const expertStreamingPlannedSeq = ledger_plan.expertStreamingPlannedSeq;
const ledgerArch = ledger_plan.ledgerArch;
const ledgerBesideLoadBytesFor = ledger_plan.ledgerBesideLoadBytesFor;
const ledgerContext = ledger_plan.ledgerContext;
const ledgerDesiredBudgetFor = ledger_plan.ledgerDesiredBudgetFor;
const ledgerWindow = ledger_plan.ledgerWindow;
const loadChunkWithin = ledger_plan.loadChunkWithin;
const planReach = ledger_plan.planReach;
const prefillChunkBounds = ledger_plan.prefillChunkBounds;
const staticChunkCandidates = ledger_plan.staticChunkCandidates;
const staticChunkRefusalLine = ledger_plan.staticChunkRefusalLine;

test "a load's width sits inside its bounds: the max caps the sizer, a given min it cannot hold refuses by name" {
    const t = std.testing;
    const b = ChunkBounds{ .min = 1024, .max = 4096, .max_given = true, .min_given = true };
    try t.expectEqual(@as(u32, 512), loadChunkWithin(b, 512).refused.fits);
    try t.expectEqual(@as(u32, 1024), loadChunkWithin(b, 512).refused.min);
    try t.expectEqual(@as(u32, 2048), loadChunkWithin(b, 2048).chunk);
    try t.expectEqual(@as(u32, 4096), loadChunkWithin(b, 8192).chunk);
    // An omitted min never refuses: the sizer is already at its floor.
    const quiet = ChunkBounds{ .min = 512, .max = 4096 };
    try t.expectEqual(@as(u32, 512), loadChunkWithin(quiet, 512).chunk);
    var buf: [256]u8 = undefined;
    try t.expectEqualStrings("[prefill] --prefill-chunk-min 1024 is above the 512 rows this load's memory sizes its prefill chunk to; lower --prefill-chunk-min to at most 512, or remove it", chunkBelowMinLine(&buf, 512, 1024, false));
    try t.expectEqualStrings("[prefill] model-settings.json prefill_chunk_min 1024 is above the 512 rows this load's memory sizes its prefill chunk to; lower the model's prefill_chunk_min to at most 512, or remove it", chunkBelowMinLine(&buf, 512, 1024, true));
}

test "a narrowest-chunk refusal one byte short of the free memory names a need above what it says is free" {
    const free: u64 = 1024 << 20;
    var buf: [256]u8 = undefined;
    const line = staticChunkRefusalLine(&buf, 4096, free + 1, free, .auto, .measured);
    try std.testing.expectEqualStrings("[prefill] the load cannot hold its narrowest prefill chunk: 4096 rows need 1025 MB beside the context, and 1024 MB is free; lower --prefill-chunk-min", line);
}

test "bills_ledger: staticChunkCandidates filters rungs descending within bounds" {
    var buf: [settings_resolve.static_chunk_rungs.len]u32 = undefined;
    try testing.expectEqualSlices(u32, &.{ 4096, 2048, 1024 }, staticChunkCandidates(.{ .min = 1024, .max = 4096 }, &buf));
    try testing.expectEqualSlices(u32, &.{512}, staticChunkCandidates(.{ .min = 512, .max = 512 }, &buf));
    try testing.expectEqualSlices(u32, &.{ 8192, 4096, 2048, 1024, 512 }, staticChunkCandidates(.{ .min = 512, .max = 8192 }, &buf));
}

test "bills_ledger: ledgerWindow keeps serve default for auto context and honors explicit ctx_size up to contextCap" {
    const saved_ctx = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved_ctx;
    launch_state.server_config.max_context_size = 0;

    var cfg = model_mod.ModelConfig{ .max_position_embeddings = 1_048_576 };
    try testing.expectEqual(@as(u32, 1_048_576), ledgerWindow(&cfg));
    cfg.serve_defaults.context = 1_000_000;
    // Omitted --ctx-size / ctx_size stays at serve_defaults.context (1,000,000).
    try testing.expectEqual(@as(u32, 1_000_000), ledgerWindow(&cfg));
    try testing.expectEqual(@as(u32, 1_000_000), planReach(&cfg));

    // Explicit --ctx-size between serve_defaults.context and contextCap is honored and planned to that reach.
    launch_state.server_config.max_context_size = 1_048_576;
    try testing.expectEqual(@as(u32, 1_048_576), ledgerWindow(&cfg));
    try testing.expectEqual(@as(u32, 1_048_576), planReach(&cfg));

    launch_state.server_config.max_context_size = 1_024_000;
    try testing.expectEqual(@as(u32, 1_024_000), ledgerWindow(&cfg));
    try testing.expectEqual(@as(u32, 1_024_000), planReach(&cfg));

    // Explicit --ctx-size above contextCap still clamps to contextCap (never exceeds model window).
    launch_state.server_config.max_context_size = 2_000_000;
    try testing.expectEqual(@as(u32, 1_048_576), ledgerWindow(&cfg));
    try testing.expectEqual(@as(u32, 1_048_576), planReach(&cfg));

    // model-settings.json ctx_size above serve_defaults.context is likewise honored up to contextCap.
    launch_state.server_config.max_context_size = 0;
    cfg.overrides.ctx = 1_048_576;
    try testing.expectEqual(@as(u32, 1_048_576), ledgerWindow(&cfg));
    try testing.expectEqual(@as(u32, 1_048_576), planReach(&cfg));

    // max_kv_tokens still bounds contextCap and ledgerWindow.
    cfg.max_kv_tokens = 1_020_000;
    try testing.expectEqual(@as(u32, 1_020_000), ledgerWindow(&cfg));
    try testing.expectEqual(@as(u32, 1_020_000), planReach(&cfg));
}

test "bills_ledger: ledgerBesideLoadBytesFor and ledgerDesiredBudgetFor are zero/held-only off the ledger" {
    var cfg = model_mod.ModelConfig{ .model_type = "glm5_next", .max_position_embeddings = 65_536 };
    try testing.expect(!ledgerArch(&cfg));
    try testing.expectEqual(@as(u64, 0), ledgerBesideLoadBytesFor(&cfg, 128 << 20));
    try testing.expectEqual(@as(u64, 10 << 30), ledgerDesiredBudgetFor(&cfg, 10 << 30, 128 << 20));
}

test "bills_ledger: planReach caps at contextCap on small fixtures and floors at two chunks on long contexts" {
    const saved_ctx = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved_ctx;
    launch_state.server_config.max_context_size = 0;

    // Small-context fixture (max_pos = 128): must never overshoot contextCap even when chunk_cap is larger.
    var small = model_mod.ModelConfig{ .model_type = "step5_vl", .max_position_embeddings = 128 };
    try testing.expectEqual(@as(u32, 128), planReach(&small));
    small.overrides.ctx = 64;
    try testing.expectEqual(@as(u32, 128), planReach(&small));

    // Long-context model with narrow manual ctx and bounded chunk_max=1024: must floor at 2*1024 + 128 = 2176
    // (or warmReach if larger) while remaining <= contextCap.
    var long = model_mod.ModelConfig{ .model_type = "step5_vl", .max_position_embeddings = 65_536 };
    long.overrides.ctx = 512;
    long.overrides.prefill_chunk_max = 1024;
    const reach_long = planReach(&long);
    try testing.expect(reach_long >= 2 * 1024 + 128);
    try testing.expect(reach_long <= 65_536);

    // Manual ctx larger than floor is preserved up to contextCap.
    long.overrides.ctx = 16_384;
    try testing.expectEqual(@as(u32, 16_384), planReach(&long));
}

test "issue #469: expertStreamingPlannedSeq honors session-pinned context on streamed loads and chunkBeforeLoad honors --prefill-chunk-max" {
    const saved_ctx = launch_state.server_config.max_context_size;
    const saved_max = settings_resolve.launch.prefill_chunk_max;
    defer {
        launch_state.server_config.max_context_size = saved_ctx;
        settings_resolve.launch.prefill_chunk_max = saved_max;
    }
    launch_state.server_config.max_context_size = 0;
    settings_resolve.launch.prefill_chunk_max = null;

    var cfg = model_mod.ModelConfig{
        .model_type = "qwen4_exp",
        .max_position_embeddings = 1_048_576,
        .expert_streaming = true,
    };

    // Unpinned streamed load defaults to 65536.
    try testing.expectEqual(@as(u64, 65_536), expertStreamingPlannedSeq(&cfg));

    // Session-pinned streamed reload (D89): must reserve full pinned_context, matching ledgerContext.
    cfg.pinned_context = 200_000;
    try testing.expectEqual(@as(u64, 200_000), expertStreamingPlannedSeq(&cfg));
    try testing.expectEqual(@as(u32, 200_000), ledgerContext(&cfg, 65_536).tokens);

    // Explicit --prefill-chunk-max narrows or widens chunkBeforeLoad; unflagged stays at the default ceiling (8192).
    const default_cap: u64 = @min(arch_config.staticChunkMax(&cfg), settings_resolve.chunk_rung_top);
    try testing.expectEqual(default_cap, chunkBeforeLoad(&cfg));
    settings_resolve.launch.prefill_chunk_max = 16384;
    try testing.expectEqual(@as(u64, 16384), chunkBeforeLoad(&cfg));
    settings_resolve.launch.prefill_chunk_max = 1024;
    try testing.expectEqual(@as(u64, 1024), chunkBeforeLoad(&cfg));
    settings_resolve.launch.prefill_chunk_max = null;
    cfg.overrides.prefill_chunk_max = 2048;
    try testing.expectEqual(@as(u64, 2048), chunkBeforeLoad(&cfg));

    // Refused chunk bounds (non-rung max or min > max) must fall back to default_cap without panicking,
    // and off-ledger archs with staticChunkMax == 0 must stay at 0 even when b.max_given is true.
    const saved_min = settings_resolve.launch.prefill_chunk_min;
    defer settings_resolve.launch.prefill_chunk_min = saved_min;
    settings_resolve.launch.prefill_chunk_min = null;
    cfg.overrides.prefill_chunk_max = 777; // not on static_chunk_rungs -> .refused
    try testing.expectEqual(default_cap, chunkBeforeLoad(&cfg));
    cfg.overrides.prefill_chunk_max = 1024;
    cfg.overrides.prefill_chunk_min = 2048; // min > max -> .refused
    try testing.expectEqual(default_cap, chunkBeforeLoad(&cfg));
    cfg.overrides.prefill_chunk_min = null;
    cfg.overrides.prefill_chunk_max = 1024;

    var off_ledger = model_mod.ModelConfig{ .model_type = "glm5_next", .max_position_embeddings = 65_536 };
    off_ledger.overrides.prefill_chunk_max = 2048;
    try testing.expectEqual(@as(u64, 0), chunkBeforeLoad(&off_ledger));

    // Min-only setting (`--prefill-chunk-min 4096`) keeps pre-load width aligned with prefillChunkBounds
    // (widening to 8192 on DeepSeek Cooler), while an explicit --prefill-chunk-max still pins it.
    if (comptime @hasField(arch_config.Tag, "dsv41")) {
        var ds_cfg = model_mod.ModelConfig{
            .model_type = "deepseek_v41",
            .max_position_embeddings = 1_000_000,
            .expert_streaming = true,
            .dsv41 = .{},
        };
        cooler_side.forTest(&ds_cfg, true);
        const status_mod = @import("../status.zig");
        const saved_mem = status_mod.total_mem_override;
        defer status_mod.total_mem_override = saved_mem;
        status_mod.total_mem_override = 128 * (@as(u64, 1) << 30);
        ds_cfg.overrides.prefill_chunk_min = 4096;
        ds_cfg.overrides.prefill_chunk_max = null;
        var bbuf: [128]u8 = undefined;
        const pick = prefillChunkBounds(&bbuf, &ds_cfg);
        try testing.expect(pick.bounds.raised_by_min);
        try testing.expectEqual(@as(u32, 8192), pick.bounds.max);
        try testing.expectEqual(@as(u64, pick.bounds.max), chunkBeforeLoad(&ds_cfg));
        try testing.expectEqual(@as(u32, 8192), checkpointStrideBase(&ds_cfg));

        ds_cfg.overrides.prefill_chunk_max = 4096;
        const pinned = prefillChunkBounds(&bbuf, &ds_cfg);
        try testing.expectEqual(@as(u32, 4096), pinned.bounds.max);
        try testing.expectEqual(@as(u64, 4096), chunkBeforeLoad(&ds_cfg));
        try testing.expectEqual(@as(u32, 4096), checkpointStrideBase(&ds_cfg));
    }
}
