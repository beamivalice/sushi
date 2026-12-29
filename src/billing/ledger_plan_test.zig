// Unit tests for src/billing/ledger_plan.zig.
const std = @import("std");
const arch_config = @import("../arch/config.zig");
const settings_resolve = @import("../settings_resolve.zig");
const model_mod = @import("../model.zig");
const launch_state = @import("../runtime_state.zig");
const test_note = @import("../test_note.zig");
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
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    launch_state.shared().server_config.max_context_size = 0;

    var cfg = model_mod.ModelConfig{ .max_position_embeddings = 1_048_576 };
    try testing.expectEqual(@as(u32, 1_048_576), ledgerWindow(&cfg));
    cfg.serve_defaults.context = 1_000_000;
    // Omitted --ctx-size / ctx_size stays at serve_defaults.context (1,000,000).
    try testing.expectEqual(@as(u32, 1_000_000), ledgerWindow(&cfg));
    try testing.expectEqual(@as(u32, 1_000_000), planReach(&cfg));

    // Explicit --ctx-size between serve_defaults.context and contextCap is honored and planned to that reach.
    launch_state.shared().server_config.max_context_size = 1_048_576;
    try testing.expectEqual(@as(u32, 1_048_576), ledgerWindow(&cfg));
    try testing.expectEqual(@as(u32, 1_048_576), planReach(&cfg));

    launch_state.shared().server_config.max_context_size = 1_024_000;
    try testing.expectEqual(@as(u32, 1_024_000), ledgerWindow(&cfg));
    try testing.expectEqual(@as(u32, 1_024_000), planReach(&cfg));

    // Explicit --ctx-size above contextCap still clamps to contextCap (never exceeds model window).
    launch_state.shared().server_config.max_context_size = 2_000_000;
    try testing.expectEqual(@as(u32, 1_048_576), ledgerWindow(&cfg));
    try testing.expectEqual(@as(u32, 1_048_576), planReach(&cfg));

    // model-settings.json ctx_size above serve_defaults.context is likewise honored up to contextCap.
    launch_state.shared().server_config.max_context_size = 0;
    cfg.overrides.ctx = 1_048_576;
    try testing.expectEqual(@as(u32, 1_048_576), ledgerWindow(&cfg));
    try testing.expectEqual(@as(u32, 1_048_576), planReach(&cfg));

    // max_kv_tokens still bounds contextCap and ledgerWindow.
    cfg.max_kv_tokens = 1_020_000;
    try testing.expectEqual(@as(u32, 1_020_000), ledgerWindow(&cfg));
    try testing.expectEqual(@as(u32, 1_020_000), planReach(&cfg));
}

test "bills_ledger: ledgerBesideLoadBytesFor and ledgerDesiredBudgetFor are zero/held-only off the ledger" {
    var cfg = model_mod.ModelConfig{ .model_type = "unserved_arch", .max_position_embeddings = 65_536 };
    try testing.expect(!ledgerArch(&cfg));
    try testing.expectEqual(@as(u64, 0), ledgerBesideLoadBytesFor(&cfg, 128 << 20));
    try testing.expectEqual(@as(u64, 10 << 30), ledgerDesiredBudgetFor(&cfg, 10 << 30, 128 << 20));
}

test "issue #469: expertStreamingPlannedSeq honors session-pinned context on streamed loads and chunkBeforeLoad honors --prefill-chunk-max" {
    try test_note.needArchs(&.{"qwen4"});
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    const saved_max = settings_resolve.shared().launch.prefill_chunk_max;
    defer {
        launch_state.shared().server_config.max_context_size = saved_ctx;
        settings_resolve.shared().launch.prefill_chunk_max = saved_max;
    }
    launch_state.shared().server_config.max_context_size = 0;
    settings_resolve.shared().launch.prefill_chunk_max = null;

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
    settings_resolve.shared().launch.prefill_chunk_max = 16384;
    try testing.expectEqual(@as(u64, 16384), chunkBeforeLoad(&cfg));
    settings_resolve.shared().launch.prefill_chunk_max = 1024;
    try testing.expectEqual(@as(u64, 1024), chunkBeforeLoad(&cfg));
    settings_resolve.shared().launch.prefill_chunk_max = null;
    cfg.overrides.prefill_chunk_max = 2048;
    try testing.expectEqual(@as(u64, 2048), chunkBeforeLoad(&cfg));

    // Refused chunk bounds (non-rung max or min > max) must fall back to default_cap without panicking,
    // and off-ledger archs with staticChunkMax == 0 must stay at 0 even when b.max_given is true.
    const saved_min = settings_resolve.shared().launch.prefill_chunk_min;
    defer settings_resolve.shared().launch.prefill_chunk_min = saved_min;
    settings_resolve.shared().launch.prefill_chunk_min = null;
    cfg.overrides.prefill_chunk_max = 777; // not on static_chunk_rungs -> .refused
    try testing.expectEqual(default_cap, chunkBeforeLoad(&cfg));
    cfg.overrides.prefill_chunk_max = 1024;
    cfg.overrides.prefill_chunk_min = 2048; // min > max -> .refused
    try testing.expectEqual(default_cap, chunkBeforeLoad(&cfg));
    cfg.overrides.prefill_chunk_min = null;
    cfg.overrides.prefill_chunk_max = 1024;

    var off_ledger = model_mod.ModelConfig{ .model_type = "unserved_arch", .max_position_embeddings = 65_536 };
    off_ledger.overrides.prefill_chunk_max = 2048;
    try testing.expectEqual(@as(u64, 0), chunkBeforeLoad(&off_ledger));

    // Min-only setting (`--prefill-chunk-min 4096`) keeps pre-load width aligned with prefillChunkBounds
    // (widening to 8192 on DeepSeek Cooler), while an explicit --prefill-chunk-max still pins it.
    if (comptime @hasField(arch_config.Tag, "dsv41")) {
        const DsvOwn = @import("../arch/registry.zig").Mod(.dsv41).OwnConfig;
        var ds_cfg = (model_mod.ModelConfig{
            .model_type = "deepseek_v41",
            .max_position_embeddings = 1_000_000,
            .expert_streaming = true,
        }).withOwnConfig(DsvOwn{});
        const status_mod = @import("../status.zig");
        const saved_mem = status_mod.shared().total_mem_override;
        defer status_mod.shared().total_mem_override = saved_mem;
        status_mod.shared().total_mem_override = 128 * (@as(u64, 1) << 30);
        ds_cfg.overrides.prefill_chunk_min = 4096;
        ds_cfg.overrides.prefill_chunk_max = null;
        var bbuf: [128]u8 = undefined;
        const pick = prefillChunkBounds(&bbuf, &ds_cfg);
        try testing.expect(pick.bounds.raised_by_min);
        try testing.expectEqual(@as(u32, 8192), pick.bounds.max);
        try testing.expectEqual(@as(u64, pick.bounds.max), chunkBeforeLoad(&ds_cfg));
        try testing.expectEqual(@as(u32, 8192), checkpointStrideBase(&ds_cfg));

        status_mod.shared().total_mem_override = 256 * (@as(u64, 1) << 30);
        const pick_256 = prefillChunkBounds(&bbuf, &ds_cfg);
        try testing.expect(pick_256.bounds.raised_by_min);
        try testing.expectEqual(@as(u32, 8192), pick_256.bounds.max);
        try testing.expectEqual(@as(u64, pick_256.bounds.max), chunkBeforeLoad(&ds_cfg));
        try testing.expectEqual(@as(u32, 8192), checkpointStrideBase(&ds_cfg));

        ds_cfg.overrides.prefill_chunk_max = 4096;
        const pinned = prefillChunkBounds(&bbuf, &ds_cfg);
        try testing.expectEqual(@as(u32, 4096), pinned.bounds.max);
        try testing.expectEqual(@as(u64, 4096), chunkBeforeLoad(&ds_cfg));
        try testing.expectEqual(@as(u32, 4096), checkpointStrideBase(&ds_cfg));
    }
}

test "bills_ledger: chooseLedgerPrefillChunk probes b.max first and skips b.min when b.max fits at full ceiling" {
    if (comptime !@hasField(arch_config.Tag, "dsv41")) return;
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    launch_state.shared().server_config.max_context_size = 0;

    const DsvOwn = @import("../arch/registry.zig").Mod(.dsv41).OwnConfig;
    var cfg = (model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .max_position_embeddings = 1_000_000,
        .serve_defaults = .{ .context = 262_144 },
        .max_concurrent = 1,
    }).withOwnConfig(DsvOwn{
        .layers = 32,
        .heads = 16,
        .head_dim = 128,
        .rope_dim = 64,
        .window = 4096,
        .kv_sources = (@as(u64, 1) << 32) - 1,
    });

    const bills_policy = @import("policy.zig");
    const kv = bills_policy.defaultKvBits(&cfg);
    const bounds: ChunkBounds = .{ .min = 8192, .max = 16384 };
    const t_max = ledger_plan.ledgerTermsAt(&cfg, kv, bounds.max).?;
    const t_min = ledger_plan.ledgerTermsAt(&cfg, kv, bounds.min).?;
    const auto_win = ledger_plan.ledgerAutoWindow(&cfg);

    const SpyArena = struct {
        calls: [16]u32 = undefined,
        n: usize = 0,
        base: u64 = 512 << 20,
        per_row: u64 = 128 << 10,

        fn arenaBytes(self: *const @This(), chunk: u32) u64 {
            return self.base + @as(u64, chunk) * self.per_row;
        }

        pub fn of(self: *@This(), chunk: u32) anyerror!u64 {
            self.calls[self.n] = chunk;
            self.n += 1;
            return self.arenaBytes(chunk);
        }

        fn reset(self: *@This()) void {
            self.n = 0;
        }
    };

    var spy = SpyArena{};
    const a_max = spy.arenaBytes(16384);
    const a_min = spy.arenaBytes(8192);

    // 1a. Auto context, conc=1, roomy box: b.max fits full auto_window -> probes ONLY b.max (1 call, never b.min).
    {
        spy.reset();
        const room = a_max + t_max.at(auto_win);
        const pick = try ledger_plan.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = room, .arena = &spy });
        try testing.expectEqual(@as(u32, 16384), pick.chunk);
        try testing.expectEqualSlices(u32, &.{16384}, spy.calls[0..spy.n]);
    }

    // 1b. Auto context, conc>1, roomy box: b.max fits max(t(auto_win), conc*t(floor)) -> probes ONLY b.max (1 call).
    {
        cfg.max_concurrent = 4;
        defer cfg.max_concurrent = 1;
        spy.reset();
        const floor = @min(@as(u64, auto_win), ledger_plan.AUTO_CONC_FLOOR_TOKENS);
        const need = @max(t_max.at(auto_win), 4 * t_max.at(floor));
        const pick = try ledger_plan.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = a_max + need, .arena = &spy });
        try testing.expectEqual(@as(u32, 16384), pick.chunk);
        try testing.expectEqualSlices(u32, &.{16384}, spy.calls[0..spy.n]);
    }

    // 1c. Explicit --ctx-size, roomy box: b.max fits -> probes ONLY b.max (1 call, never b.min).
    {
        launch_state.shared().server_config.max_context_size = 65_536;
        defer launch_state.shared().server_config.max_context_size = 0;
        spy.reset();
        const room = a_max + t_max.at(65_536);
        const pick = try ledger_plan.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = room, .arena = &spy });
        try testing.expectEqual(@as(u32, 16384), pick.chunk);
        try testing.expectEqualSlices(u32, &.{16384}, spy.calls[0..spy.n]);
    }

    // 2. Tight memory (reduced auto context < auto_window): b.max sacrifices context tokens vs b.min,
    // so it falls back to probing b.min (never probing b.max twice!) and picks b.min identically to before.
    {
        spy.reset();
        const reduced_tokens: u64 = 65_536;
        // Room gives exactly `reduced_tokens` beside `a_min`, leaving less than `reduced_tokens` beside `a_max`.
        const tight_room = a_min + t_min.at(reduced_tokens);
        try testing.expect(a_max + t_max.at(reduced_tokens) > tight_room);
        const pick = try ledger_plan.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = tight_room, .arena = &spy });
        try testing.expectEqual(@as(u32, 8192), pick.chunk);
        // Probed b.max once, then b.min once (never re-probed b.max in the loop).
        try testing.expectEqualSlices(u32, &.{ 16384, 8192 }, spy.calls[0..spy.n]);
    }

    // 2b. Tight memory (reduced auto context < auto_window) where b.max has identical arena to b.min:
    // b.max still wins at the reduced context after falling back to b.min, without re-probing b.max.
    {
        var flat_spy = SpyArena{ .base = 512 << 20, .per_row = 0 };
        const reduced_tokens: u64 = 65_536;
        const flat_room = flat_spy.arenaBytes(8192) + t_min.at(reduced_tokens);
        try testing.expect(flat_spy.arenaBytes(16384) + t_max.at(auto_win) > flat_room);
        const pick = try ledger_plan.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = flat_room, .arena = &flat_spy });
        try testing.expectEqual(@as(u32, 16384), pick.chunk);
        try testing.expectEqualSlices(u32, &.{ 16384, 8192 }, flat_spy.calls[0..flat_spy.n]);
    }

    // 3a. OOM / room too small for even 1 token at b.min -> refuses identically with exact needed/free/context.
    {
        spy.reset();
        const tiny_room = a_min + t_min.at(1) - 1;
        const pick = try ledger_plan.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = tiny_room, .arena = &spy });
        try testing.expectEqual(ledger_plan.ContextSource.auto, pick.refused.context);
        try testing.expectEqual(@as(u32, 8192), pick.refused.min);
        try testing.expectEqual(a_min + t_min.at(1), pick.refused.needed);
        try testing.expectEqual(tiny_room, pick.refused.free);
        try testing.expectEqualSlices(u32, &.{ 16384, 8192 }, spy.calls[0..spy.n]);
    }

    // 3b. Explicit --ctx-size where b.max does not fit, intermediate rung fits -> probes descending without touching b.min.
    {
        launch_state.shared().server_config.max_context_size = 65_536;
        defer launch_state.shared().server_config.max_context_size = 0;
        const wide_bounds: ChunkBounds = .{ .min = 512, .max = 16384 };
        const t_4096 = ledger_plan.ledgerTermsAt(&cfg, kv, 4096).?;
        const a_4096 = spy.arenaBytes(4096);
        const room = a_4096 + t_4096.at(65_536);
        spy.reset();
        const pick = try ledger_plan.chooseLedgerPrefillChunk(&cfg, wide_bounds, .{ .room = room, .arena = &spy });
        try testing.expectEqual(@as(u32, 4096), pick.chunk);
        try testing.expectEqualSlices(u32, &.{ 16384, 8192, 4096 }, spy.calls[0..spy.n]);
    }

    // 3c. Explicit --ctx-size with conc > 1 where room fits 1 request at b.min but not conc requests -> stays at b.min.
    {
        cfg.max_concurrent = 4;
        defer cfg.max_concurrent = 1;
        launch_state.shared().server_config.max_context_size = 65_536;
        defer launch_state.shared().server_config.max_context_size = 0;
        const room = a_min + t_min.at(65_536);
        spy.reset();
        const pick = try ledger_plan.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = room, .arena = &spy });
        try testing.expectEqual(@as(u32, 8192), pick.chunk);
        try testing.expectEqualSlices(u32, &.{ 16384, 8192 }, spy.calls[0..spy.n]);
    }

    // 4a. b.min == b.max (cands.len == 1) -> probes b.min once.
    {
        const single: ChunkBounds = .{ .min = 8192, .max = 8192 };
        spy.reset();
        const pick = try ledger_plan.chooseLedgerPrefillChunk(&cfg, single, .{ .room = a_min + t_min.at(auto_win), .arena = &spy });
        try testing.expectEqual(@as(u32, 8192), pick.chunk);
        try testing.expectEqualSlices(u32, &.{8192}, spy.calls[0..spy.n]);
    }

    // 4b. Auto context with room == 0 or auto_window == 0 -> skips c_top probe entirely, probes only b.min, refuses.
    {
        spy.reset();
        const pick_zero = try ledger_plan.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = 0, .arena = &spy });
        try testing.expectEqual(ledger_plan.ContextSource.auto, pick_zero.refused.context);
        try testing.expectEqualSlices(u32, &.{8192}, spy.calls[0..spy.n]);

        var zero_win_cfg = cfg;
        zero_win_cfg.serve_defaults.context = 0;
        zero_win_cfg.max_position_embeddings = 0;
        spy.reset();
        const pick_win0 = try ledger_plan.chooseLedgerPrefillChunk(&zero_win_cfg, bounds, .{ .room = a_max + t_max.at(65_536), .arena = &spy });
        try testing.expectEqual(ledger_plan.ContextSource.auto, pick_win0.refused.context);
        try testing.expectEqualSlices(u32, &.{8192}, spy.calls[0..spy.n]);
    }

    // 4c. `.setting` (`overrides.ctx`) and `.pinned` (`pinned_context`) sources: probe ONLY b.max when roomy.
    {
        var setting_cfg = cfg;
        setting_cfg.overrides.ctx = 65_536;
        spy.reset();
        const pick_s = try ledger_plan.chooseLedgerPrefillChunk(&setting_cfg, bounds, .{ .room = a_max + t_max.at(65_536), .arena = &spy });
        try testing.expectEqual(@as(u32, 16384), pick_s.chunk);
        try testing.expectEqualSlices(u32, &.{16384}, spy.calls[0..spy.n]);

        var pinned_cfg = cfg;
        pinned_cfg.pinned_context = 65_536;
        spy.reset();
        const pick_p = try ledger_plan.chooseLedgerPrefillChunk(&pinned_cfg, bounds, .{ .room = a_max + t_max.at(65_536), .arena = &spy });
        try testing.expectEqual(@as(u32, 16384), pick_p.chunk);
        try testing.expectEqualSlices(u32, &.{16384}, spy.calls[0..spy.n]);
    }
}

test "bills_ledger: chooseLedgerPrefillChunk deducts the kv_offload slab once and stays monotonic across the b.max-first and b.min probes" {
    if (comptime !@hasField(arch_config.Tag, "dsv41")) return;
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    launch_state.shared().server_config.max_context_size = 0;

    const DsvOwn = @import("../arch/registry.zig").Mod(.dsv41).OwnConfig;
    var cfg = (model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .max_position_embeddings = 1_000_000,
        .serve_defaults = .{ .context = 262_144 },
        .max_concurrent = 1,
    }).withOwnConfig(DsvOwn{
        .layers = 32,
        .heads = 16,
        .head_dim = 128,
        .rope_dim = 64,
        .window = 4096,
        .kv_sources = (@as(u64, 1) << 32) - 1,
    });

    const bills_policy = @import("policy.zig");
    const kv = bills_policy.defaultKvBits(&cfg);
    const bounds: ChunkBounds = .{ .min = 8192, .max = 16384 };
    const t_max = ledger_plan.ledgerTermsAt(&cfg, kv, bounds.max).?;
    const t_min = ledger_plan.ledgerTermsAt(&cfg, kv, bounds.min).?;
    const auto_win = ledger_plan.ledgerAutoWindow(&cfg);

    const Arena = struct {
        calls: [64]u32 = undefined,
        n: usize = 0,
        fn arenaBytes(chunk: u32) u64 {
            return (512 << 20) + @as(u64, chunk) * (128 << 10);
        }
        pub fn of(self: *@This(), chunk: u32) anyerror!u64 {
            self.calls[self.n] = chunk;
            self.n += 1;
            return arenaBytes(chunk);
        }
    };

    const slab: u64 = 3 << 30;
    const lo = Arena.arenaBytes(8192) + t_min.at(1) -| 1;
    const hi = Arena.arenaBytes(16384) + t_max.at(auto_win) + 1;
    const steps: u64 = 96;
    var prev: u32 = 0;
    var i: u64 = 0;
    while (i <= steps) : (i += 1) {
        const room_with_slab = lo + (hi - lo) * i / steps + slab;
        var spy_slab = Arena{};
        var spy_plain = Arena{};
        const with_slab = try ledger_plan.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = room_with_slab, .arena = &spy_slab, .kv_slab = slab });
        const plain = try ledger_plan.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = room_with_slab - slab, .arena = &spy_plain });
        // Deducting the slab is exactly a smaller room: same pick, same probe order (b.max first, then b.min).
        try testing.expectEqual(std.meta.activeTag(plain), std.meta.activeTag(with_slab));
        try testing.expectEqualSlices(u32, spy_plain.calls[0..spy_plain.n], spy_slab.calls[0..spy_slab.n]);
        const chunk: u32 = switch (with_slab) {
            .chunk => |c| c,
            .refused => 0,
        };
        // Monotonic in room: a bigger room never picks a narrower chunk or flips back to a refusal.
        try testing.expect(chunk >= prev);
        prev = chunk;
        // An un-deducted slab must never be mistaken for room: the same room with no slab deduction is no narrower.
        var spy_free = Arena{};
        const undeducted = try ledger_plan.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = room_with_slab, .arena = &spy_free });
        const undeducted_chunk: u32 = switch (undeducted) {
            .chunk => |c| c,
            .refused => 0,
        };
        try testing.expect(undeducted_chunk >= chunk);
    }
    try testing.expectEqual(@as(u32, 16384), prev);

    // A slab as large as the whole room leaves nothing: refused by name, never a panic on the underflow.
    var spy_all = Arena{};
    const all = try ledger_plan.chooseLedgerPrefillChunk(&cfg, bounds, .{ .room = slab, .arena = &spy_all, .kv_slab = slab * 2 });
    try testing.expectEqual(ledger_plan.ContextSource.auto, all.refused.context);
    try testing.expectEqual(@as(u64, 0), all.refused.free);
}

test "issue #1156: chooseLedgerPrefillChunk streamed auto-ctx prefers preferred chunk rungs over >64k auto-ctx, stays monotonic, preserves resident behavior, and formats wider-chunk slot hint" {
    if (comptime !@hasField(arch_config.Tag, "dsv41")) return;
    const bills_root = @import("root.zig");
    const bills_policy = @import("policy.zig");
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    launch_state.shared().server_config.max_context_size = 0;

    const MiB: u64 = 1 << 20;
    const DsvOwn = @import("../arch/registry.zig").Mod(.dsv41).OwnConfig;
    var base_cfg = (model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .max_position_embeddings = 1_048_576,
        .serve_defaults = .{ .context = 1_000_000 },
        .max_concurrent = 1,
    }).withOwnConfig(DsvOwn{
        .layers = 32,
        .heads = 16,
        .head_dim = 128,
        .rope_dim = 64,
        .window = 4096,
        .kv_sources = (@as(u64, 1) << 32) - 1,
    });

    const kv = bills_policy.defaultKvBits(&base_cfg);
    const bounds: ChunkBounds = .{ .min = 512, .max = 8192 };
    const t512 = ledger_plan.ledgerTermsAt(&base_cfg, kv, 512).?;
    const auto_win = ledger_plan.ledgerAutoWindow(&base_cfg);
    const floor_tok = @min(@as(u64, auto_win), ledger_plan.AUTO_CONC_FLOOR_TOKENS);

    const LadderArena = struct {
        fn arenaBytes(chunk: u32) u64 {
            return switch (chunk) {
                512 => 1000 * MiB,
                1024 => 1452 * MiB,
                2048 => 2109 * MiB,
                4096 => 3748 * MiB,
                else => 7200 * MiB,
            };
        }
        pub fn of(_: @This(), chunk: u32) anyerror!u64 {
            return arenaBytes(chunk);
        }
    };
    const arena = LadderArena{};

    // Room that holds 2048 + 64k auto floor, but falls below 512 + full 1M auto_window.
    const mid_room = LadderArena.arenaBytes(2048) + t512.at(floor_tok);
    try testing.expect(mid_room < LadderArena.arenaBytes(512) + t512.at(auto_win));

    // 1. Resident load: keeps b.min (512) so auto-context tokens are not traded away.
    var resident_cfg = base_cfg;
    resident_cfg.expert_streaming = false;
    resident_cfg.expert_resident = true;
    try testing.expectEqual(@as(u32, 512), (try ledger_plan.chooseLedgerPrefillChunk(&resident_cfg, bounds, .{ .room = mid_room, .arena = arena })).chunk);

    // 2. Streamed load: prefers 2048 (within STREAMED_PREFERRED_CHUNK_MAX) once 64k auto floor fits,
    //    stays unconditionally monotonic across every rung boundary, and honors explicit min_given.
    var streamed_cfg = base_cfg;
    streamed_cfg.expert_streaming = true;
    streamed_cfg.expert_resident = false;
    streamed_cfg.expert_cache_slots = 42;
    streamed_cfg.expert_cache_bytes = 42 * 626 * MiB;
    try testing.expectEqual(@as(u32, 2048), (try ledger_plan.chooseLedgerPrefillChunk(&streamed_cfg, bounds, .{ .room = mid_room, .arena = arena })).chunk);

    var min_given_bounds = bounds;
    min_given_bounds.min_given = true;
    try testing.expectEqual(@as(u32, 512), (try ledger_plan.chooseLedgerPrefillChunk(&streamed_cfg, min_given_bounds, .{ .room = mid_room, .arena = arena })).chunk);

    const probes = [_]u64{
        LadderArena.arenaBytes(512) + t512.at(1),
        LadderArena.arenaBytes(1024) + t512.at(floor_tok) - 1,
        LadderArena.arenaBytes(1024) + t512.at(floor_tok),
        LadderArena.arenaBytes(2048) + t512.at(floor_tok) - 1,
        LadderArena.arenaBytes(2048) + t512.at(floor_tok),
        LadderArena.arenaBytes(4096) + t512.at(floor_tok) - 1,
        LadderArena.arenaBytes(4096) + t512.at(floor_tok),
        LadderArena.arenaBytes(4096) + t512.at(auto_win),
        LadderArena.arenaBytes(8192) + t512.at(auto_win) - 1,
        LadderArena.arenaBytes(8192) + t512.at(auto_win),
    };
    var prev: u32 = 0;
    for (probes) |r| {
        const pick = try ledger_plan.chooseLedgerPrefillChunk(&streamed_cfg, bounds, .{ .room = r, .arena = arena });
        try testing.expect(pick == .chunk);
        try testing.expect(pick.chunk >= prev);
        prev = pick.chunk;
    }
    try testing.expectEqual(@as(u32, 8192), prev);

    // 3. streamedWiderChunkHint & staticPrefillChunkLoadLine: when a 42-slot streamed load lands on 1024
    //    short of 2048 by 300 MiB (< 1 slot of 626 MiB), it reports "2048 would fit with 41 slots/layer".
    const short_room = LadderArena.arenaBytes(2048) + t512.at(floor_tok) - 300 * MiB;
    try testing.expectEqual(@as(u32, 1024), (try ledger_plan.chooseLedgerPrefillChunk(&streamed_cfg, bounds, .{ .room = short_room, .arena = arena })).chunk);
    const hint = (try ledger_plan.streamedWiderChunkHint(&streamed_cfg, bounds, 1024, .{ .room = short_room, .arena = arena })).?;
    try testing.expectEqual(@as(u32, 2048), hint.wider_chunk);
    try testing.expectEqual(@as(u16, 41), hint.fits_slots);
    var line_buf: [320]u8 = undefined;
    const line = bills_root.staticPrefillChunkLoadLine(&line_buf, 1024, bounds, 0, hint);
    try testing.expectEqualStrings(
        "[prefill] chunk 1024 fixed at load (min 512, max 8192, the default; --prefill-chunk-max sets it; 2048 would fit with 41 slots/layer)",
        line,
    );
    // Resident load never emits a streamed slot hint.
    try testing.expect((try ledger_plan.streamedWiderChunkHint(&resident_cfg, bounds, 1024, .{ .room = short_room, .arena = arena })) == null);
    // At b.max (8192) no wider rung exists -> null hint.
    try testing.expect((try ledger_plan.streamedWiderChunkHint(&streamed_cfg, bounds, 8192, .{ .room = short_room, .arena = arena })) == null);
    // Rate-group `layer_floor_bytes` floor: never suggest a slot count below the pack's legal slot floor.
    var floor_streamed_cfg = streamed_cfg;
    floor_streamed_cfg.num_hidden_layers = 32;
    floor_streamed_cfg.expert_shape.layer_floor_bytes = (42 * 626 * MiB) / 32; // requires >= 42 slots/layer
    try testing.expect((try ledger_plan.streamedWiderChunkHint(&floor_streamed_cfg, bounds, 1024, .{ .room = short_room, .arena = arena })) == null);
}

test "M-06: planReachForRoom bounds tight budgets into coarse buckets with zero WideFull and leaves 1M/manual/pinned unchanged" {
    try test_note.needArchs(&.{"hy4flash"});
    const ledger_mod = @import("ledger.zig");
    const bills_policy = @import("policy.zig");
    const hy4_config = @import("../hy4flash/hy4_config.zig");

    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    launch_state.shared().server_config.max_context_size = 0;

    const own = try hy4_config.parseText(hy4_config.release_config);
    var cfg = model_mod.ModelConfig{
        .model_type = "hy_v4_flash",
        .max_position_embeddings = own.max_pos,
        .vocab_size = own.vocab,
        .expert_streaming = true,
        .stream_mtp_head = true,
    };
    hy4_config.set(&cfg, own);

    // 1. room == null or openLedgerRoom == null leaves planReach unchanged (1M).
    try testing.expectEqual(@as(?u64, null), ledger_plan.openLedgerRoom(&cfg));
    try testing.expectEqual(@as(u32, 1_048_576), ledger_plan.planReachForRoom(&cfg, null));

    // 2. openLedgerRoom reads l.openRoom() from static_ledger.
    var l: ledger_mod.Ledger = .{};
    l.setOpenRoom(2 << 30);
    cfg.static_ledger = &l;
    defer cfg.static_ledger = null;
    try testing.expectEqual(@as(?u64, 2 << 30), ledger_plan.openLedgerRoom(&cfg));

    // 3. Roomy 256 GB box (64 GiB room): 1M stays 100% unchanged.
    try testing.expectEqual(@as(u32, 1_048_576), ledger_plan.planReachForRoom(&cfg, 64 << 30));

    // 4. Coarse bucketing across tight budgets + mathematical zero-WideFull proof:
    //    for every room and every arena <= room, sealed fits <= planReachForRoom(cfg, room).
    const kv = bills_policy.defaultKvBits(&cfg);
    const b = ledger_plan.chunkBoundsOf(&cfg);
    const t_min = ledger_plan.ledgerTermsAt(&cfg, kv, b.min).?;
    const t_max = ledger_plan.ledgerTermsAt(&cfg, kv, ledger_plan.effectiveLedgerChunkMax(&cfg, b)).?;
    const window = ledger_plan.ledgerWindow(&cfg);
    const MiB: u64 = 1 << 20;
    const target_ctxs = [_]struct { ctx: u32, want_bucket: u32 }{
        .{ .ctx = 30_000, .want_bucket = 64 << 10 },
        .{ .ctx = 65_536, .want_bucket = 64 << 10 },
        .{ .ctx = 100_000, .want_bucket = 128 << 10 },
        .{ .ctx = 184_000, .want_bucket = 256 << 10 },
        .{ .ctx = 400_000, .want_bucket = 512 << 10 },
        .{ .ctx = 700_000, .want_bucket = 1 << 20 },
    };
    for (target_ctxs) |tc| {
        const room = t_min.at(tc.ctx);
        const reach = ledger_plan.planReachForRoom(&cfg, room);
        try testing.expectEqual(tc.want_bucket, reach);
        for ([_]u64{ 0, 512 * MiB, 1536 * MiB }) |arena_bytes| {
            const fits_min = ledger_mod.contextFor(room -| arena_bytes, t_min, window);
            const fits_max = ledger_mod.contextFor(room -| arena_bytes, t_max, window);
            try testing.expect(fits_min <= reach);
            try testing.expect(fits_max <= reach);
        }
    }

    // 5. Manual --ctx-size and pinned_context bypass budget bucketing completely.
    const tight_room = t_min.at(30_000);
    cfg.pinned_context = 500_000;
    try testing.expectEqual(ledger_plan.planReach(&cfg), ledger_plan.planReachForRoom(&cfg, tight_room));
    cfg.pinned_context = 0;

    launch_state.shared().server_config.max_context_size = 500_000;
    try testing.expectEqual(ledger_plan.planReach(&cfg), ledger_plan.planReachForRoom(&cfg, tight_room));
    launch_state.shared().server_config.max_context_size = 0;

    // 6. Small serve_defaults.context window (e.g. 1_000_000 on DSv4.1) stays exact when room fits it.
    cfg.serve_defaults.context = 1_000_000;
    try testing.expectEqual(@as(u32, 1_000_000), ledger_plan.planReachForRoom(&cfg, 64 << 30));
}

test "ledger terms (env): dry-load copy cap follows the target RAM writer permit, not the live process" {
    var cfg = @import("fixtures_test.zig").qwen4DeployedTestConfig();
    cfg.expert_layout = .trellis_k4;
    cfg.expert_quant_codebook = .spec1;
    const ram: u64 = 64 << 30;
    cfg.host_total_mem_bytes = ram;
    const env = @import("policy.zig").BillingEnv{ .resolve_env = .{ .total_mem_bytes = ram } };
    settings_resolve.resolvePrefixCacheWith(&cfg, env.resolve_env);
    const dry = ledger_plan.ledgerTermsAtEnv(&cfg, 8, 1024, env).?;
    var served = dry;
    served.copy_cap = @import("../prefix_policy.zig").permitForRam(ram);
    try testing.expectEqual(served.at(131072), dry.at(131072));
}

test "ledger beside-load (env): explicit disk-off flag excludes held points before stamping" {
    var cfg = @import("fixtures_test.zig").qwen4DeployedTestConfig();
    cfg.expert_layout = .trellis_k4;
    cfg.expert_quant_codebook = .spec1;
    const env = @import("policy.zig").BillingEnv{ .resolve_env = .{
        .prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag },
    } };
    const before = ledger_plan.ledgerBesideLoadBytesForEnv(&cfg, 0, env);
    settings_resolve.resolvePrefixCacheWith(&cfg, env.resolve_env);
    try testing.expectEqual(ledger_plan.ledgerBesideLoadBytesForEnv(&cfg, 0, env), before);
}

test "ledger terms (env): fromProcess snapshots live permit while dry-load env derives target RAM permit across static-ledger archs" {
    const bills_policy = @import("policy.zig");
    const fixtures = @import("fixtures_test.zig");
    const prefix_policy = @import("../prefix_policy.zig");
    const status_mod = @import("../status.zig");

    const saved_mem = status_mod.shared().total_mem_override;
    const saved_permit = launch_state.shared().disk_writer_permit_bytes;
    defer {
        status_mod.shared().total_mem_override = saved_mem;
        launch_state.shared().disk_writer_permit_bytes = saved_permit;
    }

    const ram_64g: u64 = 64 << 30;
    const want_dry_permit = prefix_policy.permitForRam(ram_64g);
    try testing.expect(want_dry_permit < launch_state.DEFAULT_DISK_WRITER_PERMIT_BYTES);
    status_mod.shared().total_mem_override = ram_64g;
    launch_state.shared().disk_writer_permit_bytes = launch_state.DEFAULT_DISK_WRITER_PERMIT_BYTES;

    const dry_env = bills_policy.BillingEnv{ .resolve_env = .{ .total_mem_bytes = ram_64g } };
    const proc_env = bills_policy.BillingEnv.fromProcess();

    // 1. Qwen4
    if (comptime fixtures.archBuilt("qwen4")) {
        var cfg = fixtures.qwen4DeployedTestConfig();
        cfg.expert_layout = .trellis_k4;
        cfg.expert_quant_codebook = .spec1;
        cfg.host_total_mem_bytes = ram_64g;
        settings_resolve.resolvePrefixCacheWith(&cfg, dry_env.resolve_env);
        const live = ledger_plan.ledgerTermsAt(&cfg, 8, 1024).?;
        const from_proc = ledger_plan.ledgerTermsAtEnv(&cfg, 8, 1024, proc_env).?;
        const dry = ledger_plan.ledgerTermsAtEnv(&cfg, 8, 1024, dry_env).?;
        try testing.expectEqual(launch_state.DEFAULT_DISK_WRITER_PERMIT_BYTES, live.copy_cap);
        try testing.expectEqual(live.copy_cap, from_proc.copy_cap);
        try testing.expectEqual(want_dry_permit, dry.copy_cap);
    }

    // 2. DeepSeek-V4.1
    if (comptime fixtures.archBuilt("dsv41")) {
        const dsv41_config = @import("../dsv41/dsv41_config.zig");
        var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
        cfg.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
        cfg.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
        cfg.max_position_embeddings = 1_048_576;
        cfg.host_total_mem_bytes = ram_64g;
        settings_resolve.resolvePrefixCacheWith(&cfg, dry_env.resolve_env);
        const live = ledger_plan.ledgerTermsAt(&cfg, 16, 2048).?;
        const from_proc = ledger_plan.ledgerTermsAtEnv(&cfg, 16, 2048, proc_env).?;
        const dry = ledger_plan.ledgerTermsAtEnv(&cfg, 16, 2048, dry_env).?;
        try testing.expectEqual(launch_state.DEFAULT_DISK_WRITER_PERMIT_BYTES, live.copy_cap);
        try testing.expectEqual(live.copy_cap, from_proc.copy_cap);
        try testing.expectEqual(want_dry_permit, dry.copy_cap);
    }

    // 3. Hy4.1-Flash
    if (comptime fixtures.archBuilt("hy4flash")) {
        const hy4_config = @import("../hy4flash/hy4_config.zig");
        const own = try hy4_config.parseText(hy4_config.release_config);
        var cfg = model_mod.ModelConfig{
            .model_type = "hy_v4_flash",
            .max_position_embeddings = own.max_pos,
            .vocab_size = own.vocab,
            .expert_streaming = true,
            .stream_mtp_head = true,
            .host_total_mem_bytes = ram_64g,
        };
        hy4_config.set(&cfg, own);
        settings_resolve.resolvePrefixCacheWith(&cfg, dry_env.resolve_env);
        const live = ledger_plan.ledgerTermsAt(&cfg, 8, 2048).?;
        const from_proc = ledger_plan.ledgerTermsAtEnv(&cfg, 8, 2048, proc_env).?;
        const dry = ledger_plan.ledgerTermsAtEnv(&cfg, 8, 2048, dry_env).?;
        try testing.expectEqual(launch_state.DEFAULT_DISK_WRITER_PERMIT_BYTES, live.copy_cap);
        try testing.expectEqual(live.copy_cap, from_proc.copy_cap);
        try testing.expectEqual(want_dry_permit, dry.copy_cap);
    }
}
