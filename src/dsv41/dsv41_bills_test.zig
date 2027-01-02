//! DeepSeek-V4.1's bill at its release geometry: the request bill, the prefill ladder, the advertised context and the
//! decoder pools a prefill may lend. MLX-free, so the host tier runs it.
const std = @import("std");
const bills = @import("../billing/root.zig");
const bills_policy = @import("../billing/policy.zig");
const bills_ledger = @import("../billing/ledger_plan.zig");
const bills_server_state = @import("../runtime_state.zig");
const bills_machine = @import("../billing/machine.zig");
const bills_refusal = @import("../billing/refusal.zig");
const streaming_budget = @import("../billing/budget.zig");
const dsv41_bill = @import("dsv41_bill.zig");
const dsv41_borrow = @import("dsv41_borrow.zig");
const dsv41_wide_bytes = @import("dsv41_wide_bytes.zig");
const dsv41_config = @import("dsv41_config.zig");
const model_load_streaming = @import("../model_load/streaming.zig");
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const mtp_plan = @import("../mtp_plan.zig");
const prefill_plan = @import("../prefill_plan.zig");

test "issue 105: a raised --wired-margin-gib lowers the declared ceiling only, so the served warm still finds DeepSeek's 2048-row chunk" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    config.expert_borrow_bytes = 0;
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    // The report: an M5 at iogpu.wired_limit_mb=124518 with --wired-margin-gib 16 for other apps' models, DeepSeek STQ
    // 1.75 at --ssd-budget-gb 100 loaded (~99.4 GB active).
    const margin: u64 = 16 * GiB;
    const declared: u64 = bills_machine.wiredLimitFloor(124_518 * MiB, 128 * GiB, margin).?;
    try t.expectEqual(@as(u64, 108_134 * MiB), declared);
    const active: u64 = 99_400 * MiB;
    const width = bills_policy.widestChunkAdmitted(&config, 16, 8192, bills_policy.prefillHeadroomFrom(declared, active, 0));
    try t.expect(width >= 2048);
}

test "DeepSeek prices its chunk per request: 8192 while the bill fits, then each narrower rung, never wider" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    config.num_attention_heads = 64;
    config.expert_fill_peak_bytes = bills_policy.billedFillPeakBytes(&config, 9_911 << 20);
    // No decoder pool to lend: the bill is the working set's, as measured.
    config.expert_borrow_bytes = 0;
    const MB: u64 = 1 << 20;
    // What `--ssd-budget-gb 96` on the 128 GB M5 Max leaves to serve, as its pin measured it.
    const at96: u64 = 110_100 * MB - 97_080 * MB;
    // On Cooler (default max 2048 on <= 256 GiB), at96 fits the Cooler default max chunk.
    const default_max = bills_ledger.chunkBoundsOf(&config).max;
    try t.expectEqual(default_max, bills_ledger.chooseRequestPrefillChunk(&config, 8192, 2048, 16, at96, 512, .{}));
    // Its attention scores only the picked keys, so a long prompt keeps each rung while that rung's bill fits.
    const long: u64 = 524_288;
    var wider: u64 = std.math.maxInt(u64);
    for (bills_policy.PREFILL_CHUNK_LADDER) |rung| {
        if (rung > default_max) continue;
        const need = bills_ledger.prefillNeededAtChunk(&config, long, 2048, 16, rung, .{});
        try t.expect(need < wider);
        wider = need;
        try t.expectEqual(rung, bills_ledger.chooseRequestPrefillChunk(&config, long, 2048, 16, need, 512, .{}));
    }
    // A min == max pins the ladder to 512, whose bill does fit at 96 GB.
    const sr = @import("../settings_resolve.zig");
    const saved = sr.shared().launch;
    defer sr.shared().launch = saved;
    sr.shared().launch = .{ .prefill_chunk_max = 16384 };
    const need_16k = bills_ledger.prefillNeededAtChunk(&config, long, 2048, 16, 16384, .{});
    try t.expectEqual(@as(u32, 16384), bills_ledger.chooseRequestPrefillChunk(&config, long, 2048, 16, need_16k, 512, .{}));
    // Off-Cooler (--ds41-mlx-engine) with --prefill-chunk-min 16384 must be admitted on a roomy host.
    sr.shared().launch = .{ .prefill_chunk_min = 16384 };
    const roomy: u64 = 512 * (@as(u64, 1) << 30);
    const sized_16k = bills_ledger.resolvePrefillChunk(&config, 16, roomy, 100 * (@as(u64, 1) << 30), 0, 0);
    try t.expectEqual(@as(u32, 16384), sized_16k);
    try t.expectEqual(@as(u32, 16384), bills_ledger.loadChunkWithin(bills_ledger.chunkBoundsOf(&config), sized_16k).chunk);
    sr.shared().launch = .{ .prefill_chunk_max = 512, .prefill_chunk_min = 512 };
    try t.expectEqual(@as(u32, 512), bills_ledger.chooseRequestPrefillChunk(&config, 8192, 2048, 16, at96, 512, .{}));
    sr.shared().launch = .{};
    var buf: [256]u8 = undefined;
    try t.expectEqualStrings("Prefill chunk: per request, up to 2048 at a short prompt (the widest rung each request's bill admits); load-time fallback 512\n", bills_ledger.prefillChunkLoadLine(&buf, &config, 512, 2048).?);
    // The ladder never narrows the advertised context: it is priced at the 512 floor.
    try t.expectEqual(@as(u32, 1_000_000), bills_ledger.advertisedContextAt(&config, 16, 110_100 * MB, 97_080 * MB, 512));
}

test "a DeepSeek load's served warm forwards at the widest width a served request takes, its start width" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    config.num_attention_heads = 64;
    try t.expectEqual(bills_ledger.chunkBoundsOf(&config).max, bills_ledger.widestServedRung(&config));
    try t.expectEqual(bills_ledger.chunkBoundsOf(&config).max, bills_ledger.widestServedRung(&config));
    // A given --prefill-chunk-max is what served requests take, so the warm follows it.
    const sr = @import("../settings_resolve.zig");
    const saved_launch = sr.shared().launch;
    defer sr.shared().launch = saved_launch;
    sr.shared().launch = .{ .prefill_chunk_max = 4096 };
    try t.expectEqual(@as(u32, 4096), bills_ledger.widestServedRung(&config));
}

test "DeepSeek advertises the longest context its own request bill admits" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    config.num_attention_heads = 64;
    config.expert_fill_peak_bytes = bills_policy.billedFillPeakBytes(&config, 9_911 << 20);
    // No decoder pool to lend: the bill is the working set's, as measured.
    config.expert_borrow_bytes = 0;
    const GB: u64 = 1_000_000_000;
    // The request bill grows with the prompt (the state and the rows' growth), so a serving budget of exactly one
    // prompt's bill (plus parked engine pool) advertises that prompt and not one token less.
    const parked = config.expertPoolBytes();
    for ([_]u64{ 8192, 65_536, 131_072, 262_144, 524_288, 1_048_576 }) |seq| {
        for ([_]u64{ 512, 1024 }) |chunk| {
            const bill = bills_ledger.prefillNeededAtChunk(&config, seq, 0, 16, chunk, .{});
            try t.expect(bills_ledger.memoryContextAtChunk(&config, 16, 100 * GB + bill + parked, 100 * GB, chunk) >= seq);
            try t.expect(bills_ledger.memoryContextAtChunk(&config, 16, 100 * GB + bill + parked - 1, 100 * GB, chunk) < seq);
        }
    }
    // At 96 the whole 1M context fits the fallback width's bill, with the memory the margined default needs to spare.
    const MB: u64 = 1 << 20;
    try t.expect(bills_ledger.memoryContextAtChunk(&config, 16, 110_100 * MB, 97_080 * MB, 512) >= bills_policy.memoryContextForMargined(1_000_000));
}

test "a streamed DeepSeek bills its workspace at load and no fill peak at load or per request" {
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    config.expert_cache_bytes = 93_993 << 20;
    config.expert_bounce_bytes = 512 << 20;
    config.expert_workspace_bytes = 3_525 << 20;
    config.expert_fill_peak_bytes = bills_policy.billedFillPeakBytes(&config, 9_911 << 20);
    const mib: u64 = 1 << 20;
    // No decoder pool to lend: the bill is the working set's, as measured.
    config.expert_borrow_bytes = 0;
    // A 100-token request pays its own transient, not the cache layer and a second workspace.
    try std.testing.expect(bills_ledger.prefillNeededAtChunk(&config, 100, 512, 16, 512, .{}) < 2048 * mib);
    const resident: u64 = 8_295 * mib;
    const held = resident + config.expert_cache_bytes + config.expert_bounce_bytes + config.expert_workspace_bytes + config.expertPoolBytes();
    const serving = bills_ledger.expertStreamingServingBytes(&config);
    try std.testing.expect(streaming_budget.expertStreamingConfigFits(&config, held + serving, 0, resident));
    try std.testing.expect(!streaming_budget.expertStreamingConfigFits(&config, held + serving - 1, 0, resident));
}

test "DeepSeek's live headroom and its load fit each count the decode pool the ledger parks once" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    // The parked pool is in MLX's cache, not its active bytes, so `ceiling - active` does not see it.
    try t.expectEqual(@as(u64, 10 << 30) - config.expertPoolBytes(), dsv41_bill.dsv41HeadroomFrom(10 << 30, 0, 0, &config));
    try t.expectEqual(@as(u64, 0), dsv41_bill.dsv41HeadroomFrom(1 << 20, 0, 0, &config));
    // On Cooler (static ledger), expertStreamingServingBytes uses ledgerRequestBeforeLoad.
    config.expert_borrow_bytes = 60_000_000_000;
    const seq = bills_ledger.expertStreamingPlannedSeq(&config);
    try t.expectEqual(bills_ledger.ledgerRequestBeforeLoad(&config, seq).?, bills_ledger.expertStreamingServingBytes(&config));
}

test "on a Cooler load DeepSeek's live headroom counts the parked pool once: it is the engine's free buffers" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    const gb: u64 = 1 << 30;
    const pool = config.expertPoolBytes();
    try t.expect(pool > 0);
    // The pool parked, held as the engine's free buffers: taken off once.
    try t.expectEqual(40 * gb - pool, dsv41_bill.dsv41HeadroomFrom(100 * gb, 60 * gb, pool, &config));
    // Not grown to its cap yet: the cap is still reserved.
    try t.expectEqual(40 * gb - pool, dsv41_bill.dsv41HeadroomFrom(100 * gb, 60 * gb, 0, &config));
    // Free buffers past the cap come off too.
    try t.expectEqual(40 * gb - pool - 2 * gb, dsv41_bill.dsv41HeadroomFrom(100 * gb, 60 * gb, pool + 2 * gb, &config));
}

test "DeepSeek's request bill takes its prefill working set out of the decoder pools a prefill may release" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    const c = dsv41_config.of(&config).?;
    const seq: u64 = 524_288;
    const state = c.stateReservedBytes(true, seq + 2048) + c.stateFixedBytes(true) + bills.checkpointReserve(&config, seq, 2048);
    // On Cooler: exact forward cap without MLX's 5/4 net or parked MLX pool.
    const work = c.forwardCapOn(true, bills_ledger.requestForwardRows(&config, seq, 2048, 0), seq);
    const decode = c.forwardCap(dsv41_config.verify_rows, seq + 2048 + dsv41_config.verify_rows);
    // No pool to lend: the whole working set is billed.
    try t.expectEqual(state + work, bills_ledger.prefillNeededAtChunk(&config, seq, 2048, 16, 2048, .{}));
    // Pools that cover part of it: admission pays only the rest.
    config.expert_borrow_bytes = work / 2;
    try t.expectEqual(state + work - work / 2, bills_ledger.prefillNeededAtChunk(&config, seq, 2048, 16, 2048, .{}));
    // Pools that cover all of it: the state and a decode forward, at any chunk.
    config.expert_borrow_bytes = 60_000_000_000;
    for ([_]u64{ 512, 1024, 2048 }) |chunk| {
        const ck = c.stateReservedBytes(true, seq + 2048) + c.stateFixedBytes(true) + bills.checkpointReserve(&config, seq, chunk);
        try t.expectEqual(ck + decode, bills_ledger.prefillNeededAtChunk(&config, seq, 2048, 16, chunk, .{}));
    }
    // The widest Cooler rung is then always affordable, and a chunk boundary never steps down when headroom covers decode.
    try t.expectEqual(bills_ledger.chunkBoundsOf(&config).max, bills_ledger.chooseRequestPrefillChunk(&config, seq, 2048, 16, state + decode, 512, .{}));
    var st: mtp_plan.AdaptiveWidthState = .{};
    try t.expectEqual(@as(u32, 2048), bills_ledger.adaptivePrefillWidth(&config, 16, seq, decode, 2048, 2048, &st));
    config.expert_borrow_bytes = 0;
    var st0: mtp_plan.AdaptiveWidthState = .{};
    try t.expect(bills_ledger.adaptivePrefillWidth(&config, 16, seq, decode, 2048, 2048, &st0) < 2048);
}

test "the default request bill at 1M tokens is the borrowed bill plus the decode pool" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    config.num_attention_heads = 64;
    const saved = .{ bills_server_state.shared().prefix_cache_mem_flag, bills_server_state.shared().prefix_cache_disk_flag };
    defer {
        bills_server_state.shared().prefix_cache_mem_flag = saved[0];
        bills_server_state.shared().prefix_cache_disk_flag = saved[1];
    }
    bills_server_state.shared().prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };
    bills_server_state.shared().prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 20 << 30, .source = .flag };
    const bill = bills.defaultRequestBill(&config);
    // On Cooler: exact 1M borrowed state + Cooler decode cap (~2.02 GB, no 1 GiB MLX pool or 5/4 net).
    try t.expectApproxEqAbs(@as(f64, 2_020_000_000), @as(f64, @floatFromInt(bill)), 250_000_000);
    // The bill leaves the config's own streaming fields as they were.
    try t.expect(config.expert_streaming);
    try t.expectEqual(@as(u64, 0), config.expert_borrow_bytes);
}

test "with its decoder pools lendable, DeepSeek at --ssd-budget-gb 117 with DSpark on wired 124000 advertises its whole context" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    config.num_attention_heads = 64;
    const saved = .{ bills_server_state.shared().prefix_cache_mem_flag, bills_server_state.shared().prefix_cache_disk_flag };
    defer {
        bills_server_state.shared().prefix_cache_mem_flag = saved[0];
        bills_server_state.shared().prefix_cache_disk_flag = saved[1];
    }
    // The served default: no RAM tier, the SSD tier on, so restore points go to SSD as a prefill takes them.
    bills_server_state.shared().prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };
    bills_server_state.shared().prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 20 << 30, .source = .flag };
    const MB: u64 = 1 << 20;
    // The budget-100 boot on wired 124000 read a 122,170 MiB ceiling and 100,328 MiB active; 17 GiB more at 117.
    const ceiling: u64 = 122_170 * MB;
    // The budget now holds the decode pool, parked in MLX's cache: the same budget leaves active that much lower.
    const active: u64 = (100_328 + 17 * 1024) * MB - (1 << 30);
    // Its expert cache, 13.57 GB under the budget (94% of the experts), split evenly: the decoder half is lendable.
    config.expert_borrow_bytes = (117 * (1 << 30) - 13_570_000_000) / 2;
    try t.expectEqual(@as(u32, 1_000_000), bills_ledger.advertisedContextAt(&config, 16, ceiling, active, 2048));
    // With nothing to lend the request is billed the working set: Cooler's exact bill fits the whole 1M context here,
    // and shrinks cleanly once headroom tightens below the working set.
    config.expert_borrow_bytes = 0;
    try t.expectEqual(@as(u32, 1_000_000), bills_ledger.advertisedContextAt(&config, 16, ceiling, active, 512));
    try t.expect(bills_ledger.advertisedContextAt(&config, 16, ceiling, active + (3 << 30), 512) < 1_000_000);
}

test "a default context never exceeds the checkpoint's window, and --ctx-size or model-settings still win" {
    const t = std.testing;
    const original = bills_server_state.shared().server_config.max_context_size;
    defer bills_server_state.shared().server_config.max_context_size = original;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .max_position_embeddings = 262_144, .serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults) };
    try t.expectEqual(@as(u32, 262_144), bills_policy.autoContextFrom(1_048_576, config.contextCap(), config.defaultContext()));

    config.max_position_embeddings = 1_048_576;
    config.pinned_context = 1_000_000;
    bills_server_state.shared().server_config.max_context_size = 0;
    try t.expectEqual(@as(u32, 1_000_000), bills_ledger.getEffectiveContextLength(&config));
    config.overrides.ctx = 300_000;
    try t.expectEqual(@as(u32, 300_000), bills_ledger.getEffectiveContextLength(&config));
    bills_server_state.shared().server_config.max_context_size = 250_000;
    try t.expectEqual(@as(u32, 250_000), bills_ledger.getEffectiveContextLength(&config));
}

test "DeepSeek's unlent bill is what a Cooler request's forwards take from the pool themselves, whatever the pools may lend" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    const c = dsv41_config.ofPtr(&config).?;
    // The served warm's widest request on the M5 at --ssd-budget-gb 95 (r-62): 8,193 tokens at 8192-row chunks.
    const seq: u64 = 8193;
    const chunk: u64 = 8192;
    const unlent = bills_ledger.prefillNeededAtChunk(&config, seq, 96, 16, chunk, .{});
    // Decoder pools that cover the chunk's cap: admission bills the state and a decode forward, since a forward the
    // headroom cannot hold releases pools first (`dsv41_borrow.beforeForward`)...
    config.expert_borrow_bytes = 60_000_000_000;
    const lent = bills_ledger.prefillNeededAtChunk(&config, seq, 96, 16, chunk, .{});
    try t.expectEqual(unlent - (c.chunkCap(chunk, seq) - c.forwardCap(dsv41_config.verify_rows, seq + 96 + dsv41_config.verify_rows)), lent);
    // ...but a forward the headroom holds releases none and takes its whole cap from the pool: what it asks is measured
    // against the bill with nothing lent, the same with or without pools to lend.
    try t.expectEqual(unlent, bills_ledger.prefillNeededAtChunkUnlent(&config, seq, 96, 16, chunk, .{}));
    config.expert_borrow_bytes = 0;
    try t.expectEqual(unlent, bills_ledger.prefillNeededAtChunkUnlent(&config, seq, 96, 16, chunk, .{}));
}

test "DeepSeek's request bill on a Cooler load is its exact state and one forward's cap" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    const c = dsv41_config.ofPtr(&config).?;
    for ([_]u64{ 9_000, 225_000, 1_000_000 }) |seq| {
        const kept = c.stateFixedBytes(config.drafterOn()) + dsv41_bill.checkpointReserve(&config, seq, 2048);
        const rows = bills_ledger.requestForwardRows(&config, seq, 2048, 0);
        const engine_chunk = c.forwardCapOn(true, rows, seq);
        try t.expectEqual(c.stateReservedBytes(true, seq + 2048) + kept + engine_chunk, bills_ledger.prefillNeededAtChunk(&config, seq, 2048, 16, 2048, .{}));
    }
}

test "DeepSeek: a request's decode state is billed as growth after admission only on a fully resident load, which joins rows" {
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.releaseStqForTest());
    // A streamed load serves one row: the model's parked state is resident before the request is admitted.
    try std.testing.expectEqual(@as(u64, 0), bills_ledger.admissionCommitBytes(&config, 4096, 512, 16, 2048, .{}));
    // A fully resident load joins rows: the request makes its own state at its first forward, all of it after admission.
    config.expert_resident = true;
    const c = dsv41_config.ofPtr(&config).?;
    const res_state = c.stateReservedBytes(true, 4096 + 512) + c.stateFixedBytesWithSlack(config.drafterOn(), config.drafterOn(), dsv41_bill.verifySlackForConfig(&config));
    try std.testing.expectEqual(res_state, bills_ledger.admissionCommitBytes(&config, 4096, 512, 16, 2048, .{}));
    // A streamed Cooler load joins rows only when multi-request (`max_concurrent > 1`) AND the cache holds
    // multi-row working-set headroom (`streamedRowsCap > 1`); single-request streamed loads stay 1-row (`commit == 0`).
    config.expert_resident = false;
    const state = c.stateReservedBytes(true, 4096 + 512) + c.stateFixedBytes(config.drafterOn());
    config.max_concurrent = 1;
    config.expert_cache_slots = 113;
    try std.testing.expectEqual(@as(u64, 0), bills_ledger.admissionCommitBytes(&config, 4096, 512, 16, 2048, .{}));
    config.max_concurrent = 2;
    config.expert_cache_slots = 34;
    try std.testing.expectEqual(@as(u64, 0), bills_ledger.admissionCommitBytes(&config, 4096, 512, 16, 2048, .{}));
    config.expert_cache_slots = 48;
    try std.testing.expectEqual(state, bills_ledger.admissionCommitBytes(&config, 4096, 512, 16, 2048, .{}));
    config.expert_cache_slots = 262;
    try std.testing.expectEqual(state, bills_ledger.admissionCommitBytes(&config, 4096, 512, 16, 2048, .{}));
    // A non-width-exact layout (FP8 trunk / FP4 experts) never joins rows, even with generous streamed slots or resident.
    dsv41_config.ofMut(&config).?.trunk_dec = null;
    try std.testing.expectEqual(@as(u64, 0), bills_ledger.admissionCommitBytes(&config, 4096, 512, 16, 2048, .{}));
    config.expert_resident = true;
    try std.testing.expectEqual(@as(u64, 0), bills_ledger.admissionCommitBytes(&config, 4096, 512, 16, 2048, .{}));
}

test "DeepSeek: the iogpu.wired_limit_mb a refused ssd budget names admits that budget, the unplanned margin under it included" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    const ram: u64 = 128 * GiB;
    // macOS's default limit and two declared ones, at the default margin and a raised one; a budget just past each.
    for ([_]u64{ 1, 4 }) |margin_gib| for ([_]u64{ 0, 100_000, 110_000 }) |wired_mb| {
        const unplanned = margin_gib * GiB;
        const floor = bills_machine.wiredLimitFloor(if (wired_mb > 0) wired_mb * MiB else null, ram, unplanned);
        const r = bills_machine.FitReadings{ .ceiling = .{ .declared = if (wired_mb > 0) wired_mb * MiB else null, .working_set = 96 * GiB, .total_ram = ram, .margin = unplanned, .unplanned = unplanned }, .free = ram };
        const limit = floor orelse r.ceiling.working_set;
        config.expert_ssd_budget_bytes = (limit -| streaming_budget.expertStreamingBesideBudgetBytes(&config)) / GiB * GiB + GiB;
        const refused = streaming_budget.expertCacheRefusal(&config, 0, r) orelse return error.TestExpectedRefusal;
        try t.expectEqual(error.SsdBudgetExceedsWiredLimit, refused.err);
        const mb = refused.refusal.wiredLimitThatFits() orelse return error.TestExpectedWiredLimit;
        var raised = r;
        raised.ceiling.declared = mb * MiB;
        if (streaming_budget.expertCacheRefusal(&config, 0, raised)) |again| {
            var buf: [2048]u8 = undefined;
            std.debug.print("margin {d} GiB, iogpu.wired_limit_mb {d}, --ssd-budget-gb {d}: the refusal names {d}, under which the same check refuses again:\n{s}\n", .{ margin_gib, wired_mb, config.expert_ssd_budget_bytes / GiB, mb, bills_refusal.loadMemoryRefusalText(&buf, again.refusal) });
            return error.TestUnexpectedResult;
        }
    };
}

/// A DeepSeek prompt of `seq` tokens on a machine with `avail` bytes free beside the load, as serve runs it: admission
/// picks and bills its width, the per-chunk hook narrows the adaptive start, and before each forward the borrow covers
/// its need from the headroom and the decoder pools. On a Cooler load the engine keeps `free_pct`% of the last forward's
/// cap as free buffers at a chunk boundary (its free cap), trimmed to the next forward's cap as it begins, and starts
/// with the decode pool parked as free buffers. The forward the borrow cannot cover, if one is, and by how much.
const BorrowRefusal = struct { rows: u64, end: u64, short: u64 };

fn borrowRefusal(config: *const model_mod.ModelConfig, seq: u64, avail: u64, explicit: u32, max_tokens: u32, free_pct: u64) ?BorrowRefusal {
    // `--prefill-chunk-max`, as admission reads it.
    const sr = @import("../settings_resolve.zig");
    const saved_chunk = sr.shared().launch;
    defer sr.shared().launch = saved_chunk;
    if (explicit > 0) sr.shared().launch = .{ .prefill_chunk_max = explicit };
    return borrowRefusalAtLaunch(config, seq, avail, explicit, max_tokens, free_pct);
}

/// Same as `borrowRefusal`, but assumes the caller has already set `sr.launch` for `explicit`.
fn borrowRefusalAtLaunch(config: *const model_mod.ModelConfig, seq: u64, avail: u64, explicit: u32, max_tokens: u32, free_pct: u64) ?BorrowRefusal {
    const c = dsv41_config.ofPtr(&config).?;
    const bits = bills_policy.defaultKvBits(config);
    const pool = config.expertPoolBytes();
    var free: u64 = pool;
    const available = bills_policy.admissionAvailableFor(config, avail, 0, free);
    const billed = bills_ledger.chooseRequestPrefillChunk(config, seq, max_tokens, bits, available, 0, .{});
    if (bills_ledger.prefillNeededAtChunk(config, seq, max_tokens, bits, billed, .{}) > available) return null;
    const adaptive = explicit == 0;
    const cap: u32 = @intCast(@min(prefill_plan.effectivePrefillChunk(config.prefillScoreHeadDim(), config.num_attention_heads, seq, config.has_sliding_window, config.isMoe(), config.longCtxGated(), 0, bills_ledger.chunkBoundsOf(config).max, bills_ledger.chunkBoundsOf(config).max_given), bills_ledger.chunkBoundsOf(config).max));
    var cur: u32 = @intCast(prefill_plan.firstChunkWidth(config, billed, cap, adaptive));
    const loop_end = seq - 1;
    var st: mtp_plan.AdaptiveWidthState = .{ .width_min = @intCast(billed), .width_max = @intCast(billed), .loop_end = loop_end };
    var pos: u64 = 0;
    // The request's row stores are made at its last row before its first chunk, so they are all resident from the start.
    const grown = c.stateFixedBytes(config.drafterOn()) + c.stateReservedBytes(true, seq + max_tokens);
    while (pos < loop_end) {
        if (adaptive) {
            const next = bills_ledger.adaptivePrefillWidth(config, bits, pos, bills_policy.headroomFrom(config, avail, grown, 0, free).bound(), cur, cap, &st);
            if (next != 0 and next < cur) cur = next;
        }
        const end = prefill_plan.nextChunkEnd(pos, loop_end, cur, false, 0, 0, adaptive);
        const need = c.forwardCap(end - pos, end);
        const cover = bills_policy.headroomFrom(config, avail, grown, 0, free).forNeed(need) +| config.expert_borrow_bytes;
        if (cover < need) return .{ .rows = end - pos, .end = end, .short = need - cover };
        free = @max(pool, need * free_pct / 100);
        pos = end;
    }
    return null;
}

fn borrowAvailBoundary(config: *const model_mod.ModelConfig, free: u64, target_avail: u64, lo_init: u64, hi_init: u64) u64 {
    var lo = lo_init;
    var hi = hi_init;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (bills_policy.admissionAvailableFor(config, mid, 0, free) >= target_avail) hi = mid else lo = mid + 1;
    }
    return lo;
}

test "DeepSeek: an admitted prompt is never refused by a forward's borrow, at the default width or a 512-row chunk, whatever the decoder pools hold and the engine keeps free" {
    const MiB: u64 = 1 << 20;
    const min_avail: u64 = 256 * MiB;
    const max_avail: u64 = 8192 * MiB;

    var base_config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    base_config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    base_config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    base_config.max_position_embeddings = 1_048_576;
    base_config.pinned_context = 1_000_000;

    const Case = struct {
        borrowable: u64,
        free_pct: u64,
        max_tokens: u32,
        seq: u64,
    };
    var cases: [108]Case = undefined;
    var n_cases: usize = 0;
    // dsv41-memory, the 32 GB Mac at --ssd-budget-gb 18 holds about 2.1 GB of decoder pools; smaller budgets less.
    for ([_]u64{ 300_000_000, 1_000_000_000, 2_100_000_000 }) |borrowable| {
        for ([_]u64{ 0, 50, 100 }) |free_pct| {
            for ([_]u32{ 16, 8192 }) |max_tokens| {
                for ([_]u64{ 4096, 4097, 4600, 5100, 8400, 20_000 }) |seq| {
                    cases[n_cases] = Case{
                        .borrowable = borrowable,
                        .free_pct = free_pct,
                        .max_tokens = max_tokens,
                        .seq = seq,
                    };
                    n_cases += 1;
                }
            }
        }
    }

    const PointsCap = 16 + bills_policy.PREFILL_CHUNK_LADDER.len * 3;
    const PreparedCase = struct {
        points: [PointsCap]u64,
        n_unique: usize,
        borrowable: u64,
        free_pct: u64,
        max_tokens: u32,
        seq: u64,
    };
    var prepared: [108]PreparedCase = undefined;
    // Precompute each case's points while `sr.launch` is untouched.
    for (0..n_cases) |ci| {
        const case = cases[ci];
        var config = base_config;
        config.expert_borrow_bytes = case.borrowable;
        const bits = bills_policy.defaultKvBits(&config);
        const free = config.expertPoolBytes();

        var points: [PointsCap]u64 = undefined;
        var n_pts: usize = 0;
        var grid = min_avail;
        while (grid <= max_avail) : (grid += 1024 * MiB) {
            points[n_pts] = grid;
            n_pts += 1;
        }
        for (bills_policy.PREFILL_CHUNK_LADDER) |rung| {
            const need = bills_ledger.prefillNeededAtChunk(&config, case.seq, case.max_tokens, bits, rung, .{});
            const bound = borrowAvailBoundary(&config, free, need, min_avail, max_avail);
            for ([_]u64{ @max(min_avail, bound -| MiB), bound, @min(max_avail, bound + MiB) }) |cand| {
                points[n_pts] = cand;
                n_pts += 1;
            }
        }
        std.mem.sortUnstable(u64, points[0..n_pts], {}, std.sort.asc(u64));
        var n_unique: usize = 0;
        for (points[0..n_pts]) |p| {
            if (n_unique == 0 or points[n_unique - 1] != p) {
                points[n_unique] = p;
                n_unique += 1;
            }
        }
        prepared[ci] = PreparedCase{
            .points = points,
            .n_unique = n_unique,
            .borrowable = case.borrowable,
            .free_pct = case.free_pct,
            .max_tokens = case.max_tokens,
            .seq = case.seq,
        };
    }

    const N = 8;
    const Ctx = struct {
        base_config: *const model_mod.ModelConfig,
        prepared: *const [108]PreparedCase,
        start: usize,
        end: usize,
        explicit: u32,
        failed: bool,

        fn run(ctx: *@This()) void {
            var i = ctx.start;
            while (i < ctx.end) : (i += 1) {
                const pc = ctx.prepared[i];
                var config = ctx.base_config.*;
                config.expert_borrow_bytes = pc.borrowable;
                for (pc.points[0..pc.n_unique]) |avail| {
                    const r = borrowRefusalAtLaunch(&config, pc.seq, avail, ctx.explicit, pc.max_tokens, pc.free_pct) orelse continue;
                    std.debug.print("Cooler, {d} MB of decoder pools, the engine keeping {d}% free: a {d}-token prompt (max_tokens {d}) admitted with {d} MB free at a {d}-row chunk has its {d}-row forward ending at {d} refused {d} MB short\n", .{
                        pc.borrowable / 1_000_000, pc.free_pct, pc.seq, pc.max_tokens, avail / MiB, ctx.explicit, r.rows, r.end, r.short / MiB,
                    });
                    ctx.failed = true;
                    return;
                }
            }
        }
    };

    var ctxs: [N]Ctx = undefined;
    for ([_]u32{ 0, 512 }) |explicit| {
        const sr = @import("../settings_resolve.zig");
        const saved_chunk = sr.shared().launch;
        defer sr.shared().launch = saved_chunk;
        if (explicit > 0) sr.shared().launch = .{ .prefill_chunk_max = explicit };

        var threads: [N]std.Thread = undefined;
        var spawned: usize = 0;
        for (0..N) |i| {
            const start = (n_cases * i) / N;
            const end = (n_cases * (i + 1)) / N;
            ctxs[i] = Ctx{
                .base_config = &base_config,
                .prepared = &prepared,
                .start = start,
                .end = end,
                .explicit = explicit,
                .failed = false,
            };
            if (i == N - 1) break;
            threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
                ctxs[i].run();
                continue;
            };
            spawned += 1;
        }
        // Final chunk on the main thread.
        ctxs[N - 1].run();
        for (threads[0..spawned]) |th| th.join();

        var any_failed = false;
        for (ctxs) |c| {
            if (c.failed) any_failed = true;
        }
        try std.testing.expect(!any_failed);
    }
}

// Contract (engine-memory-admission#bill-net): a Cooler request bill is its exact bytes plus BILL_MARGIN_BYTES, once.
// `Config.forwardCap` carries that margin (dsv41-memory#transient-caps), so the bill takes the forward's cost under it.
test "DeepSeek's Cooler request bill carries its one margin once, not once in the forward's cap and again on the bill" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    const c = dsv41_config.ofPtr(&config).?;
    for ([_]u64{ 100, 9_000, 225_000, 1_000_000 }) |seq| for ([_]u64{ 512, 2048 }) |chunk| {
        const stored = c.stateReservedBytes(true, seq + 2048) + c.stateFixedBytes(config.drafterOn()) + dsv41_bill.checkpointReserve(&config, seq, chunk);
        const cap = @max(c.forwardCap(dsv41_config.verify_rows, seq + 2048 + dsv41_config.verify_rows), c.forwardCapOn(true, bills_ledger.requestForwardRows(&config, seq, chunk, 0), seq));
        const exact = stored + cap - bills_policy.BILL_MARGIN_BYTES;
        const bill = bills_ledger.prefillNeededAtChunk(&config, seq, 2048, 16, chunk, .{});
        errdefer std.debug.print("DeepSeek seq {d} chunk {d}: bill {d} MB = exact {d} MB + {d} MB of margin\n", .{ seq, chunk, bill >> 20, exact >> 20, (bill -% exact) >> 20 });
        try t.expectEqual(exact + bills_policy.BILL_MARGIN_BYTES, bill);
    };
}

// The decode and verify forwards a request runs last are at its reply's end, where their scores and the rows' growth
// span the whole context: a bill priced at the prompt's position under-billed a short prompt's long reply.
test "DeepSeek's request bill prices its decode forward at the reply's end, not at the prompt's" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    const c = dsv41_config.ofPtr(&config).?;
    const seq: u64 = 64;
    const reply: u32 = 1_000_000;
    const stored = c.stateReservedBytes(true, seq + reply) + c.stateFixedBytes(config.drafterOn());
    const decode = c.forwardCap(dsv41_config.verify_rows, seq + reply + dsv41_config.verify_rows);
    try t.expect(bills_ledger.prefillNeededAtChunk(&config, seq, reply, 16, 2048, .{}) >= stored + decode);
}

// Contract (engine-memory-admission, Admission): an explicit max_tokens that does not fit is refused by name, with the
// largest max_tokens that fits; any value a refusal names is admitted when applied.
test "DeepSeek: a refusal caused by max_tokens names the max_tokens and the context that fit, and both are admitted when applied" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    config.num_attention_heads = 64;
    config.pinned_context = 1_048_576;
    config.expert_fill_peak_bytes = bills_policy.billedFillPeakBytes(&config, 9_911 << 20);
    config.expert_borrow_bytes = 0;
    {
        const seq: u64 = 64;
        const asked: u32 = 1_000_000;
        const needed = bills_ledger.prefillNeededAtChunk(&config, seq, asked, 16, 512, .{});
        const prompt_alone = bills_ledger.prefillNeededAtChunk(&config, seq, 1, 16, 512, .{});
        const available = prompt_alone + (needed - prompt_alone) / 2;
        const bill = bills.creditedAdmissionBill(&config, needed, available, 0, 0, 512);
        try t.expect(!bill.fits());
        const r = bills.requestContextRefusal(&config, seq, asked, @import("../kv_quant.zig").KVQuantConfig.dense, bill, .{}) orelse return error.TestExpectedRefusalFigures;
        try t.expect(r.fitting_max_tokens > 0 and r.fitting_max_tokens < asked);
        try t.expect(bills_ledger.prefillNeededAtChunk(&config, seq, r.fitting_max_tokens, 16, 512, .{}) <= available);
        try t.expect(r.maximum > seq);
        try t.expect(bills_ledger.prefillNeededAtChunk(&config, seq, @intCast(r.maximum - seq), 16, 512, .{}) <= available);
    }
}

// Contract (a1fcae5c): admission, the chunk width, the warm, image encodes and DeepSeek's borrow read one headroom. An
// encode on the engine runs under a cap of its bill (`arch_serve.enterVision`), so it reuses the free buffers a forward
// under its cap reuses, which the live headroom counts out as parked.
test "DeepSeek: an image encode on a Cooler load reads the headroom a forward of its size reads: the free buffers it reuses count" {
    const gb: u64 = 1 << 30;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    const ceiling: u64 = 40 * gb;
    const active: u64 = 30 * gb;
    // The engine keeps a prefill's scratch as free buffers past the decode pool.
    const free = config.expertPoolBytes() + 2 * gb;
    const h = bills_policy.headroomFrom(&config, ceiling, active, 0, free);
    const bill = h.live + gb;
    // What the borrow lets a forward of `bill` bytes take without releasing a pool, and what an encode of it may take.
    try std.testing.expect(h.forNeed(bill) >= bill);
    try std.testing.expect(h.bound() >= bill);
    // The live part alone, which an encode read before, is short of it.
    try std.testing.expect(h.live < bill);
}

/// A DeepSeek release load's plan at a budget, as the 32 GB rows of dsv41-memory size it: the trunk, MTP and vision
/// resident, a fixed workspace and bounce, and the expert cache the rest of the budget.
const ReleasePlan = struct {
    config: *const model_mod.ModelConfig,
    beside: u64 = 0,
    mtp_on: bool = false,
    const resident: u64 = 9_550_000_000;
    const workspace: u64 = 3_700_000_000;
    const bounce: u64 = 540_000_000;

    pub fn planAt(p: ReleasePlan, budget: u64) ?streaming_budget.PlannedBudget {
        if (budget < resident + workspace + bounce + (1 << 30)) return null;
        var c = p.config.*;
        c.expert_ssd_budget_bytes = budget;
        c.expert_cache_bytes = budget - resident - workspace - bounce;
        c.expert_workspace_bytes = workspace;
        c.expert_bounce_bytes = bounce;
        return .{ .config = c, .resident = resident };
    }

    pub fn needAt(p: ReleasePlan, budget: u64) ?u64 {
        const at = p.planAt(budget) orelse return null;
        return bills_ledger.loadRequirementBytes(&at.config, at.resident, false, 0);
    }
};

test "DeepSeek: the RAM default a load takes passes every check the load runs on the readings at the load, another model's buffers active" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    config.expert_fill_peak_bytes = bills_policy.billedFillPeakBytes(&config, 9_911 << 20);
    config.expert_borrow_bytes = 2_100_000_000;
    const plan = ReleasePlan{ .config = &config };
    const GiB: u64 = 1 << 30;
    const ram: u64 = 128 * GiB;
    const wired: u64 = 125_000 << 20;
    const limits = bills_machine.BudgetLimits{ .wired_limit = wired, .ceiling = wired, .ceiling_name = "iogpu.wired_limit_mb", .margin = GiB, .user_wire = 0, .user_wire_name = "", .user_wire_margin = GiB };
    // A 128 GB Mac at iogpu.wired_limit_mb 125000 with plenty of RAM free, and another model holding 20 GiB on the GPU.
    const readings = bills_machine.FitReadings{ .ceiling = .{ .declared = wired, .working_set = wired, .total_ram = ram, .margin = GiB, .unplanned = GiB }, .active = 20 * GiB, .free = 118 * GiB };
    const d = streaming_budget.ramDefaultAtLoad(.gb128, 0, 5_000_000_000, limits, streaming_budget.BudgetPlanSource.from(ReleasePlan, &plan), readings);
    // It steps down from 108 rather than leave the load to refuse it.
    try t.expect(d.bytes > 0 and d.bytes < 108 * GiB);
    try t.expectEqualStrings("the memory free at the load", d.bound_by);
    const at = plan.planAt(d.bytes).?;
    if (streaming_budget.expertCacheRefusal(&at.config, at.resident, readings)) |refused| {
        var buf: [2048]u8 = undefined;
        std.debug.print("the RAM default {d} GiB is refused at the load:\n{s}\n", .{ d.bytes >> 30, bills_refusal.loadMemoryRefusalText(&buf, refused.refusal) });
        return error.TestUnexpectedResult;
    }
    try t.expect(!bills_machine.memInsufficientForLoad(at.resident, readings.preflightAvailable().bytes, plan.needAt(d.bytes).?));
    // With nothing else on the GPU the same Mac keeps 108.
    var idle = readings;
    idle.active = 0;
    try t.expectEqual(108 * GiB, streaming_budget.ramDefaultAtLoad(.gb128, 0, 5_000_000_000, limits, streaming_budget.BudgetPlanSource.from(ReleasePlan, &plan), idle).bytes);
}

// Contract (engine-memory-admission "Every runtime ceiling..."): the advertised context is admitted when asked, at the readings
// the load saw and after an earlier request left the engine's free buffers (up to its free cap, RAM/16: 2 GiB on 32 GB),
// which admission takes off as parked (`dsv41_bill.parkedBytes`) and a forward reuses under its cap.
test "DeepSeek: a request at the advertised context is admitted at the readings the load saw, and after a request leaves the engine's free buffers" {
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    config.num_attention_heads = 64;
    config.expert_fill_peak_bytes = bills_policy.billedFillPeakBytes(&config, 9_911 << 20);
    const saved = .{ bills_server_state.shared().prefix_cache_mem_flag, bills_server_state.shared().prefix_cache_disk_flag };
    defer {
        bills_server_state.shared().prefix_cache_mem_flag = saved[0];
        bills_server_state.shared().prefix_cache_disk_flag = saved[1];
    }
    bills_server_state.shared().prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };
    bills_server_state.shared().prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 20 << 30, .source = .flag };
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    var bad: u32 = 0;
    var tried: u32 = 0;
    for ([_]u64{ 0, 2_100_000_000 }) |borrow| {
        config.expert_borrow_bytes = borrow;
        const bits = bills_policy.defaultKvBits(&config);
        const active: u64 = 20 * GiB;
        var room: u64 = 1 * GiB;
        while (room <= 24 * GiB) : (room += if (room < 8 * GiB) 512 * MiB else 1 * GiB) for ([_]u64{ 512, 2048 }) |pin| {
            const ceiling = active + room;
            const adv = bills_ledger.advertisedContextAt(&config, bits, ceiling, active, pin);
            if (adv < 64) continue;
            var probe = config;
            probe.pinned_context = adv;
            probe.pinned_prefill_chunk = @intCast(pin);
            for ([_]u64{ 0, 512 * MiB, 1 * GiB, 2 * GiB }) |engine_free| {
                const available = bills_policy.admissionAvailableFor(&probe, ceiling, active, engine_free);
                for ([_][2]u64{ .{ adv - 1, 1 }, .{ 15, adv - 15 } }) |req| {
                    tried += 1;
                    const mt: u32 = @intCast(req[1]);
                    const pick = bills_ledger.chooseRequestPrefillChunk(&probe, req[0], mt, bits, available, @intCast(pin), .{});
                    const need = bills_ledger.prefillNeededAtChunk(&probe, req[0], mt, bits, pick, .{});
                    if (need <= available) continue;
                    if (bad < 6) std.debug.print("Cooler, borrowable {d} MB, room {d} MB, pin {d}, engine free {d} MB: advertised {d}; prompt {d} + max_tokens {d} needs {d} MB at width {d}, admission has {d} MB\n", .{ borrow / MiB, room / MiB, pin, engine_free / MiB, adv, req[0], mt, need / MiB, pick, available / MiB });
                    bad += 1;
                }
            }
        };
    }
    try std.testing.expect(tried > 0);
    try std.testing.expectEqual(@as(u32, 0), bad);
}

/// The STQ-1.75bpw pack served fully resident (dsv41-memory#resident): every expert cached, no union workspace, no
/// bounce, and the decoder pools a prefill may release less the union workspace its first release makes.
fn residentPack(lend: bool) !model_mod.ModelConfig {
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .expert_resident = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    config.expert_cache_bytes = 111_400_000_000;
    config.expert_borrow_bytes = if (lend) dsv41_borrow.plannedBytes(dsv41_config.ofPtr(&config).?, true, config.expert_cache_bytes) - 3_540_000_000 else 0;
    return config;
}

const resident_weights: u64 = 9_000_000_000;

test "DeepSeek: a resident load with no decoder pool to lend bills its widest forward whole" {
    const t = std.testing;
    const config = try residentPack(false);
    const c = dsv41_config.ofPtr(&config).?;
    const top = bills_ledger.widestServedRung(&config);
    try t.expectEqual(@as(u64, 0), dsv41_borrow.plannedBytes(c, false, config.expert_cache_bytes));
    try t.expectEqual(@as(u64, 0), bills_policy.lendableBytes(&config));
    const seq: u64 = 4096;
    const wide = c.chunkCap(top, seq) - bills_policy.BILL_MARGIN_BYTES;
    try t.expect(wide >= dsv41_wide_bytes.bytes(c, bills_ledger.requestForwardRows(&config, seq, top, 0), seq));
    try t.expect(bills_ledger.prefillNeededAtChunk(&config, seq, 256, bills_policy.defaultKvBits(&config), top, .{}) >= wide);
}

test "DeepSeek: a request's bill never falls as its prompt grows within a context, its checkpoints in RAM or SSD-first" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    const launch = bills_server_state;
    const saved = .{ launch.shared().prefix_cache_mem_flag, launch.shared().ssm_checkpoint_stride };
    defer {
        launch.shared().prefix_cache_mem_flag = saved[0];
        launch.shared().ssm_checkpoint_stride = saved[1];
    }
    launch.shared().ssm_checkpoint_stride = 2048;
    var falls: u32 = 0;
    for ([_]bool{ false, true }) |ram| for ([_]u64{ 2048, 8192 }) |chunk| for ([_]u64{ 9_000, 131_072, 1_000_000 }) |ctx| {
        launch.shared().prefix_cache_mem_flag = .{ .enabled = ram, .bytes = if (ram) launch.PREFIX_CACHE_MEM_DEFAULT else 0, .source = .flag };
        config.pinned_context = @intCast(ctx);
        var prev: u64 = 0;
        var p: u64 = 1;
        while (p <= ctx) {
            const b = bills_ledger.prefillNeededAtChunk(&config, p, @intCast(ctx - p), 16, chunk, .{});
            if (b < prev) {
                falls += 1;
                if (falls < 10) std.debug.print("ram {} chunk {d} ctx {d}: prompt {d} bills {d} B under the prompt before it\n", .{ ram, chunk, ctx, p, prev - b });
            }
            prev = b;
            if (p == ctx) break;
            if (p < 64 or ctx - p <= 8) {
                p += 1;
                continue;
            }
            // Sparse log sampling with exact checkpoint/page boundaries (±1 around 2048/4096/8192 and tail).
            var next = @min(ctx, p + @max(@as(u64, 1), p / 12));
            for ([_]u64{ 511, 512, 513, 2047, 2048, 2049, 4095, 4096, 4097, 8191, 8192, 8193 }) |mark| {
                if (p < mark and mark < next) {
                    next = mark;
                    break;
                }
            }
            p = next;
        }
    };
    try t.expectEqual(@as(u32, 0), falls);
}

test "DeepSeek's forward caps carry no growth for the row stores: a request makes them at its last row" {
    const t = std.testing;
    const c = try dsv41_config.parseText(dsv41_config.release_config);
    for ([_]u64{ 8192, 1 << 20 }) |seq| {
        try t.expectEqual(dsv41_config.narrow_rows * seq * 4 * 3 + dsv41_config.cap_fixed_bytes, c.forwardCap(dsv41_config.verify_rows, seq));
        try t.expectEqual(dsv41_wide_bytes.bytes(&c, 2048, seq) + bills_policy.BILL_MARGIN_BYTES, c.forwardCap(2048, seq));
    }
}

test "DeepSeek: a request bound to its last row bills its stores whole at the first chunk that appends and nothing after" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    const c = dsv41_config.ofPtr(&config).?;
    const end: u32 = 9000;
    var room: @import("../kv_cache.zig").Room = .{};
    room.hold = .{ .end = end };
    // A chunk wide enough that every store appends: the stores are made at the rows the request ends at.
    const first = dsv41_bill.chunkGrowthBytes(&config, 8, 2048, 0, room).?;
    try t.expectEqual(c.stateReservedBytes(true, end), first);
    const after = dsv41_bill.roomAfter(&config, 2048, 0, room).?;
    try t.expectEqual(@as(u64, 0), dsv41_bill.chunkGrowthBytes(&config, 8, 2048, 2048, after).?);
}

test "DeepSeek: warmNeedBytes covers warmRequestBill with DSpark on Cooler" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    const floor: u64 = bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1];
    const req = bills.warmRequestBill(&config, bills_policy.defaultKvBits(&config), floor, true);
    const need = bills_ledger.warmNeedBytes(&config);
    errdefer std.debug.print("dsv41 floor={d}: warmNeedBytes={d} MB, warmRequestBill={d} MB\n", .{ floor, need >> 20, req >> 20 });
    try t.expect(need >= req);
}

test "a resident DeepSeek load's cold bill holds its Engram row caches, as a streamed load's split does (DSV41_STQ_TINY)" {
    const path = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const io = std.testing.io;
    const a = std.testing.allocator;
    var cfg = try model_parse.parseConfig(io, a, path);
    defer cfg.deinit(a);
    const caches = @import("../engram_types.zig").cacheBytes(dsv41_config.ofPtr(&cfg).?.engram);
    try std.testing.expect(caches > 0);
    var none = cfg;
    dsv41_config.ofMut(&none).?.engram.n = 0;
    const with = try model_load_streaming.sushiResidentLoadBytes(io, a, path, &cfg, false, false);
    const without = try model_load_streaming.sushiResidentLoadBytes(io, a, path, &none, false, false);
    try std.testing.expectEqual(caches, with - without);
}

test "DeepSeek static bill: ledgerArch on Cooler, ledgerTerms covers state across 1M, and chooseLedgerPrefillChunk picks widest fitting rung" {
    const t = std.testing;
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;

    try t.expect(bills_ledger.ledgerArch(&config));

    const c = dsv41_config.ofPtr(&config).?;
    const kv = bills_policy.defaultKvBits(&config);
    const terms = dsv41_bill.ledgerTerms(&config, kv, 2048).?;
    for ([_]u64{ 1, 4096, 131_072, 1_000_000 }) |reach| {
        const want = c.stateReservedBytes(true, reach) +| c.stateFixedBytes(true);
        try t.expect(terms.at(reach) >= want);
    }

    const arena_struct = struct {
        fn at(_: *anyopaque, chunk: u32) anyerror!u64 {
            return (128 << 20) + @as(u64, chunk) * (512 << 10);
        }
        var tok: u8 = 0;
        const iface: bills.ArenaAt = .{ .ctx = &tok, .at = at };
    };
    const bounds: bills_ledger.ChunkBounds = .{ .min = 512, .max = 8192 };
    const ctx: u64 = 16_384;
    config.overrides.ctx = @intCast(ctx);
    const room_8192 = (try arena_struct.iface.of(8192)) + terms.at(ctx);
    try t.expectEqual(@as(u32, 8192), (try bills_ledger.chooseLedgerPrefillChunk(&config, bounds, .{ .room = room_8192, .arena = arena_struct.iface })).chunk);
    const room_512 = (try arena_struct.iface.of(512)) + dsv41_bill.ledgerTerms(&config, kv, 512).?.at(ctx);
    try t.expectEqual(@as(u32, 512), (try bills_ledger.chooseLedgerPrefillChunk(&config, bounds, .{ .room = room_512, .arena = arena_struct.iface })).chunk);
    try t.expect((try bills_ledger.chooseLedgerPrefillChunk(&config, bounds, .{ .room = room_512 - 1, .arena = arena_struct.iface })) == .refused);
}

test "DeepSeek static bill: ledgerTerms covers all point_slots plus verify and spec_undo fixed owners" {
    const t = std.testing;
    const store = @import("dsv41_store.zig");
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;

    const c = dsv41_config.ofPtr(&config).?;
    const kv = bills_policy.defaultKvBits(&config);
    const terms = dsv41_bill.ledgerTerms(&config, kv, 2048).?;

    // `dsv41_store.ensureFixedOwners` pre-allocates `point_slots` (12) full copies of the fixed rings
    // (window + slack, pend_kv, pend_gate, ds) on exclusive Cooler loads, plus verify_* and spec_undo buffers.
    const raw_fixed = c.stateFixedBytes(true);
    const min_points_raw = @as(u64, store.point_slots) * raw_fixed;
    try t.expect(terms.points >= min_points_raw);

    // Without DSpark, spec_undo and point slots drop ring_slack and DSpark stage rings, and non-KV-source r>1 layers
    // do not inflate fixed owners or point slots.
    var no_draft = config;
    no_draft.stream_mtp_head = false;
    dsv41_config.ofMut(&no_draft).?.dspark = .{};
    const terms_no_draft = dsv41_bill.ledgerTerms(&no_draft, kv, 2048).?;
    try t.expect(terms_no_draft.points < terms.points);
    try t.expect(terms_no_draft.points >= @as(u64, store.point_slots) * dsv41_config.ofPtr(&no_draft).?.stateFixedBytes(false));
    try t.expect(terms_no_draft.fixed < terms.fixed);
}

test "DeepSeek static bill: a load that joins rows bills every point slot a seat's state carries" {
    const t = std.testing;
    const store = @import("dsv41_store.zig");
    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true, .expert_resident = true };
    config.setOwnConfig(try dsv41_config.releaseStqForTest());
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    try t.expect(@import("dsv41_sched.zig").coolerRows(&config).rows > 1);
    // A seat's record keeps what a one-row load's does, in the same slots of its state (`ensureFixedOwners`).
    const terms = dsv41_bill.ledgerTerms(&config, bills_policy.defaultKvBits(&config), 2048).?;
    try t.expect(terms.points >= @as(u64, store.point_slots) * dsv41_config.ofPtr(&config).?.stateFixedBytes(config.drafterOn()));
}

test "DeepSeek loop bill: extra_layers == 0 and resident == 0 are zero and leave every existing bill unchanged; extra_layers > 0 bills exact pool-classed SWA window rings" {
    const t = std.testing;
    const pool_class = @import("../tensor/pool_class.zig");
    const dsv41_loop = @import("dsv41_loop.zig");

    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;

    const c = dsv41_config.ofPtr(&config).?;
    const kv = bills_policy.defaultKvBits(&config);

    // Loop OFF identity: zero extra resident and ring bytes, existing ledgerTerms unchanged.
    try t.expectEqual(@as(u64, 0), dsv41_bill.loopResidentBytes(0));
    try t.expectEqual(@as(u64, 0), dsv41_bill.loopExtraRingBytes(c, 0));
    try t.expectEqual(@as(u64, 0), dsv41_bill.loopExtraRingBytesWith(c, 0, false));
    const base_terms = dsv41_bill.ledgerTerms(&config, kv, 2048).?;
    try t.expectEqual(base_terms.fixed, base_terms.fixed + dsv41_bill.loopExtraRingBytes(c, 0));

    // Loop ON: residentBytes passes through exact adapter weight bytes; extra rings scale linearly with (depth - 1) * core_len.
    const adapter_bytes: u64 = 180 << 20;
    try t.expectEqual(adapter_bytes, dsv41_bill.loopResidentBytes(adapter_bytes));

    const mt: dsv41_loop.Meta = .{
        .core_start = 24,
        .core_end = 36,
        .passes = 3,
        .entry_rank = 128,
        .dim = 5120,
        .hc = 4,
        .lora_scale = 2,
        .round = .trainer,
        .control = false,
        .entry_sha256 = @splat(0),
        .has_core = true,
        .has_coda = true,
    };
    const extra_d2 = dsv41_loop.extraLayers(mt, 2);
    const extra_d3 = dsv41_loop.extraLayers(mt, 3);
    try t.expectEqual(@as(usize, 12), extra_d2);
    try t.expectEqual(@as(usize, 24), extra_d3);

    const one_ring_dspark = pool_class.poolBytes(@intCast((@as(u64, c.window) + dsv41_config.ring_slack) * @as(u64, c.head_dim) * dsv41_config.act_bytes));
    const one_ring_plain = pool_class.poolBytes(@intCast(@as(u64, c.window) * @as(u64, c.head_dim) * dsv41_config.act_bytes));
    try t.expect(one_ring_dspark >= (@as(u64, c.window) + dsv41_config.ring_slack) * @as(u64, c.head_dim) * dsv41_config.act_bytes);
    try t.expect(one_ring_plain >= @as(u64, c.window) * @as(u64, c.head_dim) * dsv41_config.act_bytes);

    try t.expectEqual(@as(u64, 12) * one_ring_dspark, dsv41_bill.loopExtraRingBytes(c, extra_d2));
    try t.expectEqual(@as(u64, 24) * one_ring_dspark, dsv41_bill.loopExtraRingBytes(c, extra_d3));
    try t.expectEqual(@as(u64, 12) * one_ring_plain, dsv41_bill.loopExtraRingBytesWith(c, extra_d2, false));

    var no_dspark = c.*;
    no_dspark.dspark = .{};
    try t.expectEqual(@as(u64, 12) * one_ring_plain, dsv41_bill.loopExtraRingBytes(&no_dspark, extra_d2));

    // SUSHI_LOOP_RING_WINDOW billing: 0 == default, N < window shrinks per-ring bytes, N >= window keeps full SWA ring.
    try t.expectEqual(dsv41_bill.loopExtraRingBytesWith(c, extra_d3, true), dsv41_bill.loopExtraRingBytesWithWindow(c, extra_d3, true, 0));
    try t.expectEqual(dsv41_bill.loopExtraRingBytesWith(c, extra_d3, true), dsv41_bill.loopExtraRingBytesWithWindow(c, extra_d3, true, 4096));
    const one_ring_cap32 = pool_class.poolBytes(@intCast((@as(u64, 32) + dsv41_config.ring_slack) * @as(u64, c.head_dim) * dsv41_config.act_bytes));
    const cap32_bytes = dsv41_bill.loopExtraRingBytesWithWindow(c, extra_d3, true, 32);
    try t.expectEqual(@as(u64, 24) * one_ring_cap32, cap32_bytes);
    try t.expect(cap32_bytes < dsv41_bill.loopExtraRingBytesWithWindow(c, extra_d3, true, 0));
}

test "DeepSeek static bill: --memory-budget-gb scales expert slots down for --max-concurrent > 1, preserves room in chooseLedgerPrefillChunk, and matches cold-load gate" {
    const t = std.testing;
    const settings_resolve = @import("../settings_resolve.zig");
    const static_bill = @import("../billing/static_bill.zig");
    const GiB: u64 = 1 << 30;

    var cfg = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .expert_streaming = true,
        .expert_layout = .trellis_k4,
        .stream_mtp_head = false,
        .has_vision = true,
        .keeps_tower = true,
    };
    cfg.setOwnConfig(try dsv41_config.releaseStqForTest());
    dsv41_config.ofMut(&cfg).?.dspark = .{};
    const own = dsv41_config.ofPtr(&cfg).?;
    cfg.num_hidden_layers = own.layers;
    cfg.first_k_dense_replace = 0;
    cfg.num_experts = own.experts;
    cfg.num_experts_per_tok = own.top_k;
    cfg.hidden_size = own.dim;
    cfg.moe_intermediate_size = own.moe_inter;
    cfg.expert_hidden = own.moe_inter;
    cfg.max_position_embeddings = 1_048_576;
    cfg.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);

    // Release 1.75bpw-class geometry: 384 experts across 58 MoE layers (~358.6 MiB/slot => ~134.5 GiB all experts).
    const layers: u64 = cfg.expertLayerCount();
    const experts: u64 = cfg.keptExperts();
    const per_expert: u64 = 6_635_000;
    cfg.expert_shape = .{
        .union_sets = 2,
        .all_bytes = layers * experts * per_expert,
        .pool_bytes = cfg.expertPoolBytes(),
    };
    const pack: streaming_budget.StreamingPack = .{
        .streamed = cfg,
        .split = .{ .trunk = 5_460_000_000, .mtp = 0, .vision = 973_000_000 },
        .per_expert = per_expert,
    };

    const saved_ctx = bills_server_state.shared().server_config.max_context_size;
    const saved_conc = bills_server_state.shared().max_concurrent_flag;
    const saved_min_chunk = settings_resolve.shared().launch.prefill_chunk_min;
    const saved_max_chunk = settings_resolve.shared().launch.prefill_chunk_max;
    const saved_margin = bills_machine.billMarginOverride().*;
    defer {
        bills_server_state.shared().server_config.max_context_size = saved_ctx;
        bills_server_state.shared().max_concurrent_flag = saved_conc;
        settings_resolve.shared().launch.prefill_chunk_min = saved_min_chunk;
        settings_resolve.shared().launch.prefill_chunk_max = saved_max_chunk;
        bills_machine.billMarginOverride().* = saved_margin;
    }
    bills_server_state.shared().server_config.max_context_size = 1_000_000;
    settings_resolve.shared().launch.prefill_chunk_min = null;
    settings_resolve.shared().launch.prefill_chunk_max = null;
    bills_machine.billMarginOverride().* = bills_machine.MEASURED_G17_BILL_MARGIN_BYTES;

    // 1. At both endpoint budgets (99, 105 GiB), --max-concurrent 3 trades expert slots down so all 3 1M-token
    //    requests + analytical arena floor + margin fit inside B (zero shortfall, matching sealFloorBytes).
    for ([_]u64{ 99 * GiB, 105 * GiB }) |B| {
        bills_server_state.shared().max_concurrent_flag = 1;
        const ev1 = (try streaming_budget.solveMemoryBudgetForPack(&pack, B, true, 0, false)).fits;
        try t.expectEqual(@as(u32, 1), ev1.config.max_concurrent);

        bills_server_state.shared().max_concurrent_flag = 3;
        const ev3 = (try streaming_budget.solveMemoryBudgetForPack(&pack, B, true, 0, false)).fits;
        try t.expectEqual(@as(u32, 3), ev3.config.max_concurrent);
        try t.expect(!ev3.breakdown.resident);
        try t.expect(ev3.breakdown.slots_per_layer < ev1.breakdown.slots_per_layer);
        try t.expect(ev3.breakdown.total_need_bytes <= B);

        const kv = bills_policy.defaultKvBits(&ev3.config);
        const terms = dsv41_bill.ledgerTerms(&ev3.config, kv, 512).?;
        const arena_res = bills_ledger.ledgerArenaFloorBytes(&ev3.config);
        const host_oh = bills_policy.hostOverheadBytes(&ev3.config);
        const model_bill_res = ev3.breakdown.weights_budget_bytes +| bills_machine.billMarginBytes() +| host_oh +| arena_res;
        try t.expect(ev3.breakdown.reserved_chunk >= 2048);
        try t.expect(model_bill_res +| 3 *| terms.at(1_000_000) <= B);
        try t.expectEqual(
            static_bill.sealFloorBytes(&ev3.config, B, model_bill_res, terms, 1_000_000),
            @min(B, ev3.breakdown.total_need_bytes),
        );

        // Stage-1 registry cold-load gate agrees with Stage-2 solveMemoryBudgetForPack.
        const gate3 = (try streaming_budget.resolveStreamedColdLoadGate(&pack, .total_memory, B, true, false, false)).gate_bytes;
        try t.expectEqual(ev3.breakdown.total_need_bytes, gate3);

        // Serve-side chooseLedgerPrefillChunk admits the reserved 2048 chunk while preserving all 3 concurrent 1M slots.
        const AnalyticalArena = struct {
            cfg_ptr: *const model_mod.ModelConfig,
            kv_bits: u64,
            fn at(ctx_ptr: *anyopaque, chunk: u32) anyerror!u64 {
                const self: *const @This() = @ptrCast(@alignCast(ctx_ptr));
                return bills_policy.warmChunkPeakBytes(self.cfg_ptr, self.kv_bits, chunk);
            }
        };
        var aa = AnalyticalArena{ .cfg_ptr = &ev3.config, .kv_bits = kv };
        const arena_iface: bills.ArenaAt = .{ .ctx = &aa, .at = AnalyticalArena.at };
        const open_room = B -| ev3.breakdown.weights_budget_bytes -| bills_machine.billMarginBytes() -| host_oh;
        const bounds: bills_ledger.ChunkBounds = .{ .min = 512, .max = 2048 };
        const chosen = (try bills_ledger.chooseLedgerPrefillChunk(&ev3.config, bounds, .{ .room = open_room, .arena = arena_iface })).chunk;
        try t.expectEqual(@as(u32, 2048), chosen);
        try t.expect((try arena_iface.of(chosen)) +| 3 *| terms.at(1_000_000) <= open_room);
    }

    // 2. Pinning --prefill-chunk-min 2048 reserves the 2048-row arena up front beside all 3 concurrent 1M slots.
    bills_server_state.shared().max_concurrent_flag = 3;
    settings_resolve.shared().launch.prefill_chunk_min = 2048;
    const ev3_2048 = (try streaming_budget.solveMemoryBudgetForPack(&pack, 99 * GiB, true, 0, false)).fits;
    try t.expectEqual(@as(u32, 3), ev3_2048.config.max_concurrent);
    const arena_2048 = bills_policy.warmChunkPeakBytes(&ev3_2048.config, bills_policy.defaultKvBits(&ev3_2048.config), 2048);
    const terms_2048 = dsv41_bill.ledgerTerms(&ev3_2048.config, bills_policy.defaultKvBits(&ev3_2048.config), 2048).?;
    try t.expect(ev3_2048.breakdown.weights_budget_bytes +| bills_machine.billMarginBytes() +| arena_2048 +| 3 *| terms_2048.at(1_000_000) <= 99 * GiB);

    // 3. Fallback when room cannot fit 3 full-context slots even at 512 (e.g. tight unbudgeted resident load):
    //    chooseLedgerPrefillChunk stays at min (512) rather than widening past min and stealing concurrent KV room,
    //    remains monotonically non-decreasing in room for both explicit and auto context, and widens to 1024/2048
    //    only once room covers arena(c) + 3 * terms.at(tokens).
    settings_resolve.shared().launch.prefill_chunk_min = null;
    var tight_cfg = ev3_2048.config;
    tight_cfg.max_concurrent = 3;
    const kv = bills_policy.defaultKvBits(&tight_cfg);
    const terms_tight = dsv41_bill.ledgerTerms(&tight_cfg, kv, 512).?;
    const TightArena = struct {
        fn at(_: *anyopaque, chunk: u32) anyerror!u64 {
            return (256 << 20) + @as(u64, chunk) * (512 << 10);
        }
        var tok: u8 = 0;
        const iface: bills.ArenaAt = .{ .ctx = &tok, .at = at };
    };
    const bounds_t: bills_ledger.ChunkBounds = .{ .min = 512, .max = 2048 };
    const a512 = try TightArena.iface.of(512);
    const a1024 = try TightArena.iface.of(1024);
    const a2048 = try TightArena.iface.of(2048);
    const t1m = terms_tight.at(1_000_000);
    const room_single_only = a1024 + t1m;
    try t.expect(room_single_only < a512 + 3 * t1m);
    try t.expectEqual(@as(u32, 512), (try bills_ledger.chooseLedgerPrefillChunk(&tight_cfg, bounds_t, .{ .room = room_single_only, .arena = TightArena.iface })).chunk);
    // One byte below 3 full-context slots at 512 must NOT jump to 2048 and then drop back to 512.
    try t.expectEqual(@as(u32, 512), (try bills_ledger.chooseLedgerPrefillChunk(&tight_cfg, bounds_t, .{ .room = a512 + 3 * t1m - 1, .arena = TightArena.iface })).chunk);
    try t.expectEqual(@as(u32, 512), (try bills_ledger.chooseLedgerPrefillChunk(&tight_cfg, bounds_t, .{ .room = a512 + 3 * t1m, .arena = TightArena.iface })).chunk);
    try t.expectEqual(@as(u32, 1024), (try bills_ledger.chooseLedgerPrefillChunk(&tight_cfg, bounds_t, .{ .room = a1024 + 3 * t1m, .arena = TightArena.iface })).chunk);
    try t.expectEqual(@as(u32, 2048), (try bills_ledger.chooseLedgerPrefillChunk(&tight_cfg, bounds_t, .{ .room = a2048 + 3 * t1m, .arena = TightArena.iface })).chunk);

    // Full monotonicity sweep across single-slot and 3-slot rung boundaries for both explicit 1M and auto context.
    for ([_]u32{ 1_000_000, 0 }) |ctx_mode| {
        bills_server_state.shared().server_config.max_context_size = ctx_mode;
        tight_cfg.pinned_context = 0;
        const probes = [_]u64{
            a512 + t1m,
            a1024 + t1m,
            a2048 + t1m,
            a512 + 3 * t1m - 1,
            a512 + 3 * t1m,
            a1024 + 3 * t1m - 1,
            a1024 + 3 * t1m,
            a2048 + 3 * t1m - 1,
            a2048 + 3 * t1m,
        };
        var prev_chunk: u32 = 0;
        for (probes) |r| {
            const c = (try bills_ledger.chooseLedgerPrefillChunk(&tight_cfg, bounds_t, .{ .room = r, .arena = TightArena.iface })).chunk;
            try t.expect(c >= prev_chunk);
            prev_chunk = c;
        }
        try t.expectEqual(@as(u32, 2048), prev_chunk);
    }
    bills_server_state.shared().server_config.max_context_size = 1_000_000;

    // 4. memoryBudgetThatFits respects max_concurrent = 3 under a 99 GiB ceiling, and low budgets where
    //    streamedRowsCap clamps max_concurrent below 3 still fit cleanly at the clamped concurrency.
    const readings_99: bills_machine.FitReadings = .{
        .ceiling = .{ .working_set = 99 * GiB, .total_ram = 128 * GiB },
        .free = 99 * GiB,
    };
    const fit_t = streaming_budget.memoryBudgetThatFits(1005, &pack, true, 0, false, readings_99);
    try t.expect(fit_t >= 990 and fit_t <= 993);
    const ev_fit = (try streaming_budget.solveMemoryBudgetForPack(&pack, streaming_budget.memoryBudgetTenthsToBytes(fit_t), true, 0, false)).fits;
    try t.expect(ev_fit.breakdown.total_need_bytes <= 99 * GiB);
    try t.expect(streaming_budget.expertCacheRefusal(&ev_fit.config, ev_fit.resident, readings_99) == null);
    const ev_over = (try streaming_budget.solveMemoryBudgetForPack(&pack, streaming_budget.memoryBudgetTenthsToBytes(fit_t + 1), true, 0, false)).fits;
    try t.expect(ev_over.breakdown.total_need_bytes > 99 * GiB);

    const low_ev = (try streaming_budget.solveMemoryBudgetForPack(&pack, 20 * GiB, true, 0, false)).fits;
    try t.expect(low_ev.config.max_concurrent < 3);
    try t.expect(low_ev.breakdown.total_need_bytes <= 20 * GiB);
}

test "DeepSeek RAM default: per-candidate concurrency honors streamedRowsCap and explicit --ctx-size across RAM tiers" {
    const t = std.testing;
    const status = @import("../status.zig");
    const GiB: u64 = 1 << 30;

    var cfg = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .expert_streaming = true,
        .expert_layout = .trellis_k4,
        .stream_mtp_head = false,
        .has_vision = true,
        .keeps_tower = true,
    };
    cfg.setOwnConfig(try dsv41_config.releaseStqForTest());
    dsv41_config.ofMut(&cfg).?.dspark = .{};
    const own = dsv41_config.ofPtr(&cfg).?;
    cfg.num_hidden_layers = own.layers;
    cfg.first_k_dense_replace = 0;
    cfg.num_experts = own.experts;
    cfg.num_experts_per_tok = own.top_k;
    cfg.hidden_size = own.dim;
    cfg.moe_intermediate_size = own.moe_inter;
    cfg.expert_hidden = own.moe_inter;
    cfg.max_position_embeddings = 1_048_576;
    cfg.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);

    // STQ-2.7bpw-class geometry (~556 MiB/slot across 58 MoE layers, ~214 GiB all experts => streams on 48/64/128 GB).
    const layers: u64 = cfg.expertLayerCount();
    const experts: u64 = cfg.keptExperts();
    const per_expert: u64 = 9_600_000;
    const geom: streaming_budget.StreamingGeometry = .{
        .layout = .trellis_k4,
        .raw_split = .{ .trunk = 5_460_000_000, .mtp = 0, .vision = 973_000_000 },
        .bill = .{
            .expert_bytes = per_expert,
            .shape = .{
                .union_sets = 2,
                .all_bytes = layers * experts * per_expert,
                .pool_bytes = cfg.expertPoolBytes(),
            },
        },
    };

    const saved_ctx = bills_server_state.shared().server_config.max_context_size;
    const saved_conc = bills_server_state.shared().max_concurrent_flag;
    const saved_ceil = bills_machine.staticCeilingOverride().*;
    const saved_wired = bills_machine.wiredLimitMbOverride().*;
    const saved_total = status.shared().total_mem_override;
    defer {
        bills_server_state.shared().server_config.max_context_size = saved_ctx;
        bills_server_state.shared().max_concurrent_flag = saved_conc;
        bills_machine.staticCeilingOverride().* = saved_ceil;
        bills_machine.wiredLimitMbOverride().* = saved_wired;
        status.shared().total_mem_override = saved_total;
    }

    const plan = streaming_budget.PreparedBudgetPlanner{
        .config = &cfg,
        .geom = geom,
        .vision = true,
        .assistant = 0,
        .beside = 0,
        .mtp_on = false,
    };
    const plan_src = streaming_budget.BudgetPlanSource.from(streaming_budget.PreparedBudgetPlanner, &plan);
    const preflight = streaming_budget.NeedPlanner.from(streaming_budget.PreparedBudgetPlanner, &plan);

    // Compute exact resident_need once at an unbounded budget.
    const unbounded: u64 = 1 << 50;
    const res_plan = try streaming_budget.planFromGeometry(&geom, &cfg, unbounded, true, 0, false);
    const res_led = res_plan.resolved.ledger.?;
    try t.expect(res_led.resident);
    const resident_need = res_led.trunk_bytes +| res_led.mtp_bytes +| res_led.vision_bytes +| res_led.pool_bytes +| res_led.cache_bytes;
    const resBeside = struct {
        fn of(base: *const model_mod.ModelConfig, p: streaming_budget.StreamingPlan) u64 {
            var c = base.*;
            streaming_budget.applyStreamingPlan(&c, p, 1 << 50);
            return streaming_budget.plannedRamDefaultBeside(&c);
        }
    }.of;

    // 1. Deterministic tier sweep via ramDefaultBudgetForPlan across 48/64/128/256 GB limits (host-independent).
    const mkLim = struct {
        fn of(ceiling: u64, wired: u64, margin: u64) bills_machine.BudgetLimits {
            return .{
                .wired_limit = wired,
                .ceiling = ceiling,
                .ceiling_name = if (wired > 0) "iogpu.wired_limit_mb" else "the GPU working-set limit",
                .margin = margin,
                .user_wire = 0,
                .user_wire_name = "",
                .user_wire_margin = GiB,
            };
        }
    }.of;

    // 48 GB Mac (36 GiB ceiling) + --max-concurrent 16 (auto-ctx): honors streamedRowsCap, never crushes to 6 GiB.
    bills_server_state.shared().server_config.max_context_size = 0;
    bills_server_state.shared().max_concurrent_flag = 16;
    const lim48 = mkLim(36 * GiB, 0, 0);
    const d48_auto = streaming_budget.ramDefaultBudgetForPlan(.gb48, resident_need, resBeside(&cfg, res_plan), lim48, plan_src, preflight);
    try t.expect(!d48_auto.resident);
    try t.expect(d48_auto.bytes >= 22 * GiB);
    const at48_auto = plan.planAt(d48_auto.bytes).?;
    try t.expect(at48_auto.config.max_concurrent >= 1 and at48_auto.config.max_concurrent <= 2);
    try t.expect(d48_auto.bytes +| streaming_budget.plannedRamDefaultBeside(&at48_auto.config) <= 36 * GiB);
    if (plan.planAt(d48_auto.bytes + GiB)) |next48| {
        try t.expect(d48_auto.bytes + GiB +| streaming_budget.plannedRamDefaultBeside(&next48.config) > 36 * GiB);
    }

    // 64 GB Mac (48 GiB ceiling) + --max-concurrent 16: auto-ctx lands well above 1-row starvation; --ctx-size 32768 lands higher still.
    const lim64 = mkLim(48 * GiB, 0, 0);
    const d64_auto = streaming_budget.ramDefaultBudgetForPlan(.gb64, resident_need, resBeside(&cfg, res_plan), lim64, plan_src, preflight);
    try t.expect(!d64_auto.resident);
    try t.expect(d64_auto.bytes >= 30 * GiB);
    const at64_auto = plan.planAt(d64_auto.bytes).?;
    try t.expect(at64_auto.config.max_concurrent >= 2 and at64_auto.config.max_concurrent < 16);
    try t.expect(d64_auto.bytes +| streaming_budget.plannedRamDefaultBeside(&at64_auto.config) <= 48 * GiB);

    bills_server_state.shared().server_config.max_context_size = 32_768;
    const d64_short = streaming_budget.ramDefaultBudgetForPlan(.gb64, resident_need, resBeside(&cfg, res_plan), lim64, plan_src, preflight);
    const at64_short = plan.planAt(d64_short.bytes).?;
    try t.expect(d64_short.bytes > d64_auto.bytes);
    try t.expect(d64_short.bytes >= 40 * GiB);
    try t.expect(d64_short.bytes +| streaming_budget.plannedRamDefaultBeside(&at64_short.config) <= 48 * GiB);
    if (plan.planAt(d64_short.bytes + GiB)) |next64| {
        try t.expect(d64_short.bytes + GiB +| streaming_budget.plannedRamDefaultBeside(&next64.config) > 48 * GiB);
    }

    // 128 GB Mac (default 96 GiB and raised 125_000 MiB):
    // - --max-concurrent 1 (auto-ctx): raised keeps 108 GiB, default steps by 1-slot beside.
    // - --max-concurrent 16 + --ctx-size 32768: raised keeps exact 108 GiB, default stays far above auto-ctx.
    // - --max-concurrent 16 (auto-ctx): reserves all 16 full-context slots cleanly under ceiling.
    const lim128_def = mkLim(96 * GiB, 0, 0);
    const lim128_raised = mkLim(125_000 << 20, 125_000 << 20, 512 << 20);

    bills_server_state.shared().server_config.max_context_size = 0;
    bills_server_state.shared().max_concurrent_flag = 1;
    const d128_c1_raised = streaming_budget.ramDefaultBudgetForPlan(.gb128, resident_need, resBeside(&cfg, res_plan), lim128_raised, plan_src, preflight);
    try t.expectEqual(108 * GiB, d128_c1_raised.bytes);
    try t.expectEqual(@as(u64, 125_000), d128_c1_raised.wired_limit_mb);
    const d128_c1_def = streaming_budget.ramDefaultBudgetForPlan(.gb128, resident_need, resBeside(&cfg, res_plan), lim128_def, plan_src, preflight);
    const at128_c1_def = plan.planAt(d128_c1_def.bytes).?;
    const beside_c1 = streaming_budget.plannedRamDefaultBeside(&at128_c1_def.config);
    try t.expectEqual((96 * GiB -| beside_c1) / GiB * GiB, d128_c1_def.bytes);

    bills_server_state.shared().server_config.max_context_size = 32_768;
    bills_server_state.shared().max_concurrent_flag = 16;
    const d128_short_raised = streaming_budget.ramDefaultBudgetForPlan(.gb128, resident_need, resBeside(&cfg, res_plan), lim128_raised, plan_src, preflight);
    try t.expectEqual(108 * GiB, d128_short_raised.bytes);
    try t.expectEqual(@as(u64, 125_000), d128_short_raised.wired_limit_mb);
    const d128_short_def = streaming_budget.ramDefaultBudgetForPlan(.gb128, resident_need, resBeside(&cfg, res_plan), lim128_def, plan_src, preflight);
    const at128_short_def = plan.planAt(d128_short_def.bytes).?;
    const short_beside_128 = streaming_budget.plannedRamDefaultBeside(&at128_short_def.config);
    try t.expect(d128_short_def.bytes >= 88 * GiB);
    try t.expect(d128_short_def.bytes +| short_beside_128 <= 96 * GiB);

    bills_server_state.shared().server_config.max_context_size = 0;
    const d128_auto_def = streaming_budget.ramDefaultBudgetForPlan(.gb128, resident_need, resBeside(&cfg, res_plan), lim128_def, plan_src, preflight);
    const at128_auto_def = plan.planAt(d128_auto_def.bytes).?;
    const auto_beside_128 = streaming_budget.plannedRamDefaultBeside(&at128_auto_def.config);
    try t.expect(d128_short_def.bytes >= d128_auto_def.bytes);
    try t.expect(short_beside_128 < auto_beside_128);
    const d128_auto_raised = streaming_budget.ramDefaultBudgetForPlan(.gb128, resident_need, resBeside(&cfg, res_plan), lim128_raised, plan_src, preflight);
    try t.expect(d128_auto_raised.bytes <= 108 * GiB);
    const at128_auto = plan.planAt(d128_auto_raised.bytes).?;
    try t.expect(d128_auto_raised.bytes +| streaming_budget.plannedRamDefaultBeside(&at128_auto.config) <= (125_000 << 20) - (512 << 20));

    // 2. 256 GB Mac: a pack with 15 GiB ceiling headroom above resident stays resident under both --ctx-size 32768
    //    and auto-ctx at --max-concurrent 16 (AUTO_CONC_FLOOR_TOKENS preserves 1x1M + 16x64K without demoting to
    //    streamed), steps down to streamed when headroom is below the auto-ctx floor (5 GiB), and steps down further
    //    under ramDefaultAtLoadForPlan when another model holds 45 GiB active.
    const ceil256 = resident_need + 15 * GiB;
    const lim256_tight = mkLim(ceil256, 0, 0);

    bills_server_state.shared().server_config.max_context_size = 32_768;
    bills_server_state.shared().max_concurrent_flag = 16;
    const d256_short = streaming_budget.ramDefaultBudgetForPlan(.gb256, resident_need, resBeside(&cfg, res_plan), lim256_tight, plan_src, preflight);
    try t.expect(d256_short.resident);
    try t.expectEqual(resident_need, d256_short.bytes);

    bills_server_state.shared().server_config.max_context_size = 0;
    const d256_auto_fits = streaming_budget.ramDefaultBudgetForPlan(.gb256, resident_need, resBeside(&cfg, res_plan), lim256_tight, plan_src, preflight);
    try t.expect(d256_auto_fits.resident);
    try t.expectEqual(resident_need, d256_auto_fits.bytes);

    const res_beside_auto = resBeside(&cfg, res_plan);
    const ceil256_narrow = resident_need + (res_beside_auto -| GiB);
    const lim256_narrow = mkLim(ceil256_narrow, 0, 0);
    const d256_auto = streaming_budget.ramDefaultBudgetForPlan(.gb256, resident_need, res_beside_auto, lim256_narrow, plan_src, preflight);
    try t.expect(!d256_auto.resident);
    try t.expect(d256_auto.bytes < resident_need);

    const readings_busy: bills_machine.FitReadings = .{
        .ceiling = .{ .working_set = ceil256, .total_ram = 256 * GiB },
        .active = 45 * GiB,
        .free = ceil256 - 45 * GiB,
    };
    const d256_busy = streaming_budget.ramDefaultAtLoadForPlan(.gb256, resident_need, resBeside(&cfg, res_plan), lim256_tight, plan_src, readings_busy);
    try t.expect(!d256_busy.resident);
    try t.expect(d256_busy.bytes < d256_auto.bytes);
    const at256_busy = plan.planAt(d256_busy.bytes).?;
    try t.expect(streaming_budget.expertCacheRefusal(&at256_busy.config, at256_busy.resident, readings_busy) == null);

    // 3. Direct model_load_streaming.ramDefaultFromGeometry wiring matches ramDefaultBudgetForPlan on host limits.
    bills_server_state.shared().server_config.max_context_size = 0;
    bills_server_state.shared().max_concurrent_flag = 16;
    bills_machine.staticCeilingOverride().* = 36 * GiB;
    bills_machine.wiredLimitMbOverride().* = 0;
    status.shared().total_mem_override = 48 * GiB;
    const d48_wire = model_load_streaming.ramDefaultFromGeometry(std.testing.io, &cfg, &geom, .gb48, true, 0, null);
    const expected48 = streaming_budget.ramDefaultBudgetForPlan(.gb48, resident_need, resBeside(&cfg, res_plan), bills_machine.defaultBudgetLimitsFor(true), plan_src, preflight);
    try t.expectEqual(expected48.bytes, d48_wire.bytes);
    try t.expectEqual(expected48.resident, d48_wire.resident);

    bills_server_state.shared().server_config.max_context_size = 32_768;
    bills_machine.staticCeilingOverride().* = 125_000 << 20;
    bills_machine.wiredLimitMbOverride().* = 125_000;
    status.shared().total_mem_override = 128 * GiB;
    const d128_wire = model_load_streaming.ramDefaultFromGeometry(std.testing.io, &cfg, &geom, .gb128, true, 0, null);
    const expected128 = streaming_budget.ramDefaultBudgetForPlan(.gb128, resident_need, resBeside(&cfg, res_plan), bills_machine.defaultBudgetLimitsFor(true), plan_src, preflight);
    try t.expectEqual(expected128.bytes, d128_wire.bytes);
    try t.expectEqual(expected128.wired_limit_mb, d128_wire.wired_limit_mb);
}

test "DeepSeek static bill: explicit --ctx-size 1048576 harmonizes with --memory-budget-gb, --max-concurrent 3, planReach, and envelope keys" {
    const t = std.testing;
    const settings_resolve = @import("../settings_resolve.zig");
    const static_bill = @import("../billing/static_bill.zig");
    const GiB: u64 = 1 << 30;

    var cfg = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .expert_streaming = true,
        .expert_layout = .trellis_k4,
        .stream_mtp_head = false,
        .has_vision = true,
        .keeps_tower = true,
    };
    cfg.setOwnConfig(try dsv41_config.releaseStqForTest());
    dsv41_config.ofMut(&cfg).?.dspark = .{};
    const own = dsv41_config.ofPtr(&cfg).?;
    cfg.num_hidden_layers = own.layers;
    cfg.first_k_dense_replace = 0;
    cfg.num_experts = own.experts;
    cfg.num_experts_per_tok = own.top_k;
    cfg.hidden_size = own.dim;
    cfg.moe_intermediate_size = own.moe_inter;
    cfg.expert_hidden = own.moe_inter;
    cfg.max_position_embeddings = 1_048_576;
    cfg.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);

    const layers: u64 = cfg.expertLayerCount();
    const experts: u64 = cfg.keptExperts();
    const per_expert: u64 = 6_635_000;
    cfg.expert_shape = .{
        .union_sets = 2,
        .all_bytes = layers * experts * per_expert,
        .pool_bytes = cfg.expertPoolBytes(),
    };
    const pack: streaming_budget.StreamingPack = .{
        .streamed = cfg,
        .split = .{ .trunk = 5_460_000_000, .mtp = 0, .vision = 973_000_000 },
        .per_expert = per_expert,
    };

    const saved_ctx = bills_server_state.shared().server_config.max_context_size;
    const saved_conc = bills_server_state.shared().max_concurrent_flag;
    const saved_min_chunk = settings_resolve.shared().launch.prefill_chunk_min;
    const saved_max_chunk = settings_resolve.shared().launch.prefill_chunk_max;
    const saved_margin = bills_machine.billMarginOverride().*;
    defer {
        bills_server_state.shared().server_config.max_context_size = saved_ctx;
        bills_server_state.shared().max_concurrent_flag = saved_conc;
        settings_resolve.shared().launch.prefill_chunk_min = saved_min_chunk;
        settings_resolve.shared().launch.prefill_chunk_max = saved_max_chunk;
        bills_machine.billMarginOverride().* = saved_margin;
    }
    settings_resolve.shared().launch.prefill_chunk_min = null;
    settings_resolve.shared().launch.prefill_chunk_max = null;
    bills_machine.billMarginOverride().* = bills_machine.MEASURED_G17_BILL_MARGIN_BYTES;

    // 1. Omitted --ctx-size plans to serve_defaults.context (1,000,000); explicit --ctx-size 1,048,576 plans to 1,048,576.
    bills_server_state.shared().server_config.max_context_size = 0;
    try t.expectEqual(@as(u32, 1_000_000), bills_ledger.planReach(&cfg));
    try t.expectEqual(@as(u32, 1_000_000), bills_ledger.ledgerWindow(&cfg));

    bills_server_state.shared().server_config.max_context_size = 1_048_576;
    try t.expectEqual(@as(u32, 1_048_576), bills_ledger.planReach(&cfg));
    try t.expectEqual(@as(u32, 1_048_576), bills_ledger.ledgerWindow(&cfg));

    // 2. Under --memory-budget-gb 99 --max-concurrent 3 --ctx-size 1048576, solver reserves all 3 full-window slots
    //    and chooseLedgerPrefillChunk admits cleanly with sealFloorBytes matching total_need_bytes.
    bills_server_state.shared().max_concurrent_flag = 3;
    const budget: u64 = 99 * GiB;
    const ev = (try streaming_budget.solveMemoryBudgetForPack(&pack, budget, true, 0, false)).fits;
    try t.expectEqual(@as(u32, 3), ev.config.max_concurrent);
    try t.expect(ev.breakdown.total_need_bytes <= budget);

    const kv = bills_policy.defaultKvBits(&ev.config);
    const terms = dsv41_bill.ledgerTerms(&ev.config, kv, 512).?;
    const arena_res = bills_ledger.ledgerArenaFloorBytes(&ev.config);
    const host_oh = bills_policy.hostOverheadBytes(&ev.config);
    const model_bill_res = ev.breakdown.weights_budget_bytes +| bills_machine.billMarginBytes() +| host_oh +| arena_res;
    try t.expect(ev.breakdown.reserved_chunk >= 2048);
    try t.expect(model_bill_res +| 3 *| terms.at(1_048_576) <= budget);
    try t.expectEqual(
        static_bill.sealFloorBytes(&ev.config, budget, model_bill_res, terms, 1_048_576),
        @min(budget, ev.breakdown.total_need_bytes),
    );

    const AnalyticalArena = struct {
        cfg_ptr: *const model_mod.ModelConfig,
        kv_bits: u64,
        fn at(ctx_ptr: *anyopaque, chunk: u32) anyerror!u64 {
            const self: *const @This() = @ptrCast(@alignCast(ctx_ptr));
            return bills_policy.warmChunkPeakBytes(self.cfg_ptr, self.kv_bits, chunk);
        }
    };
    var aa = AnalyticalArena{ .cfg_ptr = &ev.config, .kv_bits = kv };
    const arena_iface: bills.ArenaAt = .{ .ctx = &aa, .at = AnalyticalArena.at };
    const open_room = budget -| ev.breakdown.weights_budget_bytes -| bills_machine.billMarginBytes() -| host_oh;
    const bounds: bills_ledger.ChunkBounds = .{ .min = 512, .max = 2048 };
    const chosen = (try bills_ledger.chooseLedgerPrefillChunk(&ev.config, bounds, .{ .room = open_room, .arena = arena_iface })).chunk;
    try t.expectEqual(@as(u32, 2048), chosen);
    try t.expect((try arena_iface.of(chosen)) +| 3 *| terms.at(1_048_576) <= open_room);
}

test "DeepSeek ablation bills the unfused Engram and expanded stream" {
    var c = try dsv41_config.parseText(dsv41_config.release_config);
    c.layers = 1;
    c.engram.n = 1;
    c.engram.layers[0] = 0;
    c.wide_arms = .kernels;
    const rows: u64 = 2048;
    const plain = c.forwardCap(rows, rows);
    const cap = dsv41_bill.forwardCapWith;
    try std.testing.expectEqual(plain, cap(&c, rows, rows, false));
    const active = cap(&c, rows, rows, true);
    const stream = rows * c.hc_mult * c.dim * 4;
    try std.testing.expect(active > plain);
    try std.testing.expect(active >= 8 * stream);
    const seqs = [_]u64{ rows, rows + 1 };
    const counts = [_]u64{ 1, 16 };
    try std.testing.expectEqual(c.joinedCap(&seqs), dsv41_bill.joinedCapWith(&c, &seqs, false));
    try std.testing.expect(dsv41_bill.joinedCapWith(&c, &seqs, true) > c.joinedCap(&seqs));
    try std.testing.expectEqual(c.joinedGroupsCap(&counts, &seqs), dsv41_bill.joinedGroupsCapWith(&c, &counts, &seqs, false));
    try std.testing.expect(dsv41_bill.joinedGroupsCapWith(&c, &counts, &seqs, true) > c.joinedGroupsCap(&counts, &seqs));
    c.wide_arms.?.engram_fused = false;
    try std.testing.expectEqual(active, cap(&c, rows, rows, true));

    // Make the final expand the peak, independent of the Engram and routed chain.
    c.engram.n = 0;
    c.moe_inter = 128;
    c.top_k = 1;
    c.wide_arms.?.expand_fused = false;
    const unfused = c.forwardCap(rows, rows);
    const row_f32 = rows * c.dim * 4;
    // FFN ablation projects the unexpanded `[L, dim]` output before `hcExpand` (`projectWrite`: 3 f32 + 1 act).
    try std.testing.expect(cap(&c, rows, rows, true) >= unfused + 3 * row_f32 + row_f32 / 2);
}

test "DeepSeek ablation reserves eager storage beside a mounted plain arena" {
    var config: model_mod.ModelConfig = .{ .model_type = "deepseek_v41", .expert_resident = true, .stream_mtp_head = true, .static_prefill_chunk = 2048 };
    config.setOwnConfig(try dsv41_config.releaseStqForTest());
    const c = dsv41_config.ofPtr(&config).?;
    const bill = dsv41_bill.requestBill;
    try std.testing.expect(bill(&config, 2048, 64, 16, 2048, .{ .ablated = true }).? > bill(&config, 2048, 64, 16, 2048, .{}).?);
    const workspace = dsv41_bill.ablationWorkspace;
    try std.testing.expect(workspace(&config, 4096, 64) >= dsv41_bill.forwardCapWith(c, 2048, 4096, true));
    try std.testing.expect(workspace(&config, 1, 16384) >= dsv41_bill.forwardCapWith(c, dsv41_config.verify_rows, 16385 + dsv41_config.verify_rows, true));
    config.max_concurrent = 4;
    var l: @import("../billing/ledger.zig").Ledger = .{};
    config.static_ledger = &l;
    l.sealFloor(0, 262144, 262144, 0);
    const peer_end = 262144 + dsv41_config.verify_rows;
    const seqs = [_]u64{ 1 + 64 + dsv41_config.verify_rows, peer_end, peer_end, peer_end };
    const hold = bills_policy.billingOf(&config).ablation_workspace.?(&config, 1, 64).?;
    try std.testing.expect(hold >= dsv41_bill.joinedCapWith(c, &seqs, true));
    try std.testing.expect(hold >= dsv41_bill.joinedGroupsCapWith(c, &.{ 1, 1, 2, 4 }, &seqs, true));
    l.context.store(c.max_pos, .release);
    try std.testing.expectEqual(hold, workspace(&config, 1, 64));
}

test "DeepSeek ablation keeps active requests off wide/macro probes" {
    const plans = @import("dsv41_plan.zig");
    const model = @import("dsv41_model.zig");
    var req: model.Request = .{};
    var recorded: plans.Plans = .{ .gpa = std.testing.allocator, .reach = 128 };
    var m: model.Model = undefined;
    m.plans = &recorded;
    m.bound = &req;
    try std.testing.expectEqual(m.plans, plans.forwardPlans(&m));
    req.ablation = .{ .direction = &.{1}, .strength = 0.5, .profile_idx = 0, .hash = 1 };
    try std.testing.expectEqual(@as(?*plans.Plans, null), plans.forwardPlans(&m));
    req.ablation.?.strength = 0;
    try std.testing.expectEqual(m.plans, plans.forwardPlans(&m));
}

test "DeepSeek PassFixed.urows bill: exact pool-classed sizing and cache_unpacked on slots 1..7 at rows_slot=2..6" {
    const t = std.testing;
    const pool_class = @import("../tensor/pool_class.zig");
    const store = @import("dsv41_store.zig");
    const mla = @import("dsv41_mla.zig");
    const c = try dsv41_config.parseText(dsv41_config.release_config);

    // Release geometry: index_topk=512, head_dim=512, act_bytes=2, slot_row_cap=17, live joined slots
    // (`joinedSlotsCap()`: 64 on NAX, 16 on SIMD; compile-time capacity 64).
    const raw_slot: usize = store.slot_row_cap * @as(usize, c.index_topk) * @as(usize, c.head_dim) * dsv41_config.act_bytes;
    const want_slot = pool_class.poolBytes(raw_slot);
    const want_one_row = pool_class.poolBytes(@as(usize, c.index_topk) * @as(usize, c.head_dim) * dsv41_config.act_bytes);
    const live_slots: u64 = store.joinedSlotsCap();
    try t.expectEqual(want_slot, dsv41_bill.passFixedUrowsSlotBytes(&c));
    try t.expectEqual(want_slot, dsv41_bill.passFixedUrowsBytes(&c, false));
    try t.expectEqual(live_slots * want_slot, dsv41_bill.passFixedUrowsBytes(&c, true));
    try t.expectEqual(@as(u64, 0), dsv41_bill.passFixedUrowsDeltaBytes(&c, false));
    try t.expectEqual(
        (live_slots - 1) * (want_slot - want_one_row),
        dsv41_bill.passFixedUrowsDeltaBytes(&c, true),
    );
    try t.expectEqual(
        dsv41_bill.passFixedUrowsBytes(&c, true),
        want_slot + (live_slots - 1) * want_one_row + dsv41_bill.passFixedUrowsDeltaBytes(&c, true),
    );

    // Zero when compressed-KV indexing is disabled.
    var no_idx = c;
    no_idx.index_topk = 0;
    try t.expectEqual(@as(u64, 0), dsv41_bill.passFixedUrowsSlotBytes(&no_idx));
    try t.expectEqual(@as(u64, 0), dsv41_bill.passFixedUrowsBytes(&no_idx, true));
    try t.expectEqual(@as(u64, 0), dsv41_bill.passFixedUrowsDeltaBytes(&no_idx, true));

    // Host-side PassFixed + MLA canCacheUnpacked checks on slots 0..15 (specifically slots 1..7 at rows_slot=2..6).
    var sentinel: u8 = 0;
    const dummy: store.A = .{ .ctx = @ptrCast(&sentinel) };
    var pf: store.PassFixed = .{};
    pf.topk_cap = @intCast(store.slot_row_cap * c.index_topk);
    for (0..store.max_joined_slots) |slot| {
        pf.urows[slot] = dummy;
        pf.uids[slot] = dummy;
        pf.urows_cap[slot] = @intCast(store.PassFixed.urowsSlotElems(&c));
    }
    for (0..store.max_joined_slots) |slot| {
        for (1..7) |rows_slot| {
            try t.expect(mla.canCacheUnpacked(&pf, &c, slot, 0, rows_slot));
            try t.expect(mla.canCacheUnpacked(null, &c, slot, 0, rows_slot));
        }
        try t.expect(mla.canCacheUnpacked(&pf, &c, slot, 0, store.slot_row_cap));
        try t.expect(!mla.canCacheUnpacked(&pf, &c, slot, 0, store.slot_row_cap + 1));
    }
    try t.expect(!mla.canCacheUnpacked(&pf, &c, store.max_joined_slots, 0, 2));
    try t.expect(!mla.canCacheUnpacked(&pf, &c, 1, 0, 0));

    // Undersized legacy 1-row secondary slot rejects rows_slot >= 2 cleanly without overflow.
    pf.urows_cap[4] = @intCast(1 * c.index_topk * c.head_dim);
    try t.expect(mla.canCacheUnpacked(&pf, &c, 4, 0, 1));
    for (2..7) |rows_slot| try t.expect(!mla.canCacheUnpacked(&pf, &c, 4, 0, rows_slot));
}

test "dsv41 Engram: billing and load share per-field CLI, settings and env precedence" {
    const t = std.testing;
    const store = @import("../engram_store_types.zig");
    const own = try dsv41_config.parseText(dsv41_config.release_config);
    var cfg: model_mod.ModelConfig = (model_mod.ModelConfig{ .model_type = "deepseek_v41" }).withOwnConfig(own);
    cfg.engram_env = .{ .cache_rows = store.large_cache_rows, .resident_scales = false };
    const flags = @import("../arch/flags.zig");
    try t.expect(flags.settingsFit(&cfg).has_engram);
    try t.expect(flags.settingsFit(&cfg).has_engram_scales);
    try t.expectEqual(store.large_cache_rows, dsv41_bill.engramHostPlanForConfig(&cfg).cache_rows_per_table);
    var file = try @import("../model_settings.zig").parse(t.allocator,
        \\{"/pack":{"engram_cache_rows":"16M","engram_resident_scales":true}}
    );
    defer file.deinit();
    @import("../model_load/settings.zig").applyModelSettings(&cfg, file.lookup("/pack"));
    const saved = dsv41_bill.engramHostPlanForConfig(&cfg);
    try t.expect(saved.resident_scales);
    try t.expectEqual(store.max_cache_rows, saved.cache_rows_per_table);
    try t.expectEqualDeep(saved, dsv41_bill.engramPolicy(&cfg).forLoad(own.engram, 64 << 30));
    cfg.engram_flags = .{ .rows = .@"8M", .scales = .on };
    const large = dsv41_bill.engramHostPlanForConfig(&cfg);
    try t.expect(large.resident_scales);
    try t.expectEqual(store.large_cache_rows, large.cache_rows_per_table);
    try t.expectEqualDeep(large, dsv41_bill.engramPolicy(&cfg).forLoad(own.engram, 64 << 30));
    cfg.engram_flags = .{ .rows = .@"1M" };
    try t.expect(cfg.engramOptions().scales_source == .settings);
    cfg.engram_flags.scales = .off;
    const pinned = dsv41_bill.engramHostPlanForConfig(&cfg);
    try t.expect(!pinned.resident_scales);
    try t.expectEqual(store.cache_rows, pinned.cache_rows_per_table);
    try t.expectEqual(pinned.totalBytes(), @import("arch.zig").residentExtra(&cfg));
    try t.expectEqualDeep(pinned, dsv41_bill.engramPolicy(&cfg).forLoad(own.engram, 1));
    cfg.engram_flags = .{ .rows = .auto, .scales = .auto };
    try t.expectEqualDeep(store.hostPlanWith(own.engram, dsv41_bill.engramHeadroomBytes(&cfg), .{}), dsv41_bill.engramHostPlanForConfig(&cfg));
}

test "DeepSeek Engram host plan: Auto uses 1M+disk below 256 GiB and 4M+RAM at/above 256 GiB, honoring explicit overrides" {
    const t = std.testing;
    const status = @import("../status.zig");
    const engram_store = @import("../engram_store_types.zig");
    const gib: u64 = 1 << 30;
    const own = try dsv41_config.parseText(dsv41_config.release_config);
    var cfg: model_mod.ModelConfig = (model_mod.ModelConfig{ .model_type = "deepseek_v41" }).withOwnConfig(own);

    const saved_total = status.shared().total_mem_override;
    defer status.shared().total_mem_override = saved_total;

    const expected_low = 2 * engram_store.RowCache.bytesFor(engram_store.cache_rows, 256, 8);
    const expected_high = 2 * engram_store.RowCache.bytesFor(engram_store.expanded_cache_rows, 256, 0) + engram_store.scaleBytes(own.engram);

    // Below 256 GiB (including exact boundary 256 GiB - 1): 1M rows + disk scales.
    for ([_]u64{ 64 * gib, 96 * gib, 128 * gib, 192 * gib, 256 * gib - 1 }) |ram| {
        status.shared().total_mem_override = ram;
        const p = dsv41_bill.engramHostPlanForConfig(&cfg);
        try t.expectEqual(engram_store.cache_rows, p.cache_rows_per_table);
        try t.expect(!p.resident_scales);
        try t.expectEqual(@as(u32, 8), p.cacheSdim(own.engram.head_dim));
        try t.expectEqual(expected_low, p.totalBytes());
        const geo = @import("dsv41_flags.zig").cacheGeometry(&cfg);
        try t.expectEqual(p.cache_rows_per_table, geo.auto_rows);
        try t.expect(!geo.autoScales(0) and !geo.autoScales(geo.auto_rows));
        try t.expectEqual(expected_low, geo.bytes(geo.auto_rows, false));
    }

    // At/above 256 GiB (256, 384, 512 GiB): 4M rows + resident packed e8m0 scales.
    for ([_]u64{ 256 * gib, 384 * gib, 512 * gib }) |ram| {
        status.shared().total_mem_override = ram;
        const p = dsv41_bill.engramHostPlanForConfig(&cfg);
        try t.expectEqual(engram_store.expanded_cache_rows, p.cache_rows_per_table);
        try t.expect(p.resident_scales);
        try t.expectEqual(@as(u32, 0), p.cacheSdim(own.engram.head_dim));
        try t.expectEqual(expected_high, p.totalBytes());
        const geo = @import("dsv41_flags.zig").cacheGeometry(&cfg);
        try t.expectEqual(p.cache_rows_per_table, geo.auto_rows);
        try t.expect(geo.autoScales(0) and geo.autoScales(geo.auto_rows));
        try t.expectEqual(expected_high, geo.bytes(geo.auto_rows, true) + geo.scale_bytes);
    }

    try t.expectEqual(@as(u64, 64 << 20), engram_store.RowCache.doorkeeperBitsFor(engram_store.max_cache_rows));
    status.shared().total_mem_override = 256 * gib;
    for ([_]u32{ 2400, 1140 }) |budget| {
        cfg.expert_memory_budget_tenths = budget;
        try t.expectEqual(expected_high, dsv41_bill.engramHostPlanForConfig(&cfg).totalBytes());
    }

    // Explicit --engram-resident-scales off and --engram-cache-rows overrides disable/resize the 256 GiB default.
    cfg.expert_memory_budget_tenths = 0;
    cfg.engram_flags = .{ .scales = .off };
    const scales_off = dsv41_bill.engramHostPlanForConfig(&cfg);
    try t.expectEqual(engram_store.expanded_cache_rows, scales_off.cache_rows_per_table);
    try t.expect(!scales_off.resident_scales);
    try t.expectEqual(2 * engram_store.RowCache.bytesFor(engram_store.expanded_cache_rows, 256, 8), scales_off.totalBytes());

    cfg.engram_flags = .{ .rows = .@"1M", .scales = .off };
    const low_pinned = dsv41_bill.engramHostPlanForConfig(&cfg);
    try t.expectEqual(engram_store.cache_rows, low_pinned.cache_rows_per_table);
    try t.expect(!low_pinned.resident_scales);
    try t.expectEqual(expected_low, low_pinned.totalBytes());

    cfg.engram_flags = .{ .rows = .@"8M" };
    const rows_8m = dsv41_bill.engramHostPlanForConfig(&cfg);
    try t.expectEqual(engram_store.large_cache_rows, rows_8m.cache_rows_per_table);
    try t.expect(rows_8m.resident_scales);
    try t.expectEqual(2 * engram_store.RowCache.bytesFor(engram_store.large_cache_rows, 256, 0) + engram_store.scaleBytes(own.engram), rows_8m.totalBytes());
}

test "DeepSeek: arch/kv_offload dispatches DS4.1 -- supported, pageGeometry, policy, planOnConfig (host tier)" {
    const t = std.testing;
    const arch_kv_offload = @import("../arch/kv_offload.zig");
    const kv_offload_types = @import("../kv_offload/types.zig");
    const c = try dsv41_config.parseText(dsv41_config.release_config);
    var cfg = (model_mod.ModelConfig{ .model_type = "deepseek_v41" }).withOwnConfig(c);
    try t.expect(arch_kv_offload.supported(&cfg));
    try t.expectEqual(kv_offload_types.Policy.host_predictive_exact, arch_kv_offload.policyOf(&cfg));
    const g = arch_kv_offload.pageGeometry(&cfg, 16);
    try t.expectEqual(dsv41_bill.pageGeometryFor(&c), g);
    // Release: the 4 `ls.comp` stores (layers 2/8/14/20) offload as 16 KiB slabs of 56 rows.
    try t.expectEqual(@as(u16, 4), g.offloaded_layers);
    try t.expectEqual(@as(u32, 16384), g.page_bytes);
    try t.expectEqual(@as(u32, 56), g.page_tokens);
    try t.expectEqual(@as(u16, dsv41_bill.offload_max_pinned_windows), g.max_pinned_windows);
    // The pre-load plan stamps `kv_offload_active` + slab pool bytes only in `.on` mode, and clears stale plans.
    arch_kv_offload.planOnConfig(&cfg, .{ .mode = .on }, 8, 32 << 30, 0);
    try t.expect(cfg.kv_offload_active);
    try t.expect(cfg.kv_offload_slab_bytes > 0);
    try t.expectEqual(@as(u64, 0), cfg.kv_offload_slab_bytes % g.page_bytes);
    arch_kv_offload.planOnConfig(&cfg, .{ .mode = .off }, 8, 32 << 30, 0);
    try t.expect(!cfg.kv_offload_active);
    try t.expectEqual(@as(u64, 0), cfg.kv_offload_slab_bytes);
    // No DS4.1 config parsed: nothing offloadable, plan stays inactive.
    var empty = model_mod.ModelConfig{ .model_type = "deepseek_v41" };
    try t.expect(!arch_kv_offload.supported(&empty));
    arch_kv_offload.planOnConfig(&empty, .{ .mode = .on }, 8, 32 << 30, 0);
    try t.expect(!empty.kv_offload_active);
}

test "DeepSeek: ledgerTerms with kv_offload_active drops the compressed rows per token and adds the pinned active tail to fixed" {
    const t = std.testing;
    const c = try dsv41_config.parseText(dsv41_config.release_config);
    var cfg = (model_mod.ModelConfig{ .model_type = "deepseek_v41" }).withOwnConfig(c);
    const ram = dsv41_bill.ledgerTerms(&cfg, 16, 4096).?;
    const ram_cps = dsv41_bill.ramCheckpointCount(&cfg, 4096);
    cfg.kv_offload_active = true;
    const off = dsv41_bill.ledgerTerms(&cfg, 16, 4096).?;
    const off_cps = dsv41_bill.ramCheckpointCount(&cfg, 4096);
    // Per-token: only the resident `idx_k` rows + the 4 B/page index entry bill in RAM (the `ls.comp`
    // rows live in the slab pool): release 890 B/tok -> ~137 B/tok, i.e. over 80% cheaper per token.
    try t.expect(off.per_token * 5 < ram.per_token);
    const g = dsv41_bill.pageGeometryFor(&c);
    const rate_off: u64 = @divExact(off.per_token, 1 + off_cps);
    try t.expectEqual(dsv41_bill.indexBytesPerToken(&c) + g.page_index_bytes_per_token + (std.math.divCeil(u64, dsv41_bill.indexBytesPerToken(&c) + g.page_index_bytes_per_token, 16) catch unreachable), rate_off);
    // Fixed: the offloaded stores' pool-page floors and their share of the verify-rows floor go, and the
    // per-layer pinned active-tail slabs (3 slabs x 4 layers x 16 KiB on release) are added instead.
    const rate_ram: u64 = @divExact(ram.per_token, 1 + ram_cps);
    var kv_bufs: u64 = 0;
    for (0..c.layers) |l| if (c.isKvSource(l)) {
        kv_bufs += 2;
    };
    const gone: u64 = kv_bufs * (16 << 10) + (rate_ram - rate_off) * dsv41_config.verify_rows;
    const tail: u64 = @as(u64, g.offloaded_layers) * g.pinned_tail_slabs_per_layer * g.page_bytes;
    try t.expect(tail > 0);
    try t.expectEqual(ram.fixed - gone + tail, off.fixed);
    // Toggling the plan back off restores the all-RAM terms exactly.
    cfg.kv_offload_active = false;
    const back = dsv41_bill.ledgerTerms(&cfg, 16, 4096).?;
    try t.expectEqual(ram.per_token, back.per_token);
    try t.expectEqual(ram.fixed, back.fixed);
}

test "DSv4.1 64-slot resident bill: 1.75bpw (C=16,24) and 2.7bpw (C=8,16) stay 100% resident without streaming demotion or PassFixed bloat" {
    const t = std.testing;
    const status = @import("../status.zig");
    const exl3 = @import("sushi_trellis");
    const store = @import("dsv41_store.zig");
    const GiB: u64 = 1 << 30;

    const saved_ctx = bills_server_state.shared().server_config.max_context_size;
    const saved_conc = bills_server_state.shared().max_concurrent_flag;
    const saved_total = status.shared().total_mem_override;
    const saved_ceil = bills_machine.staticCeilingOverride().*;
    const saved_wired = bills_machine.wiredLimitMbOverride().*;
    defer {
        bills_server_state.shared().server_config.max_context_size = saved_ctx;
        bills_server_state.shared().max_concurrent_flag = saved_conc;
        status.shared().total_mem_override = saved_total;
        bills_machine.staticCeilingOverride().* = saved_ceil;
        bills_machine.wiredLimitMbOverride().* = saved_wired;
    }

    const own = try dsv41_config.releaseStqForTest();
    var base_cfg = (model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .expert_streaming = true,
        .expert_layout = .trellis_k4,
        .stream_mtp_head = false,
        .has_vision = true,
        .keeps_tower = true,
        .num_hidden_layers = own.layers,
        .first_k_dense_replace = 0,
        .num_experts = own.experts,
        .num_experts_per_tok = own.top_k,
        .hidden_size = own.dim,
        .moe_intermediate_size = own.moe_inter,
        .expert_hidden = own.moe_inter,
        .max_position_embeddings = own.max_pos,
        .serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults),
    }).withOwnConfig(own);

    status.shared().total_mem_override = 256 * GiB;
    bills_server_state.shared().server_config.max_context_size = 0; // auto-context (1M default)

    const wired_256: u64 = 248_000 << 20; // 242.19 GiB M5 Ultra iogpu.wired_limit_mb
    const lim256: bills_machine.BudgetLimits = .{
        .wired_limit = wired_256,
        .ceiling = wired_256,
        .ceiling_name = "iogpu.wired_limit_mb",
        .margin = 0,
        .user_wire = 0,
        .user_wire_name = "",
        .user_wire_margin = GiB,
    };
    const readings256: bills_machine.FitReadings = .{
        .ceiling = .{ .declared = wired_256, .working_set = 192 * GiB, .total_ram = 256 * GiB },
        .active = 0,
        .free = wired_256,
    };

    const Case = struct {
        per_expert: u64,
        trunk: u64,
        vision: u64,
        concs: []const u32,
    };
    const cases = [_]Case{
        // DS4.1 STQ 1.75bpw (~24.0 GB weights + ~111.4 GB expert cache = ~135.4 GB resident): C=16, 24, 32 stay resident.
        .{ .per_expert = 4_850_000, .trunk = 23 * GiB, .vision = 1 * GiB, .concs = &.{ 16, 24, 32 } },
        // DS4.1 STQ 2.7bpw (~24.0 GB weights + ~164 GB expert cache = ~188 GB resident): C=8, 16 stay resident.
        .{ .per_expert = 7_150_000, .trunk = 23 * GiB, .vision = 1 * GiB, .concs = &.{ 8, 16 } },
    };

    const nax_scope = exl3.device.forceMatrix(true);
    defer nax_scope.end();

    const layers: u64 = base_cfg.expertLayerCount();
    const experts: u64 = base_cfg.keptExperts();
    for (cases) |tc| {
        const geom: streaming_budget.StreamingGeometry = .{
            .layout = .trellis_k4,
            .raw_split = .{ .trunk = tc.trunk, .mtp = 0, .vision = tc.vision },
            .bill = .{
                .expert_bytes = tc.per_expert,
                .shape = .{
                    .union_sets = 2,
                    .all_bytes = layers * experts * tc.per_expert,
                    .pool_bytes = base_cfg.expertPoolBytes(),
                },
            },
        };
        const res_plan = try streaming_budget.planFromGeometry(&geom, &base_cfg, 1 << 50, true, 0, false);
        const led = res_plan.resolved.ledger.?;
        try t.expect(led.resident);
        const resident_need = led.trunk_bytes +| led.mtp_bytes +| led.vision_bytes +| led.pool_bytes +| led.cache_bytes;
        const plan = streaming_budget.PreparedBudgetPlanner{
            .config = &base_cfg,
            .geom = geom,
            .vision = true,
            .assistant = 0,
            .beside = 0,
            .mtp_on = false,
        };
        const plan_src = streaming_budget.BudgetPlanSource.from(streaming_budget.PreparedBudgetPlanner, &plan);
        const preflight = streaming_budget.NeedPlanner.from(streaming_budget.PreparedBudgetPlanner, &plan);

        for (tc.concs) |conc| {
            bills_server_state.shared().max_concurrent_flag = conc;
            var probe_cfg = base_cfg;
            streaming_budget.applyStreamingPlan(&probe_cfg, res_plan, 1 << 50);
            try t.expectEqual(conc, probe_cfg.max_concurrent);
            const res_beside = streaming_budget.plannedRamDefaultBeside(&probe_cfg);

            const d = streaming_budget.ramDefaultBudgetForPlan(.gb256, resident_need, res_beside, lim256, plan_src, preflight);
            try t.expect(d.resident);
            try t.expectEqual(resident_need, d.bytes);

            const d_load = streaming_budget.ramDefaultAtLoadForPlan(.gb256, resident_need, res_beside, lim256, plan_src, readings256);
            try t.expect(d_load.resident);
            try t.expectEqual(resident_need, d_load.bytes);

            const at = plan.planAt(d_load.bytes).?;
            try t.expect(at.config.expert_resident);
            try t.expectEqual(@as(u64, 0), at.config.expert_workspace_bytes);
            try t.expectEqual(@as(u64, 0), at.config.expert_bounce_bytes);
            try t.expectEqual(@as(u64, 0), at.config.expert_fill_peak_bytes);
            const req_bytes = bills_ledger.loadRequirementBytes(&at.config, at.resident, false, 0);
            const warmup_and_ctx = req_bytes -| at.resident -| at.config.expert_cache_bytes;
            // Must remain minimal (~0.6 GB warm request), never jumping to 4.8 GB streaming staging.
            try t.expect(warmup_and_ctx < 1500 * (1 << 20));
        }
    }

    // PassFixed per-slot billing scales linearly with active slots (never bloating to 64 slots at C=8/16/24)
    // and clamps to 16 on non-NAX SIMD.
    const slot_b = dsv41_bill.passFixedUrowsSlotBytes(&own);
    try t.expect(slot_b > 0);
    try t.expectEqual(@as(u64, 8) * slot_b, dsv41_bill.passFixedUrowsBytesForSlots(&own, 8));
    try t.expectEqual(@as(u64, 16) * slot_b, dsv41_bill.passFixedUrowsBytesForSlots(&own, 16));
    try t.expectEqual(@as(u64, 24) * slot_b, dsv41_bill.passFixedUrowsBytesForSlots(&own, 24));
    try t.expectEqual(@as(u64, 64) * slot_b, dsv41_bill.passFixedUrowsBytesForSlots(&own, 64));
    try t.expect(dsv41_bill.passFixedUrowsBytesForSlots(&own, 24) < dsv41_bill.passFixedUrowsBytesForSlots(&own, 64));
    {
        const simd_scope = exl3.device.forceMatrix(false);
        defer simd_scope.end();
        try t.expectEqual(@as(u64, 16), store.joinedSlotsCap());
        try t.expectEqual(@as(u64, 16) * slot_b, dsv41_bill.passFixedUrowsBytesForSlots(&own, 24));
    }
}

test "DeepSeek CE-2 hoist monotonicity: ablationWorkspace and requestBillWith cover earlier chunks and joined verify at hoist cliff" {
    // Regression witnesses for `JoinedVerifyAndMonotonicity.repairedHoistRawBytes_mono_and_covers` & `ablationWorkspace_hoist_cliff_counterexample`.
    // The joined-width witnesses cross the 16-row SIMD ceiling.
    const profile = @import("sushi_trellis").device.forceMatrix(true);
    defer profile.end();
    const t = std.testing;
    var config: model_mod.ModelConfig = .{
        .model_type = "deepseek_v41",
        .expert_resident = true,
        .stream_mtp_head = true,
        .static_prefill_chunk = 512,
        .max_concurrent = 1,
    };
    config.setOwnConfig(try dsv41_config.releaseStqForTest());
    const c = dsv41_config.ofPtr(&config).?;

    // Witness B (prefill): chunk=512 at prompt=132096 must cover chunk #256 at seq=131072 (both ablated & plain),
    // and chunk=256 at prompt=66048 must cover seq=65536.
    try t.expect(dsv41_bill.ablationWorkspace(&config, 132_096, 64) >= dsv41_bill.forwardCapWith(c, 512, 131_072, true));
    try t.expect(dsv41_bill.requestBillWith(&config, 132_096, 64, 16, 512, .{}, false).? >= dsv41_bill.requestBillWith(&config, 131_072, 64, 16, 512, .{}, false).?);
    try t.expect(dsv41_bill.requestBillWith(&config, 132_096, 64, 16, 512, .{}, true).? >= dsv41_bill.requestBillWith(&config, 131_072, 64, 16, 512, .{}, true).?);
    config.static_prefill_chunk = 256;
    try t.expect(dsv41_bill.ablationWorkspace(&config, 66_048, 64) >= dsv41_bill.forwardCapWith(c, 256, 65_536, true));
    try t.expect(dsv41_bill.requestBillWith(&config, 66_048, 64, 16, 256, .{}, false).? >= dsv41_bill.requestBillWith(&config, 65_536, 64, 16, 256, .{}, false).?);

    // Witness A (joined-verify): slots=2, eff_block=8 (per_slot=9), served_context=4620 -> must cover [9, 9] at [82, 4608].
    var l: @import("../billing/ledger.zig").Ledger = .{};
    l.sealFloor(0, 4620, 4620, 0);
    config.static_ledger = &l;
    config.max_concurrent = 2;
    config.static_prefill_chunk = 2048;
    config.loop.folded_dspark_block_size = 8;
    const hold = dsv41_bill.ablationWorkspace(&config, 1, 64);
    try t.expect(hold >= dsv41_bill.joinedGroupsCapWith(c, &.{ 9, 9 }, &.{ 82, 4608 }, true));
}

test "DeepSeek CE-5 & Opts 4-5: ablationWorkspace clamps eff_block <= max_block, respects !drafterOn(), and uses tight O(1) spans" {
    // Anchor witnesses for `JoinedVerifyAndMonotonicity.ablation_loop_upper_bounds_all_splits_at_max_seq` & `PoolClass.spans_overcount_savings_32`.
    // The joined-width witnesses cross the 16-row SIMD ceiling.
    const profile = @import("sushi_trellis").device.forceMatrix(true);
    defer profile.end();
    const t = std.testing;
    const dsv41_flags = @import("dsv41_flags.zig");
    var config: model_mod.ModelConfig = .{
        .model_type = "deepseek_v41",
        .expert_resident = true,
        .stream_mtp_head = true,
        .static_prefill_chunk = 2048,
        .max_concurrent = 4,
    };
    config.setOwnConfig(try dsv41_config.releaseStqForTest());
    const c = dsv41_config.ofPtr(&config).?;
    var l: @import("../billing/ledger.zig").Ledger = .{};
    l.sealFloor(0, 4620, 4620, 0);
    config.static_ledger = &l;

    // CE-5: folded_dspark_block_size > max_block (16) is clamped to 16 in both mtpDepthCap and ablationWorkspace.
    config.loop.folded_dspark_block_size = 16;
    const at_16 = dsv41_bill.ablationWorkspace(&config, 1, 64);
    config.loop.folded_dspark_block_size = 17;
    try t.expectEqual(@as(u32, dsv41_config.max_block), dsv41_flags.mtpDepthCap(&config).?.max_depth);
    try t.expectEqual(at_16, dsv41_bill.ablationWorkspace(&config, 1, 64));

    // Opt 5: when drafter is OFF (`!config.drafterOn()`), eff_block drops to 0 (per_slot=1), avoiding spurious 17-row
    // wide-MoE triggers while still covering 1-row joined ticks.
    config.loop.folded_dspark_block_size = 0;
    const with_drafter = dsv41_bill.ablationWorkspace(&config, 1, 64);
    config.stream_mtp_head = false;
    const without_drafter = dsv41_bill.ablationWorkspace(&config, 1, 64);
    const peer_end = 4620 + dsv41_config.verify_rows;
    const seqs4 = [_]u64{ 1 + 64 + dsv41_config.verify_rows, peer_end, peer_end, peer_end };
    try t.expect(without_drafter < with_drafter);
    try t.expect(without_drafter >= dsv41_bill.joinedCapWith(c, &seqs4, true));

    // Opt 4: O(1) affine spans still upper-bounds unbalanced splits `[16, 14, 1, 1]` and `[13, 1, 1, 1]`.
    config.stream_mtp_head = true;
    config.loop.folded_dspark_block_size = 15;
    const at_15 = dsv41_bill.ablationWorkspace(&config, 1, 64);
    try t.expect(at_15 >= dsv41_bill.joinedGroupsCapWith(c, &.{ 16, 14, 1, 1 }, &seqs4, true));
    try t.expect(at_15 >= dsv41_bill.joinedGroupsCapWith(c, &.{ 13, 1, 1, 1 }, &seqs4, true));
}

// Splithunt RED test for #1095 (`JoinedVerifyAndMonotonicity.ablation_loop_upper_bounds_all_splits_at_max_seq`):
// On stock release DS4.1 (`dspark.block == 5`, `drafterOn() == true`, `max_concurrent == 2`),
// `ablationWorkspace` caps `per_slot = eff_block + 1 = 6` -> `max_rows = 12`, never reaching the
// 17-row wide-MoE cliff or `w_i = 16`. Yet `dsv41_sched.slotCopyVerifyMax` + `probeGroupCopy` /
// `probeGroupCopyExtend` allow up to `min(ring_slack=16, exactVerifyRows=16) = 16` rows per slot
// (so 2 slots can run `[16, 1]` (17 rows), `[11, 11]` (22 rows), or `[16, 16]` (32 rows)!).
test "splithunt #1095: ablationWorkspace covers grouped copy-draft verify batches on stock dspark.block=5" {
    // The joined-width witnesses cross the 16-row SIMD ceiling.
    const profile = @import("sushi_trellis").device.forceMatrix(true);
    defer profile.end();
    const t = std.testing;
    var config: model_mod.ModelConfig = .{
        .model_type = "deepseek_v41",
        .expert_resident = true,
        .stream_mtp_head = true,
        .static_prefill_chunk = 512,
        .max_concurrent = 2,
    };
    config.setOwnConfig(try dsv41_config.releaseStqForTest());
    const c = dsv41_config.ofPtr(&config).?;
    try t.expectEqual(@as(u32, 5), c.dspark.block);

    var l: @import("../billing/ledger.zig").Ledger = .{};
    l.sealFloor(0, 4620, 4620, 0);
    config.static_ledger = &l;

    const hold = dsv41_bill.ablationWorkspace(&config, 1, 64);
    const end: u64 = 1 + 64 + dsv41_config.verify_rows;
    const peer_end: u64 = 4620 + dsv41_config.verify_rows;
    const seqs2 = [_]u64{ end, peer_end };

    // Reachable grouped copy-draft batches under stock `dspark.block = 5` at `max_concurrent = 2`:
    // `[16, 16]` (full copy on both slots, total=32) and `[16, 1]` (one copy slot + one plain slot, total=17).
    const need_16_16 = dsv41_bill.joinedGroupsCapWith(c, &.{ 16, 16 }, &seqs2, true);
    const need_16_1 = dsv41_bill.joinedGroupsCapWith(c, &.{ 16, 1 }, &seqs2, true);
    const need_11_11 = dsv41_bill.joinedGroupsCapWith(c, &.{ 11, 11 }, &seqs2, true);
    try t.expect(hold >= need_16_1);
    try t.expect(hold >= need_11_11);
    try t.expect(hold >= need_16_16);
}

test "dsv41 bill: resident NAX ablationWorkspace covers 192-row joined verify" {
    const profile = @import("sushi_trellis").device.forceMatrix(true);
    defer profile.end();
    const t = std.testing;
    var config: model_mod.ModelConfig = .{
        .model_type = "deepseek_v41",
        .expert_resident = true,
        .stream_mtp_head = true,
        .static_prefill_chunk = 256,
        .max_concurrent = 32,
    };
    config.setOwnConfig(try dsv41_config.releaseStqForTest());
    const c = dsv41_config.ofPtr(&config).?;
    var l: @import("../billing/ledger.zig").Ledger = .{};
    l.sealFloor(0, 4620, 4620, 0);
    config.static_ledger = &l;

    const hold = dsv41_bill.ablationWorkspace(&config, 1, 64);
    const peer_end: u64 = 4620 + dsv41_config.verify_rows;
    var seqs32: [32]u64 = @splat(peer_end);
    seqs32[0] = 1 + 64 + dsv41_config.verify_rows;
    const rows32: [32]u64 = @splat(6);
    try t.expect(hold >= dsv41_bill.joinedGroupsCapWith(c, &rows32, &seqs32, true));
}

test "issue #1156: streamed DeepSeek-V4.1 2.7bpw 300 MB weight delta stays monotonic across 40 GB and ~53 GB budgets with pin and resident invariance" {
    const t = std.testing;
    const settings_resolve = @import("../settings_resolve.zig");
    const status_mod = @import("../status.zig");
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;

    const saved_ctx = bills_server_state.shared().server_config.max_context_size;
    const saved_conc = bills_server_state.shared().max_concurrent_flag;
    const saved_min_chunk = settings_resolve.shared().launch.prefill_chunk_min;
    const saved_max_chunk = settings_resolve.shared().launch.prefill_chunk_max;
    const saved_margin = bills_machine.billMarginOverride().*;
    const saved_mem = status_mod.shared().total_mem_override;
    const saved_disk = bills_server_state.shared().prefix_cache_disk_flag;
    const saved_ram = bills_server_state.shared().prefix_cache_mem_flag;
    defer {
        bills_server_state.shared().server_config.max_context_size = saved_ctx;
        bills_server_state.shared().max_concurrent_flag = saved_conc;
        settings_resolve.shared().launch.prefill_chunk_min = saved_min_chunk;
        settings_resolve.shared().launch.prefill_chunk_max = saved_max_chunk;
        bills_machine.billMarginOverride().* = saved_margin;
        status_mod.shared().total_mem_override = saved_mem;
        bills_server_state.shared().prefix_cache_disk_flag = saved_disk;
        bills_server_state.shared().prefix_cache_mem_flag = saved_ram;
    }

    bills_server_state.shared().server_config.max_context_size = 0;
    bills_server_state.shared().max_concurrent_flag = 1;
    settings_resolve.shared().launch.prefill_chunk_min = null;
    settings_resolve.shared().launch.prefill_chunk_max = null;
    bills_machine.billMarginOverride().* = bills_machine.MEASURED_G17_BILL_MARGIN_BYTES;
    status_mod.shared().total_mem_override = 64 * GiB;
    bills_server_state.shared().prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    bills_server_state.shared().prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };

    var cfg = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .expert_streaming = true,
        .expert_layout = .trellis_k4,
        .stream_mtp_head = false,
        .has_vision = false,
    };
    cfg.setOwnConfig(try dsv41_config.releaseStqForTest());
    const own = dsv41_config.ofPtr(&cfg).?;
    cfg.num_hidden_layers = own.layers;
    cfg.first_k_dense_replace = 0;
    cfg.num_experts = own.experts;
    cfg.num_experts_per_tok = own.top_k;
    cfg.hidden_size = own.dim;
    cfg.moe_intermediate_size = own.moe_inter;
    cfg.expert_hidden = own.moe_inter;
    cfg.max_position_embeddings = 1_048_576;
    cfg.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);

    // Issue #1156 pack geometry: DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw (~626 MiB/slot across 40 MoE layers,
    // 384 experts => ~235 GiB all experts; Pack A resident weights 10,323 MiB, Pack B 10,023 MiB).
    const layers: u64 = cfg.expertLayerCount();
    const experts: u64 = cfg.keptExperts();
    const per_slot_target: u64 = 626 * MiB;
    const per_expert: u64 = per_slot_target / layers;
    cfg.expert_shape = .{
        .union_sets = 2,
        .all_bytes = layers * experts * per_expert,
        .pool_bytes = cfg.expertPoolBytes(),
    };

    // Measured #1156 Cooler arena sizes on M2 Max 64 GB (1024 -> 1452 MiB, 2048 -> 2109 MiB, 4096 -> 3748 MiB).
    const MeasuredArena1156 = struct {
        fn at(_: *anyopaque, chunk: u32) anyerror!u64 {
            return switch (chunk) {
                512 => 1000 * MiB,
                1024 => 1452 * MiB,
                2048 => 2109 * MiB,
                4096 => 3748 * MiB,
                8192 => 7200 * MiB,
                else => 14_000 * MiB,
            };
        }
        var tok: u8 = 0;
        const iface: bills.ArenaAt = .{ .ctx = &tok, .at = at };
    };

    const mkPack = struct {
        fn of(base_cfg: model_mod.ModelConfig, trunk_mib: u64, pe: u64) streaming_budget.StreamingPack {
            return .{
                .streamed = base_cfg,
                .split = .{ .trunk = trunk_mib * MiB, .mtp = 0, .vision = 0 },
                .per_expert = pe,
            };
        }
    }.of;

    var bbuf: [256]u8 = undefined;
    const bounds = bills_ledger.prefillChunkBounds(&bbuf, &cfg).bounds;
    try t.expectEqual(@as(u32, 512), bounds.min);
    try t.expectEqual(@as(u32, 8192), bounds.max);

    const margin = bills_machine.billMarginBytes();

    // 1. --memory-budget-gb 40: Pack A (10,323 MB) vs Pack B (10,023 MB) and a full 1,800 MB downward weight
    //    sweep (150 MiB steps, drifting -26 MiB/cycle against per_slot = 626 MiB and hitting Pack A and Pack B
    //    exactly) crossing multiple per_slot boundaries must NEVER drop a prefill chunk rung when weights shrink.
    const budget_40 = 40 * GiB;
    const pack_a = mkPack(cfg, 10_323, per_expert);
    const pack_b = mkPack(cfg, 10_023, per_expert);
    const sweep_40_w = [_]u64{ 10_923, 10_773, 10_623, 10_473, 10_323, 10_173, 10_023, 9_873, 9_723, 9_573, 9_423, 9_273, 9_123 };
    var sweep_40_ev: [sweep_40_w.len]streaming_budget.TotalMemoryEval = undefined;
    var prev_reserved: u32 = 0;
    for (sweep_40_w, 0..) |w_mib, idx| {
        const pk = mkPack(cfg, w_mib, per_expert);
        const ev = (try streaming_budget.solveMemoryBudgetForPack(&pk, budget_40, false, 0, false)).fits;
        try t.expect(ev.breakdown.reserved_chunk >= prev_reserved);
        prev_reserved = ev.breakdown.reserved_chunk;
        sweep_40_ev[idx] = ev;
    }
    const ev_40_a = sweep_40_ev[4];
    const ev_40_b = sweep_40_ev[6];
    try t.expect(!ev_40_a.breakdown.resident and !ev_40_b.breakdown.resident);
    try t.expect(ev_40_a.breakdown.reserved_chunk >= 2048);
    try t.expect(ev_40_b.breakdown.reserved_chunk >= ev_40_a.breakdown.reserved_chunk);
    try t.expect(ev_40_a.breakdown.slots_traded_for_chunk > 0);
    var ct_buf: [256]u8 = undefined;
    const trade_line = streaming_budget.streamedChunkTradeLine(&ct_buf, ev_40_a) orelse return error.TestExpectedTradeLine;
    try t.expect(std.mem.indexOf(u8, trade_line, "[expert-stream] reserved prefill chunk") != null);
    try t.expect(std.mem.indexOf(u8, trade_line, "slots/layer") != null);

    // Check both conservative (held = weights_budget) and realistic (held = trunk + cache) openLedger rooms.
    for ([_]bool{ false, true }) |realistic_held| {
        var prev_chunk: u32 = 0;
        for (sweep_40_ev) |ev| {
            const held = if (realistic_held)
                ev.resident +| ev.breakdown.cache_bytes
            else
                ev.breakdown.weights_budget_bytes;
            const open_room = budget_40 -| held -| margin -| bills_policy.heldPointsBill(&ev.config);
            const pick = try bills_ledger.chooseLedgerPrefillChunk(&ev.config, bounds, .{
                .room = open_room,
                .arena = MeasuredArena1156.iface,
            });
            try t.expect(pick == .chunk);
            try t.expect(pick.chunk >= 2048);
            try t.expect(pick.chunk >= prev_chunk);
            prev_chunk = pick.chunk;
        }
    }
    const room_40_a = budget_40 -| ev_40_a.breakdown.weights_budget_bytes -| margin;
    const room_40_b = budget_40 -| ev_40_b.breakdown.weights_budget_bytes -| margin;
    const chunk_40_a = (try bills_ledger.chooseLedgerPrefillChunk(&ev_40_a.config, bounds, .{ .room = room_40_a, .arena = MeasuredArena1156.iface })).chunk;
    const chunk_40_b = (try bills_ledger.chooseLedgerPrefillChunk(&ev_40_b.config, bounds, .{ .room = room_40_b, .arena = MeasuredArena1156.iface })).chunk;
    // DSv4.1 STQ with CED tail-aliases the wide arena into borrowable decoder slabs (#1207), capped at
    // STREAMED_PREFERRED_CHUNK_MAX (4096) under default bounds (#1345), so both packs land on 4096.
    try t.expectEqual(@as(u32, 4096), chunk_40_a);
    try t.expectEqual(@as(u32, 4096), chunk_40_b);
    // When tail-aliasing is disabled (co-resident wide arena owner), both packs fall back cleanly to 1024/2048 without dropping.
    const unaliased_40_a = (try bills_ledger.chooseLedgerPrefillChunk(&ev_40_a.config, bounds, .{ .room = room_40_a, .arena = MeasuredArena1156.iface, .can_tail_alias = false })).chunk;
    const unaliased_40_b = (try bills_ledger.chooseLedgerPrefillChunk(&ev_40_b.config, bounds, .{ .room = room_40_b, .arena = MeasuredArena1156.iface, .can_tail_alias = false })).chunk;
    try t.expect(unaliased_40_b >= unaliased_40_a);

    // 2. Default (~53 GB) on M2 Max 64 GB (`ramDefaultBudgetForPlan`): Pack A (10,323 MB), Pack B (10,023 MB),
    //    and a 1,800 MB downward sweep all stay monotonic without flipping between rungs:
    //    - with unbounded mount room, tail-aliasing admits 4096 (default cap, #1345) across the entire sweep;
    //    - with `mount_room = ceil_53 -| def.bytes` (transient `ArenaHost.mount` peak), the guard holds a safe
    //      monotonic rung (`>= 4096`) without OOMing Metal during `Core.arenaFor`.
    const ceil_53 = 53 * GiB;
    const lim_53 = bills_machine.BudgetLimits{
        .wired_limit = 0,
        .ceiling = ceil_53,
        .ceiling_name = "the GPU working-set limit",
        .margin = 0,
        .user_wire = 0,
        .user_wire_name = "",
        .user_wire_margin = GiB,
    };
    const NoFreeStep = struct {
        fn needAt(_: u64) ?u64 {
            return 0;
        }
    };
    const no_free = streaming_budget.NeedPlanner.fromStateless(NoFreeStep.needAt);

    const PackPlan = struct {
        pk: streaming_budget.StreamingPack,
        beside: u64 = 0,
        mtp_on: bool = false,
        pub fn planAt(self: @This(), budget_bytes: u64) ?streaming_budget.PlannedBudget {
            const p = streaming_budget.planFromPack(&self.pk, budget_bytes, false) catch return null;
            var planned = self.pk.streamed;
            streaming_budget.applyStreamingPlan(&planned, p, budget_bytes);
            return .{ .config = planned, .resident = p.split.trunk +| p.split.mtp +| p.split.vision };
        }
    };

    var prev_53_chunk: u32 = 0;
    var prev_53_mount_chunk: u32 = 0;
    for (sweep_40_w) |w53_mib| {
        const pk = mkPack(cfg, w53_mib, per_expert);
        const pp = PackPlan{ .pk = pk };
        const plan_src = streaming_budget.BudgetPlanSource.from(PackPlan, &pp);
        const def = streaming_budget.ramDefaultBudgetForPlan(.gb64, cfg.expert_shape.all_bytes + pk.split.trunk, 0, lim_53, plan_src, no_free);
        try t.expect(!def.resident);
        const at = pp.planAt(def.bytes).?;
        const open_room = ceil_53 -| def.bytes -| margin -| bills_policy.heldPointsBill(&at.config);
        const pick = try bills_ledger.chooseLedgerPrefillChunk(&at.config, bounds, .{
            .room = open_room,
            .arena = MeasuredArena1156.iface,
        });
        try t.expect(pick == .chunk);
        try t.expectEqual(@as(u32, 4096), pick.chunk);
        try t.expect(pick.chunk >= prev_53_chunk);
        prev_53_chunk = pick.chunk;

        const realistic_held = at.resident +| at.config.expert_cache_bytes;
        const pick_mount = try bills_ledger.chooseLedgerPrefillChunk(&at.config, bounds, .{
            .room = open_room,
            .mount_room = ceil_53 -| realistic_held,
            .arena = MeasuredArena1156.iface,
        });
        try t.expect(pick_mount == .chunk);
        try t.expect(pick_mount.chunk >= 4096);
        try t.expect(pick_mount.chunk >= prev_53_mount_chunk);
        prev_53_mount_chunk = pick_mount.chunk;
    }

    // 3. Explicit --prefill-chunk-min/max pin invariance: pinning 2048/2048 leaves bounds exact, trades 0 slots,
    //    emits no trade line, and emits no wider-chunk hint.
    settings_resolve.shared().launch.prefill_chunk_min = 2048;
    settings_resolve.shared().launch.prefill_chunk_max = 2048;
    const pinned_bounds = bills_ledger.prefillChunkBounds(&bbuf, &cfg).bounds;
    try t.expectEqual(@as(u32, 2048), pinned_bounds.min);
    try t.expectEqual(@as(u32, 2048), pinned_bounds.max);
    const ev_pin_a = (try streaming_budget.solveMemoryBudgetForPack(&pack_a, budget_40, false, 0, false)).fits;
    const ev_pin_b = (try streaming_budget.solveMemoryBudgetForPack(&pack_b, budget_40, false, 0, false)).fits;
    try t.expectEqual(@as(u32, 2048), ev_pin_a.breakdown.reserved_chunk);
    try t.expectEqual(@as(u32, 2048), ev_pin_b.breakdown.reserved_chunk);
    try t.expectEqual(@as(u16, 0), ev_pin_a.breakdown.slots_traded_for_chunk);
    try t.expectEqual(@as(u16, 0), ev_pin_b.breakdown.slots_traded_for_chunk);
    try t.expect(streaming_budget.streamedChunkTradeLine(&ct_buf, ev_pin_a) == null);
    try t.expect((try bills_ledger.streamedWiderChunkHint(&ev_pin_a.config, pinned_bounds, 2048, .{
        .room = budget_40 -| ev_pin_a.breakdown.weights_budget_bytes -| margin,
        .arena = MeasuredArena1156.iface,
    })) == null);

    // Explicit --prefill-chunk-min 512 opts out to bare floor; --prefill-chunk-max 1024 caps reservation at 1024.
    settings_resolve.shared().launch.prefill_chunk_min = 512;
    settings_resolve.shared().launch.prefill_chunk_max = null;
    const ev_min512 = (try streaming_budget.solveMemoryBudgetForPack(&pack_a, budget_40, false, 0, false)).fits;
    try t.expectEqual(@as(u32, 512), ev_min512.breakdown.reserved_chunk);
    try t.expectEqual(@as(u16, 0), ev_min512.breakdown.slots_traded_for_chunk);
    try t.expect(ev_min512.breakdown.slots_per_layer > ev_40_a.breakdown.slots_per_layer);

    settings_resolve.shared().launch.prefill_chunk_min = null;
    settings_resolve.shared().launch.prefill_chunk_max = 1024;
    const ev_max1024 = (try streaming_budget.solveMemoryBudgetForPack(&pack_a, budget_40, false, 0, false)).fits;
    try t.expectEqual(@as(u32, 1024), ev_max1024.breakdown.reserved_chunk);

    // 4. Resident load invariance: when all routed experts fit resident, streamedLedgerArenaChunk stays at b.min,
    //    ledgerArenaFloorBytes == warmFloorChunkBytes, slots_traded_for_chunk == 0, and no trade/hint is emitted.
    settings_resolve.shared().launch.prefill_chunk_min = null;
    settings_resolve.shared().launch.prefill_chunk_max = null;
    const ev_res = (try streaming_budget.solveMemoryBudgetForPack(&pack_a, 300 * GiB, false, 0, false)).fits;
    try t.expect(ev_res.breakdown.resident);
    try t.expectEqual(@as(u32, 512), bills_ledger.streamedLedgerArenaChunk(&ev_res.config));
    try t.expectEqual(bills_policy.warmFloorChunkBytes(&ev_res.config), bills_ledger.ledgerArenaFloorBytes(&ev_res.config));
    try t.expectEqual(@as(u16, 0), ev_res.breakdown.slots_traded_for_chunk);
    try t.expect(streaming_budget.streamedChunkTradeLine(&ct_buf, ev_res) == null);
    try t.expect((try bills_ledger.streamedWiderChunkHint(&ev_res.config, bounds, 1024, .{
        .room = 4 * GiB,
        .arena = MeasuredArena1156.iface,
    })) == null);
}

test "issue #1156: tight-budget per_slot sawtooth, layer_floor_bytes floor invariance, and gb96 streamed-to-resident ceiling monotonicity" {
    const t = std.testing;
    const settings_resolve = @import("../settings_resolve.zig");
    const status_mod = @import("../status.zig");
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;

    const saved_ctx = bills_server_state.shared().server_config.max_context_size;
    const saved_conc = bills_server_state.shared().max_concurrent_flag;
    const saved_min_chunk = settings_resolve.shared().launch.prefill_chunk_min;
    const saved_max_chunk = settings_resolve.shared().launch.prefill_chunk_max;
    const saved_margin = bills_machine.billMarginOverride().*;
    const saved_mem = status_mod.shared().total_mem_override;
    const saved_disk = bills_server_state.shared().prefix_cache_disk_flag;
    const saved_ram = bills_server_state.shared().prefix_cache_mem_flag;
    defer {
        bills_server_state.shared().server_config.max_context_size = saved_ctx;
        bills_server_state.shared().max_concurrent_flag = saved_conc;
        settings_resolve.shared().launch.prefill_chunk_min = saved_min_chunk;
        settings_resolve.shared().launch.prefill_chunk_max = saved_max_chunk;
        bills_machine.billMarginOverride().* = saved_margin;
        status_mod.shared().total_mem_override = saved_mem;
        bills_server_state.shared().prefix_cache_disk_flag = saved_disk;
        bills_server_state.shared().prefix_cache_mem_flag = saved_ram;
    }

    bills_server_state.shared().server_config.max_context_size = 0;
    bills_server_state.shared().max_concurrent_flag = 1;
    settings_resolve.shared().launch.prefill_chunk_min = null;
    settings_resolve.shared().launch.prefill_chunk_max = null;
    bills_machine.billMarginOverride().* = bills_machine.MEASURED_G17_BILL_MARGIN_BYTES;
    status_mod.shared().total_mem_override = 64 * GiB;
    bills_server_state.shared().prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    bills_server_state.shared().prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };

    var cfg = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .expert_streaming = true,
        .expert_layout = .trellis_k4,
        .stream_mtp_head = false,
        .has_vision = false,
    };
    cfg.setOwnConfig(try dsv41_config.releaseStqForTest());
    const own = dsv41_config.ofPtr(&cfg).?;
    cfg.num_hidden_layers = own.layers;
    cfg.first_k_dense_replace = 0;
    cfg.num_experts = own.experts;
    cfg.num_experts_per_tok = own.top_k;
    cfg.hidden_size = own.dim;
    cfg.moe_intermediate_size = own.moe_inter;
    cfg.expert_hidden = own.moe_inter;
    cfg.max_position_embeddings = 1_048_576;
    cfg.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);

    const layers: u64 = cfg.expertLayerCount();
    const experts: u64 = cfg.keptExperts();
    const per_slot_target: u64 = 626 * MiB;
    const per_expert: u64 = per_slot_target / layers;
    cfg.expert_shape = .{
        .union_sets = 2,
        .all_bytes = layers * experts * per_expert,
        .pool_bytes = cfg.expertPoolBytes(),
    };

    const kv = bills_policy.defaultKvBits(&cfg);
    const AnalyticalArena = struct {
        cfg_ptr: *const model_mod.ModelConfig,
        kv_bits: u64,
        fn at(ctx_ptr: *anyopaque, chunk: u32) anyerror!u64 {
            const self: *const @This() = @ptrCast(@alignCast(ctx_ptr));
            return bills_policy.warmChunkPeakBytes(self.cfg_ptr, self.kv_bits, chunk);
        }
    };
    var bbuf: [256]u8 = undefined;
    const bounds = bills_ledger.prefillChunkBounds(&bbuf, &cfg).bounds;
    const margin = bills_machine.billMarginBytes();

    // 1. Tight budgets (26 GiB + host overhead, slots 3..6) where `delta(1024) <= per_slot`: shrinking weights must NEVER
    //    sawtooth `1024 -> 512` across slot boundaries under the analytical arena.
    const host_oh_26 = bills_policy.hostOverheadBytes(&cfg);
    const budget_26 = 26 * GiB + host_oh_26;
    var prev_chunk: u32 = 0;
    var prev_res: u32 = 0;
    var w_mib: u64 = 11_400;
    while (w_mib >= 8_400) : (w_mib -= 150) {
        const pk = streaming_budget.StreamingPack{
            .streamed = cfg,
            .split = .{ .trunk = w_mib * MiB, .mtp = 0, .vision = 0 },
            .per_expert = per_expert,
        };
        const ev = (try streaming_budget.solveMemoryBudgetForPack(&pk, budget_26, false, 0, false)).fits;
        try t.expect(ev.breakdown.reserved_chunk >= prev_res);
        prev_res = ev.breakdown.reserved_chunk;

        const open_room = budget_26 -| ev.breakdown.weights_budget_bytes -| margin -| bills_policy.hostOverheadBytes(&ev.config);
        var aa = AnalyticalArena{ .cfg_ptr = &ev.config, .kv_bits = kv };
        const aa_iface: bills.ArenaAt = .{ .ctx = &aa, .at = AnalyticalArena.at };
        const pick = try bills_ledger.chooseLedgerPrefillChunk(&ev.config, bounds, .{ .room = open_room, .arena = aa_iface });
        try t.expect(pick == .chunk);
        try t.expect(pick.chunk >= prev_chunk);
        prev_chunk = pick.chunk;
    }
    try t.expect(prev_chunk >= 1024);

    // 2. Rate-group `layer_floor_bytes > 0`: exact minimum viable budget (`min_tenths`) stays identical to bare
    //    `b.min` (512) when `s == min_slots`, even when `delta(1024) <= per_slot` and `min_slots * per_slot` is large.
    var floor_cfg = cfg;
    floor_cfg.expert_shape.layer_floor_bytes = 8 * per_expert; // min_slots == 8
    const floor_pk = streaming_budget.StreamingPack{
        .streamed = floor_cfg,
        .split = .{ .trunk = 10_323 * MiB, .mtp = 0, .vision = 0 },
        .per_expert = per_expert,
    };
    const tiny_unpinned = (try streaming_budget.solveMemoryBudgetForPack(&floor_pk, 1 * GiB, false, 0, false)).too_small;
    settings_resolve.shared().launch.prefill_chunk_min = 512;
    const tiny_pinned = (try streaming_budget.solveMemoryBudgetForPack(&floor_pk, 1 * GiB, false, 0, false)).too_small;
    settings_resolve.shared().launch.prefill_chunk_min = null;
    try t.expectEqual(tiny_pinned.min_tenths, tiny_unpinned.min_tenths);
    try t.expectEqual(@as(u16, 8), tiny_unpinned.floor.slots_per_layer);
    try t.expectEqual(@as(u32, 512), tiny_unpinned.floor.reserved_chunk);

    // 3. `limitsDefaultForPlan` monotonicity across the streamed -> resident transition on `.gb96`:
    //    increasing ceiling across `resident_need + resident_beside` must never drop from resident back to streamed.
    var small_cfg = cfg;
    const small_pe: u64 = 1_500_000;
    small_cfg.expert_shape = .{
        .union_sets = 2,
        .all_bytes = layers * experts * small_pe,
        .pool_bytes = small_cfg.expertPoolBytes(),
    };
    const small_pk = streaming_budget.StreamingPack{
        .streamed = small_cfg,
        .split = .{ .trunk = 30 * GiB, .mtp = 0, .vision = 0 },
        .per_expert = small_pe,
    };
    const PackPlan = struct {
        pk: streaming_budget.StreamingPack,
        beside: u64 = 0,
        mtp_on: bool = false,
        pub fn planAt(self: @This(), budget_bytes: u64) ?streaming_budget.PlannedBudget {
            const p = streaming_budget.planFromPack(&self.pk, budget_bytes, false) catch return null;
            var planned = self.pk.streamed;
            streaming_budget.applyStreamingPlan(&planned, p, budget_bytes);
            return .{ .config = planned, .resident = p.split.trunk +| p.split.mtp +| p.split.vision };
        }
    };
    const pp = PackPlan{ .pk = small_pk };
    const plan_src = streaming_budget.BudgetPlanSource.from(PackPlan, &pp);
    const NoFree = struct {
        fn needAt(_: u64) ?u64 {
            return 0;
        }
    };
    const no_free = streaming_budget.NeedPlanner.fromStateless(NoFree.needAt);
    const res_p = try streaming_budget.planFromPack(&small_pk, 1 << 50, false);
    const res_led = res_p.resolved.ledger.?;
    const res_need = res_led.trunk_bytes +| res_led.mtp_bytes +| res_led.vision_bytes +| res_led.pool_bytes +| res_led.cache_bytes;
    var res_c = small_cfg;
    streaming_budget.applyStreamingPlan(&res_c, res_p, 1 << 50);
    const res_beside = streaming_budget.plannedRamDefaultBeside(&res_c);

    var prev_gb96_bytes: u64 = 0;
    for ([_]u64{ 50 * GiB, 52 * GiB + 512 * MiB, 53 * GiB + 512 * MiB, 54 * GiB, 55 * GiB, 82 * GiB }) |ceil| {
        const lim96 = bills_machine.BudgetLimits{
            .wired_limit = 0,
            .ceiling = ceil,
            .ceiling_name = "gpu",
            .margin = 0,
            .user_wire = 0,
            .user_wire_name = "",
            .user_wire_margin = GiB,
        };
        const d96 = streaming_budget.ramDefaultBudgetForPlan(.gb96, res_need, res_beside, lim96, plan_src, no_free);
        try t.expect(d96.bytes >= prev_gb96_bytes);
        prev_gb96_bytes = d96.bytes;
        if (ceil >= 53 * GiB + 512 * MiB) {
            const at = pp.planAt(d96.bytes).?;
            try t.expect(at.config.expert_resident);
            try t.expect(d96.bytes +| streaming_budget.plannedRamDefaultBeside(&at.config) <= ceil);
        }
    }
    try t.expectEqual(80 * GiB, prev_gb96_bytes);
}

test "issue #1147: 42 GiB streamed DeepSeek-V4.1 2.7bpw keeps 2048 chunk instead of burning 5 slots for 4096 while preserving monotonicity" {
    const t = std.testing;
    const settings_resolve = @import("../settings_resolve.zig");
    const status_mod = @import("../status.zig");
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;

    const saved_ctx = bills_server_state.shared().server_config.max_context_size;
    const saved_conc = bills_server_state.shared().max_concurrent_flag;
    const saved_min_chunk = settings_resolve.shared().launch.prefill_chunk_min;
    const saved_max_chunk = settings_resolve.shared().launch.prefill_chunk_max;
    const saved_margin = bills_machine.shared().bill_margin_override;
    const saved_mem = status_mod.shared().total_mem_override;
    const saved_disk = bills_server_state.shared().prefix_cache_disk_flag;
    const saved_ram = bills_server_state.shared().prefix_cache_mem_flag;
    defer {
        bills_server_state.shared().server_config.max_context_size = saved_ctx;
        bills_server_state.shared().max_concurrent_flag = saved_conc;
        settings_resolve.shared().launch.prefill_chunk_min = saved_min_chunk;
        settings_resolve.shared().launch.prefill_chunk_max = saved_max_chunk;
        bills_machine.shared().bill_margin_override = saved_margin;
        status_mod.shared().total_mem_override = saved_mem;
        bills_server_state.shared().prefix_cache_disk_flag = saved_disk;
        bills_server_state.shared().prefix_cache_mem_flag = saved_ram;
    }

    bills_server_state.shared().server_config.max_context_size = 262_144;
    bills_server_state.shared().max_concurrent_flag = 1;
    settings_resolve.shared().launch.prefill_chunk_min = null;
    settings_resolve.shared().launch.prefill_chunk_max = 8192;
    bills_machine.shared().bill_margin_override = bills_machine.MEASURED_G17_BILL_MARGIN_BYTES;
    status_mod.shared().total_mem_override = 48 * GiB;
    bills_server_state.shared().prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    bills_server_state.shared().prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };

    var cfg = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .expert_streaming = true,
        .expert_layout = .trellis_k4,
        .stream_mtp_head = false,
        .has_vision = false,
    };
    cfg.setOwnConfig(try dsv41_config.releaseStqForTest());
    const own = dsv41_config.ofPtr(&cfg).?;
    cfg.num_hidden_layers = own.layers;
    cfg.first_k_dense_replace = 0;
    cfg.num_experts = own.experts;
    cfg.num_experts_per_tok = own.top_k;
    cfg.hidden_size = own.dim;
    cfg.moe_intermediate_size = own.moe_inter;
    cfg.expert_hidden = own.moe_inter;
    cfg.max_position_embeddings = 1_048_576;
    cfg.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);

    // 48 GB Mac / 42 GiB budget with 2.7bpw pack geometry (~559 MB/slot across 40 MoE layers).
    const layers: u64 = cfg.expertLayerCount();
    const experts: u64 = cfg.keptExperts();
    const per_slot_target: u64 = 559_000_000;
    const per_expert: u64 = per_slot_target / layers;
    cfg.expert_shape = .{
        .union_sets = 2,
        .all_bytes = layers * experts * per_expert,
        .pool_bytes = cfg.expertPoolBytes(),
    };

    const budget_42 = 42 * GiB;
    const pk = streaming_budget.StreamingPack{
        .streamed = cfg,
        .split = .{ .trunk = 10_323 * MiB, .mtp = 0, .vision = 0 },
        .per_expert = per_expert,
    };
    const ev_42 = (try streaming_budget.solveMemoryBudgetForPack(&pk, budget_42, false, 0, false)).fits;
    try t.expect(!ev_42.breakdown.resident);
    // Tail-aliasing DSv4.1 STQ (CED borrow_from=20) fits chunk 4096 without trading away 5 slots (#1207),
    // and caps auto-selected streamed chunks at 4096 rather than borrowing decoder slabs for 8192 (#1345).
    try t.expectEqual(@as(u32, 4096), ev_42.breakdown.reserved_chunk);

    // Non-aliasing streamed pack (e.g. MXFP4 experts where `plannedBorrowBytes == 0`): the 12x wide ratio
    // still keeps 42 GiB at chunk 2048 instead of burning ~2.4 GB / 5 slots for 4096 (#1147).
    var fp4_cfg = cfg;
    fp4_cfg.expert_layout = .mxfp4_w12;
    const pk_unaliased = streaming_budget.StreamingPack{
        .streamed = fp4_cfg,
        .split = pk.split,
        .per_expert = per_expert,
    };
    const ev_42_u = (try streaming_budget.solveMemoryBudgetForPack(&pk_unaliased, budget_42, false, 0, false)).fits;
    try t.expect(!ev_42_u.breakdown.resident);
    try t.expectEqual(@as(u32, 2048), ev_42_u.breakdown.reserved_chunk);

    // Compare against explicit --prefill-chunk-min 4096 on the non-aliasing pack: keeping 2048 recovers slots/layer,
    // while tail-aliasing STQ already gets 8192 with >= as many slots as non-aliasing 2048.
    settings_resolve.shared().launch.prefill_chunk_min = 4096;
    const ev_42_u_at_4096 = (try streaming_budget.solveMemoryBudgetForPack(&pk_unaliased, budget_42, false, 0, false)).fits;
    settings_resolve.shared().launch.prefill_chunk_min = null;
    try t.expectEqual(@as(u32, 4096), ev_42_u_at_4096.breakdown.reserved_chunk);
    try t.expect(ev_42_u.breakdown.slots_per_layer >= ev_42_u_at_4096.breakdown.slots_per_layer + 2);
    try t.expect(ev_42.breakdown.slots_per_layer >= ev_42_u.breakdown.slots_per_layer);

    // Monotonicity across a 1.8 GB downward weight sweep at 42 GiB: reserved_chunk never drops as weights shrink
    // on both tail-aliasing STQ and non-aliasing FP4 packs.
    var prev_res: u32 = 0;
    var prev_res_u: u32 = 0;
    var w_mib: u64 = 10_923;
    while (w_mib >= 9_123) : (w_mib -= 300) {
        const ev_w = if (w_mib == 10_323) ev_42 else blk: {
            const p_w = streaming_budget.StreamingPack{
                .streamed = cfg,
                .split = .{ .trunk = w_mib * MiB, .mtp = 0, .vision = 0 },
                .per_expert = per_expert,
            };
            break :blk (try streaming_budget.solveMemoryBudgetForPack(&p_w, budget_42, false, 0, false)).fits;
        };
        try t.expect(ev_w.breakdown.reserved_chunk >= prev_res);
        prev_res = ev_w.breakdown.reserved_chunk;

        const ev_wu = if (w_mib == 10_323) ev_42_u else blk: {
            const p_wu = streaming_budget.StreamingPack{
                .streamed = fp4_cfg,
                .split = .{ .trunk = w_mib * MiB, .mtp = 0, .vision = 0 },
                .per_expert = per_expert,
            };
            break :blk (try streaming_budget.solveMemoryBudgetForPack(&p_wu, budget_42, false, 0, false)).fits;
        };
        try t.expect(ev_wu.breakdown.reserved_chunk >= prev_res_u);
        prev_res_u = ev_wu.breakdown.reserved_chunk;
    }

    // Roomy 96+ GB Mac budget (80 GiB): both tail-aliasing STQ and non-aliasing reserve 4096 cleanly under
    // default bounds (#1345 caps tail-aliasing at 4096), and the exact 12x boundary flips 2048 -> 4096 on non-aliasing configs.
    status_mod.shared().total_mem_override = 96 * GiB;
    const ev_80 = (try streaming_budget.solveMemoryBudgetForPack(&pk, 80 * GiB, false, 0, false)).fits;
    try t.expectEqual(@as(u32, 4096), ev_80.breakdown.reserved_chunk);
    const ev_80_u = (try streaming_budget.solveMemoryBudgetForPack(&pk_unaliased, 80 * GiB, false, 0, false)).fits;
    try t.expectEqual(@as(u32, 4096), ev_80_u.breakdown.reserved_chunk);

    const kv = bills_policy.defaultKvBits(&ev_42_u.config);
    const delta_4096 = bills_policy.warmChunkPeakBytes(&ev_42_u.config, kv, 4096) -| bills_policy.warmChunkPeakBytes(&ev_42_u.config, kv, 512);
    var boundary_cfg = ev_42_u.config;
    boundary_cfg.expert_borrow_bytes = 0;
    boundary_cfg.expert_cache_slots = 64;
    boundary_cfg.expert_cache_bytes = bills_ledger.STREAMED_WIDE_ARENA_CACHE_RATIO *| delta_4096 -| 1;
    try t.expectEqual(@as(u32, 2048), bills_ledger.streamedLedgerArenaChunk(&boundary_cfg));
    boundary_cfg.expert_cache_bytes = bills_ledger.STREAMED_WIDE_ARENA_CACHE_RATIO *| delta_4096;
    try t.expectEqual(@as(u32, 4096), bills_ledger.streamedLedgerArenaChunk(&boundary_cfg));
}

test "issue 1198: DeepSeek-V4.1 with kv_offload_active engages SSD-first, exposes commitKvOffloadSidecar, and drops phantom RAM checkpoints" {
    const t = std.testing;
    const dsv41_prefix = @import("dsv41_prefix.zig");
    const kv_disk_index = @import("../kv_disk_index.zig");
    const kv_disk_types = @import("../kv_disk_types.zig");

    // 1. Both arch prefix-seam sidecar hooks must be public declarations so `arch/prefix.zig` dispatches them.
    try t.expect(@hasDecl(dsv41_prefix, "commitKvOffloadSidecar"));
    try t.expect(@hasDecl(dsv41_prefix, "restoreKvOffloadSidecar"));

    // 2. DeepSeek-V4.1 has ssdFirstCapable() == false, so without kv_offload_active `--prefix-cache-mem > 0`
    //    disables SSD-first; WITH kv_offload_active (`--kv-offload on`), disk-backed loads MUST engage SSD-first
    //    so write-through, live seats, and `.kvp` sidecars stay active even with `--prefix-cache-mem 2GB`.
    const c = try dsv41_config.parseText(dsv41_config.release_config);
    var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41" };
    cfg.setOwnConfig(c);
    cfg.prefix_cache.plan = .{
        .disk = .{ .mode = .cap, .bytes = 100 << 30, .source = .flag },
        .ram = .{ .enabled = true, .bytes = 2 << 30, .source = .flag },
    };
    cfg.prefix_cache.setDiskAsk(cfg.prefix_cache.plan.disk);
    cfg.prefix_cache.stamped = true;

    try t.expect(!cfg.ssdFirstCapable());
    try t.expect(!bills_policy.ssdFirstActive(&cfg, true, true));
    try t.expect(bills_policy.ssdFirstActive(&cfg, true, false));
    try t.expect(dsv41_bill.ramCheckpointCount(&cfg, 4096) > 0);
    const terms_ram = dsv41_bill.ledgerTerms(&cfg, 16, 4096).?;
    try t.expectEqual(@as(u64, 0), terms_ram.copy_cap);

    cfg.kv_offload_active = true;
    try t.expect(bills_policy.ssdFirstActive(&cfg, true, true));
    try t.expect(bills_policy.ssdFirstActive(&cfg, true, false));
    try t.expect(!bills_policy.ssdFirstActive(&cfg, false, true));
    try t.expectEqual(@as(u64, 0), dsv41_bill.ramCheckpointCount(&cfg, 4096));
    const terms_off = dsv41_bill.ledgerTerms(&cfg, 16, 4096).?;
    try t.expectEqual(bills_server_state.shared().disk_writer_permit_bytes, terms_off.copy_cap);

    // RAM-only offload (`--prefix-cache-disk off --prefix-cache-mem 2GB --kv-offload on`) still keeps RAM checkpoints.
    cfg.prefix_cache.plan.disk = .{ .mode = .off, .bytes = 0, .source = .flag };
    cfg.prefix_cache.setDiskAsk(cfg.prefix_cache.plan.disk);
    try t.expect(dsv41_bill.ramCheckpointCount(&cfg, 4096) > 0);

    // 3. `kvpBlockedIn` protects a pinned entry id even if `kvp_bytes == 0` mid-extension.
    const items = [_]kv_disk_types.IndexEntry{.{
        .id = 42,
        .tokens = &.{},
        .tokens_hash = 0,
        .kv_len = 512,
        .has_tools = false,
        .quant = .dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 0,
        .kvp_bytes = 0,
    }};
    const pinned = [_]u64{42};
    try t.expect(kv_disk_index.kvpBlockedIn(&items, &pinned, 0));
    try t.expect(!kv_disk_index.kvpBlockedIn(&items, &.{}, 0));
}

test "issue #1207: streamed DSv4.1 STQ tail-aliasing lets --memory-budget-gb match --ssd-budget-gb on 64 GB Mac at 256K ctx" {
    const t = std.testing;
    const settings_resolve = @import("../settings_resolve.zig");
    const status_mod = @import("../status.zig");
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;
    const sushi_trellis = @import("sushi_trellis");

    const saved_min = settings_resolve.shared().launch.prefill_chunk_min;
    const saved_max = settings_resolve.shared().launch.prefill_chunk_max;
    const saved_ctx = bills_server_state.shared().server_config.max_context_size;
    const saved_margin = bills_machine.shared().bill_margin_override;
    const saved_total = status_mod.shared().total_mem_override;
    const saved_disk = bills_server_state.shared().prefix_cache_disk_flag;
    const saved_mem = bills_server_state.shared().prefix_cache_mem_flag;
    defer {
        settings_resolve.shared().launch.prefill_chunk_min = saved_min;
        settings_resolve.shared().launch.prefill_chunk_max = saved_max;
        bills_server_state.shared().server_config.max_context_size = saved_ctx;
        bills_machine.shared().bill_margin_override = saved_margin;
        status_mod.shared().total_mem_override = saved_total;
        bills_server_state.shared().prefix_cache_disk_flag = saved_disk;
        bills_server_state.shared().prefix_cache_mem_flag = saved_mem;
    }

    settings_resolve.shared().launch.prefill_chunk_min = null;
    settings_resolve.shared().launch.prefill_chunk_max = 8192;
    bills_server_state.shared().server_config.max_context_size = 262_144;
    bills_machine.shared().bill_margin_override = bills_machine.MEASURED_G17_BILL_MARGIN_BYTES;
    status_mod.shared().total_mem_override = 64 * GiB;
    bills_server_state.shared().prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    bills_server_state.shared().prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };

    var cfg = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .expert_streaming = true,
        .expert_layout = .trellis_k4,
        .stream_mtp_head = false,
        .has_vision = false,
        .max_concurrent = 1,
    };
    cfg.setOwnConfig(try dsv41_config.releaseStqForTest());
    const own = dsv41_config.ofPtr(&cfg).?;
    cfg.num_hidden_layers = own.layers;
    cfg.first_k_dense_replace = 0;
    cfg.num_experts = own.experts;
    cfg.num_experts_per_tok = own.top_k;
    cfg.hidden_size = own.dim;
    cfg.moe_intermediate_size = own.moe_inter;
    cfg.expert_hidden = own.moe_inter;
    cfg.max_position_embeddings = 1_048_576;
    cfg.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);

    // Exact #1207 pack geometry: DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw on M5 Max 64 GB (55.9 GiB ceiling),
    // ~285 MiB/slot across 40 MoE layers, trunk ~11.0 GiB (including DSpark + Engram), 384 routed experts.
    const layers: u64 = cfg.expertLayerCount();
    const experts: u64 = cfg.keptExperts();
    const per_slot_target: u64 = 285 * MiB;
    const per_expert: u64 = per_slot_target / layers;
    cfg.expert_shape = .{
        .union_sets = 2,
        .all_bytes = layers * experts * per_expert,
        .pool_bytes = cfg.expertPoolBytes(),
    };
    const pk = streaming_budget.StreamingPack{
        .streamed = cfg,
        .split = .{ .trunk = 11_264 * MiB, .mtp = 0, .vision = 0 },
        .per_expert = per_expert,
    };

    // Measured Cooler arena sizes (narrow ~270 MiB + wide) for DSv4.1 STQ across the chunk ladder.
    const MeasuredArena1207 = struct {
        fn at(_: *anyopaque, chunk: u32) anyerror!u64 {
            return switch (chunk) {
                512 => 1000 * MiB,
                1024 => 1452 * MiB,
                2048 => 2109 * MiB,
                4096 => 3748 * MiB,
                8192 => 7200 * MiB,
                else => 14_000 * MiB,
            };
        }
        var tok: u8 = 0;
        const iface: bills.ArenaAt = .{ .ctx = &tok, .at = at };
    };

    var bbuf: [256]u8 = undefined;
    const bounds = bills_ledger.prefillChunkBounds(&bbuf, &cfg).bounds;
    const margin = bills_machine.billMarginBytes();
    const ceiling_64: u64 = (559 * GiB) / 10; // 55.9 GiB working-set ceiling on 64 GB Mac

    // Baseline: deprecated --ssd-budget-gb 44 (weights/cache/scratch budget only, open against 55.9 GiB ceiling).
    const ssd_44_plan = try streaming_budget.planFromPack(&pk, 44 * GiB, false);
    const ssd_44_slots = ssd_44_plan.cache.slots_per_layer;
    try t.expect(ssd_44_slots >= 95 and ssd_44_slots <= 115);

    // 1. Both NAX (M5) and non-NAX (M2) modes: --memory-budget-gb 44, 50, 50 + min 8192, and 55 + min 8192.
    for ([_]bool{ true, false }) |nax| {
        const nax_scope = sushi_trellis.device.forceMatrix(nax);
        defer nax_scope.end();

        const ev_44 = (try streaming_budget.solveMemoryBudgetForPack(&pk, 44 * GiB, false, 0, false)).fits;
        const ev_50 = (try streaming_budget.solveMemoryBudgetForPack(&pk, 50 * GiB, false, 0, false)).fits;
        settings_resolve.shared().launch.prefill_chunk_min = 8192;
        const ev_50_min8k = (try streaming_budget.solveMemoryBudgetForPack(&pk, 50 * GiB, false, 0, false)).fits;
        const ev_55_min8k = (try streaming_budget.solveMemoryBudgetForPack(&pk, 55 * GiB, false, 0, false)).fits;
        settings_resolve.shared().launch.prefill_chunk_min = null;

        // Default --memory-budget-gb arms reserve chunk 4096 via tail-aliasing without sacrificing slots
        // (#1207, capped at 4096 to avoid 8192 decoder-layer eviction thrash #1345); explicit
        // --prefill-chunk-min 8192 still reserves 8192 via tail-aliasing without losing slots.
        try t.expectEqual(@as(u32, 4096), ev_44.breakdown.reserved_chunk);
        try t.expectEqual(@as(u32, 4096), ev_50.breakdown.reserved_chunk);
        try t.expectEqual(@as(u32, 8192), ev_50_min8k.breakdown.reserved_chunk);
        try t.expectEqual(@as(u32, 8192), ev_55_min8k.breakdown.reserved_chunk);

        // --memory-budget-gb 50 matches/beats --ssd-budget-gb 44's slot count AND matches --prefill-chunk-min 8192.
        try t.expect(ev_50.breakdown.slots_per_layer >= ssd_44_slots);
        try t.expectEqual(ev_50.breakdown.slots_per_layer, ev_50_min8k.breakdown.slots_per_layer);
        try t.expect(ev_55_min8k.breakdown.slots_per_layer > ev_50.breakdown.slots_per_layer);

        // At openLedger, 44 GiB and 50 GiB both fit 4096 via tail-aliasing under BOTH steady-state budget AND
        // 55.9 GiB mount ceiling, and actual post-alias steady-state bill stays well inside budget.
        for ([_]struct { budget: u64, ev: streaming_budget.TotalMemoryEval }{
            .{ .budget = 44 * GiB, .ev = ev_44 },
            .{ .budget = 50 * GiB, .ev = ev_50 },
        }) |arm| {
            const held = arm.ev.breakdown.weights_budget_bytes;
            const open_room = arm.budget -| held -| margin -| bills_policy.heldPointsBill(&arm.ev.config);
            const mount_room = ceiling_64 -| held;
            const pick = try bills_ledger.chooseLedgerPrefillChunkDetailed(&arm.ev.config, bounds, .{
                .room = open_room,
                .mount_room = mount_room,
                .arena = MeasuredArena1207.iface,
            });
            try t.expect(pick.choice == .chunk);
            try t.expectEqual(@as(u32, 4096), pick.choice.chunk);
            try t.expect(pick.tail_alias);

            // Envelope chain invariant: actual_seal_net <= open_time_bound <= pre_load_reservation.
            const raw_4k = try MeasuredArena1207.iface.of(4096);
            const raw_512 = try MeasuredArena1207.iface.of(512);
            const avg_layer = arm.ev.config.expert_cache_bytes / layers;
            // Realistic worst-case post-alias net: narrow_arena (~300 MiB) + keep+2*h_wide (~320 MiB) + <1 layer remainder.
            const actual_seal_net = 620 * MiB + avg_layer;
            const open_bound = bills_ledger.tailAliasedMeasuredArenaBytes(&arm.ev.config, raw_4k, raw_512);
            const preload_res = bills_ledger.ledgerArenaFloorBytes(&arm.ev.config);
            try t.expect(actual_seal_net <= open_bound);
            try t.expect(open_bound <= preload_res);

            // Steady-state seal conservation: held + actual_seal_net + margin + 256K request <= budget.
            const kv = bills_policy.defaultKvBits(&arm.ev.config);
            const terms_4k = bills_ledger.ledgerTermsAt(&arm.ev.config, kv, 4096).?;
            try t.expect(held + actual_seal_net + margin + terms_4k.at(262_144) <= arm.budget);
        }

        // Explicit --prefill-chunk-min 8192 at 50 GiB still admits 8192 via tail-aliasing without losing slots (#1207),
        // and a tight 55 GiB constrained solve (`machine_room_bytes = ceiling_64`) guards unaliased 8192 mount room
        // so open-time admission agrees with pre-load solve instead of refusing on transient mount peak.
        {
            settings_resolve.shared().launch.prefill_chunk_min = 8192;
            defer settings_resolve.shared().launch.prefill_chunk_min = null;
            const bounds_8k = bills_ledger.prefillChunkBounds(&bbuf, &ev_50_min8k.config).bounds;
            const held_50 = ev_50_min8k.breakdown.weights_budget_bytes;
            const open_room_50 = 50 * GiB -| held_50 -| margin -| bills_policy.heldPointsBill(&ev_50_min8k.config);
            const mount_room_50 = ceiling_64 -| held_50;
            const pick_8k = try bills_ledger.chooseLedgerPrefillChunkDetailed(&ev_50_min8k.config, bounds_8k, .{
                .room = open_room_50,
                .mount_room = mount_room_50,
                .arena = MeasuredArena1207.iface,
            });
            try t.expect(pick_8k.choice == .chunk);
            try t.expectEqual(@as(u32, 8192), pick_8k.choice.chunk);
            try t.expect(pick_8k.tail_alias);

            const constrained = (try streaming_budget.solveMemoryBudgetForPackWith(&pk, 55 * GiB, false, 0, false, .{
                .machine_room_bytes = ceiling_64,
            })).fits;
            const kv_c = bills_policy.defaultKvBits(&constrained.config);
            const unaliased_8k = bills_policy.warmChunkPeakBytes(&constrained.config, kv_c, 8192);
            const held_c = constrained.breakdown.weights_budget_bytes;
            const mount_room_c = ceiling_64 -| held_c;
            try t.expect(mount_room_c >= unaliased_8k);
            const open_room_c = 55 * GiB -| held_c -| margin -| bills_policy.heldPointsBill(&constrained.config);
            const AnalyticalArena = struct {
                cfg_ptr: *const model_mod.ModelConfig,
                kv_bits: u64,
                fn at(ctx: *anyopaque, chunk: u32) anyerror!u64 {
                    const self: *const @This() = @ptrCast(@alignCast(ctx));
                    return bills_policy.warmChunkPeakBytes(self.cfg_ptr, self.kv_bits, chunk);
                }
            };
            var aa = AnalyticalArena{ .cfg_ptr = &constrained.config, .kv_bits = kv_c };
            const pick_c = try bills_ledger.chooseLedgerPrefillChunkDetailed(&constrained.config, bounds_8k, .{
                .room = open_room_c,
                .mount_room = mount_room_c,
                .arena = bills.ArenaAt{ .ctx = &aa, .at = AnalyticalArena.at },
            });
            try t.expect(pick_c.choice == .chunk);
            try t.expectEqual(@as(u32, 8192), pick_c.choice.chunk);
        }

        // 2. Transient mount OOM guard at --memory-budget-gb 55 when held reaches `weights_budget_bytes` near
        //    the 55.9 GiB ceiling (`open_room <= mount_room < 3748 MiB`): even though steady-state post-alias 4096
        //    fits inside `open_room`, `mount_room < 3748 MiB` must step down to 2048 (<= mount_room) so
        //    `Core.arenaFor` never OOMs Metal before `installAliasedLayers` drops old slabs.
        const ev_55 = (try streaming_budget.solveMemoryBudgetForPack(&pk, 55 * GiB, false, 0, false)).fits;
        const held_55_full = ev_55.breakdown.weights_budget_bytes;
        const open_room_55 = 55 * GiB -| held_55_full -| margin -| bills_policy.heldPointsBill(&ev_55.config);
        const tight_mount_room = 3000 * MiB; // < 3748 MiB (4096), >= 2109 MiB (2048)
        const pick_guarded = try bills_ledger.chooseLedgerPrefillChunk(&ev_55.config, bounds, .{
            .room = open_room_55,
            .mount_room = tight_mount_room,
            .arena = MeasuredArena1207.iface,
        });
        try t.expect(pick_guarded == .chunk);
        try t.expectEqual(@as(u32, 2048), pick_guarded.chunk);
        // Advisory wider-chunk hint reflects the exact mount-room slot drop needed to fit 4096.
        const hint = (try bills_ledger.streamedWiderChunkHint(&ev_55.config, bounds, 2048, .{
            .room = open_room_55,
            .mount_room = tight_mount_room,
            .arena = MeasuredArena1207.iface,
        })).?;
        try t.expectEqual(@as(u32, 4096), hint.wider_chunk);
        try t.expect(hint.fits_slots < ev_55.breakdown.slots_per_layer);

        // 3. Multi-model co-residency guard (`can_tail_alias = false`): disables tail-aliasing credit so a second
        //    model beside an already-mounted shared wide arena is never under-billed.
        const held_44_full = ev_44.breakdown.weights_budget_bytes;
        const open_room_44 = 44 * GiB -| held_44_full -| margin -| bills_policy.heldPointsBill(&ev_44.config);
        const pick_co = try bills_ledger.chooseLedgerPrefillChunk(&ev_44.config, bounds, .{
            .room = open_room_44,
            .can_tail_alias = false,
            .arena = MeasuredArena1207.iface,
        });
        try t.expect(pick_co == .chunk);
        try t.expect(pick_co.chunk < 4096);
    }

    // 4. Tight-budget / low-borrow guard & strict monotonicity of `total_need(s)` and `reserved_chunk(s)`
    //    across the slot ladder (verifying `min_tenths` stays exact at the minimum viable budget).
    const probe = try streaming_budget.solveMemoryBudgetForPack(&pk, 1 * GiB, false, 0, false);
    try t.expect(probe == .too_small);
    const min_t = probe.too_small.min_tenths;
    try t.expect((try streaming_budget.solveMemoryBudgetForPack(&pk, streaming_budget.memoryBudgetTenthsToBytes(min_t - 1), false, 0, false)) == .too_small);
    const at_min = (try streaming_budget.solveMemoryBudgetForPack(&pk, streaming_budget.memoryBudgetTenthsToBytes(min_t), false, 0, false)).fits;
    try t.expect(at_min.breakdown.total_need_bytes <= streaming_budget.memoryBudgetTenthsToBytes(min_t));

    // Sweep budgets from min_tenths up to 60 GiB: both `slots_per_layer` and `reserved_chunk` are strictly monotonic.
    var prev_slots: u16 = 0;
    var prev_res_chunk: u32 = 0;
    var gb: u64 = (streaming_budget.memoryBudgetTenthsToBytes(min_t) + GiB - 1) / GiB;
    var last_gb: u64 = 0;
    while (gb <= 60) : (gb += if (gb < 36) 2 else 4) {
        last_gb = gb;
        const ev = (try streaming_budget.solveMemoryBudgetForPack(&pk, gb * GiB, false, 0, false)).fits;
        try t.expect(ev.breakdown.slots_per_layer >= prev_slots);
        try t.expect(ev.breakdown.reserved_chunk >= prev_res_chunk);
        prev_slots = ev.breakdown.slots_per_layer;
        prev_res_chunk = ev.breakdown.reserved_chunk;
    }
    if (last_gb != 60) {
        const ev = (try streaming_budget.solveMemoryBudgetForPack(&pk, 60 * GiB, false, 0, false)).fits;
        try t.expect(ev.breakdown.slots_per_layer >= prev_slots);
        try t.expect(ev.breakdown.reserved_chunk >= prev_res_chunk);
    }
}

const dsv41_model = @import("dsv41_model.zig");

fn stateModel(gpa: std.mem.Allocator) dsv41_model.Model {
    return .{
        .gpa = gpa,
        .s = .{},
        .cfg = .{ .layers = 1, .window = 2, .head_dim = 4, .n_mtp = 1 },
        .act = .float32,
        .qat_on = false,
        .embed = .{ .w = .{} },
        .head = .{ .w = .{} },
        .norm = .{},
        .layers = &.{},
        .rope_plain = .{ .freqs = .{} },
        .rope_yarn = .{ .freqs = .{} },
        .dspark = .{
            .main_proj = .{ .w = .{} },
            .main_norm = .{},
            .norm = .{},
            .markov_embed = .{},
            .markov_head = .{},
            .conf = .{},
            .banks = &.{},
        },
    };
}

fn newStateWithLoop(gpa: std.mem.Allocator) !void {
    var loop: dsv41_model.Loop = .{
        .meta = .{
            .core_start = 0,
            .core_end = 1,
            .passes = 2,
            .entry_rank = 1,
            .dim = 4,
            .hc = 1,
            .lora_scale = 1,
            .round = .trainer,
            .control = false,
            .entry_sha256 = @splat(0),
            .has_core = false,
            .has_coda = false,
        },
        .depth = 2,
        .entries = &.{},
        .core = &.{},
        .coda = &.{},
        .digest = 0,
    };
    var m = stateModel(gpa);
    m.loop = &loop;
    var st = try dsv41_model.newState(&m);
    defer st.deinit();
    try std.testing.expectEqual(1, st.layers.len);
    try std.testing.expectEqual(1, st.ds.len);
    try std.testing.expectEqual(1, st.extra_rings.len);
    try std.testing.expectEqual(1, st.verify_extra_rings.len);
}

test "dsv41 newState releases trunk, DSpark and loop rings on every allocation failure" {
    const core = @import("../tensor/core.zig");
    const plan = @import("../tensor/plan/plan_api.zig");
    var driver: plan.Driver = .{ .gpa = std.testing.allocator };
    defer driver.deinit();
    var rec = plan.Recorder.begin(std.testing.allocator);
    defer rec.deinit();
    try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
    defer core.endRecording() catch unreachable;
    try std.testing.checkAllAllocationFailures(std.testing.allocator, newStateWithLoop, .{});
}

test "dsv41 DSpark uses plain RoPE past the last trunk ratio" {
    var m = stateModel(std.testing.allocator);
    m.cfg.layers = 64;
    m.cfg.ratios[63] = 4;
    try std.testing.expectEqual(4, m.ratio(63));
    try std.testing.expectEqual(0, m.ratio(64));
}

test "dual-budget Fix 1B: DSv4.1 STQ 2.7bpw sweep from min_tenths to 64.0 GiB is monotonic on both 64 GB and 128 GB Macs" {
    const t = std.testing;
    const settings_resolve = @import("../settings_resolve.zig");
    const status_mod = @import("../status.zig");
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;

    const saved_min = settings_resolve.shared().launch.prefill_chunk_min;
    const saved_max = settings_resolve.shared().launch.prefill_chunk_max;
    const saved_ctx = bills_server_state.shared().server_config.max_context_size;
    const saved_conc = bills_server_state.shared().max_concurrent_flag;
    const saved_margin = bills_machine.billMarginOverride().*;
    const saved_total = status_mod.shared().total_mem_override;
    const saved_disk = bills_server_state.shared().prefix_cache_disk_flag;
    const saved_ram = bills_server_state.shared().prefix_cache_mem_flag;
    defer {
        settings_resolve.shared().launch.prefill_chunk_min = saved_min;
        settings_resolve.shared().launch.prefill_chunk_max = saved_max;
        bills_server_state.shared().server_config.max_context_size = saved_ctx;
        bills_server_state.shared().max_concurrent_flag = saved_conc;
        bills_machine.billMarginOverride().* = saved_margin;
        status_mod.shared().total_mem_override = saved_total;
        bills_server_state.shared().prefix_cache_disk_flag = saved_disk;
        bills_server_state.shared().prefix_cache_mem_flag = saved_ram;
    }

    settings_resolve.shared().launch.prefill_chunk_min = null;
    settings_resolve.shared().launch.prefill_chunk_max = 8192;
    bills_server_state.shared().server_config.max_context_size = 262_144;
    bills_server_state.shared().max_concurrent_flag = 1;
    bills_machine.billMarginOverride().* = bills_machine.MEASURED_G17_BILL_MARGIN_BYTES;
    bills_server_state.shared().prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    bills_server_state.shared().prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };

    var cfg = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .expert_streaming = true,
        .expert_layout = .trellis_k4,
        .stream_mtp_head = false,
        .has_vision = false,
        .max_concurrent = 1,
    };
    cfg.setOwnConfig(try dsv41_config.releaseStqForTest());
    const own = dsv41_config.of(&cfg).?;
    cfg.num_hidden_layers = own.layers;
    cfg.first_k_dense_replace = 0;
    cfg.num_experts = own.experts;
    cfg.num_experts_per_tok = own.top_k;
    cfg.hidden_size = own.dim;
    cfg.moe_intermediate_size = own.moe_inter;
    cfg.expert_hidden = own.moe_inter;
    cfg.max_position_embeddings = 1_048_576;
    cfg.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);

    // 2.7bpw STQ geometry (~559 MB/slot across 40 MoE layers, trunk ~10.1 GiB).
    const layers: u64 = cfg.expertLayerCount();
    const experts: u64 = cfg.keptExperts();
    const per_slot_target: u64 = 559_000_000;
    const per_expert: u64 = per_slot_target / layers;
    cfg.expert_shape = .{
        .union_sets = 2,
        .all_bytes = layers * experts * per_expert,
        .pool_bytes = cfg.expertPoolBytes(),
    };
    const pk = streaming_budget.StreamingPack{
        .streamed = cfg,
        .split = .{ .trunk = 10_323 * MiB, .mtp = 0, .vision = 0 },
        .per_expert = per_expert,
    };

    const AnalyticalArena = struct {
        cfg_ptr: *const model_mod.ModelConfig,
        kv_bits: u64,
        fn at(ctx_ptr: *anyopaque, chunk: u32) anyerror!u64 {
            const self: *const @This() = @ptrCast(@alignCast(ctx_ptr));
            return bills_policy.warmChunkPeakBytes(self.cfg_ptr, self.kv_bits, chunk);
        }
    };
    var bbuf: [256]u8 = undefined;
    const bounds = bills_ledger.prefillChunkBounds(&bbuf, &cfg).bounds;
    const margin = bills_machine.billMarginBytes();

    const machines = [_]struct { total_ram: u64, room: u64, sweep_max: u32 }{
        .{ .total_ram = 64 * GiB, .room = (559 * GiB) / 10, .sweep_max = 560 }, // 55.9 GiB 64 GB Mac
        .{ .total_ram = 128 * GiB, .room = 120 * GiB, .sweep_max = 1140 }, // 120 GiB 128 GB Mac up to M=114 GiB
    };
    const pref_cap = bills_ledger.STREAMED_PREFERRED_CHUNK_MAX;
    for (machines) |m| {
        status_mod.shared().total_mem_override = m.total_ram;
        const probe = try streaming_budget.solveMemoryBudgetForPackWith(&pk, 1 * GiB, false, 0, false, .{ .machine_room_bytes = m.room });
        try t.expect(probe == .too_small);
        const min_t = probe.too_small.min_tenths;
        var prev_pref_chunk: u32 = 0;
        var prev_reserved: u32 = 0;
        var tenths: u32 = min_t;
        while (tenths <= m.sweep_max) : (tenths += 5) {
            const b_bytes = streaming_budget.memoryBudgetTenthsToBytes(tenths);
            if (b_bytes > m.room) break;
            const solved = try streaming_budget.solveMemoryBudgetForPackWith(&pk, b_bytes, false, 0, false, .{ .machine_room_bytes = m.room });
            if (solved != .fits) continue;
            const ev = solved.fits;
            try t.expect(ev.breakdown.reserved_chunk >= prev_reserved);
            prev_reserved = ev.breakdown.reserved_chunk;

            const held = ev.breakdown.weights_budget_bytes;
            const open_room = b_bytes -| held -| margin -| bills_policy.heldPointsBill(&ev.config);
            const mount_room = m.room -| held;
            const kv = bills_policy.defaultKvBits(&ev.config);
            var aa = AnalyticalArena{ .cfg_ptr = &ev.config, .kv_bits = kv };
            const aa_iface: bills.ArenaAt = .{ .ctx = &aa, .at = AnalyticalArena.at };
            const pick = try bills_ledger.chooseLedgerPrefillChunk(&ev.config, bounds, .{
                .room = open_room,
                .mount_room = mount_room,
                .arena = aa_iface,
            });
            try t.expect(pick == .chunk);
            const eff_pref = @min(pick.chunk, pref_cap);
            if (eff_pref < prev_pref_chunk) {
                std.debug.print("NON-MONOTONIC ram={d}G B={d}.{d}G chunk={d} (pref={d}) < prev_pref={d} W={d}MB open_room={d}MB mount_room={d}MB reserved={d}\n", .{
                    m.total_ram >> 30, tenths / 10, tenths % 10, pick.chunk, eff_pref, prev_pref_chunk, held >> 20, open_room >> 20, mount_room >> 20, ev.breakdown.reserved_chunk,
                });
            }
            try t.expect(eff_pref >= prev_pref_chunk);
            prev_pref_chunk = eff_pref;
        }
        try t.expect(prev_pref_chunk >= 2048);
    }
}

test "static bill: DSV4.1 RAM checkpoint counts clamp 0 and 16 to 4 across lazy-disk and RAM-only modes, and ledgerTerms stays unchanged when RAM tier is off" {
    const testing = std.testing;
    const pc = @import("../prefix_cache.zig");
    const dsv41_prefix = @import("dsv41_prefix.zig");
    const server_state = bills_server_state;

    const saved_cp_max = server_state.shared().ssm_checkpoint_max;
    const saved_cp_stride = server_state.shared().ssm_checkpoint_stride;
    const saved_wt = pc.shared().disk_write_through_override;
    defer {
        server_state.shared().ssm_checkpoint_max = saved_cp_max;
        server_state.shared().ssm_checkpoint_stride = saved_cp_stride;
        pc.shared().disk_write_through_override = saved_wt;
    }
    server_state.shared().ssm_checkpoint_stride = 4096;
    pc.shared().disk_write_through_override = false;

    var config = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    config.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
    config.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    config.max_position_embeddings = 1_048_576;
    config.prefix_cache.stamped = true;

    // 1. RAM tier OFF (SSD-first default): zero RAM checkpoint copies; disk writer permit on copy_cap.
    config.prefix_cache.plan.ram = .{ .enabled = false, .bytes = 0, .source = .default };
    config.prefix_cache.plan.disk = .{ .mode = .cap, .bytes = 20 << 30, .source = .flag };
    try testing.expectEqual(@as(u64, 0), dsv41_bill.ramCheckpointCount(&config, 2048));
    try testing.expectEqual(@as(u64, 0), dsv41_bill.hotEntryCheckpointsKept(&config, 2048));
    const base_terms = dsv41_bill.ledgerTerms(&config, 16, 2048).?;
    try testing.expectEqual(server_state.shared().disk_writer_permit_bytes, base_terms.copy_cap);

    // 2. RAM tier ON: both default lazy-disk-persist RAM+SSD AND RAM-only keep `checkpointMax` (4) checkpoints
    //    for both `ssm_checkpoint_max = 0` and `16`, and honor smaller explicit caps like `2`.
    config.prefix_cache.plan.ram = .{ .enabled = true, .bytes = 16 << 30, .source = .flag };
    for ([_]bool{ true, false }) |disk_on| {
        config.prefix_cache.plan.disk = if (disk_on)
            .{ .mode = .cap, .bytes = 20 << 30, .source = .flag }
        else
            .{ .mode = .off, .bytes = 0, .source = .flag };

        for ([_]u32{ 0, 16 }) |raw_max| {
            server_state.shared().ssm_checkpoint_max = raw_max;
            const want: u64 = dsv41_prefix.checkpointMax(raw_max);
            try testing.expectEqual(@as(u64, 4), want);
            try testing.expectEqual(want, dsv41_bill.ramCheckpointCount(&config, 2048));
            try testing.expectEqual(want, dsv41_bill.hotEntryCheckpointsKept(&config, 2048));
            const ram_terms = dsv41_bill.ledgerTerms(&config, 16, 2048).?;
            try testing.expectEqual((1 + want) * base_terms.per_token, ram_terms.per_token);
            try testing.expect(ram_terms.points > base_terms.points);
            try testing.expectEqual(@as(u64, 0), ram_terms.copy_cap);
        }

        server_state.shared().ssm_checkpoint_max = 2;
        try testing.expectEqual(@as(u64, 2), dsv41_bill.ramCheckpointCount(&config, 2048));
        try testing.expectEqual(@as(u64, 2), dsv41_bill.hotEntryCheckpointsKept(&config, 2048));
    }

    // 3. Explicit eager write-through (`lazy_disk_persist == false`) on RAM+SSD: prefill still holds `checkpointMax`
    //    (4) copies while `hot_keeps_newest` trims the committed hot entry to `CHECKPOINT_HOT_KEPT` (2).
    config.prefix_cache.plan.disk = .{ .mode = .cap, .bytes = 20 << 30, .source = .flag };
    pc.shared().disk_write_through_override = true;
    server_state.shared().ssm_checkpoint_max = 16;
    try testing.expectEqual(@as(u64, 4), dsv41_bill.ramCheckpointCount(&config, 2048));
    try testing.expectEqual(@as(u64, pc.CHECKPOINT_HOT_KEPT), dsv41_bill.hotEntryCheckpointsKept(&config, 2048));

    // 4. Stride disabled (`0`): zero checkpoints billed even when RAM tier is on.
    server_state.shared().ssm_checkpoint_stride = 0;
    try testing.expectEqual(@as(u64, 0), dsv41_bill.ramCheckpointCount(&config, 2048));
    try testing.expectEqual(@as(u64, 0), dsv41_bill.hotEntryCheckpointsKept(&config, 2048));
}

test "dsv41 pageGeometryFor declines oversized index summaries" {
    const c = dsv41_config.Config{
        .layers = 4,
        .kv_sources = 0b1111,
        .index_sources = 0b1111,
        .head_dim = 512,
        .index_topk = 64,
        .index_head_dim = 1 << 31,
    };
    try std.testing.expectEqual(@import("../kv_offload/types.zig").PageGeometry{}, dsv41_bill.pageGeometryFor(&c));
}

test "dsv41 ledgerTerms saturates aggregate and individual window rings" {
    var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41" };
    for ([_]u32{ 1 << 30, std.math.maxInt(u32) }) |dim| {
        cfg.setOwnConfig(dsv41_config.Config{ .layers = 8, .head_dim = dim, .window = dim });
        const terms = dsv41_bill.ledgerTerms(&cfg, 16, 4096).?;
        try std.testing.expectEqual(std.math.maxInt(u64), terms.fixed);
        try std.testing.expectEqual(std.math.maxInt(u64), terms.points);
    }
}

test "dsv41 billing: round compressed rows up once per owner" {
    const t = std.testing;
    var c = try dsv41_config.parseText(dsv41_config.release_config);
    try t.expectEqual(890, c.stateBytesPerToken());
    for (&c.ratios) |*ratio| {
        if (ratio.* != 0) ratio.* = 128;
    }
    const end = 1_048_576;
    try t.expect(end * c.stateBytesPerToken() >= c.stateReservedBytes(true, end));
    try t.expectEqual(4 * 3, c.stateBytesPerToken());
    try t.expectEqual(4, dsv41_bill.indexBytesPerToken(&c));
}

test "dsv41 billing: joined Cooler groups cover wide scratch across the verify boundary" {
    const t = std.testing;
    const c = try dsv41_config.parseText(dsv41_config.release_config);
    const seq = 4096;
    for (1..18) |r| {
        const wide = if (r > dsv41_config.narrow_rows) dsv41_wide_bytes.bytes(&c, r, seq) + bills_policy.BILL_MARGIN_BYTES else 0;
        try t.expectEqual(@max(c.forwardCap(r, seq), wide), c.joinedGroupsCap(&.{r}, &.{seq}));
    }
    const rows = [_]u64{ 18, 18 };
    const seqs = [_]u64{ seq, seq };
    for (1..3) |n| {
        const wide_cap = dsv41_wide_bytes.bytes(&c, n * 18, seq) + bills_policy.BILL_MARGIN_BYTES;
        const cap = c.joinedGroupsCap(rows[0..n], seqs[0..n]);
        try t.expect(cap >= wide_cap);
        try t.expectEqual(@max(dsv41_config.cap_fixed_bytes, wide_cap), cap);
    }
}

test "dsv41 #1345: 128 GB streamed 1.75bpw (271 slots/layer) keeps unaliased chunk 4096 instead of tail-aliasing 8192" {
    const t = std.testing;
    const settings_resolve = @import("../settings_resolve.zig");
    const status = @import("../status.zig");
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;

    const saved_total = status.shared().total_mem_override;
    const saved_min = settings_resolve.shared().launch.prefill_chunk_min;
    const saved_max = settings_resolve.shared().launch.prefill_chunk_max;
    const saved_ctx = bills_server_state.shared().server_config.max_context_size;
    defer {
        status.shared().total_mem_override = saved_total;
        settings_resolve.shared().launch.prefill_chunk_min = saved_min;
        settings_resolve.shared().launch.prefill_chunk_max = saved_max;
        bills_server_state.shared().server_config.max_context_size = saved_ctx;
    }
    status.shared().total_mem_override = 128 * GiB;
    settings_resolve.shared().launch.prefill_chunk_min = null;
    settings_resolve.shared().launch.prefill_chunk_max = null;
    bills_server_state.shared().server_config.max_context_size = 0;

    const c = try dsv41_config.parseText(dsv41_config.release_config);
    var cfg = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .num_hidden_layers = c.layers,
        .num_experts = c.experts,
        .num_experts_per_tok = c.top_k,
        .hidden_size = c.dim,
        .moe_intermediate_size = c.moe_inter,
        .max_position_embeddings = 1_048_576,
        .expert_layout = .trellis_k4,
        .expert_quant_codebook = .pair1,
        .expert_streaming = true,
        .expert_resident = false,
        .expert_cache_slots = 271,
        .expert_cache_bytes = 88_710_000_000,
        .expert_borrow_bytes = 44_355_000_000,
        .max_concurrent = 1,
    };
    cfg.setOwnConfig(c);

    // NAX M5 Max wide arena profile (~2.5 GiB at 4096, ~4.8 GiB at 8192).
    const NaxArena1345 = struct {
        fn at(_: *anyopaque, chunk: u32) anyerror!u64 {
            return switch (chunk) {
                512 => 800 * MiB,
                1024 => 1100 * MiB,
                2048 => 1600 * MiB,
                4096 => 2500 * MiB,
                8192 => 4800 * MiB,
                else => 9600 * MiB,
            };
        }
        var tok: u8 = 0;
        const iface: bills.ArenaAt = .{ .ctx = &tok, .at = at };
    };

    var bbuf: [256]u8 = undefined;
    const bounds = bills_ledger.prefillChunkBounds(&bbuf, &cfg).bounds;
    const kv = bills_policy.defaultKvBits(&cfg);
    const auto_window = bills_ledger.ledgerAutoWindow(&cfg);
    const req_8k_full = bills_ledger.ledgerTermsAt(&cfg, kv, 8192).?.at(auto_window);
    // 128 GB M5 Max (96 GiB SSD budget): ~1.0 GiB short of unaliased 8192 beside full auto_window,
    // while tail-aliased 8192 would have fit (the exact regression in #1345).
    const room_128g = (4800 * MiB + req_8k_full) -| (1000 * MiB);
    try t.expect(bills_ledger.tailAliasedMeasuredArenaBytes(&cfg, 4800 * MiB, 800 * MiB) + req_8k_full <= room_128g);

    const pick_128g = try bills_ledger.chooseLedgerPrefillChunkDetailed(&cfg, bounds, .{
        .room = room_128g,
        .mount_room = 20 * GiB,
        .arena = NaxArena1345.iface,
    });
    try t.expect(pick_128g.choice == .chunk);
    try t.expectEqual(@as(u32, 4096), pick_128g.choice.chunk);
    try t.expect(!pick_128g.tail_alias);

    // `fixStaticPrefillChunk` stamps `tail_alias_wide_arena = false` so `planBuild` mounts unaliased.
    const fixed = try bills.fixStaticPrefillChunk(&cfg, .{ .room = room_128g, .arena = NaxArena1345.iface });
    try t.expectEqual(@as(u32, 4096), fixed);
    try t.expect(!cfg.tail_alias_wide_arena);

    // Advisory hint matches 1.11.0 ("8192 would fit with ~268 slots/layer").
    const hint = (try bills_ledger.streamedWiderChunkHint(&cfg, bounds, 4096, .{
        .room = room_128g,
        .mount_room = 20 * GiB,
        .arena = NaxArena1345.iface,
    })).?;
    try t.expectEqual(@as(u32, 8192), hint.wider_chunk);
    try t.expect(hint.fits_slots < 271 and hint.fits_slots >= 265);

    // On a roomy host where unaliased 8192 fits cleanly, 8192 still wins UNALIASED (`tail_alias == false`).
    const room_roomy = 4800 * MiB + req_8k_full + 256 * MiB;
    const pick_roomy = try bills_ledger.chooseLedgerPrefillChunkDetailed(&cfg, bounds, .{
        .room = room_roomy,
        .mount_room = 20 * GiB,
        .arena = NaxArena1345.iface,
    });
    try t.expect(pick_roomy.choice == .chunk);
    try t.expectEqual(@as(u32, 8192), pick_roomy.choice.chunk);
    try t.expect(!pick_roomy.tail_alias);

    // `ledgerArenaFloorBytesForChunk` stays unaliased for chunks above `pref_cap` (8192 under default bounds),
    // and applies tail-aliasing credit only when explicit `--prefill-chunk-min 8192` lifts `pref_cap`.
    try t.expectEqual(bills_policy.warmChunkPeakBytes(&cfg, kv, 8192), bills_ledger.ledgerArenaFloorBytesForChunk(&cfg, 8192));

    // Explicit `--prefill-chunk-min 8192` on 128 GB still uses tail-aliasing to honor the user's request.
    settings_resolve.shared().launch.prefill_chunk_min = 8192;
    const bounds_min8k = bills_ledger.prefillChunkBounds(&bbuf, &cfg).bounds;
    try t.expectEqual(@as(u32, 8192), bills_ledger.streamedPreferredChunkCapFor(&cfg, bounds_min8k));
    try t.expect(bills_ledger.ledgerArenaFloorBytesForChunk(&cfg, 8192) < bills_policy.warmChunkPeakBytes(&cfg, kv, 8192));
    const fixed_min8k = try bills.fixStaticPrefillChunk(&cfg, .{ .room = room_128g, .arena = NaxArena1345.iface });
    try t.expectEqual(@as(u32, 8192), fixed_min8k);
    try t.expect(cfg.tail_alias_wide_arena);
}

test "dsv41 cross-unit seam: Tap, TapSink, fixSpec, Experts.Hook, and Stream.deinit enforce unit-ABI invariants" {
    const err_name = @import("../err_name.zig");
    const fwd_call = @import("dsv41_forward_call.zig");
    const types = @import("dsv41_types.zig");
    const dsv41_stream = @import("dsv41_stream.zig");
    const mlx = @import("../tensor.zig");
    const none: mlx.mlx_array = .{ .ctx = null };

    // 1. Tap and TapSink callbacks must return err_name.Result(void), never raw Zig error unions across .o units.
    inline for (.{ types.Tap, types.TapSink }) |T| {
        inline for (.{ "input", "routes", "expert_act" }) |fname| {
            const FnPtr = @FieldType(T, fname);
            const Ret = @typeInfo(@typeInfo(FnPtr).pointer.child).@"fn".return_type.?;
            try std.testing.expect(err_name.isResultType(Ret));
        }
    }

    // Behavioral round-trip: Tap.init -> Model.tapSink() -> callInput/callRoutes/callExpertAct marshals
    // both Known errors (OutOfMemory, StageTapOutOfOrder) and unknown errors (SyntheticUnmappedTapFault -> EngineFailed + err_name.last()).
    const ProbeTap = struct {
        mode: enum { ok, oom, mapped_tap, unmapped } = .ok,
        calls: usize = 0,
        fn input(raw: *anyopaque, _: usize, _: types.TapKind, _: mlx.mlx_array) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            return switch (self.mode) {
                .ok => {},
                .oom => error.OutOfMemory,
                .mapped_tap => error.StageTapOutOfOrder,
                .unmapped => error.SyntheticUnmappedTapFault,
            };
        }
        fn routes(raw: *anyopaque, _: usize, _: mlx.mlx_array, _: mlx.mlx_array) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            if (self.mode == .oom) return error.OutOfMemory;
        }
        fn expertAct(raw: *anyopaque, _: usize, _: mlx.mlx_array, _: mlx.mlx_array) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            return switch (self.mode) {
                .mapped_tap => error.StageTapOutOfOrder,
                .unmapped => error.SyntheticUnmappedTapFault,
                else => {},
            };
        }
    };
    var probe: ProbeTap = .{};
    var model: types.Model = undefined;
    model.tap = types.Tap.init(&probe, ProbeTap.input, ProbeTap.routes, ProbeTap.expertAct);
    const sink = model.tapSink().?;
    try sink.callInput(0, .attn_in, none);
    try sink.callRoutes(0, none, none);
    try sink.callExpertAct(0, none, none);
    try std.testing.expectEqual(@as(usize, 3), probe.calls);

    probe.mode = .oom;
    const expectError = @import("../test_expect.zig").expectError;
    try expectError(error.OutOfMemory, sink.callInput(0, .ffn_in, none));
    try expectError(error.OutOfMemory, sink.callRoutes(0, none, none));

    probe.mode = .mapped_tap;
    try expectError(error.StageTapOutOfOrder, sink.callInput(0, .dspark_in, none));
    try expectError(error.StageTapOutOfOrder, sink.callExpertAct(0, none, none));

    probe.mode = .unmapped;
    try expectError(error.EngineFailed, sink.callInput(0, .dspark_in, none));
    try std.testing.expectEqualStrings("SyntheticUnmappedTapFault", err_name.last());
    try expectError(error.EngineFailed, sink.callExpertAct(0, none, none));
    try std.testing.expectEqualStrings("SyntheticUnmappedTapFault", err_name.last());

    // 2. dsv41.o must route `fixSpec` through `dsv41_forward_call.Sigs` instead of invoking `hk.fix_spec` raw anyerror!void across units.
    try std.testing.expect(@hasDecl(fwd_call.Sigs, "fixSpec"));
    try std.testing.expect(@hasDecl(fwd_call, "fixSpec"));

    // 3. `Experts.Hook.all_resident` and `layer_resident` (invoked across dsv41.o <-> dsv41_forward.o) must use C calling convention.
    inline for (.{ "all_resident", "layer_resident" }) |fname| {
        const OptPtr = @FieldType(types.Experts.Hook, fname);
        const FnInfo = @typeInfo(@typeInfo(@typeInfo(OptPtr).optional.child).pointer.child).@"fn";
        try std.testing.expectEqual(std.builtin.CallingConvention.c, FnInfo.attrs.@"callconv");
    }

    // 4. Stream.deinit releases both `held` and `pinned` Prepared allocations without leaking.
    try std.testing.expect(@hasDecl(dsv41_stream.Stream, "deinit"));
    var st: dsv41_stream.Stream = .{
        .engine = undefined,
        .cfg = undefined,
        .act = .bfloat16,
        .held = .{ .allocator = std.testing.allocator, .remapped = try std.testing.allocator.alloc(u16, 4) },
        .pinned = .{ .layer = 0, .prepared = .{ .allocator = std.testing.allocator, .remapped = try std.testing.allocator.alloc(u16, 8) } },
    };
    st.deinit();
    try std.testing.expect(st.held == null);
    try std.testing.expect(st.pinned == null);
}

test "dsv41 bill: BurstEdit wide slack bills 64 rows only on resident single-node NAX GPU and adds zero bytes on streamed/TP/non-NAX" {
    const t = std.testing;
    const device = @import("sushi_device");
    var streamed_cfg: model_mod.ModelConfig = .{
        .model_type = "deepseek_v41",
        .expert_streaming = true,
        .expert_resident = false,
        .stream_mtp_head = true,
        .max_concurrent = 1,
    };
    streamed_cfg.setOwnConfig(try dsv41_config.releaseStqForTest());

    var resident_cfg = streamed_cfg;
    resident_cfg.expert_resident = true;

    var tp_cfg = resident_cfg;
    tp_cfg.tp = .{ .rank = 0, .size = 2 };

    // Non-NAX (SIMD): resident, streamed, and TP all stay at ring_slack = 16 (zero extra bytes).
    {
        const simd = device.withProfile(device.simdOnly());
        defer simd.end();
        try t.expectEqual(dsv41_config.ring_slack, dsv41_bill.verifySlackForConfig(&resident_cfg));
        try t.expectEqual(dsv41_config.ring_slack, dsv41_bill.verifySlackForConfig(&streamed_cfg));
        try t.expectEqual(dsv41_config.ring_slack, dsv41_bill.verifySlackForConfig(&tp_cfg));
    }

    // NAX (G17): resident single-node widens to 64 rows and bills >= non-NAX; streamed and TP stay at 16 with zero overhead.
    {
        const nax = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
        defer nax.end();
        try t.expectEqual(dsv41_config.max_verify_slack, dsv41_bill.verifySlackForConfig(&resident_cfg));
        try t.expectEqual(dsv41_config.ring_slack, dsv41_bill.verifySlackForConfig(&streamed_cfg));
        try t.expectEqual(dsv41_config.ring_slack, dsv41_bill.verifySlackForConfig(&tp_cfg));

        const res_req = dsv41_bill.requestBill(&resident_cfg, 4096, 1024, 0, 2048, .{}).?;
        const tp_req = dsv41_bill.requestBill(&tp_cfg, 4096, 1024, 0, 2048, .{}).?;
        const res_abl = dsv41_bill.ablationWorkspace(&resident_cfg, 4096, 1024);
        const tp_abl = dsv41_bill.ablationWorkspace(&tp_cfg, 4096, 1024);
        const res_terms = dsv41_bill.ledgerTerms(&resident_cfg, 8, 2048).?;
        const tp_terms = dsv41_bill.ledgerTerms(&tp_cfg, 8, 2048).?;
        try t.expect(res_req > tp_req);
        try t.expect(res_abl >= tp_abl);
        try t.expect(res_terms.fixed > tp_terms.fixed);
        try t.expect(res_terms.points > tp_terms.points);

        // With verify slack off (`--no-mtp` on a non-width-exact config where lookup_spec is off),
        // resident single-node NAX does NOT over-bill 64-row BurstEdit verify peak.
        var no_slack_res = resident_cfg;
        no_slack_res.stream_mtp_head = false;
        no_slack_res.setOwnConfig(try dsv41_config.parseText(dsv41_config.release_config));
        var no_slack_tp = no_slack_res;
        no_slack_tp.tp = .{ .rank = 0, .size = 2 };
        try t.expectEqual(
            dsv41_bill.requestBill(&no_slack_tp, 4096, 1024, 0, 2048, .{}).?,
            dsv41_bill.requestBill(&no_slack_res, 4096, 1024, 0, 2048, .{}).?,
        );
    }
}

test "dsv41 wide bytes: Class.s routed INT8 gate follows rows and tile order in fusedChain and combinedChain" {
    const t = std.testing;
    const sushi_trellis = @import("sushi_trellis");
    const device = sushi_trellis.device;
    const m5_max = device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false);
    const m5_ultra = device.Profile.from("applegpu_g17d", .{ .major = 26, .minor = 4 }, false);
    const was_pf = sushi_trellis.kernels.int8PrefillForcePtr().*;
    defer sushi_trellis.kernels.int8PrefillForcePtr().* = was_pf;
    const was_moe = sushi_trellis.kernels.int8MoeForcePtr().*;
    defer sushi_trellis.kernels.int8MoeForcePtr().* = was_moe;
    sushi_trellis.kernels.int8PrefillForcePtr().* = true;
    sushi_trellis.kernels.int8MoeForcePtr().* = null;

    var base = try dsv41_config.releaseStqForTest();
    base.spill_pools = false;
    const p_fused = base.rate_groups;
    const p_comb = dsv41_wide_bytes.direct_planes + 1;
    const Exp = struct { L: u64, fused_f16: u64, fused_i8: u64, comb_f16: u64, comb_i8: u64 };
    const exps = [_]Exp{
        .{ .L = 1024, .fused_f16 = 355_680_256, .fused_i8 = 346_259_456, .comb_f16 = 254_525_440, .comb_i8 = 193_576_960 },
        .{ .L = 2047, .fused_f16 = 711_229_440, .fused_i8 = 692_371_456, .comb_f16 = 508_887_040, .comb_i8 = 386_990_080 },
        .{ .L = 2048, .fused_f16 = 711_229_440, .fused_i8 = 692_371_456, .comb_f16 = 508_887_040, .comb_i8 = 386_990_080 },
        .{ .L = 2049, .fused_f16 = 737_525_760, .fused_i8 = 716_570_624, .comb_f16 = 530_464_768, .comb_i8 = 404_504_576 },
        .{ .L = 4096, .fused_f16 = 1_422_442_496, .fused_i8 = 1_384_710_144, .comb_f16 = 1_017_724_928, .comb_i8 = 773_931_008 },
    };
    {
        const scope = device.withProfile(m5_max);
        defer scope.end();
        for (exps) |e| {
            const pack_i8 = e.L * base.top_k >= 32 * @as(u64, base.experts);
            // Forced arms: exact bytes, and both functions see the routed storage change (not masked by shared peak).
            base.expert_tile_order = .pair_major;
            sushi_trellis.kernels.int8MoeForcePtr().* = false;
            try t.expectEqual(e.fused_f16, dsv41_wide_bytes.fusedChain(&base, e.L, p_fused));
            try t.expectEqual(e.comb_f16, dsv41_wide_bytes.combinedChain(&base, e.L, p_comb));
            sushi_trellis.kernels.int8MoeForcePtr().* = true;
            try t.expectEqual(e.fused_i8, dsv41_wide_bytes.fusedChain(&base, e.L, p_fused));
            try t.expectEqual(e.comb_i8, dsv41_wide_bytes.combinedChain(&base, e.L, p_comb));
            // Pair-major Class.s default stays F16/bf16 at every width.
            sushi_trellis.kernels.int8MoeForcePtr().* = null;
            try t.expectEqual(e.fused_f16, dsv41_wide_bytes.fusedChain(&base, e.L, p_fused));
            try t.expectEqual(e.comb_f16, dsv41_wide_bytes.combinedChain(&base, e.L, p_comb));
            // Pack-order Class.s default switches at 32*E (rows 2048 for E=384, k=6).
            base.expert_tile_order = .pack;
            const want_fused = if (pack_i8) e.fused_i8 else e.fused_f16;
            const want_comb = if (pack_i8) e.comb_i8 else e.comb_f16;
            try t.expectEqual(want_fused, dsv41_wide_bytes.fusedChain(&base, e.L, p_fused));
            try t.expectEqual(want_comb, dsv41_wide_bytes.combinedChain(&base, e.L, p_comb));
            // Explicit force/disable overrides.
            sushi_trellis.kernels.int8MoeForcePtr().* = true;
            try t.expectEqual(e.fused_i8, dsv41_wide_bytes.fusedChain(&base, e.L, p_fused));
            try t.expectEqual(e.comb_i8, dsv41_wide_bytes.combinedChain(&base, e.L, p_comb));
            sushi_trellis.kernels.int8MoeForcePtr().* = false;
            try t.expectEqual(e.fused_f16, dsv41_wide_bytes.fusedChain(&base, e.L, p_fused));
            try t.expectEqual(e.comb_f16, dsv41_wide_bytes.combinedChain(&base, e.L, p_comb));
            sushi_trellis.kernels.int8MoeForcePtr().* = null;
        }
    }
    // Non-Class.s keeps INT8 on both layouts at every width.
    {
        const scope = device.withProfile(m5_ultra);
        defer scope.end();
        base.expert_tile_order = .pair_major;
        for (exps) |e| {
            try t.expectEqual(e.fused_i8, dsv41_wide_bytes.fusedChain(&base, e.L, p_fused));
            try t.expectEqual(e.comb_i8, dsv41_wide_bytes.combinedChain(&base, e.L, p_comb));
        }
        base.expert_tile_order = .pack;
        for (exps) |e| {
            try t.expectEqual(e.fused_i8, dsv41_wide_bytes.fusedChain(&base, e.L, p_fused));
            try t.expectEqual(e.comb_i8, dsv41_wide_bytes.combinedChain(&base, e.L, p_comb));
        }
    }
}

test "dsv41 wide bytes: adoptLayout carries the pack tile order into the internal config" {
    const t = std.testing;
    const arch_config = @import("../arch/config.zig");
    var m = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .expert_streaming = true,
        .expert_layout = .trellis_k4,
        .expert_tile_order = .pair_major,
    };
    var own = try dsv41_config.releaseStqForTest();
    own.expert_tile_order = .pack;
    m.setOwnConfig(own);
    arch_config.adoptLayout(&m);
    try t.expectEqual(@import("sushi_trellis").format.TileOrder.pair_major, dsv41_config.ofPtr(&m).?.expert_tile_order);
    m.expert_tile_order = .pack;
    arch_config.adoptLayout(&m);
    try t.expectEqual(@import("sushi_trellis").format.TileOrder.pack, dsv41_config.ofPtr(&m).?.expert_tile_order);
}

test "dsv41 bill: Class.s pack-order requestBill and chunkCap stay monotonic across 2047->2048 and avoid mid-prefill borrow refusal" {
    const t = std.testing;
    const sushi_trellis = @import("sushi_trellis");
    const device = sushi_trellis.device;
    const m5_max = device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false);
    const scope = device.withProfile(m5_max);
    defer scope.end();
    const was_pf = sushi_trellis.kernels.int8PrefillForcePtr().*;
    defer sushi_trellis.kernels.int8PrefillForcePtr().* = was_pf;
    const was_moe = sushi_trellis.kernels.int8MoeForcePtr().*;
    defer sushi_trellis.kernels.int8MoeForcePtr().* = was_moe;
    sushi_trellis.kernels.int8PrefillForcePtr().* = true;
    sushi_trellis.kernels.int8MoeForcePtr().* = null;

    var cfg = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .expert_streaming = true,
        .stream_mtp_head = true,
        .expert_layout = .trellis_k4,
        .expert_tile_order = .pack,
    };
    var own = try dsv41_config.releaseStqForTest();
    own.expert_tile_order = .pack;
    own.spill_pools = true;
    cfg.setOwnConfig(own);
    cfg.serve_defaults = dsv41_config.Config.serveDefaults(model_mod.ServeDefaults);
    cfg.max_position_embeddings = 1_048_576;
    cfg.pinned_context = 1_000_000;
    cfg.expert_borrow_bytes = 0;

    const c = dsv41_config.ofPtr(&cfg).?;
    // Per-forward cap dips at 2047 (F16) -> 2048 (INT8), while requestBill and chunkCap remain monotonic
    // so seq=2048 (loop_end=2047) and seq=4096 (2048 + 2047) never under-bill their trailing F16 chunk.
    try t.expect(c.forwardCap(2047, 4096) > c.forwardCap(2048, 4096));
    try t.expect(c.chunkCap(2048, 4096) >= c.forwardCap(2047, 4096));
    const bill_2047 = bills_ledger.prefillNeededAtChunk(&cfg, 2047, 16, 16, 2048, .{});
    const bill_2048 = bills_ledger.prefillNeededAtChunk(&cfg, 2048, 16, 16, 2048, .{});
    try t.expect(bill_2048 >= bill_2047);
    const tr_2047 = bills_policy.prefillTransientReserve(&cfg, 16, 2047);
    const tr_2048 = bills_policy.prefillTransientReserve(&cfg, 16, 2048);
    try t.expect(tr_2048 >= tr_2047);

    // Direct `dsv41_config.parseText` carries `expert_quant.tile_order` without requiring `adoptLayout`.
    const pm_json = std.mem.replaceOwned(
        u8,
        t.allocator,
        dsv41_config.stq_tiny_config,
        "\"codebook_digest\": \"c089b4eb\"}",
        "\"codebook_digest\": \"c089b4eb\", \"tile_order\": \"pair_major\"}",
    ) catch unreachable;
    defer t.allocator.free(pm_json);
    try t.expectEqual(@import("sushi_trellis").format.TileOrder.pack, (try dsv41_config.parseText(dsv41_config.stq_tiny_config)).expert_tile_order);
    try t.expectEqual(@import("sushi_trellis").format.TileOrder.pair_major, (try dsv41_config.parseText(pm_json)).expert_tile_order);

    // Admission at the exact bill boundary for seq=2048 (loop_end=2047) and seq=4096 (chunks 2048+2047) must not refuse mid-prefill.
    const free = cfg.expertPoolBytes();
    for ([_]u64{ 2048, 2500, 4096 }) |seq| {
        const need = bills_ledger.prefillNeededAtChunk(&cfg, seq, 16, 16, 2048, .{});
        const avail = borrowAvailBoundary(&cfg, free, need, 256 << 20, 16 << 30);
        try t.expect(borrowRefusal(&cfg, seq, avail, 0, 16, 0) == null);
    }
}

test "dsv41 arch: ExpertBiasSpec contract, sealed token, unified scale, and trellis_k4 routerScoreKind" {
    const t = std.testing;
    const arch = @import("arch.zig");
    const contract = @import("../expert_bias/contract.zig");
    const preset = @import("../expert_bias/preset.zig");

    comptime contract.verifyBound(arch.ExpertBiasSpec, arch.expert_bias_token);
    try t.expect(arch.expert_bias_token.isValid());
    try t.expectEqualStrings("dsv41", arch.expert_bias_token.arch);
    try t.expectEqual(preset.CacheBiasScale.unified, arch.cache_bias_scale);
    try t.expectEqual(preset.CacheBiasScale.unified, arch.expert_bias_token.preset_scale);

    var cfg_stq = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_layout = .trellis_k4 };
    try t.expectEqual(contract.RouterScoreKind.positive_score_with_bias, arch.ExpertBiasSpec.routerScoreKind(&cfg_stq).?);

    var cfg_mxfp4 = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_layout = .mxfp4_w123 };
    try t.expectEqual(@as(?contract.RouterScoreKind, null), arch.ExpertBiasSpec.routerScoreKind(&cfg_mxfp4));
}

test "dsv41: tpActiveForConfig, verifySlackForConfig, and scopeKey match --tp 2 under MLX_WORLD_SIZE=2" {
    const t = std.testing;
    const device = @import("sushi_device");
    const dsv41_pipelines = @import("dsv41_pipelines.zig");
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };

    const keys = [_][*:0]const u8{ "MLX_WORLD_SIZE", "MLX_RANK", "WORLD_SIZE", "RANK", "SLURM_NTASKS", "SLURM_PROCID", "MLX_IBV_DEVICES", "JACCL_IBV_DEVICES" };
    var saved: [keys.len]?[:0]u8 = @splat(null);
    defer for (keys, saved) |k, s| {
        if (s) |v| {
            _ = env.setenv(k, v, 1);
            t.allocator.free(v);
        } else {
            _ = env.unsetenv(k);
        }
    };
    for (keys, 0..) |k, i| {
        if (std.c.getenv(k)) |v| saved[i] = try t.allocator.dupeSentinel(u8, std.mem.span(v), 0);
        _ = env.unsetenv(k);
    }

    var cfg = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .expert_resident = true,
        .expert_streaming = false,
        .max_position_embeddings = 1_048_576,
        .max_concurrent = 1,
    };
    cfg.setOwnConfig(try dsv41_config.releaseStqForTest());
    cfg.stream_mtp_head = true;

    const nax = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
    defer nax.end();

    // Single-node baseline with loop-depth 3 early-exit active.
    var loop_single = cfg;
    loop_single.loop.active = true;
    loop_single.loop.depth = 3;
    loop_single.loop.exit_cos = 0.99;
    try t.expect(!dsv41_bill.tpActiveForConfig(&loop_single));
    const single_loop_key = dsv41_pipelines.scopeKey(&loop_single);

    // Enable TP2 purely via MLX_WORLD_SIZE/MLX_RANK env vars.
    _ = env.setenv("MLX_WORLD_SIZE", "2", 1);
    _ = env.setenv("MLX_RANK", "0", 1);

    const plan = (try cfg.tpSlicePlan()).?;
    try t.expectEqual(@as(u32, 2), plan.size);
    try t.expect(dsv41_bill.tpActiveForConfig(&cfg));

    var cli_tp_cfg = cfg;
    cli_tp_cfg.tp = .{ .rank = 0, .size = 2 };
    try t.expect(dsv41_bill.tpActiveForConfig(&cli_tp_cfg));
    try t.expectEqual(dsv41_config.ring_slack, dsv41_bill.verifySlackForConfig(&cli_tp_cfg));
    try t.expectEqual(dsv41_config.ring_slack, dsv41_bill.verifySlackForConfig(&cfg));
    try t.expectEqualStrings(&dsv41_pipelines.scopeKey(&cli_tp_cfg), &dsv41_pipelines.scopeKey(&cfg));

    // Loop-depth 3 early-exit scopeKey parity under both --tp 2 and MLX_WORLD_SIZE=2.
    var loop_env_tp = loop_single;
    var loop_cli_tp = loop_single;
    loop_cli_tp.tp = .{ .rank = 0, .size = 2 };
    const env_loop_key = dsv41_pipelines.scopeKey(&loop_env_tp);
    const cli_loop_key = dsv41_pipelines.scopeKey(&loop_cli_tp);
    try t.expectEqualStrings(&cli_loop_key, &env_loop_key);
    try t.expect(!std.mem.eql(u8, &single_loop_key, &env_loop_key));
}

test "dsv41 retention clears idle workspace and preserves continuation metadata without a device" {
    const store = @import("dsv41_store.zig");
    const cfg = @import("dsv41_config.zig");
    const t = std.testing;
    var st: store.State = .{ .gpa = t.allocator, .layers = &.{}, .n = 35, .id = 7 };
    defer st.deinit();
    const pts = try t.allocator.create(store.Points);
    // Intentionally leave pts.gpa == null to verify compactForPark falls back to st.gpa without leaking extra_rings.
    pts.* = .{ .cap = 2, .gpa = null };
    st.points = pts;
    for (pts.slots[0..pts.cap]) |*slot| {
        slot.extra_rings = try t.allocator.alloc([3]?store.A, 1);
        slot.extra_rings[0] = @splat(null);
    }
    st.spec_undo.win.cap = 128;
    st.verify_extra_rings = try t.allocator.alloc(store.Ring, 1);
    st.verify_extra_rings[0] = st.spec_undo.win;
    st.compactForPark();
    try t.expectEqual(35, st.n);
    try t.expectEqual(7, st.id);
    try t.expectEqual(0, st.spec_undo.win.cap);
    try t.expectEqual(0, st.verify_extra_rings.len);
    try t.expect(st.points == pts);
    for (pts.slots[0..pts.cap]) |slot| try t.expectEqual(0, slot.extra_rings.len);

    // hasFixedOwners / needsReserve detect compacted slots, missing spec_undo, and undersized row stores.
    var c: cfg.Config = .{ .layers = 1, .window = 8, .head_dim = 4, .kv_sources = 1, .index_sources = 1 };
    c.ratios[0] = 2;
    const layers = try t.allocator.alloc(store.LState, 1);
    defer t.allocator.free(layers);
    var sentinel: u8 = 0;
    const dummy: store.A = .{ .ctx = @ptrCast(&sentinel) };
    layers[0] = .{
        .win = .{ .buf = .none, .cap = 8, .width = 4, .dt = .bfloat16 },
        .comp = .{ .width = 4, .dtype = .bfloat16, .cap = 64, .used = 10 },
        .idx_k = .{ .width = 4, .dtype = .bfloat16, .cap = 64, .used = 10 },
        .pend_kv_buf = dummy,
        .pend_gate_buf = dummy,
    };
    var st2: store.State = .{ .gpa = t.allocator, .layers = layers, .reach = 100, .n = 20 };
    try t.expect(!st2.hasFixedOwners(&c, false, false));
    try t.expect(st2.needsReserve(&c, false, false, 21));
    var pts2: store.Points = .{ .cap = 1 };
    st2.points = &pts2;
    st2.spec_undo.win.cap = 8;
    st2.spec_undo.pend_kv_buf = dummy;
    st2.spec_undo.pend_gate_buf = dummy;
    // Point slot still compacted (null) -> must require reserve even when need <= reach.
    try t.expect(!st2.hasFixedOwners(&c, false, false));
    try t.expect(st2.needsReserve(&c, false, false, 21));
    pts2.slots[0].layers[0] = .{ dummy, dummy, dummy };
    try t.expect(st2.hasFixedOwners(&c, false, false));
    try t.expect(!st2.needsReserve(&c, false, false, 21));
    // Verify slack requires verify_pend_* and verify_kv_buf/verify_gate_buf.
    try t.expect(!st2.hasFixedOwners(&c, false, true));
    // Undersized row store triggers needsReserve even when need <= reach.
    layers[0].comp.?.cap = 5;
    try t.expect(st2.needsReserve(&c, false, false, 21));
    // Offloaded state skips comp.cap check and checks idx_k.cap only.
    var dummy_rt: @import("dsv41_offload.zig").Runtime = undefined;
    st2.offload_rt = &dummy_rt;
    try t.expect(!st2.needsReserve(&c, false, false, 21));
    layers[0].idx_k.?.cap = 5;
    try t.expect(st2.needsReserve(&c, false, false, 21));
    st2.points = null;
    st2.layers = &.{};

    // Rows.trim computes plane widths directly from width/dtype/pack even when buf.capacity_bytes == 0.
    var rows: store.Rows = .{ .width = 16, .dtype = .float32, .cap = 96, .used = 65, .goal = 96 };
    try rows.trim(.{});
    try t.expectEqual(96, rows.cap);
    try t.expectEqual(0, rows.goal);
    rows.used = 96;
    try rows.trim(.{});
    try t.expectEqual(96, rows.cap);
    rows.used = 0;
    try rows.trim(.{});
    try t.expectEqual(0, rows.cap);
}

test "dsv41 token bounds: validateTokenId* and extendSpan/beginSegment reject OOB token IDs" {
    const t = std.testing;
    const expectError = @import("../test_expect.zig").expectError;
    const types = @import("dsv41_types.zig");
    const vocab: usize = 16;

    try t.expectEqual(@as(i32, 0), try types.validateTokenId(0, vocab));
    try t.expectEqual(@as(i32, 15), try types.validateTokenId(15, vocab));
    try expectError(error.Dsv41TokenOutOfRange, types.validateTokenId(16, vocab));
    try expectError(error.Dsv41TokenOutOfRange, types.validateTokenId(0x8000_0000, vocab));
    try expectError(error.Dsv41TokenOutOfRange, types.validateTokenId(std.math.maxInt(u32), vocab));
    try expectError(error.Dsv41TokenOutOfRange, types.validateTokenId(0, 0));

    try types.validateTokenIds(&.{}, 0);
    try types.validateTokenIds(&.{ 0, 7, 15 }, vocab);
    try expectError(error.Dsv41TokenOutOfRange, types.validateTokenIds(&.{ 0, 16 }, vocab));
    try expectError(error.Dsv41TokenOutOfRange, types.validateTokenIds(&.{0x8000_0000}, vocab));

    // Even if vocab exceeds i32::MAX, u32 -> i32 cast must never wrap negative.
    const huge_vocab: usize = @as(usize, std.math.maxInt(i32)) + 10;
    try t.expectEqual(std.math.maxInt(i32), try types.validateTokenId(std.math.maxInt(i32), huge_vocab));
    try expectError(error.Dsv41TokenOutOfRange, types.validateTokenId(@as(u32, std.math.maxInt(i32)) + 1, huge_vocab));

    var out: [3]i32 = undefined;
    try types.validateTokenIdsToI32(&.{ 1, 5, 15 }, &out, vocab);
    try t.expectEqualSlices(i32, &.{ 1, 5, 15 }, &out);
    try expectError(error.Dsv41TokenOutOfRange, types.validateTokenIdsToI32(&.{ 1, 16, 2 }, &out, vocab));

    try types.validateTokenIdsI32(&.{ 0, 15 }, vocab);
    try expectError(error.Dsv41TokenOutOfRange, types.validateTokenIdsI32(&.{-1}, vocab));
    try expectError(error.Dsv41TokenOutOfRange, types.validateTokenIdsI32(&.{std.math.minInt(i32)}, vocab));
    try expectError(error.Dsv41TokenOutOfRange, types.validateTokenIdsI32(&.{16}, vocab));

    var m = stateModel(t.allocator);
    m.cfg.vocab = 16;
    var st = try dsv41_model.newState(&m);
    defer st.deinit();
    try expectError(error.Dsv41TokenOutOfRange, dsv41_model.beginSegment(&m, &st, &.{ 0, 16 }, 0, 16, null, false));
    try expectError(error.Dsv41TokenOutOfRange, dsv41_model.beginSegment(&m, &st, &.{0x8000_0000}, 0, 16, null, false));
    try t.expectEqual(@as(usize, 0), st.hist.items.len);
    try expectError(error.Dsv41TokenOutOfRange, dsv41_model.extendSpan(&m, &.{16}, .last, 16));
    try expectError(error.Dsv41TokenOutOfRange, dsv41_model.extendSpan(&m, &.{std.math.maxInt(u32)}, .last, 16));
}
