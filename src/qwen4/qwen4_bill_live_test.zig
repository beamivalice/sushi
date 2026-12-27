//! Flash-Next bills against live memory: the request chunk chooser, SSD-first and the reservation clamp.
const bills = @import("../billing/root.zig");
const bills_policy = @import("../billing/policy.zig");
const bills_ledger = @import("../billing/ledger_plan.zig");
const bills_machine = @import("../billing/machine.zig");
const bills_refusal = @import("../billing/refusal.zig");
const fixtures = @import("../billing/fixtures_test.zig");
const launch_state = @import("../runtime_state.zig");
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_load_settings = @import("../model_load/settings.zig");
const model_load_streaming = @import("../model_load/streaming.zig");
const streaming_budget = @import("../billing/budget.zig");
const http_conn = @import("../http_conn.zig");
const prefix_cache_mod = @import("../prefix_cache_client.zig");
const qwen4_qsa_select = @import("qwen4_qsa_select.zig");
const settings_resolve = @import("../settings_resolve.zig");
const slot_admission = @import("../slot_admission.zig");
const std = @import("std");
const sushi_trellis = @import("sushi_trellis");
const trunk = @import("../trunk.zig");
const request_policy = @import("../request_policy.zig");
const clampMaxTokens = request_policy.clampMaxTokens;
const request_admission = @import("../request_admission.zig");
const prefillRequestTerms = bills.prefillRequestTerms;
const qsaScoreFusedOffGuard = @import("qwen4_bill_test.zig").qsaScoreFusedOffGuard;
const qsaWholeRebuildGuard = @import("qwen4_bill_test.zig").qsaWholeRebuildGuard;
const qwen4ExpOomConfig = fixtures.qwen4ExpOomConfig;
const coolerFlashNext = @import("qwen4_bill_test.zig").coolerFlashNext;
const nextSplitPrompt = @import("qwen4_bill_test.zig").nextSplitPrompt;

test "chooseRequestPrefillChunk: an ordinary prompt buys the wide chunk a 1M session cannot" {
    // `--ctx-size 1048576` with no chunk or cache flags must still prefill ordinary prompts at
    // the wide chunk; load-time sizing reserved for the whole session (rung 1024 for the boot).
    const t = std.testing;
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const MiB: u64 = 1 << 20;
    const available: u64 = 28_909 * MiB;
    const pin = cfg.pinned_prefill_chunk;

    try t.expectEqual(@as(u32, 4096), bills_ledger.chooseRequestPrefillChunk(&cfg, 4096, 2048, kv_bits, available, pin, .{}));
    try t.expectEqual(@as(u32, 4096), bills_ledger.chooseRequestPrefillChunk(&cfg, 300_000, 2048, kv_bits, available, pin, .{}));
    try t.expectEqual(@as(u32, 4096), bills_ledger.chooseRequestPrefillChunk(&cfg, 384_000, 2048, kv_bits, available, pin, .{}));
    try t.expect(4096 > pin);

    // The full 1M context fits at 4096 on this box under the one-copy history bill.
    const full = bills_ledger.chooseRequestPrefillChunk(&cfg, 1_048_576, 2048, kv_bits, available, pin, .{});
    try t.expectEqual(@as(u32, 4096), full);
    try t.expect(bills_ledger.prefillNeededAtChunk(&cfg, 1_048_576, 2048, kv_bits, 2048, .{}) <= available);
    try t.expect(bills_ledger.prefillNeededAtChunk(&cfg, 1_048_576, 2048, kv_bits, 4096, .{}) <= available);

    // A shorter prompt can afford at least as wide a forward.
    var prev: u32 = 0;
    var i: usize = 0;
    const seqs = [_]u64{ 1_048_576, 384_000, 300_000, 60_000, 4096 };
    while (i < seqs.len) : (i += 1) {
        const w = bills_ledger.chooseRequestPrefillChunk(&cfg, seqs[i], 2048, kv_bits, available, pin, .{});
        try t.expect(w >= prev);
        prev = w;
    }
}

test "chooseRequestPrefillChunk: WIDEST that fits, at the boundary" {
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // "Widest that fits": priced at the exact bill of a width that width comes out; one byte
    // under, a strictly narrower one (except at the floor). Walks the config's own ladder.
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const seq: u64 = 300_000;
    const pin = cfg.pinned_prefill_chunk;
    const floor_width: u32 = bills_ledger.widthForRung(&cfg, seq, bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1]);

    var prev_width: u32 = 0;
    var distinct: usize = 0;
    for (bills_policy.PREFILL_CHUNK_LADDER) |rung| {
        if (rung > bills_ledger.ladderTop(&cfg)) continue; // above the arch's start width
        const width = bills_ledger.widthForRung(&cfg, seq, rung);
        if (width == prev_width) continue; // a rung this arch narrows onto a width already walked
        prev_width = width;
        distinct += 1;
        const bill = bills_ledger.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, width, .{});
        // A rung the long-context gate widened is taken only past its margin.
        const needed = if (width > bills_ledger.rungWidth(&cfg, seq, rung, false))
            bill * (100 + bills_policy.PREFILL_WIDE_RUNG_MARGIN_PCT) / 100
        else
            bill;
        try t.expectEqual(width, bills_ledger.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, needed, pin, .{}));
        const under = bills_ledger.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, needed - 1, pin, .{});
        if (width == floor_width) {
            try t.expectEqual(floor_width, under);
        } else {
            try t.expect(under < width);
        }
    }
    try t.expect(distinct >= 4);

    // Nothing fits: the ladder floor, never 0 and never the load-time pin.
    try t.expectEqual(floor_width, bills_ledger.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, 0, pin, .{}));
}

test "chooseRequestPrefillChunk: the rung the gate widened clears its bill by the estimator's margin" {
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const seq: u64 = 300_000;
    const pin = cfg.pinned_prefill_chunk;

    const wide_bill = bills_ledger.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, 8192, .{});
    const narrow_bill = bills_ledger.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, 4096, .{});
    try t.expect(wide_bill > narrow_bill);
    // 8192 is a width only the gate offers: ungated, this rung forwards at 4096.
    try t.expectEqual(@as(u32, 8192), bills_ledger.widthForRung(&cfg, seq, 8192));
    try t.expectEqual(@as(u64, 4096), bills_ledger.rungWidth(&cfg, seq, 8192, false));

    // Only a given `--prefill-chunk-max 8192` offers the rung past the 4096 start width.
    const with_margin = wide_bill * (100 + bills_policy.PREFILL_WIDE_RUNG_MARGIN_PCT) / 100;
    try t.expectEqual(@as(u32, 4096), bills_ledger.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, with_margin, pin, .{}));
    const sr = @import("../settings_resolve.zig");
    const saved = sr.shared().launch;
    defer sr.shared().launch = saved;
    sr.shared().launch = .{ .prefill_chunk_max = 8192 };
    try t.expectEqual(@as(u32, 4096), bills_ledger.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, wide_bill, pin, .{}));
    try t.expectEqual(@as(u32, 4096), bills_ledger.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, with_margin - 1, pin, .{}));
    try t.expectEqual(@as(u32, 8192), bills_ledger.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, with_margin, pin, .{}));
    // The rungs the gate did not widen are still taken at their plain bill.
    try t.expectEqual(@as(u32, 4096), bills_ledger.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, narrow_bill, pin, .{}));
}

test "prefillNeededAtChunk: the deployed pack's 8192 step is at least the measured peak step" {
    // The measured 4096 -> 8192 step belongs to the deployed NAX plan.
    const nax = sushi_trellis.device.forceMatrix(true);
    defer nax.end();
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    const t = std.testing;
    const cfg = fixtures.qwen4DeployedTestConfig();
    const kv_bits: u64 = 8;

    for ([_]u64{ 300_000, 326_351 }) |seq| {
        for ([_]bool{ false, true }) |mtp_on| {
            const narrow = bills_ledger.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, 4096, .{ .mtp_on = mtp_on });
            const wide = bills_ledger.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, 8192, .{ .mtp_on = mtp_on });
            // Cooler's exact 4096 -> 8192 chunk step (without legacy MLX's 1.25x lazy-graph net) is ~3.14 GB.
            try t.expect(wide - narrow >= 3_000_000_000);
        }
    }
}

test "chooseRequestPrefillChunk: the explicit flag caps it, the gate outranks it" {
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const roomy: u64 = 200 * (@as(u64, 1) << 30);
    const pin = cfg.pinned_prefill_chunk;

    // `--prefill-chunk-max` sets the ladder's top: never wider however roomy, the floor when nothing fits.
    const sr = @import("../settings_resolve.zig");
    const saved = sr.shared().launch;
    defer sr.shared().launch = saved;
    try t.expectEqual(@as(u32, 4096), bills_ledger.chooseRequestPrefillChunk(&cfg, 300_000, 2048, kv_bits, roomy, pin, .{}));
    sr.shared().launch = .{ .prefill_chunk_max = 8192 };
    try t.expectEqual(@as(u32, 8192), bills_ledger.chooseRequestPrefillChunk(&cfg, 300_000, 2048, kv_bits, roomy, pin, .{}));
    sr.shared().launch = .{ .prefill_chunk_max = 4096 };
    try t.expectEqual(@as(u32, 4096), bills_ledger.chooseRequestPrefillChunk(&cfg, 300_000, 2048, kv_bits, roomy, pin, .{}));
    // A given min is the floor a prompt that fits nothing runs at.
    sr.shared().launch = .{ .prefill_chunk_max = 4096, .prefill_chunk_min = 2048 };
    try t.expectEqual(@as(u32, 2048), bills_ledger.chooseRequestPrefillChunk(&cfg, 300_000, 2048, kv_bits, 0, pin, .{}));
    sr.shared().launch = .{};

    // Kill switch: the load-time pin for every request.
    bills_ledger.shared().per_request_chunk_override = false;
    defer bills_ledger.shared().per_request_chunk_override = null;
    try t.expectEqual(pin, bills_ledger.chooseRequestPrefillChunk(&cfg, 300_000, 2048, kv_bits, roomy, pin, .{}));
    bills_ledger.shared().per_request_chunk_override = null;

    // Another arch keeps the load-time pin exactly.
    var other = fixtures.qwen4RequestTestConfig();
    other.model_type = "not_a_served_arch";
    sr.shared().launch = .{};
    try t.expect(!other.perRequestPrefillChunk());
    try t.expectEqual(pin, bills_ledger.chooseRequestPrefillChunk(&other, 300_000, 2048, kv_bits, roomy, pin, .{}));
    try t.expect(cfg.perRequestPrefillChunk());
}

test "admission tries the ladder DOWN before refusing: a prompt that fits only at 512" {
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // The probe used to price the load-time pin while the scheduler chose a per-request width,
    // so a prompt that fit only at the floor was refused for a forward that never ran.
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const seq: u64 = 384_000;
    const pin = cfg.pinned_prefill_chunk;
    const floor_width = bills_ledger.widthForRung(&cfg, seq, bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1]);
    const pin_width = bills_ledger.widthForRung(&cfg, seq, pin);

    try t.expect(pin_width > floor_width);
    const at_floor = bills_ledger.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, floor_width, .{});
    const at_pin = bills_ledger.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, pin_width, .{});
    try t.expect(at_floor < at_pin);

    // Exactly enough for the floor width and not a byte more.
    const available = at_floor;

    try t.expectEqual(floor_width, bills_ledger.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, available, pin, .{}));
    try t.expect(bills_ledger.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, floor_width, .{}) <= available);

    // Gate off: the load-time pin does not fit.
    bills_ledger.shared().per_request_chunk_override = false;
    defer bills_ledger.shared().per_request_chunk_override = null;
    try t.expectEqual(pin, bills_ledger.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, available, pin, .{}));
    try t.expect(bills_ledger.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, pin_width, .{}) > available);
    bills_ledger.shared().per_request_chunk_override = null;

    // A given min == max pins the ladder to one width, which turns the per-chunk widening off: the pick is the floor.
    const saved_launch = settings_resolve.shared().launch;
    defer settings_resolve.shared().launch = saved_launch;
    settings_resolve.shared().launch = .{ .prefill_chunk_max = 512, .prefill_chunk_min = 512 };
    const available_flag = bills_ledger.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, floor_width, .{});
    try t.expect(available_flag > available);
    const capped = bills_ledger.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, available_flag, pin, .{});
    try t.expectEqual(floor_width, capped);
    try t.expect(bills_ledger.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, capped, .{}) <= available_flag);
}

test "the post-eviction re-ask never exceeds what live memory affords, and never runs on an arch that has no per-request width" {
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // The composition the scheduler runs: the chooser is asked before and after the eviction
    // pass, and the second reading (live memory) runs.
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const seq: u64 = 383_000;
    const pin: u32 = 512;
    const floor_width = bills_ledger.widthForRung(&cfg, seq, bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1]);

    // Pre-eviction: nothing on the ladder fits, the chooser hands back the floor.
    const admitted = bills_ledger.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, 0, pin, .{});
    try t.expectEqual(floor_width, admitted);

    // Post-eviction, with the cache's bytes returned: a wider rung fits.
    const roomy: u64 = bills_ledger.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, bills_ledger.widthForRung(&cfg, seq, 4096), .{});
    const reasked = bills_ledger.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, roomy, pin, .{});
    try t.expect(reasked > admitted);
    try t.expectEqual(reasked, slot_admission.postEvictionPrefillChunk(admitted, reasked).width);

    try t.expectEqual(admitted, slot_admission.postEvictionPrefillChunk(0, admitted).width);

    // The reverse reading (memory moved between the asks) runs at the floor.
    try t.expectEqual(admitted, slot_admission.postEvictionPrefillChunk(reasked, admitted).width);

    // A non-qwen4 arch is untouched end to end.
    var other = fixtures.qwen4RequestTestConfig();
    other.model_type = "not_a_served_arch";
    const other_pre = bills_ledger.chooseRequestPrefillChunk(&other, seq, 2048, kv_bits, 0, pin, .{});
    const other_post = bills_ledger.chooseRequestPrefillChunk(&other, seq, 2048, kv_bits, roomy, pin, .{});
    try t.expectEqual(pin, other_pre);
    try t.expectEqual(pin, other_post);
    try t.expectEqual(pin, slot_admission.postEvictionPrefillChunk(other_pre, other_post).width);

    bills_ledger.shared().per_request_chunk_override = false;
    defer bills_ledger.shared().per_request_chunk_override = null;
    const off_pre = bills_ledger.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, 0, pin, .{});
    const off_post = bills_ledger.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, roomy, pin, .{});
    try t.expectEqual(pin, slot_admission.postEvictionPrefillChunk(off_pre, off_post).width);
}

test "SSD-first is gated on a DISK TIER: with --prefix-cache-disk off, qwen4_exp takes the RAM arm" {
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // `ssdFirstEnabled()` never checked that a tier exists, and `--prefix-cache-disk` is off by default.
    const t = std.testing;
    var cfg = fixtures.qwen4RequestTestConfig();

    const orig_disk = launch_state.shared().prefix_cache_disk_flag;
    defer launch_state.shared().prefix_cache_disk_flag = orig_disk;
    defer cfg.prefix_cache.clearResolvedRamBytes();
    const orig_over = prefix_cache_mod.shared().ssd_first_override;
    defer prefix_cache_mod.shared().ssd_first_override = orig_over;
    prefix_cache_mod.shared().ssd_first_override = true; // the env switch is not what is on trial
    // The budget is a property of the machine; the test's machine is a 128 GB one, not the runner.
    const orig_ceiling = bills_machine.staticCeilingOverride().*;
    defer bills_machine.staticCeilingOverride().* = orig_ceiling;
    bills_machine.staticCeilingOverride().* = 109_395 * (1 << 20);

    try t.expect(!bills_policy.ssdFirstActive(&cfg, false, true));
    try t.expect(bills_policy.ssdFirstActive(&cfg, true, true));
    var dense = model_mod.ModelConfig{};
    dense.model_type = "not_a_served_arch";
    try t.expect(!bills_policy.ssdFirstActive(&dense, true, true));
    try t.expect(bills_policy.ssdFirstActive(&dense, true, false));
    prefix_cache_mod.shared().ssd_first_override = false;
    try t.expect(!bills_policy.ssdFirstActive(&cfg, true, true));
    prefix_cache_mod.shared().ssd_first_override = true;

    // The SSD arm floors at one session's KV, the RAM arm is a residual bounded by the ask.
    const orig_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = orig_ctx;
    launch_state.shared().server_config.max_context_size = 1_048_576; // explicit: no auto-sizing in the way
    cfg.pinned_context = 0;
    const ask: u64 = 4 * 1024 * 1024 * 1024;

    launch_state.shared().prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    var idle_off: u64 = 12345;
    const ram_arm = bills.prefixCacheMemForLoad(&cfg, ask, .{}, &idle_off);
    try t.expectEqual(@as(u64, 0), idle_off);
    try t.expect(ram_arm <= ask);

    launch_state.shared().prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 64 * 1024 * 1024 * 1024, .source = .flag };
    var idle_on: u64 = 0;
    const ssd_arm = bills.prefixCacheMemForLoad(&cfg, ask, .{}, &idle_on);
    try t.expect(ssd_arm > ask);
    try t.expect(ssd_arm > ram_arm);
    try t.expect(idle_on > 0 and idle_on <= ask);
    try t.expect(ssd_arm -| idle_on > ask); // the one-session floor
}

test "an explicitly raised iogpu.wired_limit_mb is a FLOOR under the ceiling" {
    const whole_rebuild = qsaWholeRebuildGuard();
    defer whole_rebuild.deinit();
    // Bar: a declared sysctl lifts the free-RAM term and nothing else; none declared keeps the old expression byte for
    // byte.
    const t = std.testing;
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    const mb: u64 = 1024 * 1024;
    const total_ram: u64 = 131_072 * mb;
    const working_set: u64 = 120_000 * mb;
    const saved = bills_machine.wiredLimitMbOverride().*;
    defer bills_machine.wiredLimitMbOverride().* = saved;
    bills_machine.wiredLimitMbOverride().* = 120_000;

    const one_gib: u64 = 1 << 30;
    try t.expectEqual(@as(u64, 0), launch_state.WIRED_LIMIT_MARGIN_BYTES);
    try t.expectEqual(@as(?u64, 119_488 * mb), bills_machine.wiredLimitFloor(120_000 * mb, total_ram, bills_machine.GPU_FLOOR_SLACK_BYTES));
    try t.expectEqual(@as(?u64, 118_976 * mb), bills_machine.wiredLimitFloor(120_000 * mb, total_ram, one_gib));
    // Owner ruling: any declared value is a declaration, the macOS default's 75% of RAM and under included; none
    // declared is no floor; and however absurd the sysctl, never plan within the margin of physical RAM.
    try t.expectEqual(@as(?u64, 97_280 * mb), bills_machine.wiredLimitFloor(98_304 * mb, total_ram, one_gib));
    try t.expectEqual(@as(?u64, null), bills_machine.wiredLimitFloor(null, total_ram, one_gib));
    try t.expectEqual(@as(?u64, 118_976 * mb), bills_machine.wiredLimitFloor(120_000 * mb, 0, one_gib));
    try t.expectEqual(@as(?u64, total_ram - one_gib), bills_machine.wiredLimitFloor(400 * (1 << 30), total_ram, one_gib));

    const box96: u64 = 96_000 * mb;
    const six: u64 = 6 << 30;
    try t.expectEqual(@as(?u64, 90_000 * mb - six), bills_machine.wiredLimitFloor(90_000 * mb, box96, six));
    try t.expectEqual(@as(?u64, box96 - six), bills_machine.wiredLimitFloor(96_000 * mb, box96, six));
    try t.expectEqual(@as(?u64, 90_000 * mb - one_gib), bills_machine.wiredLimitFloor(90_000 * mb, box96, one_gib));

    // No floor is `physicalMemoryCeiling` exactly.
    const cfg = fixtures.qwen4ExpLive364kConfig();
    const declared_floor = bills_machine.wiredLimitFloor(120_000 * mb, total_ram, one_gib).?;
    const footprint: u64 = 87_722 * mb;
    for ([_]u64{ 0, 12_934 * mb, 400 * (1 << 30) }) |free| {
        try t.expectEqual(
            bills_machine.physicalMemoryCeiling(working_set, footprint, free),
            bills_machine.gpuCeilingWithWiredFloor(working_set, footprint, free, null),
        );
    }

    // A 448k warm append that the free-RAM term refused fits under the floor.
    const kv_bits: u64 = 8;
    const seq: u64 = 448_604;
    const max_tokens: u32 = @intCast(bills_ledger.getEffectiveContextLength(&cfg) - seq);
    const shared = bills_policy.WarmPrefix{ .matched_tokens = 448_531, .capacity_tokens = 448_531, .will_donate = false };
    const affine_int8 = @import("../affine_int8_nax.zig");
    const nax_gate = @import("../nax_gate.zig");
    const saved_nax = affine_int8.shared().override;
    affine_int8.shared().override = false;
    defer affine_int8.shared().override = saved_nax;

    const needed = bills_ledger.prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, 512, shared);
    try t.expectEqual(@as(u64, 15_538), needed / mb);
    try t.expect(needed > bills_machine.gpuCeilingWithWiredFloor(working_set, footprint, 10_000 * mb, null) -| footprint);
    const lifted = bills_machine.gpuCeilingWithWiredFloor(working_set, footprint, 12_934 * mb, declared_floor);
    try t.expectEqual(@as(u64, 31_254), (lifted -| footprint) / mb);
    try t.expect(needed <= lifted -| footprint);

    if (nax_gate.verifyQmmNaxAvailable()) {
        affine_int8.shared().override = true;
        const nax_needed = bills_ledger.prefillNeededAtChunk(&cfg, seq, max_tokens, kv_bits, 512, shared);
        try t.expectEqual(needed + bills_policy.affineInt8ScratchBytes(&cfg, 512), nax_needed);
        try t.expectEqual(@as(u64, 15_542), nax_needed / mb);
        try t.expect(nax_needed <= lifted -| footprint);
    }

    // Under a declared limit the margin holds however much RAM is free: a load on a quiet box saw the
    // working set, the margin gone, and proved a context its own requests then refused.
    try t.expectEqual(declared_floor, bills_machine.gpuCeilingWithWiredFloor(working_set, 0, working_set, declared_floor));
    try t.expectEqual(declared_floor, bills_machine.gpuCeilingWithWiredFloor(working_set, footprint, 400 * (1 << 30), declared_floor));
}

test "the admission probe bills the request's OWN kv-quant and chunking, not the process defaults" {
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // The probe used to hardcode `kv_override = null`, pricing a `kv_quant: 4` request at fp16 on the inference thread.
    const t = std.testing;
    const cfg = fixtures.qwen4ExpOomConfig();
    const seq: usize = 200_000;
    const q4 = trunk.KVQuantConfig.affine(4);
    const q8 = trunk.KVQuantConfig.affine(8);
    const bill4 = bills.prefillAdmissionBill(&cfg, null, seq, 2048, q4, false, null, .{});
    const bill8 = bills.prefillAdmissionBill(&cfg, null, seq, 2048, q8, false, null, .{});
    const bill16 = bills.prefillAdmissionBill(&cfg, null, seq, 2048, trunk.KVQuantConfig.dense, false, null, .{});
    try t.expect(bill4.needed < bill8.needed);
    try t.expect(bill8.needed < bill16.needed);
}

test "the reservation is bounded by the CONTEXT: an omitted max_tokens cannot bill 26 TB" {
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    const t = std.testing;
    // An omitted `max_tokens` was maxInt(u32)/4 and the memory guard ran before `clampMaxTokens`,
    // so the reservation billed ~26 TB of KV and refused every long prompt. A budget past the
    // window is still a client's to send.
    const KVCache = trunk.KVCache;
    const ctx: u64 = 262_144;
    const seq: u64 = 50_000;
    const huge: u64 = std.math.maxInt(u32) / 4;

    // (1) The cache clamps: the reservation cannot exceed the context plus a chunk.
    const reserved = KVCache.reservedTokens(seq, huge, 4096, ctx);
    // Bounded by the context: the prompt, the room past it, and a chunk.
    try t.expectEqual(ctx + 4096, reserved);
    // (2) The four surfaces clamp first and hand the guard the clamped value.
    const clamped: u64 = clampMaxTokens(@intCast(huge), true, @intCast(seq), @intCast(ctx));
    try t.expectEqual(ctx - seq, clamped);
    try t.expectEqual(reserved, KVCache.reservedTokens(seq, clamped, 4096, ctx));

    try t.expectEqual(seq + 2048 + 4096, KVCache.reservedTokens(seq, 2048, 4096, ctx));
    // A context of 0 (none known; a served request always has one) leaves no room to generate into.
    try t.expectEqual(seq + 4096, KVCache.reservedTokens(seq, huge, 4096, 0));
    try t.expectEqual(ctx + 4096, KVCache.reservedTokens(ctx, huge, 4096, ctx));

    const cfg = qwen4ExpOomConfig();
    const terms = prefillRequestTerms(&cfg, seq, clamped, 8, 4096, .{});
    try t.expect(terms.reserved_kv_bytes < 4 * 1024 * 1024 * 1024);
}

test "Flash-Next streamed: a request refused at admission for its max_tokens names the max_tokens that fits, and no empty prefix-cache clause (QWEN4_STQ_TINY)" {
    const t = std.testing;
    const a = t.allocator;
    const dir = std.mem.span(std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest);
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    const saved_mtp = launch_state.shared().configured_mtp;
    defer launch_state.shared().configured_mtp = saved_mtp;
    launch_state.shared().configured_mtp = null;
    var config = try model_parse.parseConfig(t.io, a, dir);
    defer config.deinit(a);
    model_load_settings.applyModelSettings(&config, .{});
    launch_state.shared().server_config.max_context_size = config.contextCap();
    // The smallest budget the tiny pack plans: a streamed load, its experts read from the SSD.
    var budget: u64 = 1 << 30;
    const plan = while (budget <= 64 << 30) : (budget += 1 << 30) {
        break model_load_streaming.planExpertStreamingWith(t.io, a, &config, dir, budget, false, 0) catch continue;
    } else return error.TestUnexpectedResult;
    streaming_budget.applyStreamingPlan(&config, plan, budget);
    try t.expect(config.expert_streaming and !config.expert_resident);
    // A declared GPU limit whose floor is `room` past what the process holds: the streamed load's ceiling.
    const ram = @import("../status.zig").getTotalMemBytes();
    const saved_margin = launch_state.shared().wired_margin_flag_bytes;
    defer launch_state.shared().wired_margin_flag_bytes = saved_margin;
    bills_machine.wiredLimitMbOverride().* = ram >> 20;
    defer bills_machine.wiredLimitMbOverride().* = null;
    var prompt: [15]u32 = undefined;
    for (&prompt, 0..) |*p, i| p.* = @intCast(i + 10);
    const asked: u32 = @intCast(config.contextCap() - prompt.len);
    const Ask = struct {
        fn at(max_tokens: u32, cfg: *const model_mod.ModelConfig, ids: []const u32, out: []u8) !struct { admitted: bool, body: []const u8 } {
            var sv: [2]std.posix.fd_t = undefined;
            try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
            defer _ = std.c.close(sv[1]);
            var conn: http_conn.Conn = undefined;
            http_conn.Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
            const admitted = try request_admission.checkAttentionMemory(t.allocator, &conn, ids, max_tokens, cfg, null, false, null, false, false, null);
            _ = std.c.close(sv[0]);
            const raw = http_conn.readAllFromPair(sv[1], out);
            return .{ .admitted = admitted, .body = raw[(std.mem.indexOf(u8, raw, "\r\n\r\n") orelse 0)..] };
        }
    };
    const active = @import("../gpu_mem.zig").activeBytes();
    var buf: [8192]u8 = undefined;
    // The least room that admits a one-token reply: there the prompt fits and the whole context does not.
    var lo: u64 = 1 << 20;
    var hi: u64 = 4 << 30;
    while (hi - lo > 1 << 20) {
        const mid = lo + (hi - lo) / 2;
        launch_state.shared().wired_margin_flag_bytes = (ram -| mid) -| active;
        if ((try Ask.at(1, &config, &prompt, &buf)).admitted) hi = mid else lo = mid;
    }
    launch_state.shared().wired_margin_flag_bytes = (ram -| hi) -| active;
    const got = try Ask.at(asked, &config, &prompt, &buf);
    errdefer std.debug.print("the streamed load's refusal at {d} MB of room: {s}\n", .{ hi >> 20, got.body });
    try t.expect(!got.admitted);
    try t.expect(std.mem.indexOf(u8, got.body, "Reduce prompt size") == null);
    try t.expect(std.mem.indexOf(u8, got.body, "prefix cache can give back") == null);
    try t.expect(std.mem.indexOf(u8, got.body, "--ctx-size") == null);
    const key = " fits: lower max_tokens to ";
    const at = std.mem.indexOf(u8, got.body, key) orelse return error.TestUnexpectedResult;
    const rest = got.body[at + key.len ..];
    const fits = try std.fmt.parseInt(u32, rest[0..std.mem.indexOfScalar(u8, rest, ' ').?], 10);
    // The max_tokens it names is admitted on the same memory.
    var again: [8192]u8 = undefined;
    try t.expect((try Ask.at(fits, &config, &prompt, &again)).admitted);
}

test "Flash-Next resident: the ssd budget a refused resident load offers loads it streamed on the memory that refused it (QWEN4_STQ_TINY)" {
    const t = std.testing;
    const a = t.allocator;
    const dir = std.mem.span(std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest);
    var config = try model_parse.parseConfig(t.io, a, dir);
    defer config.deinit(a);
    model_load_settings.applyModelSettings(&config, .{});
    try t.expect(!config.expert_streaming and config.supportsExpertStreaming());
    const planner = model_load_streaming.BudgetPlanner{ .io = t.io, .allocator = a, .config = &config, .model_dir = dir, .vision = false, .assistant = 0, .beside = 0, .mtp_on = false };
    // Room for the smallest streamed plan and one GiB more, under what the whole pack streamed at 512 GiB needs.
    var floor: u64 = 1;
    while (planner.needAt(floor << 30) == null) floor += 1;
    const avail = planner.needAt(floor << 30).? + (1 << 30);
    const fits = streaming_budget.streamedBudgetThatFits(512 << 30, avail, planner);
    try t.expect(fits >= floor);
    try t.expect(planner.needAt(fits << 30).? <= avail);
}

test "Flash-Next streamed: the ssd budget a refused budget names is admitted under the same declared limit (QWEN4_STQ_TINY)" {
    const t = std.testing;
    const a = t.allocator;
    const dir = std.mem.span(std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest);
    var config = try model_parse.parseConfig(t.io, a, dir);
    defer config.deinit(a);
    model_load_settings.applyModelSettings(&config, .{});
    const gib: u64 = 1 << 30;
    // A 32 GB Mac with iogpu.wired_limit_mb 28000: its floor under the 1 GiB margin is the ceiling every check reads.
    const readings = bills_machine.FitReadings{ .ceiling = .{ .declared = 28000 << 20, .working_set = 21 * gib, .total_ram = 32 * gib, .margin = gib, .unplanned = gib }, .free = 20 * gib };
    const asked: u64 = 30 * gib;
    var planned = config;
    streaming_budget.applyStreamingPlan(&planned, try model_load_streaming.planExpertStreamingWith(t.io, a, &config, dir, asked, false, 0), asked);
    const refused = streaming_budget.expertCacheRefusal(&planned, 0, readings) orelse return error.TestExpectedRefusal;
    try t.expectEqual(error.SsdBudgetExceedsWiredLimit, refused.err);
    const plan_at = model_load_streaming.BudgetPlanner{ .io = t.io, .allocator = a, .config = &config, .model_dir = dir, .vision = false, .assistant = 0, .beside = 0, .mtp_on = false };
    const planner = model_load_streaming.LoadPlanner{ .plan = plan_at, .readings = readings };
    const fits = streaming_budget.streamedBudgetThatFits(asked, 0, planner);
    try t.expect(fits > 0 and fits < 30);
    try t.expectEqual(@as(?u64, 0), planner.needAt(fits << 30));
    try t.expect(planner.needAt((fits + 1) << 30).? > 0);
}

test "Flash-Next streamed: an ssd budget refusal for a pack with no smaller published pack names none (QWEN4_STQ_TINY)" {
    const t = std.testing;
    const a = t.allocator;
    const dir = std.mem.span(std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest);
    var config = try model_parse.parseConfig(t.io, a, dir);
    defer config.deinit(a);
    model_load_settings.applyModelSettings(&config, .{});
    var buf: [512]u8 = undefined;
    // A RAM default the GPU limit left no room for, the one text that suggested a pack.
    const text = model_load_streaming.ssdBudgetBelowRefusal(&buf, t.io, a, &config, dir, .{ .bytes = 0, .origin = .ram_default, .setting_ignored = false }, false, 0);
    errdefer std.debug.print("{s}\n", .{text});
    try t.expect(std.mem.indexOf(u8, text, "is unset") != null);
    try t.expect(std.mem.indexOf(u8, text, "smaller pack") == null);
}

test "Flash-Next streamed: the ssd budget a fit refusal names passes the preflight on the readings that refused it (QWEN4_TEST_MODEL)" {
    const t = std.testing;
    const a = t.allocator;
    const dir = std.mem.span(std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest);
    var config = try model_parse.parseConfig(t.io, a, dir);
    defer config.deinit(a);
    model_load_settings.applyModelSettings(&config, .{});
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;
    const plan_at = model_load_streaming.BudgetPlanner{ .io = t.io, .allocator = a, .config = &config, .model_dir = dir, .vision = false, .assistant = 0, .beside = 0, .mtp_on = false };
    var floor_gb: u64 = 1;
    while (floor_gb <= 32 and plan_at.planAt(floor_gb * gib) == null) floor_gb += 1;
    const floor_at = plan_at.planAt(floor_gb * gib) orelse return error.TestUnexpectedResult;
    const floor_need = plan_at.needAt(floor_gb * gib).?;
    const floor_fit = streaming_budget.expertStreamingFitNeed(&floor_at.config, 0, floor_at.resident);
    const floor_budget_need = floor_at.config.expert_ssd_budget_bytes +| streaming_budget.expertStreamingBesideBudgetBytes(&floor_at.config);
    const floor_min = @max(floor_need, @max(floor_fit, floor_budget_need));

    const asked: u64 = 30 * gib;
    const plan = try model_load_streaming.planExpertStreamingWith(t.io, a, &config, dir, asked, false, 0);
    var planned = config;
    streaming_budget.applyStreamingPlan(&planned, plan, asked);
    const resident = plan.split.trunk +| plan.split.mtp +| plan.split.vision;
    // Resident plans clear `expert_ssd_budget_bytes` (#1244), so set the declared floor just below `asked`'s fit need
    // (above `floor_gb`'s fit and preflight needs) and test free RAM below that floor so preflight still binds.
    const asked_fit = streaming_budget.expertStreamingFitNeed(&planned, 0, resident);
    try t.expect(asked_fit > floor_min + 4 * mib);
    const declared = (((asked_fit - 2 * mib) + gib) / mib) * mib;
    const floor_cap = declared - gib;
    const free_lo = floor_need;
    const free_hi = @min(floor_need + 256 * mib, floor_cap - mib);
    for ([_]u64{ free_lo, free_hi }) |free_bytes| {
        const readings = bills_machine.FitReadings{ .ceiling = .{ .declared = declared, .working_set = declared, .total_ram = 32 * gib, .margin = gib, .unplanned = gib }, .free = free_bytes };
        _ = streaming_budget.expertCacheRefusal(&planned, resident, readings) orelse return error.TestExpectedRefusal;
        const fits = streaming_budget.streamedBudgetThatFits(asked, 0, model_load_streaming.LoadPlanner{ .plan = plan_at, .readings = readings });
        try t.expect(fits >= floor_gb);
        const need = plan_at.needAt(fits << 30).?;
        const avail = readings.preflightAvailable().bytes.?;
        errdefer std.debug.print("free {d} MB: the fit refusal names --ssd-budget-gb {d}, whose preflight needs {d} MB of {d} MB\n", .{ free_bytes >> 20, fits, need >> 20, avail >> 20 });
        try t.expect(need <= avail);
    }
}

test "Flash-Next: the ssd budget a resident or streamed preflight refusal names passes the fit checks on the same readings (QWEN4_TEST_MODEL)" {
    const t = std.testing;
    const a = t.allocator;
    const dir = std.mem.span(std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest);
    var config = try model_parse.parseConfig(t.io, a, dir);
    defer config.deinit(a);
    model_load_settings.applyModelSettings(&config, .{});
    try t.expect(config.supportsExpertStreaming());
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;
    const saved_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = saved_ctx;
    const plan_at = model_load_streaming.BudgetPlanner{ .io = t.io, .allocator = a, .config = &config, .model_dir = dir, .vision = false, .assistant = 0, .beside = 0, .mtp_on = false };
    var named: u32 = 0;
    // A 32 GB Mac at macOS's default and at iogpu.wired_limit_mb 28000, the planned context automatic and the window's.
    for ([_]u32{ 0, 262_144 }) |ctx| for ([_]u64{ 0, 28000 }) |wired_mb| for ([_]u64{ 4, 8, 12, 16 }) |free_gib| {
        launch_state.shared().server_config.max_context_size = @min(ctx, config.contextCap());
        const ws: u64 = if (wired_mb > 0) wired_mb * mib else 21 * gib;
        const readings = bills_machine.FitReadings{ .ceiling = .{ .declared = if (wired_mb > 0) wired_mb * mib else null, .working_set = ws, .total_ram = 32 * gib, .margin = gib, .unplanned = gib }, .free = free_gib * gib };
        const fits = streaming_budget.streamedBudgetThatFits(512 << 30, 0, model_load_streaming.LoadPlanner{ .plan = plan_at, .readings = readings });
        if (fits == 0) continue;
        named += 1;
        const at = plan_at.planAt(fits << 30).?;
        if (streaming_budget.expertCacheRefusal(&at.config, at.resident, readings)) |refused| {
            var buf: [2048]u8 = undefined;
            std.debug.print("--ctx-size {d}, wired {d} MB, free {d} GiB: the named --ssd-budget-gb {d} is refused by the fit check:\n{s}\n", .{ ctx, wired_mb, free_gib, fits, bills_refusal.loadMemoryRefusalText(&buf, refused.refusal) });
            return error.TestUnexpectedResult;
        }
        try t.expect(plan_at.needAt(fits << 30).? <= readings.preflightAvailable().bytes.?);
    };
    try t.expect(named > 0);
}

test "Flash-Next streamed: the 32 GB recipe's verdicts at --ssd-budget-gb 17 and 18 and the budget a refusal names hold (QWEN4_TEST_MODEL)" {
    const t = std.testing;
    const a = t.allocator;
    const dir = std.mem.span(std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest);
    // An M1 has no NAX, so its select is the composed one, whatever arm this process's forwards have tried.
    const composed = qsaScoreFusedOffGuard();
    defer composed.deinit();
    var config = try model_parse.parseConfig(t.io, a, dir);
    defer config.deinit(a);
    model_load_settings.applyModelSettings(&config, .{});
    // The recipe's M1 runs no fused QSA score kernel, so its history bills the score bank; left to the process, the
    // bill reads whether an earlier load's trial kept the kernel on this box.
    const fused_off = @import("qwen4_bill_test.zig").qsaScoreFusedOffGuard();
    defer fused_off.deinit();
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;
    const status_mod = @import("../status.zig");
    const saved_mem = status_mod.shared().total_mem_override;
    status_mod.shared().total_mem_override = 32 * gib;
    defer status_mod.shared().total_mem_override = saved_mem;
    const affine_int8 = @import("../affine_int8_nax.zig");
    const nax_gate = @import("../nax_gate.zig");
    const saved_affine_i8 = affine_int8.shared().override;
    affine_int8.shared().override = false;
    defer affine_int8.shared().override = saved_affine_i8;
    const plan_at = model_load_streaming.BudgetPlanner{ .io = t.io, .allocator = a, .config = &config, .model_dir = dir, .vision = false, .assistant = 0, .beside = 0, .mtp_on = false };
    // Every arm includes one 7_281_856 B PLE cache for qwen4-stq-cut: 66_816 × (100 B row + 8 B key/age),
    // a 65_536 B doorkeeper and the 192 B RowCache owner. The M1 has no NAX and uses FP16.
    const fp16_bill: u64 = 5_074_932_488;
    // On resident Cooler, `rateGroupedPrefillBytesPerRow` fits inside `fitted` (`qwen4_bill_test`), so INT8 MoE does not lower the bill.
    const int8_moe_bill: u64 = fp16_bill;
    {
        const no_nax = sushi_trellis.device.forceMatrix(false);
        defer no_nax.end();
        var got = fixtures.PinGot{};
        for ([_]u64{ 17, 18 }) |budget| got.add(plan_at.needAt(budget * gib).?);
        // A 32 GB M1 at iogpu.wired_limit_mb 28000 (floor 26976 MB under the 1 GiB margin): about 21 GB free, then free RAM
        // 200 MB over and under the cut's need.
        for ([_]u64{ 21 * gib, fp16_bill + 200 * mib, fp16_bill - 200 * mib }) |free| {
            const readings = bills_machine.FitReadings{ .ceiling = .{ .declared = 28000 * mib, .working_set = 28000 * mib, .total_ram = 32 * gib, .margin = gib, .unplanned = gib }, .free = free };
            const planner = model_load_streaming.LoadPlanner{ .plan = plan_at, .readings = readings };
            for ([_]u64{ 17, 18 }) |budget| got.add(planner.needAt(budget * gib).? == 0);
            got.add(streaming_budget.streamedBudgetThatFits(512 * gib, 0, planner));
        }
        // Resident plans clear `expert_ssd_budget_bytes` (#1244), so when free RAM covers `fp16_bill` any cap < 512 GiB fits (`511`).
        try fixtures.pinEq("the 32 GB recipe", &.{ fp16_bill, fp16_bill, 1, 1, 511, 1, 1, 511, 0, 0, 4 }, got.slice());
    }
    // On NAX, opting out of routed MoE INT8 or disabling INT8 restores the FP16 bill.
    {
        const nax = sushi_trellis.device.forceMatrix(true);
        defer nax.end();
        const was_i8 = sushi_trellis.kernels.int8PrefillForcePtr().*;
        defer sushi_trellis.kernels.int8PrefillForcePtr().* = was_i8;
        const was_moe = sushi_trellis.kernels.int8MoeForcePtr().*;
        defer sushi_trellis.kernels.int8MoeForcePtr().* = was_moe;
        sushi_trellis.kernels.int8PrefillForcePtr().* = true;
        sushi_trellis.kernels.int8MoeForcePtr().* = false;
        try t.expectEqual(fp16_bill, plan_at.needAt(17 * gib).?);
        try t.expectEqual(fp16_bill, plan_at.needAt(18 * gib).?);
        sushi_trellis.kernels.int8MoeForcePtr().* = true;
        try t.expectEqual(int8_moe_bill, plan_at.needAt(17 * gib).?);
        try t.expectEqual(int8_moe_bill, plan_at.needAt(18 * gib).?);
        if (nax_gate.verifyQmmNaxAvailable()) {
            affine_int8.shared().override = true;
            // Resident Cooler load planning uses `ledgerTermsWithCore` (static request terms), which is
            // independent of `affine_int8`'s prefill scratch override (tested directly via `prefillTransientReserveAtKv` below).
            try t.expectEqual(int8_moe_bill, plan_at.needAt(17 * gib).?);
            try t.expectEqual(int8_moe_bill, plan_at.needAt(18 * gib).?);
            affine_int8.shared().override = false;
        }
        sushi_trellis.kernels.int8PrefillForcePtr().* = false;
        try t.expectEqual(fp16_bill, plan_at.needAt(17 * gib).?);
        try t.expectEqual(fp16_bill, plan_at.needAt(18 * gib).?);
    }
}

const Refused = struct { tried: u32 = 0, refused: u32 = 0, worst: u64 = 0, worst_prompt: u64 = 0 };

/// The splits of `named` that the width admission picks at `budget` refuses, served at `named`, and the worst overshoot.
fn refusedSplits(cfg: *const model_mod.ModelConfig, named: u64, budget: u64, warm: bills_policy.WarmPrefix) Refused {
    var probe = cfg.*;
    probe.pinned_context = @intCast(named);
    var r: Refused = .{};
    var p: u64 = 1;
    while (p < named) : (p = nextSplitPrompt(p, named)) {
        r.tried += 1;
        const reply: u32 = @intCast(named - p);
        const pick = bills_ledger.chooseRequestPrefillChunk(&probe, p, reply, 8, budget, probe.pinned_prefill_chunk, warm);
        const n = bills_ledger.prefillNeededAtChunk(&probe, p, reply, 8, pick, warm);
        if (n <= budget) continue;
        r.refused += 1;
        if (n - budget > r.worst) {
            r.worst = n - budget;
            r.worst_prompt = p;
        }
    }
    return r;
}

test "Flash-Next: the context the auto search names at a budget is admitted at every prompt and reply split, at the width admission picks, from 1k to 600k tokens" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const no_tier = fixtures.TierGuard.pin(true, 0);
    defer no_tier.restore();
    const cfgs = [_]model_mod.ModelConfig{ coolerFlashNext(), fixtures.qwen4MeasuredTestConfig() };
    const targets = [_]u64{ 1_000, 4_000, 16_000, 32_768, 65_536, 131_072, 262_144, 400_000, 550_000 };
    const pins = [_]u32{ 0, 512 };
    const nudges = [_]i64{ -3, 0 };

    const Case = struct { ci: usize, pin: u32, target: u64, nudge: i64 };
    const n_cases = cfgs.len * pins.len * targets.len * nudges.len;
    var cases: [72]Case = undefined;
    var n_flattened: usize = 0;
    for (0..cfgs.len) |ci| for (pins) |pin| {
        for (targets) |target| for (nudges) |nudge| {
            cases[n_flattened] = .{ .ci = ci, .pin = pin, .target = target, .nudge = nudge };
            n_flattened += 1;
        };
    };
    std.debug.assert(n_flattened == n_cases);

    const n_active: usize = @min(8, n_cases);
    const Ctx = struct {
        cases: []const Case,
        cfgs: *const [2]model_mod.ModelConfig,
        start: usize,
        end: usize,
        refused: u32 = 0,

        fn run(ctx: *@This()) void {
            var local: u32 = 0;
            for (ctx.cases[ctx.start..ctx.end]) |case| {
                var cfg = ctx.cfgs[case.ci];
                cfg.pinned_context = 0;
                cfg.pinned_prefill_chunk = case.pin;
                const w: bills_policy.WarmPrefix = .{ .mtp_on = bills_policy.mtpHeadDefaultOn(&cfg) };
                // A budget about a prompt of `case.target` tokens alone, at the width a request of it runs.
                const base = bills_ledger.prefillNeededAtChunk(&cfg, case.target, 0, 8, bills_ledger.chooseRequestPrefillChunk(&cfg, case.target, 0, 8, std.math.maxInt(u64) / 4, case.pin, w), w);
                const budget: u64 = @intCast(@as(i64, @intCast(base)) + case.nudge * (1 << 20));
                const named = bills_ledger.maxSushiContextForBudget(&cfg, 8, budget);
                if (named < 2) continue;
                const r = refusedSplits(&cfg, named, budget, w);
                local += r.refused;
                if (r.refused > 0) std.debug.print("cfg {d} pin {d} target {d}{d:>3} MiB: named {d}; {d} of {d} splits refused, worst prompt {d} + reply {d} {d} B over\n", .{ case.ci, case.pin, case.target, case.nudge, named, r.refused, r.tried, r.worst_prompt, named - r.worst_prompt, r.worst });
            }
            ctx.refused = local;
        }
    };

    var ctxs: [8]Ctx = undefined;
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    var refused: u32 = 0;
    for (0..n_active) |i| {
        const start = (n_cases * i) / n_active;
        const end = (n_cases * (i + 1)) / n_active;
        ctxs[i] = .{ .cases = &cases, .cfgs = &cfgs, .start = start, .end = end };
        if (i + 1 == n_active) {
            ctxs[i].run();
        } else {
            threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
                ctxs[i].run();
                continue;
            };
            spawned += 1;
        }
    }
    for (threads[0..spawned]) |th| th.join();
    for (ctxs[0..n_active]) |c| refused += c.refused;
    try std.testing.expectEqual(@as(u32, 0), refused);
}

test "under a declared wired limit the RAM hot-cache budget leaves the unplanned margin, as every runtime ceiling does" {
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    const t = std.testing;
    const status = @import("../status.zig");
    const gpu = @import("../gpu_mem.zig");
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    var cfg = fixtures.qwen4RequestTestConfig();
    defer cfg.prefix_cache.clearResolvedRamBytes();
    const orig_disk = launch_state.shared().prefix_cache_disk_flag;
    defer launch_state.shared().prefix_cache_disk_flag = orig_disk;
    launch_state.shared().prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag }; // the RAM arm
    const orig_mem = launch_state.shared().prefix_cache_mem_flag;
    defer launch_state.shared().prefix_cache_mem_flag = orig_mem;
    launch_state.shared().prefix_cache_mem_flag = .{ .enabled = true, .bytes = 64 * GiB, .source = .flag }; // `--prefix-cache-mem 64GB`
    const orig_ctx = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = orig_ctx;
    launch_state.shared().server_config.max_context_size = 262_144;
    cfg.pinned_context = 0;
    // #110's box: 64 GB, iogpu.wired_limit_mb=59392, --wired-margin-gib 4; the working set tracks the sysctl.
    const saved_total = status.shared().total_mem_override;
    const saved_wired = bills_machine.wiredLimitMbOverride().*;
    const saved_margin = launch_state.shared().wired_margin_flag_bytes;
    const saved_avail = status.shared().available_mem_override;
    const saved_static = bills_machine.staticCeilingOverride().*;
    defer {
        status.shared().total_mem_override = saved_total;
        bills_machine.wiredLimitMbOverride().* = saved_wired;
        launch_state.shared().wired_margin_flag_bytes = saved_margin;
        status.shared().available_mem_override = saved_avail;
        bills_machine.staticCeilingOverride().* = saved_static;
    }
    status.shared().total_mem_override = 64 * GiB;
    bills_machine.wiredLimitMbOverride().* = 59_392;
    launch_state.shared().wired_margin_flag_bytes = 4 * GiB;
    status.shared().available_mem_override = 3_501 * MiB;
    bills_machine.staticCeilingOverride().* = 59_392 * MiB;

    var idle: u64 = 0;
    const budget = bills.prefixCacheMemForLoad(&cfg, 64 * GiB, .{}, &idle);
    const active: u64 = gpu.activeBytes();
    const floor = bills_machine.currentGpuMemoryCeiling(active);
    const kv_bits = bills_policy.defaultKvBits(&cfg);
    const ctx_kv = bills_policy.sessionBytesPerToken(&cfg, kv_bits) *| 262_144 +| bills_policy.slotRingBytes(&cfg, kv_bits);
    const reserve = bills_policy.prefillTransientReserve(&cfg, kv_bits, bills_ledger.clampReserveWidth(&cfg, cfg.pinned_prefill_chunk));
    errdefer std.debug.print("ceiling {d} MiB: hot cache {d} MiB + active {d} MiB + 262,144-token KV {d} MiB + reserve {d} MiB = {d} MiB\n", .{ floor / MiB, budget / MiB, active / MiB, ctx_kv / MiB, reserve / MiB, (budget + active + ctx_kv + reserve) / MiB });
    try t.expectEqual(@as(u64, 55_296) * MiB, floor);
    try t.expect(budget +| active +| ctx_kv +| reserve <= floor);
}

test "Flash-Next prefill reserve: producer -> int8 fusion credits NAX+INT8 activation savings, preserves non-NAX verbatim, and keeps prompt monotonicity" {
    const t = std.testing;
    const qwen4_bill = @import("qwen4_bill.zig");
    const affine_int8 = @import("../affine_int8_nax.zig");
    const fp8_int8 = @import("../fp8_int8_nax.zig");
    const nax_gate = @import("../nax_gate.zig");

    const saved_affine = affine_int8.shared().override;
    const saved_fp8 = fp8_int8.shared().block_override;
    defer {
        affine_int8.shared().override = saved_affine;
        fp8_int8.shared().block_override = saved_fp8;
    }

    var cfg = fixtures.qwen4MeasuredTestConfig();
    cfg.quant_mode = .affine;
    cfg.quant_bits = 4;
    cfg.quant_group_size = 64;
    cfg.hidden_act = .silu;
    cfg.hc_count = 4;
    cfg.hc_lowrank = 320;
    cfg.overrides.mtp = false;
    cfg.affine_prefill = .{
        .scanned = true,
        .has_int8_dense = true,
        .has_int8_moe = false,
        .max_int8_dense_in = 10240,
        .min_int8_dense_gs = 64,
        .has_int8_gs64 = true,
    };

    const kv_bits = bills_policy.defaultKvBits(&cfg);

    // 1. Non-NAX (`forceMatrix(false)`): fusion credit is strictly 0 and reserve is byte-identical.
    {
        const no_nax = sushi_trellis.device.forceMatrix(false);
        defer no_nax.end();
        affine_int8.shared().override = true;
        try t.expectEqual(@as(u64, 0), qwen4_bill.qwen4ProducerFusionSavedBytes(&cfg, 1024));
        try t.expect(qwen4_bill.transientReserveCredit(&cfg, 1024) == null);
    }

    // 2. NAX + INT8 active:
    //    - MTP-on retains `hc * hidden` for unfused `mtp.fc_hid` beside live BF16 `hn` (never under-bills).
    //    - MTP-off strictly lowers `prefillTransientReserveAtKv` while staying >= the `affine_int8.override = false`
    //      floor, and stays strictly monotone across the 255 -> 256 `MIN_M` boundary through 4096.
    if (nax_gate.verifyQmmNaxAvailable()) {
        const nax = sushi_trellis.device.forceMatrix(true);
        defer nax.end();

        affine_int8.shared().override = true;
        var cfg_mtp = cfg;
        cfg_mtp.overrides.mtp = true;
        try t.expectEqual(@as(u64, 0), qwen4_bill.qwen4ProducerFusionSavedBytes(&cfg_mtp, 1024));
        try t.expect(qwen4_bill.transientReserveCredit(&cfg_mtp, 1024) == null);

        affine_int8.shared().override = false;
        const off_res = bills_policy.prefillTransientReserveAtKv(&cfg, kv_bits, 1024, 4096);
        try t.expectEqual(@as(u64, 0), qwen4_bill.qwen4ProducerFusionSavedBytes(&cfg, 1024));

        affine_int8.shared().override = true;
        const saved = qwen4_bill.qwen4ProducerFusionSavedBytes(&cfg, 1024);
        const unfused_i8 = bills_policy.affineInt8ScratchBytes(&cfg, 1024);
        try t.expect(saved > 0 and saved < unfused_i8);
        const on_res = bills_policy.prefillTransientReserveAtKv(&cfg, kv_bits, 1024, 4096);
        try t.expect(on_res >= off_res);
        try t.expectEqual(off_res + (unfused_i8 - saved), on_res);

        // Non-vacuous chunk-width monotonicity across INT8 MIN_M (255 -> 256 -> 4096).
        try t.expectEqual(@as(u64, 0), qwen4_bill.qwen4ProducerFusionSavedBytes(&cfg, 255));
        try t.expect(qwen4_bill.qwen4ProducerFusionSavedBytes(&cfg, 256) > 0);
        const widths = [_]u64{ 1, 64, 128, 129, 255, 256, 257, 512, 1024, 4096 };
        var prev_res: u64 = 0;
        var prev_kv: u64 = 0;
        for (widths) |w| {
            const cur_res = bills_policy.prefillTransientReserve(&cfg, kv_bits, w);
            const cur_kv = bills_policy.prefillTransientReserveAtKv(&cfg, kv_bits, w, 4096);
            try t.expect(cur_res >= prev_res);
            try t.expect(cur_kv >= prev_kv);
            prev_res = cur_res;
            prev_kv = cur_kv;
        }
        try t.expect(bills_policy.prefillTransientReserve(&cfg, kv_bits, 4096) > bills_policy.prefillTransientReserve(&cfg, kv_bits, 256));
        try t.expect(bills_policy.prefillTransientReserveAtKv(&cfg, kv_bits, 4096, 4096) > bills_policy.prefillTransientReserveAtKv(&cfg, kv_bits, 256, 4096));

        // FP8-trunk Qwen4 checkpoint: NAX+INT8 credits fused `gdn_out`/`attn_o`/`down` in `fp8Scratch`.
        var fp8_cfg = cfg;
        fp8_cfg.fp8_block128_trunk = true;
        fp8_cfg.quant_bits = 8;
        fp8_cfg.affine_prefill = .{};
        fp8_int8.shared().block_override = false;
        const fp8_off = qwen4_bill.fp8Scratch(&fp8_cfg, 1024).?;
        fp8_int8.shared().block_override = true;
        const fp8_on = qwen4_bill.fp8Scratch(&fp8_cfg, 1024).?;
        try t.expect(fp8_on > 0 and fp8_on < fp8_off);
    }
}

test "a thought point is one more checkpoint state in the bill: every Qwen request" {
    const t = std.testing;
    const saved = .{ launch_state.shared().ssm_checkpoint_stride, launch_state.shared().ssm_checkpoint_max, launch_state.shared().prefix_cache_disk_flag, launch_state.shared().prefix_cache_mem_flag };
    defer {
        launch_state.shared().ssm_checkpoint_stride = saved[0];
        launch_state.shared().ssm_checkpoint_max = saved[1];
        launch_state.shared().prefix_cache_disk_flag = saved[2];
        launch_state.shared().prefix_cache_mem_flag = saved[3];
    }
    launch_state.shared().ssm_checkpoint_stride = 256;
    launch_state.shared().ssm_checkpoint_max = 16;
    launch_state.shared().prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 12 << 30, .source = .flag };
    launch_state.shared().prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };

    var qwen = try model_parse.parseConfigFromJson(t.allocator, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
    defer qwen.deinit(t.allocator);
    qwen.expert_layout = .trellis_k4;
    const q_per = qwen.ssmCheckpointBytes() +| qwen.pleCheckpointBytes();
    try t.expect(q_per > 0);
    try t.expectEqual(q_per, bills_policy.thoughtPointBytes(&qwen, .{ .thought = true }));
    try t.expectEqual(@as(u64, 0), bills_policy.thoughtPointBytes(&qwen, .{}));
    const q_terms = prefillRequestTerms(&qwen, 4096, 1024, 8, 512, .{ .thought = true });
    try t.expectEqual(bills_ledger.retainedSsmCheckpointBytes(&qwen, 4096, 0, 512) + q_per, q_terms.checkpoint_bytes);
    try t.expectEqual(bills_ledger.retainedSsmCheckpointBytes(&qwen, 4096, 0, 512), prefillRequestTerms(&qwen, 4096, 1024, 8, 512, .{}).checkpoint_bytes);
    launch_state.shared().ssm_checkpoint_stride = 0;
    try t.expectEqual(@as(u64, 0), bills_policy.thoughtPointBytes(&qwen, .{ .thought = true }));
}
