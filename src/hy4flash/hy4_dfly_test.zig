//! DFly2 (part 1x) on the tiny: `HY4_BF16_TINY_STQ` (beamster test-fixtures/hy4-bf16-tiny-stq), whose drafter tensors
//! are random in the release's names and shapes. A random drafter drafts near-misses; what these hold is what any
//! drafter's machinery must. That rounds of it give the serial run's tokens is the served contract's
//! ("cooler contract: a served Hy4 STQ request with DFly2 says its serial tokens greedy and seeded").
const std = @import("std");
const testing = std.testing;
const mlx = @import("../mlx.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const hy4_config = @import("hy4_config.zig");
const hy4_model = @import("hy4_model.zig");
const hy4_dfly = @import("hy4_dfly.zig");
const hy4_held = @import("hy4_held.zig");
const spec_dispatch = @import("../arch/spec_dispatch.zig");
const expectError = @import("../test_expect.zig").expectError;
const Arr = mlx.mlx_array;

const Fixture = struct {
    w: model_weights.Weights,
    config: hy4_config.Config,

    fn open(s: mlx.mlx_stream) !Fixture {
        hy4_held.releaseHeld();
        const dir = std.mem.span(std.c.getenv("HY4_BF16_TINY_STQ") orelse return error.SkipZigTest);
        const a = testing.allocator;
        var f: Fixture = .{ .w = model_weights.Weights.init(a), .config = undefined };
        errdefer f.w.deinit();
        const path = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
        defer a.free(path);
        const own_was = mlx.engine.own_weights;
        if (mlx.engine.isStream(s)) mlx.engine.own_weights = true;
        defer mlx.engine.own_weights = own_was;
        try model_weights.loadSafetensorsFile(a, &f.w, path.ptr, s, true);
        const io = std.Io.Threaded.global_single_threaded.io();
        var d = try std.Io.Dir.openDirAbsolute(io, dir, .{});
        defer d.close(io);
        const text = try d.readFileAlloc(io, "config.json", a, .limited(1 << 20));
        defer a.free(text);
        f.config = try hy4_config.parseText(text);
        return f;
    }
};

fn engineOn() bool {
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    return was;
}

fn argmaxLast(o: *Ops, logits: Arr) !u32 {
    const t = mlx.getShape(logits)[0];
    const am = try o.slot();
    try mlx.check(mlx.mlx_argmax_axis(am, try o.slice(logits, 0, t - 1, t), 1, false, o.s));
    const v = try o.contiguous(try o.cast(am.*, .uint32));
    try mlx.check(mlx.mlx_array_eval(v));
    return mlx.mlx_array_data_uint32(v).?[0];
}

fn prompt(vocab: u32) [24]u32 {
    var ids: [24]u32 = undefined;
    var r = std.Random.DefaultPrng.init(0xdf1);
    for (&ids) |*d| d.* = r.random().uintLessThan(u32, vocab - 1) + 1;
    return ids;
}

test "hy4 dfly probe: the acceptance probe scores a block at every k-th position whose drafts the greedy run covers, and leaves the model reset (HY4_BF16_TINY_STQ)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = engineOn();
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var f = try Fixture.open(es);
    defer f.w.deinit();
    const ids = prompt(f.config.vocab);
    const m = try hy4_model.Model.init(a, f.config, &f.w, es);
    defer m.deinit();
    var d = try hy4_dfly.Drafter.init(a, m, &f.w);
    defer d.deinit();
    var tally: hy4_dfly.Tally = .{};
    // 16 greedy tokens drafted at 0, 3, .., 15: the blocks at 0 to 9 have their 5 drafts' tokens behind them.
    try hy4_dfly.probe(&d, m, &ids, 16, 3, &tally);
    try testing.expectEqual(@as(usize, 4), tally.blocks);
    try testing.expectEqual(@as(usize, 4), tally.reached[0]);
    try testing.expectEqual(@as(usize, 0), m.req().pos);
    try testing.expectEqual(@as(usize, 0), m.req().history.items.len);
}

test "hy4 dfly: a draft whose confidence rows cannot be read to the host leaves nothing allocated" {
    const a = testing.allocator;
    const ids = try a.alloc(u32, 3);
    defer a.free(ids);
    const best = [_]u32{ 7, 8 };
    try expectError(error.HostRead, hy4_dfly.hostDraft(a, ids, &best, null));
}

fn openStq(a: std.mem.Allocator, dir: []const u8, s: mlx.mlx_stream) !struct {
    w: model_weights.Weights,
    config: hy4_config.Config,
    quant: @import("hy4_stq.zig").Quant,
} {
    const hy4_stq = @import("hy4_stq.zig");
    var w = model_weights.Weights.init(a);
    errdefer w.deinit();
    for ([_][]const u8{
        "model-globals",
        "model-trunk-00",
        "model-trunk-01",
        "model-trunk-02",
        "model-trunk-03",
        "model-trunk-04",
        "model-trunk-05",
        "model-layer-01",
        "model-layer-02",
        "model-layer-03",
        "model-layer-04",
        "model-layer-05",
        "model-dfly",
    }) |shard| {
        const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}.safetensors", .{ dir, shard }, 0);
        defer a.free(path);
        const own_was = mlx.engine.own_weights;
        if (mlx.engine.isStream(s)) mlx.engine.own_weights = true;
        defer mlx.engine.own_weights = own_was;
        try model_weights.loadSafetensorsFile(a, &w, path.ptr, s, true);
    }
    const io = std.Io.Threaded.global_single_threaded.io();
    var d = try std.Io.Dir.openDirAbsolute(io, dir, .{});
    defer d.close(io);
    const text = try d.readFileAlloc(io, "config.json", a, .limited(1 << 20));
    defer a.free(text);
    return .{
        .w = w,
        .config = try hy4_config.parseText(text),
        .quant = try hy4_stq.parseQuantText(a, text),
    };
}

test "hy4 dfly: a draft waits for the GPU once across all slots (HY4_BF16_TINY_STQ, HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = engineOn();
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    {
        var f = try Fixture.open(es);
        defer f.w.deinit();
        const ids = prompt(f.config.vocab);
        const m = try hy4_model.Model.init(a, f.config, &f.w, es);
        defer m.deinit();
        var d = try hy4_dfly.Drafter.init(a, m, &f.w);
        defer d.deinit();
        const t1 = try argmaxLast(&o, try o.own(try m.forwardReadout(&ids, .last)));
        const before = mlx.engine.stats().waits;
        var b = try d.draft(m, t1);
        defer b.deinit();
        const waits = mlx.engine.stats().waits - before;
        try testing.expectEqual(@as(u64, 1), waits);
    }
    {
        const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
        var f = try openStq(a, dir, es);
        defer f.w.deinit();
        const ids = prompt(f.config.vocab);
        const m = try hy4_model.Model.initWith(a, f.config, &f.w, es, .{ .dir = dir, .quant = f.quant });
        defer m.deinit();
        var d = try hy4_dfly.Drafter.init(a, m, &f.w);
        defer d.deinit();
        const t1 = try argmaxLast(&o, try o.own(try m.forwardReadout(&ids, .last)));
        const before = mlx.engine.stats().waits;
        var b = try d.draft(m, t1);
        defer b.deinit();
        const waits = mlx.engine.stats().waits - before;
        try testing.expectEqual(@as(u64, 1), waits);
    }
}

test "hy4 dfly: a plain round of a DFly2 request makes no more launches, waits or ring copies than a plain decode step and pipelines one step in flight like plain decode (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const contract = @import("../cooler_contract_test.zig");
    const hy4_contract = @import("hy4_contract.zig");
    const arch_handle = @import("../arch/handle.zig");
    const arch_sched = @import("../arch/sched.zig");
    const Tokenizer = @import("../text/tokenizer.zig").Tokenizer;
    const io = std.Io.Threaded.global_single_threaded.io();
    const h = try hy4_held.acquire(.stq_openLight);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const p = ids[0..24];
    const Run = struct { dispatches: u64, waits: u64, submits: u64, kicks: u64, handovers: u64, updates_copied: u64, pool_bytes_delta: i64, in_flight: usize, toks: [4]u32 };
    const dfly: Run = blk: {
        const ld = h.ld;
        const turn = arch_handle.turnFor(ld.h, &ld.config);
        defer turn.end();
        defer arch_sched.endRequest(&ld.config);
        var tok = Tokenizer.initEmpty(a);
        defer tok.deinit();
        try ld.xfm.resetCache();
        var gen = try @import("../prefill_job.zig").initWithOptions(io, a, ld.xfm, &tok, p, 12, .{ .temperature = 0.0 }, &.{}, .{ .drafter_enabled = true });
        defer gen.deinit(a);
        gen.drafter_policy.gate.mode = .plain;
        gen.drafter_policy.gate.plain_tokens = 4;
        if (try spec_dispatch.nextDrafterRound(&gen, a)) |r| a.free(r.tokens);
        if (try spec_dispatch.nextDrafterRound(&gen, a)) |r| a.free(r.tokens);
        const s0 = mlx.engine.stats();
        var toks: [4]u32 = undefined;
        var in_flight: usize = 0;
        for (&toks) |*t| {
            const r = (try spec_dispatch.nextDrafterRound(&gen, a)).?;
            t.* = r.tokens[0];
            a.free(r.tokens);
            if (gen.pending != null and gen.ctx.cache.step == p.len + gen.completion_tokens + 1) in_flight += 1;
        }
        try testing.expectEqual(@as(u64, 6), gen.drafter_stats.plain);
        const s1 = mlx.engine.stats();
        break :blk .{
            .dispatches = s1.dispatches - s0.dispatches,
            .waits = s1.waits - s0.waits,
            .submits = s1.submits - s0.submits,
            .kicks = s1.kicks - s0.kicks,
            .handovers = s1.handovers - s0.handovers,
            .updates_copied = s1.updates_copied - s0.updates_copied,
            .pool_bytes_delta = @as(i64, @intCast(s1.pool_bytes)) - @as(i64, @intCast(s0.pool_bytes)),
            .in_flight = in_flight,
            .toks = toks,
        };
    };
    const dir = try a.dupe(u8, h.dir);
    defer a.free(dir);
    hy4_held.releaseHeld();
    const plain: Run = blk: {
        var ld: contract.Load = undefined;
        try ld.prepare(hy4_contract, dir, true);
        ld.config.stream_mtp_head = false;
        try ld.loadLight(dir);
        defer _ = ld.close();
        const turn = arch_handle.turnFor(ld.h, &ld.config);
        defer turn.end();
        defer arch_sched.endRequest(&ld.config);
        var tok = Tokenizer.initEmpty(a);
        defer tok.deinit();
        try ld.xfm.resetCache();
        var gen = try @import("../prefill_job.zig").initWithOptions(io, a, ld.xfm, &tok, p, 12, .{ .temperature = 0.0 }, &.{}, .{});
        defer gen.deinit(a);
        _ = try gen.next(a);
        _ = try gen.next(a);
        const s0 = mlx.engine.stats();
        var toks: [4]u32 = undefined;
        var in_flight: usize = 0;
        for (&toks) |*t| {
            t.* = (try gen.next(a)).?;
            if (gen.pending != null and gen.ctx.cache.step == p.len + gen.completion_tokens + 1) in_flight += 1;
        }
        const s1 = mlx.engine.stats();
        break :blk .{
            .dispatches = s1.dispatches - s0.dispatches,
            .waits = s1.waits - s0.waits,
            .submits = s1.submits - s0.submits,
            .kicks = s1.kicks - s0.kicks,
            .handovers = s1.handovers - s0.handovers,
            .updates_copied = s1.updates_copied - s0.updates_copied,
            .pool_bytes_delta = @as(i64, @intCast(s1.pool_bytes)) - @as(i64, @intCast(s0.pool_bytes)),
            .in_flight = in_flight,
            .toks = toks,
        };
    };
    errdefer std.debug.print("hy4 dfly plain step: plain(dispatches={d}, waits={d}, submits={d}, kicks={d}, handovers={d}, updates_copied={d}, pool_delta={d}, in_flight={d}) vs dfly(dispatches={d}, waits={d}, submits={d}, kicks={d}, handovers={d}, updates_copied={d}, pool_delta={d}, in_flight={d})\n", .{
        plain.dispatches, plain.waits, plain.submits, plain.kicks, plain.handovers, plain.updates_copied, plain.pool_bytes_delta, plain.in_flight,
        dfly.dispatches,  dfly.waits,  dfly.submits,  dfly.kicks,  dfly.handovers,  dfly.updates_copied,  dfly.pool_bytes_delta,  dfly.in_flight,
    });
    try testing.expectEqualSlices(u32, &plain.toks, &dfly.toks);
    try testing.expectEqual(@as(usize, 4), plain.in_flight);
    try testing.expectEqual(plain.in_flight, dfly.in_flight);
    try testing.expectEqual(plain.waits, dfly.waits);
    try testing.expect(dfly.updates_copied <= plain.updates_copied);
    try testing.expect(dfly.dispatches <= plain.dispatches);
    try testing.expect(dfly.handovers <= plain.handovers);
    // Exclude hardware-timing early kicks (`gpuIdle()` in `pass.zig`), which depend on whether the GPU finishes
    // a pass before the CPU schedules the next dispatch; all deterministic submits (handovers, freed/bound kicks,
    // wait commits) must stay bounded by plain decode.
    try testing.expect(dfly.submits - dfly.kicks <= plain.submits - plain.kicks);
}

test "hy4 dfly: a plain stretch hands over fresh hidden and picks to the retrial draft round (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const contract = @import("../cooler_contract_test.zig");
    const hy4_contract = @import("hy4_contract.zig");
    const arch_handle = @import("../arch/handle.zig");
    const arch_sched = @import("../arch/sched.zig");
    const Tokenizer = @import("../text/tokenizer.zig").Tokenizer;
    const io = std.Io.Threaded.global_single_threaded.io();
    const h = try hy4_held.acquire(.stq_openLight);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const p = ids[0..24];
    const ld = h.ld;
    var want = try contract.serial(ld, p, 12, .{ .temperature = 0.0 });
    defer want.deinit(a);
    const turn = arch_handle.turnFor(ld.h, &ld.config);
    defer turn.end();
    defer arch_sched.endRequest(&ld.config);
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    try ld.xfm.resetCache();
    var gen = try @import("../prefill_job.zig").initWithOptions(io, a, ld.xfm, &tok, p, 12, .{ .temperature = 0.0 }, &.{}, .{ .drafter_enabled = true });
    defer gen.deinit(a);
    gen.drafter_policy.gate.mode = .plain;
    gen.drafter_policy.gate.retrial = 6;
    gen.drafter_policy.gate.plain_tokens = 0;
    gen.drafter_policy.gate.ms = 1000;
    gen.drafter_policy.gate.tokens = 1;
    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(a);
    while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
        defer a.free(r.tokens);
        try got.appendSlice(a, r.tokens);
    }
    try testing.expectEqualSlices(u32, want.items, got.items);
    try testing.expect(gen.drafter_stats.plain >= 6);
    try testing.expect(gen.drafter_stats.rounds > gen.drafter_stats.plain);
}

test "hy4 bill: on a load that drafts, the closed-form terms at a request's reach hold the blocks reserveFor makes for it, drafting or not, at 8 and 16 bits (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const arch = @import("arch.zig");
    const arch_handle = @import("../arch/handle.zig");
    const arch_sched = @import("../arch/sched.zig");
    const h = try hy4_held.acquire(.stq_openLight);
    const ld = h.ld;
    const seq: u64 = 500;
    const max_tokens: u32 = 100;
    const chunk: u64 = 512;
    const turn = arch_handle.turnFor(ld.h, &ld.config);
    defer turn.end();
    defer arch_sched.endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    try testing.expect(arch.drafterOn(&ld.config));
    try testing.expect(m.keep_hidden);
    for ([_]u64{ 8, 16 }) |kv| {
        m.reset();
        m.req().kv = if (kv == 8) .engine_default else .dense;
        const end = seq + max_tokens;
        try m.reserveFor(@intCast(end));
        const held = @import("hy4_prefix.zig").heldBytes(m, null);
        const terms = @import("hy4_ledger.zig").ledgerTerms(&ld.config, kv, chunk).?;
        errdefer std.debug.print("[hy4-bill] kv{d}: reserveFor({d}) holds {d} B, the terms {d} B\n", .{ kv, end, held, terms.at(end) });
        try testing.expect(held <= terms.at(end));
    }
}

test "hy4: a load keeps an Engram row cache when headroom allows, so a repeated request hits RAM instead of the shard (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const hy4_contract = @import("hy4_contract.zig");
    const arch_handle = @import("../arch/handle.zig");
    const arch_sched = @import("../arch/sched.zig");
    // Start from a fresh RowCache so earlier tests sharing `.stq_openLight` do not pre-fill the tiny
    // 420-row (52x8-way) cache's sets and trigger the 2-hit doorkeeper on the first pass of this request.
    hy4_held.releaseHeld();
    const h = try hy4_held.acquire(.stq_openLight);
    const ids = try hy4_contract.prompt(a, h.dir);
    defer a.free(ids);
    const ld = h.ld;
    const m = ld.xfm.arch_state.hy4flash.model.?;
    const cap_rows = @import("hy4_config.zig").engramCacheRowsCap(@import("hy4_ledger.zig").engramCacheRamBytes(&ld.config));
    var reads = std.atomic.Value(u64).init(0);
    var tables: usize = 0;
    var cached_tables: usize = 0;
    for (m.engram_store) |*e| if (e.disk) |*d| {
        if (cap_rows >= 8 and d.rows >= 8) {
            try testing.expect(d.cache != null);
            cached_tables += 1;
        }
        d.rows_read = &reads;
        tables += 1;
    };
    defer for (m.engram_store) |*e| if (e.disk) |*d| {
        d.rows_read = null;
    };
    try testing.expect(tables > 0);
    const turn = arch_handle.turnFor(ld.h, &ld.config);
    defer turn.end();
    defer arch_sched.endRequest(&ld.config);
    var got = try hy4_contract.specTokens(a, ld.xfm, ids[0..8], 4);
    defer got.deinit(a);
    const first = reads.load(.monotonic);
    var again = try hy4_contract.specTokens(a, ld.xfm, ids[0..8], 4);
    defer again.deinit(a);
    const second = reads.load(.monotonic) - first;
    errdefer std.debug.print("hy4: the same request read {d} then {d} Engram rows from the shard (cached_tables={d})\n", .{ first, second, cached_tables });
    try testing.expect(first > 0);
    if (cached_tables == tables) {
        try testing.expectEqual(@as(u64, 0), second);
    }
}

test "hy4 dfly: a resident load keeps DFly2 by default where the pack ships it and drops it under mtp off (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const arch = @import("arch.zig");
    const hy4_load = @import("hy4_load.zig");
    const model_load_settings = @import("../model_load/settings.zig");
    const trunk_mod = @import("../trunk.zig");
    hy4_held.releaseHeld();
    var cfg = try model_parse.parseConfig(io, a, dir);
    defer cfg.deinit(a);
    cfg.expert_source_dir = try a.dupe(u8, dir);
    const mtp = model_load_settings.mtpChoiceFor(null, &cfg);
    try testing.expect(mtp.on);
    const billed_on = (try hy4_load.residentLoadBytes(io, a, dir, &cfg, false, true)).?;
    const billed_off = (try hy4_load.residentLoadBytes(io, a, dir, &cfg, false, false)).?;
    try testing.expect(billed_on > billed_off);
    const ships = hy4_load.shipsHead(io, a, dir);
    var load_cfg = cfg;
    load_cfg.stream_mtp_head = (try model_load_settings.residentHead(mtp, ships)).kept;
    try testing.expect(arch.drafterOn(&load_cfg));
    var off_cfg = cfg;
    off_cfg.overrides.mtp = false;
    off_cfg.stream_mtp_head = (try model_load_settings.residentHead(model_load_settings.mtpChoiceFor(null, &off_cfg), ships)).kept;
    try testing.expect(!arch.drafterOn(&off_cfg));
    var w = try model_weights.loadWeightsForConfig(io, a, dir, &load_cfg, false);
    defer w.deinit();
    var xfm = try trunk_mod.Trunk.init(io, a, load_cfg, &w);
    defer xfm.deinit();
    try testing.expect(xfm.arch_state.hy4flash.drafter != null);
}

test "hy4 dfly: coolerPipelineScope distinguishes DFly2 on vs off (HY4_STQ_TINY)" {
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const arch = @import("arch.zig");
    var cfg_off = try model_parse.parseConfig(io, a, dir);
    defer cfg_off.deinit(a);
    cfg_off.expert_streaming = true;
    cfg_off.stream_mtp_head = false;
    var cfg_on = cfg_off;
    cfg_on.stream_mtp_head = true;
    const scope_off = arch.coolerPipelineScope(&cfg_off);
    const scope_on = arch.coolerPipelineScope(&cfg_on);
    errdefer std.debug.print("hy4 coolerPipelineScope: off={s} on={s}\n", .{ scope_off, scope_on });
    try testing.expect(!std.mem.eql(u8, &scope_off, &scope_on));
    var res_on = cfg_off;
    res_on.expert_streaming = false;
    res_on.stream_mtp_head = true;
    var res_off = res_on;
    res_off.stream_mtp_head = false;
    try testing.expect(!std.mem.eql(u8, &arch.coolerPipelineScope(&res_off), &arch.coolerPipelineScope(&res_on)));
}

test "hy4 bill: warmNeedBytes and warmRequestBill bill Hy4 DFly2 warm request with drafting on" {
    const bills = @import("../billing/root.zig");
    const bills_policy = @import("../billing/policy.zig");
    const bills_mlx = @import("../billing/legacy_mlx.zig");
    const c = try hy4_config.parseText(hy4_config.release_config);
    var mc = @import("../model.zig").ModelConfig{
        .model_type = "hy_v4_flash",
        .hy4flash = c,
        .stream_mtp_head = true,
        .expert_streaming = true,
        .vocab_size = c.vocab,
        .hidden_size = c.dim,
        .num_hidden_layers = c.layers,
    };
    const floor: u64 = bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1];
    var plain = mc;
    plain.stream_mtp_head = false;
    const bill_plain = bills.warmRequestBill(&plain, 8, floor, false);
    const bill_off = bills.warmRequestBill(&mc, 8, floor, false);
    const bill_on = bills.warmRequestBill(&mc, 8, floor, true);
    const warm_need = bills_mlx.warmNeedBytes(&mc);
    errdefer std.debug.print("hy4 release floor=512: warmRequestBill(no DFly2)={d} MB, (DFly2, mtp=false)={d} MB, (DFly2, mtp=true)={d} MB, warmNeedBytes={d} MB\n", .{
        bill_plain >> 20, bill_off >> 20, bill_on >> 20, warm_need >> 20,
    });
    // A load that drafts holds its drafting blocks for a request that does not draft (D56); a round adds its rows.
    try testing.expect(bill_off > bill_plain);
    try testing.expect(bill_on >= bill_off);
    try testing.expect(warm_need >= bill_on);
}

test "hy4 bill: a 3-slot streamed load's ledger lines hold what it holds after each served request, plain and drafting (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const contract = @import("../cooler_contract_test.zig");
    const hy4_contract = @import("hy4_contract.zig");
    const static_bill = @import("../billing/static_bill.zig");
    hy4_held.releaseHeld();
    var ld: contract.Load = undefined;
    try ld.prepare(hy4_contract, dir, true);
    // Three slots a layer: every layer streams, so the requests run the group path and the cache's misses.
    ld.config.expert_cache_bytes = 3 * @as(u64, ld.config.hy4flash.?.layers) * 26_112;
    try ld.loadLight(dir);
    defer _ = ld.close();
    defer static_bill.close(&ld.config);
    try testing.expect(ld.xfm.expert_stream.?.residentRoute(1) == null);
    const l = ld.config.static_ledger.?;
    const ids = try hy4_contract.prompt(a, dir);
    defer a.free(ids);
    var sv: contract.Served = undefined;
    try sv.init(&ld, dir);
    defer sv.deinit();
    for ([_]struct { drafting: bool, len: usize }{ .{ .drafting = false, .len = 24 }, .{ .drafting = true, .len = 40 } }) |case| {
        var from: u32 = 0;
        var got = try sv.requestWith(ids[0..case.len], 6, .{ .temperature = 0.0 }, case.drafting, &from);
        got.deinit(a);
        mlx.engine.close();
        const s = l.snapshot();
        const lines = s.committed - s.of(.margin) - s.of(.host) - s.of(.media) - s.of(.pipelines);
        errdefer std.debug.print("hy4 bill: after a served request (drafting {}, {d} tokens): the lines hold {d} B, the engine {d} B\n", .{ case.drafting, case.len, lines, ld.before.heldSince() });
        try testing.expectEqual(lines, ld.before.heldSince());
    }
}

test "R4P-04 hy4 plan: runDraftLimit and runDraftBatch on KV mismatch run inside wide arena under sealed pool (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const contract = @import("../cooler_contract_test.zig");
    const hy4_contract = @import("hy4_contract.zig");
    const hy4_plan = @import("hy4_plan.zig");
    const KVQuantConfig = @import("../kv_quant.zig").KVQuantConfig;

    hy4_held.releaseHeld();
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    var ld: contract.Load = undefined;
    try ld.prepare(hy4_contract, dir, true);
    try ld.load(dir);
    defer ld.discard();

    const m = ld.xfm.arch_state.hy4flash.model orelse return error.SkipZigTest;
    const d = if (ld.xfm.arch_state.hy4flash.drafter) |*dr| dr else return error.SkipZigTest;
    const plan_kv = KVQuantConfig.engine_default;
    const p = try hy4_plan.record(m, testing.allocator, 64, d, plan_kv, null, 0);
    defer {
        m.plans = null;
        p.deinit(testing.allocator);
    }
    m.plans = p;
    try hy4_plan.makeArena(m, p, 32);

    const alt_kv: KVQuantConfig = if (!p.kv.isQuant()) KVQuantConfig.affine(8) else KVQuantConfig.dense;
    const prev_keep = m.keep_hidden;
    m.keep_hidden = true;
    defer m.keep_hidden = prev_keep;

    var req0 = try hy4_model.Request.init(testing.allocator, 0);
    defer req0.deinit();
    var req1 = try hy4_model.Request.init(testing.allocator, 0);
    defer req1.deinit();
    req0.kv = alt_kv;
    req1.kv = alt_kv;
    for ([_]*hy4_model.Request{ &req0, &req1 }) |rq| {
        const lent = m.lend(rq);
        defer lent.end();
        try m.reserveFor(32);
        try m.makeRequestLogits(rq);
    }

    const prev_gate = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(prev_gate) catch {};
    const ref0 = core.pool_refusals;

    for ([_]*hy4_model.Request{ &req0, &req1 }) |rq| {
        const lent = m.lend(rq);
        defer lent.end();
        const pre_lg = try hy4_plan.run(m, &.{ 1, 2, 3, 4 }, null, .last);
        try mlx.check(mlx.mlx_array_eval(pre_lg));
        _ = mlx.mlx_array_free(pre_lg);
    }

    {
        const lent = m.lend(&req0);
        defer lent.end();
        var drafted = try hy4_plan.runDraftLimit(m, d, 5, 2);
        defer drafted.deinit();
    }

    var batch_out: [2]@import("hy4_dfly.zig").Drafter.Draft = undefined;
    try hy4_plan.runDraftBatch(m, d, &.{ &req0, &req1 }, &.{ 5, 6 }, 2, &batch_out);
    defer for (&batch_out) |*b| b.deinit();
    try testing.expectEqual(ref0, core.pool_refusals);
}

test "R4P-08 hy4 plan: envelopeKeyFor invalidates on expert_plan.pick_tolerance toggle (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const contract = @import("../cooler_contract_test.zig");
    const hy4_contract = @import("hy4_contract.zig");
    const hy4_plan = @import("hy4_plan.zig");
    const manifest = @import("../pipeline_manifest.zig");
    const KVQuantConfig = @import("../kv_quant.zig").KVQuantConfig;
    const expert_plan = @import("../expert_plan.zig");

    hy4_held.releaseHeld();
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    var ld: contract.Load = undefined;
    try ld.prepare(hy4_contract, dir, true);
    try ld.load(dir);
    defer ld.discard();

    const m = ld.xfm.arch_state.hy4flash.model orelse return error.SkipZigTest;
    const d = if (ld.xfm.arch_state.hy4flash.drafter) |*dr| dr else null;
    const mk: manifest.Key = .{ .scope = @splat('a'), .build = @splat('b') };

    const saved_tol = expert_plan.pick_tolerance;
    defer expert_plan.pick_tolerance = saved_tol;
    expert_plan.pick_tolerance = 0;
    const k_tol0 = hy4_plan.envelopeKeyFor(mk, m, 256, d, KVQuantConfig.engine_default, false, 0, 0, 8, false);
    expert_plan.pick_tolerance = 0.1;
    const k_tol1 = hy4_plan.envelopeKeyFor(mk, m, 256, d, KVQuantConfig.engine_default, false, 0, 0, 8, false);
    try testing.expect(!std.mem.eql(u8, &k_tol0, &k_tol1));
}

test "R5A-02b hy4 plan: runDraftBatch falls back to serial when p.joined <= 2 instead of narrow scratch WideFull (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const contract = @import("../cooler_contract_test.zig");
    const hy4_contract = @import("hy4_contract.zig");
    const hy4_plan = @import("hy4_plan.zig");
    const KVQuantConfig = @import("../kv_quant.zig").KVQuantConfig;

    hy4_held.releaseHeld();
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    var ld: contract.Load = undefined;
    try ld.prepare(hy4_contract, dir, true);
    ld.config.test_skip_warm = true;
    try ld.load(dir);
    defer ld.discard();

    const m = ld.xfm.arch_state.hy4flash.model orelse return error.SkipZigTest;
    const d = if (ld.xfm.arch_state.hy4flash.drafter) |*dr| dr else return error.SkipZigTest;
    const plan_kv = KVQuantConfig.engine_default;

    const p = try hy4_plan.record(m, testing.allocator, 64, d, plan_kv, null, 2);
    defer {
        m.plans = null;
        p.deinit(testing.allocator);
    }
    m.plans = p;
    try hy4_plan.makeArena(m, p, 32);

    const prev_keep = m.keep_hidden;
    m.keep_hidden = true;
    defer m.keep_hidden = prev_keep;

    var reqs: [12]hy4_model.Request = undefined;
    var made: usize = 0;
    defer for (reqs[0..made]) |*r| r.deinit();
    var ptrs: [12]*hy4_model.Request = undefined;
    for (0..12) |i| {
        reqs[i] = try hy4_model.Request.init(testing.allocator, 0);
        made = i + 1;
        reqs[i].kv = plan_kv;
        ptrs[i] = &reqs[i];
        const lent = m.lend(&reqs[i]);
        defer lent.end();
        try m.reserveFor(64);
        try m.makeRequestLogits(&reqs[i]);
        const pre_lg = try hy4_plan.run(m, &.{ 1, 2, 3, 4 }, null, .last);
        try mlx.check(mlx.mlx_array_eval(pre_lg));
        _ = mlx.mlx_array_free(pre_lg);
    }

    const prev_gate = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(prev_gate) catch {};
    const ref0 = core.pool_refusals;

    var batch_out: [12]hy4_dfly.Drafter.Draft = undefined;
    const t1s = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    try hy4_plan.runDraftBatch(m, d, &ptrs, &t1s, 4, &batch_out);
    defer for (&batch_out) |*b| b.deinit();
    try testing.expectEqual(ref0, core.pool_refusals);
}
