// Unit tests for src/billing/policy.zig.
const std = @import("std");
const arch_config = @import("../arch/config.zig");
const cooler_side = @import("../cooler_side.zig");
const model_mod = @import("../model.zig");
const prefix_cache_mod = @import("../prefix_cache.zig");
const disk_placement = @import("../disk_placement.zig");
const pool_class = @import("../tensor/pool_class.zig");
const launch_state = @import("../server_state.zig");
const bills_machine = @import("machine.zig");
const test_note = @import("../test_note.zig");
const policy = @import("policy.zig");
const testing = std.testing;
const BILL_MARGIN_BYTES = policy.BILL_MARGIN_BYTES;
const DiskAsk = policy.DiskAsk;
const RamAsk = policy.RamAsk;
const WarmPrefix = policy.WarmPrefix;
const admissionAvailable = policy.admissionAvailable;
const autoContextFrom = policy.autoContextFrom;
const billedFillPeakBytes = policy.billedFillPeakBytes;
const clampedPrefixCacheMem = policy.clampedPrefixCacheMem;
const contextForBudget = policy.contextForBudget;
const contextKvHold = policy.contextKvHold;
const ctxCacheShare = policy.ctxCacheShare;
const defaultPrefixCacheAsk = policy.defaultPrefixCacheAsk;
const defaultPrefixCacheAskFor = policy.defaultPrefixCacheAskFor;
const diskAskFor = policy.diskAskFor;
const effectiveSsmCheckpointStride = policy.effectiveSsmCheckpointStride;
const expertStreamingGateBytes = policy.expertStreamingGateBytes;
const gateEstimateBytes = policy.gateEstimateBytes;
const hotCacheDisabledLine = policy.hotCacheDisabledLine;
const kvBytesPerTokenAtBits = policy.kvBytesPerTokenAtBits;
const loadStagingBytes = policy.loadStagingBytes;
const manualContext = policy.manualContext;
const memoryContextForMargined = policy.memoryContextForMargined;
const pooledCacheBytes = policy.pooledCacheBytes;
const prefillFfnWidth = policy.prefillFfnWidth;
const ramAskFor = policy.ramAskFor;
const ramTierOn = policy.ramTierOn;
const residentWeightBytes = policy.residentWeightBytes;
const resolvedContextForLoad = policy.resolvedContextForLoad;
const resolvedPrefixCacheMemFor = policy.resolvedPrefixCacheMemFor;
const safeAutoContext = policy.safeAutoContext;
const safeContextForBudget = policy.safeContextForBudget;
const ssdFirstPrefixCacheMem = policy.ssdFirstPrefixCacheMem;
const staticLedgerSsdIdleMem = policy.staticLedgerSsdIdleMem;

test "effectiveSsmCheckpointStride: either tier preserves stride, both tiers off disables checkpoints" {
    try std.testing.expectEqual(@as(u32, 256), effectiveSsmCheckpointStride(256, true, 4 << 30));
    try std.testing.expectEqual(@as(u32, 256), effectiveSsmCheckpointStride(256, true, 0));
    try std.testing.expectEqual(@as(u32, 256), effectiveSsmCheckpointStride(256, false, 4 << 30));
    try std.testing.expectEqual(@as(u32, 0), effectiveSsmCheckpointStride(256, false, 0));
    try std.testing.expectEqual(@as(u32, 0), effectiveSsmCheckpointStride(0, true, 0));
}

test "the hot-cache boot line names RAM retention and the SSD tier before the attention layout" {
    const t = std.testing;
    var buf: [192]u8 = undefined;
    try t.expect(std.mem.startsWith(u8, hotCacheDisabledLine(&buf, false, false, true), "Prefix cache: OFF"));
    try t.expect(std.mem.indexOf(u8, hotCacheDisabledLine(&buf, true, false, true), "full-attention-interval") != null);
    try t.expect(std.mem.indexOf(u8, hotCacheDisabledLine(&buf, false, true, false), "disabled by scheduler") != null);
}

test "admission's headroom is the ceiling less MLX's bytes, and never wraps" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    try t.expectEqual(@as(u64, 21 * gib), admissionAvailable(100 * gib, 79 * gib));
    try t.expectEqual(@as(u64, 0), admissionAvailable(100 * gib, 101 * gib));
}

test "defaultPrefixCacheAsk: an unnamed budget holds one session at the working context, never under 2 GB" {
    const t = std.testing;
    const gb: u64 = 1024 * 1024 * 1024;
    const session: u64 = 262144 * 24576; // 262k-token qwen4_exp session, ~6 GB
    try t.expectEqual(session, defaultPrefixCacheAsk(launch_state.PREFIX_CACHE_MEM_DEFAULT, false, session));
    // A short working context keeps the old floor.
    try t.expectEqual(launch_state.PREFIX_CACHE_MEM_DEFAULT, defaultPrefixCacheAsk(launch_state.PREFIX_CACHE_MEM_DEFAULT, false, gb));
    // An operator's number stands, even one equal to the default.
    try t.expectEqual(launch_state.PREFIX_CACHE_MEM_DEFAULT, defaultPrefixCacheAsk(launch_state.PREFIX_CACHE_MEM_DEFAULT, true, session));
    try t.expectEqual(32 * gb, defaultPrefixCacheAsk(32 * gb, true, session));
    try t.expectEqual(@as(u64, 0), defaultPrefixCacheAsk(0, true, session));
    // Any other ask is someone's choice and stands.
    try t.expectEqual(256 * 1024 * 1024, defaultPrefixCacheAsk(256 * 1024 * 1024, false, session));
}

test "defaultPrefixCacheAsk: the machine's headroom still caps the defaulted ask" {
    const t = std.testing;
    const gb: u64 = 1024 * 1024 * 1024;
    const session: u64 = 262144 * 24576;
    const ask = defaultPrefixCacheAsk(launch_state.PREFIX_CACHE_MEM_DEFAULT, false, session);
    // 16 GB ceiling, 11 GB weights, 1 GB live context, 1.5 GB prefill reserve: 2.5 GB left.
    try t.expectEqual(gb * 5 / 2, clampedPrefixCacheMem(ask, 16 * gb, 11 * gb, gb, gb * 3 / 2));
    // A big machine gets the whole session.
    try t.expectEqual(session, clampedPrefixCacheMem(ask, 200 * gb, 80 * gb, gb, 2 * gb));
}

test "clampedPrefixCacheMem: the budget never exceeds what the weights leave under the ceiling" {
    const t = std.testing;
    const GB: u64 = 1 << 30;
    // The crash's numbers: 96 GB ceiling, ~70 GB weights, ~6.4 GB of 262k-ctx
    // KV, ~4 GB prefill reserve, --prefix-cache-mem 40 GB → ~15.6 GB budget.
    const crash = clampedPrefixCacheMem(40 * GB, 96 * GB, 70 * GB, 6 * GB + (400 << 20), 4 * GB);
    try t.expect(crash >= 10 * GB and crash < 16 * GB);
    // Small model with plenty of headroom: the request is untouched.
    try t.expectEqual(8 * GB, clampedPrefixCacheMem(8 * GB, 96 * GB, 20 * GB, 2 * GB, 2 * GB));
    // requested == 0 (byte cap disabled today): headroom still bounds it.
    try t.expectEqual(96 * GB - 80 * GB, clampedPrefixCacheMem(0, 96 * GB, 70 * GB, 6 * GB, 4 * GB));
    // No headroom at all: never 0 — initWithMem reads 0 as "no byte cap".
    try t.expectEqual(@as(u64, 1), clampedPrefixCacheMem(40 * GB, 64 * GB, 70 * GB, 6 * GB, 4 * GB));
}

test "a default context is served when the margined bill admits it, else the margined memory ceiling" {
    const t = std.testing;
    const dflt: u32 = 1_000_000;
    // The margined memory context reaches the default: it is served whole.
    const reach = memoryContextForMargined(dflt);
    try t.expect(safeAutoContext(reach) >= dflt);
    try t.expectEqual(dflt, autoContextFrom(reach, 1_048_576, dflt));
    try t.expectEqual(dflt, autoContextFrom(4_000_000, 1_048_576, dflt));
    // Just below it, and at the checkpoint's window, the margined memory value stands, never the default.
    const below = reach - 6 * 1024;
    try t.expect(safeAutoContext(below) < dflt);
    try t.expectEqual(safeAutoContext(below), autoContextFrom(below, 1_048_576, dflt));
    try t.expectEqual(@as(u32, 974_848), autoContextFrom(1_048_576, 1_048_576, dflt));
    try t.expectEqual(safeAutoContext(390_144), autoContextFrom(390_144, 1_048_576, dflt));
    // Another architecture has no default: the margin applies as before.
    try t.expectEqual(@as(u32, 974_848), autoContextFrom(1_048_576, 1_048_576, 0));
    // The same relation on the load-time bill, so the bill covers what is advertised.
    const MiB: u64 = 1 << 20;
    const roomy = resolvedContextForLoad(0, 0, 4_000_000 * MiB, 0, 0, 0, 890, 1_048_576, dflt);
    try t.expectEqual(dflt, roomy);
    try t.expectEqual(@as(u32, 1_048_576), resolvedContextForLoad(0, 0, 4_000_000 * MiB, 0, 0, 0, 890, 1_048_576, 0));
    // An explicit context, from the flag or the pin, outranks it.
    try t.expectEqual(@as(u32, 250_000), resolvedContextForLoad(250_000, 0, 4_000_000 * MiB, 0, 0, 0, 890, 1_048_576, dflt));
    try t.expectEqual(@as(u32, 300_000), resolvedContextForLoad(0, 300_000, 4_000_000 * MiB, 0, 0, 0, 890, 1_048_576, dflt));
}

test "the clamp's live inversion, as arithmetic" {
    // The reported boot reduced to `clampedPrefixCacheMem`: ceiling - weights = 28,909 MiB, ctx KV 20,736 MiB.
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    const serving: u64 = 28_909 * MiB;
    const ctx_kv: u64 = 20_736 * MiB;
    const reserve_1024: u64 = 4_300 * MiB;
    const reserve_512: u64 = 2_470 * MiB;

    const ask10 = clampedPrefixCacheMem(10 * GiB, serving, 0, ctx_kv, reserve_1024);
    const ask24 = clampedPrefixCacheMem(24 * GiB, serving, 0, ctx_kv, reserve_512);
    try t.expectEqual(3_873 * MiB, ask10);
    try t.expectEqual(5_703 * MiB, ask24);
    try t.expect(ask10 < ask24); // the inversion, in the numbers that shipped

    // One ask-independent reserve: the clamp is `@min(ask, headroom)` over a headroom no ask can move.
    var prev: u64 = 0;
    var ask: u64 = GiB;
    while (ask <= 64 * GiB) : (ask += GiB) {
        const got = clampedPrefixCacheMem(ask, serving, 0, ctx_kv, reserve_1024);
        try t.expect(got >= prev);
        try t.expect(got <= @max((serving -| ctx_kv) -| reserve_1024, 1));
        prev = got;
    }
    try t.expectEqual(3_873 * MiB, clampedPrefixCacheMem(0, serving, 0, ctx_kv, reserve_1024));
}

test "manualContext: an explicit --ctx-size outranks the model's ctx_size, which outranks auto" {
    const t = std.testing;
    const original = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = original;
    var cfg = model_mod.ModelConfig{};
    cfg.overrides.ctx = 4096;
    launch_state.server_config.max_context_size = 16384;
    try t.expectEqual(@as(u32, 16384), manualContext(&cfg));
    launch_state.server_config.max_context_size = 0;
    try t.expectEqual(@as(u32, 4096), manualContext(&cfg));
    cfg.overrides.ctx = 0;
    try t.expectEqual(@as(u32, 0), manualContext(&cfg));
}

test "contextKvHold names max_kv_tokens only when it holds the model's window" {
    var cfg: model_mod.ModelConfig = .{};
    cfg.max_position_embeddings = 4096;
    try testing.expectEqual(@as(u64, 0), contextKvHold(&cfg));
    cfg.max_kv_tokens = 64;
    try testing.expectEqual(@as(u64, 64), contextKvHold(&cfg));
    cfg.max_kv_tokens = 8192;
    try testing.expectEqual(@as(u64, 0), contextKvHold(&cfg));
}

test "an explicit --ctx-size keeps the load-time context byte-identical" {
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    const per_tok: u64 = 20_736;
    try t.expectEqual(@as(u32, 1_048_576), resolvedContextForLoad(1_048_576, 0, 0, 0, 99_000 * MiB, 99_000 * MiB, per_tok, 262_144, 0));
    try t.expectEqual(@as(u32, 262_144), resolvedContextForLoad(0, 262_144, 0, 0, 99_000 * MiB, 0, per_tok, 1_048_576, 0));
}

test "safeAutoContext leaves headroom below the memory ceiling and rounds to 1024" {
    // The raw ceiling is the largest context that FITS. Running at exactly that
    // leaves nothing for the prefix cache to grow into, a second model, or
    // another app — so admit only `auto_ctx_safety_pct` of it.
    try testing.expectEqual(@as(u32, 88064), safeAutoContext(94729)); // 93% = 88098 -> 1024-floor
    try testing.expectEqual(@as(u32, 29696), safeAutoContext(32768)); // 93% = 30474 -> 1024-floor
    // Never rounds down to zero on a tiny ceiling.
    try testing.expect(safeAutoContext(1000) > 0);
    try testing.expect(safeAutoContext(1) > 0);
    // Monotonic, and always strictly inside the ceiling for real-sized contexts.
    var prev: u32 = 0;
    for ([_]u32{ 4096, 8192, 16384, 32768, 65536, 94729, 262144 }) |raw| {
        const got = safeAutoContext(raw);
        try testing.expect(got <= raw);
        try testing.expect(got >= prev);
        prev = got;
    }
}

test "safeContextForBudget reserves the hot-cache budget (2026-06-19 OOM regression)" {
    const GB: u64 = 1 << 30;
    // A footprint that OOM'd a 16 GB Mac: 32 layers, 4 kv heads, head_dim 256.
    const kv_per_tok: u64 = 32 * 2 * 4 * 256 * 2; // 131072
    const work_per_tok: u64 = 8 * 9216 * 2; //        147456
    const per_tok: u64 = kv_per_tok + work_per_tok;

    // Mid-session: ~6 GB resident (model + a partly-filled hot cache), 2 GB cache cap.
    const ws: u64 = 12 * GB; // ~Metal recommended working set on a 16 GB Mac
    const active: u64 = 6 * GB;
    const cache: u64 = 2 * GB;

    const with_reserve = safeContextForBudget(ws, active, cache, per_tok, 0);
    const without_reserve = safeContextForBudget(ws, active, 0, per_tok, 0);

    // The whole point of the fix: subtracting the hot-cache budget shrinks the
    // reported context so it still fits once the cache fills (it didn't before
    // — auto-ctx was computed against an empty cache and later collided with it).
    try testing.expect(with_reserve < without_reserve);
    // Still usable, never floored to nothing.
    try testing.expect(with_reserve > 1024);
}

test "auto-context tightens under external memory pressure vs the pre-fix static ceiling (#64)" {
    const GB: u64 = 1 << 30;
    // A 35B-A3B MoE footprint (per-token KV + working envelope).
    const per_tok: u64 = 328 * 1024;
    const static_max: u64 = 115 * GB;
    const active: u64 = 26 * GB;
    const mlx_cache: u64 = 4 * GB;
    const hot_cache_reserve: u64 = 2 * GB;
    const max_pos: u32 = 262144;

    // Pre-fix behaviour: budget straight against the static device max, blind to
    // free RAM — the exact code path that OOM'd #64.
    const prefix_ctx = safeContextForBudget(static_max, active, hot_cache_reserve, per_tok, max_pos);

    // Post-fix, idle (~84 GB free): ceiling ≈ static max ⇒ context essentially unchanged.
    const idle_ceiling = bills_machine.physicalMemoryCeiling(static_max, active + mlx_cache, 84 * GB);
    const idle_ctx = safeContextForBudget(idle_ceiling, active, hot_cache_reserve, per_tok, max_pos);
    try testing.expect(idle_ctx >= prefix_ctx * 9 / 10); // within 10% of the old generous value

    // Post-fix, docker holds ~45 GB (~35 GB free): ceiling collapses, so the safe
    // context is far smaller than the pre-fix static-max computation would allow.
    const busy_ceiling = bills_machine.physicalMemoryCeiling(static_max, active + mlx_cache, 35 * GB);
    const busy_ctx = safeContextForBudget(busy_ceiling, active, hot_cache_reserve, per_tok, max_pos);
    try testing.expect(busy_ctx < prefix_ctx / 2);
    try testing.expect(busy_ctx > 1024); // still usable, never floored to nothing
}

test "safeContextForBudget floors when memory is exhausted and caps at max_pos" {
    const GB: u64 = 1 << 30;
    const per_tok: u64 = 278528;
    // working set already below what's resident → no room → minimum floor.
    try testing.expectEqual(@as(u32, 1024), safeContextForBudget(4 * GB, 5 * GB, 0, per_tok, 0));
    // active + reserve exceeds the ceiling → floor.
    try testing.expectEqual(@as(u32, 1024), safeContextForBudget(8 * GB, 6 * GB, 4 * GB, per_tok, 0));
    // Plenty of memory, but capped at the model's max position embeddings.
    try testing.expectEqual(@as(u32, 4096), safeContextForBudget(256 * GB, 0, 0, per_tok, 4096));
    // Degenerate per_tok never divides by zero.
    try testing.expectEqual(@as(u32, 1024), safeContextForBudget(8 * GB, 0, 0, 0, 0));
}

test "kvBytesPerTokenAtBits: the KV bill follows the CONFIGURED quant width" {
    const t = std.testing;
    // Dense: 16 caching layers x 4 kv heads x 256 head_dim x (K+V) x 2 B.
    const dense: u64 = 16 * 4 * 256 * 2 * 2; // 65536

    // Dense/off bills fp16 verbatim — no change for anyone not using --kv-quant.
    try t.expectEqual(dense, kvBytesPerTokenAtBits(dense, 16));
    try t.expectEqual(dense, kvBytesPerTokenAtBits(dense, 32));

    // Quantized widths carry the group scale/bias overhead (+0.5 bit/elem), the
    // SAME expression prefillMemoryNeeded bills — the sizer and the admission
    // guard must not disagree about what one token costs.
    try t.expectEqual(dense * 9 / 32, kvBytesPerTokenAtBits(dense, 4)); // 18432
    try t.expectEqual(dense * 13 / 32, kvBytesPerTokenAtBits(dense, 6));
    try t.expectEqual(dense * 17 / 32, kvBytesPerTokenAtBits(dense, 8));
    // The bill is what the cache stores: `bits` per element plus a bf16 scale and bias per group of 64.
    for ([_]u64{ 4, 6, 8 }) |bits| {
        const elems = dense / 2;
        try t.expectEqual(elems * bits / 8 + elems / 64 * 4, kvBytesPerTokenAtBits(dense, bits));
    }
    // 4-bit is what makes the 16 GB tier reachable: under a third of dense.
    try t.expect(kvBytesPerTokenAtBits(dense, 4) * 3 < dense);
}

test "prefix cache defaults: no RAM retention, an unnamed SSD tier on" {
    const cfg = model_mod.ModelConfig{};
    try testing.expect(!ramTierOn(&cfg));
    try testing.expectEqual(@as(u64, 0), resolvedPrefixCacheMemFor(&cfg));
    try testing.expect(ramAskFor(&cfg).source == .default and diskAskFor(&cfg).source == .default);
    try testing.expectEqual(disk_placement.DEFAULT_DISK_CAP, diskAskFor(&cfg).bytes);
}

test "ssdFirstPrefixCacheMem: the active session's KV is billed ONCE and is the floor" {
    const t = std.testing;
    const GB: u64 = 1 << 30;
    // The 1M qwen4 case: 107.5 GB ceiling, ~70 GB weights, ~24 GB of 1M-ctx KV, ~3 GB reserve.
    const ceiling: u64 = 107 * GB;
    const weights: u64 = 70 * GB;
    const ctx_kv: u64 = 24 * GB;
    const transient: u64 = 3 * GB;

    // RAM-first clamps the cache to the leftover: less than half an entry.
    const ram_first = clampedPrefixCacheMem(0, ceiling, weights, ctx_kv, transient);
    try t.expect(ram_first < ctx_kv);

    // SSD-first floors at one entry and hands `--prefix-cache-mem` to idle entries on top.
    try t.expectEqual(ctx_kv, ssdFirstPrefixCacheMem(0, ceiling, weights, ctx_kv, transient));
    try t.expectEqual(ctx_kv + 4 * GB, ssdFirstPrefixCacheMem(4 * GB, ceiling, weights, ctx_kv, transient));
    const huge = ssdFirstPrefixCacheMem(500 * GB, ceiling, weights, ctx_kv, transient);
    try t.expectEqual(ctx_kv + (ceiling - weights - ctx_kv - transient), huge);
    try t.expectEqual(ctx_kv, ssdFirstPrefixCacheMem(8 * GB, 80 * GB, weights, ctx_kv, transient));
    try t.expect(ssdFirstPrefixCacheMem(0, 0, 0, 0, 0) >= 1);
}

test "resolvedContextForLoad: an auto boot bills the session it will serve, not the placeholder" {
    // On an auto boot the effective-context accessor answered a 1024-token placeholder during the load.
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    // This box: ~28,909 MiB after the weights, 20,736 B/token at 1M/kv8, ~3 GiB transient.
    const per_tok: u64 = 20_736;
    const active: u64 = 70_000 * MiB;
    const ceiling: u64 = active + 28_909 * MiB;
    const transient: u64 = 3 * 1024 * MiB;
    const cap: u32 = 1_048_576;

    // Auto boot, nothing pinned: the session is what the machine can serve. `cache_reserve = 0`
    // is a test isolation.
    const auto = resolvedContextForLoad(0, 0, ceiling, active, 0, transient, per_tok, cap, 0);
    try t.expect(auto > 100_000);
    try t.expect(auto <= cap);

    // The placeholder bills ~26 MB of session and hands the idle allowance almost the whole machine.
    const placeholder_kv: u64 = per_tok * 1024;
    const real_kv: u64 = per_tok * auto;
    try t.expect(placeholder_kv < 30 * MiB);
    try t.expect(real_kv > 100 * placeholder_kv);
    const ask: u64 = 24 * 1024 * MiB;
    const bogus = ssdFirstPrefixCacheMem(ask, ceiling, active, placeholder_kv, transient);
    const fixed = ssdFirstPrefixCacheMem(ask, ceiling, active, real_kv, transient);
    try t.expect(bogus -| placeholder_kv == ask);
    // Under the real session bill the same ask is clamped to what is left after the weights, one
    // session and the transient (the helper's own contract, not a hand-picked byte count).
    const idle_headroom: u64 = ceiling - (active + real_kv + transient);
    try t.expectEqual(real_kv + idle_headroom, fixed);
    try t.expect(fixed -| real_kv < ask);
    try t.expect(fixed -| real_kv < (bogus -| placeholder_kv) / 2);

    // An explicit --ctx-size wins outright, and a pinned context is used as-is.
    try t.expectEqual(@as(u32, 262_144), resolvedContextForLoad(262_144, 0, ceiling, active, 0, transient, per_tok, cap, 0));
    try t.expectEqual(@as(u32, 131_072), resolvedContextForLoad(0, 131_072, ceiling, active, 0, transient, per_tok, cap, 0));
    try t.expectEqual(cap, resolvedContextForLoad(0, 0, active + 900_000 * MiB, active, 0, transient, per_tok, cap, 0));
}

test "resolvedPrefixCacheMemFor: RAM-off bills zero despite a configured disk tier" {
    var cfg = model_mod.ModelConfig{};
    cfg.prefix_cache.stamped = true;
    cfg.prefix_cache.plan = .{
        .disk = .{ .mode = .cap, .bytes = 20 << 30, .source = .model_key },
        .ram = .{ .enabled = false, .bytes = 0, .source = .default },
    };
    try testing.expectEqual(@as(u64, 0), resolvedPrefixCacheMemFor(&cfg));
    cfg.prefix_cache.plan.ram = .{ .enabled = true, .bytes = 4 << 30, .source = .model_key };
    try testing.expectEqual(@as(u64, 4 << 30), resolvedPrefixCacheMemFor(&cfg));
    cfg.prefix_cache.setResolvedRamBytes(2 << 30);
    try testing.expectEqual(@as(u64, 2 << 30), resolvedPrefixCacheMemFor(&cfg));
}

test "auto context on a room of about 1.8 GB neither advertises a few tokens nor lets the cache reserve eat it" {
    const GiB: u64 = 1 << 30;
    const per_tok: u64 = 278528;
    const room: u64 = GiB * 18 / 10;
    // The 2 GiB cache reserve alone exceeds the room: the context, not the cache, gets the half.
    const share = ctxCacheShare(room + 5 * GiB, 5 * GiB, 2 * GiB);
    try testing.expectEqual(room / 2, share);
    try testing.expectEqual(@as(u64, GiB), ctxCacheShare(64 * GiB, 5 * GiB, GiB));
    const auto = resolvedContextForLoad(0, 0, room + 5 * GiB, 5 * GiB, share, 0, per_tok, 0, 0);
    try testing.expectEqual(@as(u32, 2048), auto);
    // A room that fits a few tokens past the reserve floors at 1024 instead of advertising them.
    try testing.expectEqual(@as(u32, 1024), safeContextForBudget(2 * GiB + 100 * (1 << 20), 0, 2 * GiB, per_tok, 0));
}

test "residentWeightBytes: a boot entry without a disk hint reports its measured shards" {
    const gib: u64 = 1 << 30;
    try testing.expectEqual(64 * gib, residentWeightBytes(null, null, 64 * gib, 48, 2560));
    try testing.expectEqual(@as(u64, 97) * gib, residentWeightBytes(97 * gib, 64 * gib, 64 * gib, 48, 2560));
    try testing.expectEqual(@as(u64, 5), residentWeightBytes(null, 5, 64 * gib, 48, 2560));
    try testing.expectEqual(@as(u64, 48 * 2560 * 16), residentWeightBytes(null, null, 0, 48, 2560));
}

test "bf16 streaming registry gate uses resident plan not checkpoint disk size" {
    try testing.expectEqual(@as(u64, 81), expertStreamingGateBytes(10, 60, 5, 6));
    try testing.expect(expertStreamingGateBytes(15_000_000_000, 60_000_000_000, 5_033_164_800, 536_870_912) < 360_000_000_000);
}

test "the eviction gate bills weights plus 10% headroom" {
    try testing.expectEqual(@as(u64, 1100), gateEstimateBytes(1000, 0, 0));
    try testing.expectEqual(@as(u64, 0), gateEstimateBytes(0, 0, 0));
    // No bytes_on_disk → the layers × hidden × 16 fallback.
    const fallback: u64 = 32 * 4096 * 16;
    try testing.expectEqual(fallback + fallback / 10, gateEstimateBytes(null, 32, 4096));
}

test "contextKvHold names max_kv_tokens when the context is the cap with its auto-context safety margin" {
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 4096 };
    cfg.max_kv_tokens = 64;
    cfg.pinned_context = safeAutoContext(64);
    try testing.expect(cfg.pinned_context < 64);
    try testing.expectEqual(@as(u64, 64), contextKvHold(&cfg));
    cfg.max_kv_tokens = 100_000;
    cfg.max_position_embeddings = 1_048_576;
    cfg.pinned_context = safeAutoContext(100_000);
    try testing.expectEqual(@as(u64, 100_000), contextKvHold(&cfg));
}

test "contextKvHold names max_kv_tokens only when the cap holds the context" {
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 1_048_576 };
    cfg.max_kv_tokens = 4096;
    cfg.pinned_context = 4096;
    try testing.expectEqual(@as(u64, 4096), contextKvHold(&cfg));
    // Memory admitted less than the cap: raising the cap cannot help.
    cfg.pinned_context = 2048;
    try testing.expectEqual(@as(u64, 0), contextKvHold(&cfg));
    // A cap at the model's own window holds nothing below it.
    cfg.max_kv_tokens = 1_048_576;
    cfg.pinned_context = 1_048_576;
    try testing.expectEqual(@as(u64, 0), contextKvHold(&cfg));
}

test "a streamed Flash-Next load bills no expert fill peak; MiMo and GLM keep theirs" {
    try test_note.needArchs(&.{"qwen4"});
    const fill: u64 = 1_848_000_000;
    const qwen = model_mod.ModelConfig{ .model_type = "qwen4_exp", .expert_streaming = true };
    const mimo = model_mod.ModelConfig{ .model_type = "mimo_v2", .expert_streaming = true };
    const glm = model_mod.ModelConfig{ .model_type = "glm5_next", .expert_streaming = true };
    try testing.expectEqual(@as(u64, 0), billedFillPeakBytes(&qwen, fill));
    try testing.expectEqual(fill, billedFillPeakBytes(&mimo, fill));
    try testing.expectEqual(fill, billedFillPeakBytes(&glm, fill));
}

test "a streamed Hy4-Flash load fills preallocated slabs in place: zero fill peak, loadStagingBytes bills workspace only" {
    try test_note.needArchs(&.{"hy4flash"});
    const fill: u64 = 3_500_000_000;
    const workspace: u64 = 1_821_392_896;
    const hy4 = model_mod.ModelConfig{ .model_type = "hy_v4_flash", .expert_streaming = true };
    try testing.expectEqual(@as(u64, 0), billedFillPeakBytes(&hy4, fill));
    // Served Hy4 routes within its cache (no union workspace -> 0 or tiny union_meta_bytes);
    // offline layer-major capture disables union_within_cache and bills its union workspace once.
    try testing.expectEqual(@as(u64, 0), loadStagingBytes(&hy4, billedFillPeakBytes(&hy4, fill), 0));
    try testing.expectEqual(workspace, loadStagingBytes(&hy4, billedFillPeakBytes(&hy4, fill), workspace));
    // Non-in-place archs keep their fill peak unchanged.
    const mimo = model_mod.ModelConfig{ .model_type = "mimo_v2", .expert_streaming = true };
    const glm = model_mod.ModelConfig{ .model_type = "glm5_next", .expert_streaming = true };
    try testing.expectEqual(fill, billedFillPeakBytes(&mimo, fill));
    try testing.expectEqual(fill, loadStagingBytes(&mimo, billedFillPeakBytes(&mimo, fill), workspace));
    try testing.expectEqual(fill, billedFillPeakBytes(&glm, fill));
    try testing.expectEqual(fill, loadStagingBytes(&glm, billedFillPeakBytes(&glm, fill), workspace));
}

test "a streamed Step-5 load fills preallocated slabs in place: zero fill peak, loadStagingBytes bills workspace only" {
    try test_note.needArchs(&.{"step5"});
    const fill: u64 = 3_500_000_000;
    const workspace: u64 = 1_821_392_896;
    const step5 = model_mod.ModelConfig{ .model_type = "step5_vl", .expert_streaming = true };
    try testing.expect(arch_config.fact(&step5, "fills_slabs_in_place"));
    try testing.expectEqual(@as(u64, 0), billedFillPeakBytes(&step5, fill));
    try testing.expectEqual(@as(u64, 0), loadStagingBytes(&step5, billedFillPeakBytes(&step5, fill), 0));
    try testing.expectEqual(workspace, loadStagingBytes(&step5, billedFillPeakBytes(&step5, fill), workspace));
}

test "settings precedence: a prefix-cache number the operator named is used as given" {
    const config = model_mod.ModelConfig{};
    const default = launch_state.PREFIX_CACHE_MEM_DEFAULT;
    try testing.expectEqual(default * 4, defaultPrefixCacheAsk(default, false, default * 4));
    try testing.expectEqual(default, defaultPrefixCacheAsk(default, true, default * 4));
    try testing.expectEqual(default * 2, defaultPrefixCacheAsk(default * 2, false, default * 4));
    try testing.expectEqual(default, defaultPrefixCacheAskFor(&config, default, true, default * 4));
}

test "settings precedence: the SSD ask names who set it" {
    const saved_flag = launch_state.prefix_cache_disk_flag;
    const saved_srv = launch_state.serverDiskCacheGb();
    defer {
        launch_state.prefix_cache_disk_flag = saved_flag;
        launch_state.setServerDiskCacheGb(saved_srv);
    }
    launch_state.prefix_cache_disk_flag = null;
    launch_state.setServerDiskCacheGb(null);
    const bare = model_mod.ModelConfig{};
    const def = diskAskFor(&bare);
    try testing.expectEqual(disk_placement.DEFAULT_DISK_CAP, def.bytes);
    try testing.expect(!def.explicit());
    try testing.expectEqualStrings("default", def.sourceName());

    launch_state.setServerDiskCacheGb(40);
    const srv = diskAskFor(&bare);
    try testing.expectEqual(@as(u64, 40) << 30, srv.bytes);
    try testing.expect(srv.explicit());
    try testing.expectEqualStrings("model-settings.json", srv.sourceName());

    const per_model = model_mod.ModelConfig{ .overrides = .{ .prefix_cache_disk_gb = 12 } };
    const mk = diskAskFor(&per_model);
    try testing.expectEqual(@as(u64, 12) << 30, mk.bytes);
    try testing.expect(mk.explicit());
    try testing.expectEqualStrings("model-settings.json", mk.sourceName());

    launch_state.prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 40 << 30, .source = .flag };
    const fl = diskAskFor(&per_model);
    try testing.expectEqual(@as(u64, 40) << 30, fl.bytes);
    try testing.expect(fl.explicit());
    try testing.expectEqualStrings("--prefix-cache-disk", fl.sourceName());
}

test "prefillFfnWidth: a declared MoE width beats the struct default, which is only a fallback" {
    const t = std.testing;
    // DSV4's config ships NO intermediate_size at all, so the struct default
    // (15360) was billed as though declared. The width the config DOES state is
    // top_k(6) x moe_intermediate(2048) — a chunk gathers that many expert rows
    // per token, so billing the bare 2048 would UNDER-bill 3x, and under-
    // billing ends in an uncatchable Metal OOM rather than a 400.
    var moe = model_mod.ModelConfig{};
    moe.intermediate_size = 15360; // struct default, never seen in the JSON
    moe.intermediate_size_declared = false;
    moe.moe_intermediate_size = 2048;
    moe.num_experts_per_tok = 6;
    moe.shared_expert_intermediate_size = 0;
    try t.expectEqual(@as(u64, 12288), prefillFfnWidth(&moe));

    // The shared expert runs on every token too, so it adds rather than maxes.
    var shared = moe;
    shared.shared_expert_intermediate_size = 1024;
    try t.expectEqual(@as(u64, 13312), prefillFfnWidth(&shared));

    // A dense checkpoint is unaffected: no MoE width, declared ffn wins.
    var dense = model_mod.ModelConfig{};
    dense.intermediate_size = 13312;
    dense.intermediate_size_declared = true;
    dense.moe_intermediate_size = 0;
    dense.num_experts_per_tok = 0;
    try t.expectEqual(@as(u64, 13312), prefillFfnWidth(&dense));

    // A checkpoint that DECLARES a dense ffn keeps the conservative @max — a
    // hybrid with dense layers really does run the wider one.
    var declared = moe;
    declared.intermediate_size_declared = true;
    try t.expectEqual(@as(u64, 15360), prefillFfnWidth(&declared));

    // Declares nothing: the struct default is all we have, so it still wins.
    var bare = model_mod.ModelConfig{};
    bare.intermediate_size = 15360;
    bare.intermediate_size_declared = false;
    bare.moe_intermediate_size = 0;
    bare.shared_expert_intermediate_size = 0;
    try t.expectEqual(@as(u64, 15360), prefillFfnWidth(&bare));
}

test "a takeover's warm credit is the capacity it writes in place, up to the reservation, and a share's is none" {
    const t = std.testing;
    // The taken buffers hold the last turn's reservation past the rows this prompt shares: none of it is asked again.
    const taken = WarmPrefix{ .matched_tokens = 2_985, .capacity_tokens = 3_840, .will_donate = true };
    try t.expectEqual(@as(u64, 3_840), taken.creditedRows(4_096));
    // A reservation inside the buffers is the whole credit.
    try t.expectEqual(@as(u64, 3_500), taken.creditedRows(3_500));
    const shared = WarmPrefix{ .matched_tokens = 2_985, .capacity_tokens = 3_840, .will_donate = false };
    try t.expectEqual(@as(u64, 0), shared.creditedRows(4_096));
    const cold = WarmPrefix{ .matched_tokens = 0, .capacity_tokens = 3_840, .will_donate = true };
    try t.expectEqual(@as(u64, 0), cold.creditedRows(4_096));
}

test "BILL_MARGIN_BYTES stays unified with bills_machine.DEFAULT_BILL_MARGIN_BYTES and pooledCacheBytes covers pool size classes" {
    try testing.expectEqual(bills_machine.DEFAULT_BILL_MARGIN_BYTES, BILL_MARGIN_BYTES);

    var cooler_cfg = model_mod.ModelConfig{ .model_type = "hy_v4_flash" };
    cooler_side.forTest(&cooler_cfg, true);
    var mlx_cfg = model_mod.ModelConfig{ .model_type = "qwen3_moe" };
    cooler_side.forTest(&mlx_cfg, false);

    try testing.expectEqual(@as(u64, 0), pooledCacheBytes(&cooler_cfg, 0));
    try testing.expectEqual(@as(u64, 0), pooledCacheBytes(&mlx_cfg, 0));

    // Sub-256 KiB Cooler buffers must never under-bill their actual 16 KiB-paged pool size class, while
    // large/multi-buffer totals retain their +1/16 headroom and MLX bills remain exact.
    const samples = [_]u64{
        1,
        1024,
        15_419,
        15_420,
        16_383,
        16_384,
        16_385,
        66_560,
        131_072,
        131_073,
        262_143,
        262_144,
        262_145,
        1 << 20,
        32 << 20,
    };
    var prev: u64 = 0;
    for (samples) |bytes| {
        const billed = pooledCacheBytes(&cooler_cfg, bytes);
        const class_bytes: u64 = pool_class.poolBytes(@intCast(bytes));
        try testing.expect(billed >= class_bytes);
        try testing.expect(billed >= bytes +| bytes / 16);
        try testing.expect(billed >= prev);
        prev = billed;
        try testing.expectEqual(bytes, pooledCacheBytes(&mlx_cfg, bytes));
    }
    try testing.expectEqual(@as(u64, 16_384), pooledCacheBytes(&cooler_cfg, 1));
    try testing.expectEqual(@as(u64, 81_920), pooledCacheBytes(&cooler_cfg, 66_560));
    try testing.expectEqual(@as(u64, (32 << 20) + ((32 << 20) / 16)), pooledCacheBytes(&cooler_cfg, 32 << 20));
    try testing.expectEqual(std.math.maxInt(u64), pooledCacheBytes(&cooler_cfg, std.math.maxInt(u64)));
}

test "R4M-11a/b: memoryContextForMargined clamps to maxInt(u32) and contextForBudget avoids u64 overflow" {
    try testing.expectEqual(std.math.maxInt(u32), memoryContextForMargined(4_000_000_000));
    try testing.expectEqual(std.math.maxInt(u32), memoryContextForMargined(std.math.maxInt(u32)));

    const ctx = contextForBudget(std.math.maxInt(u64), 1024, 0, 16);
    const expected: u64 = @intCast(((@as(u128, std.math.maxInt(u64) - 1024) * 4 / 5) * 4 / 5) / 16);
    try testing.expectEqual(expected, ctx);
    try testing.expect(ctx > 0);
}

test "R5B-06: memoryContextForMargined satisfies safeAutoContext(memoryContextForMargined(target)) >= target" {
    const targets = [_]u32{ 0, 1, 512, 1023, 1024, 1025, 2049, 4097, 65_537, 131_073, 262_145, 1_000_000 };
    for (targets) |target| {
        const raw = memoryContextForMargined(target);
        const margined = safeAutoContext(raw);
        try testing.expect(margined >= target);
        if (target > 1 and raw > 0) {
            try testing.expect(safeAutoContext(raw - 1) < target);
        }
    }
}

test "bills policy: staticLedgerSsdIdleMem honors requested RAM under SSD-first and zeroes when disk is off or RAM-first" {
    try test_note.needArchs(&.{"qwen4"});
    const saved_over = prefix_cache_mod.ssd_first_override;
    defer prefix_cache_mod.ssd_first_override = saved_over;
    prefix_cache_mod.ssd_first_override = true;

    const ask: u64 = 4 * 1024 * 1024 * 1024;
    const disk_on: DiskAsk = .{ .mode = .cap, .bytes = 20 * 1024 * 1024 * 1024, .source = .flag };
    const disk_off: DiskAsk = .{ .mode = .off, .bytes = 0, .source = .flag };
    const ram_on: RamAsk = .{ .enabled = true, .bytes = ask, .source = .flag };
    const ram_off: RamAsk = .{ .enabled = false, .bytes = 0, .source = .default };

    // SSD-first capable arch (qwen4_exp) with disk on + RAM on -> idle allowance equals requested.
    var qwen = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    qwen.prefix_cache.stamped = true;
    qwen.prefix_cache.plan = .{ .disk = disk_on, .ram = ram_on };
    qwen.prefix_cache.setDiskAsk(disk_on);
    try testing.expectEqual(ask, staticLedgerSsdIdleMem(&qwen, ask));

    // Disk declined -> 0 until re-armed.
    qwen.prefix_cache.setDiskDeclined(true);
    try testing.expectEqual(@as(u64, 0), staticLedgerSsdIdleMem(&qwen, ask));
    qwen.prefix_cache.setDiskDeclined(false);
    try testing.expectEqual(ask, staticLedgerSsdIdleMem(&qwen, ask));

    // Disk explicitly off -> 0.
    qwen.prefix_cache.plan.disk = disk_off;
    qwen.prefix_cache.setDiskAsk(disk_off);
    try testing.expectEqual(@as(u64, 0), staticLedgerSsdIdleMem(&qwen, ask));

    // RAM explicitly off (SSD-only, requested == 0) -> 0.
    qwen.prefix_cache.plan = .{ .disk = disk_on, .ram = ram_off };
    qwen.prefix_cache.setDiskAsk(disk_on);
    try testing.expectEqual(@as(u64, 0), staticLedgerSsdIdleMem(&qwen, 0));

    // Non-SSD-first arch (RAM-first) with disk on + RAM on -> 0.
    var dense = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    dense.prefix_cache.stamped = true;
    dense.prefix_cache.plan = .{ .disk = disk_on, .ram = ram_on };
    dense.prefix_cache.setDiskAsk(disk_on);
    try testing.expectEqual(@as(u64, 0), staticLedgerSsdIdleMem(&dense, ask));

    // Global SSD-first kill switch off -> 0 even on qwen4_exp.
    prefix_cache_mod.ssd_first_override = false;
    qwen.prefix_cache.plan = .{ .disk = disk_on, .ram = ram_on };
    try testing.expectEqual(@as(u64, 0), staticLedgerSsdIdleMem(&qwen, ask));
}
