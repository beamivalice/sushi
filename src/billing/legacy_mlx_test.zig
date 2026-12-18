// Unit tests for src/billing/legacy_mlx.zig.
const std = @import("std");
const settings_resolve = @import("../settings_resolve.zig");
const cooler_side = @import("../cooler_side.zig");
const model_mod = @import("../model.zig");
const prefill_plan = @import("../prefill_plan.zig");
const launch_state = @import("../runtime_state.zig");
const bills_machine = @import("machine.zig");
const bills_policy = @import("policy.zig");
const bills_ledger = @import("ledger_plan.zig");
const legacy_mlx = @import("legacy_mlx.zig");
const testing = std.testing;
const DECODE_REBUILD_KEYS_MAX = legacy_mlx.DECODE_REBUILD_KEYS_MAX;
const attnLayersPerEvalWindow = legacy_mlx.attnLayersPerEvalWindow;
const forwardWidthBytes = legacy_mlx.forwardWidthBytes;
const getEffectiveContextLength = legacy_mlx.getEffectiveContextLength;
const kvDequantScratchBytes = legacy_mlx.kvDequantScratchBytes;
const oldBuffersInEvalWindow = legacy_mlx.oldBuffersInEvalWindow;
const prefillDequantWeightBytes = legacy_mlx.prefillDequantWeightBytes;
const prefillMemoryNeeded = legacy_mlx.prefillMemoryNeeded;
const prefillStreamBytesPerToken = legacy_mlx.prefillStreamBytesPerToken;
const prefillTransientReserve = legacy_mlx.prefillTransientReserve;
const prefillTransientReserveAtKv = legacy_mlx.prefillTransientReserveAtKv;
const requestHeldBytes = legacy_mlx.requestHeldBytes;
const requestPhases = legacy_mlx.requestPhases;
const resolvePrefillChunk = legacy_mlx.resolvePrefillChunk;

test "the effective context is never 0: a request always runs against a concrete window" {
    // `getEffectiveContextLength` returns the manual context when set, else the pinned one when set,
    // else `autoContextFor`, whose two arms bottom out in `safeAutoContext` (at least 1) and a
    // positive checkpoint cap or default.
    try testing.expect(bills_policy.safeAutoContext(0) > 0);
    try testing.expect(bills_policy.autoContextFrom(0, 0, 0) > 0);
    try testing.expect(bills_policy.autoContextFrom(0, 131_072, 0) > 0);
    try testing.expect(bills_policy.autoContextFrom(0, 0, 262_144) > 0);
    try testing.expect(bills_policy.autoContextFrom(0, 131_072, 262_144) > 0);
    const original = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = original;
    launch_state.shared().server_config.max_context_size = 0;
    try testing.expectEqual(@as(u32, 4096), getEffectiveContextLength(&model_mod.ModelConfig{ .pinned_context = 4096 }));
}

test "auto-context on a 16 GB profile: activations are a chunk reserve, not a per-token multiplier" {
    const t = std.testing;
    // Qwen3.8-27B on a 16 GB Mac: ~10.6 GB reachable Metal working set, an
    // 8.6 GB iQ-MLX pack resident, --kv-quant 4, and the small prefill chunk
    // the machine can actually afford.
    const ceiling: u64 = 10_600 * 1000 * 1000;
    const weights: u64 = 8_600 * 1000 * 1000;
    const dense_kv: u64 = 16 * 4 * 256 * 2 * 2;
    const per_tok = bills_policy.kvBytesPerTokenAtBits(dense_kv, 4);

    var cfg = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    cfg.num_attention_heads = 24;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 256;
    cfg.hidden_size = 5120;
    cfg.intermediate_size = 17408;
    cfg.intermediate_size_declared = true;
    // The real checkpoint's hybrid geometry: 64 layers, every 4th full
    // attention, 48 GatedDeltaNet layers whose chunk-wide q/k/v streams are
    // two thirds of this model's measured prefill transient.
    cfg.num_hidden_layers = 64;
    cfg.full_attention_interval = 4;
    cfg.linear_num_key_heads = 16;
    cfg.linear_num_value_heads = 48;

    const reserve = prefillTransientReserve(&cfg, 4, 512);
    const got = bills_policy.safeContextForBudget(ceiling, weights, reserve, per_tok, 262144);

    // The pre-fix formula billed 8 x max(hidden, ffn) x 2 = 272 KB PER TOKEN on
    // top of a 64 KB/token dense KV — 344 KB/token, which caps this machine at
    // under 4k tokens no matter what the weights cost.
    const old_per_tok: u64 = dense_kv + 8 * 17408 * 2;
    const old = bills_policy.safeContextForBudget(ceiling, weights, 0, old_per_tok, 262144);
    try t.expect(old < 4096);

    // Corrected, the same machine holds a real working context. The band is
    // what the RESERVE is worth, and the reserve is measured: this checkpoint
    // peaks 1.06 GB above steady state at chunk 512 (M4 Max, 2026-08-14), so
    // a sizer that reported the ~51k tokens the first cut of this fix did was
    // spending memory the prefill needs. Halve the chunk and it comes back.
    try t.expect(got > 15_000);
    try t.expect(got < 40_000);

    // The reserve is a CONSTANT of the chunk, so halving the chunk buys context
    // back rather than being invisible.
    const narrow = bills_policy.safeContextForBudget(ceiling, weights, prefillTransientReserve(&cfg, 4, 256), per_tok, 262144);
    try t.expect(narrow > got);
}

test "auto-context never sizes past the ceiling as weights grow" {
    const t = std.testing;
    const ceiling: u64 = 10_600 * 1000 * 1000;
    const dense_kv: u64 = 16 * 4 * 256 * 2 * 2;
    const per_tok = bills_policy.kvBytesPerTokenAtBits(dense_kv, 4);
    var cfg = model_mod.ModelConfig{};
    cfg.num_attention_heads = 24;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 256;
    cfg.hidden_size = 5120;
    cfg.intermediate_size = 17408;
    cfg.intermediate_size_declared = true;
    const reserve = prefillTransientReserve(&cfg, 4, 512);

    // Under-billing here ends in an uncatchable Metal OOM, not a 400: at every
    // weight size the reported context plus what is already spoken for has to
    // stay inside the ceiling, and the reported figure must fall as the pack
    // grows rather than staying pinned to the checkpoint's max.
    var prev: u32 = std.math.maxInt(u32);
    var weights: u64 = 2_000 * 1000 * 1000;
    while (weights < ceiling) : (weights += 1_000 * 1000 * 1000) {
        const ctx = bills_policy.safeContextForBudget(ceiling, weights, reserve, per_tok, 262144);
        try t.expect(weights + reserve + @as(u64, ctx) * per_tok <= ceiling or ctx == 1024);
        try t.expect(ctx <= prev);
        prev = ctx;
    }
    // Squeezed to nothing it floors rather than reporting a context that cannot exist.
    try t.expectEqual(@as(u32, 1024), bills_policy.safeContextForBudget(ceiling, ceiling, reserve, per_tok, 262144));
}

test "prefillMemoryNeeded: a prompt shorter than the chunk bills the prompt-width forward, not the chunk cap" {
    // Live 2026-07-14: with 111 GB of weights resident (~4 GB headroom),
    // a 31-TOKEN prompt was rejected "needs ~6246MB" — the MLP envelope was
    // billed at the hd-128 8192 chunk cap while the actual prefill runs ONE
    // 31-token forward (~25 MB). A forward is never wider than the prompt:
    // the envelope must use min(chunk, seq). Guard-tracks-reality rule.
    const small = prefillMemoryNeeded(31, 64, 8, 327680, 128, 128, 4096, 13312, 8, 31, 31, 0, 0, .{});
    const capped = prefillMemoryNeeded(31, 64, 8, 327680, 128, 128, 4096, 13312, 8, 8192, 31, 0, 0, .{});
    try std.testing.expectEqual(small, capped);
    // Sanity: the clamped estimate for the live 31-token case sits far below
    // the ~4 GB that was actually available. It is not zero — every prefill
    // pays PREFILL_RUNTIME_FLOOR_BYTES — but a tiny prompt pays little else,
    // and the dequant-weight term never fires this far under the route's
    // minimum forward width.
    try std.testing.expect(capped < 1024 * 1024 * 1024);
}

test "resolvePrefillChunk: a squeezed box steps the chunk down; a roomy one keeps it" {
    // The reserve at the widest chunk must never claim more than a quarter of
    // what is left after the weights. Numbers are the measured 16 GB profile: Metal's working
    // set ~11.9 GiB, Mistral-7B-4bit 3.80 GiB resident. The hot-cache budget is no longer an
    // input; the former `2 * GiB` argument is the pinned-context KV bar and is 0 under auto-context.
    const t = std.testing;
    const GiB: u64 = 1024 * 1024 * 1024;
    var mistral = model_mod.ModelConfig{};
    mistral.num_hidden_layers = 32;
    mistral.num_attention_heads = 32;
    mistral.num_key_value_heads = 8;
    mistral.head_dim = 128;
    mistral.hidden_size = 4096;
    mistral.intermediate_size = 14336;
    mistral.intermediate_size_declared = true;
    mistral.quant_bits = 4;
    mistral.max_position_embeddings = 32768;

    const ceiling_16: u64 = 11_918_000_000;
    const weights: u64 = 4_080_000_000;
    const narrowed = resolvePrefillChunk(&mistral, 16, ceiling_16, weights, 0, 0);
    try t.expect(narrowed < 8192);
    try t.expect(narrowed >= 512);
    // It is the WIDEST rung that fits, not simply the floor.
    try t.expect(prefillTransientReserve(&mistral, 16, narrowed) <=
        (ceiling_16 - weights) / 4);
    for (bills_policy.PREFILL_CHUNK_LADDER) |c| {
        if (c <= narrowed) break;
        try t.expect(prefillTransientReserve(&mistral, 16, c) > (ceiling_16 - weights) / 4);
    }

    // Same model, a machine with room: nothing narrows.
    try t.expectEqual(@as(u32, 8192), resolvePrefillChunk(&mistral, 16, 95 * GiB, weights, 0, 0));

    // A model that barely fits gets the narrowest rung rather than a wide one
    // it cannot pay for — and never 0, which would read as "not pinned".
    try t.expectEqual(@as(u32, 512), resolvePrefillChunk(&mistral, 16, weights + 64 * 1024 * 1024, weights, 0, 0));

    // Every rung is a real ladder entry, descending, floored at generate's own
    // minimum — a chunk generate would refuse is a chunk the bill cannot model.
    var prev: u32 = std.math.maxInt(u32);
    for (bills_policy.PREFILL_CHUNK_LADDER) |c| {
        try t.expect(c < prev);
        try t.expect(c >= prefill_plan.PREFILL_CHUNK_FLOOR);
        prev = c;
    }
}

test "resolvePrefillChunk: the sizer and the guard bill the chunk that was pinned" {
    // The whole point of pinning: `prefillTransientReserve` (sizer) and
    // `prefillMemoryNeeded` (guard) must move together with the resolved width.
    // A narrower pin has to produce a SMALLER bill for the same prompt, or the
    // step-down bought nothing; and generate must resolve to the same width or
    // the forward runs wider than the bill and the Metal OOM is uncatchable.
    const t = std.testing;
    var cfg = model_mod.ModelConfig{};
    cfg.num_hidden_layers = 32;
    cfg.num_attention_heads = 32;
    cfg.num_key_value_heads = 8;
    cfg.head_dim = 128;
    cfg.hidden_size = 4096;
    cfg.intermediate_size = 14336;
    cfg.intermediate_size_declared = true;

    const wide = prefillTransientReserve(&cfg, 16, 8192);
    const narrow = prefillTransientReserve(&cfg, 16, 512);
    try t.expect(narrow * 2 < wide);

    cfg.pinned_prefill_chunk = 512;
    try t.expectEqual(@as(usize, 512), prefill_plan.effectivePrefillChunk(
        cfg.prefillScoreHeadDim(),
        cfg.num_attention_heads,
        40_000,
        cfg.has_sliding_window,
        cfg.isMoe(),
        cfg.longCtxGated(),
        cfg.pinned_prefill_chunk,
        bills_ledger.chunkBoundsOf(&cfg).max,
        bills_ledger.chunkBoundsOf(&cfg).max_given,
    ));
    // Unpinned keeps the model's max — a model the sizer never ran on must
    // not silently get a narrower forward than the guard bills.
    const unpinned_prefill_chunk: usize = 0;
    try t.expectEqual(@as(usize, 8192), prefill_plan.effectivePrefillChunk(
        cfg.prefillScoreHeadDim(),
        cfg.num_attention_heads,
        40_000,
        cfg.has_sliding_window,
        cfg.isMoe(),
        cfg.longCtxGated(),
        unpinned_prefill_chunk,
        bills_ledger.chunkBoundsOf(&cfg).max,
        bills_ledger.chunkBoundsOf(&cfg).max_given,
    ));
    // A given max caps the width; the load-time pin still narrows it further.
    const launch_was = settings_resolve.shared().launch;
    defer settings_resolve.shared().launch = launch_was;
    settings_resolve.shared().launch = .{ .prefill_chunk_max = 2048 };
    try t.expectEqual(@as(usize, 2048), prefill_plan.effectivePrefillChunk(
        cfg.prefillScoreHeadDim(),
        cfg.num_attention_heads,
        40_000,
        cfg.has_sliding_window,
        cfg.isMoe(),
        cfg.longCtxGated(),
        unpinned_prefill_chunk,
        bills_ledger.chunkBoundsOf(&cfg).max,
        bills_ledger.chunkBoundsOf(&cfg).max_given,
    ));
    try t.expectEqual(@as(usize, 512), prefill_plan.effectivePrefillChunk(
        cfg.prefillScoreHeadDim(),
        cfg.num_attention_heads,
        40_000,
        cfg.has_sliding_window,
        cfg.isMoe(),
        cfg.longCtxGated(),
        cfg.pinned_prefill_chunk,
        bills_ledger.chunkBoundsOf(&cfg).max,
        bills_ledger.chunkBoundsOf(&cfg).max_given,
    ));
}

test "prefillStreamBytesPerToken: keyed on the arch's own geometry, zero for plain attention" {
    const t = std.testing;
    // 64 layers, every 4th full — 48 GatedDeltaNet layers, each
    // holding a chunk-wide q/k/v stream (2 x 16 x 128 key + 48 x 128 value).
    var q27 = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    q27.num_hidden_layers = 64;
    q27.full_attention_interval = 4;
    q27.linear_num_key_heads = 16;
    q27.linear_num_value_heads = 48;
    try t.expectEqual(@as(u64, 5 * (2 * 16 * 128 + 48 * 128) * 2), prefillStreamBytesPerToken(&q27));

    var q4 = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    q4.num_hidden_layers = 32;
    q4.full_attention_interval = 4;
    q4.linear_num_key_heads = 16;
    q4.linear_num_value_heads = 32;
    try t.expectEqual(@as(u64, 5 * (2 * 16 * 128 + 32 * 128) * 2), prefillStreamBytesPerToken(&q4));

    // No linear layers, but a MoE prefill gathers a top_k-fold
    // copy of the hidden stream beside the expert rows, for the 4 layers the
    // MoE eval cadence lets coexist.
    var g4 = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    g4.num_hidden_layers = 30;
    g4.hidden_size = 2816;
    g4.num_experts = 128;
    g4.num_experts_per_tok = 8;
    g4.moe_intermediate_size = 704;
    try t.expectEqual(@as(u64, 4 * 8 * 2 * (2816 + 704) * 2), prefillStreamBytesPerToken(&g4));

    // A plain attention arch declares neither and is
    // billed exactly what it was billed before this term existed.
    var dense = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    dense.num_hidden_layers = 52;
    dense.hidden_size = 6656;
    try t.expectEqual(@as(u64, 0), prefillStreamBytesPerToken(&dense));

    // Non-attention layers without linear head geometry are NOT
    // linear-attention layers: the term must not invent a stream for them.
    var conv = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    conv.num_hidden_layers = 30;
    conv.full_attention_interval = 4;
    conv.hidden_size = 2048;
    try t.expectEqual(@as(u64, 0), prefillStreamBytesPerToken(&conv));
}

test "resolvePrefillChunk: the 16 GB tier gets a working context instead of the 1024 floor" {
    // The reported bug, end to end. Mistral-7B-4bit on a 16 GB Mac: ~11.9 GiB
    // Metal working set, 3.80 GiB of weights (measured), the hot prefix cache
    // at its 2 GB default. At the launch chunk the transient reserve alone is
    // larger than what is left, so the sizer floored the advertised context at
    // 1024 and the guard 400'd a 10,348-token prompt for "needing" 9.18 GiB —
    // a prompt whose peak measures 2.391 GiB (M4 Max, one request per boot).
    const t = std.testing;
    const GiB: u64 = 1024 * 1024 * 1024;
    const ceiling: u64 = 11_918_000_000;
    const weights: u64 = 4_080_000_000;
    var cfg = model_mod.ModelConfig{};
    cfg.num_hidden_layers = 32;
    cfg.num_attention_heads = 32;
    cfg.num_key_value_heads = 8;
    cfg.head_dim = 128;
    cfg.hidden_size = 4096;
    cfg.intermediate_size = 14336;
    cfg.intermediate_size_declared = true;
    cfg.quant_bits = 4;
    cfg.max_position_embeddings = 32768;
    const per_tok = bills_policy.kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 16);

    const launch = bills_policy.safeContextForBudget(ceiling, weights, 2 * GiB +| prefillTransientReserve(&cfg, 16, 8192), per_tok, 32768);
    try t.expectEqual(@as(u32, 1024), launch); // the floor: nothing fits

    // The hot-cache budget is no longer an input; auto-context means the pinned-context bar is 0.
    const chunk = resolvePrefillChunk(&cfg, 16, ceiling, weights, 0, 0);
    const sized = bills_policy.safeContextForBudget(ceiling, weights, 2 * GiB +| prefillTransientReserve(&cfg, 16, chunk), per_tok, 32768);
    try t.expect(sized > 12_000);

    // And the guard now admits a real agent prompt at that context, billed
    // against the same chunk. 8.10 GiB is what a 16 GB Mac has free with only
    // the weights resident.
    const needed = prefillMemoryNeeded(
        10_348,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.kvBytesPerToken(),
        cfg.head_dim,
        cfg.prefillScoreHeadDim(),
        cfg.hidden_size,
        bills_policy.prefillFfnWidth(&cfg),
        16,
        chunk,
        cfg.prefillAttnKeys(10_348),
        prefillStreamBytesPerToken(&cfg),
        prefillDequantWeightBytes(&cfg),
        .{},
    );
    try t.expect(needed < ceiling - weights);
    // Still comfortably above the measured 2.391 GiB peak — narrowing the chunk
    // must not turn a conservative bill into an optimistic one.
    try t.expect(needed > 2_391_000_000);
}

test "bill: a decode step's dense KV rebuild prices every key up to its cap, past 2,047 keys too" {
    const kv_heads: u64 = 8;
    const hdim: u64 = 128;
    const at = struct {
        fn decode(keys: u64) u64 {
            return requestPhases(1, 8, kv_heads, kv_heads * hdim * 4, hdim, hdim, 1024, 1024, 8, 1, 1, 0, 0, .{ .uplift_16ths = 16, .decode_keys = keys }, .{}).decode;
        }
    };
    const none = at.decode(0);
    for ([_]u64{ 1, 2047, 2048, 3000, DECODE_REBUILD_KEYS_MAX, 1 << 20 }) |keys| {
        try testing.expectEqual(2 * @as(u64, @min(keys, DECODE_REBUILD_KEYS_MAX)) * kv_heads * hdim * 2, at.decode(keys) - none);
    }
}

test "getEffectiveContextLength returns the PINNED value, not a fresh memory reading" {
    const original = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = original;
    launch_state.shared().server_config.max_context_size = 0; // auto

    var config = model_mod.ModelConfig{};
    config.max_position_embeddings = 131072;
    config.num_attention_heads = 8;
    config.num_hidden_layers = 42;
    config.num_key_value_heads = 2;
    config.head_dim = 256;

    // Once pinned, the advertised context must NOT move — clients budget
    // against it, and a fresh memory reading drifts with system load.
    config.pinned_context = 12345;
    try testing.expectEqual(@as(u32, 12345), getEffectiveContextLength(&config));
    try testing.expectEqual(@as(u32, 12345), getEffectiveContextLength(&config));

    // ...but an explicit --ctx-size still wins.
    launch_state.shared().server_config.max_context_size = 4096;
    try testing.expectEqual(@as(u32, 4096), getEffectiveContextLength(&config));
}

test "getEffectiveContextLength uses ctx_size override" {
    const original = launch_state.shared().server_config.max_context_size;
    defer launch_state.shared().server_config.max_context_size = original;

    launch_state.shared().server_config.max_context_size = 4096;
    var config = model_mod.ModelConfig{};
    config.max_position_embeddings = 32768;
    try testing.expectEqual(@as(u32, 4096), getEffectiveContextLength(&config));
}

test "max_kv_tokens is a token pool, never a bill: the same request holds the same bytes at any cap" {
    var cfg = model_mod.ModelConfig{
        .model_type = "not_a_served_arch",
        .num_hidden_layers = 4,
        .hidden_size = 512,
        .num_attention_heads = 8,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .num_experts = 8,
        .num_experts_per_tok = 2,
        .moe_intermediate_size = 256,
        .intermediate_size = 1024,
        .vocab_size = 1000,
    };
    const off = requestHeldBytes(&cfg, 1000, 100, 8, 512, .{});
    try testing.expect(off > 0);
    for ([_]u64{ 1, 4096, 1 << 20 }) |cap| {
        cfg.max_kv_tokens = cap;
        try testing.expectEqual(off, requestHeldBytes(&cfg, 1000, 100, 8, 512, .{}));
    }
}

test "prefillTransientReserveAtKv uses billUplift16ths (16/16 on Cooler, no phantom 5/4 net)" {
    const base_cfg = model_mod.ModelConfig{
        .model_type = "not_a_served_arch",
        .num_hidden_layers = 4,
        .hidden_size = 2048,
        .num_attention_heads = 16,
        .num_key_value_heads = 4,
        .head_dim = 128,
        .intermediate_size = 4096,
        .vocab_size = 32000,
    };

    // Legacy MLX fallback keeps the 20/16 (5/4) net.
    try testing.expectEqual(@as(u64, 20), bills_policy.billUplift16ths(&base_cfg, 512));
    const mlx_res = prefillTransientReserveAtKv(&base_cfg, 8, 512, 512);
    const mlx_extra = forwardWidthBytes(&base_cfg, 8, 512, 512, false) +
        bills_machine.cadenceInflightBytes(bills_machine.shared().mlx_mb_per_buffer);
    const base_16 = prefillMemoryNeeded(
        512,
        base_cfg.num_attention_heads,
        base_cfg.num_key_value_heads,
        0,
        base_cfg.head_dim,
        base_cfg.prefillScoreHeadDim(),
        base_cfg.hidden_size,
        bills_policy.prefillFfnWidth(&base_cfg),
        8,
        512,
        base_cfg.prefillAttnKeys(512),
        prefillStreamBytesPerToken(&base_cfg),
        prefillDequantWeightBytes(&base_cfg),
        .{ .uplift_16ths = 16 },
    );
    const base_20 = prefillMemoryNeeded(
        512,
        base_cfg.num_attention_heads,
        base_cfg.num_key_value_heads,
        0,
        base_cfg.head_dim,
        base_cfg.prefillScoreHeadDim(),
        base_cfg.hidden_size,
        bills_policy.prefillFfnWidth(&base_cfg),
        8,
        512,
        base_cfg.prefillAttnKeys(512),
        prefillStreamBytesPerToken(&base_cfg),
        prefillDequantWeightBytes(&base_cfg),
        .{ .uplift_16ths = 20 },
    );
    try testing.expect(base_16 < base_20);
    try testing.expectEqual(base_20 + mlx_extra, mlx_res);

    // Every Cooler-only arch compiled in uses 16/16 (no phantom 5/4 net on the cold-arena fallback).
    const registry = @import("../arch/registry.zig");
    var checked_cooler = false;
    inline for (comptime std.meta.tags(registry.Tag)) |tag| {
        if (comptime @hasDecl(registry.Mod(tag), "cooler")) {
            if (true) {
                var cooler_cfg = base_cfg;
                cooler_cfg.model_type = registry.Mod(tag).config_types[0];
                try testing.expect(cooler_side.onEngine(&cooler_cfg));
                try testing.expectEqual(@as(u64, 16), bills_policy.billUplift16ths(&cooler_cfg, 512));
                const credit: u64 = if (bills_policy.billingOf(&cooler_cfg).transient_reserve_credit) |f| (f(&cooler_cfg, 512) orelse 0) else 0;
                const extra = (forwardWidthBytes(&cooler_cfg, 8, 512, 512, false) -| credit) +
                    bills_machine.cadenceInflightBytes(bills_machine.shared().mlx_mb_per_buffer);
                const want_16 = prefillMemoryNeeded(
                    512,
                    cooler_cfg.num_attention_heads,
                    cooler_cfg.num_key_value_heads,
                    0,
                    cooler_cfg.head_dim,
                    cooler_cfg.prefillScoreHeadDim(),
                    cooler_cfg.hidden_size,
                    bills_policy.prefillFfnWidth(&cooler_cfg),
                    8,
                    512,
                    cooler_cfg.prefillAttnKeys(512),
                    prefillStreamBytesPerToken(&cooler_cfg),
                    prefillDequantWeightBytes(&cooler_cfg),
                    .{
                        .state_bytes = if (bills_policy.mtpHeadDefaultOn(&cooler_cfg)) bills_policy.mtpHeadRingBytes(&cooler_cfg) else 0,
                        .qsa_ring_bytes = bills_policy.slotRingBytes(&cooler_cfg, 8),
                        .dequant_scratch_bytes = kvDequantScratchBytes(&cooler_cfg, 512, 512),
                        .uplift_16ths = 16,
                    },
                ) + extra;
                const want_20 = prefillMemoryNeeded(
                    512,
                    cooler_cfg.num_attention_heads,
                    cooler_cfg.num_key_value_heads,
                    0,
                    cooler_cfg.head_dim,
                    cooler_cfg.prefillScoreHeadDim(),
                    cooler_cfg.hidden_size,
                    bills_policy.prefillFfnWidth(&cooler_cfg),
                    8,
                    512,
                    cooler_cfg.prefillAttnKeys(512),
                    prefillStreamBytesPerToken(&cooler_cfg),
                    prefillDequantWeightBytes(&cooler_cfg),
                    .{
                        .state_bytes = if (bills_policy.mtpHeadDefaultOn(&cooler_cfg)) bills_policy.mtpHeadRingBytes(&cooler_cfg) else 0,
                        .qsa_ring_bytes = bills_policy.slotRingBytes(&cooler_cfg, 8),
                        .dequant_scratch_bytes = kvDequantScratchBytes(&cooler_cfg, 512, 512),
                        .uplift_16ths = 20,
                    },
                ) + extra;
                const got = prefillTransientReserveAtKv(&cooler_cfg, 8, 512, 512);
                try testing.expectEqual(want_16, got);
                try testing.expect(got < want_20);
                checked_cooler = true;
            }
        }
    }
    if (!checked_cooler) return error.SkipZigTest;
}

test "R4M-11c: attnLayersPerEvalWindow and isLinearLayer handle maxInt(u32) without u32 overflow" {
    var cfg = model_mod.ModelConfig{
        .num_hidden_layers = std.math.maxInt(u32),
        .full_attention_interval = 4,
    };
    try testing.expectEqual(@as(u32, 1), attnLayersPerEvalWindow(&cfg, 4));
    try testing.expectEqual(@as(u32, 2), attnLayersPerEvalWindow(&cfg, 5));
    try testing.expect(!cfg.isLinearLayer(std.math.maxInt(u32)));

    // Also verify explicit layer_types ringed config with large num_hidden_layers does not overflow.
    var sw_cfg = model_mod.ModelConfig{
        .model_type = "mimo_v2",
        .num_hidden_layers = std.math.maxInt(u32),
        .has_sliding_window = true,
        .sliding_window = 1024,
        .sliding_window_pattern = 6,
        .has_explicit_layer_types = true,
    };
    sw_cfg.layer_is_global[0] = true;
    sw_cfg.layer_is_global[1] = true;
    if (sw_cfg.swaRingTokens() > 0) {
        try testing.expectEqual(@as(u32, 2), attnLayersPerEvalWindow(&sw_cfg, 4));
    }
}

test "R5B-05: attnLayersPerEvalWindow returns kvPerTokenLayerCount when window >= num_hidden_layers" {
    if (comptime !@hasField(@import("../arch/registry.zig").Tag, "mimo2")) return error.SkipZigTest;
    // Ringed SWA model with 4 layers (1 global + 3 sliding) and window = 4 (MOE_EVAL_EVERY_N_LAYERS).
    var cfg = model_mod.ModelConfig{
        .model_type = "mimo_v2",
        .num_hidden_layers = 4,
        .num_key_value_heads = 4,
        .head_dim = 128,
        .has_sliding_window = true,
        .sliding_window = 1024,
        .sliding_window_pattern = 4,
        .has_explicit_layer_types = true,
    };
    cfg.layer_is_global[3] = true;
    try testing.expect(cfg.swaRingTokens() > 0);
    try testing.expectEqual(@as(u32, 1), cfg.kvPerTokenLayerCount());
    try testing.expectEqual(@as(u32, 4), cfg.attnCacheLayerCount());

    const got_win = attnLayersPerEvalWindow(&cfg, 4);
    const kv_per_tok = cfg.kvBytesPerToken();
    const kv_total = @as(u64, 4096) * kv_per_tok;
    const got_old = oldBuffersInEvalWindow(&cfg, 4096, 4096, kv_per_tok);
    try testing.expectEqual(@as(u32, 1), got_win);
    try testing.expect(got_old <= kv_total);
}
