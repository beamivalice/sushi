//! Step-5's static-bill math (strictly MLX-free, host tier): per-token KV + DSA E4M3fn block-8 summary rates,
//! pool-classed fixed SWA-512 rings and pending buffers, growable row-store bounds (`row_store.capBound`), and
//! closed-form `ledger.RequestTerms` (`docs/step5-arch.md` §3.4).
const std = @import("std");
const ledger = @import("../ledger.zig");
const model_mod = @import("../model.zig");
const bills_policy = @import("../bills_policy.zig");
const bills_ledger = @import("../bills_ledger.zig");
const server_state = @import("../server_state.zig");
const pool_class = @import("../tensor/pool_class.zig");
const row_store = @import("../row_store.zig");
const step5_config = @import("step5_config.zig");

pub const Terms = ledger.RequestTerms;

/// Row-store growth divisor (`row_store.capBound(rows, rows_grow_div)`): a 1/16th slack on each in-place grow.
pub const rows_grow_div: usize = 16;
/// Fixed point slots kept beside a request's state (running request's points and live record's).
pub const point_slots: usize = 12;
/// Affine KV group size: `head_dim = 192` is an exact multiple (`3` groups/head).
pub const kv_group_size: u64 = 64;

const f32b: u64 = 4;
const bf16b: u64 = 2;
const fp8b: u64 = 1;

/// One layer's K+V row bytes at `kv_bits` (`>= 16`: BF16; `4`/`6`/`8`: affine group-64 codes + BF16 scale & bias).
pub fn kvRowBytes(c: *const step5_config.Config, kv_bits: u64) u64 {
    const heads: u64 = c.num_attention_groups;
    const hdim: u64 = c.head_dim;
    if (kv_bits >= 16) return 2 * heads * hdim * bf16b;
    const codes = heads * hdim * kv_bits / 8;
    const groups = hdim / kv_group_size;
    const scales_biases = heads * groups * 2 * bf16b;
    return 2 * (codes + scales_biases);
}

/// The part of a token's state a KV width narrows, as BF16: every full-attention layer's K+V row (`23 * 3,072 = 70,656`
/// B/tok on release; `bills.kvBytesPerTokenAtBits` maps it to affine `kv8`/`kv6`/`kv4` exactly).
pub fn kvBytesPerToken(c: *const step5_config.Config) u64 {
    return @as(u64, c.fullLayerCount()) * kvRowBytes(c, 16);
}

/// Amortized per-token bytes of the DSA E4M3fn block-`region_block_size` summary across all sparse layers
/// (`23 * 256 / 8 = 736` B/tok on release). Rounds up if `sparse * proxy_dim` is not divisible by `region_block_size`.
pub fn summaryBytesPerToken(c: *const step5_config.Config) u64 {
    const sparse: u64 = c.sparseLayerCount();
    const block: u64 = c.sparse_config.region_block_size;
    if (sparse == 0 or block == 0 or c.sparse_config.proxy_dim == 0) return 0;
    return std.math.divCeil(u64, sparse * @as(u64, c.sparse_config.proxy_dim) * fp8b, block) catch unreachable;
}

/// Raw per-token state bytes at `kv_bits`: full-layer K+V + amortized E4M3fn block-8 summary
/// (`71,392` BF16 / `38,272` kv8 / `29,440` kv6 / `20,608` kv4 on release).
pub fn stateBytesPerToken(c: *const step5_config.Config, kv_bits: u64) u64 {
    return @as(u64, c.fullLayerCount()) * kvRowBytes(c, kv_bits) + summaryBytesPerToken(c);
}

/// Single pool-class slack (`+ceil(raw / pool_class.steps)`) D97 per-token figure (`docs/step5-arch.md` §3.4:
/// `75,854` BF16 / `40,664` kv8 / `31,280` kv6 / `21,896` kv4 on release).
pub fn d97BytesPerToken(c: *const step5_config.Config, kv_bits: u64) u64 {
    const raw = stateBytesPerToken(c, kv_bits);
    return raw +| (std.math.divCeil(u64, raw, pool_class.steps) catch unreachable);
}

/// Raw context-independent state bytes per slot: every sliding layer's `window`-token ring and every sparse layer's
/// pending `[region_block_size, 1, proxy_dim]` BF16 `pending_key` and `pending_z` buffers.
pub fn stateFixedBytes(c: *const step5_config.Config, kv_bits: u64) u64 {
    const sliding: u64 = c.slidingLayerCount();
    const swa = sliding * @as(u64, c.sliding_window) * kvRowBytes(c, kv_bits);
    const pending = pendingRawBytes(c);
    return swa +| pending;
}

fn pendingRawBytes(c: *const step5_config.Config) u64 {
    const sparse: u64 = c.sparseLayerCount();
    const block: u64 = c.sparse_config.region_block_size;
    if (sparse == 0 or block <= 1 or c.sparse_config.proxy_dim == 0) return 0;
    // Two BF16 buffers per sparse layer: `pending_key` and `pending_z`, each `[region_block_size, 1, proxy_dim]`.
    return sparse * 2 * block * @as(u64, c.sparse_config.proxy_dim) * bf16b;
}

/// A sum of arrays at the engine pool's size classes.
const Sum = struct {
    total: u64 = 0,
    fn add(self: *Sum, count: u64, bytes: u64) void {
        if (count == 0 or bytes == 0) return;
        self.total +|= count *| pool_class.poolBytes(@intCast(bytes));
    }
};

/// `layers` layers' K and V buffers holding `held` rows each at `kv_bits`.
fn kvArrays(s: *Sum, c: *const step5_config.Config, kv_bits: u64, layers: u64, held: u64) void {
    if (layers == 0 or held == 0) return;
    const heads: u64 = c.num_attention_groups;
    const hdim: u64 = c.head_dim;
    if (kv_bits >= 16) {
        s.add(2 * layers, held * heads * hdim * bf16b);
    } else {
        const groups = hdim / kv_group_size;
        s.add(2 * layers, held * heads * hdim * kv_bits / 8);
        s.add(4 * layers, held * heads * groups * bf16b);
    }
}

/// Pool-classed bytes of all sliding-window rings (`103.50 MiB` BF16 / `56.06 MiB` kv8 / `43.12 MiB` kv6 / `30.19 MiB` kv4).
pub fn swaRingBytes(c: *const step5_config.Config, kv_bits: u64) u64 {
    var s: Sum = .{};
    kvArrays(&s, c, kv_bits, c.slidingLayerCount(), c.sliding_window);
    return s.total;
}

/// Pool-classed bytes of all sparse layers' `pending_key` + `pending_z` (`[block, 1, proxy_dim]` BF16; `736 KiB` on release).
pub fn pendingBytes(c: *const step5_config.Config) u64 {
    const sparse: u64 = c.sparseLayerCount();
    const block: u64 = c.sparse_config.region_block_size;
    if (sparse == 0 or block <= 1 or c.sparse_config.proxy_dim == 0) return 0;
    var s: Sum = .{};
    s.add(2 * sparse, block * @as(u64, c.sparse_config.proxy_dim) * bf16b);
    return s.total;
}

/// Most rows a growable row store that has held `rows` tokens can hold (`row_store.capBound` at `rows_grow_div = 16`).
pub fn capRows(rows: u64) u64 {
    return row_store.capBound(@intCast(rows), rows_grow_div);
}

/// One complete request state `rows` tokens deep, each buffer at its engine-pool size class:
/// - full-attention K+V stores grown to `capRows(rows)` when `rows > 0`,
/// - sparse E4M3fn summary stores grown to `capRows(rows / region_block_size)` when at least one region is complete,
/// - sliding-window rings (`sliding_window` rows per sliding layer),
/// - sparse `pending_key` and `pending_z` buffers (`[region_block_size, 1, proxy_dim]` BF16 per sparse layer).
pub fn stateBytes(c: *const step5_config.Config, kv_bits: u64, rows: u64) u64 {
    var s: Sum = .{};
    if (rows > 0) kvArrays(&s, c, kv_bits, c.fullLayerCount(), capRows(rows));
    kvArrays(&s, c, kv_bits, c.slidingLayerCount(), c.sliding_window);
    const sparse: u64 = c.sparseLayerCount();
    const block: u64 = c.sparse_config.region_block_size;
    if (sparse > 0 and block > 0 and c.sparse_config.proxy_dim > 0) {
        const regions = rows / block;
        if (regions > 0) s.add(sparse, capRows(regions) * @as(u64, c.sparse_config.proxy_dim) * fp8b);
        if (block > 1) s.add(2 * sparse, block * @as(u64, c.sparse_config.proxy_dim) * bf16b);
    }
    return s.total;
}

/// One restore point's own fixed state (pool-classed): all sliding-window rings plus all sparse pending buffers.
pub fn pointBytes(c: *const step5_config.Config, kv_bits: u64) u64 {
    return swaRingBytes(c, kv_bits) +| pendingBytes(c);
}

/// All `point_slots` fixed restore-point slots reserved with a request's state.
pub fn pointsBytes(c: *const step5_config.Config, kv_bits: u64) u64 {
    return @as(u64, point_slots) *| pointBytes(c, kv_bits);
}

/// The double-buffered FP32 logits pair at `joined` rows (`@max(1, joined)`).
pub fn logitsBytes(c: *const step5_config.Config, joined: u64) u64 {
    const rows = @max(@as(u64, 1), joined);
    var s: Sum = .{};
    s.add(2, rows * @as(u64, c.vocab_size) * f32b);
    return s.total;
}

/// Per-token rate as held by a growable store in the engine pool: both `rows_grow_div` (+1/16) and `pool_class.steps`
/// (+1/16) slacks counted so `per_token * reach + fixed >= stateBytes(reach) + logitsBytes(joined)` for every reach.
pub fn heldRate(rate: u64) u64 {
    const capped = rate +| (std.math.divCeil(u64, rate, rows_grow_div) catch unreachable);
    return capped +| (std.math.divCeil(u64, capped, pool_class.steps) catch unreachable);
}

fn kvBufsPerLayer(kv_bits: u64) u64 {
    return if (kv_bits >= 16) 2 else 6;
}

/// MLX-free joined-rows cap matching `step5_plan.joinedRows` (`32` on NAX, `8` on SIMD).
pub fn joinedRowsCap(config: *const model_mod.ModelConfig) u64 {
    if (!@import("../cooler_side.zig").onEngine(config)) return 1;
    const exl3 = @import("sushi_exl3");
    const hw_max: usize = if (exl3.kernels.gemmNaxOn()) @intCast(exl3.policy.NAX_ROWS_MAX) else @intCast(exl3.policy.PROJECT_ROWS_MAX);
    if (config.expert_resident) return hw_max;
    const c = config.step5 orelse return 1;
    if (c.moe_num_experts == 0 or c.moe_top_k == 0 or hw_max <= 1) return 1;
    const by_slots = config.expert_cache_slots / c.moe_top_k;
    return if (by_slots < 2) 1 else @min(hw_max, by_slots);
}

/// Maximum concurrent request slots joined in one tick (decoupled from the 32-row grouped verify ceiling).
pub const max_joined_slots: u64 = 16;

/// Rows held by each request's double-buffered logits block (`step5_model.Model.requestLogitsRows`):
/// `max_verify_rows` (`4`) when MTP is active, `1` otherwise, decoupled from `joined` (up to `32` rows across slots).
pub fn requestLogitsRows(mtp_active: bool) u64 {
    return if (mtp_active) max_verify_rows else 1;
}

/// SSD write-through copy permit for restore points (0 when off or RAM prefix cache is active).
pub fn checkpointCap(config: *const model_mod.ModelConfig, chunk: u64) u64 {
    const base = bills_policy.launchCheckpointStride(config);
    const stride: u64 = bills_ledger.walkStride(config, base, chunk);
    if (stride == 0 or bills_policy.ramTierOn(config) or bills_policy.diskBytesFor(config) == 0) return 0;
    return server_state.disk_writer_permit_bytes;
}

/// Widest verify block for MTP-3: pending token `t1` plus up to 3 drafted tokens.
pub const max_verify_rows: u64 = 4;

/// Maximum MTP layers supported per request (`step5_mtp.max_layers`).
pub const max_mtp_layers: u64 = 3;

/// Exact pool-classed bytes of one `MtpRequestState` after `reserve()` (active sliding rings + rollback mark rings +
/// pending tail `[1, H]` FP32 slots for all `min(num_nextn_predict_layers, max_mtp_layers)` MTP layers).
/// Returns 0 when `c.num_nextn_predict_layers == 0`.
pub fn drafterStateBytes(c: *const step5_config.Config, kv_bits: u64) u64 {
    const n_mtp: u64 = @min(@as(u64, c.num_nextn_predict_layers), max_mtp_layers);
    if (n_mtp == 0 or c.sliding_window == 0) return 0;
    const heads: u64 = c.num_attention_groups;
    const hdim: u64 = c.head_dim;
    const window: u64 = c.sliding_window;
    var per_layer_ring: u64 = 0;
    if (kv_bits >= 16) {
        per_layer_ring = 2 *| pool_class.poolBytes(@intCast(window * heads * hdim * bf16b));
    } else {
        const groups = hdim / kv_group_size;
        const codes_b = pool_class.poolBytes(@intCast(window * heads * hdim * kv_bits / 8));
        const sb_b = pool_class.poolBytes(@intCast(window * heads * groups * bf16b));
        per_layer_ring = 2 *| codes_b +| 4 *| sb_b;
    }
    const tail_b = pool_class.poolBytes(@intCast(@as(u64, c.hidden_size) * f32b));
    // Active ring + mark ring + tail_h + mark_tail_h per MTP layer.
    return n_mtp *| (2 *| per_layer_ring +| 2 *| tail_b);
}

/// Pool-classed fixed handover buffers per request when MTP-3 is active (`hidden_fixed [1, H]`,
/// `verify_hiddens_fixed [4, H]`, and backbone pre-verify `mark_fixed` snapshot).
pub fn drafterHandoverBytes(c: *const step5_config.Config, kv_bits: u64) u64 {
    if (c.num_nextn_predict_layers == 0) return 0;
    const h_one = pool_class.poolBytes(@intCast(@as(u64, c.hidden_size) * f32b));
    const h_verify = pool_class.poolBytes(@intCast(max_verify_rows * @as(u64, c.hidden_size) * f32b));
    return h_one +| h_verify +| stateBytes(c, kv_bits, 0);
}

/// Closed-form static-ledger request terms from `step5_config.Config` alone (zero MLX dependency).
/// `joined` is the load's joined-row cap (at least 1); `copy_cap` is the SSD write-through permit (0 when off).
pub fn ledgerTermsFor(c: *const step5_config.Config, kv_bits: u64, joined: u64, copy_cap: u64) Terms {
    return ledgerTermsForWithMtp(c, kv_bits, joined, copy_cap, false);
}

/// Closed-form static-ledger request terms, including MTP-3 per-request sliding rings, handover buffers,
/// verify rollback mark, and verify-width logits when `mtp_on` is true.
pub fn ledgerTermsForWithMtp(c: *const step5_config.Config, kv_bits: u64, joined: u64, copy_cap: u64, mtp_on: bool) Terms {
    const full: u64 = c.fullLayerCount();
    const sparse: u64 = c.sparseLayerCount();
    const raw_rate = stateBytesPerToken(c, kv_bits);
    const rate = heldRate(raw_rate);

    // Growable store 64-row minimum floors (full K+V and sparse summary) plus one pool page rounding slack per buffer.
    const kv_floor_raw = @as(u64, 64) *| full *| kvRowBytes(c, kv_bits);
    const summary_floor_raw = if (sparse > 0 and c.sparse_config.region_block_size > 0)
        @as(u64, 64) *| sparse *| @as(u64, c.sparse_config.proxy_dim) *| fp8b
    else
        0;
    const store_bufs = full *| kvBufsPerLayer(kv_bits) +| sparse;
    const floors = heldRate(kv_floor_raw) +| heldRate(summary_floor_raw) +| store_bufs *| pool_class.page_bytes;
    const mtp_active = mtp_on and c.num_nextn_predict_layers > 0;
    // Per-request `logits_fixed` holds only that request's own slice (`4` with MTP, `1` without),
    // decoupled from `joined` (up to 32 total rows across slots) so 32-row widening adds 0 B per slot.
    _ = joined;
    const logits_rows = requestLogitsRows(mtp_active);
    const mtp_fixed = if (mtp_active)
        drafterStateBytes(c, kv_bits) +| drafterHandoverBytes(c, kv_bits) +| rate *| max_verify_rows
    else
        0;

    return .{
        .per_token = rate,
        .fixed = stateBytes(c, kv_bits, 0) +| floors +| logitsBytes(c, logits_rows) +| mtp_fixed,
        .points = pointsBytes(c, kv_bits),
        .copy_cap = copy_cap,
    };
}

/// `arch.bill` hook called by `bills.ledgerTermsAt`: closed-form static-ledger terms for Step-5.
pub fn ledgerTerms(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) ?Terms {
    const c = config.step5 orelse return null;
    const mtp_on = config.stream_mtp_head and c.num_nextn_predict_layers > 0;
    return ledgerTermsForWithMtp(&c, kv_bits, joinedRowsCap(config), checkpointCap(config, chunk), mtp_on);
}

const testing = std.testing;

test "step5 bill: release per-token rates, D97 figures, SWA rings, and pending buffers match docs/step5-arch.md §3.4" {
    const a = testing.allocator;
    const json = try step5_config.allocReleaseConfigJson(a);
    defer a.free(json);
    const c = try step5_config.parseSlice(a, json);

    try testing.expectEqual(@as(u64, 70_656), kvBytesPerToken(&c));
    try testing.expectEqual(@as(u64, 736), summaryBytesPerToken(&c));

    // Exact §3.4 table: raw per-token rates and single-slack D97 billed rates.
    try testing.expectEqual(@as(u64, 71_392), stateBytesPerToken(&c, 16));
    try testing.expectEqual(@as(u64, 75_854), d97BytesPerToken(&c, 16));
    try testing.expectEqual(@as(u64, 38_272), stateBytesPerToken(&c, 8));
    try testing.expectEqual(@as(u64, 40_664), d97BytesPerToken(&c, 8));
    try testing.expectEqual(@as(u64, 29_440), stateBytesPerToken(&c, 6));
    try testing.expectEqual(@as(u64, 31_280), d97BytesPerToken(&c, 6));
    try testing.expectEqual(@as(u64, 20_608), stateBytesPerToken(&c, 4));
    try testing.expectEqual(@as(u64, 21_896), d97BytesPerToken(&c, 4));

    // Exact §3.4 pool-classed fixed SWA-512 rings (`69` sliding layers) and `23` pending `[8,1,256]` BF16 buffers.
    try testing.expectEqual(@as(u64, 108_527_616), swaRingBytes(&c, 16)); // 103.50 MiB exact
    try testing.expectEqual(@as(u64, 58_785_792), swaRingBytes(&c, 8)); // 56.0625 MiB (56.06 MiB)
    try testing.expectEqual(@as(u64, 45_219_840), swaRingBytes(&c, 6)); // 43.125 MiB (43.12 MiB)
    try testing.expectEqual(@as(u64, 31_653_888), swaRingBytes(&c, 4)); // 30.1875 MiB (30.19 MiB)
    try testing.expectEqual(@as(u64, 736 * 1024), pendingBytes(&c)); // 736 KiB exact (23 * 2 * 16 KiB)

    // Raw fixed bytes <= pool-classed pointBytes == stateBytes(0).
    for ([_]u64{ 16, 8, 6, 4 }) |bits| {
        try testing.expect(stateFixedBytes(&c, bits) <= pointBytes(&c, bits));
        try testing.expectEqual(pointBytes(&c, bits), stateBytes(&c, bits, 0));
        try testing.expectEqual(@as(u64, point_slots) * pointBytes(&c, bits), pointsBytes(&c, bits));
    }

    // `kvBytesPerToken` agrees with `dense * (2*bits + 1) / 32` (`bills.kvBytesPerTokenAtBits`).
    const dense = kvBytesPerToken(&c);
    for ([_]u64{ 8, 6, 4 }) |bits| {
        try testing.expectEqual(dense * (2 * bits + 1) / 32, @as(u64, c.fullLayerCount()) * kvRowBytes(&c, bits));
    }
}

test "step5 bill: ledgerTerms upper-bounds pool-classed stateBytes + logitsBytes at every reach (zero under-billing)" {
    const a = testing.allocator;
    const json = try step5_config.allocReleaseConfigJson(a);
    defer a.free(json);
    const release = try step5_config.parseSlice(a, json);
    const tiny = try step5_config.parseSlice(a, step5_config.tiny_oracle_config);

    const reaches = [_]u64{ 0, 1, 2, 7, 8, 9, 15, 16, 31, 63, 64, 65, 127, 128, 511, 512, 513, 1024, 4096, 8192, 65_536, 262_144, 1_048_576 };
    for ([_]step5_config.Config{ release, tiny }) |c| {
        for ([_]u64{ 16, 8, 6, 4 }) |bits| {
            for ([_]bool{ false, true }) |mtp_on| {
                const mtp_active = mtp_on and c.num_nextn_predict_layers > 0;
                const terms_16 = ledgerTermsForWithMtp(&c, bits, 16, 0, mtp_on);
                const terms_32 = ledgerTermsForWithMtp(&c, bits, 32, 0, mtp_on);
                // Decoupled per-request logits (1 plain / 4 MTP): widening joined from 16 to 32 adds 0 B per slot.
                try testing.expectEqual(terms_16.fixed, terms_32.fixed);
                try testing.expectEqual(terms_16.per_token, terms_32.per_token);
                const logits = logitsBytes(&c, requestLogitsRows(mtp_active));
                const mtp_actual = if (mtp_active) drafterStateBytes(&c, bits) +| drafterHandoverBytes(&c, bits) else 0;
                var prev_state: u64 = 0;
                for (reaches) |r| {
                    const actual = stateBytes(&c, bits, r);
                    try testing.expect(actual >= prev_state);
                    prev_state = actual;
                    const billed = terms_32.per_token * r + terms_32.fixed;
                    try testing.expect(billed >= actual + logits + mtp_actual);
                }
                // Monotonicity across kv_bits: tighter quant never bills more per token; on release (arrays > 1 page) points also shrink.
                if (bits < 16) {
                    try testing.expect(terms_32.per_token < ledgerTermsForWithMtp(&c, 16, 32, 0, mtp_on).per_token);
                    if (c.sliding_window >= 64) try testing.expect(terms_32.points < ledgerTermsForWithMtp(&c, 16, 32, 0, mtp_on).points);
                }
            }
        }
    }

    // `joinedRowsCap` matches NAX = 32 vs SIMD = 8 (and streamed cache scaling).
    {
        const exl3 = @import("sushi_exl3");
        var cfg = model_mod.ModelConfig{ .model_type = "step5_vl", .expert_resident = true, .cooler = .{ .for_test = true }, .step5 = release };
        {
            const scope = exl3.device.forceMatrix(true);
            defer scope.end();
            try testing.expectEqual(@as(u64, 32), joinedRowsCap(&cfg));
            cfg.expert_resident = false;
            cfg.expert_cache_slots = 128;
            try testing.expectEqual(@as(u64, 16), joinedRowsCap(&cfg));
            cfg.expert_cache_slots = 256;
            try testing.expectEqual(@as(u64, 32), joinedRowsCap(&cfg));
        }
        {
            const scope = exl3.device.forceMatrix(false);
            defer scope.end();
            cfg.expert_resident = true;
            try testing.expectEqual(@as(u64, 8), joinedRowsCap(&cfg));
        }
    }

    // Sanity check context sizing via `ledger.contextFor` on 256G/512G rooms at kv8 & kv4.
    const kv8 = ledgerTermsFor(&release, 8, 32, 0);
    const kv4 = ledgerTermsFor(&release, 4, 32, 0);
    const ctx_64g_kv8 = ledger.contextFor(64 << 30, kv8, release.max_position_embeddings);
    const ctx_64g_kv4 = ledger.contextFor(64 << 30, kv4, release.max_position_embeddings);
    try testing.expect(ctx_64g_kv8 > 1_000_000 or ctx_64g_kv8 == release.max_position_embeddings);
    try testing.expectEqual(release.max_position_embeddings, ctx_64g_kv4);
    try testing.expect(kv8.at(ctx_64g_kv8) <= (64 << 30));
    try testing.expect(kv4.at(ctx_64g_kv4) <= (64 << 30));
}
