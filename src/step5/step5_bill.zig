//! Step-5's static-bill math (strictly MLX-free, host tier): per-token KV + DSA E4M3fn block-8 summary rates,
//! pool-classed fixed SWA-512 rings and pending buffers, growable row-store bounds (`row_store.capBound`), and
//! closed-form `ledger.RequestTerms` (`docs/step5-arch.md` §3.4).
const std = @import("std");
const ledger = @import("../billing/ledger.zig");
const model_mod = @import("../model.zig");
const bills_policy = @import("../billing/policy.zig");
const bills_ledger = @import("../billing/ledger_plan.zig");
const server_state = @import("../server_state.zig");
const pool_class = @import("../tensor/pool_class.zig");
const plan_region = @import("../tensor/plan/plan_region.zig");
const row_store = @import("../row_store.zig");
const step5_config = @import("step5_config.zig");
const prefix_cache_mod = @import("../prefix_cache.zig");
const prefix_controller = @import("../arch/prefix_controller.zig");

pub const Terms = ledger.RequestTerms;

/// Row-store growth divisor (`row_store.capBound(rows, rows_grow_div)`): a 1/16th slack on each in-place grow.
/// Comptime-verified against `step5_store.rows_grow_div` in `step5_plan.zig` so `step5_bill.zig` stays strictly MLX-free.
pub const rows_grow_div: usize = 16;
/// Live restore points held by a running request (`step5_model.live_point_cap`): covers
/// `[last_grid, prompt_end, reply_end]` without evicting mid-turn.
pub const live_point_cap: usize = 3;
/// Live restore points retained in RAM by a parked conversation (`step5_prefix.record_point_cap`):
/// 2 full turns (`prompt_end` + `reply_end`) for instant zero-copy edit/regenerate/rewind while
/// older grid points already live on SSD. Sized below `prefix_controller.default_live_point_cap`
/// (`8`, suited to 5–10 MiB points) because each Step-5 point holds 69 SWA-512 rings (`56.8 MiB` at
/// `kv8`, `104.2 MiB` at BF16).
pub const record_point_cap: usize = 4;
/// Fixed point slots kept beside a request's state (`live_point_cap + record_point_cap = 7`, down
/// from `12` — saving `284 MiB` at `kv8` / `521 MiB` at BF16 per seat).
pub const point_slots: usize = live_point_cap + record_point_cap;
/// Affine KV group size: `head_dim = 192` is an exact multiple (`3` groups/head); comptime-verified against `step5_kv.group_size`.
pub const kv_group_size: u64 = 64;

/// Widest verify block for MTP-3: pending token `t1` plus up to 3 drafted tokens; comptime-verified against `step5_forward.verify_rows_max`.
pub const max_verify_rows: u64 = 4;
/// Maximum MTP layers supported per request; comptime-verified against `step5_mtp.max_layers`.
pub const max_mtp_layers: u64 = 3;

const f32b: u64 = 4;
const bf16b: u64 = 2;
const fp8b: u64 = 1;

/// Number of layers that allocate `DsaState` E4M3fn summaries and pending buffers.
/// `Request.initStates` (`step5_model.zig`) initializes a `DsaState` with `proxy_dim > 0` on every `.full` layer
/// whenever `sparse_config.enabled` (matching `c.sparseLayerCount()` on release where `apply_to_layer_types == ["full_attention"]`).
fn dsaSummaryLayerCount(c: *const step5_config.Config) u64 {
    if (!c.sparse_config.enabled) return 0;
    return c.fullLayerCount();
}

/// One layer's K+V row bytes at `kv_bits` (`>= 16`: BF16; `4`/`6`/`8`: affine group-64 codes + BF16 scale & bias).
pub fn kvRowBytes(c: *const step5_config.Config, kv_bits: u64) u64 {
    const heads: u64 = c.num_attention_groups;
    const hdim: u64 = c.head_dim;
    if (kv_bits >= 16) return 2 *| heads *| hdim *| bf16b;
    const codes = (heads *| hdim *| kv_bits) / 8;
    const groups = hdim / kv_group_size;
    const scales_biases = heads *| groups *| 2 *| bf16b;
    return 2 *| (codes +| scales_biases);
}

/// The part of a token's state a KV width narrows, as BF16: every full-attention layer's K+V row (`23 * 3,072 = 70,656`
/// B/tok on release; `bills.kvBytesPerTokenAtBits` maps it to affine `kv8`/`kv6`/`kv4` exactly).
pub fn kvBytesPerToken(c: *const step5_config.Config) u64 {
    return @as(u64, c.fullLayerCount()) *| kvRowBytes(c, 16);
}

/// Amortized per-token bytes of the DSA E4M3fn block-`region_block_size` summary across all sparse layers
/// (`23 * 256 / 8 = 736` B/tok on release). Rounds up if `sparse * proxy_dim` is not divisible by `region_block_size`.
pub fn summaryBytesPerToken(c: *const step5_config.Config) u64 {
    const sparse: u64 = dsaSummaryLayerCount(c);
    const block: u64 = c.sparse_config.region_block_size;
    if (sparse == 0 or block == 0 or c.sparse_config.proxy_dim == 0) return 0;
    return std.math.divCeil(u64, sparse *| @as(u64, c.sparse_config.proxy_dim) *| fp8b, block) catch unreachable;
}

/// Raw per-token state bytes at `kv_bits`: full-layer K+V + amortized E4M3fn block-8 summary
/// (`71,392` BF16 / `38,272` kv8 / `29,440` kv6 / `20,608` kv4 on release).
pub fn stateBytesPerToken(c: *const step5_config.Config, kv_bits: u64) u64 {
    return @as(u64, c.fullLayerCount()) *| kvRowBytes(c, kv_bits) +| summaryBytesPerToken(c);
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
    const swa = sliding *| @as(u64, c.sliding_window) *| kvRowBytes(c, kv_bits);
    const pending = pendingRawBytes(c);
    return swa +| pending;
}

fn pendingRawBytes(c: *const step5_config.Config) u64 {
    const sparse: u64 = dsaSummaryLayerCount(c);
    const block: u64 = c.sparse_config.region_block_size;
    if (sparse == 0 or block <= 1 or c.sparse_config.proxy_dim == 0) return 0;
    // Two BF16 buffers per sparse layer: `pending_key` and `pending_z`, each `[region_block_size, 1, proxy_dim]`.
    return sparse *| 2 *| block *| @as(u64, c.sparse_config.proxy_dim) *| bf16b;
}

fn poolBytesU64(bytes: u64) u64 {
    const n = std.math.cast(usize, bytes) orelse return std.math.maxInt(u64);
    return pool_class.poolBytes(n);
}

/// A sum of arrays at the engine pool's size classes.
const Sum = struct {
    total: u64 = 0,
    fn add(self: *Sum, count: u64, bytes: u64) void {
        if (count == 0 or bytes == 0) return;
        self.total +|= count *| poolBytesU64(bytes);
    }
};

/// `layers` layers' K and V buffers holding `held` rows each at `kv_bits`.
fn kvArrays(s: *Sum, c: *const step5_config.Config, kv_bits: u64, layers: u64, held: u64) void {
    if (layers == 0 or held == 0) return;
    const heads: u64 = c.num_attention_groups;
    const hdim: u64 = c.head_dim;
    if (kv_bits >= 16) {
        s.add(2 *| layers, held *| heads *| hdim *| bf16b);
    } else {
        const groups = hdim / kv_group_size;
        s.add(2 *| layers, (held *| heads *| hdim *| kv_bits) / 8);
        s.add(4 *| layers, held *| heads *| groups *| bf16b);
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
    const sparse: u64 = dsaSummaryLayerCount(c);
    const block: u64 = c.sparse_config.region_block_size;
    if (sparse == 0 or block <= 1 or c.sparse_config.proxy_dim == 0) return 0;
    var s: Sum = .{};
    s.add(2 *| sparse, block *| @as(u64, c.sparse_config.proxy_dim) *| bf16b);
    return s.total;
}

/// Most rows a growable row store that has held `rows` tokens can hold (`row_store.capBound` at `rows_grow_div = 16`).
pub fn capRows(rows: u64) u64 {
    const n = std.math.cast(usize, rows) orelse return std.math.maxInt(u64);
    return row_store.capBound(n, rows_grow_div);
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
    const sparse: u64 = dsaSummaryLayerCount(c);
    const block: u64 = c.sparse_config.region_block_size;
    if (sparse > 0 and block > 0 and c.sparse_config.proxy_dim > 0) {
        const regions = rows / block;
        if (regions > 0) s.add(sparse, capRows(regions) *| @as(u64, c.sparse_config.proxy_dim) *| fp8b);
        if (block > 1) s.add(2 *| sparse, block *| @as(u64, c.sparse_config.proxy_dim) *| bf16b);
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
    s.add(2, rows *| @as(u64, c.vocab_size) *| f32b);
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

/// MLX-free joined-rows cap matching `step5_plan.joinedRows` (`32` on NAX, `16` on SIMD).
pub fn joinedRowsCap(config: *const model_mod.ModelConfig) u64 {
    if (!@import("../cooler_side.zig").onEngine(config)) return 1;
    const exl3 = @import("sushi_exl3");
    const hw_max: usize = if (exl3.kernels.gemmNaxOn()) @intCast(exl3.policy.NAX_ROWS_MAX) else @intCast(exl3.policy.ROWS_SMAT_MAX);
    if (config.expert_resident) return hw_max;
    const c = config.step5 orelse return 1;
    if (c.moe_num_experts == 0 or c.moe_top_k == 0 or hw_max <= 1) return 1;
    // Matches `arch/sched.streamedRowsCap` (`streamed_cold_headroom = 3`), MLX-free for host tests.
    const cold_excess = (c.moe_num_experts -| config.expert_cache_slots) -| c.moe_top_k;
    const per_row = c.moe_top_k + (3 * c.moe_top_k * cold_excess) / c.moe_num_experts;
    const by_slots = config.expert_cache_slots / per_row;
    return if (by_slots < 2) 1 else @min(hw_max, by_slots);
}

/// Maximum concurrent request slots joined in one tick (decoupled from the 32-row grouped verify ceiling).
pub const max_joined_slots: u64 = 16;

/// Rows held by each request's double-buffered logits block (`step5_model.Model.requestLogitsRows`):
/// `max_verify_rows` (`4`) when MTP is active, `1` otherwise, decoupled from `joined` (up to `32` rows across slots).
pub fn requestLogitsRows(mtp_active: bool) u64 {
    return if (mtp_active) max_verify_rows else 1;
}

/// SSD write-through copy permit for restore points (0 when SSD-first write-through is inactive).
pub fn checkpointCap(config: *const model_mod.ModelConfig, chunk: u64) u64 {
    const base = bills_policy.launchCheckpointStride(config);
    const stride: u64 = bills_ledger.walkStride(config, base, chunk);
    if (stride == 0 or !prefix_cache_mod.ssdFirstActive(config, bills_policy.diskTierOn(config), bills_policy.ramTierOn(config))) return 0;
    return server_state.disk_writer_permit_bytes;
}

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
        per_layer_ring = 2 *| poolBytesU64(window *| heads *| hdim *| bf16b);
    } else {
        const groups = hdim / kv_group_size;
        const codes_b = poolBytesU64((window *| heads *| hdim *| kv_bits) / 8);
        const sb_b = poolBytesU64(window *| heads *| groups *| bf16b);
        per_layer_ring = 2 *| codes_b +| 4 *| sb_b;
    }
    const tail_b = poolBytesU64(@as(u64, c.hidden_size) *| f32b);
    // Active ring + mark ring + tail_h + mark_tail_h per MTP layer.
    return n_mtp *| (2 *| per_layer_ring +| 2 *| tail_b);
}

/// Pool-classed fixed handover buffers per request when MTP-3 is active (`hidden_fixed [1, H]`,
/// `verify_hiddens_fixed [4, H]`, and backbone pre-verify `mark_fixed` snapshot).
pub fn drafterHandoverBytes(c: *const step5_config.Config, kv_bits: u64) u64 {
    if (c.num_nextn_predict_layers == 0) return 0;
    const h_one = poolBytesU64(@as(u64, c.hidden_size) *| f32b);
    const h_verify = poolBytesU64(max_verify_rows *| @as(u64, c.hidden_size) *| f32b);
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
    const sparse: u64 = dsaSummaryLayerCount(c);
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

/// SSD bytes one cached token adds to an entry at `kv_bits`: growing full-layer K+V + E4M3fn summary rows once
/// (`stateBytesPerToken`), plus its amortized share of the fixed sliding rings and DSA pending buffers written
/// on each `row_span = 8192` restore-point grid (`ceil(stateFixedBytes / row_span)`).
/// Release geometry: `84,663` BF16 / `45,333` kv8 / `34,845` kv6 / `24,357` kv4 B/tok.
pub fn diskBytesPerToken(c: *const step5_config.Config, kv_bits: u64) u64 {
    const span: u64 = prefix_controller.default_row_span;
    return stateBytesPerToken(c, kv_bits) +| (stateFixedBytes(c, kv_bits) +| span - 1) / span;
}

/// `arch.bill` hook called by `bills_policy.diskBytesPerToken`.
pub fn diskTokenBytes(config: *const model_mod.ModelConfig, kv_bits: u64) ?u64 {
    const c = config.step5 orelse return null;
    return diskBytesPerToken(&c, kv_bits);
}

/// `arch.bill` hook called by `bills.ledgerTermsAt`: closed-form static-ledger terms for Step-5.
pub fn ledgerTerms(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) ?Terms {
    const c = config.step5 orelse return null;
    const mtp_on = config.stream_mtp_head and c.num_nextn_predict_layers > 0;
    return ledgerTermsForWithMtp(&c, kv_bits, joinedRowsCap(config), checkpointCap(config, chunk), mtp_on);
}

/// Host-tier mirror of `tensor/quantized.partialsBytesMost` (pure integer math so `step5_bill.zig` stays
/// strictly MLX-free inside `test-host`; parity verified against `tensor/quantized.partialsBytesMost` in `step5_plan_test.zig`).
pub fn affineSplitKPartialsBytes(rows: u64, out_w: u64, in_w: u64, group: u64, x_bytes: u64) u64 {
    if (rows == 0 or out_w == 0 or in_w == 0) return 0;
    const n_tiles = (out_w +| 31) / 32;
    const m_tiles = (rows +| 31) / 32;
    const tiles_prod = n_tiles *| m_tiles;
    if (tiles_prod == 0) return 0;
    var split_simd: u64 = @max(@as(u64, 1), 512 / tiles_prod);
    const k_align: u64 = if (group > 32) group else 32;
    split_simd = @min(split_simd, in_w / k_align);
    while (split_simd > 1 and in_w % (split_simd *| k_align) != 0) split_simd -= 1;
    split_simd = @max(split_simd, 1);

    var split_nax: u64 = 1;
    if (rows <= 64 and in_w >= 64 and in_w % 64 == 0) {
        const tiles_nax = (out_w +| 63) / 64;
        if (tiles_nax > 0 and tiles_nax < 256 and !(in_w < 512 and tiles_nax >= 64)) {
            var s = @min(@as(u64, 16), @max(@as(u64, 1), (320 +| tiles_nax - 1) / tiles_nax));
            if (s == 3 and tiles_nax < 128) s = 4;
            if (tiles_nax *| s == 160) s = @min(@as(u64, 16), s *| 2);
            const k_align_nax: u64 = @max(group, @as(u64, 64));
            s = @min(s, in_w / k_align_nax);
            while (s > 1 and in_w % (s *| k_align_nax) != 0) s -= 1;
            split_nax = @max(s, 1);
        }
    }
    const simd_bytes: u64 = if (split_simd > 1) split_simd *| rows *| out_w *| x_bytes else 0;
    const nax_bytes: u64 = if (split_nax > 1) split_nax *| rows *| out_w *| 4 else 0;
    return @max(simd_bytes, nax_bytes);
}

/// Host-tier mirror of `tensor/matmul.splitKNaxPartialsBytesMost`: worst-case FP32 split-K NAX
/// partials for dense `[rows, in_w] @ [in_w, out_w]` on Class.d, covering both the `M = 4..64`
/// small-M regime and the general high-`K` `steelPath` branch for any `M >= 4`.
pub fn denseSplitKNaxPartialsBytes(rows: u64, out_w: u64, in_w: u64) u64 {
    if (rows < 4 or out_w == 0 or in_w == 0) return 0;
    const big = @max(rows, out_w);
    const high_k = in_w >= 3 *| big or (big <= 1024 and in_w > 2 *| big);
    const small_m = rows <= 64 and in_w >= 1024 and (out_w +| 63) / 64 < 256;
    if (!high_k and !small_m) return 0;
    if (rows <= 64 and in_w >= 1024) {
        const tiles_n = (out_w +| 63) / 64;
        var want: u64 = if (tiles_n <= 16) 16 else if (tiles_n <= 48) 8 else if (tiles_n < 256) 4 else 2;
        if (tiles_n *| want == 160) want *|= 2;
        const parts = @min(want, @max(@as(u64, 2), in_w / 256));
        const raw_part = (in_w +| parts - 1) / parts;
        const part_size = @max(@as(u64, 256), (raw_part +| 31) / 32 *| 32);
        const parts_n = (in_w +| part_size - 1) / part_size;
        return @max(parts_n, @max(@as(u64, 3), want)) *| rows *| out_w *| 4;
    }
    var part_size: u64 = if (rows <= 2048 and out_w <= 2048) 2048 else 4096;
    if (in_w <= 1024) {
        part_size = in_w / 2;
    } else if (in_w <= 2048) {
        part_size = 1024;
    } else if (in_w <= 4096) {
        part_size = 2048;
    }
    if (part_size == 0) return 0;
    const parts_n = (in_w +| part_size - 1) / part_size;
    return @max(parts_n, @as(u64, 3)) *| rows *| out_w *| 4;
}

fn affineLinearBytes(v: step5_config.VisionConfig, rows: u64, in_w: u64, out_w: u64) u64 {
    if (rows == 0 or in_w == 0 or out_w == 0) return 0;
    const partials: u64 = if (v.quant) |q|
        if (q.group > 0 and in_w % q.group == 0)
            affineSplitKPartialsBytes(rows, out_w, in_w, q.group, bf16b)
        else
            denseSplitKNaxPartialsBytes(rows, out_w, in_w)
    else
        denseSplitKNaxPartialsBytes(rows, out_w, in_w);
    return 4 *| rows *| out_w +| partials;
}

/// Pre-load closed-form D97 arena bound (wide scratch + host ring x 2 + narrow floor) for Step-5's Perception ViT
/// (`step5_vision.Tower.encodeHost` -> `encodeImages`) over `n_patches` patches (single image, `B = 1`).
/// Accounts for outer `encodeImages` live tensors across `v.layers` blocks, one `forwardBlock` scope (LayerNorm,
/// QKV + 2D RoPE, chunked FP32-score attention accumulated in `bo`, MLP + QuickGELU), and the two 3x3 stride-2
/// downsamplers + `vit_large_projector`, plus D97 wide headroom (`plan_region.withWideHeadroom`) and host upload ring.
pub fn encodeArenaBytes(c: *const step5_config.Config, v: step5_config.VisionConfig, n_patches: u64) u64 {
    if (n_patches == 0) return 0;
    const d: u64 = v.width;
    const inter: u64 = v.mlp_inter;
    const h: u64 = v.heads;
    const c_in: u64 = v.num_channels;
    const p: u64 = v.patch_size;
    const feat: u64 = c_in *| p *| p;
    const layers: u64 = v.layers;
    const out_h: u64 = v.out_hidden;
    const n_seq: u64 = n_patches +| @intFromBool(v.use_cls_token);
    if (d == 0 or h == 0 or feat == 0) return 0;

    // Host ring upload: f32 CHW pixels `[1, C, H, W]` + bilinear position taps (idx + weights, 32 B/patch).
    const host_raw = 4 *| n_patches *| feat +| 32 *| n_patches;

    // Outer `encodeImages` scope (`o`): pixel casts, conv1/pos/ln_pre, and each block's retained output `x`.
    const outer_live = 8 *| n_patches *| feat +| (layers +| 4) *| (2 *| n_seq *| d);

    // One `forwardBlock` scope (`bo`, freed at end of each block):
    // - ln1 + QKV linear + 2D RoPE split + kt_f32
    // - chunked non-causal attention (q_f32, q@kt, scores, softmax, probs, out_chunks, concat)
    // - out_proj + ls1 + residual + ln2 + c_fc + quick_gelu + c_proj + ls2 + residual
    const s_block = 62 *| n_seq *| d +|
        14 *| h *| n_seq *| n_seq +|
        4 *| n_seq *| inter +|
        affineLinearBytes(v, n_seq, d, 3 *| d) +|
        affineLinearBytes(v, n_seq, d, d) +|
        affineLinearBytes(v, n_seq, d, inter) +|
        affineLinearBytes(v, n_seq, inter, d);

    // Spatial downsamplers (2x Conv2d 3x3 s=2 p=1 via im2col) + `vit_large_projector`.
    const g: u64 = std.math.sqrt(n_patches);
    const h1: u64 = (g +| 1) / 2;
    const c1: u64 = h1 *| h1;
    const h2: u64 = (h1 +| 1) / 2;
    const c2: u64 = h2 *| h2;
    const s_down = 22 *| c1 *| d +|
        affineLinearBytes(v, c1, 9 *| d, 2 *| d) +|
        44 *| c2 *| d +|
        affineLinearBytes(v, c2, 18 *| d, 4 *| d) +|
        affineLinearBytes(v, c2, 4 *| d, out_h) +|
        4 *| c2 *| out_h;

    const raw_scratch = outer_live +| @max(s_block, s_down);
    // First-fit placement slack (+1/16) before D97 wide headroom (`plan_region.withWideHeadroom`).
    const padded_scratch = raw_scratch +| (raw_scratch +| 15) / 16;
    const wide = plan_region.withWideHeadroom(.{ .scratch = padded_scratch, .host = host_raw }, plan_region.default_alignment);
    const wide_bytes = wide.scratch +| 2 *| wide.host;
    // Own per-model narrow arena alongside the shared wide arena (vocab-dominated logits/sample buffers, capped at 128 MiB).
    const narrow_floor: u64 = @min(@as(u64, 128 << 20), @as(u64, c.vocab_size) *| 1152);
    return wide_bytes +| narrow_floor;
}

/// Pre-load D97 arena floor contributed by Step-5's vision tower when `config.keeps_tower` is set; 0 when vision is off.
/// Step-5's D97 arena is sized to `wide_need.max(p.encode)` (`step5_plan.zig`) while per-request `step5_media.mediaBill`
/// prices only the output `Media` + host pixel upload; without this floor, `warmFloorChunkBytes` (text chunk 512)
/// under-bills a vision-enabled load's arena and causes `--memory-budget-gb` to over-allocate expert slots.
pub fn visionEncodeArenaFloor(config: *const model_mod.ModelConfig) u64 {
    if (!config.keeps_tower) return 0;
    const c = config.step5 orelse return 0;
    const v = c.vision_config orelse return 0;
    const g: u64 = v.baseGrid();
    return encodeArenaBytes(&c, v, g *| g);
}

/// Pre-load chunk transient floor hook (`bills_mlx.chunkCostLending` -> `warmChunkPeakBytes` / `warmFloorChunkBytes`):
/// bounds the text prefill transient from below by `visionEncodeArenaFloor` when the vision tower is kept (`keeps_tower`).
pub fn chunkTransientFloor(config: *const model_mod.ModelConfig) ?u64 {
    if (config.step5 == null) return null;
    return visionEncodeArenaFloor(config);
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

    // Tightened 7-slot per-seat point cap (`3` live + `4` record) and exact release `diskBytesPerToken` hook.
    try testing.expectEqual(@as(usize, 3), live_point_cap);
    try testing.expectEqual(@as(usize, 4), record_point_cap);
    try testing.expectEqual(@as(usize, 7), point_slots);
    try testing.expectEqual(@as(u64, 764_968_960), pointsBytes(&c, 16));
    try testing.expectEqual(@as(u64, 416_776_192), pointsBytes(&c, 8));
    try testing.expectEqual(@as(u64, 321_814_528), pointsBytes(&c, 6));
    try testing.expectEqual(@as(u64, 226_852_864), pointsBytes(&c, 4));

    const mc = model_mod.ModelConfig{ .model_type = "step5_vl", .step5 = c };
    for ([_]struct { bits: u64, want: u64 }{
        .{ .bits = 16, .want = 84_663 },
        .{ .bits = 8, .want = 45_333 },
        .{ .bits = 6, .want = 34_845 },
        .{ .bits = 4, .want = 24_357 },
    }) |tc| {
        try testing.expectEqual(tc.want, diskBytesPerToken(&c, tc.bits));
        try testing.expectEqual(@as(?u64, tc.want), diskTokenBytes(&mc, tc.bits));
        try testing.expectEqual(tc.want, bills_policy.diskBytesPerToken(&mc, tc.bits));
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

    // `joinedRowsCap` matches NAX = 64 vs SIMD = 16 (and streamed cache scaling).
    {
        const exl3 = @import("sushi_exl3");
        var cfg = model_mod.ModelConfig{ .model_type = "step5_vl", .expert_resident = true, .cooler = .{ .for_test = true }, .step5 = release };
        {
            const scope = exl3.device.forceMatrix(true);
            defer scope.end();
            try testing.expectEqual(@as(u64, 64), joinedRowsCap(&cfg));
            cfg.expert_resident = false;
            cfg.expert_cache_slots = 53;
            try testing.expectEqual(@as(u64, 1), joinedRowsCap(&cfg));
            cfg.expert_cache_slots = 128;
            try testing.expectEqual(@as(u64, 5), joinedRowsCap(&cfg));
            cfg.expert_cache_slots = 256;
            try testing.expectEqual(@as(u64, 18), joinedRowsCap(&cfg));
            cfg.expert_cache_slots = 320;
            try testing.expectEqual(@as(u64, 35), joinedRowsCap(&cfg));
        }
        {
            const scope = exl3.device.forceMatrix(false);
            defer scope.end();
            cfg.expert_resident = true;
            try testing.expectEqual(@as(u64, 16), joinedRowsCap(&cfg));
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

test "step5 bill: visionEncodeArenaFloor and chunkTransientFloor price the D97 encode arena only when keeps_tower is set" {
    const a = testing.allocator;
    const json = try step5_config.allocReleaseConfigJson(a);
    defer a.free(json);
    const c = try step5_config.parseSlice(a, json);
    const MiB: u64 = 1 << 20;

    var config = model_mod.ModelConfig{ .model_type = "step5_vl", .step5 = c, .has_vision = true };
    config.keeps_tower = false;
    try testing.expectEqual(@as(u64, 0), visionEncodeArenaFloor(&config));
    try testing.expectEqual(@as(?u64, 0), chunkTransientFloor(&config));

    config.keeps_tower = true;
    const floor_bf16 = visionEncodeArenaFloor(&config);
    // Release 52x52 (2,704 patches) D97 encode scratch + 2x host ring + narrow floor is ~2.5-3.3 GiB.
    try testing.expect(floor_bf16 >= 2_400 * MiB);
    try testing.expect(floor_bf16 < 3_500 * MiB);
    try testing.expectEqual(@as(?u64, floor_bf16), chunkTransientFloor(&config));

    // At 52x52 (`n_seq = 2704`), BF16 `c_proj` (`8960 -> 1536`) triggers high-K Split-K NAX (`8960 >= 3 * 2704`)
    // whereas affine q8 runs single-pass `qmm` (`floor_q8 <= floor_bf16`); at small grids (`n = 16`), q8 splits too.
    var q8_cfg = config;
    q8_cfg.step5.?.vision_config.?.quant = .{ .bits = 8, .group = 64 };
    const floor_q8 = visionEncodeArenaFloor(&q8_cfg);
    try testing.expect(floor_q8 >= 2_400 * MiB and floor_q8 <= floor_bf16);
    try testing.expect(encodeArenaBytes(&c, q8_cfg.step5.?.vision_config.?, 16) > 0);
    try testing.expectEqual(@as(u64, 0), encodeArenaBytes(&c, c.vision_config.?, 0));
    var v_zero_g = c.vision_config.?;
    v_zero_g.quant = .{ .bits = 8, .group = 0 };
    try testing.expect(encodeArenaBytes(&c, v_zero_g, 16) > 0);
    for ([_]u64{ 1, 2, 3, 5 }) |n| try testing.expect(encodeArenaBytes(&c, c.vision_config.?, n) > 0);
}

test "step5 bill: sparse-layer applicability matches Request.initStates and hostile u32 configs saturate without overflow" {
    const a = testing.allocator;
    const json = try step5_config.allocReleaseConfigJson(a);
    defer a.free(json);
    var c = try step5_config.parseSlice(a, json);

    // Release has apply_to_full = true, apply_to_sliding = false: bill matches sparseLayerCount.
    const release_summary = summaryBytesPerToken(&c);
    const release_pending = pendingBytes(&c);
    try testing.expect(release_summary > 0 and release_pending > 0);

    // Even if apply_to_full is false while sparse_config.enabled is true, Request.initStates still allocates
    // DsaState with proxy_dim > 0 on every full layer, so the bill must keep billing them (zero under-billing).
    c.sparse_config.apply_to_full = false;
    try testing.expectEqual(release_summary, summaryBytesPerToken(&c));
    try testing.expectEqual(release_pending, pendingBytes(&c));

    // Disabling sparse_config zeroes summary and pending bytes.
    c.sparse_config.enabled = false;
    try testing.expectEqual(@as(u64, 0), summaryBytesPerToken(&c));
    try testing.expectEqual(@as(u64, 0), pendingBytes(&c));

    // Hostile extreme u32 config fields saturate cleanly without panic or undefined overflow.
    var huge = c;
    huge.num_attention_groups = std.math.maxInt(u32);
    huge.head_dim = std.math.maxInt(u32);
    huge.sliding_window = std.math.maxInt(u32);
    huge.vocab_size = std.math.maxInt(u32);
    huge.hidden_size = std.math.maxInt(u32);
    huge.sparse_config.enabled = true;
    huge.sparse_config.proxy_dim = std.math.maxInt(u32);
    huge.sparse_config.region_block_size = 8;
    _ = kvRowBytes(&huge, 16);
    _ = kvRowBytes(&huge, 8);
    _ = stateBytesPerToken(&huge, 8);
    _ = stateFixedBytes(&huge, 8);
    _ = stateBytes(&huge, 8, 1024);
    _ = drafterStateBytes(&huge, 8);
    _ = drafterHandoverBytes(&huge, 8);
    _ = ledgerTermsForWithMtp(&huge, 8, 16, 0, true);
}

test "R5B-04b: step5 checkpointCap keeps copy_cap when RAM and SSD prefix tiers are both active" {
    const a = testing.allocator;
    const json = try step5_config.allocReleaseConfigJson(a);
    defer a.free(json);
    var cfg = model_mod.ModelConfig{ .model_type = "step5_vl", .step5 = try step5_config.parseSlice(a, json) };
    cfg.prefix_cache.stamped = true;
    cfg.prefix_cache.plan = .{
        .disk = .{ .mode = .cap, .bytes = 20 << 30, .source = .default },
        .ram = .{ .enabled = true, .bytes = 4 << 30, .source = .model_key },
    };
    try testing.expect(bills_policy.diskTierOn(&cfg));
    try testing.expect(bills_policy.ramTierOn(&cfg));
    try testing.expect(prefix_cache_mod.ssdFirstActive(&cfg, true, true));

    const terms = ledgerTerms(&cfg, 8, 4096).?;
    try testing.expectEqual(server_state.disk_writer_permit_bytes, terms.copy_cap);
}

test "step5: scores_picked_keys gives chunkCeiling == 16384 and accepts prefill_chunk_min = 16384 despite head_dim == 192" {
    const a = testing.allocator;
    const settings_resolve = @import("../settings_resolve.zig");
    const model_parse = @import("../model_parse.zig");
    const arch_flags = @import("../arch/flags.zig");
    const model_settings = @import("../model_settings.zig");
    const saved = settings_resolve.launch;
    defer settings_resolve.launch = saved;
    settings_resolve.launch = .{};

    const json = try step5_config.allocReleaseConfigJson(a);
    defer a.free(json);
    var cfg = try model_parse.parseConfigFromJson(a, json);
    defer cfg.deinit(a);
    try testing.expectEqual(@as(u32, 192), cfg.head_dim);
    try testing.expectEqual(@as(u32, 0), cfg.prefillScoreHeadDim());
    try testing.expectEqual(@as(u32, 16384), settings_resolve.chunkCeiling(&cfg));

    cfg.overrides.prefill_chunk_min = 16384;
    const picked = settings_resolve.chunkBounds(&cfg);
    try testing.expect(picked == .bounds);
    try testing.expectEqual(@as(u32, 16384), picked.bounds.min);
    try testing.expectEqual(@as(u32, 16384), picked.bounds.max);
    try testing.expect(picked.bounds.raised_by_min);

    var buf: [200]u8 = undefined;
    const fit = arch_flags.settingsFit(&cfg);
    try testing.expectEqual(@as(u32, 16384), fit.prefill_chunk_ceiling);
    try testing.expect(model_settings.refuseEdits(fit, null, &.{.{ .key = "prefill_chunk_min", .value = .{ .integer = 16384 } }}, &buf) == null);
}
