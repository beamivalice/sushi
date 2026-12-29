//! Hy4.1-Flash's bill (the `bill` slot of `arch.zig`): native 2.0 `billing/` rates for
//! **`sym_i8_gs16`** (`704 B/tok/L`, `8,448 B/tok` across 12 sparse layers, zero `c_biases`)
//! and BF16, plus DFly2.1 `logit_correction` verify reservations (`verify_width=8`, `query_width=7`).
const std = @import("std");
const model_mod = @import("../model.zig");
const ledger = @import("../billing/ledger.zig");
const bills_policy = @import("../billing/policy.zig");
const bills_ledger = @import("../billing/ledger_plan.zig");
const bills_server_state = @import("../runtime_state.zig");
const hy4_config = @import("hy4_config.zig");
const hy4_kv = @import("hy4_kv.zig");
const pool_class = @import("../tensor/pool_class.zig");
const plan_region = @import("../tensor/plan/plan_region.zig");
const vision_common = @import("../vision_common.zig");

pub const Terms = ledger.RequestTerms;

const f32b: u64 = 4;
const bf16b: u64 = 2;
const f16b: u64 = 2;
pub const sym_i8_group_size: u64 = 16;

/// Bytes the state keeps per token, at `kv_bits` (8: `sym_i8_gs16`; 16: BF16): each sparse layer's
/// latent and rope row, and its share of a pooled index key (f32, one a group).
pub fn stateBytesPerToken(c: *const hy4_config.Config, kv_bits: u64) u64 {
    return @as(u64, c.sparseCount()) * (latentRowBytes(c, kv_bits) + @as(u64, c.indexer.head_dim) * f32b / c.indexer.group);
}

/// The part of a token's state a KV width narrows, as BF16: each sparse layer's latent (the arch's `kvBytesPerToken`).
pub fn latentBytesPerToken(c: *const hy4_config.Config) u64 {
    return @as(u64, c.sparseCount()) * c.kv_lora * bf16b;
}

/// A latent row as stored: at 8 bits (`sym_i8_gs16`), `c_codes: i8 [512]` + `c_scales: f16 [32]` (zero bias) +
/// `k_pe: bf16 [64]` = **704 B/tok/L** (`8,448 B/tok` across 12 sparse layers); at 16 bits, BF16 `c` + BF16 `k_pe`.
pub fn latentRowBytes(c: *const hy4_config.Config, kv_bits: u64) u64 {
    const lat: u64 = c.kv_lora;
    const latent = if (kv_bits == 8) lat + (lat / sym_i8_group_size) * f16b else lat * bf16b;
    return latent + @as(u64, c.rope_dim) * bf16b;
}

/// What a request keeps whatever its length: each sliding layer's ring of `window` rows, each sparse layer's open
/// group (fewer than `ratio` f32 token keys).
pub fn stateFixedBytes(c: *const hy4_config.Config, kv_bits: u64) u64 {
    const sliding: u64 = c.layers - c.sparseCount();
    return sliding * c.window * latentRowBytes(c, kv_bits) + @as(u64, c.sparseCount()) * (c.indexer.group - 1) * c.indexer.head_dim * f32b;
}

/// A sum of arrays at the pool's size classes.
const Sum = struct {
    total: u64 = 0,
    fn add(self: *Sum, count: u64, bytes: u64) void {
        self.total +|= count *| pool_class.poolBytes(@intCast(bytes));
    }
};

/// One complete state of a request `rows` tokens deep, each array a pool buffer at its size class.
pub fn stateBytes(c: *const hy4_config.Config, kv_bits: u64, rows: u64) u64 {
    const sparse: u64 = c.sparseCount();
    const g: u64 = c.indexer.group;
    var s: Sum = .{};
    if (rows > 0) rowArrays(&s, c, kv_bits, sparse, capRows(rows));
    rowArrays(&s, c, kv_bits, c.layers - sparse, c.window);
    if (rows / g > 0) s.add(sparse, capRows(rows / g) * c.indexer.head_dim * f32b);
    if (g > 1) s.add(sparse, (g - 1) * c.indexer.head_dim * f32b);
    return s.total;
}

/// The most rows a store that has held `rows` has (`row_store.capBound`).
pub fn capRows(rows: u64) u64 {
    return @import("../row_store.zig").capBound(@intCast(rows), hy4_kv.rows_grow_div);
}

/// A point within the state (`hy4_kv.Point`), whatever its position: each sliding layer's ring and open group.
pub fn pointBytes(c: *const hy4_config.Config, kv_bits: u64) u64 {
    var s: Sum = .{};
    rowArrays(&s, c, kv_bits, c.layers - c.sparseCount(), c.window);
    if (c.indexer.group > 1) s.add(c.sparseCount(), (c.indexer.group - 1) * @as(u64, c.indexer.head_dim) * f32b);
    return s.total;
}

/// The `Points` slots made with a request's state (`hy4_kv.point_slots`).
pub fn pointsBytes(c: *const hy4_config.Config, kv_bits: u64, keep_hidden: bool) u64 {
    return @as(u64, hy4_kv.point_slots) *| (pointBytes(c, kv_bits) +| (if (keep_hidden) hiddenBytes(c) else 0));
}

/// A drafting load's mark blocks (`Model.mark_fixed`, `mark_hidden`), reserved with every request's state.
pub fn markBytes(c: *const hy4_config.Config, kv_bits: u64) u64 {
    return pointBytes(c, kv_bits) +| hiddenBytes(c);
}

/// `layers` layers' latent (`sym_i8_gs16`: codes + f16 scales, zero biases; BF16 at 16) and rope rows, `held` rows each.
fn rowArrays(s: *Sum, c: *const hy4_config.Config, kv_bits: u64, layers: u64, held: u64) void {
    const lat: u64 = c.kv_lora;
    if (kv_bits == 8) {
        s.add(layers, held * lat);
        s.add(layers, held * (lat / sym_i8_group_size) * f16b);
    } else s.add(layers, held * lat * bf16b);
    s.add(layers, held * c.rope_dim * bf16b);
}

/// Active Hy4.1-Flash solo verify & journal row capacity for `config` (`64` on resident single-node NAX GPU
/// with DFly2.1 active; `8` on streamed / TP / non-NAX / no-drafter loads so constrained hosts pay 0 extra bytes).
pub fn burstVerifyRowsForConfig(config: *const model_mod.ModelConfig, drafter_on: bool) u64 {
    const tp_active = @import("../tp_types.zig").on() or @import("hy4_tp.zig").resolvedRankSizeOrSingle(config).size > 1;
    const nax = @import("sushi_trellis").kernels.gemmNaxOn();
    return hy4_config.burstVerifyRowsFor(hy4_config.isResidentConfig(config), tp_active, drafter_on, nax);
}

/// What a model that drafts keeps of its last forward beside the state (picks + journal rings sized to `journal_rows`).
pub fn pickBytesFor(c: *const hy4_config.Config, journal_rows: u64) u64 {
    const width: u64 = @as(u64, c.indexer.group_topk) * c.indexer.group;
    var s: Sum = .{};
    s.add(c.sparseCount(), width * 4);
    s.add(c.sparseCount(), width);
    const rows: u64 = @max(journal_rows, @as(u64, @intCast(@import("hy4_forward_call.zig").fwd.verify_rows_max)));
    s.add(c.sparseCount(), rows * width * 4);
    s.add(c.sparseCount(), rows * width);
    s.add(c.sparseCount(), rows * c.indexer.head_dim * f32b);
    s.add(1, rows * c.hc_mult * c.dim * f32b);
    return s.total;
}

/// What a model that drafts keeps of its last forward beside the state (picks + DFly2.1 `query_width=7` / `verify_width=8`).
pub fn pickBytes(c: *const hy4_config.Config) u64 {
    return pickBytesFor(c, hy4_config.verify_rows_max);
}

/// DFly2.1 `logit_correction` working buffers per drafting request (`query_width=7`, rank-128 low-rank correction +
/// batched `[7, vocab]` base logits). Zero `hidden_correction` reservation.
pub fn dflyLogitCorrectionBytes(c: *const hy4_config.Config) u64 {
    if (c.dfly.layers == 0 or c.dfly.draft == 0) return 0;
    const query_width: u64 = c.dfly.queryWidth(); // sample_from_anchor = true -> query_width = 7
    const rank: u64 = c.dfly.logit_correction_rank;
    const inter: u64 = c.dfly.logit_correction_intermediate_size;
    var s: Sum = .{};
    s.add(1, query_width * @as(u64, c.vocab) * f32b); // batched L_base [7, V]
    s.add(1, query_width * @as(u64, c.dim) * f32b); // H_draft [7, H]
    s.add(1, 2 * @as(u64, c.dim) * f32b); // lc concat [1, 2H]
    s.add(1, inter * f32b); // lc SwiGLU [1, 3072]
    s.add(1, rank * f32b); // lc_low [1, 128]
    return s.total;
}

pub fn hiddenBytes(c: *const hy4_config.Config) u64 {
    var s: Sum = .{};
    s.add(1, @as(u64, c.dim) * f32b);
    return s.total;
}

pub fn logitsBytesFor(c: *const hy4_config.Config, joined: u64, verify_rows: u64) u64 {
    const base_v: u64 = @intCast(@import("hy4_forward_call.zig").fwd.verify_rows_max);
    const rows: u64 = @max(@max(base_v, verify_rows), @min(joined, @as(u64, hy4_config.max_concurrent_slots)));
    var s: Sum = .{};
    s.add(2, rows * @as(u64, c.vocab) * f32b);
    return s.total;
}

pub fn logitsBytes(c: *const hy4_config.Config, joined: u64) u64 {
    return logitsBytesFor(c, joined, hy4_config.verify_rows_max);
}

pub fn checkpointCap(config: *const model_mod.ModelConfig, chunk: u64) u64 {
    return checkpointCapEnv(config, chunk, null);
}

fn checkpointCapEnv(config: *const model_mod.ModelConfig, chunk: u64, tenv: ?ledger.TermsEnv) u64 {
    const base = bills_policy.launchCheckpointStride(config);
    const stride: u64 = bills_ledger.walkStride(config, base, chunk);
    if (stride == 0 or !bills_policy.ssdFirstActive(config, bills_policy.diskTierOn(config), bills_policy.ramTierOn(config))) return 0;
    return if (tenv) |e|
        e.disk_writer_permit_bytes orelse bills_server_state.shared().disk_writer_permit_bytes
    else
        bills_server_state.shared().disk_writer_permit_bytes;
}

fn heldRate(rate: u64) u64 {
    const capped = rate +| (std.math.divCeil(u64, rate, hy4_kv.rows_grow_div) catch unreachable);
    return capped +| (std.math.divCeil(u64, capped, pool_class.steps) catch unreachable);
}

/// What a Hy4.1 load's requests hold on the ledger.
pub fn ledgerTerms(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) ?Terms {
    return ledgerTermsImpl(config, kv_bits, chunk, null);
}

/// Pure `TermsEnv` variant of `ledgerTerms` (zero process global reads for MTP).
pub fn ledgerTermsEnv(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, tenv: ledger.TermsEnv) ?Terms {
    return ledgerTermsImpl(config, kv_bits, chunk, tenv);
}

fn ledgerTermsImpl(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, tenv: ?ledger.TermsEnv) ?Terms {
    const c = hy4_config.ofPtr(config) orelse return null;
    const mtp_default = if (tenv) |e|
        bills_policy.mtpHeadDefaultOnEnv(config, .{ .mtp_flag = e.mtp_flag })
    else
        bills_policy.mtpHeadDefaultOn(config);
    const drafts = @import("arch.zig").drafterOn(config) and mtp_default;
    // One axis-major int32 position table for the full image prompt. Include
    // pool rounding in the rate and its minimum allocation in the fixed part.
    const thw = c.vision != null and config.visionEnabled();
    const rate = heldRate(stateBytesPerToken(c, kv_bits)) +| if (thw) heldRate(3 * @sizeOf(i32)) else 0;
    const sparse: u64 = c.sparseCount();
    const floor_rows: u64 = 65 * @as(u64, c.indexer.group);
    const floors = heldRate(floor_rows *| stateBytesPerToken(c, kv_bits)) +| sparse * 4 * pool_class.page_bytes;
    const holds = @import("arch.zig").drafterOn(config);
    const verify_rows = burstVerifyRowsForConfig(config, holds);
    const spec_rows: u64 = if (drafts) @max(@as(u64, @import("../sampler_draw.zig").max_rows) - 1, verify_rows - 1) else 0;
    const handover = if (holds) pickBytesFor(c, verify_rows) +| hiddenBytes(c) +| markBytes(c, kv_bits) +| dflyLogitCorrectionBytes(c) else 0;
    return .{
        .per_token = rate,
        .fixed = stateBytes(c, kv_bits, 0) +| (if (thw) @as(u64, pool_class.page_bytes) else 0) +| floors +| rate *| spec_rows +| handover +| logitsBytesFor(c, @intCast(@import("hy4_plan.zig").joinedRows(config)), verify_rows),
        .points = pointsBytes(c, kv_bits, holds),
        .copy_cap = checkpointCapEnv(config, chunk, tenv),
    };
}

pub const VisionCodec = enum { bf16, fast8 };
/// Release `vit.embeddings.position_embedding.weight` rows (`128 * 128 + 1`).
pub const default_vision_pos_rows: u64 = 128 * 128 + 1;

fn alignUp128(k: u64) u64 {
    const rem = k % 128;
    return if (rem == 0) k else k + (128 - rem);
}

fn fast8WeightBytes(out_w: u64, in_w: u64) u64 {
    const k_pad = alignUp128(in_w);
    return out_w *| k_pad +| (k_pad / 128) *| out_w *| f16b;
}

/// Resident weight (+ scale) bytes for Hy4.1's vision tower under `codec`.
/// Under `.fast8`, the 6 ViT layer projections are `I8 [N, K_pad]` + `F16 [K_pad/128, N]`
/// (`dense_4h_to_h` padded `4304 -> 4352`), while `patch_embedding`, `position_embedding`,
/// norms, biases, and `vit.perceive.*` remain BF16:
/// - release `.bf16`: `933,258,720` B (~`0.869 GiB`)
/// - release `.fast8`: `530,127,552` B (~`0.494 GiB`, saving `403,131,168` B / `384.5 MiB`)
pub fn visionResidentBytes(v: hy4_config.Vision, pos_rows: u64, codec: VisionCodec) u64 {
    const d: u64 = v.hidden;
    const inter: u64 = v.inter;
    const p: u64 = v.patch;
    const m: u64 = v.merge;
    const out: u64 = v.out_hidden;
    const dm: u64 = d *| m *| m;
    const patch = (d *| 3 *| p *| p +| d) *| bf16b;
    const pos = pos_rows *| d *| bf16b;
    const perceive = (d +| dm *| dm +| dm +| out *| dm +| out +| out) *| bf16b;
    const per_layer_fixed = (4 *| d +| 5 *| d +| inter) *| bf16b;
    const per_layer_linear = switch (codec) {
        .bf16 => (4 *| d *| d +| 2 *| d *| inter) *| bf16b,
        .fast8 => 4 *| fast8WeightBytes(d, d) +| fast8WeightBytes(inter, d) +| fast8WeightBytes(d, inter),
    };
    return patch +| pos +| perceive +| @as(u64, v.layers) *| (per_layer_fixed +| per_layer_linear);
}

pub fn visionResidentBytesDefault(v: hy4_config.Vision, codec: VisionCodec) u64 {
    return visionResidentBytes(v, default_vision_pos_rows, codec);
}

fn denseLinearBytes(rows: u64, in_w: u64, out_w: u64) u64 {
    if (rows == 0 or in_w == 0 or out_w == 0) return 0;
    const partials: u64 = @import("../tensor/matmul.zig").splitKNaxPartialsBytesMost(@intCast(rows), @intCast(out_w), @intCast(in_w));
    return 2 *| rows *| in_w +| 10 *| rows *| out_w +| 4 *| out_w +| partials;
}

fn fast8LinearBytes(rows: u64, in_w: u64, out_w: u64) u64 {
    if (rows == 0 or in_w == 0 or out_w == 0) return 0;
    const k_pad = alignUp128(in_w);
    const pad_bytes: u64 = if (k_pad > in_w) f32b *| rows *| (k_pad - in_w) +| f32b *| rows *| k_pad else 0;
    const rpad = rows +| 128;
    const quant_bytes = rpad *| k_pad +| f32b *| rpad *| (k_pad / 128);
    // Cover both NAX W8A8 (`quant_bytes`) and non-NAX/small-M W8A16 (`rotateA16Rows` f32 `[rows, k_pad]`).
    const act_bytes = @max(quant_bytes, f32b *| rows *| k_pad);
    // Conservative upper bound covering W8A8 split-K partials when rows <= 64.
    const splitk_bytes: u64 = if (rows <= 64) 8 *| f32b *| rows *| out_w else 0;
    // Two `f32 [rows, out_w]` buffers live simultaneously across `affine`'s `linear + bias`.
    return pad_bytes +| act_bytes +| 2 *| f32b *| rows *| out_w +| f32b *| out_w +| splitk_bytes;
}

/// Pre-load closed-form D97 arena bound for Hy4.1's vision tower (`hy4_vision.Tower.forward`) over `n` patches.
pub fn encodeArenaBytesFor(c: *const hy4_config.Config, v: hy4_config.Vision, n: u64, codec: VisionCodec) u64 {
    if (n == 0) return 0;
    const d: u64 = v.hidden;
    const inter: u64 = v.inter;
    const h: u64 = v.heads;
    const feat: u64 = 3 *| @as(u64, v.patch) *| v.patch;
    const m: u64 = @max(v.merge, 1);
    const cells: u64 = n / (m *| m);
    const dm: u64 = d *| m *| m;
    const out: u64 = v.out_hidden;
    const projBytes = struct {
        fn calc(rows_: u64, in_w: u64, out_w: u64, kind: VisionCodec) u64 {
            return switch (kind) {
                .bf16 => denseLinearBytes(rows_, in_w, out_w),
                .fast8 => fast8LinearBytes(rows_, in_w, out_w),
            };
        }
    }.calc;
    const host_raw = 4 *| n *| feat +| 32 *| @min(@as(u64, hy4_config.vision_mlp_rows), n);
    const pos_rows = @min(@as(u64, hy4_config.vision_mlp_rows), n);
    const mlp_rows = @min(@as(u64, hy4_config.vision_mlp_rows), n);
    const merger_rows = @min(@as(u64, hy4_config.vision_mlp_rows), cells);
    // Embed: scoped patch linear, then chunked position taps beside patch output `e`.
    const s_embed = @max(
        denseLinearBytes(n, feat, d),
        8 *| n *| d +| 44 *| pos_rows *| d +| (if (n > pos_rows) 4 *| n *| d else 0),
    ) +| 4 *| n *| d;
    // Block attention: `norm1` dropped after `q/k/v`; `q/k/v/outs` dropped before `o_proj`;
    // `chunkContext` drops unscaled matmul before softmax (2x score sheet); entire attention dropped before MLP.
    const rows = @min(@as(u64, hy4_config.vision_attn_query_rows), n);
    const s_block_qkv = 16 *| n *| d +| 8 *| d +| projBytes(n, d, d, codec);
    const s_block_attn_loop = 20 *| n *| d +| @max(8 *| h *| rows *| n, if (n > rows) 8 *| n *| d else 4 *| n *| d);
    const s_block_o = 12 *| n *| d +| projBytes(n, d, d, codec);
    const s_block_attn = @max(@max(s_block_qkv, s_block_attn_loop), s_block_o);
    // Block MLP: row-chunked over `vision_mlp_rows`, with `q/k/v` already released.
    const s_block_mlp_chunk = 8 *| n *| d +|
        4 *| mlp_rows *| d +| 8 *| d +|
        @max(
            projBytes(mlp_rows, d, inter, codec),
            @max(
                4 *| mlp_rows *| inter +| 28 *| mlp_rows *| inter,
                8 *| mlp_rows *| inter +| projBytes(mlp_rows, inter, d, codec) +| 4 *| mlp_rows *| d,
            ),
        );
    const s_block_mlp = @max(s_block_mlp_chunk, 12 *| n *| d);
    // Merger: row-chunked over `vision_mlp_rows` cells.
    const rows_max = 2 *| cells;
    const s_merger_chunk = 12 *| n *| d +| 4 *| cells *| out +|
        @max(
            denseLinearBytes(merger_rows, dm, dm),
            @max(
                4 *| merger_rows *| dm +| 28 *| merger_rows *| dm,
                8 *| merger_rows *| dm +| denseLinearBytes(merger_rows, dm, out),
            ),
        );
    const s_merger = @max(s_merger_chunk, 12 *| n *| d +| 8 *| cells *| out +| 8 *| rows_max *| out);

    const raw_scratch = @max(@max(s_embed, s_block_attn), @max(s_block_mlp, s_merger)) +| 4 *| n *| feat;
    const padded_scratch = raw_scratch +| (raw_scratch +| 15) / 16;
    const wide = plan_region.withWideHeadroom(.{ .scratch = padded_scratch, .host = host_raw }, plan_region.default_alignment);
    const wide_bytes = wide.scratch +| 2 *| wide.host;
    const narrow_floor: u64 = @min(@as(u64, 128 << 20), @as(u64, c.vocab) *| 1152);
    return wide_bytes +| narrow_floor;
}

pub fn visionEncodeArenaFloor(config: *const model_mod.ModelConfig) u64 {
    if (!config.visionEnabled()) return 0;
    const c = hy4_config.ofPtr(config) orelse return 0;
    const v = c.vision orelse return 0;
    const max_px = vision_common.effectivePixelBounds(hy4_config.vision_min_pixels, hy4_config.vision_max_pixels).max;
    const patches: u64 = max_px / @max(@as(u64, v.patch) *| v.patch, 1);
    return @max(encodeArenaBytesFor(c, v, patches, .bf16), encodeArenaBytesFor(c, v, patches, .fast8));
}

pub fn chunkTransientFloor(config: *const model_mod.ModelConfig) ?u64 {
    if (hy4_config.ofPtr(config) == null) return null;
    return visionEncodeArenaFloor(config);
}

pub fn engramCacheRamBytes(config: *const model_mod.ModelConfig) u64 {
    const total = config.host_total_mem_bytes orelse @import("../status.zig").getTotalMemBytes();
    const tenths: u32 = if (config.expert_memory_budget_tenths > 0)
        config.expert_memory_budget_tenths
    else
        config.overrides.memory_budget_tenths;
    const budget: u64 = if (tenths > 0) (@as(u64, tenths) * (1 << 30)) / 10 else 0;
    if (budget == 0) return total;
    return if (total > 0) @min(total, budget) else budget;
}

fn tpWorldSize(config: *const model_mod.ModelConfig) u32 {
    const tp_slice = @import("../tp/slice_plan.zig");
    const rs = tp_slice.resolveRankSize(config.tp.rank, config.tp.size, config.tp.ibv_devices) catch return 1;
    return rs.size;
}

pub fn engramCacheRows(config: *const model_mod.ModelConfig) u64 {
    return hy4_config.engramCacheRowsCapForTpWithEnv(engramCacheRamBytes(config), tpWorldSize(config), config.engramOptions().pins);
}

pub fn engramCacheBytes(config: *const model_mod.ModelConfig) u64 {
    const c = hy4_config.ofPtr(config) orelse return 0;
    return hy4_config.engramCacheBytesWithCap(c.engram, engramCacheRows(config));
}
