const std = @import("std");
const cfg = @import("mistral5_config.zig");
const Config = cfg.Config;
const DsaConfig = cfg.DsaConfig;

const CheckpointCatalog = @import("../checkpoint_catalog.zig").CheckpointCatalog;

pub fn isPair1(c: *const Config) bool {
    return c.pack != null and c.pack.?.expert_format == .pair1;
}

/// The draft sign bits and row means live in separate pool buffers for the model lifetime.
pub fn draftTableBytes(c: *const Config) u64 {
    if (c.mtp == null) return 0;
    const types = @import("mistral5_types.zig");
    const bf16_head = if (c.pack) |pack| pack.output_codec == .bf16 else true;
    if (bf16_head and !types.shortlistBf16Coarse()) return 0;
    if (!types.shortlistCoarseGeometry(c.vocab_size, c.dim)) return 0;
    const poolBytes = @import("../tensor/pool_class.zig").poolBytes;
    const rows: u64 = c.vocab_size;
    return poolBytes(rows * c.dim / 8) + poolBytes(rows * 2);
}

fn isWidenedKey(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".read_logit") or
        std.mem.endsWith(u8, name, ".write_logit") or
        std.mem.endsWith(u8, name, ".retention_logit") or
        std.mem.endsWith(u8, name, ".A_log") or
        std.mem.endsWith(u8, name, ".dt_bias");
}

pub fn heldTensorBytes(catalog: *const CheckpointCatalog, entry: *const @import("../checkpoint_catalog.zig").TensorEntry, c: *const Config) u64 {
    const k = entry.name;
    if (c.pack != null) if (std.mem.indexOf(u8, k, ".experts.")) |at| {
        // A probe can mix PAIR1 groups with whole MXFP4 banks. Only the
        // expert_h entry charges the expanded ragged bank and its tables.
        const field = k[at + ".experts.".len ..];
        if (isPair1(c) and (std.mem.eql(u8, field, "pair1_meta") or std.mem.startsWith(u8, field, "g"))) return entry.nbytes;
        return @import("../expert_store_types.zig").mxfp4RaggedResidentBytes(catalog, entry);
    };
    if (isWidenedKey(k) and entry.wire_dtype == .bf16) return entry.nbytes * 2;
    if (c.fp8_trunk) {
        if (std.mem.endsWith(u8, k, ".qscale_weight") and entry.wire_dtype == .f32) return entry.nbytes / 4;
        if (std.mem.endsWith(u8, k, ".weight") and entry.wire_dtype == .bf16) {
            var qbuf: [256]u8 = undefined;
            const stem = k[0 .. k.len - "weight".len];
            if (std.fmt.bufPrint(&qbuf, "{s}qscale_weight", .{stem})) |qkey| {
                if (catalog.hasWeight(qkey)) return entry.nbytes / 2;
            } else |_| {}
        }
    }
    return entry.nbytes;
}

const ModelConfig = @import("../model.zig").ModelConfig;
pub const Terms = @import("../billing/ledger.zig").RequestTerms;
pub const max_verify_rows: u64 = @import("mistral5_types.zig").mtp_max_rows;
const kv_offload_types = @import("../kv_offload/types.zig");
const slab_layout = @import("mistral5_slab_layout.zig");

/// Pinned tail slabs kept in-pool per offloaded `(req_slot, dsa_layer)`.
pub const offload_pinned_tail_slabs: u8 = 3;
/// Resolution windows pinned per offloaded layer (`PageGeometry.max_pinned_windows`).
pub const offload_max_pinned_windows: u16 = 2;

/// RAM-resident DSA index-key bytes per token (always stays in RAM under `--kv-offload on`
/// so full-context sparse top-2048 selection runs at full GPU speed with zero SSD stalls).
pub fn indexBytesPerToken(c: *const Config, mtp_on: bool) u64 {
    const trunk = @as(u64, c.num_dsa_blocks) *| indexEntryBytes(c.dsa);
    const head: u64 = if (mtp_on) (if (c.mtp) |h| indexEntryBytes(h.dsa) *| h.n_layers else 0) else 0;
    return trunk +| head;
}

/// Number of DSA layers offloaded to the 16 KiB slab pool (trunk DSA + optional MTP DSA).
pub fn offloadedLayerCount(c: *const Config, mtp_on: bool) u16 {
    const mtp_l: u32 = if (mtp_on) (if (c.mtp) |h| h.n_layers else 0) else 0;
    return @intCast(c.num_dsa_blocks + mtp_l);
}

/// RAM-resident page-index bytes per token (`u32` SSD offset per slab per offloaded layer).
pub fn pageIndexBytesPerToken(c: *const Config, mtp_on: bool) u64 {
    const trunk_l: u64 = c.num_dsa_blocks;
    const mtp_l: u64 = if (mtp_on) (if (c.mtp) |h| h.n_layers else 0) else 0;
    if (trunk_l + mtp_l == 0) return 0;
    const trunk_rps: u64 = slab_layout.SlabLayout.init(c.dsa.fp8_kv_cache).rows_per_slab;
    const mtp_rps: u64 = if (mtp_l > 0) slab_layout.SlabLayout.init(c.mtp.?.dsa.fp8_kv_cache).rows_per_slab else trunk_rps;
    const num = trunk_l *| @sizeOf(u32) *| mtp_rps +| mtp_l *| @sizeOf(u32) *| trunk_rps;
    const den = trunk_rps *| mtp_rps;
    return std.math.divCeil(u64, num, den) catch unreachable;
}

/// Strictly MLX-free host-tier `PageGeometry` for Mistral 5 (16 KiB slabs holding 28 sym_i8_gs16 rows
/// or 16 BF16 rows, `max_unique_pages_per_window = dsa.topk` = 2048).
pub fn pageGeometryFor(c: *const Config, mtp_on: bool) kv_offload_types.PageGeometry {
    const off_l = offloadedLayerCount(c, mtp_on);
    if (off_l == 0 or c.dsa.topk == 0) return .{};
    const layout = slab_layout.SlabLayout.init(c.dsa.fp8_kv_cache);
    return .{
        .page_bytes = layout.page_bytes,
        .page_tokens = @intCast(layout.rows_per_slab),
        .offloaded_layers = off_l,
        .pinned_tail_slabs_per_layer = offload_pinned_tail_slabs,
        .max_unique_pages_per_window = c.dsa.topk,
        .max_pinned_windows = offload_max_pinned_windows,
        .page_index_bytes_per_token = @intCast(@min(pageIndexBytesPerToken(c, mtp_on), std.math.maxInt(u32))),
        .summary_bytes_per_token = @intCast(@min(indexBytesPerToken(c, mtp_on), std.math.maxInt(u32))),
    };
}

/// Minimum `slab_pool` bytes required to statically admit `conc` concurrent requests without evictor deadlock.
pub fn offloadRequiredPoolBytes(c: *const Config, mtp_on: bool, conc: u32, lru_headroom_slabs: u32) u64 {
    const g = pageGeometryFor(c, mtp_on);
    if (g.offloaded_layers == 0) return 0;
    return g.requiredSlabs(@max(conc, 1), lru_headroom_slabs) *| g.page_bytes;
}

/// Largest concurrency statically admitted by `pool_bytes` of slab pool (enforced by `reconfigSeats`).
pub fn offloadAdmittedConcurrency(c: *const Config, mtp_on: bool, pool_bytes: u64, max_conc: u32, lru_headroom_slabs: u32) u32 {
    const g = pageGeometryFor(c, mtp_on);
    if (g.offloaded_layers == 0) return 0;
    return kv_offload_types.HostPlan.compute(g, pool_bytes, max_conc, lru_headroom_slabs).admitted_c;
}

/// Exact worst-case `.kvp` spill bytes for one Mistral 5 slot at `ctx_tokens` (handles heterogeneous
/// INT8 trunk + BF16 MTP packing densities accurately).
pub fn spillBytesPerRequestFor(c: *const Config, mtp_on: bool, ctx_tokens: u64) u64 {
    if (ctx_tokens == 0 or pageGeometryFor(c, mtp_on).offloaded_layers == 0) return 0;
    const trunk_layout = slab_layout.SlabLayout.init(c.dsa.fp8_kv_cache);
    var total_pages: u64 = @as(u64, c.num_dsa_blocks) *| trunk_layout.pagesForRows(ctx_tokens);
    if (mtp_on) {
        if (c.mtp) |h| {
            const mtp_layout = slab_layout.SlabLayout.init(h.dsa.fp8_kv_cache);
            total_pages +|= @as(u64, h.n_layers) *| mtp_layout.pagesForRows(ctx_tokens);
        }
    }
    if (total_pages == 0) return 0;
    return kv_offload_types.kvp_header_bytes +| (total_pages *| @as(u64, slab_layout.SlabLayout.default_page_bytes));
}

/// Host-tier MLX-free KV-offload hook re-exported by `src/mistral5/arch.zig` for `src/arch/kv_offload.zig`.
pub const kv_offload = struct {
    pub const policy: kv_offload_types.Policy = .host_predictive_exact;

    pub fn pageGeometry(config: *const ModelConfig, _: u8) kv_offload_types.PageGeometry {
        const c = Config.ofPtr(config) orelse return .{};
        return pageGeometryFor(c, config.stream_mtp_head and c.mtp != null);
    }

    pub fn spillBytesPerRequest(config: *const ModelConfig, _: u8, ctx_tokens: u64) u64 {
        const c = Config.ofPtr(config) orelse return 0;
        return spillBytesPerRequestFor(c, config.stream_mtp_head and c.mtp != null, ctx_tokens);
    }
};

/// FP8 indexer rows carry one f32 scale per 128 elements.
fn rowBytes(width: u64) u64 {
    return width +| ((width +| 127) / 128) *| 4;
}

/// Quantized DSA KV rows use sym_i8_gs16: 1 int8 per element + 1 f16 scale per 16 elements.
fn kvQuantRowBytes(width: u64) u64 {
    return width +| ((width +| 15) / 16) *| 2;
}

/// K+V payload per token for one sparse MQA layer: sym_i8_gs16 (576 B) or BF16 (1024 B) at head_dim=256.
pub fn kvEntryBytes(c: *const Config, fp8_kv: bool) u64 {
    const n_kv: u64 = c.n_kv_heads;
    return if (fp8_kv)
        2 *| n_kv *| kvQuantRowBytes(c.head_dim)
    else
        2 *| n_kv *| @as(u64, c.head_dim) *| 2;
}

/// Indexer key payload per token: FP8 (132 B) or BF16 (256 B) at dsa.head_dim=128.
pub fn indexEntryBytes(d: DsaConfig) u64 {
    return if (d.fp8_indexer) rowBytes(d.head_dim) else @as(u64, d.head_dim) *| 2;
}

pub fn kvRowBytes(c: *const Config, _: u64) u64 {
    return kvEntryBytes(c, c.dsa.fp8_kv_cache) +| indexEntryBytes(c.dsa);
}

pub fn kvBytesPerToken(c: *const Config) u64 {
    return kvRowBytes(c, 8) *| c.num_dsa_blocks;
}

/// Q appears once per token. Each Householder update has its own K and V channels.
pub fn gdpStateBytes(c: *const Config) u64 {
    const g = c.gdp;
    const qk = @as(u64, g.n_qk_heads) * g.qk_head_dim;
    const v = @as(u64, g.n_v_heads) * g.v_head_dim;
    const recurrent = v *| g.qk_head_dim;
    const channels = qk +| @as(u64, g.num_householder) *| (qk +| v);
    const history = channels *| (g.conv_kernel_size -| 1);
    return (recurrent +| history) *| @sizeOf(f32) *| c.num_gdp_blocks;
}

/// Replay verify keeps one post-state, `(rows + 1)` conv histories, and `rows` compact inputs.
pub fn gdpVerifyBytes(c: *const Config, rows: u64) u64 {
    const g = c.gdp;
    const qk = @as(u64, g.n_qk_heads) * g.qk_head_dim;
    const v = @as(u64, g.n_v_heads) * g.v_head_dim;
    const recurrent = v *| g.qk_head_dim;
    const channels = qk +| @as(u64, g.num_householder) *| (qk +| v);
    const history = channels *| (g.conv_kernel_size -| 1);
    const gates = @as(u64, g.n_v_heads) *| (1 +| g.num_householder);
    const f32_elems = recurrent +| (rows +| 1) *| history +| rows *| channels;
    return (f32_elems *| @sizeOf(f32) +| rows *| gates *| @sizeOf(u16)) *| c.num_gdp_blocks;
}

pub fn stateBytesPerToken(c: *const Config, _: u64) u64 {
    return kvBytesPerToken(c);
}

pub fn stateFixedBytes(c: *const Config, _: u64) u64 {
    return gdpStateBytes(c);
}

pub fn stateBytes(c: *const Config, kv_bits: u64, rows: u64) u64 {
    return stateFixedBytes(c, kv_bits) +| stateBytesPerToken(c, kv_bits) *| rows;
}

/// MTP head stores KV at `head.dsa.fp8_kv_cache` precision (BF16 = 1024 B/tok on Nano & Flash)
/// plus the indexer key row (`head.dsa.fp8_indexer` -> 132 B/tok). Draft depth reuses one layer.
pub fn drafterBytesPerToken(c: *const Config) u64 {
    const head = c.mtp orelse return 0;
    return (kvEntryBytes(c, head.dsa.fp8_kv_cache) +| indexEntryBytes(head.dsa)) *| head.n_layers;
}

pub fn logitsBytes(c: *const Config, rows: u64) u64 {
    return 2 *| @as(u64, c.vocab_size) *| @sizeOf(f32) *| @max(1, rows);
}

pub fn ledgerTermsFor(c: *const Config, kv_bits: u64, joined: u64, copy_cap: u64) Terms {
    return ledgerTermsForWithMtp(c, kv_bits, joined, copy_cap, false);
}

fn gateScratchBytes(active: bool) u64 {
    if (!active) return 0;
    const poolBytes = @import("../tensor/pool_class.zig").poolBytes;
    // Two grid banks, state, ids, confidences and one parameter buffer per step in the open pass.
    const steps = max_verify_rows - 1;
    return 2 * poolBytes((steps - 1) * @import("../mtp_gate.zig").max_gate_slots * 12) + (3 + steps) * poolBytes(24);
}

pub fn ledgerTermsForWithMtp(c: *const Config, kv_bits: u64, _: u64, copy_cap: u64, mtp_on: bool) Terms {
    const active = mtp_on and c.mtp != null;
    const rows: u64 = if (active) max_verify_rows else 1;
    const gate = gateScratchBytes(active);
    const rate = stateBytesPerToken(c, kv_bits) +| if (active) drafterBytesPerToken(c) else 0;
    const hidden = @as(u64, c.dim) *| @sizeOf(f32);
    const rollback = if (active) gdpVerifyBytes(c, rows) +| rate *| (rows - 1) +| (rows + 1) *| hidden else 0;
    return .{
        .per_token = rate,
        .fixed = stateFixedBytes(c, kv_bits) +| logitsBytes(c, rows) +| rows *| hidden +| rollback +| gate,
        .copy_cap = copy_cap,
    };
}

/// Transient GPU activation scratch for one prefill chunk of `chunk` rows
/// (wide residual streams + embeddings + block peak: alternating GDP + MoE sum under Cooler's
/// 1.5x pool-retention factor when both exist, else worst single-block peak with 1.25x headroom).
pub fn prefillScratchBytes(c: *const Config, chunk: u64) u64 {
    return prefillScratchBytesFor(c, chunk, false);
}

fn moeUsesNax(c: *const Config, chunk: u64) bool {
    if (isPair1(c)) return false;
    if (!@import("sushi_device").current().has(.matrix_g17)) return false;
    if (c.pack != null) {
        // Ragged lossless MXFP4 enters NAX only when sorted (`rows >= naxMinRows` or `pairs > 512`).
        // Use the upper bound of `SUSHI_M5_NAX_MIN_ROWS` (64) so billing never under-bills custom thresholds.
        return chunk >= 64 or chunk *| c.moe.top_k > 512;
    }
    // Dense MXFP4 NAX (`mistral5_mxfp4_nax.zig`) requires rows >= 16 and 64-aligned latent/hidden dims.
    return chunk >= 16 and c.moe.latent_dim % 64 == 0 and c.moe.expert_hidden_dim % 64 == 0;
}

fn isMultiWave(config: *const ModelConfig, c: *const Config) bool {
    return !c.hybridProbe() and config.expert_streaming and !config.expert_resident;
}

fn pair1ScratchFor(chunk: u64, ranks: u64, h: u64, l: u64) u64 {
    const rows = chunk *| ranks;
    const per_route = 8 * @sizeOf(u32); // order, window and descriptor
    const metadata = rows *| per_route;
    const up = 4 * h;
    const plane = 4 * l;
    const types = @import("mistral5_types.zig");
    const nax = @import("sushi_device").current().has(.matrix_g17);
    // Decode runs up to decodeTokensG17(h) on NAX (16 for <=4096 hidden e.g. Nano, 4 for Flash)
    // and decode_tokens otherwise. Short tails can peak at either split boundary.
    const decode_limit: u64 = if (nax) @intCast(types.pair1DecodeTokensG17(h)) else types.pair1_decode_tokens;
    const decode = @min(chunk, decode_limit);
    const live = @max(up * ranks, plane); // staged hidden rows during W2 or mixed output during finish
    var peak = metadata +| chunk *| (live + plane * ranks);
    inline for (types.pair1_decode_splits) |split| {
        if (h >= split.min_k) {
            const tokens = @min(decode, split.max_rows / ranks);
            peak = @max(peak, tokens *| (live + ranks * (per_route + split.parts * plane)));
        }
    }
    if (!nax) return peak;

    // Joined requests can reach NAX even when each slot pays for a single token.
    const mid = h + h / 128 * 4;
    const stage = rows *| (up + mid);
    const overlap = @max(mid * ranks, plane); // compact input during W2 or mixed output during finish
    const down = chunk *| (plane * ranks + overlap);
    // A short final chunk can need both planes even when the full chunk does not.
    const split_tokens = if (h >= 256) @min(chunk, types.pair1_single_int8_rows / ranks) else 0;
    const split = split_tokens *| (2 * plane * ranks + overlap);
    return @max(peak, metadata +| @max(stage, down, split));
}

fn pair1Scratch(chunk: u64, ranks: u64, h: u64, l: u64) u64 {
    const full = pair1ScratchFor(chunk, ranks, h, l);
    if (h <= 4096) return full;
    // Ragged PAIR1 banks can have bank.max_h <= 4096 even when configured h > 4096,
    // which stays on FP32 decode through decodeTokensG17(4096) = 16 tokens.
    return @max(full, pair1ScratchFor(chunk, ranks, 4096, l));
}

pub fn prefillScratchBytesFor(c: *const Config, chunk: u64, multi_wave: bool) u64 {
    if (chunk == 0) return 0;
    const streams = chunk *| c.wide_res.num_streams *| c.dim *| @sizeOf(f32);
    const emb = chunk *| c.dim *| 6;
    const g = c.gdp;
    const qk: u64 = @as(u64, g.n_qk_heads) *| g.qk_head_dim;
    const v: u64 = @as(u64, g.n_v_heads) *| g.v_head_dim;
    const ch = qk +| @as(u64, g.num_householder) *| (qk +| v);
    const proj = ch +| v;
    const gdp_peak = chunk *| (proj *| 4 +| ch *| 4 +| v *| 8);
    const h: u64 = if (isPair1(c)) std.mem.alignForward(u64, c.moe.expert_hidden_dim, 128) else c.moe.expert_hidden_dim;
    const l: u64 = c.moe.latent_dim;
    const ranks: u64 = c.moe.top_k;
    const routes = if (isPair1(c)) pair1Scratch(chunk, ranks, h, l) else blk: {
        // FP32 hidden and output overlap wave_latent and, on dense banks, x_f32.
        const wave_extra: u64 = if (!multi_wave) 0 else if (c.pack != null) l *| 2 else l *| 6;
        const non_nax_routed = (h +| l) *| @sizeOf(f32) +| wave_extra;
        if (!moeUsesNax(c, chunk)) break :blk chunk *| ranks *| non_nax_routed;

        // A shorter tail can still need FP32 hidden rows when the full chunk uses INT8.
        const nax_routed = if (multi_wave) @max(h +| h / 8 +| l *| 6, l *| 12) else h +| h / 8 +| l *| @sizeOf(f32);
        const non_nax_tail = if (c.pack != null)
            @min(chunk, @as(u64, 63), if (ranks > 0) 512 / ranks else 63)
        else
            @min(chunk, 15);
        break :blk @max(chunk *| ranks *| nax_routed, non_nax_tail *| ranks *| non_nax_routed);
    };
    // A previous FP32 sum survives while the next PAIR1 wave runs.
    const accumulator: u64 = if (isPair1(c) and multi_wave) l *| @sizeOf(f32) else 0;
    const moe_peak = routes +| chunk *| (accumulator +|
        @as(u64, c.moe.num_shared_experts) *| c.moe.expert_hidden_dim *| 4);
    const dense_peak = chunk *| c.hidden_dim *| 6;
    const dsa_peak = chunk *| (@as(u64, c.n_heads) *| c.head_dim *| 6 +| (@as(u64, c.dsa.topk) +| chunk) *| 4);
    const alternating = c.num_gdp_blocks > 0 and c.num_moe_blocks > 0 and c.moe.num_experts > 0;
    const alt_peak = if (alternating) gdp_peak +| moe_peak else @max(gdp_peak, moe_peak);
    const block_peak = @max(alt_peak, @max(dense_peak, dsa_peak));
    const raw = streams +| emb +| block_peak;
    // Cooler's size-class pool holds GDP and MoE temporaries across alternating layers (~1.5x sum).
    return if (alternating) raw +| raw / 2 else raw +| raw / 4;
}

// Each slot pays for its own share of the joined activations, even on a short cache hit.
fn scratchRows(c: *const Config, prefill: u64, mtp: bool) u64 {
    return @max(prefill, if (mtp and c.mtp != null) max_verify_rows else 1);
}

/// Closed-form static-ledger request terms with SSD KV-offload active: DSA KV lives in the upfront
/// `kv_slab` pool, so per-token RAM bills ONLY the resident FP8 DSA index keys (`132 B/tok` per layer)
/// plus the tiny page-index entry. Fixed GDP state, logits, rollback, and prefill scratch remain unchanged.
pub fn ledgerTermsOffloaded(c: *const Config, kv_bits: u64, _: u64, copy_cap: u64, mtp_on: bool) Terms {
    const active = mtp_on and c.mtp != null;
    const rows: u64 = if (active) max_verify_rows else 1;
    const rate = indexBytesPerToken(c, active) +| pageIndexBytesPerToken(c, active);
    const hidden = @as(u64, c.dim) *| @sizeOf(f32);
    const rollback = if (active) gdpVerifyBytes(c, rows) +| rate *| (rows - 1) +| (rows + 1) *| hidden else 0;
    return .{
        .per_token = rate,
        .fixed = stateFixedBytes(c, kv_bits) +| logitsBytes(c, rows) +| rows *| hidden +| rollback +| gateScratchBytes(active),
        .copy_cap = copy_cap,
    };
}

fn copyCap(config: *const ModelConfig, chunk: u64) u64 {
    const policy = @import("../billing/policy.zig");
    const bills_ledger = @import("../billing/ledger_plan.zig");
    const stride = bills_ledger.walkStride(config, policy.launchCheckpointStride(config), chunk);
    const ssd_first = policy.ssdFirstActive(config, policy.diskTierOn(config), policy.ramTierOn(config));
    if (stride == 0 or !ssd_first or policy.diskBytesFor(config) == 0) return 0;
    return @import("../runtime_state.zig").shared().disk_writer_permit_bytes;
}

pub fn ledgerTerms(config: *const ModelConfig, kv_bits: u64, chunk: u64) ?Terms {
    const c = Config.ofPtr(config) orelse return null;
    const cap = copyCap(config, chunk);
    var t = if (config.kv_offload_active and pageGeometryFor(c, config.stream_mtp_head).offloaded_layers > 0)
        ledgerTermsOffloaded(c, kv_bits, 1, cap, config.stream_mtp_head)
    else
        ledgerTermsForWithMtp(c, kv_bits, 1, cap, config.stream_mtp_head);
    t.fixed +|= prefillScratchBytesFor(c, scratchRows(c, chunk, config.stream_mtp_head), isMultiWave(config, c));
    return t;
}

/// Points one RAM entry keeps: the newest with the rows, the older ones lean (`leanPoints`). Eight is where
/// thinning starts to spare the newest two, so the turn before a side request keeps its point.
pub const entry_checkpoint_cap: u32 = 8;

/// Restore-point RAM held during a Mistral 5 prefill (two active checkpoints plus lean fixed states when RAM-only).
pub fn checkpointReserve(config: *const ModelConfig, seq: u64, _: u64) u64 {
    const policy = @import("../billing/policy.zig");
    if (seq == 0 or policy.launchCheckpointStride(config) == 0) return 0;
    const c = Config.ofPtr(config) orelse return 0;
    const head = config.stream_mtp_head and c.mtp != null;
    const last: u64 = if (head) @as(u64, c.dim) * 2 else 0;
    const ram_only = !policy.diskTierOn(config) and (config.prefix_cache.isRamActive() or policy.ramTierOn(config));
    const fixed = gdpStateBytes(c);
    const per_tok = if (config.kv_offload_active and !ram_only)
        indexBytesPerToken(c, head)
    else
        stateBytesPerToken(c, 8) +| if (head) drafterBytesPerToken(c) else 0;
    const per_cp = fixed +| per_tok *| seq;
    // A RAM-only cache's prefill also holds the lean points below its newest (`prefill_plan.thinHeld`).
    const lean_cap = @import("../arch/prefix_controller.zig").checkpointMaxCap(entry_checkpoint_cap, @import("../runtime_state.zig").shared().ssm_checkpoint_max);
    const lean: u64 = if (ram_only) @as(u64, lean_cap -| 1) *| (fixed +| last) else 0;
    return 2 *| (per_cp +| last) +| lean;
}

fn chunkOffloadActive(config: *const ModelConfig, c: *const Config, mtp_on: bool) bool {
    return config.kv_offload_active and pageGeometryFor(c, mtp_on).offloaded_layers > 0;
}

fn chunkGoal(c: *const Config, width: u64, kv_len: u64, room: @import("../trunk_types.zig").Room) u64 {
    return @import("mistral5_types.zig").reserveGoal(kv_len +| width, if (kv_len == 0) 0 else room.rows[0], c.max_pos, room.hold.end);
}

/// Growth holds the new rows plus at most one old layer while its copies retire.
/// Zero once `bindRows` (or an earlier chunk) has already reserved enough rows.
pub fn chunkGrowthBytes(config: *const ModelConfig, kv_bits: u64, width: u64, kv_len: u64, room: @import("../trunk_types.zig").Room) ?u64 {
    const c = Config.ofPtr(config) orelse return null;
    if (width == 0) return 0;
    const end = chunkGoal(c, width, kv_len, room);
    const current: u64 = room.rows[0];
    if (end <= current) return 0;
    const mtp_on = config.stream_mtp_head and c.mtp != null;
    const per_tok = if (chunkOffloadActive(config, c, mtp_on))
        indexBytesPerToken(c, mtp_on)
    else
        stateBytesPerToken(c, kv_bits) +| if (mtp_on) drafterBytesPerToken(c) else 0;
    if (current == 0) return gdpStateBytes(c) +| per_tok *| end;
    const offload = chunkOffloadActive(config, c, mtp_on);
    const trunk = if (c.num_dsa_blocks == 0) 0 else if (offload) indexEntryBytes(c.dsa) else kvRowBytes(c, kv_bits);
    const head = if (!mtp_on) 0 else if (offload) indexEntryBytes(c.mtp.?.dsa) else drafterBytesPerToken(c);
    return per_tok *| (end - current) +| @max(trunk, head) *| current;
}

/// Room seen by the next chunk once a chunk of `width` rows from `kv_len` has grown `room.rows[0]`.
pub fn roomAfter(config: *const ModelConfig, width: u64, kv_len: u64, room: @import("../trunk_types.zig").Room) ?@import("../trunk_types.zig").Room {
    const c = Config.ofPtr(config) orelse return null;
    if (width == 0) return room;
    const end = chunkGoal(c, width, kv_len, room);
    var after = room;
    if (end > after.rows[0]) after.rows[0] = @intCast(@min(end, std.math.maxInt(u32)));
    return after;
}

pub fn requestBill(config: *const ModelConfig, seq: u64, max_tokens: u32, kv_bits: u64, chunk: u64, warm: @import("../billing/policy.zig").WarmPrefix) ?u64 {
    const c = Config.ofPtr(config) orelse return null;
    const mtp = config.stream_mtp_head or warm.mtp_on;
    const t = if (chunkOffloadActive(config, c, mtp))
        ledgerTermsOffloaded(c, kv_bits, 1, 0, mtp)
    else
        ledgerTermsForWithMtp(c, kv_bits, 1, 0, mtp);
    const total = seq +| max_tokens;
    const fwd = @min(chunk, seq -| warm.matched_tokens);
    return t.at(total) +| checkpointReserve(config, seq, chunk) +| prefillScratchBytesFor(c, scratchRows(c, fwd, mtp), isMultiWave(config, c));
}

pub fn loadWarmup(config: *const ModelConfig, _: bool) ?u64 {
    const c = Config.ofPtr(config) orelse return null;
    return gdpStateBytes(c) +| prefillScratchBytesFor(c, 512, isMultiWave(config, c));
}

/// Allow up to half of free headroom for one prefill chunk's transient scratch, while always
/// reserving at least `ctx_kv_bytes + 512 MiB` free for KV growth and runtime safety.
pub fn prefillChunkCap(
    config: *const ModelConfig,
    ceiling: u64,
    active_mem: u64,
    ctx_kv_bytes: u64,
    hot_cache_ask: u64,
) ?u64 {
    if (Config.ofPtr(config) == null) return null;
    const free: u64 = ceiling -| (active_mem +| hot_cache_ask);
    const share_bar: u64 = free / 2;
    const safety_floor: u64 = 512 << 20;
    const ctx_bar: u64 = (free -| ctx_kv_bytes) -| safety_floor;
    return @min(share_bar, ctx_bar);
}

pub fn diskTokenBytes(config: *const ModelConfig, kv_bits: u64) ?u64 {
    const c = Config.ofPtr(config) orelse return null;
    return stateBytesPerToken(c, kv_bits) +| if (config.stream_mtp_head) drafterBytesPerToken(c) else 0;
}

const fixtures = @import("mistral5_fixtures.zig");

test "mistral5 Nano GDP history and DSA token cost" {
    var c = try Config.parseParamsJson(std.testing.allocator, fixtures.config);
    defer c.deinit(std.testing.allocator);
    try std.testing.expectEqual(5664, kvBytesPerToken(&c));
    try std.testing.expectEqual(31653888, gdpStateBytes(&c));
    try std.testing.expectEqual(31653888 + 5664 * 1048576, stateBytes(&c, 8, 1048576));
    try std.testing.expectEqual(std.math.maxInt(u64), stateBytes(&c, 8, std.math.maxInt(u64)));
}

test "mistral5 Flash-422B GDP history, DSA token cost, and MTP BF16 KV billing" {
    var c = try Config.parseParamsJson(std.testing.allocator, fixtures.flash_config);
    defer c.deinit(std.testing.allocator);
    try std.testing.expectEqual(708, kvRowBytes(&c, 8));
    try std.testing.expectEqual(12 * 708, kvBytesPerToken(&c));
    try std.testing.expectEqual(40 * (40 * 64 * 128 + 3 * (40 * 128 + 3 * (40 * 128 + 40 * 64))) * 4, gdpStateBytes(&c));
    try std.testing.expectEqual(65945600, gdpStateBytes(&c));
    try std.testing.expectEqual(1024 + 132, drafterBytesPerToken(&c));
    const base = ledgerTermsFor(&c, 8, 1, 0);
    const spec = ledgerTermsForWithMtp(&c, 8, 32, 4096, true);
    try std.testing.expectEqual(8496, base.per_token);
    try std.testing.expectEqual(8496 + 1156, spec.per_token);
    try std.testing.expectEqual(spec.fixed + 4096 + 7 * 9652, spec.at(7));
}

test "mistral5 one shared draft layer and fixed GDP history" {
    var c = try Config.parseParamsJson(std.testing.allocator, fixtures.config);
    defer c.deinit(std.testing.allocator);
    try std.testing.expectEqual(1156, drafterBytesPerToken(&c));
    c.mtp.?.dsa.fp8_kv_cache = true;
    try std.testing.expectEqual(708, drafterBytesPerToken(&c));
    c.mtp = null;
    try std.testing.expectEqual(0, drafterBytesPerToken(&c));
    c.gdp.conv_kernel_size = 1;
    try std.testing.expectEqual(32 * 24 * 128 * 64 * 4, gdpStateBytes(&c));
    c.gdp.conv_kernel_size = 4;
    c.gdp.num_householder = 1;
    try std.testing.expectEqual(32 * (24 * 128 * 64 + 3 * (3072 + 3072 + 1536)) * 4, gdpStateBytes(&c));
    c.num_gdp_blocks = 0;
    try std.testing.expectEqual(0, stateFixedBytes(&c, 8));
    c.num_dsa_blocks = 0;
    try std.testing.expectEqual(0, kvBytesPerToken(&c));
}

test "mistral5 ledger charges one MTP row per token and a bounded copy" {
    var c = try Config.parseParamsJson(std.testing.allocator, fixtures.config);
    defer c.deinit(std.testing.allocator);
    const base = ledgerTermsFor(&c, 8, 1, 0);
    const spec = ledgerTermsForWithMtp(&c, 8, 32, 4096, true);
    try std.testing.expectEqual(5664, base.per_token);
    try std.testing.expectEqual(6820, spec.per_token);
    try std.testing.expectEqual(spec.fixed + 4096 + 7 * 6820, spec.at(7));
    const hidden = @as(u64, c.dim) * @sizeOf(f32);
    const rollback = gdpVerifyBytes(&c, max_verify_rows) + (max_verify_rows - 1) * spec.per_token + (max_verify_rows + 1) * hidden;
    try std.testing.expectEqual(stateFixedBytes(&c, 8) + logitsBytes(&c, max_verify_rows) + max_verify_rows * hidden + rollback + (2 * 32768 + (3 + 7) * 16384), spec.fixed);
    c.mtp = null;
    try std.testing.expectEqualDeep(base, ledgerTermsForWithMtp(&c, 8, 32, 0, true));
}

test "mistral5 offloaded ledger keeps the MTP gate scratch" {
    var c = try Config.parseParamsJson(std.testing.allocator, fixtures.config);
    defer c.deinit(std.testing.allocator);
    const resident = ledgerTermsForWithMtp(&c, 8, 1, 0, true);
    const offloaded = ledgerTermsOffloaded(&c, 8, 1, 0, true);
    const hidden = @as(u64, c.dim) * @sizeOf(f32);
    const rollback = gdpVerifyBytes(&c, max_verify_rows) + (max_verify_rows - 1) * offloaded.per_token + (max_verify_rows + 1) * hidden;
    try std.testing.expectEqual(resident.fixed - (resident.per_token - offloaded.per_token) * (max_verify_rows - 1), offloaded.fixed);
    try std.testing.expectEqual(stateFixedBytes(&c, 8) + logitsBytes(&c, max_verify_rows) + max_verify_rows * hidden + rollback + gateScratchBytes(true), offloaded.fixed);
    try std.testing.expect(offloaded.fixed > ledgerTermsOffloaded(&c, 8, 1, 0, false).fixed);
    c.mtp = null;
    try std.testing.expectEqualDeep(ledgerTermsOffloaded(&c, 8, 1, 0, false), ledgerTermsOffloaded(&c, 8, 1, 0, true));
}

test "mistral5 joined decode bills each request for its own maximum width" {
    var config: ModelConfig = .{ .model_type = "mistral5" };
    Config.set(&config, try Config.parseParamsJson(std.testing.allocator, fixtures.config));
    defer if (Config.ofMut(&config)) |c| c.deinit(std.testing.allocator);
    for ([_]bool{ false, true }) |mtp_on| {
        config.stream_mtp_head = mtp_on;
        const one = ledgerTerms(&config, 8, 1).?;
        const c = Config.ofPtr(&config).?;
        const width: u64 = if (mtp_on) max_verify_rows else 1;
        const base = ledgerTermsForWithMtp(c, 8, 1, 0, mtp_on);
        try std.testing.expectEqual(base.fixed + prefillScratchBytes(c, width), one.fixed);
        for ([_]u32{ 1, 4, 8, 16 }) |n| {
            config.max_concurrent = @intCast(n);
            try std.testing.expectEqualDeep(one, ledgerTerms(&config, 8, 1).?);
            var peak = one;
            peak.copy_cap = 0; // `requestBill` adds `checkpointReserve` explicitly instead of `copy_cap`.
            try std.testing.expectEqual(peak.at(20) + checkpointReserve(&config, 19, 1), requestBill(&config, 19, 1, 8, 1, .{}).?);
        }
    }
}

test "mistral5 replay storage charges one post-state and compact per-row buffers" {
    inline for (.{ fixtures.config, fixtures.flash_config }, .{ 24, 40 }, .{ 32, 40 }) |json, heads, layers| {
        var c = try Config.parseParamsJson(std.testing.allocator, json);
        defer c.deinit(std.testing.allocator);
        for ([_]u64{ 1, max_verify_rows }) |rows| {
            const post = heads * 64 * 128 * @sizeOf(f32);
            const histories = (rows + 1) * 3 * heads * 704 * @sizeOf(f32);
            const inputs = rows * heads * (704 * @sizeOf(f32) + 4 * @sizeOf(u16));
            try std.testing.expectEqual(layers * (post + histories + inputs), gdpVerifyBytes(&c, rows));
        }
        try std.testing.expectEqual(std.math.maxInt(u64), gdpVerifyBytes(&c, std.math.maxInt(u64)));
    }
}

test "M5 hybrid probe charges ragged resident streams and PAIR1 payload separately" {
    const t = std.testing;
    var c = try Config.parseParamsJson(t.allocator, fixtures.config);
    defer c.deinit(t.allocator);
    c.pack = .{ .expert_format = .pair1, .hybrid_probe = true };
    var cat = CheckpointCatalog{
        .arena = .init(t.allocator),
        .dir_path = "",
        .shards = &.{.{ .name = "bank", .file_size = 12, .data_start = 0, .meta = &.{}, .tensor_count = 3 }},
        .tensors = &.{
            .{ .name = "layers.5.experts.expert_h", .shard_idx = 0, .nbytes = 4, .wire_dtype = .u32, .dtype = .uint32, .file_offset = 0, .rel_offset = 0 },
            .{ .name = "layers.5.experts.0.w1.weight", .shard_idx = 0, .nbytes = 0, .wire_dtype = .u8, .dtype = .uint8, .shape = .{ 0, 64, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .file_offset = 0, .rel_offset = 0 },
            .{ .name = "layers.5.experts.0.w2.weight", .shard_idx = 0, .nbytes = 0, .wire_dtype = .u8, .dtype = .uint8, .shape = .{ 128, 0, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .file_offset = 0, .rel_offset = 0 },
        },
    };
    defer cat.arena.deinit();
    const h = &cat.tensors[0];
    for (cat.tensors, 0..) |entry, i| try cat.by_name.put(cat.arena.allocator(), entry.name, @intCast(i));
    // Both empty projections expand to 32 neutral rows plus raw scales.
    try t.expectEqual(4 + 2 * (21 + 4 + 128 * 16 + 128 + 7), heldTensorBytes(&cat, h, &c));
    var tensor = h.*;
    tensor.name = "layers.5.experts.offsets";
    try t.expectEqual(0, heldTensorBytes(&cat, &tensor, &c));
    tensor.name = "layers.2.experts.g0.w1.suh";
    try t.expectEqual(4, heldTensorBytes(&cat, &tensor, &c));
    var plain = try Config.parseParamsJson(t.allocator, fixtures.config);
    defer plain.deinit(t.allocator);
    try t.expect(prefillScratchBytes(&c, 64) > prefillScratchBytes(&plain, 64));
}

test "mistral5 non-NAX MXFP4 bills FP32 routed hidden for raw and lossless packs (#1199)" {
    const t = std.testing;
    const dev = @import("sushi_device");
    const mb: u64 = 1 << 20;

    var raw_nano = try Config.parseParamsJson(t.allocator, fixtures.config);
    defer raw_nano.deinit(t.allocator);
    var lossless_nano = try Config.parseParamsJson(t.allocator, fixtures.config);
    defer lossless_nano.deinit(t.allocator);
    lossless_nano.pack = .{ .expert_format = .mxfp4 };
    var pair1_nano = try Config.parseParamsJson(t.allocator, fixtures.config);
    defer pair1_nano.deinit(t.allocator);
    pair1_nano.pack = .{ .expert_format = .pair1 };
    var raw_flash = try Config.parseParamsJson(t.allocator, fixtures.flash_config);
    defer raw_flash.deinit(t.allocator);

    var nax_8192: u64 = 0;
    var pair1_nax: u64 = 0;
    {
        const nax = dev.forceMatrix(true);
        defer nax.end();
        nax_8192 = prefillScratchBytes(&raw_nano, 8192);
        pair1_nax = prefillScratchBytes(&pair1_nano, 8192);
        // On NAX at 8192 rows, alternating GDP + MoE pool retention bills 3540 MiB.
        try t.expectEqual(@as(u64, 3540) * mb, nax_8192);
        try t.expectEqual(nax_8192, prefillScratchBytes(&lossless_nano, 8192));
        try t.expect(pair1_nax > nax_8192);
        try t.expect(prefillScratchBytes(&pair1_nano, 64) > prefillScratchBytes(&raw_nano, 64));
        // Below the NAX row threshold (16 dense, 64/512-pair ragged), even M5 runs FP32 hidden.
        try t.expect(!moeUsesNax(&raw_nano, 8));
        try t.expect(moeUsesNax(&raw_nano, 16));
        try t.expect(!moeUsesNax(&lossless_nano, 8));
        try t.expect(moeUsesNax(&lossless_nano, 64));
    }

    {
        const no_nax = dev.forceMatrix(false);
        defer no_nax.end();
        const non_nax_raw = prefillScratchBytes(&raw_nano, 8192);
        const non_nax_lossless = prefillScratchBytes(&lossless_nano, 8192);
        // Non-NAX MXFP4 materializes FP32 routed hidden (4*h) alongside FP32 output (4*l) -> 4920 MiB pool-billed scratch.
        try t.expectEqual(@as(u64, 4920) * mb, non_nax_raw);
        try t.expectEqual(non_nax_raw, non_nax_lossless);
        try t.expect(non_nax_raw > nax_8192);
        // NAX staging overlaps FP32 up with INT8 hidden and one scale per 128 values.
        const extra = (4096 + 32 * 4 - 768 * 4) * 10 * 8192;
        try t.expectEqual(prefillScratchBytes(&pair1_nano, 8192) + extra * 3 / 2, pair1_nax);
        try t.expect(prefillScratchBytes(&pair1_nano, 64) > prefillScratchBytes(&raw_nano, 64));

        // Issue #1199: 8193-token warm + 96 reply at 8192-row chunks must cover the 2551 MB (--no-mtp raw)
        // and 2547 MB (lossless + MTP) non-NAX peaks even before BILL_MARGIN_BYTES.
        var mc_no_mtp: ModelConfig = .{ .model_type = "mistral5", .stream_mtp_head = false, .expert_streaming = true, .expert_resident = true };
        Config.set(&mc_no_mtp, raw_nano);
        const bill_no_mtp = requestBill(&mc_no_mtp, 8193, 96, 8, 8192, .{}).?;
        try t.expect(bill_no_mtp > 2551 * mb);

        var mc_lossless: ModelConfig = .{ .model_type = "mistral5", .stream_mtp_head = true, .expert_streaming = true, .expert_resident = true };
        Config.set(&mc_lossless, lossless_nano);
        const bill_lossless = requestBill(&mc_lossless, 8193, 96, 8, 8192, .{ .mtp_on = true }).?;
        try t.expect(bill_lossless > 2547 * mb);

        // Partial-cache multi-wave streaming (`expert_streaming && !expert_resident`) additionally bills
        // `StreamEngine.runWave` wave_latent (+ x_f32 on dense).
        var mc_stream_raw = mc_no_mtp;
        mc_stream_raw.expert_resident = false;
        const bill_stream_raw = requestBill(&mc_stream_raw, 8193, 96, 8, 8192, .{}).?;
        try t.expect(bill_stream_raw > bill_no_mtp);

        var mc_stream_lossless = mc_lossless;
        mc_stream_lossless.expert_resident = false;
        const bill_stream_lossless = requestBill(&mc_stream_lossless, 8193, 96, 8, 8192, .{ .mtp_on = true }).?;
        try t.expect(bill_stream_lossless > bill_lossless);
        try t.expect(bill_stream_raw - bill_no_mtp > bill_stream_lossless - bill_lossless);

        // Flash-422B non-NAX bills alternating GDP + MoE pool peak (8604 MiB scratch at 8192 rows).
        try t.expectEqual(@as(u64, 8604) * mb, prefillScratchBytes(&raw_flash, 8192));
    }
}

test "mistral5 PAIR1 partial cache holds FP32 wave accumulation" {
    const t = std.testing;
    var c = try Config.parseParamsJson(t.allocator, @import("mistral5_fixtures.zig").config);
    defer c.deinit(t.allocator);
    c.pack = .{ .expert_format = .pair1 };
    var mc: ModelConfig = .{ .model_type = "mistral5", .expert_streaming = true, .expert_resident = true };
    Config.set(&mc, c);
    const resident = requestBill(&mc, 8193, 96, 8, 8192, .{}).?;
    mc.expert_resident = false;
    try t.expect(requestBill(&mc, 8193, 96, 8, 8192, .{}).? > resident);
}

test "mistral5 Flash non-NAX bills FP32 routed hidden for lossless, PAIR1, and multi-wave streaming" {
    const t = std.testing;
    const dev = @import("sushi_device");
    const mb: u64 = 1 << 20;

    var raw_flash = try Config.parseParamsJson(t.allocator, fixtures.flash_config);
    defer raw_flash.deinit(t.allocator);
    var lossless_flash = try Config.parseParamsJson(t.allocator, fixtures.flash_config);
    defer lossless_flash.deinit(t.allocator);
    lossless_flash.pack = .{ .expert_format = .mxfp4 };
    var pair1_flash = try Config.parseParamsJson(t.allocator, fixtures.flash_config);
    defer pair1_flash.deinit(t.allocator);
    pair1_flash.pack = .{ .expert_format = .pair1 };

    var pair1_nax_8192: u64 = 0;
    {
        const nax = dev.forceMatrix(true);
        defer nax.end();
        pair1_nax_8192 = prefillScratchBytes(&pair1_flash, 8192);
        try t.expect(moeUsesNax(&raw_flash, 16));
        try t.expect(moeUsesNax(&lossless_flash, 64));
        try t.expect(!moeUsesNax(&pair1_flash, 8192));
    }
    {
        const no_nax = dev.forceMatrix(false);
        defer no_nax.end();
        const raw_8192 = prefillScratchBytes(&raw_flash, 8192);
        const lossless_8192 = prefillScratchBytes(&lossless_flash, 8192);
        try t.expectEqual(@as(u64, 8604) * mb, raw_8192);
        try t.expectEqual(raw_8192, lossless_8192);
        const extra = (7168 + 56 * 4 - 1536 * 4) * 10 * 8192;
        try t.expectEqual(prefillScratchBytes(&pair1_flash, 8192) + extra * 3 / 2, pair1_nax_8192);
        try t.expect(prefillScratchBytes(&pair1_flash, 64) > prefillScratchBytes(&raw_flash, 64));

        var mc_lossless: ModelConfig = .{ .model_type = "mistral5", .expert_streaming = true, .expert_resident = true };
        Config.set(&mc_lossless, lossless_flash);
        const resident_lossless = requestBill(&mc_lossless, 8193, 96, 8, 8192, .{}).?;
        mc_lossless.expert_resident = false;
        const stream_lossless = requestBill(&mc_lossless, 8193, 96, 8, 8192, .{}).?;
        try t.expect(stream_lossless > resident_lossless);

        var mc_pair1: ModelConfig = .{ .model_type = "mistral5", .expert_streaming = true, .expert_resident = true };
        Config.set(&mc_pair1, pair1_flash);
        const resident_pair1 = requestBill(&mc_pair1, 8193, 96, 8, 8192, .{}).?;
        mc_pair1.expert_resident = false;
        const stream_pair1 = requestBill(&mc_pair1, 8193, 96, 8, 8192, .{}).?;
        try t.expect(stream_pair1 > resident_pair1);
    }
}

test "mistral5 Nano non-NAX prefill scratch stays below 2229 MiB headroom through 2048 and fits 512 under quarter-share cap" {
    const t = std.testing;
    const dev = @import("sushi_device");
    const mb: u64 = 1 << 20;
    const warm_headroom: u64 = 2229 * mb;

    var raw_nano = try Config.parseParamsJson(t.allocator, fixtures.config);
    defer raw_nano.deinit(t.allocator);
    var pair1_nano = try Config.parseParamsJson(t.allocator, fixtures.config);
    defer pair1_nano.deinit(t.allocator);
    pair1_nano.pack = .{ .expert_format = .pair1 };

    const no_nax = dev.forceMatrix(false);
    defer no_nax.end();

    // Pool-billed alternating GDP + MoE scratch scales linearly across prefill rungs.
    try t.expectEqual(@as(u64, 322_437_120), prefillScratchBytes(&raw_nano, 512));
    try t.expectEqual(@as(u64, 615 * mb), prefillScratchBytes(&raw_nano, 1024));
    try t.expectEqual(@as(u64, 1230 * mb), prefillScratchBytes(&raw_nano, 2048));
    try t.expectEqual(@as(u64, 2460 * mb), prefillScratchBytes(&raw_nano, 4096));

    // Under a quarter-share bar (warm_headroom / 4), 512 fits; full warm_headroom covers up to 2048 (prefillChunkCap halves warm_headroom -> warmChunkAdmitted selects 1024).
    const share_cap = warm_headroom / 4;
    try t.expect(prefillScratchBytes(&raw_nano, 512) <= share_cap);
    try t.expect(prefillScratchBytes(&pair1_nano, 512) <= share_cap);
    try t.expect(prefillScratchBytes(&raw_nano, 2048) <= warm_headroom);
    try t.expect(prefillScratchBytes(&pair1_nano, 2048) <= warm_headroom);
}

test "mistral5 a chunk that no longer fits the live headroom steps down to one that does" {
    const t = std.testing;
    const policy = @import("../billing/policy.zig");
    const plan = @import("../billing/ledger_plan.zig");
    var c = try Config.parseParamsJson(t.allocator, fixtures.flash_config);
    defer c.deinit(t.allocator);
    c.pack = .{ .expert_format = .pair1 };
    var mc: ModelConfig = .{ .model_type = "mistral5", .expert_streaming = true, .stream_mtp_head = true };
    Config.set(&mc, c);
    try t.expect(plan.adaptivePrefillChunkEnabled(&mc));
    const pos = 163_840;
    const reserve = policy.prefillTransientReserve(&mc, 8, 8192);
    const full = @max(policy.adaptiveChunkCost(&mc, 8, 8192, pos, .{}, null), @max(2 * reserve, reserve + (512 << 20)));
    for ([_]struct { headroom: u64, want: u32 }{
        .{ .headroom = full, .want = 8192 },
        .{ .headroom = full - 1, .want = 4096 },
        .{ .headroom = 9759 * (1 << 20), .want = 4096 },
    }) |r| {
        var st: @import("../mtp_plan.zig").AdaptiveWidthState = .{ .width_min = 8192, .width_max = 8192 };
        const w = plan.adaptivePrefillWidth(&mc, 8, pos, r.headroom, 8192, 8192, &st);
        try t.expectEqual(r.want, w);
        try t.expect(policy.adaptiveChunkCost(&mc, 8, w, pos, .{}, null) <= r.headroom);
    }
}

test "mistral5 chunkGrowthBytes and roomAfter honor pre-reserved rows and kv offload without kv_bits doubling" {
    const t = std.testing;
    const policy = @import("../billing/policy.zig");
    var c = try Config.parseParamsJson(t.allocator, fixtures.flash_config);
    defer c.deinit(t.allocator);
    var mc: ModelConfig = .{ .model_type = "mistral5", .expert_streaming = true, .stream_mtp_head = true };
    Config.set(&mc, c);

    // Zero-width chunks pay zero growth and leave room unchanged.
    try t.expectEqual(@as(u64, 0), policy.chunkGrowthBytes(&mc, 8, 0, 0, .{}));
    try t.expectEqual(@as(u32, 0), policy.roomAfter(&mc, 0, 0, .{}).rows[0]);

    // Pre-reserved rows pay zero growth, even at kv_bits = 16.
    var reserved: @import("../trunk_types.zig").Room = .{};
    reserved.rows[0] = 32_768;
    try t.expectEqual(@as(u64, 0), policy.chunkGrowthBytes(&mc, 16, 8192, 16_384, reserved));

    // Unreserved growth uses Mistral 5's own per-token bytes (ignoring kv_bits = 16).
    const res_8 = policy.chunkGrowthBytes(&mc, 8, 8192, 4096, .{});
    const res_16 = policy.chunkGrowthBytes(&mc, 16, 8192, 4096, .{});
    try t.expectEqual(gdpStateBytes(&c) + (stateBytesPerToken(&c, 8) + drafterBytesPerToken(&c)) * 12_800, res_8);
    try t.expectEqual(res_8, res_16);

    // roomAfter records the grown row capacity so a following chunk within it pays zero.
    const after = policy.roomAfter(&mc, 8192, 4096, .{});
    try t.expectEqual(@as(u32, 12_800), after.rows[0]);
    try t.expectEqual(@as(u64, 0), policy.chunkGrowthBytes(&mc, 16, 4096, 8192, after));

    var bounded = after;
    bounded.hold.end = 13_000;
    const grown = policy.roomAfter(&mc, 1, 12_800, bounded);
    try t.expectEqual(13_000, grown.rows[0]);
    const per_row = stateBytesPerToken(&c, 8) + drafterBytesPerToken(&c);
    try t.expectEqual(200 * per_row + 12_800 * drafterBytesPerToken(&c), policy.chunkGrowthBytes(&mc, 8, 1, 12_800, bounded));

    // Under kv_offload, unreserved growth bills index-only bytes plus fixed GDP state.
    mc.kv_offload_active = true;
    const off_growth = policy.chunkGrowthBytes(&mc, 16, 8192, 65_536, .{});
    const res_long = gdpStateBytes(&c) + (stateBytesPerToken(&c, 8) + drafterBytesPerToken(&c)) * 74_240;
    try t.expectEqual(gdpStateBytes(&c) + indexBytesPerToken(&c, true) * 74_240, off_growth);
    try t.expect(off_growth < res_long / 3);
}

test "mistral5 requestBill includes checkpointReserve when prefix cache is active" {
    const t = std.testing;
    const rt = @import("../runtime_state.zig");
    const was_stride = rt.shared().ssm_checkpoint_stride;
    defer rt.shared().ssm_checkpoint_stride = was_stride;
    rt.shared().ssm_checkpoint_stride = 4096;

    var c = try Config.parseParamsJson(t.allocator, fixtures.config);
    defer c.deinit(t.allocator);
    var mc: ModelConfig = .{ .model_type = "mistral5", .expert_streaming = true, .stream_mtp_head = false };
    Config.set(&mc, c);

    // Disable both prefix-cache tiers to compare zero vs active checkpointReserve.
    mc.prefix_cache.stamped = true;
    mc.prefix_cache.plan.ram = .{ .enabled = false };
    mc.prefix_cache.plan.disk = .{ .mode = .off, .bytes = 0 };
    try t.expectEqual(@as(u64, 0), checkpointReserve(&mc, 8192, 4096));
    const without_cache = requestBill(&mc, 8192, 64, 8, 4096, .{}).?;
    mc.prefix_cache.plan.ram = .{ .enabled = true, .bytes = 1 << 30 };
    mc.prefix_cache.setResolvedRamBytes(1 << 30);
    const cp = checkpointReserve(&mc, 8192, 4096);
    try t.expect(cp > 0);
    const with_cache = requestBill(&mc, 8192, 64, 8, 4096, .{}).?;
    try t.expectEqual(without_cache + cp, with_cache);
}

test "mistral5 prefillChunkCap selects 1024 on 32 GB @ 100K while stepping down under tight KV or RAM" {
    const t = std.testing;
    const dev = @import("sushi_device");
    const bills_policy = @import("../billing/policy.zig");
    const bills_ledger = @import("../billing/ledger_plan.zig");
    const mb: u64 = 1 << 20;

    var c = try Config.parseParamsJson(t.allocator, fixtures.config);
    defer c.deinit(t.allocator);
    c.pack = .{ .expert_format = .pair1 };
    var mc: ModelConfig = .{
        .model_type = "mistral5",
        .expert_streaming = true,
        .expert_resident = false,
        .stream_mtp_head = true,
    };
    Config.set(&mc, c);

    const no_nax = dev.forceMatrix(false);
    defer no_nax.end();

    const active: u64 = 26 * 1024 * mb;
    const kv_100k_mtp: u64 = 100_000 * (kvBytesPerToken(&c) + drafterBytesPerToken(&c));
    const kv_200k_mtp: u64 = 200_000 * (kvBytesPerToken(&c) + drafterBytesPerToken(&c));
    const kv_50k_mtp: u64 = 50_000 * (kvBytesPerToken(&c) + drafterBytesPerToken(&c));

    // 32 GB M1 Max (2160 MiB headroom) @ 100K ctx: steps safely to 1024 (respecting pool retention).
    try t.expectEqual(@as(u32, 1024), bills_ledger.resolvePrefillChunk(&mc, 8, active + 2160 * mb, active, kv_100k_mtp, 0));
    // 32 GB M1 Max (2160 MiB headroom) @ 200K ctx: steps down safely to 512.
    try t.expectEqual(@as(u32, 512), bills_ledger.resolvePrefillChunk(&mc, 8, active + 2160 * mb, active, kv_200k_mtp, 0));
    // 24 GB tight (1024 MiB headroom) @ 50K ctx or @ 0 KV: stays at 512.
    try t.expectEqual(@as(u32, 512), bills_ledger.resolvePrefillChunk(&mc, 8, active + 1024 * mb, active, kv_50k_mtp, 0));
    try t.expectEqual(@as(u32, 512), bills_ledger.resolvePrefillChunk(&mc, 8, active + 1024 * mb, active, 0, 0));
    // 36 GB (4096 MiB headroom) @ 100K ctx: admits 2048.
    try t.expectEqual(@as(u32, 2048), bills_ledger.resolvePrefillChunk(&mc, 8, active + 4096 * mb, active, kv_100k_mtp, 0));
    // 128 GB roomy (40960 MiB headroom) @ 100K ctx: keeps 8192.
    try t.expectEqual(@as(u32, 8192), bills_ledger.resolvePrefillChunk(&mc, 8, active + 40960 * mb, active, kv_100k_mtp, 0));
    // Verify prefillChunkCap leaves >= 512 MiB safety floor after KV + scratch on 32 GB @ 100K.
    const cap_32 = prefillChunkCap(&mc, active + 2160 * mb, active, kv_100k_mtp, 0).?;
    try t.expect(kv_100k_mtp + cap_32 + 512 * mb <= 2160 * mb);
    // Warm admission must also respect prefillChunkCap so 32 GB `--no-mtp` (~3150 MiB headroom)
    // never attempts an 8192-row warm chunk that overshoots wired memory.
    mc.stream_mtp_head = false;
    const warm_nomtp_32 = bills_policy.warmChunkAdmitted(&mc, 8, 8192, 3150 * mb);
    try t.expect(warm_nomtp_32 >= 1024 and warm_nomtp_32 <= 2048);
    mc.stream_mtp_head = true;
    try t.expectEqual(@as(u32, 1024), bills_policy.warmChunkAdmitted(&mc, 8, 8192, 2160 * mb));
    try t.expectEqual(@as(u32, 8192), bills_policy.warmChunkAdmitted(&mc, 8, 8192, 40960 * mb));
}

test "mistral5 Flash-422B PAIR1 bills alternating pool peak and rejects 8192 on tight 128 GB resident headroom" {
    const t = std.testing;
    const dev = @import("sushi_device");
    const bills_ledger = @import("../billing/ledger_plan.zig");
    const mb: u64 = 1 << 20;

    var c = try Config.parseParamsJson(t.allocator, fixtures.flash_config);
    defer c.deinit(t.allocator);
    c.pack = .{ .expert_format = .pair1 };
    var mc: ModelConfig = .{
        .model_type = "mistral5",
        .expert_streaming = true,
        .expert_resident = true,
        .stream_mtp_head = true,
    };
    Config.set(&mc, c);

    const nax = dev.forceMatrix(true);
    defer nax.end();

    // Must cover observed Cooler cache_bytes (2.13 / 4.23 / 8.19 GB at 2048 / 4096 / 8192).
    try t.expect(prefillScratchBytes(&c, 2048) >= 2_130_000_000);
    try t.expect(prefillScratchBytes(&c, 4096) >= 4_230_000_000);
    try t.expect(prefillScratchBytes(&c, 8192) >= 8_190_000_000);

    const active: u64 = 112_734 * mb;
    // Tight 128 GB resident (~9.5 GiB headroom): rejects 8192 and selects 4096; at 8 GiB selects 2048.
    try t.expectEqual(@as(u32, 4096), bills_ledger.resolvePrefillChunk(&mc, 8, active + 9759 * mb, active, 638 * mb, 0));
    try t.expectEqual(@as(u32, 2048), bills_ledger.resolvePrefillChunk(&mc, 8, active + 8192 * mb, active, 638 * mb, 0));

    // Per-request and adaptive chunk selection must also enforce prefillChunkCap (P1 #1).
    try t.expectEqual(@as(u32, 4096), bills_ledger.requestPrefillPick(&mc, 9244, 256, 8, 9759 * mb, false, .{ .mtp_on = true }));
    try t.expectEqual(@as(u32, 4096), bills_ledger.requestPrefillPick(&mc, 17538, 256, 8, 9759 * mb, false, .{ .mtp_on = true }));
    try t.expectEqual(@as(u32, 2048), bills_ledger.requestPrefillPick(&mc, 9244, 256, 8, 8192 * mb, false, .{ .mtp_on = true }));

    var st_down: @import("../mtp_plan.zig").AdaptiveWidthState = .{ .width_min = 8192, .width_max = 8192 };
    try t.expectEqual(@as(u32, 4096), bills_ledger.adaptivePrefillWidth(&mc, 8, 0, 9759 * mb, 8192, 8192, &st_down));
    var st_hold: @import("../mtp_plan.zig").AdaptiveWidthState = .{ .width_min = 4096, .width_max = 8192 };
    for (0..3) |_| {
        try t.expectEqual(@as(u32, 4096), bills_ledger.adaptivePrefillWidth(&mc, 8, 0, 9759 * mb, 4096, 8192, &st_hold));
    }
    // Widen cap race (P1 #1) and absorbed tail rows (P2 #3 in ledger_plan):
    try t.expect(bills_ledger.adaptiveScratchOverCap(&mc, 8, 8192, 0, 16_600 * mb, null));
    try t.expect(!bills_ledger.adaptiveScratchOverCap(&mc, 8, 8192, 0, 17_600 * mb, null));
    const tail_hr = 2 * prefillScratchBytes(&c, 4096);
    try t.expect(!bills_ledger.adaptiveScratchOverCap(&mc, 8, 4096, 0, tail_hr, null));
    try t.expect(bills_ledger.adaptiveScratchOverCap(&mc, 8, 4096, 0, tail_hr, 4352));

    // Warm floor rung must remain admissible whenever warmNeedBytes / warmFloorChunkBytes fits (P1 #2).
    const bills_policy = @import("../billing/policy.zig");
    for ([_]bool{ true, false }) |mtp_on| {
        mc.stream_mtp_head = mtp_on;
        const warm_need = bills_ledger.warmNeedBytes(&mc);
        try t.expectEqual(@as(u32, 512), bills_policy.warmChunkAdmitted(&mc, 8, 8192, warm_need));
        try t.expectEqual(@as(u32, 0), bills_policy.warmChunkAdmitted(&mc, 8, 8192, bills_policy.warmFloorChunkBytes(&mc) - 1));
    }
    mc.stream_mtp_head = true;

    // Dense-only hybrid (num_moe_blocks == 0 despite non-zero num_experts) must not trigger alternating 1.5x sum (P2 #3).
    var dense_hybrid = try Config.parseParamsJson(t.allocator, fixtures.flash_config);
    defer dense_hybrid.deinit(t.allocator);
    dense_hybrid.pack = .{ .expert_format = .pair1 };
    dense_hybrid.num_moe_blocks = 0;
    try t.expect(dense_hybrid.moe.num_experts > 0);
    try t.expect(prefillScratchBytes(&dense_hybrid, 8192) < prefillScratchBytes(&c, 8192));
}

test "mistral5 PAIR1 split finish holds two scattered planes and the mixed output" {
    const nax = @import("sushi_device").forceMatrix(true);
    defer nax.end();
    var c = try Config.parseParamsJson(std.testing.allocator, fixtures.config);
    defer c.deinit(std.testing.allocator);
    c.pack = .{ .expert_format = .pair1 };
    c.moe.expert_hidden_dim = 256;
    c.moe.latent_dim = 2048;
    c.moe.top_k = 16;
    const finish = (2 * 256 + 16) * 2048 * 4;
    const metadata = 256 * 8 * 4;
    const g = c.gdp;
    const qk: u64 = @as(u64, g.n_qk_heads) * g.qk_head_dim;
    const v: u64 = @as(u64, g.n_v_heads) * g.v_head_dim;
    const ch = qk + @as(u64, g.num_householder) * (qk + v);
    const proj = ch + v;
    const gdp = 16 * (proj * 4 + ch * 4 + v * 8);
    const other = 16 * (3072 * (3 * 4 + 6) + 256 * 4);
    try std.testing.expectEqual((finish + metadata + gdp + other) * 3 / 2, prefillScratchBytes(&c, 16));
}

test "mistral5 PAIR1 decode scratch covers single-token NAX and short non-NAX tails" {
    for ([_]bool{ true, false }) |has_nax| {
        const device = @import("sushi_device").forceMatrix(has_nax);
        defer device.end();
        const tokens: u64 = if (has_nax) 1 else 10;
        const peak = tokens * 8 * (32 + 4 * 4096 + 4 * 4 * 2048);
        try std.testing.expectEqual(peak, pair1Scratch(if (has_nax) 1 else 11, 8, 4096, 2048));
    }
}

test "mistral5 PAIR1 NAX decode scratch covers Nano and Flash shapes at c=4" {
    const device = @import("sushi_device").forceMatrix(true);
    defer device.end();
    inline for (.{
        .{ .ranks = 10, .h = 4096, .l = 768 }, // Nano
        .{ .ranks = 10, .h = 7168, .l = 1536 }, // Flash
    }) |shape| {
        const peak: u64 = 4 * shape.ranks * (32 + 4 * shape.h + 4 * 4 * shape.l);
        try std.testing.expectEqual(peak, pair1Scratch(4, shape.ranks, shape.h, shape.l));
    }
}

test "mistral5 PAIR1 NAX decode scratch covers Nano and Flash shapes at c=8 and c=16" {
    const device = @import("sushi_device").forceMatrix(true);
    defer device.end();
    // Nano (h=4096, l=768): stays on FP32 decode through c=16 (4-way split-K at c=8, 2-way at c=16).
    const nano_8: u64 = 8 * 10 * (32 + 4 * 4096 + 4 * 4 * 768);
    try std.testing.expectEqual(nano_8, pair1Scratch(8, 10, 4096, 768));
    const nano_16: u64 = 16 * 10 * (32 + 4 * 4096 + 2 * 4 * 768);
    try std.testing.expectEqual(nano_16, pair1Scratch(16, 10, 4096, 768));
    // Flash (h=7168, l=1536): full bank switches to INT8 NAX after c=4, but a ragged bank with
    // max_h<=4096 stays on 4-way split-K FP32 decode at c=8 (exceeding Flash's INT8 stage peak).
    const flash_ragged_8: u64 = 8 * 10 * (32 + 4 * 4096 + 4 * 4 * 1536);
    try std.testing.expectEqual(flash_ragged_8, pair1Scratch(8, 10, 7168, 1536));
    const mid: u64 = 7168 + 7168 / 128 * 4;
    const flash_16: u64 = 16 * 10 * (32 + 4 * 7168 + mid);
    try std.testing.expectEqual(flash_16, pair1Scratch(16, 10, 7168, 1536));
}

test "mistral5 PAIR1 NAX decode scratch covers ragged max_h=4096 when configured h>4096" {
    const device = @import("sushi_device").forceMatrix(true);
    defer device.end();
    const h: u64 = 4224;
    const l: u64 = 1536;
    const top_k: u64 = 10;
    const chunk: u64 = 8;
    const ragged_4way_peak: u64 = chunk * top_k * (32 + 4 * 4096 + 4 * 4 * l);
    try std.testing.expect(pair1Scratch(chunk, top_k, h, l) >= ragged_4way_peak);
    try std.testing.expectEqual(ragged_4way_peak, pair1Scratch(chunk, top_k, h, l));
    try std.testing.expectEqual(ragged_4way_peak, pair1Scratch(chunk, top_k, 4096, l));
}

test "mistral5_bill: pageIndexBytesPerToken accounts for heterogeneous BF16 MTP slab density" {
    const t = std.testing;
    var nano = try Config.parseParamsJson(t.allocator, fixtures.config);
    defer nano.deinit(t.allocator);
    var flash = try Config.parseParamsJson(t.allocator, fixtures.flash_config);
    defer flash.deinit(t.allocator);

    // Nano (8 INT8 trunk + 1 BF16 MTP): ceil(8*4/28 + 1*4/16) = ceil(1.393) = 2 B/tok.
    try t.expectEqual(@as(u64, 2), pageIndexBytesPerToken(&nano, true));
    // Flash (12 INT8 trunk + 1 BF16 MTP): ceil(12*4/28 + 1*4/16) = ceil(1.964) = 2 B/tok.
    try t.expectEqual(@as(u64, 2), pageIndexBytesPerToken(&flash, true));

    // Heterogeneous configs where trunk is INT8 (28 rows/slab) and MTP is BF16 (16 rows/slab):
    // 6 trunk + 1 BF16 MTP: 6*4/28 + 4/16 = 31/28 -> ceil = 2 (old trunk-only formula returned 1).
    nano.num_dsa_blocks = 6;
    nano.dsa.fp8_kv_cache = true;
    nano.mtp.?.dsa.fp8_kv_cache = false;
    try t.expectEqual(@as(u64, 2), pageIndexBytesPerToken(&nano, true));
    try t.expectEqual(@as(u64, 1), pageIndexBytesPerToken(&nano, false));
    // 13 trunk + 1 BF16 MTP: 13*4/28 + 4/16 = 59/28 -> ceil = 3 (old formula returned 2).
    nano.num_dsa_blocks = 13;
    try t.expectEqual(@as(u64, 3), pageIndexBytesPerToken(&nano, true));
    // 20 trunk + 1 BF16 MTP: 20*4/28 + 4/16 = 87/28 -> ceil = 4.
    nano.num_dsa_blocks = 20;
    try t.expectEqual(@as(u64, 4), pageIndexBytesPerToken(&nano, true));
    // 27 trunk + 1 BF16 MTP: 27*4/28 + 4/16 = 115/28 -> ceil = 5.
    nano.num_dsa_blocks = 27;
    try t.expectEqual(@as(u64, 5), pageIndexBytesPerToken(&nano, true));
    // MTP-only (0 trunk + 1 BF16 MTP) vs no DSA layers at all.
    nano.num_dsa_blocks = 0;
    try t.expectEqual(@as(u64, 1), pageIndexBytesPerToken(&nano, true));
    try t.expectEqual(@as(u64, 0), pageIndexBytesPerToken(&nano, false));
}

test "mistral5_bill: ledgerTerms sets live copy_cap when SSD-first disk tier is active" {
    const t = std.testing;
    const rt = @import("../runtime_state.zig");
    const was_stride = rt.shared().ssm_checkpoint_stride;
    const was_permit = rt.shared().disk_writer_permit_bytes;
    defer {
        rt.shared().ssm_checkpoint_stride = was_stride;
        rt.shared().disk_writer_permit_bytes = was_permit;
    }
    rt.shared().ssm_checkpoint_stride = 4096;
    rt.shared().disk_writer_permit_bytes = 64 << 20;

    var c = try Config.parseParamsJson(t.allocator, fixtures.config);
    defer c.deinit(t.allocator);
    var mc: ModelConfig = .{ .model_type = "mistral5", .expert_streaming = true, .stream_mtp_head = false };
    Config.set(&mc, c);

    mc.prefix_cache.stamped = true;
    mc.prefix_cache.plan.ram = .{ .enabled = false };
    mc.prefix_cache.plan.disk = .{ .mode = .off, .bytes = 0 };
    try t.expectEqual(@as(u64, 0), ledgerTerms(&mc, 8, 2048).?.copy_cap);

    mc.prefix_cache.plan.disk = .{ .mode = .cap, .bytes = 1 << 30 };
    try t.expectEqual(@as(u64, 64 << 20), ledgerTerms(&mc, 8, 2048).?.copy_cap);

    mc.kv_offload_active = true;
    try t.expectEqual(@as(u64, 64 << 20), ledgerTerms(&mc, 8, 2048).?.copy_cap);

    rt.shared().ssm_checkpoint_stride = 0;
    try t.expectEqual(@as(u64, 0), ledgerTerms(&mc, 8, 2048).?.copy_cap);
}
