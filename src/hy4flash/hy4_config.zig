//! Hy4.1-Flash (`hy_v4_flash`): the released `config.json`, read into the geometry the forward, loader, and bills
//! take. Zero-MLX. Every key the forward reads is checked against the verified Hy4.1-flash / DFly2.1 contract;
//! anything else is refused by name so a checkpoint we never served cannot load with a silently wrong reading.
const std = @import("std");
const engram_store = @import("../engram_store_types.zig");
const log = @import("../log.zig");

pub const max_layers = 64;
pub const max_engram = 4;
/// Primes per Engram module: one per head per n-gram order above one.
pub const max_engram_primes = 16;
pub const max_dfly_targets = 8;
/// The widest forward the model runs, in rows: the ceiling of a load's prefill chunk (`--prefill-chunk-max`).
pub const widest_chunk: u32 = 16384;
/// FFN capture batches admit whole windows. A single larger window runs alone.
pub const ffn_rows: usize = 16384;

pub fn flushBeforeWindow(rows: usize, window_rows: usize) bool {
    return rows > 0 and rows + window_rows > ffn_rows;
}

/// Default prefill chunk ceiling when no bound names one.
pub const default_chunk: u32 = 8192;
/// Widest speculative verify block whose rows match one-row decode (`dfly_block_size = 8`: 1 bonus + 7 drafts).
pub const verify_rows_max: u32 = 8;
/// Wide BurstEdit solo verify row ceiling on resident single-node NAX GPU loads (matches `NAX_ROWS_MAX`).
pub const burst_verify_rows_max: u32 = 64;

/// Active solo verify & journal row capacity for Hy4.1-Flash:
/// - Resident single-node NAX GPU loads with DFly2.1 active: `burst_verify_rows_max` (`64`),
///   enabling wide BurstEdit verify on unseeded sampled requests.
/// - Streamed (e.g. 32 GB M1 Max), TP, non-NAX, or no-drafter loads: `verify_rows_max` (`8`),
///   adding zero static or per-request memory overhead.
pub fn burstVerifyRowsFor(resident: bool, tp_active: bool, drafter_on: bool, nax: bool) u32 {
    return if (resident and !tp_active and drafter_on and nax) burst_verify_rows_max else verify_rows_max;
}

/// Config-level residency matching `arch.init` and `hy4_drafter.burstArm`: true for non-streamed packs
/// (`!expert_streaming`) and fully resident streamed packs (`expert_resident`).
pub fn isResidentConfig(config: *const @import("../model.zig").ModelConfig) bool {
    return config.expert_resident or !config.expert_streaming;
}
/// Maximum concurrent request slots joined in one tick.
pub const max_concurrent_slots: usize = 16;
/// Image pixel bounds from the release's processor_config.json and attention/MLP chunk widths.
pub const vision_min_pixels: u32 = 4096;
pub const vision_max_pixels: u32 = 4194304;
pub const vision_attn_query_rows: u32 = 128;
pub const vision_mlp_rows: u32 = 2048;
/// Cap on a single `recalledPrepared` indexer score sheet (`[tile_rows, pooled_groups] f32`).
pub const index_score_sheet_bytes: u64 = 128 << 20;
/// Row tile granularity matching `wideScoresNax`'s 8-row grid tile.
pub const index_score_row_tile: u64 = 8;
/// Minimum query rows per score-sheet tile (`>= hy4_index.rows_max`).
pub const index_score_min_rows: u64 = 16;

/// Query rows per score-sheet tile in `hy4_forward.recalledPrepared` so `tile_rows * pooled_groups * 4 <= 128 MiB`.
pub fn indexScoreRowsPerTile(rows: u64, pooled_groups: u64) u64 {
    if (rows == 0 or pooled_groups == 0) return rows;
    const per_row = std.math.mul(u64, pooled_groups, 4) catch return @min(rows, index_score_min_rows);
    const max_rows = index_score_sheet_bytes / per_row;
    if (rows <= max_rows) return rows;
    const aligned = (max_rows / index_score_row_tile) * index_score_row_tile;
    return @min(rows, @max(index_score_min_rows, aligned));
}

/// Interior pooled-group counts `g < max_groups` where `recalledPrepared`'s row-tiled score sheet hits
/// local sawtooth peaks strictly below `max_groups` (mirroring `qwen4_qsa_select.qsaScorePeakBlocks`).
pub fn indexScorePeakGroups(rows: u64, max_groups: u64, buf: *[5]u64) []const u64 {
    if (rows <= index_score_min_rows or max_groups <= 1) return buf[0..0];
    const cap_cells = index_score_sheet_bytes / 4;
    const g_unsplit = cap_cells / rows;
    if (max_groups <= g_unsplit) return buf[0..0];
    var len: usize = 0;
    const push = struct {
        fn add(out: *[5]u64, n: *usize, g: u64, limit: u64) void {
            if (g == 0 or g >= limit) return;
            for (out[0..n.*]) |prev| if (prev == g) return;
            if (n.* < out.len) {
                out[n.*] = g;
                n.* += 1;
            }
        }
    }.add;

    // 1. Unsplit ceiling (`rows_per == rows`).
    push(buf, &len, g_unsplit, max_groups);

    // 2. First split plateau right endpoint (largest split `rows_per < rows`).
    const g_first_split = g_unsplit + 1;
    if (g_first_split < max_groups) {
        const k_hi = indexScoreRowsPerTile(rows, g_first_split);
        if (k_hi > 0 and k_hi < rows) push(buf, &len, cap_cells / k_hi, max_groups);
    }

    // 3. Multi-full-chunk plateau right endpoint (`rows_per <= rows / 2`).
    if (rows >= 2 * index_score_min_rows) {
        const half = rows / 2;
        const k_half = @max(index_score_min_rows, (half / index_score_row_tile) * index_score_row_tile);
        if (k_half < rows) push(buf, &len, cap_cells / k_half, max_groups);
    }

    // 4. Deepest sawtooth tooth strictly below `max_groups` (just before `max_groups`'s step-down).
    const k_max = indexScoreRowsPerTile(rows, max_groups);
    if (k_max < rows) {
        const k_prev = @min(rows, k_max + index_score_row_tile);
        if (k_prev > 0) push(buf, &len, cap_cells / k_prev, max_groups);
    }

    // 5. For non-power-of-2 `rows`, emit the exact highest-sheet interior plateau if it exceeds all pushed peaks
    //    (e.g. a power-of-2 `k` in `(k_max, rows)` hitting `cap_cells` exactly when `rows` does not divide `cap_cells`).
    var best_cells: u64 = indexScoreRowsPerTile(rows, max_groups) * max_groups;
    for (buf[0..len]) |pg| {
        best_cells = @max(best_cells, indexScoreRowsPerTile(rows, pg) * pg);
    }
    if (best_cells < cap_cells and k_max < rows) {
        var best_g: u64 = 0;
        var k: u64 = k_max + index_score_row_tile;
        while (k < rows) : (k += index_score_row_tile) {
            const g_k = cap_cells / k;
            if (g_k == 0 or g_k >= max_groups) continue;
            const cells_k = indexScoreRowsPerTile(rows, g_k) * g_k;
            if (cells_k > best_cells) {
                best_cells = cells_k;
                best_g = g_k;
                if (best_cells == cap_cells) break;
            }
        }
        if (best_g > 0) push(buf, &len, best_g, max_groups);
    }

    return buf[0..len];
}
/// Exclusive upper bound of `swiglu_limit` (largest whole f32 fitting in `c_int`).
pub const max_swiglu_limit: f32 = @floatFromInt(std.math.maxInt(c_int));

pub const LayerKind = enum(u1) { sliding, sparse };

pub const Rope = struct { theta: f64 = 0 };

pub const Indexer = struct {
    heads: u32 = 0,
    head_dim: u32 = 0,
    /// Tokens pooled into one group key.
    group: u32 = 0,
    /// Groups a query picks, its own group included.
    group_topk: u32 = 0,
};

pub const Engram = struct {
    n: u32 = 0,
    /// 0-based backbone layers the modules sit at.
    layers: [max_engram]u32 = @splat(0),
    /// The 1-based config ids the multipliers are drawn with.
    hash_ids: [max_engram]u32 = @splat(0),
    seed: u32 = 0,
    max_ngram: u32 = 0,
    heads: u32 = 0,
    head_dim: u32 = 0,
    vocab_size: u64 = 0,
    pad_id: u32 = 0,
    primes: [max_engram][max_engram_primes]u64 = @splat(@splat(0)),
    /// Table rows per module: the sum of its primes.
    rows: [max_engram]u64 = @splat(0),
    /// Matches live Hy4.1 `engram_fp8_embedding: false` (BF16 or `sym_i8_row` tables on SSD).
    fp8_embedding: bool = false,
    /// True when pack `config.json` stamps `"engram_tables": "sym_i8_row"` (`U8 [rows, head_dim + 2]`, 98 B/row).
    sym_i8_row: bool = false,
    encoding_declared: bool = false,

    pub fn checkEncoding(self: *const Engram, actual: @import("../engram_types.zig").Encoding) !void {
        if (!self.encoding_declared) return;
        const expected: @TypeOf(actual) = if (self.sym_i8_row) .sym_i8_row else .bf16;
        if (actual != expected) return error.Hy4EngramEncodingMismatch;
    }

    /// On-disk & RowCache bytes per Engram row (`98` for `sym_i8_row`, `192` for BF16 on Hy4.1).
    pub fn rowBytes(self: Engram) u32 {
        return if (self.sym_i8_row) self.head_dim +| 2 else self.head_dim *| 2;
    }

    pub fn primeCount(self: Engram) u32 {
        return (self.max_ngram -| 1) *| self.heads;
    }

    pub fn totalRows(self: Engram) u64 {
        var t: u64 = 0;
        for (self.rows[0..self.n]) |r| t +|= r;
        return t;
    }

    pub fn toGeometry(self: Engram, compressed_vocab: u32) engram_store.Geometry {
        comptime std.debug.assert(max_engram <= engram_store.max_modules);
        var geo: engram_store.Geometry = .{
            .n = self.n,
            .seed = self.seed,
            .max_ngram = self.max_ngram,
            .vocab_size = self.vocab_size,
            .heads = self.heads,
            .head_dim = self.head_dim,
            .pad_id = self.pad_id,
            .compressed_vocab = compressed_vocab,
        };
        for (0..self.n) |i| {
            geo.layers[i] = self.layers[i];
            geo.hash_ids[i] = self.hash_ids[i];
            geo.rows[i] = self.rows[i];
        }
        return geo;
    }

    pub fn explicitPrimes(self: Engram) [engram_store.max_modules][engram_store.MAX_COLS]u64 {
        comptime {
            std.debug.assert(max_engram <= engram_store.max_modules);
            std.debug.assert(max_engram_primes <= engram_store.MAX_COLS);
        }
        var out: [engram_store.max_modules][engram_store.MAX_COLS]u64 = @splat(@splat(0));
        const n_primes = @min(self.primeCount(), max_engram_primes);
        for (0..self.n) |i| {
            for (0..n_primes) |c| out[i][c] = self.primes[i][c];
        }
        return out;
    }
};

/// Matches `engram_store.RowCache.WAYS`.
pub const engram_cache_ways: u64 = engram_store.RowCache.WAYS;
/// Minimum manual `--engram-cache-rows` / `engram_cache_rows` tier (256K rows/table).
pub const engram_cache_rows_min: u64 = 256 << 10;
/// Auto reserves ~0.84 GiB across the four release BF16 tables on >=48 GiB hosts (TP1).
pub const engram_cache_rows_auto: u64 = 1 << 20;
/// TP2+ auto tier on >=128 GiB hosts/budgets (~1.66 GiB sym_i8_row / ~3.13 GiB BF16 across 4 tables).
pub const engram_cache_rows_tp_mid: u64 = 4 << 20;
/// TP2+ auto tier on >=192 GiB hosts/budgets (~3.33 GiB sym_i8_row / ~6.27 GiB BF16 across 4 tables).
pub const engram_cache_rows_tp_large: u64 = 8 << 20;
pub const engram_cache_rows_max: u64 = 8 << 20;

pub fn engramCacheRowsCapForTpWithEnv(ram_bytes: u64, tp_size: u32, env: engram_store.EnvOverrides) u64 {
    if (env.cache_rows) |forced| return forced;
    if (ram_bytes != 0 and ram_bytes < 48 << 30) return 0;
    if (tp_size >= 2) {
        if (ram_bytes >= 192 << 30) return engram_cache_rows_tp_large;
        if (ram_bytes >= 128 << 30) return engram_cache_rows_tp_mid;
    }
    return engram_cache_rows_auto;
}

pub fn engramCacheRowsCapWithEnv(ram_bytes: u64, env: engram_store.EnvOverrides) u64 {
    return engramCacheRowsCapForTpWithEnv(ram_bytes, 1, env);
}

pub fn engramCacheRowsCap(ram_bytes: u64) u64 {
    return engramCacheRowsCapWithEnv(ram_bytes, engram_store.envOverrides());
}

/// Host bytes held by `e`'s BF16 `RowCache`s (`w_row = 2 * head_dim`, `sdim = 0`) at `ram_bytes`.
pub fn engramCacheBytesForRam(e: Engram, ram_bytes: u64) u64 {
    return engramCacheBytesWithCap(e, engramCacheRowsCap(ram_bytes));
}

/// Host bytes held by `e`'s `RowCache`s (`w_row = e.rowBytes()`, `sdim = 0`) when capped at `cap_rows` per table.
pub fn engramCacheBytesWithCap(e: Engram, cap_rows: u64) u64 {
    if (cap_rows == 0 or e.n == 0 or e.head_dim == 0) return 0;
    const wl: u32 = e.rowBytes();
    var total: u64 = 0;
    for (e.rows[0..e.n]) |rows| {
        total +|= engram_store.RowCache.bytesFor(@min(cap_rows, rows), wl, 0);
    }
    return total;
}

pub const MtpFusion = enum(u8) { slot0, fuse012 };

pub const Dfly = struct {
    layers: u32 = 0,
    targets: [max_dfly_targets]u32 = @splat(0),
    n_targets: u32 = 0,
    mask_id: u32 = 0,
    /// Tokens drafted per round (`dfly_block_size - 1`, 7 on Hy4.1-flash).
    draft: u32 = 0,
    /// Total verify block size (`draft + 1`, 8 on Hy4.1-flash).
    block_size: u32 = 8,
    /// DFly2.1: sample draft tokens starting directly at the anchor row (`query_width = draft`, `slot_offset = 0`).
    sample_from_anchor: bool = true,
    /// DFly2.1 MTP fusion mode (`fuse012` injects `gate`/`gate1`/`gate2` into rows 0, 1, 2).
    mtp_fusion: MtpFusion = .fuse012,
    use_mtp_fuse012: bool = true,
    /// Strictly causal self-attention within the draft block.
    attn_causal: bool = true,
    /// Apply `post_proj_norm` RMSNorm after `o_proj` before residual add.
    attn_post_proj_norm: bool = true,
    enable_confidence_head: bool = true,
    /// Confidence head consumes `[H_draft || lc_low]` (`3072 + rank = 3200`).
    confidence_head_with_lc: bool = true,
    enable_logit_correction: bool = true,
    logit_correction_rank: u32 = 128,
    logit_correction_intermediate_size: u32 = 3072,
    logit_correction_num_slots: u32 = 7,
    enable_lm_head_fp32: bool = false,
    has_own_lm_head: bool = false,
    enable_ihc: bool = false,
    enable_hidden_correction: bool = false,
    intermediate_size: u32 = 9216,
    rms_norm_eps: f32 = 1e-5,
    target_index_topk: u32 = 2048,

    /// Draft forward row count: `draft` when `sample_from_anchor = true` (7 on Hy4.1), else `draft + 1`.
    pub fn queryWidth(self: Dfly) u32 {
        return if (self.sample_from_anchor) self.draft else self.draft + 1;
    }

    /// Draft logit slot offset: `0` when `sample_from_anchor = true`, else `1`.
    pub fn slotOffset(self: Dfly) u32 {
        return if (self.sample_from_anchor) 0 else 1;
    }

    /// Target verify block width: `draft + 1` (8 on Hy4.1).
    pub fn verifyWidth(self: Dfly) u32 {
        return self.draft + 1;
    }
};

pub const Vision = struct {
    layers: u32 = 0,
    hidden: u32 = 0,
    heads: u32 = 0,
    inter: u32 = 0,
    patch: u32 = 0,
    merge: u32 = 0,
    out_hidden: u32 = 0,
};

pub const Config = struct {
    /// Load default: RAM-tiered SSD budget and 65,536 completion cap (release default).
    pub fn serveDefaults(comptime D: type) D {
        return .{ .ram_budget = true, .max_tokens = 65_536 };
    }

    vocab: u32 = 0,
    dim: u32 = 0,
    layers: u32 = 0,
    kinds: [max_layers]LayerKind = @splat(.sliding),
    /// Layers below it run the dense FFN; the rest the MoE.
    dense_layers: u32 = 0,
    dense_inter: u32 = 0,
    sparse_heads: u32 = 0,
    sliding_heads: u32 = 0,
    q_lora: u32 = 0,
    kv_lora: u32 = 0,
    nope_dim: u32 = 0,
    rope_dim: u32 = 0,
    v_dim: u32 = 0,
    window: u32 = 0,
    eps: f32 = 0,
    max_pos: u32 = 0,
    sparse_rope: Rope = .{},
    sliding_rope: Rope = .{},
    indexer: Indexer = .{},
    experts: u32 = 0,
    top_k: u32 = 0,
    moe_inter: u32 = 0,
    route_scale: f32 = 0,
    swiglu_limit: f32 = 0,
    hc_mult: u32 = 0,
    hc_eps: f32 = 0,
    hc_magnitude: f32 = 0,
    engram: Engram = .{},
    dfly: Dfly = .{},
    vision: ?Vision = null,
    bos: u32 = 0,
    eos: u32 = 0,
    pad: u32 = 0,
    image_id: u32 = 0,
    image_start_id: u32 = 0,
    image_end_id: u32 = 0,
    image_newline_id: u32 = 0,
    /// True when `config.json` stamps an `expert_quant` block (validated as STQ in `arch.parseConfig`).
    has_expert_quant: bool = false,
    /// True when `config.json` carries a non-null `quantization` or `quantization_config` block.
    unsupported_quant_config: bool = false,
    /// Set by `arch.parseDir` when a sharded index exists on disk and cleared by `arch.adoptLayout`
    /// once `model_parse` resolves it to a supported Hy4.1 layout matching `has_expert_quant`.
    index_unresolved: bool = false,

    pub fn qkDim(self: Config) u32 {
        return self.nope_dim + self.rope_dim;
    }

    pub fn heads(self: Config, layer: usize) u32 {
        return if (self.kinds[layer] == .sparse) self.sparse_heads else self.sliding_heads;
    }

    pub fn sparseCount(self: Config) u32 {
        var n: u32 = 0;
        for (self.kinds[0..self.layers]) |k| n += @intFromBool(k == .sparse);
        return n;
    }
};

pub const Error = error{UnsupportedHy4Config};

pub fn parse(text: std.json.ObjectMap, root: std.json.ObjectMap) Error!Config {
    var c: Config = .{};
    c.vocab = try uint(u32, text, "vocab_size");
    c.dim = try uint(u32, text, "hidden_size");
    c.layers = try uint(u32, text, "num_hidden_layers");
    if (c.vocab == 0 or c.dim == 0 or c.layers == 0 or c.layers > max_layers) return refuse("vocab {d}, dim {d}, layers {d}", .{ c.vocab, c.dim, c.layers });
    c.eps = @floatCast(try num(text, "rms_norm_eps"));
    if (!std.math.isFinite(c.eps) or !(c.eps > 0)) return refuse("rms_norm_eps {d}", .{c.eps});
    c.max_pos = try uint(u32, text, "max_position_embeddings");
    if (c.max_pos == 0) return refuse("max_position_embeddings is 0", .{});
    c.bos = try uint(u32, text, "bos_token_id");
    c.eos = try uint(u32, text, "eos_token_id");
    c.pad = try uint(u32, text, "pad_token_id");
    if (c.bos >= c.vocab or c.eos >= c.vocab or c.pad >= c.vocab)
        return refuse("special token id out of vocab (bos {d}, eos {d}, pad {d}, vocab {d})", .{ c.bos, c.eos, c.pad, c.vocab });
    if (!std.mem.eql(u8, try str(text, "hidden_act"), "silu")) return refuse("hidden_act is not silu", .{});
    if (try flag(text, "attention_bias")) return refuse("attention_bias is on", .{});
    if (try flag(text, "tie_word_embeddings")) return refuse("tie_word_embeddings is on", .{});
    inline for (.{ "use_mla", "gated_mla", "learnable_sink", "sandwich_norm", "qk_norm", "enable_ihc", "enable_lm_head_fp32", "use_dsa", "use_compressed_indexer", "moe_router_use_sigmoid", "moe_router_enable_expert_bias", "norm_topk_prob", "compressed_indexer_skip_fine_select" }) |key|
        if (!try flag(text, key)) return refuse(key ++ " is not on", .{});
    if (!std.mem.eql(u8, try str(text, "gating_type"), "elementwise")) return refuse("gating_type is not elementwise", .{});
    if ((try uint(u32, text, "num_nextn_predict_layers")) != 0) return refuse("num_nextn_predict_layers is not 0 (the release drafts with DFly2.1)", .{});

    // Layer kinds: `layer_types` must agree with `swa_pattern`.
    const types = try list(text, "layer_types");
    const pattern = try list(text, "swa_pattern");
    const indexers = try list(text, "indexer_types");
    if (types.len != c.layers or pattern.len != c.layers or indexers.len != c.layers) return refuse("layer_types, swa_pattern and indexer_types do not name {d} layers", .{c.layers});
    for (types, pattern, indexers, 0..) |t, p, ix, l| {
        if (t != .string) return refuse("layer_types[{d}] is not a string", .{l});
        c.kinds[l] = if (std.mem.eql(u8, t.string, "sliding_attention"))
            .sliding
        else if (isSparseSpelling(t.string))
            .sparse
        else
            return refuse("layer_types[{d}] is {s}", .{ l, t.string });
        if (p != .integer or p.integer != @intFromBool(c.kinds[l] == .sliding)) return refuse("swa_pattern[{d}] disagrees with layer_types", .{l});
        if (ix != .string or !std.mem.eql(u8, ix.string, "full")) return refuse("indexer_types[{d}] is not full", .{l});
    }

    // FFN: the first `first_k_dense_replace` layers are dense, the rest MoE.
    c.dense_layers = try uint(u32, text, "first_k_dense_replace");
    if (c.dense_layers > c.layers) return refuse("first_k_dense_replace {d} > num_hidden_layers {d}", .{ c.dense_layers, c.layers });
    c.dense_inter = try uint(u32, text, "intermediate_size");
    const mlp = try list(text, "mlp_layer_types");
    if (mlp.len != c.layers) return refuse("mlp_layer_types does not name {d} layers", .{c.layers});
    for (mlp, 0..) |m, l| {
        const want: []const u8 = if (l < c.dense_layers) "dense" else "sparse";
        if (m != .string or !std.mem.eql(u8, m.string, want)) return refuse("mlp_layer_types[{d}] is not {s}", .{ l, want });
    }

    // MLA, both kinds: sliding layers match sparse head geometry with more heads.
    c.sparse_heads = try uint(u32, text, "num_attention_heads");
    if ((try uint(u32, text, "num_key_value_heads")) != c.sparse_heads) return refuse("num_key_value_heads is not num_attention_heads", .{});
    c.sliding_heads = try uint(u32, text, "swa_num_attention_heads");
    c.q_lora = try uint(u32, text, "q_lora_rank");
    c.kv_lora = try uint(u32, text, "kv_lora_rank");
    c.nope_dim = try uint(u32, text, "qk_nope_head_dim");
    c.rope_dim = try uint(u32, text, "qk_rope_head_dim");
    c.v_dim = try uint(u32, text, "v_head_dim");
    const qk_dim = std.math.add(u32, c.nope_dim, c.rope_dim) catch return refuse("qk_nope_head_dim + qk_rope_head_dim overflows u32", .{});
    if ((try uint(u32, text, "qk_head_dim")) != qk_dim) return refuse("qk_head_dim is not nope + rope", .{});
    inline for (.{ .{ "swa_qk_nope_head_dim", "nope_dim" }, .{ "swa_qk_rope_head_dim", "rope_dim" }, .{ "swa_v_head_dim", "v_dim" } }) |kv|
        if ((try uint(u32, text, kv[0])) != @field(c, kv[1])) return refuse(kv[0] ++ " differs from the sparse layers'", .{});
    if ((try uint(u32, text, "swa_qk_head_dim")) != qk_dim) return refuse("swa_qk_head_dim is not nope + rope", .{});
    c.window = try uint(u32, text, "sliding_window");
    if (c.sparse_heads == 0 or c.sliding_heads == 0 or c.q_lora == 0 or c.v_dim == 0 or c.rope_dim == 0 or c.rope_dim % 2 != 0 or c.kv_lora == 0 or c.kv_lora % 16 != 0 or c.window == 0 or c.dim % 32 != 0)
        return refuse("attention geometry (heads {d}/{d}, rope {d}, latent {d}, window {d})", .{ c.sparse_heads, c.sliding_heads, c.rope_dim, c.kv_lora, c.window });
    const ws = try list(text, "window_size");
    if (ws.len != 2 or ws[0] != .integer or ws[0].integer != c.window - 1 or ws[1] != .integer or ws[1].integer != 0) return refuse("window_size is not [sliding_window - 1, 0]", .{});
    const rope = try obj(text, "rope_parameters");
    c.sliding_rope = try parseRope(rope, "sliding_attention");
    c.sparse_rope = try parseRope(rope, "deepseek_sparse_attention");

    // Compressed indexer: gated group pooling, no fine stage.
    c.indexer = .{
        .heads = try uint(u32, text, "compressed_indexer_num_attention_heads"),
        .head_dim = try uint(u32, text, "compressed_indexer_head_dim"),
        .group = try uint(u32, text, "compressed_indexer_compress_ratio"),
        .group_topk = try uint(u32, text, "compressed_indexer_group_topk"),
    };
    if (!std.mem.eql(u8, try str(text, "compressed_indexer_key_pooling"), "gated")) return refuse("compressed_indexer_key_pooling is not gated", .{});
    const cand_topk = std.math.mul(u32, c.indexer.group, c.indexer.group_topk) catch return refuse("indexer group x group_topk overflows c_int", .{});
    if (c.indexer.group > std.math.maxInt(c_int) or c.indexer.group_topk > std.math.maxInt(c_int) or cand_topk > std.math.maxInt(c_int))
        return refuse("indexer group x group_topk exceeds c_int", .{});
    if ((try uint(u32, text, "compressed_indexer_candidate_topk")) != cand_topk) return refuse("compressed_indexer_candidate_topk is not group x group_topk", .{});
    if (c.indexer.heads == 0 or c.indexer.heads > std.math.maxInt(c_int) or c.indexer.head_dim < c.rope_dim or c.indexer.head_dim > std.math.maxInt(c_int) or c.indexer.group == 0 or c.indexer.group_topk == 0) return refuse("indexer geometry", .{});

    // MoE: sigmoid scores, bias picks only, one group, latent experts.
    c.experts = try uint(u32, text, "n_routed_experts");
    c.top_k = try uint(u32, text, "num_experts_per_tok");
    c.moe_inter = try uint(u32, text, "moe_intermediate_size");
    c.route_scale = @floatCast(try num(text, "routed_scaling_factor"));
    c.swiglu_limit = @floatCast(try num(text, "swiglu_limit"));
    if ((try uint(u32, text, "routed_expert_hidden_size")) != c.moe_inter) return refuse("routed_expert_hidden_size is not moe_intermediate_size", .{});
    if ((try uint(u32, text, "n_shared_experts")) != 1) return refuse("n_shared_experts is not 1", .{});
    if ((try uint(u32, text, "n_group")) != 1 or (try uint(u32, text, "topk_group")) != 1) return refuse("n_group and topk_group are not 1", .{});
    if (c.experts == 0 or c.experts > 1024 or c.top_k == 0 or c.top_k > c.experts or c.moe_inter == 0 or !std.math.isFinite(c.route_scale) or !std.math.isFinite(c.swiglu_limit) or !(c.swiglu_limit > 0) or c.swiglu_limit != @trunc(c.swiglu_limit) or !(c.swiglu_limit < max_swiglu_limit))
        return refuse("MoE geometry (experts {d}, top-k {d}, swiglu_limit {d})", .{ c.experts, c.top_k, c.swiglu_limit });

    // iHC: 4-stream hyper-connections with no comb.
    c.hc_mult = try uint(u32, text, "hc_mult");
    c.hc_eps = @floatCast(try num(text, "hc_eps"));
    c.hc_magnitude = @floatCast(try num(text, "hc_magnitude"));
    if (c.hc_mult == 0 or c.hc_mult > 8 or !std.math.isFinite(c.hc_eps) or !(c.hc_eps > 0) or !std.math.isFinite(c.hc_magnitude) or !(c.hc_magnitude > 0)) return refuse("hc_mult {d}", .{c.hc_mult});

    c.engram = try parseEngram(text, c);
    if (root.get("engram_tables")) |et_v| {
        c.engram.encoding_declared = true;
        if (et_v != .string) return refuse("engram_tables is not a string", .{});
        if (std.mem.eql(u8, et_v.string, "sym_i8_row")) {
            c.engram.sym_i8_row = true;
        } else if (!std.mem.eql(u8, et_v.string, "bf16")) {
            return refuse("engram_tables '{s}' is unsupported", .{et_v.string});
        }
    }
    c.dfly = try parseDfly(root, c);
    c.vision = try parseVision(root, c);
    c.image_id = try uint(u32, root, "image_token_id");
    c.image_start_id = try uint(u32, root, "image_start_token_id");
    c.image_end_id = try uint(u32, root, "image_end_token_id");
    c.image_newline_id = try uint(u32, root, "image_newline_token_id");
    if (c.image_id >= c.vocab or c.image_start_id >= c.vocab or c.image_end_id >= c.vocab or c.image_newline_id >= c.vocab)
        return refuse("image token id out of vocab (vocab {d})", .{c.vocab});
    return c;
}

fn unwrapConfigPtr(c: anytype) @TypeOf(if (@typeInfo(@TypeOf(c)) == .pointer and @typeInfo(@typeInfo(@TypeOf(c)).pointer.child) == .pointer) c.* else c) {
    return if (@typeInfo(@TypeOf(c)) == .pointer and @typeInfo(@typeInfo(@TypeOf(c)).pointer.child) == .pointer) c.* else c;
}

pub fn of(c: anytype) ?Config {
    return if (unwrapConfigPtr(c).ownConfig(Config)) |p| p.* else null;
}

pub fn ofPtr(c: anytype) ?*const Config {
    return unwrapConfigPtr(c).ownConfig(Config);
}

pub fn ofMut(c: anytype) ?*Config {
    return unwrapConfigPtr(c).ownConfigMut(Config);
}

pub fn set(c: anytype, v: ?Config) void {
    const p = unwrapConfigPtr(c);
    if (v) |val| p.setOwnConfig(val) else p.clearOwnConfig();
}

/// Populates the shared `ModelConfig` from parsed Hy4.1 geometry (`own_cfg` stores `Config`).
pub fn parseFamily(config: anytype, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    const c = try parse(cfg_obj, root);
    config.model_type = "hy_v4_flash";
    config.weight_prefix = "";
    config.text_prompt_bos = config.bos_token_id;
    config.hidden_act = .silu;
    config.first_k_dense_replace = c.dense_layers;
    config.num_experts = c.experts;
    config.num_experts_per_tok = c.top_k;
    config.moe_intermediate_size = c.moe_inter;
    config.expert_hidden = c.moe_inter;
    config.expert_layout = .bf16_fused;
    config.expert_key_prefix = "model.layers.";
    config.expert_union_within_cache = true;
    config.has_vision = c.vision != null;
    if (c.vision) |v| {
        config.qv_depth = v.layers;
        config.qv_hidden = v.hidden;
        config.qv_heads = v.heads;
        config.qv_head_dim = v.hidden / v.heads;
        config.qv_intermediate = v.inter;
        config.qv_out_hidden = c.dim;
        config.qv_patch = v.patch;
        config.qv_merge = v.merge;
        config.qv_temporal_patch = 1;
    }
    set(config, c);
    if (config.vision_start_token_id == 0) config.vision_start_token_id = c.image_start_id;
    if (config.vision_end_token_id == 0) config.vision_end_token_id = c.image_end_id;
    config.serve_defaults = Config.serveDefaults(@TypeOf(config.serve_defaults));
}

fn isSparseSpelling(s: []const u8) bool {
    for ([_][]const u8{ "deepseek_sparse_attention", "sparse_attention", "indexed_attention" }) |n| if (std.mem.eql(u8, s, n)) return true;
    return false;
}

fn parseRope(rope: std.json.ObjectMap, kind: []const u8) Error!Rope {
    const r = try obj(rope, kind);
    if (!std.mem.eql(u8, try str(r, "rope_type"), "default")) return refuse("rope_parameters.{s}.rope_type is not default", .{kind});
    // The fused projection and index kernels specialize the release's interleaving.
    if (field(r, "mrope_interleaved") != null and !try reqBool(r, "mrope_interleaved")) return refuse("rope_parameters.{s}.mrope_interleaved", .{kind});
    if (field(r, "mrope_section") != null) {
        const sections = try list(r, "mrope_section");
        if (sections.len != 3) return refuse("rope_parameters.{s}.mrope_section", .{kind});
        for (sections, [_]i64{ 12, 10, 10 }) |v, want| {
            if (v != .integer or v.integer != want) return refuse("rope_parameters.{s}.mrope_section", .{kind});
        }
    }
    const theta = try num(r, "rope_theta");
    const theta_f32: f32 = @floatCast(theta);
    if (!std.math.isFinite(theta) or !(theta > 0) or !std.math.isFinite(theta_f32) or !(theta_f32 > 0))
        return refuse("rope_parameters.{s}.rope_theta", .{kind});
    return .{ .theta = theta };
}

fn parseEngram(text: std.json.ObjectMap, c: Config) Error!Engram {
    var e: Engram = .{};
    if (field(text, "engram_fp8_embedding")) |fp8| {
        if (fp8 != .bool or fp8.bool) return refuse("engram_fp8_embedding must be false (BF16 tables on SSD)", .{});
        e.fp8_embedding = false;
    }
    const ids = try list(text, "engram_layer_ids");
    if (ids.len == 0 or ids.len > max_engram) return refuse("{d} Engram modules", .{ids.len});
    e.n = @intCast(ids.len);
    e.max_ngram = try uint(u32, text, "engram_max_ngram_size");
    e.heads = try uint(u32, text, "engram_n_head_per_ngram");
    const per_ngram = try uint(u32, text, "engram_n_embed_per_ngram");
    e.seed = try uint(u32, text, "engram_seed");
    e.pad_id = try uint(u32, text, "engram_pad_id");
    if (e.pad_id >= c.vocab) return refuse("engram_pad_id {d} >= vocab_size {d}", .{ e.pad_id, c.vocab });
    if (e.max_ngram < 2 or e.heads == 0 or per_ngram == 0 or per_ngram % e.heads != 0) return refuse("Engram geometry (n-gram {d}, heads {d})", .{ e.max_ngram, e.heads });
    const n_primes = std.math.mul(u32, e.max_ngram - 1, e.heads) catch return refuse("Engram prime count overflows u32", .{});
    if (n_primes > max_engram_primes) return refuse("Engram geometry (n-gram {d}, heads {d})", .{ e.max_ngram, e.heads });
    e.head_dim = per_ngram / e.heads;
    if (e.head_dim == 0 or e.head_dim > std.math.maxInt(c_int) / 2) return refuse("Engram head_dim {d} out of range", .{e.head_dim});
    const vocab = try list(text, "engram_vocab_size");
    if (vocab.len != e.max_ngram - 1) return refuse("engram_vocab_size does not name {d} orders", .{e.max_ngram - 1});
    for (vocab) |v| {
        if (v != .integer or v.integer <= 0) return refuse("engram_vocab_size is not positive", .{});
        if (e.vocab_size != 0 and v.integer != e.vocab_size) return refuse("engram_vocab_size differs between orders", .{});
        e.vocab_size = @intCast(v.integer);
    }
    const sizes = try obj(text, "engram_layer_head_vocab_sizes");
    var total_rows: u64 = 0;
    for (ids, 0..) |v, i| {
        if (v != .integer or v.integer < 1 or v.integer > c.layers) return refuse("engram_layer_ids[{d}] is not a 1-based backbone layer", .{i});
        e.hash_ids[i] = @intCast(v.integer);
        e.layers[i] = e.hash_ids[i] - 1;
        if (i > 0 and e.hash_ids[i] <= e.hash_ids[i - 1]) return refuse("engram_layer_ids are not ascending", .{});
        const seed_off = std.math.mul(u32, 10007, e.hash_ids[i]) catch return refuse("engram_seed + 10007 * hash_id overflows u32", .{});
        _ = std.math.add(u32, e.seed, seed_off) catch return refuse("engram_seed + 10007 * hash_id overflows u32", .{});
        var key_buf: [8]u8 = undefined;
        const key = std.fmt.bufPrint(&key_buf, "{d}", .{e.hash_ids[i]}) catch unreachable;
        const orders = try list(sizes, key);
        if (orders.len != e.max_ngram - 1) return refuse("engram_layer_head_vocab_sizes.{s} does not name {d} orders", .{ key, e.max_ngram - 1 });
        var at: usize = 0;
        for (orders) |o| {
            if (o != .array or o.array.items.len != e.heads) return refuse("engram_layer_head_vocab_sizes.{s} does not hold {d} primes an order", .{ key, e.heads });
            for (o.array.items) |p| {
                if (p != .integer or p.integer < 2) return refuse("engram_layer_head_vocab_sizes.{s} holds a prime < 2", .{key});
                const prime: u64 = @intCast(p.integer);
                e.primes[i][at] = prime;
                e.rows[i] = std.math.add(u64, e.rows[i], prime) catch return refuse("engram_layer_head_vocab_sizes.{s} overflows u64", .{key});
                if (e.rows[i] > std.math.maxInt(u32)) return refuse("engram_layer_head_vocab_sizes.{s} exceeds u32 row limit", .{key});
                at += 1;
            }
        }
        total_rows = std.math.add(u64, total_rows, e.rows[i]) catch return refuse("engram_layer_head_vocab_sizes total rows overflow u64", .{});
    }
    const max_row_bytes: u64 = @max(@as(u64, e.head_dim) * 2, @as(u64, e.head_dim) + 2);
    _ = std.math.mul(u64, total_rows, max_row_bytes) catch return refuse("Engram total table bytes overflow u64", .{});
    return e;
}

fn parseDfly(root: std.json.ObjectMap, c: Config) Error!Dfly {
    var d: Dfly = .{};
    d.layers = try uint(u32, root, "dfly_num_hidden_layers");
    d.mask_id = try uint(u32, root, "dfly_mask_token_id");
    const kv = try list(root, "dfly_target_kv_layers");
    const index = try list(root, "dfly_target_index_layer");
    if (kv.len == 0 or kv.len > max_dfly_targets or index.len != kv.len) return refuse("{d} DFly target layers", .{kv.len});
    for (kv, index, 0..) |k, ix, i| {
        if (k != .integer or k.integer < 0 or k.integer >= c.layers or c.kinds[@intCast(k.integer)] != .sparse) return refuse("dfly_target_kv_layers[{d}] is not a sparse backbone layer", .{i});
        if (ix != .integer or ix.integer != k.integer) return refuse("dfly_target_index_layer[{d}] differs from its KV layer", .{i});
        d.targets[i] = @intCast(k.integer);
    }
    d.n_targets = @intCast(kv.len);
    if (d.n_targets != d.layers) return refuse("dfly_target_kv_layers len {d} != dfly_num_hidden_layers {d}", .{ d.n_targets, d.layers });
    d.block_size = try uint(u32, root, "dfly_block_size");
    if (d.block_size < 2 or d.block_size > verify_rows_max) return refuse("dfly_block_size {d} out of [2, {d}]", .{ d.block_size, verify_rows_max });
    d.draft = d.block_size - 1;
    if (d.layers == 0 or d.draft == 0 or d.mask_id >= c.vocab) return refuse("DFly geometry (layers {d}, draft {d})", .{ d.layers, d.draft });
    if (d.draft > @import("../drafter_rows.zig").max_drafts) return refuse("dfly drafts {d} past the {d} a round drafts", .{ d.draft, @import("../drafter_rows.zig").max_drafts });

    d.sample_from_anchor = try reqBool(root, "dfly_sample_from_anchor");
    if (!d.sample_from_anchor) return refuse("dfly_sample_from_anchor must be true for DFly2.1", .{});
    const fusion = try str(root, "dfly_mtp_fusion");
    if (std.mem.eql(u8, fusion, "fuse012")) {
        d.mtp_fusion = .fuse012;
    } else if (std.mem.eql(u8, fusion, "slot0")) {
        d.mtp_fusion = .slot0;
    } else return refuse("dfly_mtp_fusion {s} is unsupported", .{fusion});
    if (d.mtp_fusion != .fuse012) return refuse("dfly_mtp_fusion must be fuse012 for DFly2.1", .{});
    d.use_mtp_fuse012 = try reqBool(root, "dfly_use_mtp_fuse012");
    if (d.use_mtp_fuse012 != (d.mtp_fusion == .fuse012)) return refuse("dfly_use_mtp_fuse012 disagrees with dfly_mtp_fusion", .{});
    d.attn_causal = try reqBool(root, "dfly_attn_causal");
    if (!d.attn_causal) return refuse("dfly_attn_causal must be true for DFly2.1", .{});
    d.attn_post_proj_norm = try reqBool(root, "dfly_attn_post_proj_norm");
    if (!d.attn_post_proj_norm) return refuse("dfly_attn_post_proj_norm must be true for DFly2.1", .{});
    d.enable_confidence_head = try reqBool(root, "dfly_enable_confidence_head");
    if (!d.enable_confidence_head) return refuse("dfly_enable_confidence_head must be true for DFly2.1", .{});
    d.confidence_head_with_lc = try reqBool(root, "dfly_confidence_head_with_lc");
    if (!d.confidence_head_with_lc) return refuse("dfly_confidence_head_with_lc must be true for DFly2.1", .{});
    d.enable_logit_correction = try reqBool(root, "dfly_enable_logit_correction");
    if (!d.enable_logit_correction) return refuse("dfly_enable_logit_correction must be true for DFly2.1", .{});
    d.logit_correction_rank = try uint(u32, root, "dfly_logit_correction_rank");
    d.logit_correction_intermediate_size = try uint(u32, root, "dfly_logit_correction_intermediate_size");
    d.logit_correction_num_slots = try uint(u32, root, "dfly_logit_correction_num_slots");
    if (d.logit_correction_rank == 0 or d.logit_correction_intermediate_size == 0) return refuse("DFly2.1 logit_correction dims must be positive", .{});
    if (d.logit_correction_num_slots != d.draft) return refuse("dfly_logit_correction_num_slots {d} != draft {d}", .{ d.logit_correction_num_slots, d.draft });
    d.enable_lm_head_fp32 = try reqBool(root, "dfly_enable_lm_head_fp32");
    if (d.enable_lm_head_fp32) return refuse("dfly_enable_lm_head_fp32 must be false for DFly2.1", .{});
    d.has_own_lm_head = try reqBool(root, "dfly_has_own_lm_head");
    if (d.has_own_lm_head) return refuse("dfly_has_own_lm_head must be false for DFly2.1", .{});
    d.enable_ihc = try reqBool(root, "dfly_enable_ihc");
    if (d.enable_ihc) return refuse("dfly_enable_ihc must be false for DFly2.1", .{});
    d.enable_hidden_correction = try reqBool(root, "dfly_enable_hidden_correction");
    if (d.enable_hidden_correction) return refuse("dfly_enable_hidden_correction must be false for DFly2.1", .{});
    if (!std.mem.eql(u8, try str(root, "dfly_mlp_type"), "dense")) return refuse("dfly_mlp_type must be dense", .{});
    d.intermediate_size = try uint(u32, root, "dfly_intermediate_size");
    if (d.intermediate_size == 0) return refuse("dfly_intermediate_size is 0", .{});
    d.rms_norm_eps = @floatCast(try num(root, "dfly_rms_norm_eps"));
    if (!std.math.isFinite(d.rms_norm_eps) or !(d.rms_norm_eps > 0)) return refuse("dfly_rms_norm_eps {d}", .{d.rms_norm_eps});
    d.target_index_topk = try uint(u32, root, "dfly_target_index_topk");
    if (d.target_index_topk == 0) return refuse("dfly_target_index_topk is 0", .{});
    return d;
}

fn parseVision(root: std.json.ObjectMap, c: Config) Error!?Vision {
    const vc = field(root, "vision_config") orelse return null;
    if (vc != .object) return refuse("vision_config is not an object", .{});
    const v = vc.object;
    const out: Vision = .{
        .layers = try uint(u32, v, "num_hidden_layers"),
        .hidden = try uint(u32, v, "hidden_size"),
        .heads = try uint(u32, v, "num_attention_heads"),
        .inter = try uint(u32, v, "intermediate_size"),
        .patch = try uint(u32, v, "patch_size"),
        .merge = try uint(u32, v, "spatial_merge_size"),
        .out_hidden = try uint(u32, v, "out_hidden_size"),
    };
    if (out.out_hidden != c.dim) return refuse("vision_config.out_hidden_size is not hidden_size", .{});
    if ((try uint(u32, v, "temporal_patch_size")) != 1) return refuse("vision_config.temporal_patch_size is not 1", .{});
    if (out.layers == 0 or out.hidden == 0 or out.heads == 0 or out.inter == 0 or out.patch == 0 or out.hidden % out.heads != 0 or out.merge == 0) return refuse("vision geometry", .{});
    return out;
}

fn refuse(comptime fmt: []const u8, args: anytype) Error {
    if (!@import("builtin").is_test) log.err("hy_v4_flash: " ++ fmt ++ "\n", args);
    return error.UnsupportedHy4Config;
}

fn field(o: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    const v = o.get(key) orelse return null;
    return if (v == .null) null else v;
}

fn flag(o: std.json.ObjectMap, key: []const u8) Error!bool {
    const v = o.get(key) orelse return false;
    if (v != .bool) return refuse("{s} is not a bool", .{key});
    return v.bool;
}

fn reqBool(o: std.json.ObjectMap, key: []const u8) Error!bool {
    const v = field(o, key) orelse return refuse("missing {s}", .{key});
    if (v != .bool) return refuse("{s} is not a bool", .{key});
    return v.bool;
}

fn uint(comptime T: type, o: std.json.ObjectMap, key: []const u8) Error!T {
    const v = field(o, key) orelse return refuse("missing {s}", .{key});
    if (v != .integer) return refuse("{s} is not an integer", .{key});
    return std.math.cast(T, v.integer) orelse refuse("{s} is out of range", .{key});
}

fn num(o: std.json.ObjectMap, key: []const u8) Error!f64 {
    const v = field(o, key) orelse return refuse("missing {s}", .{key});
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => refuse("{s} is not a number", .{key}),
    };
}

fn str(o: std.json.ObjectMap, key: []const u8) Error![]const u8 {
    const v = field(o, key) orelse return refuse("missing {s}", .{key});
    if (v != .string) return refuse("{s} is not a string", .{key});
    return v.string;
}

fn list(o: std.json.ObjectMap, key: []const u8) Error![]const std.json.Value {
    const v = field(o, key) orelse return refuse("missing {s}", .{key});
    if (v != .array) return refuse("{s} is not a list", .{key});
    return v.array.items;
}

fn obj(o: std.json.ObjectMap, key: []const u8) Error!std.json.ObjectMap {
    const v = field(o, key) orelse return refuse("missing {s}", .{key});
    if (v != .object) return refuse("{s} is not an object", .{key});
    return v.object;
}

/// The release's sampling defaults (`generation_config.json`: temperature 0.9, top_p 1, no top_k).
pub fn samplingDefaults(config: *@import("../model.zig").ModelConfig) void {
    if (config.gen_temperature == null) config.gen_temperature = 0.9;
    if (config.gen_top_p == null) config.gen_top_p = 1.0;
}

/// Default decoupled LRU parked-seat pool size when RAM prefix retention is byte-budgeted.
pub const default_lru_seats: usize = 16;

/// Reads `SUSHI_PREFIX_CACHE_SEATS` from the process environment (null when unset).
pub fn prefixCacheSeatsEnv() ?[]const u8 {
    return if (std.c.getenv("SUSHI_PREFIX_CACHE_SEATS")) |p| std.mem.sliceTo(p, 0) else null;
}

/// Parses `SUSHI_PREFIX_CACHE_SEATS`: unset/empty/invalid -> `default_lru_seats` (16);
/// `<= 0` -> `0` (disables decoupling); overflow clamps cleanly instead of falling back.
pub fn parsePrefixCacheSeats(raw: ?[]const u8) usize {
    const slice = raw orelse return default_lru_seats;
    const s = std.mem.trim(u8, slice, " \t\r\n");
    if (s.len == 0) return default_lru_seats;
    if (std.fmt.parseInt(i64, s, 10)) |v| {
        return if (v <= 0) 0 else @intCast(v);
    } else |err| switch (err) {
        error.Overflow => return if (s[0] == '-') 0 else std.math.maxInt(usize),
        error.InvalidCharacter => return default_lru_seats,
    }
}

/// Seat pool size for a served Hy4.1-Flash load: decouples from `max_concurrent` only on
/// single-node multi-slot loads with a byte-budgeted RAM prefix cache (`--prefix-cache-mem > 0`),
/// so SSD-only and uncapped RAM modes keep `max_concurrent` as their sole seat ceiling.
pub fn resolvedSeatCount(
    config: *const @import("../model.zig").ModelConfig,
    max_concurrent: usize,
    tp_active: bool,
    max_seats: usize,
    env_raw: ?[]const u8,
) usize {
    const clamped_conc = @min(max_seats, max_concurrent);
    if (tp_active or clamped_conc <= 1) return clamped_conc;
    const ram = config.prefix_cache.plan.ram;
    if (!ram.enabled or ram.bytes == 0) return clamped_conc;
    const want = parsePrefixCacheSeats(env_raw);
    return @min(max_seats, @max(clamped_conc, want));
}

/// The live `tencent/Hy4.1-flash/config.json`, unmodified.
pub const release_file = @embedFile("fixtures/hy_v4_flash.json");

/// Compact edit base holding every key of `release_file` that `parse` reads.
pub const release_config =
    \\{"architectures": ["HYV4FlashForConditionalGeneration"], "model_type": "hy_v4_flash", "dtype": "bfloat16",
    \\ "image_token_id": 120120, "image_start_token_id": 120118, "image_end_token_id": 120119, "image_newline_token_id": 120121,
    \\ "spatial_merge_size": 2,
    \\ "dfly_num_hidden_layers": 5, "dfly_target_kv_layers": [25, 29, 33, 37, 41], "dfly_target_index_layer": [25, 29, 33, 37, 41],
    \\ "dfly_mask_token_id": 120009, "dfly_block_size": 8, "dfly_sample_from_anchor": true,
    \\ "dfly_mtp_fusion": "fuse012", "dfly_use_mtp_fuse012": true, "dfly_attn_causal": true, "dfly_attn_post_proj_norm": true,
    \\ "dfly_enable_confidence_head": true, "dfly_confidence_head_with_lc": true,
    \\ "dfly_enable_logit_correction": true, "dfly_logit_correction_rank": 128, "dfly_logit_correction_intermediate_size": 3072,
    \\ "dfly_logit_correction_num_slots": 7, "dfly_enable_lm_head_fp32": false, "dfly_has_own_lm_head": false,
    \\ "dfly_enable_ihc": false, "dfly_enable_hidden_correction": false, "dfly_hidden_correction_intermediate_size": null,
    \\ "dfly_mlp_type": "dense", "dfly_intermediate_size": 9216, "dfly_rms_norm_eps": 1e-05, "dfly_target_index_topk": 2048,
    \\ "vision_config": {"hidden_size": 1152, "intermediate_size": 4304, "num_attention_heads": 16, "num_hidden_layers": 27,
    \\  "patch_size": 16, "spatial_merge_size": 2, "out_hidden_size": 3072, "temporal_patch_size": 1, "add_patchemb_bias": true},
    \\ "text_config": {"model_type": "hy_v4_flash", "vocab_size": 120832, "hidden_size": 3072, "num_hidden_layers": 42,
    \\  "bos_token_id": 120000, "eos_token_id": 120025, "pad_token_id": 120002, "rms_norm_eps": 1e-05,
    \\  "max_position_embeddings": 1048576, "hidden_act": "silu", "attention_bias": false, "tie_word_embeddings": false,
    \\  "layer_types": ["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention", "sliding_attention", "sliding_attention", "deepseek_sparse_attention", "sliding_attention", "sliding_attention", "sliding_attention", "deepseek_sparse_attention", "sliding_attention", "sliding_attention", "sliding_attention", "deepseek_sparse_attention", "sliding_attention", "sliding_attention", "sliding_attention", "deepseek_sparse_attention", "sliding_attention", "sliding_attention", "sliding_attention", "deepseek_sparse_attention", "sliding_attention", "sliding_attention", "sliding_attention", "deepseek_sparse_attention", "sliding_attention", "sliding_attention", "sliding_attention", "deepseek_sparse_attention", "sliding_attention", "sliding_attention", "sliding_attention", "deepseek_sparse_attention", "sliding_attention", "sliding_attention", "sliding_attention", "deepseek_sparse_attention", "sliding_attention", "sliding_attention", "sliding_attention", "deepseek_sparse_attention"],
    \\  "swa_pattern": [0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0],
    \\  "indexer_types": ["full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full"],
    \\  "mlp_layer_types": ["dense", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse"],
    \\  "first_k_dense_replace": 1, "intermediate_size": 13824,
    \\  "use_mla": true, "gated_mla": true, "gating_type": "elementwise", "learnable_sink": true, "sandwich_norm": true, "qk_norm": true,
    \\  "num_attention_heads": 32, "num_key_value_heads": 32, "swa_num_attention_heads": 64,
    \\  "q_lora_rank": 1024, "kv_lora_rank": 512, "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "qk_head_dim": 256, "v_head_dim": 256,
    \\  "swa_qk_nope_head_dim": 192, "swa_qk_rope_head_dim": 64, "swa_qk_head_dim": 256, "swa_v_head_dim": 256,
    \\  "sliding_window": 512, "window_size": [511, 0],
    \\  "rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 10000, "mrope_interleaved": true, "mrope_section": [12, 10, 10]},
    \\   "deepseek_sparse_attention": {"rope_type": "default", "rope_theta": 10000000, "mrope_interleaved": true, "mrope_section": [12, 10, 10]}},
    \\  "use_dsa": true, "use_compressed_indexer": true, "compressed_indexer_num_attention_heads": 16, "compressed_indexer_head_dim": 128,
    \\  "compressed_indexer_compress_ratio": 4, "compressed_indexer_group_topk": 512, "compressed_indexer_candidate_topk": 2048,
    \\  "compressed_indexer_key_pooling": "gated", "compressed_indexer_skip_fine_select": true, "index_n_heads": 16, "index_head_dim": 128, "index_topk": 2048,
    \\  "n_routed_experts": 512, "num_experts_per_tok": 16, "n_shared_experts": 1, "moe_intermediate_size": 1536, "routed_expert_hidden_size": 1536,
    \\  "moe_router_use_sigmoid": true, "moe_router_enable_expert_bias": true, "norm_topk_prob": true, "n_group": 1, "topk_group": 1,
    \\  "routed_scaling_factor": 3.998, "swiglu_limit": 10.0,
    \\  "enable_ihc": true, "hc_mult": 4, "hc_eps": 1e-06, "hc_magnitude": 2.0, "enable_lm_head_fp32": true, "num_nextn_predict_layers": 0,
    \\  "engram_fp8_embedding": false,
    \\  "engram_layer_ids": [2, 12, 22, 32], "engram_max_ngram_size": 3, "engram_n_head_per_ngram": 8, "engram_n_embed_per_ngram": 768,
    \\  "engram_pad_id": 120002, "engram_seed": 0, "engram_vocab_size": [10312000, 10312000],
    \\  "engram_layer_head_vocab_sizes": {
    \\   "2": [[10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147], [10312177, 10312187, 10312207, 10312213, 10312229, 10312241, 10312249, 10312259]],
    \\   "12": [[10312277, 10312283, 10312301, 10312343, 10312373, 10312397, 10312409, 10312453], [10312457, 10312483, 10312507, 10312513, 10312531, 10312543, 10312567, 10312571]],
    \\   "22": [[10312613, 10312619, 10312633, 10312657, 10312681, 10312699, 10312723, 10312747], [10312759, 10312789, 10312811, 10312823, 10312867, 10312873, 10312889, 10312903]],
    \\   "32": [[10312909, 10312919, 10312927, 10312957, 10312979, 10313011, 10313021, 10313057], [10313063, 10313117, 10313123, 10313129, 10313161, 10313179, 10313189, 10313201]]}}}
;

/// Parses `json` (a whole `config.json`) using `allocator`.
pub fn parseTextWith(allocator: std.mem.Allocator, json: []const u8) !Config {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return refuse("config.json is not an object", .{});
    return parse(try obj(parsed.value.object, "text_config"), parsed.value.object);
}

/// Parses `json` with `std.testing.allocator` in test builds or `std.heap.page_allocator` in unit/app builds.
pub fn parseText(json: []const u8) !Config {
    const a = if (@import("builtin").is_test) std.testing.allocator else std.heap.page_allocator;
    return parseTextWith(a, json);
}

test "capture audit: mixed FFN windows flush before crossing the row limit" {
    const lengths = [_]usize{ 2048, 2048, 2048, 2048, 2048, 2048, 2048, 1024, 512, 2048 };
    var rows: usize = 0;
    var flushed: usize = 0;
    for (lengths) |len| {
        if (flushBeforeWindow(rows, len)) {
            try std.testing.expect(rows <= ffn_rows);
            flushed += rows;
            rows = 0;
        }
        rows += len;
    }
    try std.testing.expect(rows <= ffn_rows);
    try std.testing.expectEqual(17920, flushed + rows);
    try std.testing.expect(flushBeforeWindow(1, ffn_rows + 1));
    try std.testing.expect(!flushBeforeWindow(0, ffn_rows + 1));
    try std.testing.expect(!flushBeforeWindow(ffn_rows - 512, 512));
}

test "capture audit: explicit Engram encoding must match disk" {
    const expectError = @import("../test_expect.zig").expectError;
    try expectError(error.UnsupportedHy4Config, parseText("{\"engram_tables\":null," ++ release_config[1..]));
    var e = (try parseText(release_config)).engram;
    var table: @import("../engram_types.zig").Table = .{ .fd = -1, .rows = 1, .head_dim = 96, .w_off = 0, .s_off = 0, .sdim = 0, .w_row = 192 };
    const bf16 = table.encoding();
    table.w_row = 98;
    const i8_row = table.encoding();
    try e.checkEncoding(bf16);
    try e.checkEncoding(i8_row);
    e = (try parseText("{\"engram_tables\":\"bf16\"," ++ release_config[1..])).engram;
    try e.checkEncoding(bf16);
    try expectError(error.Hy4EngramEncodingMismatch, e.checkEncoding(i8_row));
    e = (try parseText("{\"engram_tables\":\"sym_i8_row\"," ++ release_config[1..])).engram;
    try e.checkEncoding(i8_row);
    try expectError(error.Hy4EngramEncodingMismatch, e.checkEncoding(bf16));
}

test "hy4 default prefill admits an 8K chunk within the wide arena limit" {
    try std.testing.expectEqual(@as(u32, 8192), default_chunk);
    try std.testing.expect(default_chunk <= widest_chunk);
}

test "hy4 indexScoreRowsPerTile and indexScorePeakGroups bracket every score-sheet sawtooth peak" {
    const testing = std.testing;
    // Below 128 MiB cap: unsplit; tiny rows < index_score_min_rows never return > rows.
    try testing.expectEqual(@as(u64, 32), indexScoreRowsPerTile(32, 262_144));
    try testing.expectEqual(@as(u64, 4096), indexScoreRowsPerTile(4096, 8192));
    try testing.expectEqual(@as(u64, 8), indexScoreRowsPerTile(8, 5_000_000));
    // Above 128 MiB cap: tiles down to 8-row multiples staying <= 128 MiB.
    try testing.expectEqual(@as(u64, 128), indexScoreRowsPerTile(4096, 262_144));
    try testing.expect(indexScoreRowsPerTile(4096, 262_144) * 262_144 * 4 <= index_score_sheet_bytes);

    // Exhaustive check: max sheet bytes across all g in 1..max_groups is reached by max_groups or one of indexScorePeakGroups,
    // including non-power-of-2 row counts where an interior plateau hits exact 128 MiB.
    for ([_]struct { rows: u64, max_g: u64 }{
        .{ .rows = 240, .max_g = 160_000 },
        .{ .rows = 256, .max_g = 262_144 },
        .{ .rows = 300, .max_g = 196_608 },
        .{ .rows = 512, .max_g = 262_144 },
        .{ .rows = 2048, .max_g = 196_608 },
        .{ .rows = 3000, .max_g = 20_000 },
        .{ .rows = 4096, .max_g = 262_144 },
    }) |c| {
        var peak_buf: [5]u64 = undefined;
        const peaks = indexScorePeakGroups(c.rows, c.max_g, &peak_buf);
        try testing.expect(peaks.len > 0);
        var probed_max: u64 = indexScoreRowsPerTile(c.rows, c.max_g) * c.max_g * 4;
        for (peaks) |pg| {
            try testing.expect(pg > 0 and pg < c.max_g);
            probed_max = @max(probed_max, indexScoreRowsPerTile(c.rows, pg) * pg * 4);
        }
        var g: u64 = 1;
        while (g <= c.max_g) : (g += 1) {
            const sheet = indexScoreRowsPerTile(c.rows, g) * g * 4;
            try testing.expect(sheet <= probed_max);
        }
    }
}
