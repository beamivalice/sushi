const std = @import("std");
const mlx = @import("mlx.zig");
const log = @import("log.zig");
const expert_quant = @import("expert_quant.zig");
const pack_revision_mod = @import("pack_stamp.zig");
const sushi_exl3 = @import("sushi_exl3");
const expert_exl3 = sushi_exl3.format;
const tokenizer_mod = @import("text/tokenizer.zig");
const kv_quant_mod = @import("kv_quant.zig");
const engram_store = @import("engram_store.zig");
const flag_value = @import("flag_value.zig");
const model_settings_mod = @import("model_settings.zig");
const effort_mod = @import("effort.zig");
const prefix_policy = @import("prefix_policy.zig");
const prefetch_plan = @import("prefetch_plan.zig");
const loop_spec = @import("loop_spec.zig");
const arch_config = @import("arch/config.zig");
const registry = @import("arch/registry.zig");

pub var qwen_gdn_f32: bool = true;

/// The `--qwen-gdn` value: `32` stores the state f32, `16` bf16; anything else is a usage error the
/// caller reports by name.
pub fn parseQwenGdn(value: []const u8) ?bool {
    if (std.mem.eql(u8, value, "32")) return true;
    if (std.mem.eql(u8, value, "16")) return false;
    return null;
}

/// `--drop-expert`: routed experts a layer left unloaded by usage (0 = off). A launch decision like `--qwen-gdn`:
/// `parseConfig` copies it into every load's config.
pub var drop_expert: u16 = 0;

/// `--ssd-prefetch`: the percent of the SSD's read rate the expert prefetch may spend, or `auto`
/// for the prefetch credit that adapts its percent to observed claim outcomes
/// (start `prefetch_plan.auto_start_pct`, range 10..100); null = not given.
pub var ssd_prefetch: ?SsdPrefetchMode = null;
pub var engram_flags: flag_value.TableCacheFlags = .{};

pub const default_ssd_prefetch: u8 = 0;

/// The archs whose Sushi Cooler opt-out flag was given (`arch_config.CoolerOptOut.flag`).
pub var cooler_off: std.EnumSet(arch_config.Tag) = .empty;

/// The `--ssd-prefetch` value: an integer 0..100, else null.
pub fn parseSsdPrefetch(value: []const u8) ?u8 {
    if (value.len == 0 or value.len > 3) return null;
    for (value) |c| if (c < '0' or c > '9') return null;
    const pct = std.fmt.parseInt(u8, value, 10) catch return null;
    return if (pct <= 100) pct else null;
}

pub const SsdPrefetchMode = union(enum) { pct: u8, auto };

/// `--ssd-prefetch` value: an integer 0..100, or `auto` for the adaptive credit.
pub fn parseSsdPrefetchMode(value: []const u8) ?SsdPrefetchMode {
    if (std.mem.eql(u8, value, "auto")) return .auto;
    const pct = parseSsdPrefetch(value) orelse return null;
    return .{ .pct = pct };
}

pub const HiddenAct = enum { gelu_approx, gelu, silu, relu_sq };

/// Who decided a model's `max_concurrent`: the launch flag, the model's own key, the global `server.max_concurrent`, or the built-in 1.
pub const ConcurrencySource = enum { flag, model_key, server_key, default };

/// MLX quantization mode from config.json's `quantization.mode`. All
/// non-affine modes store NO `.biases` tensors (per-group fp8-encoded uint8
/// scales only) but share the packed-u32 weight layout, so supporting them is
/// a matter of skipping the biases fetch and passing the right mode string to
/// the mlx quantized ops. Tag names match the mlx-c mode strings exactly.
/// Upper bound on a vision tower's per-layer type table.
pub const MAX_VISION_LAYERS = 64;

/// A MiMo-ViT block's attention: all patches, or a band over the image's
/// patches in row-major or column-major merge-unit order.
pub const MimoVitAttn = enum { full, row, col };

pub const QuantMode = enum {
    affine,
    mxfp4,
    mxfp8,

    pub fn fromString(name: []const u8) ?QuantMode {
        return std.meta.stringToEnum(QuantMode, name);
    }

    /// Mode string for mlx_quantized_matmul / mlx_gather_qmm / mlx_dequantize.
    pub fn cstr(self: QuantMode) [*:0]const u8 {
        return switch (self) {
            .affine => "affine",
            .mxfp4 => "mxfp4",
            .mxfp8 => "mxfp8",
        };
    }

    /// Affine is the only mode whose checkpoints carry per-group biases.
    pub fn hasBiases(self: QuantMode) bool {
        return self == .affine;
    }
};

/// What an architecture serves with no flag and no setting; 0 and false = nothing of its own.
pub const ServeDefaults = struct {
    context: u32 = 0,
    max_tokens: u32 = 0,
    /// Takes its `--ssd-budget-gb` from the Mac's RAM tier.
    ram_budget: bool = false,
};

/// DFlash2 request terms (GLM, Qwen3.8-Flash-Next), stamped from the selected
/// assistant's config before load. Its stored weights are in the resident load bill.
pub const DFlashLoad = struct {
    loaded: bool = false,
    window_bytes: u64 = 0,
    load_transient_bytes: u64 = 0,
    capture_bytes_per_token: u64 = 0,
};

/// Per-model settings from `model-settings.json`, set at the load construction
/// site; an explicit launch flag outranks each (`settings_resolve.resolve`).
/// 0/null = unset; `mtp` true = head loaded AND on by default (`--mtp`, per model).
pub const LoadOverrides = struct {
    ctx: u32 = 0,
    kv_quant: ?kv_quant_mod.KVQuantConfig = null,
    mtp: ?bool = null,
    /// Per-model `memory_budget_gb` (tenths of GiB, the `--memory-budget-gb` unit) from model-settings.json; 0 = none.
    memory_budget_tenths: u32 = 0,
    /// Per-model `weight_budget_gb` (tenths of GiB, the `--weight-budget-gb` unit) from model-settings.json; 0 = none.
    weight_budget_tenths: u32 = 0,
    /// Per-model `ssd_budget_gb` (GiB, alias for `weight_budget_gb` / `--ssd-budget-gb`) from model-settings.json; 0 = none.
    ssd_budget_gb: u32 = 0,
    /// True when model-settings.json sets BOTH `weight_budget_gb` and `ssd_budget_gb` on this model entry.
    budget_settings_conflict: bool = false,
    preserve_thinking: ?bool = null,
    /// model-settings.json `expert_cache_bias`; `expertCacheBias` resolves it under the flag.
    expert_cache_bias: ?model_settings_mod.ExpertCacheBias = null,
    vision: ?bool = null,
    max_tokens: ?u32 = null,
    /// Per-model `temperature` sampling default (f64, cast to f32 at use); null = unset.
    temperature: ?f64 = null,
    /// Per-model `top_p` sampling default (f64, cast to f32 at use); null = unset.
    top_p: ?f64 = null,
    /// Per-model `top_k` sampling default; null = unset.
    top_k: ?u32 = null,
    /// The per-model `yarn_factor` the config was parsed with; null = none applied (unset, or an arch that ignores it).
    yarn_factor: ?u8 = null,
    /// The per-model `prefill_chunk_max` / `prefill_chunk_min`; null = unset.
    prefill_chunk_max: ?u32 = null,
    prefill_chunk_min: ?u32 = null,
    /// The per-model `max_concurrent`; null = the launch `--max-concurrent`, else the saved `server.max_concurrent`, else 1.
    max_concurrent: ?u32 = null,
    /// The per-model `max_kv_tokens`; null/0 = no cap.
    max_kv_tokens: ?u64 = null,
    /// Per-model `prefix_cache_disk_gb` (whole GiB; 0 = off, null = inherit server/default).
    prefix_cache_disk_gb: ?u32 = null,
    /// Per-model `prefix_cache_mem_gb` in tenths of GiB (0 = off, null = inherit server/default).
    prefix_cache_mem_tenths: ?u32 = null,
    /// model-settings.json `ssd_prefetch`; the flag wins (`ssdPrefetchPct`).
    ssd_prefetch: ?u8 = null,
    engram_cache_rows: ?flag_value.EngramRows = null,
    engram_resident_scales: ?bool = null,
    /// model-settings.json arch Cooler setting (`ds41_cooler`, `qwen_cooler`, ...); the flag wins (`coolerChoice`).
    cooler: ?bool = null,
    /// Per-model `loop` setting from `model-settings.json` (`null` = unset/default off, `true` = enable baked `<model-dir>/loop/`, `false` = force off).
    loop: ?bool = null,
    /// Per-model `loop_depth` (`1..loop_spec.max_depth`); null = export's trained passes.
    loop_depth: ?u32 = null,
    /// Per-model `loop_cd_omega` (`0..loop_spec.max_cd_omega`, stored as f64 to avoid f32->f64 JSON drift); null = 0 (off).
    loop_cd_omega: ?f64 = null,
    /// Per-model `loop_cd_ref` (`prev` | `first`); null = `prev`.
    loop_cd_ref: ?loop_spec.CdRef = null,
    /// Per-model `loop_exit_cos` (`0.95..1`, stored as f64 to avoid f32->f64 JSON drift); null/1 = off.
    loop_exit_cos: ?f64 = null,
};

/// Resolved looped-decoder configuration, baked-adapter availability, and active runtime state
/// stamped on `ModelConfig`. Pure value type with no owned heap allocations (`spec.dir` borrows
/// launch argv when set), so `ModelConfig.snapshot()` and `ModelConfig.deinit()` stay trivial.
pub const LoopConfig = struct {
    pub const Source = enum { flag, model, default };

    /// Resolved launch + per-model `LoopSpec`, stamped at load.
    spec: loop_spec.LoopSpec = .{},
    /// True iff `<model-dir>/loop/` contains a recognized baked loop manifest (probed only on loop-capable arches).
    baked_available: bool = false,
    /// True when the model loaded an active loop adapter (populated by arch loaders).
    active: bool = false,
    /// True when a requested loop adapter was probed before load (`stampLoopAvailability`) with effective
    /// pass count `>= 2` (or a control export), so pre-load budget solvers, Stage-1 eviction gates, and
    /// `memory-bill` bill loop weights and extra looped layers BEFORE `loadTrunk` activates the runtime.
    planned_active: bool = false,
    /// True once `probeLoop` or `loadForConfig` inspected a real adapter manifest, so `billedActive()` /
    /// `billedDepth()` honor the probed `planned_active`/`depth` instead of falling back to `spec`.
    probed: bool = false,
    /// Active (or planned) pass count (1 when inactive).
    depth: u32 = 1,
    /// Trained passes reported by the probed/loaded export (1 when inactive).
    trained_passes: u32 = 1,
    /// Probed or loaded core layer span `[core_start, core_end)` (`0, 0` when unprobed/default).
    core_start: u32 = 0,
    core_end: u32 = 0,
    /// Probed or loaded resident GPU weight bytes of the loop adapter (0 when off/unprobed).
    resident_bytes: u64 = 0,
    /// Manifest content digest of the probed/loaded loop adapter (0 when off/unprobed).
    digest: u64 = 0,
    /// Active calibrated LDLQ folded-trunk packed rate `n` (0 when live LoRA or inactive).
    folded_rate_n: u32 = 0,
    /// Active calibrated LDLQ folded-DSpark packed rate `n` (0 when stock DSpark or inactive).
    folded_dspark_rate_n: u32 = 0,
    /// True when the active/probed folded DSpark carries v2 extra weights (`dspark_extras.safetensors`).
    folded_dspark_has_extras: bool = false,
    /// Active/probed folded DSpark block size override (`0` = inherit base pack, `1..=15`).
    folded_dspark_block_size: u32 = 0,
    /// True when the probed/loaded loop adapter uses `delta_rms_match` (Qwen4 / DeepSeek-V4.1).
    delta_rms_match: bool = false,
    /// Weight dtype tag of the probed/loaded adapter (0 = unset, 1 = bf16, 2 = f16).
    w_dtype_tag: u8 = 0,
    /// Effective LoopCD-Hidden extrapolation weight (0 when off).
    cd_omega: f32 = 0,
    /// Effective LoopCD-Hidden reference pass (`prev` or `first`).
    cd_ref: loop_spec.CdRef = .prev,
    /// Effective token-level adaptive early-exit cosine threshold (`1.0` when off or inactive).
    exit_cos: f32 = loop_spec.default_exit_cos,
    /// Provenance of the loop enablement decision (`.flag` > `.model` > `.default`).
    source: Source = .default,

    /// True when loop weights and extra looped layers must be billed: either runtime-active,
    /// pre-load probed (`planned_active`), or (when unprobed) explicitly requested with effective depth `>= 2`.
    pub fn billedActive(self: LoopConfig) bool {
        if (self.active or self.planned_active) return true;
        if (self.probed) return false;
        if (self.spec.isRequested()) return (self.spec.depth orelse 2) >= 2;
        return false;
    }

    /// Pass count used for billing (1 when inactive).
    pub fn billedDepth(self: LoopConfig) u32 {
        if (self.active or self.planned_active) return self.depth;
        if (self.probed) return self.depth;
        if (self.spec.isRequested()) return self.spec.depth orelse 2;
        return 1;
    }
};

/// Sushi Cooler side policy and lifecycle state: launch opt-out flag, stray setting
/// warning carrier, stamped side ask, and test-only side selector. The per-model
/// `model-settings.json` Cooler setting lives in `LoadOverrides.cooler`.
pub const CoolerPolicy = struct {
    /// Launch opt-out flag as given (false = off, null = not given); the flag wins (`coolerChoice`).
    flag: ?bool = null,
    /// A Cooler setting of another arch the model's settings carry, which its load names as ignored.
    setting_stray: ?[]const u8 = null,
    /// Who kept a Sushi Cooler load on MLX, stamped from `coolerChoice` (`cooler_side.stamp`).
    ask: arch_config.CoolerAsk = .none,
    /// A test names the side its load runs on, before the load; a served load never sets it.
    for_test: ?bool = null,
};

/// Tensor-parallel CLI/env overrides (Cooler JACCL).
pub const TpOverrides = struct {
    rank: ?u32 = null,
    size: ?u32 = null,
    coord: ?[]const u8 = null,
    ibv_devices: ?[]const u8 = null,
};

/// Summary of affine INT8 NAX vs fallback DQ weight routing across a model's linear banks.
/// Pre-load JSON parsing sets override presence flags; `Trunk.init` stamps `scanned = true` and exact widths.
pub const AffinePrefillProfile = struct {
    scanned: bool = false,
    has_int8_dense: bool = false,
    has_int8_moe: bool = false,
    has_dq_fallback: bool = false,
    has_int8_gs64: bool = false,
    max_int8_dense_in: u64 = 0,
    max_int8_moe_in: u64 = 0,
    max_dq_weight_bytes: u64 = 0,
    min_int8_dense_gs: u32 = 0,
    min_int8_moe_gs: u32 = 0,
    /// Bitmasks of active `(dtype, bits, gs, aligned_n)` specs for legacy MLX Metal JIT warmup.
    /// Bit index: `(is_f16 << 4) | (bits_idx << 2) | (gs128 << 1) | aligned_n`.
    int8_dense_mask: u32 = 0,
    int8_gather_mask: u32 = 0,

    pub fn specBit(is_f16: bool, bits: u32, group_size: u32, aligned_n: bool) ?u5 {
        const b_idx: u5 = switch (bits) {
            4 => 0,
            5 => 1,
            6 => 2,
            8 => 3,
            else => return null,
        };
        const gs_bit: u5 = switch (group_size) {
            64 => 0,
            128 => 1,
            else => return null,
        };
        return (@as(u5, @intFromBool(is_f16)) << 4) | (b_idx << 2) | (gs_bit << 1) | @as(u5, @intFromBool(aligned_n));
    }

    pub fn recordDenseSpec(self: *AffinePrefillProfile, is_f16: bool, bits: u32, group_size: u32, aligned_n: bool) void {
        if (specBit(is_f16, bits, group_size, aligned_n)) |bit| {
            self.int8_dense_mask |= @as(u32, 1) << bit;
        }
    }

    pub fn recordGatherSpec(self: *AffinePrefillProfile, is_f16: bool, bits: u32, group_size: u32, aligned_n: bool) void {
        if (specBit(is_f16, bits, group_size, aligned_n)) |bit| {
            self.int8_gather_mask |= @as(u32, 1) << bit;
        }
    }

    pub fn recordDenseGs(self: *AffinePrefillProfile, group_size: u32) void {
        if (group_size == 64) self.has_int8_gs64 = true;
        if (self.min_int8_dense_gs == 0 or group_size < self.min_int8_dense_gs) {
            self.min_int8_dense_gs = group_size;
        }
    }

    pub fn recordMoeGs(self: *AffinePrefillProfile, group_size: u32) void {
        if (group_size == 64) self.has_int8_gs64 = true;
        if (self.min_int8_moe_gs == 0 or group_size < self.min_int8_moe_gs) {
            self.min_int8_moe_gs = group_size;
        }
    }
};

pub const ModelConfig = struct {
    adaptive_tp: bool = false,
    config_sha256: ?[32]u8 = null,
    cache_identity: ?@import("cache_transfer.zig").Identity = null,
    // Architecture identity
    model_type: []const u8 = "",
    /// Set by the parse; a config built by hand resolves its arch from `model_type`.
    arch: arch_config.ArchSpec = .{},
    weight_prefix: []const u8 = "language_model.model",

    // Core dimensions
    vocab_size: u32 = 262208,
    hidden_size: u32 = 3840,
    intermediate_size: u32 = 15360,
    /// Whether `intermediate_size` came from the JSON or is the struct default
    /// above. MoE checkpoints routinely omit the key (DSV4 ships none at all),
    /// and a consumer that cannot tell the two apart bills the 15360 default as
    /// though the model declared it — 3.96 GB of phantom MLP transient in the
    /// prefill guard. Only readers that need the DISTINCTION should look here;
    /// everyone else keeps using `intermediate_size` and its fallback value.
    intermediate_size_declared: bool = false,
    num_hidden_layers: u32 = 48,
    num_attention_heads: u32 = 16,
    num_key_value_heads: u32 = 8,
    head_dim: u32 = 256,
    v_head_dim: u32 = 0, // 0 = the layer's query/key width
    global_v_head_dim: u32 = 0,
    attention_value_scale: f32 = 1.0, // Applied before the KV cache write.
    rms_norm_eps: f32 = 1e-6,

    // RoPE
    rope_theta: f32 = 1000000.0,
    rope_local_base_freq: f32 = 10000.0,
    rope_scaling_factor: f32 = 1.0,

    // Sliding window attention
    has_sliding_window: bool = true,
    sliding_window: u32 = 1024,
    sliding_window_pattern: u32 = 6,

    // Quantization. 0 = dense bf16 (config.json has no "quantization" key);
    // quantized checkpoints always set this from that key (see parseConfig).
    quant_bits: u32 = 0,
    quant_group_size: u32 = 64,
    quant_mode: QuantMode = .affine,
    /// Order-independent digest of per-tensor entries in `config.json`'s `quantization` object (0 when none),
    /// so Cooler pipeline manifests and warm markers distinguish uniform vs mixed-group-size affine trunks.
    quant_overrides_hash: u64 = 0,
    affine_prefill: AffinePrefillProfile = .{},
    expert_streaming: bool = false,
    /// The streaming plan holds every routed expert (`CachePlan.resident`): no union workspace, no misses.
    expert_resident: bool = false,
    /// Cached expert slots per MoE layer (`CachePlan.slots_per_layer`, 0 when unset); used for cache-aware concurrency.
    expert_cache_slots: u16 = 0,
    /// The load keeps its drafting head: a streamed load that serves `--mtp` (the head and its own routed experts
    /// resident), or a resident load whose arch reads the head from the pack (`arch_load.shipsHead`).
    stream_mtp_head: bool = false,
    expert_layout: expert_quant.Layout = .bf16_fused,
    /// The routed experts' input width when it is not `hidden_size` (Hy4-Flash's run in a 1,536-wide latent); 0 is
    /// `hidden_size`.
    expert_hidden: u32 = 0,
    /// The fused BF16 banks' name prefix when it is not Qwen's (`expert_store.Geometry.fused_prefix`).
    expert_key_prefix: ?[]const u8 = null,
    /// The arch routes in groups of at most a layer's cache slots (`expert_store.Geometry.union_within_cache`).
    expert_union_within_cache: bool = false,
    expert_quant_rate: expert_exl3.Rate = .{ .n = 64 },
    expert_quant_codebook: expert_exl3.Codebook = .mul1,
    expert_quant_window: expert_exl3.Window = .w16,
    expert_quant_table: ?u8 = null,
    /// The bank rates the pack's codebook table has a row for (bit n/2); null admits every rate.
    expert_quant_rates: ?u128 = null,
    expert_tile_order: expert_exl3.TileOrder = .pack,
    /// The most rate groups one layer's routed experts span (`<proj>.g<i>` in the pack index); 1 for an ungrouped pack.
    expert_rate_groups: u8 = 1,
    /// How the trunk projections a pack stores as trellis banks decode (`trunk_quant`); null for an all-affine trunk.
    trunk_quant: ?expert_exl3.Decode = null,
    /// The trunk banks' rate (`trunk_quant.k`), for the pack's label; null for an all-affine trunk.
    trunk_quant_rate: ?expert_exl3.Rate = null,
    /// Optional routed-expert quantization spec for the MTP head when its banks differ from `expert_quant`
    /// (e.g. a K=4 `spec1` MTP head beside K=2.5 `pair1` trunk experts); null inherits `expert_quant`.
    mtp_expert_quant: ?sushi_exl3.Spec = null,
    expert_source_dir: ?[]u8 = null,
    /// `SUSHI_NGRAM_BF16_DIR`: serve the PLE n-gram table from the ORIGINAL bf16
    /// shards in this HF checkpoint dir instead of the pack's quantized `ngram_table.bin`
    /// (a two-arm lever: it isolates the table's quantization cost under `kld compare`).
    ngram_bf16_dir: ?[]u8 = null,
    expert_cache_bytes: u64 = 0,
    /// `--drop-expert`: routed experts a layer that are never loaded or picked.
    drop_expert: u16 = 0,
    engram_flags: flag_value.TableCacheFlags = .{},
    engram_env: engram_store.EnvOverrides = .{},

    /// `--ssd-prefetch` as given; `overrides.ssd_prefetch` holds the model-settings.json override (`ssdPrefetchPct`).
    ssd_prefetch: ?SsdPrefetchMode = null,
    /// Sushi Cooler side policy and lifecycle state; `overrides.cooler` holds the model-settings.json override.
    cooler: CoolerPolicy = .{},
    /// A test load that asserts nothing of the warm skips it (read only in test builds); a served load never sets it.
    test_skip_warm: bool = false,
    expert_ssd_budget_bytes: u64 = 0,
    /// Total RAM budget (tenths of GiB) when loaded via `--memory-budget-gb` or `memory_budget_gb`; 0 otherwise.
    expert_memory_budget_tenths: u32 = 0,
    /// Weight budget cap (tenths of GiB) when loaded via `--weight-budget-gb`, `weight_budget_gb`, or legacy `--ssd-budget-gb`; 0 otherwise.
    expert_weight_budget_tenths: u32 = 0,
    /// Resident GPU bytes currently counted for this model in `ModelRegistry.off_ledger_resident_bytes` (0 for static-ledger or unloaded models); accessed atomically.
    off_ledger_resident_bytes: u64 = 0,
    expert_workspace_bytes: u64 = 0,
    /// What the streamed store bills beyond its mean expert, set by the streaming plan.
    expert_shape: expert_quant.StoreShape = .{},
    expert_bounce_bytes: u64 = 0,
    expert_fill_peak_bytes: u64 = 0,
    /// The expert-cache bytes a prefill may still take for its working set (DeepSeek's decoder pools), written by the
    /// inference thread as pools are released and restored; read it with `@atomicLoad`.
    expert_borrow_bytes: u64 = 0,
    /// This model's share of the decoder pools lent out of the active bytes (`gpu_mem.lentBytes`), written with
    /// `expert_borrow_bytes`: only its own lessee reading counts them free (`bills.leaseHolderHeadroomNow`).
    expert_lent_bytes: u64 = 0,
    /// A streamed load's resident vision tower (in the ssd budget) and its largest single-image
    /// encode (beside the budget, at the wired-limit admission); 0 = tower off.
    expert_vision_tower_bytes: u64 = 0,
    expert_vision_encode_bytes: u64 = 0,

    // Attention scale: 1/sqrt(query_pre_attn_scalar)
    query_pre_attn_scalar: u32 = 256,

    // Architectural differences between model families
    tie_word_embeddings: bool = false,
    hidden_act: HiddenAct = .gelu_approx,
    norm_has_offset: bool = true,
    scale_embeddings: bool = true,
    has_pre_ff_norm: bool = true,
    has_qk_norm: bool = true,
    // Learned per-head attention sinks (MiMo `self_attn.attention_sink_bias`):
    // one extra logit column that lands in the softmax DENOMINATOR only, so
    // every head can attend to "nothing". This flag is what makes the loader
    // fetch the weight and the forward pass it instead of the null array.
    has_attn_sinks: bool = false,
    attn_sinks_global: bool = true,
    attn_sinks_sliding: bool = true,

    // MoE
    num_experts: u32 = 0,
    num_experts_per_tok: u32 = 0,
    moe_intermediate_size: u32 = 0,
    shared_expert_intermediate_size: u32 = 0,
    // DeepSeek-V3-style sigmoid routing: scores = sigmoid(logits) in
    // f32; top-k SELECTED on scores + expert_bias but WEIGHTED by the unbiased
    // scores; optional renorm (/(sum+1e-20)) then × router_scaling_factor.
    moe_sigmoid_router: bool = false,
    moe_route_norm: bool = true,
    router_scaling_factor: f32 = 1.0,
    // Layers [0, first_k_dense_replace) use a dense MLP instead of MoE.
    first_k_dense_replace: u32 = 0,
    /// Exclusive upper bound on routed MoE layers when trailing layers are dense; null means `num_hidden_layers`.
    last_moe_layer_excl: ?u16 = null,
    /// Explicit routed MoE layer count when not derived as `moe_end -| first_k_dense_replace`; null derives it.
    moe_layer_count: ?u32 = null,

    // Grouped ("noaux_tc") expert routing: split the biased scores into
    // moe_n_group equal groups, keep the moe_topk_group best by their top-2
    // sum, then take the global top-k inside the survivors. 1/1 = ungrouped.
    moe_n_group: u32 = 1,
    moe_topk_group: u32 = 1,

    // Linear attention (GatedDeltaNet)
    linear_num_key_heads: u32 = 0,
    linear_num_value_heads: u32 = 0,
    linear_key_head_dim: u32 = 128,
    linear_value_head_dim: u32 = 128,
    linear_conv_kernel_dim: u32 = 4,
    /// Store the recurrent state in f32 between tokens; `--qwen-gdn 16` keeps bf16.
    gdn_state_f32: bool = true,

    // KDA (Kimi Delta Attention, GLM) variations on the
    // GatedDeltaNet recurrence:
    //   - the forget gate is PER CHANNEL ([B,T,H,Dk]) rather than per head, so
    //     the fused kernel indexes `g` by the key channel (kda_vector_gate);
    //   - a non-zero lower bound replaces the softplus gate entirely with
    //     `g = bound * sigmoid(exp(A_log) * (a + dt_bias))`, which is bounded
    //     in (bound, 0) instead of (-inf, 0) — it is NOT a clamp on the
    //     softplus form (fla/ops/kda/fused_recurrent.py);
    //   - the output gate is a plain sigmoid, not SiLU/swish.
    kda_vector_gate: bool = false,
    kda_gate_lower_bound: f32 = 0.0, // 0 = plain -exp(A_log)·softplus form
    kda_sigmoid_out_gate: bool = false,
    hc_sinkhorn_iters: u32 = 20,
    hc_eps: f32 = 1e-6,
    swiglu_limit: f32 = 10,
    mtp_layers: u32 = 0,
    fp8_block128_trunk: bool = false,
    /// deepseek_v41's own geometry, parsed once from config.json.
    dsv41: ?arch_config.OwnConfig("dsv41") = null,
    hy4flash: ?arch_config.OwnConfig("hy4flash") = null,
    step5: ?arch_config.OwnConfig("step5") = null,
    mistral5: ?arch_config.OwnConfig("mistral5") = null,
    serve_defaults: ServeDefaults = .{},

    // Multi-head Latent Attention (GLM's full-attention layers,
    // DeepSeek-V3 shape): low-rank Q (q_a_proj → q_a_layernorm → q_b_proj) and
    // a single compressed KV latent (kv_a_proj_with_mqa → kv_lora_rank latent
    // + qk_rope_head_dim shared rope key) expanded per head by kv_b_proj.
    // Query/key head dim is nope+rope; the value head dim is SMALLER, so the
    // KV cache holds asymmetric K/V (MLX's SDPA has a 192/128 vector kernel).
    // mla_head_gate: per-head sigmoid gate on the attention output (the
    // checkpoint's `head_wise` gated_attention_proj_granularity_type).
    mla_q_lora_rank: u32 = 0, // 0 = not an MLA arch
    mla_kv_lora_rank: u32 = 0,
    mla_qk_nope_head_dim: u32 = 0,
    mla_qk_rope_head_dim: u32 = 0,
    mla_v_head_dim: u32 = 0,

    // Hybrid attention
    full_attention_interval: u32 = 0,
    // Hybrid archs: layers at or past this index are ALWAYS full
    // attention, whatever the interval says. The reference's rule is
    // `(idx+1) % group == 0 OR idx >= n_layers // group * group`, i.e. the
    // ragged tail after the last WHOLE group never gets linear attention.
    partial_rotary_factor: f32 = 1.0,
    attn_output_gate: bool = false,

    // Qwen4-Exp (Qwen3.8-Flash-Next): gated residual streams ("hyper
    // connections", hc_count x hidden wide), a hashed n-gram embedding
    // injected at ONE layer (PLE), and Qwen Sparse Attention (indexer-selected
    // 4-token blocks past `indexer_budget` tokens). hc_count 0 = none.
    hc_count: u32 = 0,
    hc_lowrank: u32 = 0,
    ple_layer_idx: i32 = -1, // 0-based; the config lists 1-based ids
    ple_embed_dim: u32 = 0,
    ple_conv_kernel: u32 = 4,
    ngram_size: u32 = 3,
    heads_per_ngram: u32 = 8,
    ngram_vocab_base: u64 = 20_000_000,
    ngram_vocab_divisor: u32 = 128,
    ngram_seed: u64 = 1234,
    indexer_n_heads: u32 = 0, // 0 = dense attention
    indexer_head_dim: u32 = 0,
    indexer_budget: u32 = 0,
    indexer_compress_ratio: u32 = 0,
    /// The TEXT config's own eos (its first entry): the n-gram hash's segment
    /// reset token, independent of the generation-time stop set.
    ngram_eos: u32 = 0,
    /// `<model_dir>/ngram_table.bin` for the PLE table (mmapped by the
    /// engine, never mlx-loaded). Set by `parseConfig`; lives as long as the
    /// config does.
    ngram_sharded: bool = false,
    ngram_row_bytes: u64 = 0,
    ngram_table_path: ?[]const u8 = null,
    /// config.json's `pack_revision`; null for a legacy pack (docs/pack-format.md#pack-revision).
    pack_revision: ?pack_revision_mod.Revision = null,
    /// A published pack of this model is smaller (`packs.smallerPack`), stamped at load; false (none, or a pack the
    /// build does not list) names no smaller pack in a refusal.
    smaller_pack: bool = false,
    /// Set by an arch that still loads but is off the supported list; the server logs it at load.
    unsupported_note: ?[]const u8 = null,

    // Per-layer Q-head count (MiMo: sliding layers differ from global ones).
    // 0 = uniform num_attention_heads.
    num_attention_heads_per_layer: [128]u32 = @splat(0),
    has_per_layer_heads: bool = false,

    // YaRN RoPE: rope_yarn gates the freqs + mscale precompute at model load.
    rope_yarn: bool = false,
    yarn_factor: f32 = 1.0,
    yarn_orig_max_pos: u32 = 0,
    yarn_beta_fast: f32 = 32.0,
    yarn_beta_slow: f32 = 1.0,
    yarn_attention_factor: f32 = 1.0,
    /// HF's `truncate` (default true): floor/ceil the ramp correction bounds to
    /// whole dims. Only the flat-`rope_parameters` readers set it.
    yarn_truncate: bool = true,

    // BOS id from config.json.
    bos_token_id: ?u32 = null,
    /// The id a raw-text prompt must open with, where the model's chat template writes BOS itself and its base model
    /// collapses to EOS without one. Null where the config's "BOS" (Qwen's `<|endoftext|>`) must not open a prompt.
    text_prompt_bos: ?u32 = null,

    // Context length from config.json (0 = unknown)
    max_position_embeddings: u32 = 0,

    /// Auto-context, FROZEN at model-load time (`server.pinAutoContext`).
    /// 0 = not pinned yet.
    ///
    /// Without `--ctx-size` the effective context used to be recomputed from
    /// LIVE memory on every request, so the number the server advertised drifted
    /// as other processes took RAM (measured: 92,387–94,883 across one session).
    /// Agent CLIs budget their own `max_tokens` against that advertised value,
    /// so it has to hold still for the model's whole residency. Explicit
    /// `--ctx-size` still wins over this.
    pinned_context: u32 = 0,

    /// Per-model settings from `model-settings.json`, set at the load
    /// construction site; an explicit launch flag outranks each (`settings_resolve.resolve`).
    overrides: LoadOverrides = .{},
    /// Resolved at load: requests of this model that run at once, and the token pool they share with its retained
    /// prefix-cache entries (0 = no cap).
    max_concurrent: u32 = 1,
    max_concurrent_source: ConcurrencySource = .default,
    max_kv_tokens: u64 = 0,

    /// The prefill chunk this model was sized for, FROZEN at load
    /// (`server.pinPrefillChunk`). 0 = not pinned yet, which keeps the
    /// launch/base chunk.
    ///
    /// The chunk is the multiplier on the biggest transient in the memory bill
    /// (`8 x chunk x max(hidden, ffn) x 2`, three of them). Nothing used to size
    /// it to the MACHINE, so a 16 GB Mac reserved the same 5-7 GB envelope a
    /// 128 GB one does, which is most of its budget: the sizer then reported a
    /// 1024-token context and the admission guard refused prompts whose real
    /// peak was a third of the bill. The sizer, `checkAttentionMemory` and
    /// `prefill_plan.effectivePrefillChunk` all read THIS field, so the bill and the
    /// forward can never disagree. It never exceeds the model's `--prefill-chunk-max`.
    pinned_prefill_chunk: u32 = 0,
    /// The prefill chunk a load on the static bill fixed (`bills.fixStaticPrefillChunk`, D4): every prefill runs chunks
    /// of exactly these rows and one shorter tail, and the arena is planned for it. 0 = not fixed: the chunk is chosen
    /// as before.
    static_prefill_chunk: u32 = 0,
    /// Whether `bills.fixStaticPrefillChunk` relied on wide-arena tail-aliasing credit to fit `static_prefill_chunk`.
    /// Defaults to `true` so direct non-ledger/test `planBuild` calls keep existing tail-alias behavior;
    /// `fixStaticPrefillChunk` stamps `false` whenever the unaliased wide arena fits cleanly in budget (#1345).
    tail_alias_wide_arena: bool = true,
    /// The widest chunk a prefill runs beside a decoding request, fixed with the load's chunk
    /// (`bills.fixInterleaveChunk`): how long the streams decoding wait for one chunk. 0 = a chunk keeps its width.
    interleave_prefill_chunk: u32 = 0,
    /// The ledger of a load on the static bill that plans (`static_bill`, docs/bill_redesign.md part 9): its budget,
    /// its model bill and its requests' lines. Null for every other load: its bills are read from the allocators.
    static_ledger: ?*@import("billing/ledger.zig").Ledger = null,
    /// SSD KV-offload decision of this load (`--kv-offload`, resolved by the arch's load plan): when true the arch's
    /// closed-form `ledgerTerms` drop the offloaded layers' RAM KV rows (they live in the slab pool, billed on the
    /// ledger's `kv_slab` line). Pure data, so offline `memory-bill` and a live load price the same plan.
    kv_offload_active: bool = false,
    /// Bytes of the slab pool the load plan reserved for offload (0 when off); the `kv_slab` ledger line commits it.
    kv_offload_slab_bytes: u64 = 0,
    /// True when `kv_offload_slab_bytes` was pinned by the internal `SUSHI_KV_OFFLOAD_RAM_MB` override
    /// (must not be auto-shrunk to preserve resident MoE experts).
    kv_offload_slab_pinned: bool = false,
    /// Auto-context ceiling imposed by available SSD space on `--kv-offload-dir` when `--ctx-size` is auto (`0` = uncapped).
    kv_offload_ssd_ctx_cap: u32 = 0,

    // Stop tokens (populated from config.json)
    eos_token_ids: [8]u32 = @splat(0),
    num_eos_tokens: u32 = 0,
    /// The special token that opens an assistant turn, for a checkpoint that can start a second turn after its answer; empty = none.
    turn_opener: []const u8 = "",

    // Model-author sampling recommendations from generation_config.json
    // (e.g. temp 1.0 / top_p 0.95 / top_k 20).
    // null = the file or key is absent. Used as defaults for request fields
    // the client OMITTED — Claude Code sends no sampling params at all, and
    // pre-2026-06 it sampled the full untruncated distribution at temp 1.0,
    // well outside the model card's intended envelope.
    gen_temperature: ?f32 = null,
    gen_top_p: ?f32 = null,
    gen_min_p: ?f32 = null,
    gen_top_k: ?u32 = null,

    // The checkpoint's OWN thinking default, from generation_config.json's
    // `default_chat_template_kwargs.enable_thinking`. null = the file or key
    // is absent. Read by `defaultEnableThinking` for requests that name no
    // thinking preference; an explicit request value still outranks it.
    gen_enable_thinking: ?bool = null,

    /// DFlash2 request terms (GLM, Qwen3.8-Flash-Next), stamped from the selected
    /// assistant's config before load. Its stored weights are in the resident load bill.
    dflash: DFlashLoad = .{},

    /// Per-model prefix-cache policy and runtime state (plan, SSD decline flag, resolved RAM cap,
    /// and active RAM backing status). Stamped at load so concurrent models never cross-talk.
    prefix_cache: prefix_policy.PrefixCacheState = .{},

    /// Looped-decoder launch/settings resolution, baked-adapter availability, and active runtime state.
    loop: LoopConfig = .{},

    // Explicit layer type map (true = full/global attention)
    has_explicit_layer_types: bool = false,
    layer_is_global: [128]bool = @splat(false),

    // Vision encoder
    has_vision: bool = false,
    /// Whether this load keeps the checkpoint's vision tower: set where the load decides (`--no-vision`, the planner).
    keeps_tower: bool = false,
    image_token_id: u32 = 0, // 0 = no image token

    // Flash-Next vision (Qwen3-VL ViT): a fused-qkv ViT with a patch merger, and
    // the text trunk uses INTERLEAVED M-RoPE (image tokens get 2D grid
    // positions). Populated in the qwen4_exp arm below. Encoder: src/qwen_vision.zig; M-RoPE: src/mrope.zig.
    qwen_vision: bool = false,
    qv_depth: u32 = 0, // ViT transformer blocks
    qv_hidden: u32 = 0, // ViT hidden size
    qv_heads: u32 = 0, // ViT attention heads
    qv_head_dim: u32 = 0, // = qv_hidden / qv_heads
    qv_intermediate: u32 = 0, // ViT MLP intermediate
    qv_patch: u32 = 16, // pixel patch size
    qv_temporal_patch: u32 = 2, // frames folded per patch (still image duplicated)
    qv_merge: u32 = 2, // spatial merge: merge×merge patches → one LLM token
    qv_num_pos_emb: u32 = 0, // learned pos table entries (e.g. 2304 = 48×48)
    qv_out_hidden: u32 = 0, // merger output dim (= text hidden_size)
    // Image-area bounds from processor_config.json / preprocessor_config.json.
    // 0 means absent: the Qwen processor defaults remain the fallback.
    qv_min_pixels: u32 = 0,
    qv_max_pixels: u32 = 0,
    // GLM-5.3 shares patch-grid geometry, with a separate RMSNorm ViT and padded CLIP processor.
    glm5_vision: bool = false,
    vision_proj_intermediate: u32 = 10240,
    vision_eps: f32 = 1e-5,
    vision_swiglu_limit: f32 = 10,
    vision_rope_theta: f32 = 10000,
    vision_min_image_tokens: u32 = 16,
    vision_max_image_tokens: u32 = 8000,
    vision_max_video_tokens: u32 = 240000,
    // MiMo-ViT (src/mimo_vision.zig). Shares the qv_* geometry; attention is
    // GQA, and every block is full, or a ±window band over row-major or
    // column-major merge-unit order, with a per-head sink on the band blocks.
    mimo_vision: bool = false,
    mvit_kv_heads: u32 = 0,
    mvit_window: u32 = 0,
    mvit_sinks: bool = false,
    mvit_attn: [MAX_VISION_LAYERS]MimoVitAttn = @splat(.full),
    // Interleaved M-RoPE sections [t, h, w]; sum = rotary_dim/2 (e.g. [11,11,10]).
    mrope_section: [3]u32 = .{ 0, 0, 0 },
    mrope_interleaved: bool = false,
    // Qwen vision token ids (top-level config.json). image_token_id reuses the
    // shared field above (parsed generically at the image_token_id block).
    video_token_id: u32 = 0,
    vision_start_token_id: u32 = 0,
    vision_end_token_id: u32 = 0,

    // Dual head dimensions and KV sharing (MiMo global layers)
    global_head_dim: u32 = 0, // 0 = same as head_dim
    num_global_key_value_heads: u32 = 0, // 0 = same as num_key_value_heads

    attn_fused_qkv: bool = false, // checkpoint ships self_attn.q_k_v_proj = [q | k | v] rows
    has_final_norm: bool = true, // false when a hyper-connection mixer replaces model.norm

    // Tensor parallel CLI/env overrides (Cooler JACCL)
    tp: TpOverrides = .{},

    /// Copies `ModelConfig` without racing non-atomic loads over fields mutated live via atomics
    /// (`prefix_cache`, `expert_borrow_bytes`, `expert_lent_bytes`).
    pub fn snapshot(self: *const ModelConfig) ModelConfig {
        var out: ModelConfig = .{};
        inline for (@typeInfo(ModelConfig).@"struct".field_names) |name| {
            if (comptime std.mem.eql(u8, name, "prefix_cache")) {
                out.prefix_cache = self.prefix_cache.snapshot();
            } else if (comptime std.mem.eql(u8, name, "expert_borrow_bytes") or std.mem.eql(u8, name, "expert_lent_bytes")) {
                @field(out, name) = @atomicLoad(u64, &@field(self, name), .monotonic);
            } else {
                @field(out, name) = @field(self, name);
            }
        }
        return out;
    }
    /// How many keys ONE query reads during prefill at this prompt length: every
    /// served arch attends the whole prompt (dense causal).
    pub fn prefillAttnKeys(self: *const ModelConfig, seq: u64) u64 {
        _ = self;
        return seq;
    }

    pub fn isGlobalLayer(self: ModelConfig, layer_idx: u32) bool {
        if (!self.has_sliding_window) return true;
        if (self.has_explicit_layer_types and layer_idx < 128) {
            return self.layer_is_global[layer_idx];
        }
        if (self.sliding_window_pattern == 0) return true;
        // HF/mlx-lm convention: the GLOBAL layer closes each group —
        // global when `(idx + 1) % pattern == 0` (layers 5, 11, … for pattern 6).
        return (layer_idx % self.sliding_window_pattern) == self.sliding_window_pattern - 1;
    }

    /// Get effective head_dim for a layer (global layers may use global_head_dim).
    pub fn layerHeadDim(self: ModelConfig, layer_idx: u32) u32 {
        if (self.global_head_dim > 0 and self.isGlobalLayer(layer_idx)) {
            return self.global_head_dim;
        }
        return self.head_dim;
    }

    pub fn layerVHeadDim(self: ModelConfig, layer_idx: u32) u32 {
        if (self.global_v_head_dim > 0 and self.isGlobalLayer(layer_idx)) return self.global_v_head_dim;
        return if (self.v_head_dim > 0) self.v_head_dim else self.layerHeadDim(layer_idx);
    }

    pub fn layerHasAttnSinks(self: ModelConfig, layer_idx: u32) bool {
        return self.has_attn_sinks and
            (if (self.isGlobalLayer(layer_idx)) self.attn_sinks_global else self.attn_sinks_sliding);
    }

    /// Per-layer Q-head count (MiMo: sliding layers differ from global ones).
    /// Every other arch has uniform heads, so this falls back to
    /// num_attention_heads. KV heads follow layerKVHeads.
    pub fn layerNumHeads(self: ModelConfig, layer_idx: u32) u32 {
        if (self.has_per_layer_heads and layer_idx < 128 and self.num_attention_heads_per_layer[layer_idx] > 0) {
            return self.num_attention_heads_per_layer[layer_idx];
        }
        return self.num_attention_heads;
    }

    /// Get effective num_kv_heads for a layer.
    pub fn layerKVHeads(self: ModelConfig, layer_idx: u32) u32 {
        if (self.num_global_key_value_heads > 0 and self.isGlobalLayer(layer_idx)) {
            return self.num_global_key_value_heads;
        }
        return self.num_key_value_heads;
    }

    pub fn isLinearLayer(self: ModelConfig, layer_idx: u32) bool {
        if (self.full_attention_interval == 0) return false;
        return ((@as(u64, layer_idx) + 1) % @as(u64, self.full_attention_interval)) != 0;
    }

    /// The `partial_rotary_factor` the YaRN table covers (qwen4_exp has a single
    /// rope for the whole trunk).
    pub fn yarnPartial(self: *const ModelConfig) f32 {
        return self.partial_rotary_factor;
    }

    /// `int(head_dim × yarnPartial())` — the rotating slice of a head, i.e. the
    /// dims the YaRN frequency table covers (qwen4_exp: 256 × 0.25 = 64, whose
    /// 32 frequencies are what `mrope_section` [11,11,10] sums to).
    pub fn yarnRotaryDim(self: *const ModelConfig) u32 {
        const p = self.yarnPartial();
        if (!std.math.isFinite(p) or p <= 0.0) return 0;
        const scaled: f64 = @as(f64, @floatFromInt(self.head_dim)) * @as(f64, @floatCast(p));
        const max_u32: f64 = @floatFromInt(std.math.maxInt(u32));
        if (!std.math.isFinite(scaled) or scaled <= 0.0) return 0;
        if (scaled >= max_u32) return std.math.maxInt(u32);
        return @intFromFloat(scaled);
    }

    /// The longest sequence the rope can actually resolve. Plain:
    /// `max_position_embeddings`. YaRN: `original_max_position_embeddings ×
    /// factor` — the window HF and vLLM both derive `max_model_len` from — since
    /// a position past it aliases back inside the ramp. 0 = no rope-derived cap.
    /// The model's own bound, before `max_kv_tokens`: a refusal for a context above it names the window, `contextCap` is what a request may hold.
    pub fn contextWindow(self: *const ModelConfig) u32 {
        const declared = self.max_position_embeddings;
        if (!self.rope_yarn) return declared;
        const orig: f64 = @floatFromInt(self.yarn_orig_max_pos);
        const factor: f64 = @floatCast(self.yarn_factor);
        if (!std.math.isFinite(factor) or factor <= 0.0) return 0;
        const scaled: f64 = @floor(orig * factor);
        const max_u32: f64 = @floatFromInt(std.math.maxInt(u32));
        const window: u32 = if (!std.math.isFinite(scaled) or scaled <= 0.0)
            0
        else if (scaled >= max_u32)
            std.math.maxInt(u32)
        else
            @intFromFloat(scaled);
        return if (declared == 0) window else @min(window, declared);
    }

    /// The window held to `max_kv_tokens`.
    pub fn contextCap(self: *const ModelConfig) u32 {
        const base = self.heldToKvTokens(self.contextWindow());
        if (self.kv_offload_ssd_ctx_cap > 0 and self.kv_offload_ssd_ctx_cap < base) return self.kv_offload_ssd_ctx_cap;
        return base;
    }

    /// No request holds more than the tokens all the model's requests may hold together (`max_kv_tokens`).
    fn heldToKvTokens(self: *const ModelConfig, window: u32) u32 {
        if (self.max_kv_tokens == 0 or self.max_kv_tokens >= window) return window;
        return @intCast(self.max_kv_tokens);
    }

    /// How many layers hold an attention KV cache. A hybrid arch interleaves
    /// linear-attention layers, which carry a FIXED-SIZE recurrent state
    /// instead of a per-token cache — billing them as attention layers made
    /// the memory model charge a uniform arch's footprint for a model
    /// carrying a fraction of it.
    pub fn attnCacheLayerCount(self: *const ModelConfig) u32 {
        if (self.full_attention_interval == 0) return self.num_hidden_layers;
        return self.num_hidden_layers / self.full_attention_interval;
    }

    /// Dense (bf16) KV-cache bytes ONE token occupies across the whole model.
    /// The uniform `layers × 2 × kv_heads × head_dim` formula is wrong on a
    /// hybrid MLA arch in both terms: only `attnCacheLayerCount` layers cache
    /// at all, and MLA's key (nope+rope) is WIDER than its value. Every
    /// memory estimate that sizes a KV cache reads this one helper so the
    /// auto-context sizer and the prefill admission guard cannot disagree.
    /// Whether the prefill chunk is resolved per request (by the admission bill) instead of
    /// once at load: a long session's load-time reserve (and, ungated, the hot-cache ask) pins
    /// every ordinary prompt to a narrow rung.
    pub fn perRequestPrefillChunk(self: *const ModelConfig) bool {
        if (self.static_prefill_chunk != 0) return false;
        const f = arch_config.facts(self) orelse arch_config.Facts{};
        return self.longCtxGated() or self.swaRingTokens() > 0 or f.prefill_start_width != 0 or f.prefill_start_width_of != null;
    }

    /// The width a per-request arch's prefill starts at; only a chunk that no longer fits beside its
    /// KV steps down. GLM's native prefill paths are built for 2048 rows.
    pub fn prefillStartWidth(self: *const ModelConfig) u32 {
        if (arch_config.facts(self)) |f| {
            if (f.prefill_start_width_of) |of| return of(@import("chip.zig").chipBrand());
            if (f.prefill_start_width != 0) return f.prefill_start_width;
        }
        if (self.longCtxGated()) return 4096;
        if (self.swaRingTokens() > 0) return 2048;
        return std.math.maxInt(u32);
    }

    /// Dense bf16 bytes ONE token of layer `li`'s K and V occupy. Only correct
    /// to bill per layer on an arch whose layers really differ (mimo_v2's
    /// global/sliding split); `kvBytesPerToken` keeps the uniform formula
    /// everywhere else so no arch's number moves without its bytes moving.
    pub fn layerKvBytes(self: *const ModelConfig, li: u32) u64 {
        if (self.fact("latent_kv")) return if (self.isKvPerTokenLayer(li)) @as(u64, self.mla_kv_lora_rank) * 2 else 0;
        return @as(u64, self.layerKVHeads(li)) *|
            (@as(u64, self.layerHeadDim(li)) +| @as(u64, self.layerVHeadDim(li))) *| 2;
    }

    /// Rows a ringed sliding layer holds past its window before it compacts.
    /// The compaction is a real copy of the retained window, so the slack is
    /// what amortizes it over decode steps.
    pub const SWA_RING_SLACK: u64 = 512;

    /// Tokens a sliding layer's KV buffer retains, 0 when every layer stores
    /// the full sequence. Non-zero only where dropping the rows below the
    /// window is provably invisible: the layer's whole attention is the window,
    /// every mask builder is handed the TRIMMED length (`slidingViewFor`), and
    /// no in-kernel band reads absolute positions (the fused hd-256 kernel
    /// does, so an arch at that width never rings).
    pub fn swaRingTokens(self: *const ModelConfig) u64 {
        if (!self.fact("sliding_ring")) return 0;
        if (!self.has_sliding_window or self.sliding_window == 0) return 0;
        if (self.head_dim == 256) return 0;
        return @as(u64, self.sliding_window) + SWA_RING_SLACK;
    }

    /// Dense bytes of ringed sliding-layer storage ONE slot holds, whatever the
    /// context: the twin of `qsaRingBytes`, billed once per slot rather than
    /// per token. Kv-quantized like any other cache row, so callers scale it
    /// through `server.kvBytesPerTokenAtBits`.
    pub fn swaRingBytes(self: *const ModelConfig) u64 {
        const rows = self.swaRingTokens();
        if (rows == 0) return 0;
        return rows * self.slidingLayerKvBytesPerToken(self.num_hidden_layers);
    }

    /// Rows below the prompt end a ring checkpoint keeps past its window: the
    /// next turn's match lands a few tokens short of the prompt when the
    /// template re-renders the generation suffix (`prefill_plan.SSM_SNAPSHOT_BACKOFF`).
    pub const SWA_RING_CHECKPOINT_BACKOFF: u64 = prefix_policy.SWA_RING_CHECKPOINT_BACKOFF;

    /// Rows per sliding layer of the prompt-end restore point
    /// (`KVCache.ringCheckpoint`), 0 on an arch that does not ring.
    pub fn swaRingCheckpointTokens(self: *const ModelConfig) u64 {
        if (self.swaRingTokens() == 0) return 0;
        return @as(u64, self.sliding_window) + SWA_RING_CHECKPOINT_BACKOFF;
    }

    /// Dense bytes of one ring checkpoint (`prefix_cache.SLOT_RING_CHECKPOINTS` per slot,
    /// `RING_CHECKPOINT_MAX` per hot entry).
    pub fn swaRingCheckpointBytes(self: *const ModelConfig) u64 {
        return self.swaRingCheckpointTokens() * self.slidingLayerKvBytesPerToken(self.num_hidden_layers);
    }

    /// Dense bytes one CHUNK token stages in the ringed layers: a prefill chunk
    /// is written whole before the ring compacts down to its window, so the
    /// rows exist for the width of the forward and nothing else bills them.
    /// `max_layers` is how many of them coexist — `ringCompact` runs after the
    /// layer's view is built and the pre-compaction buffer lives until that
    /// view evaluates, so the prefill loop's eval cadence is the bound, the
    /// same one the linear-attention stream term applies to itself.
    pub fn swaStreamBytesPerToken(self: *const ModelConfig, max_layers: u64) u64 {
        if (self.swaRingTokens() == 0) return 0;
        return self.slidingLayerKvBytesPerToken(max_layers);
    }

    /// Dense per-token KV of the sliding layers, at most `max_layers` of them.
    fn slidingLayerKvBytesPerToken(self: *const ModelConfig, max_layers: u64) u64 {
        var total: u64 = 0;
        var seen: u64 = 0;
        var li: u32 = 0;
        while (li < self.num_hidden_layers and seen < max_layers) : (li += 1) {
            if (self.isGlobalLayer(li)) continue;
            total += self.layerKvBytes(li);
            seen += 1;
        }
        return total;
    }

    pub fn kvBytesPerToken(self: *const ModelConfig) u64 {
        if (arch_config.kvBytesPerToken(self)) |bytes| return bytes;
        if (self.fact("latent_kv")) return @as(u64, self.attnCacheLayerCount()) *| self.mla_kv_lora_rank *| 2;
        // A ringed arch pays per token only on its global layers; the sliding
        // half is `swaRingBytes`, a constant. Both halves land in the same
        // commit — billing the ring before the storage rings is an under-bill,
        // which ends in an uncatchable Metal OOM rather than a 400.
        if (self.swaRingTokens() > 0) {
            var total: u64 = 0;
            var li: u32 = 0;
            while (li < self.num_hidden_layers) : (li += 1) {
                if (self.isGlobalLayer(li)) total +|= self.layerKvBytes(li);
            }
            return total;
        }
        const widths: u64 = if (self.isMla())
            @as(u64, self.mla_qk_nope_head_dim) +| self.mla_qk_rope_head_dim +| self.mla_v_head_dim
        else
            2 *| @as(u64, self.head_dim);
        // MLA decompresses its latent to EVERY attention head before the write
        // (`mlaAttnWith` broadcasts the MQA rope key to `num_attention_heads`
        // and caches `[B, num_attention_heads, S, qk_dim]`), so its cache has
        // no grouping to save on — `num_key_value_heads` is the GQA question
        // and this arch never asks it. Equal on today's checkpoints, so the
        // spelling is invisible today and would UNDER-bill the first MLA
        // checkpoint that groups — the direction that ends in an uncatchable
        // Metal OOM rather than a 400.
        const heads: u64 = if (self.isMla())
            @as(u64, self.num_attention_heads)
        else
            @as(u64, self.num_key_value_heads);
        return @as(u64, self.attnCacheLayerCount()) *| heads *| widths *| 2;
    }

    /// Dense bf16 bytes of QSA indexer history ONE token occupies: the pooled
    /// blocks `[kv/ratio, idx_hd]` per full-attn layer. The raw keys are a fixed
    /// ring (`qsaRingBytes`, billed once per slot), not per token. Not
    /// kv-quantized. Zero on archs without an indexer. ONE copy; the billed width
    /// (copies + score bank) is `server.statePerTokenBilled`.
    pub fn qsaHistoryBytesPerToken(self: *const ModelConfig) u64 {
        if (self.indexer_budget == 0 or self.indexer_head_dim == 0) return 0;
        const n = @as(u64, self.attnCacheLayerCount());
        const ratio = @max(@as(u64, self.indexer_compress_ratio), 1);
        return n * self.qsaPooledRowBytes() / ratio;
    }

    /// One row of a layer's pooled indexer bank (one block of `indexer_compress_ratio` tokens), bf16.
    pub fn qsaPooledRowBytes(self: *const ModelConfig) u64 {
        return @as(u64, self.indexer_head_dim) * 2;
    }

    /// The raw indexer keys every live slot holds: `QSA_RING_ROWS` rows per
    /// full-attn layer, context-independent, billed once per slot.
    pub fn qsaRingBytes(self: *const ModelConfig) u64 {
        if (self.indexer_budget == 0 or self.indexer_head_dim == 0) return 0;
        const n = @as(u64, self.attnCacheLayerCount());
        const hd = @as(u64, self.indexer_head_dim);
        // Native GLM retains only the incomplete pool's key/gate pairs.
        if (self.fact("latent_kv")) return n * (@as(u64, self.indexer_compress_ratio) -| 1) * hd * 2 * 2;
        const rows = @as(u64, @intCast(@import("trunk.zig").QSA_RING_ROWS));
        return n * rows * hd * 2 * @as(u64, if (self.fact("latent_kv")) 2 else 1);
    }

    /// f32 bytes per token of the QSA block-score operand a live slot holds
    /// (`QsaEntryAccel.score_bank`). Never in an entry. Zero without an indexer.
    pub fn qsaScoreBankBytesPerToken(self: *const ModelConfig) u64 {
        if (self.fact("latent_kv")) return 0;
        if (self.indexer_budget == 0 or self.indexer_head_dim == 0) return 0;
        const heads = std.math.cast(c_int, self.indexer_n_heads);
        const dim = std.math.cast(c_int, self.indexer_head_dim);
        if (heads != null and dim != null and arch_config.scoreFusedFor(self, 1, heads.?, dim.?)) return 0;
        const n = @as(u128, self.attnCacheLayerCount());
        const hd = @as(u128, self.indexer_head_dim);
        const ratio = @max(@as(u128, self.indexer_compress_ratio), 1);
        return @intCast(@min((n * hd * 4) / ratio, std.math.maxInt(u64)));
    }

    /// Bytes one SSM checkpoint holds: recurrent state + conv window of every linear layer.
    /// The QSA key history is not here (it lands on the newest checkpoint only).
    pub fn ssmCheckpointBytes(self: *const ModelConfig) u64 {
        if (self.linear_num_value_heads == 0) return 0;
        const linear_layers: u64 = @as(u64, self.num_hidden_layers) -| self.attnCacheLayerCount();
        if (linear_layers == 0) return 0;
        const state = @as(u64, self.linear_num_value_heads) *|
            @as(u64, self.linear_value_head_dim) *| @as(u64, self.linear_key_head_dim) *| self.recurrentStateBytes();
        const conv_dim = (2 *| @as(u64, self.linear_num_key_heads) *| self.linear_key_head_dim) +|
            (@as(u64, self.linear_num_value_heads) *| self.linear_value_head_dim);
        const conv = @as(u64, self.linear_conv_kernel_dim) -| 1;
        return linear_layers *| (state +| (conv *| conv_dim *| 2));
    }

    /// Bytes of the per-position PLE conv window held in every SSM checkpoint when the model has a
    /// PLE layer. Kept separate from `ssmCheckpointBytes()` so callers that already account for it
    /// (e.g. `heldPointBytes`) do not double-count.
    pub fn pleCheckpointBytes(self: *const ModelConfig) u64 {
        if (self.ple_layer_idx < 0) return 0;
        return (@as(u64, self.ple_conv_kernel) -| 1) *| self.ngram_size *| self.hc_count *| self.hidden_size *| 2;
    }

    /// The one place that names the GatedDeltaNet state's storage dtype; the recurrence computes in f32 either way.
    /// Qwen's arm only: GLM's recurrent state is KDA, f32 by construction, and never reaches the GDN chain
    /// this speaks for.
    pub fn gdnStateDtype(self: *const ModelConfig) mlx.mlx_dtype {
        return if (self.gdn_state_f32) .float32 else .bfloat16;
    }

    /// Names a stored-state layout the weight files do not tell apart, for the SSD cache namespace; null
    /// is no GDN state. A restored state of the other width would be cast, and one written under a bf16
    /// gate continues differently, so neither is restored.
    pub fn cacheLayoutNamespace(self: *const ModelConfig) ?[]const u8 {
        if (arch_config.cacheLayoutNamespace(self)) |ns| return ns;
        if (self.linear_num_value_heads == 0 or self.fact("kda_state")) return null;
        return if (self.gdnStateDtype() == .float32) "gdn-f32-state-v1" else "gdn-gate-f32-v1";
    }

    /// The GatedDeltaNet decay gate's dtype, f32 whatever the state's width: a bf16 gate near one is
    /// exactly 1.0 and that head never forgets. GLM's gate is KDA's own and never reaches the GDN
    /// producers this speaks for.
    pub fn gdnGateDtype(self: *const ModelConfig) mlx.mlx_dtype {
        return if (self.fact("kda_state")) .bfloat16 else .float32;
    }

    /// Bytes one recurrent-state element holds on this arch. GLM's KDA state is f32 whatever
    /// `--qwen-gdn` says; every other linear arch follows it.
    fn recurrentStateBytes(self: *const ModelConfig) u64 {
        return if (self.fact("kda_state") or self.gdnStateDtype() == .float32) 4 else 2;
    }

    pub fn isMoe(self: *const ModelConfig) bool {
        return self.num_experts > 0;
    }

    pub fn expertLayerCount(self: *const ModelConfig) u32 {
        if (self.moe_layer_count) |n| return n;
        const end: u32 = if (self.last_moe_layer_excl) |e| e else self.num_hidden_layers;
        return end -| self.first_k_dense_replace;
    }

    /// True when the full-attention layers are Multi-head Latent Attention
    /// (compressed KV latent + low-rank Q), not plain GQA projections.
    pub fn isMla(self: *const ModelConfig) bool {
        return self.mla_kv_lora_rank > 0;
    }

    /// MLA query/key head dim = the non-positional part plus the rope part.
    /// This — not head_dim — is what the attention scale and the cached K's
    /// last dim are measured in.
    pub fn mlaQkHeadDim(self: *const ModelConfig) u32 {
        return self.mla_qk_nope_head_dim + self.mla_qk_rope_head_dim;
    }

    /// Which of fla's two KDA gate arms this checkpoint declares. A non-zero
    /// Qwen3.8-Flash-Next (`qwen4_exp`): a GDN + MoE trunk wrapped
    /// in hyper-connection residual streams, with the n-gram PLE and QSA.
    /// The context grid its round-cost table is measured on.
    pub fn costLayout(self: *const ModelConfig) arch_config.CostLayout {
        return (arch_config.facts(self) orelse arch_config.Facts{}).cost_layout;
    }

    pub fn fact(self: *const ModelConfig, comptime name: []const u8) bool {
        return arch_config.fact(self, name);
    }

    /// The buffer pool a streamed load parks beside the model between requests, billed in its ssd-budget ledger; 0 keeps
    /// the RAM-wide cap. The arch names the allocator and its size where they follow the load (`arch_config.expertPoolBytes`).
    pub fn expertPoolBytes(self: *const ModelConfig) u64 {
        return arch_config.expertPoolBytes(self);
    }

    /// Whether the load keeps each streamed expert's scale vectors in host memory once read, billed in the ssd-budget
    /// ledger (`arch_config.expertKeepsScales`).
    pub fn expertKeepsScales(self: *const ModelConfig) bool {
        return arch_config.expertKeepsScales(self);
    }

    pub fn engramOptions(self: *const ModelConfig) engram_store.Options {
        return engram_store.Options.resolve(self.engram_flags, .{
            .cache_rows = if (self.overrides.engram_cache_rows) |r| r.value() else null,
            .resident_scales = self.overrides.engram_resident_scales,
        }, self.engram_env);
    }

    /// Percent of the SSD read rate the expert prefetch may use: the launch flag, else the model setting, else the default.
    pub fn ssdPrefetchPct(self: *const ModelConfig) u8 {
        const mode = self.ssd_prefetch orelse return self.overrides.ssd_prefetch orelse default_ssd_prefetch;
        return switch (mode) {
            .pct => |p| p,
            // `auto` starts the adaptive credit at the plan's percent; the launch flag outranks the model setting.
            .auto => prefetch_plan.auto_start_pct,
        };
    }

    /// Whether the launch flag was `--ssd-prefetch auto` (the adaptive credit).
    pub fn ssdPrefetchAuto(self: *const ModelConfig) bool {
        return if (self.ssd_prefetch) |mode| mode == .auto else false;
    }

    /// Whether a streamed load runs the expert prefetch: any nonzero percent, or `--ssd-prefetch auto`
    /// (which starts at `prefetch_plan.auto_start_pct` and adapts).
    pub fn ssdPrefetchOn(self: *const ModelConfig) bool {
        return self.ssdPrefetchPct() > 0;
    }

    /// The unresolved `--expert-cache-bias` setting: the launch flag, else the model setting, else `off`.
    pub fn expertCacheBiasSetting(self: *const ModelConfig) model_settings_mod.ExpertCacheBias {
        return model_settings_mod.expert_cache_bias_flag orelse self.overrides.expert_cache_bias orelse .off;
    }

    /// The SSD prefix-cache layout discriminator for `--expert-cache-bias`: 0 where the layout does not bias picks
    /// or bias is off, `-bias` (strictly negative, in `[-2, 0)`) for auto-calibrated presets (`low|medium|high|max`)
    /// so auto profiles live in a namespace mathematically disjoint from every legal raw float in `[0, 2]`,
    /// `-(bias + 4)` (strictly below `-4`) for `auto`, whose target mean moves live and must never share
    /// cached picks with any pinned bracket, otherwise `+bias` (strictly positive) for explicit raw overrides.
    pub fn expertCacheBiasLayoutKey(self: *const ModelConfig) f32 {
        const traits = @import("arch/config.zig").expertStream(self);
        if (!traits.cache_bias) return 0;
        const bias = self.expertCacheBias();
        if (!(bias > 0)) return 0;
        if (traits.cache_bias_auto) {
            if (self.expertCacheBiasAdaptive()) return -(bias + 4.0);
            if (self.expertCacheBiasAuto()) return -bias;
        }
        return bias;
    }

    /// Whether per-layer router-gap auto calibration is active: true on arches with `traits.cache_bias_auto == true`
    /// for every active named preset (`low|medium|high|max|auto`), false for `off` and explicit raw float overrides (`.raw`).
    pub fn expertCacheBiasAuto(self: *const ModelConfig) bool {
        if (!@import("arch/config.zig").expertStream(self).cache_bias_auto) return false;
        return switch (self.expertCacheBiasSetting()) {
            .preset => |p| p != .off,
            .raw => false,
        };
    }

    /// Whether the adaptive target-mean controller runs: only the `auto` preset on arches with
    /// `traits.cache_bias_auto == true`.
    pub fn expertCacheBiasAdaptive(self: *const ModelConfig) bool {
        if (!@import("arch/config.zig").expertStream(self).cache_bias_auto) return false;
        return switch (self.expertCacheBiasSetting()) {
            .preset => |p| p == .auto,
            .raw => false,
        };
    }

    /// The cache-favoring pick's native router penalty (`--expert-cache-bias`): presets resolve per architecture,
    /// raw floats pass through in router units, `off` / `0` is exact.
    pub fn expertCacheBias(self: *const ModelConfig) f32 {
        return self.expertCacheBiasSetting().resolve(@import("arch/config.zig").cacheBiasScale(self));
    }

    /// The cache-favoring pick's effective native router penalty for this model's arch + layout: 0 when the layout's
    /// router does not bias picks (`ExpertStreamTraits.cache_bias == false`).
    pub fn effectiveExpertCacheBias(self: *const ModelConfig) f32 {
        const admission = @import("arch/config.zig");
        if (!admission.expertStream(self).cache_bias) return 0;
        return self.expertCacheBias();
    }

    /// Whether DeepSeek-V4.1 decodes on Sushi Cooler: the launch flag, else the model setting, else on.
    pub fn coolerChoice(self: *const ModelConfig) model_settings_mod.CoolerChoice {
        return model_settings_mod.CoolerChoice.resolve(self.cooler.flag != null, self.overrides.cooler);
    }

    /// Records who kept the load on MLX, which the one side decision reads (`cooler_side`).
    pub fn stampCooler(self: *ModelConfig) void {
        const choice = self.coolerChoice();
        @import("cooler_side.zig").stamp(self, choice.on, choice.source == .flag);
    }

    /// The context an auto boot serves when memory admits it, ahead of the margined memory ceiling; 0 = none.
    pub fn defaultContext(self: *const ModelConfig) u32 {
        const want = self.serve_defaults.context;
        const cap = self.contextCap();
        return if (want > 0 and cap > 0) @min(want, cap) else want;
    }

    /// The budget of a request that omits `max_tokens`, when `--max-tokens` is not given: the model's `max_tokens` setting,
    /// else the architecture's own; 0 = neither, and `request_policy.filledMaxTokens` takes the engine default.
    pub fn defaultMaxTokens(self: *const ModelConfig) u32 {
        return self.overrides.max_tokens orelse self.serve_defaults.max_tokens;
    }

    /// Does this load keep deepseek_v41's DSpark stages resident? They are its MTP head: `--mtp` under streaming.
    pub fn drafterOn(self: *const ModelConfig) bool {
        return arch_config.drafterOn(self);
    }

    /// Streaming is a CAPABILITY of the checkpoint's routed-expert banks, not of
    /// its precision: both the dense HF layout and an MLX pack's per-projection
    /// banks stream. The disk-side half of the answer is the discovery layout probe.
    pub fn supportsExpertStreaming(self: *const ModelConfig) bool {
        return !arch_config.expertStream(self).resident_only and expert_quant.isExpertStreamingArch(self.model_type) and
            self.expertLayerCount() > 0 and self.num_experts > 0 and
            self.num_experts_per_tok > 0 and self.hidden_size > 0 and self.moe_intermediate_size > 0;
    }

    pub fn tpSlicePlan(self: *const ModelConfig) !?@import("tp/slice_plan.zig").SlicePlan {
        const tp_slice = @import("tp/slice_plan.zig");
        const rs = try tp_slice.resolveRankSize(self.tp.rank, self.tp.size, self.tp.ibv_devices);
        if (rs.size <= 1) return null;
        if (comptime !@hasField(arch_config.Tag, "dsv41")) return error.SushiTpUnsupportedArch;
        const d = self.dsv41 orelse return error.SushiTpUnsupportedArch;
        return try tp_slice.SlicePlan.initWithVocab(rs.rank, rs.size, d.o_groups, d.moe_inter, d.vocab);
    }

    /// Test-only override for TP collective-shaping env vars hashed by `tpConfigDigest`.
    pub var tp_digest_env_for_test: ?struct {
        mb: ?[]const u8 = null,
        sp: ?[]const u8 = null,
        prof: ?[]const u8 = null,
        vprof: ?[]const u8 = null,
        ced: ?[]const u8 = null,
        logits_dtype: ?[]const u8 = null,
        composed: ?[]const u8 = null,
        tp_sum: ?[]const u8 = null,
        ordered_rs: ?[]const u8 = null,
        force_ring: ?[]const u8 = null,
        wired_limit_mb: ?u64 = null,
        wired_margin_gib: ?u64 = null,
        loop_ring_window: ?[]const u8 = null,
    } = null;

    /// 128-bit digest of model architecture, quantization, and TP-relevant serving options exchanged
    /// in the TP startup handshake so mismatched checkpoints or flags fail loudly at connect time.
    pub fn tpConfigDigest(self: *const ModelConfig) [16]u8 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update("sushi-tp-cfg-v1:");
        h.update(self.model_type);
        h.update(&.{0});
        const ov = if (comptime @import("builtin").is_test) tp_digest_env_for_test else null;
        const tp_sum_raw = if (ov) |o| o.tp_sum else if (std.c.getenv("SUSHI_TP_SUM")) |p| std.mem.sliceTo(p, 0) else null;
        const tp_sum_off: u64 = if (tp_sum_raw) |s| @intFromBool(std.ascii.eqlIgnoreCase(s, "off")) else 0;
        const ordered_rs_raw = if (ov) |o| o.ordered_rs else if (std.c.getenv("JACCL_ORDERED_RS")) |p| std.mem.sliceTo(p, 0) else null;
        const ordered_rs: u64 = if (ordered_rs_raw) |s|
            @intFromBool(!(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false")))
        else
            1;
        const force_ring: u64 = if (ov) |o| blk: {
            const raw = o.force_ring orelse break :blk 0;
            break :blk @intFromBool(std.mem.eql(u8, raw, "1"));
        } else blk: {
            const r1 = if (std.c.getenv("JACCL_RING")) |p| std.mem.eql(u8, std.mem.sliceTo(p, 0), "1") else false;
            const r2 = if (std.c.getenv("MLX_JACCL_RING")) |p| std.mem.eql(u8, std.mem.sliceTo(p, 0), "1") else false;
            break :blk @intFromBool(r1 or r2);
        };
        const bills_machine = @import("billing/machine.zig");
        const server_state = @import("server_state.zig");
        const wired_limit_mb: u64 = if (ov) |o|
            (o.wired_limit_mb orelse (bills_machine.wired_limit_mb_override.* orelse bills_machine.wireLimitsNow().iogpu_mb))
        else
            (bills_machine.wired_limit_mb_override.* orelse bills_machine.wireLimitsNow().iogpu_mb);
        const wired_limit_bytes: u64 = wired_limit_mb *| (1024 * 1024);
        const wired_margin_bytes: u64 = if (ov) |o|
            (if (o.wired_margin_gib) |gib| gib *| (1024 * 1024 * 1024) else server_state.staticWiredMarginBytes())
        else
            server_state.staticWiredMarginBytes();
        const loop_active: u64 = @intFromBool(self.loop.active);
        const loop_depth: u64 = if (self.loop.active) self.loop.depth else 1;
        const loop_core_start: u64 = if (self.loop.active) self.loop.core_start else 0;
        const loop_core_end: u64 = if (self.loop.active) self.loop.core_end else 0;
        const loop_digest: u64 = if (self.loop.active) self.loop.digest else 0;
        const loop_cd_omega: u64 = if (self.loop.active and self.loop.cd_omega != 0.0) @as(u32, @bitCast(self.loop.cd_omega)) else 0;
        const loop_cd_ref: u64 = if (self.loop.active) @backingInt(self.loop.cd_ref) else 0;
        const loop_exit_cos: u64 = if (self.loop.active) @as(u32, @bitCast(self.loop.exit_cos)) else 0;
        const loop_ring_window: u64 = if (self.loop.active) blk: {
            const raw = (if (ov) |o| o.loop_ring_window else null) orelse
                (if (std.c.getenv("SUSHI_LOOP_RING_WINDOW")) |p| std.mem.sliceTo(p, 0) else break :blk 0);
            const trimmed = std.mem.trim(u8, raw, " \t\r\n");
            if (trimmed.len == 0) break :blk 0;
            break :blk std.fmt.parseInt(u32, trimmed, 10) catch 0;
        } else 0;
        const trunk_quant_rate_enc: u64 = if (self.trunk_quant_rate) |r| @as(u64, r.n) + 1 else 0;
        const fields = [_]u64{
            self.num_hidden_layers,
            self.hidden_size,
            self.head_dim,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.vocab_size,
            self.moe_intermediate_size,
            self.num_experts,
            self.num_experts_per_tok,
            self.quant_bits,
            self.quant_group_size,
            @backingInt(self.quant_mode),
            self.quant_overrides_hash,
            @backingInt(self.expert_layout),
            @backingInt(self.expert_tile_order),
            self.expert_quant_rate.n,
            @backingInt(self.expert_quant_codebook),
            @backingInt(self.expert_quant_window),
            trunk_quant_rate_enc,
            self.drop_expert,
            @intFromBool(self.keeps_tower),
            @intFromBool(self.drafterOn()),
            self.max_concurrent,
            @intFromBool(self.adaptive_tp),
            @intFromBool(self.kv_offload_active),
            wired_limit_bytes,
            wired_margin_bytes,
            tp_sum_off,
            ordered_rs,
            force_ring,
            loop_active,
            loop_depth,
            loop_core_start,
            loop_core_end,
            loop_digest,
            loop_cd_omega,
            loop_cd_ref,
            loop_exit_cos,
            loop_ring_window,
        };
        for (fields) |v| h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, v)));
        if (comptime @hasField(arch_config.Tag, "dsv41")) {
            if (self.dsv41) |d| {
                const mb_raw = if (ov) |o| o.mb else if (std.c.getenv("SUSHI_DSV41_TP_MICROBATCH")) |p| std.mem.sliceTo(p, 0) else null;
                const sp_raw = if (ov) |o| o.sp else if (std.c.getenv("SUSHI_DSV41_TP_SP_INDEXER")) |p| std.mem.sliceTo(p, 0) else null;
                const ced_raw = if (ov) |o| o.ced else if (std.c.getenv("SUSHI_DSV41_CED_CP_STRIDE")) |p| std.mem.sliceTo(p, 0) else null;
                const logits_dt_raw = if (ov) |o| o.logits_dtype else if (std.c.getenv("SUSHI_DS41_TP_LOGITS_DTYPE")) |p| std.mem.sliceTo(p, 0) else null;
                const composed_raw = if (ov) |o| o.composed else if (std.c.getenv("SUSHI_DSV41_COMPOSED")) |p| std.mem.sliceTo(p, 0) else null;
                const p_raw = if (ov) |o| o.prof else if (std.c.getenv("SUSHI_DSV41_PREFILL_PROFILE")) |p| std.mem.sliceTo(p, 0) else null;
                const v_raw = if (ov) |o| o.vprof else if (std.c.getenv("SUSHI_DSV41_VERIFY_PROFILE")) |p| std.mem.sliceTo(p, 0) else null;
                const p_on = if (p_raw) |raw| (raw.len > 0 and raw[0] != '0') else false;
                const v_on = if (v_raw) |raw| (raw.len > 0 and raw[0] != '0') else false;
                const prof_bits: u64 = @as(u64, @intFromBool(p_on)) | (@as(u64, @intFromBool(v_on)) << 1);
                const logits_dt_code: u64 = if (logits_dt_raw) |s| blk: {
                    if (std.mem.eql(u8, s, "bf16") or std.mem.eql(u8, s, "bfloat16")) break :blk 2;
                    if (std.mem.eql(u8, s, "f16") or std.mem.eql(u8, s, "float16")) break :blk 3;
                    break :blk 1;
                } else 1;
                const composed_on: u64 = if (composed_raw) |raw| @intFromBool(raw.len > 0 and raw[0] != '0') else 0;
                const mb_on: u64 = if (mb_raw) |raw| blk: {
                    const s = std.mem.trim(u8, raw, " \t\r\n");
                    break :blk @intFromBool(!(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false")));
                } else 1;
                const sp_mode: u64 = if (sp_raw) |raw| blk: {
                    const s = std.mem.trim(u8, raw, " \t\r\n");
                    if (s.len == 0) break :blk 2;
                    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "true")) break :blk 1;
                    break :blk 0;
                } else 2;
                const ced_split_enc: u64 = if (d.cedSplit()) |sp| @as(u64, sp) + 1 else 0;
                const ced_stride: u64 = d.cedCheckpointStrideWith(ced_raw);
                const df = [_]u64{
                    d.layers,
                    d.dim,
                    d.heads,
                    d.o_groups,
                    d.moe_inter,
                    d.experts,
                    d.top_k,
                    d.vocab,
                    d.n_mtp,
                    d.engram.n,
                    d.dspark.block,
                    d.dspark.n_targets,
                    @intFromBool(self.expert_resident),
                    @intFromBool(self.static_ledger != null),
                    mb_on,
                    sp_mode,
                    prof_bits,
                    ced_split_enc,
                    ced_stride,
                    logits_dt_code,
                    composed_on,
                };
                for (df) |v| h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, v)));
            }
        }
        var full: [32]u8 = undefined;
        h.final(&full);
        return full[0..16].*;
    }

    /// The routed-expert geometry every streamed store, cache and bill reads, returning
    /// `error.InvalidExpertGeometry` if any geometry count exceeds `u16`.
    pub fn checkedExpertGeometry(self: *const ModelConfig) error{InvalidExpertGeometry}!expert_quant.Geometry {
        const layers = std.math.cast(u16, self.num_hidden_layers) orelse return error.InvalidExpertGeometry;
        const experts = std.math.cast(u16, self.num_experts) orelse return error.InvalidExpertGeometry;
        const first_moe = std.math.cast(u16, self.first_k_dense_replace) orelse return error.InvalidExpertGeometry;
        var inter = self.moe_intermediate_size;
        var tp_moe: ?expert_quant.TpMoeSlice = null;
        if (self.tpSlicePlan() catch null) |pl| {
            if (pl.moeRange()) |mr| {
                inter = (mr.hi - mr.lo) * 128;
                tp_moe = .{ .lo = mr.lo, .hi = mr.hi, .grains = pl.moe_grains };
            } else |_| {}
        }
        return .{
            .layers = layers,
            .experts = experts,
            .hidden = if (self.expert_hidden != 0) self.expert_hidden else self.hidden_size,
            .fused_prefix = self.expert_key_prefix orelse "model.language_model.layers.",
            .union_within_cache = self.expert_union_within_cache,
            .intermediate = inter,
            .first_moe_layer = first_moe,
            .last_moe_layer_excl = self.last_moe_layer_excl,
            .moe_layer_count = if (self.moe_layer_count) |n| (std.math.cast(u16, n) orelse return error.InvalidExpertGeometry) else null,
            .exl3_n = self.expert_quant_rate.n,
            .exl3_rates = self.expert_quant_rates,
            .tile_order = self.expert_tile_order,
            .shape = self.expert_shape,
            .drop_n = self.drop_expert,
            .tp_moe_slice = tp_moe,
        };
    }

    /// The routed-expert geometry every streamed store, cache and bill reads.
    pub fn expertGeometry(self: *const ModelConfig) expert_quant.Geometry {
        if (self.checkedExpertGeometry()) |g| return g else |_| {}
        var inter = self.moe_intermediate_size;
        var tp_moe: ?expert_quant.TpMoeSlice = null;
        if (self.tpSlicePlan() catch null) |pl| {
            if (pl.moeRange()) |mr| {
                inter = (mr.hi - mr.lo) * 128;
                tp_moe = .{ .lo = mr.lo, .hi = mr.hi, .grains = pl.moe_grains };
            } else |_| {}
        }
        return .{
            .layers = std.math.cast(u16, self.num_hidden_layers) orelse std.math.maxInt(u16),
            .experts = std.math.cast(u16, self.num_experts) orelse std.math.maxInt(u16),
            .hidden = if (self.expert_hidden != 0) self.expert_hidden else self.hidden_size,
            .fused_prefix = self.expert_key_prefix orelse "model.language_model.layers.",
            .union_within_cache = self.expert_union_within_cache,
            .intermediate = inter,
            .first_moe_layer = std.math.cast(u16, self.first_k_dense_replace) orelse std.math.maxInt(u16),
            .last_moe_layer_excl = self.last_moe_layer_excl,
            .moe_layer_count = if (self.moe_layer_count) |n| std.math.cast(u16, n) else null,
            .exl3_n = self.expert_quant_rate.n,
            .exl3_rates = self.expert_quant_rates,
            .tile_order = self.expert_tile_order,
            .shape = self.expert_shape,
            .drop_n = self.drop_expert,
            .tp_moe_slice = tp_moe,
        };
    }

    /// Routed experts a layer that can still be picked.
    pub fn keptExperts(self: *const ModelConfig) u32 {
        return self.num_experts -| self.drop_expert;
    }

    /// What `--drop-expert` asks of this model's pack.
    pub fn expertDropRequest(self: *const ModelConfig) @import("expert_usage.zig").Request {
        return .{
            .n = self.drop_expert,
            .layers = self.expertLayerCount(),
            .first_layer = std.math.cast(u16, self.first_k_dense_replace) orelse std.math.maxInt(u16),
            .experts = self.num_experts,
            .top_k = self.num_experts_per_tok,
        };
    }

    /// Dense banks on archs without a resident BF16 arm and raw individual experts require the streaming loader.
    /// An EXL3 bank is a self-describing quantized weight the resident kernels
    /// read as they are, whatever the trunk's own width says.
    pub fn expertStreamingRequired(self: *const ModelConfig) bool {
        const facts = arch_config.facts(self) orelse arch_config.Facts{};
        if (arch_config.expertStream(self).resident_only) return false;
        if (facts.streams_experts) return true;
        if (self.expert_layout == .exl3_k4) return false;
        if (!self.supportsExpertStreaming()) return false;
        if (self.expert_layout == .mxfp4_individual or self.expert_layout == .mxfp4_w123) return true;
        return self.quant_bits == 0 and !facts.resident_bf16;
    }

    /// A MiMo checkpoint keeps its trunk in the source FP8 layout beside source
    /// MXFP4 or EXL3 experts, so both take the source loader.
    pub fn expertDecode(self: *const ModelConfig) expert_exl3.Decode {
        return .{ .codebook = self.expert_quant_codebook, .window = self.expert_quant_window, .table = self.expert_quant_table };
    }

    /// Routed-expert decoder for the MTP head: `mtp_expert_quant` when present, else `expertDecode()`.
    pub fn mtpExpertDecode(self: *const ModelConfig) expert_exl3.Decode {
        if (self.mtp_expert_quant) |m| {
            return .{ .codebook = m.codebook, .window = m.window, .table = m.table };
        }
        return self.expertDecode();
    }

    /// Shallow copy whose routed-expert quantization fields follow `mtp_expert_quant` when set.
    /// Used when validating or binding the MTP head's own MoE layer.
    pub fn withMtpExpertQuant(self: ModelConfig) ModelConfig {
        var out = self;
        if (self.mtp_expert_quant) |m| {
            out.expert_quant_rate = m.rate;
            out.expert_quant_codebook = m.codebook;
            out.expert_quant_window = m.window;
            out.expert_quant_table = m.table;
            out.expert_quant_rates = m.rates;
            out.expert_tile_order = m.tile_order;
        }
        return out;
    }

    /// The long-context blast-radius predicate: every long-context mechanism (KV
    /// reservation, pad-waste cap, checkpoint thinning, admission terms, chunk bar) was
    /// measured on qwen4_exp only, so they are opt-in by arch. Never hand-roll it at a site.
    pub fn longCtxGated(self: *const ModelConfig) bool {
        return self.fact("long_ctx_gated");
    }

    /// Does admission credit the hot cache and evict it to admit a prefill? One predicate for the
    /// connection thread's credits and the inference thread's eviction pass. A ringed arch joins:
    /// its warm credit is the global layers' rows alone, the ring is billed whole. GLM joins: its
    /// context is sized with no cache reserve.
    pub fn admissionEvictsHotCache(self: *const ModelConfig) bool {
        return self.longCtxGated() or self.swaRingTokens() > 0 or self.fact("evicts_hot_cache");
    }

    /// Does a request reserve its whole cache capacity up front instead of
    /// growing +25% at a time? Narrower than `longCtxGated`: a ringed arch
    /// joins because its per-token KV is nine layers of a 48-layer trunk, so a
    /// mid-prefill grow duplicates gigabytes the bill never modelled — but
    /// none of the other long-context mechanisms come with it.
    pub fn reservesKvCapacity(self: *const ModelConfig) bool {
        return self.longCtxGated() or self.swaRingTokens() > 0;
    }

    /// Layers `kvBytesPerToken` is the sum over. Every caching layer normally;
    /// on a ringed arch only the GLOBAL ones, because the sliding half stores a
    /// window rather than the sequence. Dividing the per-token bill by every
    /// caching layer under-bills a ringed arch by 48/9.
    pub fn kvPerTokenLayerCount(self: *const ModelConfig) u32 {
        if (self.swaRingTokens() == 0) return self.attnCacheLayerCount();
        if (!self.has_sliding_window or self.sliding_window_pattern == 0) return self.num_hidden_layers;
        if (!self.has_explicit_layer_types) return self.num_hidden_layers / self.sliding_window_pattern;
        const explicit_end: u32 = @min(self.num_hidden_layers, 128);
        var n: u32 = 0;
        var li: u32 = 0;
        while (li < explicit_end) : (li += 1) {
            if (self.layer_is_global[li]) n += 1;
        }
        if (self.num_hidden_layers > 128) {
            n += self.num_hidden_layers / self.sliding_window_pattern - 128 / self.sliding_window_pattern;
        }
        return n;
    }

    /// Does layer `li` carry a share of `kvBytesPerToken`? The per-layer twin
    /// of `kvPerTokenLayerCount`, so a window count and a total cannot drift.
    pub fn isKvPerTokenLayer(self: *const ModelConfig, li: u32) bool {
        if (self.swaRingTokens() > 0) return self.isGlobalLayer(li);
        return !self.isLinearLayer(li);
    }

    pub fn batchedEffectiveKvLen(self: *const ModelConfig, kv: u32, gather_on: bool, gather_min_kv: u32) u32 {
        if (!self.longCtxGated() or !gather_on) return kv;
        if (kv <= gather_min_kv) return kv;
        const cap = self.indexer_budget + self.indexer_compress_ratio;
        if (cap == 0) return kv;
        return @min(kv, cap);
    }

    /// SSD-first prefix cache arch predicate: the long-context gate, or an arch whose requests own their state and so
    /// restore from the SSD tier alone (`Facts.ssd_first_capable`).
    pub fn ssdFirstCapable(self: *const ModelConfig) bool {
        return self.longCtxGated() or self.fact("ssd_first_capable");
    }

    /// True when per-request SSM/conv cache entries must exist: hybrid
    /// recurrence (GDN). Shared by Trunk.init and the scheduler's per-slot
    /// allocation — the two predicates MUST agree or slots crash on a null
    /// `ctx.ssm_entries`.
    pub fn needsSsmEntries(self: *const ModelConfig) bool {
        if (self.fact("kda_state")) return false; // the state belongs to the request
        return self.full_attention_interval > 0;
    }

    pub const NgramTableSource = enum { quantized, bf16_override, bf16_streamed };

    /// The override outranks the layout; only the HF bf16 checkpoint carries the table
    /// as bf16 shards — a streamed quantized pack still reads its own `ngram_table.bin`.
    pub fn ngramTableSource(self: *const ModelConfig) NgramTableSource {
        if (self.ngram_bf16_dir != null) return .bf16_override;
        if (self.expert_streaming and self.expert_layout == .bf16_fused) return .bf16_streamed;
        return .quantized;
    }

    pub fn mergeEosTokens(self: *ModelConfig, ids: []const u32) void {
        for (ids) |id| if (!self.isEosToken(id)) self.addEosToken(id);
    }

    /// Resolves the stops a checkpoint's config files do not list, once the tokenizer is loaded.
    pub fn mergeTokenizerStops(self: *ModelConfig, tok: *const tokenizer_mod.Tokenizer) void {
        if (self.turn_opener.len > 0) self.stopAtTurnOpener(tok.specialTokenId(self.turn_opener));
    }

    /// A reply never holds a second assistant turn, so its opener ends the reply like an eos id.
    pub fn stopAtTurnOpener(self: *ModelConfig, id: ?u32) void {
        if (id) |i| self.mergeEosTokens(&.{i});
    }

    pub fn addEosToken(self: *ModelConfig, id: u32) void {
        if (self.num_eos_tokens < self.eos_token_ids.len) {
            self.eos_token_ids[self.num_eos_tokens] = id;
            self.num_eos_tokens += 1;
        }
    }

    /// SDPA softmax scale: 1/sqrt(query_pre_attn_scalar).
    pub fn attnScale(self: *const ModelConfig) f32 {
        return 1.0 / @sqrt(@as(f32, @floatFromInt(self.query_pre_attn_scalar)));
    }

    /// The head width the PREFILL SCORE tensor is actually built at. Normally
    /// `head_dim`, but an arch can score at a different width than it stores
    /// values at (an MLA q.k can contract over nope+rope widths while
    /// `head_dim` stays the value width) — reading `head_dim` there puts such
    /// an arch under the `<= 128` "fused SDPA covers it" early-out, so the
    /// score budget that exists for exactly this materializing path never
    /// applies. A new arch scoring wider than it stores adds its arm here.
    pub fn prefillScoreHeadDim(self: *const ModelConfig) u32 {
        // DeepSeek scores only each row's picked keys, billed in its own transient: no dense sheet narrows its chunk.
        if (self.fact("scores_picked_keys")) return 0;
        if (self.isMla()) return self.mlaQkHeadDim();
        return self.head_dim;
    }

    /// Whether a chat request that names NO thinking preference should render
    /// with thinking on. Our server always passes `enable_thinking` explicitly,
    /// so a template whose own default is 'on' is silently overridden to off
    /// for every client that omits the field — the vendor's default mode
    /// becomes unreachable without a vendor-specific flag. An EXPLICIT request
    /// value always outranks this (see `request_policy.resolveEnableThinking`); it
    /// only fills a silent request.
    ///
    /// First the checkpoint's OWN declaration
    /// (`generation_config.json` -> `default_chat_template_kwargs.enable_thinking`),
    /// then the per-arch allowlist below, which stays opt-in and only where the
    /// vendor documents thinking-on AND the shipped template agrees — never
    /// inferred from "the template mentions enable_thinking".
    pub fn defaultEnableThinking(self: *const ModelConfig) bool {
        const snap = effort_mod.snapshot();
        return self.defaultEnableThinkingIn(&snap);
    }

    pub fn defaultEnableThinkingIn(self: *const ModelConfig, snap: *const effort_mod.Snapshot) bool {
        if (effort_mod.thinkFlagArmIn(snap, self.model_type)) |arm| return arm.effort != .off;
        // The operator's default word outranks the checkpoint's declaration, as a flag does.
        if (effort_mod.fileDefaultIn(snap, self.model_type)) |e| return e != .off;
        // The checkpoint's own declared default outranks the arch allowlist:
        // it is the model author speaking, not our guess about the family.
        if (self.gen_enable_thinking) |v| return v;
        return (arch_config.facts(self) orelse return false).thinks_by_default;
    }

    /// Fill still-null sampling recommendations with the FAMILY's documented
    /// upstream defaults. Community re-quants/distills routinely ship no
    /// generation_config.json (omitted fields then resolve to the hardcoded
    /// 1.0/1.0/off — full untruncated tail sampling on a 4-bit MoE, which
    /// degenerates into word salad). When resolution relies on per-arch
    /// defaults a minimal checkpoint may omit, fill them explicitly.
    ///
    /// Deliberately fills ONLY the truncation knobs (top_k/top_p — what keeps
    /// the tail out of the sample space), never temperature: a null temp stays
    /// the neutral 1.0, and explicit request/flag/file values always win
    /// (this runs AFTER generation_config.json parse, nulls only).
    pub fn applyFamilySamplingDefaults(self: *ModelConfig) void {
        arch_config.samplingDefaults(self);
    }

    pub fn isEosToken(self: *const ModelConfig, id: u32) bool {
        for (self.eos_token_ids[0..self.num_eos_tokens]) |eos| {
            if (id == eos) return true;
        }
        return false;
    }

    pub fn eosTokenSlice(self: *const ModelConfig) []const u32 {
        return self.eos_token_ids[0..self.num_eos_tokens];
    }

    /// Free the allocator-owned fields (`ngram_table_path`, allocPrint'd by
    /// `parseConfig`; `expert_source_dir` of a streamed checkpoint; `ngram_bf16_dir`
    /// from the env override); everything else is plain data or a borrowed slice.
    /// Every `destroy` of a parsed config pairs with this, or a qwen4 load leaks the
    /// path. Idempotent.
    pub fn deinit(self: *ModelConfig, allocator: std.mem.Allocator) void {
        if (self.ngram_table_path) |p| allocator.free(p);
        self.ngram_table_path = null;
        if (self.expert_source_dir) |p| allocator.free(p);
        self.expert_source_dir = null;
        if (self.ngram_bf16_dir) |p| allocator.free(p);
        self.ngram_bf16_dir = null;
        if (self.pack_revision) |*r| r.deinit(allocator);
        self.pack_revision = null;
    }
};

/// The architectures this build serves. Every other `model_type` is refused
/// by name at the loader, so the inherited forwards behind it are unreachable.
pub const served_model_types = registry.registered_model_types;

/// The arm a request naming no effort takes when `--think` is not given: its family table's default word. A Qwen
/// checkpoint that declares thinking off keeps no default word unless the file names one.
fn tableDefaultArm(config: *const ModelConfig, snap: *const effort_mod.Snapshot) ?effort_mod.EffortArm {
    const family = effort_mod.Family.of(config.model_type) orelse return null;
    const edits = snap[@backingInt(family)];
    if (edits.default == null and config.fact("thinking_off_checkpoint") and config.gen_enable_thinking == false) return null;
    const t = effort_mod.merge(family, edits);
    const row = t.row(t.default);
    return .{ .effort = t.default, .budget = row.cap, .sends = row.sends };
}

fn defaultArm(config: *const ModelConfig, snap: *const effort_mod.Snapshot) ?effort_mod.EffortArm {
    return effort_mod.thinkFlagArmIn(snap, config.model_type) orelse tableDefaultArm(config, snap);
}

/// The thinking cap of a request naming no effort: its default word's (`--think`'s, else the table's); -1 = none.
pub fn defaultThinkBudget(config: *const ModelConfig) i32 {
    const snap = effort_mod.snapshot();
    return defaultThinkBudgetIn(config, &snap);
}

pub fn defaultThinkBudgetIn(config: *const ModelConfig, snap: *const effort_mod.Snapshot) i32 {
    const arm = defaultArm(config, snap) orelse return -1;
    return arm.budget orelse -1;
}

pub fn defaultEffortWord(config: *const ModelConfig) ?[]const u8 {
    const snap = effort_mod.snapshot();
    return defaultEffortWordIn(config, &snap);
}

pub fn defaultEffortWordIn(config: *const ModelConfig, snap: *const effort_mod.Snapshot) ?[]const u8 {
    return if (defaultArm(config, snap)) |arm| @tagName(arm.effort) else null;
}

/// What the template's `reasoning_effort` receives for a request naming no effort (`effort.templateValue`); an `off`
/// default sends nothing, so a request it does not keep off renders no level it did not ask for.
pub fn defaultTemplateEffort(config: *const ModelConfig) ?[]const u8 {
    const snap = effort_mod.snapshot();
    return defaultTemplateEffortIn(config, &snap);
}

pub fn defaultTemplateEffortIn(config: *const ModelConfig, snap: *const effort_mod.Snapshot) ?[]const u8 {
    const arm = defaultArm(config, snap) orelse return null;
    return if (arm.effort == .off) null else effort_mod.templateValue(arm);
}

/// The default word (`--think`'s, else the table's) is `off`.
pub fn defaultEffortIsOff(config: *const ModelConfig, snap: *const effort_mod.Snapshot) bool {
    const arm = defaultArm(config, snap) orelse return false;
    return arm.effort == .off;
}

/// The word a request naming no effort runs at (`/v1/models` `default_reasoning_effort`).
pub fn defaultReasoningEffort(config: *const ModelConfig) ?[]const u8 {
    const snap = effort_mod.snapshot();
    const arms = effort_mod.servedArmsIn(&snap, config.model_type) orelse return null;
    if (defaultEffortWordIn(config, &snap)) |w| return w;
    if (!config.defaultEnableThinkingIn(&snap)) return "off";
    // Silence renders the cheapest thinking level (`chat.qwen38EffortFor`).
    for (arms.slice()) |a| if (a.effort != .off and effort_mod.isListed(a)) return @tagName(a.effort);
    return null;
}

pub fn isServedArch(model_type: []const u8) bool {
    for (served_model_types) |t| {
        if (std.mem.eql(u8, model_type, t)) return true;
    }
    return false;
}

/// The arch gate, also run at the top of a server load so its refusal lands before the listener serves.
pub fn archGate(config: *const ModelConfig) error{ArchitectureUnsupported}!void {
    var buf: [384]u8 = undefined;
    const line = archGateLine(&buf, config) orelse return;
    log.err("{s}\n", .{line});
    return error.ArchitectureUnsupported;
}

/// The arch gate's refusal of `config`, null when its arch is served.
pub fn archGateLine(buf: []u8, config: *const ModelConfig) ?[]const u8 {
    if (arch_config.tagOf(config) != null) return null;
    return std.fmt.bufPrint(buf, "model_type \"{s}\" is not served by this build (" ++ arch_config.gate_text ++ " only)", .{config.model_type}) catch "this model_type is not served by this build (" ++ arch_config.gate_text ++ " only)";
}

/// From this size a tensor is read into its own mapping that MLX imports without a copy;
/// below it, the scratch copy into a fresh MLX buffer costs less than a page per tensor.
pub var import_min_bytes: usize = 1 << 20;

pub var owned_bytes: std.atomic.Value(u64) = .init(0);

pub var refused_imports: std.atomic.Value(u64) = .init(0);
