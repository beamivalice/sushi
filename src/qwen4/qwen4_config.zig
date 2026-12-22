const std = @import("std");
const arch_config = @import("../arch/config.zig");
const qwen4_config = @import("qwen4_config.zig");
const expectError = @import("../test_expect.zig").expectError;
const mlx = @import("../tensor.zig");
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const sushi_trellis = @import("sushi_trellis");
const qwen4_exp = @import("qwen4_exp.zig");
const ModelConfig = model_mod.ModelConfig;
const fixtures = @import("qwen4_fixtures.zig");
const QWEN4_GOOD_FIELDS = fixtures.good_fields;
const QWEN4_SHIPPED = fixtures.shipped;
const QWEN4_YARN = fixtures.yarn;
const cfgF32 = model_parse.cfgF32;
const cfgField = model_parse.cfgField;
const cfgInt = model_parse.cfgInt;
const loadWeightsStreaming = model_weights.loadWeightsStreaming;
const parseConfigFromJson = model_parse.parseConfigFromJson;
const qwen4CaseJson = fixtures.caseJson;
const setConfigOverrides = model_parse.setConfigOverrides;
const streamingResidentSplit = model_weights.streamingResidentSplit;
const testing = std.testing;

/// One qwen4_exp integer bound, read strictly: wrong-typed or negative refuses.
pub fn qwen4ConfigU64(cfg_obj: std.json.ObjectMap, key: []const u8) !?u64 {
    const v = cfg_obj.get(key) orelse return null;
    if (v != .integer or v.integer < 0) return error.InvalidQwen4ConfigField;
    return @intCast(v.integer);
}

pub fn qwen4ConfigU32(cfg_obj: std.json.ObjectMap, key: []const u8) !?u32 {
    const v = try qwen4ConfigU64(cfg_obj, key) orelse return null;
    if (v > std.math.maxInt(u32)) return error.InvalidQwen4ConfigField;
    return @intCast(v);
}

fn isQwen4MoeType(root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) bool {
    for ([_]std.json.ObjectMap{ root, cfg_obj }) |obj| {
        if (obj.get("model_type")) |v| if (v == .string) {
            if (std.mem.eql(u8, v.string, "qwen4_moe") or std.mem.eql(u8, v.string, "qwen4_moe_text")) return true;
        };
    }
    return false;
}

/// Derive a uniform periodic full-attention cadence directly from `cfg_obj["layer_types"]`
/// (e.g. Qwen4's `"linear_attention"` / `"indexed_attention"` array when `full_attention_interval` is omitted).
/// Validates length == `num_hidden_layers` and rejects unknown layer-type names rather than truncating at 128.
fn deriveFullAttentionInterval(cfg_obj: std.json.ObjectMap, num_hidden_layers: u32) !?u32 {
    const lt_val = cfg_obj.get("layer_types") orelse return null;
    if (lt_val != .array) return error.InvalidQwen4ConfigField;
    const items = lt_val.array.items;
    if (items.len != num_hidden_layers or num_hidden_layers == 0) return error.InvalidQwen4Geometry;
    var first_global: ?usize = null;
    for (items, 0..) |item, i| {
        if (item != .string) return error.InvalidQwen4ConfigField;
        const is_global = std.mem.eql(u8, item.string, "full_attention") or
            std.mem.eql(u8, item.string, "indexed_attention");
        if (!is_global and !std.mem.eql(u8, item.string, "linear_attention")) {
            return error.InvalidQwen4ConfigField;
        }
        if (is_global and first_global == null) first_global = i;
    }
    const first = first_global orelse return null;
    const interval = first + 1;
    for (items, 0..) |item, i| {
        const is_global = std.mem.eql(u8, item.string, "full_attention") or
            std.mem.eql(u8, item.string, "indexed_attention");
        if (is_global != ((i + 1) % interval == 0)) return null;
    }
    return @intCast(interval);
}

/// The Qwen4 (`qwen4_exp` / `qwen4_moe`) part of the parse: the folded-norm trunk defaults, hyper-connections, PLE, QSA and the vision tower.
pub fn parseFamily(config: *ModelConfig, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    const is_moe = isQwen4MoeType(root, cfg_obj);
    config.model_type = if (is_moe) "qwen4_moe" else "qwen4_exp";
    config.weight_prefix = "language_model.model";
    config.norm_has_offset = false; // the converter folds every (1 + w) norm
    config.has_final_norm = false; // hyper_connection_mixer replaces model.norm
    config.scale_embeddings = false;
    config.has_pre_ff_norm = false;
    config.has_qk_norm = true;
    config.hidden_act = .silu;
    config.has_sliding_window = false;
    config.attn_output_gate = true;
    config.kda_sigmoid_out_gate = !is_moe; // qwen4_exp defaults to sigmoid; qwen4_moe defaults to silu unless output_gate_type overrides
    if (cfgField(cfg_obj, "output_gate_type")) |v| {
        if (v != .string) return error.InvalidQwen4ConfigField;
        if (std.mem.eql(u8, v.string, "sigmoid")) {
            config.kda_sigmoid_out_gate = true;
        } else if (std.mem.eql(u8, v.string, "silu")) {
            config.kda_sigmoid_out_gate = false;
        } else {
            return error.InvalidQwen4ConfigField;
        }
    }
    if (config.full_attention_interval == 0 and config.has_explicit_layer_types) {
        if (try deriveFullAttentionInterval(cfg_obj, config.num_hidden_layers)) |interval| {
            config.full_attention_interval = interval;
        }
    }
    config.rope_scaling_factor = 1.0;
    config.rope_local_base_freq = config.rope_theta;
    if (cfg_obj.get("query_pre_attn_scalar") == null) {
        config.query_pre_attn_scalar = config.head_dim;
    }
    config.hc_count = 4;
    config.hc_lowrank = 320;
    config.ple_embed_dim = config.hidden_size;
    try parseQwenVisionFields(config, root, cfg_obj);
    // YaRN (262144 → e.g. 1048576) rides ONE rotary table for the whole
    // trunk: attention, the QSA indexer and the MTP head all read it, so
    // a scaled rotation cannot desync the block selector from attention.
    try parseYarnRopeParameters(config, cfg_obj);
    // Minimal configs omit both head counts. Only an explicit zero is invalid here.
    inline for (.{ "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim" }) |key| {
        if (@field(config, key) == 0 and cfgField(cfg_obj, key) != null) return error.InvalidQwen4Geometry;
    }
    // Read strictly; range-checked in `validateQwen4Config` once every field is in.
    if (try qwen4ConfigU32(cfg_obj, "hc_count")) |v| config.hc_count = v;
    if (try qwen4ConfigU32(cfg_obj, "hc_lowrank")) |v| config.hc_lowrank = v;
    if (cfgField(cfg_obj, "ple_layer_ids")) |v| {
        if (v != .array) return error.InvalidQwen4PleLayer;
        if (v.array.items.len == 0) {
            if (!is_moe) return error.InvalidQwen4PleLayer;
            config.ple_layer_idx = -1;
        } else if (v.array.items.len == 1 and v.array.items[0] == .integer) {
            const id = v.array.items[0].integer;
            if (id < 1 or id > @as(i64, config.num_hidden_layers) or id - 1 > std.math.maxInt(i32)) return error.InvalidQwen4PleLayer;
            config.ple_layer_idx = @intCast(id - 1);
        } else {
            return error.InvalidQwen4PleLayer;
        }
    } else if (is_moe) {
        config.ple_layer_idx = -1;
    } else {
        return error.InvalidQwen4PleLayer;
    }
    if (try qwen4ConfigU32(cfg_obj, "ple_embed_dim")) |v| config.ple_embed_dim = v;
    if (try qwen4ConfigU32(cfg_obj, "ple_conv_kernel_size")) |v| config.ple_conv_kernel = v;
    if (try qwen4ConfigU32(cfg_obj, "ngram_size")) |v| config.ngram_size = v;
    if (try qwen4ConfigU32(cfg_obj, "heads_per_ngram")) |v| config.heads_per_ngram = v;
    if (try qwen4ConfigU64(cfg_obj, "ngram_vocab_size_base")) |v| config.ngram_vocab_base = v;
    if (try qwen4ConfigU32(cfg_obj, "make_ngram_vocab_size_divisible_by")) |v| config.ngram_vocab_divisor = v;
    if (try qwen4ConfigU64(cfg_obj, "seed")) |v| config.ngram_seed = v;
    if (try qwen4ConfigU32(cfg_obj, "indexer_n_heads")) |v| config.indexer_n_heads = v;
    if (try qwen4ConfigU32(cfg_obj, "indexer_head_dim")) |v| config.indexer_head_dim = v;
    if (try qwen4ConfigU32(cfg_obj, "indexer_budget")) |v| config.indexer_budget = v;
    if (try qwen4ConfigU32(cfg_obj, "indexer_compress_ratio")) |v| config.indexer_compress_ratio = v;
    if (cfg_obj.get("eos_token_id")) |v| {
        const had_root_eos = config.num_eos_tokens > 0;
        const tokens: []const std.json.Value = switch (v) {
            .array => |arr| arr.items,
            else => &.{v},
        };
        var parsed_first = false;
        for (tokens) |item| {
            if (item != .integer) continue;
            const tok = try cfgInt(u32, item);
            if (!parsed_first) config.ngram_eos = tok;
            parsed_first = true;
            if (!had_root_eos) config.addEosToken(tok);
        }
    }
    if (cfgField(root, "trunk_quant")) |block| {
        const spec = sushi_trellis.parseQuantBlock(block) catch return error.InvalidQwen4ConfigField;
        if (!spec.codebook.hasTable()) return error.InvalidQwen4ConfigField;
        config.trunk_quant = .{ .codebook = spec.codebook, .window = spec.window, .table = spec.table };
        config.trunk_quant_rate = spec.rate;
    }
    if (cfgField(root, "mtp_quant")) |block| {
        var spec = sushi_trellis.parseQuantBlock(block) catch return error.InvalidQwen4ConfigField;
        if (!spec.codebook.hasTable() and spec.codebook != .mcg and spec.codebook != .mul1) return error.InvalidQwen4ConfigField;
        if (block.object.get("tile_order")) |v| {
            if (v != .string) return error.TrellisTileOrderUnsupported;
            spec.tile_order = sushi_trellis.format.TileOrder.fromName(v.string) orelse return error.TrellisTileOrderUnsupported;
            if (spec.tile_order == .pair_major) return error.TrellisTileOrderUnsupported;
        }
        config.mtp_expert_quant = spec;
    }
    try validateQwen4Config(config);
}

/// The PLE table sits beside the shards; `SUSHI_NGRAM_BF16_DIR` serves it from the original bf16 checkpoint instead.
pub fn parseDir(config: *ModelConfig, allocator: std.mem.Allocator, model_dir: []const u8) !void {
    config.ngram_sharded = config.ple_layer_idx >= 0 and @import("../ngram_store.zig").hasShardsInDir(allocator, model_dir);
    config.ngram_table_path = try std.fmt.allocPrint(allocator, "{s}/ngram_table.bin", .{model_dir});
    if (config.ple_layer_idx >= 0 and !config.ngram_sharded) {
        config.ngram_row_bytes = @import("qwen4_exp.zig").NgramTable.headerRowBytes(config.ngram_table_path.?) catch 0;
    }
    if (std.c.getenv("SUSHI_NGRAM_BF16_DIR")) |raw| {
        const dir = std.mem.span(raw);
        if (dir.len > 0) config.ngram_bf16_dir = try allocator.dupe(u8, dir);
    }
}

/// Qwen's own recommendation for the family; never guess numbers another one didn't document.
pub fn samplingDefaults(config: *ModelConfig) void {
    if (config.gen_top_k == null) config.gen_top_k = 20;
    if (config.gen_top_p == null) config.gen_top_p = 0.95;
}

/// Range-check every qwen4_exp bound the forward indexes a fixed array with or divides by.
/// Names travel to the client as "Model load failed: <name>".
pub fn validateQwen4Config(config: *const ModelConfig) !void {
    if (config.num_hidden_layers == 0 or config.num_hidden_layers > std.math.maxInt(u16) or
        config.hidden_size == 0 or config.head_dim == 0 or config.full_attention_interval == 0 or
        config.num_attention_heads == 0 or config.num_key_value_heads == 0 or
        config.num_attention_heads % config.num_key_value_heads != 0 or
        config.num_experts_per_tok == 0 or config.num_experts_per_tok > config.num_experts)
    {
        return error.InvalidQwen4Geometry;
    }
    const hk = config.linear_num_key_heads;
    const hv = config.linear_num_value_heads;
    if ((hk == 0) != (hv == 0)) return error.InvalidQwen4Geometry;
    if (hk > 0 and (hv % hk != 0 or config.linear_key_head_dim == 0 or config.linear_value_head_dim == 0))
        return error.InvalidQwen4Geometry;
    const has_ple = config.ple_layer_idx >= 0;
    if (!has_ple and !std.mem.eql(u8, config.model_type, "qwen4_moe")) {
        return error.InvalidQwen4PleLayer;
    }
    if (has_ple) {
        if (@as(i64, config.ple_layer_idx) >= @as(i64, config.num_hidden_layers)) {
            return error.InvalidQwen4PleLayer;
        }
        // `NgramHash.multipliers` is [MAX_NGRAM_SIZE]i64; `ple_prev` is written ngram_size-1 deep.
        if (config.ngram_size < 2 or config.ngram_size > qwen4_exp.MAX_NGRAM_SIZE) {
            return error.InvalidQwen4NgramSize;
        }
        // `vocab`/`offsets` are [MAX_HEADS]i64, written n_heads deep.
        if (config.heads_per_ngram == 0) return error.InvalidQwen4NgramHeads;
        if (config.heads_per_ngram > qwen4_exp.MAX_HEADS / (config.ngram_size - 1)) {
            return error.InvalidQwen4NgramHeads;
        }
        if (config.ngram_vocab_divisor == 0 or config.ngram_vocab_base < 2 or config.ngram_vocab_base > qwen4_exp.MAX_NGRAM_VOCAB_BASE) {
            return error.InvalidQwen4NgramVocab;
        }
    }
    // The forward divides kv by the ratio and selects `budget / ratio` blocks.
    if (config.indexer_n_heads > 0) {
        const limit = std.math.maxInt(c_int);
        if (config.indexer_n_heads > limit or config.indexer_head_dim > limit or
            config.indexer_compress_ratio > limit or config.indexer_budget > limit)
            return error.InvalidQwen4Indexer;
        if (config.indexer_head_dim == 0) return error.InvalidQwen4Indexer;
        if (config.indexer_compress_ratio == 0) return error.InvalidQwen4Indexer;
        if (config.indexer_budget < config.indexer_compress_ratio) return error.InvalidQwen4Indexer;
    }
    // The vision tower divides by these, indexes its position table with them and `@divExact`s the head dim.
    if (config.qwen_vision) {
        const max_dim: u32 = std.math.maxInt(c_int);
        if (config.qv_depth == 0 or config.qv_depth > max_dim or
            config.qv_hidden == 0 or config.qv_hidden > max_dim or
            config.qv_heads == 0 or config.qv_heads > max_dim or
            config.qv_hidden % config.qv_heads != 0 or
            config.qv_intermediate == 0 or config.qv_intermediate > max_dim or
            config.qv_patch == 0 or config.qv_patch > 64 or
            config.qv_temporal_patch == 0 or config.qv_temporal_patch > 8 or
            config.qv_merge == 0 or config.qv_merge > 8 or
            config.qv_num_pos_emb == 0 or config.qv_num_pos_emb > max_dim or
            config.qv_out_hidden == 0 or config.qv_out_hidden > max_dim or
            config.qv_out_hidden != config.hidden_size)
        {
            return error.InvalidQwen4Geometry;
        }
        const head_dim = config.qv_hidden / config.qv_heads;
        if (head_dim % 4 != 0) return error.InvalidQwen4Geometry;
        if (config.qv_head_dim != 0 and config.qv_head_dim != head_dim) return error.InvalidQwen4Geometry;
        // Merger reshapes `hidden * merge²` and QKV projects `3 * hidden` into signed `c_int` shapes.
        const merge2: u32 = config.qv_merge * config.qv_merge;
        for ([_][2]u32{
            .{ config.qv_hidden, merge2 },
            .{ config.qv_hidden, 3 },
        }) |dims| {
            const width = std.math.mul(u32, dims[0], dims[1]) catch return error.InvalidQwen4Geometry;
            if (width > max_dim) return error.InvalidQwen4Geometry;
        }
        // `num_grid_per_side` is the table's square side; a table that is not one has no grid.
        const side: u32 = std.math.sqrt(config.qv_num_pos_emb);
        if (side * side != config.qv_num_pos_emb) return error.InvalidQwen4Geometry;
    }
}

/// True when the layer loop installed the PLE on exactly the layer the config names. A negative
/// index asks for no PLE (the MTP head's own layer) and is satisfied by a loop that installed none.
pub fn qwen4PleInstalledAt(has_ple: []const bool, ple_layer_idx: i32) bool {
    if (ple_layer_idx < 0) return std.mem.indexOfScalar(bool, has_ple, true) == null;
    if (ple_layer_idx >= has_ple.len) return false;
    const want: usize = @intCast(ple_layer_idx);
    for (has_ple, 0..) |p, i| if (p != (i == want)) return false;
    return true;
}

/// I/O-free variant for unit tests and for callers that already have the
/// config.json bytes in memory. The full I/O-bound `parseConfig` delegates here.
/// Qwen3-VL-family vision + M-RoPE fields of the qwen4_exp arm (`vision_config` keys, `rope_parameters.mrope_*`,
/// vision token ids). The generic vision_config block already set
/// `has_vision`; this reads Qwen's own keys into `qv_*`.
pub fn parseQwenVisionFields(config: *ModelConfig, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    if (root.get("vision_config")) |vc_val| {
        if (vc_val == .object) {
            const vc = vc_val.object;
            config.has_vision = true;
            config.qwen_vision = true;
            if (vc.get("depth")) |v| {
                if (v == .integer) config.qv_depth = try cfgInt(u32, v);
            }
            if (vc.get("hidden_size")) |v| {
                if (v == .integer) config.qv_hidden = try cfgInt(u32, v);
            }
            if (vc.get("num_heads")) |v| {
                if (v == .integer) config.qv_heads = try cfgInt(u32, v);
            }
            if (vc.get("intermediate_size")) |v| {
                if (v == .integer) config.qv_intermediate = try cfgInt(u32, v);
            }
            if (vc.get("patch_size")) |v| {
                if (v == .integer) config.qv_patch = try cfgInt(u32, v);
            }
            if (vc.get("temporal_patch_size")) |v| {
                if (v == .integer) config.qv_temporal_patch = try cfgInt(u32, v);
            }
            if (vc.get("spatial_merge_size")) |v| {
                if (v == .integer) config.qv_merge = try cfgInt(u32, v);
            }
            if (vc.get("num_position_embeddings")) |v| {
                if (v == .integer) config.qv_num_pos_emb = try cfgInt(u32, v);
            }
            var has_out_hidden = false;
            if (vc.get("out_hidden_size")) |v| {
                if (v == .integer) {
                    config.qv_out_hidden = try cfgInt(u32, v);
                    has_out_hidden = true;
                }
            }
            if (config.qv_heads != 0) config.qv_head_dim = config.qv_hidden / config.qv_heads;
            if (!has_out_hidden and config.qv_out_hidden == 0) config.qv_out_hidden = config.hidden_size;
        }
    }
    // Interleaved M-RoPE sections (text_config.rope_parameters). rope_theta /
    // partial_rotary_factor already parsed in the generic rope block above.
    if (cfg_obj.get("rope_parameters")) |rp| {
        if (rp == .object) {
            if (rp.object.get("mrope_interleaved")) |v| {
                if (v == .bool) config.mrope_interleaved = v.bool;
            }
            if (rp.object.get("mrope_section")) |v| {
                if (v == .array) {
                    for (v.array.items, 0..) |item, i| {
                        if (i >= 3) break;
                        if (item == .integer) config.mrope_section[i] = try cfgInt(u32, item);
                    }
                }
            }
        }
    }
    // Qwen vision token ids (top-level).
    if (root.get("video_token_id")) |v| {
        if (v == .integer) config.video_token_id = try cfgInt(u32, v);
    }
    if (root.get("vision_start_token_id")) |v| {
        if (v == .integer) config.vision_start_token_id = try cfgInt(u32, v);
    }
    if (root.get("vision_end_token_id")) |v| {
        if (v == .integer) config.vision_end_token_id = try cfgInt(u32, v);
    }
}

/// Flat HF `rope_parameters` carrying `rope_type: "yarn"` — the YaRN context
/// extension, i.e. exactly what vLLM's `--hf-overrides` recipe for Qwen
/// writes:
///
///   {"text_config": {"rope_parameters": {"rope_type": "yarn", "factor": 4.0,
///     "original_max_position_embeddings": 262144, "rope_theta": 10000000,
///     "partial_rotary_factor": 0.25, "mrope_interleaved": true,
///     "mrope_section": [11,11,10]}}}
///
/// `factor` may be omitted, in which case HF derives it from
/// `max_position_embeddings / original_max_position_embeddings` (as vLLM's
/// `_get_and_verify_max_len` does). `attention_factor` is HF's key and
/// REPLACES the computed mscale; `attn_factor` is vLLM's and MULTIPLIES
/// `yarnMscale(factor)`. Neither is present in a vendor config, and per HF's
/// default the mscale is then COMPUTED as 0.1·ln(factor)+1 — the value the
/// scaling was calibrated with. Nested per-layer-type `rope_parameters`
/// never reach here: they have no top-level `rope_type`.
pub fn parseYarnRopeParameters(config: *ModelConfig, cfg_obj: std.json.ObjectMap) !void {
    const rp_val = cfg_obj.get("rope_parameters") orelse return;
    if (rp_val != .object) return;
    const rp = rp_val.object;
    const rt = rp.get("rope_type") orelse return;
    if (!(rt == .string and std.mem.eql(u8, rt.string, "yarn"))) return;

    if (rp.get("original_max_position_embeddings")) |v| {
        if (v == .integer) config.yarn_orig_max_pos = try cfgInt(u32, v);
    }
    // A YaRN block with no window to scale FROM is not a scaling we can
    // reproduce: the ramp bounds (and so every mid-band frequency) come from
    // it. Refuse the load rather than serve a silently-wrong rotation.
    if (config.yarn_orig_max_pos == 0) return error.YarnRopeNeedsOriginalMaxPos;
    if (cfgField(rp, "factor")) |v| config.yarn_factor = try yarnFloat(v);
    if (cfgField(rp, "beta_fast")) |v| config.yarn_beta_fast = try yarnFloat(v);
    if (cfgField(rp, "beta_slow")) |v| config.yarn_beta_slow = try yarnFloat(v);
    if (rp.get("truncate")) |v| {
        if (v == .bool) config.yarn_truncate = v.bool;
    }
    // HF: `factor = max_position_embeddings / original_max_position_embeddings`
    // when the block leaves it out (the config then only states the window).
    if (cfgField(rp, "factor") == null and config.max_position_embeddings > config.yarn_orig_max_pos) {
        config.yarn_factor = @as(f32, @floatFromInt(config.max_position_embeddings)) /
            @as(f32, @floatFromInt(config.yarn_orig_max_pos));
    }
    for ([_]f32{ config.yarn_factor, config.yarn_beta_fast, config.yarn_beta_slow }) |value| {
        if (!std.math.isFinite(value) or value <= 0) return error.InvalidRopeScalingFactor;
    }
    if (!std.math.isFinite(1.0 / config.yarn_factor)) return error.InvalidRopeScalingFactor;
    // HF replaces the computed scale; vLLM multiplies it. HF wins when both are present.
    const multiplier = if (cfgField(rp, "attn_factor")) |v| try yarnFloat(v) else 1.0;
    if (multiplier <= 0) return error.InvalidRopeScalingFactor;
    config.yarn_attention_factor = if (cfgField(rp, "attention_factor")) |v|
        try yarnFloat(v)
    else
        yarnMscale(config.yarn_factor) * multiplier;
    if (!std.math.isFinite(config.yarn_attention_factor) or config.yarn_attention_factor <= 0)
        return error.InvalidRopeScalingFactor;
    config.rope_yarn = true;
}

fn yarnFloat(v: std.json.Value) !f32 {
    return cfgF32(v) catch error.InvalidRopeScalingFactor;
}

/// HF's default YaRN mscale (`attention_factor`) for a scaling `factor`.
fn yarnMscale(factor: f32) f32 {
    if (factor <= 1.0) return 1.0;
    return 0.1 * @log(@as(f32, factor)) + 1.0;
}

const streamingWeightKey = model_weights.streamingWeightKey;
const fusedConvShape = model_weights.fusedConvShape;

/// Flash-Next decodes concurrent slots as per-row decode ticks of one forward (`forwardQwen4DecodeRows`); a streamed load keeps the padded batch.
pub fn supportsBatchedRows(config: *const ModelConfig) bool {
    return arch_config.is(config, "qwen4") and !config.expert_streaming;
}

/// Pure-config half of "can this arch ride the batched GatedDeltaNet decode kernel?" (`Trunk.forwardMoeBatchedDecode`):
/// a dense GDN trunk with periodic full attention. The server and the scheduler both read it.
pub fn supportsBatchedGdnDecode(config: *const ModelConfig) bool {
    return arch_config.is(config, "qwen4") and config.full_attention_interval > 0;
}

test "qwen4 convolution transform rejects a non-unit channel axis" {
    try expectError(error.InvalidFusedConvShape, fusedConvShape(&.{ 4, 2, 8 }));
    try fusedConvShape(&.{ 4, 1, 8 });
}

test "parseConfigFromJson: qwen4_exp YaRN rope_parameters extends 262144 to 1048576" {
    const c = try parseConfigFromJson(testing.allocator, QWEN4_YARN);
    try testing.expect(arch_config.isOf(c, "qwen4"));
    // The scaling is recognised and lands where the engine reads it —
    // trunk.yarnSpec() consumes exactly these fields.
    try testing.expect(c.rope_yarn);
    try testing.expectApproxEqAbs(@as(f32, 4.0), c.yarn_factor, 1e-9);
    try testing.expectEqual(@as(u32, 262_144), c.yarn_orig_max_pos);
    try testing.expectApproxEqAbs(@as(f32, 32.0), c.yarn_beta_fast, 1e-9);
    try testing.expectApproxEqAbs(@as(f32, 1.0), c.yarn_beta_slow, 1e-9);
    try testing.expect(c.yarn_truncate); // HF's default, absent from the block
    // The mscale is COMPUTED (no `attention_factor` in the block, so HF's
    // default applies): 0.1·ln 4 + 1 — the value the extension is calibrated to.
    try testing.expectApproxEqAbs(@as(f32, 1.138629436111989), c.yarn_attention_factor, 1e-6);
    // qwen4_exp has ONE rope for the trunk, so the YaRN table spans exactly the
    // 64 dims attention rotates: `partial_rotary_factor`, not the full head dim.
    try testing.expectApproxEqAbs(@as(f32, 0.25), c.yarnPartial(), 1e-9);
    try testing.expectEqual(@as(u32, 64), c.yarnRotaryDim());
    try testing.expectApproxEqAbs(@as(f32, 10_000_000.0), c.rope_theta, 1.0);
    // The 32 frequencies of the scaled table are the 32 halves the interleaved
    // M-RoPE selector splits [11,11,10] across. If they disagreed, half the
    // table would rotate against an axis the position table doesn't have.
    try testing.expectEqual(
        c.mrope_section[0] + c.mrope_section[1] + c.mrope_section[2],
        c.yarnRotaryDim() / 2,
    );
    // The window the server may advertise: original × factor, and the config's
    // own declaration agrees.
    try testing.expectEqual(@as(u32, 1_048_576), c.max_position_embeddings);
    try testing.expectEqual(@as(u32, 1_048_576), c.contextCap());
    // Cost of that window: only the 12 interval-full layers bill KV, so
    // 12 layers × 2 kv heads × (K+V) × 256 dims × 2 bytes = 24 KiB per token.
    try testing.expectEqual(@as(u32, 12), c.attnCacheLayerCount());
    try testing.expectEqual(@as(u64, 24_576), c.kvBytesPerToken());
}

test "parseConfigFromJson: qwen4_exp (Qwen3.8-Flash-Next) reads the hyper-connection, PLE, QSA and text-config eos fields" {
    const json =
        \\{"architectures":["Qwen4ExpForConditionalGeneration"],"model_type":"qwen4_exp",
        \\ "text_config":{"model_type":"qwen4_exp_text","hidden_size":2560,"num_hidden_layers":48,
        \\ "full_attention_interval":4,"num_attention_heads":24,"num_key_value_heads":2,"head_dim":256,
        \\ "hc_count":4,"hc_lowrank":320,"ple_layer_ids":[2],"ple_embed_dim":2560,"ple_conv_kernel_size":4,
        \\ "ngram_size":3,"heads_per_ngram":8,"ngram_vocab_size_base":20000000,"make_ngram_vocab_size_divisible_by":128,
        \\ "indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,
        \\ "linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,"linear_value_head_dim":128,
        \\ "num_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":640,"shared_expert_intermediate_size":640,
        \\ "eos_token_id":248044,"vocab_size":248320,"rms_norm_eps":1e-6,"output_gate_type":"sigmoid",
        \\ "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25,"mrope_section":[11,11,10],"mrope_interleaved":true}},
        \\ "quantization":{"group_size":64,"bits":4,"mode":"affine"}}
    ;
    const c = try parseConfigFromJson(testing.allocator, json);
    try testing.expect(arch_config.isOf(c, "qwen4"));
    try testing.expectEqualStrings("language_model.model", c.weight_prefix);
    try testing.expectEqual(@as(u32, 4), c.hc_count);
    try testing.expectEqual(@as(u32, 320), c.hc_lowrank);
    try testing.expectEqual(@as(i32, 1), c.ple_layer_idx); // 1-based [2] → layer 1
    try testing.expectEqual(@as(u32, 2560), c.ple_embed_dim);
    try testing.expectEqual(@as(u32, 4), c.indexer_n_heads);
    try testing.expectEqual(@as(u32, 2048), c.indexer_budget);
    try testing.expectEqual(@as(u32, 4), c.indexer_compress_ratio);
    try testing.expectEqual(@as(u32, 248044), c.ngram_eos);
    try testing.expectEqual(@as(u32, 4), c.full_attention_interval);
    try testing.expect(c.isLinearLayer(0) and !c.isLinearLayer(3));
    try testing.expectEqual(@as(u32, 12), c.attnCacheLayerCount());
    try testing.expectEqual(@as(u64, 12 * 128 * 2 / 4), c.qsaHistoryBytesPerToken());
    try testing.expectEqual(@as(u64, 12 * @as(u64, @intCast(@import("../trunk.zig").QSA_RING_ROWS)) * 128 * 2), c.qsaRingBytes());
    try testing.expect(c.attn_output_gate and c.kda_sigmoid_out_gate and !c.has_final_norm and !c.norm_has_offset);
    try testing.expect(c.isMoe() and qwen4_config.supportsBatchedGdnDecode(&c)); // per-slot state on the SSMCacheEntry: batches
    try testing.expectEqual(@as(f32, 0.25), c.partial_rotary_factor);
    try testing.expectEqual(@as(f32, 10000000.0), c.rope_theta);
    try testing.expect(!c.qwen_vision and !c.has_vision);
}

test "parseConfigFromJson accepts dense qwen4 as an expert streaming architecture" {
    const json =
        \\{"model_type":"qwen4_exp","text_config":{"model_type":"qwen4_exp_text","hidden_size":2560,"num_hidden_layers":48,"num_attention_heads":24,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,"num_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":640,"shared_expert_intermediate_size":640,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,"ngram_vocab_size_base":20000000,"make_ngram_vocab_size_divisible_by":128,"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4}}
    ;
    const config = try parseConfigFromJson(std.testing.allocator, json);
    try std.testing.expectEqual(@as(u32, 0), config.quant_bits);
    try std.testing.expect(config.supportsExpertStreaming());
}

test "expert streaming is a capability of every qwen4 pack and never required (BF16 loads resident by default)" {
    const t = std.testing;
    const dense_exp =
        \\{"model_type":"qwen4_exp","text_config":{"model_type":"qwen4_exp_text","hidden_size":2560,"num_hidden_layers":48,"num_attention_heads":24,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,"num_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":640,"shared_expert_intermediate_size":640,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,"ngram_vocab_size_base":20000000,"make_ngram_vocab_size_divisible_by":128,"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4}}
    ;
    const dense_moe =
        \\{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,"ngram_vocab_size_base":20000000,"make_ngram_vocab_size_divisible_by":128,"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4}}
    ;
    const quantized =
        \\{"model_type":"qwen4_exp","quantization":{"group_size":64,"bits":4,"mode":"affine"},"text_config":{"model_type":"qwen4_exp_text","hidden_size":2560,"num_hidden_layers":48,"num_attention_heads":24,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,"num_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":640,"shared_expert_intermediate_size":640,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,"ngram_vocab_size_base":20000000,"make_ngram_vocab_size_divisible_by":128,"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4}}
    ;
    var dense_exp_cfg = try parseConfigFromJson(t.allocator, dense_exp);
    defer dense_exp_cfg.deinit(t.allocator);
    try t.expect(dense_exp_cfg.supportsExpertStreaming() and !dense_exp_cfg.expertStreamingRequired());
    var dense_moe_cfg = try parseConfigFromJson(t.allocator, dense_moe);
    defer dense_moe_cfg.deinit(t.allocator);
    try t.expect(dense_moe_cfg.supportsExpertStreaming() and !dense_moe_cfg.expertStreamingRequired());
    var quant_config = try parseConfigFromJson(t.allocator, quantized);
    defer quant_config.deinit(t.allocator);
    try t.expectEqual(@as(u32, 4), quant_config.quant_bits);
    try t.expect(quant_config.supportsExpertStreaming() and !quant_config.expertStreamingRequired());
    var other = ModelConfig{ .model_type = "not_a_served_arch", .num_hidden_layers = 48, .num_experts = 512, .num_experts_per_tok = 10, .hidden_size = 2560, .moe_intermediate_size = 640 };
    try t.expect(!other.supportsExpertStreaming() and !other.expertStreamingRequired());
}

test "qwen4 streaming loader canonicalizes resident keys and excludes disk tensors" {
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings("language_model.model.layers.7.mlp.gate.weight", streamingWeightKey(.bf16_fused, &buf, "model.language_model.layers.7.mlp.gate.weight").?);
    try std.testing.expectEqualStrings("language_model.mtp.fc_hidden.weight", streamingWeightKey(.bf16_fused, &buf, "mtp.fc_hidden.weight").?);
    try std.testing.expectEqualStrings("language_model.lm_head.weight", streamingWeightKey(.bf16_fused, &buf, "lm_head.weight").?);
    try std.testing.expect(streamingWeightKey(.bf16_fused, &buf, "model.language_model.layers.7.mlp.experts.gate_up_proj") == null);
    try std.testing.expect(streamingWeightKey(.bf16_fused, &buf, "model.language_model.layers.7.mlp.experts.down_proj") == null);
    try std.testing.expect(streamingWeightKey(.bf16_fused, &buf, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_12.weight") == null);
}

test "the quantized streaming loader drops the nine routed banks and keeps everything else" {
    var buf: [256]u8 = undefined;
    for ([_][]const u8{ "weight", "scales", "biases" }) |part| {
        for ([_][]const u8{ "gate", "up", "down" }) |proj| {
            var key_buf: [192]u8 = undefined;
            const key = try std.fmt.bufPrint(&key_buf, "language_model.model.layers.7.mlp.switch_mlp.{s}_proj.{s}", .{ proj, part });
            try std.testing.expect(streamingWeightKey(.quantized_split, &buf, key) == null);
        }
    }
    try std.testing.expectEqualStrings(
        "language_model.model.layers.7.mlp.shared_expert.gate_proj.scales",
        streamingWeightKey(.quantized_split, &buf, "language_model.model.layers.7.mlp.shared_expert.gate_proj.scales").?,
    );
    try std.testing.expectEqualStrings(
        "language_model.model.layers.7.mlp.gate.weight",
        streamingWeightKey(.quantized_split, &buf, "language_model.model.layers.7.mlp.gate.weight").?,
    );
    try std.testing.expectEqualStrings(
        "language_model.lm_head.weight",
        streamingWeightKey(.quantized_split, &buf, "language_model.lm_head.weight").?,
    );
}

test "qwen4 streaming loader materializes only transformed resident tensors" {
    const t = std.testing;
    const io = t.io;
    const allocator = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    const model_dir = path_buf[0..path_len];
    const header = "{\"model.language_model.layers.0.mlp.experts.gate_up_proj\":{\"dtype\":\"BF16\",\"shape\":[1,2,1],\"data_offsets\":[0,4]},\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":{\"dtype\":\"BF16\",\"shape\":[1,2,1],\"data_offsets\":[4,8]},\"model.language_model.layers.0.mlp.gate.weight\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[8,10]},\"model.language_model.layers.0.self_attn.q_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[10,12]},\"model.language_model.layers.0.linear_attn.conv1d.weight\":{\"dtype\":\"BF16\",\"shape\":[1,1,2],\"data_offsets\":[12,16]},\"mtp.layers.0.mlp.experts.gate_up_proj\":{\"dtype\":\"BF16\",\"shape\":[1,2,1],\"data_offsets\":[16,20]},\"mtp.layers.0.mlp.experts.down_proj\":{\"dtype\":\"BF16\",\"shape\":[1,1,1],\"data_offsets\":[20,22]}}";
    const padded_header_len = std.mem.alignForward(usize, header.len, 8);
    const file_bytes = try allocator.alloc(u8, 8 + padded_header_len + 22);
    defer allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], padded_header_len, .little);
    @memset(file_bytes[8 .. 8 + padded_header_len], ' ');
    @memcpy(file_bytes[8 .. 8 + header.len], header);
    const tensor_data = [_]u16{ 0x3f80, 0x4000, 0x3f80, 0x4000, 0x3f80, 0, 0x3f80, 0x4000, 0x3f80, 0x4000, 0x3f80 };
    @memcpy(file_bytes[8 + padded_header_len ..], std.mem.sliceAsBytes(&tensor_data));
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file_bytes });

    var weights = try loadWeightsStreaming(io, allocator, model_dir, .bf16_fused, false, false);
    defer weights.deinit();
    try t.expect(weights.get("model.language_model.layers.0.mlp.experts.gate_up_proj") == null);
    try t.expect(weights.get("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight") == null);
    try t.expect(weights.get("language_model.model.layers.0.mlp.gate.weight") != null);
    const norm = weights.get("language_model.model.layers.0.self_attn.q_norm.weight").?;
    try t.expectEqualSlices(c_int, &.{1}, mlx.getShape(norm));
    try t.expectEqualSlices(c_int, &.{ 1, 2, 1 }, mlx.getShape(weights.get("language_model.model.layers.0.linear_attn.conv1d.weight").?));
    try t.expect(weights.get("language_model.mtp.layers.0.mlp.switch_mlp.gate_proj.weight") == null);
    try t.expect(weights.get("language_model.mtp.layers.0.mlp.switch_mlp.up_proj.weight") == null);
    try t.expect(weights.get("language_model.mtp.layers.0.mlp.switch_mlp.down_proj.weight") == null);
}

test "qwen4 streaming resident byte estimate excludes experts PLE and vision" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const header = "{\"model.language_model.layers.0.mlp.experts.gate_up_proj\":{\"dtype\":\"BF16\",\"shape\":[1,2,2],\"data_offsets\":[0,8]},\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":{\"dtype\":\"BF16\",\"shape\":[1,2],\"data_offsets\":[8,12]},\"model.visual.x\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[12,14]},\"model.language_model.layers.0.mlp.gate.weight\":{\"dtype\":\"BF16\",\"shape\":[1,3],\"data_offsets\":[14,20]},\"mtp.layers.0.mlp.experts.down_proj\":{\"dtype\":\"BF16\",\"shape\":[1,3,2],\"data_offsets\":[20,32]}}";
    const bytes = try t.allocator.alloc(u8, 8 + header.len + 32);
    defer t.allocator.free(bytes);
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8 .. 8 + header.len], header);
    @memset(bytes[8 + header.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "s.safetensors", .data = bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"model.language_model.layers.0.mlp.experts.gate_up_proj\":\"s.safetensors\",\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":\"s.safetensors\",\"model.visual.x\":\"s.safetensors\",\"model.language_model.layers.0.mlp.gate.weight\":\"s.safetensors\",\"mtp.layers.0.mlp.experts.down_proj\":\"s.safetensors\"}}" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    const split = try streamingResidentSplit(io, t.allocator, path_buf[0..path_len], &.{ .expert_layout = .bf16_fused });
    // Cooler page-rounds each resident tensor to 16 KiB (`expert_io.pageRoundUp`): 1 trunk tensor, 1 MTP tensor.
    try t.expectEqual(@as(u64, 16_384), split.trunk);
    try t.expectEqual(@as(u64, 16_384), split.mtp);
}

test "parseConfigFromJson: qwen4_exp with vision_config reads the Qwen3-VL tower, M-RoPE and vision token ids" {
    const json =
        \\{"architectures":["Qwen4ExpForConditionalGeneration"],"model_type":"qwen4_exp",
        \\ "image_token_id":248056,"video_token_id":248057,"vision_start_token_id":248053,"vision_end_token_id":248054,
        \\ "vision_config":{"depth":27,"hidden_size":1152,"num_heads":16,"intermediate_size":4304,"patch_size":16,
        \\   "temporal_patch_size":2,"spatial_merge_size":2,"num_position_embeddings":2304,"out_hidden_size":2560,"model_type":"qwen4_exp_vision"},
        \\ "text_config":{"model_type":"qwen4_exp_text","hidden_size":2560,"num_hidden_layers":48,
        \\ "full_attention_interval":4,"num_attention_heads":24,"num_key_value_heads":2,"head_dim":256,
        \\ "ple_layer_ids":[2],"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,
        \\ "num_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":640,
        \\ "eos_token_id":248044,"vocab_size":248320,"rms_norm_eps":1e-6,
        \\ "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25,"mrope_section":[11,11,10],"mrope_interleaved":true}},
        \\ "quantization":{"group_size":64,"bits":4,"mode":"affine"}}
    ;
    const c = try parseConfigFromJson(testing.allocator, json);
    try testing.expect(arch_config.isOf(c, "qwen4") and c.has_vision and c.qwen_vision);
    try testing.expectEqual(@as(u32, 27), c.qv_depth);
    try testing.expectEqual(@as(u32, 1152), c.qv_hidden);
    try testing.expectEqual(@as(u32, 16), c.qv_heads);
    try testing.expectEqual(@as(u32, 72), c.qv_head_dim);
    try testing.expectEqual(@as(u32, 4304), c.qv_intermediate);
    try testing.expectEqual(@as(u32, 16), c.qv_patch);
    try testing.expectEqual(@as(u32, 2), c.qv_temporal_patch);
    try testing.expectEqual(@as(u32, 2), c.qv_merge);
    try testing.expectEqual(@as(u32, 2304), c.qv_num_pos_emb);
    try testing.expectEqual(@as(u32, 2560), c.qv_out_hidden);
    try testing.expect(c.mrope_interleaved);
    try testing.expectEqual([3]u32{ 11, 11, 10 }, c.mrope_section);
    try testing.expectEqual(@as(u32, 248056), c.image_token_id);
    try testing.expectEqual(@as(u32, 248057), c.video_token_id);
    try testing.expectEqual(@as(u32, 248053), c.vision_start_token_id);
    try testing.expectEqual(@as(u32, 248054), c.vision_end_token_id);
}

test "qwen4_exp config: a vision tower the encoder divides by or indexes with is a named error" {
    const t = testing;
    const good = ",\"vision_config\":{\"depth\":27,\"hidden_size\":1152,\"num_heads\":16,\"intermediate_size\":4304," ++
        "\"patch_size\":16,\"temporal_patch_size\":2,\"spatial_merge_size\":2,\"num_position_embeddings\":2304,\"out_hidden_size\":2560}";
    const c = try parseConfigFromJson(t.allocator, qwen4CaseJson(QWEN4_GOOD_FIELDS ++ good));
    try t.expect(c.qwen_vision);
    try t.expectEqual(@as(u32, 72), c.qv_head_dim);
    for ([_][]const u8{
        // `qv_num_pos_emb == 0`: `num_grid_per_side` 0 underflows the interpolation's `gside - 1`.
        "{\"depth\":27,\"hidden_size\":1152,\"num_heads\":16,\"intermediate_size\":4304,\"patch_size\":16,\"temporal_patch_size\":2,\"spatial_merge_size\":2,\"num_position_embeddings\":0,\"out_hidden_size\":2560}",
        // A position table that is not a square has no grid side.
        "{\"depth\":27,\"hidden_size\":1152,\"num_heads\":16,\"intermediate_size\":4304,\"patch_size\":16,\"temporal_patch_size\":2,\"spatial_merge_size\":2,\"num_position_embeddings\":2305,\"out_hidden_size\":2560}",
        // `qv_merge == 0`: the rope, position and merger grids divide by it.
        "{\"depth\":27,\"hidden_size\":1152,\"num_heads\":16,\"intermediate_size\":4304,\"patch_size\":16,\"temporal_patch_size\":2,\"spatial_merge_size\":0,\"num_position_embeddings\":2304,\"out_hidden_size\":2560}",
        // `qv_heads == 0`: the head dim divides by it.
        "{\"depth\":27,\"hidden_size\":1152,\"num_heads\":0,\"intermediate_size\":4304,\"patch_size\":16,\"temporal_patch_size\":2,\"spatial_merge_size\":2,\"num_position_embeddings\":2304,\"out_hidden_size\":2560}",
        // `qv_hidden % qv_heads != 0`: the head dim would truncate.
        "{\"depth\":27,\"hidden_size\":1150,\"num_heads\":16,\"intermediate_size\":4304,\"patch_size\":16,\"temporal_patch_size\":2,\"spatial_merge_size\":2,\"num_position_embeddings\":2304,\"out_hidden_size\":2560}",
        // `(qv_hidden / qv_heads) % 4 != 0`: `rotateHalf` `@divExact`s the head dim and the rope tiles it by four.
        "{\"depth\":27,\"hidden_size\":1152,\"num_heads\":128,\"intermediate_size\":4304,\"patch_size\":16,\"temporal_patch_size\":2,\"spatial_merge_size\":2,\"num_position_embeddings\":2304,\"out_hidden_size\":2560}",
        // The merger's output must splice into the trunk's hidden size; explicit 0 must not silently default to hidden_size.
        "{\"depth\":27,\"hidden_size\":1152,\"num_heads\":16,\"intermediate_size\":4304,\"patch_size\":16,\"temporal_patch_size\":2,\"spatial_merge_size\":2,\"num_position_embeddings\":2304,\"out_hidden_size\":1024}",
        "{\"depth\":27,\"hidden_size\":1152,\"num_heads\":16,\"intermediate_size\":4304,\"patch_size\":16,\"temporal_patch_size\":2,\"spatial_merge_size\":2,\"num_position_embeddings\":2304,\"out_hidden_size\":0}",
        // `46341^2` is a perfect square in `u32` that overflows `i32` in `posEmbedInterpolate`.
        "{\"depth\":27,\"hidden_size\":1152,\"num_heads\":16,\"intermediate_size\":4304,\"patch_size\":16,\"temporal_patch_size\":2,\"spatial_merge_size\":2,\"num_position_embeddings\":2147488281,\"out_hidden_size\":2560}",
        // `qv_hidden * qv_merge^2` overflows `c_int` (both in `u32` and past `maxInt(c_int)`).
        "{\"depth\":27,\"hidden_size\":536870912,\"num_heads\":16,\"intermediate_size\":4304,\"patch_size\":16,\"temporal_patch_size\":2,\"spatial_merge_size\":2,\"num_position_embeddings\":2304,\"out_hidden_size\":2560}",
        "{\"depth\":27,\"hidden_size\":1073741824,\"num_heads\":16,\"intermediate_size\":4304,\"patch_size\":16,\"temporal_patch_size\":2,\"spatial_merge_size\":2,\"num_position_embeddings\":2304,\"out_hidden_size\":2560}",
        // `3 * qv_hidden` overflows `c_int` even when `qv_merge == 1`.
        "{\"depth\":27,\"hidden_size\":1073741824,\"num_heads\":16,\"intermediate_size\":4304,\"patch_size\":16,\"temporal_patch_size\":2,\"spatial_merge_size\":1,\"num_position_embeddings\":2304,\"out_hidden_size\":2560}",
        // `qv_intermediate` past `maxInt(c_int)`.
        "{\"depth\":27,\"hidden_size\":1152,\"num_heads\":16,\"intermediate_size\":2147483648,\"patch_size\":16,\"temporal_patch_size\":2,\"spatial_merge_size\":2,\"num_position_embeddings\":2304,\"out_hidden_size\":2560}",
        // `qv_heads` past `maxInt(c_int)`.
        "{\"depth\":27,\"hidden_size\":2147483648,\"num_heads\":2147483648,\"intermediate_size\":4304,\"patch_size\":16,\"temporal_patch_size\":2,\"spatial_merge_size\":2,\"num_position_embeddings\":2304,\"out_hidden_size\":2560}",
    }) |vc| {
        const doc = try std.fmt.allocPrint(t.allocator, "{s},\"vision_config\":{s}}}", .{ qwen4CaseJson(QWEN4_GOOD_FIELDS)[0 .. qwen4CaseJson(QWEN4_GOOD_FIELDS).len - 1], vc });
        defer t.allocator.free(doc);
        try expectError(error.InvalidQwen4Geometry, parseConfigFromJson(t.allocator, doc));
    }
    // Omitted `out_hidden_size` still defaults to the trunk's `hidden_size`.
    const omitted_out = ",\"vision_config\":{\"depth\":27,\"hidden_size\":1152,\"num_heads\":16,\"intermediate_size\":4304," ++
        "\"patch_size\":16,\"temporal_patch_size\":2,\"spatial_merge_size\":2,\"num_position_embeddings\":2304}";
    const c_omitted = try parseConfigFromJson(t.allocator, qwen4CaseJson(QWEN4_GOOD_FIELDS ++ omitted_out));
    try t.expectEqual(c_omitted.hidden_size, c_omitted.qv_out_hidden);
    // Direct `validateQwen4Config` callers leaving `qv_head_dim == 0` still check `(qv_hidden / qv_heads) % 4`,
    // and an inconsistent non-zero `qv_head_dim` is refused.
    var direct = c;
    direct.qv_head_dim = 0;
    try validateQwen4Config(&direct);
    direct.qv_heads = 128; // 1152 / 128 = 9, not divisible by 4
    try expectError(error.InvalidQwen4Geometry, validateQwen4Config(&direct));
    direct.qv_heads = 16;
    direct.qv_head_dim = 64; // disagrees with 1152 / 16 = 72
    try expectError(error.InvalidQwen4Geometry, validateQwen4Config(&direct));
}

test "parseConfigFromJson: the shipped (unscaled) qwen4_exp config is untouched" {
    // The regression guard for every checkpoint that predates the extension:
    // no YaRN, and `contextCap` is just max_position_embeddings, so no server
    // sizing path can shift for a model that did not ask to be scaled.
    const c = try parseConfigFromJson(testing.allocator, QWEN4_SHIPPED);
    try testing.expect(arch_config.isOf(c, "qwen4"));
    try testing.expect(!c.rope_yarn);
    try testing.expectEqual(@as(f32, 1.0), c.yarn_factor);
    try testing.expectEqual(@as(u32, 262_144), c.max_position_embeddings);
    try testing.expectEqual(c.max_position_embeddings, c.contextCap());
    try testing.expectApproxEqAbs(@as(f32, 1.0), c.yarn_attention_factor, 1e-9);
    // Same geometry otherwise — YaRN is a rotation, not an architecture change.
    const y = try parseConfigFromJson(testing.allocator, QWEN4_YARN);
    try testing.expectEqual(c.kvBytesPerToken(), y.kvBytesPerToken());
    try testing.expectEqual(c.num_hidden_layers, y.num_hidden_layers);
    try testing.expectEqual(c.head_dim, y.head_dim);
    try testing.expectEqual(c.mrope_section, y.mrope_section);
}

test "parseConfigFromJson: YaRN reads beta_fast/beta_slow/truncate and honours a pinned mscale" {
    defer setConfigOverrides(null);
    // HF's `attention_factor` REPLACES the computed 0.1·ln(factor)+1.
    setConfigOverrides(
        \\{"text_config":{"rope_parameters":{"rope_type":"yarn","factor":4.0,
        \\  "original_max_position_embeddings":262144,"attention_factor":1.25}}}
    );
    const pinned = try parseConfigFromJson(testing.allocator, QWEN4_SHIPPED);
    try testing.expect(pinned.rope_yarn);
    try testing.expectApproxEqAbs(@as(f32, 1.25), pinned.yarn_attention_factor, 1e-9);
    // Still reads theta/partial from the merged block (the base config's values).
    try testing.expectApproxEqAbs(@as(f32, 0.25), pinned.yarnPartial(), 1e-9);
    try testing.expectApproxEqAbs(@as(f32, 10_000_000.0), pinned.rope_theta, 1.0);

    // vLLM's `attn_factor` MULTIPLIES the computed 0.1·ln(factor)+1.
    setConfigOverrides(
        \\{"text_config":{"rope_parameters":{"rope_type":"yarn","factor":4.0,
        \\  "original_max_position_embeddings":262144,"attn_factor":0.5}}}
    );
    const vl = try parseConfigFromJson(testing.allocator, QWEN4_SHIPPED);
    try testing.expectApproxEqAbs(@as(f32, 0.5 * 1.138629436111989), vl.yarn_attention_factor, 1e-6);

    // Both keys present: HF's attention_factor wins (replace, not multiply).
    setConfigOverrides(
        \\{"text_config":{"rope_parameters":{"rope_type":"yarn","factor":4.0,
        \\  "original_max_position_embeddings":262144,
        \\  "attention_factor":1.25,"attn_factor":0.5}}}
    );
    const both = try parseConfigFromJson(testing.allocator, QWEN4_SHIPPED);
    try testing.expectApproxEqAbs(@as(f32, 1.25), both.yarn_attention_factor, 1e-9);

    // The ramp knobs are read too — they move the blend, and so every frequency
    // between the bands.
    setConfigOverrides(
        \\{"text_config":{"rope_parameters":{"rope_type":"yarn","factor":4.0,
        \\  "original_max_position_embeddings":262144,
        \\  "beta_fast":16,"beta_slow":2,"truncate":false}}}
    );
    const tuned = try parseConfigFromJson(testing.allocator, QWEN4_SHIPPED);
    try testing.expectApproxEqAbs(@as(f32, 16.0), tuned.yarn_beta_fast, 1e-9);
    try testing.expectApproxEqAbs(@as(f32, 2.0), tuned.yarn_beta_slow, 1e-9);
    try testing.expect(!tuned.yarn_truncate);
    // With no pinned mscale, the computed default returns.
    try testing.expectApproxEqAbs(@as(f32, 1.138629436111989), tuned.yarn_attention_factor, 1e-6);
}

test "parseConfigFromJson: YaRN derives factor from the window when the block omits it (HF)" {
    defer setConfigOverrides(null);
    // HF: `factor = max_position_embeddings / original_max_position_embeddings`
    // when the block names only the window. Here the override widens the
    // declared window to 2M out of 262144 → factor 8, mscale 0.1·ln 8 + 1.
    setConfigOverrides(
        \\{"text_config":{"max_position_embeddings":2097152,
        \\  "rope_parameters":{"rope_type":"yarn","original_max_position_embeddings":262144}}}
    );
    const c = try parseConfigFromJson(testing.allocator, QWEN4_SHIPPED);
    try testing.expect(c.rope_yarn);
    try testing.expectApproxEqAbs(@as(f32, 8.0), c.yarn_factor, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.2079441541679836), c.yarn_attention_factor, 1e-6);
    try testing.expectEqual(@as(u32, 2_097_152), c.contextCap());
}

test "parseConfigFromJson: YaRN with no pre-trained window, or a zero factor, fails the load" {
    defer setConfigOverrides(null);
    // The ramp bounds come from `original_max_position_embeddings`. Without it
    // every blended frequency is a guess — refuse the load rather than serve a
    // rope that looks fine at short contexts and decays beyond the window.
    setConfigOverrides(
        \\{"text_config":{"rope_parameters":{"rope_type":"yarn","factor":4.0}}}
    );
    try expectError(
        error.YarnRopeNeedsOriginalMaxPos,
        parseConfigFromJson(testing.allocator, QWEN4_SHIPPED),
    );
    // A zero factor is not "no scaling", it is a divide-by-zero waiting to run.
    setConfigOverrides(
        \\{"text_config":{"rope_parameters":{"rope_type":"yarn","factor":0.0,
        \\  "original_max_position_embeddings":262144}}}
    );
    try expectError(
        error.InvalidRopeScalingFactor,
        parseConfigFromJson(testing.allocator, QWEN4_SHIPPED),
    );
}

test "qwen4_exp config: an n-gram bound past the fixed arrays is a named load error" {
    const good = try parseConfigFromJson(testing.allocator, qwen4CaseJson(QWEN4_GOOD_FIELDS));
    try testing.expectEqual(@as(u32, 3), good.ngram_size);
    try testing.expectEqual(@as(u32, 8), good.heads_per_ngram);

    try expectError(error.InvalidQwen4NgramSize, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[2],\"ngram_size\":9,\"heads_per_ngram\":8"),
    ));
    try expectError(error.InvalidQwen4NgramSize, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[2],\"ngram_size\":1,\"heads_per_ngram\":8"),
    ));
    try expectError(error.InvalidQwen4NgramHeads, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[2],\"ngram_size\":3,\"heads_per_ngram\":0"),
    ));
    try expectError(error.InvalidQwen4NgramHeads, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[2],\"ngram_size\":5,\"heads_per_ngram\":16"),
    ));
    try expectError(error.InvalidQwen4NgramVocab, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[2],\"make_ngram_vocab_size_divisible_by\":0"),
    ));
}

test "qwen4_exp config: trunk_quant names the STQ codebook the stored trellis trunk decodes with" {
    const doc = qwen4CaseJson(QWEN4_GOOD_FIELDS ++ ",\"trunk_quant\":{\"format\":\"stq\",\"k\":6,\"codebook\":\"spec1\",\"window\":15," ++
        "\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\"}");
    const c = try parseConfigFromJson(testing.allocator, doc);
    try testing.expectEqual(sushi_trellis.format.Codebook.spec1, c.trunk_quant.?.codebook);
    try testing.expectEqual(sushi_trellis.format.Window.w15, c.trunk_quant.?.window);
    try testing.expect(c.trunk_quant.?.table != null);
    try testing.expectEqual(@as(?sushi_trellis.format.Decode, null), (try parseConfigFromJson(testing.allocator, qwen4CaseJson(QWEN4_GOOD_FIELDS))).trunk_quant);
    // An EXL3 codebook or a malformed block is no STQ trunk.
    inline for ([_][]const u8{
        ",\"trunk_quant\":{\"format\":\"exl3\",\"k\":4,\"codebook\":\"mcg\"}",
        ",\"trunk_quant\":{\"format\":\"stq\"}",
        ",\"trunk_quant\":4",
    }) |bad| {
        try expectError(error.InvalidQwen4ConfigField, parseConfigFromJson(testing.allocator, qwen4CaseJson(QWEN4_GOOD_FIELDS ++ bad)));
    }
}

test "n-gram head count overflow is refused by the config" {
    try expectError(error.InvalidQwen4NgramHeads, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[2],\"ngram_size\":3,\"heads_per_ngram\":2147483656"),
    ));
}

test "qwen4_exp config: a wrong-typed or negative bound is a refusal, never a silent default" {
    try expectError(error.InvalidQwen4ConfigField, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[2],\"ngram_size\":-1"),
    ));
    try expectError(error.InvalidQwen4ConfigField, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[2],\"ngram_size\":\"3\""),
    ));
    try expectError(error.InvalidQwen4ConfigField, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[2],\"heads_per_ngram\":3.5"),
    ));
    try expectError(error.InvalidQwen4ConfigField, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[2],\"indexer_compress_ratio\":-4"),
    ));
}

test "qwen4_exp config: an armed QSA indexer must carry a usable budget and ratio" {
    try expectError(error.InvalidQwen4Indexer, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[2],\"indexer_n_heads\":4,\"indexer_head_dim\":128,\"indexer_budget\":2048"),
    ));
    try expectError(error.InvalidQwen4Indexer, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[2],\"indexer_n_heads\":4,\"indexer_head_dim\":128,\"indexer_budget\":2,\"indexer_compress_ratio\":4"),
    ));
    try expectError(error.InvalidQwen4Indexer, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[2],\"indexer_n_heads\":4,\"indexer_budget\":2048,\"indexer_compress_ratio\":4"),
    ));
    const dense = try parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[2],\"ngram_size\":3,\"heads_per_ngram\":8"),
    );
    try testing.expectEqual(@as(u32, 0), dense.indexer_n_heads);
    try testing.expectEqual(@as(u32, 0), dense.indexer_compress_ratio);
}

test "qwen4_exp config: the PLE layer id must name exactly one layer that exists" {
    try expectError(error.InvalidQwen4PleLayer, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ngram_size\":3"),
    ));
    try expectError(error.InvalidQwen4PleLayer, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[0]"),
    ));
    try expectError(error.InvalidQwen4PleLayer, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[49]"),
    ));
    try expectError(error.InvalidQwen4PleLayer, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[2,5]"),
    ));
    try expectError(error.InvalidQwen4PleLayer, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":[]"),
    ));
    try expectError(error.InvalidQwen4PleLayer, parseConfigFromJson(
        testing.allocator,
        qwen4CaseJson("\"ple_layer_ids\":2"),
    ));
    const c = try parseConfigFromJson(testing.allocator, qwen4CaseJson(QWEN4_GOOD_FIELDS));
    try testing.expectEqual(@as(i32, 1), c.ple_layer_idx);
}

test "qwen4 PLE placement: the layer loop must install exactly one PLE, at the configured layer" {
    try testing.expect(qwen4PleInstalledAt(&.{ false, true, false, false }, 1));
    try testing.expect(!qwen4PleInstalledAt(&.{ false, false, false, false }, 1));
    try testing.expect(!qwen4PleInstalledAt(&.{ true, true, false, false }, 1));
    try testing.expect(!qwen4PleInstalledAt(&.{ false, true, false, false }, 2));
    try testing.expect(!qwen4PleInstalledAt(&.{ false, true, false, false }, 4));
    // A negative index is a build that asks for no PLE (`loadQwen4Mtp` sets -1 for the head's layer).
    try testing.expect(qwen4PleInstalledAt(&.{false}, -1));
    try testing.expect(!qwen4PleInstalledAt(&.{true}, -1));
    try testing.expect(!qwen4PleInstalledAt(&.{ false, true, false, false }, -1));
    try testing.expect(qwen4PleInstalledAt(&.{ false, false }, -1));
    // ...while a config that DOES name a layer is unchanged.
    try testing.expect(!qwen4PleInstalledAt(&.{false}, 0));
    try testing.expect(qwen4PleInstalledAt(&.{true}, 0));
}

test "the n-gram table source: the bf16 override outranks streaming, streaming outranks the pack table" {
    var c = ModelConfig{ .model_type = "qwen4_exp", .weight_prefix = "language_model.model" };
    try std.testing.expectEqual(ModelConfig.NgramTableSource.quantized, c.ngramTableSource());
    c.expert_streaming = true;
    try std.testing.expectEqual(ModelConfig.NgramTableSource.bf16_streamed, c.ngramTableSource());
    c.expert_layout = .quantized_split;
    try std.testing.expectEqual(ModelConfig.NgramTableSource.quantized, c.ngramTableSource());
    c.expert_layout = .bf16_fused;
    var dir = [_]u8{ '/', 'x' };
    c.ngram_bf16_dir = dir[0..];
    try std.testing.expectEqual(ModelConfig.NgramTableSource.bf16_override, c.ngramTableSource());
    c.expert_streaming = false;
    try std.testing.expectEqual(ModelConfig.NgramTableSource.bf16_override, c.ngramTableSource());
}

test "qwen4_exp config: a geometry the forward divides by or indexes with is a named error" {
    const t = testing;
    const base = "\"model_type\":\"qwen4_exp\",\"hidden_size\":2560,\"num_hidden_layers\":48,\"head_dim\":256," ++
        "\"hc_count\":4,\"hc_lowrank\":320,\"ple_embed_dim\":2560,\"moe_intermediate_size\":640," ++
        "\"vocab_size\":248320," ++ QWEN4_GOOD_FIELDS;
    for ([_][]const u8{
        "{" ++ base ++ ",\"full_attention_interval\":0,\"num_attention_heads\":24,\"num_key_value_heads\":2,\"num_experts\":512,\"num_experts_per_tok\":10}",
        "{" ++ base ++ ",\"full_attention_interval\":4,\"num_attention_heads\":24,\"num_key_value_heads\":0,\"num_experts\":512,\"num_experts_per_tok\":10}",
        "{" ++ base ++ ",\"full_attention_interval\":4,\"num_attention_heads\":24,\"num_key_value_heads\":5,\"num_experts\":512,\"num_experts_per_tok\":10}",
        "{" ++ base ++ ",\"full_attention_interval\":4,\"num_attention_heads\":24,\"num_key_value_heads\":2,\"num_experts\":8,\"num_experts_per_tok\":10}",
    }) |doc| {
        try expectError(error.InvalidQwen4Geometry, parseConfigFromJson(t.allocator, doc));
    }
}

test "qwen4PleInstalledAt accepts the MTP head's deliberate -1 and still refuses a stray PLE" {
    try testing.expect(qwen4PleInstalledAt(&.{false}, -1));
    try testing.expect(!qwen4PleInstalledAt(&.{true}, -1));
}

test "qwen4_exp config: optional mtp_quant parses STQ and EXL3 (.mcg/.mul1) specs and rejects unsupported codebooks or pair_major" {
    const t = testing;
    const base = "\"model_type\":\"qwen4_exp\",\"hidden_size\":2560,\"num_hidden_layers\":48,\"head_dim\":256," ++
        "\"full_attention_interval\":4,\"num_attention_heads\":24,\"num_key_value_heads\":2," ++
        "\"num_experts\":512,\"num_experts_per_tok\":10,\"moe_intermediate_size\":640," ++
        "\"hc_count\":4,\"hc_lowrank\":320,\"ple_embed_dim\":2560,\"vocab_size\":248320," ++ QWEN4_GOOD_FIELDS;
    const ok_json = "{" ++ base ++ ",\"mtp_quant\":{\"format\":\"stq\",\"k\":4,\"codebook\":\"spec1\",\"window\":15,\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\"}}";
    const c = try parseConfigFromJson(t.allocator, ok_json);
    const mq = c.mtp_expert_quant orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(u32, 64), mq.rate.n);
    try t.expectEqual(sushi_trellis.format.Codebook.spec1, mq.codebook);
    try t.expectEqual(sushi_trellis.format.Window.w15, mq.window);
    try t.expect(mq.table != null);
    try t.expectEqual(sushi_trellis.format.TileOrder.pack, mq.tile_order);
    const mcfg = c.withMtpExpertQuant();
    try t.expectEqual(@as(u32, 64), mcfg.expert_quant_rate.n);
    try t.expectEqual(sushi_trellis.format.Codebook.spec1, mcfg.expert_quant_codebook);

    const ok_mcg = "{" ++ base ++ ",\"mtp_quant\":{\"format\":\"exl3\",\"k\":4,\"codebook\":\"mcg\",\"window\":15}}";
    const c_mcg = try parseConfigFromJson(t.allocator, ok_mcg);
    const mq_mcg = c_mcg.mtp_expert_quant orelse return error.TestUnexpectedResult;
    try t.expectEqual(sushi_trellis.format.Codebook.mcg, mq_mcg.codebook);
    try t.expectEqual(sushi_trellis.format.Window.w15, mq_mcg.window);
    try t.expectEqual(@as(?u8, null), mq_mcg.table);

    const ok_mul1 = "{" ++ base ++ ",\"mtp_quant\":{\"format\":\"exl3\",\"k\":3,\"codebook\":\"mul1\",\"window\":16}}";
    const c_mul1 = try parseConfigFromJson(t.allocator, ok_mul1);
    try t.expectEqual(sushi_trellis.format.Codebook.mul1, c_mul1.mtp_expert_quant.?.codebook);
    try t.expectEqual(@as(u32, 48), c_mul1.mtp_expert_quant.?.rate.n);

    const bad_alpha = "{" ++ base ++ ",\"mtp_quant\":{\"format\":\"exl3\",\"k\":4,\"codebook\":\"alpha\",\"window\":15}}";
    try expectError(error.InvalidQwen4ConfigField, parseConfigFromJson(t.allocator, bad_alpha));

    const bad_pm = "{" ++ base ++ ",\"mtp_quant\":{\"format\":\"stq\",\"k\":4,\"codebook\":\"spec1\",\"window\":15,\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\",\"tile_order\":\"pair_major\"}}";
    try expectError(error.TrellisTileOrderUnsupported, parseConfigFromJson(t.allocator, bad_pm));
}

test "parseConfigFromJson: qwen4_moe reads indexed_attention, derives cadence, parses output_gate_type, and allows optional PLE" {
    const t = testing;
    const json =
        \\{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe",
        \\ "image_token_id":248056,"video_token_id":248057,"vision_start_token_id":248053,"vision_end_token_id":248054,
        \\ "text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":8,
        \\ "layer_types":["linear_attention","linear_attention","linear_attention","indexed_attention",
        \\                "linear_attention","linear_attention","linear_attention","indexed_attention"],
        \\ "num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\ "hc_count":4,"hc_lowrank":320,"ple_layer_ids":[2],"ple_embed_dim":2048,"ple_conv_kernel_size":4,
        \\ "ngram_size":3,"heads_per_ngram":8,"ngram_vocab_size_base":20000000,"make_ngram_vocab_size_divisible_by":128,
        \\ "indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":256,"indexer_budget":2048,"indexer_compress_ratio":4,
        \\ "linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,
        \\ "num_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\ "eos_token_id":248044,"vocab_size":248320,"rms_norm_eps":1e-6,"output_gate_type":"sigmoid",
        \\ "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25,"mrope_section":[11,11,10],"mrope_interleaved":true}},
        \\ "quantization":{"group_size":64,"bits":4,"mode":"affine"}}
    ;
    const c = try parseConfigFromJson(t.allocator, json);
    try t.expectEqualStrings("qwen4_moe", c.model_type);
    try t.expect(arch_config.isOf(c, "qwen4"));
    try t.expectEqual(@as(u32, 4), c.full_attention_interval);
    try t.expect(c.isLinearLayer(0) and !c.isLinearLayer(3) and c.isLinearLayer(4) and !c.isLinearLayer(7));
    try t.expectEqual(@as(u32, 2), c.attnCacheLayerCount());
    try t.expectEqual(@as(u32, 256), c.indexer_head_dim);
    try t.expectEqual(@as(i32, 1), c.ple_layer_idx);
    try t.expect(c.kda_sigmoid_out_gate);

    // Text-only qwen4_moe_text with omitted output_gate_type defaults to silu and allows empty/omitted ple_layer_ids.
    const text_only =
        \\{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":4,
        \\ "layer_types":["linear_attention","linear_attention","linear_attention","indexed_attention"],
        \\ "num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\ "num_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":512,
        \\ "indexer_n_heads":4,"indexer_head_dim":256,"indexer_budget":2048,"indexer_compress_ratio":4,
        \\ "ple_layer_ids":[],"vocab_size":248320}
    ;
    const c2 = try parseConfigFromJson(t.allocator, text_only);
    try t.expectEqualStrings("qwen4_moe", c2.model_type);
    try t.expectEqual(@as(u32, 4), c2.full_attention_interval);
    try t.expectEqual(@as(i32, -1), c2.ple_layer_idx);
    try t.expect(!c2.kda_sigmoid_out_gate);

    // Explicit silu and invalid output_gate_type.
    const explicit_silu =
        \\{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":4,
        \\ "layer_types":["linear_attention","linear_attention","linear_attention","indexed_attention"],
        \\ "num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\ "num_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":512,
        \\ "output_gate_type":"silu","vocab_size":248320}
    ;
    const c3 = try parseConfigFromJson(t.allocator, explicit_silu);
    try t.expect(!c3.kda_sigmoid_out_gate);

    const bad_gate =
        \\{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":4,
        \\ "layer_types":["linear_attention","linear_attention","linear_attention","indexed_attention"],
        \\ "num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\ "num_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":512,
        \\ "output_gate_type":"tanh","vocab_size":248320}
    ;
    try expectError(error.InvalidQwen4ConfigField, parseConfigFromJson(t.allocator, bad_gate));

    // Non-periodic layer_types without full_attention_interval fails geometry validation.
    const non_periodic =
        \\{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":4,
        \\ "layer_types":["indexed_attention","linear_attention","linear_attention","indexed_attention"],
        \\ "num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\ "num_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":512,
        \\ "vocab_size":248320}
    ;
    try expectError(error.InvalidQwen4Geometry, parseConfigFromJson(t.allocator, non_periodic));
}

test "qwen4 resident BF16 loader remaps keys, splits trunk+MTP experts, folds norms, transposes conv1d, skips PLE, and bills resident bytes accurately" {
    const t = std.testing;
    const io = t.io;
    const a = t.allocator;
    const qwen4_load = @import("qwen4_load.zig");

    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const model_dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    // Native HF BF16 checkpoint in one mixed shard: trunk experts (2 experts, gate_up [2,4,2], down [2,2,2]),
    // delta norm (0.0 -> +1.0), conv1d [1,1,2] -> [1,2,1], PLE shard (must be skipped), MTP experts + norm,
    // lm_head, and vision tensor.
    // Use 0x3f80 (1.0), 0x4000 (2.0), 0x4040 (3.0), 0x4080 (4.0), 0x40a0 (5.0), 0x40c0 (6.0), 0x40e0 (7.0), 0x4100 (8.0).
    // Expert 0 gate=[1,2,3,4], up=[5,6,7,8]; Expert 1 gate=[2,3,4,5], up=[6,7,8,1].
    const gu_vals = [_]u16{
        0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0, 0x40e0, 0x4100,
        0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0, 0x40e0, 0x4100, 0x3f80,
    };
    const dn_vals = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0, 0x40e0, 0x4100 };
    const ple_vals = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080 };
    const gate_vals = [_]u16{ 0x3f80, 0x4000 };
    const norm_vals = [_]u16{0x0000}; // delta 0.0 -> folded 1.0 (0x3f80)
    const conv_vals = [_]u16{ 0x3f80, 0x4000 }; // [1,1,2] -> [1,2,1]
    const mtp_gu_vals = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080 }; // [1,4,1]: gate=[1,2], up=[3,4]
    const mtp_dn_vals = [_]u16{ 0x40a0, 0x40c0 };
    const mtp_norm_vals = [_]u16{0x3f80}; // delta 1.0 -> folded 2.0 (0x4000)
    const head_vals = [_]u16{ 0x3f80, 0x4000 };
    const vis_vals = [_]u16{ 0x4040, 0x4080 };

    const header =
        \\{"model.language_model.layers.0.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[2,4,2],"data_offsets":[0,32]},
        \\"model.language_model.layers.0.mlp.experts.down_proj":{"dtype":"BF16","shape":[2,2,2],"data_offsets":[32,48]},
        \\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[48,56]},
        \\"model.language_model.layers.0.mlp.gate.weight":{"dtype":"BF16","shape":[2],"data_offsets":[56,60]},
        \\"model.language_model.layers.0.self_attn.q_norm.weight":{"dtype":"BF16","shape":[1],"data_offsets":[60,62]},
        \\"model.language_model.layers.0.linear_attn.conv1d.weight":{"dtype":"BF16","shape":[1,1,2],"data_offsets":[62,66]},
        \\"mtp.layers.0.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[1,4,1],"data_offsets":[66,74]},
        \\"mtp.layers.0.mlp.experts.down_proj":{"dtype":"BF16","shape":[1,1,2],"data_offsets":[74,78]},
        \\"mtp.pre_fc_norm_hidden.weight":{"dtype":"BF16","shape":[1],"data_offsets":[78,80]},
        \\"lm_head.weight":{"dtype":"BF16","shape":[1,2],"data_offsets":[80,84]},
        \\"model.visual.patch_embed.bias":{"dtype":"BF16","shape":[2],"data_offsets":[84,88]}}
    ;
    const payload_len: usize = 88;
    const padded_header_len = std.mem.alignForward(usize, header.len, 8);
    const file_bytes = try a.alloc(u8, 8 + padded_header_len + payload_len);
    defer a.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], padded_header_len, .little);
    @memset(file_bytes[8 .. 8 + padded_header_len], ' ');
    @memcpy(file_bytes[8 .. 8 + header.len], header);
    var p = file_bytes[8 + padded_header_len ..];
    const chunks = [_][]const u8{
        std.mem.sliceAsBytes(&gu_vals),
        std.mem.sliceAsBytes(&dn_vals),
        std.mem.sliceAsBytes(&ple_vals),
        std.mem.sliceAsBytes(&gate_vals),
        std.mem.sliceAsBytes(&norm_vals),
        std.mem.sliceAsBytes(&conv_vals),
        std.mem.sliceAsBytes(&mtp_gu_vals),
        std.mem.sliceAsBytes(&mtp_dn_vals),
        std.mem.sliceAsBytes(&mtp_norm_vals),
        std.mem.sliceAsBytes(&head_vals),
        std.mem.sliceAsBytes(&vis_vals),
    };
    var cursor: usize = 0;
    for (chunks) |ch| {
        @memcpy(p[cursor .. cursor + ch.len], ch);
        cursor += ch.len;
    }
    try t.expectEqual(payload_len, cursor);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001.safetensors", .data = file_bytes });
    const index_json =
        \\{"weight_map":{
        \\"model.language_model.layers.0.mlp.experts.gate_up_proj":"model-00001.safetensors",
        \\"model.language_model.layers.0.mlp.experts.down_proj":"model-00001.safetensors",
        \\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":"model-00001.safetensors",
        \\"model.language_model.layers.0.mlp.gate.weight":"model-00001.safetensors",
        \\"model.language_model.layers.0.self_attn.q_norm.weight":"model-00001.safetensors",
        \\"model.language_model.layers.0.linear_attn.conv1d.weight":"model-00001.safetensors",
        \\"mtp.layers.0.mlp.experts.gate_up_proj":"model-00001.safetensors",
        \\"mtp.layers.0.mlp.experts.down_proj":"model-00001.safetensors",
        \\"mtp.pre_fc_norm_hidden.weight":"model-00001.safetensors",
        \\"lm_head.weight":"model-00001.safetensors",
        \\"model.visual.patch_embed.bias":"model-00001.safetensors"
        \\}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index_json });

    var cfg = ModelConfig{ .model_type = "qwen4_moe", .expert_layout = .bf16_fused, .quant_bits = 0 };
    // 1. Resident load with vision + MTP: keeps split trunk & MTP experts, folds delta norms, transposes conv1d, skips PLE.
    {
        var w = try model_weights.loadWeightsForConfig(io, a, model_dir, &cfg, true);
        defer w.deinit();
        try t.expect(w.get("model.language_model.layers.0.mlp.experts.gate_up_proj") == null);
        try t.expect(w.get("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight") == null);
        try t.expect(w.get("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight") == null);
        const gate_w = w.get("language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight") orelse return error.TestUnexpectedResult;
        const up_w = w.get("language_model.model.layers.0.mlp.switch_mlp.up_proj.weight") orelse return error.TestUnexpectedResult;
        const down_w = w.get("language_model.model.layers.0.mlp.switch_mlp.down_proj.weight") orelse return error.TestUnexpectedResult;
        try t.expectEqualSlices(c_int, &.{ 2, 2, 2 }, mlx.getShape(gate_w));
        try t.expectEqualSlices(c_int, &.{ 2, 2, 2 }, mlx.getShape(up_w));
        try t.expectEqualSlices(c_int, &.{ 2, 2, 2 }, mlx.getShape(down_w));
        try mlx.check(mlx.mlx_array_eval(gate_w));
        try mlx.check(mlx.mlx_array_eval(up_w));
        const want_gate = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080, 0x4000, 0x4040, 0x4080, 0x40a0 };
        const want_up = [_]u16{ 0x40a0, 0x40c0, 0x40e0, 0x4100, 0x40c0, 0x40e0, 0x4100, 0x3f80 };
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&want_gate), mlx.mlx_array_data_uint8(gate_w).?[0..16]);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&want_up), mlx.mlx_array_data_uint8(up_w).?[0..16]);

        const qnorm = w.get("language_model.model.layers.0.self_attn.q_norm.weight") orelse return error.TestUnexpectedResult;
        try mlx.check(mlx.mlx_array_eval(qnorm));
        try t.expectEqual(@as(u16, 0x3f80), std.mem.readInt(u16, mlx.mlx_array_data_uint8(qnorm).?[0..2], .little));

        const conv = w.get("language_model.model.layers.0.linear_attn.conv1d.weight") orelse return error.TestUnexpectedResult;
        try t.expectEqualSlices(c_int, &.{ 1, 2, 1 }, mlx.getShape(conv));

        const mtp_gate = w.get("language_model.mtp.layers.0.mlp.switch_mlp.gate_proj.weight") orelse return error.TestUnexpectedResult;
        const mtp_up = w.get("language_model.mtp.layers.0.mlp.switch_mlp.up_proj.weight") orelse return error.TestUnexpectedResult;
        try t.expect(w.get("language_model.mtp.layers.0.mlp.switch_mlp.down_proj.weight") != null);
        try t.expectEqualSlices(c_int, &.{ 1, 2, 1 }, mlx.getShape(mtp_gate));
        try t.expectEqualSlices(c_int, &.{ 1, 2, 1 }, mlx.getShape(mtp_up));
        const mtp_norm = w.get("language_model.mtp.pre_fc_norm_hidden.weight") orelse return error.TestUnexpectedResult;
        try mlx.check(mlx.mlx_array_eval(mtp_norm));
        try t.expectEqual(@as(u16, 0x4000), std.mem.readInt(u16, mlx.mlx_array_data_uint8(mtp_norm).?[0..2], .little));

        try t.expect(w.get("language_model.lm_head.weight") != null);
        try t.expect(w.get("model.visual.patch_embed.bias") != null);
    }

    // 2. Resident load honoring --no-mtp and --no-vision drops MTP and vision tensors cleanly.
    {
        var cfg_off = cfg;
        cfg_off.overrides.mtp = false;
        var w = try model_weights.loadWeightsForConfig(io, a, model_dir, &cfg_off, false);
        defer w.deinit();
        try t.expect(w.get("language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight") != null);
        try t.expect(w.get("language_model.mtp.layers.0.mlp.switch_mlp.gate_proj.weight") == null);
        try t.expect(w.get("language_model.mtp.pre_fc_norm_hidden.weight") == null);
        try t.expect(w.get("model.visual.patch_embed.bias") == null);
    }

    // 3. Resident byte billing excludes PLE (8 B) even inside a mixed shard and separates MTP (14 B) & vision (4 B).
    // Trunk = 32 + 16 + 4 + 2 + 4 + 4 = 62 B; MTP = 8 + 4 + 2 = 14 B; vision = 4 B; PLE = 8 B (excluded).
    const split_all = try model_weights.residentWeightBytes(io, a, model_dir, true, true, false);
    try t.expectEqual(@as(u64, 66), split_all.trunk); // 62 trunk + 4 vision
    try t.expectEqual(@as(u64, 14), split_all.mtp);
    const split_no_mtp_vis = try model_weights.residentWeightBytes(io, a, model_dir, false, false, false);
    try t.expectEqual(@as(u64, 62), split_no_mtp_vis.trunk);
    try t.expectEqual(@as(u64, 0), split_no_mtp_vis.mtp);
    // `residentLoadBytes` bills Cooler's page-rounded allocations (16 KiB per tensor):
    // 6 trunk tensors = 98_304 B, +1 vision tensor = 114_688 B, +3 MTP tensors = 163_840 B (PLE excluded).
    const load_bill_no_mtp = (try qwen4_load.residentLoadBytes(io, a, model_dir, &cfg, true, false)) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(u64, 7 * 16_384), load_bill_no_mtp);
    const load_bill_text = (try qwen4_load.residentLoadBytes(io, a, model_dir, &cfg, false, false)) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(u64, 6 * 16_384), load_bill_text);
    var tiny_cfg = cfg;
    tiny_cfg.vocab_size = 1;
    tiny_cfg.hidden_size = 2;
    const load_bill_mtp = (try qwen4_load.residentLoadBytes(io, a, model_dir, &tiny_cfg, true, true)) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(u64, 10 * 16_384), load_bill_mtp);

    // 4. Already-converted pack (`language_model.model.*`) must NOT trigger native BF16 delta-norm fold.
    var conv_tmp = t.tmpDir(.{ .iterate = true });
    defer conv_tmp.cleanup();
    var conv_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const conv_dir = conv_path_buf[0..try conv_tmp.dir.realPath(io, &conv_path_buf)];
    const conv_hdr = "{\"language_model.model.layers.0.self_attn.q_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}";
    const conv_pad = std.mem.alignForward(usize, conv_hdr.len, 8);
    const conv_file = try a.alloc(u8, 8 + conv_pad + 2);
    defer a.free(conv_file);
    std.mem.writeInt(u64, conv_file[0..8], conv_pad, .little);
    @memset(conv_file[8 .. 8 + conv_pad], ' ');
    @memcpy(conv_file[8 .. 8 + conv_hdr.len], conv_hdr);
    @memcpy(conv_file[8 + conv_pad ..], std.mem.sliceAsBytes(&[_]u16{0x3f80}));
    try conv_tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = conv_file });
    var w_conv = try model_weights.loadWeightsForConfig(io, a, conv_dir, &cfg, false);
    defer w_conv.deinit();
    const conv_qnorm = w_conv.get("language_model.model.layers.0.self_attn.q_norm.weight") orelse return error.TestUnexpectedResult;
    try mlx.check(mlx.mlx_array_eval(conv_qnorm));
    try t.expectEqual(@as(u16, 0x3f80), std.mem.readInt(u16, mlx.mlx_array_data_uint8(conv_qnorm).?[0..2], .little));
}

test "parseConfigFromJsonFor: a yarn_factor over a pack with a pinned mscale recomputes it for the new factor" {
    const a = testing.allocator;
    const pinned = try std.mem.replaceOwned(u8, a, QWEN4_YARN, "\"factor\": 4.0,", "\"factor\": 4.0, \"attention_factor\": 1.138629, \"attn_factor\": 0.5,");
    defer a.free(pinned);
    // The pack's own factor keeps its pinned value.
    const own = try model_parse.parseConfigFromJsonFor(a, pinned, null);
    try testing.expectApproxEqAbs(@as(f32, 1.138629), own.yarn_attention_factor, 1e-6);
    // yarn_factor 2 computes 0.1·ln(2)+1, not the stale x4 value.
    const two = try model_parse.parseConfigFromJsonFor(a, pinned, 2);
    try testing.expect(two.rope_yarn);
    try testing.expectApproxEqAbs(@as(f32, 2.0), two.yarn_factor, 1e-9);
    try testing.expectApproxEqAbs(@as(f32, 1.0693147), two.yarn_attention_factor, 1e-6);
    try testing.expectEqual(@as(u32, 524_288), two.max_position_embeddings);
    // Back at x4 through the setting, the mscale is HF's computed one for x4.
    const four = try model_parse.parseConfigFromJsonFor(a, pinned, 4);
    try testing.expectApproxEqAbs(@as(f32, 1.138629436111989), four.yarn_attention_factor, 1e-6);
}

test "qwen4 text-only config types resolve to qwen4 for stub facts, Cooler and loop support" {
    const flags = @import("../arch/flags.zig");
    for ([_][]const u8{ "qwen4_moe_text", "qwen4_exp_text" }) |t| {
        try testing.expect(arch_config.factsOfType(t) != null);
        try testing.expect(flags.archDeclaresLoop(t));
        const cfg: ModelConfig = .{ .model_type = t };
        try testing.expect(arch_config.isOf(&cfg, "qwen4"));
    }
}

test "qwen4 bounds: text EOS lists preserve every stop and the first integer seeds the hash" {
    defer setConfigOverrides(null);
    inline for (.{ "null", "[]", "[null]" }) |value| {
        setConfigOverrides("{\"text_config\":{\"eos_token_id\":" ++ value ++ "}}");
        const cfg = try parseConfigFromJson(testing.allocator, QWEN4_SHIPPED);
        try testing.expectEqual(0, cfg.num_eos_tokens);
    }
    setConfigOverrides(
        \\{"text_config":{"eos_token_id":[248044,248045]}}
    );
    const cfg = try parseConfigFromJson(testing.allocator, QWEN4_SHIPPED);
    try testing.expectEqualSlices(u32, &.{ 248044, 248045 }, cfg.eosTokenSlice());
    try testing.expectEqual(248044, cfg.ngram_eos);
    setConfigOverrides(
        \\{"eos_token_id":7,"text_config":{"eos_token_id":[null,248044,248045]}}
    );
    const root = try parseConfigFromJson(testing.allocator, QWEN4_SHIPPED);
    try testing.expectEqualSlices(u32, &.{7}, root.eosTokenSlice());
    try testing.expectEqual(248044, root.ngram_eos);
}

test "qwen4 bounds: PLE layer and layer count fit their storage" {
    defer setConfigOverrides(null);
    var cfg = try parseConfigFromJson(testing.allocator, QWEN4_SHIPPED);
    cfg.num_hidden_layers = 0;
    try expectError(error.InvalidQwen4Geometry, validateQwen4Config(&cfg));
    setConfigOverrides(
        \\{"text_config":{"num_hidden_layers":2147483648}}
    );
    try expectError(error.InvalidQwen4Geometry, parseConfigFromJson(testing.allocator, QWEN4_SHIPPED));
    setConfigOverrides(
        \\{"text_config":{"num_hidden_layers":2147483649,"ple_layer_ids":[2147483649]}}
    );
    try expectError(error.InvalidQwen4PleLayer, parseConfigFromJson(testing.allocator, QWEN4_SHIPPED));
}

test "qwen4 bounds: indexer shapes and ngram prime search are bounded" {
    try expectError(error.InvalidQwen4NgramVocab, parseConfigFromJson(testing.allocator, qwen4CaseJson(
        \\"ple_layer_ids":[2],"ngram_vocab_size_base":9223372036854775807
    )));
    const cfg = try parseConfigFromJson(testing.allocator, qwen4CaseJson(QWEN4_GOOD_FIELDS));
    inline for (.{ "indexer_n_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio" }) |key| {
        var bad = cfg;
        @field(bad, key) = 2147483648;
        try expectError(error.InvalidQwen4Indexer, validateQwen4Config(&bad));
    }
}

test "qwen4 bounds: omitted linear heads are allowed but explicit geometry must be usable" {
    defer setConfigOverrides(null);
    inline for (.{ "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim" }) |key| {
        setConfigOverrides("{\"text_config\":{\"" ++ key ++ "\":0}}");
        try expectError(error.InvalidQwen4Geometry, parseConfigFromJson(testing.allocator, fixtures.config));
    }
    setConfigOverrides(
        \\{"text_config":{"linear_num_key_heads":0,"linear_num_value_heads":0}}
    );
    try expectError(error.InvalidQwen4Geometry, parseConfigFromJson(testing.allocator, QWEN4_SHIPPED));
    setConfigOverrides(null);
    var cfg = try parseConfigFromJson(testing.allocator, QWEN4_SHIPPED);
    cfg.linear_num_key_heads = 16;
    try expectError(error.InvalidQwen4Geometry, validateQwen4Config(&cfg));
    cfg.linear_num_value_heads = 17;
    try expectError(error.InvalidQwen4Geometry, validateQwen4Config(&cfg));
}

test "qwen4 bounds: YaRN requires positive finite scales, reciprocal and ramp parameters" {
    defer setConfigOverrides(null);
    inline for (.{
        "\"beta_fast\":0",
        "\"beta_slow\":-1",
        "\"attention_factor\":-1",
        "\"attn_factor\":1e39",
        "\"factor\":1e-40",
        "\"attn_factor\":3.3e38",
        "\"attention_factor\":1,\"attn_factor\":0",
    }) |field| {
        setConfigOverrides("{\"text_config\":{\"rope_parameters\":{" ++ field ++ "}}}");
        try expectError(error.InvalidRopeScalingFactor, parseConfigFromJson(testing.allocator, QWEN4_YARN));
    }
}
