// Config parsing, JSON overrides, YaRN overlay, and processor/generation defaults extracted from model.zig.

const std = @import("std");
const log = @import("log.zig");
const model_discovery = @import("model_discovery.zig");
const expert_quant = @import("expert_quant.zig");
const pack_revision_mod = @import("pack_stamp.zig");
const sushi_exl3 = @import("sushi_exl3");
const model_settings_mod = @import("model_settings.zig");
const arch_config = @import("arch/config.zig");
const registry = @import("arch/registry.zig");
const model = @import("model.zig");
const ModelConfig = model.ModelConfig;
const QuantMode = model.QuantMode;

/// The config.json bytes of `model_dir` parsed under the per-model settings: the YaRN factor saved for it shapes the
/// parse here, so a load and the discovery stub (the advertised context) cannot read different RoPEs.
pub fn parseConfigText(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, content: []const u8) !ModelConfig {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    var settings = model_settings_mod.load(allocator, io, model_settings_mod.defaultPath(&buf));
    defer settings.deinit();
    const saved = settings.lookup(model_dir);
    var config = try parseConfigFromJsonFor(allocator, content, saved.yarn_factor);
    config.overrides.memory_budget_tenths = saved.memory_budget_gb orelse 0;
    config.overrides.weight_budget_tenths = saved.weight_budget_gb orelse 0;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(content, &digest, .{});
    config.config_sha256 = digest;
    return config;
}

pub fn parseConfig(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !ModelConfig {
    const path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(path);

    const file = std.Io.Dir.openFileAbsolute(io, path, .{}) catch |err| blk: {
        if (err != error.FileNotFound) return err;
        const params_path = try std.fmt.allocPrint(allocator, "{s}/params.json", .{model_dir});
        defer allocator.free(params_path);
        break :blk try std.Io.Dir.openFileAbsolute(io, params_path, .{});
    };
    defer file.close(io);

    var read_buf: [4096]u8 = undefined;
    var reader_state = file.reader(io, &read_buf);
    const content = try reader_state.interface.allocRemaining(allocator, .limited(10 * 1024 * 1024));
    defer allocator.free(content);

    var config = try parseConfigText(io, allocator, model_dir, content);
    errdefer config.deinit(allocator);
    config.overrides.memory_budget_tenths = 0;
    config.overrides.weight_budget_tenths = 0;
    config.gdn_state_f32 = model.qwen_gdn_f32;
    config.drop_expert = model.drop_expert;
    config.record_expert_usage = model.record_expert_usage;
    config.expert_usage_ranking = model.expert_usage_ranking;
    config.expert_usage_allround = model.expert_usage_allround;
    config.ssd_prefetch = model.ssd_prefetch;
    config.engram_flags = model.engram_flags;
    config.engram_env = @import("engram_store.zig").envOverrides();
    config.cooler.flag = if (arch_config.tagOf(&config)) |t| (if (model.cooler_off.contains(t)) false else null) else null;
    try arch_config.parseDir(&config, allocator, model_dir);
    if (config.supportsExpertStreaming()) {
        const layers: u16 = std.math.cast(u16, config.num_hidden_layers) orelse return error.InvalidQwen4ConfigField;
        const geo = try config.checkedExpertGeometry();
        if (expert_quant.layoutOfDirRange(allocator, io, config.model_type, model_dir, layers, geo.first_moe_layer, geo.last_moe_layer_excl)) |layout| {
            config.expert_layout = layout;
            if (layout == .mxfp4_individual) {
                config.quant_mode = .mxfp4;
                config.quant_bits = 4;
                config.quant_group_size = 32;
            }
            if (layout == .exl3_k4) {
                const parsed = std.json.parseFromSlice(std.json.Value, allocator, content, .{}) catch return error.ExpertLayoutUnsupported;
                defer parsed.deinit();
                if (parsed.value != .object) return error.ExpertLayoutUnsupported;
                const spec = try sushi_exl3.parseExpertQuant(parsed.value.object);
                try sushi_exl3.admitTopK(config.num_experts_per_tok);
                config.expert_quant_rate = spec.rate;
                config.expert_quant_codebook = spec.codebook;
                config.expert_quant_window = spec.window;
                config.expert_quant_table = spec.table;
                config.expert_quant_rates = spec.rates;
                config.expert_tile_order = spec.tile_order;
                // An arch reads the orders its facts name; the index must name the order the config does.
                const facts = arch_config.facts(&config) orelse arch_config.Facts{};
                if (spec.tile_order == .pair_major and !facts.reads_pair_major) return error.Exl3TileOrderUnsupported;
                if (try expert_quant.tileOrderOfDir(allocator, io, model_dir) != spec.tile_order) return error.Exl3TileOrderMismatch;
                if (spec.tile_order == .pack and !facts.reads_pack_order) {
                    if (!@import("builtin").is_test) log.err("[load] {s} stores its routed experts in the pack order, which {s} does not read: run `sushi repack {s}`\n", .{ model_dir, config.model_type, model_dir });
                    return error.Exl3TileOrderUnsupported;
                }
                config.expert_rate_groups = try sushi_exl3.pack.widestRateGroupsOfDir(allocator, io, model_dir);
                var k_buf: [8]u8 = undefined;
                log.info("[expert-exl3] engaged K={s} codebook={s} window={s}\n", .{ spec.rate.kText(&k_buf), @tagName(spec.codebook), spec.window.text() });
            }
            arch_config.adoptLayout(&config);
        } else if (expert_quant.hasGroupedExl3Index(allocator, io, model_dir)) {
            return error.ExpertLayoutUnsupported;
        }
    }

    // Model-author sampling recommendations ride in a sibling file. Optional —
    // any failure (missing file, bad JSON) leaves the fields null.
    const gen_path = try std.fmt.allocPrint(allocator, "{s}/generation_config.json", .{model_dir});
    defer allocator.free(gen_path);
    if (std.Io.Dir.openFileAbsolute(io, gen_path, .{})) |gen_file| {
        defer gen_file.close(io);
        var gen_buf: [4096]u8 = undefined;
        var gen_reader = gen_file.reader(io, &gen_buf);
        if (gen_reader.interface.allocRemaining(allocator, .limited(1024 * 1024))) |gen_content| {
            defer allocator.free(gen_content);
            const gd = try parseGenerationDefaultsFromJson(gen_content);
            config.gen_temperature = gd.temperature;
            config.gen_top_p = gd.top_p;
            config.gen_top_k = gd.top_k;
            config.gen_enable_thinking = gd.enable_thinking;
            config.mergeEosTokens(gd.eos_token_ids[0..gd.num_eos]);
        } else |_| {}
    } else |_| {}
    // Community re-quants often ship NO generation_config.json; fill the
    // still-null truncation knobs with the family's documented defaults so
    // omitted-field resolution never bottoms out at untruncated sampling.
    config.applyFamilySamplingDefaults();

    // Qwen image sizing is processor metadata rather than an architecture
    // constant. Prefer processor_config.json and fill any missing field from
    // the older preprocessor_config.json layout.
    if (config.qwen_vision or config.glm5_vision) {
        var vision_defaults = VisionProcessorDefaults{};
        const processor_files = [_][]const u8{
            "processor_config.json",
            "preprocessor_config.json",
        };
        for (processor_files) |name| {
            const processor_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, name });
            defer allocator.free(processor_path);
            if (std.Io.Dir.openFileAbsolute(io, processor_path, .{})) |processor_file| {
                defer processor_file.close(io);
                var processor_buf: [4096]u8 = undefined;
                var processor_reader = processor_file.reader(io, &processor_buf);
                if (processor_reader.interface.allocRemaining(allocator, .limited(1024 * 1024))) |processor_content| {
                    defer allocator.free(processor_content);
                    const parsed_defaults = parseVisionProcessorDefaultsFromJson(processor_content);
                    if (vision_defaults.min_pixels == null)
                        vision_defaults.min_pixels = parsed_defaults.min_pixels;
                    if (vision_defaults.max_pixels == null)
                        vision_defaults.max_pixels = parsed_defaults.max_pixels;
                    if (vision_defaults.min_image_tokens == null)
                        vision_defaults.min_image_tokens = parsed_defaults.min_image_tokens;
                    if (vision_defaults.max_video_tokens == null)
                        vision_defaults.max_video_tokens = parsed_defaults.max_video_tokens;
                    if (vision_defaults.max_image_tokens == null)
                        vision_defaults.max_image_tokens = parsed_defaults.max_image_tokens;
                } else |_| {}
            } else |_| {}
        }
        if (vision_defaults.min_pixels != null and
            vision_defaults.max_pixels != null and
            vision_defaults.min_pixels.? > vision_defaults.max_pixels.?)
        {
            vision_defaults = .{};
        }
        config.qv_min_pixels = vision_defaults.min_pixels orelse 0;
        config.qv_max_pixels = vision_defaults.max_pixels orelse 0;
        if (config.glm5_vision) {
            config.vision_min_image_tokens = vision_defaults.min_image_tokens orelse 16;
            config.vision_max_image_tokens = vision_defaults.max_image_tokens orelse 8000;
            config.vision_max_video_tokens = vision_defaults.max_video_tokens orelse 240000;
            if (config.vision_min_image_tokens > config.vision_max_image_tokens) return error.InvalidGlmVisionConfig;
        }
    }

    return config;
}

/// Sampling recommendations parsed out of a model's generation_config.json.
pub const GenerationDefaults = struct {
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?u32 = null,
    /// `default_chat_template_kwargs.enable_thinking` — the checkpoint's own
    /// thinking default. null when absent or not a bool.
    enable_thinking: ?bool = null,
    /// `eos_token_id` (scalar or list): HF stops generation on these, and a
    /// checkpoint may name the chat terminator ONLY here.
    eos_token_ids: [8]u32 = @splat(0),
    num_eos: usize = 0,
};

/// Image-area limits parsed from a Qwen processor configuration.
pub const VisionProcessorDefaults = struct {
    min_pixels: ?u32 = null,
    max_pixels: ?u32 = null,
    /// The cap is on MERGED tokens, not pixels.
    max_image_tokens: ?u32 = null,
    min_image_tokens: ?u32 = null,
    max_video_tokens: ?u32 = null,
};

fn positiveJsonU32(value: ?std.json.Value) ?u32 {
    const actual = value orelse return null;
    return switch (actual) {
        .integer => |i| if (i > 0) std.math.cast(u32, i) else null,
        else => null,
    };
}

/// Parse both processor layouts used by Qwen checkpoints:
/// `image_processor.{min_pixels,max_pixels}` and
/// `size.{shortest_edge,longest_edge}`.
pub fn parseVisionProcessorDefaultsFromJson(content: []const u8) VisionProcessorDefaults {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const parsed_value = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), content, .{}) catch return .{};
    if (parsed_value != .object) return .{};

    const root = parsed_value.object;
    const processor = if (root.get("image_processor")) |value|
        if (value == .object) value.object else root
    else
        root;

    var defaults = VisionProcessorDefaults{
        .min_pixels = positiveJsonU32(processor.get("min_pixels")),
        .max_pixels = positiveJsonU32(processor.get("max_pixels")),
        .max_image_tokens = positiveJsonU32(processor.get("max_image_tokens")),
        .min_image_tokens = positiveJsonU32(processor.get("min_image_tokens")),
        .max_video_tokens = if (root.get("video_processor")) |v| if (v == .object) positiveJsonU32(v.object.get("max_image_tokens")) else null else null,
    };
    if (processor.get("size")) |value| {
        if (value == .object) {
            if (defaults.min_pixels == null)
                defaults.min_pixels = positiveJsonU32(value.object.get("shortest_edge"));
            if (defaults.max_pixels == null)
                defaults.max_pixels = positiveJsonU32(value.object.get("longest_edge"));
        }
    }
    if (defaults.min_pixels != null and
        defaults.max_pixels != null and
        defaults.min_pixels.? > defaults.max_pixels.?)
    {
        return .{};
    }
    return defaults;
}

/// Pure parser for generation_config.json content. Total: malformed JSON or
/// out-of-range values yield nulls — a corrupt config must never pin
/// sampling to an extreme. (`do_sample` is deliberately ignored: HF uses it
/// for greedy-vs-sample mode selection, which the request's own temperature
/// already expresses.)
/// An `eos_token_id` of `generation_config.json` that is no token id fails the read by name.
fn eosTokenId(i: i64) error{InvalidGenerationConfig}!u32 {
    return std.math.cast(u32, i) orelse {
        log.err("[load] generation_config.json: eos_token_id {d} is not a token id\n", .{i});
        return error.InvalidGenerationConfig;
    };
}

pub fn parseGenerationDefaultsFromJson(content: []const u8) error{InvalidGenerationConfig}!GenerationDefaults {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const parsed_value = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), content, .{}) catch return .{};
    if (parsed_value != .object) return .{};
    const root = parsed_value.object;

    var gd = GenerationDefaults{};
    if (root.get("temperature")) |v| {
        const t: ?f32 = switch (v) {
            .float => |f| @floatCast(f),
            .integer => |i| @floatFromInt(i),
            else => null,
        };
        if (t) |tv| {
            if (tv >= 0.0 and tv <= 2.0) gd.temperature = tv;
        }
    }
    if (root.get("top_p")) |v| {
        const p: ?f32 = switch (v) {
            .float => |f| @floatCast(f),
            .integer => |i| @floatFromInt(i),
            else => null,
        };
        if (p) |pv| {
            if (pv > 0.0 and pv <= 1.0) gd.top_p = pv;
        }
    }
    if (root.get("top_k")) |v| {
        switch (v) {
            .integer => |i| if (i > 0 and i <= 1000) {
                gd.top_k = std.math.cast(u32, i);
            },
            else => {},
        }
    }
    if (root.get("eos_token_id")) |v| {
        switch (v) {
            .integer => |i| {
                gd.eos_token_ids[0] = try eosTokenId(i);
                gd.num_eos = 1;
            },
            .array => |arr| for (arr.items) |item| {
                if (item == .integer) {
                    const tid = try eosTokenId(item.integer);
                    if (gd.num_eos < gd.eos_token_ids.len) {
                        gd.eos_token_ids[gd.num_eos] = tid;
                        gd.num_eos += 1;
                    }
                }
            },
            else => {},
        }
    }
    // The checkpoint's own chat-template kwargs. Only a real bool counts —
    // anything else leaves the field null and the arch default in charge.
    if (root.get("default_chat_template_kwargs")) |v| {
        if (v == .object) {
            if (v.object.get("enable_thinking")) |et| {
                if (et == .bool) gd.enable_thinking = et.bool;
            }
        }
    }
    return gd;
}

const setting_source = @import("setting_source.zig");

pub const setConfigOverrides = setting_source.setConfigOverrides;
pub const getConfigOverrides = setting_source.getConfigOverrides;

/// Deep-merge `overrides` into a config.json document: objects merge key by key
/// — so `{"text_config":{"rope_parameters":{"rope_type":"yarn","factor":4}}}`
/// keeps every sibling it passes through, exactly like vLLM's
/// `_apply_dict_overrides` — and anything else replaces. The whole merge lives
/// in an arena that dies before this returns; only the re-serialized bytes (in
/// `allocator`) escape.
pub fn mergeConfigJson(allocator: std.mem.Allocator, base: []const u8, overrides: []const u8) ![]const u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var dst = try std.json.parseFromSliceLeaky(std.json.Value, a, base, .{});
    const src = try std.json.parseFromSliceLeaky(std.json.Value, a, overrides, .{});
    if (dst != .object or src != .object) return error.ConfigOverridesMustBeObject;
    try mergeObjects(a, &dst.object, src.object);
    var out: std.Io.Writer.Allocating = .init(a);
    var jws: std.json.Stringify = .{ .writer = &out.writer, .options = .{} };
    try dst.jsonStringify(&jws);
    return allocator.dupe(u8, out.written());
}

fn mergeObjects(a: std.mem.Allocator, dst: *std.json.ObjectMap, src: std.json.ObjectMap) !void {
    var it = src.iterator();
    while (it.next()) |e| {
        if (dst.getPtr(e.key_ptr.*)) |p| {
            if (p.* == .object and e.value_ptr.* == .object) {
                // The handle is copied, so a rehash inside the recursion would
                // be lost — merge through the copy and store it back. `p` stays
                // valid: `dst` itself is not written during the recursion.
                var child = p.object;
                try mergeObjects(a, &child, e.value_ptr.object);
                p.* = .{ .object = child };
                continue;
            }
        }
        // Keys and values are arena-owned by the override document, which
        // outlives this merge.
        try dst.put(a, e.key_ptr.*, e.value_ptr.*);
    }
}

/// The overlay a per-model `yarn_factor` puts on a config.json: `1` resets YaRN back to native RoPE and the model's
/// native window; `2` or `4` applies YaRN of `factor` over the native window with the window scaled to match. A config
/// that already declares YaRN is resolved from its own `original_max_position_embeddings`, so a factor never stacks on
/// a factor. A pinned `attention_factor`/`attn_factor` was calibrated for the config's own factor, so the overlay clears
/// both and the loader computes the mscale for the new one. Caller frees.
pub fn yarnOverrideDoc(allocator: std.mem.Allocator, content: []const u8, factor: u8) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const root = try cfgObject(try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), content, .{}));
    const nested = if (root.get("text_config")) |tc| tc == .object else false;
    const cfg = if (nested) root.get("text_config").?.object else root;
    const native = model_discovery.ropeFacts(cfg).native;
    if (native == 0) return error.YarnNativeWindowUnknown;
    if (factor == 0) return error.InvalidRopeScalingFactor;
    const body = if (factor == 1)
        try std.fmt.allocPrint(allocator, "\"max_position_embeddings\":{d},\"rope_parameters\":{{\"rope_type\":\"default\"}}", .{native})
    else blk: {
        const widened = std.math.mul(u32, native, factor) catch return error.YarnWindowTooLarge;
        break :blk try std.fmt.allocPrint(allocator, "\"max_position_embeddings\":{d},\"rope_parameters\":{{\"rope_type\":\"yarn\",\"factor\":{d}.0,\"original_max_position_embeddings\":{d},\"attention_factor\":null,\"attn_factor\":null}}", .{ widened, factor, native });
    };
    defer allocator.free(body);
    return if (nested)
        std.fmt.allocPrint(allocator, "{{\"text_config\":{{{s}}}}}", .{body})
    else
        std.fmt.allocPrint(allocator, "{{{s}}}", .{body});
}

/// Whether `--config-overrides` names the RoPE or the window, which then outrank a per-model `yarn_factor`.
pub fn configOverridesSetRope() bool {
    const raw = getConfigOverrides() orelse return false;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), raw, .{}) catch return false;
    if (doc != .object) return false;
    const names_rope = struct {
        fn at(o: std.json.ObjectMap) bool {
            return o.get("rope_parameters") != null or o.get("max_position_embeddings") != null;
        }
    }.at;
    if (names_rope(doc.object)) return true;
    return if (doc.object.get("text_config")) |tc| tc == .object and names_rope(tc.object) else false;
}

pub fn parseConfigFromJson(allocator: std.mem.Allocator, content: []const u8) !ModelConfig {
    return parseConfigFromJsonFor(allocator, content, null);
}

/// `parseConfigFromJson` under a per-model `yarn_factor`. The overlay layers under `--config-overrides`, so the launch flag wins.
pub fn parseConfigFromJsonFor(allocator: std.mem.Allocator, content: []const u8, yarn_factor: ?u8) !ModelConfig {
    var applied: ?u8 = null;
    const per_model: ?[]const u8 = if (yarn_factor) |f| blk: {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const root = try cfgObject(try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), content, .{}));
        const mt = if (cfgField(root, "model_type")) |v| try cfgString(v) else "";
        if (!arch_config.readsYarn(mt)) break :blk null;
        const doc = try yarnOverrideDoc(allocator, content, f);
        defer allocator.free(doc);
        applied = f;
        break :blk try mergeConfigJson(allocator, content, doc);
    } else null;
    defer if (per_model) |m| allocator.free(m);

    // The launch-time overrides apply to EVERY parse (primary load, on-demand
    // load, discovery stubs), so the advertised context and the loaded model
    // can never disagree about what window the checkpoint has.
    const merged: ?[]const u8 = if (getConfigOverrides()) |ov| blk: {
        break :blk try mergeConfigJson(allocator, per_model orelse content, ov);
    } else null;
    defer if (merged) |m| allocator.free(m);

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, merged orelse per_model orelse content, .{});
    defer parsed.deinit();

    const root = try cfgObject(parsed.value);
    var config = ModelConfig{};

    // Detect model_type from top-level (or infer Mistral 5 consolidated params.json when absent)
    const model_type: []const u8 = if (cfgField(root, "model_type")) |v|
        try cfgString(v)
    else if (root.get("hybrid_layer_pattern") != null and root.get("gdp") != null)
        "mistral5"
    else
        "";

    // Determine which object to read config from: text_config (nested) or root (flat)
    config.pack_revision = try pack_revision_mod.fromConfig(allocator, root);
    errdefer if (config.pack_revision) |*r| r.deinit(allocator);

    const cfg_obj = if (cfgField(root, "text_config")) |tc_val| try cfgObject(tc_val) else root;

    // Parse common fields
    if (cfgField(cfg_obj, "vocab_size")) |v| config.vocab_size = try cfgInt(u32, v);
    if (cfgField(cfg_obj, "hidden_size")) |v| config.hidden_size = try cfgInt(u32, v);
    if (cfgField(cfg_obj, "intermediate_size")) |v| {
        config.intermediate_size = try cfgInt(u32, v);
        config.intermediate_size_declared = true;
    }
    if (cfgField(cfg_obj, "num_hidden_layers")) |v| config.num_hidden_layers = try cfgInt(u32, v);
    if (cfgField(cfg_obj, "num_attention_heads")) |v| config.num_attention_heads = try cfgInt(u32, v);
    if (cfgField(cfg_obj, "num_key_value_heads")) |v| config.num_key_value_heads = try cfgInt(u32, v);
    if (cfgField(cfg_obj, "head_dim")) |v| config.head_dim = try cfgInt(u32, v);
    if (cfgField(cfg_obj, "max_position_embeddings")) |v| config.max_position_embeddings = try cfgInt(u32, v);
    if (cfgField(cfg_obj, "rms_norm_eps")) |v| config.rms_norm_eps = try cfgF32(v);
    if (cfgField(cfg_obj, "rope_theta")) |v| {
        if (v == .array and admitsArrayRopeTheta(model_type)) {
            // Per-layer rope_theta array is parsed and validated by the arch's `parseFamily`.
        } else {
            config.rope_theta = try cfgF32(v);
        }
    }
    if (cfgField(cfg_obj, "query_pre_attn_scalar")) |v| config.query_pre_attn_scalar = try cfgInt(u32, v);

    // MoE fields (guard against JSON null values)
    if (cfg_obj.get("num_experts")) |v| {
        if (v == .integer) config.num_experts = try cfgInt(u32, v);
    }
    if (cfg_obj.get("num_experts_per_tok")) |v| {
        if (v == .integer) config.num_experts_per_tok = try cfgInt(u32, v);
    }
    if (cfg_obj.get("top_k_experts")) |v| {
        if (v == .integer) config.num_experts_per_tok = try cfgInt(u32, v);
    }
    if (cfg_obj.get("moe_intermediate_size")) |v| {
        if (v == .integer) config.moe_intermediate_size = try cfgInt(u32, v);
    }
    if (cfg_obj.get("shared_expert_intermediate_size")) |v| {
        if (v == .integer) config.shared_expert_intermediate_size = try cfgInt(u32, v);
    }

    // Linear attention (GatedDeltaNet) fields
    if (cfgField(cfg_obj, "linear_num_key_heads")) |v| config.linear_num_key_heads = try cfgInt(u32, v);
    if (cfgField(cfg_obj, "linear_num_value_heads")) |v| config.linear_num_value_heads = try cfgInt(u32, v);
    if (cfgField(cfg_obj, "linear_key_head_dim")) |v| config.linear_key_head_dim = try cfgInt(u32, v);
    if (cfgField(cfg_obj, "linear_value_head_dim")) |v| config.linear_value_head_dim = try cfgInt(u32, v);
    if (cfgField(cfg_obj, "linear_conv_kernel_dim")) |v| config.linear_conv_kernel_dim = try cfgInt(u32, v);

    // Hybrid attention
    if (cfgField(cfg_obj, "full_attention_interval")) |v| config.full_attention_interval = try cfgInt(u32, v);
    if (cfg_obj.get("attn_output_gate")) |v| {
        if (v == .bool) config.attn_output_gate = v.bool;
    }

    if (cfgField(cfg_obj, "bos_token_id") orelse root.get("bos_token_id")) |v| {
        if (v == .integer and v.integer >= 0) config.bos_token_id = try cfgInt(u32, v);
    }

    // Rope parameters (nested)
    if (cfg_obj.get("rope_parameters")) |rp_val| {
        if (rp_val == .object) {
            if (cfgField(rp_val.object, "rope_theta")) |v| config.rope_theta = try cfgF32(v);
            if (cfgField(rp_val.object, "partial_rotary_factor")) |v| {
                const prf = try cfgF32(v);
                if (!std.math.isFinite(prf) or prf <= 0.0) return error.InvalidConfigField;
                config.partial_rotary_factor = prf;
            }
        }
    }

    // Sliding window
    if (cfg_obj.get("sliding_window")) |v| {
        if (v == .null) {
            config.has_sliding_window = false;
        } else {
            config.sliding_window = try cfgInt(u32, v);
            config.has_sliding_window = true;
        }
    }
    if (cfgField(cfg_obj, "sliding_window_pattern")) |v| {
        const pat = try cfgInt(u32, v);
        if (pat == 0) return error.InvalidConfigField;
        config.sliding_window_pattern = pat;
    }

    // Dual RoPE bases (sliding layers)
    if (cfg_obj.get("rope_local_base_freq")) |v| config.rope_local_base_freq = jsonFloat(v);
    if (cfg_obj.get("rope_scaling")) |rs_val| {
        if (rs_val == .object) {
            if (rs_val.object.get("factor")) |v| config.rope_scaling_factor = jsonFloat(v);
        }
    }

    // Explicit layer_types array
    if (cfg_obj.get("layer_types")) |lt_val| {
        if (lt_val == .array) {
            config.has_explicit_layer_types = true;
            for (lt_val.array.items, 0..) |item, i| {
                if (i >= 128) break;
                if (item == .string) {
                    config.layer_is_global[i] = std.mem.eql(u8, item.string, "full_attention") or
                        std.mem.eql(u8, item.string, "indexed_attention");
                }
            }
        }
    }

    // Tie word embeddings
    if (root.get("tie_word_embeddings")) |v| {
        if (v == .bool) config.tie_word_embeddings = v.bool;
    }
    if (cfg_obj.get("tie_word_embeddings")) |v| {
        if (v == .bool) config.tie_word_embeddings = v.bool;
    }

    // Check root level for max_position_embeddings (may not be in text_config)
    if (config.max_position_embeddings == 0) {
        if (root.get("max_position_embeddings")) |v| {
            if (v == .integer) config.max_position_embeddings = try cfgInt(u32, v);
        }
    }

    // Parse quantization from top level
    if (cfgField(root, "quantization")) |q_val| {
        const q = try cfgObject(q_val);
        if (cfgField(q, "bits")) |v| config.quant_bits = try cfgInt(u32, v);
        if (cfgField(q, "group_size")) |v| config.quant_group_size = try cfgInt(u32, v);
        if (q.get("mode")) |v| {
            if (v == .string) {
                config.quant_mode = QuantMode.fromString(v.string) orelse {
                    log.err("unsupported quantization mode '{s}' (supported: affine, mxfp4, mxfp8)\n", .{v.string});
                    return error.UnsupportedQuantMode;
                };
            }
        }
        // MLX ships affine kernels only for bits {2,3,4,5,6,8} (ops.cpp
        // rejects the rest at quantize() time, but an ALREADY-quantized
        // checkpoint skips that check and dies at Metal kernel load during
        // warmup — an uncatchable process kill). Reject at parse instead.
        if (config.quant_mode == .affine and config.quant_bits != 0) {
            switch (config.quant_bits) {
                2, 3, 4, 5, 6, 8 => {},
                else => {
                    log.err("unsupported affine quantization: {d}-bit (this MLX runtime supports 2, 3, 4, 5, 6, 8)\n", .{config.quant_bits});
                    return error.UnsupportedQuantBits;
                },
            }
        }
        // Scan predicate / per-tensor override entries for mixed-quant billing prior to weight load
        // and fold an order-independent digest into `config.quant_overrides_hash` for Cooler manifest scoping.
        const hashOverride = struct {
            fn entry(key: []const u8, kind: u8, mode: u8, bits: u32, gs: u32) u64 {
                var h = std.hash.Wyhash.init(0x9e37_79b9_7f4a_7c15);
                h.update(key);
                h.update(&[_]u8{ 0xff, kind, mode });
                h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, bits)));
                h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, gs)));
                return h.final();
            }
        }.entry;
        var q_it = q.iterator();
        while (q_it.next()) |entry| {
            const key = entry.key_ptr.*;
            if (std.mem.eql(u8, key, "bits") or std.mem.eql(u8, key, "group_size") or std.mem.eql(u8, key, "mode")) continue;
            if (entry.value_ptr.* == .bool) {
                config.quant_overrides_hash +%= hashOverride(key, 0, 0, @intFromBool(entry.value_ptr.bool), 0);
                continue;
            }
            if (entry.value_ptr.* != .object) continue;
            const ov = entry.value_ptr.object;
            if (ov.get("bits") == null and ov.get("group_size") == null and ov.get("mode") == null) continue;
            const ov_bits: u32 = if (cfgField(ov, "bits")) |bv| try cfgInt(u32, bv) else config.quant_bits;
            const ov_gs: u32 = if (cfgField(ov, "group_size")) |gv| try cfgInt(u32, gv) else config.quant_group_size;
            const explicit_mode: ?QuantMode = if (ov.get("mode")) |mv|
                if (mv == .string) QuantMode.fromString(mv.string) orelse {
                    log.err("unsupported quantization mode '{s}' (supported: affine, mxfp4, mxfp8)\n", .{mv.string});
                    return error.UnsupportedQuantMode;
                } else null
            else
                null;
            const ov_mode: QuantMode = explicit_mode orelse
                if (config.quant_mode != .affine and (ov_gs == 64 or (ov_bits != 4 and ov_bits != 8)))
                    .affine
                else
                    config.quant_mode;
            config.quant_overrides_hash +%= hashOverride(key, 1, @backingInt(ov_mode), ov_bits, ov_gs);
            if (ov_mode == .affine and ov_bits > 0) {
                if ((ov_gs == 64 or ov_gs == 128) and (ov_bits == 4 or ov_bits == 5 or ov_bits == 6 or ov_bits == 8)) {
                    config.affine_prefill.has_int8_dense = true;
                    if (ov_gs == 64) config.affine_prefill.has_int8_gs64 = true;
                    if (config.isMoe()) config.affine_prefill.has_int8_moe = true;
                } else {
                    config.affine_prefill.has_dq_fallback = true;
                }
            }
        }
    }

    // EOS tokens
    if (root.get("eos_token_id")) |v| {
        switch (v) {
            .integer => config.addEosToken(try cfgInt(u32, v)),
            .array => |arr| {
                for (arr.items) |item| {
                    if (item == .integer) config.addEosToken(try cfgInt(u32, item));
                }
            },
            else => {},
        }
    }

    // Image token ID (top-level or in mm_tokens_per_image config)
    if (root.get("image_token_id")) |v| {
        if (v == .integer) config.image_token_id = try cfgInt(u32, v);
    }
    if (root.get("image_token_index")) |v| {
        if (v == .integer and config.image_token_id == 0) config.image_token_id = try cfgInt(u32, v);
    }

    if (arch_config.ofConfigType(model_type)) |tag| {
        try arch_config.parseFamily(&config, tag, root, cfg_obj);
    } else {
        // Not served: the weight loader refuses it by name (`ArchitectureUnsupported`). A type this build left out keeps its own name.
        config.model_type = for (registry.registered_model_types) |t| {
            if (std.mem.eql(u8, t, model_type)) break t;
        } else "unsupported";
    }
    if (config.rope_yarn and (!std.math.isFinite(config.yarn_factor) or config.yarn_factor <= 0.0)) {
        return error.InvalidConfigField;
    }
    if (config.affine_prefill.has_int8_dense and config.isMoe()) {
        config.affine_prefill.has_int8_moe = true;
    }

    config.overrides.yarn_factor = applied;
    return config;
}

pub fn jsonFloat(v: std.json.Value) f32 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| @floatCast(f),
        else => 0.0,
    };
}

// Config JSON is untrusted: a field of the wrong JSON type or out of its range is
// `error.InvalidConfigField`, never a bare union read or `@intCast` (illegal in ReleaseFast).

/// A field, with JSON null read as absent: an optional left at its default.
pub fn cfgField(obj: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    const v = obj.get(key) orelse return null;
    return if (v == .null) null else v;
}

pub fn cfgInt(comptime T: type, v: std.json.Value) !T {
    if (v != .integer) return error.InvalidConfigField;
    return std.math.cast(T, v.integer) orelse error.InvalidConfigField;
}

fn admitsArrayRopeTheta(model_type: []const u8) bool {
    const tag = arch_config.ofConfigType(model_type) orelse return false;
    return switch (tag) {
        inline else => |t| @hasDecl(registry.Mod(t), "per_layer_rope_theta") and registry.Mod(t).per_layer_rope_theta,
    };
}

pub fn cfgF32(v: std.json.Value) !f32 {
    const out: f32 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| @floatCast(f),
        else => return error.InvalidConfigField,
    };
    if (!std.math.isFinite(out)) return error.InvalidConfigField;
    return out;
}

pub fn cfgObject(v: std.json.Value) !std.json.ObjectMap {
    return if (v == .object) v.object else error.InvalidConfigField;
}

fn cfgString(v: std.json.Value) ![]const u8 {
    return if (v == .string) v.string else error.InvalidConfigField;
}
