//! Mistral 5 (Nano-95B & Flash-422B), resident text+vision weights and Cooler execution.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const host = @import("../arch/host.zig");
const ac = @import("../arch/config.zig");
const traits = @import("../arch/traits.zig");
const runtime = @import("mistral5_model.zig");
const native = @import("mistral5_state.zig");
pub const mistral5_config = @import("mistral5_config.zig");
pub const Config = @import("../model.zig").ModelConfig;
pub const OwnConfig = mistral5_config.Config;
pub const Model = *trunk.Trunk;
pub const State = native.State;
pub const Ctx = native.Ctx;
pub const flags = @import("mistral5_flags.zig");
pub const chat = @import("mistral5_chat.zig");
pub const media = @import("mistral5_media.zig");
pub const drafter = @import("mistral5_mtp.zig");
pub const spec_rounds = @import("mistral5_drafter.zig");
pub const sched = @import("mistral5_sched.zig");
pub const prefix = @import("mistral5_prefix.zig");
pub const bill = @import("mistral5_bill.zig");
pub const load = @import("mistral5_load.zig");
pub const kld = @import("mistral5_calib_capture.zig");
pub const cooler: ac.Cooler = .{ .opt_out = null };
pub const cooler_contract = @import("mistral5_contract.zig");
pub const model_types = chat.model_types;
pub const config_types = model_types;
pub const discovery_types = model_types;
pub const samplingDefaults = chat.samplingDefaults;
pub const packs = struct {
    pub const product = "Mistral 5";
    pub const aliases = [_]ac.Alias{
        .{ .name = "nemochonk-nano", .tag = "fast6", .repo = "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi", .is_default = true, .tier_gb = 64, .recommend_gb = 64, .streams_experts = true },
        .{ .name = "nemochonk-flash", .tag = "fast6", .repo = "beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi", .is_default = true, .tier_gb = 128, .recommend_gb = 256, .streams_experts = true },
    };
};
pub const pack_layout: ac.PackLayout = .{ .prefix = "", .router_suffix = "gate.weight", .head = .{ .layer = "mtp_layers.0" } };
pub const config_facts: ac.Facts = .{
    .reads_pair_major = true,
    .reads_own_source = true,
    .reads_pack_order = false,
    .renders_own_chat_template = true,
    .thinks_by_default = true,
    .serves_video = false,
    .moe_scores_f32 = true,
    .state_beside_kv = true,
    .scores_picked_keys = true,
    .skips_mtp_weights_when_off = true,
    .streams_experts = true,
    .resident_bf16 = true,
    .vision_on_streamed = true,
    .fills_slabs_in_place = true,
    .expert_source = .mxfp4_w12,
    .mtp_head_markers = &.{"\"mtp_linear.weight\""},
};

pub fn serveDefaults(comptime D: type) D {
    return .{ .ram_budget = true };
}

/// Mistral 5 MTP head (with its own 1 MoE layer) stays resident beside streamed trunk experts on both dense and ragged packs.
pub const streamed_mtp_head = struct {
    pub const phrase = "a Mistral 5 pack that ships MTP";
    pub fn supported(layout: @import("../expert_quant.zig").Layout) bool {
        return layout == .mxfp4_w12 or layout == .mxfp4_w12_ragged;
    }
};

pub fn streamedResidentSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const Config) !?@import("../model_weights.zig").ResidentSplit {
    return try load.streamedSplit(io, allocator, model_dir, config);
}

pub const cache_bias_scale: @import("../model_settings.zig").CacheBiasScale = .{
    .low = 0.05,
    .medium = 0.15,
    .high = 0.35,
    .max = 1.0,
};

pub fn expertStream(config: *const Config) ac.ExpertStreamTraits {
    if (config.mistral5) |*c| if (bill.isPair1(c)) return .{ .resident_only = true };
    return .{ .cache_bias = true };
}

pub const memory_bill = struct {
    pub fn hasMtpTensors(catalog: *const @import("../checkpoint_catalog.zig").CheckpointCatalog) bool {
        return catalog.hasWeight("mtp_linear.weight");
    }

    pub fn disableDrafter(config: *Config) void {
        if (config.mistral5) |*c| c.mtp = null;
    }

    pub const catalogResidentSplit = load.catalogResidentSplit;
};

pub fn shipsHead(io: std.Io, a: std.mem.Allocator, dir: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{}) catch return false;
    defer d.close(io);
    const raw = d.readFileAlloc(io, @import("mistral5_store.zig").index_name, a, .limited(64 << 20)) catch return false;
    defer a.free(raw);
    return std.mem.indexOf(u8, raw, "\"mtp_linear.weight\"") != null;
}

pub fn kvBytesPerToken(config: *const Config) ?u64 {
    const c = config.mistral5 orelse return null;
    return bill.kvBytesPerToken(&c);
}

pub fn drafterOn(config: *const Config) bool {
    const c = config.mistral5 orelse return false;
    return config.stream_mtp_head and c.mtp != null;
}

pub fn cacheLayoutNamespace(config: *const Config) ?[]const u8 {
    if (!drafterOn(config)) return "mistral5-gdp-dsa-v1";
    if (config.mistral5) |c| if (c.mtp) |h| if (h.dsa.fp8_kv_cache) return "mistral5-gdp-dsa-mtp-fp8-v1";
    return "mistral5-gdp-dsa-mtp-v1";
}

pub fn parseConfig(config: *Config, _: std.json.ObjectMap, obj: std.json.ObjectMap) !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bytes = try std.json.Stringify.valueAlloc(a, std.json.Value{ .object = obj }, .{});
    const c = try OwnConfig.parseParamsJson(a, bytes);
    if (c.n_kv_heads != 1 or c.head_dim != 256 or !c.unemb_fp32 or c.dim > 8192 or
        c.wide_res.num_streams != 3 or
        c.gdp.n_qk_heads != c.gdp.n_v_heads or c.gdp.n_v_heads > 128 or
        c.gdp.qk_head_dim != 128 or c.gdp.v_head_dim != 64 or
        c.gdp.conv_kernel_size != 4 or c.gdp.num_householder != 3 or
        c.dsa.topk != 2048 or c.dsa.head_dim != 128 or !c.dsa.fp8_indexer or
        (!bill.isPair1(&c) and !c.moe.mxfp4) or c.moe.num_shared_experts != 1 or !c.moe.latent_rms_norm or
        c.moe.num_experts > 512 or c.moe.top_k > 16 or c.moe.latent_dim > 2048 or
        !c.moe.use_load_balancing_bias or !c.moe.shortcut_moe or
        c.num_gdp_blocks > native.max_gdp or c.num_dsa_blocks > native.max_dsa)
        return error.Mistral5UnsupportedGeometry;
    if (c.mtp) |h| {
        if (h.n_layers != 1 or h.depth != drafter.checkpoint_depth or !h.is_moe or
            h.dsa.topk != 2048 or h.dsa.head_dim != 128 or !h.dsa.fp8_indexer)
            return error.Mistral5UnsupportedMtp;
    }
    config.mistral5 = c;
    config.mistral5.?.applyRuntimeFlags(true);
    config.model_type = model_types[0];
    config.serve_defaults = serveDefaults(@TypeOf(config.serve_defaults));
    config.weight_prefix = "";
    config.addEosToken(2);
    config.vocab_size = c.vocab_size;
    config.hidden_size = c.dim;
    config.num_hidden_layers = c.n_blocks;
    config.num_attention_heads = c.n_heads;
    config.num_key_value_heads = c.n_kv_heads;
    config.head_dim = c.head_dim;
    config.rms_norm_eps = c.norm_eps;
    config.intermediate_size = c.hidden_dim;
    config.max_position_embeddings = c.max_pos;
    config.num_experts = c.moe.num_experts;
    config.num_experts_per_tok = c.moe.top_k;
    config.moe_intermediate_size = c.moe.expert_hidden_dim;
    config.expert_hidden = c.moe.latent_dim;
    config.moe_layer_count = c.num_moe_blocks;
    var first_moe: ?u32 = null;
    var last_moe_excl: ?u16 = null;
    for (c.layerSlice(), 0..) |l, i| {
        if (l.ffn == .moe) {
            if (first_moe == null) first_moe = @intCast(i);
            last_moe_excl = @intCast(i + 1);
        }
    }
    config.first_k_dense_replace = first_moe orelse c.n_blocks;
    config.last_moe_layer_excl = last_moe_excl;
    if (obj.get("vision_encoder")) |ve| if (ve != .null) {
        const vc = try @import("mistral5_vision.zig").VisionConfig.parseParamsObject(a, obj);
        vc.apply(config);
    };
}

pub fn init(_: std.Io, a: std.mem.Allocator, config: Config, weights: *trunk.Weights, _: api.Stream) !trunk.Trunk {
    const s = @import("../cooler_side.zig").stream(&config) orelse return error.Mistral5RequiresCooler;
    var shell = try host.initHost(a, config, s);
    errdefer host.deinitHost(&shell);
    const m = try runtime.Model.init(a, &config, weights, s);
    if (m.stream) |engine| engine.cache_bias = config.effectiveExpertCacheBias();
    shell.arch_state.mistral5 = .{ .model = m, .weights = &m.storage };
    host.finishCoolerBoot(&config);
    return shell;
}

pub fn deinit(xfm: Model) void {
    xfm.arch_state.mistral5.deinit(xfm.allocator);
    host.deinitHost(xfm);
}

pub fn resetCache(xfm: Model) !void {
    (try runtime.of(xfm)).own.reset();
    try host.resetHost(xfm);
}

pub fn warmup(xfm: Model) !void {
    try host.warmupHost(xfm);
    const m = try runtime.of(xfm);
    const scope = api.enter(m.s);
    defer scope.end();
    try @import("mistral5_mlp.zig").warmRows(@import("metallib.zig").head_rows);
}
pub const forward = runtime.forwardTrunk;
pub fn lmHeadForDraft(xfm: Model, x: api.Arr) !api.Arr {
    return (try runtime.of(xfm)).lmHead(x);
}
pub fn ownsModuleDecodeState(_: Model) bool {
    return false;
}

pub const kernel_traits: traits.KernelTraits = .{};
pub const billing_traits = traits.make(traits.BillingTraits, .{
    .load_ships_head = shipsHead,
    .load_warmup = bill.loadWarmup,
    .request_bill = bill.requestBill,
    .disk_token_bytes = bill.diskTokenBytes,
    .checkpoints_required = prefix.checkpointsRequired,
    .checkpoint_reserve = prefix.checkpointReserve,
});
pub const runtime_traits = traits.make(traits.RuntimeTraits, .{
    .init = init,
    .deinit = deinit,
    .reset_cache = resetCache,
    .warmup = warmup,
    .forward = forward,
    .lm_head_for_draft = lmHeadForDraft,
    .owns_module_decode_state = ownsModuleDecodeState,
    .load_weights = load.weights,
    .load_resident_bytes = load.residentLoadBytes,
});
pub const PrefixTypes = traits.PrefixTraits(prefix.State, void, void);
pub const prefix_traits = traits.make(PrefixTypes, .{
    .restore_point_model = prefix.restorePointModel,
    .checkpoint_max = prefix.checkpointMax,
    .disk_checkpoint_cap = prefix.disk_checkpoint_cap,
    .set_disk_grown_spec = prefix.setDiskGrownSpec,
    .capture_request = prefix.captureRequest,
    .capture_checkpoint = prefix.captureCheckpoint,
    .reset = prefix.reset,
    .state_digest = prefix.stateDigest,
    .restore_disk = prefix.restoreDisk,
    .restore_entry = prefix.restoreEntry,
    .request_checkpoint_stride = prefix.requestCheckpointStride,
    .request_capture_stride = prefix.requestCaptureStride,
    .request_capture_backoff = prefix.requestCaptureBackoff,
    .request_chunk_end = prefix.requestChunkEnd,
});
pub const SpecTypes = traits.SpecTraits(drafter.Head, void);
pub const spec_traits = traits.make(SpecTypes, .{
    .kinds = &drafter.kinds,
    .head_kind = drafter.head_kind,
    .uses_drafter_rounds = true,
    .head_of = drafter.headOf,
    .drafter_diag = drafter.drafterDiag,
    .stage_block = drafter.stageBlock,
    .solo_cost_priors = drafter.soloCostPriors,
});
pub const spec_round_traits = traits.make(traits.SpecRoundTraits, .{
    .next_drafter_round = spec_rounds.nextDrafterRound,
    .drafter_resume_after_forced = spec_rounds.drafterResumeAfterForced,
});

test "mistral5 fixture retains the Nano layout and separates MTP cache keys" {
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, chat.fixtures.config, .{});
    defer parsed.deinit();
    var config: Config = .{};
    try parseConfig(&config, parsed.value.object, parsed.value.object);
    try std.testing.expectEqualSlices(u32, &.{2}, config.eosTokenSlice());
    try std.testing.expectEqual(40, config.num_hidden_layers);
    try std.testing.expectEqual(3, config.first_k_dense_replace);
    try std.testing.expectEqual(@as(?u16, 38), config.last_moe_layer_excl);
    try std.testing.expectEqual(5280, kvBytesPerToken(&config).?);
    try std.testing.expect(config.mistral5.?.fp8_trunk);
    try std.testing.expect(config.mistral5.?.mtp.?.shortcut_moe);
    try std.testing.expect(config.has_vision);
    try std.testing.expect(media.claims(&config));
    try std.testing.expectEqual(@as(u32, 3072), config.qv_out_hidden);
    var xfm: trunk.Trunk = undefined;
    xfm.config = config;
    try std.testing.expectEqual(@as(?@import("../drafter_rows.zig").CostPriors, null), spec_traits.solo_cost_priors.?(&xfm));
    xfm.config.expert_resident = true;
    const priors = spec_traits.solo_cost_priors.?(&xfm).?;
    try std.testing.expectEqual(@as(f32, 0.7), priors.step_ms);
    const policy = @import("../drafter_rows.zig").Policy.initWithPriors(.{}, drafter.stageBlock(&xfm), priors);
    try std.testing.expectEqual(drafter.max_rows, Ctx.verifyRowsMax(&config));
    try std.testing.expectEqual(8, policy.rows(&@as([drafter.depth]f32, @splat(12))));
    try std.testing.expect(config.mistral5.?.mtp.?.dsa.fp8_kv_cache);
    config.stream_mtp_head = false;
    const plain = cacheLayoutNamespace(&config).?;
    config.stream_mtp_head = true;
    try std.testing.expectEqualStrings("mistral5-gdp-dsa-mtp-fp8-v1", cacheLayoutNamespace(&config).?);
    try std.testing.expect(!std.mem.eql(u8, plain, cacheLayoutNamespace(&config).?));
}

test "mistral5 parseConfig accepts Flash-422B and wires Pixtral 30L vision" {
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, chat.fixtures.flash_config, .{});
    defer parsed.deinit();
    var config: Config = .{};
    try parseConfig(&config, parsed.value.object, parsed.value.object);
    const c = config.mistral5.?;
    try std.testing.expectEqualSlices(u32, &.{2}, config.eosTokenSlice());
    try std.testing.expectEqual(@as(u32, 52), config.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 5632), config.hidden_size);
    try std.testing.expectEqual(@as(u32, 40), c.num_gdp_blocks);
    try std.testing.expectEqual(@as(u32, 12), c.num_dsa_blocks);
    try std.testing.expect(!c.fp8_trunk);
    try std.testing.expect(!c.moe.bias_on_score);
    try std.testing.expectEqual(@as(?f32, -20.0), c.gdp.lower_bound);
    try std.testing.expect(!c.mtp.?.shortcut_moe);
    try std.testing.expectEqual(@as(u64, 7920), kvBytesPerToken(&config).?);
    try std.testing.expect(config.has_vision);
    try std.testing.expect(media.claims(&config));
    try std.testing.expectEqual(@as(u32, 10), config.image_token_id);
    try std.testing.expectEqual(@as(u32, 30), config.qv_depth);
    try std.testing.expectEqual(@as(u32, 5632), config.qv_out_hidden);
    var xfm: trunk.Trunk = undefined;
    xfm.config = config;
    try std.testing.expectEqual(@as(?@import("../drafter_rows.zig").CostPriors, null), spec_traits.solo_cost_priors.?(&xfm));
    xfm.config.expert_resident = true;
    try std.testing.expectEqual(@as(f32, 2.2), spec_traits.solo_cost_priors.?(&xfm).?.step_ms);
}

test "mistral5 params.json stub meta and consolidated index MTP advertisement" {
    const model_discovery = @import("../model_discovery.zig");
    const mtp = @import("../mtp.zig");
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "m5-pack");
    var dir = try tmp.dir.openDir(io, "m5-pack", .{});
    defer dir.close(io);

    const params_json =
        \\{"dim":3072,"n_layers":77,"vocab_size":131072,"max_seq_len":262144,
        \\ "hybrid_layer_pattern":"M-*EM-",
        \\ "gdp":{"n_qk_heads":48,"n_v_heads":48},
        \\ "moe":{"num_experts":128,"num_experts_per_tok":6,"expert_latent_dim":1024,"expert_hidden_dim":1792},
        \\ "vision_encoder":{"hidden_size":2048}}
    ;
    try dir.writeFile(io, .{ .sub_path = "params.json", .data = params_json });
    try dir.writeFile(io, .{ .sub_path = "consolidated.safetensors.index.json", .data = "{\"weight_map\":{\"mtp_linear.weight\":\"consolidated-00001.safetensors\"}}" });

    const meta = model_discovery.parseStubMeta(a, params_json, false);
    try testing.expect(meta.found);
    try testing.expectEqualStrings("mistral5", meta.modelType());
    try testing.expectEqual(@as(u32, 3072), meta.hidden_size);
    try testing.expectEqual(@as(u32, 3), meta.num_hidden_layers);
    try testing.expectEqual(@as(u32, 262144), meta.max_position_embeddings);
    try testing.expect(meta.is_moe);
    try testing.expectEqual(@as(u32, 128), meta.num_experts);
    try testing.expectEqual(@as(u32, 6), meta.num_experts_per_tok);
    try testing.expectEqual(@as(u32, 1024), meta.expert_hidden);
    try testing.expectEqual(@as(u32, 1792), meta.moe_intermediate_size);
    try testing.expect(meta.has_vision);
    try testing.expect(meta.has_chat);
    try testing.expect(mtp.dirAdvertisesMtp(io, a, dir));
}

test "mistral5 resident calibration capture" {
    try kld.testCaptureOptions();
}
