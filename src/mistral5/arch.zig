//! Mistral 5 (Nano-95B & Flash-422B), resident text+vision weights and Cooler execution.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const host = @import("../arch/host.zig");
const ac = @import("../arch/config.zig");
const traits = @import("../arch/traits.zig");
const tp_kit = @import("../arch/tp_kit.zig");
const types = @import("mistral5_types.zig");
const fwd_call = @import("mistral5_forward_call.zig");
const native = @import("mistral5_state.zig");
const m5_tp = @import("mistral5_tp.zig");
const tp = @import("../tp_types.zig");
const envelope_hash = @import("../tensor/plan/envelope_hash.zig");
pub const mistral5_config = @import("mistral5_config.zig");
pub const Config = @import("../model.zig").ModelConfig;
pub const OwnConfig = mistral5_config.Config;
pub const Model = *trunk.Trunk;
pub const State = native.State;
pub const Ctx = native.Ctx;
pub const flags = @import("mistral5_flags.zig");
pub const media = @import("mistral5_media.zig");
pub const drafter = fwd_call.drafter;
pub const spec_rounds = @import("mistral5_drafter.zig");
pub const sched = @import("mistral5_sched.zig");
pub const prefix = @import("mistral5_prefix.zig");
pub const bill = @import("mistral5_bill.zig");
pub const kv_offload = bill.kv_offload;
pub const load = struct {
    pub const isStreamingActive = fwd_call.load.isStreamingActive;
    pub const weights = fwd_call.load.weights;
    pub const visionWeights = fwd_call.load.visionWeights;
    pub const visionAttachBytes = fwd_call.load.visionAttachBytes;
    pub const residentLoadBytes = fwd_call.load.residentLoadBytes;
    pub const catalogResidentSplit = fwd_call.load.catalogResidentSplit;
    pub const streamedSplit = fwd_call.load.streamedSplit;
    pub const followUntilWarmDone = m5_tp.followUntilWarmDone;
};
pub const kld = @import("mistral5_kld_capture.zig");
pub const cooler_contract = @import("mistral5_contract.zig");
pub const model_types = @import("../arch/meta.zig").archs.mistral5.model_types;
pub const config_types = model_types;
pub const discovery_types = model_types;
pub const sampling_defaults = mistral5_config.sampling_defaults;
pub const samplingDefaults = mistral5_config.samplingDefaults;
pub const packs = struct {
    pub const product = "Mistral 5";
    pub const aliases = [_]ac.Alias{
        .{ .name = "nemochonk-nano", .tag = "2bpw", .repo = "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw", .is_default = false, .tier_gb = 32, .recommend_gb = 32, .streams_experts = true },
        .{ .name = "nemochonk-nano", .tag = "2.75bpw", .repo = "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2.75bpw", .is_default = false, .tier_gb = 48, .recommend_gb = 48, .streams_experts = true },
        .{ .name = "nemochonk-nano", .tag = "lossless", .repo = "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi", .is_default = true, .tier_gb = 64, .recommend_gb = 64, .streams_experts = true },
        .{ .name = "nemochonk-flash", .tag = "2.4bpw", .repo = "beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw", .is_default = false, .tier_gb = 128, .recommend_gb = 128, .streams_experts = true },
        .{ .name = "nemochonk-flash", .tag = "lossless", .repo = "beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi", .is_default = true, .tier_gb = 128, .recommend_gb = 256, .streams_experts = true },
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
    // Named, so each request picks its width and steps down where a chunk no longer fits.
    .prefill_start_width = 8192,
    .scores_picked_keys = true,
    .skips_mtp_weights_when_off = true,
    .streams_experts = true,
    .resident_bf16 = true,
    .vision_on_streamed = true,
    .fills_slabs_in_place = true,
    .expert_source = .mxfp4_w12,
    .mtp_head_markers = &.{"\"mtp_linear.weight\""},
    .tp_vision_rank0_only = true,
    .trims_pool_per_layer_wide = true,
};

pub fn serveDefaults(comptime D: type) D {
    return .{ .ram_budget = true };
}

/// Mistral 5 MTP head (with its own 1 MoE layer) stays resident beside streamed trunk experts on MXFP4 and PAIR1 packs.
pub const streamed_mtp_head = struct {
    pub const phrase = "a Mistral 5 pack that ships MTP";
    pub fn supported(layout: @import("../expert_quant.zig").Layout) bool {
        return layout == .mxfp4_w12 or layout == .mxfp4_w12_ragged or layout == .pair1_w12;
    }
};

pub fn streamedResidentSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const Config) !?@import("../model_weights.zig").ResidentSplit {
    return try load.streamedSplit(io, allocator, model_dir, config);
}

/// Resident GPU weight bytes held beside the Mistral 5 trunk (`--lora <dir>` adapter pairs).
pub fn residentExtra(config: *const Config) u64 {
    return config.lora.residentBytes();
}

const expert_bias_contract = @import("../expert_bias/contract.zig");
const expert_bias_preset = @import("../expert_bias/preset.zig");

pub const cache_bias_scale: expert_bias_preset.CacheBiasScale = expert_bias_preset.CacheBiasScale.unified;

pub const ExpertBiasSpec = struct {
    pub const descriptor: expert_bias_contract.BiasSpecDescriptor = .{
        .arch = "mistral5",
        .supports_auto = true,
        .has_gap_sampler = true,
        .has_warmup_guard = true,
        .has_prefix_isolation = true,
        .preset_scale = cache_bias_scale,
    };

    pub fn routerScoreKind(config: *const Config) ?expert_bias_contract.RouterScoreKind {
        const c = OwnConfig.ofPtr(config) orelse return null;
        if (c.hybridProbe()) return null;
        return if (c.moe.bias_on_score) .positive_score_with_bias else .signed_logit_with_bias;
    }
};

pub const expert_bias_token: expert_bias_contract.ExpertBiasToken = expert_bias_contract.bindModel(ExpertBiasSpec);

pub fn expertStream(config: *const Config) ac.ExpertStreamTraits {
    if (OwnConfig.ofPtr(config)) |c| if (c.hybridProbe()) return .{ .resident_only = true };
    return .{ .cache_bias = true };
}

pub const memory_bill = struct {
    pub fn hasMtpTensors(catalog: *const @import("../checkpoint_catalog.zig").CheckpointCatalog) bool {
        return catalog.hasWeight("mtp_linear.weight");
    }

    pub fn disableDrafter(config: *Config) void {
        if (OwnConfig.ofMut(config)) |c| c.mtp = null;
    }

    pub const catalogResidentSplit = load.catalogResidentSplit;
};

pub fn shipsHead(io: std.Io, a: std.mem.Allocator, dir: []const u8) bool {
    if (@import("../checkpoint_catalog.zig").CheckpointCatalog.currentFor(dir)) |cat| {
        return memory_bill.hasMtpTensors(cat);
    }
    var d = std.Io.Dir.cwd().openDir(io, dir, .{}) catch return false;
    defer d.close(io);
    const raw = d.readFileAlloc(io, types.index_name, a, .limited(64 << 20)) catch return false;
    defer a.free(raw);
    return std.mem.indexOf(u8, raw, "\"mtp_linear.weight\"") != null;
}

pub fn kvBytesPerToken(config: *const Config) ?u64 {
    const c = OwnConfig.ofPtr(config) orelse return null;
    return bill.kvBytesPerToken(c);
}

pub fn drafterOn(config: *const Config) bool {
    const c = OwnConfig.ofPtr(config) orelse return false;
    return config.stream_mtp_head and c.mtp != null;
}

pub fn tpShardSpec(self: *const Config, rank: u32, size: u32) !?tp.TpShardSpec {
    const c = OwnConfig.ofPtr(self) orelse return error.SushiTpUnsupportedArch;
    const world = try tp.TpWorld.checkedFromSize(size);
    if (!world.isDistributed()) return null;
    const shard = try types.ShardInfo.fromConfig(c, rank, size);
    const moe_sharding: tp.MoeSharding = .{
        .expert_id = .{
            .expert_alignment = 1,
            .codec = types.codecOf(self),
        },
    };
    const spec: tp.TpShardSpec = .{
        .rank = rank,
        .size = world,
        .wire = TpModelSpec.wireGeometry(self),
        .attn_heads = .{ .lo = shard.q_head_lo, .hi = shard.q_head_hi, .total = shard.full_n_heads },
        .moe_sharding = moe_sharding,
        .drafter_locality = TpModelSpec.drafter_locality,
        .head_locality = TpModelSpec.head_locality,
        .vocab = tp.ShardRange.full(c.vocab_size),
    };
    try spec.validateWithToken(tp_arch_token);
    return spec;
}

/// Explicit allowlist of `OwnConfig` fields that are rank-local and intentionally excluded from the
/// cluster-wide TP handshake digest (empty: every `OwnConfig` field is cluster-wide from `params.json`).
pub const tp_digest_rank_local_skip: []const []const u8 = &.{};

/// Comptime-exhaustive payload hashed by `tpConfigDigest`. Every `OwnConfig` field MUST appear here
/// with identical name and type OR in `tp_digest_rank_local_skip` (enforced by the comptime check below).
pub const TpDigestFields = struct {
    dim: u32,
    n_sublayers: u32,
    n_blocks: u32,
    head_dim: u32,
    hidden_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    norm_eps: f32,
    vocab_size: u32,
    max_pos: u32,
    clamp_scale: f32,
    unemb_fp32: bool,
    pack: ?mistral5_config.PackConfig,
    fp8_trunk: bool,
    quantize_attn_projections: bool,
    quantize_indexer_q_projection: bool,
    wide_res: mistral5_config.WideResidualConfig,
    gdp: mistral5_config.GdpConfig,
    dsa: mistral5_config.DsaConfig,
    moe: mistral5_config.MoeConfig,
    mtp: ?mistral5_config.MtpConfig,
    vision: ?mistral5_config.VisionConfig,
    layers_buf: [mistral5_config.max_blocks]mistral5_config.LayerSpec,
    sublayer_buf: [mistral5_config.max_sublayers]u16,
    num_gdp_blocks: u32,
    num_dsa_blocks: u32,
    num_moe_blocks: u32,
    num_dense_blocks: u32,
    // Runtime ModelConfig execution-mode flags that must match across all TP ranks.
    drafter_on: bool,
    expert_resident: bool,
    expert_streaming: bool,
};

comptime {
    for (@typeInfo(OwnConfig).@"struct".field_names) |fname| {
        const in_digest = @hasField(TpDigestFields, fname);
        var in_skip = false;
        for (tp_digest_rank_local_skip) |skipped| {
            if (std.mem.eql(u8, fname, skipped)) {
                in_skip = true;
                break;
            }
        }
        if (in_digest and in_skip) {
            @compileError("mistral5 TpDigestFields: OwnConfig field '" ++ fname ++ "' is in both TpDigestFields and tp_digest_rank_local_skip");
        }
        if (!in_digest and !in_skip) {
            @compileError("mistral5 TpDigestFields: OwnConfig field '" ++ fname ++ "' is neither hashed in TpDigestFields nor listed in tp_digest_rank_local_skip");
        }
        if (in_digest and @FieldType(OwnConfig, fname) != @FieldType(TpDigestFields, fname)) {
            @compileError("mistral5 TpDigestFields: field '" ++ fname ++ "' type mismatch with OwnConfig");
        }
    }
    for (tp_digest_rank_local_skip) |skipped| {
        if (!@hasField(OwnConfig, skipped)) {
            @compileError("mistral5 TpDigestFields: tp_digest_rank_local_skip entry '" ++ skipped ++ "' does not exist on OwnConfig");
        }
    }
}

pub fn tpConfigDigest(self: *const Config, h: *std.crypto.hash.sha2.Sha256, _: ?*const Config.TpDigestEnvForTest) void {
    const c = OwnConfig.ofPtr(self) orelse return;
    var payload: TpDigestFields = undefined;
    inline for (@typeInfo(OwnConfig).@"struct".field_names) |fname| {
        if (comptime @hasField(TpDigestFields, fname)) {
            @field(payload, fname) = @field(c, fname);
        }
    }
    if (c.n_blocks < mistral5_config.max_blocks) @memset(payload.layers_buf[c.n_blocks..], .{});
    if (c.n_sublayers < mistral5_config.max_sublayers) @memset(payload.sublayer_buf[c.n_sublayers..], 0);
    payload.drafter_on = drafterOn(self);
    payload.expert_resident = self.expert_resident;
    payload.expert_streaming = self.expert_streaming;
    envelope_hash.hashStruct(h, payload);

    // Hash collective- and dispatch-affecting SUSHI_M5_* env vars using each flag's exact runtime
    // parser semantics so asymmetric ranks fail fast at handshake.
    const io_util = @import("../io_util.zig");
    const greedy_head_on: u64 = @intFromBool(if (std.c.getenv("SUSHI_M5_GREEDY_HEAD")) |v| io_util.diagEnvValueOn(v) else true);
    const gate_nax_on: u64 = @intFromBool(if (std.c.getenv("SUSHI_M5_GATE_NAX")) |v| blk: {
        const s = std.mem.span(v);
        break :blk !std.mem.eql(u8, s, "0") and !std.ascii.eqlIgnoreCase(s, "false") and !std.ascii.eqlIgnoreCase(s, "off");
    } else true);
    const tile8_on: u64 = @intFromBool(if (std.c.getenv("SUSHI_M5_GDP_TRACE_TILE8")) |v| blk: {
        const s = std.mem.trim(u8, std.mem.span(v), " \t\r\n");
        break :blk s.len == 0 or (!std.mem.eql(u8, s, "0") and !std.ascii.eqlIgnoreCase(s, "false") and !std.ascii.eqlIgnoreCase(s, "off"));
    } else true);
    for ([_]u64{ greedy_head_on, gate_nax_on, tile8_on }) |bit| {
        h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, bit)));
    }
    const val_envs = [_][*:0]const u8{
        "SUSHI_M5_NAX_MIN_ROWS",
        "SUSHI_M5_P1_UP_NSG",
        "SUSHI_M5_P1_DOWN_NSG",
        "SUSHI_M5_P1_SPLITK",
    };
    for (val_envs) |env_name| {
        if (std.c.getenv(env_name)) |v| {
            const s = std.mem.trim(u8, std.mem.span(v), " \t\r\n");
            h.update(&.{1});
            h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, s.len)));
            h.update(s);
        } else {
            h.update(&.{0});
        }
    }
}

pub const TpModelSpec = struct {
    pub const arch_name: []const u8 = "mistral5";
    pub const moe_sharding: tp.contract.MoeSharding = .{
        .expert_id = .{ .expert_alignment = 1, .codec = .mxfp4_ragged },
    };
    pub const drafter_locality: tp.contract.Locality = .rank0_local;
    pub const head_locality: tp.contract.Locality = .rank0_local;
    pub const configDigest = tpConfigDigest;

    pub const wireGeometry = types.wireGeometry;
    pub const specProfile = types.specProfile;
};

pub const tp_arch_token: tp.contract.TpArchToken = tp.contract.bindModel(TpModelSpec);

pub fn cacheLayoutNamespace(config: *const Config) ?[]const u8 {
    // v3 isolates sym_i8_gs16 (576 B/tok) caches from legacy v2 FP8 E4M3 (528 B/tok) entries.
    if (config.kv_offload_active) {
        if (!drafterOn(config)) return "mistral5-gdp-dsa-v3-kvoff1";
        if (OwnConfig.ofPtr(config)) |c| if (c.mtp) |h| if (h.dsa.fp8_kv_cache) return "mistral5-gdp-dsa-mtp-i8gs16-v3-kvoff1";
        return "mistral5-gdp-dsa-mtp-v3-kvoff1";
    }
    if (!drafterOn(config)) return "mistral5-gdp-dsa-v3";
    if (OwnConfig.ofPtr(config)) |c| if (c.mtp) |h| if (h.dsa.fp8_kv_cache) return "mistral5-gdp-dsa-mtp-i8gs16-v3";
    return "mistral5-gdp-dsa-mtp-v3";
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
    var own_c = c;
    if (bill.isPair1(&own_c) and !own_c.hybridProbe()) {
        config.expert_layout = .pair1_w12;
        config.expert_tile_order = .pair_major;
    }
    own_c.applyRuntimeFlags(true);
    OwnConfig.set(config, own_c);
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
        const vc = try types.VisionConfig.parseParamsObject(a, obj);
        vc.apply(config);
    };
}

pub fn init(io: std.Io, a: std.mem.Allocator, config: Config, weights: *trunk.Weights, _: api.Stream) !trunk.Trunk {
    const s = api.stream();
    var cfg = config;
    if (cfg.tpShardSpec() catch null) |sp| if (sp.isFollower()) {
        cfg.keeps_tower = false;
        cfg.vision_dynamic = false;
        cfg.vision_attach_bytes = 0;
    };
    if (cfg.lora.spec.isRequested() and !cfg.lora.probed) {
        flags.probeLora(io, &cfg, cfg.expert_source_dir orelse "", true);
    }
    var shell = try host.initHost(a, cfg, s);
    errdefer host.deinitHost(&shell);
    const m = try fwd_call.modelInit(a, &cfg, weights, s);
    errdefer fwd_call.modelDeinit(m);
    const lr = fwd_call.modelLoraInfo(m);
    if (lr.active) {
        for ([_]*Config{ &cfg, &shell.config }) |dst_c| {
            dst_c.lora.active = true;
            dst_c.lora.planned_active = true;
            dst_c.lora.probed = true;
            dst_c.lora.rank = lr.rank;
            dst_c.lora.scale = lr.scale;
            dst_c.lora.resident_bytes = lr.resident_bytes;
            dst_c.lora.digest = lr.digest;
            dst_c.lora.w_dtype_tag = lr.w_dtype_tag;
            dst_c.lora.round_tag = lr.round_tag;
        }
        var lora_line_buf: [256]u8 = undefined;
        if (flags.loraBootLine(&shell.config, lr.active_blocks, lr.active_pairs, &lora_line_buf)) |ll| {
            @import("../log.zig").info("{s}\n", .{ll});
        }
    }
    const st = expertStream(&cfg);
    const tp_on = @import("../tp_types.zig").on();
    const want_adaptive = st.cache_bias and cfg.expertCacheBiasAdaptive();
    if (want_adaptive and tp_on and fwd_call.modelHasStream(m)) {
        @import("../log.zig").warn("[mistral5-stream] cache bias adaptive disabled under tensor parallelism; keeping fixed target {d:.2}\n", .{cfg.effectiveExpertCacheBias()});
    }
    if (!fwd_call.modelConfigureStream(
        m,
        cfg.effectiveExpertCacheBias(),
        if (st.cache_bias) cfg.expertCacheBiasSetting().presetName() else null,
        st.cache_bias and cfg.expertCacheBiasAuto(),
        want_adaptive and !tp_on,
        true,
    )) return error.OutOfMemory;
    native.of(&shell).* = .{ .model = m, .weights = fwd_call.modelStorage(m) };
    host.finishCoolerBoot(&cfg);
    return shell;
}

pub fn adoptLoaded(dst: *Config, loaded: *const Config) void {
    dst.lora = loaded.lora;
    if (!loaded.keeps_tower) dst.keeps_tower = false;
    if (!loaded.vision_dynamic) {
        dst.vision_dynamic = false;
        dst.vision_attach_bytes = 0;
    }
}

pub fn applyCacheBias(xfm: Model, bias: f32, label: ?[]const u8, auto: bool, adaptive: bool, layout_key: f32, has_disk_prefix: bool) bool {
    const m = fwd_call.of(xfm) catch return false;
    if (has_disk_prefix) {
        const old_key = xfm.config.expertCacheBiasLayoutKey();
        if (@as(u32, @bitCast(old_key)) != @as(u32, @bitCast(layout_key))) return false;
    }
    return fwd_call.modelConfigureStream(m, bias, label, auto, adaptive and !@import("../tp_types.zig").on(), false);
}

pub fn cacheBiasCtrl(xfm: Model) ?*@import("../expert_bias/controller.zig").BiasController {
    return fwd_call.modelStreamBiasCtrl(fwd_call.of(xfm) catch return null);
}

pub fn deinit(xfm: Model) void {
    tp_kit.deinitWithTp(xfm, deinitLocal);
}

fn deinitLocal(xfm: Model) void {
    native.of(xfm).deinit(xfm.allocator);
    host.deinitHost(xfm);
}

pub fn resetCache(xfm: Model) !void {
    return tp_kit.resetCacheWithTp(xfm, m5_tp.resetSnaps, resetCacheLocal);
}

fn resetCacheLocal(xfm: Model) !void {
    const m = try fwd_call.of(xfm);
    const own = fwd_call.modelOwn(m);
    own.reset();
    own.detachOffload();
    try host.resetHost(xfm);
}

pub fn reconfigSeats(xfm: Model, n: u32) bool {
    const m = fwd_call.of(xfm) catch return false;
    return fwd_call.modelCanAccommodateOffload(m, n);
}

pub fn warmup(xfm: Model) !void {
    return tp_kit.warmupWithTp(xfm, warmupLocal);
}

fn warmupLocal(xfm: Model) !void {
    const m = try fwd_call.of(xfm);
    const prev_warm = fwd_call.modelStreamWarmState(m, true);
    defer _ = fwd_call.modelStreamWarmState(m, prev_warm);
    try host.warmupHost(xfm);
    try fwd_call.warmHeadRows();
}
pub fn followLoop(xfm: Model) !void {
    return m5_tp.followLoop(xfm);
}
pub const forward = fwd_call.forwardTrunk;
pub const macroPrefillChunkMax = fwd_call.macroPrefillChunkMax;
pub fn forwardMacroPrefillIds(xfm: Model, ctx: *trunk.ForwardCtx, ids: []const i32) !api.Arr {
    try fwd_call.forwardMacroPrefillIds(xfm, ctx, ids);
    return api.none;
}
pub fn lmHeadForDraft(xfm: Model, x: api.Arr) !api.Arr {
    return fwd_call.modelLmHead(try fwd_call.of(xfm), x);
}
pub fn ownsModuleDecodeState(_: Model) bool {
    return false;
}

pub fn coolerPipelineScope(config: *const Config) [16]u8 {
    const manifest = @import("../pipeline_manifest.zig");
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const c = OwnConfig.ofPtr(config) orelse return @splat('0');
    const mtp_on = drafterOn(config);
    const tp_spec = config.tpShardSpec() catch null;
    const resolved_slots: u64 = if (types.isStreamingActive(config)) (if (config.expert_cache_slots > 0) config.expert_cache_slots else 2) else 0;
    var d: manifest.Digest = .{};
    d.add("model type", config.model_type);
    if (tp_spec) |sp| {
        d.addInt("tp rank", sp.rank);
        d.addInt("tp world_size", sp.worldSize());
    }
    for ([_]struct { []const u8, u64 }{
        .{ "blocks", c.n_blocks },
        .{ "sublayers", c.n_sublayers },
        .{ "dim", c.dim },
        .{ "vocab", c.vocab_size },
        .{ "head dim", c.head_dim },
        .{ "hidden dim", c.hidden_dim },
        .{ "heads", c.n_heads },
        .{ "kv heads", c.n_kv_heads },
        .{ "clamp scale", @as(u32, @bitCast(c.clamp_scale)) },
        .{ "norm eps", @as(u32, @bitCast(c.norm_eps)) },
        .{ "unemb fp32", @intFromBool(c.unemb_fp32) },
        .{ "fp8 trunk", @intFromBool(c.fp8_trunk) },
        .{ "quant attn", @intFromBool(c.quantize_attn_projections) },
        .{ "quant idx q", @intFromBool(c.quantize_indexer_q_projection) },
        .{ "wide streams", c.wide_res.num_streams },
        .{ "wide max forget", @as(u32, @bitCast(c.wide_res.max_forget)) },
        .{ "gdp probe", @intFromBool(@import("../rep_stage.zig").repeatCount(.gdp) > 1) },
        .{ "gdp qk heads", c.gdp.n_qk_heads },
        .{ "gdp v heads", c.gdp.n_v_heads },
        .{ "gdp qk dim", c.gdp.qk_head_dim },
        .{ "gdp v dim", c.gdp.v_head_dim },
        .{ "gdp conv", c.gdp.conv_kernel_size },
        .{ "gdp hh", c.gdp.num_householder },
        .{ "gdp lb on", @intFromBool(c.gdp.lower_bound != null) },
        .{ "gdp lb", if (c.gdp.lower_bound) |lb| @as(u32, @bitCast(lb)) else 0 },
        .{ "dsa topk", c.dsa.topk },
        .{ "dsa heads", c.dsa.n_heads },
        .{ "dsa head dim", c.dsa.head_dim },
        .{ "dsa norm eps", @as(u32, @bitCast(c.dsa.norm_eps)) },
        .{ "dsa fp8 idx", @intFromBool(c.dsa.fp8_indexer) },
        .{ "dsa fp8 kv", @intFromBool(c.dsa.fp8_kv_cache) },
        .{ "experts", c.moe.num_experts },
        .{ "top k", c.moe.top_k },
        .{ "moe inter", c.moe.expert_hidden_dim },
        .{ "moe routed scale", @as(u32, @bitCast(c.moe.routed_scale)) },
        .{ "shared experts", c.moe.num_shared_experts },
        .{ "latent dim", c.moe.latent_dim },
        .{ "latent norm", @intFromBool(c.moe.latent_rms_norm) },
        .{ "shortcut moe", @intFromBool(c.moe.shortcut_moe) },
        .{ "router bias", @intFromBool(c.moe.use_load_balancing_bias) },
        .{ "bias on score", @intFromBool(c.moe.bias_on_score) },
        .{ "moe mxfp4", @intFromBool(c.moe.mxfp4) },
        .{ "pack", @intFromBool(c.pack != null) },
        .{ "pack exp", if (c.pack) |pk| @backingInt(pk.expert_format) else 0 },
        .{ "pack hybrid", if (c.pack) |pk| @intFromBool(pk.hybrid_probe) else 0 },
        .{ "pack trunk", if (c.pack) |pk| @backingInt(pk.trunk_codec) else 0 },
        .{ "pack out", if (c.pack) |pk| @backingInt(pk.output_codec) else 0 },
        .{ "pack vision", if (c.pack) |pk| @backingInt(pk.vision_codec) else 0 },
        .{ "pack embed", if (c.pack) |pk| @backingInt(pk.embedding_codec) else 0 },
        .{ "mtp", @intFromBool(mtp_on) },
        .{ "mtp layers", if (mtp_on) c.mtp.?.n_layers else 0 },
        .{ "mtp depth", if (mtp_on) c.mtp.?.depth else 0 },
        .{ "mtp moe", if (mtp_on) @intFromBool(c.mtp.?.is_moe) else 0 },
        .{ "mtp shortcut", if (mtp_on) @intFromBool(c.mtp.?.shortcut_moe) else 0 },
        .{ "mtp dsa topk", if (mtp_on) c.mtp.?.dsa.topk else 0 },
        .{ "mtp dsa heads", if (mtp_on) c.mtp.?.dsa.n_heads else 0 },
        .{ "mtp dsa dim", if (mtp_on) c.mtp.?.dsa.head_dim else 0 },
        .{ "mtp dsa norm eps", if (mtp_on) @as(u32, @bitCast(c.mtp.?.dsa.norm_eps)) else 0 },
        .{ "mtp dsa fp8 idx", if (mtp_on) @intFromBool(c.mtp.?.dsa.fp8_indexer) else 0 },
        .{ "mtp dsa fp8 kv", if (mtp_on) @intFromBool(c.mtp.?.dsa.fp8_kv_cache) else 0 },
        .{ "keeps tower", @intFromBool(config.visionEnabled()) },
        .{ "vision", @intFromBool(c.vision != null) },
        .{ "vision hidden", if (c.vision) |v| v.hidden_size else 0 },
        .{ "vision inter", if (c.vision) |v| v.intermediate_size else 0 },
        .{ "vision layers", if (c.vision) |v| v.num_hidden_layers else 0 },
        .{ "vision heads", if (c.vision) |v| v.num_attention_heads else 0 },
        .{ "vision patch", if (c.vision) |v| v.patch_size else 0 },
        .{ "vision merge", if (c.vision) |v| v.spatial_merge_size else 0 },
        .{ "vision pre norm", if (c.vision) |v| @intFromBool(v.add_pre_mm_projector_layer_norm) else 0 },
        .{ "vision bias", if (c.vision) |v| @intFromBool(v.adapter_bias) else 0 },
        .{ "vision gelu tanh", if (c.vision) |v| @intFromBool(v.projector_gelu_tanh_approximate) else 0 },
        .{ "expert layout", @backingInt(config.expert_layout) },
        .{ "tile order", @backingInt(config.expert_tile_order) },
        .{ "streamed", @intFromBool(config.expert_streaming) },
        .{ "expert resident", @intFromBool(config.expert_resident) },
        .{ "expert cache slots", resolved_slots },
        .{ "kv offload", @intFromBool(config.kv_offload_active) },
        .{ "start width", config.prefillStartWidth() },
    }) |f| d.addInt(f[0], f[1]);
    for (c.layerSlice()) |l| {
        const tag: u64 = @as(u64, @backingInt(l.mixer)) |
            (@as(u64, @backingInt(l.ffn)) << 4) |
            (@as(u64, @intFromBool(l.use_sparse)) << 8) |
            (@as(u64, @intFromBool(l.has_indexer)) << 9);
        d.addInt("block", tag);
    }
    if (std.c.getenv("SUSHI_M5_GREEDY_HEAD")) |v| d.add("SUSHI_M5_GREEDY_HEAD", std.mem.span(v));
    if (std.c.getenv("SUSHI_M5_GATE_NAX")) |v| d.add("SUSHI_M5_GATE_NAX", std.mem.span(v));
    if (std.c.getenv("SUSHI_M5_NAX_MIN_ROWS")) |v| d.add("SUSHI_M5_NAX_MIN_ROWS", std.mem.span(v));
    if (std.c.getenv("SUSHI_M5_P1_UP_NSG")) |v| d.add("SUSHI_M5_P1_UP_NSG", std.mem.span(v));
    if (std.c.getenv("SUSHI_M5_P1_DOWN_NSG")) |v| d.add("SUSHI_M5_P1_DOWN_NSG", std.mem.span(v));
    if (std.c.getenv("SUSHI_M5_P1_SPLITK")) |v| d.add("SUSHI_M5_P1_SPLITK", std.mem.span(v));
    if (std.c.getenv("SUSHI_M5_GDP_TRACE_TILE8")) |v| d.add("SUSHI_M5_GDP_TRACE_TILE8", std.mem.span(v));
    if (config.lora.billedActive()) {
        d.addInt("lora active", 1);
        d.addInt("lora rank", config.lora.rank);
        d.addInt("lora dtype", config.lora.w_dtype_tag);
        d.addInt("lora round", config.lora.round_tag);
        d.addInt("lora digest", config.lora.digest);
    }
    cooler_pipelines.addQuantConfigDigest(&d, config);
    cooler_pipelines.addRecipeEnv(&d);
    return d.hex();
}

fn sessionBytes(config: *const Config, kv_bits: u64) ?u64 {
    const c = OwnConfig.ofPtr(config) orelse return null;
    const mtp_on = config.stream_mtp_head and c.mtp != null;
    if (config.kv_offload_active and bill.pageGeometryFor(c, mtp_on).offloaded_layers > 0) {
        return bill.indexBytesPerToken(c, mtp_on) +| bill.pageIndexBytesPerToken(c, mtp_on);
    }
    return bill.stateBytesPerToken(c, kv_bits) +| if (mtp_on) bill.drafterBytesPerToken(c) else 0;
}

fn slotRing(config: *const Config, _: u64) ?u64 {
    const c = OwnConfig.ofPtr(config) orelse return null;
    return bill.gdpStateBytes(c);
}

fn transientReserve(config: *const Config, kv_bits: u64, chunk: u64, seq: u64) ?u64 {
    const c = OwnConfig.ofPtr(config) orelse return null;
    const fwd = @min(chunk, @max(seq, 1));
    const mtp_on = config.stream_mtp_head and c.mtp != null;
    const base = if (config.kv_offload_active and bill.pageGeometryFor(c, mtp_on).offloaded_layers > 0)
        bill.ledgerTermsOffloaded(c, kv_bits, 1, 0, mtp_on)
    else
        bill.ledgerTermsForWithMtp(c, kv_bits, 1, 0, mtp_on);
    const total = bill.ledgerTerms(config, kv_bits, fwd) orelse return null;
    return total.fixed -| base.fixed;
}

pub const kernel_traits: traits.KernelTraits = .{};
pub const billing_traits = traits.make(traits.BillingTraits, .{
    .cooler_pipeline_scope = coolerPipelineScope,
    .load_ships_head = shipsHead,
    .load_warmup = bill.loadWarmup,
    .prefill_chunk_cap = bill.prefillChunkCap,
    .request_bill = bill.requestBill,
    .chunk_growth_bytes = bill.chunkGrowthBytes,
    .room_after = bill.roomAfter,
    .session_bytes = sessionBytes,
    .slot_ring = slotRing,
    .transient_reserve = transientReserve,
    .disk_token_bytes = bill.diskTokenBytes,
    .checkpoints_required = prefix.checkpointsRequired,
    .checkpoint_reserve = prefix.checkpointReserve,
});
pub const runtime_traits = traits.make(traits.RuntimeTraits, .{
    .init = init,
    .deinit = deinit,
    .reset_cache = resetCache,
    .warmup = warmup,
    .follow_loop = followLoop,
    .forward = forward,
    .macro_prefill_chunk_max = macroPrefillChunkMax,
    .forward_macro_prefill_ids = forwardMacroPrefillIds,
    .macro_prefill_captures = true,
    .macro_prefill_windowless = true,
    .lm_head_for_draft = lmHeadForDraft,
    .owns_module_decode_state = ownsModuleDecodeState,
    .load_weights = load.weights,
    .load_resident_bytes = load.residentLoadBytes,
    .load_follow_until_warm_done = load.followUntilWarmDone,
    .reconfig_seats = reconfigSeats,
    .apply_cache_bias = applyCacheBias,
    .cache_bias_ctrl = cacheBiasCtrl,
});
pub const PrefixTypes = traits.PrefixTraits(prefix.State, void);
pub const host_prefix_traits: PrefixTypes = traits.make(
    PrefixTypes,
    .{
        .checkpoint_max = prefix.checkpointMax,
        .entry_checkpoint_max = prefix.entryCheckpointMax,
        .lean_points = prefix.leanPoints,
        .disk_checkpoint_cap = prefix.disk_checkpoint_cap,
        .request_capture_backoff = prefix.requestCaptureBackoff,
        .disk_layout_key = prefix.diskLayoutKey,
    },
);
pub const prefix_traits = traits.make(PrefixTypes, .{
    .restore_point_model = prefix.restorePointModel,
    .checkpoint_max = prefix.checkpointMax,
    .row_caps = prefix.rowCaps,
    .bind_rows = prefix.bindRows,
    .entry_checkpoint_max = prefix.entryCheckpointMax,
    .lean_points = prefix.leanPoints,
    .disk_checkpoint_cap = prefix.disk_checkpoint_cap,
    .set_disk_grown_spec = prefix.setDiskGrownSpec,
    .capture_request = prefix.captureRequest,
    .capture_checkpoint = prefix.captureCheckpoint,
    .borrow_checkpoint = prefix.borrowCheckpoint,
    .reset = prefix.reset,
    .state_digest = prefix.stateDigest,
    .plan_disk_restore = prefix.planDiskRestore,
    .restore_disk = prefix.restoreDisk,
    .restore_entry = prefix.restoreEntry,
    .request_capture_backoff = prefix.requestCaptureBackoff,
    .disk_layout_key = prefix.diskLayoutKey,
});
pub const SpecTypes = traits.SpecTraits(drafter.Head, void);
pub const host_spec_traits: SpecTypes = traits.make(
    SpecTypes,
    .{
        .kinds = &drafter.kinds,
        .head_kind = drafter.head_kind,
        .uses_drafter_rounds = true,
        .solo_cost_priors = drafter.soloCostPriors,
    },
);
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
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, @import("mistral5_fixtures.zig").config, .{});
    defer parsed.deinit();
    var config: Config = .{};
    try parseConfig(&config, parsed.value.object, parsed.value.object);
    try std.testing.expectEqualSlices(u32, &.{2}, config.eosTokenSlice());
    try std.testing.expectEqual(40, config.num_hidden_layers);
    try std.testing.expectEqual(3, config.first_k_dense_replace);
    try std.testing.expectEqual(@as(?u16, 38), config.last_moe_layer_excl);
    try std.testing.expectEqual(5664, kvBytesPerToken(&config).?);
    try std.testing.expect(OwnConfig.ofPtr(&config).?.fp8_trunk);
    try std.testing.expect(OwnConfig.ofPtr(&config).?.mtp.?.shortcut_moe);
    try std.testing.expect(config.has_vision);
    try std.testing.expect(media.claims(&config));
    try std.testing.expectEqual(@as(u32, 3072), config.qv_out_hidden);
    var xfm: trunk.Trunk = undefined;
    xfm.config = config;
    try std.testing.expectEqual(@as(?@import("../drafter_rows.zig").CostPriors, null), spec_traits.solo_cost_priors.?(xfm.toOpaqueConst()));
    xfm.config.expert_resident = true;
    const device = @import("sushi_device");
    {
        const nax_scope = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
        defer nax_scope.end();
        const priors = spec_traits.solo_cost_priors.?(xfm.toOpaqueConst()).?;
        try std.testing.expectEqual(@as(f32, 0.7), priors.step_ms);
        try std.testing.expect(!priors.streamed);
        const policy = @import("../drafter_rows.zig").Policy.initWithPriors(.{}, drafter.stageBlock(&xfm), priors);
        try std.testing.expectEqual(drafter.max_rows, Ctx.verifyRowsMax(&config));
        try std.testing.expectEqual(8, policy.rows(&@as([drafter.depth]f32, @splat(12))));
    }
    {
        const non_nax_scope = device.withProfile(device.simdOnly());
        defer non_nax_scope.end();
        const priors = spec_traits.solo_cost_priors.?(xfm.toOpaqueConst()).?;
        try std.testing.expectEqual(@as(f32, 3.0), priors.step_ms);
        try std.testing.expect(!priors.streamed);
    }
    try std.testing.expect(OwnConfig.ofPtr(&config).?.mtp.?.dsa.fp8_kv_cache);
    config.stream_mtp_head = false;
    const plain = cacheLayoutNamespace(&config).?;
    config.stream_mtp_head = true;
    try std.testing.expectEqualStrings("mistral5-gdp-dsa-mtp-i8gs16-v3", cacheLayoutNamespace(&config).?);
    try std.testing.expect(!std.mem.eql(u8, plain, cacheLayoutNamespace(&config).?));

    // Billing hooks expose INT8 DSA + MTP rates, offloaded index-only rates, GDP ring, and prefill scratch.
    const c = OwnConfig.ofPtr(&config).?.*;
    const m_plain = blk: {
        config.stream_mtp_head = false;
        config.kv_offload_active = false;
        break :blk billing_traits.session_bytes.?(&config, 4).?;
    };
    try std.testing.expectEqual(bill.stateBytesPerToken(&c, 8), m_plain);
    try std.testing.expectEqual(m_plain, billing_traits.session_bytes.?(&config, 16).?);
    config.stream_mtp_head = true;
    try std.testing.expectEqual(bill.stateBytesPerToken(&c, 8) + bill.drafterBytesPerToken(&c), billing_traits.session_bytes.?(&config, 4).?);
    config.kv_offload_active = true;
    try std.testing.expectEqual(bill.indexBytesPerToken(&c, true) + bill.pageIndexBytesPerToken(&c, true), billing_traits.session_bytes.?(&config, 4).?);
    config.stream_mtp_head = false;
    try std.testing.expectEqual(bill.indexBytesPerToken(&c, false) + bill.pageIndexBytesPerToken(&c, false), billing_traits.session_bytes.?(&config, 8).?);
    try std.testing.expectEqual(bill.gdpStateBytes(&c), billing_traits.slot_ring.?(&config, 4).?);
    try std.testing.expectEqual(bill.prefillScratchBytes(&c, 512), billing_traits.transient_reserve.?(&config, 8, 512, 1024).?);
}

test "mistral5 parseConfig accepts Flash-422B and wires Pixtral 30L vision" {
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, @import("mistral5_fixtures.zig").flash_config, .{});
    defer parsed.deinit();
    var config: Config = .{};
    try parseConfig(&config, parsed.value.object, parsed.value.object);
    const c = OwnConfig.ofPtr(&config).?;
    try std.testing.expectEqualSlices(u32, &.{2}, config.eosTokenSlice());
    try std.testing.expectEqual(@as(u32, 52), config.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 5632), config.hidden_size);
    try std.testing.expectEqual(@as(u32, 40), c.num_gdp_blocks);
    try std.testing.expectEqual(@as(u32, 12), c.num_dsa_blocks);
    try std.testing.expect(!c.fp8_trunk);
    try std.testing.expect(!c.moe.bias_on_score);
    try std.testing.expectEqual(@as(?f32, -20.0), c.gdp.lower_bound);
    try std.testing.expect(!c.mtp.?.shortcut_moe);
    try std.testing.expectEqual(@as(u64, 8496), kvBytesPerToken(&config).?);
    try std.testing.expect(config.has_vision);
    try std.testing.expect(media.claims(&config));
    try std.testing.expectEqual(@as(u32, 10), config.image_token_id);
    try std.testing.expectEqual(@as(u32, 30), config.qv_depth);
    try std.testing.expectEqual(@as(u32, 5632), config.qv_out_hidden);
    var xfm: trunk.Trunk = undefined;
    xfm.config = config;
    try std.testing.expectEqual(@as(?@import("../drafter_rows.zig").CostPriors, null), spec_traits.solo_cost_priors.?(xfm.toOpaqueConst()));
    xfm.config.expert_resident = true;
    const device = @import("sushi_device");
    {
        const nax_scope = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
        defer nax_scope.end();
        const priors = spec_traits.solo_cost_priors.?(xfm.toOpaqueConst()).?;
        try std.testing.expectEqual(@as(f32, 2.2), priors.step_ms);
        try std.testing.expect(!priors.streamed);
    }
    {
        const non_nax_scope = device.withProfile(device.simdOnly());
        defer non_nax_scope.end();
        const priors = spec_traits.solo_cost_priors.?(xfm.toOpaqueConst()).?;
        try std.testing.expectEqual(@as(f32, 7.5), priors.step_ms);
        try std.testing.expect(!priors.streamed);
    }
}

test "mistral5 params.json stub meta and consolidated index MTP advertisement" {
    const model_discovery = @import("../model_discovery.zig");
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
    try testing.expect(model_discovery.dirAdvertisesMtp(io, a, dir));

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const pack_len = try dir.realPath(io, &path_buf);
    try testing.expect(shipsHead(io, a, path_buf[0..pack_len]));

    try tmp.dir.createDirPath(io, "m5-no-mtp");
    var no_mtp_dir = try tmp.dir.openDir(io, "m5-no-mtp", .{});
    defer no_mtp_dir.close(io);
    try no_mtp_dir.writeFile(io, .{ .sub_path = "consolidated.safetensors.index.json", .data = "{\"weight_map\":{\"tok_embeddings.weight\":\"consolidated-00001.safetensors\"}}" });
    const no_mtp_len = try no_mtp_dir.realPath(io, &path_buf);
    try testing.expect(!shipsHead(io, a, path_buf[0..no_mtp_len]));
}

test "mistral5 resident calibration capture" {
    try kld.testCaptureOptions();
}

test "mistral5 coolerPipelineScope distinguishes geometry, codecs, MTP, streaming, and vision" {
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, @import("mistral5_fixtures.zig").config, .{});
    defer parsed.deinit();
    var base: Config = .{};
    try parseConfig(&base, parsed.value.object, parsed.value.object);
    base.stream_mtp_head = true;
    const s_base = coolerPipelineScope(&base);
    try std.testing.expectEqualSlices(u8, &s_base, &coolerPipelineScope(&base));

    {
        const rep = @import("../rep_stage.zig");
        const prev = rep.setStateForTest(rep.stageBit(.gdp), 3);
        defer rep.restoreStateForTest(prev);
        const enabled_scope = coolerPipelineScope(&base);
        _ = rep.setStateForTest(0, 1);
        try std.testing.expect(!std.mem.eql(u8, &enabled_scope, &coolerPipelineScope(&base)));
    }
    var no_mtp = base;
    no_mtp.stream_mtp_head = false;
    try std.testing.expect(!std.mem.eql(u8, &s_base, &coolerPipelineScope(&no_mtp)));

    var bf16_trunk = base;
    OwnConfig.ofMut(&bf16_trunk).?.fp8_trunk = false;
    try std.testing.expect(!std.mem.eql(u8, &s_base, &coolerPipelineScope(&bf16_trunk)));

    var pair1 = base;
    OwnConfig.ofMut(&pair1).?.pack = .{ .expert_format = .pair1 };
    try std.testing.expect(!std.mem.eql(u8, &s_base, &coolerPipelineScope(&pair1)));

    var streamed = base;
    streamed.expert_streaming = true;
    try std.testing.expect(!std.mem.eql(u8, &s_base, &coolerPipelineScope(&streamed)));

    var tower = base;
    tower.keeps_tower = true;
    try std.testing.expect(!std.mem.eql(u8, &s_base, &coolerPipelineScope(&tower)));

    var dyn_tower = base;
    dyn_tower.vision_dynamic = true;
    try std.testing.expectEqualSlices(u8, &coolerPipelineScope(&tower), &coolerPipelineScope(&dyn_tower));

    var mtp_bf16_kv = base;
    OwnConfig.ofMut(&mtp_bf16_kv).?.mtp.?.dsa.fp8_kv_cache = false;
    try std.testing.expect(!std.mem.eql(u8, &s_base, &coolerPipelineScope(&mtp_bf16_kv)));
}

pub fn exportUpperHooks() void {
    comptime {
        const unit_call = @import("../unit_call.zig");
        const UpperHooks = struct {
            pub fn unpinKvp(ctx: ?*anyopaque, entry_id: u64) void {
                prefix.unpinKvp(ctx, entry_id);
            }
            pub fn tpLeadForward(m: *const types.ModelOpaque, r: *types.RequestOpaque, reset_needed: bool, goal: usize, ids: []const u32, vision: ?types.VisionRows) anyerror!void {
                return m5_tp.leadForward(m, @ptrCast(@alignCast(r)), reset_needed, goal, ids, vision);
            }
            pub fn tpLeadForwardGroups(m: *const types.ModelOpaque, groups_ptr: *const anyopaque, count: usize) anyerror!void {
                const groups: [*]const native.GroupSpec = @ptrCast(@alignCast(groups_ptr));
                return m5_tp.leadForwardGroups(m, groups[0..count]);
            }
        };
        unit_call.verifySigs(types.UpperHookSigs, UpperHooks);
        unit_call.exportAll("sushi_mistral5_upper_", UpperHooks);
    }
}

comptime {
    if (!@import("build_options").host_tier and @import("../shared_cell.zig").isUnitOwner(.mistral5)) exportUpperHooks();
}

test "mistral5 coolerPipelineScope separates expert_cache_slots, float specialization constants, and SUSHI_M5_NAX_MIN_ROWS" {
    const t = std.testing;
    const scope = coolerPipelineScope;
    var config: Config = .{
        .model_type = "mistral5",
        .stream_mtp_head = true,
        .expert_streaming = true,
        .expert_resident = false,
        .expert_cache_slots = 64,
    };
    OwnConfig.set(&config, try OwnConfig.parseParamsJson(t.allocator, @import("mistral5_fixtures.zig").config));
    const c = OwnConfig.ofMut(&config).?;
    defer c.deinit(t.allocator);

    const streamed = scope(&config);
    config.expert_cache_slots = 128;
    try t.expect(!std.mem.eql(u8, &streamed, &scope(&config)));
    config.expert_cache_slots = 0;
    const implicit = scope(&config);
    config.expert_cache_slots = 2;
    try t.expectEqual(implicit, scope(&config));

    config.expert_resident = true;
    config.expert_cache_slots = 64;
    const resident = scope(&config);
    config.expert_cache_slots = 128;
    try t.expectEqual(resident, scope(&config));

    for ([_]*f32{ &c.norm_eps, &c.wide_res.max_forget, &c.moe.routed_scale, &c.dsa.norm_eps, &c.mtp.?.dsa.norm_eps }) |field| {
        const original = field.*;
        defer field.* = original;
        field.* = @bitCast(@as(u32, @bitCast(original)) ^ 1);
        try t.expect(!std.mem.eql(u8, &resident, &scope(&config)));
    }

    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    for ([_][*:0]const u8{
        "SUSHI_M5_NAX_MIN_ROWS",
        "SUSHI_M5_P1_UP_NSG",
        "SUSHI_M5_P1_DOWN_NSG",
        "SUSHI_M5_P1_SPLITK",
        "SUSHI_M5_GDP_TRACE_TILE8",
        "SUSHI_TRELLIS_M16_F16",
        "SUSHI_TRELLIS_PAIR_NSG",
        "SUSHI_TRELLIS_DOWN_NSG",
        "SUSHI_TRELLIS_PAIR_NSPLIT",
    }) |key| {
        const saved = if (std.c.getenv(key)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
        defer if (saved) |v| t.allocator.free(v);
        defer _ = if (saved) |v| env.setenv(key, v, 1) else env.unsetenv(key);
        try t.expectEqual(0, env.setenv(key, "1", 1));
        const v1 = scope(&config);
        try t.expectEqual(0, env.setenv(key, "16", 1));
        try t.expect(!std.mem.eql(u8, &v1, &scope(&config)));
    }
}

test "mistral5 MTP-only attention config bills nonzero spill and enables kvp_required" {
    const t = std.testing;
    const a = t.allocator;
    var params = try std.json.parseFromSlice(std.json.Value, a, @import("mistral5_fixtures.zig").config, .{});
    defer params.deinit();
    params.value.object.getPtr("n_layers").?.* = .{ .integer = 2 };
    params.value.object.getPtr("hybrid_layer_pattern").?.* = .{ .string = "ME" };
    params.value.object.getPtr("dsa").?.object.getPtr("sharing").?.* = .null;
    const json = try std.json.Stringify.valueAlloc(a, params.value, .{});
    defer a.free(json);
    var c = try OwnConfig.parseParamsJson(a, json);
    defer c.deinit(a);
    try t.expectEqual(0, c.num_dsa_blocks);
    try t.expectEqual(1, c.mtp.?.n_layers);
    try t.expectEqual(0, bill.spillBytesPerRequestFor(&c, false, 17));
    const kv_offload_types = @import("../kv_offload/types.zig");
    const slab_layout = @import("mistral5_slab_layout.zig");
    try t.expectEqual(kv_offload_types.kvp_header_bytes + 2 * slab_layout.SlabLayout.default_page_bytes, bill.spillBytesPerRequestFor(&c, true, 17));

    try expectOffloadedPoints(c, 1, 0);
}

test "mistral5 offloaded disk estimates keep the lagging MTP index in each point across spans" {
    const a = std.testing.allocator;
    var c = try OwnConfig.parseParamsJson(a, @import("mistral5_fixtures.zig").config);
    defer c.deinit(a);
    try expectOffloadedPoints(c, 32, 8);
}

fn expectOffloadedPoints(c: OwnConfig, gdp: usize, dsa: usize) !void {
    const t = std.testing;
    const a = t.allocator;
    const span = prefix.checkpoint_stride;
    const width: usize = @import("mistral5_state.zig").index_width;
    var config: Config = .{ .stream_mtp_head = true, .kv_offload_active = true };
    OwnConfig.set(&config, c);
    var tier: @import("../kv_disk_client.zig").DiskTier = undefined;
    tier.allocator = a;
    tier.grown = null;
    defer if (tier.grown) |g| a.free(g.divs);
    try prefix.setDiskGrownSpec(a, &config, &tier);
    try t.expect(tier.kvp_required);
    const g = tier.grown.?;
    try t.expectEqual(dsa * width, g.row_bytes);
    try t.expectEqual(gdp + dsa, g.divs.len);
    for (g.divs[0..gdp]) |div| try t.expectEqual(0, div);
    for (g.divs[gdp..]) |div| try t.expectEqual(1, div);

    // Use the checkpoint byte count to exercise the disk estimator without allocating tensors.
    for ([_]usize{ span, 2 * span, 3 * span + 7 }) |pos| {
        const head = (pos - 1) * width;
        const cp: @import("../trunk.zig").SSMCheckpoint = .{ .pos = pos, .layers = &.{}, .released_bytes = pos * dsa * width + head };
        const tail = (pos % span) * dsa * width;
        try t.expectEqual(@import("../kv_disk_types.zig").FILE_OVERHEAD_BYTES + head + tail, tier.pointFileBytes(&cp));
    }
}

test "mistral5 requestBill excludes max_tokens from prefill width and prefillScratchBytes is monotonic across NAX cliff" {
    const t = std.testing;
    const nax = @import("sushi_device").forceMatrix(true);
    defer nax.end();
    var config: Config = .{};
    OwnConfig.set(&config, try OwnConfig.parseParamsJson(t.allocator, @import("mistral5_fixtures.zig").flash_config));
    const c = OwnConfig.ofMut(&config).?;
    defer c.deinit(t.allocator);
    c.pack = .{ .expert_format = .mxfp4 };
    for ([_]bool{ false, true }) |multi_wave| {
        var previous: u64 = 0;
        for (1..65) |rows| {
            const scratch = bill.prefillScratchBytesFor(c, rows, multi_wave);
            try t.expect(scratch >= previous);
            previous = scratch;
        }
    }
    const terms = bill.ledgerTermsForWithMtp(c, 8, 1, 0, false);
    try t.expectEqual(terms.at(52) + bill.checkpointReserve(&config, 51, 64) + bill.prefillScratchBytesFor(c, 51, false), bill.requestBill(&config, 51, 1, 8, 64, .{}).?);

    c.pack = null;
    c.moe.top_k = 16;
    const fp32_peak = bill.prefillScratchBytesFor(c, 15, false);
    for ([_]bool{ false, true }) |multi_wave| {
        try t.expect(bill.prefillScratchBytesFor(c, 16, multi_wave) >= bill.prefillScratchBytesFor(c, 15, multi_wave));
    }
    try t.expectEqual(bill.ledgerTermsForWithMtp(c, 8, 1, 0, false).at(16) + bill.checkpointReserve(&config, 15, 64) + fp32_peak, bill.requestBill(&config, 15, 1, 8, 64, .{}).?);
}

test "mistral5 TpModelSpec wireGeometry validates Nano/Flash against 16 KiB Bucket 0 and tpConfigDigest hashes drafterOn + SUSHI_M5 envs" {
    const t = std.testing;
    try t.expect(!(comptime tp.leader.allowsShardedDrafter(TpModelSpec)));
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };

    try t.expectEqualStrings("mistral5", tp_arch_token.arch_name);
    try t.expectEqual(tp.Locality.rank0_local, tp_arch_token.drafter_locality);
    try t.expectEqual(tp.Locality.rank0_local, tp_arch_token.head_locality);

    var nano_cfg: Config = .{};
    OwnConfig.set(&nano_cfg, try OwnConfig.parseParamsJson(t.allocator, @import("mistral5_fixtures.zig").config));
    defer OwnConfig.ofMut(&nano_cfg).?.deinit(t.allocator);
    const nano_wg = TpModelSpec.wireGeometry(&nano_cfg);
    try t.expectEqual(@as(u32, 3840), nano_wg.fused_allreduce_cols);
    try t.expectEqual(@as(u32, 7680), nano_wg.max_row_bytes);
    try nano_wg.validateBucket0(16384);

    var flash_cfg: Config = .{};
    OwnConfig.set(&flash_cfg, try OwnConfig.parseParamsJson(t.allocator, @import("mistral5_fixtures.zig").flash_config));
    defer OwnConfig.ofMut(&flash_cfg).?.deinit(t.allocator);
    const flash_wg = TpModelSpec.wireGeometry(&flash_cfg);
    try t.expectEqual(@as(u32, 7168), flash_wg.fused_allreduce_cols);
    try t.expectEqual(@as(u32, 14336), flash_wg.max_row_bytes);
    try flash_wg.validateBucket0(16384);

    // tpConfigDigest must hash `drafterOn(self)` (sensitive to stream_mtp_head even when c.mtp != null).
    const digestOf = struct {
        fn run(cfg: *const Config) [32]u8 {
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            tpConfigDigest(cfg, &h, null);
            var out: [32]u8 = undefined;
            h.final(&out);
            return out;
        }
    }.run;
    nano_cfg.stream_mtp_head = false;
    const d_no_mtp = digestOf(&nano_cfg);
    nano_cfg.stream_mtp_head = true;
    const d_with_mtp = digestOf(&nano_cfg);
    try t.expect(!std.mem.eql(u8, &d_no_mtp, &d_with_mtp));

    // Collective/dispatch-affecting SUSHI_M5_* env vars must change tpConfigDigest.
    const prev_gh = if (std.c.getenv("SUSHI_M5_GREEDY_HEAD")) |p| try t.allocator.dupeSentinel(u8, std.mem.span(p), 0) else null;
    defer {
        if (prev_gh) |v| {
            _ = c_env.setenv("SUSHI_M5_GREEDY_HEAD", v, 1);
            t.allocator.free(v);
        } else _ = c_env.unsetenv("SUSHI_M5_GREEDY_HEAD");
    }
    _ = c_env.unsetenv("SUSHI_M5_GREEDY_HEAD");
    const d_gh_default = digestOf(&nano_cfg);
    _ = c_env.setenv("SUSHI_M5_GREEDY_HEAD", "0", 1);
    const d_gh_off = digestOf(&nano_cfg);
    try t.expect(!std.mem.eql(u8, &d_gh_default, &d_gh_off));
    _ = c_env.unsetenv("SUSHI_M5_GREEDY_HEAD");

    // `SUSHI_M5_GATE_NAX=false` and `SUSHI_M5_GDP_TRACE_TILE8=off` follow their exact runtime parsers.
    const prev_gn = if (std.c.getenv("SUSHI_M5_GATE_NAX")) |p| try t.allocator.dupeSentinel(u8, std.mem.span(p), 0) else null;
    defer {
        if (prev_gn) |v| {
            _ = c_env.setenv("SUSHI_M5_GATE_NAX", v, 1);
            t.allocator.free(v);
        } else _ = c_env.unsetenv("SUSHI_M5_GATE_NAX");
    }
    const prev_t8 = if (std.c.getenv("SUSHI_M5_GDP_TRACE_TILE8")) |p| try t.allocator.dupeSentinel(u8, std.mem.span(p), 0) else null;
    defer {
        if (prev_t8) |v| {
            _ = c_env.setenv("SUSHI_M5_GDP_TRACE_TILE8", v, 1);
            t.allocator.free(v);
        } else _ = c_env.unsetenv("SUSHI_M5_GDP_TRACE_TILE8");
    }
    _ = c_env.unsetenv("SUSHI_M5_GATE_NAX");
    _ = c_env.unsetenv("SUSHI_M5_GDP_TRACE_TILE8");
    const d_env_default = digestOf(&nano_cfg);
    _ = c_env.setenv("SUSHI_M5_GATE_NAX", "false", 1);
    const d_gn_false = digestOf(&nano_cfg);
    try t.expect(!std.mem.eql(u8, &d_env_default, &d_gn_false));
    _ = c_env.unsetenv("SUSHI_M5_GATE_NAX");
    _ = c_env.setenv("SUSHI_M5_GDP_TRACE_TILE8", "off", 1);
    const d_t8_off = digestOf(&nano_cfg);
    try t.expect(!std.mem.eql(u8, &d_env_default, &d_t8_off));
}

test "mistral5 TpModelSpec.specProfile covers all Nano/Flash x CodecKind x TpWorld combinations" {
    const t = std.testing;
    const device = @import("sushi_device");
    try t.expect(tp_arch_token.spec_capable);

    var nano_base: Config = .{};
    OwnConfig.set(&nano_base, try OwnConfig.parseParamsJson(t.allocator, @import("mistral5_fixtures.zig").config));
    defer OwnConfig.ofMut(&nano_base).?.deinit(t.allocator);

    var flash_base: Config = .{};
    OwnConfig.set(&flash_base, try OwnConfig.parseParamsJson(t.allocator, @import("mistral5_fixtures.zig").flash_config));
    defer OwnConfig.ofMut(&flash_base).?.deinit(t.allocator);

    const CodecCase = struct {
        pack: ?mistral5_config.PackConfig,
        want_codec: tp.CodecKind,
        nano_cliff1: usize,
        flash_cliff1: usize,
    };
    const cases = [_]CodecCase{
        .{ .pack = .{ .expert_format = .pair1 }, .want_codec = .stq_pair1, .nano_cliff1 = 16, .flash_cliff1 = 4 },
        .{ .pack = null, .want_codec = .mxfp4_dense, .nano_cliff1 = 15, .flash_cliff1 = 15 },
        .{ .pack = .{ .expert_format = .mxfp4 }, .want_codec = .mxfp4_ragged, .nano_cliff1 = 24, .flash_cliff1 = 24 },
    };

    const nax = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
    defer nax.end();

    for (cases) |cc| {
        for ([_]struct { base: *const Config, is_flash: bool, cliff1: usize, rdma_max: usize }{
            .{ .base = &nano_base, .is_flash = false, .cliff1 = cc.nano_cliff1, .rdma_max = 64 },
            .{ .base = &flash_base, .is_flash = true, .cliff1 = cc.flash_cliff1, .rdma_max = 34 },
        }) |model_case| {
            var cfg = model_case.base.*;
            var own = OwnConfig.ofPtr(model_case.base).?.*;
            own.pack = cc.pack;
            OwnConfig.set(&cfg, own);
            try t.expectEqual(model_case.rdma_max, TpModelSpec.wireGeometry(&cfg).rdmaZeroCreditMaxRows());

            const d1 = TpModelSpec.specProfile(&cfg, .tp1);
            const d2 = TpModelSpec.specProfile(&cfg, .tp2);
            const d4 = TpModelSpec.specProfile(&cfg, .tp4);
            const d8 = TpModelSpec.specProfile(&cfg, .tp8);

            for ([_]tp.TpSpecDescriptor{ d1, d2, d4, d8 }, [_]tp.TpWorld{ .tp1, .tp2, .tp4, .tp8 }) |d, w| {
                try t.expectEqual(cc.want_codec, d.codec);
                try t.expectEqual(w, d.tp_world);
                try t.expectEqual(tp.Locality.rank0_local, d.drafter_locality);
                try t.expectEqual(tp.Locality.rank0_local, d.head_locality);
                try t.expectEqual(model_case.cliff1, d.cost_policy.resident.cliff_rows);
                try t.expectEqual(@as(usize, 32), d.cost_policy.resident.cliff_rows_2);
                const want_rdma: usize = if (w.isDistributed()) model_case.rdma_max else 0;
                try t.expectEqual(want_rdma, d.cost_policy.resident.rdma_zero_credit_max_rows);
            }

            // Both Nano AND Flash scale plain_ms & step_ms down with TP while rank0_local draft_ms stays invariant!
            try t.expect(d1.solo_priors.plain_ms > d2.solo_priors.plain_ms);
            try t.expect(d2.solo_priors.plain_ms > d4.solo_priors.plain_ms);
            try t.expect(d1.solo_priors.step_ms > d2.solo_priors.step_ms);
            try t.expect(d2.solo_priors.step_ms > d4.solo_priors.step_ms);
            try t.expectEqual(d1.solo_priors.draft_ms, d2.solo_priors.draft_ms);
            try t.expectEqual(d2.solo_priors.draft_ms, d4.solo_priors.draft_ms);
            try t.expect(d1.cost_policy.resident.base_ms > d2.cost_policy.resident.base_ms);
            try t.expect(d2.cost_policy.resident.base_ms > d4.cost_policy.resident.base_ms);
            try t.expect(d1.cost_policy.resident.row_ms > d2.cost_policy.resident.row_ms);
            try t.expect(d2.cost_policy.resident.row_ms > d4.cost_policy.resident.row_ms);
        }
    }

    // Non-G17 SIMD profile disables NAX cliffs while preserving TP scaling.
    {
        const simd = device.withProfile(device.simdOnly());
        defer simd.end();
        const s1 = TpModelSpec.specProfile(&flash_base, .tp1);
        const s2 = TpModelSpec.specProfile(&flash_base, .tp2);
        try t.expectEqual(@as(usize, 0), s1.cost_policy.resident.cliff_rows);
        try t.expectEqual(@as(usize, 0), s1.cost_policy.resident.cliff_rows_2);
        try t.expectEqual(@as(usize, 34), s2.cost_policy.resident.rdma_zero_credit_max_rows);
        try t.expect(s1.solo_priors.plain_ms > s2.solo_priors.plain_ms);
    }
}

test "mistral5 grouped prefill keeps a short tail in the group instead of a second expert pass" {
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, @import("mistral5_fixtures.zig").config, .{});
    defer parsed.deinit();
    var xfm: trunk.Trunk = undefined;
    xfm.config = .{};
    xfm.arch = .mistral5;
    try parseConfig(&xfm.config, parsed.value.object, parsed.value.object);
    try std.testing.expect(xfm.config.has_sliding_window);
    const window = @import("../arch/handle.zig").macroPrefillWindow(&xfm);
    try std.testing.expectEqual(@as(usize, 0), window);
    const macro_math = @import("../macro_prefill_math.zig");
    const floor = macro_math.minTailRows(window, 16);
    try std.testing.expectEqual(@as(usize, 16), floor);
    try std.testing.expectEqual(@as(usize, 6144), macro_math.clampMacroTail(0, 6160, 2048, floor));
    try std.testing.expectEqual(@as(usize, 6161), macro_math.clampMacroTail(0, 6161, 2048, floor));
    try std.testing.expectEqual(@as(usize, 6660), macro_math.clampMacroTail(0, 6660, 2048, floor));
    try std.testing.expectEqual(@as(usize, 7168), macro_math.clampMacroTail(0, 7168, 2048, floor));
}
