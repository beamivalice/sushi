//! Hy4.1-Flash (`hy_v4_flash`) as the registry sees it: its one public face on Sushi 2.0 Cooler.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const arch_host = @import("../arch/host.zig");
const admission = @import("../arch/config.zig");
const arch_config = @import("../arch/config.zig");
const traits = @import("../arch/traits.zig");
const config_file = @import("hy4_config.zig");
const hy4_state = @import("hy4_state.zig");
const Trunk = trunk.Trunk;

pub const model_types = @import("../arch/meta.zig").archs.hy4flash.model_types;
pub const Config = @import("../model.zig").ModelConfig;

pub fn kvBytesPerToken(config: *const Config) ?u64 {
    const c = config_file.ofPtr(config) orelse return null;
    return bill.latentBytesPerToken(c);
}

/// The SSD namespace of Hy4.1's stored points (`sym_i8_gs16` / BF16, zero `c_biases` plane).
pub fn cacheLayoutNamespace(config: *const Config) ?[]const u8 {
    _ = config;
    return "hy41-state-v1";
}

pub const Model = *Trunk;
pub const State = @import("hy4_state.zig").State;
pub const Ctx = @import("hy4_state.zig").Ctx;

pub const packs = struct { // slot:packs
    pub const product = "Hy4.1-Flash";
    pub const aliases = [_]@import("../arch/config.zig").Alias{
        .{ .name = "hy4.1-flash", .tag = "2.25bpw", .repo = "beamster/Hy4.1-Flash-Sushi-STQ-2.25bpw", .tier_gb = 64, .recommend_gb = 64, .streams_experts = true },
        .{ .name = "hy4.1-flash", .tag = "4bpw", .repo = "beamster/Hy4.1-Flash-Sushi-STQ", .is_default = true, .tier_gb = 96, .recommend_gb = 96, .streams_experts = true },
    };
};

pub const flags = @import("hy4_flags.zig"); // slot:flags
pub const sched = @import("hy4_sched.zig"); // slot:sched
pub const prefix = @import("hy4_prefix.zig"); // slot:prefix
pub const bill = @import("hy4_ledger.zig"); // slot:bill
/// DFly2.1 drafter metadata & Generator-level rounds (folded into `hy4_drafter.zig`).
pub const drafter = @import("hy4_drafter.zig"); // slot:drafter
pub const spec_rounds = @import("hy4_drafter.zig");
pub const media = @import("hy4_media.zig"); // slot:media
pub const load = @import("hy4_load.zig");
pub const kld = @import("hy4_aux_call.zig");
pub const repack: arch_config.Repack = .{ .hidden_key = "routed_expert_hidden_size" };

pub fn streamedResidentSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const Config) !?@import("../model_weights.zig").ResidentSplit {
    return try load.streamedSplit(io, allocator, model_dir, config);
}

pub fn residentExtra(config: *const Config) u64 {
    return bill.engramCacheBytes(config);
}

pub const cooler: arch_config.Cooler = .{ .opt_out = null };
pub const cooler_contract = @import("hy4_contract.zig");

pub const config_types = model_types;
pub const discovery_types = model_types;
pub const samplingDefaults = @import("hy4_config.zig").samplingDefaults;
pub const pack_layout: arch_config.PackLayout = .{ .prefix = "model", .head = .none, .streams_groups = true };
pub const config_facts: arch_config.Facts = .{
    .interleave_chunk = 2048,
    .thinks_by_default = true,
    .streams_experts = true,
    .vision_on_streamed = true,
    .expert_source = .fused_banks,
    .prefill_start_width = 4096,
    .static_chunk_max = @import("hy4_config.zig").widest_chunk,
    .static_chunk_default = @import("hy4_config.zig").default_chunk,
    .streams_rate_groups = true,
    .reads_pair_major = true,
    .reads_pack_order = false,
    .fills_slabs_in_place = true,
    .exclusive_decode_of = joinsNoRows,
    .state_beside_kv = true,
    .scores_picked_keys = true,
    .ssd_first_capable = true,
    .ssd_tables = &.{".engram_layer.multi_head_embedding."},
};

fn joinsNoRows(config: *const @import("../model.zig").ModelConfig) bool {
    return @import("hy4_plan.zig").joinedRows(config) <= 1;
}

pub const OwnConfig = config_file.Config;
pub const serveDefaults = config_file.Config.serveDefaults;

pub fn parseConfig(config: anytype, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    try config_file.parseFamily(config, root, cfg_obj);
    if (root.get("trunk_quant")) |b| config.trunk_quant_rate = (try @import("sushi_trellis").parseQuantBlock(b)).rate;
}

pub fn releaseOwn() !OwnConfig {
    return config_file.parseTextWith(std.heap.page_allocator, config_file.release_file);
}

pub fn init(io: std.Io, allocator: std.mem.Allocator, config: Config, weights: *trunk.Weights, s: api.Stream) !Trunk {
    const own = (config_file.ofPtr(&config) orelse return error.Hy4ConfigMissing).*;
    const model_stream = s;
    var shell = try arch_host.initHost(allocator, config, model_stream);
    errdefer arch_host.deinitHost(&shell);
    const st = hy4_state.of(&shell);
    errdefer st.deinit(allocator);
    errdefer {
        if (st.model) |m| m.experts = null;
        arch_host.destroyExpertEngine(allocator, &shell.expert_stream);
    }
    shell.expert_stream = try arch_host.startStreamedExperts(allocator, &config, model_stream, prefetch_lead_rows);
    st.weights = try hy4_state.takeWeights(allocator, weights, &own);
    st.loader_weights = weights;
    const dir = config.expert_source_dir orelse return error.MissingExpertSourceDir;
    const quant = try @import("hy4_forward_call.zig").stq.readQuant(io, allocator, dir);
    try arch_host.prepareStqNax(&config, quant.expert, if (config.expert_tile_order == .pair_major) .tile_major else .pack, quant.trunk, model_stream);
    st.model = try @import("hy4_model.zig").Model.initWith(allocator, own, st.weights.?, model_stream, .{
        .experts = shell.expert_stream,
        .dir = dir,
        .quant = quant,
        .served = true,
        .engram_cache_rows = bill.engramCacheRows(&config),
        .engram_source = config.engramOptions().rows_source,
    });
    try st.model.?.setSeats(config.max_concurrent);
    if (drafterOn(&config)) st.drafter = try @import("hy4_dfly.zig").Drafter.init(allocator, st.model.?, st.weights.?);
    if (shell.expert_stream) |eng| {
        try arch_host.awaitStreamedExperts(eng);
        try arch_host.startExpertPrefetch("[hy4]", eng, st.model.?, config.ssdPrefetchPct(), config.ssdPrefetchAuto(), prefetch_lead_rows);
    }
    arch_host.finishCoolerBoot(&config);
    return shell;
}

const prefetch_lead_rows: u8 = 1;

pub const streamed_mtp_head = struct {
    pub const phrase = "a Hy4.1-Flash pack that ships DFly2.1";
    pub fn supported(layout: @import("../expert_quant.zig").Layout) bool {
        return layout == .bf16_fused or layout == .trellis_k4;
    }
};

pub fn drafterOn(config: *const Config) bool {
    const c = config_file.ofPtr(config) orelse return false;
    return config.stream_mtp_head and c.dfly.layers > 0;
}

const HostSpec = struct {
    pub const arch_field = "hy4flash";
    pub const Model = @import("hy4_model.zig").Model;
    pub const plan_mod = @import("hy4_plan.zig");
    pub const sample_plan = @import("hy4_sample_plan.zig");
    pub const state_mod = @import("hy4_state.zig");
    pub const ModelMissingErr = error.Hy4ModelMissing;
    pub const CachePositionMismatchErr = error.Hy4CachePositionMismatch;
    pub const InvalidInputErr = error.InvalidHy4Input;

    pub fn saveEnvelope(m: *@This().Model, p: *plan_mod.Plans) void {
        plan_mod.saveEnvelope(m, p);
    }

    pub fn resetColdRequest(m: *@This().Model, r: *@import("hy4_model.zig").Request, kv: @import("../kv_quant.zig").KVQuantConfig) !void {
        m.reset();
        m.dropLive();
        r.kv = try kvWidth(kv);
    }

    pub fn imageTokenId(m: *const @This().Model) u32 {
        return m.config.image_id;
    }
};

fn planHost() type {
    return @import("../arch/cooler_kit.zig").PlanHost(HostSpec);
}

pub fn deinit(xfm: Model) void {
    planHost().deinit(xfm);
}

pub fn resetCache(xfm: Model) !void {
    return planHost().resetCache(xfm);
}

pub fn coolerPipelineScope(config: *const Config) [16]u8 {
    const manifest = @import("../pipeline_manifest.zig");
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const c = config_file.ofPtr(config) orelse return @splat('0');
    var d: manifest.Digest = .{};
    d.add("model type", config.model_type);
    for ([_]struct { []const u8, u64 }{
        .{ "layers", c.layers },                                 .{ "dim", c.dim },
        .{ "vocab", config.vocab_size },                         .{ "hc mult", c.hc_mult },
        .{ "sparse heads", c.sparse_heads },                     .{ "sliding heads", c.sliding_heads },
        .{ "kv lora", c.kv_lora },                               .{ "q lora", c.q_lora },
        .{ "rope", c.rope_dim },                                 .{ "window", c.window },
        .{ "index group", c.indexer.group },                     .{ "index topk", c.indexer.group_topk },
        .{ "index heads", c.indexer.heads },                     .{ "experts", c.experts },
        .{ "top k", c.top_k },                                   .{ "expert width", c.moe_inter },
        .{ "expert layout", @backingInt(config.expert_layout) }, .{ "tile order", @backingInt(config.expert_tile_order) },
        .{ "streamed", @intFromBool(config.expert_streaming) },  .{ "dfly21", @intFromBool(drafterOn(config)) },
        .{ "start width", config.prefillStartWidth() },
    }) |f| d.addInt(f[0], f[1]);
    cooler_pipelines.addQuantConfigDigest(&d, config);
    cooler_pipelines.addRecipeEnv(&d);
    return d.hex();
}

fn archWarmMarker(scope: [16]u8, config: *const Config, joined: usize, kv: @import("../kv_quant.zig").KVQuantConfig, rates: []const u64) [16]u8 {
    return archWarmMarkerFor(scope, config, null, joined, kv, rates);
}

fn archWarmMarkerFor(
    scope: [16]u8,
    config: *const Config,
    engine: ?*const @import("../expert_stream_types.zig").Engine,
    joined: usize,
    kv: @import("../kv_quant.zig").KVQuantConfig,
    rates: []const u64,
) [16]u8 {
    const manifest = @import("../pipeline_manifest.zig");
    var d: manifest.Digest = .{};
    @import("../arch/cooler_pipelines.zig").addCommonWarmScope(&d, "scope", scope, joined, kv, engine, config);
    d.addInt("dfly21", @intFromBool(drafterOn(config)));
    d.addInt("drafts", if (config_file.ofPtr(config)) |c| c.dfly.draft else 0);
    for (rates) |r| d.addInt("trunk bank", r);
    return d.hex();
}

fn trunkRates(m: *const @import("hy4_model.zig").Model, out: *[2 * config_file.max_layers]u64) []const u64 {
    var n: usize = 0;
    for (m.layers[0..m.config.layers]) |*layer| for ([_]@import("hy4_forward_call.zig").stq.Lin{ layer.attn.gate, layer.attn.o }) |lin| {
        const sh: []const c_int = if (lin.stq) |bank| api.getShape(bank.w) else &.{};
        out[n] = if (sh.len > 0) @intCast(sh[sh.len - 1]) else 0;
        n += 1;
    };
    return out[0..n];
}

pub fn warmup(xfm: Model) !void {
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const joined = @import("hy4_plan.zig").joinedRows(&xfm.config);
    const kv = @import("../billing/policy.zig").configuredKvQuantFor(&xfm.config);
    var rates_buf: [2 * config_file.max_layers]u64 = undefined;
    const st = hy4_state.of(xfm);
    const rates = if (st.model) |m| trunkRates(m, &rates_buf) else &.{};
    const marker: ?[16]u8 = if (cooler_pipelines.settledScope()) |scope|
        archWarmMarkerFor(scope, &xfm.config, xfm.expert_stream, joined, kv, rates)
    else
        null;
    if (cooler_pipelines.takeWarmMarker(marker, "[warm] hy4 arch warmup skipped: the manifest holds all arch and joined pipelines\n")) return;
    const hy4_warm = @import("hy4_warm.zig");
    if (st.model) |m| {
        const dfly: ?*const @import("hy4_dfly.zig").Drafter = if (st.drafter) |*d| d else null;
        try hy4_warm.warmAll(m, dfly, joined, kv);
    }
    try arch_host.warmupHost(xfm);
    cooler_pipelines.recordWarmMarker("hy4 arch warm", marker);
}

pub fn planRecord(xfm: Model, loaded_tower: ?*@import("../arch/media.zig").Tower) !void {
    const st = hy4_state.ofConst(xfm);
    const m = st.model orelse return error.Hy4ModelMissing;
    if (m.plans != null or m.recorded != null) return;
    const bills_policy = @import("../billing/policy.zig");
    const bills_ledger = @import("../billing/ledger_plan.zig");
    const hy4_plan = @import("hy4_plan.zig");
    const dfly: ?*const @import("hy4_dfly.zig").Drafter = if (st.drafter) |*d| d else null;
    const v = m.config.vision;
    const tower_ptr: ?*const @import("hy4_forward_call.zig").vision.Tower = if (loaded_tower) |lt|
        (if (lt.as(.hy4flash, media.Tower)) |t| &t.tower else null)
    else
        null;
    const has_tower_weight = tower_ptr != null or (v != null and if (st.loader_weights) |w| w.get("vit.embeddings.patch_embedding.weight") != null else false);
    if (has_tower_weight != xfm.config.keeps_tower) return error.Hy4TowerUnbilled;
    const max_patches: u64 = if (has_tower_weight) media.maxImagePatches(media.preproc(&xfm.config)) else 0;
    const reach = bills_ledger.planReach(&xfm.config);
    const kv = bills_policy.configuredKvQuantFor(&xfm.config);
    const joined = hy4_plan.joinedRows(&xfm.config);
    const masks: @import("hy4_sample_plan.zig").Masks = .{ .suppress = xfm.suppress_mask };
    const vision_attn_rows: u64 = if (tower_ptr) |tp| tp.attn_rows else if (has_tower_weight) @import("hy4_forward_call.zig").vision.attn_query_rows else 0;

    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const env_key: ?[32]u8 = if (cooler_pipelines.activeManifestKey()) |mk|
        hy4_plan.envelopeKeyFor(mk, m, reach, dfly, kv, has_tower_weight, max_patches, vision_attn_rows, joined, masks.suppress != null)
    else
        null;
    if (cooler_pipelines.loadCachedPlanEnvelope(xfm.allocator, hy4_plan.envelope_arch, env_key)) |loaded_in| {
        var loaded = loaded_in;
        defer loaded.deinit(xfm.allocator);
        if (try hy4_plan.restoreFromEnvelope(m, xfm.allocator, reach, dfly, kv, joined, masks, &loaded)) |restored| {
            m.recorded = restored;
            return;
        }
    }

    var temp_tower: ?@import("hy4_forward_call.zig").vision.Tower = null;
    defer if (temp_tower) |*t| t.deinit();
    const encode_tower: ?*const @import("hy4_forward_call.zig").vision.Tower = if (tower_ptr) |tp| tp else if (has_tower_weight) blk: {
        temp_tower = try @import("hy4_forward_call.zig").vision.Tower.init(xfm.allocator, v.?, st.loader_weights.?);
        break :blk &temp_tower.?;
    } else null;
    const encode: ?hy4_plan.Encode = if (encode_tower) |t| .{ .tower = t, .max_patches = max_patches } else null;
    const p = try hy4_plan.record(m, xfm.allocator, reach, dfly, kv, encode, joined);
    errdefer p.deinit(xfm.allocator);
    try @import("hy4_sample_plan.zig").record(m, p, masks);
    p.envelope_key = env_key;
    p.envelope_dirty = env_key != null;
    m.recorded = p;
}

pub fn planArena(xfm: Model, chunk: u32) !?u64 {
    return planHost().planArena(xfm, chunk);
}

pub fn planBuild(xfm: Model) !void {
    return planHost().planBuild(xfm, planRecord);
}

pub const warm_logits_dtypes: []const api.Dtype = &.{.float32};

pub fn warmDryPipelines(xfm: Model, chunk: u32, beside: u32) !bool {
    return planHost().warmDryPipelines(xfm, chunk, beside);
}

pub fn sampleBegin(xfm: Model, mix: @import("../sampler.zig").Mix) !bool {
    return planHost().sampleBegin(xfm, mix);
}

pub fn sampleToken(xfm: Model, lazy: api.Arr) !api.Arr {
    return planHost().sampleToken(xfm, lazy);
}

pub fn sampleForced(xfm: Model, id: u32) !?api.Arr {
    return planHost().sampleForced(xfm, id);
}

pub fn sampleEnd(xfm: Model) !void {
    return planHost().sampleEnd(xfm);
}

pub fn sampleFail(xfm: Model) void {
    planHost().sampleFail(xfm);
}

pub fn forwardIds(xfm: Model, ids: []const i32) !?api.Arr {
    return planHost().forwardIds(xfm, ids);
}

pub fn forward(xfm: Model, ctx: *trunk.ForwardCtx, ids: api.Arr) !api.Arr {
    return planHost().forward(xfm, ctx, ids);
}

/// The latent rows' width a request's cache names: `sym_i8_gs16` (default) or BF16 (16-bit).
fn kvWidth(kv: @import("../kv_quant.zig").KVQuantConfig) !@import("../kv_quant.zig").KVQuantConfig {
    if (flags.storesKv(kv)) return kv;
    @import("../log.zig").err("hy_v4_flash: KV at {s} {d} bits is not served: sym_i8 gs16 (the default) or 16 (BF16)\n", .{ @tagName(kv.scheme), kv.bits });
    return error.Hy4KvWidthUnsupported;
}

pub fn lmHeadForDraft(xfm: Model, x: api.Arr) !api.Arr {
    return planHost().lmHeadForDraft(xfm, x);
}

pub fn ownsModuleDecodeState(xfm: Model) bool {
    return planHost().ownsModuleDecodeState(xfm);
}

pub const cache_bias_scale: @import("../model_settings.zig").CacheBiasScale = .{
    .low = 0.05,
    .medium = 0.15,
    .high = 0.35,
    .max = 1.00,
};

pub fn expertStream(config: *const Config) admission.ExpertStreamTraits {
    const stq = config.expert_layout == .trellis_k4;
    return .{ .prefetch = true, .stq_experts = stq, .tile_major = stq, .cache_bias = stq };
}

pub const memory_bill = struct {
    pub const envelope_arch: []const u8 = @import("hy4_plan.zig").envelope_arch;

    pub fn hasMtpTensors(catalog: *const @import("../checkpoint_catalog.zig").CheckpointCatalog) bool {
        return load.shipsHeadFromCatalog(catalog);
    }

    pub fn disableDrafter(config: *Config) void {
        if (config_file.ofMut(config)) |c| c.dfly.layers = 0;
    }

    pub const catalogResidentSplit = load.catalogResidentSplit;
};

pub const billing_traits: traits.BillingTraits = traits.make(traits.BillingTraits, .{
    .checkpoints_required = prefix.checkpointsRequired,
    .chunk_transient_floor = bill.chunkTransientFloor,
    .cooler_pipeline_scope = coolerPipelineScope,
    .ledger_terms = bill.ledgerTerms,
    .load_ships_head = load.shipsHead,
});

pub const kernel_traits: traits.KernelTraits = .{};

pub fn reconfigSeats(xfm: Model, n: u32) bool {
    const m = hy4_state.ofConst(xfm).model orelse return true;
    m.setSeats(n) catch return false;
    return true;
}

pub const runtime_traits: traits.RuntimeTraits = traits.make(traits.RuntimeTraits, .{
    .init = init,
    .deinit = deinit,
    .reset_cache = resetCache,
    .warmup = warmup,
    .forward = forward,
    .lm_head_for_draft = lmHeadForDraft,
    .owns_module_decode_state = ownsModuleDecodeState,
    .warm_dry_pipelines = warmDryPipelines,
    .warm_logits_dtypes = warm_logits_dtypes,
    .plan_record = planRecord,
    .plan_arena = planArena,
    .plan_build = planBuild,
    .sample_begin = sampleBegin,
    .sample_token = sampleToken,
    .sample_forced = sampleForced,
    .sample_end = sampleEnd,
    .sample_fail = sampleFail,
    .forward_ids = forwardIds,
    .serve_load_lines = flags.serve.loadLines,
    .load_weights = load.weights,
    .load_resident_bytes = load.residentLoadBytes,
    .load_warm_ubench = load.warmUbench,
    .load_ubench_mark = load.ubenchMark,
    .load_ubench_rollback = load.ubenchRollback,
    .load_ubench_drop_mark = load.ubenchDropMark,
    .reconfig_seats = reconfigSeats,
    .prefetch_lead_rows = prefetch_lead_rows,
});

pub const PrefixTypes = traits.PrefixTraits(prefix.State, prefix.CacheState);
pub const prefix_traits: PrefixTypes = traits.make(
    PrefixTypes,
    .{
        .restore_point_model = prefix.restorePointModel,
        .ram_backing = prefix.ramBacking,
        .parked_seat_bytes = prefix.parkedSeatBytes,
        .capture_checkpoint = prefix.captureCheckpoint,
        .checkpoint_max = prefix.checkpointMax,
        .disk_checkpoint_cap = prefix.disk_checkpoint_cap,
        .set_disk_grown_spec = prefix.setDiskGrownSpec,
        .disk_layout_key = prefix.diskLayoutKey,
        .reset = prefix.reset,
        .state_digest = prefix.stateDigest,
        .check_lent = prefix.checkLent,
        .handover = prefix.handover,
        .rollback_live = prefix.rollbackLive,
        .plan_disk_restore = prefix.planDiskRestore,
        .restore_disk = prefix.restoreDisk,
        .restore_entry = prefix.restoreEntry,
        .live_record = prefix.liveRecord,
    },
);

pub const SpecTypes = traits.SpecTraits(drafter.Head, void);
pub const spec_traits: SpecTypes = traits.make(
    SpecTypes,
    .{
        .kinds = &drafter.kinds,
        .head_kind = drafter.head_kind,
        .head_of = drafter.headOf,
        .drafter_diag = drafter.drafterDiag,
        .stage_block = drafter.stageBlock,
        .solo_cost_priors = drafter.soloCostPriors,
    },
);

pub const spec_round_traits: traits.SpecRoundTraits = traits.make(traits.SpecRoundTraits, .{
    .next_drafter_round = spec_rounds.nextDrafterRound,
    .drafter_resume_after_forced = spec_rounds.drafterResumeAfterForced,
});
