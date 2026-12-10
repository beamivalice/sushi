//! Hy4-Flash (`hy_v4_flash`) as the registry sees it: its one public face. The composed forward (`hy4_model`) serves a
//! load whose tensors are all resident; streamed experts (1k2) and Engram read by row (1k3) come next, and `cooler` (no
//! opt-out) with its contract (docs/hy4-flash-arch.md).
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const arch_host = @import("../arch/host.zig");
const admission = @import("../arch/config.zig");
const arch_config = @import("../arch/config.zig");
const registry = @import("../arch/registry.zig");
const traits = @import("../arch/traits.zig");
const config_file = @import("hy4_config.zig");
const Trunk = trunk.Trunk;

pub const model_types = chat.model_types;
pub const Config = @import("../model.zig").ModelConfig;

pub fn kvBytesPerToken(config: *const Config) ?u64 {
    const c = config.hy4flash orelse return null;
    return bill.latentBytesPerToken(&c);
}
/// The SSD namespace of Hy4's stored points: v2 splits a point into its small state and the entry's row segments.
pub fn cacheLayoutNamespace(config: *const Config) ?[]const u8 {
    _ = config;
    return "hy4-state-v2";
}
pub const Model = *Trunk;
pub const State = @import("hy4_state.zig").State;
pub const Ctx = @import("hy4_state.zig").Ctx;

pub const packs = struct { // slot:packs (S2h)
    pub const product = "Hy4-Flash";
    pub const aliases = [_]@import("../arch/config.zig").Alias{
        .{ .name = "hy4-flash", .tag = "4bpw", .repo = "beamster/Hy4-Flash-Sushi-STQ-4bpw", .is_default = true, .tier_gb = 96, .recommend_gb = 96 },
        .{ .name = "hy4-flash", .tag = "2.25bpw", .repo = "beamster/Hy4-Flash-Sushi-STQ-2.25bpw", .tier_gb = 64, .recommend_gb = 48 },
    };
};
pub const flags = @import("hy4_flags.zig"); // slot:flags (S2h)
pub const sched = @import("hy4_sched.zig"); // slot:sched (S2b)
pub const chat = @import("hy4_chat.zig"); // slot:chat (S2g)
pub const prefix = @import("hy4_prefix.zig"); // slot:prefix (S2c)
pub const bill = @import("hy4_ledger.zig"); // slot:bill (S2d)
/// DFly2 trunk-level drafter metadata (`hy4_drafter_head`) and Generator-level rounds (`hy4_drafter`).
pub const drafter = @import("hy4_drafter_head.zig"); // slot:drafter
pub const spec_rounds = @import("hy4_drafter.zig");
pub const media = @import("hy4_media.zig"); // slot:media (S2f)
pub const load = @import("hy4_load.zig");
pub const kld = @import("hy4_kld_capture.zig");
/// Its STQ packs' routed experts take the pair-major layout (`sushi repack`); its trunk and DFly2 banks are dense and stay.
/// The experts run at `routed_expert_hidden_size`, not the trunk's width.
pub const repack: arch_config.Repack = .{ .hidden_key = "routed_expert_hidden_size" };

/// The arch's microbenches, which `sushi-ubench` lists; nothing else reads them.
pub const ubench = @import("ubench.zig");

/// What a streamed load keeps resident, which the preflight sizes the load by (`hy4_load.streamedSplit`).
pub fn streamedResidentSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const Config) !?@import("../model_weights.zig").ResidentSplit {
    return try load.streamedSplit(io, allocator, model_dir, config);
}

/// Host-resident bytes held beside the trunk weights: Hy4's headroom-gated Engram `RowCache`s (`hy4_weights.initEngram`).
pub fn residentExtra(config: *const Config) u64 {
    return bill.engramCacheBytes(config);
}
/// Every Hy4-Flash load runs on Sushi Cooler: there is no MLX arm to opt out to.
pub const cooler: arch_config.Cooler = .{ .opt_out = null };
/// What the shared Sushi Cooler contract suite asks of this arch (`src/cooler_contract_test.zig`).
pub const cooler_contract = @import("hy4_contract.zig");

pub const config_types = model_types;
pub const discovery_types = model_types;
pub const samplingDefaults = @import("hy4_config.zig").samplingDefaults;
/// An STQ pack's routed banks sit under the release's own names (`model.layers.{L}.mlp.switch_mlp`); its trunk shards
/// carry the trunk's SPEC1 stamp beside the experts' PAIR1, so the shard stamps are not held to the expert block.
pub const pack_layout: arch_config.PackLayout = .{ .prefix = "model", .head = .none, .streams_groups = true };
pub const config_facts: arch_config.Facts = .{ .interleave_chunk = 2048, .thinks_by_default = true, .streams_experts = true, .vision_on_streamed = true, .expert_source = .fused_banks, .prefill_start_width = 4096, .static_chunk_max = @import("hy4_config.zig").widest_chunk, .static_chunk_default = @import("hy4_config.zig").default_chunk, .streams_rate_groups = true, .reads_pair_major = true, .reads_pack_order = false, .fills_slabs_in_place = true, .exclusive_decode_of = joinsNoRows, .state_beside_kv = true, .scores_picked_keys = true, .ssd_first_capable = true, .ssd_tables = &.{".engram_layer.multi_head_embedding."} };
/// A load that joins no rows runs one request at a time; one that joins them is held to its row count.
fn joinsNoRows(config: *const @import("../model.zig").ModelConfig) bool {
    return @import("hy4_plan.zig").joinedRows(config) <= 1;
}
pub const OwnConfig = config_file.Config;
pub const serveDefaults = config_file.Config.serveDefaults;
/// The family's fields, then an STQ pack's trunk rate (`trunk_quant`), which the MLX-free family parse does not read:
/// the bill prices the GPU embedding gather by it, and the pack label names it.
pub fn parseConfig(config: anytype, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    try config_file.parseFamily(config, root, cfg_obj);
    if (root.get("trunk_quant")) |b| config.trunk_quant_rate = (try @import("sushi_exl3").parseQuantBlock(b)).rate;
}

pub fn releaseOwn() !OwnConfig {
    return config_file.parseText(config_file.release_file);
}

pub fn init(io: std.Io, allocator: std.mem.Allocator, config: Config, weights: *trunk.Weights, s: api.Stream) !Trunk {
    const own = config.hy4flash orelse return error.Hy4ConfigMissing;
    const model_stream = @import("../cooler_side.zig").stream(&config) orelse s;
    var shell = try arch_host.initHost(allocator, config, model_stream);
    errdefer arch_host.deinitHost(&shell);
    const st = &shell.arch_state.hy4flash;
    errdefer st.deinit(allocator);
    // Join/stop any background expert engine thread BEFORE tearing down `st` (`Model`/`weights`) or `shell`.
    errdefer {
        if (st.model) |m| m.experts = null;
        arch_host.destroyExpertEngine(allocator, &shell.expert_stream);
    }
    shell.expert_stream = try arch_host.startStreamedExperts(allocator, &config, model_stream, prefetch_lead_rows);
    st.weights = try @import("hy4_state.zig").takeWeights(allocator, weights, &own);
    st.loader_weights = weights;
    const dir = config.expert_source_dir orelse return error.MissingExpertSourceDir;
    const quant = try @import("hy4_stq.zig").readQuant(io, allocator, dir);
    try arch_host.prepareStqNax(&config, quant.expert, if (config.expert_tile_order == .pair_major) .tile_major else .pack, quant.trunk, model_stream);
    st.model = try @import("hy4_model.zig").Model.initWith(allocator, own, st.weights.?, model_stream, .{
        .experts = shell.expert_stream,
        .dir = dir,
        .quant = quant,
        .served = true,
        .engram_cache_rows = config_file.engramCacheRowsCap(bill.engramCacheRamBytes(&config)),
    });
    try st.model.?.setSeats(config.max_concurrent);
    if (drafterOn(&config)) st.drafter = try @import("hy4_dfly.zig").Drafter.init(allocator, st.model.?, st.weights.?);
    if (shell.expert_stream) |eng| {
        try arch_host.awaitStreamedExperts(eng);
        try arch_host.startExpertPrefetch("[hy4]", eng, st.model.?, config.ssdPrefetchPct(), prefetch_lead_rows);
    }
    arch_host.finishCoolerBoot(&config);
    return shell;
}

const prefetch_lead_rows: u8 = 1;

/// DFly2 stays resident beside streamed experts in either of Hy4's expert layouts: the release's fused BF16 banks and an
/// STQ pack's trellis groups.
pub const streamed_mtp_head = struct {
    pub const phrase = "a Hy4-Flash pack that ships DFly2";
    pub fn supported(layout: @import("../expert_quant.zig").Layout) bool {
        return layout == .bf16_fused or layout == .exl3_k4;
    }
};

/// Whether this load keeps DFly2: the load resolved its MTP on and the pack ships the layers (`stream_mtp_head`, set by
/// the loader on a resident load and a streamed one alike).
pub fn drafterOn(config: *const Config) bool {
    const c = config.hy4flash orelse return false;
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

/// What a load's pipeline manifest is keyed by: the facts that decide which kernels its forwards compile (the shapes,
/// the attention and indexer geometry, the expert layout and whether experts stream, the first chunk's width).
pub fn coolerPipelineScope(config: *const Config) [16]u8 {
    const manifest = @import("../pipeline_manifest.zig");
    const c = config.hy4flash orelse return @splat('0');
    const exp_rates = config.expert_quant_rates orelse 0;
    var d: manifest.Digest = .{};
    d.add("model type", config.model_type);
    for ([_]struct { []const u8, u64 }{
        .{ "layers", c.layers },                                                              .{ "dim", c.dim },
        .{ "vocab", config.vocab_size },                                                      .{ "hc mult", c.hc_mult },
        .{ "sparse heads", c.sparse_heads },                                                  .{ "sliding heads", c.sliding_heads },
        .{ "kv lora", c.kv_lora },                                                            .{ "q lora", c.q_lora },
        .{ "rope", c.rope_dim },                                                              .{ "window", c.window },
        .{ "index group", c.indexer.group },                                                  .{ "index topk", c.indexer.group_topk },
        .{ "index heads", c.indexer.heads },                                                  .{ "experts", c.experts },
        .{ "top k", c.top_k },                                                                .{ "expert width", c.moe_inter },
        .{ "expert layout", @backingInt(config.expert_layout) },                              .{ "tile order", @backingInt(config.expert_tile_order) },
        .{ "trunk quant rate", if (config.trunk_quant_rate) |r| r.n else 0 },                 .{ "expert quant rate", config.expert_quant_rate.n },
        .{ "expert quant rates lo", @truncate(exp_rates) },                                   .{ "expert quant rates hi", @truncate(exp_rates >> 64) },
        .{ "expert quant codebook", @backingInt(config.expert_quant_codebook) },              .{ "expert quant window", @backingInt(config.expert_quant_window) },
        .{ "expert quant table", if (config.expert_quant_table) |t| @as(u64, t) + 1 else 0 }, .{ "streamed", @intFromBool(config.expert_streaming) },
        .{ "dfly2", @intFromBool(drafterOn(config)) },                                        .{ "start width", config.prefillStartWidth() },
    }) |f| d.addInt(f[0], f[1]);
    @import("../arch/cooler_pipelines.zig").addRecipeEnv(&d);
    return d.hex();
}

/// What the arch warm's kernels follow beside the scope: the joined and KV widths, the drafter and its draft count, the
/// tower, and each trunk bank's packed width (`rates`), which the span tails' kernels are made at.
fn archWarmMarker(scope: [16]u8, config: *const Config, joined: usize, kv: @import("../kv_quant.zig").KVQuantConfig, rates: []const u64) [16]u8 {
    const manifest = @import("../pipeline_manifest.zig");
    var d: manifest.Digest = .{};
    d.add("scope", &scope);
    d.addInt("joined", joined);
    d.addInt("kv scheme", @backingInt(kv.scheme));
    d.addInt("kv bits", kv.bits);
    d.addInt("kv group", kv.group_size);
    d.addInt("dfly2", @intFromBool(drafterOn(config)));
    d.addInt("drafts", if (config.hy4flash) |c| c.dfly.draft else 0);
    d.addInt("vision", @intFromBool(config.keeps_tower));
    for (rates) |r| d.addInt("trunk bank", r);
    return d.hex();
}

/// Each layer's attention gate and W_o packed width, 0 for one stored dense: what `warmSpanTails` makes kernels at.
fn trunkRates(m: *const @import("hy4_model.zig").Model, out: *[2 * config_file.max_layers]u64) []const u64 {
    var n: usize = 0;
    for (m.layers[0..m.config.layers]) |*layer| for ([_]@import("hy4_stq.zig").Lin{ layer.attn.gate, layer.attn.o }) |lin| {
        const sh: []const c_int = if (lin.stq) |bank| api.getShape(bank.w) else &.{};
        out[n] = if (sh.len > 0) @intCast(sh[sh.len - 1]) else 0;
        n += 1;
    };
    return out[0..n];
}

pub fn warmup(xfm: Model) !void {
    const joined = @import("hy4_plan.zig").joinedRows(&xfm.config);
    const kv = @import("../billing/policy.zig").configuredKvQuantFor(&xfm.config);
    var rates_buf: [2 * config_file.max_layers]u64 = undefined;
    const rates = if (xfm.arch_state.hy4flash.model) |m| trunkRates(m, &rates_buf) else &.{};
    const marker: ?[16]u8 = if (@import("../arch/cooler_pipelines.zig").settledScope()) |scope| archWarmMarker(scope, &xfm.config, joined, kv, rates) else null;
    if (marker) |mk| if (api.engine.pipeline_registry.takeMarker(&mk)) {
        @import("../log.zig").info("[warm] hy4 arch warmup skipped: the manifest holds all arch and joined pipelines\n", .{});
        return;
    };
    const hy4_warm = @import("hy4_warm.zig");
    if (xfm.arch_state.hy4flash.model) |m| try hy4_warm.warmKernels(m);
    if (xfm.arch_state.hy4flash.model) |m| {
        try hy4_warm.warmJoined(m, joined, kv);
        if (xfm.arch_state.hy4flash.drafter) |*d| {
            try hy4_warm.warmDrafter(m, d, kv);
            try hy4_warm.warmJoinedGroups(m, d, joined, kv);
        }
    }
    try arch_host.warmupHost(xfm);
    if (marker) |mk| api.engine.pipeline_registry.recordMarker("hy4 arch warm", &mk);
}

/// The load's plans recorded before its warm (D97 everywhere, `hy4_plan.record`), its samples' with them, kept on
/// the model (`Model.recorded`) until the warm's end makes their arena (`planBuild`).
pub fn planRecord(xfm: Model, loaded_tower: ?*@import("../arch/media.zig").Tower) !void {
    const m = xfm.arch_state.hy4flash.model orelse return error.Hy4ModelMissing;
    if (m.plans != null or m.recorded != null) return;
    const bills_policy = @import("../billing/policy.zig");
    const bills_ledger = @import("../billing/ledger_plan.zig");
    const hy4_plan = @import("hy4_plan.zig");
    const dfly: ?*const @import("hy4_dfly.zig").Drafter = if (xfm.arch_state.hy4flash.drafter) |*d| d else null;
    const v = m.config.vision;
    const tower_ptr: ?*const @import("hy4_vision.zig").Tower = if (loaded_tower) |lt|
        (if (std.meta.activeTag(lt.arch) == .hy4flash) &lt.arch.hy4flash.tower else null)
    else
        null;
    const has_tower_weight = tower_ptr != null or (v != null and if (xfm.arch_state.hy4flash.loader_weights) |w| w.get("vit.embeddings.patch_embedding.weight") != null else false);
    // The ledger holds the encode where the load recorded that it keeps the tower (`ModelConfig.keeps_tower`).
    if (has_tower_weight != xfm.config.keeps_tower) return error.Hy4TowerUnbilled;
    const max_patches: u64 = if (has_tower_weight) media.maxImagePatches(media.preproc(&xfm.config)) else 0;
    const reach = bills_ledger.planReach(&xfm.config);
    const kv = bills_policy.configuredKvQuantFor(&xfm.config);
    const joined = hy4_plan.joinedRows(&xfm.config);
    const masks: @import("hy4_sample_plan.zig").Masks = .{ .suppress = xfm.suppress_mask };
    const vision_attn_rows: u64 = if (tower_ptr) |tp| tp.attn_rows else if (has_tower_weight) @import("hy4_vision.zig").attn_query_rows else 0;

    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const env_key: ?[32]u8 = if (cooler_pipelines.activeManifestKey()) |mk|
        hy4_plan.envelopeKeyFor(mk, m, reach, dfly, kv, has_tower_weight, max_patches, vision_attn_rows, joined, masks.suppress != null)
    else
        null;
    if (env_key) |ek| {
        if (cooler_pipelines.loadPlanEnvelope(xfm.allocator, hy4_plan.envelope_arch, ek)) |loaded_in| {
            var loaded = loaded_in;
            defer loaded.deinit(xfm.allocator);
            if (try hy4_plan.restoreFromEnvelope(m, xfm.allocator, reach, dfly, kv, joined, masks, &loaded)) |restored| {
                m.recorded = restored;
                return;
            }
        }
    }

    // Use the already-loaded media tower when passed in; fall back to initializing from weights only in standalone tests.
    var temp_tower: ?@import("hy4_vision.zig").Tower = null;
    defer if (temp_tower) |*t| t.deinit();
    const encode_tower: ?*const @import("hy4_vision.zig").Tower = if (tower_ptr) |tp| tp else if (has_tower_weight) blk: {
        temp_tower = try @import("hy4_vision.zig").Tower.init(xfm.allocator, v.?, xfm.arch_state.hy4flash.loader_weights.?);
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

/// Output logit dtypes emitted by forward passes, preserving sample-arena sizing contracts during warm.
pub const warm_logits_dtypes: []const api.Dtype = &.{.float32};

/// Dry-discovers all Hy4 served Metal pipelines across covering widths, depths, and prefill chunks.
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

/// The rows `ids` [1, n] at the request's position `ctx.cache.step`, extending the model's state; the last row's logits
/// [1, 1, vocab] in f32. A position 0 starts the request over.
pub fn forward(xfm: Model, ctx: *trunk.ForwardCtx, ids: api.Arr) !api.Arr {
    return planHost().forward(xfm, ctx, ids);
}

/// The latent rows' width a request's cache names: the engine's affine kv8 (the default) or BF16; any other is refused.
fn kvWidth(kv: @import("../kv_quant.zig").KVQuantConfig) !@import("../kv_quant.zig").KVQuantConfig {
    if (flags.storesKv(kv)) return kv;
    @import("../log.zig").err("hy_v4_flash: KV at {s} {d} bits is not served: 8-bit affine (the default) or 16 (BF16)\n", .{ @tagName(kv.scheme), kv.bits });
    return error.Hy4KvWidthUnsupported;
}

pub fn lmHeadForDraft(xfm: Model, x: api.Arr) !api.Arr {
    return planHost().lmHeadForDraft(xfm, x);
}

pub fn ownsModuleDecodeState(xfm: Model) bool {
    return planHost().ownsModuleDecodeState(xfm);
}

/// Calibrated sigmoid-score (0..1) router penalties for `--expert-cache-bias low|medium|high|max`.
pub const cache_bias_scale: @import("../model_settings.zig").CacheBiasScale = .{
    .low = 0.05,
    .medium = 0.15,
    .high = 0.35,
    .max = 1.00,
};

pub fn expertStream(config: *const Config) admission.ExpertStreamTraits {
    const stq = config.expert_layout == .exl3_k4;
    return .{ .prefetch = true, .stq_experts = stq, .tile_major = stq, .cache_bias = stq };
}

pub const memory_bill = struct {
    pub const envelope_arch: []const u8 = @import("hy4_plan.zig").envelope_arch;

    pub fn hasMtpTensors(catalog: *const @import("../checkpoint_catalog.zig").CheckpointCatalog) bool {
        return load.shipsHeadFromCatalog(catalog);
    }

    pub fn disableDrafter(config: *Config) void {
        if (config.hy4flash) |*c| c.dfly.layers = 0;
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
    const m = xfm.arch_state.hy4flash.model orelse return true;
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

pub const PrefixTypes = traits.PrefixTraits(prefix.State, void, prefix.CacheState);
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
    },
);

pub const spec_round_traits: traits.SpecRoundTraits = traits.make(traits.SpecRoundTraits, .{
    .next_drafter_round = spec_rounds.nextDrafterRound,
    .drafter_resume_after_forced = spec_rounds.drafterResumeAfterForced,
});

test "a model stamped as hy4flash is dispatched to hy4flash" {
    const tag = registry.ofModelType(model_types[0]) orelse return;
    var xfm: Trunk = undefined;
    xfm.arch = tag;
    try std.testing.expectEqual(tag, std.meta.activeTag(registry.handleOf(&xfm)));
}

test "hy4 arch: the warm's marker follows the draft count and the trunk banks' rates, so a pack of the same scope that differs in either warms its own kernels" {
    const a = std.testing.allocator;
    const kv = @import("../kv_quant.zig").KVQuantConfig.engine_default;
    const edited = try std.mem.replaceOwned(u8, a, config_file.release_file, "\"num_speculative_tokens\": 5", "\"num_speculative_tokens\": 3");
    defer a.free(edited);
    var marks: [2][16]u8 = undefined;
    for ([_][]const u8{ config_file.release_file, edited }, &marks) |text, *mk| {
        const c: Config = .{ .model_type = "hy_v4_flash", .hy4flash = try config_file.parseText(text), .stream_mtp_head = true };
        mk.* = archWarmMarker(@splat('0'), &c, 4, kv, &.{ 96, 128 });
    }
    try std.testing.expect(!std.mem.eql(u8, &marks[0], &marks[1]));
    const c: Config = .{ .model_type = "hy_v4_flash", .hy4flash = try config_file.parseText(config_file.release_file), .stream_mtp_head = true };
    try std.testing.expect(!std.mem.eql(u8, &marks[0], &archWarmMarker(@splat('0'), &c, 4, kv, &.{ 96, 160 })));
}

test "hy4 arch: planRecord refuses keeps_tower without vision weights and avoids Hy4TowerUnbilled once degraded" {
    const own = try config_file.parseText(config_file.release_file);
    var w = @import("../model_weights.zig").Weights.init(std.testing.allocator);
    defer w.deinit();
    var m: @import("hy4_model.zig").Model = undefined;
    m.config = own;
    m.plans = null;
    m.recorded = null;

    var xfm: Trunk = undefined;
    xfm.config = .{ .model_type = "hy_v4_flash", .hy4flash = own, .has_vision = true, .keeps_tower = true };
    xfm.arch_state = .{};
    xfm.arch_state.hy4flash.model = &m;
    xfm.arch_state.hy4flash.loader_weights = &w;

    // Without clearing keeps_tower on MissingVisionWeights, planRecord crashes with Hy4TowerUnbilled.
    try std.testing.expectError(error.Hy4TowerUnbilled, planRecord(&xfm, null));

    // After degrading keeps_tower to false on both configs, the invariant matches (both false) and
    // the warm marker reflects vision=false.
    const kv = @import("../kv_quant.zig").KVQuantConfig.engine_default;
    const before_mark = archWarmMarker(@splat('0'), &xfm.config, 1, kv, &.{});
    var load_cfg = xfm.config;
    @import("../model_load/settings.zig").clearMissingVisionTower(&load_cfg, &xfm.config);
    try std.testing.expect(!load_cfg.keeps_tower);
    try std.testing.expect(!xfm.config.keeps_tower);
    try std.testing.expect(!std.mem.eql(u8, &before_mark, &archWarmMarker(@splat('0'), &xfm.config, 1, kv, &.{})));
}

test "hy4 arch: coolerPipelineScope distinguishes trunk_quant_rate, expert_quant_codebook, window, and table" {
    const own = try config_file.parseText(config_file.release_file);
    const base_cfg: Config = .{
        .model_type = "hy_v4_flash",
        .hy4flash = own,
        .trunk_quant_rate = .{ .n = 80 },
        .expert_quant_codebook = .pair1,
        .expert_quant_window = .w16,
        .expert_quant_table = 0,
    };
    const base_scope = coolerPipelineScope(&base_cfg);

    var c_trunk = base_cfg;
    c_trunk.trunk_quant_rate = .{ .n = 96 };
    try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&c_trunk)));

    var c_cb = base_cfg;
    c_cb.expert_quant_codebook = .spec1;
    try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&c_cb)));

    var c_win = base_cfg;
    c_win.expert_quant_window = .w15;
    try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&c_win)));

    var c_tbl = base_cfg;
    c_tbl.expert_quant_table = 1;
    try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&c_tbl)));

    var c_tbl_null = base_cfg;
    c_tbl_null.expert_quant_table = null;
    try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&c_tbl_null)));
}
