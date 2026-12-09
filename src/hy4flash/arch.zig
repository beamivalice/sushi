//! Hy4-Flash (`hy_v4_flash`) as the registry sees it: its one public face. The composed forward (`hy4_model`) serves a
//! load whose tensors are all resident; streamed experts (1k2) and Engram read by row (1k3) come next, and `cooler` (no
//! opt-out) with its contract (docs/hy4-flash-arch.md).
const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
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

pub fn init(io: std.Io, allocator: std.mem.Allocator, config: Config, weights: *trunk.Weights, s: mlx.mlx_stream) !Trunk {
    const own = config.hy4flash orelse return error.Hy4ConfigMissing;
    const model_stream = @import("../cooler_side.zig").stream(&config) orelse s;
    var shell = try trunk.Trunk.initHost(allocator, config, model_stream);
    errdefer shell.deinitTrunk();
    const st = &shell.arch_state.hy4flash;
    errdefer st.deinit(allocator);
    // Join/stop any background expert engine thread (async resident load or prefetch) BEFORE tearing down
    // `st` (`Model`/`weights`) or the rest of `shell`.
    errdefer if (shell.expert_stream) |eng| {
        if (st.model) |m| m.experts = null;
        eng.deinit();
        allocator.destroy(eng);
        shell.expert_stream = null;
    };
    // A streamed load's banks stay on SSD; the shell owns the engine from here and frees it with itself.
    // Overlap bulk expert SSD reads with `takeWeights`, `prepareGemmNax`, `Model.initWith`, and `Drafter.init`.
    // When rate-grouped expert prefetch is enabled (`ssdPrefetchPct() > 0`), defer cache warming until after
    // `probeReadRate()` so the read-rate probe runs on an empty layer-0 cache.
    const skip_warm = if (comptime @import("builtin").is_test) config.test_skip_warm else false;
    if (config.expert_streaming) {
        shell.expert_stream = try Trunk.newExpertEngineWithOptions(allocator, &config, model_stream, .{ .defer_resident_load = true });
        const eng = shell.expert_stream.?;
        const has_prefetch_targets = eng.prefetchTargets(prefetch_lead_rows) > 0;
        if (eng.plan.resident) {
            try eng.startAsyncResidentLoad();
        } else if (!skip_warm and (!has_prefetch_targets or config.ssdPrefetchPct() == 0)) {
            try eng.startAsyncWarmCache();
        }
    }
    st.weights = try @import("hy4_state.zig").takeWeights(allocator, weights, &own);
    st.loader_weights = weights;
    // Engram's tables are read by row from the checkpoint's shards on every load (`hy4_load.kept`).
    const dir = config.expert_source_dir orelse return error.MissingExpertSourceDir;
    // An STQ pack's stamps (`trunk_quant`, `expert_quant`, `synthetic`); none for the BF16 release.
    const quant = try @import("hy4_stq.zig").readQuant(io, allocator, dir);
    // Each NAX GEMM proven where it runs before any recording asks for one: a dry recording cannot prove it.
    if (@import("../cooler_side.zig").onEngine(&config)) {
        const kernels = @import("sushi_exl3").kernels;
        if (quant.expert) |dec| try kernels.prepareGemmNax(dec, if (config.expert_tile_order == .pair_major) .tile_major else .pack, model_stream);
        if (quant.trunk) |dec| try kernels.prepareGemmNax(dec, .pack, model_stream);
    }
    st.model = try @import("hy4_model.zig").Model.initWith(allocator, own, st.weights.?, model_stream, .{
        .experts = shell.expert_stream,
        .dir = dir,
        .quant = quant,
        .served = true,
        .engram_cache_rows = config_file.engramCacheRowsCap(bill.engramCacheRamBytes(&config)),
    });
    // A conversation's state stays live between its turns, one seat for each request the load runs at once.
    try st.model.?.setSeats(config.max_concurrent);
    // DFly2, when the load keeps it: the shared drafter rounds over the model's own state (`hy4_drafter`).
    if (drafterOn(&config)) st.drafter = try @import("hy4_dfly.zig").Drafter.init(allocator, st.model.?, st.weights.?);
    if (shell.expert_stream) |eng| {
        try eng.awaitAsyncResidentLoad();
        try eng.awaitAsyncWarmCache();
        try startExpertPrefetch(eng, st.model.?, config.ssdPrefetchPct());
    }
    if (@import("../cooler_side.zig").onEngine(&config)) mlx.engine.touchSync();
    return shell;
}

const prefetch_lead_rows: u8 = 1;

fn startExpertPrefetch(engine: *@import("../expert_stream.zig").Engine, mdl: *@import("hy4_model.zig").Model, pct: u8) !void {
    if (engine.startPrefetchWithProbe("[hy4]", pct, prefetch_lead_rows, true)) |probe| {
        try mdl.initPrefetchBias();
        mdl.prefetch_lead_rows = prefetch_lead_rows;
        @import("../expert_stream.zig").Engine.logPrefetchOn("[hy4]", pct, probe, prefetch_lead_rows);
    }
}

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

pub fn deinit(xfm: Model) void {
    xfm.arch_state.hy4flash.deinit(xfm.allocator);
    xfm.deinitTrunk();
}

pub fn resetCache(xfm: Model) !void {
    @import("hy4_state.zig").dropVerify(&xfm.arch_state.hy4flash, false);
    if (xfm.arch_state.hy4flash.model) |m| {
        const own: ?@import("hy4_model.zig").Model.Lent = if (m.serves_requests and m.bound == null) m.lendOwn() else null;
        defer if (own) |l| l.end();
        m.reset();
    }
    return xfm.resetTrunk();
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
        .{ "layers", c.layers },                                  .{ "dim", c.dim },
        .{ "vocab", config.vocab_size },                          .{ "hc mult", c.hc_mult },
        .{ "sparse heads", c.sparse_heads },                      .{ "sliding heads", c.sliding_heads },
        .{ "kv lora", c.kv_lora },                                .{ "q lora", c.q_lora },
        .{ "rope", c.rope_dim },                                  .{ "window", c.window },
        .{ "index group", c.indexer.group },                      .{ "index topk", c.indexer.group_topk },
        .{ "index heads", c.indexer.heads },                      .{ "experts", c.experts },
        .{ "top k", c.top_k },                                    .{ "expert width", c.moe_inter },
        .{ "expert layout", @backingInt(config.expert_layout) },  .{ "tile order", @backingInt(config.expert_tile_order) },
        .{ "expert quant rate", config.expert_quant_rate.n },     .{ "expert quant rates lo", @truncate(exp_rates) },
        .{ "expert quant rates hi", @truncate(exp_rates >> 64) }, .{ "streamed", @intFromBool(config.expert_streaming) },
        .{ "dfly2", @intFromBool(drafterOn(config)) },            .{ "start width", config.prefillStartWidth() },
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
        const sh: []const c_int = if (lin.stq) |bank| mlx.getShape(bank.w) else &.{};
        out[n] = if (sh.len > 0) @intCast(sh[sh.len - 1]) else 0;
        n += 1;
    };
    return out[0..n];
}

pub fn warmup(xfm: Model) !void {
    const joined = @import("hy4_plan.zig").joinedRows(&xfm.config);
    const kv = @import("../bills_policy.zig").configuredKvQuantFor(&xfm.config);
    var rates_buf: [2 * config_file.max_layers]u64 = undefined;
    const rates = if (xfm.arch_state.hy4flash.model) |m| trunkRates(m, &rates_buf) else &.{};
    const marker: ?[16]u8 = if (@import("../arch/cooler_pipelines.zig").settledScope()) |scope| archWarmMarker(scope, &xfm.config, joined, kv, rates) else null;
    if (marker) |mk| if (mlx.engine.pipeline_registry.takeMarker(&mk)) {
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
    try xfm.warmupTrunk();
    if (marker) |mk| mlx.engine.pipeline_registry.recordMarker("hy4 arch warm", &mk);
}

/// The load's plans recorded before its warm (D97 everywhere, `hy4_plan.record`), its samples' with them, kept on
/// the model (`Model.recorded`) until the warm's end makes their arena (`planBuild`).
pub fn planRecord(xfm: Model, loaded_tower: ?*@import("../arch/media.zig").Tower) !void {
    const m = xfm.arch_state.hy4flash.model orelse return error.Hy4ModelMissing;
    if (m.plans != null or m.recorded != null) return;
    const bills_policy = @import("../bills_policy.zig");
    const bills_ledger = @import("../bills_ledger.zig");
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

/// The arena a load whose plans are recorded or built holds with prefill chunks of `chunk` rows: its plans' and the
/// region the chunk asks (`hy4_plan.regionAt`, dry), each part the larger of the two. null for a load that planned none.
pub fn planArena(xfm: Model, chunk: u32) !?u64 {
    const m = xfm.arch_state.hy4flash.model orelse return null;
    const p = m.recorded orelse m.plans orelse return null;
    return p.billedArenaBytesWith(try @import("hy4_plan.zig").regionAt(m, p, @min(chunk, p.reach)));
}

/// The load's plans, at its warm's end (`arch/cooler.zig` `planLoad`): those recorded before the warm (`planRecord`),
/// else recorded now, and the arena made for them and the region of the load's widest prefill chunk (D97). Every load
/// plans, a streamed one with `--expert-cache-bias` too (D102).
pub fn planBuild(xfm: Model) !void {
    const m = xfm.arch_state.hy4flash.model orelse return error.Hy4ModelMissing;
    if (m.plans != null) return;
    try planRecord(xfm, null);
    const p = m.recorded.?;
    try @import("hy4_plan.zig").makeArena(m, p, @min(@import("../prefill_plan.zig").widestPrefillWidth(&xfm.config), p.reach));
    if (p.envelope_dirty) @import("hy4_plan.zig").saveEnvelope(m, p);
    m.recorded = null;
    m.plans = p;
}

/// Output logit dtypes emitted by forward passes, preserving sample-arena sizing contracts during warm.
pub const warm_logits_dtypes: []const mlx.mlx_dtype = &.{.float32};

/// Dry-discovers all Hy4 served Metal pipelines across covering widths, depths, and prefill chunks.
pub fn warmDryPipelines(xfm: Model, chunk: u32, beside: u32) !bool {
    const m = xfm.arch_state.hy4flash.model orelse return false;
    return @import("hy4_plan.zig").makeWarmPipelines(m, xfm.allocator, chunk, beside);
}

/// A draw of a served request begins (`arch/cooler.zig` `Sample`): a narrow execution where the load planned it.
pub fn sampleBegin(xfm: Model, mix: @import("../sampler.zig").Mix) !bool {
    const m = xfm.arch_state.hy4flash.model orelse return false;
    return @import("hy4_sample_plan.zig").begin(m, mix);
}

pub fn sampleToken(xfm: Model, lazy: mlx.mlx_array) !mlx.mlx_array {
    return @import("hy4_sample_plan.zig").token(xfm.arch_state.hy4flash.model.?, lazy);
}

/// A forced call's token in the form the load's draws read a token in flight, null where it plans no samples.
pub fn sampleForced(xfm: Model, id: u32) !?mlx.mlx_array {
    const m = xfm.arch_state.hy4flash.model orelse return null;
    return @import("hy4_sample_plan.zig").forced(m, id);
}

pub fn sampleEnd(xfm: Model) !void {
    return @import("hy4_sample_plan.zig").end(xfm.arch_state.hy4flash.model.?);
}

pub fn sampleFail(xfm: Model) void {
    @import("hy4_sample_plan.zig").fail(xfm.arch_state.hy4flash.model.?);
}

/// A planned load's forward input: `ids` written into the model's input block (`Model.idsInput`); null where the load
/// plans nothing, whose input is the generator's own array.
pub fn forwardIds(xfm: Model, ids: []const i32) !?mlx.mlx_array {
    const m = xfm.arch_state.hy4flash.model orelse return null;
    if (m.plans == null) return null;
    return try m.idsInput(ids);
}

/// The rows `ids` [1, n] at the request's position `ctx.cache.step`, extending the model's state; the last row's logits
/// [1, 1, vocab] in f32. A position 0 starts the request over.
pub fn forward(xfm: Model, ctx: *trunk.ForwardCtx, ids: mlx.mlx_array) !mlx.mlx_array {
    const m = xfm.arch_state.hy4flash.model orelse return error.Hy4ModelMissing;
    const scope = m.enterForward(@import("hy4_state.zig").requestOf(ctx));
    defer scope.endForward();
    const r = m.req();
    if (ctx.cache.step == 0) {
        // A cold request: the last one's live record no longer stands behind this state, nor an open verify's mark.
        @import("hy4_state.zig").dropVerifyReq(m, r, false);
        m.reset();
        m.dropLive();
        r.kv = try kvWidth(ctx.cache.config);
    }
    if (r.pos != ctx.cache.step) return error.Hy4CachePositionMismatch;
    const shape = mlx.getShape(ids);
    if (shape.len != 2 or shape[0] != 1) return error.InvalidHy4Input;
    // The request's state made at its end before the forward runs, so the forward asks for none of its own; never
    // short of the rows this forward writes.
    if (ctx.cache.end_tokens > 0) try m.reserveFor(@max(ctx.cache.end_tokens, r.pos + @as(usize, @intCast(shape[1]))));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_astype(&flat, ids, .uint32, xfm.s));
    try mlx.check(mlx.mlx_array_eval(flat));
    const n: usize = @intCast(shape[1]);
    const host = (mlx.mlx_array_data_uint32(flat) orelse return error.InvalidHy4Input)[0..n];
    if (xfm.expert_stream) |engine| engine.beginForward();
    const vision: ?@import("hy4_model.zig").Model.VisionRows = if (ctx.vision_embeddings) |ve| .{ .rows = ve, .offset = ctx.vision_splice_offset } else null;
    const spliced = if (vision) |v| m.splicesImage(host, v) else false;
    const logits = try @import("hy4_plan.zig").run(m, host, vision, if (ctx.skip_lm_head) .hidden_last else .last);
    if (xfm.expert_stream) |engine| engine.finishForward(n);
    ctx.cache.step = r.pos;
    // The image rows a forward splices are consumed, one an image token: a later forward splices past them, and a
    // decode past the image is the text forward.
    if (spliced) ctx.vision_splice_offset += std.mem.count(u32, host, &.{m.config.image_id});
    if (ctx.skip_lm_head) return logits;
    defer _ = mlx.mlx_array_free(logits);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, logits, &[_]c_int{ 1, 1, mlx.getShape(logits)[1] }, 3, xfm.s));
    return out;
}

/// The latent rows' width a request's cache names: the engine's affine kv8 (the default) or BF16; any other is refused.
fn kvWidth(kv: @import("../kv_quant.zig").KVQuantConfig) !@import("../kv_quant.zig").KVQuantConfig {
    if (flags.storesKv(kv)) return kv;
    @import("../log.zig").err("hy_v4_flash: KV at {s} {d} bits is not served: 8-bit affine (the default) or 16 (BF16)\n", .{ @tagName(kv.scheme), kv.bits });
    return error.Hy4KvWidthUnsupported;
}

pub fn lmHeadForDraft(xfm: Model, x: mlx.mlx_array) !mlx.mlx_array {
    _ = .{ xfm, x };
    return error.DraftHeadUnsupported;
}

pub fn ownsModuleDecodeState(xfm: Model) bool {
    const m = xfm.arch_state.hy4flash.model orelse return true;
    return !m.serves_requests;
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
        return catalog.hasPrefix("model.dfly_layers.0.");
    }

    pub fn disableDrafter(config: *Config) void {
        if (config.hy4flash) |*c| c.dfly.layers = 0;
    }

    fn decodedAtLoad(key: []const u8) ?enum { trellis, scale } {
        const base = for ([_][]const u8{ ".trellis", ".suh", ".svh" }) |suffix| {
            if (std.mem.endsWith(u8, key, suffix)) break key[0 .. key.len - suffix.len];
        } else return null;
        if (!std.mem.endsWith(u8, base, ".self_attn.kv_b_proj")) return null;
        return if (std.mem.endsWith(u8, key, ".trellis")) .trellis else .scale;
    }

    fn entryHeldBytes(entry: *const @import("../checkpoint_catalog.zig").TensorEntry) !u64 {
        if (decodedAtLoad(entry.name)) |part| {
            if (part == .trellis) {
                if (entry.ndim != 3) return error.InvalidSafetensorsHeader;
                const in_dim = 16 * entry.shape[0];
                const out_dim = 16 * entry.shape[1];
                return in_dim * out_dim * 2;
            }
            return 0;
        }
        return entry.nbytes;
    }

    pub fn catalogResidentSplit(
        _: std.mem.Allocator,
        catalog: *const @import("../checkpoint_catalog.zig").CheckpointCatalog,
        config: *const Config,
        streamed: bool,
        want_vision: bool,
        mtp_on: bool,
        _: bool,
    ) !?@import("../model_weights.zig").ResidentSplit {
        const hy4_census = @import("hy4_census.zig");
        const pad_prefix = @import("sushi_exl3").group_layout.pad_prefix;
        const c = &(config.hy4flash orelse return error.InvalidModelConfig);
        const want_dfly = mtp_on and c.dfly.layers > 0;
        var trunk_bytes: u64 = 0;
        var mtp: u64 = 0;
        var vision_bytes: u64 = 0;
        var matched_shards: usize = 0;
        for (catalog.shards, 0..) |shard, si| {
            if (!catalog.uses_index and (!std.mem.startsWith(u8, shard.name, "model") or !std.mem.endsWith(u8, shard.name, ".safetensors")))
                continue;
            matched_shards += 1;
            for (catalog.shardTensors(@intCast(si))) |*entry| {
                const key = entry.name;
                if (std.mem.startsWith(u8, key, pad_prefix)) continue;
                const role = (try hy4_census.roleOf(c, key)).role;
                const dst: ?*u64 = switch (role) {
                    .engram_table => null,
                    .routed_experts => if (!streamed) &trunk_bytes else null,
                    .vision => if (want_vision) &vision_bytes else null,
                    .dfly2 => if (want_dfly) &mtp else null,
                    else => &trunk_bytes,
                };
                if (dst) |d| d.* +|= try entryHeldBytes(entry);
            }
        }
        if (matched_shards == 0) return error.NoWeightFiles;
        return .{ .trunk = trunk_bytes, .mtp = mtp, .vision = vision_bytes };
    }
};

pub const billing_traits: traits.BillingTraits = traits.make(traits.BillingTraits, .{
    .checkpoints_required = prefix.checkpointsRequired,
    .chunk_transient_floor = bill.chunkTransientFloor,
    .cooler_pipeline_scope = coolerPipelineScope,
    .ledger_terms = bill.ledgerTerms,
    .load_ships_head = load.shipsHead,
});

pub const kernel_traits: traits.KernelTraits = .{};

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
