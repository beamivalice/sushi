//! Step-5 (`step5_vl` / `step5`) public arch face (`arch/registry.zig`).
//! Cooler-only (`cooler = .{ .opt_out = null }`), `pair_major`-only STQ + `bf16_split` streaming,
//! D97 Static-Bill-only (`step5_bill.zig`), and native MTP-3 speculative decoding (`step5_drafter.zig`).
const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const admission = @import("../arch/config.zig");
const arch_config = @import("../arch/config.zig");
const registry = @import("../arch/registry.zig");
const traits = @import("../arch/traits.zig");
const config_file = @import("step5_config.zig");
const step5_fixtures = @import("step5_fixtures.zig");
const step5_model = @import("step5_model.zig");
const step5_mtp = @import("step5_mtp.zig");
const step5_plan = @import("step5_plan.zig");
const step5_state = @import("step5_state.zig");
const step5_stq = @import("step5_stq.zig");
const Trunk = trunk.Trunk;

pub const model_types = chat.model_types;
pub const Config = @import("../model.zig").ModelConfig;

pub fn kvBytesPerToken(config: *const Config) ?u64 {
    const c = config.step5 orelse return null;
    return bill.kvBytesPerToken(&c);
}

pub fn cacheLayoutNamespace(config: *const Config) ?[]const u8 {
    _ = config;
    return "step5-state-v1";
}

pub const Model = *Trunk;
pub const State = step5_state.State;
pub const Ctx = step5_state.Ctx;

pub const packs = struct { // slot:packs
    pub const product = "Step-5";
    pub const published: bool = false;
    pub const aliases = [_]@import("../arch/config.zig").Alias{};
};

pub const flags = @import("step5_flags.zig");
pub const drafter = @import("step5_drafter_head.zig");
pub const spec_rounds = @import("step5_drafter.zig");
pub const sched = @import("step5_sched.zig");
pub const chat = @import("step5_chat.zig");
pub const prefix = @import("step5_prefix.zig");
pub const bill = @import("step5_bill.zig");
pub const media = @import("step5_media.zig");
pub const load = @import("step5_load.zig");
pub const step5_config = config_file;
pub const step5_census = @import("step5_census.zig");
pub const kld = @import("step5_kld_capture.zig");
pub const repack: arch_config.Repack = .{ .hidden_key = "hidden_size" };
pub const ubench = @import("ubench.zig");

pub fn streamedResidentSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const Config) !?@import("../model_weights.zig").ResidentSplit {
    return try load.streamedSplit(io, allocator, model_dir, config);
}

/// Every Step-5 load runs on Sushi Cooler: no MLX opt-out arm exists.
pub const cooler: arch_config.Cooler = .{ .opt_out = null };
pub const cooler_contract = @import("step5_contract.zig");

pub const config_types = chat.config_types;
pub const discovery_types = config_types;
/// Step-5 checkpoints declare per-layer `rope_theta` as a JSON array (`step5_config.zig`).
pub const per_layer_rope_theta: bool = true;
pub const samplingDefaults = config_file.samplingDefaults;
pub const pack_layout: arch_config.PackLayout = .{ .prefix = "model", .router_suffix = "moe.gate.weight", .head = .none, .streams_groups = true };

pub const config_facts: arch_config.Facts = .{
    .interleave_chunk = 2048,
    .thinks_by_default = true,
    .streams_experts = true,
    .vision_on_streamed = true,
    .expert_source = .split_bf16_banks,
    .prefill_start_width = 4096,
    .static_chunk_max = config_file.widest_chunk,
    .static_chunk_default = config_file.default_chunk,
    .streams_rate_groups = true,
    .reads_pair_major = true,
    .reads_pack_order = false,
    .skips_mtp_weights_when_off = true,
    .exclusive_decode_of = joinsNoRows,
    .state_beside_kv = true,
    .scores_picked_keys = true,
    .fills_slabs_in_place = true,
    .ssd_first_capable = true,
};

fn joinsNoRows(config: *const @import("../model.zig").ModelConfig) bool {
    return step5_plan.joinedRows(config) <= 1;
}

/// Step-5 MTP-3 stays resident beside streamed experts in both `bf16_split` and STQ (`exl3_k4`) packs.
pub const streamed_mtp_head = struct {
    pub const phrase = "a Step-5 pack that ships MTP";
    pub fn supported(layout: @import("../expert_quant.zig").Layout) bool {
        return layout == .bf16_split or layout == .exl3_k4;
    }
};

/// Whether this load enables MTP-3: MTP was resolved on (`stream_mtp_head`) and the config declares MTP layers.
pub fn drafterOn(config: *const Config) bool {
    const c = config.step5 orelse return false;
    return config.stream_mtp_head and c.num_nextn_predict_layers > 0;
}

pub const OwnConfig = config_file.Config;
pub const serveDefaults = config_file.Config.serveDefaults;

pub fn parseConfig(config: anytype, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    try config_file.parseFamily(config, root, cfg_obj);
    if (root.get("trunk_quant")) |b| config.trunk_quant_rate = (try @import("sushi_exl3").parseQuantBlock(b)).rate;
}

pub fn releaseOwn() !OwnConfig {
    return config_file.parseText(step5_fixtures.config);
}

pub fn init(io: std.Io, allocator: std.mem.Allocator, config: Config, weights: *trunk.Weights, s: mlx.mlx_stream) !Trunk {
    const own = config.step5 orelse return error.Step5ConfigMissing;
    const model_stream = @import("../cooler_side.zig").stream(&config) orelse s;
    var shell = try trunk.Trunk.initHost(allocator, config, model_stream);
    errdefer shell.deinitTrunk();
    const st = &shell.arch_state.step5;
    errdefer st.deinit(allocator);
    errdefer if (shell.expert_stream) |eng| {
        if (st.model) |m| m.experts = null;
        eng.deinit();
        allocator.destroy(eng);
        shell.expert_stream = null;
    };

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

    st.weights = try step5_state.takeWeights(allocator, weights, &own);
    st.loader_weights = weights;

    const quant: step5_stq.Quant = if (config.expert_source_dir) |dir|
        try step5_stq.readQuant(io, allocator, dir)
    else
        .{};

    if (@import("../cooler_side.zig").onEngine(&config)) {
        const kernels = @import("sushi_exl3").kernels;
        if (quant.expert) |dec| try kernels.prepareGemmNax(dec, .tile_major, model_stream);
        if (quant.trunk) |dec| try kernels.prepareGemmNax(dec, .pack, model_stream);
    }

    st.model = try step5_model.Model.initWith(allocator, own, st.weights.?, model_stream, .{
        .experts = shell.expert_stream,
        .dir = config.expert_source_dir,
        .quant = quant,
        .served = true,
    });
    st.model.?.own.kv = try kvWidth(@import("../bills_policy.zig").configuredKvQuantFor(&config), own.head_dim);
    st.model.?.own.reset();
    try st.model.?.setSeats(config.max_concurrent);

    // Load MTP-3 drafter when enabled and present in checkpoint weights (gracefully null on packs without MTP).
    if (drafterOn(&config)) {
        st.drafter = try step5_mtp.Drafter.init(allocator, &own, st.weights.?, quant, model_stream);
        if (st.drafter) |*d| {
            st.model.?.keep_hidden = true;
            st.model.?.mtp_layers = d.num_layers;
        }
    }

    if (shell.expert_stream) |eng| {
        try eng.awaitAsyncResidentLoad();
        try eng.awaitAsyncWarmCache();
        try startExpertPrefetch(eng, st.model.?, config.ssdPrefetchPct());
    }
    if (@import("../cooler_side.zig").onEngine(&config)) mlx.engine.touchSync();
    return shell;
}

const prefetch_lead_rows: u8 = 1;

fn startExpertPrefetch(engine: *@import("../expert_stream.zig").Engine, mdl: *step5_model.Model, pct: u8) !void {
    if (engine.startPrefetchWithProbe("[step5]", pct, prefetch_lead_rows, true)) |probe| {
        try mdl.initPrefetchBias();
        mdl.prefetch_lead_rows = prefetch_lead_rows;
        @import("../expert_stream.zig").Engine.logPrefetchOn("[step5]", pct, probe, prefetch_lead_rows);
    }
}

pub fn deinit(xfm: Model) void {
    xfm.arch_state.step5.deinit(xfm.allocator);
    xfm.deinitTrunk();
}

pub fn resetCache(xfm: Model) !void {
    step5_state.dropVerify(&xfm.arch_state.step5, false);
    if (xfm.arch_state.step5.model) |m| {
        const own: ?step5_model.Model.Lent = if (m.serves_requests and m.bound == null) m.lendOwn() else null;
        defer if (own) |l| l.end();
        m.reset();
    }
    return xfm.resetTrunk();
}

pub fn coolerPipelineScope(config: *const Config) [16]u8 {
    const manifest = @import("../pipeline_manifest.zig");
    const c = config.step5 orelse return @splat('0');
    const exp_rates = config.expert_quant_rates orelse 0;
    const vq_bits: u64 = if (c.vision_config) |v| (if (v.quant) |q| q.bits else 0) else 0;
    const vq_group: u64 = if (c.vision_config) |v| (if (v.quant) |q| q.group else 0) else 0;
    var d: manifest.Digest = .{};
    d.add("model type", config.model_type);
    for ([_]struct { []const u8, u64 }{
        .{ "layers", c.num_hidden_layers },
        .{ "dim", c.hidden_size },
        .{ "vocab", config.vocab_size },
        .{ "heads", c.num_attention_heads },
        .{ "kv groups", c.num_attention_groups },
        .{ "head dim", c.head_dim },
        .{ "window", c.sliding_window },
        .{ "head gate", @intFromBool(c.use_head_wise_attn_gate) },
        .{ "sparse", @intFromBool(c.sparse_config.enabled) },
        .{ "proxy dim", c.sparse_config.proxy_dim },
        .{ "region block", c.sparse_config.region_block_size },
        .{ "sparse topk", c.sparse_config.topk },
        .{ "experts", c.moe_num_experts },
        .{ "top k", c.moe_top_k },
        .{ "moe inter", c.moe_intermediate_size },
        .{ "dense inter", c.intermediate_size },
        .{ "expert layout", @backingInt(config.expert_layout) },
        .{ "tile order", @backingInt(config.expert_tile_order) },
        .{ "streamed", @intFromBool(config.expert_streaming) },
        .{ "expert resident", @intFromBool(config.expert_resident) },
        .{ "drop expert", config.drop_expert },
        .{ "mtp", @intFromBool(drafterOn(config)) },
        .{ "mtp layers", if (drafterOn(config)) @min(c.num_nextn_predict_layers, step5_mtp.max_layers) else 0 },
        .{ "trunk quant rate", if (config.trunk_quant_rate) |r| r.n else 0 },
        .{ "expert quant rate", config.expert_quant_rate.n },
        .{ "expert quant rates lo", @truncate(exp_rates) },
        .{ "expert quant rates hi", @truncate(exp_rates >> 64) },
        .{ "expert quant codebook", @backingInt(config.expert_quant_codebook) },
        .{ "expert quant window", @backingInt(config.expert_quant_window) },
        .{ "expert quant table", if (config.expert_quant_table) |t| @as(u64, t) + 1 else 0 },
        .{ "ssd prefetch", @intFromBool(config.ssdPrefetchPct() > 0) },
        .{ "vision layers", if (c.vision_config) |v| v.layers else 0 },
        .{ "vision width", if (c.vision_config) |v| v.width else 0 },
        .{ "vision mlp inter", if (c.vision_config) |v| v.mlp_inter else 0 },
        .{ "vision quant bits", vq_bits },
        .{ "vision quant group", vq_group },
        .{ "start width", config.prefillStartWidth() },
        .{ "rms norm eps", @as(u32, @bitCast(c.rms_norm_eps)) },
        .{ "router scale", @as(u32, @bitCast(c.moe_router_scaling_factor)) },
    }) |f| d.addInt(f[0], f[1]);
    const n_total: usize = @min(c.num_hidden_layers + c.num_nextn_predict_layers, config_file.max_layers);
    for (0..n_total) |l| {
        d.addInt("layer type", @backingInt(c.layer_types[l]));
        d.addInt("partial rotary", @as(u64, @bitCast(c.partial_rotary_factors[l])));
        d.addInt("swiglu limit", @as(u32, @bitCast(c.swiglu_limits[l])));
        d.addInt("swiglu limit shared", @as(u32, @bitCast(c.swiglu_limits_shared[l])));
    }
    for (0..c.num_hidden_layers) |l| d.addInt("moe layer", @intFromBool(c.isMoeLayer(l)));
    @import("../arch/cooler_pipelines.zig").addRecipeEnv(&d);
    return d.hex();
}

pub fn archWarmMarker(scope: [16]u8, config: *const Config, joined: usize, kv: @import("../kv_quant.zig").KVQuantConfig, rates: []const u64) [16]u8 {
    return archWarmMarkerFor(scope, config, null, joined, kv, rates);
}

pub fn archWarmMarkerFor(
    scope: [16]u8,
    config: *const Config,
    engine: ?*const @import("../expert_stream.zig").Engine,
    joined: usize,
    kv: @import("../kv_quant.zig").KVQuantConfig,
    rates: []const u64,
) [16]u8 {
    const manifest = @import("../pipeline_manifest.zig");
    const c = config.step5;
    const exp_rates = config.expert_quant_rates orelse 0;
    const vq_bits: u64 = if (c) |sc| (if (sc.vision_config) |v| (if (v.quant) |q| q.bits else 0) else 0) else 0;
    const vq_group: u64 = if (c) |sc| (if (sc.vision_config) |v| (if (v.quant) |q| q.group else 0) else 0) else 0;
    var d: manifest.Digest = .{};
    d.add("scope", &scope);
    d.addInt("joined", joined);
    d.addInt("kv scheme", @backingInt(kv.scheme));
    d.addInt("kv bits", kv.bits);
    d.addInt("kv group", kv.group_size);
    d.addInt("mtp", @intFromBool(drafterOn(config)));
    d.addInt("mtp layers", if (c) |sc| (if (drafterOn(config)) @min(sc.num_nextn_predict_layers, step5_mtp.max_layers) else 0) else 0);
    d.addInt("vision", @intFromBool(config.keeps_tower));
    d.addInt("trunk quant rate", if (config.trunk_quant_rate) |r| r.n else 0);
    d.addInt("expert quant rate", config.expert_quant_rate.n);
    d.addInt("expert quant rates lo", @truncate(exp_rates));
    d.addInt("expert quant rates hi", @truncate(exp_rates >> 64));
    d.addInt("expert quant codebook", @backingInt(config.expert_quant_codebook));
    d.addInt("expert quant window", @backingInt(config.expert_quant_window));
    d.addInt("expert quant table", if (config.expert_quant_table) |t| @as(u64, t) + 1 else 0);
    d.addInt("expert resident", @intFromBool(if (engine) |e| e.plan.resident else config.expert_resident));
    d.addInt("drop expert", if (engine) |e| e.geometry.drop_n else config.drop_expert);
    d.addInt("expert cache", config.expert_cache_bytes);
    d.addInt("ssd budget", config.expert_ssd_budget_bytes);
    d.addInt("ssd prefetch", @intFromBool(config.ssdPrefetchPct() > 0));
    d.addInt("vision mlp inter", if (c) |sc| (if (sc.vision_config) |v| v.mlp_inter else 0) else 0);
    d.addInt("vision quant bits", vq_bits);
    d.addInt("vision quant group", vq_group);
    for (rates) |r| d.addInt("trunk bank", r);
    return d.hex();
}

fn trunkRates(m: *const step5_model.Model, out: []u64) []const u64 {
    var n: usize = 0;
    const push = struct {
        fn add(dst: []u64, idx: *usize, lin: @import("step5_forward.zig").Lin) void {
            if (idx.* >= dst.len) return;
            const sh: []const c_int = if (lin.stq) |b| mlx.getShape(b.w) else &.{};
            dst[idx.*] = if (sh.len > 0) @intCast(sh[sh.len - 1]) else 0;
            idx.* += 1;
        }
    }.add;
    push(out, &n, m.lm_head);
    for (m.layers[0..m.config.num_hidden_layers]) |*l| {
        push(out, &n, l.attn.q);
        push(out, &n, l.attn.k);
        push(out, &n, l.attn.v);
        push(out, &n, l.attn.o);
        switch (l.ffn) {
            .dense => |mlp| {
                push(out, &n, mlp.gate);
                push(out, &n, mlp.up);
                push(out, &n, mlp.down);
            },
            .moe => |moe| {
                push(out, &n, moe.share.gate);
                push(out, &n, moe.share.up);
                push(out, &n, moe.share.down);
            },
        }
    }
    return out[0..n];
}

pub fn warmup(xfm: Model) !void {
    const joined = step5_plan.joinedRows(&xfm.config);
    const kv = @import("../bills_policy.zig").configuredKvQuantFor(&xfm.config);
    var rates_buf: [7 * config_file.max_layers + 1]u64 = undefined;
    const rates = if (xfm.arch_state.step5.model) |m| trunkRates(m, &rates_buf) else &.{};
    const marker: ?[16]u8 = if (@import("../arch/cooler_pipelines.zig").settledScope()) |scope|
        archWarmMarkerFor(scope, &xfm.config, xfm.expert_stream, joined, kv, rates)
    else
        null;
    if (marker) |mk| if (mlx.engine.pipeline_registry.takeMarker(&mk)) {
        @import("../log.zig").info("[warm] step5 arch warmup skipped: the manifest holds all arch and joined pipelines\n", .{});
        return;
    };
    if (xfm.arch_state.step5.model) |m| {
        try m.warmKernels();
        try m.warmJoined(joined, kv);
        if (xfm.arch_state.step5.drafter) |*d| {
            try d.warmKernels(m, kv);
            try m.warmJoinedGroups(joined, kv, d);
        }
    }
    try xfm.warmupTrunk();
    if (marker) |mk| mlx.engine.pipeline_registry.recordMarker("step5 arch warm", &mk);
}

pub fn planRecord(xfm: Model, loaded_tower: ?*@import("../arch/media.zig").Tower) !void {
    const m = xfm.arch_state.step5.model orelse return error.Step5ModelMissing;
    if (m.plans != null or m.recorded != null) return;
    const bills_policy = @import("../bills_policy.zig");
    const bills_ledger = @import("../bills_ledger.zig");
    const drafter_ptr: ?*const step5_mtp.Drafter = if (xfm.arch_state.step5.drafter) |*d| d else null;
    const v = m.config.vision_config;
    const tower_ptr: ?*const @import("step5_vision.zig").Tower = if (loaded_tower) |lt|
        (if (std.meta.activeTag(lt.arch) == .step5) &lt.arch.step5.tower else null)
    else
        null;
    const has_tower_weight = tower_ptr != null or (v != null and if (xfm.arch_state.step5.loader_weights) |w| w.get("vision_model.conv1.weight") != null else false);
    if (has_tower_weight != xfm.config.keeps_tower) return error.Step5TowerUnbilled;
    const max_patches: u64 = if (has_tower_weight) media.maxImagePatches(media.preproc(&xfm.config)) else 0;
    const reach: usize = bills_ledger.recordReach(&xfm.config);
    const kv = bills_policy.configuredKvQuantFor(&xfm.config);
    const joined = step5_plan.joinedRows(&xfm.config);
    const masks: @import("step5_sample_plan.zig").Masks = .{ .suppress = xfm.suppress_mask };

    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const env_key: ?[32]u8 = if (cooler_pipelines.activeManifestKey()) |mk|
        step5_plan.envelopeKeyFor(mk, m, reach, drafter_ptr, kv, has_tower_weight, max_patches, joined, masks.suppress != null)
    else
        null;
    if (env_key) |ek| {
        if (cooler_pipelines.loadPlanEnvelope(xfm.allocator, step5_plan.envelope_arch, ek)) |loaded_in| {
            var loaded = loaded_in;
            defer loaded.deinit(xfm.allocator);
            if (try step5_plan.restoreFromEnvelope(m, xfm.allocator, reach, drafter_ptr, kv, joined, masks, &loaded)) |restored| {
                m.recorded = restored;
                return;
            }
        }
    }

    var temp_tower: ?@import("step5_vision.zig").Tower = null;
    defer if (temp_tower) |*t| t.deinit();
    const encode_tower: ?*const @import("step5_vision.zig").Tower = if (tower_ptr) |tp| tp else if (has_tower_weight) blk: {
        temp_tower = try @import("step5_vision.zig").Tower.init(xfm.allocator, v.?, xfm.arch_state.step5.loader_weights.?);
        break :blk &temp_tower.?;
    } else null;
    const encode: ?step5_plan.Encode = if (encode_tower) |t| .{ .tower = t, .max_patches = max_patches } else null;
    const p = try step5_plan.record(m, xfm.allocator, reach, drafter_ptr, kv, encode, joined);
    errdefer p.destroy(xfm.allocator);
    try @import("step5_sample_plan.zig").record(m, p, masks);
    p.envelope_key = env_key;
    p.envelope_dirty = env_key != null;
    m.recorded = p;
}

pub fn planArena(xfm: Model, chunk: u32) !?u64 {
    const m = xfm.arch_state.step5.model orelse return null;
    const p = m.recorded orelse m.plans orelse return null;
    return p.billedArenaBytesWith(try step5_plan.regionAt(m, p, @min(chunk, p.reach)));
}

pub fn planBuild(xfm: Model) !void {
    const m = xfm.arch_state.step5.model orelse return error.Step5ModelMissing;
    if (m.plans != null) return;
    try planRecord(xfm, null);
    const p = m.recorded.?;
    try step5_plan.makeArena(m, p, @min(@import("../prefill_plan.zig").widestPrefillWidth(&xfm.config), p.reach));
    if (p.envelope_dirty) step5_plan.saveEnvelope(p);
    m.recorded = null;
    m.plans = p;
}

/// Output logit dtypes emitted by forward passes, preserving sample-arena sizing contracts during warm.
pub const warm_logits_dtypes: []const mlx.mlx_dtype = &.{.float32};

pub fn warmDryPipelines(xfm: Model, chunk: u32, beside: u32) !bool {
    const m = xfm.arch_state.step5.model orelse return false;
    return step5_plan.makeWarmPipelines(m, xfm.allocator, chunk, beside);
}

pub fn sampleBegin(xfm: Model, mix: @import("../sampler.zig").Mix) !bool {
    const m = xfm.arch_state.step5.model orelse return false;
    return @import("step5_sample_plan.zig").begin(m, mix);
}

pub fn sampleToken(xfm: Model, lazy: mlx.mlx_array) !mlx.mlx_array {
    return @import("step5_sample_plan.zig").token(xfm.arch_state.step5.model.?, lazy);
}

pub fn sampleForced(xfm: Model, id: u32) !?mlx.mlx_array {
    const m = xfm.arch_state.step5.model orelse return null;
    return @import("step5_sample_plan.zig").forced(m, id);
}

pub fn sampleEnd(xfm: Model) !void {
    return @import("step5_sample_plan.zig").end(xfm.arch_state.step5.model.?);
}

pub fn sampleFail(xfm: Model) void {
    @import("step5_sample_plan.zig").fail(xfm.arch_state.step5.model.?);
}

pub fn forwardIds(xfm: Model, ids: []const i32) !?mlx.mlx_array {
    const m = xfm.arch_state.step5.model orelse return null;
    if (m.plans == null) return null;
    return try m.idsInput(ids);
}

pub fn forward(xfm: Model, ctx: *trunk.ForwardCtx, ids: mlx.mlx_array) !mlx.mlx_array {
    const m = xfm.arch_state.step5.model orelse return error.Step5ModelMissing;
    const scope = m.enterForward(step5_state.requestOf(ctx));
    defer scope.endForward();
    const r = m.req();
    if (ctx.cache.step == 0) {
        step5_state.dropVerifyReq(m, r, false);
        r.kv = try kvWidth(ctx.cache.config, m.config.head_dim);
        m.reset();
        m.dropLive();
    }
    if (r.pos != ctx.cache.step) return error.Step5CachePositionMismatch;
    const shape = mlx.getShape(ids);
    if (shape.len != 2 or shape[0] != 1) return error.InvalidStep5Input;
    const n_in: usize = @intCast(shape[1]);
    if (ctx.cache.end_tokens > 0) {
        try m.reserveFor(@max(ctx.cache.end_tokens, r.pos + n_in));
    } else if (m.plans != null and r.needsReserve(r.pos + n_in)) {
        try m.reserveFor(@max(r.reach, r.pos + n_in));
    }
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_astype(&flat, ids, .uint32, xfm.s));
    try mlx.check(mlx.mlx_array_eval(flat));
    const n: usize = @intCast(shape[1]);
    const host = (mlx.mlx_array_data_uint32(flat) orelse return error.InvalidStep5Input)[0..n];
    if (xfm.expert_stream) |engine| engine.beginForward();
    const vision: ?step5_model.Model.VisionRows = if (ctx.vision_embeddings) |ve| .{ .rows = ve, .offset = ctx.vision_splice_offset } else null;
    const spliced = if (vision) |v| m.splicesImage(host, v) else false;
    const want_prime: usize = spec_rounds.primeTailWant(xfm, m, n, ctx.prefill_rest, spliced);
    m.prime_tail_want = want_prime;
    defer m.clearPrimeTail();
    const logits = blk: {
        defer if (xfm.expert_stream) |engine| engine.finishForward(n);
        break :blk try step5_plan.run(m, host, vision, if (ctx.skip_lm_head) .hidden_last else .last);
    };
    ctx.cache.step = r.pos;
    if (spliced) ctx.vision_splice_offset += std.mem.count(u32, host, &.{m.config.image_token_id});
    if (want_prime > 0) {
        errdefer _ = mlx.mlx_array_free(logits);
        try spec_rounds.primeAfterForward(xfm, m, r, host, want_prime);
    }
    if (ctx.skip_lm_head) return logits;
    defer _ = mlx.mlx_array_free(logits);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, logits, &[_]c_int{ 1, 1, mlx.getShape(logits)[1] }, 3, xfm.s));
    return out;
}

fn kvWidth(kv: @import("../kv_quant.zig").KVQuantConfig, head_dim: u32) !@import("../kv_quant.zig").KVQuantConfig {
    if (!flags.storesKv(kv)) {
        @import("../log.zig").err("step5_vl: KV at {s} {d} bits is not served: BF16, kv8, kv6, or kv4 affine\n", .{ @tagName(kv.scheme), kv.bits });
        return error.Step5KvWidthUnsupported;
    }
    if (kv.isQuant() and head_dim % 64 != 0) {
        @import("../log.zig").err("step5_vl: quantized KV requires head_dim divisible by 64, got {d}\n", .{head_dim});
        return error.Step5KvWidthUnsupported;
    }
    return kv;
}

pub fn lmHeadForDraft(xfm: Model, x: mlx.mlx_array) !mlx.mlx_array {
    _ = .{ xfm, x };
    return error.DraftHeadUnsupported;
}

pub fn ownsModuleDecodeState(xfm: Model) bool {
    const m = xfm.arch_state.step5.model orelse return true;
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
    return .{
        .prefetch = true,
        .stq_experts = config.expert_layout == .exl3_k4,
        .tile_major = config.expert_layout == .exl3_k4,
        .cache_bias = true,
    };
}

test "a model stamped as step5 is dispatched to step5" {
    const tag = registry.ofModelType(model_types[0]) orelse return;
    var xfm: Trunk = undefined;
    xfm.arch = tag;
    try std.testing.expectEqual(tag, std.meta.activeTag(registry.handleOf(&xfm)));
}

pub const memory_bill = struct {
    pub const envelope_arch: []const u8 = step5_plan.envelope_arch;

    pub fn hasMtpTensorsForConfig(config: *const Config, catalog: *const @import("../checkpoint_catalog.zig").CheckpointCatalog) bool {
        const c = config.step5 orelse return false;
        if (c.num_nextn_predict_layers == 0) return false;
        var pfx_buf: [64]u8 = undefined;
        const pfx = std.fmt.bufPrint(&pfx_buf, "model.layers.{d}.", .{c.num_hidden_layers}) catch return false;
        return catalog.hasPrefix(pfx);
    }

    pub fn disableDrafter(config: *Config) void {
        if (config.step5) |*c| c.num_nextn_predict_layers = 0;
    }

    /// Net resident bytes held after `Model.initWith` transforms `entry` (F32 `sparse_indexer_w` is cached as BF16).
    /// Kept MLX-free here so `test-host` (`memory_bill`) and `step5_load.zig` share one source of truth without
    /// pulling MLX/forward modules into host builds.
    pub fn entryHeldBytes(entry: *const @import("../checkpoint_catalog.zig").TensorEntry) u64 {
        if (entry.dtype == .float32 and std.mem.endsWith(u8, entry.name, ".self_attn.sparse_indexer_w.weight")) {
            return entry.nbytes / 2;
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
        const pad_prefix = @import("sushi_exl3").group_layout.pad_prefix;
        const c = &(config.step5 orelse return error.InvalidModelConfig);
        const want_mtp = mtp_on and c.num_nextn_predict_layers > 0;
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
                const role = (try step5_census.roleOf(c, key)).role;
                const dst: ?*u64 = switch (role) {
                    .ssmax_unused => null,
                    .routed_expert => if (!streamed) &trunk_bytes else null,
                    .vision, .projector => if (want_vision) &vision_bytes else null,
                    .mtp => if (want_mtp) &mtp else null,
                    else => &trunk_bytes,
                };
                if (dst) |d| d.* +|= entryHeldBytes(entry);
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
    .disk_token_bytes = bill.diskTokenBytes,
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
        .uses_drafter_rounds = drafter.uses_drafter_rounds,
        .head_of = drafter.headOf,
        .drafter_diag = drafter.drafterDiag,
        .stage_block = drafter.stageBlock,
    },
);

pub const spec_round_traits: traits.SpecRoundTraits = traits.make(traits.SpecRoundTraits, .{
    .next_drafter_round = spec_rounds.nextDrafterRound,
    .drafter_resume_after_forced = spec_rounds.drafterResumeAfterForced,
});

test "step5 arch: planRecord refuses keeps_tower without vision weights and avoids Step5TowerUnbilled once degraded" {
    const own = try releaseOwn();
    var w = @import("../model_weights.zig").Weights.init(std.testing.allocator);
    defer w.deinit();
    var m: step5_model.Model = undefined;
    m.config = own;
    m.plans = null;
    m.recorded = null;

    var xfm: Trunk = undefined;
    xfm.config = .{ .model_type = "step5_vl", .step5 = own, .has_vision = true, .keeps_tower = true };
    xfm.arch_state = .{};
    xfm.arch_state.step5.model = &m;
    xfm.arch_state.step5.loader_weights = &w;

    try std.testing.expectError(error.Step5TowerUnbilled, planRecord(&xfm, null));

    const kv = @import("../kv_quant.zig").KVQuantConfig.engine_default;
    const before_mark = archWarmMarker(@splat('0'), &xfm.config, 1, kv, &.{});
    var load_cfg = xfm.config;
    @import("../model_load/settings.zig").clearMissingVisionTower(&load_cfg, &xfm.config);
    try std.testing.expect(!load_cfg.keeps_tower);
    try std.testing.expect(!xfm.config.keeps_tower);
    try std.testing.expect(!std.mem.eql(u8, &before_mark, &archWarmMarker(@splat('0'), &xfm.config, 1, kv, &.{})));
}

test "step5 arch: coolerPipelineScope hashes per-layer limits, rotary, eps, layer_types, moe_layers, and router scale" {
    const base_own = try releaseOwn();
    const base_cfg: Config = .{ .model_type = "step5_vl", .step5 = base_own };
    const base_scope = coolerPipelineScope(&base_cfg);

    // Every per-layer / numerics constant that specializes Metal kernels must perturb coolerPipelineScope.
    {
        var own = base_own;
        own.swiglu_limits[3] = 8.0;
        var cfg = base_cfg;
        cfg.step5 = own;
        try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&cfg)));
    }
    {
        var own = base_own;
        own.swiglu_limits_shared[3] = 8.0;
        var cfg = base_cfg;
        cfg.step5 = own;
        try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&cfg)));
    }
    {
        var own = base_own;
        own.partial_rotary_factors[3] = 0.5;
        var cfg = base_cfg;
        cfg.step5 = own;
        try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&cfg)));
    }
    {
        var own = base_own;
        own.rms_norm_eps = 1e-6;
        var cfg = base_cfg;
        cfg.step5 = own;
        try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&cfg)));
    }
    {
        var own = base_own;
        own.layer_types[0] = .full;
        var cfg = base_cfg;
        cfg.step5 = own;
        try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&cfg)));
    }
    {
        var own = base_own;
        own.moe_layers[2] = true;
        var cfg = base_cfg;
        cfg.step5 = own;
        try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&cfg)));
    }
    {
        var own = base_own;
        own.moe_router_scaling_factor = 2.5;
        var cfg = base_cfg;
        cfg.step5 = own;
        try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&cfg)));
    }
}

test "step5 arch: archWarmMarkerFor distinguishes engine plan.resident, expert_cache_bytes, and expert_ssd_budget_bytes" {
    const own = try releaseOwn();
    const base_cfg: Config = .{
        .model_type = "step5_vl",
        .step5 = own,
        .expert_resident = false,
        .expert_cache_bytes = 16 << 30,
        .expert_ssd_budget_bytes = 64 << 30,
    };
    const kv = @import("../kv_quant.zig").KVQuantConfig.engine_default;
    const scope = coolerPipelineScope(&base_cfg);
    const base_mark = archWarmMarkerFor(scope, &base_cfg, null, 4, kv, &.{ 80, 96 });

    // Changing expert_cache_bytes or expert_ssd_budget_bytes changes the warm marker.
    var cache_cfg = base_cfg;
    cache_cfg.expert_cache_bytes = 32 << 30;
    try std.testing.expect(!std.mem.eql(u8, &base_mark, &archWarmMarkerFor(scope, &cache_cfg, null, 4, kv, &.{ 80, 96 })));

    var ssd_cfg = base_cfg;
    ssd_cfg.expert_ssd_budget_bytes = 128 << 30;
    try std.testing.expect(!std.mem.eql(u8, &base_mark, &archWarmMarkerFor(scope, &ssd_cfg, null, 4, kv, &.{ 80, 96 })));

    // Engine's resolved `plan.resident` overrides `config.expert_resident` when present.
    var eng: @import("../expert_stream.zig").Engine = undefined;
    eng.plan = .{
        .expert_bytes = 0,
        .slots_per_layer = 352,
        .resident = true,
        .cache_bytes = 0,
        .workspace_bytes = 0,
        .bounce_bytes = 0,
        .layer_bytes = 0,
        .prefill_peak_bytes = 0,
    };
    eng.geometry = .{ .layers = 92, .experts = 352, .hidden = 4096, .intermediate = 1536, .drop_n = 0 };
    const eng_res_mark = archWarmMarkerFor(scope, &base_cfg, &eng, 4, kv, &.{ 80, 96 });
    try std.testing.expect(!std.mem.eql(u8, &base_mark, &eng_res_mark));

    eng.plan.resident = false;
    const eng_str_mark = archWarmMarkerFor(scope, &base_cfg, &eng, 4, kv, &.{ 80, 96 });
    try std.testing.expectEqualSlices(u8, &base_mark, &eng_str_mark);
}

test "step5 arch: kvWidth refuses quantized KV when head_dim is not divisible by 64 and fills_slabs_in_place is set" {
    const kv_mod = @import("../kv_quant.zig");
    try std.testing.expect(config_facts.fills_slabs_in_place);
    _ = try kvWidth(.dense, 96);
    _ = try kvWidth(kv_mod.KVQuantConfig.affine(8), 192);
    _ = try kvWidth(kv_mod.KVQuantConfig.affine(6), 192);
    _ = try kvWidth(kv_mod.KVQuantConfig.affine(4), 192);
    try std.testing.expectError(error.Step5KvWidthUnsupported, kvWidth(kv_mod.KVQuantConfig.affine(8), 96));
    try std.testing.expectError(error.Step5KvWidthUnsupported, kvWidth(kv_mod.KVQuantConfig.affine(4), 32));
}
