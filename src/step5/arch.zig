//! Step-5 (`step5_vl` / `step5`) public arch face (`arch/vtable.zig`).
//! Cooler-only (`cooler = .{ .opt_out = null }`), `pair_major`-only STQ + `bf16_split` streaming,
//! D97 Static-Bill-only (`step5_bill.zig`), and native MTP-3 speculative decoding (`step5_drafter.zig`).
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const arch_host = @import("../arch/host.zig");
const admission = @import("../arch/config.zig");
const arch_config = @import("../arch/config.zig");
const arch_meta = @import("../arch/meta.zig");
const arch_handle = @import("../arch/handle.zig");
const traits = @import("../arch/traits.zig");
const config_file = @import("step5_config.zig");
const step5_fixtures = @import("step5_fixtures.zig");
const types = @import("step5_types.zig");
const fwd_call = @import("step5_forward_call.zig");
const step5_plan = @import("step5_plan.zig");
const step5_state = @import("step5_state.zig");
const expectError = @import("../test_expect.zig").expectError;
const Trunk = trunk.Trunk;

pub const model_types = arch_meta.archs.step5.model_types;
pub const Config = @import("../model.zig").ModelConfig;

pub fn kvBytesPerToken(config: *const Config) ?u64 {
    const c = config_file.ofPtr(config) orelse return null;
    return bill.kvBytesPerToken(c);
}

pub fn cacheLayoutNamespace(config: *const Config) ?[]const u8 {
    return if (config.kv_offload_active) "step5-state-v1-kvoff1" else "step5-state-v1";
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
pub const prefix = @import("step5_prefix.zig");
pub const bill = @import("step5_bill.zig");
pub const kv_offload = bill.kv_offload;
pub const media = @import("step5_media.zig");
pub const load = @import("step5_load.zig");
pub const step5_config = config_file;
pub const step5_census = @import("step5_census.zig");
pub const kld = @import("step5_kld_capture.zig");
pub const repack: arch_config.Repack = .{ .hidden_key = "hidden_size" };

pub fn streamedResidentSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const Config) !?@import("../model_weights.zig").ResidentSplit {
    return try load.streamedSplit(io, allocator, model_dir, config);
}

/// Every Step-5 load runs on Sushi Cooler: no MLX opt-out arm exists.
pub const cooler_contract = @import("step5_contract.zig");

pub const config_types = arch_meta.archs.step5.config_types;
pub const discovery_types = config_types;
/// Step-5 checkpoints declare per-layer `rope_theta` as a JSON array (`step5_config.zig`).
pub const per_layer_rope_theta: bool = true;
pub fn samplingDefaults(config: *Config) void {
    config_file.samplingDefaults(config);
}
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

/// Step-5 MTP-3 stays resident beside streamed experts in both `bf16_split` and STQ (`trellis_k4`) packs.
pub const streamed_mtp_head = struct {
    pub const phrase = "a Step-5 pack that ships MTP";
    pub fn supported(layout: @import("../expert_quant.zig").Layout) bool {
        return layout == .bf16_split or layout == .trellis_k4;
    }
};

/// Whether this load enables MTP-3: MTP was resolved on (`stream_mtp_head`) and the config declares MTP layers.
pub fn drafterOn(config: *const Config) bool {
    const c = config_file.ofPtr(config) orelse return false;
    return config.stream_mtp_head and c.num_nextn_predict_layers > 0;
}

pub const OwnConfig = config_file.Config;
pub const serveDefaults = config_file.Config.serveDefaults;

pub fn parseConfig(config: anytype, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    try config_file.parseFamily(config, root, cfg_obj);
    if (root.get("trunk_quant")) |b| config.trunk_quant_rate = (try @import("sushi_trellis").parseQuantBlock(b)).rate;
}

pub fn releaseOwn() !OwnConfig {
    return config_file.parseText(step5_fixtures.config);
}

pub fn init(io: std.Io, allocator: std.mem.Allocator, config: Config, weights: *trunk.Weights, _: api.Stream) !Trunk {
    const own = config_file.of(&config) orelse return error.Step5ConfigMissing;
    const model_stream = api.stream();
    var shell = try arch_host.initHost(allocator, config, model_stream);
    errdefer arch_host.deinitHost(&shell);
    const st = step5_state.of(&shell);
    errdefer st.deinit(allocator);
    errdefer {
        if (st.model) |m| m.experts = null;
        arch_host.destroyExpertEngine(allocator, &shell.expert_stream);
    }

    shell.expert_stream = try arch_host.startStreamedExperts(allocator, &config, model_stream, prefetch_lead_rows);
    st.weights = try step5_state.takeWeights(allocator, weights, &own);
    st.loader_weights = weights;

    const quant: types.Quant = if (config.expert_source_dir) |dir|
        try fwd_call.stqReadQuant(io, allocator, dir)
    else
        .{};

    try arch_host.prepareStqNax(&config, quant.expert, .tile_major, quant.trunk, model_stream);

    st.model = try types.Model.initWith(allocator, own, st.weights.?, model_stream, .{
        .experts = shell.expert_stream,
        .dir = config.expert_source_dir,
        .quant = quant,
        .served = true,
    });
    st.model.?.own.kv = try kvWidth(@import("../billing/policy.zig").configuredKvQuantFor(&config), own.head_dim);
    st.model.?.own.reset();
    try st.model.?.setSeats(config.max_concurrent);

    // Initialize Step-5 SSD KV-offload runtime when the load plan activated offload.
    if (config.kv_offload_active) {
        const kv_bits: u8 = if (st.model.?.own.kv.isQuant()) st.model.?.own.kv.bits else 16;
        const geom = bill.pageGeometryFor(&own, kv_bits);
        if (geom.offloaded_layers > 0 and geom.page_bytes > 0) {
            const n_slabs_u64 = config.kv_offload_slab_bytes / geom.page_bytes;
            if (n_slabs_u64 > 0 and n_slabs_u64 <= std.math.maxInt(u32)) {
                var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
                const dir = resolveOffloadDir(io, &dir_buf);
                @import("../io_util.zig").makeDirPath(io, dir) catch {};
                const admitted_c = bill.offloadAdmittedConcurrency(&own, kv_bits, config.kv_offload_slab_bytes, @max(config.max_concurrent, 1), 4);
                if (admitted_c < @max(config.max_concurrent, 1) or admitted_c > types.max_slots_cap) return error.KvOffloadSlabTooSmall;
                const max_slots: u8 = @intCast(admitted_c);
                const max_ctx: u64 = @max(config.contextCap(), config.max_position_embeddings);
                const max_pages: u32 = @intCast((max_ctx + geom.page_tokens - 1) / geom.page_tokens + 64);
                const rt = fwd_call.offloadCreate(allocator, .{
                    .cfg = own,
                    .kv_cfg = st.model.?.own.kv,
                    .geometry = geom,
                    .n_slabs = @intCast(n_slabs_u64),
                    .max_slots = max_slots,
                    .max_pages = max_pages,
                    .dir = dir,
                }) catch |err| return @import("../disk_placement_client.zig").kvOffloadInitError(dir, err);
                fwd_call.offloadRegisterForModel(st.model.?, rt) catch |err| {
                    fwd_call.offloadDestroy(rt);
                    return err;
                };
                try fwd_call.offloadAttachModelRequests(st.model.?, rt);
            } else return error.KvOffloadSlabTooSmall;
        }
    }

    // Load MTP-3 drafter when enabled and present in checkpoint weights (gracefully null on packs without MTP).
    if (drafterOn(&config)) {
        st.drafter = try types.Drafter.init(allocator, &own, st.weights.?, quant, model_stream);
        if (st.drafter) |*d| {
            st.model.?.keep_hidden = true;
            st.model.?.mtp_layers = d.num_layers;
        }
    }

    if (shell.expert_stream) |eng| {
        try arch_host.awaitStreamedExperts(eng);
        try arch_host.startExpertPrefetch("[step5]", eng, st.model.?, config.ssdPrefetchPct(), config.ssdPrefetchAuto(), prefetch_lead_rows);
    }
    arch_host.finishCoolerBoot(&config);
    return shell;
}

const prefetch_lead_rows: u8 = 1;

const HostSpec = struct {
    pub const arch_field = "step5";
    pub const Model = types.Model;
    pub const plan_mod = step5_plan;
    pub const sample_plan = @import("step5_sample_plan.zig");
    pub const state_mod = step5_state;
    pub const ModelMissingErr = error.Step5ModelMissing;
    pub const CachePositionMismatchErr = error.Step5CachePositionMismatch;
    pub const InvalidInputErr = error.InvalidStep5Input;
    pub const reserveWhenPlanned = true;

    pub fn saveEnvelope(_: *types.Model, p: *step5_plan.Plans) void {
        step5_plan.saveEnvelope(p);
    }

    pub fn resetColdRequest(m: *types.Model, r: *types.Request, kv: @import("../kv_quant.zig").KVQuantConfig) !void {
        r.kv = try kvWidth(kv, m.config.head_dim);
        m.reset();
        m.dropLive();
        try fwd_call.offloadResetRequest(m, r);
    }

    pub fn imageTokenId(m: *const types.Model) u32 {
        return m.config.image_token_id;
    }

    pub fn beforeRunPrime(xfm: *const Trunk, m: *types.Model, n: usize, prefill_rest: usize, spliced: bool) usize {
        const want = spec_rounds.primeTailWant(xfm, m, n, prefill_rest, spliced);
        m.prime_tail_want = want;
        return want;
    }

    pub fn clearPrime(m: *types.Model) void {
        m.clearPrimeTail();
    }

    pub fn afterRunPrime(xfm: *Trunk, m: *types.Model, r: *types.Request, host: []const u32, want: usize) !void {
        try spec_rounds.primeAfterForward(xfm, m, r, host, want);
    }
};

fn planHost() type {
    return @import("../arch/cooler_kit.zig").PlanHost(HostSpec);
}

pub fn deinit(xfm: Model) void {
    planHost().deinit(xfm);
}

fn resolveOffloadDir(io: std.Io, buf: *[std.fs.max_path_bytes]u8) []const u8 {
    var override_buf: [std.fs.max_path_bytes]u8 = undefined;
    return @import("../disk_placement_client.zig").kvOffloadDir(@import("../runtime_state.zig").activeKvOffloadDir(io, &override_buf), buf);
}

/// Attaches every sparse layer of `req` to `rt` under `req_slot`, starting the slot if inactive.
pub fn attachRequestOffload(req: *types.Request, rt: anytype, req_slot: u8) !void {
    try fwd_call.offloadAttachRequest(req, @ptrCast(rt), req_slot);
}

pub const resetColdRequest = HostSpec.resetColdRequest;

pub fn resetCache(xfm: Model) !void {
    const model = step5_state.ofConst(xfm).model;
    const seat = if (model) |m| if (m.bound) |r| r.seat else null else null;
    try planHost().resetCache(xfm);
    const m = model orelse return;
    try fwd_call.offloadResetCacheSeat(m, seat);
}

pub fn coolerPipelineScope(config: *const Config) [16]u8 {
    const manifest = @import("../pipeline_manifest.zig");
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const c = config_file.ofPtr(config) orelse return @splat('0');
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
        .{ "mtp", @intFromBool(drafterOn(config)) },
        .{ "mtp layers", if (drafterOn(config)) @min(c.num_nextn_predict_layers, types.mtp_max_layers) else 0 },
        .{ "ssd prefetch", @intFromBool(config.ssdPrefetchOn()) },
        .{ "kv offload", @intFromBool(config.kv_offload_active) },
        .{ "vision layers", if (c.vision_config) |v| v.layers else 0 },
        .{ "vision width", if (c.vision_config) |v| v.width else 0 },
        .{ "vision mlp inter", if (c.vision_config) |v| v.mlp_inter else 0 },
        .{ "vision quant bits", vq_bits },
        .{ "vision quant group", vq_group },
        .{ "rms norm eps", @as(u32, @bitCast(c.rms_norm_eps)) },
        .{ "router scale", @as(u32, @bitCast(c.moe_router_scaling_factor)) },
    }) |f| d.addInt(f[0], f[1]);
    cooler_pipelines.addQuantConfigDigest(&d, config);
    const n_total: usize = @min(c.num_hidden_layers + c.num_nextn_predict_layers, config_file.max_layers);
    for (0..n_total) |l| {
        d.addInt("layer type", @backingInt(c.layer_types[l]));
        d.addInt("partial rotary", @as(u64, @bitCast(c.partial_rotary_factors[l])));
        d.addInt("swiglu limit", @as(u32, @bitCast(c.swiglu_limits[l])));
        d.addInt("swiglu limit shared", @as(u32, @bitCast(c.swiglu_limits_shared[l])));
    }
    for (0..c.num_hidden_layers) |l| d.addInt("moe layer", @intFromBool(c.isMoeLayer(l)));
    cooler_pipelines.addRecipeEnv(&d);
    return d.hex();
}

pub fn archWarmMarker(scope: [16]u8, config: *const Config, joined: usize, kv: @import("../kv_quant.zig").KVQuantConfig, rates: []const u64) [16]u8 {
    return archWarmMarkerFor(scope, config, null, joined, kv, rates);
}

pub fn archWarmMarkerFor(
    scope: [16]u8,
    config: *const Config,
    engine: ?*const @import("../expert_stream_types.zig").Engine,
    joined: usize,
    kv: @import("../kv_quant.zig").KVQuantConfig,
    rates: []const u64,
) [16]u8 {
    const manifest = @import("../pipeline_manifest.zig");
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const c = config_file.ofPtr(config);
    const vq_bits: u64 = if (c) |sc| (if (sc.vision_config) |v| (if (v.quant) |q| q.bits else 0) else 0) else 0;
    const vq_group: u64 = if (c) |sc| (if (sc.vision_config) |v| (if (v.quant) |q| q.group else 0) else 0) else 0;
    var d: manifest.Digest = .{};
    cooler_pipelines.addCommonWarmScope(&d, "scope", scope, joined, kv, engine, config);
    d.addInt("mtp", @intFromBool(drafterOn(config)));
    d.addInt("mtp layers", if (c) |sc| (if (drafterOn(config)) @min(sc.num_nextn_predict_layers, types.mtp_max_layers) else 0) else 0);
    cooler_pipelines.addQuantConfigDigest(&d, config);
    d.addInt("expert cache", config.expert_cache_bytes);
    d.addInt("ssd budget", config.expert_ssd_budget_bytes);
    d.addInt("ssd prefetch", @intFromBool(config.ssdPrefetchOn()));
    d.addInt("vision mlp inter", if (c) |sc| (if (sc.vision_config) |v| v.mlp_inter else 0) else 0);
    d.addInt("vision quant bits", vq_bits);
    d.addInt("vision quant group", vq_group);
    for (rates) |r| d.addInt("trunk bank", r);
    return d.hex();
}

fn trunkRates(m: *const types.Model, out: []u64) []const u64 {
    var n: usize = 0;
    const push = struct {
        fn add(dst: []u64, idx: *usize, lin: types.Lin) void {
            if (idx.* >= dst.len) return;
            const sh: []const c_int = if (lin.stq) |b| api.getShape(b.w) else &.{};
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
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const joined = step5_plan.joinedRows(&xfm.config);
    const kv = @import("../billing/policy.zig").configuredKvQuantFor(&xfm.config);
    var rates_buf: [7 * config_file.max_layers + 1]u64 = undefined;
    const st = step5_state.ofConst(xfm);
    const rates = if (st.model) |m| trunkRates(m, &rates_buf) else &.{};
    const marker: ?[16]u8 = if (cooler_pipelines.settledScope()) |scope|
        archWarmMarkerFor(scope, &xfm.config, xfm.expert_stream, joined, kv, rates)
    else
        null;
    if (cooler_pipelines.takeWarmMarker(marker, "[warm] step5 arch warmup skipped: the manifest holds all arch and joined pipelines\n")) return;
    if (st.model) |m| {
        const mtp_drafter: ?*const types.Drafter = if (st.drafter) |*d| d else null;
        try m.warmAll(joined, kv, mtp_drafter);
    }
    try arch_host.warmupHost(xfm);
    cooler_pipelines.recordWarmMarker("step5 arch warm", marker);
}

pub fn planRecord(xfm: Model, loaded_tower: ?*@import("../arch/media.zig").Tower) !void {
    const st = step5_state.ofConst(xfm);
    const m = st.model orelse return error.Step5ModelMissing;
    if (m.plans != null or m.recorded != null) return;
    const bills_policy = @import("../billing/policy.zig");
    const bills_ledger = @import("../billing/ledger_plan.zig");
    const drafter_ptr: ?*const types.Drafter = if (st.drafter) |*d| d else null;
    const v = m.config.vision_config;
    const tower_ptr: ?*const types.Tower = if (loaded_tower) |lt|
        (if (lt.as(.step5, media.Tower)) |t| &t.tower else null)
    else
        null;
    const has_tower_weight = tower_ptr != null or (v != null and if (st.loader_weights) |w| w.get("vision_model.conv1.weight") != null else false);
    if (has_tower_weight != xfm.config.keeps_tower) return error.Step5TowerUnbilled;
    const max_patches: u64 = if (has_tower_weight) media.maxImagePatches(media.preproc(&xfm.config)) else 0;
    const reach: usize = bills_ledger.recordReach(&xfm.config);
    const kv = bills_policy.configuredKvQuantFor(&xfm.config);
    const joined = step5_plan.joinedRows(&xfm.config);
    const masks: @import("step5_sample_plan.zig").Masks = .{ .suppress = xfm.suppress_mask };

    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const off_info = fwd_call.offloadEnvelopeInfo(m);
    const offload_env: cooler_pipelines.EnvelopeKvOffload = if (off_info.active)
        cooler_pipelines.EnvelopeKvOffload.on(@intCast(off_info.page_bytes), @backingInt(kv_offload.policy), off_info.n_slabs)
    else if (xfm.config.kv_offload_active and xfm.config.kv_offload_slab_bytes > 0) blk: {
        const kv_bits: u8 = if (kv.isQuant()) kv.bits else 16;
        const g = bill.pageGeometryFor(&m.config, kv_bits);
        break :blk if (g.offloaded_layers > 0 and g.page_bytes > 0)
            cooler_pipelines.EnvelopeKvOffload.on(g.page_bytes, @backingInt(kv_offload.policy), @intCast(xfm.config.kv_offload_slab_bytes / g.page_bytes))
        else
            .off;
    } else .off;
    const env_key: ?[32]u8 = if (cooler_pipelines.activeManifestKey()) |mk|
        step5_plan.envelopeKeyForOffload(mk, m, reach, drafter_ptr, kv, has_tower_weight, max_patches, joined, masks.suppress != null, offload_env)
    else
        null;
    if (cooler_pipelines.loadCachedPlanEnvelope(xfm.allocator, step5_plan.envelope_arch, env_key)) |loaded_in| {
        var loaded = loaded_in;
        defer loaded.deinit(xfm.allocator);
        if (try step5_plan.restoreFromEnvelope(m, xfm.allocator, reach, drafter_ptr, kv, joined, masks, &loaded)) |restored| {
            m.recorded = restored;
            return;
        }
    }

    var temp_tower: ?types.Tower = null;
    defer if (temp_tower) |*t| t.deinit();
    const encode_tower: ?*const types.Tower = if (tower_ptr) |tp| tp else if (has_tower_weight) blk: {
        temp_tower = try types.Tower.init(xfm.allocator, v.?, st.loader_weights.?);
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
    return planHost().planArena(xfm, chunk);
}

pub fn planBuild(xfm: Model) !void {
    return planHost().planBuild(xfm, planRecord);
}

/// Output logit dtypes emitted by forward passes, preserving sample-arena sizing contracts during warm.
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

fn kvWidth(kv: @import("../kv_quant.zig").KVQuantConfig, head_dim: u32) !@import("../kv_quant.zig").KVQuantConfig {
    if (!flags.storesKv(kv)) {
        @import("../log.zig").err("step5_vl: KV at {s} {d} bits is not served: BF16, kv8 (sym_i8 gs16 or affine gs64), kv6, or kv4\n", .{ @tagName(kv.scheme), kv.bits });
        return error.Step5KvWidthUnsupported;
    }
    if (kv.isQuant() and head_dim % kv.group_size != 0) {
        @import("../log.zig").err("step5_vl: quantized KV requires head_dim divisible by {d}, got {d}\n", .{ kv.group_size, head_dim });
        return error.Step5KvWidthUnsupported;
    }
    return kv;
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
    return .{
        .prefetch = true,
        .stq_experts = config.expert_layout == .trellis_k4,
        .tile_major = config.expert_layout == .trellis_k4,
        .cache_bias = true,
    };
}

test "a model stamped as step5 is dispatched to step5" {
    const tag = arch_meta.ofModelType(model_types[0]) orelse return;
    var xfm: Trunk = undefined;
    xfm.arch = tag;
    try std.testing.expectEqual(tag, arch_handle.handleOf(&xfm).tag);
}

pub const memory_bill = struct {
    pub const envelope_arch: []const u8 = step5_plan.envelope_arch;

    pub fn hasMtpTensorsForConfig(config: *const Config, catalog: *const @import("../checkpoint_catalog.zig").CheckpointCatalog) bool {
        const c = config_file.ofPtr(config) orelse return false;
        if (c.num_nextn_predict_layers == 0) return false;
        var pfx_buf: [64]u8 = undefined;
        const pfx = std.fmt.bufPrint(&pfx_buf, "model.layers.{d}.", .{c.num_hidden_layers}) catch return false;
        return catalog.hasPrefix(pfx);
    }

    pub fn disableDrafter(config: *Config) void {
        if (config_file.ofMut(config)) |c| c.num_nextn_predict_layers = 0;
    }

    pub const entryHeldBytes = load.entryHeldBytes;
    pub const catalogResidentSplit = load.catalogResidentSplit;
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

pub fn reconfigSeats(xfm: Model, n: u32) bool {
    const m = step5_state.ofConst(xfm).model orelse return true;
    if (fwd_call.offloadRuntimeForModel(m)) |rt| {
        if (!fwd_call.offloadCanAccommodateConcurrency(rt, n)) return false;
        m.setSeats(n) catch return false;
        fwd_call.offloadAttachModelRequests(m, rt) catch return false;
        return true;
    }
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
    .load_ubench_mark = load.ubenchMark,
    .load_ubench_rollback = load.ubenchRollback,
    .load_ubench_drop_mark = load.ubenchDropMark,
    .reconfig_seats = reconfigSeats,
    .prefetch_lead_rows = prefetch_lead_rows,
});

pub const PrefixTypes = traits.PrefixTraits(prefix.State, prefix.CacheState);
pub const host_prefix_traits: PrefixTypes = traits.make(
    PrefixTypes,
    .{
        .checkpoint_max = prefix.checkpointMax,
        .disk_checkpoint_cap = prefix.disk_checkpoint_cap,
        .disk_layout_key = prefix.diskLayoutKey,
    },
);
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
pub const host_spec_traits: SpecTypes = traits.make(
    SpecTypes,
    .{
        .kinds = &drafter.kinds,
        .head_kind = drafter.head_kind,
        .uses_drafter_rounds = drafter.uses_drafter_rounds,
        .solo_cost_priors = drafter.soloCostPriors,
    },
);
pub const spec_traits: SpecTypes = traits.make(
    SpecTypes,
    .{
        .kinds = &drafter.kinds,
        .head_kind = drafter.head_kind,
        .uses_drafter_rounds = drafter.uses_drafter_rounds,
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

test "step5 arch: planRecord refuses keeps_tower without vision weights and avoids Step5TowerUnbilled once degraded" {
    const own = try releaseOwn();
    var w = @import("../model_weights.zig").Weights.init(std.testing.allocator);
    defer w.deinit();
    var m: types.Model = undefined;
    m.config = own;
    m.plans = null;
    m.recorded = null;

    var xfm: Trunk = undefined;
    xfm.config = (Config{ .model_type = "step5_vl", .has_vision = true, .keeps_tower = true }).withOwnConfig(own);
    xfm.arch_state = .{};
    const st = step5_state.of(&xfm);
    st.model = &m;
    st.loader_weights = &w;

    try expectError(error.Step5TowerUnbilled, planRecord(&xfm, null));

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
    const base_cfg = (Config{ .model_type = "step5_vl" }).withOwnConfig(base_own);
    const base_scope = coolerPipelineScope(&base_cfg);

    // Every per-layer / numerics constant that specializes Metal kernels must perturb coolerPipelineScope.
    {
        var own = base_own;
        own.swiglu_limits[3] = 8.0;
        var cfg = base_cfg;
        cfg.setOwnConfig(own);
        try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&cfg)));
    }
    {
        var own = base_own;
        own.swiglu_limits_shared[3] = 8.0;
        var cfg = base_cfg;
        cfg.setOwnConfig(own);
        try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&cfg)));
    }
    {
        var own = base_own;
        own.partial_rotary_factors[3] = 0.5;
        var cfg = base_cfg;
        cfg.setOwnConfig(own);
        try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&cfg)));
    }
    {
        var own = base_own;
        own.rms_norm_eps = 1e-6;
        var cfg = base_cfg;
        cfg.setOwnConfig(own);
        try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&cfg)));
    }
    {
        var own = base_own;
        own.layer_types[0] = .full;
        var cfg = base_cfg;
        cfg.setOwnConfig(own);
        try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&cfg)));
    }
    {
        var own = base_own;
        own.moe_layers[2] = true;
        var cfg = base_cfg;
        cfg.setOwnConfig(own);
        try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&cfg)));
    }
    {
        var own = base_own;
        own.moe_router_scaling_factor = 2.5;
        var cfg = base_cfg;
        cfg.setOwnConfig(own);
        try std.testing.expect(!std.mem.eql(u8, &base_scope, &coolerPipelineScope(&cfg)));
    }
}

test "step5 arch: archWarmMarkerFor distinguishes engine plan.resident, expert_cache_bytes, and expert_ssd_budget_bytes" {
    const own = try releaseOwn();
    const base_cfg = (Config{
        .model_type = "step5_vl",
        .expert_resident = false,
        .expert_cache_bytes = 16 << 30,
        .expert_ssd_budget_bytes = 64 << 30,
    }).withOwnConfig(own);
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
    var eng: @import("../expert_stream_types.zig").Engine = undefined;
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

test "step5 arch: kvWidth enforces group_size divisibility for quantized KV and fills_slabs_in_place is set" {
    const kv_mod = @import("../kv_quant.zig");
    try std.testing.expect(config_facts.fills_slabs_in_place);
    _ = try kvWidth(.dense, 96);
    _ = try kvWidth(kv_mod.KVQuantConfig.symI8(), 192);
    _ = try kvWidth(kv_mod.KVQuantConfig.symI8(), 96);
    _ = try kvWidth(kv_mod.KVQuantConfig.affine(8), 192);
    _ = try kvWidth(kv_mod.KVQuantConfig.affine(6), 192);
    _ = try kvWidth(kv_mod.KVQuantConfig.affine(4), 192);
    try expectError(error.Step5KvWidthUnsupported, kvWidth(kv_mod.KVQuantConfig.symI8(), 24));
    try expectError(error.Step5KvWidthUnsupported, kvWidth(kv_mod.KVQuantConfig.affine(8), 96));
    try expectError(error.Step5KvWidthUnsupported, kvWidth(kv_mod.KVQuantConfig.affine(4), 32));
}

pub fn exportUpperHooks() void {
    comptime {
        const unit_call = @import("../unit_call.zig");
        const UpperHooks = struct {
            pub fn requestHeldBytes(r: *const types.Request) u64 {
                return prefix.requestHeldBytes(r);
            }
            pub fn planRun(m: *types.Model, ids: []const u32, vision: ?types.Model.VisionRows, readout: types.Model.Readout) anyerror!api.Arr {
                return step5_plan.run(m, ids, vision, readout);
            }
            pub fn windowBytes(m: *types.Model, gpa: std.mem.Allocator, rows: u64, chunk: u64) anyerror!u64 {
                const plan_api = @import("../tensor/plan/plan_api.zig");
                try m.probeWide();
                var most: plan_api.region.Need = .{};
                var at: u64 = 0;
                while (at < rows) : (at += chunk) {
                    var passes = try step5_plan.recordChecked(m, gpa, .{
                        .rows = @intCast(@min(chunk, rows - at)),
                        .readout = .none,
                        .kv = .dense,
                        .n = @intCast(at),
                        .phase = .wide,
                    }, @intCast(rows));
                    defer passes.deinit();
                    for (passes.traces) |*t| most = most.max(try plan_api.region.need(gpa, t, plan_api.region.default_alignment));
                }
                return most.scratch +| most.host;
            }
            pub fn groupDraftWidth(drafts: usize, joined: usize, slots: usize) usize {
                return step5_plan.groupDraftWidth(drafts, joined, slots);
            }
            pub fn unpinKvp(ctx: ?*anyopaque, entry_id: u64) void {
                prefix.unpinKvp(ctx, entry_id);
            }
        };
        unit_call.verifySigs(types.UpperHookSigs, UpperHooks);
        unit_call.exportAll("sushi_step5_upper_", UpperHooks);
    }
}

comptime {
    if (!@import("build_options").host_tier and @import("../shared_cell.zig").isUnitOwner(.step5)) exportUpperHooks();
}
