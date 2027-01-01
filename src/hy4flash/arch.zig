//! Hy4.1-Flash (`hy_v4_flash`) as the registry sees it: its one public face on Sushi 2.0 Cooler.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const arch_host = @import("../arch/host.zig");
const arch_config = @import("../arch/config.zig");
const traits = @import("../arch/traits.zig");
const tp_kit = @import("../arch/tp_kit.zig");
const config_file = @import("hy4_config.zig");
const hy4_state = @import("hy4_state.zig");
const tp_mod = @import("../tp_types.zig");
const hy4_tp = @import("hy4_tp.zig");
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
    return "hy41-state-v2";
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
    .interleave_chunk = 512,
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
    .mtp_head_markers = &.{"\"model.dfly_layers.0."},
    .tp_vision_rank0_only = true,
    .tp_vision_unsupported = true,
    .tp_prefix_cache_unsupported = true,
    .decouples_lru_seats = true,
};

fn joinsNoRows(config: *const @import("../model.zig").ModelConfig) bool {
    return @import("hy4_plan.zig").joinedRows(config) <= 1;
}

pub const OwnConfig = config_file.Config;
pub const serveDefaults = config_file.Config.serveDefaults;

pub const TpModelSpec = hy4_tp.TpModelSpec;
pub const tp_arch_token: tp_mod.contract.TpArchToken = tp_mod.contract.bindModel(TpModelSpec);
pub const tpShardSpec = hy4_tp.tpShardSpec;
pub const tpConfigDigest = hy4_tp.tpConfigDigest;

pub fn parseConfig(config: anytype, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    try config_file.parseFamily(config, root, cfg_obj);
    if (config_file.ofMut(config)) |c| {
        if (root.get("quantization")) |q| if (q != .null) {
            c.unsupported_quant_config = true;
        };
        if (root.get("quantization_config")) |q| if (q != .null) {
            c.unsupported_quant_config = true;
        };
        if (cfg_obj.get("quantization_config")) |q| if (q != .null) {
            c.unsupported_quant_config = true;
        };
    }
    if (root.get("trunk_quant")) |b| {
        const spec = try @import("sushi_trellis").parseQuantBlock(b);
        if (!spec.codebook.hasTable()) return error.UnsupportedHy4Config;
        config.trunk_quant_rate = spec.rate;
    }
    if (root.get("expert_quant") != null) {
        const spec = try @import("sushi_trellis").parseExpertQuant(root);
        if (!spec.codebook.hasTable()) return error.UnsupportedHy4Config;
        if (config_file.ofMut(config)) |c| c.has_expert_quant = true;
    }
}

pub fn parseDir(config: *Config, _: std.mem.Allocator, model_dir: []const u8) !void {
    const c = config_file.ofMut(config) orelse return;
    if (model_dir.len == 0 or !std.fs.path.isAbsolute(model_dir)) return;
    if (config.first_k_dense_replace >= config.num_hidden_layers) return;
    if (@import("../checkpoint_catalog.zig").CheckpointCatalog.currentFor(model_dir)) |cat| {
        c.index_unresolved = cat.has_index;
        return;
    }
    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return;
    defer dir.close(io);
    for ([_][]const u8{ "model.safetensors.index.json", "consolidated.safetensors.index.json" }) |name| {
        if (dir.statFile(io, name, .{})) |_| {
            c.index_unresolved = true;
            return;
        } else |_| {}
    }
}

pub fn adoptLayout(config: *Config) void {
    const c = config_file.ofMut(config) orelse return;
    const expected_match = if (c.has_expert_quant)
        config.expert_layout == .trellis_k4
    else
        config.expert_layout == .bf16_fused;
    c.index_unresolved = !expected_match;
}

const cooler_gap_msg = "Sushi Cooler runs Hy4.1-Flash STQ packs and BF16 checkpoints only";

/// Hy4.1-Flash runs STQ packs and BF16 checkpoints on Sushi Cooler; refuse affine, MXFP4/8, and non-STQ formats cleanly.
pub fn coolerGap(config: *const Config) ?[]const u8 {
    if (config.quant_bits != 0 or config.quant_mode != .affine or config.quant_overrides_hash != 0) return cooler_gap_msg;
    if (config_file.ofPtr(config)) |c| if (c.unsupported_quant_config or c.index_unresolved) return cooler_gap_msg;
    if (config.trunk_quant) |t| if (!t.codebook.hasTable()) return cooler_gap_msg;
    return switch (config.expert_layout) {
        .bf16_fused => null,
        .trellis_k4 => if (config.expert_quant_codebook.hasTable()) null else cooler_gap_msg,
        else => cooler_gap_msg,
    };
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
    const tp_shard = try hy4_tp.activeShard(&own, &config);
    if (tp_shard != null and config.expert_streaming and !config.expert_resident) {
        @import("../log.zig").err("hy_v4_flash: TP2/TP4 requires resident experts (non-resident SSD expert streaming is unsupported under TP)\n", .{});
        return error.SushiTpUnsupportedArch;
    }
    if (tp_shard) |sh| {
        @import("../tp_types.zig").setPlannedSize(sh.toForwardShard().size);
        @import("../log.zig").info("[hy4] tensor parallel: planned rank {d}/{d} (sparse_heads={d}, sliding_heads={d}, dense_inter={d}, shared_inter={d}, experts=[{d}..{d}))\n", .{
            sh.rank,              sh.toForwardShard().size, sh.localSparseHeads(), sh.localSlidingHeads(),
            sh.localDenseInter(), sh.localMoeInter(),       sh.expert_lo,          sh.expert_hi,
        });
    }
    errdefer if (tp_shard != null and !@import("../tp_types.zig").configured()) @import("../tp_types.zig").setPlannedSize(1);
    const is_follower = tp_shard != null and tp_shard.?.rank > 0;
    st.model = try @import("hy4_model.zig").Model.initWith(allocator, own, st.weights.?, model_stream, .{
        .experts = shell.expert_stream,
        .dir = dir,
        .quant = quant,
        .served = true,
        .engram_cache_rows = bill.engramCacheRows(&config),
        .engram_source = config.engramOptions().rows_source,
        .tp_shard = if (tp_shard) |sh| sh.toForwardShard() else null,
    });
    shell.config.engram_host_bytes = st.model.?.engram_host_bytes;
    const max_seats = @import("../arch/prefix_controller.zig").max;
    const seat_count = config_file.resolvedSeatCount(&config, config.max_concurrent, tp_shard != null, max_seats, config_file.prefixCacheSeatsEnv());
    try st.model.?.setSeats(seat_count);
    if (seat_count > config.max_concurrent) {
        @import("../log.zig").info("[hy4-prefix] LRU seat pool: {d} hot seats decoupled from max_concurrent={d} (capped by --prefix-cache-mem)\n", .{ seat_count, config.max_concurrent });
    }
    if (!is_follower and drafterOn(&config)) {
        st.drafter = try @import("hy4_dfly.zig").Drafter.init(allocator, st.model.?, st.weights.?);
    } else if (is_follower and drafterOn(&config)) {
        // Mirror Rank 0's `Drafter.init` `keep_hidden = true` so STQ partial verify accepts take `keepRows` (0 collectives) in lockstep.
        st.model.?.keep_hidden = true;
    }
    if (shell.expert_stream) |eng| {
        try arch_host.awaitStreamedExperts(eng);
        if (tp_shard != null and !eng.allResident()) {
            @import("../log.zig").err("hy_v4_flash: TP2/TP4 requires all routed expert layers resident on GPU\n", .{});
            return error.SushiTpUnsupportedArch;
        }
        try arch_host.startExpertPrefetch("[hy4]", eng, st.model.?, config.ssdPrefetchPct(), config.ssdPrefetchAuto(), prefetch_lead_rows);
        // Ensure host router biases and per-layer q05 anchors are always ready even when `--ssd-prefetch 0`.
        try st.model.?.initPrefetchBias();
    }
    const all_resident = if (shell.expert_stream) |eng| eng.allResident() else !config.expert_streaming;
    st.model.?.verify_rows_cap = config_file.burstVerifyRowsFor(
        all_resident,
        tp_shard != null or tp_mod.on(),
        st.drafter != null,
        @import("sushi_trellis").kernels.gemmNaxOn(),
    );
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

pub const resetColdRequest = HostSpec.resetColdRequest;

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
    tp_kit.deinitWithTp(xfm, deinitLocal);
}

fn deinitLocal(xfm: Model) void {
    planHost().deinit(xfm);
}

pub fn resetCache(xfm: Model) !void {
    return tp_kit.resetCacheWithTp(xfm, null, resetCacheLocal);
}

fn resetCacheLocal(xfm: Model) !void {
    return planHost().resetCache(xfm);
}

pub fn coolerPipelineScope(config: *const Config) [16]u8 {
    const manifest = @import("../pipeline_manifest.zig");
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const c = config_file.ofPtr(config) orelse return @splat('0');
    const tp_rs = hy4_tp.resolvedRankSizeOrSingle(config);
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
        .{ "engram n", c.engram.n },                             .{ "engram sym_i8_row", @intFromBool(c.engram.sym_i8_row) },
        .{ "start width", config.prefillStartWidth() },          .{ "tp size", tp_rs.size },
        .{ "tp rank", tp_rs.rank },
    }) |f| d.addInt(f[0], f[1]);
    if (drafterOn(config)) {
        d.addInt("dfly layers", c.dfly.layers);
        d.addInt("dfly draft", c.dfly.draft);
        d.addInt("dfly inter", c.dfly.intermediate_size);
        d.addInt("dfly lc rank", c.dfly.logit_correction_rank);
        d.addInt("dfly lc inter", c.dfly.logit_correction_intermediate_size);
        d.addInt("dfly fusion", @backingInt(c.dfly.mtp_fusion));
        d.addInt("dfly conf", @intFromBool(c.dfly.enable_confidence_head));
        d.addInt("dfly anchor", @intFromBool(c.dfly.sample_from_anchor));
        const burst_rows = config_file.burstVerifyRowsFor(
            config_file.isResidentConfig(config),
            tp_rs.size > 1 or tp_mod.on(),
            true,
            @import("sushi_trellis").kernels.gemmNaxOn(),
        );
        if (burst_rows > config_file.verify_rows_max) d.addInt("burst verify rows", burst_rows);
    }
    cooler_pipelines.addQuantConfigDigest(&d, config);
    cooler_pipelines.addRecipeEnv(&d);
    if (flags.packedPrefillEnvOn()) d.addInt("packed prefill", 1);
    return d.hex();
}

fn archWarmMarker(scope: [16]u8, config: *const Config, joined: usize, kv: @import("../kv_quant.zig").KVQuantConfig, trunk_rates: ?[16]u8) [16]u8 {
    return archWarmMarkerFor(scope, config, null, joined, kv, trunk_rates, null);
}

fn archWarmMarkerFor(
    scope: [16]u8,
    config: *const Config,
    engine: ?*const @import("../expert_stream_types.zig").Engine,
    joined: usize,
    kv: @import("../kv_quant.zig").KVQuantConfig,
    trunk_rates: ?[16]u8,
    drafter_banks: ?[16]u8,
) [16]u8 {
    const manifest = @import("../pipeline_manifest.zig");
    var d: manifest.Digest = .{};
    @import("../arch/cooler_pipelines.zig").addCommonWarmScope(&d, "scope", scope, joined, kv, engine, config);
    const dfly_on = drafterOn(config);
    d.addInt("dfly21", @intFromBool(dfly_on));
    d.addInt("drafts", if (dfly_on) config_file.ofPtr(config).?.dfly.draft else 0);
    if (dfly_on) {
        const res = if (engine) |e| e.allResident() else config_file.isResidentConfig(config);
        const tp_rs = hy4_tp.resolvedRankSizeOrSingle(config);
        const burst_rows = config_file.burstVerifyRowsFor(res, tp_rs.size > 1 or tp_mod.on(), true, @import("sushi_trellis").kernels.gemmNaxOn());
        if (burst_rows > config_file.verify_rows_max) d.addInt("burst verify rows", burst_rows);
    }
    if (dfly_on) if (drafter_banks) |h| d.add("dfly banks", &h);
    if (trunk_rates) |h| d.add("trunk banks", &h);
    d.addInt("packed prefill warm", 1);
    d.addInt("handover rollback warm", 1);
    return d.hex();
}

pub fn warmup(xfm: Model) !void {
    return tp_kit.warmupWithTp(xfm, warmupLocal);
}

fn warmupLocal(xfm: Model) !void {
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const hy4_plan = @import("hy4_plan.zig");
    const joined = hy4_plan.joinedRows(&xfm.config);
    const kv = @import("../billing/policy.zig").configuredKvQuantFor(&xfm.config);
    const st = hy4_state.of(xfm);
    const trunk_rates: ?[16]u8 = if (st.model) |m| hy4_plan.trunkRatesHash(m) else null;
    const dfly_banks: ?[16]u8 = if (st.drafter) |*d| hy4_plan.drafterBanksHash(d) else null;
    const marker: ?[16]u8 = if (!tp_mod.on())
        (if (cooler_pipelines.settledScope()) |scope|
            archWarmMarkerFor(scope, &xfm.config, xfm.expert_stream, joined, kv, trunk_rates, dfly_banks)
        else
            null)
    else
        null;
    if (cooler_pipelines.takeWarmMarker(marker, "[warm] hy4 arch warmup skipped: the manifest holds all arch and joined pipelines\n")) return;
    const hy4_warm = @import("hy4_warm.zig");
    if (st.model) |m| {
        const dfly: ?*const @import("hy4_dfly.zig").Drafter = if (st.drafter) |*d| d else null;
        try hy4_warm.warmAll(m, dfly, joined, kv, drafterOn(&xfm.config));
    }
    try arch_host.warmupHost(xfm);
    cooler_pipelines.recordWarmMarker("hy4 arch warm", marker);
}

/// Computes the KV reserve goal for a Hy4.1-Flash TP follower token chunk, honoring any explicit
/// `reserve_tokens` hint broadcast on `.prefill` so chunked prefills allocate once on chunk 0 in
/// parallel with Rank 0 rather than reallocating on every subsequent chunk. Returns 0 when existing
/// capacity already satisfies the request.
pub fn followerReserveTarget(has_plans: bool, current_pos: usize, current_reach: usize, rows: usize, reserve_tokens: u32) usize {
    const need = @max(@as(usize, reserve_tokens), current_pos + rows);
    if ((reserve_tokens > 0 or has_plans) and need > current_reach) {
        return need;
    }
    return 0;
}

fn followerGetOrCreateReq(gpa: std.mem.Allocator, cfg: *const Config, st: *State, rid: u64) !*State.FollowerReq {
    const hy4_model = @import("hy4_model.zig");
    const gop = try st.follower_reqs.getOrPut(gpa, rid);
    if (!gop.found_existing) {
        errdefer _ = st.follower_reqs.remove(rid);
        const r = try gpa.create(hy4_model.Request);
        errdefer gpa.destroy(r);
        r.* = try hy4_model.Request.init(gpa, 0);
        r.kv = @import("../billing/policy.zig").configuredKvQuantFor(cfg);
        gop.value_ptr.* = .{ .req = r };
    }
    return gop.value_ptr;
}

fn hy4FollowerOps() hy4_tp.RuntimeOps {
    const hy4_model = @import("hy4_model.zig");
    const hy4_plan = @import("hy4_plan.zig");
    const hy4_joined = @import("hy4_joined.zig");
    const fwd = @import("hy4_forward_call.zig").fwd;
    const GemmScope = @import("sushi_trellis").linear.GemmScope;
    const OpsImpl = struct {
        fn selfOf(raw: *anyopaque) Model {
            return @ptrCast(@alignCast(raw));
        }
        fn getOrCreateReq(xfm: Model, st: *State, rid: u64) !*State.FollowerReq {
            return followerGetOrCreateReq(xfm.allocator, &xfm.config, st, rid);
        }
        fn logFollowerErr(comptime where: []const u8, err: anyerror) anyerror {
            @import("../log.zig").err("[hy4-follower] {s} failed: {s}\n", .{ where, @errorName(err) });
            return err;
        }
        fn onWarmup(raw: *anyopaque) anyerror!void {
            return warmup(selfOf(raw)) catch |err| logFollowerErr("onWarmup", err);
        }
        fn onResetCache(raw: *anyopaque) anyerror!void {
            const xfm = selfOf(raw);
            hy4_state.of(xfm).clearFollowerReqs(xfm.allocator);
            return resetCache(xfm) catch |err| logFollowerErr("onResetCache", err);
        }
        fn onRunTokens(raw: *anyopaque, rid: u64, ids_u32: []const u32, pos: u32) anyerror!void {
            return onRunTokensInner(raw, rid, ids_u32, pos, 0) catch |err| logFollowerErr("onRunTokens", err);
        }
        fn onPrefillTokens(raw: *anyopaque, rid: u64, ids_u32: []const u32, pos: u32, reserve_tokens: u32) anyerror!void {
            return onRunTokensInner(raw, rid, ids_u32, pos, reserve_tokens) catch |err| logFollowerErr("onPrefillTokens", err);
        }
        fn onRunTokensInner(raw: *anyopaque, rid: u64, ids_u32: []const u32, pos: u32, reserve_tokens: u32) anyerror!void {
            const xfm = selfOf(raw);
            const st = hy4_state.of(xfm);
            const m = st.model orelse return error.Hy4ModelMissing;
            const fr = try getOrCreateReq(xfm, st, rid);
            const lent = m.lend(fr.req);
            defer lent.end();
            if (pos == 0 and fr.req.pos != 0) {
                fr.mark = null;
                fr.verify_ids.clearRetainingCapacity();
                m.reset();
            }
            const reserve_target = followerReserveTarget(m.plans != null, fr.req.pos, fr.req.reach, ids_u32.len, reserve_tokens);
            if (reserve_target > 0) {
                try m.reserveFor(reserve_target);
            }
            if (fr.mark != null and fr.verify_ids.items.len == 0) {
                try fr.verify_ids.appendSlice(xfm.allocator, ids_u32);
            }
            if (xfm.expert_stream) |eng| eng.beginForward();
            defer if (xfm.expert_stream) |eng| eng.finishForward(ids_u32.len);
            const out = try hy4_plan.run(m, ids_u32, null, .none);
            if (out.ctx != null) {
                defer api.free(out);
                try api.eval(out);
            } else {
                try api.engine.sync();
            }
        }
        fn onVerifyTokens(raw: *anyopaque, rid: u64, ids_u32: []const u32, pos: u32) anyerror!void {
            try onBeginGroup(raw, rid, ids_u32);
            errdefer onDropGroup(raw, rid);
            try onRunTokens(raw, rid, ids_u32, pos);
        }
        fn onRunRows(raw: *anyopaque, segs: []const tp_mod.ForwardRowSeg) anyerror!void {
            return onRunRowsInner(raw, segs) catch |err| logFollowerErr("onRunRows", err);
        }
        fn onRunRowsInner(raw: *anyopaque, segs: []const tp_mod.ForwardRowSeg) anyerror!void {
            if (segs.len == 0) return;
            const xfm = selfOf(raw);
            const st = hy4_state.of(xfm);
            const m = st.model orelse return error.Hy4ModelMissing;
            if (segs.len == 1) {
                const rid = segs[0].rid.toU64();
                const fr = try getOrCreateReq(xfm, st, rid);
                return onRunTokensInner(raw, rid, segs[0].ids, @intCast(fr.req.pos), 0);
            }
            const max_g: usize = @intCast(@import("sushi_trellis").project_rows.NAX_ROWS_MAX);
            if (segs.len > max_g) return error.Hy4RowsWidth;
            var all_single = true;
            var total_rows: usize = 0;
            var req_ptrs: [max_g]*hy4_model.Request = undefined;
            for (segs, 0..) |sg, i| {
                if (sg.ids.len != 1) all_single = false;
                total_rows += sg.ids.len;
                const fr = try getOrCreateReq(xfm, st, sg.rid.toU64());
                if (m.plans != null and fr.req.pos + sg.ids.len > fr.req.reach) {
                    const lent = m.lend(fr.req);
                    defer lent.end();
                    try m.reserveFor(@max(fr.req.reach, fr.req.pos + sg.ids.len));
                }
                if (fr.mark != null and fr.verify_ids.items.len == 0) {
                    try fr.verify_ids.appendSlice(xfm.allocator, sg.ids);
                }
                req_ptrs[i] = fr.req;
            }
            if (xfm.expert_stream) |eng| eng.beginForward();
            defer if (xfm.expert_stream) |eng| eng.finishForward(total_rows);
            if (all_single) {
                var jsegs: [max_g]hy4_joined.Seg = undefined;
                for (segs, 0..) |sg, i| jsegs[i] = .{ .request = req_ptrs[i], .id = sg.ids[0] };
                var jg: ?hy4_plan.ArenaHost.NarrowGuard = if (m.plans != null) try hy4_plan.beginJoined(m, jsegs[0..segs.len]) else null;
                defer if (jg) |*g| g.deinit();
                // GemmScope MUST close before `endJoined` so cached GEMM arena temps are freed before `endRegion`.
                {
                    const scope = try GemmScope.begin();
                    defer scope.end();
                    const out = try hy4_joined.extendRows(m, jsegs[0..segs.len]);
                    if (out.ctx != null) {
                        defer api.free(out);
                        try api.eval(out);
                    }
                }
                if (jg) |*g| try hy4_plan.endJoined(g, jsegs[0..segs.len]);
                try api.engine.sync();
                return;
            }
            var groups: [max_g]hy4_joined.Group = undefined;
            for (segs, 0..) |sg, i| groups[i] = .{ .request = req_ptrs[i], .ids = sg.ids };
            var jg: ?hy4_plan.ArenaHost.NarrowGuard = if (m.plans != null) try hy4_plan.beginJoinedGroups(m, groups[0..segs.len]) else null;
            defer if (jg) |*g| g.deinit();
            // GemmScope MUST close before `endJoinedGroups` so cached GEMM arena temps are freed before `endRegion`.
            {
                const scope = try GemmScope.begin();
                defer scope.end();
                const out = try hy4_joined.extendGroups(m, groups[0..segs.len]);
                if (out.ctx != null) {
                    defer api.free(out);
                    try api.eval(out);
                }
            }
            if (jg) |*g| try hy4_plan.endJoinedGroups(g, groups[0..segs.len]);
            try api.engine.sync();
        }
        fn onBeginGroup(raw: *anyopaque, rid: u64, ids_u32: []const u32) anyerror!void {
            return onBeginGroupInner(raw, rid, ids_u32) catch |err| logFollowerErr("onBeginGroup", err);
        }
        fn onBeginGroupInner(raw: *anyopaque, rid: u64, ids_u32: []const u32) anyerror!void {
            const xfm = selfOf(raw);
            const st = hy4_state.of(xfm);
            const m = st.model orelse return error.Hy4ModelMissing;
            const fr = try getOrCreateReq(xfm, st, rid);
            const lent = m.lend(fr.req);
            defer lent.end();
            if (fr.mark) |*old| {
                m.dropMark(old);
                fr.mark = null;
            }
            fr.verify_ids.clearRetainingCapacity();
            if (ids_u32.len > 1) {
                try fr.verify_ids.appendSlice(xfm.allocator, ids_u32);
                const span = @max(ids_u32.len, @as(usize, @intCast(fwd.verify_rows_max)));
                fr.mark = try m.markSpan(span);
            }
        }
        fn onFinishGroup(raw: *anyopaque, rid: u64, accepted: u32) anyerror!void {
            return onFinishGroupInner(raw, rid, accepted) catch |err| logFollowerErr("onFinishGroup", err);
        }
        fn onFinishGroupInner(raw: *anyopaque, rid: u64, accepted: u32) anyerror!void {
            const xfm = selfOf(raw);
            const st = hy4_state.of(xfm);
            const m = st.model orelse return error.Hy4ModelMissing;
            const fr = st.follower_reqs.getPtr(rid) orelse return;
            const lent = m.lend(fr.req);
            defer lent.end();
            if (fr.mark) |*mk| {
                defer {
                    m.dropMark(mk);
                    fr.mark = null;
                    fr.verify_ids.clearRetainingCapacity();
                }
                const keep: usize = 1 + @as(usize, accepted);
                const verify_len: usize = fr.req.pos -| mk.pos;
                if (keep < verify_len) {
                    if (drafter.tryFastKeepRows(m, mk, keep)) {
                        try m.keepRows(mk, keep);
                    } else {
                        const replay = fr.verify_ids.items[0..@min(keep, fr.verify_ids.items.len)];
                        try m.rollbackTo(mk, replay);
                        try api.engine.sync();
                    }
                }
            }
        }
        fn onDropGroup(raw: *anyopaque, rid: u64) void {
            const xfm = selfOf(raw);
            const st = hy4_state.of(xfm);
            const m = st.model orelse return;
            const fr = st.follower_reqs.getPtr(rid) orelse return;
            const lent = m.lend(fr.req);
            defer lent.end();
            if (fr.mark) |*mk| {
                m.rollbackTo(mk, &.{}) catch {};
                m.dropMark(mk);
                fr.mark = null;
                fr.verify_ids.clearRetainingCapacity();
            }
        }
        fn onDropReq(raw: *anyopaque, rid: u64) void {
            const xfm = selfOf(raw);
            const st = hy4_state.of(xfm);
            if (st.follower_reqs.fetchRemove(rid)) |kv| {
                var fr = kv.value;
                fr.deinit(st.model, xfm.allocator);
            }
        }
    };
    return .{
        .warmup = OpsImpl.onWarmup,
        .reset_cache = OpsImpl.onResetCache,
        .run_tokens = OpsImpl.onRunTokens,
        .prefill_tokens = OpsImpl.onPrefillTokens,
        .verify_tokens = OpsImpl.onVerifyTokens,
        .run_rows = OpsImpl.onRunRows,
        .drop_req = OpsImpl.onDropReq,
        .begin_group = OpsImpl.onBeginGroup,
        .finish_group = OpsImpl.onFinishGroup,
        .drop_group = OpsImpl.onDropGroup,
    };
}

/// Tensor-parallel follower loop connected exclusively through `tp.runFollower(FollowerContract)`.
pub fn followLoop(xfm: Model) !void {
    return hy4_tp.runFollowerWithOps(xfm.allocator, @ptrCast(xfm), hy4FollowerOps(), false);
}

pub fn followUntilWarmDone(xfm: Model) !void {
    return hy4_tp.runFollowerWithOps(xfm.allocator, @ptrCast(xfm), hy4FollowerOps(), true);
}

noinline fn visionCodecOfBlocks(blocks: []const @import("hy4_forward_types.zig").VisionBlock) u8 {
    var fast8_n: usize = 0;
    var total_n: usize = 0;
    for (blocks) |b| {
        for ([_]@import("hy4_forward_types.zig").VisionProj{ b.q, b.k, b.v, b.o, b.fc1, b.fc2 }) |p| {
            total_n += 1;
            if (p.w.ctx != null and api.dtype(p.w) == .int8) fast8_n += 1;
        }
    }
    if (fast8_n == 0) return 0;
    if (fast8_n == total_n) return 1;
    return 2;
}

noinline fn visionCodecOfWeights(layers: u32, weights: ?*const trunk.Weights) u8 {
    const w = weights orelse return 0;
    const suffixes = [_][]const u8{
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.o_proj.weight",
        ".mlp.dense_h_to_4h.weight",
        ".mlp.dense_4h_to_h.weight",
    };
    const vit_prefix = "vit.layers.";
    var fast8_n: usize = 0;
    var total_n: usize = 0;
    var name_buf: [96]u8 = undefined;
    @memcpy(name_buf[0..vit_prefix.len], vit_prefix);
    for (0..layers) |i| {
        var digits: [16]u8 = undefined;
        var v = i;
        var dn: usize = 0;
        while (true) {
            digits[dn] = '0' + @as(u8, @intCast(v % 10));
            dn += 1;
            v /= 10;
            if (v == 0) break;
        }
        var p = vit_prefix.len;
        while (dn > 0) {
            dn -= 1;
            name_buf[p] = digits[dn];
            p += 1;
        }
        for (suffixes) |sfx| {
            if (p + sfx.len > name_buf.len) continue;
            @memcpy(name_buf[p .. p + sfx.len], sfx);
            total_n += 1;
            if (w.get(name_buf[0 .. p + sfx.len])) |arr| {
                if (arr.ctx != null and api.dtype(arr) == .int8) fast8_n += 1;
            }
        }
    }
    if (fast8_n == 0) return 0;
    if (fast8_n == total_n) return 1;
    return 2;
}

/// Enforces vision tower weight billing invariants:
/// - Resident / off mode (`!vision_dynamic`): loaded or resident tower weights must match `keeps_tower`.
/// - Dynamic mode (`vision_dynamic && !keeps_tower`): trunk `loader_weights` must NOT hold unbilled
///   resident vision weights, while `has_loaded_tower` may be false (detached) or true (dry phantom tower).
pub fn checkTowerBilling(keeps_tower: bool, vision_dynamic: bool, has_resident_weight: bool, has_loaded_tower: bool) error{Hy4TowerUnbilled}!void {
    if (vision_dynamic and !keeps_tower) {
        if (has_resident_weight) return error.Hy4TowerUnbilled;
        return;
    }
    const has_tower_weight = has_loaded_tower or has_resident_weight;
    if (has_tower_weight != keeps_tower) return error.Hy4TowerUnbilled;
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
    const has_resident_weight = !m.isFollower() and v != null and if (st.loader_weights) |w| w.get(load.canonical_vision_weight) != null else false;
    if (!m.isFollower()) try checkTowerBilling(xfm.config.keeps_tower, xfm.config.vision_dynamic, has_resident_weight, tower_ptr != null);

    var fallback_dry: ?media.Tower = null;
    defer if (fallback_dry) |*dt| dt.deinit();
    const effective_tower_ptr: ?*const @import("hy4_forward_call.zig").vision.Tower = if (m.isFollower())
        null
    else if (tower_ptr) |tp|
        tp
    else if (xfm.config.vision_dynamic and v != null) blk: {
        fallback_dry = try media.initDryTowerForPlan(xfm.allocator, xfm.config);
        break :blk &fallback_dry.?.tower;
    } else null;

    const has_encode = effective_tower_ptr != null or has_resident_weight;
    const max_patches: u64 = if (has_encode) media.maxImagePatches(media.preproc(&xfm.config)) else 0;
    const reach = bills_ledger.planReachForRoom(&xfm.config, bills_ledger.openLedgerRoom(&xfm.config));
    const kv = bills_policy.configuredKvQuantFor(&xfm.config);
    const joined = hy4_plan.joinedRows(&xfm.config);
    const masks: @import("hy4_sample_plan.zig").Masks = .{ .suppress = xfm.suppress_mask };
    const vision_attn_rows: u64 = if (effective_tower_ptr) |tp| tp.attn_rows else if (has_encode) @import("hy4_forward_call.zig").vision.attn_query_rows else 0;
    const vision_codec: u8 = if (!has_encode)
        0
    else if (effective_tower_ptr) |tp|
        visionCodecOfBlocks(tp.blocks)
    else if (v) |vc|
        visionCodecOfWeights(vc.layers, st.loader_weights)
    else
        0;

    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const env_key: ?[32]u8 = if (cooler_pipelines.activeManifestKey()) |mk|
        hy4_plan.envelopeKeyFor(mk, m, reach, dfly, kv, has_encode, max_patches, vision_attn_rows, vision_codec, joined, masks.suppress != null)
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
    const encode_tower: ?*const @import("hy4_forward_call.zig").vision.Tower = if (effective_tower_ptr) |tp| tp else if (has_resident_weight) blk: {
        temp_tower = try @import("hy4_forward_call.zig").vision.Tower.init(xfm.allocator, v.?, st.loader_weights.?);
        break :blk &temp_tower.?;
    } else null;
    const encode: ?hy4_plan.Encode = if (encode_tower) |t| .{ .tower = t, .max_patches = max_patches } else null;
    const p = try hy4_plan.record(m, xfm.allocator, reach, dfly, kv, encode, joined);
    errdefer p.deinit(xfm.allocator);
    if (m.hasLmHead()) try @import("hy4_sample_plan.zig").record(m, p, masks);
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

pub fn macroPrefillChunkMax(xfm: Model, ctx: *const trunk.ForwardCtx, base_step: usize) usize {
    return @import("hy4_macro.zig").chunkMaxFor(xfm, ctx, base_step);
}

pub fn forwardMacroPrefillIds(xfm: Model, ctx: *trunk.ForwardCtx, ids: []const i32) !api.Arr {
    const st = hy4_state.of(xfm);
    const m = st.model orelse return error.Hy4ModelMissing;
    const scope = m.enterForward(hy4_state.requestOf(ctx));
    defer scope.endForward();
    const r = m.req();
    if (ctx.cache.step == 0) {
        hy4_state.dropVerifyReq(m, r, false);
        try HostSpec.resetColdRequest(m, r, ctx.cache.config);
    }
    if (r.pos != ctx.cache.step) return error.Hy4CachePositionMismatch;
    const reserve_goal: usize = if (ctx.cache.end_tokens > 0)
        @max(ctx.cache.end_tokens, r.pos + ids.len)
    else if (m.plans != null and r.pos + ids.len > r.reach)
        @max(r.reach, r.pos + ids.len)
    else
        0;
    if (reserve_goal > 0) try m.reserveFor(reserve_goal);
    try @import("hy4_macro.zig").forward(xfm, ctx, ids);
    return api.none;
}

pub fn forward(xfm: Model, ctx: *trunk.ForwardCtx, ids: api.Arr) !api.Arr {
    if (ctx.vision_embeddings != null and tp_mod.on()) {
        @import("../log.zig").err("hy_v4_flash: multimodal vision splice is not yet supported under TP2\n", .{});
        return error.InvalidHy4Input;
    }
    const model_opt = hy4_state.ofConst(xfm).model;
    const saved_ahead: []const i32 = if (model_opt) |m| m.pending_ahead_ids else &.{};
    if (model_opt) |m| m.pending_ahead_ids = ctx.ahead_ids;
    defer if (model_opt) |m| {
        m.pending_ahead_ids = saved_ahead;
    };
    const c = hy4_state.ctxOfConst(ctx);
    if (c.request) |r| {
        try r.ensureMropeTable();
    } else if (c.unbound_mrope) |positions| {
        // Standalone warmup has no slot to end the borrow.
        const m = hy4_state.ofConst(xfm).model orelse return error.Hy4ModelMissing;
        const r = m.req();
        const saved_ctx = r.mrope_ctx;
        const saved_table = r.mrope_table;
        r.mrope_ctx = positions;
        r.mrope_table = null;
        defer {
            r.clearMrope();
            r.mrope_ctx = saved_ctx;
            r.mrope_table = saved_table;
        }
        try r.ensureMropeTable();
        return planHost().forward(xfm, ctx, ids);
    }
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

const expert_bias_preset = @import("../expert_bias/preset.zig");
const expert_bias_contract = @import("../expert_bias/contract.zig");

/// Unified dimensionless log-weight tolerance scale (`delta in [0, 2.0]`) for `--expert-cache-bias`.
pub const cache_bias_scale: expert_bias_preset.CacheBiasScale = expert_bias_preset.CacheBiasScale.unified;

pub const ExpertBiasSpec = struct {
    pub const descriptor: expert_bias_contract.BiasSpecDescriptor = .{
        .arch = "hy4flash",
        .supports_auto = true,
        .has_gap_sampler = true,
        .has_warmup_guard = true,
        .has_prefix_isolation = true,
        .preset_scale = cache_bias_scale,
    };

    pub fn routerScoreKind(cfg: *const Config) ?expert_bias_contract.RouterScoreKind {
        return if (cfg.expert_layout == .trellis_k4) .positive_score_with_bias else null;
    }
};

pub const expert_bias_token: expert_bias_contract.ExpertBiasToken = expert_bias_contract.bindModel(ExpertBiasSpec);

pub fn expertStream(config: *const Config) arch_config.ExpertStreamTraits {
    const stq = config.expert_layout == .trellis_k4;
    return .{ .prefetch = true, .stq_experts = stq, .tile_major = stq, .cache_bias = stq };
}

pub const memory_bill = struct {
    pub const envelope_arch: []const u8 = @import("hy4_plan.zig").envelope_arch;

    pub fn hasMtpTensors(catalog: *const @import("../checkpoint_catalog.zig").CheckpointCatalog) bool {
        return load.shipsHeadFromCatalog(catalog);
    }

    pub fn disableDrafter(config: *Config) void {
        config.stream_mtp_head = false;
    }

    pub const catalogResidentSplit = load.catalogResidentSplit;
};

pub const billing_traits: traits.BillingTraits = traits.make(traits.BillingTraits, .{
    .checkpoints_required = prefix.checkpointsRequired,
    .chunk_transient_floor = bill.chunkTransientFloor,
    .cooler_pipeline_scope = coolerPipelineScope,
    .engram_host_bytes = bill.engramCacheBytes,
    .ledger_terms = bill.ledgerTerms,
    .ledger_terms_env = bill.ledgerTermsEnv,
    .load_ships_head = load.shipsHead,
});

pub const kernel_traits: traits.KernelTraits = .{};

pub fn reconfigSeats(xfm: Model, n: u32) bool {
    if (n == 0 or n > config_file.max_concurrent_slots) return false;
    const m = hy4_state.ofConst(xfm).model orelse return true;
    if (m.plans orelse m.recorded) |p| {
        const cap: u32 = if (p.joined == 0) 1 else @intCast(@min(p.joined, config_file.max_concurrent_slots));
        if (n > cap) return false;
    }
    const max_seats = @import("../arch/prefix_controller.zig").max;
    const seats = config_file.resolvedSeatCount(&xfm.config, n, m.tp_shard != null, max_seats, config_file.prefixCacheSeatsEnv());
    m.setSeats(seats) catch return false;
    return true;
}

pub const runtime_traits: traits.RuntimeTraits = traits.make(traits.RuntimeTraits, .{
    .init = init,
    .deinit = deinit,
    .reset_cache = resetCache,
    .warmup = warmup,
    .follow_loop = followLoop,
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
    .macro_prefill_chunk_max = macroPrefillChunkMax,
    .forward_macro_prefill_ids = forwardMacroPrefillIds,
    .macro_prefill_captures = true,
    .serve_load_lines = flags.serve.loadLines,
    .load_weights = load.weights,
    .load_resident_bytes = load.residentLoadBytes,
    .load_follow_until_warm_done = followUntilWarmDone,
    .load_warm_ubench = load.warmUbench,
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
        .borrow_checkpoint = prefix.borrowCheckpoint,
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
        .solo_cost_priors = drafter.soloCostPriors,
    },
);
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

fn testReleaseModelConfig(json: []const u8) !Config {
    const c = try config_file.parseText(json);
    var mc: Config = .{};
    mc.model_type = "hy_v4_flash";
    mc.vocab_size = c.vocab;
    mc.stream_mtp_head = true;
    config_file.set(&mc, c);
    return mc;
}

fn testDummyLayer(dense: bool) @import("hy4_forward_types.zig").Layer {
    const hy4_types = @import("hy4_forward_types.zig");
    const empty_lin: hy4_types.Lin = .{ .w = api.none, .stq = null };
    const empty_mix: hy4_types.Mix = .{ .fn_ = api.none, .base = api.none, .scale = api.none };
    return .{
        .attn = .{
            .q_a = empty_lin,
            .q_a_norm = api.none,
            .q_b = empty_lin,
            .kv_a = empty_lin,
            .kv_a_norm = api.none,
            .kv_b = api.none,
            .gate = empty_lin,
            .o = empty_lin,
            .post_norm = api.none,
            .sinks = api.none,
        },
        .geometry = std.mem.zeroes(hy4_types.AttnGeometry),
        .indexer = null,
        .mix_attn = empty_mix,
        .mix_ffn = empty_mix,
        .input_norm = api.none,
        .post_norm = api.none,
        .ffn = if (dense)
            .{ .dense = .{ .sw = .{ .gate = empty_lin, .up = empty_lin, .down = empty_lin }, .post_norm = api.none } }
        else
            .{ .moe = .{
                .router = .{ .weight = api.none, .bias = api.none },
                .gate_up = api.none,
                .down = api.none,
                .lat_down = empty_lin,
                .lat_up = empty_lin,
                .shared = .{ .gate = empty_lin, .up = empty_lin, .down = empty_lin },
                .combine = api.none,
            } },
        .engram = null,
    };
}

fn testDummyModel(c: config_file.Config) @import("hy4_model.zig").Model {
    const hy4_types = @import("hy4_forward_types.zig");
    const empty_mix: hy4_types.Mix = .{ .fn_ = api.none, .base = api.none, .scale = api.none };
    var m: @import("hy4_model.zig").Model = .{
        .gpa = std.testing.allocator,
        .config = c,
        .s = .{ .ctx = null },
        .embed = api.none,
        .lm_head = api.none,
        .final_norm = api.none,
        .head_mix = empty_mix,
    };
    for (m.layers[0..c.layers], 0..) |*L, li| {
        L.* = testDummyLayer(li < c.dense_layers);
    }
    return m;
}

fn testDummyDrafter(stq_lc_out: bool) @import("hy4_dfly.zig").Drafter {
    const hy4_types = @import("hy4_forward_types.zig");
    const empty_lin: hy4_types.Lin = .{ .w = api.none, .stq = null };
    var lc_out = empty_lin;
    if (stq_lc_out) lc_out.stq = std.mem.zeroes(hy4_types.Bank);
    return .{
        .gpa = std.testing.allocator,
        .layers = &.{},
        .enorm = api.none,
        .hnorm = api.none,
        .eh_proj = empty_lin,
        .fusion_gate = api.none,
        .fusion_gate1 = api.none,
        .fusion_gate2 = api.none,
        .lc_embed_norm = api.none,
        .lc_hidden_norm = api.none,
        .lc_gate = empty_lin,
        .lc_up = empty_lin,
        .lc_down = empty_lin,
        .lc_out = lc_out,
        .lc_slot_scale = api.none,
        .lc_rank = 128,
        .conf_w = api.none,
        .conf_b = api.none,
        .final_norm = api.none,
        .sample_from_anchor = true,
    };
}

test "arch: memory_bill.disableDrafter preserves dfly.layers for --no-mtp skip and gates warm drafts (H2-1)" {
    const testing = std.testing;
    const kv_quant = @import("../kv_quant_config.zig");
    var mc = try testReleaseModelConfig(config_file.release_config);
    try testing.expect(try load.keptWith(config_file.ofPtr(&mc).?, false, false, true, "model.dfly_layers.0.self_attn.q_a_proj.weight"));

    const terms_on = bill.ledgerTerms(&mc, 8, 4096).?;
    mc.stream_mtp_head = true;
    memory_bill.disableDrafter(&mc);
    try testing.expect(!mc.stream_mtp_head);
    try testing.expect(!drafterOn(&mc));
    try testing.expectEqual(@as(u32, 5), config_file.ofPtr(&mc).?.dfly.layers);
    const terms_off = bill.ledgerTerms(&mc, 8, 4096).?;
    try testing.expect(terms_off.fixed < terms_on.fixed);
    try testing.expect(terms_off.points < terms_on.points);

    const kept = try load.keptWith(config_file.ofPtr(&mc).?, false, false, false, "model.dfly_layers.0.self_attn.q_a_proj.weight");
    try testing.expect(!kept);

    // Warm marker and pipeline scope must ignore `dfly.*` when drafter is disabled.
    const scope0 = coolerPipelineScope(&mc);
    const m0 = archWarmMarker(scope0, &mc, 16, kv_quant.KVQuantConfig.symI8(), null);
    config_file.ofMut(&mc).?.dfly.draft = 3;
    config_file.ofMut(&mc).?.dfly.logit_correction_rank = 64;
    const scope1 = coolerPipelineScope(&mc);
    const m1 = archWarmMarker(scope1, &mc, 16, kv_quant.KVQuantConfig.symI8(), null);
    try testing.expectEqualSlices(u8, &scope0, &scope1);
    try testing.expectEqualSlices(u8, &m0, &m1);
}

test "arch: VisionEncodeKey, visionCodecOfBlocks/Weights, and envelopeKeyFor differentiate BF16 vs FAST8 vs mixed vision codec (H2-2a)" {
    const testing = std.testing;
    const hy4_plan = @import("hy4_plan.zig");
    const hy4_types = @import("hy4_forward_types.zig");
    const kv_quant = @import("../kv_quant_config.zig");
    const manifest = @import("../pipeline_manifest.zig");
    const c = try config_file.parseText(config_file.release_config);
    const v = c.vision.?;
    const max_patches: u64 = config_file.vision_max_pixels / (v.patch * v.patch);
    const max_bf16 = bill.encodeArenaBytesFor(&c, v, max_patches, .bf16);
    const max_fast8 = bill.encodeArenaBytesFor(&c, v, max_patches, .fast8);
    // Chunked ViT encode keeps full 4.19MP arena well under 1.2 GiB (down from ~2.8+ GiB).
    try testing.expect(max_bf16 > 0 and max_bf16 < (1200 << 20));
    try testing.expect(max_fast8 > 0 and max_fast8 < (1200 << 20));
    // Small grids (probed by hy4_encode_plan.probeGrids) still differentiate BF16 vs FAST8 linear scratch.
    const small_bf16 = bill.encodeArenaBytesFor(&c, v, 64, .bf16);
    const small_fast8 = bill.encodeArenaBytesFor(&c, v, 64, .fast8);
    try testing.expect(small_bf16 != small_fast8);
    try testing.expect(@hasField(hy4_plan.VisionEncodeKey, "codec"));
    try testing.expect(@hasField(hy4_plan.VisionEncodeKey, "mlp_rows"));

    // Verify both pre-load (`visionCodecOfWeights`) and post-load (`visionCodecOfBlocks`) codec derivation.
    try testing.expectEqual(@as(u8, 0), visionCodecOfWeights(2, null));
    try testing.expectEqual(@as(u8, 0), visionCodecOfBlocks(&.{}));
    const s = api.stream();
    const enter = api.enter(s);
    defer enter.end();
    const a_bf16 = try api.zeros(&.{ 1, 1 }, .bfloat16);
    defer api.free(a_bf16);
    const a_i8 = try api.zeros(&.{ 1, 1 }, .int8);
    defer api.free(a_i8);
    const makeBlock = struct {
        fn f(q: api.Arr, other: api.Arr) hy4_types.VisionBlock {
            var b = std.mem.zeroes(hy4_types.VisionBlock);
            b.q = .{ .w = q };
            b.k = .{ .w = other };
            b.v = .{ .w = other };
            b.o = .{ .w = other };
            b.fc1 = .{ .w = other };
            b.fc2 = .{ .w = other };
            return b;
        }
    }.f;
    try testing.expectEqual(@as(u8, 0), visionCodecOfBlocks(&.{makeBlock(a_bf16, a_bf16)}));
    try testing.expectEqual(@as(u8, 1), visionCodecOfBlocks(&.{makeBlock(a_i8, a_i8)}));
    try testing.expectEqual(@as(u8, 2), visionCodecOfBlocks(&.{makeBlock(a_i8, a_bf16)}));

    const suffixes = [_][]const u8{
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.dense_h_to_4h.weight",
        "mlp.dense_4h_to_h.weight",
    };
    for ([_]u8{ 0, 1, 2 }) |want| {
        var w = trunk.Weights.init(testing.allocator);
        defer w.deinit();
        var nbuf: [96]u8 = undefined;
        for (0..2) |li| {
            for (suffixes, 0..) |sfx, si| {
                const name = try std.fmt.bufPrint(&nbuf, "vit.layers.{d}.{s}", .{ li, sfx });
                const key = try testing.allocator.dupe(u8, name);
                errdefer testing.allocator.free(key);
                const dt: api.Dtype = if (want == 1 or (want == 2 and li == 1 and si == 0)) .int8 else .bfloat16;
                const arr = try api.zeros(&.{ 1, 1 }, dt);
                errdefer api.free(arr);
                try w.map.put(key, arr);
            }
        }
        try testing.expectEqual(want, visionCodecOfWeights(2, &w));
    }

    var m = testDummyModel(c);
    const mk: manifest.Key = .{ .build = @splat('a'), .scope = @splat('b') };
    const k_bf16 = hy4_plan.envelopeKeyFor(mk, &m, 4096, null, kv_quant.KVQuantConfig.symI8(), true, max_patches, 512, 0, 16, false);
    const k_fast8 = hy4_plan.envelopeKeyFor(mk, &m, 4096, null, kv_quant.KVQuantConfig.symI8(), true, max_patches, 512, 1, 16, false);
    const k_mixed = hy4_plan.envelopeKeyFor(mk, &m, 4096, null, kv_quant.KVQuantConfig.symI8(), true, max_patches, 512, 2, 16, false);
    try testing.expect(!std.mem.eql(u8, &k_bf16, &k_fast8));
    try testing.expect(!std.mem.eql(u8, &k_bf16, &k_mixed));
    try testing.expect(!std.mem.eql(u8, &k_fast8, &k_mixed));
}

test "arch: coolerPipelineScope differentiates BF16 vs sym_i8_row Engram and active DFly2.1 geometry (H2-2b-scope)" {
    const testing = std.testing;
    const mc_bf16 = try testReleaseModelConfig(config_file.release_config);
    const mc_i8 = try testReleaseModelConfig("{\"engram_tables\":\"sym_i8_row\"," ++ config_file.release_config[1..]);
    try testing.expect(!config_file.ofPtr(&mc_bf16).?.engram.sym_i8_row);
    try testing.expect(config_file.ofPtr(&mc_i8).?.engram.sym_i8_row);

    const scope_bf16 = coolerPipelineScope(&mc_bf16);
    const scope_i8 = coolerPipelineScope(&mc_i8);
    try testing.expect(!std.mem.eql(u8, &scope_bf16, &scope_i8));

    var mc_rank = mc_bf16;
    config_file.ofMut(&mc_rank).?.dfly.logit_correction_rank = 64;
    try testing.expect(!std.mem.eql(u8, &scope_bf16, &coolerPipelineScope(&mc_rank)));

    var mc_lc_inter = mc_bf16;
    config_file.ofMut(&mc_lc_inter).?.dfly.logit_correction_intermediate_size = 1536;
    try testing.expect(!std.mem.eql(u8, &scope_bf16, &coolerPipelineScope(&mc_lc_inter)));

    var mc_anchor = mc_bf16;
    config_file.ofMut(&mc_anchor).?.dfly.sample_from_anchor = false;
    try testing.expect(!std.mem.eql(u8, &scope_bf16, &coolerPipelineScope(&mc_anchor)));
}

test "arch: hy4_plan.envelopeKeyFor differentiates BF16 vs sym_i8_row and disk vs resident Engram (H2-2b-env)" {
    const testing = std.testing;
    const hy4_plan = @import("hy4_plan.zig");
    const hy4_types = @import("hy4_forward_types.zig");
    const engram_types = @import("../engram_types.zig");
    const kv_quant = @import("../kv_quant_config.zig");
    const manifest = @import("../pipeline_manifest.zig");
    const c_bf16 = try config_file.parseText(config_file.release_config);
    const c_i8 = try config_file.parseText("{\"engram_tables\":\"sym_i8_row\"," ++ config_file.release_config[1..]);

    var m_bf16 = testDummyModel(c_bf16);
    m_bf16.hash = std.mem.zeroes(engram_types.Hash);
    var m_i8 = testDummyModel(c_i8);
    m_i8.hash = std.mem.zeroes(engram_types.Hash);

    const mk: manifest.Key = .{ .build = @splat('a'), .scope = @splat('b') };
    const k_bf16 = hy4_plan.envelopeKeyFor(mk, &m_bf16, 4096, null, kv_quant.KVQuantConfig.symI8(), false, 0, 0, 0, 16, false);
    const k_i8 = hy4_plan.envelopeKeyFor(mk, &m_i8, 4096, null, kv_quant.KVQuantConfig.symI8(), false, 0, 0, 0, 16, false);
    try testing.expect(!std.mem.eql(u8, &k_bf16, &k_i8));

    // Disk-backed vs resident Engram store must also produce distinct keys.
    var store_res = [_]hy4_types.EngramW{std.mem.zeroes(hy4_types.EngramW)};
    store_res[0].disk = null;
    var store_disk = [_]hy4_types.EngramW{std.mem.zeroes(hy4_types.EngramW)};
    store_disk[0].disk = .{
        .fd = -1,
        .rows = 16,
        .head_dim = 96,
        .w_off = 0,
        .s_off = 0,
        .sdim = 0,
        .w_row = 192,
    };
    m_bf16.engram_store = &store_res;
    const k_res = hy4_plan.envelopeKeyFor(mk, &m_bf16, 4096, null, kv_quant.KVQuantConfig.symI8(), false, 0, 0, 0, 16, false);
    m_bf16.engram_store = &store_disk;
    const k_disk_bf16 = hy4_plan.envelopeKeyFor(mk, &m_bf16, 4096, null, kv_quant.KVQuantConfig.symI8(), false, 0, 0, 0, 16, false);
    store_disk[0].disk.?.w_row = 98; // sym_i8_row encoding
    const k_disk_i8 = hy4_plan.envelopeKeyFor(mk, &m_bf16, 4096, null, kv_quant.KVQuantConfig.symI8(), false, 0, 0, 0, 16, false);
    try testing.expect(!std.mem.eql(u8, &k_res, &k_disk_bf16));
    try testing.expect(!std.mem.eql(u8, &k_disk_bf16, &k_disk_i8));
}

test "arch: hy4_plan.envelopeKeyFor and warm marker differentiate BF16 fused vs STQ materialized DFly2.1 lc_out (H2-2c)" {
    const testing = std.testing;
    const hy4_plan = @import("hy4_plan.zig");
    const kv_quant = @import("../kv_quant_config.zig");
    const manifest = @import("../pipeline_manifest.zig");
    const c = try config_file.parseText(config_file.release_config);
    var m = testDummyModel(c);

    const d_bf16 = testDummyDrafter(false);
    const d_stq = testDummyDrafter(true);

    const mk: manifest.Key = .{ .build = @splat('a'), .scope = @splat('b') };
    const k_bf16 = hy4_plan.envelopeKeyFor(mk, &m, 4096, &d_bf16, kv_quant.KVQuantConfig.symI8(), false, 0, 0, 0, 16, false);
    const k_stq = hy4_plan.envelopeKeyFor(mk, &m, 4096, &d_stq, kv_quant.KVQuantConfig.symI8(), false, 0, 0, 0, 16, false);
    try testing.expect(!std.mem.eql(u8, &k_bf16, &k_stq));

    const mc = try testReleaseModelConfig(config_file.release_config);
    const scope = coolerPipelineScope(&mc);
    const wm_bf16 = archWarmMarkerFor(scope, &mc, null, 16, kv_quant.KVQuantConfig.symI8(), null, hy4_plan.drafterBanksHash(&d_bf16));
    const wm_stq = archWarmMarkerFor(scope, &mc, null, 16, kv_quant.KVQuantConfig.symI8(), null, hy4_plan.drafterBanksHash(&d_stq));
    try testing.expect(!std.mem.eql(u8, &wm_bf16, &wm_stq));
}

test "arch: hy4_plan.groupWidthTemplates reaches DFly2.1 width 8 without truncating across all (slots, draft, joined) (H2-3b)" {
    const testing = std.testing;
    const hy4_plan = @import("hy4_plan.zig");
    const planner = @import("../spec/planner.zig");
    var templates: [hy4_plan.max_group_templates][planner.max_rows]u16 = undefined;
    const n_tpl = hy4_plan.groupWidthTemplates(7, 16, 2, &templates);
    const hi = [_]planner.UnitProb{
        planner.UnitProb.clamp(0.99),
        planner.UnitProb.clamp(0.99),
        planner.UnitProb.clamp(0.99),
        planner.UnitProb.clamp(0.99),
        planner.UnitProb.clamp(0.99),
        planner.UnitProb.clamp(0.99),
        planner.UnitProb.clamp(0.99),
    };
    const none = [_]planner.UnitProb{};
    var perm = [_]usize{ 0, 1 };
    const picked = planner.pickPlannedTemplate(
        2,
        templates[0..n_tpl],
        null,
        &perm,
        &.{ 1, 1 },
        &.{ 8, 1 },
        &.{ &hi, &none },
        20.0,
        2.5,
        true,
    ) orelse return error.NoTemplatePicked;
    try testing.expectEqual(@as(u16, 8), templates[picked][0]);

    // Verify 4-slot joined=32 includes `{8, 8, 8, 1}` (sum=25 <= 32).
    const n4 = hy4_plan.groupWidthTemplates(7, 32, 4, &templates);
    var found_8881 = false;
    for (templates[0..n4]) |tpl| {
        if (std.mem.eql(u16, tpl[0..4], &.{ 8, 8, 8, 1 })) {
            found_8881 = true;
            break;
        }
    }
    try testing.expect(found_8881);

    // Exhaustive sweep: every slots=1..16, draft=1..7, joined=1..64 stays strictly below
    // `max_group_templates` (proving zero silent truncation in `TemplateList.add`) and valid.
    for (1..8) |draft| {
        const cap_w = @min(draft + 1, 8);
        for (1..65) |joined| {
            for (1..17) |slots| {
                const count = hy4_plan.groupWidthTemplates(draft, joined, slots, &templates);
                try testing.expect(count < hy4_plan.max_group_templates);
                for (templates[0..count]) |tpl| {
                    var sum: usize = 0;
                    var any_multi = false;
                    for (0..slots) |k| {
                        const w = tpl[k];
                        try testing.expect(w >= 1 and w <= cap_w);
                        if (k > 0) try testing.expect(w <= tpl[k - 1]);
                        if (w >= 2) any_multi = true;
                        sum += w;
                    }
                    try testing.expect(any_multi);
                    try testing.expect(sum <= joined);
                }
            }
        }
    }
}

test "arch: hy4_model.Model.snapshotKvQuant scans all layers for sym_i8_gs16 scales (H2-4)" {
    const testing = std.testing;
    const hy4_model = @import("hy4_model.zig");
    const hy4_kv = @import("hy4_kv.zig");
    const kv_quant = @import("../kv_quant_config.zig");
    const c = try config_file.parseText(config_file.release_config);
    try testing.expectEqual(config_file.LayerKind.sparse, c.kinds[0]);
    try testing.expectEqual(config_file.LayerKind.sliding, c.kinds[2]);

    const sentinel: api.Arr = .{ .ctx = @ptrFromInt(0x10) };

    // 1. At pos == 0 under sym_i8_gs16, sparse layer 0 has null arrays while sliding layers hold c_scales (`row[2]`).
    var sym_pos0: [config_file.max_layers][hy4_kv.point_arrays]?api.Arr = @splat(@splat(null));
    for (0..c.layers) |l| if (c.kinds[l] == .sliding) {
        sym_pos0[l][0] = sentinel;
        sym_pos0[l][2] = sentinel;
    };
    try testing.expectEqual(kv_quant.KVQuantConfig.symI8(), hy4_model.Model.snapshotKvQuant(sym_pos0[0..c.layers], .dense));

    // 2. At pos == 0 with all-sparse layers (all null), falls back to caller's fallback config.
    const empty_snap: [config_file.max_layers][hy4_kv.point_arrays]?api.Arr = @splat(@splat(null));
    try testing.expectEqual(kv_quant.KVQuantConfig.symI8(), hy4_model.Model.snapshotKvQuant(empty_snap[0..c.layers], .engine_default));
    try testing.expectEqual(kv_quant.KVQuantConfig.dense, hy4_model.Model.snapshotKvQuant(empty_snap[0..c.layers], .dense));

    // 3. At pos > 0 under sym_i8_gs16, sparse layer 0 holds `row[0]` and `row[2]`.
    var sym_posn: [config_file.max_layers][hy4_kv.point_arrays]?api.Arr = @splat(@splat(null));
    sym_posn[0][0] = sentinel;
    sym_posn[0][2] = sentinel;
    try testing.expectEqual(kv_quant.KVQuantConfig.symI8(), hy4_model.Model.snapshotKvQuant(sym_posn[0..c.layers], .dense));

    // 4. At pos > 0 under dense BF16: `row[0] != null`, all `row[2] == null`.
    var dense_snap: [config_file.max_layers][hy4_kv.point_arrays]?api.Arr = @splat(@splat(null));
    dense_snap[0][0] = sentinel;
    dense_snap[2][0] = sentinel;
    try testing.expectEqual(kv_quant.KVQuantConfig.dense, hy4_model.Model.snapshotKvQuant(dense_snap[0..c.layers], .engine_default));

    // 5. Empty slice returns fallback.
    try testing.expectEqual(kv_quant.KVQuantConfig.symI8(), hy4_model.Model.snapshotKvQuant(&.{}, .engine_default));
    try testing.expectEqual(kv_quant.KVQuantConfig.dense, hy4_model.Model.snapshotKvQuant(&.{}, .dense));
}

test "arch: reconfigSeats enforces 1..max_concurrent_slots, joined plan bounds, and seats-in-use guard" {
    const testing = std.testing;
    const hy4_plan = @import("hy4_plan.zig");
    const kv_quant = @import("../kv_quant_config.zig");
    const c = try config_file.parseText(config_file.release_config);
    var m = testDummyModel(c);
    defer {
        for (m.seats) |*seat| seat.req.deinit();
        if (m.seats.len > 0) testing.allocator.free(m.seats);
    }

    var xfm: Trunk = .{
        .allocator = testing.allocator,
        .config = .{ .model_type = "hy_v4_flash" },
        .cache = undefined,
        .s = .{ .ctx = null },
    };
    hy4_state.of(&xfm).model = &m;
    defer hy4_state.of(&xfm).model = null;

    // Zero and past max_concurrent_slots are always rejected.
    try testing.expect(!reconfigSeats(&xfm, 0));
    try testing.expect(!reconfigSeats(&xfm, config_file.max_concurrent_slots + 1));

    // Unplanned model allows 1..max_concurrent_slots.
    try testing.expect(reconfigSeats(&xfm, 4));
    try testing.expectEqual(@as(usize, 4), m.seats.len);
    try testing.expect(reconfigSeats(&xfm, config_file.max_concurrent_slots));
    try testing.expectEqual(config_file.max_concurrent_slots, m.seats.len);

    // Solo plan (joined == 0) permits only 1 seat and rejects >= 2.
    var plan: hy4_plan.Plans = .{ .gpa = testing.allocator, .reach = 4096, .joined = 0, .kv = kv_quant.KVQuantConfig.symI8() };
    m.plans = &plan;
    try testing.expect(reconfigSeats(&xfm, 1));
    try testing.expectEqual(@as(usize, 1), m.seats.len);
    try testing.expect(!reconfigSeats(&xfm, 2));
    try testing.expectEqual(@as(usize, 1), m.seats.len);

    // Joined plan capped at 8 rows allows up to 8 and rejects 9.
    plan.joined = 8;
    try testing.expect(reconfigSeats(&xfm, 8));
    try testing.expectEqual(@as(usize, 8), m.seats.len);
    try testing.expect(!reconfigSeats(&xfm, 9));
    try testing.expectEqual(@as(usize, 8), m.seats.len);

    // Joined plan > max_concurrent_slots (e.g. 32 on NAX) clamps seat cap to max_concurrent_slots (16).
    plan.joined = 32;
    try testing.expect(reconfigSeats(&xfm, config_file.max_concurrent_slots));
    try testing.expectEqual(config_file.max_concurrent_slots, m.seats.len);
    try testing.expect(!reconfigSeats(&xfm, config_file.max_concurrent_slots + 1));

    // Also enforced when only `recorded` is populated (pre-planBuild).
    m.plans = null;
    m.recorded = &plan;
    plan.joined = 4;
    try testing.expect(!reconfigSeats(&xfm, 5));
    try testing.expect(reconfigSeats(&xfm, 4));
    try testing.expectEqual(@as(usize, 4), m.seats.len);

    // Parked conversation on any seat refuses refit without dropping existing seats.
    m.seats[0].req.pos = 1;
    try testing.expect(!reconfigSeats(&xfm, 2));
    try testing.expectEqual(@as(usize, 4), m.seats.len);
    m.seats[0].req.pos = 0;

    // With byte-budgeted RAM prefix cache enabled (`--prefix-cache-mem > 0`), reconfigSeats
    // preserves the decoupled LRU seat pool while still enforcing `n <= plan.joined`.
    xfm.config.prefix_cache.plan.ram = .{ .enabled = true, .bytes = 4 << 30, .source = .flag };
    plan.joined = 8;
    try testing.expect(!reconfigSeats(&xfm, 9));
    try testing.expect(reconfigSeats(&xfm, 4));
    try testing.expectEqual(config_file.resolvedSeatCount(&xfm.config, 4, false, @import("../arch/prefix_controller.zig").max, config_file.prefixCacheSeatsEnv()), m.seats.len);
    try testing.expect(reconfigSeats(&xfm, 1));
    try testing.expectEqual(@as(usize, 1), m.seats.len);
    // Uncapped RAM (`bytes == 0`) or disabled RAM never decouples past `n`.
    xfm.config.prefix_cache.plan.ram = .{ .enabled = true, .bytes = 0, .source = .flag };
    try testing.expect(reconfigSeats(&xfm, 4));
    try testing.expectEqual(@as(usize, 4), m.seats.len);
}

test "arch: V3-04 trunkRatesHash, envelopeKeyFor, and archWarmMarkerFor cover all trunk banks, lm_head_stq, and embed" {
    const testing = std.testing;
    const hy4_plan = @import("hy4_plan.zig");
    const hy4_model = @import("hy4_model.zig");
    const hy4_types = @import("hy4_forward_types.zig");
    const kv_quant = @import("../kv_quant_config.zig");
    const manifest = @import("../pipeline_manifest.zig");
    const c = try config_file.parseText(config_file.release_config);
    const mc = try testReleaseModelConfig(config_file.release_config);
    const scope = coolerPipelineScope(&mc);
    const mk: manifest.Key = .{ .build = @splat('a'), .scope = @splat('b') };
    const kv = kv_quant.KVQuantConfig.symI8();

    const m = try testing.allocator.create(hy4_model.Model);
    defer testing.allocator.destroy(m);
    m.* = testDummyModel(c);

    const base_h = hy4_plan.trunkRatesHash(m);
    const base_env = hy4_plan.envelopeKeyFor(mk, m, 4096, null, kv, false, 0, 0, 0, 16, false);
    const base_wm = archWarmMarkerFor(scope, &mc, null, 16, kv, base_h, null);
    const dummy_bank = std.mem.zeroes(hy4_types.Bank);

    const checkDiff = struct {
        fn run(
            model_ptr: *const hy4_model.Model,
            mk_in: manifest.Key,
            scope_in: [16]u8,
            mc_in: *const Config,
            kv_in: kv_quant.KVQuantConfig,
            bh: [16]u8,
            benv: [32]u8,
            bwm: [16]u8,
        ) !void {
            const h = hy4_plan.trunkRatesHash(model_ptr);
            const ek = hy4_plan.envelopeKeyFor(mk_in, model_ptr, 4096, null, kv_in, false, 0, 0, 0, 16, false);
            const wm = archWarmMarkerFor(scope_in, mc_in, null, 16, kv_in, h, null);
            try testing.expect(!std.mem.eql(u8, &bh, &h));
            try testing.expect(!std.mem.eql(u8, &benv, &ek));
            try testing.expect(!std.mem.eql(u8, &bwm, &wm));
        }
    }.run;

    // Top-level lm_head_stq, embed_gpu, and embed_gather (including rate change).
    m.lm_head_stq = dummy_bank;
    try checkDiff(m, mk, scope, &mc, kv, base_h, base_env, base_wm);
    m.lm_head_stq = null;

    m.embed_gpu = .{ .bank = dummy_bank };
    try checkDiff(m, mk, scope, &mc, kv, base_h, base_env, base_wm);
    m.embed_gpu = null;

    m.embed_gather = .{
        .words = &.{},
        .suh = &.{},
        .svh = &.{},
        .dim = 0,
        .vocab = 0,
        .n = 3,
        .dec = dummy_bank.dec,
    };
    try checkDiff(m, mk, scope, &mc, kv, base_h, base_env, base_wm);
    const h_eg3 = hy4_plan.trunkRatesHash(m);
    const env_eg3 = hy4_plan.envelopeKeyFor(mk, m, 4096, null, kv, false, 0, 0, 0, 16, false);
    const wm_eg3 = archWarmMarkerFor(scope, &mc, null, 16, kv, h_eg3, null);
    m.embed_gather.?.n = 4;
    try checkDiff(m, mk, scope, &mc, kv, h_eg3, env_eg3, wm_eg3);
    m.embed_gather = null;

    // All 5 attention linear banks on layer 0.
    inline for (.{ "q_a", "q_b", "kv_a", "gate", "o" }) |field| {
        @field(m.layers[0].attn, field).stq = dummy_bank;
        try checkDiff(m, mk, scope, &mc, kv, base_h, base_env, base_wm);
        @field(m.layers[0].attn, field).stq = null;
    }

    // All 3 dense FFN linear banks on layer 0 (`dense_layers == 1`).
    inline for (.{ "gate", "up", "down" }) |field| {
        @field(m.layers[0].ffn.dense.sw, field).stq = dummy_bank;
        try checkDiff(m, mk, scope, &mc, kv, base_h, base_env, base_wm);
        @field(m.layers[0].ffn.dense.sw, field).stq = null;
    }

    // All 5 MoE trunk linear banks on layer 1 (`lat_down`, `lat_up`, `shared.{gate,up,down}`).
    inline for (.{ "lat_down", "lat_up" }) |field| {
        @field(m.layers[1].ffn.moe, field).stq = dummy_bank;
        try checkDiff(m, mk, scope, &mc, kv, base_h, base_env, base_wm);
        @field(m.layers[1].ffn.moe, field).stq = null;
    }
    inline for (.{ "gate", "up", "down" }) |field| {
        @field(m.layers[1].ffn.moe.shared, field).stq = dummy_bank;
        try checkDiff(m, mk, scope, &mc, kv, base_h, base_env, base_wm);
        @field(m.layers[1].ffn.moe.shared, field).stq = null;
    }
}

test "arch: V3-05 hy4_kv.restoreEnd is atomic on layer mismatch or OOM and checks sliding buffers" {
    const testing = std.testing;
    const hy4_kv = @import("hy4_kv.zig");
    const hy4_model = @import("hy4_model.zig");
    const hy4_types = @import("hy4_forward_types.zig");
    const kv_quant = @import("../kv_quant_config.zig");
    const row_store = @import("../row_store.zig");
    const expectError = @import("../test_expect.zig").expectError;

    var c = try config_file.parseText(config_file.release_config);
    c.layers = 2;
    c.window = 8;
    c.indexer.group = 4;

    const layers = try testing.allocator.create([config_file.max_layers]hy4_types.Layer);
    defer testing.allocator.destroy(layers);
    layers[0] = testDummyLayer(true);
    layers[0].indexer = null; // sliding
    layers[1] = testDummyLayer(false);
    layers[1].indexer = std.mem.zeroes(hy4_types.Indexer); // sparse

    const env: hy4_kv.KvEnv = .{
        .gpa = testing.allocator,
        .config = c,
        .s = .{ .ctx = null },
        .layers = layers,
        .head_mix = .{ .fn_ = api.none, .base = api.none, .scale = api.none },
        .keep_hidden = false,
        .token_map = &.{},
    };
    const sentinel: api.Arr = .{ .ctx = @ptrFromInt(0x10) };

    const req = try testing.allocator.create(hy4_model.Request);
    defer testing.allocator.destroy(req);
    req.* = .{ .gpa = testing.allocator, .kv = kv_quant.KVQuantConfig.symI8() };
    defer req.history.deinit(testing.allocator);
    req.state[0] = .{ .sliding = .{ .c = sentinel, .k_pe = sentinel, .c_scales = sentinel, .ring = 0 } };

    var sparse_rows = row_store.Store.init(&.{}, hy4_kv.rows_grow_div);
    sparse_rows.cap = 16;
    sparse_rows.used = 0;
    var sparse_pooled = row_store.Store.init(&.{}, hy4_kv.rows_grow_div);
    sparse_pooled.cap = 8;
    sparse_pooled.used = 0;
    req.state[1] = .{ .sparse = .{ .rows = sparse_rows, .pooled = sparse_pooled } };

    const ids = [_]u32{ 1, 2, 3, 4 };

    // 1. Mismatch on layer 1 must NOT mutate layer 0 (`ring` stays 0, `pos` stays 0).
    const bad_layer1 = [_][hy4_kv.point_arrays]usize{
        .{ 8, 8, 8, 0, 0 },
        .{ 99, 4, 4, 1, 0 },
    };
    try expectError(error.Hy4PointMismatch, hy4_kv.restoreEnd(env, req.kvMut(), 4, &ids, &bad_layer1));
    try testing.expectEqual(@as(c_int, 0), req.state[0].sliding.ring);
    try testing.expectEqual(@as(usize, 0), req.pos);
    try testing.expectEqual(@as(usize, 0), req.history.items.len);

    // 2. Null sliding buffer (`c`, `k_pe`, or `c_scales` when scaled) must be rejected without mutating anything.
    const good_rows = [_][hy4_kv.point_arrays]usize{
        .{ 8, 8, 8, 0, 0 },
        .{ 4, 4, 4, 1, 0 },
    };
    req.state[0].sliding.c = null;
    try expectError(error.Hy4PointMismatch, hy4_kv.restoreEnd(env, req.kvMut(), 4, &ids, &good_rows));
    try testing.expectEqual(@as(c_int, 0), req.state[0].sliding.ring);
    try testing.expectEqual(@as(usize, 0), req.state[1].sparse.rows.?.used);
    req.state[0].sliding.c = sentinel;

    req.state[0].sliding.k_pe = null;
    try expectError(error.Hy4PointMismatch, hy4_kv.restoreEnd(env, req.kvMut(), 4, &ids, &good_rows));
    try testing.expectEqual(@as(c_int, 0), req.state[0].sliding.ring);
    req.state[0].sliding.k_pe = sentinel;

    req.state[0].sliding.c_scales = null;
    try expectError(error.Hy4PointMismatch, hy4_kv.restoreEnd(env, req.kvMut(), 4, &ids, &good_rows));
    try testing.expectEqual(@as(c_int, 0), req.state[0].sliding.ring);
    req.state[0].sliding.c_scales = sentinel;

    // 3. OOM during history reservation must NOT mutate any layer or `pos`.
    var fail_state = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    req.gpa = fail_state.allocator();
    try expectError(error.OutOfMemory, hy4_kv.restoreEnd(env, req.kvMut(), 4, &ids, &good_rows));
    try testing.expectEqual(@as(c_int, 0), req.state[0].sliding.ring);
    try testing.expectEqual(@as(usize, 0), req.state[1].sparse.rows.?.used);
    try testing.expectEqual(@as(usize, 0), req.state[1].sparse.pooled.?.used);
    try testing.expectEqual(@as(usize, 0), req.pos);
    try testing.expectEqual(@as(usize, 0), req.history.items.len);

    // 4. Valid call commits all layers, `pos`, and `history`.
    req.gpa = testing.allocator;
    try hy4_kv.restoreEnd(env, req.kvMut(), 4, &ids, &good_rows);
    try testing.expectEqual(@as(c_int, 4), req.state[0].sliding.ring);
    try testing.expectEqual(@as(usize, 4), req.state[1].sparse.rows.?.used);
    try testing.expectEqual(@as(usize, 1), req.state[1].sparse.pooled.?.used);
    try testing.expectEqual(@as(usize, 4), req.pos);
    try testing.expectEqualSlices(u32, &ids, req.history.items);
}

test "arch: V3-15/V3-31 vision encodeHeldBytes and media imageRows/scratchBytes guard overflow and merge==0" {
    const testing = std.testing;
    const hy4_vision = @import("hy4_forward_call.zig").vision;
    const expectError = @import("../test_expect.zig").expectError;

    const mc = try testReleaseModelConfig(config_file.release_config);
    const v = config_file.ofPtr(&mc).?.vision.?;

    // V3-15: oversized patch grids (pool class >= 352, >512 GiB attention score sheet at attn_query_rows=128)
    // and overflows return error.Overflow / maxInt(u64) without panic.
    const overflow_patches: u64 = 67_108_868;
    try expectError(error.Overflow, hy4_vision.encodeHeldBytes(v, hy4_vision.attn_query_rows, overflow_patches / v.merge, v.merge));
    try expectError(error.Overflow, hy4_vision.encodeHeldBytes(v, hy4_vision.attn_query_rows, std.math.maxInt(u32), std.math.maxInt(u32)));
    try expectError(error.Overflow, hy4_vision.encodeHeldBytes(v, 0, 32, 32));
    try testing.expectEqual(std.math.maxInt(u64), media.scratchBytes(&mc, overflow_patches));
    try testing.expectEqual(std.math.maxInt(u64), media.scratchBytes(&mc, std.math.maxInt(u32)));
    try testing.expectEqual(std.math.maxInt(u64), media.scratchBytes(&mc, std.math.maxInt(u64)));

    // V3-31: media.imageRows guards merge == 0 without divide-by-zero or u32 overflow.
    try testing.expectEqual(@as(usize, 8 * (12 + 1)), media.imageRows(0, 8, 12));
    try testing.expectEqual(@as(usize, 4 * (6 + 1)), media.imageRows(2, 8, 12));
    const max_u32: usize = std.math.maxInt(u32);
    try testing.expectEqual(max_u32 * (max_u32 + 1), media.imageRows(0, std.math.maxInt(u32), std.math.maxInt(u32)));
}

test "hy4 arch TpModelSpec binds comptime tp_arch_token, specProfile, and validates Bucket 0" {
    const testing = std.testing;
    try testing.expect(tp_arch_token.isValid());
    try testing.expectEqualStrings("hy4flash", tp_arch_token.arch_name);
    try testing.expectEqual(tp_mod.Locality.rank0_local, tp_arch_token.drafter_locality);
    try testing.expectEqual(tp_mod.Locality.rank0_local, tp_arch_token.head_locality);
    try testing.expect(tp_arch_token.spec_capable);
    var mc = try testReleaseModelConfig(config_file.release_config);
    mc.expert_layout = .trellis_k4;
    const wg = TpModelSpec.wireGeometry(&mc);
    try testing.expectEqual(@as(u32, 6144), wg.max_row_bytes);
    try testing.expectEqual(@as(usize, 80), wg.rdmaZeroCreditMaxRows());
    try wg.validateBucket0(hy4_tp.bucket0_bytes);
    const desc = TpModelSpec.specProfile(&mc, .tp2);
    try testing.expectEqual(tp_mod.CodecKind.stq_trellis, desc.codec);
    try testing.expectEqual(@as(usize, 80), desc.cost_policy.resident.rdma_zero_credit_max_rows);
}

test "hy4 arch: soloAttnRoute routes solo KV8 past window/thr to steelDirect AMX and keeps short context fused" {
    const testing = std.testing;
    const hy4_model = @import("hy4_model.zig");
    const kv_quant = @import("../kv_quant_config.zig");
    const kv8 = kv_quant.KVQuantConfig.symI8();
    const bf16 = kv_quant.KVQuantConfig.dense;
    const win_w: c_int = 512;
    const thr_d: c_int = 2048;

    // 1. Sliding layers past window (4k & 32k, t=1 plain and t=8 DFly2.1 verify): BOTH kv8 and bf16 take direct_sliding (AMX).
    try testing.expectEqual(hy4_model.SoloAttnRoute.direct_sliding, hy4_model.soloAttnRoute(kv8, false, 1, 4096, 4097, win_w, 0, true, true));
    try testing.expectEqual(hy4_model.SoloAttnRoute.direct_sliding, hy4_model.soloAttnRoute(kv8, false, 8, 4096, 4104, win_w, 0, true, true));
    try testing.expectEqual(hy4_model.SoloAttnRoute.direct_sliding, hy4_model.soloAttnRoute(kv8, false, 8, 32768, 32776, win_w, 0, true, true));
    try testing.expectEqual(hy4_model.SoloAttnRoute.direct_sliding, hy4_model.soloAttnRoute(kv8, false, 1, 512, 513, win_w, 0, true, true));
    try testing.expectEqual(hy4_model.SoloAttnRoute.direct_sliding, hy4_model.soloAttnRoute(kv8, false, 2, 512, 514, win_w, 0, true, true));
    try testing.expectEqual(hy4_model.SoloAttnRoute.direct_sliding, hy4_model.soloAttnRoute(bf16, false, 8, 4096, 4104, win_w, 0, true, true));

    // 2. Sparse layers past thr=2048 (4k & 32k, t=1 and t=8): BOTH kv8 and bf16 take direct_sparse (AMX).
    try testing.expectEqual(hy4_model.SoloAttnRoute.direct_sparse, hy4_model.soloAttnRoute(kv8, true, 1, 2048, 2049, win_w, thr_d, true, true));
    try testing.expectEqual(hy4_model.SoloAttnRoute.direct_sparse, hy4_model.soloAttnRoute(kv8, true, 8, 4096, 4104, win_w, thr_d, true, true));
    try testing.expectEqual(hy4_model.SoloAttnRoute.direct_sparse, hy4_model.soloAttnRoute(kv8, true, 8, 32768, 32776, win_w, thr_d, true, true));
    try testing.expectEqual(hy4_model.SoloAttnRoute.direct_sparse, hy4_model.soloAttnRoute(bf16, true, 8, 4096, 4104, win_w, thr_d, true, true));

    // 3. Short context (< window on sliding, < thr on sparse): kv8 stays fused_short (singleLatent), bf16 falls back to reference causal.
    try testing.expectEqual(hy4_model.SoloAttnRoute.fused_short, hy4_model.soloAttnRoute(kv8, false, 1, 511, 512, win_w, 0, true, true));
    try testing.expectEqual(hy4_model.SoloAttnRoute.fused_short, hy4_model.soloAttnRoute(kv8, false, 8, 511, 519, win_w, 0, true, true));
    try testing.expectEqual(hy4_model.SoloAttnRoute.fused_short, hy4_model.soloAttnRoute(kv8, true, 1, 2047, 2048, win_w, thr_d, true, true));
    try testing.expectEqual(hy4_model.SoloAttnRoute.fused_short, hy4_model.soloAttnRoute(kv8, true, 8, 2047, 2055, win_w, thr_d, true, true));
    try testing.expectEqual(hy4_model.SoloAttnRoute.fallback, hy4_model.soloAttnRoute(bf16, false, 1, 511, 512, win_w, 0, true, true));
    try testing.expectEqual(hy4_model.SoloAttnRoute.fallback, hy4_model.soloAttnRoute(bf16, true, 8, 2047, 2055, win_w, thr_d, true, true));

    // 4. When direct_fits is false (e.g. non-GPU/unsupported shape), kv8 falls back to fused_short if fused_fits else fallback.
    try testing.expectEqual(hy4_model.SoloAttnRoute.fused_short, hy4_model.soloAttnRoute(kv8, true, 1, 4096, 4097, win_w, thr_d, false, true));
    try testing.expectEqual(hy4_model.SoloAttnRoute.fallback, hy4_model.soloAttnRoute(kv8, true, 1, 4096, 4097, win_w, thr_d, false, false));
}

test "hy4 arch: followerReserveTarget reserves full prompt once on chunk 0 and avoids chunked reallocations" {
    const testing = std.testing;
    // Chunk 0 of a 16k prefill (4k chunk, reserve_tokens=16384): reserves full 16384 once.
    try testing.expectEqual(@as(usize, 16384), followerReserveTarget(true, 0, 0, 4096, 16384));
    // Unplanned load with explicit reserve_tokens hint also reserves 16384 once (matching Rank 0).
    try testing.expectEqual(@as(usize, 16384), followerReserveTarget(false, 0, 0, 4096, 16384));
    // Chunks 1..3 (pos=4096/8192/12288, reach=16384): zero reallocation.
    try testing.expectEqual(@as(usize, 0), followerReserveTarget(true, 4096, 16384, 4096, 16384));
    try testing.expectEqual(@as(usize, 0), followerReserveTarget(true, 12288, 16384, 4096, 16384));
    // Decode past initial reserve (pos=16384, rows=1, reserve_tokens=0): grows to 16385.
    try testing.expectEqual(@as(usize, 16385), followerReserveTarget(true, 16384, 16384, 1, 0));
    // Fallback without reserve_tokens hint: planned reserves pos+rows, unplanned skips.
    try testing.expectEqual(@as(usize, 4096), followerReserveTarget(true, 0, 0, 4096, 0));
    try testing.expectEqual(@as(usize, 0), followerReserveTarget(false, 0, 0, 4096, 0));
}

test "hy4 arch: PlanHost parallel reserve leads prefill before reserveFor and marks TP lost on post-lead error" {
    const testing = std.testing;
    const expectError = @import("../test_expect.zig").expectError;
    const cooler_kit = @import("../arch/cooler_kit.zig");
    const Event = enum { lead, reserve, run, mark_lost };
    const MockState = struct {
        can_lead: bool = true,
        fail_reserve: bool = false,
        fail_run: bool = false,
        seen_reserve_u32: u32 = 0,
        lost_err: ?anyerror = null,
        events: [8]Event = undefined,
        n_events: usize = 0,
        fn push(self: *@This(), ev: Event) void {
            self.events[self.n_events] = ev;
            self.n_events += 1;
        }
    };
    const Hooks = struct {
        pub const Out = u32;
        st: *MockState,
        pub fn canLead(self: @This()) bool {
            return self.st.can_lead;
        }
        pub fn leadPrefill(self: @This(), reserve_u32: u32) !void {
            self.st.seen_reserve_u32 = reserve_u32;
            self.st.push(.lead);
        }
        pub fn reserve(self: @This(), _: usize) !void {
            self.st.push(.reserve);
            if (self.st.fail_reserve) return error.OutOfMemory;
        }
        pub fn markLost(self: @This(), err: anyerror) void {
            self.st.lost_err = err;
            self.st.push(.mark_lost);
        }
        pub fn run(self: @This()) !u32 {
            self.st.push(.run);
            if (self.st.fail_run) return error.WideFull;
            return 7;
        }
    };

    // Lead happens BEFORE reserveFor on TP2 so Rank 0 & Rank 1 allocate KV caches in parallel.
    var ok: MockState = .{};
    try testing.expectEqual(@as(u32, 7), try cooler_kit.runPrefillWithParallelReserve(Hooks, .{ .st = &ok }, 16384));
    try testing.expectEqual(@as(u32, 16384), ok.seen_reserve_u32);
    try testing.expect(ok.lost_err == null);
    try testing.expectEqualSlices(Event, &.{ .lead, .reserve, .run }, ok.events[0..ok.n_events]);

    // Rank 0 reserveFor OOM after waking followers MUST call markLost to prevent follower collective hang.
    var oom: MockState = .{ .fail_reserve = true };
    try expectError(error.OutOfMemory, cooler_kit.runPrefillWithParallelReserve(Hooks, .{ .st = &oom }, 16384));
    try testing.expectEqual(@as(?anyerror, error.OutOfMemory), oom.lost_err);
    try testing.expectEqualSlices(Event, &.{ .lead, .reserve, .mark_lost }, oom.events[0..oom.n_events]);

    // Non-lead (TP1) OOM skips leadPrefill and does not mark TP lost.
    var tp1: MockState = .{ .can_lead = false, .fail_reserve = true };
    try expectError(error.OutOfMemory, cooler_kit.runPrefillWithParallelReserve(Hooks, .{ .st = &tp1 }, 16384));
    try testing.expect(tp1.lost_err == null);
    try testing.expectEqualSlices(Event, &.{.reserve}, tp1.events[0..tp1.n_events]);
}

test "hy4 engram ahead: postChunkHistoryTail matches full post-chunk history and rejects stale pre-chunk context" {
    const testing = std.testing;
    const hy4_model = @import("hy4_model.zig");
    const engram_types = @import("../engram_types.zig");
    const c = try config_file.parseText(config_file.release_config);
    var m = testDummyModel(c);
    var tok_map = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 };
    m.token_map = &tok_map;
    var geom: engram_types.Geometry = .{
        .n = 2,
        .seed = 42,
        .max_ngram = 3,
        .vocab_size = 32,
        .heads = 2,
        .head_dim = 16,
        .pad_id = c.engram.pad_id,
        .compressed_vocab = 32,
    };
    geom.layers[0] = 1;
    geom.layers[1] = 11;
    geom.hash_ids[0] = 1;
    geom.hash_ids[1] = 11;
    geom.rows[0] = 240;
    geom.rows[1] = 240;
    var explicit_primes: [engram_types.max_modules][engram_types.MAX_COLS]u64 = @splat(@splat(0));
    for (0..2) |mi| {
        explicit_primes[mi][0] = 53;
        explicit_primes[mi][1] = 59;
        explicit_primes[mi][2] = 61;
        explicit_primes[mi][3] = 67;
    }
    const hash = try engram_types.Hash.initWithPrimes(geom, c.engram.pad_id, &explicit_primes);
    const env = m.kvEnv();
    const stride = hash.n_layers * hash.cols();

    // Cover pre_hist lengths 0, 1, 2, 5 and cur_ids lengths 1, 2, 4 including an image_id (-> DEAD) boundary.
    const pre_full = [_]u32{ 10, 11, 12, 13, 14 };
    const ahead_raw = [_]u32{ 2, 5, 7, 9 };
    var ahead_comp: [ahead_raw.len]u32 = undefined;
    for (ahead_raw, &ahead_comp) |id, *dst| dst.* = env.historyId(id);

    const cases = [_]struct { pre_n: usize, cur: []const u32 }{
        .{ .pre_n = 0, .cur = &.{1} },
        .{ .pre_n = 0, .cur = &.{ 1, 2 } },
        .{ .pre_n = 1, .cur = &.{3} },
        .{ .pre_n = 2, .cur = &.{ 4, 6 } },
        .{ .pre_n = 5, .cur = &.{ 1, 3, 5, 8 } },
        .{ .pre_n = 5, .cur = &.{ 1, c.image_id, 4 } },
        .{ .pre_n = 5, .cur = &.{ 1, 4, c.image_id } },
    };
    for (cases) |tc| {
        const pre = pre_full[0..tc.pre_n];
        var full_post: [16]u32 = undefined;
        @memcpy(full_post[0..pre.len], pre);
        for (tc.cur, 0..) |id, i| full_post[pre.len + i] = env.historyId(id);
        const full_slice = full_post[0 .. pre.len + tc.cur.len];

        var tail_buf: [engram_types.max_ngram]u32 = undefined;
        const tail = hy4_model.Model.postChunkHistoryTail(env, pre, tc.cur, &tail_buf);

        var want: [ahead_raw.len * 8]u32 = undefined;
        var got: [ahead_raw.len * 8]u32 = undefined;
        var stale: [ahead_raw.len * 8]u32 = undefined;
        hash.rows(full_slice, &ahead_comp, want[0 .. ahead_raw.len * stride]);
        hash.rows(tail, &ahead_comp, got[0 .. ahead_raw.len * stride]);
        hash.rows(pre, &ahead_comp, stale[0 .. ahead_raw.len * stride]);

        try testing.expectEqualSlices(u32, want[0 .. ahead_raw.len * stride], got[0 .. ahead_raw.len * stride]);
        // Boundary token 0 must differ from stale pre-chunk history (proving post-chunk context is used).
        try testing.expect(!std.mem.eql(u32, want[0..stride], stale[0..stride]));
    }
}

test "hy4 engram ahead: adoption, prefix/mismatch/cancel drop, multi-span chunk_idx, guards, and seat/deinit cleanup (zero GPU)" {
    const testing = std.testing;
    const hy4_model = @import("hy4_model.zig");
    const hy4_types = @import("hy4_forward_types.zig");
    const engram_types = @import("../engram_types.zig");
    const core = @import("../tensor/core.zig");
    const plan = @import("../tensor/plan/plan_api.zig");

    const c = try config_file.parseText(config_file.release_config);
    var geom: engram_types.Geometry = .{
        .n = 2,
        .seed = 42,
        .max_ngram = 3,
        .vocab_size = 32,
        .heads = 2,
        .head_dim = 16,
        .pad_id = c.engram.pad_id,
        .compressed_vocab = 32,
    };
    geom.layers[0] = 1;
    geom.layers[1] = 11;
    geom.hash_ids[0] = 1;
    geom.hash_ids[1] = 11;
    geom.rows[0] = 240;
    geom.rows[1] = 240;
    var explicit_primes: [engram_types.max_modules][engram_types.MAX_COLS]u64 = @splat(@splat(0));
    for (0..2) |mi| {
        explicit_primes[mi][0] = 53;
        explicit_primes[mi][1] = 59;
        explicit_primes[mi][2] = 61;
        explicit_primes[mi][3] = 67;
    }
    const hash = try engram_types.Hash.initWithPrimes(geom, c.engram.pad_id, &explicit_primes);
    const cols: usize = hash.cols();
    const mods: usize = hash.n_layers;
    const stride = mods * cols;
    const n_rows: usize = 240;
    const w_row: usize = geom.head_dim * 2; // BF16 bytes per row

    // Create a small per-test isolated backing file for 2 disk-backed Engram tables so real ReadPool preads run on CPU.
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const table_bytes = n_rows * w_row;
    const file_buf = try testing.allocator.alloc(u8, 2 * table_bytes);
    defer testing.allocator.free(file_buf);
    for (0..2) |mi| {
        for (0..n_rows) |ri| {
            const base = mi * table_bytes + ri * w_row;
            for (0..w_row) |bi| {
                file_buf[base + bi] = @truncate((mi * 97 + ri * 13 + bi * 3) & 0xFF);
            }
        }
    }
    try td.dir.writeFile(io, .{ .sub_path = "engram.bin", .data = file_buf });
    const backing_file = try td.dir.openFile(io, "engram.bin", .{});
    defer backing_file.close(io);
    const fd = backing_file.handle;

    var m = testDummyModel(c);
    m.gpa = testing.allocator;
    m.hash = hash;
    m.own = .{ .gpa = testing.allocator };
    defer {
        m.dropAhead();
        if (m.engram_pool) |pool| {
            pool.destroy();
            m.engram_pool = null;
        }
        m.own.deinit();
        for (m.seats) |*seat| seat.req.deinit();
        testing.allocator.free(m.seats);
    }

    const mkDiskTable = struct {
        fn f(fdesc: std.posix.fd_t, mi: usize, tb: usize, nr: usize, hd: u32, wr: usize) engram_types.Table {
            return .{
                .fd = fdesc,
                .rows = @intCast(nr),
                .head_dim = hd,
                .w_off = @intCast(mi * tb),
                .s_off = 0,
                .sdim = 0,
                .w_row = @intCast(wr),
            };
        }
    }.f;

    // Attach 2 disk Engram modules at layers 1 and 11 (mirroring Hy4.1-Flash layout).
    var ew0 = std.mem.zeroes(hy4_types.EngramW);
    ew0.module = 0;
    ew0.disk = mkDiskTable(fd, 0, table_bytes, n_rows, geom.head_dim, w_row);
    var ew1 = std.mem.zeroes(hy4_types.EngramW);
    ew1.module = 1;
    ew1.disk = mkDiskTable(fd, 1, table_bytes, n_rows, geom.head_dim, w_row);
    m.layers[1].engram = &ew0;
    m.layers[11].engram = &ew1;

    const cur_ids = [_]u32{ 11, 22, 33, 44 };
    const ahead_i32 = [_]i32{ 55, 66, 77, 88, 99, 111 };
    const ahead_u32 = [_]u32{ 55, 66, 77, 88, 99, 111 };
    var tail_buf: [engram_types.max_ngram]u32 = undefined;
    const post_hist = hy4_model.Model.postChunkHistoryTail(m.kvEnv(), &.{}, &cur_ids, &tail_buf);
    var ahead_pf_ids: [ahead_u32.len * 8]u32 = undefined;
    {
        var comp: [ahead_u32.len]u32 = undefined;
        for (ahead_u32, &comp) |id, *dst| dst.* = m.historyId(id);
        hash.rows(post_hist, &comp, ahead_pf_ids[0 .. ahead_u32.len * stride]);
    }
    const want_pf = ahead_pf_ids[0 .. ahead_u32.len * stride];

    // 1. Guard: engram_pool == null -> strict no-op, zero I/O.
    m.startAheadEngramAt(4, post_hist, &ahead_i32, ahead_i32.len, false);
    try testing.expect(m.engram_ahead == null);

    // Enable real persistent ReadPool.
    m.engram_pool = try engram_types.ReadPool.create(testing.allocator);
    m.layers[1].engram.?.disk.?.pool = m.engram_pool;
    m.layers[11].engram.?.disk.?.pool = m.engram_pool;

    // 2. Guard: RAM-backed Engram (disk == null) -> strict no-op.
    const saved_disk1 = m.layers[11].engram.?.disk;
    m.layers[11].engram.?.disk = null;
    m.startAheadEngramAt(4, post_hist, &ahead_i32, ahead_i32.len, false);
    try testing.expect(m.engram_ahead == null);
    m.layers[11].engram.?.disk = saved_disk1;

    // 3. Guard: tap != null, tp_shard != null, negative id -> strict no-op.
    var dummy_tap: hy4_types.Tap = undefined;
    m.tap = &dummy_tap;
    m.startAheadEngramAt(4, post_hist, &ahead_i32, ahead_i32.len, false);
    try testing.expect(m.engram_ahead == null);
    m.tap = null;

    m.tp_shard = std.mem.zeroes(hy4_types.TpShard);
    m.startAheadEngramAt(4, post_hist, &ahead_i32, ahead_i32.len, false);
    try testing.expect(m.engram_ahead == null);
    m.tp_shard = null;

    const bad_ids = [_]i32{ 5, -1, 7 };
    m.startAheadEngramAt(4, post_hist, &bad_ids, bad_ids.len, false);
    try testing.expect(m.engram_ahead == null);

    // 4. Guard: dry recording (`dryOn() == true`) -> strict no-op for both start and adopt.
    {
        var rec = plan.Recorder.begin(testing.allocator);
        defer rec.deinit();
        var driver: plan.Driver = .{ .gpa = testing.allocator };
        defer driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
        defer core.endRecording() catch {};
        m.startAheadEngramAt(4, post_hist, &ahead_i32, ahead_i32.len, false);
        try testing.expect(m.engram_ahead == null);
        try testing.expect(m.adoptOrStartEngramPrefetch(4, want_pf, ahead_u32.len, true) == null);
    }

    // 5. Exact match adoption: adopts carried prefetch, increments counter, returns exact disk bytes.
    m.startAheadEngramAt(4, post_hist, &ahead_i32, ahead_i32.len, false);
    try testing.expect(m.engram_ahead != null);
    const adopted = m.adoptOrStartEngramPrefetch(4, want_pf, ahead_u32.len, true) orelse return error.TestExpectedAdopted;
    defer adopted.finish();
    try testing.expect(m.engram_ahead == null);
    try testing.expectEqual(@as(u64, 1), m.engram_ahead_used);
    for (0..mods) |mi| {
        const raw = try adopted.take(4, mi, 0);
        defer raw.deinit(testing.allocator);
        for (0..ahead_u32.len) |ti| {
            for (0..cols) |ci| {
                const row_id = want_pf[(ti * mods + mi) * cols + ci];
                const got_row = raw.w[(ti * cols + ci) * w_row ..][0..w_row];
                const exp_row = file_buf[mi * table_bytes + row_id * w_row ..][0..w_row];
                try testing.expectEqualSlices(u8, exp_row, got_row);
            }
        }
    }

    // 6. Longer-prefix adoption (carried 6 tokens, next chunk takes first 4 tokens) + exact disk bytes.
    m.startAheadEngramAt(4, post_hist, &ahead_i32, ahead_i32.len, false);
    try testing.expect(m.engram_ahead != null);
    {
        const adopted_pref = m.adoptOrStartEngramPrefetch(4, want_pf[0 .. 4 * stride], 4, true) orelse return error.TestExpectedAdopted;
        defer adopted_pref.finish();
        try testing.expect(m.engram_ahead == null);
        try testing.expectEqual(@as(u64, 2), m.engram_ahead_used);
        for (0..mods) |mi| {
            const raw = try adopted_pref.take(4, mi, 0);
            defer raw.deinit(testing.allocator);
            for (0..4) |ti| {
                for (0..cols) |ci| {
                    const row_id = want_pf[(ti * mods + mi) * cols + ci];
                    const got_row = raw.w[(ti * cols + ci) * w_row ..][0..w_row];
                    const exp_row = file_buf[mi * table_bytes + row_id * w_row ..][0..w_row];
                    try testing.expectEqualSlices(u8, exp_row, got_row);
                }
            }
        }
    }

    // 7a. Interleaved narrow decode/verify (`total <= verify_rows_max`) mismatch MUST preserve carried
    //     `m.engram_ahead` untouched (no blocking `pf.finish()` stall and concurrent prefill still hits).
    m.startAheadEngramAt(4, post_hist, &ahead_i32, ahead_i32.len, false);
    const saved_ptr = m.engram_ahead orelse return error.TestExpectedAhead;
    // Mismatched position (another slot's decode): preserves carried prefetch.
    if (m.adoptOrStartEngramPrefetch(99, want_pf[0..stride], 1, true)) |fresh| fresh.finish();
    try testing.expect(m.engram_ahead == saved_ptr);
    try testing.expectEqual(@as(u64, 2), m.engram_ahead_used);
    // Mismatched row ids (another slot's verify): preserves carried prefetch.
    var wrong_pf: [ahead_u32.len * 8]u32 = undefined;
    @memcpy(wrong_pf[0..want_pf.len], want_pf);
    wrong_pf[0] ^= 1;
    if (m.adoptOrStartEngramPrefetch(4, wrong_pf[0 .. 4 * stride], 4, true)) |fresh| fresh.finish();
    try testing.expect(m.engram_ahead == saved_ptr);
    try testing.expectEqual(@as(u64, 2), m.engram_ahead_used);
    // Narrow `allow_adopt = false` (e.g. concurrent slot's DFly2.1 verify): preserves carried prefetch.
    if (m.adoptOrStartEngramPrefetch(4, want_pf[0 .. 4 * stride], 4, false)) |fresh| fresh.finish();
    try testing.expect(m.engram_ahead == saved_ptr);
    try testing.expectEqual(@as(u64, 2), m.engram_ahead_used);
    // Resuming the prefill slot still adopts the preserved carried prefetch!
    {
        const resumed = m.adoptOrStartEngramPrefetch(4, want_pf, ahead_u32.len, true) orelse return error.TestExpectedAdopted;
        defer resumed.finish();
        try testing.expect(resumed == saved_ptr);
        try testing.expect(m.engram_ahead == null);
        try testing.expectEqual(@as(u64, 3), m.engram_ahead_used);
    }

    // 7b. Wide chunk (`total > verify_rows_max`) mismatch or `allow_adopt = false` drops stale carried prefetch cleanly.
    const wide_n: usize = @intCast(config_file.verify_rows_max + 1);
    const wide_pf = try testing.allocator.alloc(u32, wide_n * stride);
    defer testing.allocator.free(wide_pf);
    for (wide_pf, 0..) |*dst, idx| dst.* = @intCast((idx * 7 + 3) % n_rows);

    m.startAheadEngramAt(4, post_hist, &ahead_i32, ahead_i32.len, false);
    try testing.expect(m.engram_ahead != null);
    if (m.adoptOrStartEngramPrefetch(99, wide_pf, wide_n, true)) |fresh| fresh.finish();
    try testing.expect(m.engram_ahead == null);
    try testing.expectEqual(@as(u64, 3), m.engram_ahead_used);

    m.startAheadEngramAt(4, post_hist, &ahead_i32, ahead_i32.len, false);
    try testing.expect(m.engram_ahead != null);
    if (m.adoptOrStartEngramPrefetch(4, wide_pf, wide_n, false)) |fresh| fresh.finish();
    try testing.expect(m.engram_ahead == null);
    try testing.expectEqual(@as(u64, 3), m.engram_ahead_used);

    // 8. Multi-span layer-major (`span = 2` over 6 tokens -> 3 chunks) verifies explicit `chunk_idx` (`k = 0, 1, 2`)
    //    AND verifies solo adoption refuses narrower span (`spanLen() = 2 < total = 6`, wide mismatch drops).
    m.startAheadEngramAt(10, post_hist, &ahead_i32, 2, true);
    try testing.expect(m.engram_ahead != null);
    try testing.expect(m.engram_ahead.?.matchesSpan(10, want_pf, 2));
    {
        const macro_pf = m.engram_ahead.?;
        m.engram_ahead = null;
        defer macro_pf.finish();
        for (0..mods) |mi| {
            for (0..3) |chunk_idx| {
                const raw = try macro_pf.take(10, mi, chunk_idx);
                defer raw.deinit(testing.allocator);
                for (0..2) |local_t| {
                    const ti = chunk_idx * 2 + local_t;
                    for (0..cols) |ci| {
                        const row_id = want_pf[(ti * mods + mi) * cols + ci];
                        const got_row = raw.w[(local_t * cols + ci) * w_row ..][0..w_row];
                        const exp_row = file_buf[mi * table_bytes + row_id * w_row ..][0..w_row];
                        try testing.expectEqualSlices(u8, exp_row, got_row);
                    }
                }
            }
        }
    }
    m.startAheadEngramAt(10, post_hist, &ahead_i32, 2, true);
    try testing.expect(m.engram_ahead != null);
    // Refuses narrower span even when `(at, ids)` match: narrow call does not adopt; wide call drops.
    if (m.adoptOrStartEngramPrefetch(10, want_pf, ahead_u32.len, true)) |fresh| fresh.finish();
    try testing.expectEqual(@as(u64, 3), m.engram_ahead_used);
    if (m.adoptOrStartEngramPrefetch(10, wide_pf, wide_n, true)) |fresh| fresh.finish();
    try testing.expect(m.engram_ahead == null);
    try testing.expectEqual(@as(u64, 3), m.engram_ahead_used);

    // 9. Dry `reset()` preserves live `m.engram_ahead`; live lifecycle cleanup (`reset`, `takeSeat`, `parkSeat`, `dropSeat`)
    //    all cancel & clear `m.engram_ahead`.
    m.startAheadEngramAt(4, post_hist, &ahead_i32, ahead_i32.len, false);
    const live_before_dry = m.engram_ahead orelse return error.TestExpectedAhead;
    {
        var rec = plan.Recorder.begin(testing.allocator);
        defer rec.deinit();
        var driver: plan.Driver = .{ .gpa = testing.allocator };
        defer driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
        defer core.endRecording() catch {};
        m.reset();
    }
    try testing.expect(m.engram_ahead == live_before_dry);
    m.reset();
    try testing.expect(m.engram_ahead == null);

    try m.setSeats(2);
    var slot_req = try hy4_model.Request.init(testing.allocator, 0);
    defer slot_req.deinit();
    m.startAheadEngramAt(4, post_hist, &ahead_i32, ahead_i32.len, false);
    try testing.expect(m.engram_ahead != null);
    m.takeSeat(&slot_req, 0);
    try testing.expect(m.engram_ahead == null);

    m.startAheadEngramAt(4, post_hist, &ahead_i32, ahead_i32.len, false);
    try testing.expect(m.engram_ahead != null);
    m.parkSeat(&slot_req);
    try testing.expect(m.engram_ahead == null);

    m.startAheadEngramAt(4, post_hist, &ahead_i32, ahead_i32.len, false);
    try testing.expect(m.engram_ahead != null);
    m.dropSeat(1);
    try testing.expect(m.engram_ahead == null);
}

test "hy4 follower: getOrCreateReq removes map entry on request allocation failure" {
    const testing = std.testing;
    var cfg: Config = .{};
    var st: State = .{};
    defer {
        st.clearFollowerReqs(testing.allocator);
        st.follower_reqs.deinit(testing.allocator);
    }

    // Fail the second allocation (`gpa.create(Request)` after `getOrPut` succeeds).
    var fail = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 1 });
    try @import("../test_expect.zig").expectError(error.OutOfMemory, followerGetOrCreateReq(fail.allocator(), &cfg, &st, 42));
    try testing.expectEqual(@as(usize, 0), st.follower_reqs.count());
}

test "hy4: short turns reserve only the next block and grow across a verify boundary" {
    const scope = api.enter(api.stream());
    defer scope.end();
    var c = try config_file.parseText(config_file.release_config);
    c.layers = 1;
    var m = testDummyModel(c);
    defer m.own.deinit();
    m.s = api.stream();
    m.layers[0].indexer = std.mem.zeroes(@import("hy4_forward_types.zig").Indexer);
    m.own.pending_turn.asked = 128;
    try m.reserveFor(16384);
    try std.testing.expect(m.own.reach >= 128 and m.own.reach < 16384);
    m.own.pos = m.own.reach - 1;
    try m.reserveFor(16384);
    try std.testing.expect(m.own.reach >= m.own.pos + 4);
    try m.reserveFor(m.own.pos);
    try std.testing.expect(!m.storesExceed(m.own.pos));
}
