//! DeepSeek-V4.1-Flash (`deepseek_v41`) as the registry sees it: its one public face.
const std = @import("std");
const mlx = @import("../tensor.zig");
const trunk = @import("../trunk.zig");
const arch_host = @import("../arch/host.zig");
const dsv41_state = @import("dsv41_state.zig");
const dsv41_prefix = @import("dsv41_prefix.zig");
const dsv41_plan = @import("dsv41_kld_aux_call.zig");
const dsv41_sample_plan = @import("dsv41_sample_plan.zig");
const dsv41_vision = @import("dsv41_vision.zig");
const bills_ledger = @import("../billing/ledger_plan.zig");
const serving = @import("dsv41_serving.zig");
const admission = @import("../arch/config.zig");
const traits = @import("../arch/traits.zig");
const tp_kit = @import("../arch/tp_kit.zig");
const tp = @import("../tp_types.zig");
const expectError = @import("../test_expect.zig").expectError;
const Trunk = trunk.Trunk;

pub const model_types = @import("../arch/meta.zig").archs.dsv41.model_types;
pub const Config = @import("../model.zig").ModelConfig;
pub const Model = *Trunk;
pub const State = dsv41_state.State;
pub const Ctx = dsv41_state.Ctx;

pub const packs = struct { // slot:packs (S2h)
    pub const product = "DeepSeek-V4.1-Flash";
    pub const aliases = [_]@import("../arch/config.zig").Alias{
        .{ .name = "deepseek-v4.1-flash", .tag = "1.75bpw", .repo = "beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw", .is_default = true, .tier_gb = 64, .recommend_gb = 64, .streams_experts = true },
        .{ .name = "deepseek-v4.1-flash", .tag = "2.7bpw", .repo = "beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw", .tier_gb = 64, .recommend_gb = 256, .streams_experts = true },
    };
};
pub const flags = @import("dsv41_flags.zig"); // slot:flags (S2h)

pub const drafter = @import("dsv41_drafter.zig");
pub const spec_rounds = @import("dsv41_dspark.zig");

pub const sched = @import("dsv41_sched.zig"); // slot:sched (S2b)

pub const prefix = @import("dsv41_prefix.zig"); // slot:prefix (S2c)

pub const bill = @import("dsv41_bill.zig"); // slot:bill (S2d)
pub const kv_offload = bill.kv_offload;

const config_file = @import("dsv41_config.zig");
const arch_config = @import("../arch/config.zig");
pub const config_types = model_types;
pub const discovery_types = model_types;
/// Its DSpark stages ride a streamed load on both of its layouts.
pub const streamed_mtp_head = struct {
    pub const phrase = "DeepSeek-V4.1-Flash";
    pub fn supported(layout: @import("../expert_quant.zig").Layout) bool {
        return layout == .mxfp4_w123 or layout == .trellis_k4;
    }
};
/// The pool parked beside the model between requests: the Cooler engine's free buffers under the decode cap.
pub fn expertPoolBytes(config: *const Config) u64 {
    const c = config_file.ofPtr(config) orelse return config_file.dsv41_pool_bytes;
    const borrow = @import("dsv41_borrow.zig");
    return borrow.ownCap(c, 1);
}

/// An STQ pack on Sushi Cooler keeps the scales of the experts it has read (`dsv41_borrow.keepsScales`).
pub fn expertKeepsScales(config: *const Config) bool {
    if (config_file.ofPtr(config) == null) return false;
    return @import("dsv41_borrow.zig").keepsScales(config);
}

/// Base backoff for completion prompts (`dsv41_prefix.snapshotBackoff` returns null without `<｜Assistant｜>`).
/// Matches `r21e-clean`: only 1 token is held back for decode instead of 30, avoiding both a ~73 ms wide-tail
/// prefill and the KLD numerical drift from routing the final 30 prompt tokens through prefill kernels.
pub const completion_backoff: usize = 1;

pub fn snapshotBackoffWith(tok: arch_config.TokenLookup, prompt_ids: []const u32, use_completion_backoff: bool) ?usize {
    const fallback: ?usize = if (use_completion_backoff) completion_backoff else null;
    const opener = tok.specialTokenId("<｜Assistant｜>") orelse return fallback;
    return dsv41_prefix.snapshotBackoff(opener, prompt_ids) orelse fallback;
}

/// Where a prompt's last forward starts (`dsv41_prefix.snapshotBackoff`); `tok` names the assistant opener.
/// Keep TP1 completion prompts on the default snapshot backoff (`null` -> 30) so prefix checkpoints still land
/// ahead of prompt-end retries/continuations; TP2 uses `completion_backoff` (1) to avoid 30-token RDMA tail prefills.
pub fn snapshotBackoff(tok: arch_config.TokenLookup, prompt_ids: []const u32) ?usize {
    return snapshotBackoffWith(tok, prompt_ids, tp.on());
}

pub const config_facts: arch_config.Facts = .{
    .thinks_by_default = true,
    .interleave_chunk = config_file.interleave_chunk,
    .ssd_tables = &.{".engram.embed."},
    .reads_pair_major = true,
    .prefill_start_width_of = config_file.prefillWidthFor,
    .static_chunk_max = config_file.widest_chunk,
    .static_chunk_default = config_file.default_chunk,
    .expert_pool_bytes = config_file.dsv41_pool_bytes,
    .streams_experts = true,
    .renders_own_chat_template = true,
    .expert_source = .mxfp4_w123,
    .state_beside_kv = true,
    .no_mtp_head = true,
    .vision_on_streamed = true,
    .tp_vision_rank0_only = true,
    .own_kv_state = true,
    .scores_picked_keys = true,
    .fills_slabs_in_place = true,
    .streams_rate_groups = true,
    .reads_own_source = true,
};
/// Its STQ packs' routed experts, trunk and DSpark stages, take the pair-major layout (`sushi repack`).
pub const repack: arch_config.Repack = .{};
pub const OwnConfig = config_file.Config;
pub const serveDefaults = config_file.Config.serveDefaults;

pub fn releaseOwn() !OwnConfig {
    return config_file.parseText(config_file.release_config);
}
pub const releaseStqForTest = config_file.releaseStqForTest;
pub const Scope = @import("dsv41_scope.zig").Scope;

pub fn kvBytesPerToken(config: *const Config) ?u64 {
    const c = config_file.ofPtr(config) orelse return null;
    return c.stateBytesPerToken();
}

pub fn cacheLayoutNamespace(config: *const Config) ?[]const u8 {
    return dsv41_prefix.namespaceTag(drafterOn(config));
}

/// What the shared Sushi Cooler contract suite asks of this arch (`src/cooler_contract_test.zig`).
pub const cooler_contract = @import("dsv41_contract.zig");

/// Does this load keep the DSpark stages resident? They are its MTP head: `--mtp` under streaming.
pub fn drafterOn(config: *const Config) bool {
    return config_file.drafterOn(config);
}

pub const load = @import("dsv41_load.zig");

/// The pack's widest rate-grouped layer, which the forward cap's routing worst case reads.
pub fn adoptLayout(config: *Config) void {
    if (config_file.ofMut(config)) |c| {
        c.rate_groups = config.expert_rate_groups;
        c.expert_tile_order = config.expert_tile_order;
    }
}

/// The pools a routed chain makes follow the expert plan: a resident plan holds every expert in the cache, so no route spills.
pub fn adoptPlan(config: *Config) void {
    if (config_file.ofMut(config)) |c| c.spill_pools = !config.expert_resident;
}

/// The wide forward's arms and loop metadata the load recorded, which admission and billing read.
pub fn adoptLoaded(config: *Config, loaded: *const Config) void {
    config.loop = loaded.loop;
    config.kv_offload_active = loaded.kv_offload_active;
    config.kv_offload_slab_bytes = loaded.kv_offload_slab_bytes;
    if (loaded.engram_host_bytes) |bytes| config.engram_host_bytes = bytes;
    if (config_file.ofMut(config)) |c| {
        const lc = config_file.ofPtr(loaded).?;
        c.wide_arms = lc.wide_arms;
        c.spill_pools = lc.spill_pools;
        c.expert_tile_order = lc.expert_tile_order;
        c.dspark.block = lc.dspark.block;
        c.non_bos_mask = lc.non_bos_mask;
        c.comp_i8 = lc.comp_i8;
        c.comp_i8_group = lc.comp_i8_group;
        c.comp_i8_keep_fp4_qat = lc.comp_i8_keep_fp4_qat;
    }
}
pub const parseConfig = config_file.parseFamily;
pub const samplingDefaults = config_file.samplingDefaults;

pub fn tpShardSpec(self: *const Config, rank: u32, size: u32) !?tp.TpShardSpec {
    const d = config_file.ofPtr(self) orelse return error.SushiTpUnsupportedArch;
    const world = try tp.TpWorld.checkedFromSize(size);
    if (!world.isDistributed()) return null;
    const pl = try tp.SlicePlan.initWithVocab(rank, size, d.o_groups, d.moe_inter, d.vocab);
    const ar = try pl.attnRange();
    const attn_heads: tp.ShardRange = if (d.heads > 0) blk: {
        if (d.heads % d.o_groups != 0) return error.SushiTpGeometry;
        const per_group = d.heads / d.o_groups;
        break :blk .{ .lo = ar.lo * per_group, .hi = ar.hi * per_group, .total = d.heads };
    } else .{ .lo = ar.lo, .hi = ar.hi, .total = d.o_groups };
    const vocab: tp.ShardRange = if (pl.headShardActive()) blk: {
        const hr = try pl.headRange();
        break :blk .{ .lo = hr.lo * 128, .hi = hr.hi * 128, .total = d.vocab };
    } else tp.ShardRange.full(d.vocab);
    return try tp.TpShardSpec.fromToken(tp_arch_token, rank, world, TpModelSpec.wireGeometry(self), attn_heads, vocab);
}

pub fn tpSlicePlan(self: *const Config, rank: u32, size: u32) !?@import("../tp/slice_plan.zig").SlicePlan {
    const tp_slice = @import("../tp/slice_plan.zig");
    const d = config_file.ofPtr(self) orelse return error.SushiTpUnsupportedArch;
    return try tp_slice.SlicePlan.initWithVocab(rank, size, d.o_groups, d.moe_inter, d.vocab);
}

pub fn tpConfigDigest(self: *const Config, h: *std.crypto.hash.sha2.Sha256, ov: ?*const Config.TpDigestEnvForTest) void {
    const d = config_file.ofPtr(self) orelse return;
    const mb_raw = if (ov) |o| o.mb else if (std.c.getenv("SUSHI_DSV41_TP_MICROBATCH")) |p| std.mem.sliceTo(p, 0) else null;
    const sp_raw = if (ov) |o| o.sp else if (std.c.getenv("SUSHI_DSV41_TP_SP_INDEXER")) |p| std.mem.sliceTo(p, 0) else null;
    const ced_raw = if (ov) |o| o.ced else if (std.c.getenv("SUSHI_DSV41_CED_CP_STRIDE")) |p| std.mem.sliceTo(p, 0) else null;
    const logits_dt_raw = if (ov) |o| o.logits_dtype else if (std.c.getenv("SUSHI_DS41_TP_LOGITS_DTYPE")) |p| std.mem.sliceTo(p, 0) else null;
    const composed_raw = if (ov) |o| o.composed else if (std.c.getenv("SUSHI_DSV41_COMPOSED")) |p| std.mem.sliceTo(p, 0) else null;
    const burst_on_raw = if (ov) |o| o.burst_edit else if (std.c.getenv("SUSHI_DSV41_BURST_EDIT")) |p| std.mem.sliceTo(p, 0) else null;
    const burst_rows_raw = if (ov) |o| o.burst_max_rows else if (std.c.getenv("SUSHI_DSV41_BURST_MAX_ROWS")) |p| std.mem.sliceTo(p, 0) else null;
    const burst_cfg = config_file.parseBurstEditConfig(burst_on_raw, burst_rows_raw, null);
    const burst_slack: u64 = if (burst_cfg.enabled) burst_cfg.max_rows else 0;
    const p_raw = if (ov) |o| o.prof else if (std.c.getenv("SUSHI_DSV41_PREFILL_PROFILE")) |p| std.mem.sliceTo(p, 0) else null;
    const v_raw = if (ov) |o| o.vprof else if (std.c.getenv("SUSHI_DSV41_VERIFY_PROFILE")) |p| std.mem.sliceTo(p, 0) else null;
    const p_on = if (p_raw) |raw| (raw.len > 0 and raw[0] != '0') else false;
    const v_on = if (v_raw) |raw| (raw.len > 0 and raw[0] != '0') else false;
    const prof_bits: u64 = @as(u64, @intFromBool(p_on)) | (@as(u64, @intFromBool(v_on)) << 1);
    const logits_dt_code: u64 = if (logits_dt_raw) |s| blk: {
        if (std.mem.eql(u8, s, "bf16") or std.mem.eql(u8, s, "bfloat16")) break :blk 2;
        if (std.mem.eql(u8, s, "f16") or std.mem.eql(u8, s, "float16")) break :blk 3;
        break :blk 1;
    } else 1;
    const composed_on: u64 = if (composed_raw) |raw| @intFromBool(raw.len > 0 and raw[0] != '0') else 0;
    const mb_on: u64 = if (mb_raw) |raw| blk: {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        break :blk @intFromBool(!(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false")));
    } else 1;
    const sp_mode: u64 = if (sp_raw) |raw| blk: {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len == 0) break :blk 2;
        if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "true")) break :blk 1;
        break :blk 0;
    } else 2;
    const ced_split_enc: u64 = if (d.cedSplit()) |sp| @as(u64, sp) + 1 else 0;
    const ced_stride: u64 = d.cedCheckpointStrideWith(ced_raw);
    const df = [_]u64{
        d.layers,
        d.dim,
        d.heads,
        d.o_groups,
        d.moe_inter,
        d.experts,
        d.top_k,
        d.vocab,
        d.n_mtp,
        d.engram.n,
        d.dspark.block,
        d.dspark.n_targets,
        @intFromBool(self.expert_resident),
        @intFromBool(self.static_ledger != null),
        mb_on,
        sp_mode,
        prof_bits,
        ced_split_enc,
        ced_stride,
        logits_dt_code,
        composed_on,
        burst_slack,
        @intFromBool(config_file.verifyMaskTau() > 0.0),
    };
    for (df) |v| h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, v)));
}

pub const TpModelSpec = struct {
    pub const arch_name: []const u8 = "dsv41";
    pub const moe_sharding: tp.contract.MoeSharding = .{
        .inter_grain = .{ .grain_elements = 128, .codec = .stq_trellis },
    };
    pub const drafter_locality: tp.contract.Locality = config_file.tp_drafter_locality;
    pub const head_locality: tp.contract.Locality = .tp_sharded;
    pub const configDigest = tpConfigDigest;

    pub fn wireGeometry(config: *const Config) tp.contract.WireGeometry {
        const d = config_file.ofPtr(config) orelse return tp.contract.WireGeometry.bf16Row(5120);
        // DS4.1 BF16 hidden row: 5120 * 2 = 10,240 B (fits Bucket 0 = 16,384 B).
        return tp.contract.WireGeometry.bf16Row(if (d.dim > 0) d.dim else 5120);
    }

    pub fn specProfile(config: *const Config, tp_world: tp.TpWorld) tp.TpSpecDescriptor {
        const codec: tp.CodecKind = switch (config.expert_layout) {
            .trellis_k4 => .stq_trellis,
            .pair1_w12 => .stq_pair1,
            .mxfp4_w12, .mxfp4_w123 => .mxfp4_dense,
            .mxfp4_w12_ragged => .mxfp4_ragged,
            else => .stq_trellis,
        };
        const layers: usize = if (config_file.ofPtr(config)) |d| d.layers else 0;
        const extra: usize = if (config_file.ofPtr(config)) |d| d.loopExtraLayers() else 0;
        var solo = drafter.soloCostPriorsForWorld(tp_world);
        if (tp_world == .tp1 and layers > 0 and extra > 0) {
            solo.plain_ms *= @as(f32, @floatFromInt(layers + extra)) / @as(f32, @floatFromInt(layers));
        }
        return .{
            .codec = codec,
            .tp_world = tp_world,
            .drafter_locality = drafter_locality,
            .head_locality = head_locality,
            .cost_policy = sched.groupCostPolicyFor(layers, extra, tp_world.ranks()),
            .solo_priors = solo,
        };
    }
};

pub const tp_arch_token: tp.contract.TpArchToken = tp.contract.bindModel(TpModelSpec);

pub fn streamedResidentSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const Config) !?@import("../model_weights.zig").ResidentSplit {
    const source = @import("dsv41_source.zig");
    const tp_plan = try config.tpSlicePlan();
    const is_tp_follower = if (tp_plan) |pl| pl.rank > 0 else false;
    const want_bias = config.clusterVisionEnabled();
    return try source.streamedSplitWithParts(
        io,
        allocator,
        model_dir,
        config_file.ofPtr(config).?.dspark.block > 0,
        config.has_vision and !is_tp_follower,
        want_bias,
        @import("../vision_common_types.zig").shared().vision_bf16,
        tp_plan,
    );
}

pub fn engramHostBytes(config: *const Config) u64 {
    return bill.engramHostPlanForConfig(config).totalBytes();
}

pub fn residentExtra(config: *const Config) u64 {
    const c = config_file.ofPtr(config) orelse return 0;
    const loop_bytes: u64 = if (config.loop.billedActive()) bill.loopResidentBytes(@max(c.loopResidentBytes(), config.loop.resident_bytes)) else 0;
    return engramHostBytes(config) +| loop_bytes;
}

pub const media = @import("dsv41_media.zig"); // slot:media (S2f)

pub const kld = struct {
    pub const refuse = dsv41_plan.kldRefuse;
    pub const beforeLoad = dsv41_plan.kldBeforeLoad;
    pub const setLoopArm = dsv41_plan.kldSetLoopArm;
    pub const accepts = dsv41_plan.kldAccepts;
    pub const tryRun = dsv41_plan.kldTryRun;
};

/// The arch's microbenches, which `sushi-ubench` lists; nothing else reads them.
pub fn init(io: std.Io, allocator: std.mem.Allocator, config: Config, weights: *trunk.Weights, s: mlx.mlx_stream) !Trunk {
    _ = io;
    return serving.initDsv41(allocator, config, weights, s);
}

/// A Cooler load runs on the engine's stream.
/// Every DeepSeek pack runs on Sushi Cooler, STQ or the release's own FP8 trunk and MXFP4 experts, on any GPU (the
/// arms a GPU has are `device`'s): only the user's opt-out keeps one on MLX.
pub fn coolerGap(_: *const Config) ?[]const u8 {
    return null;
}

pub fn deinit(xfm: Model) void {
    tp_kit.deinitWithTp(xfm, deinitLocal);
}

fn deinitLocal(xfm: Model) void {
    dsv41_state.of(xfm).deinit(xfm.allocator);
    arch_host.deinitHost(xfm);
}

pub fn resetCache(xfm: Model) !void {
    return tp_kit.resetCacheWithTp(xfm, null, resetCacheLocal);
}

fn resetCacheLocal(xfm: Model) !void {
    const st = dsv41_state.of(xfm);
    if (st.model) |m| if (m.kv_offload) |rt| rt.resetAllSlots();
    st.reset();
    return arch_host.resetHost(xfm);
}

/// What a DeepSeek load's pipeline manifest is keyed by (`dsv41_pipelines.scopeKey`): pure over `config` so
/// `model_load.beginPipelinesAsync` overlaps Metal pipeline preloading with trunk weight I/O.
pub fn coolerPipelineScope(config: *const Config) [16]u8 {
    return @import("dsv41_pipelines.zig").scopeKey(config);
}

fn linRateTag(l: @import("dsv41_types.zig").Lin) u64 {
    if (l.stq) |q| {
        const sh = mlx.getShape(q.p.trellis);
        return if (sh.len > 0) 2 + @as(u64, @intCast(sh[sh.len - 1])) else 2;
    }
    if (l.s.ctx != null) return 1;
    return 0;
}

/// What the arch warm's kernels follow beside the scope: the wide prefill width, joined row count, DSpark, vision
/// tower, spill pools, lent routes, wide arms, activation dtype, embed/trunk quant rates, engine plan, and expert cache sizing.
pub fn archWarmMarker(
    scope: [16]u8,
    config: *const Config,
    m: *const @import("dsv41_types.zig").Model,
    engine: ?*const @import("../expert_stream_types.zig").Engine,
    stq: ?*const @import("dsv41_types.zig").StqStreamOpaque,
    width: usize,
) [16]u8 {
    const manifest = @import("../pipeline_manifest.zig");
    var d: manifest.Digest = .{};
    @import("../arch/cooler_pipelines.zig").addCommonWarmScope(
        &d,
        "dsv41 arch warm",
        scope,
        if (m.serves_rows) m.servedJoinedRows() else 1,
        null,
        engine,
        config,
    );
    d.addInt("width", width);
    d.addInt("act", @as(u32, @bitCast(@backingInt(m.act))));
    d.addInt("embed affine", @intFromBool(m.embed.scales.ctx != null));
    d.addInt("embed bits", @intCast(@max(m.embed.bits, 0)));
    d.addInt("embed group", @intCast(@max(m.embed.group, 0)));
    d.addInt("head lin", linRateTag(m.head));
    for (m.layers) |*ly| {
        for ([_]@import("dsv41_types.zig").Lin{
            ly.wq_a,      ly.wq_b,      ly.wkv,       ly.wo_a, ly.wo_b,
            ly.shared[0], ly.shared[1], ly.shared[2],
        }) |l| d.addInt("trunk lin", linRateTag(l));
        if (ly.comp) |cw| {
            d.addInt("comp wkv", linRateTag(cw.wkv));
            if (cw.wgate) |wg| d.addInt("comp wgate", linRateTag(wg));
        }
        if (ly.idx) |iw| {
            d.addInt("idx wq_b", linRateTag(iw.wq_b));
            d.addInt("idx weights_proj", linRateTag(iw.weights_proj));
            if (iw.wk) |wk| d.addInt("idx wk", linRateTag(wk));
        }
    }
    for (m.engrams) |*eg| d.addInt("engram wkv", linRateTag(eg.wkv));
    d.addInt("kv offload", @intFromBool(m.kv_offload != null));
    if (m.kv_offload) |rt| {
        d.addInt("kv offload page bytes", rt.geometry.page_bytes);
        d.addInt("kv offload slabs", rt.n_slabs);
    }
    d.addInt("dspark", @intFromBool(m.dspark != null));
    if (m.lookup_spec and m.dspark == null) {
        d.addInt("lookup spec", 1);
        d.addInt("lookup verify max", dsv41_plan.verifyMax(m));
    }
    if (m.dspark) |ds_w| {
        d.addInt("dspark main_proj", linRateTag(ds_w.main_proj));
        d.addInt("dspark stq", ds_w.stq.len);
        for (ds_w.stq) |rb| {
            d.addInt("dspark stq tile_major", @intFromBool(rb.tile_major));
            for (rb.rates[0..rb.count]) |grp| {
                for (grp) |r| d.addInt("dspark stq rate", r);
            }
        }
    }
    d.addInt("spill pools", @intFromBool(m.cfg.spill_pools));
    if (m.cfg.non_bos_mask.has_any) d.addInt("non bos guard", 1);
    if (config_file.verifyMaskTau() > 0.0) d.addInt("verify mask", 1);
    d.addInt("lent routes", @intFromBool(if (stq) |st| @import("dsv41_forward_call.zig").stqStreamHasBorrow(st) else false));
    const dsv41_kernels = @import("dsv41_forward_call.zig");
    if (m.fused) d.add("hc expand", @tagName(dsv41_kernels.hcExpandMode()));
    if (dsv41_kernels.attnSmatOn()) d.addInt("attn smat", 1);
    if (dsv41_kernels.indexSmatOn()) d.addInt("index smat", 1);
    d.addInt("wide arms", if (m.cfg.wide_arms) |wa|
        (@as(u64, @intFromBool(wa.expand_fused)) | (@as(u64, @intFromBool(wa.engram_fused)) << 1) | (@as(u64, @intFromBool(wa.grouped_heads)) << 2))
    else
        0xff);
    if (tp.on()) {
        d.addInt("tp rank", tp.shared().rank);
        d.addInt("tp world_size", tp.shared().size);
    }
    if (config_file.burstEditConfig().enabled and m.hasVerifySlack()) d.addInt("burst edit slack", config_file.verifySlack());
    if (m.loop) |lp| {
        d.addInt("loop active", 1);
        d.addInt("loop core start", lp.meta.core_start);
        d.addInt("loop core end", lp.meta.core_end);
        d.addInt("loop entry rank", lp.meta.entry_rank);
        d.addInt("loop round", @backingInt(lp.meta.round));
        d.addInt("loop control", @intFromBool(lp.meta.control));
        d.addInt("loop digest", lp.digest);
        if (lp.earlyExitActive()) d.addInt("loop early exit", 1);
        if (lp.ring_window != 0) d.addInt("loop ring window", lp.ring_window);
    }
    return d.hex();
}

pub fn warmup(xfm: Model) !void {
    return tp_kit.warmupWithTp(xfm, warmupLocal);
}

fn warmupLocal(xfm: Model) !void {
    const ds = dsv41_state.of(xfm);
    const m = ds.model orelse return xfm.warmupTrunk();
    const load_clock = @import("../load_clock.zig");
    const w: usize = if (xfm.config.static_prefill_chunk > 0) @intCast(xfm.config.static_prefill_chunk) else config_file.warm_width;
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const marker: ?[16]u8 = if (!tp.on())
        (if (cooler_pipelines.settledScope()) |scope|
            archWarmMarker(scope, &xfm.config, m, xfm.expert_stream, ds.stq_experts, w)
        else
            null)
    else
        null;
    if (cooler_pipelines.takeWarmMarker(marker, "[warm] dsv41 arch warmup skipped: the manifest holds all arch, wide and trunk pipelines\n")) return;
    const warm_t0 = load_clock.now();
    const made_before = mlx.engine.pipelinesMade();
    try serving.warmAllAt(xfm, m, ds.stq_experts, .all, w);
    try arch_host.warmupHost(xfm);
    cooler_pipelines.recordWarmMarker("dsv41 arch warm", marker);
    const made = mlx.engine.pipelinesMade();
    load_clock.warmDone(warm_t0, made.ns -| made_before.ns, made.count -| made_before.count);
    mlx.engine.trim();
}

pub const host_sized_plan = true;

/// Records narrow worst-case plans and sample draws before the warm (`planRecord`) so candidate prefill chunks price against them.
pub fn planRecord(xfm: Model, loaded_tower: ?*@import("../arch/media.zig").Tower) !void {
    const ds = dsv41_state.of(xfm);
    const m = ds.model orelse return error.Dsv41NoModel;
    if (m.plans != null or m.recorded != null) return;
    const reach: usize = bills_ledger.recordReachForRoom(&xfm.config, bills_ledger.openLedgerRoom(&xfm.config));
    const joined: usize = if (m.serves_rows) m.servedJoinedRows() else 0;
    const masks: dsv41_sample_plan.Masks = .{ .suppress = xfm.suppress_mask };
    const is_tp_follower = if (xfm.config.tpSlicePlan() catch null) |pl| pl.rank > 0 else false;
    const loaded_dsv41_tower: ?*const dsv41_vision.Dsv41Vision = if (loaded_tower) |t|
        if (t.asConst(.dsv41, media.Tower)) |mt| &mt.inner else null
    else
        null;
    const vision_tower_ready = m.cfg.vision != null and xfm.config.visionEnabled() and !is_tp_follower and
        if (loaded_tower != null)
            loaded_dsv41_tower != null
        else
            (xfm.config.vision_dynamic or (ds.loader_weights != null and ds.loader_weights.?.get("vision.patch_embed.proj.weight") != null));
    const vision_quantized = if (!vision_tower_ready)
        false
    else if (loaded_dsv41_tower) |t|
        (t.blocks.len > 0 and t.blocks[0].wqkv.q != null)
    else
        !@import("../vision_common_types.zig").shared().vision_bf16;
    const max_patches: u64 = if (vision_tower_ready) @import("../arch/media.zig").maxImagePatches(media.preproc(&xfm.config)) else 0;

    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const env_key: ?[32]u8 = if (cooler_pipelines.hostPlanKey()) |mk|
        dsv41_plan.envelopeKeyFor(mk, m, xfm.expert_stream, reach, 0, joined, vision_tower_ready, vision_quantized, max_patches, masks.suppress != null)
    else
        null;
    if (cooler_pipelines.loadHostPlan(xfm.allocator, dsv41_plan.envelope_arch, env_key)) |loaded_in| {
        var loaded = loaded_in;
        defer loaded.deinit(xfm.allocator);
        m.recorded = try dsv41_plan.restoreFromEnvelope(m, xfm.allocator, reach, joined, masks, &loaded);
        if (!cooler_pipelines.planEnvelopeReadAllowed()) m.recorded.?.envelope_dirty = true;
        return;
    }

    const p = try dsv41_plan.record(m, xfm.allocator, reach, 0, joined);
    errdefer {
        p.deinit();
        xfm.allocator.destroy(p);
    }
    try dsv41_sample_plan.record(m, p, masks);
    if (vision_tower_ready) {
        if (loaded_tower) |t| {
            if (t.as(.dsv41, media.Tower)) |mt| {
                try dsv41_plan.recordEncode(p, .{ .tower = &mt.inner, .max_patches = max_patches });
            }
        } else if (xfm.config.vision_dynamic) {
            var dry = try dsv41_vision.Dsv41Vision.initDryForPlan(xfm.allocator, xfm.config);
            defer dry.deinit();
            try dsv41_plan.recordEncode(p, .{ .tower = &dry, .max_patches = max_patches });
        } else if (ds.loader_weights) |w| if (w.get("vision.patch_embed.proj.weight") != null) {
            var tower = try dsv41_vision.Dsv41Vision.initForPlan(xfm.allocator, xfm.config, w);
            defer tower.deinit();
            try dsv41_plan.recordEncode(p, .{ .tower = &tower, .max_patches = max_patches });
        };
    }
    p.envelope_key = env_key;
    p.envelope_dirty = env_key != null;
    m.recorded = p;
}

/// Arena bytes held with prefill chunks of `chunk` rows; null on MLX or when no plans are recorded/built.
pub fn planArena(xfm: Model, chunk: u32) !?u64 {
    const m = dsv41_state.modelOf(xfm) orelse return null;
    const p = m.recorded orelse m.plans orelse return null;
    const need = try dsv41_plan.regionAt(m, p, @min(@as(usize, chunk), p.reach));
    const media_bytes = dsv41_plan.followerMediaCapacity(m, p, chunk);
    return p.billedArenaBytesWith(need) +| @import("../tensor/pool_class.zig").poolBytes(media_bytes);
}

/// Finalizes recorded plans at the widest chosen prefill chunk and allocates the shared static arena + tail alias.
pub fn planBuild(xfm: Model) !void {
    const m = dsv41_state.modelOf(xfm) orelse return error.Dsv41NoModel;
    if (m.plans != null) return;
    try planRecord(xfm, null);
    const p = m.recorded.?;
    const chunk = @min(@import("../prefill_plan.zig").widestPrefillWidth(&xfm.config), p.reach);
    _ = try dsv41_plan.regionAt(m, p, chunk);
    const alias_eng = if (xfm.config.tail_alias_wide_arena or (@import("build_options").test_seams and dsv41_plan.forceAliasForTestPtr().*))
        dsv41_plan.aliasEngineForServing(xfm.expert_stream)
    else
        null;
    try dsv41_plan.makeArenaWithBorrowBudget(m, p, alias_eng, .within_wide);
    if (p.envelope_dirty) dsv41_plan.saveEnvelope(p);
    m.recorded = null;
    m.plans = p;
}

const SampleHost = @import("../arch/cooler_kit.zig").SampleAndForwardHost(struct {
    pub const state_mod = dsv41_state;
    pub const sample_plan = dsv41_sample_plan;
    pub const serves_field = "serves_rows";
});

pub const sampleBegin = SampleHost.sampleBegin;
pub const sampleToken = SampleHost.sampleToken;
pub const sampleForced = SampleHost.sampleForced;
pub const sampleEnd = SampleHost.sampleEnd;
pub const sampleFail = SampleHost.sampleFail;
pub const forwardIds = SampleHost.forwardIds;

/// Output logit dtypes emitted by forward passes, preserving sample-arena sizing contracts during warm.
pub const warm_logits_dtypes: []const mlx.mlx_dtype = &.{.float32};

/// Dry-discovers served Metal pipelines for `cooler_warm` across narrow, wide, beside, and deep-context shapes.
pub fn warmDryPipelines(xfm: Model, chunk: u32, beside: u32) !bool {
    const m = dsv41_state.modelOf(xfm) orelse return false;
    return dsv41_plan.makeWarmPipelines(m, xfm.allocator, chunk, beside, xfm.expert_stream);
}

/// Tensor-parallel follower loop (`arch/serve.zig` `followLoop`), dispatching incoming TP commands on rank > 0.
pub fn followLoop(xfm: Model) !void {
    return serving.followLoop(xfm);
}

pub fn forward(xfm: Model, ctx: *trunk.ForwardCtx, ids: mlx.mlx_array) !mlx.mlx_array {
    return serving.forwardDsv41With(xfm, ctx, ids, dsv41_state.modelOf(xfm).?);
}

pub fn macroPrefillChunkMax(xfm: Model, ctx: *const trunk.ForwardCtx, base_step: usize) usize {
    return @import("dsv41_forward_call.zig").chunkMaxFor(xfm, ctx, base_step);
}

pub fn forwardMacroPrefillIds(xfm: Model, ctx: *trunk.ForwardCtx, ids: []const i32) !mlx.mlx_array {
    return serving.forwardDsv41HostIds(xfm, ctx, ids);
}

// DeepSeek drafts with DSpark from its own stages, so nothing projects through the shell's
// empty head.
pub const lmHeadForDraft = SampleHost.lmHeadForDraft;

/// One request at a time, unless the load joins rows: each request then runs a decode state of its own.
pub const ownsModuleDecodeState = SampleHost.ownsModuleDecodeState;

/// Unified dimensionless log-weight scale for `--expert-cache-bias verylow|low|medium|high|max|auto`.
pub const cache_bias_scale = @import("../expert_bias/preset.zig").CacheBiasScale.unified;

pub const ExpertBiasSpec = struct {
    const contract = @import("../expert_bias/contract.zig");
    pub const descriptor: contract.BiasSpecDescriptor = .{
        .arch = "dsv41",
        .supports_auto = true,
        .has_gap_sampler = true,
        .has_warmup_guard = true,
        .has_prefix_isolation = true,
        .preset_scale = cache_bias_scale,
    };

    pub fn routerScoreKind(config: *const Config) ?contract.RouterScoreKind {
        return if (config.expert_layout == .trellis_k4) .positive_score_with_bias else null;
    }
};

pub const expert_bias_token = @import("../expert_bias/contract.zig").bindModel(ExpertBiasSpec);

pub fn expertStream(config: *const Config) admission.ExpertStreamTraits {
    const stq = config.expert_layout == .trellis_k4;
    return .{ .drop_expert = true, .prefetch = true, .cache_bias = stq, .cache_bias_auto = stq, .tile_major = stq, .stq_experts = if (config_file.ofPtr(config)) |c| c.expert_dec != null else false };
}

pub const memory_bill = struct {
    pub const envelope_arch: []const u8 = dsv41_plan.envelope_arch;

    pub fn hasMtpTensors(catalog: *const @import("../checkpoint_catalog.zig").CheckpointCatalog) bool {
        return catalog.hasPrefix("mtp.");
    }

    pub fn catalogResidentSplit(
        allocator: std.mem.Allocator,
        catalog: *const @import("../checkpoint_catalog.zig").CheckpointCatalog,
        config: *const Config,
        _: bool,
        want_vision: bool,
        mtp_on: bool,
        _: bool,
        vision_bf16: bool,
    ) !?@import("../model_weights.zig").ResidentSplit {
        const dsv41_source = @import("dsv41_source.zig");
        const want_stages = mtp_on and dsv41_source.shipsDsparkFromCatalog(catalog);
        const tp_plan = try config.tpSlicePlan();
        const is_tp_follower = if (tp_plan) |pl| pl.rank > 0 else false;
        return try dsv41_source.streamedSplitFromCatalogWithParts(
            allocator,
            catalog,
            want_stages,
            want_vision and !is_tp_follower,
            want_vision or config.visionEnabled(),
            vision_bf16,
            tp_plan,
        );
    }
};

test "a model stamped as dsv41 is dispatched to dsv41" {
    const meta = @import("../arch/meta.zig");
    const arch_handle = @import("../arch/handle.zig");
    const tag = meta.ofModelType(model_types[0]) orelse return;
    var xfm: Trunk = undefined;
    xfm.arch = tag;
    try std.testing.expectEqual(tag, arch_handle.handleOf(&xfm).tag);
}

test "dsv41 TpModelSpec wireGeometry validates 10240 B row against 16 KiB Bucket 0" {
    const t = std.testing;
    try t.expect(comptime tp.leader.allowsShardedDrafter(TpModelSpec));
    _ = tp.leader.shardedDrafter(TpModelSpec);
    try t.expectEqualStrings("dsv41", tp_arch_token.arch_name);
    try t.expectEqual(tp.Locality.tp_sharded, tp_arch_token.drafter_locality);
    try t.expectEqual(tp.Locality.tp_sharded, tp_arch_token.head_locality);
    try t.expect(tp_arch_token.spec_capable);
    const own = try config_file.parseText(config_file.release_config);
    const cfg: Config = (Config{ .model_type = "deepseek_v41" }).withOwnConfig(own);
    const wg = TpModelSpec.wireGeometry(&cfg);
    try t.expectEqual(@as(u32, 5120), wg.fused_allreduce_cols);
    try t.expectEqual(@as(u32, 10240), wg.max_row_bytes);
    try wg.validateBucket0(16384);
    try t.expectEqual(@as(usize, 48), wg.rdmaZeroCreditMaxRows());
    const sp = (try tpShardSpec(&cfg, 1, 2)).?;
    try sp.validateWithToken(tp_arch_token);
    try t.expectEqual(tp.TpWorld.tp2, sp.size);
    try t.expectEqual(@as(u32, 1), sp.rank);
    try t.expectEqual(tp.ShardRange{ .lo = 32, .hi = 64, .total = 64 }, sp.attn_heads);
    try t.expect(sp.headShardActive());
    try t.expect(sp.drafterActiveOnRank());
}

test "dsv41 TpModelSpec.specProfile covers all expert layouts and TpWorld sizes with Wave 1-6 parity" {
    const t = std.testing;
    const own = try config_file.parseText(config_file.release_config);
    const layouts = [_]struct { layout: @import("../expert_quant.zig").Layout, want_codec: tp.CodecKind }{
        .{ .layout = .trellis_k4, .want_codec = .stq_trellis },
        .{ .layout = .pair1_w12, .want_codec = .stq_pair1 },
        .{ .layout = .mxfp4_w12, .want_codec = .mxfp4_dense },
        .{ .layout = .mxfp4_w123, .want_codec = .mxfp4_dense },
        .{ .layout = .mxfp4_w12_ragged, .want_codec = .mxfp4_ragged },
    };
    for (layouts) |lc| {
        var cfg: Config = (Config{ .model_type = "deepseek_v41", .expert_layout = lc.layout }).withOwnConfig(own);
        for (std.enums.values(tp.TpWorld)) |world| {
            const desc = TpModelSpec.specProfile(&cfg, world);
            try t.expectEqual(lc.want_codec, desc.codec);
            try t.expectEqual(world, desc.tp_world);
            try t.expectEqual(tp.Locality.tp_sharded, desc.drafter_locality);
            try t.expectEqual(tp.Locality.tp_sharded, desc.head_locality);
            if (world == .tp1) {
                try t.expectEqual(@as(usize, 0), desc.cost_policy.resident.cliff_rows);
                try t.expectEqual(@as(usize, 0), desc.cost_policy.resident.cliff_rows_2);
                try t.expectEqual(@as(usize, 0), desc.cost_policy.resident.rdma_zero_credit_max_rows);
                try t.expectApproxEqAbs(@as(f32, 14.5), desc.solo_priors.plain_ms, 1e-6);
                try t.expectApproxEqAbs(@as(f32, 2.5), desc.solo_priors.step_ms, 1e-6);
            } else {
                try t.expectEqual(@as(usize, 16), desc.cost_policy.resident.cliff_rows);
                try t.expectEqual(@as(usize, 32), desc.cost_policy.resident.cliff_rows_2);
                try t.expectEqual(@as(usize, 48), desc.cost_policy.resident.rdma_zero_credit_max_rows);
                try t.expect(desc.solo_priors.step_ms < 2.5);
            }
        }
    }
}

test "dsv41 arch: archWarmMarker distinguishes prefill width, joined rows, vision, spill pools, wide arms, embed quant and dtype" {
    const own = try config_file.parseText(config_file.release_config);
    const none: mlx.mlx_array = .{ .ctx = null };
    var m: @import("dsv41_types.zig").Model = undefined;
    m.cfg = own;
    m.cfg.spill_pools = false;
    m.cfg.wide_arms = config_file.WideArms.kernels;
    m.fused = true;
    m.act = .bfloat16;
    m.embed = .{ .w = none };
    m.head = .{ .w = none };
    m.layers = &.{};
    m.engrams = &.{};
    m.serves_rows = false;
    m.joined_rows_cap = 0;
    m.dspark = null;
    m.loop = null;
    m.kv_offload = null;
    const cfg: Config = (Config{ .model_type = "deepseek_v41", .keeps_tower = false, .expert_cache_bytes = 64 << 20 }).withOwnConfig(own);
    const scope: [16]u8 = @splat('d');
    const base = archWarmMarker(scope, &cfg, &m, null, null, 2048);
    try std.testing.expect(!std.mem.eql(u8, &base, &archWarmMarker(scope, &cfg, &m, null, null, 1024)));
    var cfg_v = cfg;
    cfg_v.keeps_tower = true;
    try std.testing.expect(!std.mem.eql(u8, &base, &archWarmMarker(scope, &cfg_v, &m, null, null, 2048)));
    var m_spill = m;
    m_spill.cfg.spill_pools = true;
    try std.testing.expect(!std.mem.eql(u8, &base, &archWarmMarker(scope, &cfg, &m_spill, null, null, 2048)));
    var m_arms = m;
    m_arms.cfg.wide_arms = .{ .expand_fused = false, .engram_fused = true, .grouped_heads = true };
    try std.testing.expect(!std.mem.eql(u8, &base, &archWarmMarker(scope, &cfg, &m_arms, null, null, 2048)));
    var m_embed = m;
    m_embed.embed.bits = 4;
    m_embed.embed.group = 64;
    try std.testing.expect(!std.mem.eql(u8, &base, &archWarmMarker(scope, &cfg, &m_embed, null, null, 2048)));
    var m_act = m;
    m_act.act = .float16;
    try std.testing.expect(!std.mem.eql(u8, &base, &archWarmMarker(scope, &cfg, &m_act, null, null, 2048)));
    var m_guard = m;
    m_guard.cfg.non_bos_mask = config_file.NonBosMask.builtin1214();
    try std.testing.expect(!std.mem.eql(u8, &base, &archWarmMarker(scope, &cfg, &m_guard, null, null, 2048)));
    {
        const prev_tau = config_file.verifyMaskTauForTestPtr().*;
        defer config_file.verifyMaskTauForTestPtr().* = prev_tau;
        config_file.verifyMaskTauForTestPtr().* = 0.0;
        const mk_vm_off = archWarmMarker(scope, &cfg, &m, null, null, 2048);
        config_file.verifyMaskTauForTestPtr().* = 0.12;
        const mk_vm_on1 = archWarmMarker(scope, &cfg, &m, null, null, 2048);
        config_file.verifyMaskTauForTestPtr().* = 0.25;
        const mk_vm_on2 = archWarmMarker(scope, &cfg, &m, null, null, 2048);
        try std.testing.expect(!std.mem.eql(u8, &mk_vm_off, &mk_vm_on1));
        try std.testing.expectEqualSlices(u8, &mk_vm_on1, &mk_vm_on2);
    }
    {
        const dsv41_kernels = @import("dsv41_forward_call.zig");
        const attn_override = dsv41_kernels.attnSmatOverridePtr();
        const idx_override = dsv41_kernels.indexSmatOverridePtr();
        const prev_attn = attn_override.*;
        const prev_idx = idx_override.*;
        defer {
            attn_override.* = prev_attn;
            idx_override.* = prev_idx;
        }
        attn_override.* = true;
        idx_override.* = false;
        const mk_attn = archWarmMarker(scope, &cfg, &m, null, null, 2048);
        try std.testing.expect(!std.mem.eql(u8, &base, &mk_attn));
        attn_override.* = false;
        idx_override.* = true;
        const mk_idx = archWarmMarker(scope, &cfg, &m, null, null, 2048);
        try std.testing.expect(!std.mem.eql(u8, &base, &mk_idx));
        try std.testing.expect(!std.mem.eql(u8, &mk_attn, &mk_idx));
    }
}

test "dsv41 arch: residentExtra tiers Auto Engram at 256 GiB and stays stable across --memory-budget-gb" {
    const status = @import("../status.zig");
    const engram_store = @import("../engram_store_types.zig");
    const gib: u64 = 1 << 30;
    const own = try config_file.parseText(config_file.release_config);
    var cfg: Config = (Config{ .model_type = "deepseek_v41" }).withOwnConfig(own);

    const saved_total = status.shared().total_mem_override;
    defer status.shared().total_mem_override = saved_total;

    // Below 256 GiB (128 GiB and exact boundary 256 GiB - 1): 1M RowCache + disk scales (~545 MiB).
    for ([_]u64{ 128 * gib, 256 * gib - 1 }) |ram| {
        status.shared().total_mem_override = ram;
        const plan_low = engram_store.hostPlanWith(own.engram, 0, .{});
        try std.testing.expectEqual(engram_store.cache_rows, plan_low.cache_rows_per_table);
        try std.testing.expect(!plan_low.resident_scales);
        try std.testing.expectEqual(plan_low.totalBytes(), residentExtra(&cfg));
    }

    // At/above 256 GiB: 4M RowCache + resident e8m0 scales (~3.76 GB), stable across --memory-budget-gb.
    status.shared().total_mem_override = 256 * gib;
    const plan_high = engram_store.hostPlanWith(own.engram, 0, .{});
    try std.testing.expectEqual(engram_store.expanded_cache_rows, plan_high.cache_rows_per_table);
    try std.testing.expect(plan_high.resident_scales);
    for ([_]u32{ 0, 2400, 1140 }) |budget| {
        cfg.expert_memory_budget_tenths = budget;
        try std.testing.expectEqual(plan_high.totalBytes(), residentExtra(&cfg));
    }
    try std.testing.expectEqual(@as(u64, 0), bill.engramHeadroomBytes(&cfg));
    status.shared().total_mem_override = 512 * gib;
    cfg.expert_memory_budget_tenths = 0;
    try std.testing.expectEqual(plan_high.totalBytes(), residentExtra(&cfg));
    cfg.overrides.memory_budget_tenths = 1920;
    try std.testing.expectEqual(@as(u64, 0), bill.engramHeadroomBytes(&cfg));
    try std.testing.expectEqual(plan_high.totalBytes(), residentExtra(&cfg));
}

pub fn reconfigSeats(xfm: Model, n: u32) bool {
    const dsv41_model = @import("dsv41_forward_call.zig");
    const m = dsv41_state.modelOf(xfm) orelse return true;
    if (m.kv_offload) |rt| {
        const pool_bytes = @as(u64, rt.n_slabs) * rt.geometry.page_bytes;
        if (n > rt.max_slots or bill.offloadAdmittedConcurrency(&m.cfg, pool_bytes, n, rt.lru_headroom_slabs) < n) return false;
    }
    if (!m.serves_rows) return n <= 1;
    const max_rows = m.servedJoinedRows();
    if (max_rows > 0 and n > max_rows) return false;
    if (m.plans) |p| if (p.joined > 0 and n > p.joined) return false;
    if (m.pass_fixed) |pf| if (n > pf.slot_cap) return false;
    dsv41_model.setSeats(m, n) catch return false;
    return true;
}

pub fn reconfigLoopParams(
    allocator: std.mem.Allocator,
    xfm: Model,
    config: *Config,
    depth_opt: ?u32,
    cd_omega_opt: ?f64,
    cd_ref_opt: ?@import("../loop_spec.zig").CdRef,
    exit_cos_opt: ?f64,
) bool {
    const loop_spec = @import("../loop_spec.zig");
    const dsv41_loop = @import("dsv41_loop.zig");
    const dsv41_model = @import("dsv41_forward_call.zig");
    const m = dsv41_state.modelOf(xfm) orelse return false;
    const lp = m.loop orelse return false;
    if (cd_omega_opt) |o| {
        if (!std.math.isFinite(o) or o < 0 or o > loop_spec.max_cd_omega) return false;
    }
    if (exit_cos_opt) |ec| {
        if (!std.math.isFinite(ec) or ec < 0 or ec > loop_spec.default_exit_cos) return false;
    }
    const spec: loop_spec.LoopSpec = .{
        .enabled = true,
        .depth = depth_opt,
        .cd_omega = if (cd_omega_opt) |o| @floatCast(o) else 0,
        .cd_omega_given = cd_omega_opt != null,
        .cd_ref = cd_ref_opt orelse .prev,
        .cd_ref_given = cd_ref_opt != null,
        .exit_cos = if (exit_cos_opt) |ec| @floatCast(ec) else loop_spec.default_exit_cos,
        .exit_cos_given = exit_cos_opt != null,
    };
    if (dsv41_loop.refusal(spec, lp.meta, m.cfg.layers) != null) return false;
    const eff_depth = lp.meta.effectiveDepth(spec);
    const eff_omega = lp.meta.effectiveCdOmega(spec, eff_depth);
    const eff_ref = lp.meta.effectiveCdRef(spec);
    const raw_exit: f32 = if (exit_cos_opt) |ec| @floatCast(ec) else loop_spec.default_exit_cos;
    const eff_exit: f32 = if (eff_depth >= 3 and !tp.on() and std.math.isFinite(raw_exit) and raw_exit > 0.0 and raw_exit < loop_spec.default_exit_cos)
        raw_exit
    else
        0;
    if (m.plans != null) {
        // Under sealed Cooler plans, depth/cd_armed/cd_ref/early_exit_active shape the recorded plan envelope;
        // pure scalar changes (`cd_omega` while cd_armed unchanged, `exit_cos` while early_exit unchanged) apply in place.
        const next_cd_armed = eff_depth > 1 and eff_omega > 0;
        const next_early_exit = eff_exit > 0;
        if (eff_depth != lp.depth or next_cd_armed != lp.cdArmed() or eff_ref != lp.cd_ref or next_early_exit != lp.earlyExitActive()) {
            return false;
        }
        lp.cd_omega = if (eff_depth > 1) eff_omega else 0;
        lp.early_exit_cos = eff_exit;
        lp.resetEarlyExitStats();
    } else {
        var visit_sched: ?[]u16 = null;
        defer if (visit_sched) |vs| allocator.free(vs);
        if (xfm.expert_stream != null and eff_depth > 1) {
            const n_visits = dsv41_loop.visits(lp.meta, m.cfg.layers, eff_depth);
            const vs = allocator.alloc(u16, n_visits) catch return false;
            visit_sched = vs;
            for (vs, 0..) |*dst, v| dst.* = @intCast(dsv41_loop.visitLayer(lp.meta, eff_depth, v));
        }

        const prev_depth = lp.depth;
        const prev_digest = lp.digest;
        const prev_omega = lp.cd_omega;
        const prev_ref = lp.cd_ref;
        const prev_exit = lp.early_exit_cos;
        const prev_extra = m.cfg.loopExtraLayers();
        const prev_res = m.cfg.loopResidentBytes();
        xfm.resetCache() catch return false;
        dsv41_model.setLoopParams(m, eff_depth, eff_omega, eff_ref, raw_exit) catch return false;
        if (xfm.expert_stream) |engine| {
            engine.setVisitSchedule(visit_sched) catch {
                lp.depth = prev_depth;
                lp.digest = prev_digest;
                lp.cd_omega = prev_omega;
                lp.cd_ref = prev_ref;
                lp.early_exit_cos = prev_exit;
                m.cfg.setLoopStats(prev_extra, prev_res);
                return false;
            };
        }
    }
    const active = lp.depth > 1 or lp.meta.control;
    xfm.config.loop.active = active;
    xfm.config.loop.depth = @intCast(lp.depth);
    xfm.config.loop.cd_omega = lp.cd_omega;
    xfm.config.loop.cd_ref = lp.cd_ref;
    xfm.config.loop.exit_cos = if (lp.earlyExitActive()) lp.early_exit_cos else loop_spec.default_exit_cos;
    xfm.config.loop.digest = lp.digest;
    if (config_file.ofMut(&xfm.config)) |c| c.setLoopStats(m.cfg.loopExtraLayers(), m.cfg.loopResidentBytes());
    config.loop = xfm.config.loop;
    if (config_file.ofMut(config)) |c| if (config_file.ofPtr(&xfm.config)) |xc| c.setLoopStats(xc.loopExtraLayers(), xc.loopResidentBytes());
    return true;
}

pub const adaptive = @import("dsv41_adaptive.zig");

pub const billing_traits: traits.BillingTraits = traits.make(traits.BillingTraits, .{
    .ablation_workspace = bill.ablationWorkspace,
    .billed_parked_bytes = bill.billedParkedBytes,
    .ced_capture_stride = bill.cedCaptureStride,
    .checkpoint_reserve = bill.checkpointReserve,
    .checkpoints_required = prefix.checkpointsRequired,
    .chunk_growth_bytes = bill.chunkGrowthBytes,
    .chunk_transient_at = bill.chunkTransientAt,
    .commit_bytes = bill.commitBytes,
    .cooler_pipeline_scope = coolerPipelineScope,
    .disk_token_bytes = bill.diskTokenBytes,
    .engram_host_bytes = engramHostBytes,
    .ledger_terms = bill.ledgerTerms,
    .ledger_wide_chunk_max = bill.ledgerWideChunkMax,
    .load_ships_head = load.shipsHead,
    .neutral_chunk_width = bill.neutralChunkWidth,
    .neutral_chunk_width_env = bill.neutralChunkWidthEnv,
    .parked_bytes = bill.parkedBytes,
    .prefill_chunk_load_line = bill.prefillChunkLoadLine,
    .request_bill = bill.requestBill,
    .request_bill_context_upper = bill.requestBillContextUpper,
    .reusable_under_cap = bill.reusableUnderCap,
    .room_after = bill.roomAfter,
    .serve_planned_borrow_bytes = flags.serve.plannedBorrowBytes,
    .session_bytes = bill.sessionBytes,
    .slot_ring = bill.slotRing,
    .supports_adaptive = true,
    .transient_reserve = bill.transientReserve,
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
    .drop_host_arrays = @import("dsv41_forward_call.zig").dropSide,
    .follow_loop = followLoop,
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
    .serve_install = flags.serve.install,
    .serve_uninstall = flags.serve.uninstall,
    .serve_unload_model = flags.serve.unloadModel,
    .serve_enter_vision = flags.serve.enterVision,
    .serve_leave_vision = flags.serve.leaveVision,
    .serve_load_lines = flags.serve.loadLines,
    .load_weights = load.weights,
    .load_follow_until_warm_done = load.followUntilWarmDone,
    .load_refusals = .{
        .ssd_budget_below_vision = load.refusals.SsdBudgetBelowVision,
    },
    .adaptive_enabled = adaptive.enabled,
    .adaptive_attach_profiles = adaptive.attachProfiles,
    .adaptive_rebind = adaptive.rebind,
    .adaptive_follow = adaptive.follow,
    .adaptive_stamp_identity = adaptive.stampIdentity,
    .adaptive_capture = adaptive.snapshots.capture,
    .adaptive_park_all = adaptive.snapshots.parkAll,
    .adaptive_attach = adaptive.snapshots.attach,
    .reconfig_seats = reconfigSeats,
    .reconfig_loop_params = reconfigLoopParams,
    .prefetch_lead_rows = 3,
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
        .capture_checkpoint = prefix.captureCheckpoint,
        .row_caps = prefix.rowCaps,
        .bind_rows = prefix.bindRows,
        .checkpoint_max = prefix.checkpointMax,
        .disk_checkpoint_cap = prefix.disk_checkpoint_cap,
        .set_disk_grown_spec = prefix.setDiskGrownSpec,
        .disk_layout_key = prefix.diskLayoutKey,
        .reset = prefix.reset,
        .state_digest = prefix.stateDigest,
        .live_variant = prefix.liveVariant,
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
        .lookup_only = drafter.lookupOnly,
        .drafter_diag = drafter.drafterDiag,
        .stage_block = drafter.stageBlock,
        .solo_cost_priors = drafter.soloCostPriors,
    },
);

pub const spec_round_traits: traits.SpecRoundTraits = traits.make(traits.SpecRoundTraits, .{
    .next_drafter_round = spec_rounds.nextDrafterRound,
    .drafter_resume_after_forced = spec_rounds.drafterResumeAfterForced,
});

test "dsv41 arch: reconfigSeats enforces joined plan and PassFixed slot_cap bounds and makePassFixed OOM leaves pass_fixed null" {
    const t = std.testing;
    const dsv41_model = @import("dsv41_forward_call.zig");
    const dsv41_store = @import("dsv41_store.zig");
    const test_support = @import("../test_support.zig");

    var xfm = test_support.testTrunk("deepseek_v41");
    const m = try t.allocator.create(dsv41_model.Model);
    m.* = .{
        .gpa = t.allocator,
        .s = xfm.s,
        .cfg = try config_file.parseText(config_file.release_config),
        .serves_rows = true,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = mlx.mlx_array_new() },
        .head = .{ .w = mlx.mlx_array_new() },
        .norm = mlx.mlx_array_new(),
        .layers = &.{},
        .rope_plain = .{ .freqs = mlx.mlx_array_new() },
        .rope_yarn = .{ .freqs = mlx.mlx_array_new() },
    };
    defer m.deinit();
    dsv41_state.of(&xfm).model = m;
    defer dsv41_state.of(&xfm).model = null;

    var plans: dsv41_plan.Plans = .{ .gpa = t.allocator, .reach = 64, .joined = 12 };
    defer plans.deinit();
    var pf: dsv41_store.PassFixed = .{ .slot_cap = 8 };
    m.plans = &plans;
    defer m.plans = null;
    m.pass_fixed = &pf;
    defer m.pass_fixed = null;

    // Refuses growth past PassFixed.slot_cap (8), allows <= 8.
    try t.expect(reconfigSeats(&xfm, 4));
    try t.expectEqual(@as(usize, 4), m.seats.len);
    try t.expect(reconfigSeats(&xfm, 8));
    try t.expectEqual(@as(usize, 8), m.seats.len);
    try t.expect(!reconfigSeats(&xfm, 9));
    try t.expectEqual(@as(usize, 8), m.seats.len);

    // Without PassFixed, still refuses growth past plans.joined (12).
    m.pass_fixed = null;
    try t.expect(reconfigSeats(&xfm, 12));
    try t.expectEqual(@as(usize, 12), m.seats.len);
    try t.expect(!reconfigSeats(&xfm, 13));
    try t.expectEqual(@as(usize, 12), m.seats.len);

    // makePassFixed OOM leaves m.pass_fixed == null (no dangling pointer / UAF).
    m.gpa = t.failing_allocator;
    defer m.gpa = t.allocator;
    try expectError(error.OutOfMemory, m.makePassFixed(64));
    try t.expect(m.pass_fixed == null);
}

test "dsv41 arch: reconfigLoopParams preserves state on visit schedule OOM" {
    try checkLoopScheduleFailure(3, true);
}

test "dsv41 arch: reconfigLoopParams rolls back schedule install and clear during async load" {
    try checkLoopScheduleFailure(3, false);
    try checkLoopScheduleFailure(1, false);
}

fn checkLoopScheduleFailure(depth: u32, oom: bool) !void {
    const t = std.testing;
    const dsv41_model = @import("dsv41_forward_call.zig");
    const expert_stream = @import("../expert_stream_types.zig");
    var xfm = @import("../test_support.zig").testTrunk("deepseek_v41");
    xfm.cache = try @import("../kv_cache.zig").KVCache.init(t.allocator, 0);
    defer xfm.cache.deinit();
    xfm.moe_seq_offset = 7;
    var layers: [3]@import("dsv41_types.zig").Layer = undefined;
    var lp: dsv41_model.Loop = .{
        .meta = .{
            .core_start = 1,
            .core_end = 2,
            .passes = 3,
            .entry_rank = 1,
            .dim = 128,
            .hc = 4,
            .lora_scale = 1,
            .round = .trainer,
            .control = false,
            .entry_sha256 = @splat(0),
            .has_core = false,
            .has_coda = false,
        },
        .depth = 2,
        .cd_omega = 0.25,
        .entries = &.{},
        .core = &.{},
        .coda = &.{},
        .digest = 1,
        .resident_bytes = 128,
    };
    var m: dsv41_model.Model = .{
        .gpa = t.allocator,
        .s = .{},
        .cfg = try config_file.parseText(config_file.release_config),
        .act = .bfloat16,
        .qat_on = false,
        .embed = undefined,
        .head = undefined,
        .norm = undefined,
        .layers = &layers,
        .rope_plain = undefined,
        .rope_yarn = undefined,
        .loop = &lp,
    };
    m.cfg.layers = layers.len;
    m.cfg.setLoopStats(1, 64);
    dsv41_state.of(&xfm).model = &m;
    xfm.config.loop = .{ .active = true, .depth = 2, .cd_omega = lp.cd_omega };
    const before = xfm.config.loop;
    var config = xfm.config;

    // AsyncLoadActive is checked before the engine touches any prefetch resources.
    var engine: expert_stream.Engine = undefined;
    var task: expert_stream.AsyncTask = undefined;
    task.kind = .warm_cache;
    engine.async_task = if (oom) null else &task;
    xfm.expert_stream = &engine;
    const allocator = if (oom) t.failing_allocator else t.allocator;
    try t.expect(!reconfigLoopParams(allocator, &xfm, &config, depth, if (depth > 1) 0.5 else null, .first, if (depth > 1) 0.9 else null));
    try t.expectEqual(2, lp.depth);
    try t.expectEqual(@as(u64, 1), lp.digest);
    try t.expectEqual(0.25, lp.cd_omega);
    try t.expectEqual(.prev, lp.cd_ref);
    try t.expectEqual(0, lp.early_exit_cos);
    try t.expectEqual(1, m.cfg.loopExtraLayers());
    try t.expectEqual(64, m.cfg.loopResidentBytes());
    try t.expectEqualDeep(before, xfm.config.loop);
    try t.expectEqualDeep(before, config.loop);
    try t.expectEqual(if (oom) @as(usize, 7) else 0, xfm.moe_seq_offset);
}

test "dsv41 arch: reconfigLoopParams refreshes lp.digest and config.loop.digest across depth changes and rejects non-finite scalars" {
    const t = std.testing;
    const dsv41_model = @import("dsv41_forward_call.zig");
    const dsv41_loop = @import("dsv41_loop.zig");
    var xfm = @import("../test_support.zig").testTrunk("deepseek_v41");
    xfm.cache = try @import("../kv_cache.zig").KVCache.init(t.allocator, 0);
    defer xfm.cache.deinit();
    var layers: [3]@import("dsv41_types.zig").Layer = undefined;
    for (&layers) |*ly| {
        ly.lora = null;
        ly.folded_active = false;
    }
    const mt: dsv41_loop.Meta = .{
        .core_start = 1,
        .core_end = 2,
        .passes = 3,
        .entry_rank = 1,
        .dim = 128,
        .hc = 4,
        .lora_scale = 1,
        .round = .trainer,
        .control = false,
        .entry_sha256 = @splat(0x3c),
        .has_core = true,
        .has_coda = true,
    };
    const core_sha: [32]u8 = @splat(0xaa);
    const coda_sha: [32]u8 = @splat(0xbb);
    const base_digest = dsv41_loop.digestMeta(mt, core_sha, coda_sha);
    const d2_live = dsv41_loop.digestFromBaseWithFoldedAll(base_digest, 2, null, null);
    const d3_live = dsv41_loop.digestFromBaseWithFoldedAll(base_digest, 3, null, null);
    try t.expect(d2_live != d3_live);

    var lp: dsv41_model.Loop = .{
        .meta = mt,
        .depth = 2,
        .cd_omega = 0.25,
        .entries = &.{},
        .core = &.{},
        .coda = &.{},
        .base_digest = base_digest,
        .digest = d2_live,
        .resident_bytes = 128,
    };
    var m: dsv41_model.Model = .{
        .gpa = t.allocator,
        .s = .{},
        .cfg = try config_file.parseText(config_file.release_config),
        .act = .bfloat16,
        .qat_on = false,
        .embed = undefined,
        .head = undefined,
        .norm = undefined,
        .layers = &layers,
        .rope_plain = undefined,
        .rope_yarn = undefined,
        .loop = &lp,
    };
    m.cfg.layers = layers.len;
    m.cfg.setLoopStats(1, 128);
    dsv41_state.of(&xfm).model = &m;
    xfm.config.loop = .{ .active = true, .depth = 2, .cd_omega = lp.cd_omega, .digest = d2_live };
    var config = xfm.config;

    // Non-finite scalars are refused without mutating state.
    try t.expect(!reconfigLoopParams(t.allocator, &xfm, &config, 3, std.math.nan(f64), null, null));
    try t.expect(!reconfigLoopParams(t.allocator, &xfm, &config, 3, std.math.inf(f64), null, null));
    try t.expect(!reconfigLoopParams(t.allocator, &xfm, &config, 3, null, null, std.math.nan(f64)));
    try t.expect(!reconfigLoopParams(t.allocator, &xfm, &config, 3, null, null, std.math.inf(f64)));
    try t.expectEqual(@as(usize, 2), lp.depth);
    try t.expectEqual(d2_live, lp.digest);
    try t.expectEqual(d2_live, xfm.config.loop.digest);
    try t.expectEqual(d2_live, config.loop.digest);

    // Depth 2 -> 3 updates lp.digest, xfm.config.loop.digest, and config.loop.digest (live LoRA).
    try t.expect(reconfigLoopParams(t.allocator, &xfm, &config, 3, 0.15, .prev, 0.98));
    try t.expectEqual(@as(usize, 3), lp.depth);
    try t.expectEqual(d3_live, lp.digest);
    try t.expectEqual(d3_live, xfm.config.loop.digest);
    try t.expectEqual(d3_live, config.loop.digest);

    // Folded trunk + folded DSpark active: depth 3 -> 2 matches digestFromBaseWithFoldedAll(2, folded, dspark).
    lp.folded_active = true;
    lp.folded_digest = 0x1122_3344_5566_7789;
    lp.folded_dspark_active = true;
    lp.folded_dspark_digest = 0x9988_7766_5544_3321;
    const d2_folded = dsv41_loop.digestFromBaseWithFoldedAll(base_digest, 2, lp.folded_digest, lp.folded_dspark_digest);
    try t.expect(d2_folded != d2_live);
    try t.expect(reconfigLoopParams(t.allocator, &xfm, &config, 2, 0.2, .first, null));
    try t.expectEqual(@as(usize, 2), lp.depth);
    try t.expectEqual(d2_folded, lp.digest);
    try t.expectEqual(d2_folded, xfm.config.loop.digest);
    try t.expectEqual(d2_folded, config.loop.digest);
}

test "dsv41 archWarmMarker: toggling lookup_spec and changing width_cap invalidate the warm marker" {
    const t = std.testing;
    const dsv41_model = @import("dsv41_forward_call.zig");
    const lookup_spec = @import("../lookup_spec.zig");
    lookup_spec.resetForTest();
    defer lookup_spec.resetForTest();

    var own = try config_file.parseText(config_file.release_config);
    own.expert_dec = .{ .codebook = .pair1, .window = .w16, .table = null };
    own.trunk_dec = .{ .codebook = .spec1, .window = .w16, .table = null };
    var cfg: Config = .{ .model_type = "deepseek_v41" };
    config_file.set(&cfg, own);
    var m: dsv41_model.Model = .{
        .gpa = t.allocator,
        .s = .{},
        .cfg = own,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = .{ .ctx = null }, .scales = .{ .ctx = null }, .biases = .{ .ctx = null } },
        .head = .{ .w = .{ .ctx = null } },
        .norm = .{ .ctx = null },
        .layers = &.{},
        .rope_plain = undefined,
        .rope_yarn = undefined,
    };
    m.dspark = null;
    m.lookup_spec = false;
    const scope = "5c0pe5c0pe5c0pe5".*;

    const plain_marker = archWarmMarker(scope, &cfg, &m, null, null, 2048);
    m.lookup_spec = true;
    const lookup8_marker = archWarmMarker(scope, &cfg, &m, null, null, 2048);
    try t.expect(!std.mem.eql(u8, &plain_marker, &lookup8_marker));

    lookup_spec.resetForTestWith(.{ .width_cap = 4, .max_draft = 3 });
    const lookup4_marker = archWarmMarker(scope, &cfg, &m, null, null, 2048);
    try t.expect(!std.mem.eql(u8, &lookup8_marker, &lookup4_marker));
}

test "a TP follower adopts media and provisions existing and fresh request blocks with the pool sealed" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const dsv41_model = @import("dsv41_forward_call.zig");
    const dsv41_weights = @import("dsv41_types.zig");
    const t = std.testing;
    const host = mlx.engine.enter(mlx.engine.stream());
    defer host.end();
    var m: dsv41_model.Model = undefined;
    m.cfg = .{ .vocab = 128, .dim = 2, .image_token_id = 3 };
    m.gpa = t.allocator;
    m.adaptive_tp = true;
    var mounted: dsv41_plan.Plans = .{ .gpa = t.allocator, .reach = 20 };
    m.plans = &mounted;
    defer mounted.deinit();
    var layers: [1]dsv41_weights.Layer = undefined;
    layers[0].gate_bias_vl = .{ .ctx = null };
    m.layers = &layers;
    try t.expectEqual(@as(usize, 0), dsv41_plan.followerMediaCapacity(&m, &mounted, 20));
    layers[0].gate_bias_vl = try mlx.newData(&[_]f32{0}, &.{1}, .float32);
    defer _ = mlx.mlx_array_free(layers[0].gate_bias_vl);
    const capacity = dsv41_plan.followerMediaCapacity(&m, &mounted, 20);
    try t.expectEqual(@as(usize, 20 * 2 * 8), capacity);
    try mounted.wide_cache.put(t.allocator, 20, .{});
    var shell: Trunk = undefined;
    shell.arch_state = .{};
    dsv41_state.of(&shell).model = &m;
    m.recorded = null;
    const priced = (try planArena(&shell, 20)).?;
    try t.expectEqual(mounted.billedArenaBytesWith(.{}) + @import("../tensor/pool_class.zig").poolBytes(capacity), priced);
    mounted.follower_media = (try @import("../tensor_pages.zig").ringBuffer(&.{@intCast(capacity)}, .uint8, mlx.engine.stream())).array;
    m.logits_rows = 2;
    m.logits_fixed = .{ null, null };
    m.pick_fixed = .{ null, null };
    var map: std.AutoHashMapUnmanaged(u64, *dsv41_model.Request) = .empty;
    defer {
        var it = map.valueIterator();
        while (it.next()) |p| {
            p.*.deinit();
            t.allocator.destroy(p.*);
        }
        map.deinit(t.allocator);
    }
    const early = (try serving.resolveFollowerReq(t.allocator, &m, &map, 1)).?;
    try t.expect(early.logits_fixed[0] == null);
    try m.makeLogitsBlocks();
    defer m.freeLogitsBlocks();
    const gate = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(gate) catch {};
    for ([_]u64{ 1, 2 }) |rid| {
        const r = (try serving.resolveFollowerReq(t.allocator, &m, &map, rid)).?;
        for (r.logits_fixed) |v| try t.expect(v != null);
        for (r.pick_fixed) |v| try t.expect(v != null);
        if (rid == 1) try t.expect(r == early);
    }
    const prior = core.uncapped();
    defer {
        _ = core.uncapped();
        core.capped(prior);
    }
    try core.budget(0);
    const expected = [_]f32{ 9, 12 };
    const tensor = try serving.followerMedia(&m, std.mem.asBytes(&expected), 1, .float32);
    defer _ = mlx.mlx_array_free(tensor);
    const values = mlx.mlx_array_data_float32(tensor) orelse return error.Unreadable;
    try t.expectEqualSlices(f32, &expected, values[0..2]);
    try t.expectEqualSlices(c_int, &.{ 1, 2 }, mlx.getShape(tensor));
    try t.expectEqual(@as(core.PoolGate, .refuse), core.poolGate());
}

test "dsv41 pipelines: coolerPipelineScope distinguishes DSpark, residency, expert drop, tile order, layout and quant rates" {
    const testing = std.testing;
    const scopeKey = @import("dsv41_pipelines.zig").scopeKey;
    const base_own = try config_file.parseText(config_file.release_config);
    const base: Config = (Config{
        .model_type = "deepseek_v41",
        .expert_streaming = true,
        .expert_layout = .trellis_k4,
        .expert_tile_order = .pair_major,
        .expert_resident = true,
        .stream_mtp_head = true,
        .drop_expert = 0,
    }).withOwnConfig(base_own);
    const s0 = coolerPipelineScope(&base);
    try testing.expectEqualSlices(u8, &s0, &scopeKey(&base));

    var no_dspark = base;
    no_dspark.stream_mtp_head = false;
    try testing.expect(!std.mem.eql(u8, &s0, &coolerPipelineScope(&no_dspark)));

    var streamed = base;
    streamed.expert_resident = false;
    try testing.expect(!std.mem.eql(u8, &s0, &coolerPipelineScope(&streamed)));

    var dropped = base;
    dropped.drop_expert = 4;
    // Non-shader runtime knobs (`drop_expert`, `max_pos`, `yarn_factor`, `prefillStartWidth`) share compiled MSL kernels.
    try testing.expectEqualSlices(u8, &s0, &coolerPipelineScope(&dropped));

    var pack_order = base;
    pack_order.expert_tile_order = .pack;
    try testing.expect(!std.mem.eql(u8, &s0, &coolerPipelineScope(&pack_order)));

    var mxfp4 = base;
    mxfp4.expert_layout = .mxfp4_w123;
    try testing.expect(!std.mem.eql(u8, &s0, &coolerPipelineScope(&mxfp4)));

    var other_rate = base;
    other_rate.expert_quant_rate = .{ .n = 44 };
    try testing.expect(!std.mem.eql(u8, &s0, &coolerPipelineScope(&other_rate)));

    var other_rates = base;
    other_rates.expert_quant_rates = (@as(u128, 1) << 70) | 3;
    try testing.expect(!std.mem.eql(u8, &s0, &coolerPipelineScope(&other_rates)));

    var other_norm = base;
    config_file.ofMut(&other_norm).?.norm_topk = !config_file.ofPtr(&base).?.norm_topk;
    try testing.expect(!std.mem.eql(u8, &s0, &coolerPipelineScope(&other_norm)));

    var other_targets = base;
    config_file.ofMut(&other_targets).?.dspark.targets[0] ^= 1;
    try testing.expect(!std.mem.eql(u8, &s0, &coolerPipelineScope(&other_targets)));

    // Loop early-exit salting activates at depth >= 3 via spec (< 1.0) and matches pre-load vs active; `1.0` stays unsalted.
    var loop_d3 = base;
    loop_d3.loop.spec = .{ .enabled = true, .depth = 3 };
    loop_d3.loop.probed = true;
    loop_d3.loop.depth = 3;
    const s_d3 = scopeKey(&loop_d3);

    var loop_d3_one = loop_d3;
    loop_d3_one.loop.spec.exit_cos = 1.0;
    loop_d3_one.loop.spec.exit_cos_given = true;
    try testing.expectEqualSlices(u8, &s_d3, &scopeKey(&loop_d3_one));

    var loop_d3_exit = loop_d3;
    loop_d3_exit.loop.spec.exit_cos = 0.98;
    const s_d3_exit_pre = scopeKey(&loop_d3_exit);
    try testing.expect(!std.mem.eql(u8, &s_d3, &s_d3_exit_pre));

    var loop_d3_exit_active = loop_d3_exit;
    loop_d3_exit_active.loop.active = true;
    loop_d3_exit_active.loop.exit_cos = 0.98;
    try testing.expectEqualSlices(u8, &s_d3_exit_pre, &scopeKey(&loop_d3_exit_active));

    // At depth 2, exit_cos stays inactive and does not change the scope key.
    var loop_d2 = base;
    loop_d2.loop.spec = .{ .enabled = true, .depth = 2 };
    loop_d2.loop.probed = true;
    loop_d2.loop.depth = 2;
    var loop_d2_exit = loop_d2;
    loop_d2_exit.loop.spec.exit_cos = 0.98;
    try testing.expectEqualSlices(u8, &scopeKey(&loop_d2), &scopeKey(&loop_d2_exit));

    // Under TP (`tp.on()`), exit_cos stays inactive in both pre-load and active scope keys.
    {
        const plan_api = @import("../tensor/plan/plan_api.zig");
        const prev_mode = plan_api.current().mode;
        const prev_planned = tp.shared().planned_size;
        defer {
            plan_api.current().mode = prev_mode;
            tp.shared().planned_size = prev_planned;
        }
        plan_api.current().mode = .dry;
        tp.shared().planned_size = 2;
        try testing.expectEqualSlices(u8, &scopeKey(&loop_d3), &scopeKey(&loop_d3_exit));
        try testing.expectEqualSlices(u8, &scopeKey(&loop_d3), &scopeKey(&loop_d3_exit_active));
    }

    // `delta_rms_match` salting isolates `true` from `false`.
    var loop_base = base;
    loop_base.loop.spec = .{ .enabled = true, .depth = 3 };
    loop_base.loop.probed = true;
    loop_base.loop.depth = 3;
    loop_base.loop.trained_passes = 3;
    const s_loop_false = coolerPipelineScope(&loop_base);
    var loop_drm = loop_base;
    loop_drm.loop.delta_rms_match = true;
    const s_loop_true = coolerPipelineScope(&loop_drm);
    try testing.expect(!std.mem.eql(u8, &s_loop_false, &s_loop_true));

    // Multi-pass loop (`depth >= 2`) compiles windowed-indexer pipelines skipped at `depth == 1`,
    // so `depth == 1` MUST isolate from `depth >= 2`, while `depth == 2`, `3`, `4` share one scope.
    var loop_d1 = loop_base;
    loop_d1.loop.depth = 1;
    loop_d1.loop.spec.depth = 1;
    try testing.expect(!std.mem.eql(u8, &s_loop_false, &coolerPipelineScope(&loop_d1)));

    var loop_d2_same = loop_base;
    loop_d2_same.loop.depth = 2;
    loop_d2_same.loop.spec.depth = 2;
    try testing.expectEqualSlices(u8, &s_loop_false, &coolerPipelineScope(&loop_d2_same));

    // Non-shader runtime knobs (`max_pos`, `yarn_factor`, `prefillStartWidth`, `loop.depth >= 2`, `loop.cd_omega`, `loop.spec.dir`)
    // share the exact same `coolerPipelineScope`.
    var runtime_tweak = loop_base;
    config_file.ofMut(&runtime_tweak).?.max_pos = config_file.ofPtr(&base).?.max_pos / 2;
    config_file.ofMut(&runtime_tweak).?.yarn_factor = 4.0;
    runtime_tweak.drop_expert = 8;
    runtime_tweak.loop.depth = 4;
    runtime_tweak.loop.spec.depth = 4;
    runtime_tweak.loop.cd_omega = 0.35;
    runtime_tweak.loop.spec.cd_omega = 0.35;
    runtime_tweak.loop.spec.dir = "/alt/loop/path";
    try testing.expectEqualSlices(u8, &s_loop_false, &coolerPipelineScope(&runtime_tweak));
}

pub fn exportUpperHooks() void {
    comptime {
        const types = @import("dsv41_types.zig");
        const unit_call = @import("../unit_call.zig");
        const borrow = @import("dsv41_borrow.zig");
        const UpperHooks = struct {
            pub fn modelOf(t: *const Trunk) ?*types.Model {
                return dsv41_state.modelOf(t);
            }
            pub fn expertsOf(t: *const Trunk) ?*types.StreamOpaque {
                return dsv41_state.expertsOf(t);
            }
            pub fn requestOf(ctx: *const trunk.ForwardCtx) ?*types.Request {
                return dsv41_state.requestOf(ctx);
            }
            pub fn loopCdFor(ctx: *const trunk.ForwardCtx, req: ?*types.Request) bool {
                return serving.loopCdFor(ctx, req);
            }
            pub fn forwardDsv41With(xfm: *Trunk, ctx: *trunk.ForwardCtx, tokens: mlx.mlx_array, m: *types.Model) anyerror!mlx.mlx_array {
                return serving.forwardDsv41With(xfm, ctx, tokens, m);
            }
            pub fn visionBilled() bool {
                return borrow.visionBilled();
            }
            pub fn enterVision(bytes: u64, cfg: *const Config) void {
                borrow.enterVision(bytes, cfg);
            }
            pub fn leaveVision(cfg: *const Config) void {
                borrow.leaveVision(cfg);
            }
            pub fn poolRamCapPtr() *u64 {
                return &borrow.pool_ram_cap;
            }
            pub fn coolerRows(cfg: *const Config) usize {
                return bill.coolerRows(cfg).rows;
            }
            pub fn engramHostBytes(cfg: *const Config) u64 {
                return bill.engramHostPlanForConfig(cfg).totalBytes();
            }
        };
        unit_call.verifySigs(types.UpperHookSigs, UpperHooks);
        unit_call.exportAll("sushi_dsv41_upper_", UpperHooks);
    }
}

comptime {
    if (!@import("build_options").host_tier) {
        std.debug.assert(@import("dsv41_types.zig").offload_max_kv_sources == bill.max_kv_sources);
        if (@import("../shared_cell.zig").isUnitOwner(.dsv41)) exportUpperHooks();
    }
}
