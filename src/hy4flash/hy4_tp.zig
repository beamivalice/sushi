//! Type-enforced Tensor Parallel contract, 128-element Hadamard grain sharding descriptors,
//! comptime-exhaustive `OwnConfig` digest, and `FollowerContract` gateway for Hy4.1-Flash (`hy_v4_flash`).
//! Connects exclusively through `tp.runFollower(FollowerContract)` (never direct `tp.follow(`).
const std = @import("std");
const tp = @import("../tp_types.zig");
const envelope_hash = @import("../tensor/plan/envelope_hash.zig");
const model_mod = @import("../model.zig");
const hy4_config = @import("hy4_config.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const Config = model_mod.ModelConfig;
pub const OwnConfig = hy4_config.Config;
pub const bucket0_bytes: usize = 16384;

/// Per-rank Hy4.1-Flash TP shard geometry (128-element Hadamard grain sharding for dense layer 0 & shared
/// experts, MLA head sharding across sparse 32-head and sliding 64-head layers, and expert-ID sharding
/// across the 512 routed MoE experts).
pub const ShardSpec = struct {
    world: tp.TpWorld,
    rank: u32,
    sparse_heads_lo: u32,
    sparse_heads_hi: u32,
    sliding_heads_lo: u32,
    sliding_heads_hi: u32,
    dense_grain_lo: u32,
    dense_grain_hi: u32,
    dense_k_offset: tp.KGrainOffset,
    moe_grain_lo: u32,
    moe_grain_hi: u32,
    moe_k_offset: tp.KGrainOffset,
    expert_lo: u32,
    expert_hi: u32,

    pub fn localSparseHeads(self: ShardSpec) u32 {
        return self.sparse_heads_hi - self.sparse_heads_lo;
    }

    pub fn localSlidingHeads(self: ShardSpec) u32 {
        return self.sliding_heads_hi - self.sliding_heads_lo;
    }

    pub fn localDenseInter(self: ShardSpec) u32 {
        return (self.dense_grain_hi - self.dense_grain_lo) * 128;
    }

    pub fn localMoeInter(self: ShardSpec) u32 {
        return (self.moe_grain_hi - self.moe_grain_lo) * 128;
    }

    pub fn localExperts(self: ShardSpec) u32 {
        return self.expert_hi - self.expert_lo;
    }

    pub fn toForwardShard(self: ShardSpec) @import("hy4_forward_types.zig").TpShard {
        return .{
            .rank = self.rank,
            .size = self.world.ranks(),
            .sparse_heads_lo = self.sparse_heads_lo,
            .sparse_heads_hi = self.sparse_heads_hi,
            .sliding_heads_lo = self.sliding_heads_lo,
            .sliding_heads_hi = self.sliding_heads_hi,
            .dense_grain_lo = self.dense_grain_lo,
            .dense_grain_hi = self.dense_grain_hi,
            .moe_grain_lo = self.moe_grain_lo,
            .moe_grain_hi = self.moe_grain_hi,
            .expert_lo = self.expert_lo,
            .expert_hi = self.expert_hi,
        };
    }
};

/// Validates Hy4.1-Flash TP geometry and derives the per-rank `ShardSpec` across TP2/TP4/TP8.
pub fn shardForOwn(c: *const OwnConfig, rank: u32, size: u32) !ShardSpec {
    const world = try tp.TpWorld.checkedFromSize(size);
    if (!world.isDistributed() or rank >= size) return error.SushiTpGeometry;
    if (c.sparse_heads == 0 or c.sparse_heads % size != 0) return error.SushiTpGeometry;
    if (c.sliding_heads == 0 or c.sliding_heads % size != 0) return error.SushiTpGeometry;
    if (c.moe_inter == 0 or c.moe_inter % 128 != 0) return error.SushiTpGeometry;
    if (c.dense_layers > 0 and (c.dense_inter == 0 or c.dense_inter % 128 != 0)) return error.SushiTpGeometry;
    if (c.dense_layers < c.layers and (c.experts == 0 or c.experts % size != 0)) return error.SushiTpGeometry;

    const sparse_r = try tp.grainRange(c.sparse_heads, rank, size);
    const sliding_r = try tp.grainRange(c.sliding_heads, rank, size);
    const moe_r = try tp.grainRange(c.moe_inter / 128, rank, size);
    const dense_r = if (c.dense_layers > 0)
        try tp.grainRange(c.dense_inter / 128, rank, size)
    else
        tp.slice_plan.GrainRange{ .lo = 0, .hi = 0 };
    const expert_r = if (c.dense_layers < c.layers)
        try tp.grainRange(c.experts, rank, size)
    else
        tp.slice_plan.GrainRange{ .lo = 0, .hi = 0 };

    const dense_k_lo = std.math.mul(u32, dense_r.lo, 128) catch return error.SushiTpGeometry;
    const moe_k_lo = std.math.mul(u32, moe_r.lo, 128) catch return error.SushiTpGeometry;
    return .{
        .world = world,
        .rank = rank,
        .sparse_heads_lo = sparse_r.lo,
        .sparse_heads_hi = sparse_r.hi,
        .sliding_heads_lo = sliding_r.lo,
        .sliding_heads_hi = sliding_r.hi,
        .dense_grain_lo = dense_r.lo,
        .dense_grain_hi = dense_r.hi,
        .dense_k_offset = tp.KGrainOffset.checkedFromElements(dense_k_lo) catch return error.SushiTpGeometry,
        .moe_grain_lo = moe_r.lo,
        .moe_grain_hi = moe_r.hi,
        .moe_k_offset = tp.KGrainOffset.checkedFromElements(moe_k_lo) catch return error.SushiTpGeometry,
        .expert_lo = expert_r.lo,
        .expert_hi = expert_r.hi,
    };
}

/// Resolves effective TP `(rank, size)` via CLI overrides, `MLX_RANK`/`MLX_WORLD_SIZE`, and `--ibv-devices`.
pub fn resolvedRankSize(config: *const Config) !tp.slice_plan.RankSize {
    return tp.slice_plan.resolveRankSize(config.tp.rank, config.tp.size, config.tp.ibv_devices);
}

/// Non-failable `resolvedRankSize` for pure-host classification and digest sites (defaults to single-rank on error).
pub fn resolvedRankSizeOrSingle(config: *const Config) tp.slice_plan.RankSize {
    return resolvedRankSize(config) catch .{ .rank = 0, .size = 1 };
}

/// Returns this rank's `ShardSpec` when TP is active (`size > 1`), or `null` for TP1.
pub fn activeShard(c: *const OwnConfig, config: *const Config) !?ShardSpec {
    const rs = try resolvedRankSize(config);
    if (rs.size <= 1) return null;
    return try shardForOwn(c, rs.rank, rs.size);
}

/// Validates and constructs Hy4.1-Flash's model-agnostic per-rank `TpShardSpec` (`tp_shard_spec` vtable hook).
pub fn tpShardSpec(config: *const Config, rank: u32, size: u32) !?tp.TpShardSpec {
    const c = hy4_config.ofPtr(config) orelse return error.SushiTpUnsupportedArch;
    const world = try tp.TpWorld.checkedFromSize(size);
    if (!world.isDistributed()) return null;
    const sh = try shardForOwn(c, rank, size);
    const wire = TpModelSpec.wireGeometry(config);
    try wire.validateBucket0(bucket0_bytes);
    const spec: tp.TpShardSpec = .{
        .rank = rank,
        .size = world,
        .wire = wire,
        .attn_heads = .{ .lo = sh.sparse_heads_lo, .hi = sh.sparse_heads_hi, .total = c.sparse_heads },
        .moe_sharding = .{ .expert_id = .{ .expert_alignment = 1, .codec = codecOf(config) } },
        .drafter_locality = TpModelSpec.drafter_locality,
        .head_locality = TpModelSpec.head_locality,
        .vocab = tp.ShardRange.full(c.vocab),
    };
    try spec.validateWithToken(tp_arch_token);
    return spec;
}

/// Typed `codec_slice` weight-slicing descriptor validated against 128-element grain bounds.
pub fn describeWeightSlice(
    comptime codec: tp.codec_slice.SliceCodec,
    comptime axis: tp.codec_slice.SliceAxis,
    full_rows: usize,
    full_cols: usize,
    grain_lo: u32,
    grain_hi: u32,
) !tp.codec_slice.ShardedSlice(codec, axis).Result {
    const lo = @as(usize, grain_lo) * 128;
    const hi = @as(usize, grain_hi) * 128;
    return tp.codec_slice.ShardedSlice(codec, axis).validate(full_rows, full_cols, lo, hi);
}

/// Explicit allowlist of rank-local `OwnConfig` fields excluded from the TP handshake digest.
pub const tp_digest_rank_local_skip: []const []const u8 = &.{ "unsupported_quant_config", "index_unresolved" };

/// Comptime-exhaustive payload hashed by `tpConfigDigest`. Every `OwnConfig` field MUST appear here
/// with identical name and type OR in `tp_digest_rank_local_skip`.
pub const TpDigestFields = struct {
    vocab: u32,
    dim: u32,
    layers: u32,
    kinds: [hy4_config.max_layers]hy4_config.LayerKind,
    dense_layers: u32,
    dense_inter: u32,
    sparse_heads: u32,
    sliding_heads: u32,
    q_lora: u32,
    kv_lora: u32,
    nope_dim: u32,
    rope_dim: u32,
    v_dim: u32,
    window: u32,
    eps: f32,
    max_pos: u32,
    sparse_rope: hy4_config.Rope,
    sliding_rope: hy4_config.Rope,
    indexer: hy4_config.Indexer,
    experts: u32,
    top_k: u32,
    moe_inter: u32,
    route_scale: f32,
    swiglu_limit: f32,
    hc_mult: u32,
    hc_eps: f32,
    hc_magnitude: f32,
    engram: hy4_config.Engram,
    dfly: hy4_config.Dfly,
    vision: ?hy4_config.Vision,
    bos: u32,
    eos: u32,
    pad: u32,
    image_id: u32,
    image_start_id: u32,
    image_end_id: u32,
    image_newline_id: u32,
    has_expert_quant: bool,
    // Runtime ModelConfig execution-mode flags that must match across all TP ranks.
    drafter_on: bool,
    expert_resident: bool,
    expert_streaming: bool,
    trunk_quant_rate_n: u32,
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
        if (in_digest and in_skip)
            @compileError("hy4flash TpDigestFields: OwnConfig field '" ++ fname ++ "' is in both TpDigestFields and tp_digest_rank_local_skip");
        if (!in_digest and !in_skip)
            @compileError("hy4flash TpDigestFields: OwnConfig field '" ++ fname ++ "' is neither hashed in TpDigestFields nor listed in tp_digest_rank_local_skip");
        if (in_digest and @FieldType(OwnConfig, fname) != @FieldType(TpDigestFields, fname))
            @compileError("hy4flash TpDigestFields: field '" ++ fname ++ "' type mismatch with OwnConfig");
    }
    for (tp_digest_rank_local_skip) |skipped| {
        if (!@hasField(OwnConfig, skipped))
            @compileError("hy4flash TpDigestFields: tp_digest_rank_local_skip entry '" ++ skipped ++ "' does not exist on OwnConfig");
    }
}

pub noinline fn tpConfigDigest(self: *const Config, h: *std.crypto.hash.sha2.Sha256, _: ?*const Config.TpDigestEnvForTest) void {
    const c = hy4_config.ofPtr(self) orelse return;
    var payload: TpDigestFields = undefined;
    inline for (@typeInfo(OwnConfig).@"struct".field_names) |fname| {
        if (comptime @hasField(TpDigestFields, fname)) {
            @field(payload, fname) = @field(c, fname);
        }
    }
    // Canonicalize unused fixed-array tails so unreferenced slots never cause false mismatches.
    if (c.layers < hy4_config.max_layers) @memset(payload.kinds[c.layers..], .sliding);
    if (c.engram.n < hy4_config.max_engram) {
        @memset(payload.engram.layers[c.engram.n..], 0);
        @memset(payload.engram.hash_ids[c.engram.n..], 0);
        @memset(payload.engram.rows[c.engram.n..], 0);
        @memset(payload.engram.primes[c.engram.n..], @splat(0));
    }
    const n_primes = @min(c.engram.primeCount(), hy4_config.max_engram_primes);
    for (0..@min(c.engram.n, hy4_config.max_engram)) |i| {
        if (n_primes < hy4_config.max_engram_primes) @memset(payload.engram.primes[i][n_primes..], 0);
    }
    if (c.dfly.n_targets < hy4_config.max_dfly_targets) @memset(payload.dfly.targets[c.dfly.n_targets..], 0);
    payload.drafter_on = self.stream_mtp_head and c.dfly.layers > 0;
    payload.expert_resident = self.expert_resident;
    payload.expert_streaming = self.expert_streaming;
    payload.trunk_quant_rate_n = if (self.trunk_quant_rate) |r| r.n else 0;
    envelope_hash.hashStruct(h, payload);
}

/// Calibrated resident Hy4.1-Flash STQ TP1 grouped cost policy (shared with `hy4_sched.zig`):
/// aligns `row_ms` (`1.35 ms/row`) with measured M5U within-verify marginal scaling (`1.25-1.45 ms/row`,
/// matching `verifyCurve`) so `GroupCost` wide observations isolate only the true kernel step into
/// `cliff_ms` rather than dumping slope mismatch into a fake `T=16` cliff wall.
pub const default_group_cost_policy: tp.contract.CostPolicy = .{
    .resident = .{
        .base_ms = 14.5,
        .row_ms = 1.35,
        .draft_ms = 2.7,
        .cliff_rows = 16,
        .outlier_cap_mult = 1.5,
        .plain_row_drift = 0.08,
        .moe_row_decay = 496.0 / 512.0,
    },
    .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0 },
    .plain_row_drift = 0.02,
    .require_measured_plain = true,
    .guard_sparse_verify = true,
    .stale_plain_rounds = 8,
    .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
};

/// Resolves Hy4.1-Flash's routed-expert codec (`STQ Trellis`, `STQ PAIR1`, or `BF16`).
pub fn codecOf(config: *const Config) tp.CodecKind {
    return switch (config.expert_layout) {
        .trellis_k4 => .stq_trellis,
        .pair1_w12 => .stq_pair1,
        .mxfp4_w12, .mxfp4_w123 => .mxfp4_dense,
        .mxfp4_w12_ragged => .mxfp4_ragged,
        .bf16_fused => .bf16_fp8,
        else => .stq_trellis,
    };
}

/// Exhaustive Hy4.1-Flash solo latency priors over `CodecKind × (G17 / SIMD) × TpWorld`.
/// DFly2.1 drafter & LM head are `.rank0_local`: TP1 preserves the calibrated solo baseline
/// (`draft_ms = 1.7`), while TP2+ carries the live 2x80c `insight spec` calibration (`draft_ms = 2.15`,
/// invariant across distributed worlds) as `plain_ms` / `step_ms` scale down with TP.
pub fn soloCostPriorsForWorld(
    codec: tp.CodecKind,
    has_g17: bool,
    tp_world: tp.TpWorld,
) tp.contract.SoloCostPriors {
    if (!has_g17) {
        return switch (tp_world) {
            .tp1 => .{ .plain_ms = 22.0, .step_ms = 3.2, .draft_ms = 2.6 },
            .tp2 => .{ .plain_ms = 14.0, .step_ms = 1.9, .draft_ms = 2.6 },
            .tp4, .tp8 => .{ .plain_ms = 9.8, .step_ms = 1.2, .draft_ms = 2.6 },
        };
    }
    return switch (codec) {
        .stq_trellis, .stq_pair1 => switch (tp_world) {
            .tp1 => .{ .plain_ms = 13.3, .step_ms = 1.60, .draft_ms = 1.7 },
            // Calibrated against live 2x80c Hy4.1-Flash STQ TP2 `insight spec` trace.
            .tp2 => .{ .plain_ms = 13.29, .step_ms = 1.565, .draft_ms = 2.15 },
            .tp4, .tp8 => .{ .plain_ms = 9.5, .step_ms = 1.05, .draft_ms = 2.15 },
        },
        .mxfp4_dense, .mxfp4_ragged, .fast6_fast8, .bf16_fp8 => switch (tp_world) {
            .tp1 => .{ .plain_ms = 15.5, .step_ms = 1.90, .draft_ms = 1.7 },
            .tp2 => .{ .plain_ms = 14.8, .step_ms = 1.75, .draft_ms = 2.15 },
            .tp4, .tp8 => .{ .plain_ms = 10.6, .step_ms = 1.18, .draft_ms = 2.15 },
        },
    };
}

/// Exhaustive Hy4.1-Flash `TpSpecDescriptor` over CodecKind, G17/SIMD, and `TpWorld`.
pub fn specProfileForDevice(
    config: *const Config,
    tp_world: tp.TpWorld,
    has_g17: bool,
) tp.TpSpecDescriptor {
    const codec = codecOf(config);
    const rdma_max_rows: usize = if (tp_world.isDistributed()) TpModelSpec.wireGeometry(config).rdmaZeroCreditMaxRows() else 0;
    const solo = soloCostPriorsForWorld(codec, has_g17, tp_world);

    const policy: tp.contract.CostPolicy = if (!has_g17) blk: {
        var p = default_group_cost_policy;
        p.resident.cliff_rows = 0;
        p.resident.cliff_rows_2 = 0;
        p.resident.rdma_zero_credit_max_rows = rdma_max_rows;
        p.resident.base_ms = @floatCast(solo.plain_ms * 1.15);
        p.resident.row_ms = @floatCast(solo.step_ms * 0.60);
        p.resident.draft_ms = 4.2;
        break :blk p;
    } else blk: {
        // TP2 resident priors align with live 2x80c Hy4.1-Flash STQ TP2 measurements:
        // c=4 plain=16.1ms (plainAt(4)=16.0ms), draft=2.15ms (<0.20*plainAt(4)),
        // within-verify marginal slope ~1.05 ms/row (matching TP2 VerifyCurve.marginalSlope).
        const resident_timing: struct { base_ms: f64, row_ms: f64, draft_ms: f64 } = switch (tp_world) {
            .tp1 => .{
                .base_ms = default_group_cost_policy.resident.base_ms,
                .row_ms = default_group_cost_policy.resident.row_ms,
                .draft_ms = default_group_cost_policy.resident.draft_ms,
            },
            .tp2 => .{ .base_ms = 11.8, .row_ms = 1.05, .draft_ms = 2.15 },
            .tp4, .tp8 => .{ .base_ms = 9.0, .row_ms = 0.80, .draft_ms = 2.15 },
        };
        break :blk .{
            .resident = .{
                .base_ms = resident_timing.base_ms,
                .row_ms = resident_timing.row_ms,
                .draft_ms = resident_timing.draft_ms,
                .cliff_rows = 16,
                .cliff_rows_2 = 32,
                .rdma_zero_credit_max_rows = rdma_max_rows,
                .plain_row_drift = 0.08,
                .outlier_cap_mult = 1.5,
                .moe_row_decay = 496.0 / 512.0,
            },
            .streamed = default_group_cost_policy.streamed,
            .plain_row_drift = default_group_cost_policy.plain_row_drift,
            .require_measured_plain = true,
            .guard_sparse_verify = true,
            .stale_plain_rounds = default_group_cost_policy.stale_plain_rounds,
            .row_alpha = default_group_cost_policy.row_alpha,
        };
    };

    return .{
        .codec = codec,
        .tp_world = tp_world,
        .drafter_locality = .rank0_local,
        .head_locality = .rank0_local,
        .cost_policy = policy,
        .solo_priors = solo,
    };
}

pub fn specProfile(config: *const Config, tp_world: tp.TpWorld) tp.TpSpecDescriptor {
    return specProfileForDevice(config, tp_world, @import("sushi_device").current().has(.matrix_g17));
}

pub const TpModelSpec = struct {
    pub const arch_name: []const u8 = "hy4flash";
    pub const moe_sharding: tp.contract.MoeSharding = .{
        .expert_id = .{ .expert_alignment = 1, .codec = .stq_trellis },
    };
    pub const drafter_locality: tp.contract.Locality = .rank0_local;
    pub const head_locality: tp.contract.Locality = .rank0_local;
    pub const configDigest = tpConfigDigest;
    pub const specProfile = @import("hy4_tp.zig").specProfile;

    pub fn wireGeometry(config: *const Config) tp.contract.WireGeometry {
        const cols: u32 = if (hy4_config.ofPtr(config)) |c| c.dim else if (config.hidden_size > 0) config.hidden_size else 3072;
        // Hy4.1-Flash BF16 hidden row: 3072 * 2 = 6,144 B (80 rows in 480 KiB, fits JACCL Bucket 0 = 16,384 B).
        return tp.contract.WireGeometry.bf16Row(cols);
    }
};

pub const tp_arch_token: tp.contract.TpArchToken = tp.contract.bindModel(TpModelSpec);

// ── Mandatory FollowerContract Gateway Integration ─────────────────────────

pub const RuntimeOps = tp.CoolerFollowerOps;
pub const Hy4Follower = tp.CoolerFollower;

/// Connects Hy4.1-Flash followers exclusively through `tp.runCoolerFollower` (`expert_io_tp.o`).
pub noinline fn runFollowerWithOps(gpa: std.mem.Allocator, ctx: *anyopaque, ops: RuntimeOps, stop_on_warm: bool) !void {
    try tp.runCoolerFollower(gpa, ctx, ops, stop_on_warm);
}

// ── Pure-Host Unit Tests ───────────────────────────────────────────────────

fn releaseModelConfig() !Config {
    const c = try hy4_config.parseText(hy4_config.release_config);
    var mc: Config = .{
        .model_type = "hy_v4_flash",
        .hidden_size = c.dim,
        .num_hidden_layers = c.layers,
        .vocab_size = c.vocab,
        .stream_mtp_head = true,
        .expert_layout = .trellis_k4,
    };
    hy4_config.set(&mc, c);
    return mc;
}

test "hy4 TpModelSpec comptime contract, WireGeometry Bucket 0, and specProfile across codecs and TpWorld" {
    const t = std.testing;
    const device = @import("sushi_device");
    try t.expectEqualStrings("hy4flash", tp_arch_token.arch_name);
    try t.expectEqual(tp.Locality.rank0_local, tp_arch_token.drafter_locality);
    try t.expect(!(comptime tp.leader.allowsShardedDrafter(TpModelSpec)));
    try t.expectEqual(tp.Locality.rank0_local, tp_arch_token.head_locality);
    try t.expect(tp_arch_token.spec_capable);
    switch (tp_arch_token.moe_sharding) {
        .expert_id => |g| {
            try t.expectEqual(@as(u32, 1), g.expert_alignment);
            try t.expectEqual(tp.CodecKind.stq_trellis, g.codec);
        },
        else => return error.TestUnexpectedResult,
    }

    const mc = try releaseModelConfig();
    const wg = TpModelSpec.wireGeometry(&mc);
    try t.expectEqual(@as(u32, 6144), wg.max_row_bytes);
    try t.expectEqual(@as(u32, 3072), wg.fused_allreduce_cols);
    try t.expectEqual(@as(usize, 80), wg.rdmaZeroCreditMaxRows());
    try wg.validateBucket0(bucket0_bytes);

    var too_wide = mc;
    hy4_config.ofMut(&too_wide).?.dim = 8193;
    try expectError(error.WireRowExceedsBucket0, TpModelSpec.wireGeometry(&too_wide).validateBucket0(bucket0_bytes));

    const nax = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
    defer nax.end();

    for ([_]struct { layout: @import("../expert_quant.zig").Layout, want_codec: tp.CodecKind }{
        .{ .layout = .trellis_k4, .want_codec = .stq_trellis },
        .{ .layout = .bf16_fused, .want_codec = .bf16_fp8 },
    }) |lc| {
        var cfg = mc;
        cfg.expert_layout = lc.layout;
        const d1 = TpModelSpec.specProfile(&cfg, .tp1);
        const d2 = TpModelSpec.specProfile(&cfg, .tp2);
        const d4 = TpModelSpec.specProfile(&cfg, .tp4);
        const d8 = TpModelSpec.specProfile(&cfg, .tp8);
        for ([_]tp.TpSpecDescriptor{ d1, d2, d4, d8 }, [_]tp.TpWorld{ .tp1, .tp2, .tp4, .tp8 }) |d, w| {
            try t.expectEqual(lc.want_codec, d.codec);
            try t.expectEqual(w, d.tp_world);
            try t.expectEqual(tp.Locality.rank0_local, d.drafter_locality);
            try t.expectEqual(tp.Locality.rank0_local, d.head_locality);
            try t.expectEqual(@as(usize, 16), d.cost_policy.resident.cliff_rows);
            try t.expectEqual(@as(usize, 32), d.cost_policy.resident.cliff_rows_2);
            const want_rdma: usize = if (w.isDistributed()) 80 else 0;
            try t.expectEqual(want_rdma, d.cost_policy.resident.rdma_zero_credit_max_rows);
        }
        try t.expect(d1.solo_priors.plain_ms > d2.solo_priors.plain_ms);
        try t.expect(d2.solo_priors.plain_ms > d4.solo_priors.plain_ms);
        try t.expect(d1.solo_priors.step_ms > d2.solo_priors.step_ms);
        try t.expect(d2.solo_priors.step_ms > d4.solo_priors.step_ms);
        try t.expectEqual(d2.solo_priors.draft_ms, d4.solo_priors.draft_ms);
        try t.expect(d1.cost_policy.resident.base_ms > d2.cost_policy.resident.base_ms);
        try t.expect(d2.cost_policy.resident.base_ms > d4.cost_policy.resident.base_ms);
        try t.expect(d1.cost_policy.resident.row_ms > d2.cost_policy.resident.row_ms);
        try t.expect(d2.cost_policy.resident.row_ms > d4.cost_policy.resident.row_ms);
        try t.expectEqual(default_group_cost_policy.resident.base_ms, d1.cost_policy.resident.base_ms);
        try t.expectEqual(default_group_cost_policy.resident.row_ms, d1.cost_policy.resident.row_ms);
        try t.expectEqual(default_group_cost_policy.resident.draft_ms, d1.cost_policy.resident.draft_ms);
        try t.expectApproxEqAbs(@as(f64, 14.5), d1.cost_policy.resident.base_ms, 1e-9);
        try t.expectApproxEqAbs(@as(f64, 1.35), d1.cost_policy.resident.row_ms, 1e-9);
        try t.expectApproxEqAbs(@as(f64, 2.7), d1.cost_policy.resident.draft_ms, 1e-9);
        try t.expectApproxEqAbs(@as(f64, 11.8), d2.cost_policy.resident.base_ms, 1e-9);
        try t.expectApproxEqAbs(@as(f64, 1.05), d2.cost_policy.resident.row_ms, 1e-9);
        try t.expectApproxEqAbs(@as(f64, 2.15), d2.cost_policy.resident.draft_ms, 1e-9);
        if (lc.want_codec == .stq_trellis) {
            try t.expectApproxEqAbs(@as(f32, 13.3), d1.solo_priors.plain_ms, 1e-6);
            try t.expectApproxEqAbs(@as(f32, 1.6), d1.solo_priors.step_ms, 1e-6);
            try t.expectApproxEqAbs(@as(f32, 1.7), d1.solo_priors.draft_ms, 1e-6);
            try t.expectApproxEqAbs(@as(f32, 13.29), d2.solo_priors.plain_ms, 1e-6);
            try t.expectApproxEqAbs(@as(f32, 1.565), d2.solo_priors.step_ms, 1e-6);
            try t.expectApproxEqAbs(@as(f32, 2.15), d2.solo_priors.draft_ms, 1e-6);
            try t.expect(d2.solo_priors.draft_ms < 0.20 * d2.solo_priors.plain_ms);
        }
    }

    // Non-G17 SIMD profile disables NAX cliffs while preserving RDMA cap and TP scaling.
    {
        const simd = device.withProfile(device.simdOnly());
        defer simd.end();
        const s1 = TpModelSpec.specProfile(&mc, .tp1);
        const s2 = TpModelSpec.specProfile(&mc, .tp2);
        try t.expectEqual(@as(usize, 0), s1.cost_policy.resident.cliff_rows);
        try t.expectEqual(@as(usize, 0), s1.cost_policy.resident.cliff_rows_2);
        try t.expectEqual(@as(usize, 80), s2.cost_policy.resident.rdma_zero_credit_max_rows);
        try t.expect(s1.solo_priors.plain_ms > s2.solo_priors.plain_ms);
    }
}

test "hy4 TP2 calibrated cost policy prevents fake T=16 cliff inflation and stays below short-draft clamp" {
    const t = std.testing;
    const device = @import("sushi_device");
    const group_policy = @import("../group_spec_policy.zig");
    const nax = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
    defer nax.end();

    const mc = try releaseModelConfig();
    const tp2_policy = TpModelSpec.specProfile(&mc, .tp2).cost_policy;
    var cal = group_policy.GroupCost.forLoad(tp2_policy, true);
    var stale_pol = tp2_policy;
    stale_pol.resident.row_ms = 0.45;
    var stale = group_policy.GroupCost.forLoad(stale_pol, true);

    // Cold-start TP2 draft_ms stays below the 0.20 * plainAt(4) short-draft clamp threshold.
    try t.expect(!cal.allowShortDraftClamp(4));
    try t.expectApproxEqAbs(@as(f64, 16.0), cal.plainAt(4), 1e-9);

    // Under live 2x80c TP2 c=8 timings (plain=23.2ms, verify(24)=36.5ms, draft=3.0ms),
    // calibrated row_ms=1.05 isolates only the true ~2ms kernel step instead of >7ms fake cliff.
    cal.observePlain(8, 23.2);
    stale.observePlain(8, 23.2);
    for (0..6) |_| {
        cal.observeVerify(8, 24, 36.5, 0.2, 3.0);
        stale.observeVerify(8, 24, 36.5, 0.2, 3.0);
    }
    try t.expect(cal.cliff_ms < 3.5);
    try t.expect(stale.cliff_ms > 7.0);
    try t.expect(cal.cliff_ms + 4.0 < stale.cliff_ms);

    // Predraft profitability and piecewise allocator accept live 66.3% TP2 acceptance and abort <20% acceptance.
    const max_d: [8]usize = @splat(5);
    const priors_66: [8]f32 = @splat(0.663);
    const priors_15: [8]f32 = @splat(0.15);
    const priors_19: [8]f32 = @splat(0.19);
    try t.expect(group_policy.predraftBatchProfitable(&cal, 8, 64, &priors_66, &max_d, group_policy.GroupSchedState.predraft_draft_margin));
    try t.expect(!group_policy.predraftBatchProfitable(&cal, 8, 64, &priors_15, &max_d, group_policy.GroupSchedState.predraft_draft_margin));
    try t.expect(!group_policy.predraftBatchProfitable(&cal, 8, 64, &priors_19, &max_d, group_policy.GroupSchedState.predraft_draft_margin));

    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(4);
    const p66 = [_]f32{ 0.663, 0.663, 0.663 };
    const p15 = [_]f32{ 0.15, 0.15, 0.15 };
    const p19 = [_]f32{ 0.19, 0.19, 0.19 };
    const probs_66: [8][]const f32 = @splat(&p66);
    const probs_15: [8][]const f32 = @splat(&p15);
    const probs_19: [8][]const f32 = @splat(&p19);
    var out: [8]usize = undefined;
    group_policy.allocateGroupWidthsPiecewise(&cal, 8, 32, &mins, &maxs, &probs_66, &out);
    for (out) |w| try t.expect(w >= 2);
    group_policy.allocateGroupWidthsPiecewise(&cal, 8, 32, &mins, &maxs, &probs_15, &out);
    try t.expectEqual([8]usize{ 1, 1, 1, 1, 1, 1, 1, 1 }, out);
    group_policy.allocateGroupWidthsPiecewise(&cal, 8, 32, &mins, &maxs, &probs_19, &out);
    try t.expectEqual([8]usize{ 1, 1, 1, 1, 1, 1, 1, 1 }, out);
}

test "hy4 MoeSharding expert_id shard geometry across TP2/TP4 and codec_slice KGrainOffset" {
    const t = std.testing;
    const mc = try releaseModelConfig();
    const c = hy4_config.ofPtr(&mc).?;

    // TP2: 256 experts/rank, 16 sparse / 32 sliding heads, 6 shared grains (768 el), 54 dense grains (6912 el).
    const s0 = try shardForOwn(c, 0, 2);
    const s1 = try shardForOwn(c, 1, 2);
    try t.expectEqual(@as(u32, 16), s0.localSparseHeads());
    try t.expectEqual(@as(u32, 32), s0.localSlidingHeads());
    try t.expectEqual(@as(u32, 6912), s0.localDenseInter());
    try t.expectEqual(@as(u32, 6912), s1.localDenseInter());
    try t.expectEqual(@as(u32, 0), s0.dense_k_offset.grains());
    try t.expectEqual(@as(u32, 54), s1.dense_k_offset.grains());
    try t.expectEqual(@as(u32, 768), s0.localMoeInter());
    try t.expectEqual(@as(u32, 768), s1.localMoeInter());
    try t.expectEqual(@as(u32, 0), s0.moe_k_offset.grains());
    try t.expectEqual(@as(u32, 6), s1.moe_k_offset.grains());
    try t.expectEqual(@as(u64, 768), s1.moe_k_offset.elements());
    try t.expectEqual(@as(u32, 0), s0.expert_lo);
    try t.expectEqual(@as(u32, 256), s0.expert_hi);
    try t.expectEqual(@as(u32, 256), s0.localExperts());
    try t.expectEqual(@as(u32, 256), s1.expert_lo);
    try t.expectEqual(@as(u32, 512), s1.expert_hi);
    try t.expectEqual(@as(u32, 256), s1.localExperts());

    // TP4: 128 experts/rank, 8 sparse / 16 sliding heads, 3 shared grains (384 el), 27 dense grains (3456 el).
    var total_moe: u32 = 0;
    var total_dense: u32 = 0;
    var total_sparse: u32 = 0;
    var total_sliding: u32 = 0;
    var total_experts: u32 = 0;
    for (0..4) |r| {
        const s = try shardForOwn(c, @intCast(r), 4);
        try t.expectEqual(@as(u32, @intCast(r * 3)), s.moe_k_offset.grains());
        try t.expectEqual(@as(u32, @intCast(r * 27)), s.dense_k_offset.grains());
        try t.expectEqual(@as(u32, @intCast(r * 128)), s.expert_lo);
        try t.expectEqual(@as(u32, @intCast((r + 1) * 128)), s.expert_hi);
        total_moe += s.localMoeInter();
        total_dense += s.localDenseInter();
        total_sparse += s.localSparseHeads();
        total_sliding += s.localSlidingHeads();
        total_experts += s.localExperts();
        const sp = (try tpShardSpec(&mc, @intCast(r), 4)).?;
        try sp.validateWithToken(tp_arch_token);
        try t.expectEqual(tp.TpWorld.tp4, sp.size);
        try t.expectEqual(@as(u32, @intCast(r)), sp.rank);
        try t.expectEqual(r == 0, sp.drafterActiveOnRank());
        try t.expect(!sp.headShardActive());
        const er = try sp.expertRange(c.experts);
        try t.expectEqual(s.expert_lo, er.lo);
        try t.expectEqual(s.expert_hi, er.hi);
    }
    try t.expectEqual(@as(u32, 1536), total_moe);
    try t.expectEqual(@as(u32, 13824), total_dense);
    try t.expectEqual(@as(u32, 32), total_sparse);
    try t.expectEqual(@as(u32, 64), total_sliding);
    try t.expectEqual(@as(u32, 512), total_experts);
    try t.expectEqual(@as(?tp.TpShardSpec, null), try tpShardSpec(&mc, 0, 1));

    var mc_tp = mc;
    mc_tp.num_experts = c.experts;
    mc_tp.moe_intermediate_size = c.moe_inter;
    mc_tp.tp = .{ .rank = 1, .size = 2 };
    const sp_tp = (try mc_tp.tpShardSpec()).?;
    try sp_tp.validateWithToken(tp_arch_token);
    try expectError(error.SushiTpUnsupportedArch, mc_tp.tpSlicePlan());
    const geom = try mc_tp.checkedExpertGeometry();
    try t.expectEqual(@as(u16, 256), geom.experts);
    try t.expectEqual(@as(u32, c.moe_inter), geom.intermediate);
    try t.expectEqual(@as(?@import("../expert_quant.zig").TpMoeSlice, null), geom.tp_moe_slice);
    try t.expectEqual(@as(?@import("../expert_geometry.zig").TpExpertRange, .{ .lo = 256, .hi = 512, .total = 512 }), geom.tp_expert_range);

    // codec_slice descriptors validate exact byte shapes and typed KGrainOffset for rank 1 MoE/dense down_proj.
    const bf16_moe = try describeWeightSlice(.bf16, .k_cols, c.dim, c.moe_inter, s1.moe_grain_lo, s1.moe_grain_hi);
    try t.expectEqual(@as(usize, 3072), bf16_moe.rows);
    try t.expectEqual(@as(usize, 768), bf16_moe.cols);
    try t.expectEqual(@as(usize, 3072 * 768 * 2), bf16_moe.weight_bytes);
    const f8_dense = try describeWeightSlice(.fast8, .k_cols, c.dim, c.dense_inter, s1.dense_grain_lo, s1.dense_grain_hi);
    try t.expectEqual(s1.dense_k_offset, f8_dense.k_offset);
    try t.expectEqual(@as(i32, 54), try f8_dense.k_offset.fcIntForWidth(f8_dense.cols));

    // Invalid geometries fail loudly.
    try expectError(error.SushiTpGeometry, shardForOwn(c, 0, 1));
    try expectError(error.SushiTpGeometry, shardForOwn(c, 0, 3));
    try expectError(error.SushiTpGeometry, shardForOwn(c, 2, 2));
    var bad_moe = c.*;
    bad_moe.moe_inter = 1500;
    try expectError(error.SushiTpGeometry, shardForOwn(&bad_moe, 0, 2));
    var bad_heads = c.*;
    bad_heads.sparse_heads = 30;
    try expectError(error.SushiTpGeometry, shardForOwn(&bad_heads, 0, 4));
    var bad_exp = c.*;
    bad_exp.experts = 510;
    try expectError(error.SushiTpGeometry, shardForOwn(&bad_exp, 0, 4));
}

test "hy4 tpConfigDigest determinism, field sensitivity, and tail canonicalization" {
    const t = std.testing;
    const base = try releaseModelConfig();
    const d0 = base.tpConfigDigest();
    const d1 = base.tpConfigDigest();
    try t.expectEqualSlices(u8, &d0, &d1);

    // Unused tail slots past `layers` must not perturb the digest.
    var tail_dirty = base;
    hy4_config.ofMut(&tail_dirty).?.kinds[hy4_config.max_layers - 1] = .sparse;
    try t.expectEqualSlices(u8, &d0, &tail_dirty.tpConfigDigest());

    var c_engram = base;
    hy4_config.ofMut(&c_engram).?.engram.sym_i8_row = true;
    try t.expect(!std.mem.eql(u8, &d0, &c_engram.tpConfigDigest()));

    var c_dfly = base;
    c_dfly.stream_mtp_head = false;
    try t.expect(!std.mem.eql(u8, &d0, &c_dfly.tpConfigDigest()));

    var c_res = base;
    c_res.expert_resident = true;
    try t.expect(!std.mem.eql(u8, &d0, &c_res.tpConfigDigest()));

    var c_moe = base;
    hy4_config.ofMut(&c_moe).?.moe_inter = 1664;
    try t.expect(!std.mem.eql(u8, &d0, &c_moe.tpConfigDigest()));
}

test "hy4 FollowerContract dispatches warm, prefill, verify, forward_rows, drop_req, and reset_cache" {
    const t = std.testing;
    const Mock = struct {
        warm_n: usize = 0,
        reset_n: usize = 0,
        tokens_n: usize = 0,
        last_rid: u64 = 0,
        last_pos: u32 = 0,
        dropped_n: usize = 0,

        fn warmup(raw: *anyopaque) !void {
            const m: *@This() = @ptrCast(@alignCast(raw));
            m.warm_n += 1;
        }
        fn reset(raw: *anyopaque) !void {
            const m: *@This() = @ptrCast(@alignCast(raw));
            m.reset_n += 1;
        }
        fn runTokens(raw: *anyopaque, rid: u64, ids: []const u32, pos: u32) !void {
            const m: *@This() = @ptrCast(@alignCast(raw));
            m.tokens_n += ids.len;
            m.last_rid = rid;
            m.last_pos = pos;
        }
        fn dropReq(raw: *anyopaque, rid: u64) void {
            const m: *@This() = @ptrCast(@alignCast(raw));
            m.dropped_n += 1;
            m.last_rid = rid;
        }
    };

    var mock: Mock = .{};
    var follower: Hy4Follower = .{
        .gpa = t.allocator,
        .ctx = @ptrCast(&mock),
        .ops = .{
            .warmup = Mock.warmup,
            .reset_cache = Mock.reset,
            .run_tokens = Mock.runTokens,
            .drop_req = Mock.dropReq,
        },
    };
    defer follower.deinit();

    const fc = tp.FollowerContract.from(Hy4Follower, &follower);
    // `stop_on_warm == true` is the `followUntilWarmDone` completion sentinel and must not re-run warmup.
    try fc.on_warm(fc.ctx, true);
    try t.expectEqual(@as(usize, 0), mock.warm_n);
    try fc.on_warm(fc.ctx, false);
    try t.expectEqual(@as(usize, 1), mock.warm_n);

    try fc.on_prefill(fc.ctx, (tp.Header{ .rows = 4, .pos = 0 }).withReqId(7), &.{ 1, 2, 3, 4 }, null);
    try t.expectEqual(@as(usize, 4), mock.tokens_n);
    try t.expectEqual(@as(u64, 7), mock.last_rid);
    try t.expectEqual(@as(usize, 1), follower.active_reqs.count());

    try fc.on_verify(fc.ctx, (tp.Header{ .rows = 2, .pos = 4 }).withReqId(7), 7, &.{ 5, 6 });
    try t.expectEqual(@as(usize, 6), mock.tokens_n);
    try t.expectEqual(@as(u32, 4), mock.last_pos);

    const r11 = tp.packU64(11);
    try fc.on_forward_rows(fc.ctx, .{}, &.{ 1, r11[0], r11[1], 1, 9 });
    try t.expectEqual(@as(usize, 7), mock.tokens_n);
    try t.expectEqual(@as(usize, 2), follower.active_reqs.count());

    fc.on_drop_req(fc.ctx, 7);
    try t.expectEqual(@as(usize, 1), mock.dropped_n);
    try t.expectEqual(@as(usize, 1), follower.active_reqs.count());

    try fc.on_reset_cache(fc.ctx);
    try t.expectEqual(@as(usize, 1), mock.reset_n);
    try t.expectEqual(@as(usize, 2), mock.dropped_n);
    try t.expectEqual(@as(usize, 0), follower.active_reqs.count());

    try expectError(error.SushiTpInvalidPayload, fc.on_prefill(fc.ctx, (tp.Header{ .rows = 3 }).withReqId(1), &.{1}, null));
    try expectError(error.SushiTpInvalidPayload, fc.on_forward_rows(fc.ctx, .{}, &.{}));
}

test "hy4 CoolerFollower batched run_rows and single-slot verify begin_group/finish_group lifecycle" {
    const t = std.testing;
    const Mock = struct {
        rows_calls: usize = 0,
        rows_segs: usize = 0,
        rows_total_tokens: usize = 0,
        begin_n: usize = 0,
        finish_n: usize = 0,
        last_accepted: u32 = 0,
        drop_group_n: usize = 0,
        tokens_n: usize = 0,

        fn warmup(_: *anyopaque) !void {}
        fn reset(_: *anyopaque) !void {}
        fn runTokens(raw: *anyopaque, _: u64, ids: []const u32, _: u32) !void {
            const m: *@This() = @ptrCast(@alignCast(raw));
            m.tokens_n += ids.len;
        }
        fn verifyTokens(raw: *anyopaque, rid: u64, ids: []const u32, pos: u32) !void {
            try beginGroup(raw, rid, ids);
            try runTokens(raw, rid, ids, pos);
        }
        fn runRows(raw: *anyopaque, segs: []const tp.ForwardRowSeg) !void {
            const m: *@This() = @ptrCast(@alignCast(raw));
            m.rows_calls += 1;
            m.rows_segs += segs.len;
            for (segs) |sg| m.rows_total_tokens += sg.ids.len;
        }
        fn beginGroup(raw: *anyopaque, _: u64, _: []const u32) !void {
            const m: *@This() = @ptrCast(@alignCast(raw));
            m.begin_n += 1;
        }
        fn finishGroup(raw: *anyopaque, _: u64, accepted: u32) !void {
            const m: *@This() = @ptrCast(@alignCast(raw));
            m.finish_n += 1;
            m.last_accepted = accepted;
        }
        fn dropGroup(raw: *anyopaque, _: u64) void {
            const m: *@This() = @ptrCast(@alignCast(raw));
            m.drop_group_n += 1;
        }
        fn dropReq(_: *anyopaque, _: u64) void {}
    };

    var mock: Mock = .{};
    var follower: Hy4Follower = .{
        .gpa = t.allocator,
        .ctx = @ptrCast(&mock),
        .ops = .{
            .warmup = Mock.warmup,
            .reset_cache = Mock.reset,
            .run_tokens = Mock.runTokens,
            .verify_tokens = Mock.verifyTokens,
            .run_rows = Mock.runRows,
            .drop_req = Mock.dropReq,
            .begin_group = Mock.beginGroup,
            .finish_group = Mock.finishGroup,
            .drop_group = Mock.dropGroup,
        },
    };
    defer follower.deinit();

    const fc = tp.FollowerContract.from(Hy4Follower, &follower);
    // 2 concurrent segments in ONE forward_rows RPC must invoke run_rows ONCE (single collective batch).
    const r1 = tp.packU64(101);
    const r2 = tp.packU64(202);
    try fc.on_forward_rows(fc.ctx, .{}, &.{ 2, r1[0], r1[1], 1, 42, r2[0], r2[1], 2, 7, 8 });
    try t.expectEqual(@as(usize, 1), mock.rows_calls);
    try t.expectEqual(@as(usize, 2), mock.rows_segs);
    try t.expectEqual(@as(usize, 3), mock.rows_total_tokens);
    try t.expectEqual(@as(usize, 0), mock.tokens_n);
    try t.expectEqual(@as(?u32, 1), follower.active_reqs.get(101));
    try t.expectEqual(@as(?u32, 2), follower.active_reqs.get(202));

    // Single-slot verify invokes begin_group before run_tokens, then on_end invokes finish_group and advances pos.
    try fc.on_verify(fc.ctx, (tp.Header{ .rows = 4, .pos = 1 }).withReqId(101), 101, &.{ 10, 11, 12, 13 });
    try t.expectEqual(@as(usize, 1), mock.begin_n);
    try t.expectEqual(@as(usize, 4), mock.tokens_n);
    try t.expectEqual(@as(?u32, 5), follower.active_reqs.get(101));
    try fc.on_end.?(fc.ctx, 101, 2);
    try t.expectEqual(@as(usize, 1), mock.finish_n);
    try t.expectEqual(@as(u32, 2), mock.last_accepted);
    try t.expectEqual(@as(?u32, 4), follower.active_reqs.get(101)); // mark_pos(1) + 1 + accepted(2) == 4
}

test "hy4 CoolerFollower forwards prefill reserve_tokens across chunked prefills and resets cleanly" {
    const t = std.testing;
    const Rec = struct { rid: u64, pos: u32, rows: usize, reserve_tokens: u32 };
    const Mock = struct {
        prefills: [4]Rec = undefined,
        prefill_n: usize = 0,
        run_tokens_n: usize = 0,

        fn warmup(_: *anyopaque) !void {}
        fn reset(_: *anyopaque) !void {}
        fn runTokens(raw: *anyopaque, _: u64, ids: []const u32, _: u32) !void {
            const m: *@This() = @ptrCast(@alignCast(raw));
            m.run_tokens_n += ids.len;
        }
        fn prefillTokens(raw: *anyopaque, rid: u64, ids: []const u32, pos: u32, reserve_tokens: u32) !void {
            const m: *@This() = @ptrCast(@alignCast(raw));
            m.prefills[m.prefill_n] = .{ .rid = rid, .pos = pos, .rows = ids.len, .reserve_tokens = reserve_tokens };
            m.prefill_n += 1;
        }
        fn dropReq(_: *anyopaque, _: u64) void {}
    };

    var mock: Mock = .{};
    var follower: Hy4Follower = .{
        .gpa = t.allocator,
        .ctx = @ptrCast(&mock),
        .ops = .{
            .warmup = Mock.warmup,
            .reset_cache = Mock.reset,
            .run_tokens = Mock.runTokens,
            .prefill_tokens = Mock.prefillTokens,
            .drop_req = Mock.dropReq,
        },
    };
    defer follower.deinit();

    const fc = tp.FollowerContract.from(Hy4Follower, &follower);
    const h0 = (tp.Header{ .rows = 4, .flags = tp.rpc.prefill_flag_reset }).withReqId(55).withPrefillReserveTokens(16384);
    try fc.on_prefill(fc.ctx, h0, &.{ 1, 2, 3, 4 }, null);
    const h1 = (tp.Header{ .rows = 4, .flags = 0 }).withReqId(55).withPrefillReserveTokens(16384);
    try fc.on_prefill(fc.ctx, h1, &.{ 5, 6, 7, 8 }, null);
    // Cold reset on same rid restarts pos at 0 with new reserve_tokens.
    const h2 = (tp.Header{ .rows = 2, .flags = tp.rpc.prefill_flag_reset }).withReqId(55).withPrefillReserveTokens(4096);
    try fc.on_prefill(fc.ctx, h2, &.{ 9, 10 }, null);

    try t.expectEqual(@as(usize, 3), mock.prefill_n);
    try t.expectEqual(@as(usize, 0), mock.run_tokens_n);
    try t.expectEqual(Rec{ .rid = 55, .pos = 0, .rows = 4, .reserve_tokens = 16384 }, mock.prefills[0]);
    try t.expectEqual(Rec{ .rid = 55, .pos = 4, .rows = 4, .reserve_tokens = 16384 }, mock.prefills[1]);
    try t.expectEqual(Rec{ .rid = 55, .pos = 0, .rows = 2, .reserve_tokens = 4096 }, mock.prefills[2]);
    try t.expectEqual(@as(?u32, 2), follower.active_reqs.get(55));
}
