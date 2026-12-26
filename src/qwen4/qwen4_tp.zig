//! Type-enforced Tensor Parallel contract, 128-element Hadamard grain sharding descriptors,
//! comptime-verified config digest, and `FollowerContract` gateway for Qwen4 (`qwen4_exp` & `qwen4_moe`).
//! Connects exclusively through `tp.runFollower(FollowerContract)` (never direct `tp.follow(`).
const std = @import("std");
const tp = @import("../tp_types.zig");
const envelope_hash = @import("../tensor/plan/envelope_hash.zig");
const model_mod = @import("../model.zig");
const trunk = @import("../trunk.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const Config = model_mod.ModelConfig;
pub const Trunk = trunk.Trunk;
pub const bucket0_bytes: usize = 16384;

/// Per-rank Qwen4 TP shard geometry (128-element Hadamard grain sharding for 3-matrix SwiGLU MoEs).
pub const ShardSpec = struct {
    world: tp.TpWorld,
    rank: u32,
    attn_heads_lo: u32,
    attn_heads_hi: u32,
    kv_heads_lo: u32,
    kv_heads_hi: u32,
    kv_replicated: bool,
    gdn_k_heads_lo: u32,
    gdn_k_heads_hi: u32,
    gdn_v_heads_lo: u32,
    gdn_v_heads_hi: u32,
    moe_grain_lo: u32,
    moe_grain_hi: u32,
    moe_k_offset: tp.KGrainOffset,
    shared_grain_lo: u32,
    shared_grain_hi: u32,
    shared_k_offset: tp.KGrainOffset,

    pub fn localAttnHeads(self: ShardSpec) u32 {
        return self.attn_heads_hi - self.attn_heads_lo;
    }

    pub fn localKvHeads(self: ShardSpec) u32 {
        return self.kv_heads_hi - self.kv_heads_lo;
    }

    pub fn localMoeInter(self: ShardSpec) u32 {
        return (self.moe_grain_hi - self.moe_grain_lo) * 128;
    }

    pub fn localSharedInter(self: ShardSpec) u32 {
        return (self.shared_grain_hi - self.shared_grain_lo) * 128;
    }
};

/// Validates Qwen4 TP geometry and derives the per-rank `ShardSpec` across TP2/TP4/TP8.
pub fn shardFor(config: *const Config, rank: u32, size: u32) !ShardSpec {
    const world = try tp.TpWorld.checkedFromSize(size);
    if (!world.isDistributed() or rank >= size) return error.SushiTpGeometry;
    if (config.num_attention_heads == 0 or config.num_attention_heads % size != 0) return error.SushiTpGeometry;
    if (config.num_key_value_heads > 0) {
        if (config.num_key_value_heads >= size) {
            if (config.num_key_value_heads % size != 0) return error.SushiTpGeometry;
        } else if (size % config.num_key_value_heads != 0) {
            return error.SushiTpGeometry;
        }
    }
    if (config.linear_num_key_heads > 0 and config.linear_num_key_heads % size != 0) return error.SushiTpGeometry;
    if (config.linear_num_value_heads > 0 and config.linear_num_value_heads % size != 0) return error.SushiTpGeometry;
    if (config.moe_intermediate_size == 0 or config.moe_intermediate_size % 128 != 0) return error.SushiTpGeometry;
    const shared_inter: u32 = if (config.shared_expert_intermediate_size > 0)
        config.shared_expert_intermediate_size
    else
        config.moe_intermediate_size;
    if (shared_inter % 128 != 0) return error.SushiTpGeometry;

    const attn_r = try tp.grainRange(config.num_attention_heads, rank, size);
    const kv_replicated = config.num_key_value_heads > 0 and config.num_key_value_heads < size;
    const kv_r: tp.slice_plan.GrainRange = if (config.num_key_value_heads == 0)
        .{ .lo = 0, .hi = 0 }
    else if (kv_replicated)
        .{ .lo = 0, .hi = config.num_key_value_heads }
    else
        try tp.grainRange(config.num_key_value_heads, rank, size);
    const gdn_k_r = if (config.linear_num_key_heads > 0)
        try tp.grainRange(config.linear_num_key_heads, rank, size)
    else
        tp.slice_plan.GrainRange{ .lo = 0, .hi = 0 };
    const gdn_v_r = if (config.linear_num_value_heads > 0)
        try tp.grainRange(config.linear_num_value_heads, rank, size)
    else
        tp.slice_plan.GrainRange{ .lo = 0, .hi = 0 };
    const moe_r = try tp.grainRange(config.moe_intermediate_size / 128, rank, size);
    const shared_r = try tp.grainRange(shared_inter / 128, rank, size);

    const moe_k_lo = std.math.mul(u32, moe_r.lo, 128) catch return error.SushiTpGeometry;
    const shared_k_lo = std.math.mul(u32, shared_r.lo, 128) catch return error.SushiTpGeometry;
    return .{
        .world = world,
        .rank = rank,
        .attn_heads_lo = attn_r.lo,
        .attn_heads_hi = attn_r.hi,
        .kv_heads_lo = kv_r.lo,
        .kv_heads_hi = kv_r.hi,
        .kv_replicated = kv_replicated,
        .gdn_k_heads_lo = gdn_k_r.lo,
        .gdn_k_heads_hi = gdn_k_r.hi,
        .gdn_v_heads_lo = gdn_v_r.lo,
        .gdn_v_heads_hi = gdn_v_r.hi,
        .moe_grain_lo = moe_r.lo,
        .moe_grain_hi = moe_r.hi,
        .moe_k_offset = tp.KGrainOffset.checkedFromElements(moe_k_lo) catch return error.SushiTpGeometry,
        .shared_grain_lo = shared_r.lo,
        .shared_grain_hi = shared_r.hi,
        .shared_k_offset = tp.KGrainOffset.checkedFromElements(shared_k_lo) catch return error.SushiTpGeometry,
    };
}

/// Validates and constructs Qwen4's model-agnostic per-rank `TpShardSpec` (`tp_shard_spec` vtable hook).
pub fn tpShardSpec(config: *const Config, rank: u32, size: u32) !?tp.TpShardSpec {
    const world = try tp.TpWorld.checkedFromSize(size);
    if (!world.isDistributed()) return null;
    const sh = try shardFor(config, rank, size);
    const wire = TpModelSpec.wireGeometry(config);
    try wire.validateBucket0(bucket0_bytes);
    const spec: tp.TpShardSpec = .{
        .rank = rank,
        .size = world,
        .wire = wire,
        .attn_heads = .{ .lo = sh.attn_heads_lo, .hi = sh.attn_heads_hi, .total = config.num_attention_heads },
        .moe_sharding = .{ .inter_grain = .{ .grain_elements = 128, .codec = codecOf(config) } },
        .drafter_locality = TpModelSpec.drafter_locality,
        .head_locality = TpModelSpec.head_locality,
        .vocab = tp.ShardRange.full(config.vocab_size),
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

/// Every Qwen4-relevant field on `ModelConfig` hashed by `tpConfigDigest`.
/// Comptime-checked against `ModelConfig` so type/name drift fails compilation immediately.
pub const qwen4_model_fields = [_][]const u8{
    "full_attention_interval",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "linear_conv_kernel_dim",
    "gdn_state_f32",
    "kda_sigmoid_out_gate",
    "attn_output_gate",
    "partial_rotary_factor",
    "hc_count",
    "hc_lowrank",
    "ple_layer_idx",
    "ple_embed_dim",
    "ple_conv_kernel",
    "ngram_size",
    "heads_per_ngram",
    "ngram_vocab_base",
    "ngram_vocab_divisor",
    "ngram_seed",
    "ngram_eos",
    "ngram_sharded",
    "indexer_n_heads",
    "indexer_head_dim",
    "indexer_budget",
    "indexer_compress_ratio",
    "shared_expert_intermediate_size",
    "expert_rate_groups",
    "expert_quant_table",
    "expert_quant_rates",
    "trunk_quant",
    "mtp_expert_quant",
    "rope_yarn",
    "yarn_factor",
    "yarn_orig_max_pos",
    "yarn_beta_fast",
    "yarn_beta_slow",
    "yarn_attention_factor",
    "yarn_truncate",
    "stream_mtp_head",
    "expert_resident",
    "expert_streaming",
    "kv_offload_active",
};

pub const TpDigestFields = struct {
    full_attention_interval: u32,
    linear_num_key_heads: u32,
    linear_num_value_heads: u32,
    linear_key_head_dim: u32,
    linear_value_head_dim: u32,
    linear_conv_kernel_dim: u32,
    gdn_state_f32: bool,
    kda_sigmoid_out_gate: bool,
    attn_output_gate: bool,
    partial_rotary_factor: f32,
    hc_count: u32,
    hc_lowrank: u32,
    ple_layer_idx: i32,
    ple_embed_dim: u32,
    ple_conv_kernel: u32,
    ngram_size: u32,
    heads_per_ngram: u32,
    ngram_vocab_base: u64,
    ngram_vocab_divisor: u32,
    ngram_seed: u64,
    ngram_eos: u32,
    ngram_sharded: bool,
    indexer_n_heads: u32,
    indexer_head_dim: u32,
    indexer_budget: u32,
    indexer_compress_ratio: u32,
    shared_expert_intermediate_size: u32,
    expert_rate_groups: u8,
    expert_quant_table: ?u8,
    expert_quant_rates: ?u128,
    trunk_quant: @FieldType(Config, "trunk_quant"),
    mtp_expert_quant: @FieldType(Config, "mtp_expert_quant"),
    rope_yarn: bool,
    yarn_factor: f32,
    yarn_orig_max_pos: u32,
    yarn_beta_fast: f32,
    yarn_beta_slow: f32,
    yarn_attention_factor: f32,
    yarn_truncate: bool,
    stream_mtp_head: bool,
    expert_resident: bool,
    expert_streaming: bool,
    kv_offload_active: bool,
    // Runtime execution knob that changes GDN state dtype across ranks.
    global_qwen_gdn_f32: bool,
};

comptime {
    for (qwen4_model_fields) |fname| {
        if (!@hasField(Config, fname))
            @compileError("qwen4 TpDigestFields: ModelConfig missing field '" ++ fname ++ "'");
        if (!@hasField(TpDigestFields, fname))
            @compileError("qwen4 TpDigestFields: missing field '" ++ fname ++ "'");
        if (@FieldType(Config, fname) != @FieldType(TpDigestFields, fname))
            @compileError("qwen4 TpDigestFields: type mismatch for '" ++ fname ++ "'");
    }
    const extra_count = 1; // global_qwen_gdn_f32
    if (@typeInfo(TpDigestFields).@"struct".field_names.len != qwen4_model_fields.len + extra_count) {
        @compileError("qwen4 TpDigestFields: field list drifted from qwen4_model_fields");
    }
}

pub noinline fn tpConfigDigest(self: *const Config, h: *std.crypto.hash.sha2.Sha256, _: ?*const Config.TpDigestEnvForTest) void {
    var payload: TpDigestFields = undefined;
    inline for (qwen4_model_fields) |fname| {
        @field(payload, fname) = @field(self, fname);
    }
    payload.global_qwen_gdn_f32 = model_mod.shared().qwen_gdn_f32;
    envelope_hash.hashStruct(h, payload);
}

pub const default_group_cost_policy: tp.contract.CostPolicy = .{
    .resident = .{ .base_ms = 11.85, .row_ms = 2.05, .draft_ms = 0.68 },
    .streamed = .{ .base_ms = 30.0, .row_ms = 5.0, .draft_ms = 2.5 },
    .plain_row_drift = 0.02,
    .require_measured_plain = true,
    .guard_sparse_verify = true,
    .stale_plain_rounds = 16,
    .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
};

/// Resolves Qwen4's routed-expert codec (`STQ Trellis`, `STQ PAIR1`, `MXFP4`, or `BF16`).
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

/// True for Flash-Next (`qwen4_exp`, 48L / 512E / H=2560), false for Qwen4-35B-A3B (`qwen4_moe`, 40L / 256E / H=2048).
pub fn isFlashNextConfig(config: *const Config) bool {
    if (std.mem.eql(u8, config.model_type, "qwen4_moe")) return false;
    if (std.mem.eql(u8, config.model_type, "qwen4_exp")) return true;
    return config.hidden_size > 2048 or config.num_experts > 256;
}

/// Exhaustive solo latency priors over `(qwen4_exp / qwen4_moe) × CodecKind × (G17 / SIMD) × TpWorld`.
/// In-checkpoint MTP head & LM head are `.rank0_local`, so `draft_ms` stays invariant while `plain_ms`/`step_ms` scale with TP.
pub fn soloCostPriorsForWorld(
    is_flash_next: bool,
    codec: tp.CodecKind,
    has_g17: bool,
    tp_world: tp.TpWorld,
) tp.contract.SoloCostPriors {
    if (!has_g17) {
        if (!is_flash_next) {
            return switch (tp_world) {
                .tp1 => .{ .plain_ms = 8.4, .step_ms = 1.55, .draft_ms = 0.55 },
                .tp2 => .{ .plain_ms = 5.5, .step_ms = 0.95, .draft_ms = 0.55 },
                .tp4, .tp8 => .{ .plain_ms = 4.1, .step_ms = 0.62, .draft_ms = 0.55 },
            };
        }
        return switch (tp_world) {
            .tp1 => .{ .plain_ms = 11.4, .step_ms = 2.31, .draft_ms = 0.75 },
            .tp2 => .{ .plain_ms = 7.4, .step_ms = 1.40, .draft_ms = 0.75 },
            .tp4, .tp8 => .{ .plain_ms = 5.4, .step_ms = 0.88, .draft_ms = 0.75 },
        };
    }

    if (!is_flash_next) {
        return switch (codec) {
            .stq_trellis, .stq_pair1 => switch (tp_world) {
                .tp1 => .{ .plain_ms = 7.2, .step_ms = 1.15, .draft_ms = 0.50 },
                .tp2 => .{ .plain_ms = 4.7, .step_ms = 0.70, .draft_ms = 0.50 },
                .tp4, .tp8 => .{ .plain_ms = 3.5, .step_ms = 0.45, .draft_ms = 0.50 },
            },
            .mxfp4_dense, .mxfp4_ragged, .fast6_fast8, .bf16_fp8 => switch (tp_world) {
                .tp1 => .{ .plain_ms = 8.2, .step_ms = 1.35, .draft_ms = 0.50 },
                .tp2 => .{ .plain_ms = 5.3, .step_ms = 0.82, .draft_ms = 0.50 },
                .tp4, .tp8 => .{ .plain_ms = 3.9, .step_ms = 0.52, .draft_ms = 0.50 },
            },
        };
    }

    return switch (codec) {
        .stq_trellis, .stq_pair1 => switch (tp_world) {
            .tp1 => .{ .plain_ms = 11.85, .step_ms = 2.05, .draft_ms = 0.68 },
            .tp2 => .{ .plain_ms = 7.60, .step_ms = 1.20, .draft_ms = 0.68 },
            .tp4, .tp8 => .{ .plain_ms = 5.40, .step_ms = 0.72, .draft_ms = 0.68 },
        },
        .mxfp4_dense, .mxfp4_ragged, .fast6_fast8, .bf16_fp8 => switch (tp_world) {
            .tp1 => .{ .plain_ms = 13.5, .step_ms = 2.40, .draft_ms = 0.68 },
            .tp2 => .{ .plain_ms = 8.6, .step_ms = 1.42, .draft_ms = 0.68 },
            .tp4, .tp8 => .{ .plain_ms = 6.1, .step_ms = 0.86, .draft_ms = 0.68 },
        },
    };
}

/// Exhaustive Qwen4 (`qwen4_exp` & `qwen4_moe`) `TpSpecDescriptor` over CodecKind, G17/SIMD, Loop visits, and `TpWorld`.
pub fn specProfileForDevice(
    config: *const Config,
    tp_world: tp.TpWorld,
    has_g17: bool,
) tp.TpSpecDescriptor {
    const codec = codecOf(config);
    const is_flash_next = isFlashNextConfig(config);
    const rdma_max_rows: usize = if (tp_world.isDistributed()) TpModelSpec.wireGeometry(config).rdmaZeroCreditMaxRows() else 0;
    var solo = soloCostPriorsForWorld(is_flash_next, codec, has_g17, tp_world);

    const loop_scale: f64 = blk: {
        const lp = config.loop;
        const layers = config.num_hidden_layers;
        if (lp.active and lp.depth > 1 and layers > 0 and lp.core_end > lp.core_start and lp.core_end <= layers) {
            const extra: u64 = @as(u64, lp.depth - 1) * @as(u64, lp.core_end - lp.core_start);
            break :blk @as(f64, @floatFromInt(@as(u64, layers) + extra)) / @as(f64, @floatFromInt(layers));
        }
        break :blk 1.0;
    };
    if (loop_scale > 1.0) {
        solo.plain_ms *= @floatCast(loop_scale);
        solo.step_ms *= @floatCast(loop_scale);
    }

    const policy: tp.contract.CostPolicy = .{
        .resident = .{
            .base_ms = @floatCast(solo.plain_ms),
            .row_ms = @floatCast(solo.step_ms),
            .draft_ms = @floatCast(solo.draft_ms),
            .cliff_rows = if (has_g17) 16 else 0,
            .cliff_rows_2 = if (has_g17) 32 else 0,
            .rdma_zero_credit_max_rows = rdma_max_rows,
            .plain_row_drift = if (tp_world.isDistributed()) 0.08 else null,
            .outlier_cap_mult = if (has_g17) 1.5 else 0.0,
        },
        .streamed = default_group_cost_policy.streamed,
        .plain_row_drift = default_group_cost_policy.plain_row_drift,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .stale_plain_rounds = 16,
        .row_alpha = default_group_cost_policy.row_alpha,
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
    pub const arch_name: []const u8 = "qwen4";
    pub const moe_sharding: tp.contract.MoeSharding = .{
        .inter_grain = .{ .grain_elements = 128, .codec = .stq_trellis },
    };
    pub const drafter_locality: tp.contract.Locality = .rank0_local;
    pub const head_locality: tp.contract.Locality = .rank0_local;
    pub const configDigest = tpConfigDigest;
    pub const specProfile = @import("qwen4_tp.zig").specProfile;

    pub fn wireGeometry(config: *const Config) tp.contract.WireGeometry {
        const cols: u32 = if (config.hidden_size > 0) config.hidden_size else if (isFlashNextConfig(config)) 2560 else 2048;
        // Qwen4 BF16 hidden row: 2560 * 2 = 5,120 B (qwen4_exp, 96 rows in 480 KiB) /
        // 2048 * 2 = 4,096 B (qwen4_moe, 120 rows in 480 KiB), both well inside JACCL Bucket 0 (16,384 B).
        return tp.contract.WireGeometry.bf16Row(cols);
    }
};

pub const tp_arch_token: tp.contract.TpArchToken = tp.contract.bindModel(TpModelSpec);

// ── Mandatory FollowerContract Gateway Integration ─────────────────────────

pub const RuntimeOps = struct {
    warmup: *const fn (*anyopaque) anyerror!void,
    reset_cache: *const fn (*anyopaque) anyerror!void,
    run_tokens: *const fn (*anyopaque, u64, []const u32, u32) anyerror!void,
    drop_req: *const fn (*anyopaque, u64) void,
};

pub const Qwen4Follower = struct {
    gpa: std.mem.Allocator,
    ctx: *anyopaque,
    ops: RuntimeOps,
    active_reqs: std.AutoHashMapUnmanaged(u64, u32) = .empty,

    pub fn deinit(self: *Qwen4Follower) void {
        var it = self.active_reqs.keyIterator();
        while (it.next()) |rid| self.ops.drop_req(self.ctx, rid.*);
        self.active_reqs.deinit(self.gpa);
    }

    pub fn onWarm(self: *Qwen4Follower, _: bool) !void {
        try self.ops.warmup(self.ctx);
    }

    pub fn onResetCache(self: *Qwen4Follower) !void {
        var it = self.active_reqs.keyIterator();
        while (it.next()) |rid| self.ops.drop_req(self.ctx, rid.*);
        self.active_reqs.clearRetainingCapacity();
        try self.ops.reset_cache(self.ctx);
    }

    pub fn onPrefill(self: *Qwen4Follower, hdr: tp.Header, payload: []const u32, _: ?tp.MediaMeta) !void {
        if (hdr.rows == 0 or payload.len < hdr.rows) return error.SushiTpInvalidPayload;
        const rid = hdr.reqId();
        const entry = try self.active_reqs.getOrPut(self.gpa, rid);
        if (!entry.found_existing) entry.value_ptr.* = 0;
        const pos = entry.value_ptr.*;
        const next_pos = std.math.add(u32, pos, hdr.rows) catch return error.SushiTpInvalidPayload;
        try self.ops.run_tokens(self.ctx, rid, payload[0..hdr.rows], pos);
        entry.value_ptr.* = next_pos;
    }

    pub fn onVerify(self: *Qwen4Follower, _: tp.Header, rid: u64, ids: []const u32) !void {
        const n_u32 = std.math.cast(u32, ids.len) orelse return error.SushiTpInvalidPayload;
        if (n_u32 == 0) return error.SushiTpInvalidPayload;
        const entry = try self.active_reqs.getOrPut(self.gpa, rid);
        if (!entry.found_existing) entry.value_ptr.* = 0;
        const pos = entry.value_ptr.*;
        const next_pos = std.math.add(u32, pos, n_u32) catch return error.SushiTpInvalidPayload;
        try self.ops.run_tokens(self.ctx, rid, ids, pos);
        entry.value_ptr.* = next_pos;
    }

    pub fn onForwardRows(self: *Qwen4Follower, _: tp.Header, payload: []const u32) !void {
        if (payload.len < 1) return error.SushiTpInvalidPayload;
        const count: usize = payload[0];
        var at: usize = 1;
        for (0..count) |_| {
            if (payload.len - at < 3) return error.SushiTpInvalidPayload;
            const rid = tp.unpackU64(.{ payload[at], payload[at + 1] });
            const n_ids: usize = payload[at + 2];
            at += 3;
            const n_u32 = std.math.cast(u32, n_ids) orelse return error.SushiTpInvalidPayload;
            if (n_u32 == 0 or payload.len - at < n_ids) return error.SushiTpInvalidPayload;
            const ids = payload[at..][0..n_ids];
            at += n_ids;
            const entry = try self.active_reqs.getOrPut(self.gpa, rid);
            if (!entry.found_existing) entry.value_ptr.* = 0;
            const pos = entry.value_ptr.*;
            const next_pos = std.math.add(u32, pos, n_u32) catch return error.SushiTpInvalidPayload;
            try self.ops.run_tokens(self.ctx, rid, ids, pos);
            entry.value_ptr.* = next_pos;
        }
        if (at != payload.len) return error.SushiTpInvalidPayload;
    }

    pub fn onDropReq(self: *Qwen4Follower, rid: u64) void {
        _ = self.active_reqs.remove(rid);
        self.ops.drop_req(self.ctx, rid);
    }
};

/// Connects Qwen4 followers exclusively through `tp.runFollower(FollowerContract)`.
pub noinline fn runFollowerWithOps(gpa: std.mem.Allocator, ctx: *anyopaque, ops: RuntimeOps, stop_on_warm: bool) !void {
    var follower: Qwen4Follower = .{ .gpa = gpa, .ctx = ctx, .ops = ops };
    defer follower.deinit();
    try tp.runFollower(gpa, tp.FollowerContract.from(Qwen4Follower, &follower), stop_on_warm);
}

// ── Pure-Host Unit Tests ───────────────────────────────────────────────────

fn flashNextConfig() Config {
    return .{
        .model_type = "qwen4_exp",
        .hidden_size = 2560,
        .num_hidden_layers = 48,
        .full_attention_interval = 4,
        .num_attention_heads = 24,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 48,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .num_experts = 512,
        .num_experts_per_tok = 10,
        .moe_intermediate_size = 640,
        .shared_expert_intermediate_size = 640,
        .hc_count = 4,
        .hc_lowrank = 320,
        .ple_layer_idx = 1,
        .ple_embed_dim = 2560,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
        .vocab_size = 248320,
        .expert_layout = .trellis_k4,
    };
}

fn qwen4MoeConfig() Config {
    return .{
        .model_type = "qwen4_moe",
        .hidden_size = 2048,
        .num_hidden_layers = 40,
        .full_attention_interval = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .kda_sigmoid_out_gate = false,
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .hc_count = 4,
        .hc_lowrank = 256,
        .ple_layer_idx = -1,
        .ple_embed_dim = 2048,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
        .vocab_size = 248320,
        .expert_layout = .trellis_k4,
    };
}

test "qwen4 TpModelSpec comptime contract, WireGeometry Bucket 0, and specProfile across qwen4_exp and qwen4_moe" {
    const t = std.testing;
    const device = @import("sushi_device");
    try t.expectEqualStrings("qwen4", tp_arch_token.arch_name);
    try t.expectEqual(tp.Locality.rank0_local, tp_arch_token.drafter_locality);
    try t.expectEqual(tp.Locality.rank0_local, tp_arch_token.head_locality);
    try t.expect(tp_arch_token.spec_capable);
    switch (tp_arch_token.moe_sharding) {
        .inter_grain => |g| {
            try t.expectEqual(@as(u32, 128), g.grain_elements);
            try t.expectEqual(tp.CodecKind.stq_trellis, g.codec);
        },
        else => return error.TestUnexpectedResult,
    }

    const exp_cfg = flashNextConfig();
    const exp_wg = TpModelSpec.wireGeometry(&exp_cfg);
    try t.expectEqual(@as(u32, 5120), exp_wg.max_row_bytes);
    try t.expectEqual(@as(u32, 2560), exp_wg.fused_allreduce_cols);
    try t.expectEqual(@as(usize, 96), exp_wg.rdmaZeroCreditMaxRows());
    try exp_wg.validateBucket0(bucket0_bytes);

    const moe_cfg = qwen4MoeConfig();
    const moe_wg = TpModelSpec.wireGeometry(&moe_cfg);
    try t.expectEqual(@as(u32, 4096), moe_wg.max_row_bytes);
    try t.expectEqual(@as(u32, 2048), moe_wg.fused_allreduce_cols);
    try t.expectEqual(@as(usize, 120), moe_wg.rdmaZeroCreditMaxRows());
    try moe_wg.validateBucket0(bucket0_bytes);

    var too_wide = exp_cfg;
    too_wide.hidden_size = 8193;
    try expectError(error.WireRowExceedsBucket0, TpModelSpec.wireGeometry(&too_wide).validateBucket0(bucket0_bytes));

    const nax = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
    defer nax.end();

    for ([_]struct { cfg: Config, rdma_max: usize }{
        .{ .cfg = exp_cfg, .rdma_max = 96 },
        .{ .cfg = moe_cfg, .rdma_max = 120 },
    }) |mc| {
        const d1 = TpModelSpec.specProfile(&mc.cfg, .tp1);
        const d2 = TpModelSpec.specProfile(&mc.cfg, .tp2);
        const d4 = TpModelSpec.specProfile(&mc.cfg, .tp4);
        const d8 = TpModelSpec.specProfile(&mc.cfg, .tp8);
        for ([_]tp.TpSpecDescriptor{ d1, d2, d4, d8 }, [_]tp.TpWorld{ .tp1, .tp2, .tp4, .tp8 }) |d, w| {
            try t.expectEqual(tp.CodecKind.stq_trellis, d.codec);
            try t.expectEqual(w, d.tp_world);
            try t.expectEqual(tp.Locality.rank0_local, d.drafter_locality);
            try t.expectEqual(tp.Locality.rank0_local, d.head_locality);
            try t.expectEqual(@as(usize, 16), d.cost_policy.resident.cliff_rows);
            try t.expectEqual(@as(usize, 32), d.cost_policy.resident.cliff_rows_2);
            const want_rdma: usize = if (w.isDistributed()) mc.rdma_max else 0;
            try t.expectEqual(want_rdma, d.cost_policy.resident.rdma_zero_credit_max_rows);
        }
        try t.expect(d1.solo_priors.plain_ms > d2.solo_priors.plain_ms);
        try t.expect(d2.solo_priors.plain_ms > d4.solo_priors.plain_ms);
        try t.expect(d1.solo_priors.step_ms > d2.solo_priors.step_ms);
        try t.expect(d2.solo_priors.step_ms > d4.solo_priors.step_ms);
        try t.expectEqual(d1.solo_priors.draft_ms, d2.solo_priors.draft_ms);
        try t.expectEqual(d2.solo_priors.draft_ms, d4.solo_priors.draft_ms);
    }

    // Loop visit multiplier scales trunk plain_ms / step_ms while leaving rank0_local draft_ms invariant.
    var looped_exp = exp_cfg;
    looped_exp.loop.active = true;
    looped_exp.loop.depth = 3;
    looped_exp.loop.core_start = 16;
    looped_exp.loop.core_end = 32;
    const base_d1 = TpModelSpec.specProfile(&exp_cfg, .tp1);
    const loop_d1 = TpModelSpec.specProfile(&looped_exp, .tp1);
    try t.expectApproxEqAbs(base_d1.solo_priors.plain_ms * (80.0 / 48.0), loop_d1.solo_priors.plain_ms, 1e-4);
    try t.expectEqual(base_d1.solo_priors.draft_ms, loop_d1.solo_priors.draft_ms);

    // Non-G17 SIMD profile disables NAX cliffs while keeping RDMA cap & TP scaling.
    {
        const simd = device.withProfile(device.simdOnly());
        defer simd.end();
        const s1 = TpModelSpec.specProfile(&exp_cfg, .tp1);
        const s2 = TpModelSpec.specProfile(&exp_cfg, .tp2);
        try t.expectEqual(@as(usize, 0), s1.cost_policy.resident.cliff_rows);
        try t.expectEqual(@as(usize, 0), s1.cost_policy.resident.cliff_rows_2);
        try t.expectEqual(@as(usize, 96), s2.cost_policy.resident.rdma_zero_credit_max_rows);
        try t.expect(s1.solo_priors.plain_ms > s2.solo_priors.plain_ms);
    }
}

test "qwen4 MoeSharding inter_grain shard geometry across TP2/TP4 and codec_slice KGrainOffset (qwen4_exp + qwen4_moe)" {
    const t = std.testing;
    const cfg = flashNextConfig();

    // TP2: 5 MoE grains (640 el) -> rank 0 [0..3) (384 el, KGrainOffset=0), rank 1 [3..5) (256 el, KGrainOffset=3).
    const s0 = try shardFor(&cfg, 0, 2);
    const s1 = try shardFor(&cfg, 1, 2);
    try t.expectEqual(@as(u32, 12), s0.localAttnHeads());
    try t.expectEqual(@as(u32, 12), s1.localAttnHeads());
    try t.expectEqual(@as(u32, 1), s0.localKvHeads());
    try t.expect(!s0.kv_replicated);
    try t.expectEqual(@as(u32, 0), s0.gdn_k_heads_lo);
    try t.expectEqual(@as(u32, 8), s0.gdn_k_heads_hi);
    try t.expectEqual(@as(u32, 24), s0.gdn_v_heads_hi - s0.gdn_v_heads_lo);
    try t.expectEqual(@as(u32, 384), s0.localMoeInter());
    try t.expectEqual(@as(u32, 256), s1.localMoeInter());
    try t.expectEqual(@as(u32, 0), s0.moe_k_offset.grains());
    try t.expectEqual(@as(u32, 3), s1.moe_k_offset.grains());
    try t.expectEqual(@as(u64, 384), s1.moe_k_offset.elements());
    try t.expectEqual(@as(u32, 640), s0.localMoeInter() + s1.localMoeInter());

    // TP4: 5 MoE grains -> [0..2), [2..3), [3..4), [4..5); 24 attn heads -> 6/rank; 2 KV heads replicated.
    var total_moe: u32 = 0;
    var total_heads: u32 = 0;
    var prev_hi: u32 = 0;
    for (0..4) |r| {
        const s = try shardFor(&cfg, @intCast(r), 4);
        try t.expectEqual(prev_hi, s.moe_grain_lo);
        try t.expectEqual(prev_hi, s.moe_k_offset.grains());
        try t.expect(s.kv_replicated);
        try t.expectEqual(@as(u32, 2), s.localKvHeads());
        prev_hi = s.moe_grain_hi;
        total_moe += s.localMoeInter();
        total_heads += s.localAttnHeads();
        const sp = (try tpShardSpec(&cfg, @intCast(r), 4)).?;
        try sp.validateWithToken(tp_arch_token);
        try t.expectEqual(tp.TpWorld.tp4, sp.size);
        try t.expectEqual(@as(u32, @intCast(r)), sp.rank);
        try t.expectEqual(r == 0, sp.drafterActiveOnRank());
        try t.expect(!sp.headShardActive());
    }
    try t.expectEqual(@as(u32, 640), total_moe);
    try t.expectEqual(@as(u32, 24), total_heads);
    try t.expectEqual(@as(?tp.TpShardSpec, null), try tpShardSpec(&cfg, 0, 1));

    var exp_tp = cfg;
    exp_tp.tp = .{ .rank = 1, .size = 2 };
    const exp_sp = (try exp_tp.tpShardSpec()).?;
    try exp_sp.validateWithToken(tp_arch_token);
    try expectError(error.SushiTpUnsupportedArch, exp_tp.tpSlicePlan());
    const exp_geom = try exp_tp.checkedExpertGeometry();
    try t.expectEqual(@as(u16, 512), exp_geom.experts);
    try t.expectEqual(@as(u32, 256), exp_geom.intermediate);
    try t.expectEqual(@as(?@import("../expert_quant.zig").TpMoeSlice, .{ .lo = 3, .hi = 5, .grains = 5 }), exp_geom.tp_moe_slice);

    // qwen4_moe parity: 4 MoE grains (512 el) -> 2/rank on TP2, 1/rank on TP4; 16 attn heads -> 8/rank TP2, 4/rank TP4.
    const mcfg = qwen4MoeConfig();
    const m0 = try shardFor(&mcfg, 0, 2);
    const m1 = try shardFor(&mcfg, 1, 2);
    try t.expectEqual(@as(u32, 8), m0.localAttnHeads());
    try t.expectEqual(@as(u32, 1), m0.localKvHeads());
    try t.expect(!m0.kv_replicated);
    try t.expectEqual(@as(u32, 256), m0.localMoeInter());
    try t.expectEqual(@as(u32, 256), m1.localMoeInter());
    try t.expectEqual(@as(u32, 2), m1.moe_k_offset.grains());
    const m_sp = (try tpShardSpec(&mcfg, 1, 4)).?;
    try m_sp.validateWithToken(tp_arch_token);
    try t.expectEqual(tp.TpWorld.tp4, m_sp.size);
    try t.expectEqual(@as(u32, 1), m_sp.rank);
    try t.expect(!m_sp.drafterActiveOnRank());
    var moe_tp = mcfg;
    moe_tp.tp = .{ .rank = 1, .size = 2 };
    const moe_geom = try moe_tp.checkedExpertGeometry();
    try t.expectEqual(@as(u16, 256), moe_geom.experts);
    try t.expectEqual(@as(u32, 256), moe_geom.intermediate);
    try t.expectEqual(@as(?@import("../expert_quant.zig").TpMoeSlice, .{ .lo = 2, .hi = 4, .grains = 4 }), moe_geom.tp_moe_slice);
    const m_slice = try describeWeightSlice(.bf16, .k_cols, mcfg.hidden_size, mcfg.moe_intermediate_size, m1.moe_grain_lo, m1.moe_grain_hi);
    try t.expectEqual(@as(usize, 2048), m_slice.rows);
    try t.expectEqual(@as(usize, 256), m_slice.cols);
    try t.expectEqual(@as(usize, 2048 * 256 * 2), m_slice.weight_bytes);

    // codec_slice descriptors validate exact byte shapes and typed KGrainOffset for rank 1 down_proj.
    const bf16_k = try describeWeightSlice(.bf16, .k_cols, cfg.hidden_size, cfg.moe_intermediate_size, s1.moe_grain_lo, s1.moe_grain_hi);
    try t.expectEqual(@as(usize, 2560), bf16_k.rows);
    try t.expectEqual(@as(usize, 256), bf16_k.cols);
    try t.expectEqual(@as(usize, 2560 * 256 * 2), bf16_k.weight_bytes);
    const f6_k = try describeWeightSlice(.fast6_g1, .k_cols, cfg.hidden_size, cfg.moe_intermediate_size, s1.moe_grain_lo, s1.moe_grain_hi);
    try t.expectEqual(s1.moe_k_offset, f6_k.k_offset);
    try t.expectEqual(@as(i32, 3), try f6_k.k_offset.fcIntForWidth(f6_k.cols));

    // Invalid geometries fail loudly.
    try expectError(error.SushiTpGeometry, shardFor(&cfg, 0, 1));
    try expectError(error.SushiTpGeometry, shardFor(&cfg, 0, 3));
    try expectError(error.SushiTpGeometry, shardFor(&cfg, 2, 2));
    try expectError(error.SushiTpTooFewGrains, shardFor(&cfg, 0, 8));
    var bad_align = cfg;
    bad_align.moe_intermediate_size = 600;
    try expectError(error.SushiTpGeometry, shardFor(&bad_align, 0, 2));
    var bad_kv = cfg;
    bad_kv.num_key_value_heads = 3;
    try expectError(error.SushiTpGeometry, shardFor(&bad_kv, 0, 2));
}

test "qwen4 tpConfigDigest determinism and field sensitivity" {
    const t = std.testing;
    const saved_gdn = model_mod.shared().qwen_gdn_f32;
    defer model_mod.shared().qwen_gdn_f32 = saved_gdn;
    model_mod.shared().qwen_gdn_f32 = true;

    const base = flashNextConfig();
    const d0 = base.tpConfigDigest();
    const d1 = base.tpConfigDigest();
    try t.expectEqualSlices(u8, &d0, &d1);

    var c_ple = base;
    c_ple.ple_layer_idx = -1;
    try t.expect(!std.mem.eql(u8, &d0, &c_ple.tpConfigDigest()));

    var c_qsa = base;
    c_qsa.indexer_budget = 4096;
    try t.expect(!std.mem.eql(u8, &d0, &c_qsa.tpConfigDigest()));

    var c_hc = base;
    c_hc.hc_count = 2;
    try t.expect(!std.mem.eql(u8, &d0, &c_hc.tpConfigDigest()));

    var c_gate = base;
    c_gate.kda_sigmoid_out_gate = !base.kda_sigmoid_out_gate;
    try t.expect(!std.mem.eql(u8, &d0, &c_gate.tpConfigDigest()));

    var c_mtp = base;
    c_mtp.stream_mtp_head = true;
    try t.expect(!std.mem.eql(u8, &d0, &c_mtp.tpConfigDigest()));

    var c_off = base;
    c_off.kv_offload_active = true;
    try t.expect(!std.mem.eql(u8, &d0, &c_off.tpConfigDigest()));

    model_mod.shared().qwen_gdn_f32 = false;
    try t.expect(!std.mem.eql(u8, &d0, &base.tpConfigDigest()));
}

test "qwen4 FollowerContract dispatches warm, prefill, verify, forward_rows, drop_req, and reset_cache" {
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
    var follower: Qwen4Follower = .{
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

    const fc = tp.FollowerContract.from(Qwen4Follower, &follower);
    try fc.on_warm(fc.ctx, true);
    try t.expectEqual(@as(usize, 1), mock.warm_n);

    const p_hdr = (tp.Header{ .rows = 3, .pos = 0 }).withReqId(42);
    try fc.on_prefill(fc.ctx, p_hdr, &.{ 10, 20, 30 }, null);
    try t.expectEqual(@as(usize, 3), mock.tokens_n);
    try t.expectEqual(@as(u64, 42), mock.last_rid);
    try t.expectEqual(@as(usize, 1), follower.active_reqs.count());

    try fc.on_verify(fc.ctx, (tp.Header{ .rows = 2, .pos = 3 }).withReqId(42), 42, &.{ 31, 32 });
    try t.expectEqual(@as(usize, 5), mock.tokens_n);
    try t.expectEqual(@as(u32, 3), mock.last_pos);

    const r99 = tp.packU64(99);
    try fc.on_forward_rows(fc.ctx, .{}, &.{ 1, r99[0], r99[1], 2, 7, 8 });
    try t.expectEqual(@as(usize, 7), mock.tokens_n);
    try t.expectEqual(@as(usize, 2), follower.active_reqs.count());

    fc.on_drop_req(fc.ctx, 42);
    try t.expectEqual(@as(usize, 1), mock.dropped_n);
    try t.expectEqual(@as(usize, 1), follower.active_reqs.count());

    try fc.on_reset_cache(fc.ctx);
    try t.expectEqual(@as(usize, 1), mock.reset_n);
    try t.expectEqual(@as(usize, 2), mock.dropped_n);
    try t.expectEqual(@as(usize, 0), follower.active_reqs.count());

    try expectError(error.SushiTpInvalidPayload, fc.on_prefill(fc.ctx, (tp.Header{ .rows = 4 }).withReqId(1), &.{ 1, 2 }, null));
    try expectError(error.SushiTpInvalidPayload, fc.on_forward_rows(fc.ctx, .{}, &.{}));
}
