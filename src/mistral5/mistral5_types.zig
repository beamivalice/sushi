//! Pure data-layout and leaf helper module for Mistral 5 (`mistral5` / `mistral_large5`).
//!
//! Shared by BOTH `mistral5_forward.o` (`src/mistral5/forward_unit.zig`) and `mistral5.o`
//! (`src/mistral5/unit.zig`). Imports ONLY Tier-0/Tier-1 leaf modules (`mistral5_config`,
//! `tensor/api`, `tensor_ops`, `unit_call`, `model`) — NEVER any forward/kernel/stream/
//! weights/vision/mtp/offload/calib implementation files.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const unit_call = @import("../unit_call.zig");
const ModelConfig = @import("../model.zig").ModelConfig;
const tp_contract = @import("../tp/contract.zig");
const cfg_mod = @import("mistral5_config.zig");
const Allocator = std.mem.Allocator;
const Arr = api.Arr;

// ── Opaque handles for types owned by `mistral5_forward.o` ──
pub const ModelOpaque = opaque {};
pub const OffloadRuntimeOpaque = opaque {};
pub const RequestOpaque = opaque {};
pub const CheckpointOpaque = opaque {};

const INITIAL_DECODE_SLACK = 512;
const growth_step = 4096;

/// Binding knows only the prefix position. The first forward includes the prompt rows.
pub fn reserveGoal(needed: usize, current: usize, limit: usize, end: usize) usize {
    if (needed > limit) return needed;
    const bound = if (end == 0) limit else @min(limit, end);
    if (current != 0 and needed <= current) return current;
    const target = needed +| INITIAL_DECODE_SLACK;
    const stepped = if (current == 0) target else if (target <= growth_step)
        std.math.ceilPowerOfTwo(usize, @max(target, @min(current *| 2, growth_step))) catch unreachable
    else
        std.mem.alignBackward(usize, target +| (growth_step - 1), growth_step);
    return @max(needed, @min(bound, stepped));
}

// ── Shared constants ──
pub const mtp_checkpoint_depth: usize = 3;
pub const mtp_depth: usize = 7;
pub const mtp_max_rows: usize = mtp_depth + 1;
pub const verify_max: usize = @max(12, mtp_max_rows);
pub const max_batch: usize = 64;
pub const index_name = "consolidated.safetensors.index.json";

pub fn decodeTokensG17(expert_hidden: usize) c_int {
    return if (expert_hidden <= 4096) 16 else 4;
}
pub const max_group_rows: usize = max_batch;
pub const max_slots_cap: usize = 64;
pub const max_dsa_layers: usize = 33; // max_dsa (32) + 1 MTP

pub const Mode = enum { last, all, hidden, greedy, greedy_rows };

pub const LoraRuntimeInfo = struct {
    active: bool = false,
    rank: u32 = 0,
    scale: f32 = 0,
    resident_bytes: u64 = 0,
    digest: u64 = 0,
    active_blocks: u32 = 0,
    active_pairs: u32 = 0,
    w_dtype_tag: u8 = 0,
    round_tag: u8 = 0,
};

// ── Pure GDP leaf geometry & cache types (copied verbatim from `mistral5_gdp.zig` / `mistral5_gdp_trace.zig`) ──
pub const gdp_dk = 128;
pub const gdp_dv = 64;
pub const gdp_updates = 3;
pub const gdp_l2_eps: f32 = 1e-6;

pub const GdpGeometry = struct {
    heads: u32,
    q_dim: u32,
    k_dim: u32,
    output_dim: u32,
    channels: u32,
    projected: u32,
    gate_dim: u32,

    pub fn init(n_heads: u32) GdpGeometry {
        const q = n_heads * gdp_dk;
        const k = gdp_updates * q;
        const o = n_heads * gdp_dv;
        const ch = q + k + gdp_updates * o;
        return .{
            .heads = n_heads,
            .q_dim = q,
            .k_dim = k,
            .output_dim = o,
            .channels = ch,
            .projected = ch + o,
            .gate_dim = n_heads * (1 + gdp_updates),
        };
    }
};

pub const GdpCache = struct {
    state: Arr = api.none,
    hist: Arr = api.none,
    cold: bool = false,

    pub fn deinit(self: *GdpCache) void {
        if (self.state.ctx != null) api.free(self.state);
        if (self.hist.ctx != null) api.free(self.hist);
        self.* = .{};
    }
};

pub const GdpReplay = struct {
    post: Arr = api.none,
    post_hist: Arr = api.none,
    z: Arr = api.none,
    decay: Arr = api.none,
    beta: Arr = api.none,
    alog: Arr = api.none,
    bias: Arr = api.none,
    is_packed: bool = false,
    lower_bound: ?f32 = null,

    pub fn deinit(self: *GdpReplay) void {
        for ([_]Arr{ self.post, self.post_hist, self.z, self.decay, self.beta, self.alog, self.bias }) |a| api.free(a);
        self.* = .{};
    }
};

// ── Pure MTP Draft result (copied verbatim from `mistral5_mtp.zig`) ──
pub const Draft = struct {
    allocator: Allocator,
    ids: []u32,
    conf: []f32,
    logits: []f32 = &.{},

    pub fn deinit(self: *Draft) void {
        self.allocator.free(self.ids);
        self.allocator.free(self.conf);
        self.allocator.free(self.logits);
    }
};

// ── Pure billing constants (copied verbatim from `mistral5_pair1_moe.zig` & `mistral5_shortlist.zig`) ──
pub const pair1_single_int8_rows = 512;
pub const pair1_decode_tokens = 24;

pub fn pair1DecodeTokensG17(expert_hidden: usize) c_int {
    return if (expert_hidden <= 4096) 16 else 4;
}

pub const pair1_decode_splits = [_]struct { min_k: comptime_int, max_rows: comptime_int, parts: comptime_int }{
    .{ .min_k = 4096, .max_rows = 80, .parts = 4 },
    .{ .min_k = 256, .max_rows = 160, .parts = 2 },
};

pub const shortlist_buckets = 1024;

pub fn shortlistCoarseGeometry(v: u32, d: u32) bool {
    return v >= shortlist_buckets and v <= std.math.maxInt(c_int) / 32 and d > 0 and d <= 8192 and d % 128 == 0;
}

pub fn shortlistBf16Coarse() bool {
    return !@import("sushi_device").current().has(.matrix_g17);
}

// ── Pure streaming check (copied verbatim from `mistral5_load.zig`) ──
/// True when this load streams trunk routed experts from SSD rather than keeping all 512 resident.
pub fn isStreamingActive(config: *const ModelConfig) bool {
    if (cfg_mod.Config.ofPtr(config)) |c| if (c.hybridProbe()) return false;
    return config.expert_streaming and !config.expert_resident;
}

// ── Pure Vision leaf constants, config & math (copied verbatim from `mistral5_vision.zig` & `mistral5_media.zig`) ──
const vision_d = 2048;
const vision_ff = 6144;
const vision_layers = 30;
const vision_heads = 16;
const vision_hd = vision_d / vision_heads;
const vision_eps: f32 = 1e-5;
const vision_stripe = 128;

pub const vision_patch = 14;
pub const vision_merge = 2;
pub const vision_edge = 1540;
pub const vision_features = 3 * vision_patch * vision_patch;
pub const vision_image_id = 10;
pub const vision_break_id = 12;
pub const vision_end_id = 13;

pub const VisionConfig = struct {
    dim: u32,
    norm_eps: f32 = vision_eps,
    vision_encoder: Encoder,

    pub const Encoder = struct {
        hidden_size: u32,
        intermediate_size: u32,
        num_hidden_layers: u32,
        num_attention_heads: u32,
        num_channels: u32,
        patch_size: u32,
        max_image_size: u32,
        spatial_merge_size: u32,
        rope_theta: f32,
        add_pre_mm_projector_layer_norm: bool,
        mm_projector_id: enum { patch_merge },
        adapter_bias: bool,
        projector_gelu_tanh_approximate: bool,
        image_token_id: u32,
        image_break_token_id: u32,
        image_end_token_id: u32,
    };
    const supported: Encoder = .{
        .hidden_size = vision_d,
        .intermediate_size = vision_ff,
        .num_hidden_layers = vision_layers,
        .num_attention_heads = vision_heads,
        .num_channels = 3,
        .patch_size = vision_patch,
        .max_image_size = vision_edge,
        .spatial_merge_size = vision_merge,
        .rope_theta = 10000,
        .add_pre_mm_projector_layer_norm = true,
        .mm_projector_id = .patch_merge,
        .adapter_bias = false,
        .projector_gelu_tanh_approximate = true,
        .image_token_id = vision_image_id,
        .image_break_token_id = vision_break_id,
        .image_end_token_id = vision_end_id,
    };

    pub fn init(dim: u32, norm_eps: f32) !VisionConfig {
        if ((dim != 3072 and dim != 5632) or !(norm_eps > 0) or !std.math.isFinite(norm_eps)) return error.InvalidVisionConfig;
        return .{ .dim = dim, .norm_eps = norm_eps, .vision_encoder = supported };
    }

    pub fn parseParamsJson(a: Allocator, raw: []const u8) !VisionConfig {
        const parsed = try std.json.parseFromSlice(VisionConfig, a, raw, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        return parsed.value.validated();
    }

    pub fn validated(v: VisionConfig) !VisionConfig {
        if (!std.meta.eql(v.vision_encoder, supported)) return error.InvalidVisionConfig;
        return init(v.dim, v.norm_eps);
    }

    pub fn parseParamsObject(a: Allocator, obj: std.json.ObjectMap) !VisionConfig {
        const parsed = try std.json.parseFromValue(VisionConfig, a, .{ .object = obj }, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        return parsed.value.validated();
    }

    pub fn apply(self: VisionConfig, config: anytype) void {
        config.has_vision = true;
        config.image_token_id = vision_image_id;
        config.qv_depth = vision_layers;
        config.qv_hidden = vision_d;
        config.qv_heads = vision_heads;
        config.qv_head_dim = vision_hd;
        config.qv_intermediate = vision_ff;
        config.qv_patch = vision_patch;
        config.qv_temporal_patch = 1;
        config.qv_merge = vision_merge;
        config.qv_out_hidden = self.dim;
        config.qv_min_pixels = vision_patch * vision_patch * vision_merge * vision_merge;
        config.qv_max_pixels = vision_edge * vision_edge;
    }
};

pub fn visionRowsOf(h: u32, w: u32) !usize {
    if (h == 0 or w == 0 or h > vision_edge / vision_patch or w > vision_edge / vision_patch or h % vision_merge != 0 or w % vision_merge != 0) return error.InvalidImageGrid;
    return (h / vision_merge) * (w / vision_merge);
}

/// Peak live tensor payload by phase. The caller prices the input and destination separately.
pub fn visionScratchBytes(n: u64, dim: u32) u64 {
    if (n > (vision_edge / vision_patch) * (vision_edge / vision_patch)) return std.math.maxInt(u64);
    const b = n * vision_d * 2;
    const f = n * vision_ff * 4;
    const common = n * (vision_hd * 4 + vision_features * 2) + 2 * b;
    const rotate_peak = 4 * b + 2 * b + 11 * b;
    const q: u64 = @min(n, vision_stripe);
    const scores = 3 * vision_heads * q * n * 4;
    const attn = 5 * b + 6 * b + b + scores + q * vision_d * (4 + 4 + 2);
    const ffn = 5 * b + 3 * f / 2 + 5 * f;
    const adapter = 3 * b + b / 4 + (n / 4) * dim * (3 * 2 + 10 * 4);
    return common + @max(rotate_peak, attn, ffn, adapter);
}

pub const VisionRows = struct { rows: Arr, offset: usize = 0 };

pub fn spliceIndices(ids: []const u32, dst: []u32) usize {
    var count: usize = 0;
    for (ids, dst, 0..) |id, *idx, i| {
        idx.* = @intCast(if (id == vision_image_id) ids.len + count else i);
        count += @intFromBool(id == vision_image_id);
    }
    return count;
}

/// Splice a prefill chunk. Offset counts already consumed IMG rows, excluding delimiters.
/// Returns an owned array with the same shape and dtype as the text embeddings.
pub fn scatter(a: Allocator, text: Arr, ids: []const u32, image: VisionRows) !Arr {
    const shape = api.getShape(text);
    if (shape.len < 2 or shape.len > 3 or (shape.len == 3 and shape[0] != 1) or shape[shape.len - 2] != ids.len) return error.ImageSpliceMismatch;
    const dim = shape[shape.len - 1];
    const sh = api.getShape(image.rows);
    if (dim <= 0 or sh.len < 2 or sh.len > 3 or (sh.len == 3 and sh[0] != 1) or sh[sh.len - 1] != dim) return error.ImageSpliceMismatch;
    if (std.mem.indexOfScalar(u32, ids, vision_image_id) == null) return api.retain(text);
    const idx = try a.alloc(u32, ids.len);
    defer a.free(idx);
    const count = spliceIndices(ids, idx);
    const end = try std.math.add(usize, image.offset, count);
    if (sh[sh.len - 2] < 0 or end > @as(usize, @intCast(sh[sh.len - 2]))) return error.ImageSpliceMismatch;
    const scope = api.enter(api.stream());
    defer scope.end();
    var o: Ops = .{ .s = api.stream() };
    defer o.deinit();
    const flat = try o.reshape(image.rows, &.{ -1, dim });
    const slice = try o.slice(flat, 0, @intCast(image.offset), @intCast(end));
    const both = try o.concat(&.{ try o.reshape(text, &.{ -1, dim }), try o.cast(slice, api.dtype(text)) }, 0);
    const take = try o.own(try api.newData(idx.ptr, &.{@intCast(ids.len)}, .uint32));
    return o.result(try o.reshape(try o.take(both, take, 0), shape));
}

// ── Shared array slice/copy helpers (copied verbatim from `mistral5_model.zig`) ──
pub fn bytes(a: Arr) u64 {
    return if (a.ctx != null) api.size(a) * api.itemsize(a) else 0;
}

pub fn rows(x: Arr, start: usize, end: usize) !Arr {
    if (start == 0 and end == api.getShape(x)[0]) return api.retain(x);
    return api.slice(x, &.{ @intCast(start), 0 }, &.{ @intCast(end), api.getShape(x)[1] }, &.{ 1, 1 });
}

pub fn copyRows(dst: Arr, src: Arr, n: usize) !void {
    const from = try rows(src, 0, n);
    defer api.free(from);
    const to = try rows(dst, 0, n);
    defer api.free(to);
    try api.copyInto(to, from);
}

// ── Offload sidecar/restore binding metadata ──
pub const SidecarBinding = struct { cache_key: usize = 0, captured_pos: usize = 0, slot_gen: u32 = 0 };

pub const ShardInfo = struct {
    rank: u32 = 0,
    size: u32 = 1,
    full_n_heads: u32 = 16,
    local_n_heads: u32 = 16,
    q_head_lo: u32 = 0,
    q_head_hi: u32 = 16,
    full_gdp_heads: u32 = 24,
    local_gdp_heads: u32 = 24,
    gdp_head_lo: u32 = 0,
    gdp_head_hi: u32 = 24,
    full_hidden_dim: u32 = 12288,
    local_hidden_dim: u32 = 12288,
    hidden_lo: u32 = 0,
    hidden_hi: u32 = 12288,
    full_shared_hidden: u32 = 4096,
    local_shared_hidden: u32 = 4096,
    shared_lo: u32 = 0,
    shared_hi: u32 = 4096,
    full_num_experts: u32 = 512,
    local_num_experts: u32 = 512,
    expert_lo: u32 = 0,
    expert_hi: u32 = 512,
    full_top_k: u32 = 10,

    pub fn isActive(self: ShardInfo) bool {
        return self.size > 1;
    }

    pub fn isFollower(self: ShardInfo) bool {
        return self.size > 1 and self.rank > 0;
    }

    pub fn fromConfig(c: *const cfg_mod.Config, rank: u32, size: u32) !ShardInfo {
        if (size == 0 or rank >= size) return error.SushiTpGeometry;
        const full_shared = std.math.mul(u32, c.moe.num_shared_experts, c.moe.expert_hidden_dim) catch return error.SushiTpGeometry;
        if (size == 1) {
            return .{
                .rank = 0,
                .size = 1,
                .full_n_heads = c.n_heads,
                .local_n_heads = c.n_heads,
                .q_head_lo = 0,
                .q_head_hi = c.n_heads,
                .full_gdp_heads = c.gdp.n_v_heads,
                .local_gdp_heads = c.gdp.n_v_heads,
                .gdp_head_lo = 0,
                .gdp_head_hi = c.gdp.n_v_heads,
                .full_hidden_dim = c.hidden_dim,
                .local_hidden_dim = c.hidden_dim,
                .hidden_lo = 0,
                .hidden_hi = c.hidden_dim,
                .full_shared_hidden = full_shared,
                .local_shared_hidden = full_shared,
                .shared_lo = 0,
                .shared_hi = full_shared,
                .full_num_experts = c.moe.num_experts,
                .local_num_experts = c.moe.num_experts,
                .expert_lo = 0,
                .expert_hi = c.moe.num_experts,
                .full_top_k = c.moe.top_k,
            };
        }
        if (c.n_heads == 0 or c.n_heads % size != 0 or
            c.gdp.n_v_heads == 0 or c.gdp.n_qk_heads != c.gdp.n_v_heads or c.gdp.n_v_heads % size != 0 or
            (c.gdp.n_v_heads * c.gdp.v_head_dim) % (128 * size) != 0 or
            c.hidden_dim == 0 or c.hidden_dim % (128 * size) != 0 or
            c.moe.expert_hidden_dim == 0 or c.moe.expert_hidden_dim % (128 * size) != 0 or
            full_shared % (128 * size) != 0 or
            c.moe.num_experts == 0 or c.moe.num_experts % size != 0 or
            c.moe.num_experts / size < c.moe.top_k)
            return error.SushiTpGeometry;

        const local_q = c.n_heads / size;
        const local_gdp = c.gdp.n_v_heads / size;
        const local_hidden = c.hidden_dim / size;
        const local_shared = full_shared / size;
        const local_exp = c.moe.num_experts / size;
        return .{
            .rank = rank,
            .size = size,
            .full_n_heads = c.n_heads,
            .local_n_heads = local_q,
            .q_head_lo = rank * local_q,
            .q_head_hi = (rank + 1) * local_q,
            .full_gdp_heads = c.gdp.n_v_heads,
            .local_gdp_heads = local_gdp,
            .gdp_head_lo = rank * local_gdp,
            .gdp_head_hi = (rank + 1) * local_gdp,
            .full_hidden_dim = c.hidden_dim,
            .local_hidden_dim = local_hidden,
            .hidden_lo = rank * local_hidden,
            .hidden_hi = (rank + 1) * local_hidden,
            .full_shared_hidden = full_shared,
            .local_shared_hidden = local_shared,
            .shared_lo = rank * local_shared,
            .shared_hi = (rank + 1) * local_shared,
            .full_num_experts = c.moe.num_experts,
            .local_num_experts = local_exp,
            .expert_lo = rank * local_exp,
            .expert_hi = (rank + 1) * local_exp,
            .full_top_k = c.moe.top_k,
        };
    }

    pub fn fromModelConfig(mc: *const ModelConfig) !ShardInfo {
        const c = cfg_mod.Config.ofPtr(mc) orelse return error.Mistral5ConfigMissing;
        const sp = try mc.tpShardSpec();
        if (sp) |s| return fromConfig(c, s.rank, s.worldSize());
        return fromConfig(c, 0, 1);
    }

    /// Returns a per-rank local copy of `c` for trunk runtime & cache geometry.
    /// Keeps `moe.num_experts`, `moe.expert_hidden_dim`, and `moe.top_k` at their full values because
    /// the router scores all experts before filtering `[expert_lo..expert_hi)` to each rank's local slice.
    pub fn localConfig(self: ShardInfo, c: cfg_mod.Config) cfg_mod.Config {
        var out = c;
        out.n_heads = self.local_n_heads;
        out.gdp.n_qk_heads = self.local_gdp_heads;
        out.gdp.n_v_heads = self.local_gdp_heads;
        out.hidden_dim = self.local_hidden_dim;
        if (self.isFollower()) out.mtp = null;
        return out;
    }
};

pub const SnapTakeResult = struct {
    snap: tp_contract.EpochedSnapId,
    peer_gdp: ?Arr = null,
};

// ── Exhaustive Mistral-5 Codec × TpWorld Spec Profile (`TpSpecDescriptor`) ──

pub const default_group_cost_policy: tp_contract.CostPolicy = .{
    .resident = .{ .base_ms = 8.0, .row_ms = 1.8, .draft_ms = 1.5 },
    .streamed = .{ .base_ms = 30.0, .row_ms = 5.0, .draft_ms = 3.0 },
    .plain_row_drift = 0.02,
    .require_measured_plain = true,
    .guard_sparse_verify = true,
    .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
};

/// Resolves Mistral-5's routed-expert codec (`STQ PAIR1`, Lossless Ragged `MXFP4`, or Raw Dense `MXFP4`).
pub fn codecOf(config: *const ModelConfig) tp_contract.CodecKind {
    if (cfg_mod.Config.ofPtr(config)) |c| {
        if (c.pack) |pack| {
            return switch (pack.expert_format) {
                .pair1 => .stq_pair1,
                .mxfp4 => .mxfp4_ragged,
            };
        }
    }
    return switch (config.expert_layout) {
        .pair1_w12 => .stq_pair1,
        .mxfp4_w12_ragged => .mxfp4_ragged,
        else => .mxfp4_dense,
    };
}

/// True for Flash-422B (`dim = 5632`, `expert_hidden_dim = 7168`), false for Nano-95B (`dim <= 4096`).
pub fn isFlashConfig(config: *const ModelConfig) bool {
    if (cfg_mod.Config.ofPtr(config)) |c| {
        if (c.dim > 4096 or c.moe.expert_hidden_dim > 4096) return true;
        if (c.dim > 0 or c.moe.expert_hidden_dim > 0) return false;
    }
    return config.hidden_size > 4096;
}

/// Fused MoE AllReduce wire geometry packing `[shared(dim) || latent(moe.latent_dim)]` in BF16:
/// Flash-422B = `(5632 + 1536) * 2 = 14,336 B` (`34` rows in `480 KiB`);
/// Nano-95B = `(3072 + 768) * 2 = 7,680 B` (`64` rows in `480 KiB`).
pub fn wireGeometry(config: *const ModelConfig) tp_contract.WireGeometry {
    if (cfg_mod.Config.ofPtr(config)) |c| {
        if (c.dim > 0 and c.moe.latent_dim > 0) {
            return tp_contract.WireGeometry.bf16Row(c.dim + c.moe.latent_dim);
        }
    }
    return tp_contract.WireGeometry.bf16Row(if (isFlashConfig(config)) 7168 else 3840);
}

/// Exhaustive solo latency priors over `(Nano/Flash) × CodecKind × (G17/SIMD) × TpWorld`.
/// Drafter & LM head are `.rank0_local`, so `draft_ms` stays invariant while `plain_ms` / `step_ms` scale with TP.
pub fn soloCostPriorsForWorld(
    is_flash: bool,
    codec: tp_contract.CodecKind,
    has_g17: bool,
    tp_world: tp_contract.TpWorld,
) tp_contract.SoloCostPriors {
    if (!has_g17) {
        if (!is_flash) {
            return switch (tp_world) {
                .tp1 => .{ .plain_ms = 16.0, .step_ms = 3.0, .draft_ms = 3.5 },
                .tp2 => .{ .plain_ms = 10.0, .step_ms = 1.8, .draft_ms = 3.5 },
                .tp4, .tp8 => .{ .plain_ms = 7.2, .step_ms = 1.1, .draft_ms = 3.5 },
            };
        }
        return switch (tp_world) {
            .tp1 => .{ .plain_ms = 42.0, .step_ms = 7.5, .draft_ms = 4.5 },
            .tp2 => .{ .plain_ms = 25.0, .step_ms = 4.2, .draft_ms = 4.5 },
            .tp4, .tp8 => .{ .plain_ms = 17.0, .step_ms = 2.5, .draft_ms = 4.5 },
        };
    }

    if (!is_flash) {
        return switch (codec) {
            .stq_pair1 => switch (tp_world) {
                .tp1 => .{ .plain_ms = 7.2, .step_ms = 0.65, .draft_ms = 0.8 },
                .tp2 => .{ .plain_ms = 4.6, .step_ms = 0.40, .draft_ms = 0.8 },
                .tp4, .tp8 => .{ .plain_ms = 3.4, .step_ms = 0.28, .draft_ms = 0.8 },
            },
            .mxfp4_dense, .mxfp4_ragged, .stq_trellis, .fast6_fast8, .bf16_fp8 => switch (tp_world) {
                .tp1 => .{ .plain_ms = 7.8, .step_ms = 0.7, .draft_ms = 0.8 },
                .tp2 => .{ .plain_ms = 4.9, .step_ms = 0.45, .draft_ms = 0.8 },
                .tp4, .tp8 => .{ .plain_ms = 3.6, .step_ms = 0.30, .draft_ms = 0.8 },
            },
        };
    }

    return switch (codec) {
        .stq_pair1 => switch (tp_world) {
            .tp1 => .{ .plain_ms = 17.5, .step_ms = 1.9, .draft_ms = 1.0 },
            .tp2 => .{ .plain_ms = 11.2, .step_ms = 1.15, .draft_ms = 1.0 },
            .tp4, .tp8 => .{ .plain_ms = 8.2, .step_ms = 0.75, .draft_ms = 1.0 },
        },
        .mxfp4_ragged => switch (tp_world) {
            .tp1 => .{ .plain_ms = 21.0, .step_ms = 2.3, .draft_ms = 1.0 },
            .tp2 => .{ .plain_ms = 13.2, .step_ms = 1.4, .draft_ms = 1.0 },
            .tp4, .tp8 => .{ .plain_ms = 9.6, .step_ms = 0.9, .draft_ms = 1.0 },
        },
        .mxfp4_dense, .stq_trellis, .fast6_fast8, .bf16_fp8 => switch (tp_world) {
            .tp1 => .{ .plain_ms = 20.5, .step_ms = 2.2, .draft_ms = 1.0 },
            .tp2 => .{ .plain_ms = 13.0, .step_ms = 1.35, .draft_ms = 1.0 },
            .tp4, .tp8 => .{ .plain_ms = 9.4, .step_ms = 0.85, .draft_ms = 1.0 },
        },
    };
}

/// Exhaustive Mistral-5 `TpSpecDescriptor` over Nano/Flash, all 3 routed codecs
/// (`STQ PAIR1`, Raw `MXFP4` dense, Lossless Ragged `MXFP4`), G17/SIMD, and `TpWorld`.
pub fn specProfileForDevice(
    config: *const ModelConfig,
    tp_world: tp_contract.TpWorld,
    has_g17: bool,
) tp_contract.TpSpecDescriptor {
    const codec = codecOf(config);
    const is_flash = isFlashConfig(config);
    const rdma_max_rows: usize = if (tp_world.isDistributed()) wireGeometry(config).rdmaZeroCreditMaxRows() else 0;
    const solo = soloCostPriorsForWorld(is_flash, codec, has_g17, tp_world);

    const policy: tp_contract.CostPolicy = if (!has_g17) blk: {
        var p = default_group_cost_policy;
        p.resident.rdma_zero_credit_max_rows = rdma_max_rows;
        if (tp_world.isDistributed()) {
            p.resident.base_ms = @floatCast(solo.plain_ms * 0.85);
            p.resident.row_ms = @floatCast(solo.step_ms);
            p.resident.plain_row_drift = 0.08;
        }
        break :blk p;
    } else blk: {
        const cliff_1: usize = switch (codec) {
            .stq_pair1 => if (is_flash) 4 else 16,
            .mxfp4_dense => 15,
            .mxfp4_ragged => 24,
            .stq_trellis, .fast6_fast8, .bf16_fp8 => 16,
        };
        const cliff_2: usize = 32;
        const base_row: struct { base_ms: f64, row_ms: f64 } = if (!is_flash) switch (codec) {
            .stq_pair1 => switch (tp_world) {
                .tp1 => .{ .base_ms = 7.2, .row_ms = 0.90 },
                .tp2 => .{ .base_ms = 4.6, .row_ms = 0.55 },
                .tp4, .tp8 => .{ .base_ms = 3.4, .row_ms = 0.35 },
            },
            .mxfp4_dense => switch (tp_world) {
                .tp1 => .{ .base_ms = 7.8, .row_ms = 1.00 },
                .tp2 => .{ .base_ms = 4.9, .row_ms = 0.60 },
                .tp4, .tp8 => .{ .base_ms = 3.6, .row_ms = 0.40 },
            },
            .mxfp4_ragged, .stq_trellis, .fast6_fast8, .bf16_fp8 => switch (tp_world) {
                .tp1 => .{ .base_ms = 7.8, .row_ms = 1.05 },
                .tp2 => .{ .base_ms = 4.9, .row_ms = 0.65 },
                .tp4, .tp8 => .{ .base_ms = 3.6, .row_ms = 0.42 },
            },
        } else switch (codec) {
            .stq_pair1 => switch (tp_world) {
                .tp1 => .{ .base_ms = 15.0, .row_ms = 3.50 },
                .tp2 => .{ .base_ms = 10.5, .row_ms = 1.90 },
                .tp4, .tp8 => .{ .base_ms = 7.8, .row_ms = 1.10 },
            },
            .mxfp4_dense => switch (tp_world) {
                .tp1 => .{ .base_ms = 18.5, .row_ms = 3.80 },
                .tp2 => .{ .base_ms = 12.2, .row_ms = 2.10 },
                .tp4, .tp8 => .{ .base_ms = 8.8, .row_ms = 1.25 },
            },
            .mxfp4_ragged, .stq_trellis, .fast6_fast8, .bf16_fp8 => switch (tp_world) {
                .tp1 => .{ .base_ms = 19.0, .row_ms = 3.90 },
                .tp2 => .{ .base_ms = 12.5, .row_ms = 2.20 },
                .tp4, .tp8 => .{ .base_ms = 9.0, .row_ms = 1.30 },
            },
        };
        break :blk .{
            .resident = .{
                .base_ms = base_row.base_ms,
                .row_ms = base_row.row_ms,
                .draft_ms = 1.5,
                .cliff_rows = cliff_1,
                .cliff_rows_2 = cliff_2,
                .rdma_zero_credit_max_rows = rdma_max_rows,
                .plain_row_drift = if (tp_world.isDistributed()) 0.08 else null,
                .outlier_cap_mult = 1.5,
            },
            .streamed = default_group_cost_policy.streamed,
            .plain_row_drift = default_group_cost_policy.plain_row_drift,
            .require_measured_plain = true,
            .guard_sparse_verify = true,
            .stale_plain_rounds = 16,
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

pub fn specProfile(config: *const ModelConfig, tp_world: tp_contract.TpWorld) tp_contract.TpSpecDescriptor {
    return specProfileForDevice(config, tp_world, @import("sushi_device").current().has(.matrix_g17));
}

// ── Core hooks exported by `mistral5_forward.o` for `mistral5_state.zig` (`State` & `Request`) ──
pub const CoreHookSigs = struct {
    pub const modelDeinit = fn (*ModelOpaque) void;
    pub const modelServedWarmBegin = fn (*ModelOpaque) void;
    pub const modelServedWarmEnd = fn (*ModelOpaque) void;
    pub const modelMtpEnabled = fn (*const ModelOpaque) bool;
    pub const offloadAllocSlot = fn (*OffloadRuntimeOpaque) anyerror!u8;
    pub const offloadFreeSlot = fn (*OffloadRuntimeOpaque, u8) void;
    pub const offloadClearRows = fn (*OffloadRuntimeOpaque, u8, u8, usize, usize) anyerror!void;
    pub const offloadTruncateSlot = fn (*OffloadRuntimeOpaque, u8, usize, usize) anyerror!void;
};

pub inline fn callCore(comptime name: []const u8, args: std.meta.ArgsTuple(@field(CoreHookSigs, name))) @typeInfo(@field(CoreHookSigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_mistral5_forward_" ++ name, @field(CoreHookSigs, name), args);
}

/// Upper hooks exported by `mistral5.o` (`arch.zig`) and invoked by `mistral5_forward.o`.
pub const UpperHookSigs = struct {
    pub const unpinKvp = fn (?*anyopaque, u64) void;
    pub const tpLeadForward = fn (*const ModelOpaque, *RequestOpaque, bool, usize, []const u32, ?VisionRows) anyerror!void;
    pub const tpLeadForwardGroups = fn (*const ModelOpaque, *const anyopaque, usize) anyerror!void;
};

pub inline fn callUpper(comptime name: []const u8, args: std.meta.ArgsTuple(@field(UpperHookSigs, name))) @typeInfo(@field(UpperHookSigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_mistral5_upper_" ++ name, @field(UpperHookSigs, name), args);
}
