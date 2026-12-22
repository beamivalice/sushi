//! Tier 1 attention leaf for Flash-Next (`qwen4_exp`): gated full attention, QKV/stacked/INT8-shared
//! projections, QSA dispatch, and joined decode/verify attention & GDN row projections.

const std = @import("std");
const testing = std.testing;
const sushi_trellis = @import("sushi_trellis");
const mlx = @import("../tensor.zig");
const api = @import("../tensor/api.zig");
const attn_kernels = @import("../attn_kernels.zig");
const kv_cache = @import("../kv_cache.zig");
const trunk_mod = @import("../trunk.zig");
const linear_mod = @import("../linear.zig");
const trunk_stq = @import("../trunk_stq.zig");
const affine_int8 = @import("../affine_int8_nax.zig");
const fp8_int8 = @import("../fp8_int8_nax.zig");
const nax_gate = @import("../nax_gate.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_attn_kernels = @import("qwen4_attn_kernels.zig");
const qwen4_gdn = @import("qwen4_gdn.zig");
const qwen4_qsa = @import("qwen4_qsa.zig");
const qwen4_qsa_attn = @import("qwen4_qsa_attn.zig");
const qwen4_qsa_gather = @import("qwen4_qsa_gather.zig");
const qwen4_state = @import("qwen4_state.zig");

const Trunk = trunk_mod.Trunk;
const Linear = linear_mod.Linear;
const PreQuantPlan = linear_mod.PreQuantPlan;
const PreQuantActivation = linear_mod.PreQuantActivation;
const DenseKVView = trunk_mod.DenseKVView;
const FUSED256_MIN_Q_LEN = trunk_mod.FUSED256_MIN_Q_LEN;
const ForwardCtx = trunk_mod.ForwardCtx;
const FullAttnWeights = trunk_mod.FullAttnWeights;
const KVCache = trunk_mod.KVCache;
const LinearAttnWeights = trunk_mod.LinearAttnWeights;
const MAX_BATCH_ROWS = trunk_mod.MAX_BATCH_ROWS;
const ProfClock = trunk_mod.ProfClock;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const VerifyProjectionKind = trunk_mod.VerifyProjectionKind;
const bf16Scalar = trunk_mod.bf16Scalar;
const constTableAs = trunk_mod.constTableAs;
const decodeRowsProjection = trunk_mod.decodeRowsProjection;
const diagEnvOnCached = trunk_mod.diagEnvOnCached;
const fusedSdpaPrefill = trunk_mod.fusedSdpaPrefill;
const log = trunk_mod.log;
const standinRef = trunk_mod.standinRef;
const verifyJoinedProjection = trunk_mod.verifyJoinedProjection;

const Qwen4AttnProf = qwen4_common.Qwen4AttnProf;
const Qwen4Trace = qwen4_common.Qwen4Trace;
const qkAngleFor = qwen4_common.qkAngleFor;
const qwen4Standin = qwen4_common.qwen4Standin;
const yarnScaleQK = qwen4_common.yarnScaleQK;

const attnGatePreQuant = qwen4_attn_kernels.attnGatePreQuant;
const fusedQkNormRope = qwen4_attn_kernels.fusedQkNormRope;
const fusedQkNormRope256 = qwen4_attn_kernels.fusedQkNormRope256;
const sdpaForceFused = qwen4_attn_kernels.sdpaForceFused;
const splitCausalSdpa = qwen4_attn_kernels.splitCausalSdpa;
const splitMaskedSdpa256 = qwen4_attn_kernels.splitMaskedSdpa256;

const fusedSdpa256Masked = qwen4_qsa_gather.fusedSdpa256Masked;
const gatherQsa256 = qwen4_qsa_gather.gatherQsa256;
const gatherQsa256Packed = qwen4_qsa_gather.gatherQsa256Packed;
const noteQsaArmForSlots = qwen4_qsa_attn.noteQsaArmForSlots;
const qsaAlignedSparseAttnWith = qwen4_qsa_attn.qsaAlignedSparseAttnWith;
const qsaDecodeGatherAttn = qwen4_qsa_attn.qsaDecodeGatherAttn;
const qsaMaskFromBlocks = qwen4_qsa_attn.qsaMaskFromBlocks;
const qsaPackedGatherServes = qwen4_qsa_attn.qsaPackedGatherServes;
const qsaSparseAttnServes = qwen4_qsa_attn.qsaSparseAttnServes;
const qsaVerifyGatherAttn = qwen4_qsa_attn.qsaVerifyGatherAttn;

pub const AttnVerifyInputs = struct {
    q: mlx.mlx_array = .{},
    k: mlx.mlx_array = .{},
    v: mlx.mlx_array = .{},

    pub fn deinit(self: *AttnVerifyInputs) void {
        inline for (.{ "q", "k", "v" }) |name| {
            if (@field(self, name).ctx != null) _ = mlx.mlx_array_free(@field(self, name));
        }
    }

    pub fn slice(self: *const AttnVerifyInputs, s: mlx.mlx_stream, start: c_int, width: c_int) !AttnVerifyInputs {
        var result: AttnVerifyInputs = .{};
        errdefer result.deinit();
        inline for (.{ "q", "k", "v" }) |name| {
            const value = @field(self, name);
            try mlx.check(mlx.mlx_slice(&@field(result, name), value, &.{ 0, start, 0 }, 3, &.{ 1, start + width, mlx.getShape(value)[2] }, 3, &.{ 1, 1, 1 }, 3, s));
        }
        return result;
    }
};

/// Per-row `[B * rd]` f32 `[cos|sin] * mscale` table matching `trunk_kernels.ropeAngleRows`
/// for single-token batched decode/MTP (`batch_rope_offsets` of length `batch`).
fn ropeAngleBatch(
    s: mlx.mlx_stream,
    rd: c_int,
    base: mlx.mlx_optional_float,
    freqs: mlx.mlx_array,
    offsets: mlx.mlx_array,
    batch: c_int,
    allocator: std.mem.Allocator,
    mscale: f32,
) !mlx.mlx_array {
    const n: usize = @intCast(rd);
    const b: usize = @intCast(batch);
    const buf = try allocator.alloc(f32, n * b);
    defer allocator.free(buf);
    for (buf, 0..) |*v, i| v.* = if ((i % n) < n / 2) 1.0 else 0.0;
    const shape = [_]c_int{ batch, 1, 1, rd };
    const probe = try mlx.newData(buf.ptr, &shape, .float32);
    defer _ = mlx.mlx_array_free(probe);
    var rotated = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rotated);
    try mlx.check(mlx.mlx_fast_rope_dynamic(&rotated, probe, rd, false, base, 1.0, offsets, freqs, s));
    if (mscale == 1.0) {
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        const flat_shape = [_]c_int{batch * rd};
        try mlx.check(mlx.mlx_reshape(&flat, rotated, &flat_shape, 1, s));
        return flat;
    }
    var scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    const ms = try mlx.newFloat(mscale);
    defer _ = mlx.mlx_array_free(ms);
    try mlx.check(mlx.mlx_multiply(&scaled, rotated, ms, s));
    var flat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(flat);
    const flat_shape = [_]c_int{batch * rd};
    try mlx.check(mlx.mlx_reshape(&flat, scaled, &flat_shape, 1, s));
    return flat;
}

/// q, k and v of `x` from the stacked trellis bank, or null when the layer has none or `x` is wider than a stacked launch.
pub fn stackedAttnProjections(self: *Trunk, x: mlx.mlx_array, fa: *const FullAttnWeights) !?AttnVerifyInputs {
    const stack = fa.qkv_stack orelse return null;
    var outs: [3]mlx.mlx_array = undefined;
    if (!try trunk_stq.sharedProject(self.s, x, stack, self.config.trunk_quant orelse return error.TrunkQuantMissing, &outs, self.wideRows())) return null;
    return .{ .q = outs[0], .k = outs[1], .v = outs[2] };
}

pub var attn_input_prequant_calls: u64 = 0;

/// Shared `PreQuantPlan` covering every input consumer of a full-attention layer (`q`, `k`, `v`,
/// and `idx_qk` when QSA is active), or `.none` when any consumer requires a BF16 input.
pub fn attnInputPreQuantPlan(self: *const Trunk, fa: *const FullAttnWeights, batch: c_int, seq_len: c_int, dt: mlx.mlx_dtype) PreQuantPlan {
    if (trunk_mod.shared().linear_tap != null or batch <= 0 or seq_len <= 0) return .none;
    if (qwen4_state.ofConst(self).active_lora) |l| if (l.hasAttnIn()) return .none;
    const rows: usize = @as(usize, @intCast(batch)) * @as(usize, @intCast(seq_len));
    const hidden: c_int = @intCast(self.config.hidden_size);
    const lctx = self.linearCtx();
    const want_qsa = fa.idx_qk_w.ctx != null and !qwen4Standin().attn_qsa;
    if (want_qsa) {
        return Linear.sharedPreQuantPlan(lctx, &.{ &fa.q, &fa.k, &fa.v, &fa.idx_qk }, rows, hidden, dt);
    }
    return Linear.sharedPreQuantPlan(lctx, &.{ &fa.q, &fa.k, &fa.v }, rows, hidden, dt);
}

/// Full-attention layer consuming a pre-quantized INT8 activation (`hc_prefill.mix -> int8`).
/// Consumes and releases `*qa` immediately after projecting Q/K/V (and `idx_qk` when QSA is active)
/// so the quantized input buffer never overlaps with QSA, SDPA, or `fa.o`.
pub fn qwen4AttnPreQuant(
    self: *Trunk,
    ctx: *ForwardCtx,
    qa: *?PreQuantActivation,
    fa: *const FullAttnWeights,
    entry: *SSMCacheEntry,
    layer: u32,
    cache_len: c_int,
    pos_base: c_int,
    batch: c_int,
    seq_len: c_int,
    is_prefill: bool,
) !mlx.mlx_array {
    defer {
        if (qwen4_state.ctxOf(ctx).qsa_mask.ctx != null) _ = mlx.mlx_array_free(qwen4_state.ctxOf(ctx).qsa_mask);
        qwen4_state.ctxOf(ctx).qsa_mask = .{ .ctx = null };
        if (qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null) _ = mlx.mlx_array_free(qwen4_state.ctxOf(ctx).qsa_blocks);
        qwen4_state.ctxOf(ctx).qsa_blocks = .{ .ctx = null };
        if (ctx.batch_slots) |slots| {
            for (slots) |sc| {
                if (qwen4_state.ctxOf(sc).qsa_mask.ctx != null) _ = mlx.mlx_array_free(qwen4_state.ctxOf(sc).qsa_mask);
                qwen4_state.ctxOf(sc).qsa_mask = .{ .ctx = null };
                if (qwen4_state.ctxOf(sc).qsa_blocks.ctx != null) _ = mlx.mlx_array_free(qwen4_state.ctxOf(sc).qsa_blocks);
                qwen4_state.ctxOf(sc).qsa_blocks = .{ .ctx = null };
            }
        }
    }
    const qa_val = qa.* orelse return error.PreQuantApplyFailed;
    const xq_arr = switch (qa_val) {
        .affine => |a| a.xq,
        .fp8 => |f| f.xq,
    };
    const prof = Qwen4AttnProf.begin(xq_arr, seq_len);
    defer Qwen4AttnProf.active = false;
    errdefer Qwen4AttnProf.reset();

    const x_shape = [_]c_int{ batch, seq_len, @intCast(self.config.hidden_size) };
    const lctx = self.linearCtx();
    const want_qsa = fa.idx_qk_w.ctx != null and !qwen4Standin().attn_qsa;
    var proj = AttnVerifyInputs{};
    errdefer proj.deinit();
    var idx_qk_proj: ?mlx.mlx_array = null;
    errdefer if (idx_qk_proj) |a| {
        _ = mlx.mlx_array_free(a);
    };
    if (want_qsa) {
        var qkvi: [4]mlx.mlx_array = .{ .{}, .{}, .{}, .{} };
        if (!(try Linear.applySharedPreQuant(lctx, qa_val, &x_shape, &.{ &fa.q, &fa.k, &fa.v, &fa.idx_qk }, &qkvi))) {
            return error.PreQuantApplyFailed;
        }
        proj = .{ .q = qkvi[0], .k = qkvi[1], .v = qkvi[2] };
        idx_qk_proj = qkvi[3];
    } else {
        var qkv: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
        if (!(try Linear.applySharedPreQuant(lctx, qa_val, &x_shape, &.{ &fa.q, &fa.k, &fa.v }, &qkv))) {
            return error.PreQuantApplyFailed;
        }
        proj = .{ .q = qkv[0], .k = qkv[1], .v = qkv[2] };
    }
    qa_val.deinit();
    qa.* = null;
    attn_input_prequant_calls +%= 1;

    // Transfer ownership of `proj` and `idx_qk_proj` into `gatedFullAttnImpl` so they release before SDPA.
    const owned_proj = proj;
    proj = .{};
    const owned_idx = idx_qk_proj;
    idx_qk_proj = null;
    const out = try gatedFullAttnImpl(self, ctx, .{}, fa, entry, layer, cache_len, pos_base, batch, seq_len, is_prefill, &owned_proj, true, owned_idx, false, prof);
    if (prof) Qwen4AttnProf.lap(out, .tail);
    return out;
}

/// Full-attention layer with the QSA mask threaded through
/// `qwen4AttnProjected` (q-gate, QK norm, partial RoPE, KV cache all shared).
pub fn qwen4AttnWith(self: *Trunk, ctx: *ForwardCtx, x: mlx.mlx_array, fa: *const FullAttnWeights, entry: *SSMCacheEntry, layer: u32, cache_len: c_int, pos_base: c_int, batch: c_int, seq_len: c_int, is_prefill: bool) !mlx.mlx_array {
    return qwen4AttnProjected(self, ctx, x, fa, entry, layer, cache_len, pos_base, batch, seq_len, is_prefill, null, false);
}

pub fn qwen4AttnProjected(self: *Trunk, ctx: *ForwardCtx, x: mlx.mlx_array, fa: *const FullAttnWeights, entry: *SSMCacheEntry, layer: u32, cache_len: c_int, pos_base: c_int, batch: c_int, seq_len: c_int, is_prefill: bool, projected: ?*const AttnVerifyInputs, skip_output: bool) !mlx.mlx_array {
    // Registered above the fallible builders: `qsaMask` can throw with `qwen4_state.ctxOf(ctx).qsa_blocks` already written.
    defer {
        if (qwen4_state.ctxOf(ctx).qsa_mask.ctx != null) _ = mlx.mlx_array_free(qwen4_state.ctxOf(ctx).qsa_mask);
        qwen4_state.ctxOf(ctx).qsa_mask = .{ .ctx = null };
        if (qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null) _ = mlx.mlx_array_free(qwen4_state.ctxOf(ctx).qsa_blocks);
        qwen4_state.ctxOf(ctx).qsa_blocks = .{ .ctx = null };
        if (ctx.batch_slots) |slots| {
            for (slots) |sc| {
                if (qwen4_state.ctxOf(sc).qsa_mask.ctx != null) _ = mlx.mlx_array_free(qwen4_state.ctxOf(sc).qsa_mask);
                qwen4_state.ctxOf(sc).qsa_mask = .{ .ctx = null };
                if (qwen4_state.ctxOf(sc).qsa_blocks.ctx != null) _ = mlx.mlx_array_free(qwen4_state.ctxOf(sc).qsa_blocks);
                qwen4_state.ctxOf(sc).qsa_blocks = .{ .ctx = null };
            }
        }
    }
    const prof = Qwen4AttnProf.begin(x, seq_len);
    defer Qwen4AttnProf.active = false;
    errdefer Qwen4AttnProf.reset();
    const out = try gatedFullAttnImpl(self, ctx, x, fa, entry, layer, cache_len, pos_base, batch, seq_len, is_prefill, projected, false, null, skip_output, prof);
    if (prof) Qwen4AttnProf.lap(out, .tail);
    return out;
}

fn gatedFullAttnImpl(
    self: *Trunk,
    ctx: *ForwardCtx,
    x: mlx.mlx_array,
    fa: *const FullAttnWeights,
    entry: *SSMCacheEntry,
    layer: u32,
    cache_len: c_int,
    pos_base: c_int,
    batch: c_int,
    seq_len: c_int,
    is_prefill: bool,
    projected: ?*const AttnVerifyInputs,
    owns_projected: bool,
    pre_idx_qk: ?mlx.mlx_array,
    skip_output: bool,
    attn_prof: bool,
) !mlx.mlx_array {
    var idx_qk_proj: ?mlx.mlx_array = pre_idx_qk;
    defer if (idx_qk_proj) |a| {
        _ = mlx.mlx_array_free(a);
    };
    // Transferred QKV need an owner even if pipeline discovery or offload fails.
    var awaiting_handoff = owns_projected;
    errdefer if (awaiting_handoff) {
        var owned = projected.?.*;
        owned.deinit();
    };
    // Solo warm must make the multi-slot pipeline before Cooler seals.
    try qwen4_qsa.warmScatter(self.s);
    const offset = pos_base + cache_len;
    const cache = ctx.cache;
    const cfg = &self.config;
    const h_count: c_int = @intCast(cfg.num_attention_heads);
    const kv_h: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.query_pre_attn_scalar)));
    const rope_dims: c_int = @intFromFloat(@as(f32, @floatFromInt(cfg.head_dim)) * cfg.partial_rotary_factor);
    const flat_shape = [_]c_int{ batch, seq_len, h_count * hd };

    const want_qsa = fa.idx_qk_w.ctx != null and !qwen4Standin().attn_qsa;
    const offload_rt: ?*OffloadRt = if (want_qsa and hd == 256)
        qwen4_state.ofConst(self).kv_offload
    else
        null;
    const offload_on = offload_rt != null;

    // Bind offload slot(s) up front when SSD KV offload is active.
    var single_bind: ?OffloadBind = null;
    var batch_binds: [MAX_BATCH_ROWS]OffloadBind = @splat(.{});
    var batch_binds_valid = false;
    if (offload_rt) |rt| {
        const seq_u: usize = @intCast(@max(seq_len, 0));
        if (ctx.batch_slots) |slots| {
            var all_ok = slots.len <= MAX_BATCH_ROWS and batchNeedsOffload(cfg, slots, layer, seq_u);
            if (all_ok) {
                for (slots, 0..) |sc, i| {
                    const se = qwen4_qsa.qsaSlotEntry(sc, layer);
                    batch_binds[i] = (try qwen4OffloadBindSlot(self, rt, sc.cache, se, layer)) orelse {
                        all_ok = false;
                        break;
                    };
                }
                if (all_ok and !api.core_mod.dryOn()) {
                    for (slots, 0..) |sc, i| {
                        try qwen4OffloadMigrateDenseToSlab(self.s, rt, batch_binds[i], sc.cache, layer);
                    }
                }
            }
            batch_binds_valid = all_ok;
        } else if (needsOffloadAt(cfg, entry, layer, @intCast(@max(cache_len, 0)), seq_u)) {
            single_bind = try qwen4OffloadBindSlot(self, rt, cache, entry, layer);
            if (single_bind) |bind| {
                if (!api.core_mod.dryOn()) {
                    try qwen4OffloadMigrateDenseToSlab(self.s, rt, bind, cache, layer);
                }
            }
        }
    }
    const offload_layer_active = offload_on and (single_bind != null or batch_binds_valid);

    // When SSD KV offload overlaps `scheduleResolve` behind QKV (`seq_len <= 16` Split-CB), run
    // `qsaMask` BEFORE `stackedAttnProjections` and disable `share_idx_qk`. Wide prefill (`seq_len > 16`)
    // never overlaps `scheduleResolve` behind QKV, so keep NAX shared pre-quantization (`share_idx_qk`).
    const total_rows: usize = if (batch > 0 and seq_len > 0) @as(usize, @intCast(batch)) * @as(usize, @intCast(seq_len)) else 0;
    const wide_rows = total_rows >= @min(affine_int8.MIN_M, @min(fp8_int8.shared().block_min_m, fp8_int8.shared().mxfp8_min_m));
    const allow_offload_share_qk = !offload_layer_active or (single_bind != null and ctx.batch_slots == null and seq_len > 16);
    const fp8_share_plan: PreQuantPlan = if (allow_offload_share_qk and idx_qk_proj == null and want_qsa and projected == null and wide_rows and x.ctx != null and trunk_mod.shared().linear_tap == null) blk_fp: {
        const p = Linear.sharedPreQuantPlan(self.linearCtx(), &.{ &fa.q, &fa.k, &fa.v, &fa.idx_qk }, total_rows, @intCast(cfg.hidden_size), mlx.mlx_array_dtype(x));
        break :blk_fp if (p == .fp8_block_g128 or p == .mxfp8_g32) p else .none;
    } else .none;
    var share_idx_qk = allow_offload_share_qk and (idx_qk_proj != null or (want_qsa and projected == null and wide_rows and
        nax_gate.verifyQmmNaxAvailable() and
        ((total_rows >= affine_int8.MIN_M and affine_int8.enabled() and fa.idx_qk == .affine and (fa.q == .affine or fa.k == .affine or fa.v == .affine)) or
            fp8_share_plan != .none)));

    var offload_prep_single: ?OffloadRt.Prepared = null;
    var offload_resolved: ?OffloadRt.Resolved = null;
    defer if (offload_resolved) |*rw| rw.deinit();
    var offload_tile_union: ?qwen4_qsa_gather.QsaTileUnionResult = null;
    defer if (offload_tile_union) |*tu| tu.deinit();
    var offload_batch_preps: [MAX_BATCH_ROWS]OffloadRt.Prepared = undefined;
    var offload_batch_sparse_idx: [MAX_BATCH_ROWS]i16 = @splat(-1);
    var direct_lut_deferred_qsa = offload_layer_active and share_idx_qk;

    if (offload_layer_active) {
        const rt = offload_rt.?;
        if (single_bind != null and ctx.batch_slots == null and rt.isDirectLutActive() and
            projected == null and !wide_rows and batch == 1 and seq_len == 1 and
            want_qsa and fa.qkv_idx != .absent and fa.idx_qk_rows > 0 and
            trunk_mod.shared().linear_tap == null and idx_qk_proj == null)
        {
            const bind = single_bind.?;
            const pos0: usize = @intCast(@max(cache_len, 0));
            offload_prep_single = try rt.prepareTailBlocks(bind.req_slot, bind.layer_ord, pos0, 1, self.s);
            if (rt.isDirectLutActive()) {
                direct_lut_deferred_qsa = true;
            }
        }
        if (!direct_lut_deferred_qsa) {
            if (idx_qk_proj) |qk_pre| {
                qwen4_state.ctxOf(ctx).qsa_mask = try qwen4_qsa.qsaMaskWithQk(self, ctx, qk_pre, fa, entry, layer, cache_len, pos_base, batch, seq_len);
                _ = mlx.mlx_array_free(qk_pre);
                idx_qk_proj = null;
            } else {
                qwen4_state.ctxOf(ctx).qsa_mask = try qwen4_qsa.qsaMask(self, ctx, x, fa, entry, layer, cache_len, pos_base, batch, seq_len);
            }
            if (attn_prof) Qwen4AttnProf.lap(if (qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null) qwen4_state.ctxOf(ctx).qsa_blocks else qwen4_state.ctxOf(ctx).qsa_mask, .indexer);

            // Kick off async CPU resolution NOW (before QKV + RoPE) whenever `seq_len <= 16` so
            // `prepareTailBlocks` pins the active tail slab(s) and `scheduleResolve` commits `ev_gpu_step`
            // immediately after `ExactIndexer`, hiding CPU wake + `pread-W16` behind QKV + RoPE + appendKvSlab.
            const ratio: c_int = @intCast(cfg.indexer_compress_ratio);
            if (ctx.batch_slots) |slots| {
                if (batch_binds_valid) {
                    var reqs: [OffloadRt.joined_reqs_max]OffloadRt.Req = undefined;
                    var n_reqs: usize = 0;
                    for (slots, 0..) |sc, i| {
                        const bind = batch_binds[i];
                        const st = rt.layerState(bind.req_slot, bind.layer_ord);
                        const pos0_i = if (api.core_mod.dryOn()) sc.cache.seqLen(layer) else st.pos;
                        try ensureSlabBlocks(self, sc, st.dense_retired, pos0_i, seq_len);
                        if (seq_len > 16) continue;
                        offload_batch_preps[i] = try rt.prepareTailBlocks(bind.req_slot, bind.layer_ord, pos0_i, @intCast(seq_len), self.s);
                        if (qwen4_state.ctxOf(sc).qsa_blocks.ctx != null) {
                            if (n_reqs >= OffloadRt.joined_reqs_max) return error.OffloadJoinedBatchFull;
                            const bsh = mlx.getShape(qwen4_state.ctxOf(sc).qsa_blocks);
                            offload_batch_sparse_idx[i] = @intCast(n_reqs);
                            reqs[n_reqs] = .{
                                .req_slot = bind.req_slot,
                                .layer_ord = bind.layer_ord,
                                .kind = .rows,
                                .rows = @intCast(bsh[1]),
                                .cols = @intCast(bsh[2]),
                                .logical_kL = @intCast(pos0_i + @as(usize, @intCast(seq_len))),
                                .blocks_arr = qwen4_state.ctxOf(sc).qsa_blocks,
                            };
                            n_reqs += 1;
                        }
                    }
                    if (n_reqs > 0 and !rt.isDirectLutActive()) {
                        offload_resolved = try rt.scheduleResolve(reqs[0..n_reqs]);
                    }
                }
            } else if (single_bind) |bind| {
                const pos0: usize = @intCast(@max(cache_len, 0));
                const new_kL: u32 = @intCast(pos0 + @as(usize, @intCast(seq_len)));
                try ensureSlabBlocks(self, ctx, rt.layerState(bind.req_slot, bind.layer_ord).dense_retired, pos0, seq_len);
                const single_fits_window = seq_len <= 16 and
                    (qwen4_state.ctxOf(ctx).qsa_blocks.ctx == null or
                        rt.isDirectLutActive() or
                        @as(usize, @intCast(seq_len)) * @as(usize, @intCast(mlx.getShape(qwen4_state.ctxOf(ctx).qsa_blocks)[2])) <= rt.entries_per_window);
                if (single_fits_window) {
                    if (offload_prep_single == null) {
                        offload_prep_single = try rt.prepareTailBlocks(bind.req_slot, bind.layer_ord, pos0, @intCast(seq_len), self.s);
                    }
                    if (qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null and !rt.isDirectLutActive()) {
                        const bsh = mlx.getShape(qwen4_state.ctxOf(ctx).qsa_blocks);
                        const fits_after_prep = @as(usize, @intCast(bsh[1])) * @as(usize, @intCast(bsh[2])) <= rt.entries_per_window;
                        if (fits_after_prep) {
                            const use_tiled = seq_len >= FUSED256_MIN_Q_LEN and
                                !qsaSparseAttnServes(rt.layoutFor(bind.layer_ord).isQuant(), seq_len) and
                                qwen4_qsa_gather.qsaTiledGatherEnabled() and
                                !(nax_gate.verifyQmmNaxAvailable() and qwen4_qsa_gather.qsaNaxEnabled() and ratio == 4) and
                                @divTrunc(h_count, kv_h) <= 16 and @rem(32, ratio) == 0;
                            if (use_tiled) {
                                offload_tile_union = try qwen4_qsa_gather.qsaTileUnion(self.s, qwen4_state.ctxOf(ctx).qsa_blocks, @intCast(new_kL), ratio);
                                const tu = &offload_tile_union.?;
                                const tsh = mlx.getShape(tu.unique_blocks);
                                offload_resolved = try rt.scheduleResolve(&.{.{
                                    .req_slot = bind.req_slot,
                                    .layer_ord = bind.layer_ord,
                                    .kind = .tiled,
                                    .rows = @intCast(tsh[1]),
                                    .cols = @intCast(tsh[2]),
                                    .logical_kL = new_kL,
                                    .blocks_arr = tu.unique_blocks,
                                    .counts_arr = tu.tile_counts,
                                    .is_prefill = seq_len >= FUSED256_MIN_Q_LEN,
                                }});
                            } else {
                                offload_resolved = try rt.scheduleResolve(&.{.{
                                    .req_slot = bind.req_slot,
                                    .layer_ord = bind.layer_ord,
                                    .kind = .rows,
                                    .rows = @intCast(bsh[1]),
                                    .cols = @intCast(bsh[2]),
                                    .logical_kL = new_kL,
                                    .blocks_arr = qwen4_state.ctxOf(ctx).qsa_blocks,
                                    .is_prefill = seq_len >= FUSED256_MIN_Q_LEN,
                                }});
                            }
                        } else {
                            offload_prep_single = null;
                        }
                    }
                }
            }
        }
    }

    // A stacked trellis q/k/v is one launch at the decode widths.
    var stacked = if (projected == null) try stackedAttnProjections(self, x, fa) else null;
    defer if (stacked) |*values| values.deinit();
    const given: ?*const AttnVerifyInputs = if (stacked) |*values| values else projected;
    var owns_qkv = given == null or (stacked == null and owns_projected);
    if (given != null and idx_qk_proj == null) share_idx_qk = false;

    const fused_decode_qkv_idx = given == null and !wide_rows and batch == 1 and seq_len == 1 and fa.qkv_idx != .absent and trunk_mod.shared().linear_tap == null;
    if ((!offload_layer_active or direct_lut_deferred_qsa) and want_qsa and fused_decode_qkv_idx and fa.idx_qk_rows > 0) {
        share_idx_qk = true;
    }
    if ((!offload_layer_active or direct_lut_deferred_qsa) and want_qsa and !share_idx_qk) {
        qwen4_state.ctxOf(ctx).qsa_mask = try qwen4_qsa.qsaMask(self, ctx, x, fa, entry, layer, cache_len, pos_base, batch, seq_len);
        if (attn_prof) Qwen4AttnProf.lap(if (qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null) qwen4_state.ctxOf(ctx).qsa_blocks else qwen4_state.ctxOf(ctx).qsa_mask, .indexer);
        if (layer == 3) if (qwen4_common.qwen4_trace) |tr| {
            if (qwen4_state.ctxOf(ctx).qsa_mask.ctx != null) {
                Qwen4Trace.set(&tr.qsa_mask, qwen4_state.ctxOf(ctx).qsa_mask);
            } else if (qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null) {
                const m = try qsaMaskFromBlocks(self.s, qwen4_state.ctxOf(ctx).qsa_blocks, cache_len + seq_len, @intCast(self.config.indexer_compress_ratio));
                defer _ = mlx.mlx_array_free(m);
                Qwen4Trace.set(&tr.qsa_mask, m);
            }
        };
    }

    var q_proj: ?mlx.mlx_array = null;
    defer if (owns_qkv) if (q_proj) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var k_proj: ?mlx.mlx_array = null;
    defer if (owns_qkv) if (k_proj) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var v_proj: ?mlx.mlx_array = null;
    defer if (owns_qkv) if (v_proj) |a| {
        _ = mlx.mlx_array_free(a);
    };
    if (given) |values| {
        q_proj = values.q;
        k_proj = values.k;
        v_proj = values.v;
        awaiting_handoff = false;
    } else if (wide_rows) {
        if (share_idx_qk) {
            var qkvi: [4]mlx.mlx_array = .{ .{}, .{}, .{}, .{} };
            var did_fp8_share = false;
            if (fp8_share_plan != .none) blk_fp8: {
                var x2 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x2);
                try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ @intCast(total_rows), @intCast(cfg.hidden_size) }, 2, self.s));
                const gs: c_int = if (fp8_share_plan == .mxfp8_g32) 32 else 128;
                const qaf = (try fp8_int8.quantizeRowsGs(self.s, x2, false, gs)) orelse break :blk_fp8;
                defer qaf.deinit();
                const qa: PreQuantActivation = .{ .fp8 = qaf };
                const x_shape = [_]c_int{ batch, seq_len, @intCast(cfg.hidden_size) };
                if (try Linear.applySharedPreQuant(self.linearCtx(), qa, &x_shape, &.{ &fa.q, &fa.k, &fa.v, &fa.idx_qk }, &qkvi)) {
                    did_fp8_share = true;
                }
            }
            if (!did_fp8_share) {
                try self.qmatmulShared(x, &.{ &fa.q, &fa.k, &fa.v, &fa.idx_qk }, &qkvi);
            }
            q_proj = qkvi[0];
            k_proj = qkvi[1];
            v_proj = qkvi[2];
            idx_qk_proj = qkvi[3];
        } else {
            var qkv: [3]mlx.mlx_array = undefined;
            try self.qmatmulShared(x, &.{ &fa.q, &fa.k, &fa.v }, &qkv);
            q_proj = qkv[0];
            k_proj = qkv[1];
            v_proj = qkv[2];
        }
    } else if (fused_decode_qkv_idx) {
        const all = try self.qmatmul(x, &fa.qkv_idx);
        defer _ = mlx.mlx_array_free(all);
        const q_end = fa.q_rows;
        const k_end = q_end + fa.k_rows;
        const v_end = k_end + fa.v_rows;
        var qp = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(qp);
        try mlx.check(mlx.mlx_slice(&qp, all, &.{ 0, 0, 0 }, 3, &.{ 1, 1, q_end }, 3, &.{ 1, 1, 1 }, 3, self.s));
        var kp = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(kp);
        try mlx.check(mlx.mlx_slice(&kp, all, &.{ 0, 0, q_end }, 3, &.{ 1, 1, k_end }, 3, &.{ 1, 1, 1 }, 3, self.s));
        var vp = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(vp);
        try mlx.check(mlx.mlx_slice(&vp, all, &.{ 0, 0, k_end }, 3, &.{ 1, 1, v_end }, 3, &.{ 1, 1, 1 }, 3, self.s));
        var ip: ?mlx.mlx_array = null;
        errdefer if (ip) |a| {
            _ = mlx.mlx_array_free(a);
        };
        if (share_idx_qk and idx_qk_proj == null and fa.idx_qk_rows > 0) {
            var tmp = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(tmp);
            try mlx.check(mlx.mlx_slice(&tmp, all, &.{ 0, 0, v_end }, 3, &.{ 1, 1, v_end + fa.idx_qk_rows }, 3, &.{ 1, 1, 1 }, 3, self.s));
            ip = tmp;
        }
        q_proj = qp;
        k_proj = kp;
        v_proj = vp;
        if (ip) |a| idx_qk_proj = a;
    } else {
        q_proj = try self.qmatmul(x, &fa.q);
        k_proj = try self.qmatmul(x, &fa.k);
        v_proj = try self.qmatmul(x, &fa.v);
    }
    // Apply stacked QSA input LoRAs (`q + k + v` via ONE `loraDown` on `x`) when unprojected.
    if (projected == null) if (qwen4_state.ofConst(self).active_lora) |lora| if (lora.hasAttnIn()) {
        if (stacked) |*sv| {
            // Transfer sole ownership out of `stacked` so `loraUpAddInto` can write in-place.
            sv.* = .{};
            owns_qkv = true;
        }
        const mid = try qwen4_common.computeStackedMid(self.s, x, lora.attn_in_a_t);
        defer _ = mlx.mlx_array_free(mid);
        try qwen4_common.applyStackedMidUpInto(self.s, &q_proj.?, mid, lora.attn_q);
        try qwen4_common.applyStackedMidUpInto(self.s, &k_proj.?, mid, lora.attn_k);
        try qwen4_common.applyStackedMidUpInto(self.s, &v_proj.?, mid, lora.attn_v);
    };
    if (share_idx_qk) {
        qwen4_state.ctxOf(ctx).qsa_mask = try qwen4_qsa.qsaMaskWithQk(self, ctx, idx_qk_proj.?, fa, entry, layer, cache_len, pos_base, batch, seq_len);
        _ = mlx.mlx_array_free(idx_qk_proj.?);
        idx_qk_proj = null;
        if (attn_prof) Qwen4AttnProf.lap(if (qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null) qwen4_state.ctxOf(ctx).qsa_blocks else qwen4_state.ctxOf(ctx).qsa_mask, .indexer);
        if (layer == 3) if (qwen4_common.qwen4_trace) |tr| {
            if (qwen4_state.ctxOf(ctx).qsa_mask.ctx != null) {
                Qwen4Trace.set(&tr.qsa_mask, qwen4_state.ctxOf(ctx).qsa_mask);
            } else if (qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null) {
                const m = try qsaMaskFromBlocks(self.s, qwen4_state.ctxOf(ctx).qsa_blocks, cache_len + seq_len, @intCast(self.config.indexer_compress_ratio));
                defer _ = mlx.mlx_array_free(m);
                Qwen4Trace.set(&tr.qsa_mask, m);
            }
        };
    }

    // With output gate: q_proj outputs [B, S, 2*H*D], split into queries + gate
    // Without: q_proj outputs [B, S, H*D], used directly as queries
    var queries: ?mlx.mlx_array = mlx.mlx_array_new();
    defer if (queries) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var q_gate_r: ?mlx.mlx_array = null;
    defer if (q_gate_r) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var gate: mlx.mlx_array = mlx.mlx_array_new();
    defer if (gate.ctx != null) {
        _ = mlx.mlx_array_free(gate);
    };

    if (cfg.attn_output_gate) {
        // Reshape the Q-proj output to [B, S, H, D*2]
        // then `mx.split(_, 2, axis=-1)` into (queries, gate). Keep `q_gate_r`
        // alive until after QK-norm+RoPE so `fusedQkNormRope256` reads the
        // row-contiguous packed `[1, S, H, 512]` buffer directly without
        // materializing a contiguous copy of the strided `queries` split view.
        const q_gate_shape = [_]c_int{ batch, seq_len, h_count, hd * 2 };
        q_gate_r = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&q_gate_r.?, q_proj.?, &q_gate_shape, 4, self.s));

        var split_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(split_vec);
        try mlx.check(mlx.mlx_split(&split_vec, q_gate_r.?, 2, -1, self.s));
        if (mlx.mlx_vector_array_size(split_vec) != 2) return error.UnexpectedSplitCount;

        try mlx.check(mlx.mlx_vector_array_get(&queries.?, split_vec, 0));

        // The gate STAYS 4-D: flattening the split view here merges the
        // head axis across the packed q/gate interleave — a REAL Copy
        // kernel per call. Elementwise sigmoid/multiply below take the
        // strided view copy-free; the element pairing (h, d) <-> flat
        // h*D+d is identical either way.
        try mlx.check(mlx.mlx_vector_array_get(&gate, split_vec, 1));
    } else {
        const q_shape = [_]c_int{ batch, seq_len, h_count, hd };
        try mlx.check(mlx.mlx_reshape(&queries.?, q_proj.?, &q_shape, 4, self.s));
    }

    if (layer == 3) if (qwen4_common.qwen4_trace) |tr| {
        Qwen4Trace.set(&tr.q3_raw, q_proj.?);
        Qwen4Trace.set(&tr.k3_raw, k_proj.?);
        Qwen4Trace.set(&tr.v3_raw, v_proj.?);
        Qwen4Trace.set(&tr.gate3, gate);
    };
    if (owns_qkv and cfg.attn_output_gate) {
        _ = mlx.mlx_array_free(q_proj.?);
        q_proj = null;
    }
    const kv_shape = [_]c_int{ batch, seq_len, kv_h, hd };
    var k_r: ?mlx.mlx_array = mlx.mlx_array_new();
    defer if (k_r) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var v_r: ?mlx.mlx_array = mlx.mlx_array_new();
    defer if (v_r) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try mlx.check(mlx.mlx_reshape(&k_r.?, k_proj.?, &kv_shape, 4, self.s));
    try mlx.check(mlx.mlx_reshape(&v_r.?, v_proj.?, &kv_shape, 4, self.s));

    // V transpose (independent of the q/k chain).
    const perm = [_]c_int{ 0, 2, 1, 3 };
    var v_t: ?mlx.mlx_array = mlx.mlx_array_new();
    defer if (v_t) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try mlx.check(mlx.mlx_transpose_axes(&v_t.?, v_r.?, &perm, 4, self.s));
    _ = mlx.mlx_array_free(v_r.?);
    v_r = null;
    if (owns_qkv) {
        _ = mlx.mlx_array_free(v_proj.?);
        v_proj = null;
    }

    // Fused decode QK-norm+RoPE (hd-128 partial-rotary):
    // one dispatch replaces per-head RMSNorm → transpose → partial RoPE for
    // q AND k. Bit-identical to the composed chain below (parity-pinned
    // incl. the rd=32 qwen geometry). With `attn_output_gate` the q input
    // is the post-split strided view — ensure_row_contiguous materializes
    // it, which is the one extra (tiny) copy this path pays. M-RoPE prefill
    // chunks keep the composed path; decode is scalar rope at
    // offset+delta, which the probe row reproduces exactly.
    //
    // YaRN (a `rope_type: "yarn"` rope_parameters): the scaled denominator
    // array goes to every rope here (mlx_fast_rope takes base OR freqs, so
    // `has_value` flips) and the mscale rides along — post-rotation on q/k
    // for the composed arms, folded into the probe's cos|sin rows for the
    // fused ones (scaling both halves of a rotary pair is the same
    // multiply). `family` 1 keeps the angle cache from serving an unscaled
    // row to a scaled layer.
    const use_yarn = self.yarnActive();
    const rope_family: usize = if (use_yarn) 1 else 0;
    const rope_base = mlx.mlx_optional_float{
        .value = self.config.rope_theta,
        .has_value = !use_yarn,
    };
    const rope_freqs: mlx.mlx_array = if (use_yarn) self.yarn.freqs.? else .{ .ctx = null };
    const rope_mscale: f32 = if (use_yarn) self.config.yarn_attention_factor else 1.0;
    var q_rope = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_rope);
    var k_rope: ?mlx.mlx_array = mlx.mlx_array_new();
    defer if (k_rope) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var fused_qk = false;
    if (batch == 1 and seq_len == 1 and hd == 128 and qwen4_state.ctxOf(ctx).mrope_cos_cur == null and
        fa.q_norm.ctx != null and fa.k_norm.ctx != null and
        self.scalars.rms_eps_arr.ctx != null)
    blk: {
        const eff_off: c_int = offset + qwen4_state.ctxOf(ctx).mropeScalarShift();
        const angles = qkAngleFor(self, rope_family, rope_dims, rope_base, rope_freqs, eff_off, 1.0) catch break :blk;
        defer angles.deinit();
        const ms: ?mlx.mlx_array = if (use_yarn)
            try constTableAs(self.yarn.mscale.?, mlx.mlx_array_dtype(queries.?), &self.yarn.mscale_cast, self.s)
        else
            null;
        const pair = (try fusedQkNormRope(self.s, queries.?, k_r.?, fa.q_norm, fa.k_norm, angles.arr, ms, self.scalars.rms_eps_arr, h_count, kv_h, rope_dims)) orelse break :blk;
        _ = mlx.mlx_array_free(q_rope);
        _ = mlx.mlx_array_free(k_rope.?);
        q_rope = pair[0];
        k_rope = pair[1];
        fused_qk = true;
    }
    // hd-256 sibling (full-attention layers), at every width for solo and single-token batched decode/MTP
    // (`seq_len == 1, batch_rope_offsets != null`): viewing `[B, 1, H, D]` as `[1, B, H, D]` lets the
    // batched path share solo's fused RMSNorm+RoPE (and YaRN's folded `mscale` single-round arithmetic).
    if (!fused_qk and hd == 256 and
        (batch == 1 or (batch > 1 and seq_len == 1 and ctx.batch_rope_offsets != null)) and
        qwen4_state.ctxOf(ctx).mrope_cos_cur == null and
        fa.q_norm.ctx != null and fa.k_norm.ctx != null and
        self.scalars.rms_eps_arr.ctx != null)
    blk: {
        if (batch == 1) {
            const eff_off: c_int = offset + qwen4_state.ctxOf(ctx).mropeScalarShift();
            // The kernel has no mscale slot: YaRN's factor is uniform across the
            // rotated slice, so folding it into the angle rows scales exactly the
            // rotation and nothing else (the pass-through dims never appear).
            const angles = try self.qkAngleRowsFor(rope_family, rope_dims, rope_base, rope_freqs, eff_off, seq_len, rope_mscale);
            defer angles.deinit();
            const pair = (try fusedQkNormRope256(self.s, q_gate_r orelse queries.?, k_r.?, fa.q_norm, fa.k_norm, angles.arr, self.scalars.rms_eps_arr, h_count, kv_h, seq_len, rope_dims)) orelse break :blk;
            _ = mlx.mlx_array_free(q_rope);
            _ = mlx.mlx_array_free(k_rope.?);
            q_rope = pair[0];
            k_rope = pair[1];
            fused_qk = true;
        } else {
            const off_arr = ctx.batch_rope_offsets.?;
            const q_src = q_gate_r orelse queries.?;
            const q_stride = mlx.getShape(q_src)[3];
            var q_as_seq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_as_seq);
            try mlx.check(mlx.mlx_reshape(&q_as_seq, q_src, &[_]c_int{ 1, batch, h_count, q_stride }, 4, self.s));
            var k_as_seq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_as_seq);
            try mlx.check(mlx.mlx_reshape(&k_as_seq, k_r.?, &[_]c_int{ 1, batch, kv_h, hd }, 4, self.s));
            const angles = try ropeAngleBatch(self.s, rope_dims, rope_base, rope_freqs, off_arr, batch, self.allocator, rope_mscale);
            defer _ = mlx.mlx_array_free(angles);
            const pair = (try fusedQkNormRope256(self.s, q_as_seq, k_as_seq, fa.q_norm, fa.k_norm, angles, self.scalars.rms_eps_arr, h_count, kv_h, batch, rope_dims)) orelse break :blk;
            defer _ = mlx.mlx_array_free(pair[0]);
            defer _ = mlx.mlx_array_free(pair[1]);
            const bperm = [_]c_int{ 2, 1, 0, 3 };
            var q_bt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_bt);
            try mlx.check(mlx.mlx_transpose_axes(&q_bt, pair[0], &bperm, 4, self.s));
            var k_bt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_bt);
            try mlx.check(mlx.mlx_transpose_axes(&k_bt, pair[1], &bperm, 4, self.s));
            var q_out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(q_out);
            try mlx.check(mlx.mlx_contiguous(&q_out, q_bt, false, self.s));
            var k_out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(k_out);
            try mlx.check(mlx.mlx_contiguous(&k_out, k_bt, false, self.s));
            _ = mlx.mlx_array_free(q_rope);
            _ = mlx.mlx_array_free(k_rope.?);
            q_rope = q_out;
            k_rope = k_out;
            fused_qk = true;
        }
    }
    if (!fused_qk) {
        // Q/K norms
        const q_normed = try self.rmsNorm(queries.?, fa.q_norm);
        defer _ = mlx.mlx_array_free(q_normed);
        const k_normed = try self.rmsNorm(k_r.?, fa.k_norm);
        defer _ = mlx.mlx_array_free(k_normed);

        // Transpose to [B, H, S, D]
        var q_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_t);
        var k_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_t);
        try mlx.check(mlx.mlx_transpose_axes(&q_t, q_normed, &perm, 4, self.s));
        try mlx.check(mlx.mlx_transpose_axes(&k_t, k_normed, &perm, 4, self.s));

        // Partial RoPE. Qwen3-VL image requests use interleaved M-RoPE: manual
        // per-token cos/sin on the prefill chunk (3D t/h/w angles at image
        // tokens), and scalar RoPE at offset+delta on decode (decode tokens are
        // text → t=h=w). Plain scalar partial RoPE otherwise (zero-cost for
        // text-only). YaRN needs nothing here: the M-RoPE tables are
        // filled from the scaled spectrum + mscale at the one choke point
        // (`mropeCosSinAt`), and the scalar arms take the freqs array below.
        if (qwen4_state.ctxOf(ctx).mrope_cos_cur) |cos| {
            const sin = qwen4_state.ctxOf(ctx).mrope_sin_cur.?;
            const new_q = try self.applyMrope(q_t, cos, sin, rope_dims);
            errdefer _ = mlx.mlx_array_free(new_q);
            const new_k = try self.applyMrope(k_t, cos, sin, rope_dims);
            _ = mlx.mlx_array_free(q_rope);
            _ = mlx.mlx_array_free(k_rope.?);
            q_rope = new_q;
            k_rope = new_k;
        } else if (ctx.batch_rope_offsets) |off_arr| {
            // Batched decode: every slot sits at its own position, so the
            // offset is an [N] array, not a scalar. The driver already
            // folded each slot's M-RoPE delta into it.
            try mlx.check(mlx.mlx_fast_rope_dynamic(&q_rope, q_t, rope_dims, false, rope_base, 1.0, off_arr, rope_freqs, self.s));
            try mlx.check(mlx.mlx_fast_rope_dynamic(&k_rope.?, k_t, rope_dims, false, rope_base, 1.0, off_arr, rope_freqs, self.s));
            if (use_yarn) try yarnScaleQK(self, &q_rope, &k_rope.?);
        } else {
            const eff_offset: c_int = offset + qwen4_state.ctxOf(ctx).mropeScalarShift();
            try mlx.check(mlx.mlx_fast_rope(&q_rope, q_t, rope_dims, false, rope_base, 1.0, eff_offset, rope_freqs, self.s));
            try mlx.check(mlx.mlx_fast_rope(&k_rope.?, k_t, rope_dims, false, rope_base, 1.0, eff_offset, rope_freqs, self.s));
            if (use_yarn) try yarnScaleQK(self, &q_rope, &k_rope.?);
        }
    }
    // Release pre-RoPE Q/K intermediates before KV update and dense/sparse attention.
    // Keep `q_gate_r` alive alongside `gate` (same backing buffer) so `attnGatePreQuant`
    // can read the packed `[B, S, H, 2*D]` buffer copy-free and release both before `fa.o`.
    _ = mlx.mlx_array_free(queries.?);
    queries = null;
    if (!cfg.attn_output_gate) if (q_gate_r) |a| {
        _ = mlx.mlx_array_free(a);
        q_gate_r = null;
    };
    if (owns_qkv) {
        if (q_proj) |a| {
            _ = mlx.mlx_array_free(a);
            q_proj = null;
        }
        if (k_proj) |a| {
            _ = mlx.mlx_array_free(a);
            k_proj = null;
        }
    }
    _ = mlx.mlx_array_free(k_r.?);
    k_r = null;

    // Per-slot caches have independent lengths. Scatter from stacked K/V
    // when all destinations are writable, then attend over each live prefix.
    if (ctx.batch_slots) |slots| {
        const batch_has_sparse = blk_sp: {
            for (slots) |sc| {
                if (qwen4_state.ctxOf(sc).qsa_blocks.ctx != null) break :blk_sp true;
            }
            break :blk_sp false;
        };
        if (offload_layer_active and batch_binds_valid and batch_has_sparse) {
            var attn_out_off = try qwen4OffloadDispatchBatched(
                self,
                ctx,
                offload_rt.?,
                slots,
                batch_binds[0..slots.len],
                offload_batch_preps[0..slots.len],
                offload_batch_sparse_idx[0..slots.len],
                if (offload_resolved) |*rw| rw else null,
                q_rope,
                k_rope.?,
                v_t.?,
                layer,
                seq_len,
                attn_scale,
            );
            defer if (attn_out_off.ctx != null) {
                _ = mlx.mlx_array_free(attn_out_off);
            };
            _ = mlx.mlx_array_free(k_rope.?);
            k_rope = null;
            _ = mlx.mlx_array_free(v_t.?);
            v_t = null;
            return gatedAttnTailWithGatePack(self, &attn_out_off, &gate, &q_gate_r, fa, flat_shape, skip_output, true);
        }
        if (offload_layer_active and batch_binds_valid) {
            const rt = offload_rt.?;
            for (slots, 0..) |_, i| {
                const bind = batch_binds[i];
                const k_i = try KVCache.sliceStackedRow(self.s, k_rope.?, i);
                defer _ = mlx.mlx_array_free(k_i);
                const v_i = try KVCache.sliceStackedRow(self.s, v_t.?, i);
                defer _ = mlx.mlx_array_free(v_i);
                const pos0_i: usize = rt.layerState(bind.req_slot, bind.layer_ord).pos;
                if (seq_len <= 16) {
                    try qwen4OffloadAppendPrepared(self.s, rt, bind.req_slot, bind.layer_ord, &offload_batch_preps[i], k_i, v_i, pos0_i);
                    if (rt.isDirectLutActive()) {
                        rt.commitAppend(bind.req_slot, bind.layer_ord, pos0_i, @intCast(seq_len), 0);
                    } else {
                        const append_seq = try rt.signalAppendFence();
                        rt.commitAppendFenced(bind.req_slot, bind.layer_ord, pos0_i, @intCast(seq_len), append_seq);
                    }
                } else {
                    try qwen4OffloadAppendChunked(self.s, rt, bind.req_slot, bind.layer_ord, k_i, v_i, pos0_i, @intCast(seq_len), 0);
                }
            }
        }
        var attn_out_b = mlx.mlx_array_new();
        defer if (attn_out_b.ctx != null) {
            _ = mlx.mlx_array_free(attn_out_b);
        };
        {
            var cache_buf: [MAX_BATCH_ROWS]*KVCache = undefined;
            for (slots, 0..) |slot_ctx, i| cache_buf[i] = slot_ctx.cache;
            const batched = qwen4_state.ofConst(self).batched_kv_append_override orelse true;
            if (!batched or !try qwen4_qsa.scatterDense(self.s, cache_buf[0..slots.len], layer, k_rope.?, v_t.?)) try KVCache.appendFromStacked(
                k_rope.?,
                v_t.?,
                cache_buf[0..slots.len],
                layer,
                self.s,
                0,
                batched,
            );
            _ = mlx.mlx_array_free(k_rope.?);
            k_rope = null;
            _ = mlx.mlx_array_free(v_t.?);
            v_t = null;

            if (try qwen4_qsa.qsaBatchedAttn(self, ctx, slots, q_rope, layer, seq_len, attn_scale)) |gathered| {
                _ = mlx.mlx_array_free(attn_out_b);
                attn_out_b = gathered;
            } else if (try denseStackedAttn(self, ctx, slots, q_rope, layer, seq_len, attn_scale)) |dense| {
                _ = mlx.mlx_array_free(attn_out_b);
                attn_out_b = dense;
                if (self.spec.cost_trace.active) self.spec.cost_trace.attention |= 1;
            } else if (qwen4_state.ofConst(self).model != null and qwen4_state.ctxOf(ctx).qsa_mask.ctx == null) {
                // Cooler has no fused array-mask SDPA kernel for `.vector` rows; when all slots
                // are below QSA budget (no `qsa_blocks` / `qsa_mask`), run unpadded per-slot
                // SDPA on each slot's exact KV slice and stack back to `[N, H, S, D]` while
                // keeping Q/K/V projections, QK-norm/RoPE, KV append, gate, and `o` batched.
                var out_parts: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
                defer for (out_parts[0..slots.len]) |p| {
                    if (p.ctx != null) _ = mlx.mlx_array_free(p);
                };
                const qsh = mlx.getShape(q_rope);
                const none_mask = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(none_mask);
                for (slots, 0..) |slot_ctx, i| {
                    const i_c: c_int = @intCast(i);
                    var q_i = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(q_i);
                    try mlx.check(mlx.mlx_slice(&q_i, q_rope, &[_]c_int{ i_c, 0, 0, 0 }, 4, &[_]c_int{ i_c + 1, qsh[1], qsh[2], qsh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, self.s));
                    var dv = try slot_ctx.cache.denseView(layer, self.s);
                    defer dv.deinit();
                    if (seq_len > 1) {
                        if (try splitCausalSdpa(self.s, q_i, dv.k, dv.v, attn_scale)) |split_out| {
                            out_parts[i] = split_out;
                        } else {
                            out_parts[i] = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out_parts[i], q_i, dv.k, dv.v, attn_scale, "causal", none_mask, .{ .ctx = null }, sdpaForceFused(q_i, dv.k), self.s));
                        }
                    } else {
                        out_parts[i] = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out_parts[i], q_i, dv.k, dv.v, attn_scale, "", none_mask, .{ .ctx = null }, false, self.s));
                    }
                }
                const stacked_out = try Trunk.concatAxis0(self.s, out_parts[0..slots.len]);
                _ = mlx.mlx_array_free(attn_out_b);
                attn_out_b = stacked_out;
            } else {
                const dense_views = try self.allocator.alloc(DenseKVView, slots.len);
                defer {
                    for (dense_views) |*dv| dv.deinit();
                    self.allocator.free(dense_views);
                }
                for (dense_views) |*dv| dv.* = .{ .k = .{ .ctx = null }, .v = .{ .ctx = null }, .owned = false };
                const kv_len_buf = try self.allocator.alloc(i32, slots.len);
                defer self.allocator.free(kv_len_buf);
                var kv_max: c_int = 0;
                for (slots, 0..) |slot_ctx, i| {
                    dense_views[i] = try slot_ctx.cache.denseView(layer, self.s);
                    const klen: c_int = mlx.getShape(dense_views[i].k)[2];
                    kv_len_buf[i] = klen;
                    if (klen > kv_max) kv_max = klen;
                }

                const stacked_k = try self.padAndStackBatchedKV(dense_views, true, kv_max);
                defer _ = mlx.mlx_array_free(stacked_k);
                const stacked_v = try self.padAndStackBatchedKV(dense_views, false, kv_max);
                defer _ = mlx.mlx_array_free(stacked_v);
                var stacked_mask = try self.buildBatchedDecodeMask(kv_len_buf, kv_max, seq_len);
                defer _ = mlx.mlx_array_free(stacked_mask);
                if (qwen4_state.ctxOf(ctx).qsa_mask.ctx != null) {
                    // qwen4 QSA: the per-slot block selection (bool, false-
                    // padded to kv_max) narrows the additive pad mask. One
                    // dense-mask call serves the whole group, so it is billed
                    // to every slot in it — the tally is per REQUEST.
                    noteQsaArmForSlots(slots, .mask);
                    if (self.spec.cost_trace.active) self.spec.cost_trace.attention |= 16;
                    const neg_inf = try bf16Scalar(-std.math.inf(f32), self.s);
                    defer _ = mlx.mlx_array_free(neg_inf);
                    var narrowed = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_where(&narrowed, qwen4_state.ctxOf(ctx).qsa_mask, stacked_mask, neg_inf, self.s));
                    _ = mlx.mlx_array_free(stacked_mask);
                    stacked_mask = narrowed;
                }

                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out_b, q_rope, stacked_k, stacked_v, attn_scale, "array", stacked_mask, .{ .ctx = null }, false, self.s));
            }
        }
        return gatedAttnTailWithGatePack(self, &attn_out_b, &gate, &q_gate_r, fa, flat_shape, skip_output, true);
    }

    // Deferred Direct LUT projection can produce its selection after early scheduling.
    if (offload_layer_active) if (single_bind) |bind| {
        const rt = offload_rt.?;
        const pos0: usize = @intCast(@max(cache_len, 0));
        const retired = rt.layerState(bind.req_slot, bind.layer_ord).dense_retired;
        try ensureSlabBlocks(self, ctx, retired, pos0, seq_len);
        if (qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null and (retired or !qwen4Standin().attn_sdpa)) {
            var attn_out_off = try qwen4OffloadDispatchSingle(
                self,
                ctx,
                rt,
                bind,
                cache,
                layer,
                pos0,
                seq_len,
                is_prefill,
                attn_scale,
                q_rope,
                k_rope.?,
                v_t.?,
                offload_prep_single,
                &offload_resolved,
                &offload_tile_union,
            );
            defer if (attn_out_off.ctx != null) {
                _ = mlx.mlx_array_free(attn_out_off);
            };
            _ = mlx.mlx_array_free(k_rope.?);
            k_rope = null;
            _ = mlx.mlx_array_free(v_t.?);
            v_t = null;
            if (Qwen4AttnProf.active) Qwen4AttnProf.lap(attn_out_off, .qsa);
            if (layer == 3) if (qwen4_common.qwen4_trace) |tr| Qwen4Trace.set(&tr.attn3_pre_tail, attn_out_off);
            return gatedAttnTailWithGatePack(self, &attn_out_off, &gate, &q_gate_r, fa, flat_shape, skip_output, true);
        } else {
            if (offload_prep_single) |*prep| {
                try qwen4OffloadAppendPrepared(self.s, rt, bind.req_slot, bind.layer_ord, prep, k_rope.?, v_t.?, pos0);
                if (rt.isDirectLutActive()) {
                    rt.commitAppend(bind.req_slot, bind.layer_ord, pos0, @intCast(seq_len), 0);
                } else {
                    const append_seq = try rt.signalAppendFence();
                    rt.commitAppendFenced(bind.req_slot, bind.layer_ord, pos0, @intCast(seq_len), append_seq);
                }
            } else {
                try qwen4OffloadAppendChunked(self.s, rt, bind.req_slot, bind.layer_ord, k_rope.?, v_t.?, pos0, @intCast(seq_len), 0);
            }
        }
    };

    // Each arm that reads the dense pair builds it (`dense`): the packed gathers read only the quant triples.
    var kv_view = try cache.updatePacked(layer, k_rope.?, v_t.?, self.s, 0);
    defer kv_view.deinit();
    const kv_len = kv_view.kShape()[2];
    if (layer == 3) if (qwen4_common.qwen4_trace) |tr| {
        try kv_view.dense(self.s);
        Qwen4Trace.set(&tr.q3_rope, q_rope);
        Qwen4Trace.set(&tr.k3_rope, k_rope.?);
        Qwen4Trace.set(&tr.v3_t, v_t.?);
        Qwen4Trace.set(&tr.kv3_k, kv_view.k);
        Qwen4Trace.set(&tr.kv3_v, kv_view.v);
    };
    _ = mlx.mlx_array_free(k_rope.?);
    k_rope = null;
    _ = mlx.mlx_array_free(v_t.?);
    v_t = null;

    // Attention
    var attn_out = mlx.mlx_array_new();
    defer if (attn_out.ctx != null) {
        _ = mlx.mlx_array_free(attn_out);
    };
    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);

    if (Qwen4AttnProf.active) {
        if (kv_view.has_quant_triple) {
            for ([_]mlx.mlx_array{ kv_view.k_triple_q, kv_view.k_triple_scales, kv_view.k_triple_biases, kv_view.v_triple_q, kv_view.v_triple_scales, kv_view.v_triple_biases }) |a| Qwen4AttnProf.sync(a);
        } else {
            Qwen4AttnProf.sync(kv_view.k);
            Qwen4AttnProf.sync(kv_view.v);
        }
        Qwen4AttnProf.lap(q_rope, .proj);
    }
    if (qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null or qwen4_state.ctxOf(ctx).qsa_mask.ctx != null) {
        // qwen4_exp QSA: the indexer already chose the visible blocks
        // (causal folded in). Prefill gathers them by index; decode/
        // verify widths (and a declined gather) run under the bool mask.
        const ratio: c_int = @intCast(self.config.indexer_compress_ratio);
        var gathered: ?mlx.mlx_array = null;
        const qsa_ok = qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null and qwen4_state.ctxOf(ctx).qsa_mask.ctx == null and !qwen4Standin().attn_sdpa;
        if (qsa_ok and qsaSparseAttnServes(kv_view.has_quant_triple, seq_len)) {
            // One fused dispatch per layer: each row indexes its own selection + tail.
            // Keep `nsplit` width-invariant when speculative verification (MTP or
            // active verify/capture) is in play so verify blocks stay bit-identical to serial ticks.
            gathered = try qsaAlignedSparseAttnWith(self.s, q_rope, &kv_view, qwen4_state.ctxOf(ctx).qsa_blocks, ratio, attn_scale, @intCast(self.config.indexer_budget), qwen4_qsa.qsaAdaptiveNsplit(self, ctx));
            if (self.spec.cost_trace.active and gathered != null) self.spec.cost_trace.attention |= 1;
        }
        if (gathered == null and qsa_ok and seq_len == 1) {
            // Decode width: subset triples (or dense rows) → subset
            // dequant -> dense SDPA over K'<<kv. Declines to the mask arm.
            gathered = try qsaDecodeGatherAttn(self.s, q_rope, &kv_view, qwen4_state.ctxOf(ctx).qsa_blocks, ratio, attn_scale);
            if (self.spec.cost_trace.active and gathered != null) self.spec.cost_trace.attention |= 2;
        }
        if (gathered == null and qsa_ok and seq_len >= 2 and seq_len < FUSED256_MIN_Q_LEN) {
            // Verify widths 2..15: the union of the block's rows' selections + tail. The
            // fused kernel's fallback for any width it declines.
            gathered = try qsaVerifyGatherAttn(self.s, q_rope, &kv_view, qwen4_state.ctxOf(ctx).qsa_blocks, ratio, attn_scale);
            if (self.spec.cost_trace.active and gathered != null) self.spec.cost_trace.attention |= 4;
        }
        // The prefill kernel has no q_len floor of its own; a verify-width
        // selection must never fall into it (it walks the WHOLE cache).
        if (gathered == null and seq_len >= FUSED256_MIN_Q_LEN and qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null and !qwen4Standin().attn_sdpa) {
            const prof = diagEnvOnCached(&qwen4_common.qwen4_profile_qsa_env, "QWEN4_PROFILE_QSA");
            var clk: ProfClock = undefined;
            if (prof) {
                try mlx.check(mlx.mlx_array_eval(q_rope));
                clk = ProfClock.init();
            }
            if (kv_view.has_quant_triple and qsaPackedGatherServes(seq_len, kv_len, mlx.getShape(qwen4_state.ctxOf(ctx).qsa_blocks)[2], ratio))
                gathered = try gatherQsa256Packed(self.s, q_rope, &kv_view, attn_scale, qwen4_state.ctxOf(ctx).qsa_blocks, ratio);
            if (gathered == null) {
                try kv_view.dense(self.s);
                gathered = try gatherQsa256(self.s, q_rope, kv_view.k, kv_view.v, attn_scale, qwen4_state.ctxOf(ctx).qsa_blocks, ratio);
            }
            if (self.spec.cost_trace.active and gathered != null) self.spec.cost_trace.attention |= 8;
            if (prof) if (gathered) |g| {
                try mlx.check(mlx.mlx_array_eval(g));
                log.info("[qsa-prof] gather S={d} kv={d}: {d:.2} ms\n", .{ seq_len, kv_len, @as(f64, @floatFromInt(clk.lap())) / 1e6 });
            };
        }
        if (gathered) |g| {
            qwen4_state.ctxOf(ctx).qsa_arms.noteGather(seq_len);
            _ = mlx.mlx_array_free(attn_out);
            attn_out = g;
        } else {
            // The dense [S, kv] mask arm reads the whole dequantized range, per layer per forward.
            qwen4_state.ctxOf(ctx).qsa_arms.note(.mask);
            try kv_view.dense(self.s);
            if (self.spec.cost_trace.active) self.spec.cost_trace.attention |= 16;
            if (qwen4_state.ctxOf(ctx).qsa_mask.ctx == null) qwen4_state.ctxOf(ctx).qsa_mask = try qsaMaskFromBlocks(self.s, qwen4_state.ctxOf(ctx).qsa_blocks, kv_len, ratio);
            if (qwen4Standin().attn_sdpa) {
                _ = mlx.mlx_array_free(attn_out);
                attn_out = try standinRef(q_rope);
            } else if (try fusedSdpa256Masked(self.s, q_rope, kv_view.k, kv_view.v, attn_scale, qwen4_state.ctxOf(ctx).qsa_mask)) |fused| {
                _ = mlx.mlx_array_free(attn_out);
                attn_out = fused;
            } else if (try splitMaskedSdpa256(self.s, q_rope, kv_view.k, kv_view.v, attn_scale, qwen4_state.ctxOf(ctx).qsa_mask)) |split_out| {
                _ = mlx.mlx_array_free(attn_out);
                attn_out = split_out;
            } else {
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_rope, kv_view.k, kv_view.v, attn_scale, "array", qwen4_state.ctxOf(ctx).qsa_mask, .{ .ctx = null }, false, self.s));
            }
        }
    } else if (if (self.config.head_dim == 256 and seq_len >= 1 and seq_len < FUSED256_MIN_Q_LEN and kv_len >= seq_len and
        (kv_view.has_quant_triple or layer != cfg.num_hidden_layers or self.cache.config.scheme == .off))
        try qwen4_qsa_attn.qsaDenseAttnWith(self.s, q_rope, &kv_view, attn_scale, qwen4_qsa.qsaAdaptiveNsplit(self, ctx))
    else
        null) |out|
    {
        _ = mlx.mlx_array_free(attn_out);
        attn_out = out;
        if (self.spec.cost_trace.active) self.spec.cost_trace.attention |= 1;
    } else if (is_prefill) {
        try kv_view.dense(self.s);
        if (try fusedSdpaPrefill(self.s, q_rope, kv_view.k, kv_view.v, attn_scale, 0)) |fused| {
            _ = mlx.mlx_array_free(attn_out);
            attn_out = fused;
        } else if (try splitCausalSdpa(self.s, q_rope, kv_view.k, kv_view.v, attn_scale)) |split_out| {
            // Verify-width (<= 9) dense blocks exceeding sdpa_vector's q*gqa <= 32 / q <= 8 wall:
            // vector-sized chunks beat MLX's unfused hd-256 fallback.
            _ = mlx.mlx_array_free(attn_out);
            attn_out = split_out;
        } else {
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_rope, kv_view.k, kv_view.v, attn_scale, "causal", none_mask, .{ .ctx = null }, sdpaForceFused(q_rope, kv_view.k), self.s));
        }
    } else {
        try kv_view.dense(self.s);
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_rope, kv_view.k, kv_view.v, attn_scale, "", none_mask, .{ .ctx = null }, false, self.s));
    }

    if (Qwen4AttnProf.active) Qwen4AttnProf.lap(attn_out, .qsa);

    if (layer == 3) if (qwen4_common.qwen4_trace) |tr| Qwen4Trace.set(&tr.attn3_pre_tail, attn_out);
    return gatedAttnTailWithGatePack(self, &attn_out, &gate, &q_gate_r, fa, flat_shape, skip_output, true);
}

fn denseStackedAttn(self: *Trunk, ctx: *ForwardCtx, slots: []const *ForwardCtx, q: mlx.mlx_array, layer: u32, width: c_int, scale: f32) !?mlx.mlx_array {
    if (self.config.head_dim != 256 or width < 1 or width >= FUSED256_MIN_Q_LEN or slots.len == 0 or slots.len > MAX_BATCH_ROWS) return null;
    if (qwen4_state.ctxOf(ctx).qsa_mask.ctx != null or qwen4Standin().attn_sdpa or !qwen4_qsa_attn.qsaAttnKernelEnabled() or !mlx.streamIsGpu(self.s)) return null;
    var adaptive = qwen4_qsa.qsaAdaptiveNsplit(self, ctx);
    const scheme = slots[0].cache.config.scheme;
    if (scheme == .off) {
        if (layer == self.config.num_hidden_layers and self.cache.config.scheme != .off) return null;
        if (!qwen4_qsa_attn.bf16SlotsServe(self.config.num_attention_heads, self.config.num_key_value_heads, width)) return null;
    }
    for (slots) |slot| {
        if (slot.cache.config.scheme != scheme or qwen4_state.ctxOfConst(slot).qsa_blocks.ctx != null or qwen4_state.ctxOfConst(slot).qsa_mask.ctx != null) return null;
        adaptive = adaptive and qwen4_qsa.qsaAdaptiveNsplit(self, slot);
    }
    var views: [MAX_BATCH_ROWS]DenseKVView = undefined;
    var built: usize = 0;
    defer for (views[0..built]) |*v| v.deinit();
    for (slots, 0..) |slot, i| {
        views[i] = try slot.cache.denseViewPacked(layer, self.s);
        built += 1;
    }
    const empty: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{});
    return try qwen4_qsa_attn.qsaBatchedGatherAttnWith(self.allocator, self.s, q, views[0..built], empty[0..built], &.{}, 1, scale, &.{}, 0, adaptive, true);
}

/// Shared tail of `gatedFullAttnImpl`: transpose the attention output back
/// to [B,S,H,D], apply the optional sigmoid output gate, flatten, project.
/// One copy so the batched-decode branch cannot drift from the serial one.
pub fn gatedAttnTail(
    self: *Trunk,
    attn_out: mlx.mlx_array,
    gate: mlx.mlx_array,
    fa: *const FullAttnWeights,
    flat_shape: [3]c_int,
    skip_output: bool,
) !mlx.mlx_array {
    var a_ref = attn_out;
    var g_ref = gate;
    var qg_none: ?mlx.mlx_array = null;
    return gatedAttnTailWithGatePack(self, &a_ref, &g_ref, &qg_none, fa, flat_shape, skip_output, false);
}

fn gatedAttnTailWithGatePack(
    self: *Trunk,
    attn_out: *mlx.mlx_array,
    gate: *mlx.mlx_array,
    q_gate_r: *?mlx.mlx_array,
    fa: *const FullAttnWeights,
    flat_shape: [3]c_int,
    skip_output: bool,
    comptime consume_inputs: bool,
) !mlx.mlx_array {
    const has_o_lora = if (qwen4_state.ofConst(self).active_lora) |l| l.attn_o.present() else false;
    // Fused transpose (+ optional sigmoid output gate) -> int8 -> fa.o: eliminates the
    // `[B, S, H*D]` BF16 activation buffer, strided copy, and standalone `quantizeRows`,
    // freeing `attn_out`/`gate`/`q_gate_r` before `fa.o` allocates its output.
    if (!has_o_lora and !skip_output and trunk_mod.shared().linear_tap == null and attn_out.ctx != null and
        flat_shape[0] > 0 and flat_shape[1] > 0 and flat_shape[2] > 0)
    {
        const rows: usize = @as(usize, @intCast(flat_shape[0])) * @as(usize, @intCast(flat_shape[1]));
        const lctx = self.linearCtx();
        const plan = fa.o.preQuantPlan(lctx, rows, flat_shape[2], mlx.mlx_array_dtype(attn_out.*), false);
        if (plan != .none) {
            if (try attnGatePreQuant(self.s, attn_out.*, gate.*, q_gate_r.*, self.config.attn_output_gate, plan)) |qa| {
                defer qa.deinit();
                if (consume_inputs) {
                    _ = mlx.mlx_array_free(attn_out.*);
                    attn_out.* = .{};
                    if (gate.ctx != null) {
                        _ = mlx.mlx_array_free(gate.*);
                        gate.* = .{};
                    }
                    if (q_gate_r.*) |qg| {
                        _ = mlx.mlx_array_free(qg);
                        q_gate_r.* = null;
                    }
                }
                return (try fa.o.applyPreQuant(lctx, qa, &flat_shape)) orelse return error.PreQuantApplyFailed;
            }
        }
    }

    // Transpose back [B,H,S,D] -> [B,S,H,D] (view)
    const perm_back = [_]c_int{ 0, 2, 1, 3 };
    var attn_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(attn_t);
    try mlx.check(mlx.mlx_transpose_axes(&attn_t, attn_out.*, &perm_back, 4, self.s));

    // Optional output gating: multiply 4-D (strided inputs are copy-free
    // in the elementwise kernel), then flatten the CONTIGUOUS product —
    // a free view. Flattening attn_t/gate first paid two REAL Copy
    // kernels per call (reshape of a transpose/split view).
    if (self.config.attn_output_gate) {
        if (try mlx.engine.fusedChain(mlx.engine.chains.sigmoid_gate, self.s, &.{ attn_t, gate.* })) |gated_4d| {
            defer _ = mlx.mlx_array_free(gated_4d);
            var gated = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gated);
            try mlx.check(mlx.mlx_reshape(&gated, gated_4d, &flat_shape, 3, self.s));
            if (skip_output) return standinRef(gated);
            return applyAttnOutProj(self, gated, fa);
        }
        var gate_sig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gate_sig);
        try mlx.check(mlx.mlx_sigmoid(&gate_sig, gate.*, self.s));
        var gated_4d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gated_4d);
        try mlx.check(mlx.mlx_multiply(&gated_4d, attn_t, gate_sig, self.s));
        var gated = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gated);
        try mlx.check(mlx.mlx_reshape(&gated, gated_4d, &flat_shape, 3, self.s));
        if (skip_output) return standinRef(gated);
        return applyAttnOutProj(self, gated, fa);
    }

    var attn_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(attn_flat);
    try mlx.check(mlx.mlx_reshape(&attn_flat, attn_t, &flat_shape, 3, self.s));
    if (skip_output) return standinRef(attn_flat);
    return applyAttnOutProj(self, attn_flat, fa);
}

fn applyAttnOutProj(self: *Trunk, x: mlx.mlx_array, fa: *const FullAttnWeights) !mlx.mlx_array {
    var y = try self.qmatmul(x, &fa.o);
    errdefer _ = mlx.mlx_array_free(y);
    if (qwen4_state.ofConst(self).active_lora) |lora| if (lora.attn_o.present()) {
        try qwen4_common.applyStandaloneLoraInto(self.s, &y, x, lora.attn_o);
    };
    return y;
}

pub const VerifyRowsKind = enum { attention, gdn };

// Host grouping is independent of the four KV sets bound per Metal dispatch.
pub const ATTN_PROJECTED_BATCH_MAX = 16;

fn sparseSlot(self: *const Trunk, ctx: *const ForwardCtx, fa: *const FullAttnWeights) bool {
    if (fa.idx_qk_w.ctx == null) return false;
    const cfg = &self.config;
    return ctx.moe_seq_offset.* >= cfg.indexer_budget + cfg.indexer_compress_ratio - 1;
}

/// Cheap pre-filter for `qwen4AttnProjectedBatch`: reports whether a single slot with `seq_len`
/// can join an equal-width `qsa256_qsplit_slots` (dense/non-offload) or single-launch
/// `qsa256_qsplit_slab` (sparse offload) sub-batch without touching any GPU state.
pub fn qwen4AttnSlotBatchEligible(self: *const Trunk, ctx: *const ForwardCtx, fa: *const FullAttnWeights, seq_len: c_int) bool {
    if (!mlx.streamIsGpu(self.s) or qwen4_state.ofConst(self).model == null) return false;
    const cfg = &self.config;
    if (cfg.head_dim != 256) return false;
    if (qwen4Standin().attn_qsa or qwen4Standin().attn_sdpa or qwen4_common.qwen4_trace != null) return false;
    if (!qwen4_qsa_attn.qsaBatchedSlotsEnabled() or !qwen4_qsa_attn.qsaAttnKernelEnabled()) return false;
    if (fa.q_norm.ctx == null or fa.k_norm.ctx == null or self.scalars.rms_eps_arr.ctx == null) return false;
    const quant = ctx.cache.config.scheme == .affine;
    const offload_sparse = qwen4_state.ofConst(self).kv_offload != null and sparseSlot(self, ctx, fa);
    if (offload_sparse) {
        if (seq_len < 1 or seq_len > 16 or !qsaSparseAttnServes(quant, seq_len)) return false;
    } else {
        if (!quant and !qwen4_qsa_attn.bf16SlotsServe(cfg.num_attention_heads, cfg.num_key_value_heads, seq_len)) return false;
        if (seq_len < 1 or seq_len >= FUSED256_MIN_Q_LEN or !qsaSparseAttnServes(quant, seq_len)) return false;
    }
    if (ctx.batch_slots != null or ctx.batch_rope_offsets != null or qwen4_state.ctxOfConst(ctx).mrope_cos_cur != null) return false;
    if (fa.idx_qk_w.ctx != null) {
        if (cfg.indexer_compress_ratio == 0) return false;
        if (sparseSlot(self, ctx, fa) and !qwen4_qsa_gather.qsaGatherEnabled()) return false;
        // A verify block straddling the first sparse row needs the aligned solo path.
        const boundary = cfg.indexer_budget + cfg.indexer_compress_ratio - 1;
        if (ctx.moe_seq_offset.* < boundary and ctx.moe_seq_offset.* + @as(usize, @intCast(seq_len)) > boundary) return false;
    }
    return true;
}

/// Whether two already-eligible slots can share one `qwen4AttnProjectedBatch` launch.
pub fn qwen4AttnSlotsCompatible(self: *const Trunk, a: *const ForwardCtx, b: *const ForwardCtx) bool {
    return std.meta.eql(a.cache.config, b.cache.config) and
        qwen4_qsa.qsaAdaptiveNsplit(self, a) == qwen4_qsa.qsaAdaptiveNsplit(self, b);
}

/// Equal-width projected attention. Prepare each cache once, then dispatch homogeneous
/// chunks and gate contiguous projection rows together. False means no mutation.
pub fn qwen4AttnProjectedBatch(
    self: *Trunk,
    ctxs: []const *ForwardCtx,
    inputs: []const mlx.mlx_array,
    fa: *const FullAttnWeights,
    entries: []const *SSMCacheEntry,
    generations: []const u64,
    widths: []const c_int,
    offsets: []const c_int,
    layer: u32,
    projections: *const AttnVerifyInputs,
    is_prefill: bool,
    out_flat: []mlx.mlx_array,
) !bool {
    const n = inputs.len;
    if (n < 2 or n > ATTN_PROJECTED_BATCH_MAX) return false;
    if (ctxs.len != n or entries.len != n or generations.len != n or widths.len != n or offsets.len != n or out_flat.len != n) return false;
    if (!mlx.streamIsGpu(self.s) or qwen4_state.ofConst(self).model == null) return false;
    const cfg = &self.config;
    const hd: c_int = @intCast(cfg.head_dim);
    const seq_len = widths[0];
    if (!qwen4AttnSlotBatchEligible(self, ctxs[0], fa, seq_len)) return false;
    const sparse = sparseSlot(self, ctxs[0], fa);
    const ratio: c_int = @intCast(cfg.indexer_compress_ratio);
    const budget: c_int = @intCast(cfg.indexer_budget);
    const adaptive_nsplit = qwen4_qsa.qsaAdaptiveNsplit(self, ctxs[0]);
    if (projections.q.ctx == null or projections.k.ctx == null or projections.v.ctx == null) return false;
    const qsh = mlx.getShape(projections.q);
    const ksh = mlx.getShape(projections.k);
    const vsh = mlx.getShape(projections.v);
    if (qsh.len != 3 or ksh.len != 3 or vsh.len != 3) return false;
    const proj_len = @min(qsh[1], @min(ksh[1], vsh[1]));
    for (ctxs, widths, offsets) |ctx, w, off| {
        if (w != seq_len or off < 0 or off + seq_len > proj_len) return false;
        if (!qwen4AttnSlotBatchEligible(self, ctx, fa, w) or !qwen4AttnSlotsCompatible(self, ctxs[0], ctx)) return false;
        if (sparseSlot(self, ctx, fa) != sparse) return false;
    }

    const offload_rt: ?*OffloadRt = if (fa.idx_qk_w.ctx != null and !qwen4Standin().attn_qsa and hd == 256)
        qwen4_state.ofConst(self).kv_offload
    else
        null;
    if (offload_rt) |rt| if (sparse) {
        return qwen4AttnProjectedBatchOffloadSparse(
            self,
            rt,
            ctxs,
            inputs,
            fa,
            entries,
            generations,
            seq_len,
            offsets,
            layer,
            projections,
            out_flat,
        );
    };
    var offload_binds: [ATTN_PROJECTED_BATCH_MAX]?OffloadBind = @splat(null);
    if (offload_rt) |rt| {
        const seq_u: usize = @intCast(@max(seq_len, 0));
        for (ctxs, entries, 0..) |ctx, entry, i| {
            if (!needsOffloadAt(cfg, entry, layer, ctx.cache.seqLen(layer), seq_u)) continue;
            const bind = (try qwen4OffloadBindSlot(self, rt, ctx.cache, entry, layer)) orelse return false;
            if (rt.layerState(bind.req_slot, bind.layer_ord).dense_retired) return false;
            offload_binds[i] = bind;
        }
        if (!api.core_mod.dryOn()) {
            for (ctxs, 0..) |ctx, i| {
                if (offload_binds[i]) |bind| {
                    try qwen4OffloadMigrateDenseToSlab(self.s, rt, bind, ctx.cache, layer);
                }
            }
        }
    }

    const prev_gen = self.fwd_gen;
    defer self.fwd_gen = prev_gen;
    var built: usize = 0;
    errdefer for (out_flat[0..built]) |*o| {
        if (o.ctx != null) _ = mlx.mlx_array_free(o.*);
        o.* = .{ .ctx = null };
    };

    defer for (ctxs) |ctx| {
        if (qwen4_state.ctxOf(ctx).qsa_mask.ctx != null) _ = mlx.mlx_array_free(qwen4_state.ctxOf(ctx).qsa_mask);
        qwen4_state.ctxOf(ctx).qsa_mask = .{ .ctx = null };
        if (qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null) _ = mlx.mlx_array_free(qwen4_state.ctxOf(ctx).qsa_blocks);
        qwen4_state.ctxOf(ctx).qsa_blocks = .{ .ctx = null };
    };

    const h_count: c_int = @intCast(cfg.num_attention_heads);
    const kv_h: c_int = @intCast(cfg.num_key_value_heads);
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.query_pre_attn_scalar)));
    const rope_dims: c_int = @intFromFloat(@as(f32, @floatFromInt(cfg.head_dim)) * cfg.partial_rotary_factor);
    const flat_shape = [_]c_int{ 1, seq_len, h_count * hd };
    const use_yarn = self.yarnActive();
    const rope_family: usize = if (use_yarn) 1 else 0;
    const rope_base = mlx.mlx_optional_float{
        .value = cfg.rope_theta,
        .has_value = !use_yarn,
    };
    const rope_freqs: mlx.mlx_array = if (use_yarn) self.yarn.freqs.? else .{ .ctx = null };
    const rope_mscale: f32 = if (use_yarn) cfg.yarn_attention_factor else 1.0;
    const perm = [_]c_int{ 0, 2, 1, 3 };

    var q_ropes: [ATTN_PROJECTED_BATCH_MAX]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (q_ropes[0..n]) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    var gates: [ATTN_PROJECTED_BATCH_MAX]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (gates[0..n]) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    var q_gate_rs: [ATTN_PROJECTED_BATCH_MAX]?mlx.mlx_array = @splat(null);
    defer for (q_gate_rs[0..n]) |opt| {
        if (opt) |a| _ = mlx.mlx_array_free(a);
    };
    var kv_views: [ATTN_PROJECTED_BATCH_MAX]DenseKVView = undefined;
    var kv_inited: usize = 0;
    defer for (kv_views[0..kv_inited]) |*v| v.deinit();

    for (inputs, entries, generations, 0..) |input, entry, generation, i| {
        self.fwd_gen = generation;
        const ctx = ctxs[i];
        const cache_len: c_int = @intCast(ctx.moe_seq_offset.*);
        // Below budget qsaMask records keys for later sparse rows and returns before scoring.
        if (fa.idx_qk_w.ctx != null) {
            qwen4_state.ctxOf(ctx).qsa_mask = try qwen4_qsa.qsaMask(self, ctx, input, fa, entry, layer, cache_len, 0, 1, seq_len);
        }

        var values = try projections.slice(self.s, offsets[i], seq_len);
        defer values.deinit();

        var queries = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(queries);
        if (cfg.attn_output_gate) {
            const q_gate_shape = [_]c_int{ 1, seq_len, h_count, hd * 2 };
            var qgr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(qgr);
            try mlx.check(mlx.mlx_reshape(&qgr, values.q, &q_gate_shape, 4, self.s));
            var split_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(split_vec);
            try mlx.check(mlx.mlx_split(&split_vec, qgr, 2, -1, self.s));
            if (mlx.mlx_vector_array_size(split_vec) != 2) return error.UnexpectedSplitCount;
            try mlx.check(mlx.mlx_vector_array_get(&queries, split_vec, 0));
            var g_arr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(g_arr);
            try mlx.check(mlx.mlx_vector_array_get(&g_arr, split_vec, 1));
            gates[i] = g_arr;
            q_gate_rs[i] = qgr;
        } else {
            const q_shape = [_]c_int{ 1, seq_len, h_count, hd };
            try mlx.check(mlx.mlx_reshape(&queries, values.q, &q_shape, 4, self.s));
        }

        const kv_shape = [_]c_int{ 1, seq_len, kv_h, hd };
        var k_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_r);
        var v_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_r);
        try mlx.check(mlx.mlx_reshape(&k_r, values.k, &kv_shape, 4, self.s));
        try mlx.check(mlx.mlx_reshape(&v_r, values.v, &kv_shape, 4, self.s));
        var v_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_t);
        try mlx.check(mlx.mlx_transpose_axes(&v_t, v_r, &perm, 4, self.s));

        const eff_off: c_int = cache_len + (if (qwen4_state.ctxOf(ctx).mrope_pos != null) qwen4_state.ctxOf(ctx).mrope_delta else 0);
        var k_rope = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_rope);
        const angles = try self.qkAngleRowsFor(rope_family, rope_dims, rope_base, rope_freqs, eff_off, seq_len, rope_mscale);
        defer angles.deinit();
        if (try fusedQkNormRope256(self.s, q_gate_rs[i] orelse queries, k_r, fa.q_norm, fa.k_norm, angles.arr, self.scalars.rms_eps_arr, h_count, kv_h, seq_len, rope_dims)) |pair| {
            q_ropes[i] = pair[0];
            _ = mlx.mlx_array_free(k_rope);
            k_rope = pair[1];
        } else {
            const q_normed = try self.rmsNorm(queries, fa.q_norm);
            defer _ = mlx.mlx_array_free(q_normed);
            const k_normed = try self.rmsNorm(k_r, fa.k_norm);
            defer _ = mlx.mlx_array_free(k_normed);
            var q_t = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_t);
            var k_t = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_t);
            try mlx.check(mlx.mlx_transpose_axes(&q_t, q_normed, &perm, 4, self.s));
            try mlx.check(mlx.mlx_transpose_axes(&k_t, k_normed, &perm, 4, self.s));
            var qr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(qr);
            try mlx.check(mlx.mlx_fast_rope(&qr, q_t, rope_dims, false, rope_base, 1.0, eff_off, rope_freqs, self.s));
            try mlx.check(mlx.mlx_fast_rope(&k_rope, k_t, rope_dims, false, rope_base, 1.0, eff_off, rope_freqs, self.s));
            if (use_yarn) try yarnScaleQK(self, &qr, &k_rope);
            q_ropes[i] = qr;
        }
        if (offload_rt) |rt| if (offload_binds[i]) |bind| {
            const pos0_i: usize = if (api.core_mod.dryOn()) ctx.cache.seqLen(layer) else rt.layerState(bind.req_slot, bind.layer_ord).pos;
            if (seq_len <= 16) {
                const prep = try rt.prepareTailBlocks(bind.req_slot, bind.layer_ord, pos0_i, @intCast(seq_len), self.s);
                try qwen4OffloadAppendPrepared(self.s, rt, bind.req_slot, bind.layer_ord, &prep, k_rope, v_t, pos0_i);
                if (rt.isDirectLutActive()) {
                    rt.commitAppend(bind.req_slot, bind.layer_ord, pos0_i, @intCast(seq_len), 0);
                } else {
                    const append_seq = try rt.signalAppendFence();
                    rt.commitAppendFenced(bind.req_slot, bind.layer_ord, pos0_i, @intCast(seq_len), append_seq);
                }
            } else {
                try qwen4OffloadAppendChunked(self.s, rt, bind.req_slot, bind.layer_ord, k_rope, v_t, pos0_i, @intCast(seq_len), 0);
            }
        };
        kv_views[i] = try ctx.cache.updatePacked(layer, k_rope, v_t, self.s, 0);
        kv_inited = i + 1;
    }

    var blocks: [ATTN_PROJECTED_BATCH_MAX]mlx.mlx_array = @splat(.{ .ctx = null });
    const quant = ctxs[0].cache.config.scheme == .affine;
    var can_batch = true;
    for (ctxs, 0..) |ctx, i| {
        const blk = qwen4_state.ctxOf(ctx).qsa_blocks;
        const msk = qwen4_state.ctxOf(ctx).qsa_mask;
        const kv_len = kv_views[i].kShape()[2];
        if ((blk.ctx != null) != sparse or msk.ctx != null or kv_views[i].has_quant_triple != quant or (sparse and kv_len - seq_len < budget + ratio - 1)) {
            can_batch = false;
            break;
        }
        blocks[i] = blk;
    }

    while (can_batch and built < n) {
        const start = built;
        const end = start + qwen4_qsa_attn.slotsChunkFor(n - start, quant);
        const stacked_q = try Trunk.concatAxis0(self.s, q_ropes[start..end]);
        defer _ = mlx.mlx_array_free(stacked_q);
        const result = if (sparse)
            try qwen4_qsa_attn.qsaBatchedSlotsAttn(self.s, stacked_q, kv_views[start..end], blocks[start..end], ratio, attn_scale, adaptive_nsplit)
        else
            try qwen4_qsa_attn.qsaDenseAttnBatchedWith(self.s, stacked_q, kv_views[start..end], attn_scale, adaptive_nsplit);
        var batched_out = result orelse break;
        defer _ = mlx.mlx_array_free(batched_out);
        if (sparse) {
            for (ctxs[start..end]) |ctx| qwen4_state.ctxOf(ctx).qsa_arms.noteGather(seq_len);
        }
        if (self.spec.cost_trace.active) self.spec.cost_trace.attention |= 1;

        // A contiguous span exposes all gates as one strided view of the joined
        // Q projection. Avoid concatenating gates or launching sigmoid per slot.
        const contiguous = for (start + 1..end) |i| {
            if (offsets[i] != offsets[i - 1] + seq_len) break false;
        } else true;
        if (cfg.attn_output_gate and contiguous) {
            const count: c_int = @intCast(end - start);
            var span = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(span);
            try mlx.check(mlx.mlx_slice(&span, projections.q, &.{ 0, offsets[start], 0 }, 3, &.{ 1, offsets[start] + count * seq_len, qsh[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
            var pack = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(pack);
            try mlx.check(mlx.mlx_reshape(&pack, span, &.{ count, seq_len, h_count, hd * 2 }, 4, self.s));
            var gate = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gate);
            try mlx.check(mlx.mlx_slice(&gate, pack, &.{ 0, 0, 0, hd }, 4, &.{ count, seq_len, h_count, hd * 2 }, 4, &.{ 1, 1, 1, 1 }, 4, self.s));
            var no_pack: ?mlx.mlx_array = null;
            const flat = try gatedAttnTailWithGatePack(self, &batched_out, &gate, &no_pack, fa, .{ count, seq_len, flat_shape[2] }, true, false);
            defer _ = mlx.mlx_array_free(flat);
            for (start..end) |i| {
                const j: c_int = @intCast(i - start);
                var slot = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(slot);
                try mlx.check(mlx.mlx_slice(&slot, flat, &.{ j, 0, 0 }, 3, &.{ j + 1, seq_len, flat_shape[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
                out_flat[i] = slot;
                built += 1;
            }
        } else {
            for (start..end) |i| {
                const j: c_int = @intCast(i - start);
                var attn_i = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(attn_i);
                try mlx.check(mlx.mlx_slice(&attn_i, batched_out, &.{ j, 0, 0, 0 }, 4, &.{ j + 1, h_count, seq_len, hd }, 4, &.{ 1, 1, 1, 1 }, 4, self.s));
                out_flat[i] = try gatedAttnTailWithGatePack(self, &attn_i, &gates[i], &q_gate_rs[i], fa, flat_shape, true, true);
                built += 1;
            }
        }
    }
    if (built == n) return true;

    // Fallback: finish each already-prepared slot with its solo attention arm (no duplicate KV append).
    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);
    for (ctxs[built..], built..) |ctx, i| {
        const kv_view = &kv_views[i];
        const kv_len = kv_view.kShape()[2];
        var attn_out = mlx.mlx_array_new();
        defer if (attn_out.ctx != null) {
            _ = mlx.mlx_array_free(attn_out);
        };
        if (qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null or qwen4_state.ctxOf(ctx).qsa_mask.ctx != null) {
            var gathered: ?mlx.mlx_array = null;
            const qsa_ok = qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null and qwen4_state.ctxOf(ctx).qsa_mask.ctx == null;
            if (qsa_ok and qsaSparseAttnServes(kv_view.has_quant_triple, seq_len)) {
                gathered = try qsaAlignedSparseAttnWith(self.s, q_ropes[i], kv_view, qwen4_state.ctxOf(ctx).qsa_blocks, ratio, attn_scale, budget, adaptive_nsplit);
                if (self.spec.cost_trace.active and gathered != null) self.spec.cost_trace.attention |= 1;
            }
            if (gathered == null and qsa_ok and seq_len == 1) {
                gathered = try qsaDecodeGatherAttn(self.s, q_ropes[i], kv_view, qwen4_state.ctxOf(ctx).qsa_blocks, ratio, attn_scale);
                if (self.spec.cost_trace.active and gathered != null) self.spec.cost_trace.attention |= 2;
            }
            if (gathered == null and qsa_ok and seq_len >= 2 and seq_len < FUSED256_MIN_Q_LEN) {
                gathered = try qsaVerifyGatherAttn(self.s, q_ropes[i], kv_view, qwen4_state.ctxOf(ctx).qsa_blocks, ratio, attn_scale);
                if (self.spec.cost_trace.active and gathered != null) self.spec.cost_trace.attention |= 4;
            }
            if (gathered) |g| {
                qwen4_state.ctxOf(ctx).qsa_arms.noteGather(seq_len);
                _ = mlx.mlx_array_free(attn_out);
                attn_out = g;
            } else {
                qwen4_state.ctxOf(ctx).qsa_arms.note(.mask);
                try kv_view.dense(self.s);
                if (self.spec.cost_trace.active) self.spec.cost_trace.attention |= 16;
                if (qwen4_state.ctxOf(ctx).qsa_mask.ctx == null) qwen4_state.ctxOf(ctx).qsa_mask = try qsaMaskFromBlocks(self.s, qwen4_state.ctxOf(ctx).qsa_blocks, kv_len, ratio);
                if (try fusedSdpa256Masked(self.s, q_ropes[i], kv_view.k, kv_view.v, attn_scale, qwen4_state.ctxOf(ctx).qsa_mask)) |fused| {
                    _ = mlx.mlx_array_free(attn_out);
                    attn_out = fused;
                } else if (try splitMaskedSdpa256(self.s, q_ropes[i], kv_view.k, kv_view.v, attn_scale, qwen4_state.ctxOf(ctx).qsa_mask)) |split_out| {
                    _ = mlx.mlx_array_free(attn_out);
                    attn_out = split_out;
                } else {
                    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_ropes[i], kv_view.k, kv_view.v, attn_scale, "array", qwen4_state.ctxOf(ctx).qsa_mask, .{ .ctx = null }, false, self.s));
                }
            }
        } else if (try qwen4_qsa_attn.qsaDenseAttnWith(self.s, q_ropes[i], kv_view, attn_scale, adaptive_nsplit)) |out| {
            _ = mlx.mlx_array_free(attn_out);
            attn_out = out;
            if (self.spec.cost_trace.active) self.spec.cost_trace.attention |= 1;
        } else if (is_prefill) {
            try kv_view.dense(self.s);
            if (try splitCausalSdpa(self.s, q_ropes[i], kv_view.k, kv_view.v, attn_scale)) |split_out| {
                _ = mlx.mlx_array_free(attn_out);
                attn_out = split_out;
            } else {
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_ropes[i], kv_view.k, kv_view.v, attn_scale, "causal", none_mask, .{ .ctx = null }, sdpaForceFused(q_ropes[i], kv_view.k), self.s));
            }
        } else {
            try kv_view.dense(self.s);
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_ropes[i], kv_view.k, kv_view.v, attn_scale, "", none_mask, .{ .ctx = null }, false, self.s));
        }
        out_flat[i] = try gatedAttnTailWithGatePack(self, &attn_out, &gates[i], &q_gate_rs[i], fa, flat_shape, true, true);
        built = i + 1;
    }
    return true;
}

/// Dispatches projected attention for all `inputs[0..n]`, sub-batching every equal-width group
/// of `2..ATTN_PROJECTED_BATCH_MAX` compatible eligible slots into `qwen4AttnProjectedBatch` and
/// finishing any singleton or ineligible slot via solo `qwen4AttnProjected`.
/// When `is_prefill_override` is null, each slot/group derives `is_prefill = width > 1` and sets
/// `self.spec_capture_ssm = width >= 2` (matching `verifyRowsJoinedMixed`).
pub fn qwen4AttnProjectedSubBatched(
    self: *Trunk,
    ctxs: []const *ForwardCtx,
    inputs: []const mlx.mlx_array,
    fa: *const FullAttnWeights,
    entries: []const *SSMCacheEntry,
    generations: []const u64,
    widths: []const c_int,
    layer: u32,
    projections: *const AttnVerifyInputs,
    is_prefill_override: ?bool,
    out_flat: []mlx.mlx_array,
) !void {
    const n = inputs.len;
    std.debug.assert(n <= MAX_BATCH_ROWS);
    std.debug.assert(ctxs.len == n and entries.len == n and generations.len == n and widths.len == n and out_flat.len == n);
    var offsets: [MAX_BATCH_ROWS]c_int = @splat(0);
    var offset: c_int = 0;
    for (widths[0..n], 0..) |wi, i| {
        offsets[i] = offset;
        offset += wi;
    }
    const prev_cap = self.spec_capture_ssm;
    defer self.spec_capture_ssm = prev_cap;
    const prev_gen = self.fwd_gen;
    defer self.fwd_gen = prev_gen;

    var done: [MAX_BATCH_ROWS]bool = @splat(false);
    errdefer for (0..n) |k| {
        if (done[k]) {
            if (out_flat[k].ctx != null) _ = mlx.mlx_array_free(out_flat[k]);
            out_flat[k] = .{ .ctx = null };
        }
    };
    if (n >= 2) {
        const max_slots = ATTN_PROJECTED_BATCH_MAX;
        var eligible: [MAX_BATCH_ROWS]bool = @splat(false);
        for (ctxs, widths[0..n], 0..) |ctx, wi, i| {
            eligible[i] = qwen4AttnSlotBatchEligible(self, ctx, fa, wi);
        }
        for (0..n) |i| {
            if (done[i] or !eligible[i]) continue;
            const target_w = widths[i];
            const sparse = sparseSlot(self, ctxs[i], fa);
            // Set spec_capture_ssm for this width BEFORE testing qwen4AttnSlotsCompatible
            // (which reads self.spec_capture_ssm via qsaAdaptiveNsplit).
            if (is_prefill_override == null) self.spec_capture_ssm = target_w >= 2;
            var g_idx: [max_slots]usize = undefined;
            var g_ctxs: [max_slots]*ForwardCtx = undefined;
            var g_inputs: [max_slots]mlx.mlx_array = undefined;
            var g_entries: [max_slots]*SSMCacheEntry = undefined;
            var g_gens: [max_slots]u64 = undefined;
            var g_widths: [max_slots]c_int = undefined;
            var g_offsets: [max_slots]c_int = undefined;
            var g_len: usize = 0;
            for (i..n) |j| {
                if (!done[j] and eligible[j] and widths[j] == target_w and sparseSlot(self, ctxs[j], fa) == sparse and qwen4AttnSlotsCompatible(self, ctxs[i], ctxs[j])) {
                    g_idx[g_len] = j;
                    g_ctxs[g_len] = ctxs[j];
                    g_inputs[g_len] = inputs[j];
                    g_entries[g_len] = entries[j];
                    g_gens[g_len] = generations[j];
                    g_widths[g_len] = widths[j];
                    g_offsets[g_len] = offsets[j];
                    g_len += 1;
                    if (g_len == max_slots) break;
                }
            }
            if (g_len < 2) continue;
            var sub_flat: [max_slots]mlx.mlx_array = @splat(.{});
            defer for (sub_flat[0..g_len]) |v| {
                if (v.ctx != null) _ = mlx.mlx_array_free(v);
            };
            const grp_prefill = is_prefill_override orelse (target_w > 1);
            if (try qwen4AttnProjectedBatch(
                self,
                g_ctxs[0..g_len],
                g_inputs[0..g_len],
                fa,
                g_entries[0..g_len],
                g_gens[0..g_len],
                g_widths[0..g_len],
                g_offsets[0..g_len],
                layer,
                projections,
                grp_prefill,
                sub_flat[0..g_len],
            )) {
                for (0..g_len) |k| {
                    out_flat[g_idx[k]] = sub_flat[k];
                    sub_flat[k] = .{ .ctx = null };
                    done[g_idx[k]] = true;
                }
            }
        }
    }
    for (inputs, entries, generations, 0..) |input, entry, generation, i| {
        if (done[i]) continue;
        if (is_prefill_override == null) self.spec_capture_ssm = widths[i] >= 2;
        var values = try projections.slice(self.s, offsets[i], widths[i]);
        defer values.deinit();
        self.fwd_gen = generation;
        const ctx = ctxs[i];
        const slot_prefill = is_prefill_override orelse (widths[i] > 1);
        out_flat[i] = try qwen4AttnProjected(self, ctx, input, fa, entry, layer, @intCast(ctx.moe_seq_offset.*), 0, 1, widths[i], slot_prefill, &values, true);
        done[i] = true;
    }
}

/// Loop passes feed these projections back into the router. Keep the dynamic
/// joined pipeline but use the exact row chunks for unstacked banks too.
pub fn projectJoinedTrellis(self: *Trunk, x: mlx.mlx_array, lin: *const Linear) !mlx.mlx_array {
    if (qwen4_state.ofConst(self).loop) |lp| {
        if (lp.isActive()) return self.qmatmul(x, lin);
    }
    return self.qmatmulJoinedTrellis(x, lin);
}

/// Keep the stacked inputs to repeated loop passes on the solo BF16 path
/// without disabling the width-independent pipelines for joined rows.
pub fn projectJoinedStack(self: *Trunk, comptime kind: VerifyRowsKind, joined: mlx.mlx_array, w: anytype, projections: anytype) !bool {
    const stack = (if (kind == .attention) w.qkv_stack else w.qkvz_stack) orelse return true;
    const names = if (kind == .attention) .{ "q", "k", "v" } else .{ "qkv", "z" };
    const dec = self.config.trunk_quant orelse return error.TrunkQuantMissing;
    const shape = mlx.getShape(joined);
    const loop = qwen4_state.ofConst(self).loop;
    var outs: [names.len]mlx.mlx_array = undefined;
    if (shape[1] > sushi_trellis.project_rows.ROWS_NAX_BF16_MAX and loop != null and loop.?.isActive()) {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, joined, &.{ shape[1], shape[2] }, 2, self.s));
        try sushi_trellis.linear.linearSharedWith(self.s, flat, stack, dec, &outs, .{
            .rows = .{ .exact = true, .wide = true, .i8_row32 = false },
        });
        defer for (outs) |out| {
            _ = mlx.mlx_array_free(out);
        };
        inline for (names, outs) |name, out| {
            try mlx.check(mlx.mlx_reshape(&@field(projections.*, name), out, &.{ 1, shape[1], mlx.getShape(out)[1] }, 3, self.s));
        }
    } else {
        if (!try trunk_stq.sharedProject(self.s, joined, stack, dec, &outs, self.wideRows())) return false;
        inline for (names, outs) |name, out| @field(projections.*, name) = out;
    }
    return true;
}

/// `decode`: every input is one slot's single-token tick (`forwardQwen4DecodeRows`), not a verify block.
pub fn verifyRowsJoined(
    self: *Trunk,
    comptime kind: VerifyRowsKind,
    comptime decode: bool,
    inputs: []const mlx.mlx_array,
    entries: []const *SSMCacheEntry,
    ctxs: []const *ForwardCtx,
    generations: []const u64,
    layer: usize,
    w: switch (kind) {
        .attention => *const FullAttnWeights,
        .gdn => *const LinearAttnWeights,
    },
) !?[]mlx.mlx_array {
    const max_rows = qwen4_common.joinedMaxRows(self.s);
    if (inputs.len < 2 or inputs.len > @as(usize, @intCast(max_rows))) return null;
    // The joined affine kernel and the trellis rows launch both give a row its one-row bytes: one look at the group's
    // kinds, not a query per projection.
    var trellis = false;
    inline for (switch (kind) {
        .attention => .{ "q", "k", "v" },
        .gdn => .{ "qkv", "z", "a", "b" },
    }) |name| switch (@field(w, name)) {
        .affine => {},
        .trellis => trellis = true,
        else => return null,
    };
    var widths: [MAX_BATCH_ROWS]c_int = undefined;
    var total: c_int = 0;
    for (inputs, 0..) |input, i| {
        const shape = mlx.getShape(input);
        if (shape.len != 3 or shape[0] != 1 or shape[2] != @as(c_int, @intCast(self.config.hidden_size)) or shape[1] < (if (decode) 1 else 2) or shape[1] > 6) return null;
        widths[i] = shape[1];
        total += shape[1];
    }
    if (total > max_rows) return null;
    // Past the rows launch the trellis GEMM serves, in other bytes than a row's own tick.
    if (trellis and sushi_trellis.trunk.gemmRows(@intCast(total), self.wideRows())) return null;
    // Joined trellis groups run every row total through one pipeline so n=3..15 compiles nothing late.
    const joined_was = sushi_trellis.trunk.joinedRows(trellis);
    defer _ = sushi_trellis.trunk.joinedRows(joined_was);
    const vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var joined = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(joined);
    try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 1, self.s));
    var projections: switch (kind) {
        .attention => AttnVerifyInputs,
        .gdn => Trunk.GdnVerifyInputs,
    } = .{};
    defer projections.deinit();
    // A trellis part runs the call the row's solo tick runs (a stacked bank where it has one), over every row at once.
    // A stacked bank the rows outgrow would run its parts alone, in other bytes: the rows then run alone too.
    if (trellis and !try projectJoinedStack(self, kind, joined, w, &projections)) return null;
    if (kind == .gdn) {
        if (w.ab != .absent) {
            const ab_opt: ?mlx.mlx_array = if (w.ab == .trellis)
                try projectJoinedTrellis(self, joined, &w.ab)
            else
                try projectRows(self.s, decode, .gdn, joined, &w.ab, widths[0..inputs.len]);
            if (ab_opt) |ab| {
                projections.a = ab;
                projections.b = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(&projections.b, ab));
            }
        }
    }
    inline for (switch (kind) {
        .attention => .{ "q", "k", "v" },
        .gdn => .{ "qkv", "z", "a", "b" },
    }) |name| {
        if (@field(projections, name).ctx == null) @field(projections, name) = if (@field(w, name) == .trellis)
            try projectJoinedTrellis(self, joined, &@field(w, name))
        else
            try projectRows(self.s, decode, switch (kind) {
                .attention => .attention,
                .gdn => .gdn,
            }, joined, &@field(w, name), widths[0..inputs.len]) orelse return null;
    }
    // Apply stacked input LoRAs across all joined rows in ONE `loraDown` dispatch.
    if (qwen4_state.ofConst(self).active_lora) |lora| {
        switch (kind) {
            .attention => if (lora.hasAttnIn()) {
                const mid = try qwen4_common.computeStackedMid(self.s, joined, lora.attn_in_a_t);
                defer _ = mlx.mlx_array_free(mid);
                try qwen4_common.applyStackedMidUpInto(self.s, &projections.q, mid, lora.attn_q);
                try qwen4_common.applyStackedMidUpInto(self.s, &projections.k, mid, lora.attn_k);
                try qwen4_common.applyStackedMidUpInto(self.s, &projections.v, mid, lora.attn_v);
            },
            .gdn => if (lora.hasGdnIn()) {
                const hv: c_int = @intCast(self.config.linear_num_value_heads);
                if (w.ab != .absent and mlx.getShape(projections.a)[2] == 2 * hv and (lora.gdn_a.present() or lora.gdn_b.present())) {
                    const ash = mlx.getShape(projections.a);
                    var a_only = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(a_only);
                    try mlx.check(mlx.mlx_slice(&a_only, projections.a, &.{ 0, 0, 0 }, 3, &.{ ash[0], ash[1], hv }, 3, &.{ 1, 1, 1 }, 3, self.s));
                    var b_only = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(b_only);
                    try mlx.check(mlx.mlx_slice(&b_only, projections.a, &.{ 0, 0, hv }, 3, &.{ ash[0], ash[1], 2 * hv }, 3, &.{ 1, 1, 1 }, 3, self.s));
                    _ = mlx.mlx_array_free(projections.a);
                    _ = mlx.mlx_array_free(projections.b);
                    projections.a = a_only;
                    projections.b = b_only;
                }
                const mid = try qwen4_common.computeStackedMid(self.s, joined, lora.gdn_in_a_t);
                defer _ = mlx.mlx_array_free(mid);
                try qwen4_common.applyStackedMidUpInto(self.s, &projections.qkv, mid, lora.gdn_qkv);
                try qwen4_common.applyStackedMidUpInto(self.s, &projections.z, mid, lora.gdn_z);
                try qwen4_common.applyStackedMidUpInto(self.s, &projections.a, mid, lora.gdn_a);
                try qwen4_common.applyStackedMidUpInto(self.s, &projections.b, mid, lora.gdn_b);
            },
        }
    }
    var flat: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{});
    defer for (flat[0..inputs.len]) |value| {
        if (value.ctx != null) _ = mlx.mlx_array_free(value);
    };
    if (kind == .attention) {
        try qwen4AttnProjectedSubBatched(self, ctxs, inputs, w, entries, generations, widths[0..inputs.len], @intCast(layer), &projections, !decode, flat[0..inputs.len]);
    } else {
        try qwen4_gdn.gatedDeltaNetProjectedSubBatched(self, inputs, w, entries, generations, widths[0..inputs.len], layer, &projections, !decode, flat[0..inputs.len]);
    }
    const out: *const Linear = switch (kind) {
        .attention => &w.o,
        .gdn => &w.out,
    };
    const flat_vec = mlx.mlx_vector_array_new_data(&flat, inputs.len);
    defer _ = mlx.mlx_vector_array_free(flat_vec);
    var joined_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(joined_flat);
    try mlx.check(mlx.mlx_concatenate_axis(&joined_flat, flat_vec, 1, self.s));
    var projected = if (out.* == .trellis) try projectJoinedTrellis(self, joined_flat, out) else try projectRows(self.s, decode, kind, joined_flat, out, widths[0..inputs.len]);
    defer if (projected) |value| {
        _ = mlx.mlx_array_free(value);
    };
    const out_lora: ?qwen4_common.LoraGpuPair = if (qwen4_state.ofConst(self).active_lora) |l| switch (kind) {
        .attention => if (l.attn_o.present()) l.attn_o else null,
        .gdn => if (l.gdn_out.present()) l.gdn_out else null,
    } else null;
    if (projected != null) if (out_lora) |pair| {
        try qwen4_common.applyStandaloneLoraInto(self.s, &projected.?, joined_flat, pair);
    };
    const result = try self.allocator.alloc(mlx.mlx_array, inputs.len);
    var built: usize = 0;
    errdefer {
        for (result[0..built]) |value| _ = mlx.mlx_array_free(value);
        self.allocator.free(result);
    }
    var offset: c_int = 0;
    for (inputs, 0..) |_, i| {
        if (projected) |value| {
            result[i] = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(result[i]);
            try mlx.check(mlx.mlx_slice(&result[i], value, &.{ 0, offset, 0 }, 3, &.{ 1, offset + widths[i], mlx.getShape(value)[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
        } else {
            var y = try self.qmatmul(flat[i], out);
            errdefer _ = mlx.mlx_array_free(y);
            if (out_lora) |pair| try qwen4_common.applyStandaloneLoraInto(self.s, &y, flat[i], pair);
            result[i] = y;
        }
        built += 1;
        offset += widths[i];
    }
    if (trellis) qwen4_common.trellis_rows_joined +%= 1;
    if (!decode) switch (kind) {
        .attention => {
            qwen4_common.mtp_verify_attn_rows_calls +%= 1;
            if (projected != null) qwen4_common.mtp_verify_attn_output_calls +%= 1;
        },
        .gdn => {
            qwen4_common.mtp_verify_gdn_rows_calls +%= 1;
            if (projected != null) qwen4_common.mtp_verify_gdn_output_calls +%= 1;
        },
    };
    const Once = struct {
        const tag = kind;
        const mode = decode;
        var logged = false;
    };
    if (!Once.logged) {
        Once.logged = true;
        log.info("[batched] " ++ switch (kind) {
            .attention => "attention",
            .gdn => "GDN",
        } ++ (if (decode) " decode-row projections engaged (slots={d})\n" else " verify projections engaged (slots={d})\n"), .{inputs.len});
    }
    return result;
}

pub fn attnDecodeRows(self: *Trunk, inputs: []const mlx.mlx_array, entries: []const *SSMCacheEntry, ctxs: []const *ForwardCtx, generations: []const u64, layer: usize, fa: *const FullAttnWeights) !?[]mlx.mlx_array {
    return verifyRowsJoined(self, .attention, true, inputs, entries, ctxs, generations, layer, fa);
}

pub fn attnVerifyRows(self: *Trunk, inputs: []const mlx.mlx_array, entries: []const *SSMCacheEntry, ctxs: []const *ForwardCtx, generations: []const u64, layer: usize, fa: *const FullAttnWeights) !?[]mlx.mlx_array {
    return verifyRowsJoined(self, .attention, false, inputs, entries, ctxs, generations, layer, fa);
}

pub fn projectRows(s: mlx.mlx_stream, comptime decode: bool, comptime kind: VerifyRowsKind, x: mlx.mlx_array, lin: *const Linear, widths: []const c_int) !?mlx.mlx_array {
    const pk: VerifyProjectionKind = switch (kind) {
        .attention => .attention,
        .gdn => .gdn,
    };
    const a = switch (lin.*) {
        .affine => |a| a,
        else => return null,
    };
    return if (decode) decodeRowsProjection(s, x, a.w, a.s, a.b, widths) else verifyJoinedProjection(s, x, a.w, a.s, a.b, widths, pk);
}

pub fn gdnDecodeRows(self: *Trunk, inputs: []const mlx.mlx_array, entries: []const *SSMCacheEntry, generations: []const u64, layer: usize, la: *const LinearAttnWeights) !?[]mlx.mlx_array {
    return verifyRowsJoined(self, .gdn, true, inputs, entries, &.{}, generations, layer, la);
}

pub fn gdnVerifyRows(self: *Trunk, inputs: []const mlx.mlx_array, entries: []const *SSMCacheEntry, generations: []const u64, layer: usize, la: *const LinearAttnWeights) !?[]mlx.mlx_array {
    return verifyRowsJoined(self, .gdn, false, inputs, entries, &.{}, generations, layer, la);
}

// ── GatedDeltaNet (linear attention layers) ──

pub fn gatedDeltaNet(
    self: *Trunk,
    x: mlx.mlx_array,
    la: *const LinearAttnWeights,
    ssm: *SSMCacheEntry,
    layer_idx: usize,
    batch: c_int,
    seq_len: c_int,
    is_prefill: bool,
) !mlx.mlx_array {
    return qwen4_gdn.gatedDeltaNetProjected(self, x, la, ssm, layer_idx, batch, seq_len, is_prefill, null, false);
}

// ── SSD KV-Offload Single-Slot & Batched Helpers ─────────────────────────────────────────────────

const OffloadRt = @typeInfo(@typeInfo(@FieldType(qwen4_state.State, "kv_offload")).optional.child).pointer.child;

const OffloadBind = struct {
    req_slot: u8 = 0,
    layer_ord: u8 = 0,
};

const qwen4_offload_vtable: qwen4_qsa.OffloadVTable = .{
    .truncate = OffloadRt.truncateCallback,
    .release = OffloadRt.releaseCallback,
};

/// Token length below which `--kv-offload on` stays purely on dense KV (zero slab binding,
/// per-step slab mirror-append, or teardown `.kvp` hash/snapshot). Dense KV is pre-allocated up to
/// `min(end_tokens, indexer_budget + ratio)` in `qwen4_store.reserveFor`, and
/// `qwen4OffloadMigrateDenseToSlab` migrates `0..pos0` once when a sequence crosses this limit —
/// safely before sparse QSA activates at `budget + ratio`.
/// MTP head (`is_mtp == true`) crosses 64 tokens later than trunk so trunk is always bound first
/// (matching `bindSlotForMtp` deterministically by `trunk_key` under multi-slot concurrency).
pub fn offloadDeferTokens(cfg: *const trunk_mod.ModelConfig, is_mtp: bool) usize {
    if (std.c.getenv("SUSHI_KV_OFFLOAD_BENCH_HYDRATE_TOKENS")) |raw| {
        const s = std.mem.sliceTo(raw, 0);
        if (s.len > 0 and !std.mem.eql(u8, s, "0")) return 256;
    }
    const budget: usize = cfg.indexer_budget;
    if (budget == 0) return 256;
    const margin: usize = if (is_mtp) 64 else 128;
    return budget -| margin;
}

/// Whether a QSA layer entry at `(pos0, seq_len)` needs an offload slab slot.
/// Short requests (`pos0 + seq_len <= offloadDeferTokens(cfg, is_mtp)`) stay dense even when
/// `max_tokens` reserves a large `end_rows`. A bound entry always stays bound, including after rollback.
pub fn needsOffloadAt(
    cfg: *const trunk_mod.ModelConfig,
    entry: *const SSMCacheEntry,
    layer: u32,
    pos0: usize,
    seq_len: usize,
) bool {
    const acc = qwen4_qsa.qsaAccelConst(entry);
    if (api.core_mod.dryOn() or acc.offload_bound) return true;
    const is_mtp = cfg.num_hidden_layers > 0 and layer == cfg.num_hidden_layers;
    const limit = offloadDeferTokens(cfg, is_mtp);
    return pos0 +| seq_len > limit;
}

// Short warmups stay dense until their reservation grows. A bound entry always
// keeps its slot, including after rollback.
pub fn needsOffload(entry: *const SSMCacheEntry) bool {
    const acc = qwen4_qsa.qsaAccelConst(entry);
    return api.core_mod.dryOn() or acc.offload_bound or acc.end_rows == 0 or acc.end_rows > 256;
}

// A short peer must never send an already-retired sparse history back to dense KV.
fn batchNeedsOffload(cfg: *const trunk_mod.ModelConfig, slots: []const *ForwardCtx, layer: u32, seq_len: usize) bool {
    for (slots) |sc| {
        if (needsOffloadAt(cfg, qwen4_qsa.qsaSlotEntry(sc, layer), layer, sc.cache.seqLen(layer), seq_len)) return true;
    }
    return false;
}

fn qwen4OffloadBindSlot(
    self: *const Trunk,
    rt: *OffloadRt,
    cache: *KVCache,
    entry: *SSMCacheEntry,
    layer: u32,
) !?OffloadBind {
    const acc = qwen4_qsa.qsaAccel(entry);
    if (acc.offload_bound and acc.offload_ctx == @as(?*anyopaque, @ptrCast(rt))) {
        return .{ .req_slot = acc.offload_slot, .layer_ord = acc.offload_ord };
    }
    const cfg = &self.config;
    const layer_ord: u8 = if (layer == cfg.num_hidden_layers)
        (rt.mtp_layer_ord orelse return null)
    else if (cache.entries.len < cfg.num_hidden_layers)
        return null // Extra loop passes retain their own dense KV and checkpoints.
    else
        OffloadRt.trunkOrdinal(cfg, layer) orelse return null;
    if (layer_ord >= rt.offloaded_layers) return null;
    if (api.core_mod.dryOn()) return .{ .req_slot = 0, .layer_ord = layer_ord };
    const req_slot = if (layer == cfg.num_hidden_layers)
        try rt.bindSlotForMtp(qwen4_state.ofConst(self).mtpCacheKey(cache))
    else
        try rt.bindSlotForKey(@intFromPtr(cache));
    acc.bindOffload(@ptrCast(rt), &qwen4_offload_vtable, req_slot, layer_ord);
    rt.markLayerBound(req_slot, layer_ord);
    return .{ .req_slot = req_slot, .layer_ord = layer_ord };
}

/// One-time dense->slab migration when a request that started under `warmup_skip_cap` later grows
/// and binds an offload slot for the first time (`st.pos == 0` while dense `cache` holds `offset > 0`).
fn qwen4OffloadMigrateDenseToSlab(
    s: mlx.mlx_stream,
    rt: *OffloadRt,
    bind: OffloadBind,
    cache: *KVCache,
    layer: u32,
) !void {
    const st = rt.layerState(bind.req_slot, bind.layer_ord);
    if (st.pos != 0 or layer >= cache.entries.len) return;
    const ent = &cache.entries[layer];
    if (!ent.initialized or ent.offset == 0) return;
    const owned_wide = mlx.engine.widePhase();
    defer owned_wide.end();
    var dv = try cache.denseView(layer, s);
    defer dv.deinit();
    const kv_len: usize = @intCast(mlx.getShape(dv.k)[2]);
    if (kv_len == 0) return;
    try qwen4OffloadAppendChunked(s, rt, bind.req_slot, bind.layer_ord, dv.k, dv.v, 0, kv_len, 0);
}

fn qwen4OffloadAppendPrepared(
    s: mlx.mlx_stream,
    rt: *OffloadRt,
    req_slot: u8,
    layer_ord: u8,
    prep: *const OffloadRt.Prepared,
    k_in: mlx.mlx_array,
    v_in: mlx.mlx_array,
    pos0: usize,
) !void {
    _ = req_slot;
    const n_blks: usize = prep.n_blks;
    if (n_blks == 0) return;
    const tp_shape = [_]c_int{@intCast(n_blks)};
    const tp_arr = try api.newData(prep.phys[0..n_blks].ptr, &tp_shape, .int32);
    defer api.free(tp_arr);
    const layout = rt.layoutFor(layer_ord);
    const pool_view = try rt.slabPoolForDispatch();
    defer pool_view.deinit();
    try qwen4_qsa_gather.appendKvSlab(
        s,
        layout.metaHeader(0, @intCast(rt.n_slabs)),
        layout.bits,
        @intCast(layout.ratio),
        pool_view.arr,
        tp_arr,
        k_in,
        v_in,
        @intCast(pos0),
        @intCast(prep.first_blk),
    );
}

fn qwen4OffloadAppendChunked(
    s: mlx.mlx_stream,
    rt: *OffloadRt,
    req_slot: u8,
    layer_ord: u8,
    k_in: mlx.mlx_array,
    v_in: mlx.mlx_array,
    pos0: usize,
    total_t: usize,
    ready_seq: u64,
) !void {
    const sh = mlx.getShape(k_in);
    const layout = rt.layoutFor(layer_ord);
    const frame_cap: usize = @min(@as(usize, OffloadRt.tail_frames_max) - 2, @max(@as(usize, rt.n_slabs) / 8, 8));
    const max_blks_by_frames: usize = frame_cap * @as(usize, layout.blocks_per_slab);
    const max_blks: usize = @min(@as(usize, OffloadRt.tail_blocks_max) - 1, max_blks_by_frames);
    const max_chunk: usize = @max(max_blks * @as(usize, layout.ratio), layout.ratio);
    var off: usize = 0;
    while (off < total_t) {
        const chunk = @min(total_t - off, max_chunk);
        const prep = try rt.prepareTailBlocks(req_slot, layer_ord, pos0 + off, chunk, s);
        if (off == 0 and chunk == total_t) {
            try qwen4OffloadAppendPrepared(s, rt, req_slot, layer_ord, &prep, k_in, v_in, pos0);
        } else {
            const st = [_]c_int{ 0, 0, @intCast(off), 0 };
            const sp = [_]c_int{ sh[0], sh[1], @intCast(off + chunk), sh[3] };
            const sd = [_]c_int{ 1, 1, 1, 1 };
            var kc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(kc);
            var vc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(vc);
            try mlx.check(mlx.mlx_slice(&kc, k_in, &st, 4, &sp, 4, &sd, 4, s));
            try mlx.check(mlx.mlx_slice(&vc, v_in, &st, 4, &sp, 4, &sd, 4, s));
            try qwen4OffloadAppendPrepared(s, rt, req_slot, layer_ord, &prep, kc, vc, pos0 + off);
        }
        if (ready_seq != 0) {
            rt.commitAppend(req_slot, layer_ord, pos0 + off, chunk, ready_seq);
        } else if (rt.isDirectLutActive()) {
            rt.commitAppend(req_slot, layer_ord, pos0 + off, chunk, 0);
        } else {
            const append_seq = try rt.signalAppendFence();
            rt.commitAppendFenced(req_slot, layer_ord, pos0 + off, chunk, append_seq);
        }
        off += chunk;
    }
}

fn qwen4OffloadDispatchSlabAttn(
    self: *Trunk,
    ctx: *ForwardCtx,
    rt: *OffloadRt,
    layer_ord: u8,
    q_rope: mlx.mlx_array,
    phys_blocks: mlx.mlx_array,
    tail_phys: mlx.mlx_array,
    tile_union: ?*const qwen4_qsa_gather.QsaTileUnionResult,
    logical_kL: i32,
    seq_len: c_int,
    attn_scale: f32,
) !mlx.mlx_array {
    const layout = rt.layoutFor(layer_ord);
    const meta = layout.metaHeader(logical_kL, @intCast(rt.n_slabs));
    const ratio: c_int = @intCast(layout.ratio);
    const pool_view = try rt.slabPoolForDispatch();
    defer pool_view.deinit();
    if (tile_union) |tu| {
        if (try qwen4_qsa_gather.gatherQsa256TiledSlab(self.s, q_rope, pool_view.arr, attn_scale, tu, phys_blocks, meta, layout.bits, ratio)) |out| {
            qwen4_state.ctxOf(ctx).qsa_arms.noteGather(seq_len);
            return out;
        }
        return error.MetalKernelCompileFailed;
    }
    const qs = mlx.getShape(q_rope);
    const h_kv: c_int = @intCast(layout.hkv);
    const gqa: c_int = @divTrunc(qs[1], h_kv);
    if (qsaSparseAttnServes(layout.isQuant(), seq_len)) {
        const nsg: c_int = @divTrunc(gqa + 7, 8);
        const nsplit = if (qwen4_qsa.qsaAdaptiveNsplit(self, ctx))
            qwen4_qsa_attn.qsaAttnNSplitFor(seq_len, h_kv)
        else
            qwen4_qsa_attn.qsaAttnNSplit();
        const nsgt = qwen4_qsa_attn.qsaAttnSimdgroups(seq_len, h_kv, nsg, nsplit);
        const key: trunk_mod.QsaAttnCfgKey = .{
            .q_shape = trunk_mod.ShapeKey.from(qs),
            .h_kv = h_kv,
            .dv = 256,
            .bits = if (layout.isQuant()) layout.bits else 8,
            .gs = 64,
            .quant = layout.isQuant(),
            .sparse = true,
            .nsg = nsg,
            .nsgt = nsgt,
            .nsplit = nsplit,
            .bk = qwen4_qsa_attn.qsaAttnBk(),
            .ratio = ratio,
            .dtype = .bfloat16,
        };
        if (try attn_kernels.splitKAttnSlabDispatch(self.s, q_rope, pool_view.arr, phys_blocks, tail_phys, meta, attn_scale, key)) |out| {
            qwen4_state.ctxOf(ctx).qsa_arms.noteGather(seq_len);
            return out;
        }
    }
    if (try qwen4_qsa_gather.gatherQsa256Slab(self.s, q_rope, pool_view.arr, attn_scale, phys_blocks, tail_phys, meta, layout.bits, ratio)) |out| {
        qwen4_state.ctxOf(ctx).qsa_arms.noteGather(seq_len);
        return out;
    }
    return error.MetalKernelCompileFailed;
}

/// Single-launch multi-slot (`bn = 2..64`) slab-backed split-K QSA attention + merge.
/// Shares one `slab_pool` buffer across all slots (6 inputs + 2 outputs = 8 Metal buffers regardless
/// of slot count, bypassing Metal's 31-buffer cap). Geometry-free across `qwen4_moe` (gqa=8) and
/// `qwen4_exp` (gqa=12).
fn qwen4OffloadDispatchSlabAttnBatched(
    self: *Trunk,
    ctxs: []const *ForwardCtx,
    rt: *OffloadRt,
    layer_ord: u8,
    q_stacked: mlx.mlx_array,
    phys_arrs: []const mlx.mlx_array,
    tail_arrs: []const mlx.mlx_array,
    logical_kLs: []const i32,
    seq_len: c_int,
    attn_scale: f32,
) !?mlx.mlx_array {
    const bn = ctxs.len;
    if (bn < 2 or bn > MAX_BATCH_ROWS or phys_arrs.len != bn or tail_arrs.len != bn or logical_kLs.len != bn) return null;
    const layout = rt.layoutFor(layer_ord);
    if (!qsaSparseAttnServes(layout.isQuant(), seq_len)) return null;
    const kb0 = mlx.getShape(phys_arrs[0])[2];
    for (phys_arrs[1..]) |p| {
        if (mlx.getShape(p)[2] != kb0) return null;
    }
    var max_kL: i32 = logical_kLs[0];
    for (logical_kLs[1..]) |kl| max_kL = @max(max_kL, kl);
    const meta_hdr = layout.metaHeader(max_kL, @intCast(rt.n_slabs));
    const ratio: c_int = @intCast(layout.ratio);
    const pool_view = try rt.slabPoolForDispatch();
    defer pool_view.deinit();

    const qs = mlx.getShape(q_stacked);
    const h_kv: c_int = @intCast(layout.hkv);
    const gqa: c_int = @divTrunc(qs[1], h_kv);
    const nsg: c_int = @divTrunc(gqa + 7, 8);
    const nsplit = if (qwen4_qsa.qsaAdaptiveNsplit(self, ctxs[0]))
        qwen4_qsa_attn.qsaAttnNSplitFor(seq_len, h_kv)
    else
        qwen4_qsa_attn.qsaAttnNSplit();
    const total_q_rows: c_int = @as(c_int, @intCast(bn)) * seq_len;
    const nsgt = qwen4_qsa_attn.qsaAttnSimdgroups(total_q_rows, h_kv, nsg, nsplit);
    const key: trunk_mod.QsaAttnCfgKey = .{
        .q_shape = trunk_mod.ShapeKey.from(qs),
        .h_kv = h_kv,
        .dv = 256,
        .bits = if (layout.isQuant()) layout.bits else 8,
        .gs = 64,
        .quant = layout.isQuant(),
        .sparse = true,
        .nsg = nsg,
        .nsgt = nsgt,
        .nsplit = nsplit,
        .bk = qwen4_qsa_attn.qsaAttnBk(),
        .ratio = ratio,
        .dtype = .bfloat16,
    };

    const phys_stacked = try Trunk.concatAxis0(self.s, phys_arrs);
    defer _ = mlx.mlx_array_free(phys_stacked);
    const tail_stacked = try Trunk.concatAxis0(self.s, tail_arrs);
    defer _ = mlx.mlx_array_free(tail_stacked);

    const out = (try attn_kernels.splitKAttnSlabBatchedDispatch(
        self.s,
        q_stacked,
        pool_view.arr,
        phys_stacked,
        tail_stacked,
        meta_hdr,
        logical_kLs,
        attn_scale,
        key,
    )) orelse return null;
    for (ctxs) |c| qwen4_state.ctxOf(c).qsa_arms.noteGather(seq_len);
    return out;
}

/// Equal-width joined-rows sparse offload attention: runs indexer + tail prep for all `n` slots,
/// schedules ONE shared async resolve (in Split-CB spill mode) behind all `n` slots' fused QK-norm
/// + RoPE + `appendKvSlab`, waits ONCE, then dispatches ONE single `qsplit_slab` + `qmerge` +
/// `gatedAttnTailWithGatePack` across all `2..16` slots.
fn qwen4AttnProjectedBatchOffloadSparse(
    self: *Trunk,
    rt: *OffloadRt,
    ctxs: []const *ForwardCtx,
    inputs: []const mlx.mlx_array,
    fa: *const FullAttnWeights,
    entries: []const *SSMCacheEntry,
    generations: []const u64,
    seq_len: c_int,
    offsets: []const c_int,
    layer: u32,
    projections: *const AttnVerifyInputs,
    out_flat: []mlx.mlx_array,
) !bool {
    const n = ctxs.len;
    if (n < 2 or n > ATTN_PROJECTED_BATCH_MAX or seq_len < 1 or seq_len > 16) return false;
    const cfg = &self.config;
    const layer_ord: u8 = if (layer == cfg.num_hidden_layers)
        (rt.mtp_layer_ord orelse return false)
    else if (ctxs[0].cache.entries.len < cfg.num_hidden_layers)
        return false
    else
        OffloadRt.trunkOrdinal(cfg, layer) orelse return false;
    if (layer_ord >= rt.offloaded_layers) return false;
    const layout = rt.layoutFor(layer_ord);
    if (!qsaSparseAttnServes(layout.isQuant(), seq_len)) return false;

    var binds: [ATTN_PROJECTED_BATCH_MAX]OffloadBind = undefined;
    for (ctxs, entries, 0..) |ctx, entry, i| {
        binds[i] = (try qwen4OffloadBindSlot(self, rt, ctx.cache, entry, layer)) orelse return false;
        if (binds[i].layer_ord != layer_ord) return false;
    }
    if (!api.core_mod.dryOn()) {
        for (ctxs, 0..) |ctx, i| {
            try qwen4OffloadMigrateDenseToSlab(self.s, rt, binds[i], ctx.cache, layer);
        }
    }

    const prev_gen = self.fwd_gen;
    defer self.fwd_gen = prev_gen;
    var built: usize = 0;
    errdefer for (out_flat[0..built]) |*o| {
        if (o.ctx != null) _ = mlx.mlx_array_free(o.*);
        o.* = .{ .ctx = null };
    };
    defer for (ctxs) |ctx| {
        if (qwen4_state.ctxOf(ctx).qsa_mask.ctx != null) _ = mlx.mlx_array_free(qwen4_state.ctxOf(ctx).qsa_mask);
        qwen4_state.ctxOf(ctx).qsa_mask = .{ .ctx = null };
        if (qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null) _ = mlx.mlx_array_free(qwen4_state.ctxOf(ctx).qsa_blocks);
        qwen4_state.ctxOf(ctx).qsa_blocks = .{ .ctx = null };
    };

    const hd: c_int = @intCast(cfg.head_dim);
    const h_count: c_int = @intCast(cfg.num_attention_heads);
    const kv_h: c_int = @intCast(cfg.num_key_value_heads);
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.query_pre_attn_scalar)));
    const rope_dims: c_int = @intFromFloat(@as(f32, @floatFromInt(cfg.head_dim)) * cfg.partial_rotary_factor);
    const flat_shape = [_]c_int{ 1, seq_len, h_count * hd };
    const ratio: c_int = @intCast(cfg.indexer_compress_ratio);
    const qsh = mlx.getShape(projections.q);
    const use_yarn = self.yarnActive();
    const rope_family: usize = if (use_yarn) 1 else 0;
    const rope_base = mlx.mlx_optional_float{ .value = cfg.rope_theta, .has_value = !use_yarn };
    const rope_freqs: mlx.mlx_array = if (use_yarn) self.yarn.freqs.? else .{ .ctx = null };
    const rope_mscale: f32 = if (use_yarn) cfg.yarn_attention_factor else 1.0;
    const perm = [_]c_int{ 0, 2, 1, 3 };

    // Phase 1: run QSA indexer + prepareTailBlocks across all `n` slots, then overlap ONE shared
    // Split-CB resolve (when active) behind all `n` slots' RoPE + appendKvSlab.
    var pos0s: [ATTN_PROJECTED_BATCH_MAX]usize = undefined;
    var kLs: [ATTN_PROJECTED_BATCH_MAX]i32 = undefined;
    var preps: [ATTN_PROJECTED_BATCH_MAX]OffloadRt.Prepared = undefined;
    var reqs: [ATTN_PROJECTED_BATCH_MAX]OffloadRt.Req = undefined;
    var n_reqs: usize = 0;
    var req_entries: usize = 0;
    var req_tail_rows: usize = 0;
    var all_sparse_blocks = true;
    for (ctxs, inputs, entries, generations, 0..) |ctx, input, entry, generation, i| {
        self.fwd_gen = generation;
        const bind = binds[i];
        const st = rt.layerState(bind.req_slot, bind.layer_ord);
        const pos0_i: usize = if (api.core_mod.dryOn()) ctx.cache.seqLen(layer) else st.pos;
        pos0s[i] = pos0_i;
        kLs[i] = @intCast(pos0_i + @as(usize, @intCast(seq_len)));
        const cache_len: c_int = @intCast(ctx.moe_seq_offset.*);
        qwen4_state.ctxOf(ctx).qsa_mask = try qwen4_qsa.qsaMask(self, ctx, input, fa, entry, layer, cache_len, 0, 1, seq_len);
        try ensureSlabBlocks(self, ctx, st.dense_retired, pos0_i, seq_len);
        preps[i] = try rt.prepareTailBlocks(bind.req_slot, bind.layer_ord, pos0_i, @intCast(seq_len), self.s);
        if (qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null) {
            const bsh = mlx.getShape(qwen4_state.ctxOf(ctx).qsa_blocks);
            const r_rows: usize = @intCast(bsh[1]);
            const r_cols: usize = @intCast(bsh[2]);
            req_entries += r_rows * r_cols;
            req_tail_rows += r_rows;
            reqs[n_reqs] = .{
                .req_slot = bind.req_slot,
                .layer_ord = bind.layer_ord,
                .kind = .rows,
                .rows = @intCast(r_rows),
                .cols = @intCast(r_cols),
                .logical_kL = @intCast(kLs[i]),
                .blocks_arr = qwen4_state.ctxOf(ctx).qsa_blocks,
            };
            n_reqs += 1;
        } else {
            all_sparse_blocks = false;
        }
    }

    var resolved: ?OffloadRt.Resolved = null;
    defer if (resolved) |*rw| rw.deinit();
    const use_direct_lut = rt.isDirectLutActive();
    if (!use_direct_lut and all_sparse_blocks and n_reqs == n and
        req_entries <= rt.entries_per_window and req_tail_rows <= rt.max_tail_rows_per_window)
    {
        resolved = try rt.scheduleResolve(reqs[0..n_reqs]);
    }

    // Phase 2: fused QK-norm + RoPE + appendKvSlab + advanceSlabCache for all `n` slots.
    var q_ropes: [ATTN_PROJECTED_BATCH_MAX]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (q_ropes[0..n]) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    var gates: [ATTN_PROJECTED_BATCH_MAX]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (gates[0..n]) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    var q_gate_rs: [ATTN_PROJECTED_BATCH_MAX]?mlx.mlx_array = @splat(null);
    defer for (q_gate_rs[0..n]) |opt| {
        if (opt) |a| _ = mlx.mlx_array_free(a);
    };
    for (ctxs, 0..) |ctx, i| {
        const cache_len: c_int = @intCast(ctx.moe_seq_offset.*);
        var values = try projections.slice(self.s, offsets[i], seq_len);
        defer values.deinit();

        var queries = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(queries);
        if (cfg.attn_output_gate) {
            const q_gate_shape = [_]c_int{ 1, seq_len, h_count, hd * 2 };
            var qgr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(qgr);
            try mlx.check(mlx.mlx_reshape(&qgr, values.q, &q_gate_shape, 4, self.s));
            var split_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(split_vec);
            try mlx.check(mlx.mlx_split(&split_vec, qgr, 2, -1, self.s));
            if (mlx.mlx_vector_array_size(split_vec) != 2) return error.UnexpectedSplitCount;
            try mlx.check(mlx.mlx_vector_array_get(&queries, split_vec, 0));
            var g_arr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(g_arr);
            try mlx.check(mlx.mlx_vector_array_get(&g_arr, split_vec, 1));
            gates[i] = g_arr;
            q_gate_rs[i] = qgr;
        } else {
            const q_shape = [_]c_int{ 1, seq_len, h_count, hd };
            try mlx.check(mlx.mlx_reshape(&queries, values.q, &q_shape, 4, self.s));
        }

        const kv_shape = [_]c_int{ 1, seq_len, kv_h, hd };
        var k_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_r);
        var v_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_r);
        try mlx.check(mlx.mlx_reshape(&k_r, values.k, &kv_shape, 4, self.s));
        try mlx.check(mlx.mlx_reshape(&v_r, values.v, &kv_shape, 4, self.s));
        var v_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_t);
        try mlx.check(mlx.mlx_transpose_axes(&v_t, v_r, &perm, 4, self.s));

        const eff_off: c_int = cache_len + (if (qwen4_state.ctxOf(ctx).mrope_pos != null) qwen4_state.ctxOf(ctx).mrope_delta else 0);
        var k_rope = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_rope);
        const angles = try self.qkAngleRowsFor(rope_family, rope_dims, rope_base, rope_freqs, eff_off, seq_len, rope_mscale);
        defer angles.deinit();
        if (try fusedQkNormRope256(self.s, q_gate_rs[i] orelse queries, k_r, fa.q_norm, fa.k_norm, angles.arr, self.scalars.rms_eps_arr, h_count, kv_h, seq_len, rope_dims)) |pair| {
            q_ropes[i] = pair[0];
            _ = mlx.mlx_array_free(k_rope);
            k_rope = pair[1];
        } else {
            const q_normed = try self.rmsNorm(queries, fa.q_norm);
            defer _ = mlx.mlx_array_free(q_normed);
            const k_normed = try self.rmsNorm(k_r, fa.k_norm);
            defer _ = mlx.mlx_array_free(k_normed);
            var q_t = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_t);
            var k_t = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_t);
            try mlx.check(mlx.mlx_transpose_axes(&q_t, q_normed, &perm, 4, self.s));
            try mlx.check(mlx.mlx_transpose_axes(&k_t, k_normed, &perm, 4, self.s));
            var qr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(qr);
            try mlx.check(mlx.mlx_fast_rope(&qr, q_t, rope_dims, false, rope_base, 1.0, eff_off, rope_freqs, self.s));
            try mlx.check(mlx.mlx_fast_rope(&k_rope, k_t, rope_dims, false, rope_base, 1.0, eff_off, rope_freqs, self.s));
            if (use_yarn) try yarnScaleQK(self, &qr, &k_rope);
            q_ropes[i] = qr;
        }

        const bind = binds[i];
        try qwen4OffloadAppendPrepared(self.s, rt, bind.req_slot, bind.layer_ord, &preps[i], k_rope, v_t, pos0s[i]);
        const st = rt.layerState(bind.req_slot, bind.layer_ord);
        try advanceSlabCache(self, ctx.cache, layer, &st.dense_retired, pos0s[i], k_rope, v_t);
    }

    // Phase 3: ONE shared wait (spill mode) or per-slot GPU LUT remap (Direct LUT), then ONE
    // single-launch batched `qsplit_slab` + `qmerge` + fused `gatedAttnTailWithGatePack`.
    var phys_arrs: [ATTN_PROJECTED_BATCH_MAX]mlx.mlx_array = @splat(.{ .ctx = null });
    var tail_arrs: [ATTN_PROJECTED_BATCH_MAX]mlx.mlx_array = @splat(.{ .ctx = null });
    var remaps: [ATTN_PROJECTED_BATCH_MAX]?qwen4_qsa_gather.LutRemapResult = @splat(null);
    defer for (&remaps) |*rm| {
        if (rm.*) |*r| r.deinit();
    };
    var ready_seq: u64 = 0;
    var can_single_launch = all_sparse_blocks;
    if (resolved) |*rw| {
        try rt.waitReady(rw.seq);
        ready_seq = rw.seq;
        for (0..n) |i| {
            phys_arrs[i] = rw.phys_arrs[i];
            tail_arrs[i] = rw.tail_arrs[i];
        }
    } else if (use_direct_lut and all_sparse_blocks) {
        for (ctxs, 0..) |ctx, i| {
            const bind = binds[i];
            const lut_view = try rt.pageLutForDispatch(bind.req_slot, bind.layer_ord);
            defer lut_view.deinit();
            remaps[i] = try qwen4_qsa_gather.remapSlabLut(
                self.s,
                qwen4_state.ctxOf(ctx).qsa_blocks,
                lut_view.arr,
                kLs[i],
                ratio,
                layout.blocks_per_slab,
                rt.lut_stride,
                false,
            );
            phys_arrs[i] = remaps[i].?.phys;
            tail_arrs[i] = remaps[i].?.tail;
        }
    } else {
        can_single_launch = false;
    }

    if (can_single_launch) {
        const stacked_q = try Trunk.concatAxis0(self.s, q_ropes[0..n]);
        defer _ = mlx.mlx_array_free(stacked_q);
        if (try qwen4OffloadDispatchSlabAttnBatched(
            self,
            ctxs,
            rt,
            layer_ord,
            stacked_q,
            phys_arrs[0..n],
            tail_arrs[0..n],
            kLs[0..n],
            seq_len,
            attn_scale,
        )) |batched_out_val| {
            var batched_out = batched_out_val;
            defer _ = mlx.mlx_array_free(batched_out);
            if (self.spec.cost_trace.active) self.spec.cost_trace.attention |= 1;
            for (0..n) |i| {
                const bind = binds[i];
                if (use_direct_lut and resolved == null) rt.recordDirectLutDispatch();
                rt.commitAppend(bind.req_slot, bind.layer_ord, pos0s[i], @intCast(seq_len), ready_seq);
            }
            const contiguous = for (1..n) |i| {
                if (offsets[i] != offsets[i - 1] + seq_len) break false;
            } else true;
            if (cfg.attn_output_gate and contiguous) {
                const count: c_int = @intCast(n);
                var span = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(span);
                try mlx.check(mlx.mlx_slice(&span, projections.q, &.{ 0, offsets[0], 0 }, 3, &.{ 1, offsets[0] + count * seq_len, qsh[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
                var pack = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(pack);
                try mlx.check(mlx.mlx_reshape(&pack, span, &.{ count, seq_len, h_count, hd * 2 }, 4, self.s));
                var gate = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(gate);
                try mlx.check(mlx.mlx_slice(&gate, pack, &.{ 0, 0, 0, hd }, 4, &.{ count, seq_len, h_count, hd * 2 }, 4, &.{ 1, 1, 1, 1 }, 4, self.s));
                var no_pack: ?mlx.mlx_array = null;
                const flat = try gatedAttnTailWithGatePack(self, &batched_out, &gate, &no_pack, fa, .{ count, seq_len, flat_shape[2] }, true, false);
                defer _ = mlx.mlx_array_free(flat);
                for (0..n) |i| {
                    const j: c_int = @intCast(i);
                    var slot = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(slot);
                    try mlx.check(mlx.mlx_slice(&slot, flat, &.{ j, 0, 0 }, 3, &.{ j + 1, seq_len, flat_shape[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
                    out_flat[i] = slot;
                    built += 1;
                }
            } else {
                for (0..n) |i| {
                    const j: c_int = @intCast(i);
                    var attn_i = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(attn_i);
                    try mlx.check(mlx.mlx_slice(&attn_i, batched_out, &.{ j, 0, 0, 0 }, 4, &.{ j + 1, h_count, seq_len, hd }, 4, &.{ 1, 1, 1, 1 }, 4, self.s));
                    out_flat[i] = try gatedAttnTailWithGatePack(self, &attn_i, &gates[i], &q_gate_rs[i], fa, flat_shape, true, true);
                    built += 1;
                }
            }
            return true;
        }
    }

    // Per-slot fallback (e.g. wide verify batch exceeding entries_per_window in tight spill mode,
    // or mismatched KB): finishes every already-appended slot cleanly without duplicating appends.
    for (ctxs, 0..) |ctx, i| {
        const bind = binds[i];
        var slot_rw: ?OffloadRt.Resolved = null;
        defer if (slot_rw) |*srw| srw.deinit();
        var slot_remap: ?qwen4_qsa_gather.LutRemapResult = null;
        defer if (slot_remap) |*srm| srm.deinit();
        var p_arr: mlx.mlx_array = .{ .ctx = null };
        var t_arr: mlx.mlx_array = .{ .ctx = null };
        var slot_seq: u64 = ready_seq;
        if (phys_arrs[i].ctx != null) {
            p_arr = phys_arrs[i];
            t_arr = tail_arrs[i];
        } else if (rt.isDirectLutActive()) {
            const lut_view = try rt.pageLutForDispatch(bind.req_slot, bind.layer_ord);
            defer lut_view.deinit();
            slot_remap = try qwen4_qsa_gather.remapSlabLut(self.s, qwen4_state.ctxOf(ctx).qsa_blocks, lut_view.arr, kLs[i], ratio, layout.blocks_per_slab, rt.lut_stride, false);
            p_arr = slot_remap.?.phys;
            t_arr = slot_remap.?.tail;
            rt.recordDirectLutDispatch();
        } else {
            const bsh = mlx.getShape(qwen4_state.ctxOf(ctx).qsa_blocks);
            slot_rw = try rt.scheduleResolve(&.{.{
                .req_slot = bind.req_slot,
                .layer_ord = bind.layer_ord,
                .kind = .rows,
                .rows = @intCast(bsh[1]),
                .cols = @intCast(bsh[2]),
                .logical_kL = @intCast(kLs[i]),
                .blocks_arr = qwen4_state.ctxOf(ctx).qsa_blocks,
            }});
            try rt.waitReady(slot_rw.?.seq);
            slot_seq = slot_rw.?.seq;
            p_arr = slot_rw.?.phys_arrs[0];
            t_arr = slot_rw.?.tail_arrs[0];
        }
        var attn_i = try qwen4OffloadDispatchSlabAttn(self, ctx, rt, bind.layer_ord, q_ropes[i], p_arr, t_arr, null, kLs[i], seq_len, attn_scale);
        defer _ = mlx.mlx_array_free(attn_i);
        rt.commitAppend(bind.req_slot, bind.layer_ord, pos0s[i], @intCast(seq_len), slot_seq);
        out_flat[i] = try gatedAttnTailWithGatePack(self, &attn_i, &gates[i], &q_gate_rs[i], fa, flat_shape, true, true);
        built += 1;
    }
    return true;
}

fn denseCrossingRows(cfg: *const trunk_mod.ModelConfig, pos0: usize) usize {
    return (@as(usize, cfg.indexer_budget) + @max(cfg.indexer_compress_ratio, 1)) -| pos0;
}

// A verify can cross the threshold before its accepted length is known. Mirror only
// the prefix that can still be read by dense attention, even for a wide prefill.
fn advanceSlabCache(self: *Trunk, cache: *KVCache, layer: u32, retired: *bool, pos0: usize, k: mlx.mlx_array, v: mlx.mlx_array) !void {
    if (layer >= cache.entries.len) return;
    const sh = mlx.getShape(k);
    const end = pos0 + @as(usize, @intCast(sh[2]));
    const entry = &cache.entries[layer];
    if (!api.core_mod.dryOn() and !retired.*) {
        const keep = denseCrossingRows(&self.config, pos0);
        if (keep == 0) {
            if (entry.initialized) kv_cache.resetKVEntry(entry);
            retired.* = true;
        } else {
            const stop = [_]c_int{ sh[0], sh[1], @intCast(@min(keep, end - pos0)), sh[3] };
            var kc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(kc);
            var vc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(vc);
            try mlx.check(mlx.mlx_slice(&kc, k, &.{ 0, 0, 0, 0 }, 4, &stop, 4, &.{ 1, 1, 1, 1 }, 4, self.s));
            try mlx.check(mlx.mlx_slice(&vc, v, &.{ 0, 0, 0, 0 }, 4, &stop, 4, &.{ 1, 1, 1, 1 }, 4, self.s));
            var view = try cache.updatePacked(layer, kc, vc, self.s, 0);
            view.deinit();
        }
    }
    if (retired.* or api.core_mod.dryOn()) entry.offset = end;
    cache.step = @max(cache.step, end);
}

fn fillIdentityBlocks(ids: []i32, cols: usize, pos0: usize, ratio: usize) void {
    for (0..ids.len / cols) |row| {
        const complete = (pos0 + row + 1) / ratio;
        const picks = ids[row * cols ..][0..cols];
        for (picks[0..complete], 0..) |*id, i| id.* = @intCast(i);
        @memset(picks[complete..], std.math.maxInt(i32));
    }
}

// Below the selection threshold every complete block is visible. Slab kernels
// resolve each row's partial tail separately, including rows before block zero.
fn ensureSlabBlocks(self: *Trunk, ctx: *ForwardCtx, retired: bool, pos0: usize, rows: c_int) !void {
    if (!retired or qwen4_state.ctxOf(ctx).qsa_blocks.ctx != null) return;
    const ratio: usize = @max(self.config.indexer_compress_ratio, 1);
    const n: usize = @intCast(rows);
    const cols = @max((pos0 + n) / ratio, 1);
    const ids = try self.allocator.alloc(i32, n * cols);
    defer self.allocator.free(ids);
    fillIdentityBlocks(ids, cols, pos0, ratio);
    qwen4_state.ctxOf(ctx).qsa_blocks = try mlx.newData(ids.ptr, &.{ 1, rows, @intCast(cols) }, .int32);
}

fn qwen4OffloadDispatchSingle(
    self: *Trunk,
    ctx: *ForwardCtx,
    rt: *OffloadRt,
    bind: OffloadBind,
    cache: *KVCache,
    layer: u32,
    pos0: usize,
    seq_len: c_int,
    is_prefill: bool,
    attn_scale: f32,
    q_rope: mlx.mlx_array,
    k_rope: mlx.mlx_array,
    v_t: mlx.mlx_array,
    prep_opt: ?OffloadRt.Prepared,
    resolved_opt: *?OffloadRt.Resolved,
    tile_union_opt: *?qwen4_qsa_gather.QsaTileUnionResult,
) !mlx.mlx_array {
    const st = rt.layerState(bind.req_slot, bind.layer_ord);
    try advanceSlabCache(self, cache, layer, &st.dense_retired, pos0, k_rope, v_t);
    const new_kL: usize = pos0 + @as(usize, @intCast(seq_len));

    if (prep_opt) |*prep| {
        // Fast overlapped path (`seq_len <= 16`):
        // - Direct LUT mode: append + GPU-direct `remapSlabLut` + attention in the EXACT SAME CB!
        // - Split-CB offload mode: append overlaps CPU resolution, then waitReady + attention.
        try qwen4OffloadAppendPrepared(self.s, rt, bind.req_slot, bind.layer_ord, prep, k_rope, v_t, pos0);
        if (resolved_opt.*) |*rw| {
            try rt.waitReady(rw.seq);
            const tu_ptr: ?*const qwen4_qsa_gather.QsaTileUnionResult = if (tile_union_opt.*) |*tu| tu else null;
            const out = try qwen4OffloadDispatchSlabAttn(self, ctx, rt, bind.layer_ord, q_rope, rw.phys_arrs[0], rw.tail_arrs[0], tu_ptr, @intCast(new_kL), seq_len, attn_scale);
            rt.commitAppend(bind.req_slot, bind.layer_ord, pos0, @intCast(seq_len), rw.seq);
            if (is_prefill) rt.warmPrefillTail(bind.req_slot, bind.layer_ord, @intCast(new_kL));
            return out;
        }
        const ratio: c_int = @intCast(self.config.indexer_compress_ratio);
        const layout = rt.layoutFor(bind.layer_ord);
        const lut_view = try rt.pageLutForDispatch(bind.req_slot, bind.layer_ord);
        defer lut_view.deinit();
        const use_tiled = seq_len >= FUSED256_MIN_Q_LEN and
            !qsaSparseAttnServes(layout.isQuant(), seq_len) and
            (try qwen4_qsa_gather.slabGatherPrefersTiled(self.s, q_rope, @intCast(layout.hkv), ratio));
        var remap = if (use_tiled) blk_dl_t: {
            tile_union_opt.* = try qwen4_qsa_gather.qsaTileUnion(self.s, qwen4_state.ctxOf(ctx).qsa_blocks, @intCast(new_kL), ratio);
            const tu = &tile_union_opt.*.?;
            break :blk_dl_t try qwen4_qsa_gather.remapSlabLut(self.s, tu.unique_blocks, lut_view.arr, @intCast(new_kL), ratio, layout.blocks_per_slab, rt.lut_stride, true);
        } else try qwen4_qsa_gather.remapSlabLut(self.s, qwen4_state.ctxOf(ctx).qsa_blocks, lut_view.arr, @intCast(new_kL), ratio, layout.blocks_per_slab, rt.lut_stride, false);
        defer remap.deinit();
        const tu_ptr: ?*const qwen4_qsa_gather.QsaTileUnionResult = if (tile_union_opt.*) |*tu| tu else null;
        const out = try qwen4OffloadDispatchSlabAttn(self, ctx, rt, bind.layer_ord, q_rope, remap.phys, remap.tail, tu_ptr, @intCast(new_kL), seq_len, attn_scale);
        rt.recordDirectLutDispatch();
        rt.commitAppend(bind.req_slot, bind.layer_ord, pos0, @intCast(seq_len), 0);
        return out;
    }

    // Wide prefill path (`seq_len >= 16` or > single-window): chunk-append all new tokens into
    // `slab_pool` first, then run Zero-Event Direct LUT (1 single pass!) if KV still fits in RAM,
    // else route through Split-CB `QSA_TILE_UNION` + `ATTN_QSA256_TILED` slab dispatch.
    try qwen4OffloadAppendChunked(self.s, rt, bind.req_slot, bind.layer_ord, k_rope, v_t, pos0, @intCast(seq_len), 0);
    const ratio: c_int = @intCast(self.config.indexer_compress_ratio);
    const layout = rt.layoutFor(bind.layer_ord);
    const want_tiled = seq_len >= FUSED256_MIN_Q_LEN and
        !qsaSparseAttnServes(layout.isQuant(), seq_len) and
        (try qwen4_qsa_gather.slabGatherPrefersTiled(self.s, q_rope, @intCast(layout.hkv), ratio));
    if (rt.isDirectLutActive()) {
        const lut_view = try rt.pageLutForDispatch(bind.req_slot, bind.layer_ord);
        defer lut_view.deinit();
        var remap = if (want_tiled) blk_dl_wt: {
            tile_union_opt.* = try qwen4_qsa_gather.qsaTileUnion(self.s, qwen4_state.ctxOf(ctx).qsa_blocks, @intCast(new_kL), ratio);
            const tu = &tile_union_opt.*.?;
            break :blk_dl_wt try qwen4_qsa_gather.remapSlabLut(self.s, tu.unique_blocks, lut_view.arr, @intCast(new_kL), ratio, layout.blocks_per_slab, rt.lut_stride, true);
        } else try qwen4_qsa_gather.remapSlabLut(self.s, qwen4_state.ctxOf(ctx).qsa_blocks, lut_view.arr, @intCast(new_kL), ratio, layout.blocks_per_slab, rt.lut_stride, false);
        defer remap.deinit();
        const tu_ptr: ?*const qwen4_qsa_gather.QsaTileUnionResult = if (tile_union_opt.*) |*tu| tu else null;
        const out = try qwen4OffloadDispatchSlabAttn(self, ctx, rt, bind.layer_ord, q_rope, remap.phys, remap.tail, tu_ptr, @intCast(new_kL), seq_len, attn_scale);
        rt.recordDirectLutDispatch();
        return out;
    }
    const bsh_all = mlx.getShape(qwen4_state.ctxOf(ctx).qsa_blocks);
    const kb: usize = @max(@as(usize, @intCast(bsh_all[2])), 1);
    const qsh = mlx.getShape(q_rope);
    const total_pages: usize = (new_kL + layout.page_tokens - 1) / layout.page_tokens;
    const win_pin_cap: usize = @max(@as(usize, rt.geometry.max_unique_pages_per_window), 1);
    const max_sub: c_int = if (want_tiled) blk_tm: {
        const u_max: usize = @intCast(@max(qwen4_qsa_gather.qsaTileUnionMaxBlocks(@intCast(new_kL), @intCast(kb), ratio), 1));
        const cap_entries: usize = @max(@as(usize, rt.entries_per_window), @as(usize, rt.prefill_entries));
        const cap_tiles: usize = @max(@as(usize, rt.max_tail_rows_per_window), @as(usize, rt.prefill_max_tiles));
        const tiles_by_entries: usize = @max(cap_entries / u_max, 1);
        const max_tiles_cap: usize = @min(tiles_by_entries, cap_tiles);
        const tiles_by_pins: usize = if (total_pages <= win_pin_cap)
            max_tiles_cap
        else
            @max(win_pin_cap / u_max, 1);
        const tiles: usize = @max(@min(max_tiles_cap, tiles_by_pins), 1);
        break :blk_tm @intCast(tiles * 4);
    } else blk_rm: {
        const cap_entries: usize = @max(@as(usize, rt.entries_per_window), @as(usize, rt.prefill_entries));
        const cap_rows: usize = @max(@as(usize, rt.max_tail_rows_per_window), @as(usize, rt.prefill_max_tiles));
        const max_rows_cap: usize = @min(cap_rows, @max(cap_entries / kb, 1));
        const rows_by_pins: usize = if (total_pages <= win_pin_cap)
            max_rows_cap
        else
            @max(win_pin_cap / (kb + 1), 1);
        break :blk_rm @intCast(@max(@min(max_rows_cap, rows_by_pins), 1));
    };
    const is_wide_prefill = seq_len >= FUSED256_MIN_Q_LEN;

    if (seq_len <= max_sub) {
        const use_tiled = want_tiled;
        var local_rw: OffloadRt.Resolved = if (use_tiled) blk_t: {
            tile_union_opt.* = try qwen4_qsa_gather.qsaTileUnion(self.s, qwen4_state.ctxOf(ctx).qsa_blocks, @intCast(new_kL), ratio);
            const tu = &tile_union_opt.*.?;
            const tsh = mlx.getShape(tu.unique_blocks);
            break :blk_t try rt.scheduleResolve(&.{.{
                .req_slot = bind.req_slot,
                .layer_ord = bind.layer_ord,
                .kind = .tiled,
                .rows = @intCast(tsh[1]),
                .cols = @intCast(tsh[2]),
                .logical_kL = @intCast(new_kL),
                .blocks_arr = tu.unique_blocks,
                .counts_arr = tu.tile_counts,
                .is_prefill = is_wide_prefill,
            }});
        } else blk_r: {
            break :blk_r try rt.scheduleResolve(&.{.{
                .req_slot = bind.req_slot,
                .layer_ord = bind.layer_ord,
                .kind = .rows,
                .rows = @intCast(bsh_all[1]),
                .cols = @intCast(bsh_all[2]),
                .logical_kL = @intCast(new_kL),
                .blocks_arr = qwen4_state.ctxOf(ctx).qsa_blocks,
                .is_prefill = is_wide_prefill,
            }});
        };
        defer local_rw.deinit();
        try rt.waitReady(local_rw.seq);
        const tu_ptr: ?*const qwen4_qsa_gather.QsaTileUnionResult = if (tile_union_opt.*) |*tu| tu else null;
        const out = try qwen4OffloadDispatchSlabAttn(self, ctx, rt, bind.layer_ord, q_rope, local_rw.phys_arrs[0], local_rw.tail_arrs[0], tu_ptr, @intCast(new_kL), seq_len, attn_scale);
        if (is_prefill) rt.warmPrefillTail(bind.req_slot, bind.layer_ord, @intCast(new_kL));
        return out;
    }

    var parts: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (parts.items) |p| _ = mlx.mlx_array_free(p);
        parts.deinit(self.allocator);
    }
    var r0: c_int = 0;
    while (r0 < seq_len) : (r0 += max_sub) {
        const r1: c_int = @min(r0 + max_sub, seq_len);
        const sub_s: c_int = r1 - r0;
        const sub_kL: u32 = @intCast(pos0 + @as(usize, @intCast(r1)));
        var q_sub = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_sub);
        try mlx.check(mlx.mlx_slice(&q_sub, q_rope, &.{ 0, 0, r0, 0 }, 4, &.{ qsh[0], qsh[1], r1, qsh[3] }, 4, &.{ 1, 1, 1, 1 }, 4, self.s));
        var blk_sub = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_sub);
        try mlx.check(mlx.mlx_slice(&blk_sub, qwen4_state.ctxOf(ctx).qsa_blocks, &.{ 0, r0, 0 }, 3, &.{ bsh_all[0], r1, bsh_all[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));

        const use_tiled = want_tiled;
        var sub_tu: ?qwen4_qsa_gather.QsaTileUnionResult = null;
        defer if (sub_tu) |*tu| tu.deinit();
        var sub_rw: OffloadRt.Resolved = if (use_tiled) blk_st: {
            sub_tu = try qwen4_qsa_gather.qsaTileUnion(self.s, blk_sub, @intCast(sub_kL), ratio);
            const tu = &sub_tu.?;
            const tsh = mlx.getShape(tu.unique_blocks);
            break :blk_st try rt.scheduleResolve(&.{.{
                .req_slot = bind.req_slot,
                .layer_ord = bind.layer_ord,
                .kind = .tiled,
                .rows = @intCast(tsh[1]),
                .cols = @intCast(tsh[2]),
                .logical_kL = sub_kL,
                .blocks_arr = tu.unique_blocks,
                .counts_arr = tu.tile_counts,
                .is_prefill = is_wide_prefill,
            }});
        } else blk_sr: {
            break :blk_sr try rt.scheduleResolve(&.{.{
                .req_slot = bind.req_slot,
                .layer_ord = bind.layer_ord,
                .kind = .rows,
                .rows = @intCast(sub_s),
                .cols = @intCast(bsh_all[2]),
                .logical_kL = sub_kL,
                .blocks_arr = blk_sub,
                .is_prefill = is_wide_prefill,
            }});
        };
        defer sub_rw.deinit();
        try rt.waitReady(sub_rw.seq);
        const tu_ptr: ?*const qwen4_qsa_gather.QsaTileUnionResult = if (sub_tu) |*tu| tu else null;
        const sub_out = try qwen4OffloadDispatchSlabAttn(self, ctx, rt, bind.layer_ord, q_sub, sub_rw.phys_arrs[0], sub_rw.tail_arrs[0], tu_ptr, @intCast(sub_kL), sub_s, attn_scale);
        errdefer _ = mlx.mlx_array_free(sub_out);
        try parts.append(self.allocator, sub_out);
    }
    const vec = mlx.mlx_vector_array_new_data(parts.items.ptr, parts.items.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var merged = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(merged);
    try mlx.check(mlx.mlx_concatenate_axis(&merged, vec, 2, self.s));
    if (is_prefill) rt.warmPrefillTail(bind.req_slot, bind.layer_ord, @intCast(new_kL));
    return merged;
}

fn qwen4OffloadDispatchBatched(
    self: *Trunk,
    _: *ForwardCtx,
    rt: *OffloadRt,
    slots: []const *ForwardCtx,
    binds: []const OffloadBind,
    preps: []const OffloadRt.Prepared,
    sparse_idx: []const i16,
    rw_opt: ?*const OffloadRt.Resolved,
    q_rope: mlx.mlx_array,
    k_rope: mlx.mlx_array,
    v_t: mlx.mlx_array,
    layer: u32,
    seq_len: c_int,
    attn_scale: f32,
) !mlx.mlx_array {
    var parts: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (parts[0..slots.len]) |p| {
        if (p.ctx != null) _ = mlx.mlx_array_free(p);
    };
    var pos_after: [MAX_BATCH_ROWS]usize = @splat(0);
    for (slots, 0..) |sc, i| {
        const bind = binds[i];
        const st = rt.layerState(bind.req_slot, bind.layer_ord);
        const pos0_i = if (api.core_mod.dryOn()) sc.cache.seqLen(layer) else st.pos;
        const k_i = try KVCache.sliceStackedRow(self.s, k_rope, i);
        defer _ = mlx.mlx_array_free(k_i);
        const v_i = try KVCache.sliceStackedRow(self.s, v_t, i);
        defer _ = mlx.mlx_array_free(v_i);
        // Wide batches have no joined window. Reuse single-slot chunking for slab rows.
        if (seq_len > 16) {
            if (qwen4_state.ctxOf(sc).qsa_blocks.ctx != null) {
                const q_i = try KVCache.sliceStackedRow(self.s, q_rope, i);
                defer _ = mlx.mlx_array_free(q_i);
                var resolved: ?OffloadRt.Resolved = null;
                defer if (resolved) |*rw| rw.deinit();
                var tiles: ?qwen4_qsa_gather.QsaTileUnionResult = null;
                defer if (tiles) |*tu| tu.deinit();
                parts[i] = try qwen4OffloadDispatchSingle(self, sc, rt, bind, sc.cache, layer, pos0_i, seq_len, true, attn_scale, q_i, k_i, v_i, null, &resolved, &tiles);
                continue;
            }
            try qwen4OffloadAppendChunked(self.s, rt, bind.req_slot, bind.layer_ord, k_i, v_i, pos0_i, @intCast(seq_len), 0);
        } else {
            try qwen4OffloadAppendPrepared(self.s, rt, bind.req_slot, bind.layer_ord, &preps[i], k_i, v_i, pos0_i);
        }
        pos_after[i] = pos0_i + @as(usize, @intCast(seq_len));
        if (sparse_idx[i] >= 0) {
            try advanceSlabCache(self, sc.cache, layer, &st.dense_retired, pos0_i, k_i, v_i);
        } else {
            var dv = try sc.cache.updatePacked(layer, k_i, v_i, self.s, 0);
            dv.deinit();
        }
    }

    // One shared wait for the entire batch (skipped completely in Zero-Event Direct LUT mode!).
    if (rw_opt) |rw| try rt.waitReady(rw.seq);

    // Loop 2: single-launch batched slab attention across all sparse slots (2..64 in one dispatch!),
    // falling back to per-slot slab/dense SDPA for any remaining singleton or short slot.
    const ratio: c_int = @intCast(self.config.indexer_compress_ratio);
    if (seq_len <= 16 and slots.len >= 2) {
        var sp_idx: [MAX_BATCH_ROWS]usize = undefined;
        var sp_ctxs: [MAX_BATCH_ROWS]*ForwardCtx = undefined;
        var sp_qs: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
        var sp_phys: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
        var sp_tail: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
        var sp_kLs: [MAX_BATCH_ROWS]i32 = undefined;
        var sp_remaps: [MAX_BATCH_ROWS]?qwen4_qsa_gather.LutRemapResult = @splat(null);
        var sp_n: usize = 0;
        defer for (sp_qs[0..sp_n]) |q_s| {
            if (q_s.ctx != null) _ = mlx.mlx_array_free(q_s);
        };
        defer for (sp_remaps[0..sp_n]) |*rm| {
            if (rm.*) |*r| r.deinit();
        };
        const ord0 = binds[0].layer_ord;
        var same_ord = true;
        for (slots, 0..) |sc, i| {
            if (parts[i].ctx != null or sparse_idx[i] < 0) continue;
            if (binds[i].layer_ord != ord0) {
                same_ord = false;
                break;
            }
            sp_idx[sp_n] = i;
            sp_ctxs[sp_n] = sc;
            sp_kLs[sp_n] = @intCast(pos_after[i]);
            sp_n += 1;
        }
        if (same_ord and sp_n >= 2) {
            const layout = rt.layoutFor(ord0);
            if (qsaSparseAttnServes(layout.isQuant(), seq_len)) {
                for (0..sp_n) |k| {
                    const i = sp_idx[k];
                    const sc = slots[i];
                    const bind = binds[i];
                    sp_qs[k] = try KVCache.sliceStackedRow(self.s, q_rope, i);
                    if (rw_opt) |rw| {
                        const ri: usize = @intCast(sparse_idx[i]);
                        sp_phys[k] = rw.phys_arrs[ri];
                        sp_tail[k] = rw.tail_arrs[ri];
                    } else {
                        const lut_view = try rt.pageLutForDispatch(bind.req_slot, bind.layer_ord);
                        defer lut_view.deinit();
                        sp_remaps[k] = try qwen4_qsa_gather.remapSlabLut(self.s, qwen4_state.ctxOf(sc).qsa_blocks, lut_view.arr, sp_kLs[k], ratio, layout.blocks_per_slab, rt.lut_stride, false);
                        sp_phys[k] = sp_remaps[k].?.phys;
                        sp_tail[k] = sp_remaps[k].?.tail;
                    }
                }
                const stacked_q = try Trunk.concatAxis0(self.s, sp_qs[0..sp_n]);
                defer _ = mlx.mlx_array_free(stacked_q);
                if (try qwen4OffloadDispatchSlabAttnBatched(
                    self,
                    sp_ctxs[0..sp_n],
                    rt,
                    ord0,
                    stacked_q,
                    sp_phys[0..sp_n],
                    sp_tail[0..sp_n],
                    sp_kLs[0..sp_n],
                    seq_len,
                    attn_scale,
                )) |batched_out| {
                    defer _ = mlx.mlx_array_free(batched_out);
                    const ready_seq: u64 = if (rw_opt) |rw| rw.seq else 0;
                    for (0..sp_n) |k| {
                        const i = sp_idx[k];
                        const bind = binds[i];
                        parts[i] = try KVCache.sliceStackedRow(self.s, batched_out, k);
                        if (rw_opt == null) rt.recordDirectLutDispatch();
                        rt.commitAppend(bind.req_slot, bind.layer_ord, pos_after[i] - @as(usize, @intCast(seq_len)), @intCast(seq_len), ready_seq);
                    }
                }
            }
        }
    }

    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);
    for (slots, 0..) |sc, i| {
        if (parts[i].ctx != null) continue;
        const bind = binds[i];
        const q_i = try KVCache.sliceStackedRow(self.s, q_rope, i);
        defer _ = mlx.mlx_array_free(q_i);
        if (sparse_idx[i] >= 0) {
            if (rw_opt) |rw| {
                const ri: usize = @intCast(sparse_idx[i]);
                parts[i] = try qwen4OffloadDispatchSlabAttn(
                    self,
                    sc,
                    rt,
                    bind.layer_ord,
                    q_i,
                    rw.phys_arrs[ri],
                    rw.tail_arrs[ri],
                    null,
                    @intCast(pos_after[i]),
                    seq_len,
                    attn_scale,
                );
                rt.commitAppend(bind.req_slot, bind.layer_ord, pos_after[i] - @as(usize, @intCast(seq_len)), @intCast(seq_len), rw.seq);
            } else {
                const layout = rt.layoutFor(bind.layer_ord);
                const lut_view = try rt.pageLutForDispatch(bind.req_slot, bind.layer_ord);
                defer lut_view.deinit();
                var remap = try qwen4_qsa_gather.remapSlabLut(self.s, qwen4_state.ctxOf(sc).qsa_blocks, lut_view.arr, @intCast(pos_after[i]), ratio, layout.blocks_per_slab, rt.lut_stride, false);
                defer remap.deinit();
                parts[i] = try qwen4OffloadDispatchSlabAttn(
                    self,
                    sc,
                    rt,
                    bind.layer_ord,
                    q_i,
                    remap.phys,
                    remap.tail,
                    null,
                    @intCast(pos_after[i]),
                    seq_len,
                    attn_scale,
                );
                rt.recordDirectLutDispatch();
                rt.commitAppend(bind.req_slot, bind.layer_ord, pos_after[i] - @as(usize, @intCast(seq_len)), @intCast(seq_len), if (rw_opt) |rw| rw.seq else 0);
            }
        } else {
            var dv = try sc.cache.denseView(layer, self.s);
            defer dv.deinit();
            if (seq_len > 1) {
                if (try splitCausalSdpa(self.s, q_i, dv.k, dv.v, attn_scale)) |split_out| {
                    parts[i] = split_out;
                } else {
                    var o_i = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(o_i);
                    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o_i, q_i, dv.k, dv.v, attn_scale, "causal", none_mask, .{ .ctx = null }, sdpaForceFused(q_i, dv.k), self.s));
                    parts[i] = o_i;
                }
            } else {
                var o_i = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(o_i);
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o_i, q_i, dv.k, dv.v, attn_scale, "", none_mask, .{ .ctx = null }, false, self.s));
                parts[i] = o_i;
            }
            if (seq_len <= 16) rt.commitAppend(bind.req_slot, bind.layer_ord, pos_after[i] - @as(usize, @intCast(seq_len)), @intCast(seq_len), if (rw_opt) |rw| rw.seq else 0);
        }
    }
    return Trunk.concatAxis0(self.s, parts[0..slots.len]);
}

test "qwen4 kv_offload defers short prompts until budget margin and keeps bound peers on slabs" {
    const cfg = trunk_mod.ModelConfig{ .num_hidden_layers = 40, .indexer_budget = 2048, .indexer_compress_ratio = 4 };
    var caches: [2]KVCache = .{
        try KVCache.initWithConfig(testing.allocator, 1, .dense),
        try KVCache.initWithConfig(testing.allocator, 1, .dense),
    };
    defer for (&caches) |*c| c.deinit();
    var entries: [2]SSMCacheEntry = @splat(.{ .conv_state = .{}, .ssm_state = .{}, .initialized = false });
    var ctxs: [2]ForwardCtx = undefined;
    for (&ctxs, &entries, &caches) |*ctx, *entry, *cache| {
        ctx.cache = cache;
        ctx.arch_ctx = qwen4_state.ctxBox(.{ .qsa_entry = entry });
        // Even with a large reserved `end_rows`, short active lengths stay dense until crossing 1920.
        qwen4_qsa.qsaAccel(entry).end_rows = 32768;
        cache.entries[0].initialized = true;
        cache.entries[0].offset = 384;
    }
    const slots = [_]*ForwardCtx{ &ctxs[0], &ctxs[1] };
    try testing.expect(!batchNeedsOffload(&cfg, &slots, 0, 1));
    // Trunk crosses at 1920, MTP crosses 64 tokens later at 1984 so trunk binds first.
    try testing.expect(!needsOffloadAt(&cfg, &entries[0], 0, 1919, 1));
    try testing.expect(needsOffloadAt(&cfg, &entries[0], 0, 1920, 1));
    try testing.expect(!needsOffloadAt(&cfg, &entries[0], cfg.num_hidden_layers, 1983, 1));
    try testing.expect(needsOffloadAt(&cfg, &entries[0], cfg.num_hidden_layers, 1984, 1));
    caches[1].entries[0].offset = 1920;
    try testing.expect(batchNeedsOffload(&cfg, &slots, 0, 1));
    caches[1].entries[0].offset = 128;
    qwen4_qsa.qsaAccel(&entries[1]).offload_bound = true;
    try testing.expect(batchNeedsOffload(&cfg, &slots, 0, 1));
}

test "qwen4 offload rollback keeps dense crossing rows and reconstructs causal slab picks" {
    const cfg = trunk_mod.ModelConfig{ .indexer_budget = 2048, .indexer_compress_ratio = 4 };
    try testing.expectEqual(@as(usize, 3), denseCrossingRows(&cfg, 2049));
    try testing.expectEqual(@as(usize, 0), denseCrossingRows(&cfg, 2052));
    var picks: [2 * 512]i32 = undefined;
    fillIdentityBlocks(&picks, 512, 2046, 4);
    try testing.expectEqual(@as(i32, 510), picks[510]);
    try testing.expectEqual(std.math.maxInt(i32), picks[511]);
    for (picks[512..], 0..) |id, i| try testing.expectEqual(@as(i32, @intCast(i)), id);
}

test "qwen4 offload rollback retains dense KV until a committed sparse start" {
    try api.requireGpu();
    var xfm: Trunk = undefined;
    xfm.config = .{ .indexer_budget = 4, .indexer_compress_ratio = 4 };
    xfm.s = api.stream();
    const scope = api.enter(xfm.s);
    defer scope.end();
    var cache = try KVCache.initWithConfig(testing.allocator, 1, .dense);
    defer cache.deinit();
    cache.bound(8);
    const data: [9 * 256]u16 = @splat(0x3f80);
    const rows = try api.newData(&data, &.{ 1, 1, 9, 256 }, .bfloat16);
    defer api.free(rows);
    var retired = false;
    try advanceSlabCache(&xfm, &cache, 0, &retired, 0, rows, rows);
    try testing.expect(!retired);
    try testing.expectEqual(@as(usize, 8), cache.seqLen(0));
    try cache.truncate(7, xfm.s);
    try testing.expectEqual(@as(usize, 7), cache.seqLen(0));
    try advanceSlabCache(&xfm, &cache, 0, &retired, 7, rows, rows);
    try testing.expect(!retired);
    try testing.expectEqual(@as(usize, 8), cache.seqLen(0));
    try advanceSlabCache(&xfm, &cache, 0, &retired, 16, rows, rows);
    try testing.expect(retired and !cache.entries[0].initialized);
}
