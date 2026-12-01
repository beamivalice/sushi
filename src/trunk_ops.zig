// Forward core ops, activations, masks, and RoPE/M-RoPE methods extracted from trunk.zig.

const std = @import("std");
const trunk_stq = @import("trunk_stq.zig");
const chains = @import("tensor/chains.zig");
const mlx = @import("mlx.zig");
const mrope = @import("mrope.zig");
const kv_quant = @import("kv_quant.zig");
const kv_cache = @import("kv_cache.zig");
const model_handle = @import("model_handle.zig");
const ForwardCtx = model_handle.ForwardCtx;
const mlx_util = @import("mlx_util.zig");
const slidingDecodeMask = mlx_util.slidingDecodeMask;
const ssm_cache = @import("ssm_cache.zig");
const prefix_arch = @import("arch/prefix.zig");
const attn_kernels = @import("attn_kernels.zig");
const verify_moe = @import("verify_moe.zig");
const moe_gqmv = @import("moe_gqmv.zig");
const layer_weights = @import("layer_weights.zig");
const linear_mod = @import("linear.zig");
const Linear = linear_mod.Linear;
const forward_diag = @import("forward_diag.zig");
const arch_state_mod = @import("arch/arch_state.zig");
const arch_config = @import("arch/config.zig");
const DenseKVView = kv_cache.DenseKVView;
const KVCache = kv_cache.KVCache;
const MAX_BATCH_ROWS = kv_cache.MAX_BATCH_ROWS;
const BITS_CACHE_CAP = layer_weights.BITS_CACHE_CAP;
const BitsCache = layer_weights.BitsCache;
const DenseMlpWeights = layer_weights.DenseMlpWeights;
const QuantParams = layer_weights.QuantParams;
const SSMCacheEntry = ssm_cache.SSMCacheEntry;
const SSMCacheEntrySnapshot = ssm_cache.SSMCacheEntrySnapshot;
const bf16Scalar = mlx_util.bf16Scalar;
const computeQuantParams = layer_weights.computeQuantParams;
const freeKVEntry = kv_cache.freeKVEntry;
const newEmptyKVEntry = kv_cache.newEmptyKVEntry;
const prefillHeadDimFused = attn_kernels.prefillHeadDimFused;
const qmatmulBits = verify_moe.qmatmulBits;
const msvQmvRows = moe_gqmv.msvQmvRows;
const scalarOf = mlx_util.scalarOf;
const ssmConcatAxis0 = mlx_util.concatAxis0;
const ssmFreeSpecCapture = ssm_cache.ssmFreeSpecCapture;
const ssmSnapshot = ssm_cache.ssmSnapshot;
const ssmSnapshotDeinit = ssm_cache.ssmSnapshotDeinit;
const transposeBf16Weight = mlx_util.transposeBf16Weight;
const KVQuantConfig = kv_quant.KVQuantConfig;
const log = @import("log.zig");
const io_util_mod = @import("io_util.zig");
const trunk = @import("trunk.zig");
const Trunk = trunk.Trunk;
const trunk_kernels = @import("trunk_kernels.zig");

/// Compile GELU activation for kernel fusion.
/// Fuses 8 separate ops into 1 GPU kernel, matching mlx-lm's @mx.compile behavior.
pub fn compileGelu(self: *Trunk) void {
    const raw_closure = mlx.mlx_closure_new_func_payload(
        &geluClosureCallback,
        @ptrCast(self),
        null,
    );
    var compiled = mlx.mlx_closure{ .ctx = null };
    const rc = mlx.mlx_compile(&compiled, raw_closure, true); // shapeless=true
    _ = mlx.mlx_closure_free(raw_closure);
    if (rc == 0 and compiled.ctx != null) {
        self.closures.gelu = compiled;
        log.info("GELU compiled (kernel fusion enabled)\n", .{});
    } else {
        log.warn("GELU compilation failed, using uncompiled path\n", .{});
    }
}

/// Compile GeGLU: gelu(gate) * up → single fused kernel. The silu arm is
/// NOT routed here — mlx_compile's elementwise fusion does not reproduce
/// the op chain's intermediate rounding (a same-binary greedy A/B diverged
/// at token ~55), so silu gets the bit-exact `trunk_kernels.fusedSwiGLU` kernel instead.
pub fn compileGeglu(self: *Trunk) void {
    const raw_closure = mlx.mlx_closure_new_func_payload(
        &gegluClosureCallback,
        @ptrCast(self),
        null,
    );
    var compiled = mlx.mlx_closure{ .ctx = null };
    const rc = mlx.mlx_compile(&compiled, raw_closure, true);
    _ = mlx.mlx_closure_free(raw_closure);
    if (rc == 0 and compiled.ctx != null) {
        self.closures.geglu = compiled;
        log.info("GeGLU compiled (kernel fusion enabled)\n", .{});
    }
}

fn gegluClosureCallback(res: *mlx.mlx_vector_array, input: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
    const self: *Trunk = @ptrCast(@alignCast(payload.?));
    var gate = mlx.mlx_array_new();
    var up = mlx.mlx_array_new();
    if (mlx.mlx_vector_array_get(&gate, input, 0) != 0) return -1;
    if (mlx.mlx_vector_array_get(&up, input, 1) != 0) {
        _ = mlx.mlx_array_free(gate);
        return -1;
    }
    defer _ = mlx.mlx_array_free(gate);
    defer _ = mlx.mlx_array_free(up);

    // geglu(gate, up) = gelu_approx(gate) * up
    const activated = geluUncompiled(self, gate) catch return -1;
    defer _ = mlx.mlx_array_free(activated);
    var result = mlx.mlx_array_new();
    mlx.check(mlx.mlx_multiply(&result, activated, up, self.s)) catch return -1;

    const out_arr = [_]mlx.mlx_array{result};
    res.* = mlx.mlx_vector_array_new_data(&out_arr, 1);
    _ = mlx.mlx_array_free(result);
    return 0;
}

fn geluClosureCallback(res: *mlx.mlx_vector_array, input: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
    const self: *Trunk = @ptrCast(@alignCast(payload.?));
    var x = mlx.mlx_array_new();
    const get_rc = mlx.mlx_vector_array_get(&x, input, 0);
    if (get_rc != 0) return get_rc;
    defer _ = mlx.mlx_array_free(x);

    // gelu_approx(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x³)))
    const result = geluUncompiled(self, x) catch return -1;

    const out_arr = [_]mlx.mlx_array{result};
    res.* = mlx.mlx_vector_array_new_data(&out_arr, 1);
    _ = mlx.mlx_array_free(result);
    return 0;
}
// ── Core ops ──

pub inline fn linearCtx(self: *const Trunk) linear_mod.Ctx {
    return .{ .s = self.s, .config = &self.config, .wide = self.wideRows() };
}

pub inline fn qmatmul(self: *const Trunk, x: mlx.mlx_array, lin: *const Linear) !mlx.mlx_array {
    if (trunk.linear_tap) |tap| tap.record(tap.ctx, lin.weight(), x);
    return lin.apply(self.linearCtx(), x);
}

pub inline fn qmatmulShared(self: *const Trunk, x: mlx.mlx_array, linears: []const *const Linear, outs: []mlx.mlx_array) !void {
    if (trunk.linear_tap) |tap| {
        for (linears) |lin| tap.record(tap.ctx, lin.weight(), x);
    }
    return Linear.applyShared(self.linearCtx(), x, linears, outs);
}

/// Final logits projection. For dense bf16 the lm_head weight is [vocab, hidden]
/// and is NOT pre-transposed at load (when tied it aliases emb.w, which must stay
/// [vocab, hidden] for the embedding lookup), so we project via a lazy transposed
/// view. Quantized models fall through to the standard gather/qmm path unchanged.
/// `argmax_only` (the Generator's request-level gate, via ForwardCtx) permits
/// the arch's shortlist readout (`arch_state.headShortlist`); false = the full head.
pub inline fn lmHeadProject(self: *const Trunk, x: mlx.mlx_array, argmax_only: bool) !mlx.mlx_array {
    if (comptime @import("builtin").is_test) trunk.head_rows_for_test +%= trunk_kernels.rowsOf(x);
    if (self.head.s.ctx == null) {
        // Load built the view; a hand-built trunk has none and transposes per call.
        var own: mlx.mlx_array = .{ .ctx = null };
        defer if (own.ctx != null) {
            _ = mlx.mlx_array_free(own);
        };
        if (self.head.wt.ctx == null) own = try transposeBf16Weight(self.head.w, self.s);
        return qmatmulBits(x, if (own.ctx != null) own else self.head.wt, .{}, .{}, 0, 64, .affine, self.s);
    }
    if (argmax_only) {
        if (try arch_state_mod.headShortlist(self, x)) |sparse| return sparse;
    }
    return self.qmatmul(x, &self.head.linear);
}

/// The trunk's full vocabulary projection of `x` (an MTP head's draft logits).
pub fn lmHeadLogits(self: *const Trunk, x: mlx.mlx_array) !mlx.mlx_array {
    return self.lmHeadProject(x, false);
}

/// The readout's width, whichever way the pack stores the head.
pub fn lmHeadRows(self: *const Trunk) c_int {
    return if (trunk_stq.isStq(self.head.w)) @intCast(trunk_stq.outDim(self.head.w)) else mlx.getShape(self.head.w)[0];
}

/// Resolve per-weight quant params without an activation hint — for callers
/// like the embedding gather whose tensors follow the model-wide scheme.
pub inline fn quantParamsFor(self: *const Trunk, w: mlx.mlx_array, sc: mlx.mlx_array) error{InvalidQuantParams}!QuantParams {
    return self.quantParamsHinted(w, sc, null);
}

/// Resolve per-weight (bits, group_size, mode) with a lazy cache keyed by
/// the scales array pointer. First touch computes params from the scales
/// dtype + shapes (~4 FFI calls); subsequent calls are a single pointer
/// compare. `in_dim` is the weight's input dimension when the caller knows
/// it (activation inner dim) — required to disambiguate (bits, group_size)
/// for affine-override tensors inside a non-affine model.
/// Thread-safety: generation is single-threaded.
pub inline fn quantParamsHinted(self: *const Trunk, w: mlx.mlx_array, sc: mlx.mlx_array, in_dim: ?u32) error{InvalidQuantParams}!QuantParams {
    const key_raw = sc.ctx orelse return .{
        .bits = self.config.quant_bits,
        .group_size = self.config.quant_group_size,
        .mode = self.config.quant_mode,
    };
    const cache = self.cells.bits_cache orelse return try computeQuantParams(&self.config, w, sc, in_dim);
    const start = BitsCache.slot(key_raw);
    var i: usize = 0;
    while (i < 4) : (i += 1) {
        const idx = (start + i) & (BITS_CACHE_CAP - 1);
        const entry = cache.keys[idx];
        if (entry == key_raw) {
            return .{
                .bits = cache.vals_bits[idx],
                .group_size = @as(u32, cache.vals_gs_div8[idx]) * 8,
                .mode = @fromBackingInt(@intCast(cache.vals_mode[idx])),
            };
        }
        if (entry == null) {
            const detected = try computeQuantParams(&self.config, w, sc, in_dim);
            _ = cache.put(key_raw, detected);
            return detected;
        }
    }
    // Probe window saturated — fall through to direct detect, no cache write.
    return try computeQuantParams(&self.config, w, sc, in_dim);
}

pub inline fn rmsNorm(self: *const Trunk, x: mlx.mlx_array, w: mlx.mlx_array) !mlx.mlx_array {
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_fast_rms_norm(&result, x, w, self.config.rms_norm_eps, self.s));
    return result;
}

/// Raw embedding-table lookup: gather + dequant — no
/// normed-embeddings RMS norm, no emb.scale. The DFlash noise embeds are
/// contractually the raw table rows (the reference calls `F.embedding`
/// on the weight directly — the un-foldable embed norm is exactly what
/// makes this hook possible); the trunk's own forward goes through
/// `embedding`, which layers the norm/scale on top of this. Returns
/// `[B, L, hidden]` bf16 (MiMo dense tables retain their dtype), caller frees.
pub fn rawEmbedding(self: *const Trunk, token_ids: mlx.mlx_array) !mlx.mlx_array {
    if (self.emb.w.ctx == null) return error.MissingWeight;
    const batch, const seq_len = try mlx.shapeOf(token_ids, 2);

    const flat_shape = [_]c_int{batch * seq_len};
    var flat_ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat_ids);
    try mlx.check(mlx.mlx_reshape(&flat_ids, token_ids, &flat_shape, 1, self.s));

    var taken_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(taken_w);
    try mlx.check(mlx.mlx_take_axis(&taken_w, self.emb.w, flat_ids, 0, self.s));

    var emb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(emb);
    if (self.emb.s.ctx == null) {
        // MiMo's residual dtype follows its dense embedding table.
        const dtype = if (arch_config.fact(&self.config, "residual_from_embedding"))
            mlx.mlx_array_dtype(taken_w)
        else
            mlx.mlx_dtype.bfloat16;
        try mlx.check(mlx.mlx_astype(&emb, taken_w, dtype, self.s));
    } else {
        var taken_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(taken_s);
        try mlx.check(mlx.mlx_take_axis(&taken_s, self.emb.s, flat_ids, 0, self.s));
        // Bias-less modes (mxfp4/mxfp8) have a null-ctx emb.b —
        // mlx_take_axis on a null handle aborts, so gather only when present.
        var taken_b = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(taken_b);
        if (self.emb.b.ctx != null) {
            try mlx.check(mlx.mlx_take_axis(&taken_b, self.emb.b, flat_ids, 0, self.s));
        }
        const emb_qp = try self.quantParamsHinted(self.emb.w, self.emb.s, self.config.hidden_size);
        try mlx.check(mlx.mlx_dequantize(
            &emb,
            taken_w,
            taken_s,
            taken_b,
            mlx.mlx_optional_int.some(@intCast(emb_qp.group_size)),
            mlx.mlx_optional_int.some(@intCast(emb_qp.bits)),
            emb_qp.mode.cstr(),
            .{}, // global_scale (null)
            .{ .value = .bfloat16, .has_value = true },
            self.s,
        ));
    }

    const out_shape = [_]c_int{ batch, seq_len, @intCast(self.config.hidden_size) };
    var reshaped = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(reshaped);
    try mlx.check(mlx.mlx_reshape(&reshaped, emb, &out_shape, 3, self.s));
    return reshaped;
}

pub fn embedding(self: *const Trunk, token_ids: mlx.mlx_array) !mlx.mlx_array {
    if (try arch_state_mod.rawEmbedding(&self.arch_state, token_ids)) |e| return e;
    const raw = try self.rawEmbedding(token_ids);

    if (self.emb.scale) |scale| {
        defer _ = mlx.mlx_array_free(raw);
        var scaled = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(scaled);
        try mlx.check(mlx.mlx_multiply(&scaled, raw, scale, self.s));
        return scaled;
    }
    return raw;
}

/// Splice vision embeddings into text embeddings at image_token_id positions.
/// h: [B, seq_len, hidden] text embeddings
/// token_ids: [B, seq_len] original token IDs
/// vision_emb: [B, N_img, hidden] vision embeddings
/// Returns new h with vision embeddings replacing image token positions.
/// masked_scatter: replaces image token positions with vision features.
/// Matches Python reference: cumsum-based indexing into flattened source.
pub fn spliceVisionEmbeddings(self: *Trunk, h: mlx.mlx_array, token_ids: mlx.mlx_array, vision_emb: mlx.mlx_array, image_token_id: u32, video_token_id: u32, row_offset: usize) !mlx.mlx_array {
    return spliceVisionRows(h, token_ids, vision_emb, image_token_id, video_token_id, row_offset, self.s);
}

/// Scatter vision/audio embedding rows into `h` at placeholder-token
/// positions. `row_offset` is the number of placeholder tokens earlier
/// chunks of this prefill already consumed (chunked vision prefill): the
/// row lookup is a cumsum over THIS forward's mask, so the offset is what
/// keeps a chunk boundary inside an image from restarting the scatter at
/// row 0. Takes `h` on every path, an error's too, and returns the spliced replacement.
pub fn spliceVisionRows(h: mlx.mlx_array, token_ids: mlx.mlx_array, vision_emb: mlx.mlx_array, image_token_id: u32, video_token_id: u32, row_offset: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    errdefer _ = mlx.mlx_array_free(h);
    const h_shape = mlx.getShape(h);

    // mask = (token_ids == image_token_id) [| (token_ids == video_token_id)].
    const img_id_arr = try mlx.newInt(@intCast(image_token_id));
    defer _ = mlx.mlx_array_free(img_id_arr);
    var mask_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask_2d);
    try mlx.check(mlx.mlx_equal(&mask_2d, token_ids, img_id_arr, s));
    // Qwen video pads (`video_token_id`) ride the same row stream in prompt
    // order — the encoder output is concatenated in the order the
    // placeholder runs sit in the prompt.
    for ([_]u32{video_token_id}) |extra_id| {
        if (extra_id == 0) continue;
        const extra_arr = try mlx.newInt(@intCast(extra_id));
        defer _ = mlx.mlx_array_free(extra_arr);
        var extra_mask = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(extra_mask);
        try mlx.check(mlx.mlx_equal(&extra_mask, token_ids, extra_arr, s));
        var combined = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_logical_or(&combined, mask_2d, extra_mask, s));
        _ = mlx.mlx_array_free(mask_2d);
        mask_2d = combined;
    }

    // Expand mask to [B, seq_len, hidden] via broadcast
    const expand_shape = [_]c_int{ h_shape[0], h_shape[1], 1 };
    var mask_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask_3d);
    try mlx.check(mlx.mlx_reshape(&mask_3d, mask_2d, &expand_shape, 3, s));

    // Broadcast to full shape via logical and with ones
    var mask_expanded = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask_expanded);
    {
        var ones_h = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ones_h);
        try mlx.check(mlx.mlx_ones(&ones_h, h_shape.ptr, 3, .bool_, s));
        try mlx.check(mlx.mlx_multiply(&mask_expanded, mask_3d, ones_h, s));
    }

    // Flatten everything
    const total = h_shape[0] * h_shape[1] * h_shape[2];
    const flat_shape = [_]c_int{total};

    var mask_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask_flat);
    try mlx.check(mlx.mlx_reshape(&mask_flat, mask_expanded, &flat_shape, 1, s));

    // mask_int = mask_flat.astype(int32)
    var mask_int = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask_int);
    try mlx.check(mlx.mlx_astype(&mask_int, mask_flat, .int32, s));

    // indices = cumsum(mask_int, axis=0) - 1 + row_offset*hidden. The
    // cumsum counts masked ELEMENTS of this forward (hidden consecutive
    // per placeholder token); earlier chunks consumed row_offset rows of
    // the flat source, i.e. row_offset*hidden elements.
    var cumsum_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cumsum_arr);
    try mlx.check(mlx.mlx_cumsum(&cumsum_arr, mask_int, 0, false, true, s));
    const elem_offset: i64 = @as(i64, @intCast(row_offset)) * @as(i64, @intCast(h_shape[2]));
    const off_i = try mlx.newInt(@intCast(elem_offset - 1));
    defer _ = mlx.mlx_array_free(off_i);
    var indices = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(indices);
    try mlx.check(mlx.mlx_add(&indices, cumsum_arr, off_i, s));

    // source = vision_emb.flatten()
    const ve_shape = mlx.getShape(vision_emb);
    const source_size = ve_shape[0] * ve_shape[1] * ve_shape[2];
    const source_shape = [_]c_int{source_size};
    var source_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(source_flat);
    try mlx.check(mlx.mlx_reshape(&source_flat, vision_emb, &source_shape, 1, s));

    // indices_mod = indices % source_size
    const source_size_arr = try mlx.newInt(source_size);
    defer _ = mlx.mlx_array_free(source_size_arr);
    var indices_mod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(indices_mod);
    try mlx.check(mlx.mlx_remainder(&indices_mod, indices, source_size_arr, s));

    // aligned = source[indices_mod]
    var aligned = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(aligned);
    try mlx.check(mlx.mlx_take(&aligned, source_flat, indices_mod, s));

    // Cast aligned to bf16 to match h
    var aligned_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(aligned_bf);
    try mlx.check(mlx.mlx_astype(&aligned_bf, aligned, .bfloat16, s));

    // input_flat = h.flatten()
    var input_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(input_flat);
    try mlx.check(mlx.mlx_reshape(&input_flat, h, &flat_shape, 1, s));

    // result_flat = where(mask_flat, aligned_bf, input_flat)
    var result_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(result_flat);
    try mlx.check(mlx.mlx_where(&result_flat, mask_flat, aligned_bf, input_flat, s));

    // Reshape back to [B, seq_len, hidden]
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_reshape(&result, result_flat, h_shape.ptr, 3, s));
    _ = mlx.mlx_array_free(h);
    return result;
}

/// Apply vision embeddings to text embeddings during prefill.
/// Handles scaling and splicing at image_token_id positions.
/// Takes `h` on every path and returns the (potentially modified) h; caller should replace their h with the result.
pub fn applyVisionEmbeddingsWith(self: *Trunk, ctx: *ForwardCtx, h: mlx.mlx_array, token_ids: mlx.mlx_array) !mlx.mlx_array {
    const cfg = &self.config;
    const h_shape = mlx.getShape(h);
    // Only during prefill (seq_len > 1)
    if (h_shape[1] <= 1) return h;
    const ve = ctx.vision_embeddings orelse return h;
    if (cfg.image_token_id == 0) return h;

    // Vision embeddings come out of the MultimodalEmbedder already in text-hidden space;
    // mlx-vlm does NOT re-scale them by sqrt(hidden) the way text embeddings are scaled
    // at LM embedding time. Splice directly — scaling here corrupts the MoE router's
    // magnitude assumptions (visible as "please provide an image" responses on 26B MoE).
    return self.spliceVisionEmbeddings(h, token_ids, ve, cfg.image_token_id, cfg.video_token_id, ctx.vision_splice_offset);
}

// ── Activation functions ──

/// GELU approximate: dispatches to compiled (fused kernel) when available.
fn gelu(self: *const Trunk, x: mlx.mlx_array) !mlx.mlx_array {
    if (self.closures.gelu) |compiled| {
        const in_arr = [_]mlx.mlx_array{x};
        const in_vec = mlx.mlx_vector_array_new_data(&in_arr, 1);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array{ .ctx = null };
        try mlx.check(mlx.mlx_closure_apply(&out_vec, compiled, in_vec));
        defer _ = mlx.mlx_vector_array_free(out_vec);
        var result = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(result);
        try mlx.check(mlx.mlx_vector_array_get(&result, out_vec, 0));
        return result;
    }
    return geluUncompiled(self, x);
}

/// Raw GELU implementation (8 ops, used as fallback and as compilation source).
fn geluUncompiled(self: *const Trunk, x: mlx.mlx_array) !mlx.mlx_array {
    var x3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x3);
    try mlx.check(mlx.mlx_power(&x3, x, self.scalars.three.?, self.s));
    var inner = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inner);
    try mlx.check(mlx.mlx_multiply(&inner, self.scalars.gelu_inner.?, x3, self.s));
    var sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, x, inner, self.s));
    var scaled_val = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled_val);
    try mlx.check(mlx.mlx_multiply(&scaled_val, self.scalars.gelu_coeff.?, sum, self.s));
    var tanh_val = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tanh_val);
    try mlx.check(mlx.mlx_tanh(&tanh_val, scaled_val, self.s));
    var one_plus = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(one_plus);
    try mlx.check(mlx.mlx_add(&one_plus, self.scalars.one, tanh_val, self.s));
    var x_times = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_times);
    try mlx.check(mlx.mlx_multiply(&x_times, x, one_plus, self.s));
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_multiply(&result, x_times, self.scalars.half, self.s));
    return result;
}

pub fn silu(self: *const Trunk, x: mlx.mlx_array) !mlx.mlx_array {
    if (try mlx.engine.fusedChain(chains.silu, self.s, &.{x})) |y| return y;
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, x, self.s));
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_multiply(&result, x, sig, self.s));
    return result;
}

inline fn mlpActivation(self: *const Trunk, x: mlx.mlx_array) !mlx.mlx_array {
    return switch (self.config.hidden_act) {
        .gelu_approx => gelu(self, x),
        .gelu => geluErf(self, x),
        .silu => self.silu(x),
        .relu_sq => reluSquared(self, x),
    };
}

/// Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))), in the activation dtype.
fn geluErf(self: *const Trunk, x: mlx.mlx_array) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(x);
    const slot: ?usize = switch (dt) {
        .bfloat16 => 0,
        .float16 => 1,
        .float32 => 2,
        else => null,
    };
    var scratch: mlx.mlx_array = .{ .ctx = null };
    defer if (scratch.ctx != null) {
        _ = mlx.mlx_array_free(scratch);
    };
    const kept: ?*trunk.TrunkConsts = if (slot != null) self.cells.consts else null;
    const inv_sqrt2 = if (kept) |c| blk: {
        const i = slot.?;
        if (c.inv_sqrt2[i] == null) c.inv_sqrt2[i] = try scalarOf(0.70710678118654752, dt, self.s);
        break :blk c.inv_sqrt2[i].?;
    } else blk: {
        scratch = try scalarOf(0.70710678118654752, dt, self.s);
        break :blk scratch;
    };
    var scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    try mlx.check(mlx.mlx_multiply(&scaled, x, inv_sqrt2, self.s));
    var erf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(erf);
    try mlx.check(mlx.mlx_erf(&erf, scaled, self.s));
    var one_plus = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(one_plus);
    try mlx.check(mlx.mlx_add(&one_plus, self.scalars.one, erf, self.s));
    var x_times = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_times);
    try mlx.check(mlx.mlx_multiply(&x_times, x, one_plus, self.s));
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_multiply(&result, x_times, self.scalars.half, self.s));
    return result;
}

fn reluSquared(self: *const Trunk, x: mlx.mlx_array) !mlx.mlx_array {
    var relu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(relu);
    const mask_scalars = try maskScalars(self);
    defer mask_scalars.deinit();
    try mlx.check(mlx.mlx_maximum(&relu, x, mask_scalars.zero, self.s));
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_square(&result, relu, self.s));
    return result;
}

// ── Conv1d with cache (GatedDeltaNet) ──

/// Fused GeGLU: gelu(gate) * up in a single compiled kernel.
/// Falls back to separate ops if not compiled.
pub fn computeGeglu(self: *const Trunk, gate: mlx.mlx_array, up: mlx.mlx_array) !mlx.mlx_array {
    if (self.closures.geglu) |compiled| {
        const in_arr = [_]mlx.mlx_array{ gate, up };
        const in_vec = mlx.mlx_vector_array_new_data(&in_arr, 2);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array{ .ctx = null };
        try mlx.check(mlx.mlx_closure_apply(&out_vec, compiled, in_vec));
        defer _ = mlx.mlx_vector_array_free(out_vec);
        var result = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(result);
        try mlx.check(mlx.mlx_vector_array_get(&result, out_vec, 0));
        return result;
    }
    // silu: one bit-exact fused kernel (see trunk_kernels.fusedSwiGLU).
    if (self.config.hidden_act == .silu) {
        if (try trunk_kernels.fusedSwiGLU(self.s, gate, up)) |fused| return fused;
    }
    // Fallback: separate activation + multiply
    const activated = try mlpActivation(self, gate);
    defer _ = mlx.mlx_array_free(activated);
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_multiply(&result, activated, up, self.s));
    return result;
}

/// SwiGLU: silu(gate) * x
pub fn swiglu(self: *const Trunk, gate: mlx.mlx_array, x: mlx.mlx_array) !mlx.mlx_array {
    const activated = try self.silu(gate);
    defer _ = mlx.mlx_array_free(activated);
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_multiply(&result, activated, x, self.s));
    return result;
}

// ── Forward dispatch ──

const EVAL_EVERY_N_LAYERS: u32 = 48;
/// One value for the prefill loops AND the admission bill: at most `cadence + 1`
/// linear layers hold a chunk-wide stream between cadence points.
pub const PREFILL_EVAL_CADENCE_DEFAULT: u32 = 4;
pub const MOE_EVAL_EVERY_N_LAYERS: u32 = PREFILL_EVAL_CADENCE_DEFAULT;
const RECURRENCE_EVAL_INTERVAL: usize = 32;

/// Per-layer prefill transient (bytes) above which the layer loop eval()s
/// after EVERY layer instead of the coarse default cadence. Between eval
/// points ~3 layers' transients coexist under MLX lazy eval, so a
/// multi-GB transient triples; eval-per-layer bounds peak to ~1 layer.
/// Two transients count (both scale with total_kv, so short prompts keep
/// the coarse cadence and pay nothing):
///   - the composed-SDPA score tensor [heads, chunk, total_kv] — only for
///     head_dims no fused kernel covers (prefillHeadDimFused: <= 128 via
///     MLX, 256 via sushi_attn_p256; unfused only via the kill switch or an
///     exotic dim);
///   - the dense-fp16 rebuild of a quantized KV cache (denseView runs
///     per layer under --kv-quant, over the FULL cache).
/// Budget calibrated live (M4 Max):
/// eval-per-layer costs ~4.5% prefill at a 5K prompt (845 MB scores —
/// below this budget, coarse cadence kept) and ~0% at 102K (3.4 GB
/// scores — flips to per-layer, peak 51.6 -> 27.0 GB, prefill +14%).
/// 2 GiB puts the flip at ~8K tokens on 16-head/256-hd geometry, where
/// the ~3% sync cost buys a 13.7 -> 4.3 GB transient bound — the margin
/// that keeps a 32 GB Mac serving a 26B alive.
const PREFILL_EVAL_TRANSIENT_BUDGET: u64 = 2 << 30;

/// Forwards narrower than this skip the mid-loop eval cadence entirely.
/// Spec-decode VERIFY forwards (PLD/drafter/MTP: seq 2..~9) ride the
/// prefill layer loops because they're multi-token, but their lazy-graph
/// transients are decode-scale (KB-MB) — the periodic eval() that bounds
/// GB-scale prefill-chunk transients only costs them synchronous
/// pipeline drains. Measured (qwen3.6-27B, 64 layers, cadence 4 = 16
/// drains per MTP round): depth-1 rounds 48 ms where the AR forward is
/// ~34 ms, and the drain tax grows superlinearly with draft depth.
/// seq-1 decode never ran cadence evals, so exempting verify-width
/// forwards bounds nothing that wasn't already unbounded at decode.
pub const PREFILL_EVAL_MIN_SEQ: c_int = 32;

/// Pure gate: does the mid-loop eval cadence apply to a forward of this
/// width? (True = real prefill chunk; false = decode/spec-verify shape.)
pub fn prefillEvalCadenceApplies(seq_len: c_int) bool {
    return seq_len >= PREFILL_EVAL_MIN_SEQ;
}

/// The cadence eval must NAME every conv_state beside `h`: the owned tail copy is
/// not in the residual's graph, so `mlx_array_eval(h)` alone would leave it lazy
/// and still holding its chunk parent. Re-appending an evaluated array is free.
pub fn evalCadencePoint(h: mlx.mlx_array, ssm_entries: ?[]SSMCacheEntry) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    _ = mlx.mlx_vector_array_append_value(vec, h);
    var extra: u64 = 0;
    if (ssm_entries) |entries| {
        for (entries) |*e| {
            if (e.initialized and e.conv_state.ctx != null) {
                _ = mlx.mlx_vector_array_append_value(vec, e.conv_state);
                extra += 1;
            }
            if (e.initialized and e.ssm_state.ctx != null) {
                _ = mlx.mlx_vector_array_append_value(vec, e.ssm_state);
                extra += 1;
            }
        }
    }
    if (extra == 0) {
        try mlx.check(mlx.mlx_array_eval(h));
        return;
    }
    ssm_cache.cadence_conv_eval_count += extra;
    try mlx.check(mlx.mlx_eval(vec));
}

/// Decode-side intra-step async-eval ladder.
///
/// A decode step builds ~40 layers of graph on the CPU before anything is
/// evaluated, so the GPU sits idle through the build and the CPU sits idle
/// through the execution. `mlx_async_eval` at a layer boundary hands the
/// prefix of the graph to the GPU WITHOUT blocking, so the two overlap
/// inside one token. It adds no op and changes no value — the same graph is
/// evaluated in the same order, just started earlier — so output is
/// bit-identical with the ladder on or off.
///
/// This is distinct from the BLOCKING prefill cadence above, which exists
/// to bound transient memory on wide forwards; the ladder is additive and
/// never replaces it.
///
/// DEFAULT OFF — measured, not assumed. The mlxfast-challenge tree gets
/// +9.7% from exactly this (their `DARKBLOOM_DECODE_ASYNC_STAGE`), but
/// their worker cannot pipeline BETWEEN steps: its protocol is one token
/// per request, so the ladder is the only overlap it can buy. sushi
/// already overlaps at the step boundary (`generate.zig`'s build-next →
/// async_eval → resolve-pending), so the overlap is already collected and
/// the ladder only adds submissions. Swept on a 40-layer MoE / M4 Max,
/// 512-token prompt / 128 decode steps, medians of 2:
///   off 39.88 | stride 8 40.22 | 4 40.37 | 2 41.08 | 1 41.49 ms/token
/// Monotonically worse as the stride tightens. Kept as a knob because the
/// balance is per-arch (a model with a much cheaper CPU-side graph could
/// still be build-bound), but it ships off and any future default-on needs
/// its own A/B on the arch in question. Batched Qwen4 has a separate stride.
///
/// `SUSHI_DECODE_ASYNC_LADDER` picks the boundary set:
///   unset / "0" / "off"  disabled (the shipped default)
///   "auto"               every 8th layer
///   "<n>"                every n-th layer
/// Only decode-width forwards ladder: a spec-verify or prefill forward
/// already has enough GPU work per layer to keep the device busy, and an
/// async eval mid-verify would fight the cadence's memory bound.
pub fn decodeAsyncLadderStride(raw: ?[]const u8) u32 {
    const v = raw orelse return 0;
    if (v.len == 0 or std.mem.eql(u8, v, "0") or std.mem.eql(u8, v, "off")) return 0;
    if (std.mem.eql(u8, v, "auto")) return DECODE_ASYNC_LADDER_AUTO;
    return std.fmt.parseInt(u32, v, 10) catch 0;
}

const DECODE_ASYNC_LADDER_AUTO: u32 = 8;

/// Fire the ladder at this layer boundary, if it is one. `h` is the live
/// residual; handing it to `mlx_async_eval` starts every op it depends on.
pub fn ladderStep(self: *Trunk, h: mlx.mlx_array, layer_idx: usize, seq_len: c_int) void {
    ladderStepMulti(&.{h}, self.decode_async_ladder, layer_idx, seq_len);
}

pub fn ladderStepMulti(arrs: []const mlx.mlx_array, stride: u32, layer_idx: usize, seq_len: c_int) void {
    if (seq_len != 1 or stride == 0 or (layer_idx + 1) % stride != 0) return;
    const vec = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    // Best-effort: a failed async eval is a missed overlap, never a wrong
    // answer — the value is computed by the step's own terminal eval.
    _ = mlx.mlx_async_eval(vec);
    if (!moe_gqmv.decode_ladder_engaged) {
        moe_gqmv.decode_ladder_engaged = true;
        log.info("[decode] async-eval ladder engaged: stride={d}\n", .{stride});
    }
}

/// Pure cadence pick for the prefill layer loops (standard/MoE/hybrid).
pub fn prefillEvalCadence(
    default_cadence: u32,
    head_dim: u32,
    n_heads: u32,
    kv_heads: u32,
    chunk_len: u64,
    total_kv: u64,
    kv_dequant: bool,
) u32 {
    const scores: u64 = if (!prefillHeadDimFused(head_dim)) @as(u64, n_heads) * chunk_len * total_kv * 2 else 0;
    const dequant: u64 = if (kv_dequant) 2 * total_kv * @as(u64, kv_heads) * @as(u64, head_dim) * 2 else 0;
    return if (scores + dequant > PREFILL_EVAL_TRANSIENT_BUDGET) 1 else default_cadence;
}

// Per-model forward code lives in the model files; these keep the method API.

/// Free compiled JIT closures (`closures.gelu` / `closures.geglu` /
/// `closures.moe_routing`). They get
/// bound to the calling thread's mlx GPU stream at compile time; once
/// inference moves to a different thread (Phase 2 scheduler) calls
/// against them fail with "no Stream(gpu, N) in current thread". Clear
/// them here so subsequent forward calls take the unfused fallback path,
/// then optionally re-warm on the new thread to recompile against its
/// own stream.
pub fn clearCompiledClosures(self: *Trunk) void {
    self.closures.clear();
    arch_state_mod.clearCompiled(&self.arch_state);
}

/// Binds this model's own request state, its KV cache and QSA histories, for a pass no request runs (a warm, a KLD
/// run, a capture) that writes `rows` rows: an unbound cache cannot grow (`KVCache.grownCapacity`), and a pass past
/// `rows` grows to exactly its own.
pub fn bindOwnRows(self: *Trunk, rows: usize) void {
    self.cache.bound(rows);
    // The MTP head's cache rides the model's state (`arch_state.headCache`, read-only there): bound with it.
    if (arch_state_mod.headCache(&self.arch_state)) |head| @constCast(head).bound(rows);
    prefix_arch.aux.reserveQsaHistoryWithHead(self.ssm_entries, arch_state_mod.headEntry(&self.arch_state), .{ .end = rows });
}

/// Pre-fault weight pages and trigger first-touch kernel compiles before
/// the first real request so cold prefill doesn't pay 800+ms of GPU page
/// faulting. Runs three forward passes:
///   1. [1, 1] decode-shape: faults embed matrix + compiles decode kernel
///   2. [1, 8] prefill-shape: compiles short-prefill kernel
/// then resets the cache so the first real request starts from clean state.
/// Idempotent — calling twice is wasted work but not incorrect.
pub fn warmupTrunk(self: *Trunk) !void {
    forward_diag.moe_dump_warmup_depth += 1;
    defer forward_diag.moe_dump_warmup_depth -= 1;
    const dummy_id: i32 = 0; // BOS-ish placeholder; the actual id doesn't matter for warmup
    const decode_shape = [_]c_int{ 1, 1 };
    const decode_input = try mlx.newData(&dummy_id, &decode_shape, .int32);
    defer _ = mlx.mlx_array_free(decode_input);
    self.bindOwnRows(1);
    const decode_logits = try self.forward(decode_input);
    _ = mlx.mlx_array_free(decode_logits);
    // Materialize the cache update so subsequent forwards see initialized entries.
    {
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        for (self.cache.entries) |*entry| {
            if (!entry.initialized) continue;
            _ = mlx.mlx_vector_array_append_value(eval_vec, entry.keys.array);
            _ = mlx.mlx_vector_array_append_value(eval_vec, entry.values.array);
        }
        try mlx.check(mlx.mlx_eval(eval_vec));
    }
    _ = mlx.mlx_clear_cache();

    // Reset before the prefill-shape pass so we exercise the cold-init path,
    // not the partial-cache path.
    try self.resetCache();

    const ids_8 = [_]i32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const prefill_shape = [_]c_int{ 1, 8 };
    const prefill_input = try mlx.newData(&ids_8, &prefill_shape, .int32);
    defer _ = mlx.mlx_array_free(prefill_input);
    self.bindOwnRows(ids_8.len);
    const prefill_logits = try self.forward(prefill_input);
    _ = mlx.mlx_array_free(prefill_logits);
    {
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        for (self.cache.entries) |*entry| {
            if (!entry.initialized) continue;
            _ = mlx.mlx_vector_array_append_value(eval_vec, entry.keys.array);
            _ = mlx.mlx_vector_array_append_value(eval_vec, entry.values.array);
        }
        try mlx.check(mlx.mlx_eval(eval_vec));
    }
    // Pre-compile active FP8/MXFP8 INT8 NAX prefill kernels on legacy MLX paths
    // (no-op on Cooler where `sushi.metallib` precompiles them, or on non-FP8 models).
    {
        const fp8_block = @import("fp8_block.zig");
        var has_fp8_block_dense = self.config.fp8_block128_trunk;
        var qkv_splits: [8]fp8_block.RowSplit = undefined;
        var qkv_split_len: usize = 0;
        if (self.moe_layers) |layers| {
            for (layers, 0..) |*lw, li| {
                switch (lw.attn) {
                    .full => |*fa| {
                        if (fa.q == .fp8_block or fa.k == .fp8_block or fa.v == .fp8_block or fa.o == .fp8_block) {
                            has_fp8_block_dense = true;
                        }
                        if (fa.q == .fp8_block and fa.k == .absent and fa.v == .absent and fa.q_s.ctx != null) {
                            const cfg = &self.config;
                            const l: u32 = @intCast(li);
                            const h_count: usize = cfg.layerNumHeads(l);
                            const kv_h: usize = cfg.layerKVHeads(l);
                            const hd: usize = cfg.layerHeadDim(l);
                            const vhd: usize = cfg.layerVHeadDim(l);
                            const s_sh = mlx.getShape(fa.q_s);
                            if (s_sh.len >= 1 and s_sh[0] > 0 and h_count > 0 and kv_h > 0 and hd > 0 and vhd > 0) {
                                if (fp8_block.RowSplit.qkv(h_count * hd, kv_h * hd, kv_h * vhd, @intCast(s_sh[0]))) |raw_split| {
                                    var split = raw_split;
                                    split.v_scale = cfg.attention_value_scale;
                                    const vsb: u32 = @bitCast(split.v_scale);
                                    var seen = false;
                                    for (qkv_splits[0..qkv_split_len]) |prev| {
                                        if (prev.tp == split.tp and std.mem.eql(u32, &prev.parts, &split.parts) and @as(u32, @bitCast(prev.v_scale)) == vsb) {
                                            seen = true;
                                            break;
                                        }
                                    }
                                    if (!seen and qkv_split_len < qkv_splits.len) {
                                        qkv_splits[qkv_split_len] = split;
                                        qkv_split_len += 1;
                                    }
                                } else |_| {}
                            }
                        }
                    },
                    .linear => |*la| {
                        if (la.qkv == .fp8_block or la.z == .fp8_block or la.out == .fp8_block) has_fp8_block_dense = true;
                    },
                }
                switch (lw.mlp) {
                    .dense => |*dm| {
                        if (dm.gate == .fp8_block or dm.up == .fp8_block or dm.down == .fp8_block) has_fp8_block_dense = true;
                    },
                    .moe => |*mm| {
                        if (mm.shared_gate == .fp8_block or mm.shared_up == .fp8_block or mm.shared_down == .fp8_block) has_fp8_block_dense = true;
                    },
                }
            }
        }
        const has_fp8_block_gather = self.config.expert_layout == .fp8_individual and self.config.num_experts > 0;
        const has_mxfp8_dense = self.config.quant_mode == .mxfp8;
        if (has_fp8_block_dense or qkv_split_len > 0 or has_fp8_block_gather or has_mxfp8_dense) {
            const res_dtype: mlx.mlx_dtype = if (self.emb.s.ctx == null and self.emb.w.ctx != null and arch_config.fact(&self.config, "residual_from_embedding"))
                mlx.mlx_array_dtype(self.emb.w)
            else
                .bfloat16;
            try @import("fp8_int8_nax.zig").warmMlxKernels(self.s, .{
                .dtype = res_dtype,
                .fp8_block_dense = has_fp8_block_dense,
                .fp8_block_qkv_splits = qkv_splits[0..qkv_split_len],
                .fp8_block_gather = has_fp8_block_gather,
                .mxfp8_dense = has_mxfp8_dense,
                .mxfp8_gather = false,
            });
        }
    }
    _ = mlx.mlx_clear_cache();
    try self.resetCache();

    // Warm legacy MLX Metal JIT pipelines for active affine INT8 NAX specs on tiny synthetic
    // tensors (< 0.1 ms GPU) so the first wide prefill avoids a ~570 ms JIT stall.
    // Skipped on Sushi Cooler (uses precompiled `sushi.metallib`).
    const affine_int8_nax = @import("affine_int8_nax.zig");
    const nax_gate = @import("nax_gate.zig");
    if (!mlx.engine.isStream(self.s) and affine_int8_nax.enabled() and nax_gate.verifyQmmNaxAvailable()) {
        try affine_int8_nax.warmMlxKernelsForConfig(self.s, &self.config);
    }
}

// A throw-away slot for the spec warm-up: its own KV, SSM entries and context, so nothing
// the warm-up forwards reaches the model's own state or the round-cost table.
pub const SpecWarmSlot = struct {
    cache: KVCache,
    off: usize = 0,
    entries: []SSMCacheEntry,
    ctx: ForwardCtx = undefined,

    /// `rows`: the rows the slot's widest pass writes, where its cache and QSA histories are bound; a request run
    /// on the slot binds them at its own (`generate.reserveRequestCapacity`), and a pass past them grows to its own.
    pub fn init(xfm: *Trunk, kv_config: KVQuantConfig, rows: usize) !*SpecWarmSlot {
        const alloc = xfm.allocator;
        const n_layers = xfm.config.num_hidden_layers;
        const sl = try alloc.create(SpecWarmSlot);
        errdefer alloc.destroy(sl);
        var cache = try KVCache.initWithConfig(alloc, n_layers, kv_config);
        errdefer cache.deinit();
        cache.bound(rows);
        sl.* = .{ .cache = cache, .entries = try alloc.alloc(SSMCacheEntry, n_layers) };
        for (sl.entries) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
        prefix_arch.aux.reserveQsaHistoryWithHead(sl.entries, null, .{ .end = rows });
        sl.ctx = .{
            .cache = &sl.cache,
            .moe_seq_offset = &sl.off,
            .ssm_entries = sl.entries,
            .ssm_member_gen = ssm_cache.nextSsmMemberGen(),
            .capture_hidden = null,
            .vision_embeddings = null,
        };
        return sl;
    }

    pub fn deinit(sl: *SpecWarmSlot, alloc: std.mem.Allocator) void {
        for (sl.entries) |*e| {
            ssmFreeSpecCapture(e);
            ssm_cache.ssmFreeFixed(e);
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
            prefix_arch.aux.ssmFreeQsaState(e);
        }
        alloc.free(sl.entries);
        sl.cache.deinit();
        alloc.destroy(sl);
    }
};

pub fn specWarmIds(buf: []i32) mlx.HostArrayRefused!mlx.mlx_array {
    for (buf, 0..) |*t, i| t.* = @intCast((i * 7919 + 13) % 40000);
    const shape = [_]c_int{ 1, @intCast(buf.len) };
    return try mlx.newData(buf.ptr, &shape, .int32);
}

pub fn specWarmEvalFree(arrays: []const mlx.mlx_array) void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (arrays) |a| {
        if (a.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, a);
    }
    _ = mlx.mlx_eval(vec);
    for (arrays) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    }
}

/// Variant of `forwardWith` that overrides `ctx.capture_hidden` for this
/// call only (saved and restored on exit). Used by per-slot generators
/// (Phase 2) so the capture target is request-local without mutating
/// shared state on the ctx.
pub fn forwardWithCapture(
    self: *Trunk,
    ctx: *ForwardCtx,
    token_ids: mlx.mlx_array,
    out_hidden: *mlx.mlx_array,
) !mlx.mlx_array {
    const saved = ctx.capture_hidden;
    ctx.capture_hidden = out_hidden;
    defer ctx.capture_hidden = saved;
    return self.forwardWith(ctx, token_ids);
}

/// Like `forwardWithCapture` but ALSO captures the full `[B, L, H]`
/// post-final-norm hidden (all positions) into `out_hidden_all`. The MTP
/// verify forward needs the last-position hidden (next round's h_prev)
/// and every position's hidden (committed-history re-append) in one pass.
pub fn forwardWithCaptureAll(
    self: *Trunk,
    ctx: *ForwardCtx,
    token_ids: mlx.mlx_array,
    out_hidden: *mlx.mlx_array,
    out_hidden_all: *mlx.mlx_array,
) !mlx.mlx_array {
    const saved = ctx.capture_hidden;
    const saved_all = ctx.capture_hidden_all;
    ctx.capture_hidden = out_hidden;
    ctx.capture_hidden_all = out_hidden_all;
    defer {
        ctx.capture_hidden = saved;
        ctx.capture_hidden_all = saved_all;
    }
    return self.forwardWith(ctx, token_ids);
}

pub const VerifyLaps = struct {
    build_ns: u64 = 0,
    ple_ns: u64 = 0,
    ple_sync_ns: u64 = 0,
};

pub const VerifyRollback = struct {
    const KvMark = struct { offset: usize, initialized: bool };
    const SavedQsaPooled = union(enum) {
        /// Snapshot owns the pooled blocks directly (or `.ctx == null` when `keep_blocks == 0`).
        owned: mlx.mlx_array,
        /// `capture` dropped `snap.qsa_pooled` so `entry.qsa_pooled_buf` kept sole ownership for in-place appends;
        /// `restore` re-slices `qsa_pooled_buf` (swapping back from `qsa_pooled_alt` if verify swapped them).
        reslice_buf: struct { buf_ctx: ?*anyopaque, blocks: c_int },
    };
    const SavedSsm = struct {
        snap: SSMCacheEntrySnapshot,
        key_buf_ctx: ?*anyopaque,
        pooled: SavedQsaPooled,
    };

    allocator: std.mem.Allocator,
    xfm: *Trunk,
    ctx: *ForwardCtx,
    kv_marks: []KvMark,
    cache_step: usize,
    ssm: []SavedSsm,
    offset: usize,

    pub fn capture(xfm: *Trunk, ctx: *ForwardCtx) !@This() {
        const marks = try xfm.allocator.alloc(KvMark, ctx.cache.entries.len);
        errdefer xfm.allocator.free(marks);
        for (ctx.cache.entries, marks) |entry, *mark| mark.* = .{ .offset = entry.offset, .initialized = entry.initialized };
        const entries = ctx.ssm_entries orelse &.{};
        const states = try xfm.allocator.alloc(SavedSsm, entries.len);
        for (entries, states) |*entry, *saved| {
            var snap = ssmSnapshot(entry, xfm.s);
            const keep_blocks: c_int = if (snap.qsa_ratio > 0) @divTrunc(snap.qsa_rows, snap.qsa_ratio) else 0;
            // Pre-allocated `qsa_pooled_buf` is append-only across a verify forward (like KV):
            // drop the snapshot's handle only when `qsa_pooled_buf` actually backs `keep_blocks`,
            // so the forward retains sole ownership and `restore` can safely re-slice it.
            const can_reslice_pooled = entry.qsa_pooled_buf.array.ctx != null and
                (keep_blocks == 0 or (snap.qsa_pooled.ctx != null and
                    entry.qsa_pooled_blocks == keep_blocks and
                    mlx.getShape(snap.qsa_pooled)[1] == keep_blocks and
                    mlx.getShape(entry.qsa_pooled_buf.array)[1] >= keep_blocks));
            const pooled: SavedQsaPooled = if (can_reslice_pooled) blk: {
                if (snap.qsa_pooled.ctx != null) {
                    _ = mlx.mlx_array_free(snap.qsa_pooled);
                    snap.qsa_pooled = .{ .ctx = null };
                }
                break :blk .{ .reslice_buf = .{ .buf_ctx = entry.qsa_pooled_buf.array.ctx, .blocks = keep_blocks } };
            } else blk: {
                const owned = snap.qsa_pooled;
                snap.qsa_pooled = .{ .ctx = null };
                break :blk .{ .owned = owned };
            };
            saved.* = .{
                .snap = snap,
                .key_buf_ctx = entry.qsa_key_buf.array.ctx,
                .pooled = pooled,
            };
        }
        return .{ .allocator = xfm.allocator, .xfm = xfm, .ctx = ctx, .kv_marks = marks, .cache_step = ctx.cache.step, .ssm = states, .offset = ctx.moe_seq_offset.* };
    }

    pub fn restore(self: *@This()) void {
        for (self.ctx.cache.entries, self.kv_marks) |*current, saved| {
            if (!saved.initialized) {
                freeKVEntry(current);
                current.* = newEmptyKVEntry();
            } else {
                // As with KVCache.restore, the next update rebuilds views from the retained prefix.
                inline for (.{ "key_view", "value_view", "key_scales_view", "key_biases_view", "value_scales_view", "value_biases_view" }) |field| {
                    _ = mlx.mlx_array_free(@field(current, field));
                    @field(current, field) = mlx.mlx_array_new();
                }
            }
            current.offset = saved.offset;
        }
        self.ctx.cache.step = self.cache_step;
        self.ctx.moe_seq_offset.* = self.offset;
        if (self.ctx.ssm_entries) |entries| {
            for (entries, self.ssm) |*entry, *saved| {
                _ = mlx.mlx_array_free(entry.conv_state);
                _ = mlx.mlx_array_free(entry.ssm_state);
                ssmFreeSpecCapture(entry);
                entry.conv_state = saved.snap.conv_state;
                entry.ssm_state = saved.snap.ssm_state;
                saved.snap.conv_state = .{ .ctx = null };
                saved.snap.ssm_state = .{ .ctx = null };
                entry.initialized = saved.snap.initialized;
                entry.ple_prev = saved.snap.ple_prev;
                entry.ple_prev_valid = saved.snap.ple_prev_valid;
                if (entry.aux_state.ctx != null) _ = mlx.mlx_array_free(entry.aux_state);
                entry.aux_state = saved.snap.aux_state;
                saved.snap.aux_state = .{ .ctx = null };
                entry.qsa_ratio = saved.snap.qsa_ratio;
                entry.qsa_hist_rows = saved.snap.qsa_rows;
                if (entry.aux_state.ctx == null) {
                    entry.qsa_key_rows = 0;
                } else if (entry.qsa_key_buf.array.ctx != null and entry.qsa_key_buf.array.ctx == saved.key_buf_ctx) {
                    entry.qsa_key_rows = mlx.getShape(entry.aux_state)[1];
                } else if (saved.key_buf_ctx != null and entry.qsa_key_alt.array.ctx == saved.key_buf_ctx) {
                    std.mem.swap(@TypeOf(entry.qsa_key_buf), &entry.qsa_key_buf, &entry.qsa_key_alt);
                    entry.qsa_key_rows = mlx.getShape(entry.aux_state)[1];
                } else if (entry.qsa_key_buf.array.ctx == null) {
                    entry.qsa_key_rows = mlx.getShape(entry.aux_state)[1];
                } else {
                    entry.qsa_key_rows = 0;
                }
                switch (saved.pooled) {
                    .reslice_buf => |rb| {
                        if (entry.qsa_pooled_buf.array.ctx != rb.buf_ctx and rb.buf_ctx != null and entry.qsa_pooled_alt.array.ctx == rb.buf_ctx) {
                            std.mem.swap(@TypeOf(entry.qsa_pooled_buf), &entry.qsa_pooled_buf, &entry.qsa_pooled_alt);
                        }
                        if (entry.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(entry.qsa_pooled);
                        entry.qsa_pooled = .{ .ctx = null };
                        entry.qsa_pooled_blocks = 0;
                        if (rb.blocks > 0 and entry.qsa_pooled_buf.array.ctx != null and mlx.getShape(entry.qsa_pooled_buf.array)[1] >= rb.blocks) {
                            const owned = if (mlx.engine.isStream(self.xfm.s)) mlx.engine.widePhase() else null;
                            defer if (owned) |w| w.end();
                            const sh = mlx.getShape(entry.qsa_pooled_buf.array);
                            var view = mlx.mlx_array_new();
                            if (mlx.mlx_slice(&view, entry.qsa_pooled_buf.array, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ sh[0], rb.blocks, sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.xfm.s) == 0) {
                                entry.qsa_pooled = view;
                                entry.qsa_pooled_blocks = rb.blocks;
                            } else {
                                _ = mlx.mlx_array_free(view);
                            }
                        }
                    },
                    .owned => |*owned_pooled| {
                        if (entry.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(entry.qsa_pooled);
                        entry.qsa_pooled = owned_pooled.*;
                        owned_pooled.* = .{ .ctx = null };
                        entry.qsa_pooled_blocks = if (entry.qsa_pooled_buf.array.ctx != null)
                            0
                        else if (entry.qsa_pooled.ctx != null)
                            mlx.getShape(entry.qsa_pooled)[1]
                        else
                            0;
                    },
                }
                if (entry.qsa_score_bank.ctx != null) _ = mlx.mlx_array_free(entry.qsa_score_bank);
                entry.qsa_score_bank = .{ .ctx = null };
                entry.qsa_score_blocks = 0;
            }
        }
        self.ctx.ssm_member_gen = ssm_cache.nextSsmMemberGen();
        self.xfm.fwd_gen +%= 1;
    }

    pub fn deinit(self: *@This()) void {
        self.allocator.free(self.kv_marks);
        for (self.ssm) |*saved| {
            ssmSnapshotDeinit(&saved.snap);
            switch (saved.pooled) {
                .owned => |*arr| {
                    if (arr.ctx != null) _ = mlx.mlx_array_free(arr.*);
                    arr.* = .{ .ctx = null };
                },
                .reslice_buf => {},
            }
        }
        self.allocator.free(self.ssm);
    }
};

pub fn forwardRowAxisVerify(
    self: *Trunk,
    token_rows: []const mlx.mlx_array,
    ctxs: []const *ForwardCtx,
    out_logits: []mlx.mlx_array,
    out_last: []mlx.mlx_array,
    out_all: []mlx.mlx_array,
    row_ns: ?[]u64,
    rollback_out: ?[]VerifyRollback,
) !void {
    std.debug.assert(token_rows.len == ctxs.len);
    std.debug.assert(out_logits.len >= token_rows.len and out_last.len >= token_rows.len and out_all.len >= token_rows.len);
    if (token_rows.len > 1 and !kv_cache.row_axis_verify_logged) {
        kv_cache.row_axis_verify_logged = true;
        log.info("[batched] row-axis mtp verify engaged (slots={d}, width={d})\n", .{ token_rows.len, mlx.getShape(token_rows[0])[1] });
    }
    verify_moe.group_rows = token_rows.len;
    defer verify_moe.group_rows = 1;
    if (row_ns) |ns| @memset(ns[0..token_rows.len], 0);
    self.spec.verify_laps = .{};
    self.releaseJoinedVerifyLogits();
    var rollback: [MAX_BATCH_ROWS]VerifyRollback = undefined;
    var n_rollback: usize = 0;
    defer for (rollback[0..n_rollback]) |*saved| saved.deinit();
    errdefer for (rollback[0..n_rollback]) |*saved| saved.restore();
    if (arch_state_mod.rowVerify(&self.arch_state) and token_rows.len > 1) {
        if (token_rows.len > MAX_BATCH_ROWS) return error.MtpBatchTooWide;
        for (ctxs) |ctx| try arch_state_mod.releaseGroup(self, ctx);
        for (ctxs, 0..) |ctx, i| {
            var snapshot_lap = io_util_mod.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
            rollback[i] = try VerifyRollback.capture(self, ctx);
            n_rollback += 1;
            if (row_ns) |ns| ns[i] = snapshot_lap.read();
        }
    }
    var lap = io_util_mod.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
    var built: usize = 0;
    var touched: usize = 0;
    errdefer {
        for (0..built) |i| {
            _ = mlx.mlx_array_free(out_logits[i]);
            _ = mlx.mlx_array_free(out_last[i]);
            _ = mlx.mlx_array_free(out_all[i]);
        }
        for (0..touched) |i| {
            arch_state_mod.discardDeferred(self, ctxs[i]);
            if (ctxs[i].ssm_entries) |entries| for (entries) |*e| ssmFreeSpecCapture(e);
        }
    }
    if (arch_state_mod.verifyRowsGrouped(self, token_rows, ctxs)) {
        const Once = struct {
            var logged = false;
        };
        if (!Once.logged) {
            Once.logged = true;
            log.info("[batched] row-axis mtp verify grouped MoE engaged (slots={d})\n", .{token_rows.len});
        }
        for (ctxs) |ctx| {
            ctx.capture_ssm_seq = true;
            ctx.lazy_ids = true;
        }
        touched = token_rows.len;
        {
            defer for (ctxs) |ctx| {
                ctx.lazy_ids = false;
                ctx.capture_ssm_seq = false;
            };
            try arch_state_mod.forwardVerifyRowsGrouped(self, token_rows, ctxs, out_logits, out_last, out_all);
        }
        built = token_rows.len;
        const group_ns = lap.read();
        self.spec.verify_laps.build_ns += group_ns;
        if (row_ns) |ns| {
            for (ns[0..token_rows.len]) |*value| value.* += group_ns;
        }
        lap.reset();
    } else {
        for (token_rows, ctxs, 0..) |row, ctx, i| {
            touched = i + 1;
            var last = mlx.mlx_array_new();
            var all = mlx.mlx_array_new();
            // Per-position SSM capture lets a partial accept roll back without a re-forward;
            // the deferred PLE leaf keeps qwen4_exp's host gather out of the graph build.
            ctx.capture_ssm_seq = ctx.ssm_entries != null;
            ctx.lazy_ids = true;
            const logits = self.forwardWithCaptureAll(ctx, row, &last, &all) catch |e| {
                ctx.lazy_ids = false;
                ctx.capture_ssm_seq = false;
                _ = mlx.mlx_array_free(last);
                _ = mlx.mlx_array_free(all);
                return e;
            };
            ctx.lazy_ids = false;
            ctx.capture_ssm_seq = false;
            out_logits[i] = logits;
            out_last[i] = last;
            out_all[i] = all;
            built = i + 1;
            const row_build_ns = lap.read();
            self.spec.verify_laps.build_ns += row_build_ns;
            lap.reset();
            if (row_ns) |ns| ns[i] += row_build_ns;
        }
    }
    // Fills the deferred PLE leaves and advances every row's n-gram history: after EVERY
    // row's build, before the first eval downstream of a leaf and before any rollback.
    try arch_state_mod.flushDeferredGroup(self, ctxs[0..token_rows.len]);
    const ple_ns = lap.read();
    self.spec.verify_laps.ple_ns = ple_ns;
    if (row_ns) |ns| ns[0] += ple_ns;
    if (rollback_out) |out| {
        @memcpy(out[0..n_rollback], rollback[0..n_rollback]);
        n_rollback = 0;
    }
}

/// Drop the published joined verify block. Called before every row-axis
/// verify and at teardown; the accept side takes ownership when it wants it.
pub fn releaseJoinedVerifyLogits(self: *Trunk) void {
    if (self.spec.verify_joined_logits.ctx == null) return;
    _ = mlx.mlx_array_free(self.spec.verify_joined_logits);
    self.spec.verify_joined_logits = .{ .ctx = null };
}

/// Hand the joined verify block to the caller (null when the projection ran
/// per row).
pub fn takeJoinedVerifyLogits(self: *Trunk) mlx.mlx_array {
    const out = self.spec.verify_joined_logits;
    self.spec.verify_joined_logits = .{ .ctx = null };
    return out;
}

/// Row `i` of `[N, S, V]` logits as an owned `[1, S, V]` array, for every row.
pub fn sliceBatchRows(allocator: std.mem.Allocator, s: mlx.mlx_stream, arr: mlx.mlx_array, n: usize) ![]mlx.mlx_array {
    const shape = mlx.getShape(arr);
    const out = try allocator.alloc(mlx.mlx_array, n);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |a| _ = mlx.mlx_array_free(a);
        allocator.free(out);
    }
    for (out, 0..) |*slot, i| {
        const i_c: c_int = @intCast(i);
        const start = [_]c_int{ i_c, 0, 0 };
        const stop = [_]c_int{ i_c + 1, shape[1], shape[2] };
        const strides = [_]c_int{ 1, 1, 1 };
        slot.* = mlx.mlx_array_new();
        built = i + 1;
        try mlx.check(mlx.mlx_slice(slot, arr, &start, 3, &stop, 3, &strides, 3, s));
    }
    return out;
}

pub fn concatAxis0(s: mlx.mlx_stream, parts: []const mlx.mlx_array) !mlx.mlx_array {
    return ssmConcatAxis0(s, parts);
}

// Pads each slot's dense KV view (shape [1, kv_h, kv_len_i, head_dim]) to a
// common kv_max along axis 2 with bf16 zeros and concatenates axis 0 →
// [N, kv_h, kv_max, head_dim]. Views come from KVCache.denseView so quant
// schemes are already dequantized; `key_not_value` selects k or v.
pub fn padAndStackBatchedKV(
    self: *const Trunk,
    views: []const DenseKVView,
    key_not_value: bool,
    kv_max: c_int,
) !mlx.mlx_array {
    const pad_axes = [_]c_int{2};
    const pad_value = try bf16Scalar(0.0, self.s);
    defer _ = mlx.mlx_array_free(pad_value);

    const padded_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(padded_vec);
    // Track padded arrays so we can free them after the concat.
    var padded_arrs = try self.allocator.alloc(mlx.mlx_array, views.len);
    defer {
        for (padded_arrs) |a| _ = mlx.mlx_array_free(a);
        self.allocator.free(padded_arrs);
    }

    for (views, 0..) |dv, i| {
        const view = if (key_not_value) dv.k else dv.v;
        const vshape = mlx.getShape(view);
        const klen: c_int = vshape[2];
        const high_pad: c_int = kv_max - klen;
        const low_pad_arr = [_]c_int{0};
        const high_pad_arr = [_]c_int{high_pad};
        padded_arrs[i] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_pad(
            &padded_arrs[i],
            view,
            &pad_axes,
            1,
            &low_pad_arr,
            1,
            &high_pad_arr,
            1,
            pad_value,
            "constant",
            self.s,
        ));
        _ = mlx.mlx_vector_array_append_value(padded_vec, padded_arrs[i]);
    }

    var stacked = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(stacked);
    try mlx.check(mlx.mlx_concatenate_axis(&stacked, padded_vec, 0, self.s));
    return stacked;
}

// Builds the additive per-slot decode mask [N,1,1,kv_max] in bf16 where
// valid columns are 0 and out-of-range columns are -inf. Computed via
// broadcasting: positions[1,1,1,kv_max] < kv_lens[N,1,1,1].
/// `[N, 1, S, kv_max]` additive mask: row j of slot n sees positions below
/// `kv_len_n - S + 1 + j` (its own causal prefix; the pad past `kv_len_n` never).
pub fn buildBatchedDecodeMask(
    self: *const Trunk,
    kv_lens: []const i32,
    kv_max: c_int,
    seq_len: c_int,
) !mlx.mlx_array {
    const N: c_int = @intCast(kv_lens.len);
    var positions = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(positions);
    try mlx.check(mlx.mlx_arange(&positions, 0, @floatFromInt(kv_max), 1, .int32, self.s));
    const pos_shape = [_]c_int{ 1, 1, 1, kv_max };
    var pos_4d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos_4d);
    try mlx.check(mlx.mlx_reshape(&pos_4d, positions, &pos_shape, 4, self.s));

    // limit[n, 0, j, 0] = kv_len_n - S + 1 + j
    var lim_buf: [MAX_BATCH_ROWS * 16]i32 = undefined;
    if (kv_lens.len * @as(usize, @intCast(seq_len)) > lim_buf.len) return error.BatchedMaskTooWide;
    for (kv_lens, 0..) |kl, n| {
        for (0..@intCast(seq_len)) |j| lim_buf[n * @as(usize, @intCast(seq_len)) + j] = kl - seq_len + 1 + @as(i32, @intCast(j));
    }
    const lim_shape = [_]c_int{ N, 1, seq_len, 1 };
    const lens_4d = try mlx.newData(lim_buf[0 .. kv_lens.len * @as(usize, @intCast(seq_len))].ptr, &lim_shape, .int32);
    defer _ = mlx.mlx_array_free(lens_4d);

    var valid = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(valid);
    try mlx.check(mlx.mlx_less(&valid, pos_4d, lens_4d, self.s));

    const mask_scalars = try maskScalars(self);
    defer mask_scalars.deinit();
    var mask = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(mask);
    try mlx.check(mlx.mlx_where(&mask, valid, mask_scalars.zero, mask_scalars.neg_inf, self.s));
    return mask;
}

// ── qwen4_exp (Qwen3.8-Flash-Next) ──

pub fn verifyFeatureEnabled(self: *const Trunk, comptime feature: trunk_kernels.SingleVerifyFeature, grouped: bool, batch: c_int, width: c_int) bool {
    if (!arch_state_mod.rowVerify(&self.arch_state)) return false;
    if (grouped) return true;
    if (@import("builtin").is_test and !trunk.single_verify_test_features[@backingInt(feature)]) return false;
    // Capture marks speculative verification. A short prefill tail has the
    // same shape but must keep the ordinary forward path and shared expert.
    return self.spec_capture_ssm and batch == 1 and width >= 2 and width <= trunk_kernels.SINGLE_VERIFY_ROWS_MAX;
}


/// The `[half]` f32 inverse-frequency spectrum this trunk ropes with. Caller owns the result.
pub fn ropeInvFreq(self: *Trunk, rope_dims: c_int, theta: f32) !mlx.mlx_array {
    const half = @divExact(rope_dims, 2);
    // YaRN: the load-time host spectrum (f64 → the tensor dtype), the SAME
    // table attention and the M-RoPE tables rotate with. Deriving inv_freq
    // from `theta` in-graph below is the unscaled rope only.
    if (self.yarnActive()) {
        const yf = self.yarn.inv_freq.?;
        std.debug.assert(half == @as(c_int, @intCast(yf.len)));
        const f32s = try self.allocator.alloc(f32, yf.len);
        defer self.allocator.free(f32s);
        for (yf, 0..) |v, i| f32s[i] = @floatCast(v);
        const shape = [_]c_int{@intCast(yf.len)};
        return try mlx.newData(f32s.ptr, &shape, .float32);
    }
    if (self.cells.consts) |c| for (c.rope_inv) |entry| if (entry) |e| {
        if (e.dims == rope_dims and e.theta == theta) {
            var shared = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(shared);
            try mlx.check(mlx.mlx_array_set(&shared, e.arr));
            return shared;
        }
    };
    var j = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(j);
    try mlx.check(mlx.mlx_arange(&j, 0, @floatFromInt(half), 1.0, .float32, self.s));
    // inv_freq_j = theta^(-2j/rope_dims) = exp(-j * 2 ln(theta) / rope_dims)
    const neg = try mlx.newFloat(-2.0 * @log(theta) / @as(f32, @floatFromInt(rope_dims)));
    defer _ = mlx.mlx_array_free(neg);
    var jl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(jl);
    try mlx.check(mlx.mlx_multiply(&jl, j, neg, self.s));
    var inv_freq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(inv_freq);
    try mlx.check(mlx.mlx_exp(&inv_freq, jl, self.s)); // [half]
    if (@import("tensor/plan/plan_api.zig").session.mode == .off) {
        if (self.cells.consts) |c| for (&c.rope_inv) |*slot| if (slot.* == null) {
            var kept = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&kept, inv_freq));
            slot.* = .{ .dims = rope_dims, .theta = theta, .arr = kept };
            break;
        };
    }
    return inv_freq;
}

/// Partial neox RoPE of `x [B,1,N,hd]` at positions `base + step*i` with explicit cos/sin.
pub fn ropeAtPositions(self: *Trunk, x: mlx.mlx_array, rope_dims: c_int, theta: f32, base: f32, step: f32, n: c_int) !mlx.mlx_array {
    return ropeAtFreqs(self, x, rope_dims, try self.ropeInvFreq(rope_dims, theta), base, step, n); // takes ownership
}

/// The shared tail of `ropeAtPositions`: rotate `x` at positions
/// `base + step*i` using the given inv_freq array (`[half]`, f32).
fn ropeAtFreqs(self: *Trunk, x: mlx.mlx_array, rope_dims: c_int, inv_freq: mlx.mlx_array, base: f32, step: f32, n: c_int) !mlx.mlx_array {
    const cs = try self.ropeCosSinFromFreqs(rope_dims, inv_freq, base, step, n, mlx.mlx_array_dtype(x));
    defer _ = mlx.mlx_array_free(cs.cos);
    defer _ = mlx.mlx_array_free(cs.sin);
    return self.ropeApplyCosSin(x, rope_dims, cs.cos, cs.sin);
}

/// The build half of `ropeAtFreqs`: cos/sin `[n, rope_dims]` for positions `base + step*i`. `inv_freq` is taken.
pub fn ropeCosSinFromFreqs(self: *Trunk, rope_dims: c_int, inv_freq: mlx.mlx_array, base: f32, step: f32, n: c_int, dt: mlx.mlx_dtype) !MropeCosSin {
    defer _ = mlx.mlx_array_free(inv_freq);
    std.debug.assert(mlx.getShape(inv_freq)[0] == @divExact(rope_dims, 2));
    var pos = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos);
    try mlx.check(mlx.mlx_arange(&pos, base, base + step * @as(f32, @floatFromInt(n)) - step * 0.5, step, .float32, self.s)); // [n]
    var pos2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos2);
    try mlx.check(mlx.mlx_reshape(&pos2, pos, &[_]c_int{ n, 1 }, 2, self.s));
    var ang = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ang);
    try mlx.check(mlx.mlx_multiply(&ang, pos2, inv_freq, self.s)); // [n, half]
    const parts = [_]mlx.mlx_array{ ang, ang };
    const vec = mlx.mlx_vector_array_new_data(&parts, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var emb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(emb);
    try mlx.check(mlx.mlx_concatenate_axis(&emb, vec, 1, self.s)); // [n, rd]
    var cos_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cos_f);
    try mlx.check(mlx.mlx_cos(&cos_f, emb, self.s));
    var sin_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sin_f);
    try mlx.check(mlx.mlx_sin(&sin_f, emb, self.s));
    var cosv = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cosv);
    try mlx.check(mlx.mlx_astype(&cosv, cos_f, dt, self.s));
    var sinv = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sinv);
    try mlx.check(mlx.mlx_astype(&sinv, sin_f, dt, self.s));
    if (self.yarnActive()) {
        const ms = try scalarOf(self.config.yarn_attention_factor, dt, self.s);
        defer _ = mlx.mlx_array_free(ms);
        var cos_s = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&cos_s, cosv, ms, self.s));
        _ = mlx.mlx_array_free(cosv);
        cosv = cos_s;
        var sin_s = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&sin_s, sinv, ms, self.s));
        _ = mlx.mlx_array_free(sinv);
        sinv = sin_s;
    }
    return .{ .cos = cosv, .sin = sinv };
}

/// The apply half of `ropeAtFreqs`: rotate the first `rope_dims` dims with borrowed cos/sin.
pub fn ropeApplyCosSin(self: *Trunk, x: mlx.mlx_array, rope_dims: c_int, cosv: mlx.mlx_array, sinv: mlx.mlx_array) !mlx.mlx_array {
    const half = @divExact(rope_dims, 2);
    const sh = mlx.getShape(x);
    const strides = [_]c_int{ 1, 1, 1, 1 };
    var xr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xr);
    try mlx.check(mlx.mlx_slice(&xr, x, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ sh[0], sh[1], sh[2], rope_dims }, 4, &strides, 4, self.s));
    var xp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xp);
    try mlx.check(mlx.mlx_slice(&xp, x, &[_]c_int{ 0, 0, 0, rope_dims }, 4, &[_]c_int{ sh[0], sh[1], sh[2], sh[3] }, 4, &strides, 4, self.s));
    var x1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x1);
    try mlx.check(mlx.mlx_slice(&x1, xr, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ sh[0], sh[1], sh[2], half }, 4, &strides, 4, self.s));
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_slice(&x2, xr, &[_]c_int{ 0, 0, 0, half }, 4, &[_]c_int{ sh[0], sh[1], sh[2], rope_dims }, 4, &strides, 4, self.s));
    var nx2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(nx2);
    try mlx.check(mlx.mlx_negative(&nx2, x2, self.s));
    const rparts = [_]mlx.mlx_array{ nx2, x1 };
    const rvec = mlx.mlx_vector_array_new_data(&rparts, 2);
    defer _ = mlx.mlx_vector_array_free(rvec);
    var rot = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rot);
    try mlx.check(mlx.mlx_concatenate_axis(&rot, rvec, -1, self.s));
    var a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_multiply(&a, xr, cosv, self.s));
    var b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.mlx_multiply(&b, rot, sinv, self.s));
    var roped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(roped);
    try mlx.check(mlx.mlx_add(&roped, a, b, self.s));
    const oparts = [_]mlx.mlx_array{ roped, xp };
    const ovec = mlx.mlx_vector_array_new_data(&oparts, 2);
    defer _ = mlx.mlx_vector_array_free(ovec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, ovec, -1, self.s));
    return out;
}
pub fn mtpProjectionRows(self: *Trunk, x: mlx.mlx_array, lin: *const Linear, lm_head: bool) !mlx.mlx_array {
    const sh = mlx.getShape(x);
    if (sh.len < 2 or sh.len > 8 or sh[0] < 1 or sh[0] > MAX_BATCH_ROWS) return error.MtpProjectionShape;
    const n: usize = @intCast(sh[0]);
    var virtual_rows: c_int = 1;
    for (sh[1 .. sh.len - 1]) |d| virtual_rows *= d;
    if (virtual_rows == 1) switch (lin.*) {
        .affine => |*a| {
            const qp = try a.params(self.linearCtx(), x);
            if (qp.mode == .affine) {
                if (try msvQmvRows(self.s, x, a.w, a.s, a.b, qp.bits, qp.group_size)) |y| return y;
            }
        },
        .trellis => {
            if (n >= 2 and !@import("sushi_exl3").trunk.gemmRows(n, self.wideRows())) {
                if (comptime @import("builtin").is_test) {
                    if (lm_head) trunk.head_rows_for_test +%= trunk_kernels.rowsOf(x);
                }
                const joined_was = @import("sushi_exl3").trunk.joinedRows(true);
                defer _ = @import("sushi_exl3").trunk.joinedRows(joined_was);
                return try self.qmatmul(x, lin);
            }
        },
        else => {},
    };
    var parts: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (parts[0..n]) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    for (0..n) |row| {
        var starts: [8]c_int = @splat(0);
        var stops: [8]c_int = @splat(0);
        const strides: [8]c_int = @splat(1);
        @memcpy(stops[0..sh.len], sh);
        starts[0] = @intCast(row);
        stops[0] = @intCast(row + 1);
        var xrow = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xrow);
        try mlx.check(mlx.mlx_slice(&xrow, x, &starts, @intCast(sh.len), &stops, @intCast(sh.len), &strides, @intCast(sh.len), self.s));
        parts[row] = if (lm_head) try self.lmHeadProject(xrow, false) else try self.qmatmul(xrow, lin);
    }
    return concatAxis0(self.s, parts[0..n]);
}

// ── Full Attention for MoE models (with optional output gate) ──

/// Build per-token interleaved-M-RoPE cos/sin [1,1,seq_len,rope_dims] (bf16).
/// Positions inside the prompt come from the explicit 3-D table; positions
/// beyond it are generated text and collapse to scalar `absolute + delta`.
/// `positions.base` lets a suffix-only speculative KV cache map its relative
/// offsets back to the full prompt table.
pub fn buildMropeCosSin(self: *Trunk, positions: mrope.PositionContext, offset: usize, seq_len: usize) !MropeCosSin {
    return self.mropeCosSinAt(positions, offset, 1, seq_len, .bfloat16);
}

pub const MropeCosSin = struct { cos: mlx.mlx_array, sin: mlx.mlx_array };

/// cos/sin [1,1,n,rope_dims] at the `n` absolute positions `start +
/// stride*i`, in `dtype`. `stride 1` = a prefill chunk; the qwen4 QSA
/// indexer ropes pooled block keys at block-START positions (`stride =
/// ratio`) — the reference reads `full_cos[group_starts]`, which is 3-D
/// inside an image and `abs + delta` past the prompt, exactly like the
/// per-token table.
pub fn mropeCosSinAt(self: *Trunk, positions: mrope.PositionContext, start: usize, stride: usize, n: usize, dtype: mlx.mlx_dtype) !MropeCosSin {
    const cfg = &self.config;
    const rope_dims: usize = @intFromFloat(@as(f32, @floatFromInt(cfg.head_dim)) * cfg.partial_rotary_factor);
    const half = rope_dims / 2;

    const inv_freq = try self.allocator.alloc(f64, half);
    defer self.allocator.free(inv_freq);
    // One spectrum for every rope consumer: the YaRN table built at load
    // (when the config scales) or the plain theta^(-2j/d) one.
    if (self.yarnActive()) {
        const yf = self.yarn.inv_freq.?;
        std.debug.assert(yf.len == half);
        @memcpy(inv_freq, yf);
    } else mrope.computeInvFreq(inv_freq, rope_dims, cfg.rope_theta);
    const sel = try self.allocator.alloc(u8, half);
    defer self.allocator.free(sel);
    mrope.interleavedSelector(sel, cfg.mrope_section);

    const cos_buf = try self.allocator.alloc(f32, n * rope_dims);
    defer self.allocator.free(cos_buf);
    const sin_buf = try self.allocator.alloc(f32, n * rope_dims);
    defer self.allocator.free(sin_buf);
    mrope.fillCosSin(cos_buf, sin_buf, positions, start, stride, n, inv_freq, sel, rope_dims, trunk_kernels.yarnMscale(cfg));
    const shape = [_]c_int{ 1, 1, @intCast(n), @intCast(rope_dims) };
    const cf = try mlx.newData(cos_buf.ptr, &shape, .float32);
    defer _ = mlx.mlx_array_free(cf);
    const sf = try mlx.newData(sin_buf.ptr, &shape, .float32);
    defer _ = mlx.mlx_array_free(sf);
    var cos = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&cos, cf, dtype, self.s));
    errdefer _ = mlx.mlx_array_free(cos);
    var sin = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sin);
    try mlx.check(mlx.mlx_astype(&sin, sf, dtype, self.s));
    return .{ .cos = cos, .sin = sin };
}

/// Does this trunk rotate with a YaRN-scaled rope? The DECISION comes from
/// the config — every Trunk has one, including the hand-built fixtures
/// in the tests, which leave the optionals below undefined. The short-circuit
/// means an unscaled model never reads them.
pub fn yarnActive(self: *const Trunk) bool {
    return self.config.rope_yarn and self.yarn.freqs != null;
}

/// Apply NeoX RoPE to the first `rope_dims` dims of `arr` [B,H,S,hd] using
/// precomputed cos/sin [1,1,S,rope_dims] (broadcast over B,H); pass remaining
/// dims through. Equivalent to `mlx_fast_rope(traditional=false)` but with
/// per-token (M-RoPE) angles instead of a scalar offset.
pub fn applyMrope(self: *Trunk, arr: mlx.mlx_array, cos: mlx.mlx_array, sin: mlx.mlx_array, rope_dims: c_int) !mlx.mlx_array {
    const sh = mlx.getShape(arr);
    const b = sh[0];
    const h = sh[1];
    const s = sh[2];
    const hd = sh[3];
    const half = @divExact(rope_dims, 2);
    const st = [_]c_int{ 1, 1, 1, 1 };

    var rot = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rot);
    try mlx.check(mlx.mlx_slice(&rot, arr, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ b, h, s, rope_dims }, 4, &st, 4, self.s));

    // rotate_half(rot) = concat(-rot[..,half:], rot[..,:half])
    var r2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r2);
    try mlx.check(mlx.mlx_slice(&r2, rot, &[_]c_int{ 0, 0, 0, half }, 4, &[_]c_int{ b, h, s, rope_dims }, 4, &st, 4, self.s));
    var r1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r1);
    try mlx.check(mlx.mlx_slice(&r1, rot, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ b, h, s, half }, 4, &st, 4, self.s));
    var neg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(neg);
    try mlx.check(mlx.mlx_negative(&neg, r2, self.s));
    const rh_arrs = [_]mlx.mlx_array{ neg, r1 };
    const rh_vec = mlx.mlx_vector_array_new_data(&rh_arrs, 2);
    defer _ = mlx.mlx_vector_array_free(rh_vec);
    var rh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rh);
    try mlx.check(mlx.mlx_concatenate_axis(&rh, rh_vec, -1, self.s));

    var xcos = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xcos);
    try mlx.check(mlx.mlx_multiply(&xcos, rot, cos, self.s));
    var rsin = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rsin);
    try mlx.check(mlx.mlx_multiply(&rsin, rh, sin, self.s));
    var out_rot = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_rot);
    try mlx.check(mlx.mlx_add(&out_rot, xcos, rsin, self.s));

    if (hd == rope_dims) {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_astype(&out, out_rot, .bfloat16, self.s));
        return out;
    }
    var pass = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pass);
    try mlx.check(mlx.mlx_slice(&pass, arr, &[_]c_int{ 0, 0, 0, rope_dims }, 4, &[_]c_int{ b, h, s, hd }, 4, &st, 4, self.s));
    const cat_arrs = [_]mlx.mlx_array{ out_rot, pass };
    const cat_vec = mlx.mlx_vector_array_new_data(&cat_arrs, 2);
    defer _ = mlx.mlx_vector_array_free(cat_vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, cat_vec, -1, self.s));
    return out;
}

/// Multi-row variant for the hd-256 fused path at verify widths: one
/// [rows, rd] table for positions offset..offset+rows-1, same per-forward
/// cache (every layer of one verify round shares the table).
///
/// `mscale` is the YaRN attention factor folded into the rows (1.0 = no
/// scaling). The kernels take cos|sin rows and nothing else, and YaRN's
/// mscale is one uniform scalar over the rotated slice, so folding it here
/// reaches both halves of every pair — the fused path needs no mscale slot
/// of its own. It is baked into the cached rows, which stay keyed by
/// family: a scaled model ropes in family 1, so a scaled row and an
/// unscaled one can never be served to each other.
pub fn qkAngleRowsFor(self: *Trunk, family: usize, rd: c_int, base: mlx.mlx_optional_float, freqs: mlx.mlx_array, offset: c_int, rows: c_int, mscale: f32) !mlx.mlx_array {
    const slot = &self.qk_angle_cache[family];
    if (slot.arr.ctx != null and slot.offset == offset and slot.rd == rd and slot.rows == rows) return slot.arr;
    if (slot.arr.ctx != null) _ = mlx.mlx_array_free(slot.arr);
    slot.arr = .{ .ctx = null };
    slot.arr = try trunk_kernels.ropeAngleRows(self.s, rd, base, freqs, offset, rows, self.allocator, mscale);
    slot.offset = offset;
    slot.rd = rd;
    slot.rows = rows;
    return slot.arr;
}

pub fn clearQkAngleCache(self: *Trunk) void {
    for (&self.qk_angle_cache) |*slot| {
        if (slot.arr.ctx != null) _ = mlx.mlx_array_free(slot.arr);
        slot.* = .{};
    }
}

/// Pre-warms lazily built scalar and RoPE inverse-frequency constants before dry/planned execution.
pub fn prepareSharedConsts(self: *Trunk, rope_dims: c_int, theta: f32) !void {
    const ms = try maskScalars(self);
    ms.deinit();
    if (self.cells.consts) |c| {
        const dts = [_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 };
        for (dts, 0..) |dt, i| {
            if (c.inv_sqrt2[i] == null) {
                const a = try scalarOf(0.70710678118654752, dt, self.s);
                try mlx.check(mlx.mlx_array_eval(a));
                c.inv_sqrt2[i] = a;
            }
        }
        if (c.mask_zero) |z| try mlx.check(mlx.mlx_array_eval(z));
        if (c.mask_neg_inf) |ni| try mlx.check(mlx.mlx_array_eval(ni));
    }
    if (rope_dims > 0 and !self.yarnActive()) {
        const inv = try self.ropeInvFreq(rope_dims, theta);
        defer _ = mlx.mlx_array_free(inv);
        try mlx.check(mlx.mlx_array_eval(inv));
    }
}

pub const GdnVerifyInputs = struct {
    qkv: mlx.mlx_array = .{},
    z: mlx.mlx_array = .{},
    a: mlx.mlx_array = .{},
    b: mlx.mlx_array = .{},

    pub fn deinit(self: *GdnVerifyInputs) void {
        inline for (.{ "qkv", "z", "a", "b" }) |name| {
            if (@field(self, name).ctx != null) _ = mlx.mlx_array_free(@field(self, name));
        }
    }

    pub fn slice(self: *const GdnVerifyInputs, s: mlx.mlx_stream, start: c_int, width: c_int) !GdnVerifyInputs {
        var result: GdnVerifyInputs = .{};
        errdefer result.deinit();
        inline for (.{ "qkv", "z", "a", "b" }) |name| {
            const value = @field(self, name);
            try mlx.check(mlx.mlx_slice(&@field(result, name), value, &.{ 0, start, 0 }, 3, &.{ 1, start + width, mlx.getShape(value)[2] }, 3, &.{ 1, 1, 1 }, 3, s));
        }
        return result;
    }
};

// ── Dense MLP (SwiGLU: SiLU(gate(x)) * up(x) -> down) ──

/// Fused `SwiGLU -> int8 -> down` for dense / shared-expert MLPs when `down` is guaranteed to take
/// INT8 NAX directly. Frees `*gate` and `*up` immediately after quantization (setting both to null-ctx)
/// BEFORE launching `down`, eliminating both the intermediate BF16 activation buffer and live overlap.
pub fn swigluDownPreQuant(self: *Trunk, gate: *mlx.mlx_array, up: *mlx.mlx_array, down: *const Linear) !?mlx.mlx_array {
    if (self.config.hidden_act != .silu or self.closures.geglu != null or trunk.linear_tap != null) return null;
    if (gate.ctx == null or up.ctx == null) return null;
    const gsh = mlx.getShape(gate.*);
    if (gsh.len < 2 or gsh.len > 8) return null;
    const k = gsh[gsh.len - 1];
    if (k <= 0) return null;
    const rows = mlx.mlx_array_size(gate.*) / @as(usize, @intCast(k));
    const dt = mlx.mlx_array_dtype(gate.*);
    const lctx = self.linearCtx();
    const plan = down.preQuantPlan(lctx, rows, k, dt, false);
    if (plan == .none) return null;
    var shape_buf: [8]c_int = undefined;
    @memcpy(shape_buf[0..gsh.len], gsh);
    const qa = (try plan.quantizeSwiglu(self.s, gate.*, up.*, false, null)) orelse return null;
    defer qa.deinit();
    _ = mlx.mlx_array_free(gate.*);
    gate.* = .{};
    _ = mlx.mlx_array_free(up.*);
    up.* = .{};
    return (try down.applyPreQuant(lctx, qa, shape_buf[0..gsh.len])) orelse return error.PreQuantApplyFailed;
}

pub fn denseMLP(self: *Trunk, x: mlx.mlx_array, dw: *const DenseMlpWeights) !mlx.mlx_array {
    const stacked = try self.stackedPair(x, dw.gate_up_stack);
    var shared_pair: [2]mlx.mlx_array = undefined;
    if (stacked == null) try self.qmatmulShared(x, &.{ &dw.gate, &dw.up }, &shared_pair);
    var gate = if (stacked) |pair| pair[0] else shared_pair[0];
    defer if (gate.ctx != null) {
        _ = mlx.mlx_array_free(gate);
    };
    var up = if (stacked) |pair| pair[1] else shared_pair[1];
    defer if (up.ctx != null) {
        _ = mlx.mlx_array_free(up);
    };
    if (try swigluDownPreQuant(self, &gate, &up, &dw.down)) |out| return out;
    const activated = try computeGeglu(self, gate, up);
    defer _ = mlx.mlx_array_free(activated);
    return self.qmatmul(activated, &dw.down);
}

/// Dense MLP consuming a pre-quantized INT8 activation (`RMSNorm -> int8` or `Add+RMSNorm -> int8`),
/// feeding `gate` and `up` directly and fusing `SwiGLU -> int8` into `down`.
pub fn denseMLPPreQuant(self: *Trunk, qa: linear_mod.PreQuantActivation, x_shape: []const c_int, dw: *const DenseMlpWeights) !mlx.mlx_array {
    var shared_pair: [2]mlx.mlx_array = .{ .{}, .{} };
    if (!(try Linear.applySharedPreQuant(self.linearCtx(), qa, x_shape, &.{ &dw.gate, &dw.up }, &shared_pair))) {
        return error.PreQuantApplyFailed;
    }
    var gate = shared_pair[0];
    defer if (gate.ctx != null) {
        _ = mlx.mlx_array_free(gate);
    };
    var up = shared_pair[1];
    defer if (up.ctx != null) {
        _ = mlx.mlx_array_free(up);
    };
    if (try swigluDownPreQuant(self, &gate, &up, &dw.down)) |out| return out;
    const activated = try computeGeglu(self, gate, up);
    defer _ = mlx.mlx_array_free(activated);
    return self.qmatmul(activated, &dw.down);
}

/// The two linears of a stacked trellis bank on `x`, or null when there is no stack or `x` is wider than a stacked launch.
pub fn stackedPair(self: *Trunk, x: mlx.mlx_array, stack: ?trunk_stq.Shared) !?[2]mlx.mlx_array {
    const sh = stack orelse return null;
    var outs: [2]mlx.mlx_array = undefined;
    if (!try trunk_stq.sharedProject(self.s, x, sh, self.config.trunk_quant orelse return error.TrunkQuantMissing, &outs, self.wideRows())) return null;
    return outs;
}

pub const GdnProj = struct { qkv: mlx.mlx_array, z: mlx.mlx_array };
// ── Mask helpers ──

/// The bf16 zero and -inf every mask is built from.
fn maskScalars(self: *const Trunk) !MaskScalars {
    const c = self.cells.consts orelse {
        const zero = try bf16Scalar(0.0, self.s);
        errdefer _ = mlx.mlx_array_free(zero);
        return .{ .zero = zero, .neg_inf = try bf16Scalar(-std.math.inf(f32), self.s), .owned = true };
    };
    if (c.mask_zero == null) c.mask_zero = try bf16Scalar(0.0, self.s);
    if (c.mask_neg_inf == null) c.mask_neg_inf = try bf16Scalar(-std.math.inf(f32), self.s);
    return .{ .zero = c.mask_zero.?, .neg_inf = c.mask_neg_inf.?, .owned = false };
}

const MaskScalars = struct {
    zero: mlx.mlx_array,
    neg_inf: mlx.mlx_array,
    /// True when the trunk keeps none and the caller frees both.
    owned: bool,

    fn deinit(self: MaskScalars) void {
        if (!self.owned) return;
        _ = mlx.mlx_array_free(self.zero);
        _ = mlx.mlx_array_free(self.neg_inf);
    }
};

fn createCausalMask(self: *const Trunk, q_len: c_int, kv_len: c_int) !mlx.mlx_array {
    const offset_val = kv_len - q_len;
    const shape = [_]c_int{ q_len, kv_len };
    var ones = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones);
    try mlx.check(mlx.mlx_full(&ones, &shape, 2, self.scalars.one, .bfloat16, self.s));
    var upper = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(upper);
    try mlx.check(mlx.mlx_triu(&upper, ones, offset_val + 1, self.s));
    var bool_upper = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bool_upper);
    try mlx.check(mlx.mlx_astype(&bool_upper, upper, .bool_, self.s));
    const mask_scalars = try maskScalars(self);
    defer mask_scalars.deinit();
    var mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask);
    try mlx.check(mlx.mlx_where(&mask, bool_upper, mask_scalars.neg_inf, mask_scalars.zero, self.s));
    const mask_shape = [_]c_int{ 1, 1, q_len, kv_len };
    var mask_4d = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(mask_4d);
    try mlx.check(mlx.mlx_reshape(&mask_4d, mask, &mask_shape, 4, self.s));
    return mask_4d;
}

pub fn createSlidingWindowDecodeMask(self: *const Trunk, kv_len: c_int, window: c_int) !mlx.mlx_array {
    return slidingDecodeMask(self.s, kv_len, window);
}

pub fn createSlidingWindowMask(self: *const Trunk, q_len: c_int, kv_len: c_int, window: c_int) !mlx.mlx_array {
    const causal = try createCausalMask(self, q_len, kv_len);
    defer _ = mlx.mlx_array_free(causal);
    const offset_val = kv_len - q_len;
    var row_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row_idx);
    try mlx.check(mlx.mlx_arange(&row_idx, @floatFromInt(offset_val), @floatFromInt(offset_val + q_len), 1, .int32, self.s));
    var col_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(col_idx);
    try mlx.check(mlx.mlx_arange(&col_idx, 0, @floatFromInt(kv_len), 1, .int32, self.s));
    const row_shape = [_]c_int{ q_len, 1 };
    const col_shape = [_]c_int{ 1, kv_len };
    var row_r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row_r);
    var col_r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(col_r);
    try mlx.check(mlx.mlx_reshape(&row_r, row_idx, &row_shape, 2, self.s));
    try mlx.check(mlx.mlx_reshape(&col_r, col_idx, &col_shape, 2, self.s));
    var dist = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dist);
    try mlx.check(mlx.mlx_subtract(&dist, row_r, col_r, self.s));
    const window_arr = try mlx.newInt(window);
    defer _ = mlx.mlx_array_free(window_arr);
    var too_far = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(too_far);
    try mlx.check(mlx.mlx_greater_equal(&too_far, dist, window_arr, self.s));
    const mask_scalars = try maskScalars(self);
    defer mask_scalars.deinit();
    var sw_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sw_mask);
    try mlx.check(mlx.mlx_where(&sw_mask, too_far, mask_scalars.neg_inf, mask_scalars.zero, self.s));
    const mask_shape = [_]c_int{ 1, 1, q_len, kv_len };
    var sw_4d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sw_4d);
    try mlx.check(mlx.mlx_reshape(&sw_4d, sw_mask, &mask_shape, 4, self.s));
    var combined = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(combined);
    try mlx.check(mlx.mlx_add(&combined, causal, sw_4d, self.s));
    return combined;
}
