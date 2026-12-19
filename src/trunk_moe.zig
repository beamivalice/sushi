// Sparse MoE routing, shared/streamed/verify execution, and layer weight init extracted from trunk.zig.

const std = @import("std");
const expert_plan = @import("expert_plan.zig");
const expert_stream_mod = @import("expert_stream.zig");
const expert_cache = @import("expert_stream/cache.zig");
const expert_metrics = @import("expert_stream/metrics.zig");
const sushi_exl3 = @import("sushi_exl3");
const chains = @import("tensor/chains.zig");
const mlx = @import("mlx.zig");
const arch_kernels = @import("arch/config.zig");
const kv_cache = @import("kv_cache.zig");
const model_handle = @import("model_handle.zig");
const ForwardCtx = model_handle.ForwardCtx;
const mlx_util = @import("mlx_util.zig");
const ssm_cache = @import("ssm_cache.zig");
const verify_moe = @import("verify_moe.zig");
const moe_router = @import("moe_router.zig");
const moe_gqmv = @import("moe_gqmv.zig");
const expert_bf16 = @import("expert_bf16_kernels.zig");
const moe_stream_compute = @import("moe_stream_compute.zig");
const layer_weights = @import("layer_weights.zig");
const linear_mod = @import("linear.zig");
const Linear = linear_mod.Linear;
const affine_int8_nax = @import("affine_int8_nax.zig");
const fp8_int8_nax = @import("fp8_int8_nax.zig");
const fp8_block = @import("fp8_block.zig");
const forward_diag = @import("forward_diag.zig");
const arch_state_mod = @import("arch/handle.zig");
const arch_config = @import("arch/config.zig");
const arch_moe = @import("arch/handle.zig");
const MAX_BATCH_ROWS = kv_cache.MAX_BATCH_ROWS;
const ImatrixTap = moe_stream_compute.ImatrixTap;
const MoeLayerWeights = layer_weights.MoeLayerWeights;
const MoeMlpWeights = layer_weights.MoeMlpWeights;
const ProfClock = forward_diag.ProfClock;
const QuantParams = layer_weights.QuantParams;
const SSMCacheEntry = ssm_cache.SSMCacheEntry;
const RouterGate = moe_router.RouterGate;
const SwitchMlpBank = layer_weights.SwitchMlpBank;
const decodeRowsProjection = verify_moe.decodeRowsProjection;
const decodeProfileEnabled = forward_diag.decodeProfileEnabled;
const decodeProfileRows = forward_diag.decodeProfileRows;
const expertPickGpu = moe_stream_compute.expertPickGpu;
const expertSpecApplies = moe_stream_compute.expertSpecApplies;
const expertSwapKind = moe_stream_compute.expertSwapKind;
const gatherQmv = moe_gqmv.gatherQmv;
const gatherQmvDownReduce = moe_gqmv.gatherQmvDownReduce;
const gatherQmvDownReduceRows = moe_gqmv.gatherQmvDownReduceRows;
const gatherQmvDownReduceRowsEligible = moe_gqmv.gatherQmvDownReduceRowsEligible;
const gatherQmvGateUp = moe_gqmv.gatherQmvGateUp;
const gatherQmvGateUpEnabled = moe_gqmv.gatherQmvGateUpEnabled;
const gatherQmvGateUpRows = moe_gqmv.gatherQmvGateUpRows;
const gatherExpertMm = moe_stream_compute.gatherExpertMm;
const handOffStreamedResult = moe_stream_compute.handOffStreamedResult;
const getLayerWeight = layer_weights.getLayerWeight;
const layerProj = layer_weights.layerProj;
const stackProjs = layer_weights.stackProjs;
const getLayerWeightOpt = layer_weights.getLayerWeightOpt;
const lastDim = mlx_util.lastDim;
const loadHcWeights = layer_weights.loadHcWeights;
const loadPleWeights = layer_weights.loadPleWeights;
const maybeTransposeForBf16 = layer_weights.maybeTransposeForBf16;
const moeRouterFusedEnabled = moe_router.moeRouterFusedEnabled;
const moeRouterTopKGate = moe_router.moeRouterTopKGate;
const moeRoutingChain = moe_router.moeRoutingChain;
const moeRoutingChainOn = moe_router.moeRoutingChainOn;
const moeDecodeDispatchArm = moe_gqmv.moeDecodeDispatchArm;
const moeRowsFusedEnabled = moe_gqmv.moeRowsFusedEnabled;
const noteExpertSpec = moe_stream_compute.noteExpertSpec;
const moeDumpDir = forward_diag.moeDumpDir;
const moeDumpTensor = forward_diag.moeDumpTensor;
const routerSwapLogits = moe_stream_compute.routerSwapLogits;
const slabMoeWeights = moe_stream_compute.slabMoeWeights;
const scalarOf = mlx_util.scalarOf;
const shouldStreamExpertBank = layer_weights.shouldStreamExpertBank;
const splitFusedQkvAsymRows = layer_weights.splitFusedQkvAsymRows;
const verifyExpertReduce = verify_moe.verifyExpertReduce;
const verifyExpertReuse = verify_moe.verifyExpertReuse;
const verifyIndexedExpertInput = verify_moe.verifyIndexedExpertInput;
const verifyRoutePack = verify_moe.verifyRoutePack;
const verifySharedProjection = verify_moe.verifySharedProjection;
const streamRows = moe_stream_compute.streamRows;
const streamSharedEarlyApplies = moe_stream_compute.streamSharedEarlyApplies;
const streamedExpertCompute = moe_stream_compute.streamedExpertCompute;
const swapReportDue = moe_stream_compute.swapReportDue;
const standinOnes = forward_diag.standinOnes;
const standinRef = forward_diag.standinRef;
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const arch_load = @import("arch/handle.zig");
const log = @import("log.zig");
const ModelConfig = model_mod.ModelConfig;
const Weights = model_weights.Weights;
const trunk = @import("trunk.zig");
const Trunk = trunk.Trunk;
const trunk_kernels = @import("trunk_kernels.zig");
const trunk_ops = @import("trunk_ops.zig");

/// Compile MoE routing (negate→argpartition→slice→softmax→take_along_axis→sum→expand→divide)
/// into a single fused kernel. Input: router_logits. Outputs: inds, norm_scores.
/// shapeless=false: slice bounds derive from input ndim, so the closure must
/// re-trace per input shape. MoE inference only sees two shapes in practice
/// (decode seq_len=1, prefill seq_len=N), so the trace cost amortizes after
/// the first prefill + first decode.
pub fn compileMoeRouting(self: *Trunk) void {
    // MiMo's sigmoid chain takes the per-layer expert_bias as a second input and runs uncompiled.
    if (self.config.moe_sigmoid_router) return;
    const raw_closure = mlx.mlx_closure_new_func_payload(
        &moeRoutingClosureCallback,
        @ptrCast(self),
        null,
    );
    var compiled = mlx.mlx_closure{ .ctx = null };
    const rc = mlx.mlx_compile(&compiled, raw_closure, false);
    _ = mlx.mlx_closure_free(raw_closure);
    if (rc == 0 and compiled.ctx != null) {
        self.closures.moe_routing = compiled;
        log.info("MoE routing compiled (kernel fusion enabled)\n", .{});
    }
}

/// Pure subgraph for MoE routing. Inputs:
///   [0] router_logits — shape [..., num_experts]
/// Outputs:
///   [0] inds         — shape [..., K], int32 expert indices (top-K)
///   [1] norm_scores  — shape [..., K], renormalized top-K softmax weights
///
/// The sigma-MoE per-expert-scale path stays outside the closure because it
/// branches on per-layer weights at model-load time.
fn moeRoutingClosureCallback(res: *mlx.mlx_vector_array, input: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
    const self: *Trunk = @ptrCast(@alignCast(payload.?));
    const k: c_int = @intCast(self.config.num_experts_per_tok);

    var router_logits = mlx.mlx_array_new();
    if (mlx.mlx_vector_array_get(&router_logits, input, 0) != 0) return -1;
    defer _ = mlx.mlx_array_free(router_logits);

    const inds_norm = self.moeRoutingUncompiled(router_logits, k) catch return -1;
    defer _ = mlx.mlx_array_free(inds_norm.inds);
    defer _ = mlx.mlx_array_free(inds_norm.norm_scores);

    const out_arr = [_]mlx.mlx_array{ inds_norm.inds, inds_norm.norm_scores };
    res.* = mlx.mlx_vector_array_new_data(&out_arr, 2);
    return 0;
}
/// Result type for the MoE routing helpers. Both fields are owned arrays —
/// caller is responsible for freeing them.
pub const MoeRouting = struct { inds: mlx.mlx_array, norm_scores: mlx.mlx_array, gate_logit: mlx.mlx_array = .{ .ctx = null } };

/// Reference implementation of the MoE routing chain (used both as fallback
/// and as the body the compiled closure traces). Returns owned `inds` +
/// `norm_scores` arrays — caller must free both.
pub fn moeRoutingUncompiled(self: *const Trunk, router_logits: mlx.mlx_array, k: c_int) !MoeRouting {
    return moeRoutingChain(router_logits, k, self.s);
}

/// Feeds decode-width router logits (the exact space where `cache_bias` is added for Qwen 4) to `bias_auto`
/// when calibration is active. Returns immediately on a single null check once calibrated or when disabled.
fn sampleRouterGaps(self: *const Trunk, engine: *expert_stream_mod.Engine, layer: usize, router_logits: mlx.mlx_array) void {
    if (mlx.engine.dryOn()) return;
    if (!engine.biasAutoActive(layer)) return;
    const had = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had);
    const shape = mlx.getShape(router_logits);
    if (shape.len == 0) return;
    const experts: usize = @intCast(shape[shape.len - 1]);
    if (experts < 2) return;
    if (mlx.engine.isOurs(router_logits)) {
        const dt = mlx.mlx_array_dtype(router_logits);
        if (dt != .float32 and dt != .bfloat16 and dt != .float16) return;
        mlx.engine.waitWritten(router_logits) catch return;
        const total = mlx.mlx_array_size(router_logits);
        if (total == 0 or total % experts != 0) return;
        switch (dt) {
            .float32 => {
                const vals = mlx.engine.hostResult(f32, router_logits, null) catch return;
                if (vals.len < total) return;
                engine.biasAutoSample(layer, vals[0..total], experts);
            },
            .bfloat16 => {
                const vals = mlx.engine.hostResult(u16, router_logits, null) catch return;
                if (vals.len < total) return;
                var stack_buf: [1024]f32 = undefined;
                const buf = if (total <= stack_buf.len) stack_buf[0..total] else self.allocator.alloc(f32, total) catch return;
                defer if (total > stack_buf.len) self.allocator.free(buf);
                for (vals[0..total], buf) |b, *dst| dst.* = @bitCast(@as(u32, b) << 16);
                engine.biasAutoSample(layer, buf, experts);
            },
            .float16 => {
                const vals = mlx.engine.hostResult(f16, router_logits, null) catch return;
                if (vals.len < total) return;
                var stack_buf: [1024]f32 = undefined;
                const buf = if (total <= stack_buf.len) stack_buf[0..total] else self.allocator.alloc(f32, total) catch return;
                defer if (total > stack_buf.len) self.allocator.free(buf);
                for (vals[0..total], buf) |h, *dst| dst.* = @floatCast(h);
                engine.biasAutoSample(layer, buf, experts);
            },
            else => unreachable,
        }
        return;
    }
    var f32_arr = mlx.mlx_array_new();
    defer if (f32_arr.ctx != null) {
        _ = mlx.mlx_array_free(f32_arr);
    };
    const is_f32 = mlx.mlx_array_dtype(router_logits) == .float32;
    const target = if (is_f32) router_logits else blk: {
        mlx.check(mlx.mlx_astype(&f32_arr, router_logits, .float32, self.s)) catch return;
        break :blk f32_arr;
    };
    var contig = mlx.mlx_array_new();
    defer if (contig.ctx != null) {
        _ = mlx.mlx_array_free(contig);
    };
    const has_contig = mlx.mlx_contiguous(&contig, target, false, self.s) == 0;
    const eval_arr = if (has_contig) contig else target;
    mlx.check(mlx.mlx_array_eval(eval_arr)) catch return;
    const ptr = mlx.mlx_array_data_float32(eval_arr) orelse return;
    const total = mlx.mlx_array_size(eval_arr);
    if (total == 0 or total % experts != 0) return;
    engine.biasAutoSample(layer, ptr[0..total], experts);
}

/// The streamed layer's `--expert-cache-bias` penalty for a decode-width softmax route; null picks exactly.
fn cachePenaltyOf(self: *const Trunk, stream_ctx: ?MoeStreamCtx, router_logits: mlx.mlx_array) !?mlx.mlx_array {
    const sc = stream_ctx orelse return null;
    const engine = self.expert_stream orelse return null;
    if (self.imatrix != null or router_logits.ctx == null) return null;
    if (streamRows(mlx.getShape(router_logits)) > sushi_exl3.kernels.DECODE_ROWS_MAX) return null;
    sampleRouterGaps(self, engine, sc.layer, router_logits);
    return engine.cachePenalty(sc.layer);
}

/// The route picked on the logits less the penalty: an expert the cache lacks scores lower, its weight stays the
/// unbiased softmax.
fn cachePenalizedRouting(self: *const Trunk, router_logits: mlx.mlx_array, penalty: mlx.mlx_array) !MoeRouting {
    var select = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(select);
    try mlx.check(mlx.mlx_add(&select, router_logits, penalty, self.s));
    return moeRoutingChainOn(router_logits, select, @intCast(self.config.num_experts_per_tok), self.s);
}

/// Apply the compiled MoE routing closure if available, else fall back.
/// Returns owned `inds` + `norm_scores` — caller must free both.
fn computeMoeRouting(self: *const Trunk, router_logits: mlx.mlx_array, gate: ?RouterGate) !MoeRouting {
    const k: c_int = @intCast(self.config.num_experts_per_tok);
    const ldt = mlx.mlx_array_dtype(router_logits);
    if (try moeRouterTopKGate(
        self.s,
        router_logits,
        .{ .ctx = null },
        k,
        .softmax,
        true,
        1.0,
        ldt,
        0,
        0,
        gate,
    )) |fused| return fused;
    if (gate != null) {
        if (try moeRouterTopKGate(
            self.s,
            router_logits,
            .{ .ctx = null },
            k,
            .softmax,
            true,
            1.0,
            ldt,
            0,
            0,
            null,
        )) |fused| return fused;
    }
    if (self.closures.moe_routing) |compiled| {
        const in_arr = [_]mlx.mlx_array{router_logits};
        const in_vec = mlx.mlx_vector_array_new_data(&in_arr, 1);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array{ .ctx = null };
        try mlx.check(mlx.mlx_closure_apply(&out_vec, compiled, in_vec));
        defer _ = mlx.mlx_vector_array_free(out_vec);

        var inds = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(inds);
        try mlx.check(mlx.mlx_vector_array_get(&inds, out_vec, 0));
        var norm_scores = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(norm_scores);
        try mlx.check(mlx.mlx_vector_array_get(&norm_scores, out_vec, 1));
        return .{ .inds = inds, .norm_scores = norm_scores };
    }
    return self.moeRoutingUncompiled(router_logits, k);
}
// ── Sparse MoE MLP ──

pub fn moeJoinedRouter(self: *Trunk, joined_input: mlx.mlx_array, total_tokens: u64, mw: *const MoeMlpWeights) !?mlx.mlx_array {
    // One router projection over the joined rows instead of one per slot: a
    // per-slot call re-reads the [hidden, experts] router weight once per slot
    // (each `seq == 1` slot declines the multi-row dense kernels, which need
    // rows >= 2) and then pays an N-way concat to undo the split. Restrict to
    // router kinds that preserve bit-exact 1-row arithmetic and zero extra
    // Cooler scratch across 2..64 joined rows: dense weights (BF16 takes
    // `mtp_dense_router_rows`, others decline to per-row matmuls inside
    // `denseMatmul`) and 8-bit affine weights with biases (`mtp_qmv.matmul`).
    // Other router kinds (4/6-bit affine, mxfp, fp8_block, trellis) and wider
    // joins keep the per-slot loop.
    const max_rows: u64 = if (mlx.engine.isStream(self.s)) 64 else 32;
    const join_router = total_tokens >= 2 and total_tokens <= max_rows and switch (mw.router) {
        .dense => true,
        .affine => |*a| a.b.ctx != null and blk: {
            const qp = try a.params(self.linearCtx(), joined_input);
            break :blk qp.bits == 8 and qp.mode == .affine;
        },
        else => false,
    };
    if (!join_router) return null;
    return try moeRouterLogits(self, joined_input, mw);
}

pub fn moeRouterLogits(self: *Trunk, router_x: mlx.mlx_array, mw: *const MoeMlpWeights) !mlx.mlx_array {
    if (try arch_moe.routerLogits(self, router_x, mw)) |logits| return logits;
    return mw.router.apply(self.linearCtx(), router_x);
}

/// Gate/up/geglu/down of the shared expert. Only `.verify_rows` declines (null);
/// the other primitives always project.
/// Fused sorted MoE `SwiGLU -> int8 -> gatherQmm` eliminating the `[M*top_k, moe_inter]` BF16
/// `expert_act` intermediate buffer. Frees `*gate_3d` and `*up_3d` immediately after quantization.
fn fusedSortedExpertDown(
    s: mlx.mlx_stream,
    gate_3d: *mlx.mlx_array,
    up_3d: *mlx.mlx_array,
    sorted_inds: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    down_qp: QuantParams,
) !?mlx.mlx_array {
    if (gate_3d.ctx == null or up_3d.ctx == null or sorted_inds.ctx == null or w.ctx == null or sc.ctx == null) return null;
    if (mlx.mlx_array_dtype(sorted_inds) != .uint32) return null;
    const gsh = mlx.getShape(gate_3d.*);
    const wsh = mlx.getShape(w);
    if (gsh.len != 3 or gsh[1] != 1 or wsh.len != 3) return null;
    const rows = gsh[0];
    const inter = gsh[2];
    const experts = wsh[0];
    if (rows <= 0 or inter <= 0 or experts <= 0) return null;
    const rsh = mlx.getShape(sorted_inds);
    if (rsh.len != 1 or rsh[0] != rows) return null;
    const dt = mlx.mlx_array_dtype(gate_3d.*);

    if (down_qp.mode == .affine and bi.ctx != null) {
        if (!affine_int8_nax.canGatherQuantized(@intCast(rows), experts, inter, dt, w, sc, bi, down_qp.bits, down_qp.group_size, true)) return null;
        const qa = (try affine_int8_nax.quantizeSwigluRows(s, gate_3d.*, up_3d.*, down_qp.group_size, true, null)) orelse return null;
        defer qa.deinit();
        _ = mlx.mlx_array_free(gate_3d.*);
        gate_3d.* = .{};
        _ = mlx.mlx_array_free(up_3d.*);
        up_3d.* = .{};
        const offsets = try affine_int8_nax.gatherOffsets(s, sorted_inds, rows, experts);
        defer _ = mlx.mlx_array_free(offsets);
        return (try affine_int8_nax.gatherQmmPreQuant(s, qa, offsets, w, sc, bi, down_qp.bits, down_qp.group_size)) orelse return error.PreQuantApplyFailed;
    }

    const is_mxfp8 = down_qp.mode == .mxfp8 or (down_qp.mode == .affine and down_qp.bits == 8 and down_qp.group_size == 32 and bi.ctx == null);
    if (!fp8_block.reference_route and is_mxfp8) {
        if (!fp8_int8_nax.canGatherMxfp8(@intCast(rows), experts, inter, dt, w, sc, true)) return null;
        const qa = (try fp8_int8_nax.quantizeSwigluRowsGs(s, gate_3d.*, up_3d.*, true, 32, null)) orelse return null;
        defer qa.deinit();
        _ = mlx.mlx_array_free(gate_3d.*);
        gate_3d.* = .{};
        _ = mlx.mlx_array_free(up_3d.*);
        up_3d.* = .{};
        const offsets = try fp8_int8_nax.gatherOffsets(s, sorted_inds, rows, experts);
        defer _ = mlx.mlx_array_free(offsets);
        return (try fp8_int8_nax.mxfp8GatherPreQuant(s, qa, offsets, w, sc)) orelse return error.PreQuantApplyFailed;
    }
    return null;
}

pub fn moeSharedDown(self: *Trunk, comptime proj: trunk_kernels.SharedProjKind, x: mlx.mlx_array, mw: *const MoeMlpWeights, widths: []const c_int) !?mlx.mlx_array {
    // Joined rows run a stacked trellis bank over every row as one row's tick runs it; a stack the rows outgrow
    // would run its parts alone, in other bytes, so the rows decline it.
    var total: c_int = 0;
    for (widths) |w| total += w;
    // Joined rows run every count through one dynamic-row pipeline on trellis banks.
    const joined_was: ?bool = if (proj == .verify_rows) @import("sushi_exl3").trunk.joinedRows(widths.len >= 2) else null;
    defer if (joined_was) |was| {
        _ = @import("sushi_exl3").trunk.joinedRows(was);
    };
    const stacked = try self.stackedPair(x, mw.shared_gate_up_stack);
    if (proj == .verify_rows and mw.shared_gate_up_stack != null and stacked == null) return null;
    var shared_pair: [2]mlx.mlx_array = undefined;
    const use_shared = stacked == null and proj == .qmatmul;
    if (use_shared) try trunk_ops.qmatmulShared(self, x, &.{ &mw.shared_gate, &mw.shared_up }, &shared_pair);
    var gate = if (stacked) |pair| pair[0] else if (use_shared) shared_pair[0] else (try moeSharedProject(self, proj, x, &mw.shared_gate, widths)) orelse return null;
    defer if (gate.ctx != null) {
        _ = mlx.mlx_array_free(gate);
    };
    var up = if (stacked) |pair| pair[1] else if (use_shared) shared_pair[1] else (try moeSharedProject(self, proj, x, &mw.shared_up, widths)) orelse return null;
    defer if (up.ctx != null) {
        _ = mlx.mlx_array_free(up);
    };
    if (proj == .qmatmul) {
        if (try trunk_ops.swigluDownPreQuant(self, &gate, &up, &mw.shared_down)) |out| return out;
    }
    const act = try trunk_ops.computeGeglu(self, gate, up);
    defer _ = mlx.mlx_array_free(act);
    return moeSharedProject(self, proj, act, &mw.shared_down, widths);
}

fn moeSharedProject(self: *Trunk, comptime proj: trunk_kernels.SharedProjKind, x: mlx.mlx_array, lin: *const Linear, widths: []const c_int) !?mlx.mlx_array {
    return switch (proj) {
        .qmatmul => try self.qmatmul(x, lin),
        .mtp_rows => try self.mtpProjectionRows(x, lin, false),
        // Only an affine bank rides the joined kernels; every other kind declines them.
        .verify_rows => switch (lin.*) {
            .affine => |a| (try decodeRowsProjection(self.s, x, a.w, a.s, a.b, widths)) orelse try verifySharedProjection(self.s, x, a.w, a.s, a.b, widths),
            // The rows launch gives each row its one-row bytes (and routes 17..32 Cooler rows through projectRowsI8).
            .trellis => try self.qmatmulJoinedTrellis(x, lin),
            else => null,
        },
    };
}

pub fn moeSharedGateTail(self: *Trunk, expert_sum: mlx.mlx_array, gate_logit: mlx.mlx_array, down: mlx.mlx_array) !mlx.mlx_array {
    if (try mlx.engine.fusedChain(chains.sigmoid_gated_add, self.s, &.{ expert_sum, gate_logit, down })) |y| return y;
    var gate_sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_sig);
    try mlx.check(mlx.mlx_sigmoid(&gate_sig, gate_logit, self.s));
    var shared_gated = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(shared_gated);
    try mlx.check(mlx.mlx_multiply(&shared_gated, gate_sig, down, self.s));
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_add(&result, expert_sum, shared_gated, self.s));
    return result;
}

pub fn moeSharedGateLogit(self: *Trunk, expert_x: mlx.mlx_array, mw: *const MoeMlpWeights) !mlx.mlx_array {
    return mw.shared_expert_gate.apply(self.linearCtx(), expert_x);
}

fn moeSharedGated(self: *Trunk, expert_x: mlx.mlx_array, mw: *const MoeMlpWeights) !mlx.mlx_array {
    const down = (try self.moeSharedDown(.qmatmul, expert_x, mw, &.{})).?;
    defer _ = mlx.mlx_array_free(down);
    const gate_logit = try self.moeSharedGateLogit(expert_x, mw);
    defer _ = mlx.mlx_array_free(gate_logit);
    var gate_sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_sig);
    try mlx.check(mlx.mlx_sigmoid(&gate_sig, gate_logit, self.s));
    var shared_gated = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(shared_gated);
    try mlx.check(mlx.mlx_multiply(&shared_gated, gate_sig, down, self.s));
    return shared_gated;
}

/// `gate_logit`: the shared-expert gate's logit when the router kernel already computed it.
fn moeAddGatedShared(self: *Trunk, expert_sum: mlx.mlx_array, expert_x: mlx.mlx_array, mw: *const MoeMlpWeights, gate_logit: ?mlx.mlx_array) !mlx.mlx_array {
    const down = (try self.moeSharedDown(.qmatmul, expert_x, mw, &.{})).?;
    defer _ = mlx.mlx_array_free(down);
    return moeAddSharedDown(self, expert_sum, expert_x, down, mw, gate_logit);
}

pub fn moeAddSharedDown(self: *Trunk, expert_sum: mlx.mlx_array, expert_x: mlx.mlx_array, down: mlx.mlx_array, mw: *const MoeMlpWeights, gate_logit_in: ?mlx.mlx_array) !mlx.mlx_array {
    if (gate_logit_in) |logit| return self.moeSharedGateTail(expert_sum, logit, down);
    const gate_logit = try self.moeSharedGateLogit(expert_x, mw);
    defer _ = mlx.mlx_array_free(gate_logit);
    return self.moeSharedGateTail(expert_sum, gate_logit, down);
}

pub fn moeAddSharedGateRows(self: *Trunk, expert_sum: mlx.mlx_array, joined_input: mlx.mlx_array, inputs: []const mlx.mlx_array, down: mlx.mlx_array, widths: []const c_int, mw: *const MoeMlpWeights) !?mlx.mlx_array {
    const max_rows: c_int = if (mlx.engine.isStream(self.s)) 64 else 32;
    if (!trunk_kernels.sharedGateRowsEligibleFor(widths, max_rows) or inputs.len != widths.len) return null;
    const gate_logit = try self.qmatmul(joined_input, &mw.shared_expert_gate);
    defer _ = mlx.mlx_array_free(gate_logit);
    const result = try self.moeSharedGateTail(expert_sum, gate_logit, down);
    trunk.mtp_verify_shared_gate_rows_calls +%= 1;
    const Once = struct {
        var logged = false;
    };
    if (!Once.logged) {
        Once.logged = true;
        log.info("[batched] shared-expert gate tail engaged (slots={d})\n", .{inputs.len});
    }
    return result;
}

fn moeSharedDownRows(self: *Trunk, joined_input: mlx.mlx_array, widths: []const c_int, mw: *const MoeMlpWeights) !?mlx.mlx_array {
    const down = (try self.moeSharedDown(.verify_rows, joined_input, mw, widths)) orelse return null;
    trunk.mtp_verify_shared_rows_calls +%= 1;
    const Once = struct {
        var logged = false;
    };
    if (!Once.logged) {
        Once.logged = true;
        log.info("[batched] shared-expert verify projections engaged (slots={d})\n", .{widths.len});
    }
    return down;
}

fn moeVerifyRowsSolo(self: *Trunk, inputs: []const mlx.mlx_array, mw: *const MoeMlpWeights) ![]mlx.mlx_array {
    const out = try self.allocator.alloc(mlx.mlx_array, inputs.len);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |value| _ = mlx.mlx_array_free(value);
        self.allocator.free(out);
    }
    for (inputs, 0..) |input, row| {
        out[row] = try self.moeMLP(input, mw);
        built += 1;
    }
    return out;
}

pub fn moeVerifyRows(self: *Trunk, inputs: []const mlx.mlx_array, mw: *const MoeMlpWeights) ![]mlx.mlx_array {
    const max_slots: usize = if (mlx.engine.isStream(self.s)) MAX_BATCH_ROWS else 16;
    if (!arch_state_mod.rowVerify(&self.arch_state) or !mlx.streamIsGpu(self.s) or !moeRouterFusedEnabled() or
        inputs.len < 2 or inputs.len > max_slots or self.config.hidden_size < 32 or self.config.num_experts_per_tok >= 32 or
        mw.shared_expert_gate == .absent or arch_kernels.moeStandin().moe_shared or
        self.config.num_experts == 0 or self.config.num_experts_per_tok == 0 or
        mw.expert_bias != null)
    {
        return moeVerifyRowsSolo(self, inputs, mw);
    }
    var total_tokens: u64 = 0;
    var hidden: c_int = 0;
    for (inputs) |input| {
        const shape = mlx.getShape(input);
        if (shape.len != 3 or shape[0] != 1 or shape[1] < 1) return moeVerifyRowsSolo(self, inputs, mw);
        if (hidden == 0) hidden = shape[2] else if (shape[2] != hidden) return moeVerifyRowsSolo(self, inputs, mw);
        total_tokens += @intCast(shape[1]);
    }
    const total_inds = total_tokens * self.config.num_experts_per_tok;
    if (total_inds / self.config.num_experts >= 4) return moeVerifyRowsSolo(self, inputs, mw);

    const input_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(input_vec);
    for (inputs) |input| {
        _ = mlx.mlx_vector_array_append_value(input_vec, input);
    }
    var joined_input = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(joined_input);
    try mlx.check(mlx.mlx_concatenate_axis(&joined_input, input_vec, 1, self.s));
    const projection = try moeJoinedRouter(self, joined_input, total_tokens, mw);
    var joined_router = projection orelse mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(joined_router);
    if (projection == null) {
        var router_parts: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
        defer {
            for (router_parts[0..inputs.len]) |part| {
                if (part.ctx != null) _ = mlx.mlx_array_free(part);
            }
        }
        const router_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(router_vec);
        for (inputs, 0..) |input, row| {
            router_parts[row] = try moeRouterLogits(self, input, mw);
            _ = mlx.mlx_vector_array_append_value(router_vec, router_parts[row]);
        }
        try mlx.check(mlx.mlx_concatenate_axis(&joined_router, router_vec, 1, self.s));
    }
    var routed = mw.*;
    routed.shared_expert_gate = .absent;
    routed.shared_gate_vec = .{ .ctx = null };
    const joined_sum = try moeMLP2WithRouterMode(self, joined_input, joined_input, &routed, joined_router, true, true, null, null);
    defer _ = mlx.mlx_array_free(joined_sum);
    var widths: [MAX_BATCH_ROWS]c_int = undefined;
    for (inputs, 0..) |input, i| widths[i] = mlx.getShape(input)[1];
    const shared_down = try moeSharedDownRows(self, joined_input, widths[0..inputs.len], mw);
    defer if (shared_down) |value| {
        _ = mlx.mlx_array_free(value);
    };
    const shared_joined = if (shared_down) |down| try moeAddSharedGateRows(self, joined_sum, joined_input, inputs, down, widths[0..inputs.len], mw) else null;
    defer if (shared_joined) |value| {
        _ = mlx.mlx_array_free(value);
    };

    const out = try self.allocator.alloc(mlx.mlx_array, inputs.len);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |value| _ = mlx.mlx_array_free(value);
        self.allocator.free(out);
    }
    var start: c_int = 0;
    for (inputs, 0..) |input, row| {
        const seq = mlx.getShape(input)[1];
        if (shared_joined) |joined| {
            out[row] = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out[row]);
            try mlx.check(mlx.mlx_slice(&out[row], joined, &.{ 0, start, 0 }, 3, &.{ 1, start + seq, hidden }, 3, &.{ 1, 1, 1 }, 3, self.s));
            built += 1;
            start += seq;
            continue;
        }
        var expert_row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(expert_row);
        try mlx.check(mlx.mlx_slice(&expert_row, joined_sum, &.{ 0, start, 0 }, 3, &.{ 1, start + seq, hidden }, 3, &.{ 1, 1, 1 }, 3, self.s));
        out[row] = if (shared_down) |down| blk: {
            var down_row = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(down_row);
            try mlx.check(mlx.mlx_slice(&down_row, down, &.{ 0, start, 0 }, 3, &.{ 1, start + seq, hidden }, 3, &.{ 1, 1, 1 }, 3, self.s));
            break :blk try moeAddSharedDown(self, expert_row, input, down_row, mw, null);
        } else try moeAddGatedShared(self, expert_row, input, mw, null);
        built += 1;
        start += seq;
    }
    return out;
}

pub fn moeMLP(self: *Trunk, x: mlx.mlx_array, mw: *const MoeMlpWeights) !mlx.mlx_array {
    return self.moeMLP2(x, x, mw);
}

const MoeStreamCtx = struct {
    ctx: *ForwardCtx,
    layer: u16,
    deferred: ?*?StreamMoe = null,
};

const MoeRoutingOverride = struct {
    inds: mlx.mlx_array,
    norm_scores: mlx.mlx_array,
    imatrix: ?ImatrixTap = null,
    shared_gated: ?mlx.mlx_array = null,
};

pub fn moeMLPStreamed(self: *Trunk, ctx: *ForwardCtx, x: mlx.mlx_array, mw: *const MoeMlpWeights, layer: u16) !mlx.mlx_array {
    return self.moeMLP2WithRouter(x, x, mw, null, false, .{ .ctx = ctx, .layer = layer }, null);
}

pub const StreamMoe = struct {
    stream_ctx: MoeStreamCtx,
    expert_x: mlx.mlx_array,
    inds: mlx.mlx_array,
    norm_scores: mlx.mlx_array,
    ids: mlx.mlx_array,
    shared: mlx.mlx_array,
    swap_logits: mlx.mlx_array,
    result: mlx.mlx_array,
    picked: mlx.mlx_array = .{ .ctx = null },
    map: ?[]const i32,
    detail: expert_metrics.RouteDetail,

    fn retain(self: *const StreamMoe) !StreamMoe {
        var out = self.*;
        inline for (.{ "expert_x", "inds", "norm_scores", "ids", "shared", "swap_logits", "result", "picked" }) |name|
            @field(out, name) = .{ .ctx = null };
        errdefer out.deinit();
        inline for (.{ "expert_x", "inds", "norm_scores", "ids", "shared", "swap_logits", "result", "picked" }) |name| {
            const arr = @field(self, name);
            if (arr.ctx != null) @field(out, name) = try standinRef(arr);
        }
        out.stream_ctx.deferred = null;
        return out;
    }

    pub fn deinit(self: *StreamMoe) void {
        inline for (.{ "expert_x", "inds", "norm_scores", "ids", "shared", "swap_logits", "result", "picked" }) |name| {
            const arr = @field(self, name);
            if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
        }
    }
};

fn swapMissedExperts(self: *Trunk, engine: *expert_stream_mod.Engine, layer: u16, occurrences: []u16, logits: mlx.mlx_array, tolerance: f32) !void {
    const experts: usize = @intCast(self.config.num_experts);
    const k: usize = @intCast(self.config.num_experts_per_tok);
    if (k == 0) return;
    const rows = occurrences.len / k;
    if (rows * k != occurrences.len or @as(usize, @intCast(mlx.mlx_array_size(logits))) != rows * experts) return;
    try mlx.check(mlx.mlx_array_eval(logits));
    const logits_ptr = mlx.mlx_array_data_float32(logits) orelse return error.ExpertLogitsUnreadable;
    const flags = try self.allocator.alloc(bool, experts * 3);
    defer self.allocator.free(flags);
    const starved = engine.pickState(layer, flags[0..experts]) orelse return;
    const swapped = expert_plan.substituteMisses(occurrences, logits_ptr[0 .. rows * experts], flags[0..experts], tolerance, k, flags[experts .. experts * 2], flags[experts * 2 ..], starved);
    const first_swap = swapped > 0 and moe_stream_compute.expert_swap_total_swapped == 0;
    moe_stream_compute.expert_swap_total_swapped +%= swapped;
    moe_stream_compute.expert_swap_total_ids +%= occurrences.len;
    if (!moe_stream_compute.expert_swap_logged) {
        moe_stream_compute.expert_swap_logged = true;
        log.info("[expert-swap] engaged: tolerance={d:.2} (lossy: a missed expert is replaced by a cached one within that relative probability)\n", .{tolerance});
    }
    if (swapReportDue(first_swap, moe_stream_compute.expert_swap_total_ids, moe_stream_compute.expert_swap_last_report)) {
        moe_stream_compute.expert_swap_last_report = moe_stream_compute.expert_swap_total_ids;
        log.info("[expert-swap] swapped {d} of {d} routed ids so far\n", .{ moe_stream_compute.expert_swap_total_swapped, moe_stream_compute.expert_swap_total_ids });
    }
}

fn streamedMoeResult(self: *Trunk, stream_ctx: MoeStreamCtx, expert_x: mlx.mlx_array, inds: mlx.mlx_array, norm_scores: mlx.mlx_array, router_logits: mlx.mlx_array, mw: *const MoeMlpWeights) anyerror!mlx.mlx_array {
    try arch_state_mod.flushDeferred(self, stream_ctx.ctx);
    const engine = self.expert_stream orelse return error.MissingExpertStream;
    var detail = expert_metrics.RouteDetail{};
    var sync_clock = ProfClock.init();
    var ids_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids_i32);
    try mlx.check(mlx.mlx_astype(&ids_i32, inds, .int32, self.s));
    var ids_contiguous = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids_contiguous);
    try mlx.check(mlx.mlx_contiguous(&ids_contiguous, ids_i32, false, self.s));
    var shared_early: ?mlx.mlx_array = null;
    defer if (shared_early) |value| {
        _ = mlx.mlx_array_free(value);
    };
    const shared_eligible = streamSharedEarlyApplies(self.config.expert_layout == .exl3_k4 and mw.shared_expert_gate != .absent and !arch_kernels.moeStandin().moe_shared, mlx.getShape(inds));
    const swap_tolerance = expert_plan.pick_tolerance;
    var swap_logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(swap_logits);
    if (expertSwapKind(swap_tolerance, mw.expert_bias != null, self.config.moe_sigmoid_router, self.imatrix != null, mlx.getShape(inds))) |kind| if (router_logits.ctx != null) {
        try routerSwapLogits(&swap_logits, router_logits, kind, self.s);
    };
    detail.build_ns = sync_clock.lap();
    // A resident rate-grouped layer maps a decode's picks to slots on the GPU: no host read stalls the forward on it.
    // A wider route keeps the host's, which stages its experts' work rather than run every row at once.
    const decode_rows = streamRows(mlx.getShape(inds)) <= sushi_exl3.kernels.DECODE_ROWS_MAX;
    if (decode_rows and swap_logits.ctx == null and self.imatrix == null) if (engine.residentRoute(stream_ctx.layer)) |rr| {
        var slots = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(slots);
        try mlx.check(mlx.mlx_take_axis(&slots, rr.map, ids_contiguous, 0, self.s));
        const none: [expert_stream_mod.quant.component_count]mlx.mlx_array = @splat(.{ .ctx = null });
        const mw_bank = moe_stream_compute.raggedMoeWeights(mw, &none, rr.bank);
        const out = try self.moeMLP2WithRouter(expert_x, expert_x, &mw_bank, null, false, null, .{ .inds = slots, .norm_scores = norm_scores });
        errdefer _ = mlx.mlx_array_free(out);
        if (!mlx.engine.isStream(self.s)) try handOffStreamedResult(out, streamRows(mlx.getShape(inds)));
        return out;
    };
    const dry = mlx.engine.dryOn();
    if (!dry and engine.routeProbeActive()) {
        try mlx.check(mlx.mlx_array_eval(expert_x));
        detail.x_wait_ns = sync_clock.lap();
    }
    const spec_route = if (!dry and expertSpecApplies(self.imatrix != null, mlx.getShape(inds))) try engine.specRoute(stream_ctx.layer) else null;
    var spec_picked = mlx.mlx_array{ .ctx = null };
    defer if (spec_picked.ctx != null) {
        _ = mlx.mlx_array_free(spec_picked);
    };
    var picked_slots = mlx.mlx_array{ .ctx = null };
    defer if (picked_slots.ctx != null) {
        _ = mlx.mlx_array_free(picked_slots);
    };
    if (spec_route) |route| if (swap_logits.ctx != null and streamRows(mlx.getShape(inds)) == 1) {
        const starved = try mlx.newData(route.starved.ptr, &[_]c_int{@intCast(route.starved.len)}, .uint8);
        defer _ = mlx.mlx_array_free(starved);
        // A shape the kernel does not take just skips speculation for the lossy pick.
        if (expertPickGpu(ids_contiguous, swap_logits, route.raw, starved, swap_tolerance, self.s)) |pick| {
            spec_picked = pick.picked;
            picked_slots = pick.slots;
        } else |err| if (err != error.UnsupportedShape) return err;
    };
    if (!dry and (shared_eligible or swap_logits.ctx != null)) {
        // The picked ids ride the ids' command buffer, so reading them never
        // waits on the experts queued behind them.
        var early: [3]mlx.mlx_array = .{ ids_contiguous, undefined, undefined };
        var early_n: usize = 1;
        for ([_]mlx.mlx_array{ swap_logits, spec_picked }) |extra| {
            if (extra.ctx == null) continue;
            early[early_n] = extra;
            early_n += 1;
        }
        const ids_vec = mlx.mlx_vector_array_new_data(&early, early_n);
        defer _ = mlx.mlx_vector_array_free(ids_vec);
        try mlx.check(mlx.mlx_async_eval(ids_vec));
    }
    if (shared_eligible) {
        shared_early = try moeSharedGated(self, expert_x, mw);
        if (!dry) {
            const early_vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{shared_early.?}, 1);
            defer _ = mlx.mlx_vector_array_free(early_vec);
            try mlx.check(mlx.mlx_async_eval(early_vec));
        }
    }
    var spec_host: ?[]const i32 = null;
    var spec_result = mlx.mlx_array{ .ctx = null };
    defer if (spec_result.ctx != null) {
        _ = mlx.mlx_array_free(spec_result);
    };
    if (spec_route) |route| {
        var gathered = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gathered);
        if (picked_slots.ctx != null) {
            const shape = mlx.getShape(inds);
            try mlx.check(mlx.mlx_reshape(&gathered, picked_slots, shape.ptr, shape.len, self.s));
        } else try mlx.check(mlx.mlx_take_axis(&gathered, route.slots, ids_contiguous, 0, self.s));
        const mw_spec = slabMoeWeights(mw, &route.operands);
        spec_result = try self.moeMLP2WithRouter(expert_x, expert_x, &mw_spec, null, false, null, .{
            .inds = gathered,
            .norm_scores = norm_scores,
            .shared_gated = shared_early,
        });
        try handOffStreamedResult(spec_result, streamRows(mlx.getShape(inds)));
        spec_host = route.host;
    }
    const work = StreamMoe{
        .stream_ctx = stream_ctx,
        .expert_x = expert_x,
        .inds = inds,
        .norm_scores = norm_scores,
        .ids = ids_contiguous,
        .shared = shared_early orelse .{ .ctx = null },
        .swap_logits = swap_logits,
        .result = spec_result,
        .picked = spec_picked,
        .map = spec_host,
        .detail = detail,
    };
    // A lossy pick defers only when the GPU made it: the host pick then runs at verify.
    if (stream_ctx.deferred) |target| if (spec_host != null and (swap_logits.ctx == null or spec_picked.ctx != null)) {
        std.debug.assert(target.* == null);
        target.* = try work.retain();
        return standinRef(spec_result);
    };
    return self.finishStreamedMoe(&work, mw, null);
}

pub fn finishStreamedMoe(self: *Trunk, work: *const StreamMoe, mw: *const MoeMlpWeights, kept_out: ?*bool) anyerror!mlx.mlx_array {
    const stream_ctx = work.stream_ctx;
    const engine = self.expert_stream orelse return error.MissingExpertStream;
    const expert_x = work.expert_x;
    const inds = work.inds;
    const norm_scores = work.norm_scores;
    const ids_contiguous = work.ids;
    const shared_early: ?mlx.mlx_array = if (work.shared.ctx != null) work.shared else null;
    const swap_logits = work.swap_logits;
    const spec_host = work.map;
    var detail = work.detail;
    var sync_clock = ProfClock.init();
    const dry = mlx.engine.dryOn();
    const id_count = mlx.mlx_array_size(ids_contiguous);
    const occurrences = try self.allocator.alloc(u16, id_count);
    defer self.allocator.free(occurrences);
    if (dry) {
        const n_exp = @max(self.config.num_experts, 1);
        for (occurrences, 0..) |*expert, i| expert.* = @intCast(i % n_exp);
    } else {
        try mlx.check(mlx.mlx_array_eval(ids_contiguous));
        detail.ids_wait_ns = sync_clock.lap();
        const ids_ptr = mlx.mlx_array_data_int32(ids_contiguous) orelse return error.ExpertIdsUnreadable;
        for (occurrences, 0..) |*expert, i| {
            if (ids_ptr[i] < 0 or ids_ptr[i] >= self.config.num_experts) return error.ExpertOutOfRange;
            expert.* = @intCast(ids_ptr[i]);
        }
    }
    const routed_ids = if (!dry and spec_host != null) try self.allocator.dupe(u16, occurrences) else &[_]u16{};
    defer if (routed_ids.len > 0) self.allocator.free(routed_ids);
    if (!dry and swap_logits.ctx != null) try swapMissedExperts(self, engine, stream_ctx.layer, occurrences, swap_logits, expert_plan.pick_tolerance);
    detail.read_ns = sync_clock.lap();
    if (!dry) engine.noteRoute(stream_ctx.layer, self.moe_layers.?[stream_ctx.layer].attn == .full, detail);
    var prepared = if (dry) blk: {
        const layer_st = &engine.layers[stream_ctx.layer];
        const has_ws = if (layer_st.grouped != null)
            engine.grouped_union.len == layer_st.slabs.len
        else if (engine.store.quantized != null)
            engine.union_slabs.len == engine.store.componentCount()
        else
            false;
        const use_ws = has_ws and (!engine.plan.resident or engine.routeMayOverflow(stream_ctx.layer, occurrences.len));
        break :blk try engine.prepareDry(stream_ctx.layer, occurrences, use_ws);
    } else try engine.prepareHost(stream_ctx.layer, occurrences);
    defer prepared.deinit();
    const remapped_host = try self.allocator.alloc(i32, prepared.remapped.len);
    defer self.allocator.free(remapped_host);
    for (prepared.remapped, 0..) |slot, i| remapped_host[i] = slot;
    const inds_shape = mlx.getShape(inds);
    const topk = inds_shape[inds_shape.len - 1];
    var rows: c_int = 1;
    for (inds_shape[0 .. inds_shape.len - 1]) |d| rows *= d;
    var compute_clock = ProfClock.init();
    // Both arms index the slab by REMAPPED slot; the capture keys on the
    // routing's own global ids.
    const tap = if (!dry) try ImatrixTap.forLayer(self.imatrix, stream_ctx.layer, ids_contiguous, rows, topk, self.s) else null;
    defer if (tap) |t| t.deinit();
    if (spec_host) |map| {
        var kept = false;
        if (work.picked.ctx != null) {
            // The GPU made its own lossy pick: keep it only when it is the host's pick.
            try mlx.check(mlx.mlx_array_eval(work.picked));
            const picked_ptr = mlx.mlx_array_data_int32(work.picked) orelse return error.ExpertIdsUnreadable;
            var picked: [32]u16 = undefined;
            const n = occurrences.len;
            var agree = n <= picked.len and mlx.mlx_array_size(work.picked) == n;
            if (agree) for (picked[0..n], picked_ptr[0..n], occurrences) |*dst, gpu, host| {
                dst.* = @intCast(@max(gpu, 0));
                if (gpu != host) agree = false;
            };
            kept = agree and prepared.quantized and expert_cache.specMatches(map, picked[0..n], prepared.remapped, prepared.workspace);
        } else kept = prepared.quantized and expert_cache.specMatches(map, routed_ids, prepared.remapped, prepared.workspace);
        noteExpertSpec(kept);
        if (kept) {
            if (kept_out) |flag| flag.* = true;
            if (!dry) engine.noteExpertCompute(stream_ctx.layer, compute_clock.lap());
            return standinRef(work.result);
        }
    }
    if (prepared.quantized) {
        const slab_inds = try mlx.newData(remapped_host.ptr, inds_shape, .int32);
        defer _ = mlx.mlx_array_free(slab_inds);
        const mw_slab = if (prepared.ragged) |bank| moe_stream_compute.raggedMoeWeights(mw, &prepared.quant_raw, bank) else slabMoeWeights(mw, &prepared.quant_raw);
        const slab_result = try self.moeMLP2WithRouter(expert_x, expert_x, &mw_slab, null, false, null, .{
            .inds = slab_inds,
            .norm_scores = norm_scores,
            .imatrix = tap,
            .shared_gated = shared_early,
        });
        errdefer _ = mlx.mlx_array_free(slab_result);
        if (!dry) engine.noteExpertCompute(stream_ctx.layer, compute_clock.lap());
        try handOffStreamedResult(slab_result, rows);
        return slab_result;
    }
    const remapped_inds = try mlx.newData(remapped_host.ptr, &[_]c_int{ rows, topk }, .int32);
    defer _ = mlx.mlx_array_free(remapped_inds);
    const x_shape = mlx.getShape(expert_x);
    var x_rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_rows);
    try mlx.check(mlx.mlx_reshape(&x_rows, expert_x, &[_]c_int{ rows, x_shape[x_shape.len - 1] }, 2, self.s));
    var w_rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_rows);
    try mlx.check(mlx.mlx_reshape(&w_rows, norm_scores, &[_]c_int{ rows, topk }, 2, self.s));
    const row_out = try streamedExpertCompute(self.s, .{
        .x_rows = x_rows,
        .gate = prepared.gate,
        .up = prepared.up,
        .down = prepared.down,
        .slab_gate_up = prepared.raw_gate_up,
        .slab_down = prepared.raw_down,
        .slots = remapped_inds,
        .weights = w_rows,
        .imatrix = tap,
    }, rows, self.expert_bf16_kernels);
    defer _ = mlx.mlx_array_free(row_out);
    var expert_sum = mlx.mlx_array_new();
    var sum_owned = true;
    errdefer if (sum_owned) {
        _ = mlx.mlx_array_free(expert_sum);
    };
    try mlx.check(mlx.mlx_reshape(&expert_sum, row_out, &[_]c_int{ x_shape[0], x_shape[1], mlx.getShape(row_out)[1] }, 3, self.s));
    if (arch_config.fact(&self.config, "moe_scores_f32") and
        mlx.mlx_array_dtype(expert_sum) != mlx.mlx_array_dtype(expert_x))
    {
        var narrowed = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&narrowed, expert_sum, mlx.mlx_array_dtype(expert_x), self.s));
        _ = mlx.mlx_array_free(expert_sum);
        expert_sum = narrowed;
    }
    if (mw.shared_expert_gate == .absent or arch_kernels.moeStandin().moe_shared) {
        if (!dry) engine.noteExpertCompute(stream_ctx.layer, compute_clock.lap());
        try handOffStreamedResult(expert_sum, rows);
        return expert_sum;
    }
    const result = try moeAddGatedShared(self, expert_sum, expert_x, mw, null);
    _ = mlx.mlx_array_free(expert_sum);
    sum_owned = false;
    errdefer _ = mlx.mlx_array_free(result);
    if (!dry) engine.noteExpertCompute(stream_ctx.layer, compute_clock.lap());
    try handOffStreamedResult(result, rows);
    return result;
}

/// Decode-width MoE expert compute through the in-place gather-qmv kernel
/// (`gatherQmv`), which indexes the expert bank directly instead of
/// materializing the top-K experts. On success writes [B,S,K,hidden] into
/// `out` and returns true; returns false when any projection is outside the
/// kernel's supported set (mxfp4/mxfp8 bank, 3/5/6-bit affine width, odd
/// geometry), leaving `out` untouched so the caller runs the batched take path.
fn moeDecodeGatherQmv(
    self: *Trunk,
    out: *mlx.mlx_array,
    expert_x: mlx.mlx_array,
    inds: mlx.mlx_array,
    norm_scores: mlx.mlx_array,
    reduced: *bool,
    mw: *const MoeMlpWeights,
    gate_qp: anytype,
    up_qp: anytype,
    down_qp: anytype,
    D: c_int,
    K: c_int,
    B: c_int,
    S: c_int,
) !bool {
    // Routing indices arrive as int32/uint32 [.., K]; the kernel reads a
    // flat uint32 [K].
    var inds_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_u32);
    {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        const kshape = [_]c_int{K};
        try mlx.check(mlx.mlx_reshape(&flat, inds, &kshape, 1, self.s));
        try mlx.check(mlx.mlx_astype(&inds_u32, flat, .uint32, self.s));
    }
    var x_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_flat);
    const dshape = [_]c_int{D};
    try mlx.check(mlx.mlx_reshape(&x_flat, expert_x, &dshape, 1, self.s));

    // gate / up share the single token's hidden state, so one kernel can
    // do both dot products and the activation — three dispatches off the
    // chain into down_proj. Falls back to the split form on any geometry,
    // quant mode or dtype the fused kernel declines.
    var act_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act_2d);
    var inter: c_int = 0;
    if (arch_kernels.moeStandin().moe_gateup and self.config.moe_intermediate_size > 0) {
        // Diagnostic: unit activations, the gate+up kernel drops out.
        const sh = [_]c_int{ K, @intCast(self.config.moe_intermediate_size) };
        _ = mlx.mlx_array_free(act_2d);
        act_2d = try standinOnes(&sh, self.s);
        inter = sh[1];
    } else if (self.config.hidden_act == .silu and
        gate_qp.bits == up_qp.bits and gate_qp.group_size == up_qp.group_size and gate_qp.mode == up_qp.mode)
    {
        if (try gatherQmvGateUp(
            self.s,
            x_flat,
            mw.switch_gate_w,
            mw.switch_gate_s,
            mw.switch_gate_b,
            mw.switch_up_w,
            mw.switch_up_s,
            mw.switch_up_b,
            inds_u32,
            gate_qp.bits,
            gate_qp.group_size,
            gate_qp.mode,
        )) |fused| {
            _ = mlx.mlx_array_free(act_2d);
            act_2d = fused; // [K, inter], activation already applied
            inter = mlx.getShape(act_2d)[1];
        }
    }
    if (inter == 0) {
        const gate_2d = try gatherQmv(self.s, x_flat, mw.switch_gate_w, mw.switch_gate_s, mw.switch_gate_b, inds_u32, gate_qp.bits, gate_qp.group_size, gate_qp.mode, false) orelse return false;
        defer _ = mlx.mlx_array_free(gate_2d);
        const up_2d = try gatherQmv(self.s, x_flat, mw.switch_up_w, mw.switch_up_s, mw.switch_up_b, inds_u32, up_qp.bits, up_qp.group_size, up_qp.mode, false) orelse return false;
        defer _ = mlx.mlx_array_free(up_2d);

        inter = mlx.getShape(gate_2d)[1];
        const k1i = [_]c_int{ K, 1, inter };
        var gate_out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gate_out);
        try mlx.check(mlx.mlx_reshape(&gate_out, gate_2d, &k1i, 3, self.s));
        var up_out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up_out);
        try mlx.check(mlx.mlx_reshape(&up_out, up_2d, &k1i, 3, self.s));

        const expert_act = try trunk_ops.computeGeglu(self, gate_out, up_out); // [K,1,inter]
        defer _ = mlx.mlx_array_free(expert_act);

        // down: each expert consumes ITS OWN activation → per-expert x layout.
        const ki = [_]c_int{ K, inter };
        _ = mlx.mlx_array_free(act_2d);
        act_2d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&act_2d, expert_act, &ki, 2, self.s));
    }
    // Fused down + router weighting + K-reduction: one dispatch replaces
    // the down gather, the score multiply and the sum over K — and the
    // [K, hidden] intermediate never materializes. Declines (dtype
    // mismatch, geometry, kill switch) fall through to the split form
    // with `reduced` untouched.
    if (arch_kernels.moeStandin().moe_down and @rem(D, inter) == 0) {
        // Diagnostic: the down kernel drops out; the activations are still
        // consumed (sum over K, tiled to hidden) so gate+up stays live.
        var summed = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(summed);
        try mlx.check(mlx.mlx_sum_axis(&summed, act_2d, 0, false, self.s));
        const reps = [_]c_int{@divExact(D, inter)};
        var tiled = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tiled);
        try mlx.check(mlx.mlx_tile(&tiled, summed, &reps, 1, self.s));
        const bsh_shape = [_]c_int{ B, S, D };
        try mlx.check(mlx.mlx_reshape(out, tiled, &bsh_shape, 3, self.s));
        reduced.* = true;
        return true;
    }
    {
        var scores_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_flat);
        const kshape2 = [_]c_int{K};
        try mlx.check(mlx.mlx_reshape(&scores_flat, norm_scores, &kshape2, 1, self.s));
        if (try gatherQmvDownReduce(self.s, act_2d, mw.switch_down_w, mw.switch_down_s, mw.switch_down_b, inds_u32, scores_flat, down_qp.bits, down_qp.group_size, down_qp.mode)) |sum_flat| {
            defer _ = mlx.mlx_array_free(sum_flat);
            const hidden = mlx.getShape(sum_flat)[0];
            const bsh_shape = [_]c_int{ B, S, hidden };
            try mlx.check(mlx.mlx_reshape(out, sum_flat, &bsh_shape, 3, self.s));
            reduced.* = true;
            if (!moe_gqmv.downred_engaged) {
                moe_gqmv.downred_engaged = true;
                log.info("[moe] fused down+reduce kernel engaged: E_topk={d} inter={d} hidden={d} bits={d} gs={d}\n", .{ K, inter, hidden, down_qp.bits, down_qp.group_size });
            }
            if (!moe_gqmv.gqmv_engaged) {
                moe_gqmv.gqmv_engaged = true;
                log.info("[moe] gather-qmv kernel engaged: E_topk={d} inter={d} hidden={d} bits={d} gs={d}\n", .{ K, inter, hidden, gate_qp.bits, gate_qp.group_size });
            }
            return true;
        }
    }
    const down_2d = try gatherQmv(self.s, act_2d, mw.switch_down_w, mw.switch_down_s, mw.switch_down_b, inds_u32, down_qp.bits, down_qp.group_size, down_qp.mode, true) orelse return false;
    defer _ = mlx.mlx_array_free(down_2d);

    const hidden = mlx.getShape(down_2d)[1];
    const bskh_shape = [_]c_int{ B, S, K, hidden };
    try mlx.check(mlx.mlx_reshape(out, down_2d, &bskh_shape, 4, self.s));
    // Engagement is COUNTED, never inferred: a silent fallback to the
    // batched take path is output-identical and would look like a null win.
    if (!moe_gqmv.gqmv_engaged) {
        moe_gqmv.gqmv_engaged = true;
        log.info("[moe] gather-qmv kernel engaged: E_topk={d} inter={d} hidden={d} bits={d} gs={d}\n", .{ K, inter, hidden, gate_qp.bits, gate_qp.group_size });
    }
    return true;
}

/// Each token row uses the serial expert arithmetic; output retains [B, S, hidden].
fn moeDecodeGatherQmvRows(
    self: *Trunk,
    out: *mlx.mlx_array,
    expert_x: mlx.mlx_array,
    inds: mlx.mlx_array,
    norm_scores: mlx.mlx_array,
    reduced: *bool,
    mw: *const MoeMlpWeights,
    gate_qp: anytype,
    up_qp: anytype,
    down_qp: anytype,
    D: c_int,
    K: c_int,
    B: c_int,
    S: c_int,
) !bool {
    if (!gatherQmvDownReduceRowsEligible(self.config.hidden_act, gate_qp, up_qp, down_qp, D)) return false;
    var inds_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_u32);
    {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        const kshape = [_]c_int{ B * S, K };
        try mlx.check(mlx.mlx_reshape(&flat, inds, &kshape, 2, self.s));
        try mlx.check(mlx.mlx_astype(&inds_u32, flat, .uint32, self.s));
    }
    var x_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_2d);
    const dshape = [_]c_int{ B * S, D };
    try mlx.check(mlx.mlx_reshape(&x_2d, expert_x, &dshape, 2, self.s));

    const act_3d = (try gatherQmvGateUpRows(
        self.s,
        x_2d,
        mw.switch_gate_w,
        mw.switch_gate_s,
        mw.switch_gate_b,
        mw.switch_up_w,
        mw.switch_up_s,
        mw.switch_up_b,
        inds_u32,
        gate_qp.bits,
        gate_qp.group_size,
        gate_qp.mode,
    )) orelse return false;
    defer _ = mlx.mlx_array_free(act_3d);
    var scores_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores_2d);
    const kshape2 = [_]c_int{ B * S, K };
    try mlx.check(mlx.mlx_reshape(&scores_2d, norm_scores, &kshape2, 2, self.s));
    const sum_2d = (try gatherQmvDownReduceRows(
        self.s,
        act_3d,
        mw.switch_down_w,
        mw.switch_down_s,
        mw.switch_down_b,
        inds_u32,
        scores_2d,
        down_qp.bits,
        down_qp.group_size,
        down_qp.mode,
    )) orelse return false;
    defer _ = mlx.mlx_array_free(sum_2d);
    const hidden = mlx.getShape(sum_2d)[1];
    const bsh_shape = [_]c_int{ B, S, hidden };
    try mlx.check(mlx.mlx_reshape(out, sum_2d, &bsh_shape, 3, self.s));
    reduced.* = true;
    return true;
}

/// MoE MLP with separate router and expert inputs.
/// router_x: input for routing (raw hidden states).
/// expert_x: input for expert computation (possibly normalized).
fn moeExl3(self: *Trunk, expert_x: mlx.mlx_array, mw: *const MoeMlpWeights, inds: mlx.mlx_array, scores: mlx.mlx_array, verify_rows: bool, shared: ?mlx.mlx_array, shared_gate: ?mlx.mlx_array) !mlx.mlx_array {
    if (verify_rows) trunk.mtp_verify_expert_rows_calls +%= 1;
    const dec = mw.exl3_decode orelse self.config.expertDecode();
    if (mw.exl3_ragged) |*rb| return sushi_exl3.moeRagged(self.s, expert_x, rb, inds, scores, dec, verify_rows, shared, shared_gate);
    const bank = sushi_exl3.Bank{
        .gate = .{ .trellis = mw.switch_gate_w, .suh = mw.switch_gate_s, .svh = mw.switch_gate_b },
        .up = .{ .trellis = mw.switch_up_w, .suh = mw.switch_up_s, .svh = mw.switch_up_b },
        .down = .{ .trellis = mw.switch_down_w, .suh = mw.switch_down_s, .svh = mw.switch_down_b },
    };
    if (shared) |value| {
        if (shared_gate) |logit| return sushi_exl3.moeWithGatedShared(self.s, expert_x, bank, inds, scores, dec, verify_rows, value, logit);
        return sushi_exl3.moeWithShared(self.s, expert_x, bank, inds, scores, dec, verify_rows, value);
    }
    return sushi_exl3.moe(self.s, expert_x, bank, inds, scores, dec, verify_rows);
}

pub fn moeMLP2(self: *Trunk, router_x: mlx.mlx_array, expert_x_in: mlx.mlx_array, mw: *const MoeMlpWeights) !mlx.mlx_array {
    return self.moeMLP2WithRouter(router_x, expert_x_in, mw, null, false, null, null);
}

pub fn moeMLP2WithRouter(self: *Trunk, router_x: mlx.mlx_array, expert_x_in: mlx.mlx_array, mw: *const MoeMlpWeights, router_override: ?mlx.mlx_array, skip_shared: bool, stream_ctx: ?MoeStreamCtx, routing_override: ?MoeRoutingOverride) !mlx.mlx_array {
    return moeMLP2WithRouterMode(self, router_x, expert_x_in, mw, router_override, skip_shared, false, stream_ctx, routing_override);
}

fn moeDecodeResidentBf16(
    self: *const Trunk,
    down_out: *mlx.mlx_array,
    expert_x: mlx.mlx_array,
    inds: mlx.mlx_array,
    norm_scores: mlx.mlx_array,
    moe_reduced: *bool,
    mw: *const MoeMlpWeights,
    D: c_int,
    K: c_int,
    B: c_int,
    S: c_int,
) !bool {
    const rows = B * S;
    if (rows < 1 or rows > expert_bf16.RESIDENT_MAX_ROWS) return false;
    var x2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2d);
    try mlx.check(mlx.mlx_reshape(&x2d, expert_x, &[_]c_int{ rows, D }, 2, self.s));
    var inds2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds2d);
    try mlx.check(mlx.mlx_reshape(&inds2d, inds, &[_]c_int{ rows, K }, 2, self.s));
    var scores2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores2d);
    try mlx.check(mlx.mlx_reshape(&scores2d, norm_scores, &[_]c_int{ rows, K }, 2, self.s));

    const y2d = (try expert_bf16.residentMoeFused(
        self.s,
        x2d,
        mw.switch_gate_w,
        mw.switch_up_w,
        mw.switch_down_w,
        inds2d,
        scores2d,
    )) orelse return false;
    defer _ = mlx.mlx_array_free(y2d);
    try mlx.check(mlx.mlx_reshape(down_out, y2d, &[_]c_int{ B, S, D }, 3, self.s));
    moe_reduced.* = true;
    return true;
}

/// `moeMLP2WithRouter` stating whether `expert_x` is joined decode/verify rows (`moeVerifyRows`, a loop LoRA's
/// `moeRowsWithLora`): only those take the decode-width expert kernels and grouped verify features at any row count.
/// A router override with the shared expert skipped is no such claim: a loop LoRA's wide prefill passes both.
pub fn moeMLP2WithRouterMode(self: *Trunk, router_x: mlx.mlx_array, expert_x_in: mlx.mlx_array, mw: *const MoeMlpWeights, router_override: ?mlx.mlx_array, skip_shared: bool, verify_rows: bool, stream_ctx: ?MoeStreamCtx, routing_override: ?MoeRoutingOverride) !mlx.mlx_array {
    const cfg = &self.config;
    // DIAGNOSTIC (SUSHI_DISPATCH_PROBE=N): inject N extra small
    // elementwise kernels per MoE layer and read the slope. Multiplying by
    // an exact 1.0 is output-identical for every finite value, and the
    // result FEEDS the expert path so MLX cannot elide it — the two
    // properties the "duplicate a component" anti-pattern lacks. The slope
    // is what says whether a fusion that removes k dispatches per layer is
    // worth writing: it prices one dispatch in the LIVE graph, which no
    // micro-benchmark of an isolated kernel can.
    var probe_chain = mlx.mlx_array{ .ctx = null };
    defer if (probe_chain.ctx != null) {
        _ = mlx.mlx_array_free(probe_chain);
    };
    const expert_x = blk: {
        const n = trunk_kernels.dispatchProbeCount();
        if (n == 0) break :blk expert_x_in;
        var cur = expert_x_in;
        for (0..n) |_| {
            var next = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_multiply(&next, cur, self.scalars.one, self.s));
            if (probe_chain.ctx != null) _ = mlx.mlx_array_free(probe_chain);
            probe_chain = next;
            cur = next;
        }
        break :blk cur;
    };
    // Decode MoE-internals profiler (SUSHI_DECODE_PROFILE=<rows>).
    const moe_prof = decodeProfileEnabled() and mlx.getShape(expert_x)[1] <= decodeProfileRows();
    var mclk: ProfClock = if (moe_prof) ProfClock.init() else undefined;

    var router_logits = if (routing_override != null)
        mlx.mlx_array{ .ctx = null }
    else if (router_override) |given| blk: {
        var owned = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&owned, given));
        break :blk owned;
    } else try moeRouterLogits(self, router_x, mw);
    defer if (router_logits.ctx != null) {
        _ = mlx.mlx_array_free(router_logits);
    };
    // `--drop-expert`: the router never picks an expert the stream left unloaded.
    if (router_logits.ctx != null) if (stream_ctx) |sc| if (self.expert_stream) |engine| {
        if (try engine.dropMask(sc.layer, mlx.mlx_array_dtype(router_logits))) |mask| {
            var masked = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_add(&masked, router_logits, mask, self.s));
            _ = mlx.mlx_array_free(router_logits);
            router_logits = masked;
        }
    };

    // Top-K + softmax/renormalize as a single fused kernel (when compiled).
    // expert_bias bound: sigmoid+bias selection instead of softmax.
    // At decode and verify widths (1..16 rows) the shared-expert gate's logit rides the softmax router kernel.
    const gate_fold: ?RouterGate = blk: {
        if (routing_override != null or router_override != null or stream_ctx != null or skip_shared) break :blk null;
        if (mw.shared_expert_gate == .absent or mw.expert_bias != null or mw.shared_gate_vec.ctx == null or arch_kernels.moeStandin().moe_shared or arch_kernels.moeStandin().moe_router) break :blk null;
        const wn = mlx.mlx_array_size(mw.shared_gate_vec);
        const xs = mlx.getShape(expert_x);
        if (wn == 0 or xs.len < 2 or xs[xs.len - 1] != @as(c_int, @intCast(wn))) break :blk null;
        const rows = mlx.mlx_array_size(expert_x) / wn;
        if (rows < 1 or rows > 16) break :blk null;
        break :blk .{ .x = expert_x, .w = mw.shared_gate_vec };
    };
    const routed: MoeRouting = if (routing_override) |given| blk: {
        var ids = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ids);
        try mlx.check(mlx.mlx_array_set(&ids, given.inds));
        var weights = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&weights, given.norm_scores));
        break :blk .{ .inds = ids, .norm_scores = weights };
    } else if (mw.expert_bias) |bias|
        try arch_moe.biasRouting(self, router_logits, bias)
    else if (try cachePenaltyOf(self, stream_ctx, router_logits)) |penalty|
        try cachePenalizedRouting(self, router_logits, penalty)
    else
        try computeMoeRouting(self, router_logits, gate_fold);
    defer if (routed.gate_logit.ctx != null) {
        _ = mlx.mlx_array_free(routed.gate_logit);
    };
    var inds = routed.inds;
    defer _ = mlx.mlx_array_free(inds);
    var norm_scores = routed.norm_scores;
    defer _ = mlx.mlx_array_free(norm_scores);
    if (routing_override == null and arch_kernels.moeStandin().moe_router) {
        // Diagnostic: fixed experts 0..K-1, uniform scores (routing off the critical path).
        const ish = mlx.getShape(inds);
        const k: c_int = ish[ish.len - 1];
        var ar = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ar);
        try mlx.check(mlx.mlx_arange(&ar, 0, @floatFromInt(k), 1, mlx.mlx_array_dtype(inds), self.s));
        var fixed = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(fixed);
        try mlx.check(mlx.mlx_broadcast_to(&fixed, ar, ish.ptr, @intCast(ish.len), self.s));
        var fixed_c = mlx.mlx_array_new();
        {
            errdefer _ = mlx.mlx_array_free(fixed_c);
            try mlx.check(mlx.mlx_contiguous(&fixed_c, fixed, false, self.s));
            try mlx.check(mlx.mlx_array_eval(fixed_c));
        }
        _ = mlx.mlx_array_free(inds);
        inds = fixed_c;
        const ssh = mlx.getShape(norm_scores);
        const one_k = try scalarOf(1.0 / @as(f32, @floatFromInt(k)), mlx.mlx_array_dtype(norm_scores), self.s);
        defer _ = mlx.mlx_array_free(one_k);
        var uni = mlx.mlx_array_new();
        {
            errdefer _ = mlx.mlx_array_free(uni);
            try mlx.check(mlx.mlx_full(&uni, ssh.ptr, @intCast(ssh.len), one_k, mlx.mlx_array_dtype(norm_scores), self.s));
            try mlx.check(mlx.mlx_array_eval(uni));
        }
        _ = mlx.mlx_array_free(norm_scores);
        norm_scores = uni;
    }

    // The group-limited chain deliberately hands its weights back in f32
    // (a bf16 round trip after routed_scaling_factor costs real accuracy),
    // and it is the CALLER's job to land them in the activation dtype.
    // Skipping that multiplies the residual stream up to f32 at the first
    // MoE layer, which then promotes every weight on read for the rest of
    // the forward — a whole-model slowdown that shows up only as a
    // `[dtype-trace] residual widened` line.
    if (!arch_config.fact(cfg, "moe_scores_f32") and mlx.mlx_array_dtype(norm_scores) != mlx.mlx_array_dtype(expert_x)) {
        var cast_scores = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&cast_scores, norm_scores, mlx.mlx_array_dtype(expert_x), self.s));
        _ = mlx.mlx_array_free(norm_scores);
        norm_scores = cast_scores;
    }

    if (stream_ctx) |info| return streamedMoeResult(self, info, expert_x, inds, norm_scores, router_logits, mw);
    if (moeDumpDir() != null) {
        moeDumpTensor(self.s, "x", forward_diag.moe_dump_layer, expert_x);
        if (router_logits.ctx != null) moeDumpTensor(self.s, "rlogits", forward_diag.moe_dump_layer, router_logits);
        moeDumpTensor(self.s, "ids", forward_diag.moe_dump_layer, inds);
        moeDumpTensor(self.s, "w", forward_diag.moe_dump_layer, norm_scores);
    }
    if (cfg.expert_layout == .exl3_k4) {
        if (routing_override) |given| if (given.imatrix) |tap| {
            const xs = mlx.getShape(expert_x);
            try tap.observeInput(self.s, expert_x, xs[0] * xs[1], xs[xs.len - 1]);
        };
        const shared = if (routing_override) |given| given.shared_gated else null;
        const fold_shared = shared != null and moeDumpDir() == null;
        // A route handed in alone (a resident streamed layer's) folds as the layer's own does.
        const own_shared = if (routing_override) |given| given.imatrix == null and given.shared_gated == null else true;
        const tail_shared = own_shared and !skip_shared and mw.shared_expert_gate != .absent and !arch_kernels.moeStandin().moe_shared;
        if (tail_shared and moeDumpDir() == null) {
            // A dense gate (the packs' bf16 [1, hidden]) has no affine bank for the fold to read: its logit comes in.
            const dense_gate = mw.shared_expert_gate.scales().ctx == null;
            const made_logit = routed.gate_logit.ctx == null and dense_gate;
            const fold_logit = if (made_logit) try self.moeSharedGateLogit(expert_x, mw) else routed.gate_logit;
            defer if (made_logit) {
                _ = mlx.mlx_array_free(fold_logit);
            };
            const dec = mw.exl3_decode orelse self.config.expertDecode();
            if (try @import("moe_shared_fold.zig").folded(self.s, expert_x, mw, inds, norm_scores, dec, self.config.trunk_quant, fold_logit)) |folded| return folded;
            const down = (try self.moeSharedDown(.qmatmul, expert_x, mw, &.{})).?;
            defer _ = mlx.mlx_array_free(down);
            const own_logit = fold_logit.ctx == null;
            const logit = if (own_logit) try self.moeSharedGateLogit(expert_x, mw) else fold_logit;
            defer if (own_logit) {
                _ = mlx.mlx_array_free(logit);
            };
            return moeExl3(self, expert_x, mw, inds, norm_scores, false, down, logit);
        }
        const y = try moeExl3(self, expert_x, mw, inds, norm_scores, verify_rows, if (fold_shared) shared else null, null);
        if (moeDumpDir() != null) {
            moeDumpTensor(self.s, "y", forward_diag.moe_dump_layer, y);
        }
        if (fold_shared) return y;
        if (routing_override) |given| if (given.shared_gated) |shared_gated| {
            defer _ = mlx.mlx_array_free(y);
            var summed = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(summed);
            try mlx.check(mlx.mlx_add(&summed, y, shared_gated, self.s));
            return summed;
        };
        if (skip_shared or mw.shared_expert_gate == .absent or arch_kernels.moeStandin().moe_shared) return y;
        defer _ = mlx.mlx_array_free(y);
        return moeAddGatedShared(self, y, expert_x, mw, if (routed.gate_logit.ctx != null) routed.gate_logit else null);
    }

    // Per-expert-weight params (resolved after streamed & EXL3 returns so trellis/unloaded banks
    // are never validated as MLX affine/fp triples): mixed-precision MoE checkpoints vary bits
    // (and, with non-affine modes, group size + mode) per weight.
    const gate_qp, const up_qp, const down_qp = mw.switch_qp orelse .{
        try self.quantParamsHinted(mw.switch_gate_w, mw.switch_gate_s, lastDim(expert_x)),
        try self.quantParamsHinted(mw.switch_up_w, mw.switch_up_s, lastDim(expert_x)),
        try self.quantParamsHinted(mw.switch_down_w, mw.switch_down_s, if (cfg.moe_intermediate_size > 0) cfg.moe_intermediate_size else null),
    };

    // Expert computation. Two paths:
    //
    //   Decode (S=1): per-expert gather_qmm with `rhs_indices=inds` shape
    //   [B,S,K]. Output is [B,S,K,1,inter]; each token reads K expert
    //   blocks from random offsets, but at S=1 there are at most K unique
    //   experts so HBM scatter is bounded.
    //
    //   Multi-position (S>1): mlx-lm's `_gather_sort` flow. Flatten inds →
    //   argsort globally → `lhs_indices = order // K` selects which token
    //   row to feed each sorted slot; `rhs_indices = inds[order]` selects
    //   the expert (now sorted, so consecutive slots hit the same expert
    //   block → one HBM stream). After down_proj, an inverse permutation
    //   restores the original [B,S,K] layout. Critical for drafter verify
    //   on MoE: at block_size=4 + top_k=8 the old `total_inds >= 64`
    //   threshold left verify (32 inds) on the slow scatter path while the
    //   sorted path's argsort overhead is negligible at that size.
    if (moe_prof) {
        try mlx.check(mlx.mlx_array_eval(inds));
        try mlx.check(mlx.mlx_array_eval(norm_scores));
        forward_diag.decode_prof.moe_router_ns += mclk.lap();
    }

    const x_shape = mlx.getShape(expert_x);
    const B = x_shape[0];
    const S = x_shape[1];
    const D = x_shape[x_shape.len - 1];
    const inds_shape = mlx.getShape(inds);
    const K = inds_shape[inds_shape.len - 1];
    const total_inds: c_int = B * S * K;
    // A streamed QUANTIZED layer's capture arrives here (the override's ids
    // are slab slots). The fused arms never materialize the activation rows
    // the down statistic needs, so an armed capture takes the sorted arm at
    // every width.
    const imx: ?ImatrixTap = if (routing_override) |given| given.imatrix else null;
    if (imx) |tap| try tap.observeInput(self.s, expert_x, B * S, D);
    const do_sort = imx != null or B * S > 1 or total_inds >= 64;
    const no_idx = mlx.mlx_array{ .ctx = null };

    var down_out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(down_out);
    // True when the decode fast path already produced the WEIGHTED expert
    // sum [B,S,hidden] (fused down+reduce kernel) — the multiply+sum
    // below must then be skipped, not repeated.
    var moe_reduced = false;
    var cost_arm: u8 = 4;

    const grouped_rows = verify_rows and B == 1 and S >= 2 and S <= 128 and moeRowsFusedEnabled() and !arch_kernels.moeStandin().moe_gateup and !arch_kernels.moeStandin().moe_down;
    if (imx == null and (grouped_rows or moeDecodeDispatchArm(B, S, K) == .rows) and
        useGatherQmvDecode(self, gate_qp, up_qp) and mw.switch_gate_s.ctx != null and mw.switch_up_s.ctx != null and mw.switch_down_s.ctx != null and
        try moeDecodeGatherQmvRows(self, &down_out, expert_x, inds, norm_scores, &moe_reduced, mw, gate_qp, up_qp, down_qp, D, K, B, S))
    {
        moe_gqmv.moe_rows_fused_layers +%= 1;
        if (grouped_rows) trunk.mtp_verify_expert_rows_calls +%= 1;
        cost_arm = 1;
    } else if (imx == null and self.expert_bf16_kernels and
        self.config.hidden_act == .silu and self.closures.geglu == null and
        !arch_kernels.moeStandin().moe_gateup and !arch_kernels.moeStandin().moe_down and
        mw.switch_gate_s.ctx == null and mw.switch_up_s.ctx == null and mw.switch_down_s.ctx == null and
        B * S >= 1 and B * S <= expert_bf16.RESIDENT_MAX_ROWS and
        try moeDecodeResidentBf16(self, &down_out, expert_x, inds, norm_scores, &moe_reduced, mw, D, K, B, S))
    {
        moe_gqmv.moe_rows_fused_layers +%= 1;
        if (grouped_rows) trunk.mtp_verify_expert_rows_calls +%= 1;
        cost_arm = 1;
    } else if (do_sort) {
        moe_gqmv.moe_sorted_layers +%= 1;
        cost_arm = 2;
        // ── Global-sort prefill path ──

        // Flatten inds → [N] where N = B*S*K
        const flat_shape = [_]c_int{total_inds};
        var flat_inds = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat_inds);
        try mlx.check(mlx.mlx_reshape(&flat_inds, inds, &flat_shape, 1, self.s));

        const route_pack = if (self.verifyFeatureEnabled(.routing, verify_rows, B, S)) try verifyRoutePack(self.s, flat_inds, K) else null;
        var inv_order = if (route_pack) |value| value.inverse else mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inv_order);
        var sorted_inds = if (route_pack) |value| value.sorted else mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sorted_inds);
        var lhs_idx = if (route_pack) |value| value.lhs else mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lhs_idx);
        if (route_pack == null) {
            var order = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(order);
            try mlx.check(mlx.mlx_argsort_axis(&order, flat_inds, 0, self.s));
            try mlx.check(mlx.mlx_argsort_axis(&inv_order, order, 0, self.s));
            try mlx.check(mlx.mlx_take_axis(&sorted_inds, flat_inds, order, 0, self.s));
            const k_arr = try mlx.newInt(K);
            defer _ = mlx.mlx_array_free(k_arr);
            try mlx.check(mlx.mlx_floor_divide(&lhs_idx, order, k_arr, self.s));
        } else {
            trunk.mtp_verify_kernel_calls[2] +%= 1;
            const Once = struct {
                var logged = false;
            };
            if (!Once.logged) {
                Once.logged = true;
                log.info("[mtp-verify] fused verifier route packing engaged\n", .{});
            }
        }

        // x_flat: [B,S,D] → [B*S, D]
        const bs_d_shape = [_]c_int{ B * S, D };
        var x_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_flat);
        try mlx.check(mlx.mlx_reshape(&x_flat, expert_x, &bs_d_shape, 2, self.s));

        var indexed_lhs: mlx.mlx_array = .{};
        defer if (indexed_lhs.ctx != null) {
            _ = mlx.mlx_array_free(indexed_lhs);
        };
        const input_view = if (self.verifyFeatureEnabled(.routing, verify_rows, B, S) and
            gate_qp.bits == 4 and up_qp.bits == 4 and gate_qp.group_size == 64 and up_qp.group_size == 64 and
            gate_qp.mode == .affine and up_qp.mode == .affine and
            mlx.getShape(mw.switch_gate_w)[0] == mlx.getShape(mw.switch_up_w)[0])
        blk: {
            try mlx.check(mlx.mlx_astype(&indexed_lhs, lhs_idx, .uint32, self.s));
            break :blk try verifyIndexedExpertInput(self.s, x_flat, indexed_lhs, mlx.getShape(mw.switch_gate_w)[0]);
        } else null;
        var x_gathered = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_gathered);
        if (input_view == null) try mlx.check(mlx.mlx_take_axis(&x_gathered, x_flat, lhs_idx, 0, self.s));
        var x_rep = input_view orelse mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_rep);
        if (input_view == null) try mlx.check(mlx.mlx_reshape(&x_rep, x_gathered, &.{ total_inds, 1, D }, 3, self.s));
        const projection_lhs = if (input_view != null) indexed_lhs else no_idx;
        if (input_view != null) {
            trunk.mtp_verify_indexed_input_calls +%= 1;
            const Once = struct {
                var logged = false;
            };
            if (!Once.logged) {
                Once.logged = true;
                log.info("[mtp-verify] indexed expert verify inputs engaged (tokens={d})\n", .{B * S});
            }
        }

        var down_3d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(down_3d);
        {
            var gate_out_3d = mlx.mlx_array_new();
            defer if (gate_out_3d.ctx != null) {
                _ = mlx.mlx_array_free(gate_out_3d);
            };
            var up_out_3d = mlx.mlx_array_new();
            defer if (up_out_3d.ctx != null) {
                _ = mlx.mlx_array_free(up_out_3d);
            };
            try moe_stream_compute.gatherPairExpertMm(
                &gate_out_3d,
                &up_out_3d,
                x_rep,
                mw.switch_gate_w,
                mw.switch_gate_s,
                mw.switch_gate_b,
                gate_qp.bits,
                gate_qp.group_size,
                gate_qp.mode,
                mw.switch_up_w,
                mw.switch_up_s,
                mw.switch_up_b,
                up_qp.bits,
                up_qp.group_size,
                up_qp.mode,
                projection_lhs,
                sorted_inds,
                true,
                self.s,
            );

            const fused_down = if (imx == null and self.config.hidden_act == .silu and self.closures.geglu == null and
                !self.verifyFeatureEnabled(.down_reduce, verify_rows, B, S) and
                mw.switch_down_s.ctx != null and mlx.streamIsGpu(self.s))
                try fusedSortedExpertDown(self.s, &gate_out_3d, &up_out_3d, sorted_inds, mw.switch_down_w, mw.switch_down_s, mw.switch_down_b, down_qp)
            else
                null;
            if (fused_down) |fd| {
                _ = mlx.mlx_array_free(down_3d);
                down_3d = fd;
            } else {
                const expert_act = blk: {
                    var gate_out = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(gate_out);
                    try mlx.check(mlx.mlx_squeeze(&gate_out, gate_out_3d, self.s));

                    var up_out = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(up_out);
                    try mlx.check(mlx.mlx_squeeze(&up_out, up_out_3d, self.s));

                    break :blk try trunk_ops.computeGeglu(self, gate_out, up_out);
                };
                defer _ = mlx.mlx_array_free(expert_act);
                _ = mlx.mlx_array_free(gate_out_3d);
                gate_out_3d = .{};
                _ = mlx.mlx_array_free(up_out_3d);
                up_out_3d = .{};
                if (imx) |tap| try tap.observeDownSorted(self.s, expert_act, inv_order, total_inds);

                // down: expand inner singleton → [N,1,intermediate] → gather_qmm → [N,1,hidden]
                var act_exp = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(act_exp);
                try mlx.check(mlx.mlx_expand_dims(&act_exp, expert_act, -2, self.s));
                const paired = if (self.verifyFeatureEnabled(.down_reduce, verify_rows, B, S) and down_qp.bits == 4 and down_qp.group_size == 64 and down_qp.mode == .affine)
                    try verifyExpertReuse(self.s, act_exp, mw.switch_down_w, mw.switch_down_s, mw.switch_down_b, sorted_inds)
                else
                    null;
                if (paired) |value| {
                    _ = mlx.mlx_array_free(down_3d);
                    down_3d = value;
                    trunk.mtp_verify_expert_pairs_calls +%= 1;
                    const Once = struct {
                        var logged = false;
                    };
                    if (!Once.logged) {
                        Once.logged = true;
                        log.info("[mtp-verify] paired expert down verify engaged (assignments={d})\n", .{total_inds});
                    }
                } else try gatherExpertMm(&down_3d, act_exp, mw.switch_down_w, mw.switch_down_s, mw.switch_down_b, no_idx, sorted_inds, down_qp.bits, down_qp.group_size, down_qp.mode, true, self.s);
            }
        }
        var down_squeezed = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(down_squeezed);
        try mlx.check(mlx.mlx_squeeze(&down_squeezed, down_3d, self.s)); // [N, hidden]

        const fused_sum = if (self.verifyFeatureEnabled(.down_reduce, verify_rows, B, S))
            try verifyExpertReduce(self.s, down_squeezed, inv_order, norm_scores)
        else
            null;
        if (fused_sum) |value| {
            _ = mlx.mlx_array_free(down_out);
            down_out = value;
            moe_reduced = true;
            trunk.mtp_verify_expert_reduce_calls +%= 1;
            const Once = struct {
                var logged = false;
            };
            if (!Once.logged) {
                Once.logged = true;
                log.info("[mtp-verify] fused expert reduction verify engaged (tokens={d})\n", .{B * S});
            }
        } else {
            // Inverse permute → original order, then reshape back to [B,S,K,hidden].
            var down_unsorted = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(down_unsorted);
            try mlx.check(mlx.mlx_take_axis(&down_unsorted, down_squeezed, inv_order, 0, self.s));
            const hidden = mlx.getShape(down_unsorted)[1];
            const bskh_shape = [_]c_int{ B, S, K, hidden };
            try mlx.check(mlx.mlx_reshape(&down_out, down_unsorted, &bskh_shape, 4, self.s));
        }
    } else if (B * S == 1 and useGatherQmvDecode(self, gate_qp, up_qp) and mw.switch_gate_s.ctx != null and mw.switch_up_s.ctx != null and mw.switch_down_s.ctx != null and
        try moeDecodeGatherQmv(self, &down_out, expert_x, inds, norm_scores, &moe_reduced, mw, gate_qp, up_qp, down_qp, D, K, B, S))
    {
        // ── Decode fast path: in-place gather-qmv kernel ──
        // Reads the expert bank directly with GPU-resident indices, so it
        // moves the ideal 9.8 MB/projection instead of the take path's 3x
        // (µbench at a 201 MB bank: 37 us vs batched 72 vs stock
        // gather_qmm 349). Everything is done inside the predicate; a null
        // return (unsupported quant mode or width) falls through to the
        // stock gather_qmm path below with no behaviour change.
    } else {
        // ── Decode / small-prefill path (gather_qmm) ──
        const exp_shape = [_]c_int{ B, S, 1, 1, D };
        var x_exp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_exp);
        try mlx.check(mlx.mlx_reshape(&x_exp, expert_x, &exp_shape, 5, self.s));

        var gate_out_5d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gate_out_5d);
        try gatherExpertMm(&gate_out_5d, x_exp, mw.switch_gate_w, mw.switch_gate_s, mw.switch_gate_b, no_idx, inds, gate_qp.bits, gate_qp.group_size, gate_qp.mode, false, self.s);
        var gate_out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gate_out);
        try mlx.check(mlx.mlx_squeeze(&gate_out, gate_out_5d, self.s));

        var up_out_5d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up_out_5d);
        try gatherExpertMm(&up_out_5d, x_exp, mw.switch_up_w, mw.switch_up_s, mw.switch_up_b, no_idx, inds, up_qp.bits, up_qp.group_size, up_qp.mode, false, self.s);
        var up_out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up_out);
        try mlx.check(mlx.mlx_squeeze(&up_out, up_out_5d, self.s));

        const expert_act = try trunk_ops.computeGeglu(self, gate_out, up_out);
        defer _ = mlx.mlx_array_free(expert_act);

        var act_exp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(act_exp);
        try mlx.check(mlx.mlx_expand_dims(&act_exp, expert_act, -2, self.s));
        var down_5d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(down_5d);
        try gatherExpertMm(&down_5d, act_exp, mw.switch_down_w, mw.switch_down_s, mw.switch_down_b, no_idx, inds, down_qp.bits, down_qp.group_size, down_qp.mode, false, self.s);
        try mlx.check(mlx.mlx_squeeze(&down_out, down_5d, self.s)); // [B, S, K, hidden]
    }

    if (self.spec.cost_trace.active) self.spec.cost_trace.moe |= cost_arm;

    if (moe_prof) {
        try mlx.check(mlx.mlx_array_eval(down_out));
        forward_diag.decode_prof.moe_experts_ns += mclk.lap();
    }

    // Weight by scores: down_out * norm_scores[..., None] → sum over K.
    // The fused down+reduce path already did both inside its one dispatch.
    var expert_sum = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(expert_sum);
    if (moe_reduced) {
        _ = mlx.mlx_array_set(&expert_sum, down_out); // [B, S, hidden]
    } else {
        var scores_exp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_exp);
        try mlx.check(mlx.mlx_expand_dims(&scores_exp, norm_scores, -1, self.s)); // [B, S, K, 1]
        var weighted = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(weighted);
        try mlx.check(mlx.mlx_multiply(&weighted, down_out, scores_exp, self.s));
        try mlx.check(mlx.mlx_sum_axis(&expert_sum, weighted, -2, false, self.s)); // [B, S, hidden]
    }

    if (arch_config.fact(cfg, "moe_scores_f32") and
        mlx.mlx_array_dtype(expert_sum) != mlx.mlx_array_dtype(expert_x))
    {
        var narrowed = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&narrowed, expert_sum, mlx.mlx_array_dtype(expert_x), self.s));
        _ = mlx.mlx_array_free(expert_sum);
        expert_sum = narrowed;
    }
    if (moeDumpDir() != null) {
        moeDumpTensor(self.s, "y", forward_diag.moe_dump_layer, expert_sum);
    }

    if (skip_shared) return expert_sum;

    // No shared-expert gate: the routed sum is the whole output.
    if (mw.shared_expert_gate == .absent or arch_kernels.moeStandin().moe_shared) return expert_sum;
    const combined = try moeAddGatedShared(self, expert_sum, expert_x, mw, if (routed.gate_logit.ctx != null) routed.gate_logit else null);
    _ = mlx.mlx_array_free(expert_sum);
    return combined;
}
// ── Init helpers ──

/// The trunk's weights a load evaluates at once: the embedding and lm_head arrays present, then each layer's.
pub fn appendWeightArrays(vec: mlx.mlx_vector_array, ends: [6]mlx.mlx_array, moe_layers: ?[]MoeLayerWeights) void {
    // Dense bf16 models have null-ctx embedding/lm_head scales/biases; appending a null array aborts in mlx.
    for (ends) |arr| if (arr.ctx != null) {
        _ = mlx.mlx_vector_array_append_value(vec, arr);
    };
    const ml = moe_layers orelse return;
    for (ml) |*lw| layer_weights.appendLayerWeights(vec, lw);
}

pub fn initMoeLayers(allocator: std.mem.Allocator, config: ModelConfig, weights: *Weights, name_buf: *[256]u8, s: mlx.mlx_stream) !struct { moe_layers: []MoeLayerWeights, ssm_entries: []SSMCacheEntry, owned_bf16: []mlx.mlx_array } {
    log.info("Precomputing MoE layer weights...\n", .{});
    const prefix = config.weight_prefix;
    const moe_layers = try allocator.alloc(MoeLayerWeights, config.num_hidden_layers);
    errdefer allocator.free(moe_layers);
    const ssm_entries = try allocator.alloc(SSMCacheEntry, config.num_hidden_layers);
    errdefer allocator.free(ssm_entries);
    var owned_bf16: std.ArrayList(mlx.mlx_array) = .empty;
    errdefer {
        for (owned_bf16.items) |a| _ = mlx.mlx_array_free(a);
        owned_bf16.deinit(allocator);
    }
    const hyper_connected = arch_config.hyperConnected(&config);
    const qkv_split_rows = arch_config.fact(&config, "qkv_split_rows");
    const bias_routed_moe = arch_config.fact(&config, "bias_routed_moe");
    var exl3_idx: ?layer_weights.Exl3LayerIndex = if (config.isMoe() and config.expert_layout == .exl3_k4 and !shouldStreamExpertBank(&config, prefix))
        try layer_weights.Exl3LayerIndex.build(allocator, weights, prefix)
    else
        null;
    defer if (exl3_idx) |*idx| idx.deinit();

    for (0..config.num_hidden_layers) |i| {
        const li: u32 = @intCast(i);
        const lw = &moe_layers[i];
        const is_linear = config.isLinearLayer(li);

        // A hyper-connected trunk has no per-layer norms: the stream read normalizes.
        lw.input_norm = if (hyper_connected)
            mlx.mlx_array_new()
        else
            try getLayerWeight(weights, name_buf, prefix, li, "input_layernorm.weight");
        lw.post_attn_norm = if (hyper_connected)
            mlx.mlx_array_new()
        else
            try getLayerWeight(weights, name_buf, prefix, li, "post_attention_layernorm.weight");
        lw.is_linear = is_linear;

        // `moe_layers` comes from `allocator.alloc` which skips struct defaults, so every
        // optional must be initialized: the eval loop would read uninitialized memory as
        // valid handles.
        lw.hc_attn = null;
        lw.hc_mlp = null;
        lw.ple = null;
        if (hyper_connected) {
            var hb: [96]u8 = undefined;
            lw.hc_attn = try loadHcWeights(weights, &config, std.fmt.bufPrint(&hb, "{s}.layers.{d}.attn_hyper_connection", .{ prefix, li }) catch unreachable, true, config.hc_count, config.hidden_size, &owned_bf16, allocator, s);
            lw.hc_mlp = try loadHcWeights(weights, &config, std.fmt.bufPrint(&hb, "{s}.layers.{d}.mlp_hyper_connection", .{ prefix, li }) catch unreachable, true, config.hc_count, config.hidden_size, &owned_bf16, allocator, s);
            if (config.ple_layer_idx == @as(i32, @intCast(li))) {
                lw.ple = try loadPleWeights(weights, name_buf, prefix, li, config.hc_count, config.hidden_size, &owned_bf16, allocator, s);
            }
        }

        if (is_linear) {
            // Each projection's `*_s`/`*_b` are loaded optionally: a plain-bf16 projection has
            // null-ctx scales and is transposed on load so `qmatmulBits` can dispatch to
            // `mlx_matmul`.
            var qkv = try layerProj(weights, name_buf, &config, li, "linear_attn.in_proj_qkv", .optional, &owned_bf16, allocator, s);
            var z = try layerProj(weights, name_buf, &config, li, "linear_attn.in_proj_z", .optional, &owned_bf16, allocator, s);
            const out = try layerProj(weights, name_buf, &config, li, "linear_attn.out_proj", .optional, &owned_bf16, allocator, s);
            const qkvz_stack = try stackProjs(weights, &config, li, &.{ "linear_attn.in_proj_qkv", "linear_attn.in_proj_z" }, &.{ &qkv, &z }, &owned_bf16, allocator, s);
            lw.attn = .{ .linear = .{
                .qkvz_stack = qkvz_stack,
                .qkv_w = qkv.w,
                .qkv_s = qkv.s,
                .qkv_b = qkv.b,
                .z_w = z.w,
                .z_s = z.s,
                .z_b = z.b,
                .a_w = try getLayerWeight(weights, name_buf, prefix, li, "linear_attn.in_proj_a.weight"),
                .a_s = getLayerWeightOpt(weights, name_buf, prefix, li, "linear_attn.in_proj_a.scales") orelse mlx.mlx_array_new(),
                .a_b = getLayerWeightOpt(weights, name_buf, prefix, li, "linear_attn.in_proj_a.biases") orelse mlx.mlx_array_new(),
                .b_w = try getLayerWeight(weights, name_buf, prefix, li, "linear_attn.in_proj_b.weight"),
                .b_s = getLayerWeightOpt(weights, name_buf, prefix, li, "linear_attn.in_proj_b.scales") orelse mlx.mlx_array_new(),
                .b_b = getLayerWeightOpt(weights, name_buf, prefix, li, "linear_attn.in_proj_b.biases") orelse mlx.mlx_array_new(),
                .conv1d_w = try getLayerWeight(weights, name_buf, prefix, li, "linear_attn.conv1d.weight"),
                .A_log = try getLayerWeight(weights, name_buf, prefix, li, "linear_attn.A_log"),
                .dt_bias = try getLayerWeight(weights, name_buf, prefix, li, "linear_attn.dt_bias"),
                .norm_w = try getLayerWeight(weights, name_buf, prefix, li, "linear_attn.norm.weight"),
                .out_w = out.w,
                .out_s = out.s,
                .out_b = out.b,
            } };
            const la = &lw.attn.linear;
            try maybeTransposeForBf16(&la.qkv_w, la.qkv_s, &owned_bf16, allocator, s);
            try maybeTransposeForBf16(&la.z_w, la.z_s, &owned_bf16, allocator, s);
            try maybeTransposeForBf16(&la.a_w, la.a_s, &owned_bf16, allocator, s);
            try maybeTransposeForBf16(&la.b_w, la.b_s, &owned_bf16, allocator, s);
            try maybeTransposeForBf16(&la.out_w, la.out_s, &owned_bf16, allocator, s);
            // Stack `in_proj_a` + `in_proj_b` along the output axis when they share format and shape
            // (`[2*Hv, packed_K]` quantized or `[hidden, 2*Hv]` pre-transposed dense), cutting two tiny
            // projections per GDN layer into one.
            if (!config.kda_vector_gate and !@import("trunk_stq.zig").isStq(la.a_w) and !@import("trunk_stq.zig").isStq(la.b_w)) {
                const aw_sh = mlx.getShape(la.a_w);
                const bw_sh = mlx.getShape(la.b_w);
                const a_dt = mlx.mlx_array_dtype(la.a_w);
                const same_w = aw_sh.len == 2 and bw_sh.len == 2 and
                    aw_sh[0] == bw_sh[0] and aw_sh[1] == bw_sh[1] and
                    a_dt == mlx.mlx_array_dtype(la.b_w);
                const both_dense = la.a_s.ctx == null and la.b_s.ctx == null and la.a_b.ctx == null and la.b_b.ctx == null and
                    layer_weights.floatDtypeTable(a_dt);
                const both_quant = a_dt == .uint32 and la.a_s.ctx != null and la.b_s.ctx != null and
                    (la.a_b.ctx != null) == (la.b_b.ctx != null) and
                    mlx.getShape(la.a_s).len == 2 and mlx.getShape(la.a_s)[0] == aw_sh[0] and
                    std.mem.eql(c_int, mlx.getShape(la.a_s), mlx.getShape(la.b_s)) and
                    mlx.mlx_array_dtype(la.a_s) == mlx.mlx_array_dtype(la.b_s) and
                    (la.a_b.ctx == null or (mlx.getShape(la.a_b).len == 2 and mlx.getShape(la.a_b)[0] == aw_sh[0] and
                        std.mem.eql(c_int, mlx.getShape(la.a_b), mlx.getShape(la.b_b)) and
                        mlx.mlx_array_dtype(la.a_b) == mlx.mlx_array_dtype(la.b_b)));
                const out_dim_ok = same_w and (if (both_dense) aw_sh[1] else aw_sh[0]) == @as(c_int, @intCast(config.linear_num_value_heads));
                if (out_dim_ok and (both_dense or both_quant)) {
                    const qs_w = mlx.getShape(la.qkv_w);
                    const zs_w = mlx.getShape(la.z_w);
                    const qkvzab_ok = both_quant and la.a_b.ctx != null and la.qkvz_stack == null and
                        !@import("trunk_stq.zig").isStq(la.qkv_w) and !@import("trunk_stq.zig").isStq(la.z_w) and
                        mlx.mlx_array_dtype(la.qkv_w) == .uint32 and mlx.mlx_array_dtype(la.z_w) == .uint32 and
                        la.qkv_s.ctx != null and la.qkv_b.ctx != null and la.z_s.ctx != null and la.z_b.ctx != null and
                        qs_w.len == 2 and zs_w.len == 2 and qs_w[1] == zs_w[1] and qs_w[1] == aw_sh[1] and
                        mlx.getShape(la.qkv_s).len == 2 and mlx.getShape(la.z_s).len == 2 and
                        mlx.getShape(la.qkv_s)[0] == qs_w[0] and mlx.getShape(la.z_s)[0] == zs_w[0] and
                        mlx.getShape(la.qkv_s)[1] == mlx.getShape(la.z_s)[1] and mlx.getShape(la.qkv_s)[1] == mlx.getShape(la.a_s)[1] and
                        layer_weights.floatDtypeTable(mlx.mlx_array_dtype(la.qkv_s)) and
                        mlx.mlx_array_dtype(la.qkv_s) == mlx.mlx_array_dtype(la.z_s) and mlx.mlx_array_dtype(la.qkv_s) == mlx.mlx_array_dtype(la.a_s) and
                        mlx.getShape(la.qkv_b).len == 2 and mlx.getShape(la.z_b).len == 2 and
                        mlx.getShape(la.qkv_b)[0] == qs_w[0] and mlx.getShape(la.z_b)[0] == zs_w[0] and
                        mlx.getShape(la.qkv_b)[1] == mlx.getShape(la.z_b)[1] and mlx.getShape(la.qkv_b)[1] == mlx.getShape(la.a_b)[1] and
                        mlx.mlx_array_dtype(la.qkv_b) == mlx.mlx_array_dtype(la.z_b) and mlx.mlx_array_dtype(la.qkv_b) == mlx.mlx_array_dtype(la.a_b);
                    if (qkvzab_ok) {
                        // Stack affine `[qkv; z; a; b]` directly along axis 0 into one QMV bank for S=1 decode
                        // (no orphaned intermediate 2-way `ab` arrays left in `owned_bf16`), replacing the separate
                        // handles with zero-copy row slices and dropping the original weight keys.
                        const cat4 = struct {
                            fn run(a: mlx.mlx_array, b: mlx.mlx_array, c: mlx.mlx_array, d: mlx.mlx_array, owned: *std.ArrayList(mlx.mlx_array), alloc: std.mem.Allocator, st: mlx.mlx_stream) !mlx.mlx_array {
                                var out_arr = mlx.mlx_array_new();
                                errdefer _ = mlx.mlx_array_free(out_arr);
                                const arrs = [_]mlx.mlx_array{ a, b, c, d };
                                const vec = mlx.mlx_vector_array_new_data(&arrs, 4);
                                defer _ = mlx.mlx_vector_array_free(vec);
                                try mlx.check(mlx.mlx_concatenate_axis(&out_arr, vec, 0, st));
                                try owned.append(alloc, out_arr);
                                return out_arr;
                            }
                        }.run;
                        const slice0 = struct {
                            fn run(src: mlx.mlx_array, r0: c_int, r1: c_int, owned: *std.ArrayList(mlx.mlx_array), alloc: std.mem.Allocator, st: mlx.mlx_stream) !mlx.mlx_array {
                                var out_arr = mlx.mlx_array_new();
                                errdefer _ = mlx.mlx_array_free(out_arr);
                                const sh = mlx.getShape(src);
                                try mlx.check(mlx.mlx_slice(&out_arr, src, &.{ r0, 0 }, 2, &.{ r1, sh[1] }, 2, &.{ 1, 1 }, 2, st));
                                try owned.append(alloc, out_arr);
                                return out_arr;
                            }
                        }.run;
                        const r_qkv = qs_w[0];
                        const r_z = zs_w[0];
                        const r_a = aw_sh[0];
                        const r_ab = r_a + bw_sh[0];
                        la.qkvzab_w = try cat4(la.qkv_w, la.z_w, la.a_w, la.b_w, &owned_bf16, allocator, s);
                        la.qkvzab_s = try cat4(la.qkv_s, la.z_s, la.a_s, la.b_s, &owned_bf16, allocator, s);
                        la.qkvzab_b = try cat4(la.qkv_b, la.z_b, la.a_b, la.b_b, &owned_bf16, allocator, s);
                        la.qkv_rows = r_qkv;
                        la.z_rows = r_z;
                        la.ab_rows = r_ab;
                        la.qkv_w = try slice0(la.qkvzab_w, 0, r_qkv, &owned_bf16, allocator, s);
                        la.qkv_s = try slice0(la.qkvzab_s, 0, r_qkv, &owned_bf16, allocator, s);
                        la.qkv_b = try slice0(la.qkvzab_b, 0, r_qkv, &owned_bf16, allocator, s);
                        la.z_w = try slice0(la.qkvzab_w, r_qkv, r_qkv + r_z, &owned_bf16, allocator, s);
                        la.z_s = try slice0(la.qkvzab_s, r_qkv, r_qkv + r_z, &owned_bf16, allocator, s);
                        la.z_b = try slice0(la.qkvzab_b, r_qkv, r_qkv + r_z, &owned_bf16, allocator, s);
                        la.ab_w = try slice0(la.qkvzab_w, r_qkv + r_z, r_qkv + r_z + r_ab, &owned_bf16, allocator, s);
                        la.ab_s = try slice0(la.qkvzab_s, r_qkv + r_z, r_qkv + r_z + r_ab, &owned_bf16, allocator, s);
                        la.ab_b = try slice0(la.qkvzab_b, r_qkv + r_z, r_qkv + r_z + r_ab, &owned_bf16, allocator, s);
                        la.a_w = try slice0(la.qkvzab_w, r_qkv + r_z, r_qkv + r_z + r_a, &owned_bf16, allocator, s);
                        la.a_s = try slice0(la.qkvzab_s, r_qkv + r_z, r_qkv + r_z + r_a, &owned_bf16, allocator, s);
                        la.a_b = try slice0(la.qkvzab_b, r_qkv + r_z, r_qkv + r_z + r_a, &owned_bf16, allocator, s);
                        la.b_w = try slice0(la.qkvzab_w, r_qkv + r_z + r_a, r_qkv + r_z + r_ab, &owned_bf16, allocator, s);
                        la.b_s = try slice0(la.qkvzab_s, r_qkv + r_z + r_a, r_qkv + r_z + r_ab, &owned_bf16, allocator, s);
                        la.b_b = try slice0(la.qkvzab_b, r_qkv + r_z + r_a, r_qkv + r_z + r_ab, &owned_bf16, allocator, s);
                        inline for (.{ "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b" }) |proj_name| {
                            inline for (.{ "weight", "scales", "biases" }) |suf| {
                                weights.drop(std.fmt.bufPrint(name_buf, "{s}.layers.{d}.linear_attn.{s}.{s}", .{ prefix, li, proj_name, suf }) catch unreachable);
                            }
                        }
                    } else {
                        const concatOwned = struct {
                            fn run(a: mlx.mlx_array, b: mlx.mlx_array, ax: c_int, owned: *std.ArrayList(mlx.mlx_array), alloc: std.mem.Allocator, st: mlx.mlx_stream) !mlx.mlx_array {
                                var cat = mlx.mlx_array_new();
                                errdefer _ = mlx.mlx_array_free(cat);
                                const pair = [_]mlx.mlx_array{ a, b };
                                const vec = mlx.mlx_vector_array_new_data(&pair, 2);
                                defer _ = mlx.mlx_vector_array_free(vec);
                                try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, ax, st));
                                try owned.append(alloc, cat);
                                return cat;
                            }
                        }.run;
                        const axis: c_int = if (both_dense) 1 else 0;
                        la.ab_w = try concatOwned(la.a_w, la.b_w, axis, &owned_bf16, allocator, s);
                        if (both_quant) {
                            la.ab_s = try concatOwned(la.a_s, la.b_s, 0, &owned_bf16, allocator, s);
                            if (la.a_b.ctx != null) {
                                la.ab_b = try concatOwned(la.a_b, la.b_b, 0, &owned_bf16, allocator, s);
                            }
                        }
                    }
                }
            }
        } else if (qkv_split_rows) {
            // MiMo V2 supports both converter-split projections and the HF
            // native fused QKV tensor. The latter is split by explicit row
            // counts because K and V use different per-head widths.
            const q_rows: u32 = config.layerNumHeads(li) * config.layerHeadDim(li);
            const k_rows: u32 = config.layerKVHeads(li) * config.layerHeadDim(li);
            const v_rows: u32 = config.layerKVHeads(li) * config.layerVHeadDim(li);
            var q_w: mlx.mlx_array = undefined;
            var q_s: mlx.mlx_array = undefined;
            var q_b: mlx.mlx_array = undefined;
            var k_w: mlx.mlx_array = undefined;
            var k_s: mlx.mlx_array = undefined;
            var k_b: mlx.mlx_array = undefined;
            var v_w: mlx.mlx_array = undefined;
            var v_s: mlx.mlx_array = undefined;
            var v_b: mlx.mlx_array = undefined;
            const fused_opt = getLayerWeightOpt(weights, name_buf, prefix, li, "self_attn.qkv_proj.weight");
            if (fused_opt != null and mlx.mlx_array_dtype(fused_opt.?) == .uint8) {
                // FP8 source QKV: rank-local rows the forward splits (`mimoAttnWith`).
                q_w = fused_opt.?;
                q_s = getLayerWeightOpt(weights, name_buf, prefix, li, "self_attn.qkv_proj.scales") orelse return error.MissingWeight;
                q_b = mlx.mlx_array_new();
                k_w = mlx.mlx_array_new();
                k_s = mlx.mlx_array_new();
                k_b = mlx.mlx_array_new();
                v_w = mlx.mlx_array_new();
                v_s = mlx.mlx_array_new();
                v_b = mlx.mlx_array_new();
            } else if (fused_opt) |fused_w| {
                const fused_s = getLayerWeightOpt(weights, name_buf, prefix, li, "self_attn.qkv_proj.scales") orelse mlx.mlx_array_new();
                const fused_b = getLayerWeightOpt(weights, name_buf, prefix, li, "self_attn.qkv_proj.biases") orelse mlx.mlx_array_new();
                const own_fused_s = fused_s.ctx == null;
                const own_fused_b = fused_b.ctx == null;
                defer {
                    if (own_fused_s) _ = mlx.mlx_array_free(fused_s);
                    if (own_fused_b) _ = mlx.mlx_array_free(fused_b);
                }
                const fused_transpose = fused_s.ctx == null;
                const parts_w = try splitFusedQkvAsymRows(fused_w, q_rows, k_rows, v_rows, fused_transpose, &owned_bf16, allocator, s);
                const parts_s = try splitFusedQkvAsymRows(fused_s, q_rows, k_rows, v_rows, false, &owned_bf16, allocator, s);
                const parts_b = try splitFusedQkvAsymRows(fused_b, q_rows, k_rows, v_rows, false, &owned_bf16, allocator, s);
                // Drop the consumed fused QKV keys immediately; `parts_*` keep refcounted handles alive
                // through `Trunk.initTrunk`'s batched `mlx_eval` without stalling per layer.
                weights.drop(std.fmt.bufPrint(name_buf, "{s}.layers.{d}.self_attn.qkv_proj.weight", .{ prefix, li }) catch unreachable);
                if (!own_fused_s) weights.drop(std.fmt.bufPrint(name_buf, "{s}.layers.{d}.self_attn.qkv_proj.scales", .{ prefix, li }) catch unreachable);
                if (!own_fused_b) weights.drop(std.fmt.bufPrint(name_buf, "{s}.layers.{d}.self_attn.qkv_proj.biases", .{ prefix, li }) catch unreachable);
                q_w = parts_w[0];
                k_w = parts_w[1];
                v_w = parts_w[2];
                q_s = parts_s[0];
                k_s = parts_s[1];
                v_s = parts_s[2];
                q_b = parts_b[0];
                k_b = parts_b[1];
                v_b = parts_b[2];
            } else {
                q_w = try getLayerWeight(weights, name_buf, prefix, li, "self_attn.q_proj.weight");
                q_s = getLayerWeightOpt(weights, name_buf, prefix, li, "self_attn.q_proj.scales") orelse mlx.mlx_array_new();
                q_b = getLayerWeightOpt(weights, name_buf, prefix, li, "self_attn.q_proj.biases") orelse mlx.mlx_array_new();
                k_w = try getLayerWeight(weights, name_buf, prefix, li, "self_attn.k_proj.weight");
                k_s = getLayerWeightOpt(weights, name_buf, prefix, li, "self_attn.k_proj.scales") orelse mlx.mlx_array_new();
                k_b = getLayerWeightOpt(weights, name_buf, prefix, li, "self_attn.k_proj.biases") orelse mlx.mlx_array_new();
                v_w = try getLayerWeight(weights, name_buf, prefix, li, "self_attn.v_proj.weight");
                v_s = getLayerWeightOpt(weights, name_buf, prefix, li, "self_attn.v_proj.scales") orelse mlx.mlx_array_new();
                v_b = getLayerWeightOpt(weights, name_buf, prefix, li, "self_attn.v_proj.biases") orelse mlx.mlx_array_new();
                try maybeTransposeForBf16(&q_w, q_s, &owned_bf16, allocator, s);
                try maybeTransposeForBf16(&k_w, k_s, &owned_bf16, allocator, s);
                try maybeTransposeForBf16(&v_w, v_s, &owned_bf16, allocator, s);
            }
            lw.attn = .{ .full = .{
                .q_w = q_w,
                .q_s = q_s,
                .q_b = q_b,
                .k_w = k_w,
                .k_s = k_s,
                .k_b = k_b,
                .v_w = v_w,
                .v_s = v_s,
                .v_b = v_b,
                .o_w = try getLayerWeight(weights, name_buf, prefix, li, "self_attn.o_proj.weight"),
                .o_s = getLayerWeightOpt(weights, name_buf, prefix, li, "self_attn.o_proj.scales") orelse mlx.mlx_array_new(),
                .o_b = getLayerWeightOpt(weights, name_buf, prefix, li, "self_attn.o_proj.biases") orelse mlx.mlx_array_new(),
                .q_norm = mlx.mlx_array_new(),
                .k_norm = mlx.mlx_array_new(),
                .sinks = if (config.layerHasAttnSinks(li))
                    try getLayerWeight(weights, name_buf, prefix, li, "self_attn.attention_sink_bias")
                else
                    mlx.mlx_array_new(),
            } };
            try maybeTransposeForBf16(&lw.attn.full.o_w, lw.attn.full.o_s, &owned_bf16, allocator, s);
        } else {
            var q = try layerProj(weights, name_buf, &config, li, "self_attn.q_proj", .by_config, &owned_bf16, allocator, s);
            var k = try layerProj(weights, name_buf, &config, li, "self_attn.k_proj", .by_config, &owned_bf16, allocator, s);
            var v = try layerProj(weights, name_buf, &config, li, "self_attn.v_proj", .by_config, &owned_bf16, allocator, s);
            const o = try layerProj(weights, name_buf, &config, li, "self_attn.o_proj", .by_config, &owned_bf16, allocator, s);
            const qkv_stack = try stackProjs(weights, &config, li, &.{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj" }, &.{ &q, &k, &v }, &owned_bf16, allocator, s);
            lw.attn = .{
                .full = .{
                    .qkv_stack = qkv_stack,
                    .q_w = q.w,
                    .q_s = q.s,
                    .q_b = q.b,
                    .k_w = k.w,
                    .k_s = k.s,
                    .k_b = k.b,
                    .v_w = v.w,
                    .v_s = v.s,
                    .v_b = v.b,
                    .o_w = o.w,
                    .o_s = o.s,
                    .o_b = o.b,
                    .q_norm = try getLayerWeight(weights, name_buf, prefix, li, "self_attn.q_norm.weight"),
                    .k_norm = try getLayerWeight(weights, name_buf, prefix, li, "self_attn.k_norm.weight"),
                },
            };
            {
                // Dense bf16 (null-ctx scales): pre-transpose [out,in]→[in,out] so
                // qmatmulBits dispatches to a plain matmul. No-op on quantized weights.
                const fa = &lw.attn.full;
                try maybeTransposeForBf16(&fa.q_w, fa.q_s, &owned_bf16, allocator, s);
                try maybeTransposeForBf16(&fa.k_w, fa.k_s, &owned_bf16, allocator, s);
                try maybeTransposeForBf16(&fa.o_w, fa.o_s, &owned_bf16, allocator, s);
                try maybeTransposeForBf16(&fa.v_w, fa.v_s, &owned_bf16, allocator, s);
                if (hyper_connected and config.indexer_n_heads > 0) {
                    const idx = try layerProj(weights, name_buf, &config, li, "self_attn.indexer.index_qk_proj", .optional, &owned_bf16, allocator, s);
                    fa.idx_qk_w = idx.w;
                    fa.idx_qk_s = idx.s;
                    fa.idx_qk_b = idx.b;
                    fa.idx_q_norm = try getLayerWeight(weights, name_buf, prefix, li, "self_attn.indexer.q_layernorm.weight");
                    fa.idx_k_norm = try getLayerWeight(weights, name_buf, prefix, li, "self_attn.indexer.k_layernorm.weight");
                    try maybeTransposeForBf16(&fa.idx_qk_w, fa.idx_qk_s, &owned_bf16, allocator, s);
                }
                // Stack affine `[q; k; v; idx_qk?]` along axis 0 into one QMV bank for S=1 decode.
                if (fa.qkv_stack == null and !@import("trunk_stq.zig").isStq(fa.q_w) and !@import("trunk_stq.zig").isStq(fa.k_w) and !@import("trunk_stq.zig").isStq(fa.v_w)) {
                    const has_idx = fa.idx_qk_w.ctx != null and !@import("trunk_stq.zig").isStq(fa.idx_qk_w);
                    const qsw = mlx.getShape(fa.q_w);
                    const ksw = mlx.getShape(fa.k_w);
                    const vsw = mlx.getShape(fa.v_w);
                    const base_ok = mlx.mlx_array_dtype(fa.q_w) == .uint32 and mlx.mlx_array_dtype(fa.k_w) == .uint32 and mlx.mlx_array_dtype(fa.v_w) == .uint32 and
                        fa.q_s.ctx != null and fa.q_b.ctx != null and fa.k_s.ctx != null and fa.k_b.ctx != null and fa.v_s.ctx != null and fa.v_b.ctx != null and
                        qsw.len == 2 and ksw.len == 2 and vsw.len == 2 and qsw[1] == ksw[1] and qsw[1] == vsw[1] and
                        mlx.getShape(fa.q_s).len == 2 and mlx.getShape(fa.k_s).len == 2 and mlx.getShape(fa.v_s).len == 2 and
                        mlx.getShape(fa.q_s)[0] == qsw[0] and mlx.getShape(fa.k_s)[0] == ksw[0] and mlx.getShape(fa.v_s)[0] == vsw[0] and
                        mlx.getShape(fa.q_s)[1] == mlx.getShape(fa.k_s)[1] and mlx.getShape(fa.q_s)[1] == mlx.getShape(fa.v_s)[1] and
                        layer_weights.floatDtypeTable(mlx.mlx_array_dtype(fa.q_s)) and
                        mlx.mlx_array_dtype(fa.q_s) == mlx.mlx_array_dtype(fa.k_s) and mlx.mlx_array_dtype(fa.q_s) == mlx.mlx_array_dtype(fa.v_s) and
                        mlx.getShape(fa.q_b).len == 2 and mlx.getShape(fa.k_b).len == 2 and mlx.getShape(fa.v_b).len == 2 and
                        mlx.getShape(fa.q_b)[0] == qsw[0] and mlx.getShape(fa.k_b)[0] == ksw[0] and mlx.getShape(fa.v_b)[0] == vsw[0] and
                        mlx.getShape(fa.q_b)[1] == mlx.getShape(fa.k_b)[1] and mlx.getShape(fa.q_b)[1] == mlx.getShape(fa.v_b)[1] and
                        mlx.mlx_array_dtype(fa.q_b) == mlx.mlx_array_dtype(fa.k_b) and mlx.mlx_array_dtype(fa.q_b) == mlx.mlx_array_dtype(fa.v_b);
                    const idx_ok = !has_idx or (mlx.mlx_array_dtype(fa.idx_qk_w) == .uint32 and
                        fa.idx_qk_s.ctx != null and fa.idx_qk_b.ctx != null and
                        mlx.getShape(fa.idx_qk_w).len == 2 and mlx.getShape(fa.idx_qk_w)[1] == qsw[1] and
                        mlx.getShape(fa.idx_qk_s).len == 2 and mlx.getShape(fa.idx_qk_s)[0] == mlx.getShape(fa.idx_qk_w)[0] and mlx.getShape(fa.idx_qk_s)[1] == mlx.getShape(fa.q_s)[1] and
                        mlx.mlx_array_dtype(fa.idx_qk_s) == mlx.mlx_array_dtype(fa.q_s) and
                        mlx.getShape(fa.idx_qk_b).len == 2 and mlx.getShape(fa.idx_qk_b)[0] == mlx.getShape(fa.idx_qk_w)[0] and mlx.getShape(fa.idx_qk_b)[1] == mlx.getShape(fa.q_b)[1] and
                        mlx.mlx_array_dtype(fa.idx_qk_b) == mlx.mlx_array_dtype(fa.q_b));
                    if (base_ok and idx_ok) {
                        const catN = struct {
                            fn run(arrs: []const mlx.mlx_array, owned: *std.ArrayList(mlx.mlx_array), alloc: std.mem.Allocator, st: mlx.mlx_stream) !mlx.mlx_array {
                                var out_arr = mlx.mlx_array_new();
                                errdefer _ = mlx.mlx_array_free(out_arr);
                                const vec = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
                                defer _ = mlx.mlx_vector_array_free(vec);
                                try mlx.check(mlx.mlx_concatenate_axis(&out_arr, vec, 0, st));
                                try owned.append(alloc, out_arr);
                                return out_arr;
                            }
                        }.run;
                        const slice0 = struct {
                            fn run(src: mlx.mlx_array, r0: c_int, r1: c_int, owned: *std.ArrayList(mlx.mlx_array), alloc: std.mem.Allocator, st: mlx.mlx_stream) !mlx.mlx_array {
                                var out_arr = mlx.mlx_array_new();
                                errdefer _ = mlx.mlx_array_free(out_arr);
                                const sh = mlx.getShape(src);
                                try mlx.check(mlx.mlx_slice(&out_arr, src, &.{ r0, 0 }, 2, &.{ r1, sh[1] }, 2, &.{ 1, 1 }, 2, st));
                                try owned.append(alloc, out_arr);
                                return out_arr;
                            }
                        }.run;
                        const rq = qsw[0];
                        const rk = ksw[0];
                        const rv = vsw[0];
                        const ridx: c_int = if (has_idx) mlx.getShape(fa.idx_qk_w)[0] else 0;
                        const w_parts: []const mlx.mlx_array = if (has_idx) &.{ fa.q_w, fa.k_w, fa.v_w, fa.idx_qk_w } else &.{ fa.q_w, fa.k_w, fa.v_w };
                        const s_parts: []const mlx.mlx_array = if (has_idx) &.{ fa.q_s, fa.k_s, fa.v_s, fa.idx_qk_s } else &.{ fa.q_s, fa.k_s, fa.v_s };
                        const b_parts: []const mlx.mlx_array = if (has_idx) &.{ fa.q_b, fa.k_b, fa.v_b, fa.idx_qk_b } else &.{ fa.q_b, fa.k_b, fa.v_b };
                        fa.qkv_idx_w = try catN(w_parts, &owned_bf16, allocator, s);
                        fa.qkv_idx_s = try catN(s_parts, &owned_bf16, allocator, s);
                        fa.qkv_idx_b = try catN(b_parts, &owned_bf16, allocator, s);
                        fa.q_rows = rq;
                        fa.k_rows = rk;
                        fa.v_rows = rv;
                        fa.idx_qk_rows = ridx;
                        fa.q_w = try slice0(fa.qkv_idx_w, 0, rq, &owned_bf16, allocator, s);
                        fa.q_s = try slice0(fa.qkv_idx_s, 0, rq, &owned_bf16, allocator, s);
                        fa.q_b = try slice0(fa.qkv_idx_b, 0, rq, &owned_bf16, allocator, s);
                        fa.k_w = try slice0(fa.qkv_idx_w, rq, rq + rk, &owned_bf16, allocator, s);
                        fa.k_s = try slice0(fa.qkv_idx_s, rq, rq + rk, &owned_bf16, allocator, s);
                        fa.k_b = try slice0(fa.qkv_idx_b, rq, rq + rk, &owned_bf16, allocator, s);
                        fa.v_w = try slice0(fa.qkv_idx_w, rq + rk, rq + rk + rv, &owned_bf16, allocator, s);
                        fa.v_s = try slice0(fa.qkv_idx_s, rq + rk, rq + rk + rv, &owned_bf16, allocator, s);
                        fa.v_b = try slice0(fa.qkv_idx_b, rq + rk, rq + rk + rv, &owned_bf16, allocator, s);
                        if (has_idx) {
                            fa.idx_qk_w = try slice0(fa.qkv_idx_w, rq + rk + rv, rq + rk + rv + ridx, &owned_bf16, allocator, s);
                            fa.idx_qk_s = try slice0(fa.qkv_idx_s, rq + rk + rv, rq + rk + rv + ridx, &owned_bf16, allocator, s);
                            fa.idx_qk_b = try slice0(fa.qkv_idx_b, rq + rk + rv, rq + rk + rv + ridx, &owned_bf16, allocator, s);
                        }
                        inline for (.{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj" }) |proj_name| {
                            inline for (.{ "weight", "scales", "biases" }) |suf| {
                                weights.drop(std.fmt.bufPrint(name_buf, "{s}.layers.{d}.{s}.{s}", .{ prefix, li, proj_name, suf }) catch unreachable);
                            }
                        }
                        if (has_idx) {
                            inline for (.{ "weight", "scales", "biases" }) |suf| {
                                weights.drop(std.fmt.bufPrint(name_buf, "{s}.layers.{d}.self_attn.indexer.index_qk_proj.{s}", .{ prefix, li, suf }) catch unreachable);
                            }
                        }
                    }
                }
            }
        }

        const layer_is_moe = config.isMoe() and li >= config.first_k_dense_replace;

        if (layer_is_moe and bias_routed_moe) {
            // MiMo V2: sigmoid/noaux_tc routing with a selection-only
            // correction bias, no shared expert, and biasless mxfp4 banks.
            const stream_bank = shouldStreamExpertBank(&config, prefix);
            const exl3 = config.expert_layout == .exl3_k4;
            var switch_bank: SwitchMlpBank = if (stream_bank) .{
                .gate_w = mlx.mlx_array_new(),
                .gate_s = mlx.mlx_array_new(),
                .gate_b = mlx.mlx_array_new(),
                .up_w = mlx.mlx_array_new(),
                .up_s = mlx.mlx_array_new(),
                .up_b = mlx.mlx_array_new(),
                .down_w = mlx.mlx_array_new(),
                .down_s = mlx.mlx_array_new(),
                .down_b = mlx.mlx_array_new(),
            } else try layer_weights.loadSwitchMlpBankIndexed(weights, name_buf, prefix, li, exl3, &config, s, if (exl3_idx) |*idx| idx else null);
            if (switch_bank.ragged) |*rb| {
                errdefer rb.deinit();
                try rb.handOff(allocator, &owned_bf16);
            }
            var router_w = try getLayerWeight(weights, name_buf, prefix, li, "mlp.gate.weight");
            const router_s = getLayerWeightOpt(weights, name_buf, prefix, li, "mlp.gate.scales") orelse mlx.mlx_array_new();
            const router_b = getLayerWeightOpt(weights, name_buf, prefix, li, "mlp.gate.biases") orelse mlx.mlx_array_new();
            // Routing is f32 (`arch_moe.routerLogits`): widen once here rather than per forward,
            // transposing locally so we neither pin a dead pre-widen transpose in `owned_bf16`
            // nor retain the consumed bf16 source in `weights`.
            if (arch_moe.widensRouter(&config) and router_s.ctx == null and mlx.mlx_array_dtype(router_w) != .float32) {
                const w_t = try mlx_util.transposeBf16Weight(router_w, s);
                defer _ = mlx.mlx_array_free(w_t);
                var w32 = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(w32);
                try mlx.check(mlx.mlx_astype(&w32, w_t, .float32, s));
                try owned_bf16.append(allocator, w32);
                weights.drop(std.fmt.bufPrint(name_buf, "{s}.layers.{d}.mlp.gate.weight", .{ prefix, li }) catch unreachable);
                router_w = w32;
            } else {
                try maybeTransposeForBf16(&router_w, router_s, &owned_bf16, allocator, s);
            }
            lw.mlp = .{ .moe = .{
                .router = try Linear.bind(&config, router_w, router_s, router_b),
                .exl3_ragged = switch_bank.ragged,
                .exl3_decode = if (exl3) config.expertDecode() else null,
                .switch_gate_w = switch_bank.gate_w,
                .switch_gate_s = switch_bank.gate_s,
                .switch_gate_b = switch_bank.gate_b,
                .switch_up_w = switch_bank.up_w,
                .switch_up_s = switch_bank.up_s,
                .switch_up_b = switch_bank.up_b,
                .switch_down_w = switch_bank.down_w,
                .switch_down_s = switch_bank.down_s,
                .switch_down_b = switch_bank.down_b,
                .shared_gate_w = mlx.mlx_array_new(),
                .shared_gate_s = mlx.mlx_array_new(),
                .shared_gate_b = mlx.mlx_array_new(),
                .shared_up_w = mlx.mlx_array_new(),
                .shared_up_s = mlx.mlx_array_new(),
                .shared_up_b = mlx.mlx_array_new(),
                .shared_down_w = mlx.mlx_array_new(),
                .shared_down_s = mlx.mlx_array_new(),
                .shared_down_b = mlx.mlx_array_new(),
                .expert_bias = try getLayerWeight(weights, name_buf, prefix, li, "mlp.gate.e_score_correction_bias"),
                .route_norm = config.moe_route_norm,
                .route_scale = config.router_scaling_factor,
            } };
            {
                const mw = &lw.mlp.moe;
                if (!exl3) {
                    try maybeTransposeForBf16(&mw.switch_gate_w, mw.switch_gate_s, &owned_bf16, allocator, s);
                    try maybeTransposeForBf16(&mw.switch_up_w, mw.switch_up_s, &owned_bf16, allocator, s);
                    try maybeTransposeForBf16(&mw.switch_down_w, mw.switch_down_s, &owned_bf16, allocator, s);
                }
            }
        } else if (layer_is_moe) {
            // Each `*_s`/`*_b` is loaded optionally — a plain-bf16 router
            // (`mlp.gate`) and shared-expert gate (`mlp.shared_expert_gate`) carry
            // no scales/biases. The shared-expert WEIGHTS themselves are also
            // optional: when absent they bind to empty handles and
            // `shared_expert_gate` stays `.absent`, which makes moeMLP early-return
            // the routed-expert sum without ever reading them — so no MISSING
            // WEIGHT crash. The
            // `maybeTransposeForBf16` calls below pre-transpose bf16 weights from
            // `[out, in]` → `[in, out]` so `qmatmulBits` can dispatch to plain
            // `mlx_matmul`; they no-op on already-quantized AND on empty handles.
            const stream_bank = shouldStreamExpertBank(&config, prefix);
            const exl3 = config.expert_layout == .exl3_k4;
            var switch_bank: SwitchMlpBank = if (stream_bank) .{
                .gate_w = mlx.mlx_array_new(),
                .gate_s = mlx.mlx_array_new(),
                .gate_b = mlx.mlx_array_new(),
                .up_w = mlx.mlx_array_new(),
                .up_s = mlx.mlx_array_new(),
                .up_b = mlx.mlx_array_new(),
                .down_w = mlx.mlx_array_new(),
                .down_s = mlx.mlx_array_new(),
                .down_b = mlx.mlx_array_new(),
            } else try layer_weights.loadSwitchMlpBankIndexed(weights, name_buf, prefix, li, exl3, &config, s, if (exl3_idx) |*idx| idx else null);
            if (switch_bank.ragged) |*rb| {
                errdefer rb.deinit();
                try rb.handOff(allocator, &owned_bf16);
            }
            var sh_gate = try layerProj(weights, name_buf, &config, li, "mlp.shared_expert.gate_proj", .absent_ok, &owned_bf16, allocator, s);
            var sh_up = try layerProj(weights, name_buf, &config, li, "mlp.shared_expert.up_proj", .absent_ok, &owned_bf16, allocator, s);
            const sh_down = try layerProj(weights, name_buf, &config, li, "mlp.shared_expert.down_proj", .absent_ok, &owned_bf16, allocator, s);
            const sh_stack = try stackProjs(weights, &config, li, &.{ "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj" }, &.{ &sh_gate, &sh_up }, &owned_bf16, allocator, s);
            var router_w = try getLayerWeight(weights, name_buf, prefix, li, "mlp.gate.weight");
            const router_s = getLayerWeightOpt(weights, name_buf, prefix, li, "mlp.gate.scales") orelse mlx.mlx_array_new();
            const router_b = getLayerWeightOpt(weights, name_buf, prefix, li, "mlp.gate.biases") orelse mlx.mlx_array_new();
            try maybeTransposeForBf16(&router_w, router_s, &owned_bf16, allocator, s);
            var seg_w = getLayerWeightOpt(weights, name_buf, prefix, li, "mlp.shared_expert_gate.weight");
            const seg_s = getLayerWeightOpt(weights, name_buf, prefix, li, "mlp.shared_expert_gate.scales") orelse mlx.mlx_array_new();
            const seg_b = getLayerWeightOpt(weights, name_buf, prefix, li, "mlp.shared_expert_gate.biases") orelse mlx.mlx_array_new();
            var shared_gate_vec = mlx.mlx_array{ .ctx = null };
            if (seg_w) |*seg_w_ptr| {
                try maybeTransposeForBf16(seg_w_ptr, seg_s, &owned_bf16, allocator, s);
                if (seg_s.ctx == null and mlx.mlx_array_size(seg_w_ptr.*) == config.hidden_size) {
                    var flat = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(flat);
                    try mlx.check(mlx.mlx_reshape(&flat, seg_w_ptr.*, &[_]c_int{@intCast(config.hidden_size)}, 1, s));
                    var vec = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(vec);
                    try mlx.check(mlx.mlx_contiguous(&vec, flat, false, s));
                    try owned_bf16.append(allocator, vec);
                    shared_gate_vec = vec;
                }
            }
            lw.mlp = .{ .moe = .{
                .shared_gate_up_stack = sh_stack,
                .router = try Linear.bind(&config, router_w, router_s, router_b),
                .exl3_ragged = switch_bank.ragged,
                .exl3_decode = if (exl3) config.expertDecode() else null,
                .switch_gate_w = switch_bank.gate_w,
                .switch_gate_s = switch_bank.gate_s,
                .switch_gate_b = switch_bank.gate_b,
                .switch_up_w = switch_bank.up_w,
                .switch_up_s = switch_bank.up_s,
                .switch_up_b = switch_bank.up_b,
                .switch_down_w = switch_bank.down_w,
                .switch_down_s = switch_bank.down_s,
                .switch_down_b = switch_bank.down_b,
                .shared_gate_w = sh_gate.w,
                .shared_gate_s = sh_gate.s,
                .shared_gate_b = sh_gate.b,
                .shared_up_w = sh_up.w,
                .shared_up_s = sh_up.s,
                .shared_up_b = sh_up.b,
                .shared_down_w = sh_down.w,
                .shared_down_s = sh_down.s,
                .shared_down_b = sh_down.b,
                .shared_expert_gate = if (seg_w) |w| try Linear.bind(&config, w, seg_s, seg_b) else .absent,
                .shared_gate_vec = shared_gate_vec,
            } };
            {
                const mw = &lw.mlp.moe;
                if (!exl3) {
                    try maybeTransposeForBf16(&mw.switch_gate_w, mw.switch_gate_s, &owned_bf16, allocator, s);
                    try maybeTransposeForBf16(&mw.switch_up_w, mw.switch_up_s, &owned_bf16, allocator, s);
                    try maybeTransposeForBf16(&mw.switch_down_w, mw.switch_down_s, &owned_bf16, allocator, s);
                }
                try maybeTransposeForBf16(&mw.shared_gate_w, mw.shared_gate_s, &owned_bf16, allocator, s);
                try maybeTransposeForBf16(&mw.shared_up_w, mw.shared_up_s, &owned_bf16, allocator, s);
                try maybeTransposeForBf16(&mw.shared_down_w, mw.shared_down_s, &owned_bf16, allocator, s);
            }
        } else {
            var gate = try layerProj(weights, name_buf, &config, li, "mlp.gate_proj", .optional, &owned_bf16, allocator, s);
            var up = try layerProj(weights, name_buf, &config, li, "mlp.up_proj", .optional, &owned_bf16, allocator, s);
            var down = try layerProj(weights, name_buf, &config, li, "mlp.down_proj", .optional, &owned_bf16, allocator, s);
            const gate_up_stack = try stackProjs(weights, &config, li, &.{ "mlp.gate_proj", "mlp.up_proj" }, &.{ &gate, &up }, &owned_bf16, allocator, s);
            try maybeTransposeForBf16(&gate.w, gate.s, &owned_bf16, allocator, s);
            try maybeTransposeForBf16(&up.w, up.s, &owned_bf16, allocator, s);
            try maybeTransposeForBf16(&down.w, down.s, &owned_bf16, allocator, s);
            lw.mlp = .{ .dense = .{
                .gate_up_stack = gate_up_stack,
                .gate = try Linear.bind(&config, gate.w, gate.s, gate.b),
                .up = try Linear.bind(&config, up.w, up.s, up.b),
                .down = try Linear.bind(&config, down.w, down.s, down.b),
            } };
        }

        try layer_weights.bindLayer(lw, &config, s);

        ssm_entries[i] = .{
            .conv_state = mlx.mlx_array_new(),
            .ssm_state = mlx.mlx_array_new(),
            .initialized = false,
        };
    }

    if (hyper_connected) {
        const has_ple = try allocator.alloc(bool, moe_layers.len);
        defer allocator.free(has_ple);
        for (moe_layers, 0..) |*lw, i| has_ple[i] = lw.ple != null;
        try arch_load.checkPlePlacement(&config, has_ple);
    }

    return .{
        .moe_layers = moe_layers,
        .ssm_entries = ssm_entries,
        .owned_bf16 = try owned_bf16.toOwnedSlice(allocator),
    };
}
/// Whether decode should try the in-place gather-qmv kernels at all.
///
/// The gate is "would the FUSED gate+up+SwiGLU kernel engage", because that is
/// what changed the answer. SPLIT gatherQmv loses to stock `gather_qmm` (a
/// 40-layer MoE, GPU eval 12.73 vs 12.47 ms) and lost on a 26B-A4B too, which is why
/// no arch opted in. Fusing the two projections and the activation into one
/// simdgroup flips it: 13.007/13.568 -> 12.768/13.114 ms/forward, both pairs.
///
/// So the eligibility predicate is deliberately NARROW — silu activation
/// (baked into the kernel), matching quant geometry on gate and up — rather
/// than a model_type list. An arch that does not meet it, a gelu MoE
/// included, keeps stock gather and cannot regress.
fn useGatherQmvDecode(self: *const Trunk, gate_qp: QuantParams, up_qp: QuantParams) bool {
    if (self.config.hidden_act != .silu) return false;
    if (!gatherQmvGateUpEnabled()) return false;
    return gate_qp.bits == up_qp.bits and
        gate_qp.group_size == up_qp.group_size and
        gate_qp.mode == up_qp.mode;
}
