const trunk = @import("trunk.zig");
const trunk_helpers_test = @import("trunk_helpers_test.zig");
const std = @import("std");
const test_note = @import("test_note.zig");
const imatrix_capture = @import("imatrix.zig");
const sushi_exl3 = @import("sushi_exl3");
const trunk_stq = @import("trunk_stq.zig");
const linear_mod = @import("linear.zig");
const expert_exl3 = sushi_exl3.format;
const mlx = @import("mlx.zig");
const mlx_util = @import("mlx_util.zig");
const transposeBf16Weight = mlx_util.transposeBf16Weight;
const test_support = @import("test_support.zig");
const attn256RandBf16 = test_support.attn256RandBf16;
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const log = @import("log.zig");
const ModelConfig = model_mod.ModelConfig;
const QuantMode = model_mod.QuantMode;
const Weights = model_weights.Weights;
const testing = std.testing;
const Trunk = trunk.Trunk;
const seFillBf16 = trunk_helpers_test.seFillBf16;

pub const expert_exl3_kernels = sushi_exl3.kernels;

pub const Linear = linear_mod.Linear;

const expert_quant_mod = @import("expert_quant.zig");

/// `std.meta.fields` was replaced by parallel `fieldNames`/`fieldTypes`
/// arrays — zip them into the `.name`/`.type` shape every call site below
/// already expects.
const WeightField = struct { name: [:0]const u8, type: type };

fn structFields(comptime T: type) []const WeightField {
    return comptime blk: {
        const names = std.meta.fieldNames(T);
        const types = std.meta.fieldTypes(T);
        var result: [names.len]WeightField = undefined;
        for (names, types, 0..) |name, ty, i| result[i] = .{ .name = name, .type = ty };
        const final = result;
        break :blk &final;
    };
}

pub const FullAttnWeights = struct {
    q_w: mlx.mlx_array,
    q_s: mlx.mlx_array,
    q_b: mlx.mlx_array,
    k_w: mlx.mlx_array,
    k_s: mlx.mlx_array,
    k_b: mlx.mlx_array,
    v_w: mlx.mlx_array,
    v_s: mlx.mlx_array,
    v_b: mlx.mlx_array,
    o_w: mlx.mlx_array,
    o_s: mlx.mlx_array,
    o_b: mlx.mlx_array,
    q_norm: mlx.mlx_array,
    k_norm: mlx.mlx_array,
    /// The projections above as the kinds they are stored in, bound by `bindLinears` once the triples are final.
    q: Linear = .absent,
    k: Linear = .absent,
    v: Linear = .absent,
    o: Linear = .absent,
    idx_qk: Linear = .absent,
    // qwen4_exp QSA indexer: one projection for the index queries + the
    // single shared key head, and their per-head RMS norms. Null-ctx on
    // every other arch.
    idx_qk_w: mlx.mlx_array = .{ .ctx = null },
    idx_qk_s: mlx.mlx_array = .{ .ctx = null },
    idx_qk_b: mlx.mlx_array = .{ .ctx = null },
    idx_q_norm: mlx.mlx_array = .{ .ctx = null },
    idx_k_norm: mlx.mlx_array = .{ .ctx = null },
    // MiMo: learned per-head attention sinks (`self_attn.attention_sink_bias`,
    // [n_heads]). One extra column in the softmax DENOMINATOR, letting a head
    // attend to "nothing". Null-ctx on every other arch.
    sinks: mlx.mlx_array = .{ .ctx = null },
    /// q, k and v as one trellis bank, for the decode widths; `q_w`.. are then views of it.
    qkv_stack: ?trunk_stq.Shared = null,
    /// Stacked affine `[q; k; v; idx_qk?]` along axis 0 for single-dispatch S=1 decode QMV.
    qkv_idx_w: mlx.mlx_array = .{ .ctx = null },
    qkv_idx_s: mlx.mlx_array = .{ .ctx = null },
    qkv_idx_b: mlx.mlx_array = .{ .ctx = null },
    qkv_idx: Linear = .absent,
    q_rows: c_int = 0,
    k_rows: c_int = 0,
    v_rows: c_int = 0,
    idx_qk_rows: c_int = 0,
};

/// qwen4_exp gated residual ("hyper connection"). `norm_w` is the grouped
/// hc_norm weight viewed as [hc, hidden]; `inject` is `.absent` on the final
/// mixer (`use_combine=False`).
pub const HcWeights = struct {
    norm_w: mlx.mlx_array,
    down_w: mlx.mlx_array,
    down_s: mlx.mlx_array,
    down_b: mlx.mlx_array,
    up_w: mlx.mlx_array,
    up_s: mlx.mlx_array,
    up_b: mlx.mlx_array,
    /// Dense inject weight materialized row-major `[hc*hidden, hc]` for the
    /// fused decode kernel (the qmatmul path reads the lazy transpose view).
    inject_flat: mlx.mlx_array = .{ .ctx = null },
    down: Linear = .absent,
    up: Linear = .absent,
    inject: Linear = .absent,
};

/// qwen4_exp PLE: n-gram embedding → per-stream keys + one value, gated by
/// the normalized streams, plus a dilated depthwise short conv.
pub const PleWeights = struct {
    key_w: mlx.mlx_array,
    key_s: mlx.mlx_array,
    key_b: mlx.mlx_array,
    value_w: mlx.mlx_array,
    value_s: mlx.mlx_array,
    value_b: mlx.mlx_array,
    norm_key: mlx.mlx_array, // [hc, hidden]
    norm_query: mlx.mlx_array,
    norm_conv: mlx.mlx_array,
    conv_w: mlx.mlx_array, // [hc*hidden, K, 1]
    key: Linear = .absent,
    value: Linear = .absent,
};

pub const LinearAttnWeights = struct {
    // Separate projections: qkv=QKV, z=Z, a=A, b=B
    qkv_w: mlx.mlx_array,
    qkv_s: mlx.mlx_array,
    qkv_b: mlx.mlx_array,
    z_w: mlx.mlx_array,
    z_s: mlx.mlx_array,
    z_b: mlx.mlx_array,
    a_w: mlx.mlx_array,
    a_s: mlx.mlx_array,
    a_b: mlx.mlx_array,
    b_w: mlx.mlx_array,
    b_s: mlx.mlx_array,
    b_b: mlx.mlx_array,
    /// Stacked `in_proj_a` + `in_proj_b` along the output axis (`[2*Hv, ...]`), when both share layout & shape.
    ab_w: mlx.mlx_array = .{ .ctx = null },
    ab_s: mlx.mlx_array = .{ .ctx = null },
    ab_b: mlx.mlx_array = .{ .ctx = null },
    conv1d_w: mlx.mlx_array,
    A_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    out_w: mlx.mlx_array,
    out_s: mlx.mlx_array,
    out_b: mlx.mlx_array,
    /// qkv and z as one trellis bank, for the decode widths; `qkv_w` and `z_w` are then views of it.
    qkvz_stack: ?trunk_stq.Shared = null,
    /// Stacked affine `[qkv; z; a; b]` along axis 0 for single-dispatch S=1 decode QMV.
    qkvzab_w: mlx.mlx_array = .{ .ctx = null },
    qkvzab_s: mlx.mlx_array = .{ .ctx = null },
    qkvzab_b: mlx.mlx_array = .{ .ctx = null },
    qkvzab: Linear = .absent,
    qkv_rows: c_int = 0,
    z_rows: c_int = 0,
    ab_rows: c_int = 0,
    qkv: Linear = .absent,
    z: Linear = .absent,
    a: Linear = .absent,
    b: Linear = .absent,
    ab: Linear = .absent,
    out: Linear = .absent,
};

pub const DenseMlpWeights = struct {
    /// gate and up as one trellis bank, for the decode widths; `gate` and `up` then view it.
    gate_up_stack: ?trunk_stq.Shared = null,
    gate: Linear = .absent,
    up: Linear = .absent,
    down: Linear = .absent,
};

pub const MoeMlpWeights = struct {
    /// A rate-grouped EXL3 layer's banks; its handles are the transformer's to free.
    exl3_ragged: ?sushi_exl3.Ragged = null,
    /// Per-layer EXL3/STQ decoder (allows an MTP head to carry a different codebook/window than the trunk);
    /// null falls back to `config.expertDecode()`.
    exl3_decode: ?expert_exl3.Decode = null,
    switch_gate_w: mlx.mlx_array,
    switch_gate_s: mlx.mlx_array,
    switch_gate_b: mlx.mlx_array,
    switch_up_w: mlx.mlx_array,
    switch_up_s: mlx.mlx_array,
    switch_up_b: mlx.mlx_array,
    switch_down_w: mlx.mlx_array,
    switch_down_s: mlx.mlx_array,
    switch_down_b: mlx.mlx_array,
    shared_gate_w: mlx.mlx_array,
    shared_gate_s: mlx.mlx_array,
    shared_gate_b: mlx.mlx_array,
    shared_up_w: mlx.mlx_array,
    shared_up_s: mlx.mlx_array,
    shared_up_b: mlx.mlx_array,
    shared_down_w: mlx.mlx_array,
    shared_down_s: mlx.mlx_array,
    shared_down_b: mlx.mlx_array,
    // The dense shared-expert gate as one contiguous [hidden] vector (null ctx otherwise), for the router kernel's dot.
    shared_gate_vec: mlx.mlx_array = .{ .ctx = null },
    /// The shared expert's gate and up as one trellis bank, for the decode widths; `shared_gate_w` and `shared_up_w` are then views of it.
    shared_gate_up_stack: ?trunk_stq.Shared = null,
    // MiMo sigmoid routing: f32 [num_experts] bias added to the sigmoid scores for
    // top-k SELECTION only (weights come from the unbiased scores). Non-null
    // expert_bias routes moeMLP2 through the sigmoid chain.
    expert_bias: ?mlx.mlx_array = null,
    route_norm: bool = true,
    route_scale: f32 = 1.0,
    /// The folded shared expert's launch geometry per row count (index rows - 1). L-qwen4 fills it once at load, so the
    /// launches take it instead of reading the arrays again on every token; null until then.
    shared_geo: [@intCast(sushi_exl3.policy.GATED_FOLD_MAX_ROWS)]?sushi_exl3.riders_gated.Geometry = @splat(null),
    /// A one-bank EXL3 layer's routed launch shape, read at load for the shared-expert fold.
    routed_shape: ?sushi_exl3.fold_gated.BankShape = null,
    /// The routed gate, up and down banks' (bits, group size, mode), solved at load from the arrays above. Null for a
    /// bank built by hand or a streamed slab's copy, which solve per call.
    switch_qp: ?[3]QuantParams = null,
    router: Linear = .absent,
    shared_gate: Linear = .absent,
    shared_up: Linear = .absent,
    shared_down: Linear = .absent,
    // Shared expert gating (qwen4_exp; .absent for MiMo)
    shared_expert_gate: Linear = .absent,

    /// The routed gate, up and down banks as one EXL3 bank.
    pub fn routedBank(self: *const MoeMlpWeights) sushi_exl3.Bank {
        return .{
            .gate = .{ .trellis = self.switch_gate_w, .suh = self.switch_gate_s, .svh = self.switch_gate_b },
            .up = .{ .trellis = self.switch_up_w, .suh = self.switch_up_s, .svh = self.switch_up_b },
            .down = .{ .trellis = self.switch_down_w, .suh = self.switch_down_s, .svh = self.switch_down_b },
        };
    }

    /// The shared expert as the fold's riders read it. `own_logit`: the fold computes the gate logit from an affine gate
    /// bank rather than being handed it. `down_known_stq` skips the dtype read of a down weight already bound as trellis.
    /// Null where there is no fold to run: no gate, or a trellis stack with no trunk decode.
    pub fn foldShared(self: *const MoeMlpWeights, sigmoid: mlx.mlx_array, trunk_dec: ?expert_exl3.Decode, own_logit: bool, down_known_stq: bool) ?sushi_exl3.riders_gated.Shared {
        if (self.shared_expert_gate == .absent) return null;
        const trellis: ?sushi_exl3.shared_trellis.Banks = if (self.shared_gate_up_stack) |stack| blk: {
            if (stack.count != 2 or !(down_known_stq or trunk_stq.isStq(self.shared_down_w))) break :blk null;
            break :blk .{
                .gate_up = stack.p,
                .down = .{ .trellis = self.shared_down_w, .suh = self.shared_down_s, .svh = self.shared_down_b },
                .dec = trunk_dec orelse return null,
            };
        } else null;
        return .{
            .gate = foldAffine(self.shared_gate_w, self.shared_gate_s, self.shared_gate_b),
            .up = foldAffine(self.shared_up_w, self.shared_up_s, self.shared_up_b),
            .down = foldAffine(self.shared_down_w, self.shared_down_s, self.shared_down_b),
            .trellis = trellis,
            .sigmoid = sigmoid,
            .logit = if (own_logit) foldAffine(self.shared_expert_gate.weight(), self.shared_expert_gate.scales(), self.shared_expert_gate.biases()) else null,
        };
    }
};

const HybridMlpWeights = union(enum) {
    dense: DenseMlpWeights,
    moe: MoeMlpWeights,
};

pub const MoeLayerWeights = struct {
    input_norm: mlx.mlx_array,
    post_attn_norm: mlx.mlx_array,
    is_linear: bool,
    attn: union(enum) { full: FullAttnWeights, linear: LinearAttnWeights },
    mlp: HybridMlpWeights,
    // qwen4_exp: the two gated residual reads/writes around the block and
    // the n-gram PLE on its one layer. Null for every other arch.
    hc_attn: ?HcWeights = null,
    hc_mlp: ?HcWeights = null,
    ple: ?PleWeights = null,
};

fn arrayOf(v: anytype) mlx.mlx_array {
    return if (@TypeOf(v) == ?mlx.mlx_array) v orelse .{ .ctx = null } else v;
}

/// Binds each `Linear` field `name` of `w` from its `name_w`, `name_s` and `name_b` arrays when those
/// shadow fields exist on `w`. Call it once the arrays are final (transposed, scaled, stacked):
/// the bound kinds do not follow later changes to them.
pub fn bindLinears(w: anytype, config: *const ModelConfig) !void {
    const T = @TypeOf(w.*);
    inline for (comptime structFields(T)) |field| {
        if (comptime field.type != Linear or !@hasField(T, field.name ++ "_w")) continue;
        @field(w, field.name) = try Linear.bind(config, arrayOf(@field(w, field.name ++ "_w")), arrayOf(@field(w, field.name ++ "_s")), arrayOf(@field(w, field.name ++ "_b")));
    }
}

/// Binds a hyper-connection read's banks and solves the affine ones at their activations' widths, which the fused read
/// and plan warmup need before any projection runs: `down` and `inject` read the `hc * hidden` streams, `up` what `down` writes.
pub fn bindHcLinears(w: *HcWeights, config: *const ModelConfig) !void {
    try bindLinears(w, config);
    const hc_in: ?u32 = if (config.hc_count > 0 and config.hidden_size > 0) config.hc_count * config.hidden_size else null;
    if (w.down == .affine) _ = try w.down.affine.solve(config, hc_in);
    if (w.up == .affine) {
        const down_sh = mlx.getShape(w.down_w);
        const up_in: ?u32 = if (down_sh.len >= 2 and down_sh[0] > 0) @intCast(down_sh[0]) else null;
        _ = try w.up.affine.solve(config, up_in);
    }
    if (w.inject == .affine) _ = try w.inject.affine.solve(config, hc_in);
}

pub fn bindLayer(lw: *MoeLayerWeights, config: *const ModelConfig, s: mlx.mlx_stream) !void {
    if (lw.hc_attn) |*hc| try bindHcLinears(hc, config);
    if (lw.hc_mlp) |*hc| try bindHcLinears(hc, config);
    if (lw.ple) |*ple| try bindLinears(ple, config);
    switch (lw.attn) {
        inline else => |*w| try bindLinears(w, config),
    }
    switch (lw.mlp) {
        inline else => |*w| try bindLinears(w, config),
    }
    if (lw.mlp == .moe) {
        try bindSwitchParams(&lw.mlp.moe, config);
        try bindSharedGeometry(&lw.mlp.moe, config, s);
    }
}

/// The parameters `quantParamsHinted` solves for a bank: the model's own for one with no scales.
fn solveQuantParams(config: *const ModelConfig, w: mlx.mlx_array, sc: mlx.mlx_array, in_dim: ?u32) error{InvalidQuantParams}!QuantParams {
    if (sc.ctx == null) return .{ .bits = config.quant_bits, .group_size = config.quant_group_size, .mode = config.quant_mode };
    return computeQuantParams(config, w, sc, in_dim);
}

/// Solves the routed banks' parameters once: gate and up read the `hidden`-wide rows, down the expert intermediate.
/// Skips EXL3 trellis banks and streamed (null-handle) layers, neither of which use affine/mxfp quant params.
pub fn bindSwitchParams(mw: *MoeMlpWeights, config: *const ModelConfig) error{InvalidQuantParams}!void {
    if (config.expert_layout == .exl3_k4 or mw.switch_gate_w.ctx == null or trunk_stq.isStq(mw.switch_gate_w)) return;
    const hidden: ?u32 = if (config.hidden_size > 0) config.hidden_size else null;
    const inter: ?u32 = if (config.moe_intermediate_size > 0) config.moe_intermediate_size else null;
    mw.switch_qp = .{
        try solveQuantParams(config, mw.switch_gate_w, mw.switch_gate_s, hidden),
        try solveQuantParams(config, mw.switch_up_w, mw.switch_up_s, hidden),
        try solveQuantParams(config, mw.switch_down_w, mw.switch_down_s, inter),
    };
}

fn foldAffine(w: mlx.mlx_array, s: ?mlx.mlx_array, b: ?mlx.mlx_array) sushi_exl3.riders_gated.Affine {
    return .{ .weight = w, .scales = s orelse .{ .ctx = null }, .biases = b orelse .{ .ctx = null } };
}

/// Reads the folded shared expert's launch geometry for each row count its launches serve, once its arrays are final.
/// A dense gate's logit is handed to the fold, an affine gate's computed by it, and the geometry follows that.
pub fn bindSharedGeometry(mw: *MoeMlpWeights, config: *const ModelConfig, s: mlx.mlx_stream) !void {
    if (mw.shared_expert_gate == .absent) return;
    if (config.expert_layout != .exl3_k4) return;
    if (!mlx.streamIsGpu(s)) return;
    const sigmoid = try trunk.swigluSigTable(s, .bfloat16, std.heap.c_allocator);
    const sh = mw.foldShared(sigmoid, config.trunk_quant, mw.shared_expert_gate.scales().ctx != null, false) orelse return;
    for (&mw.shared_geo, 1..) |*slot, rows| slot.* = sushi_exl3.riders_gated.geometry(sh, @intCast(config.hidden_size), @intCast(rows));
    mw.routed_shape = routedShapeOf(mw, config);
}

/// A one-bank EXL3 layer's routed launch shape; null for a ragged layer and for a streamed one, whose bank is empty.
pub fn routedShapeOf(mw: *const MoeMlpWeights, config: *const ModelConfig) ?sushi_exl3.fold_gated.BankShape {
    if (mw.exl3_ragged != null or mw.switch_gate_w.ctx == null) return null;
    return sushi_exl3.fold_gated.bankShape(mw.routedBank(), @intCast(config.hidden_size));
}

// ── Quantization params cache ──
// A tiny lock-free pointer → (bits, group_size) cache. Quantized weights are loaded
// once at init and reused for every forward pass; we detect (or pre-bind) params on
// first touch and serve hits thereafter. Uses open addressing with linear probing on
// a fixed-size array — this fits in L1 and keeps the cost of a lookup to ~5ns,
// matching the perf commit's intent of "eliminate per-call detect overhead" while
// supporting mixed-precision quantization (per-layer bits).
pub const BITS_CACHE_CAP: usize = 1024; // plenty for 60 layers × ~10 quant weights × factor
pub const QuantParams = struct { bits: u32, group_size: u32, mode: QuantMode = .affine };

const QuantParamsCache = struct {
    keys: [BITS_CACHE_CAP]?*anyopaque = @splat(null),
    vals_bits: [BITS_CACHE_CAP]u8 = @splat(0),
    // group_size is always a small power of two in MLX (16, 32, 64, 128).
    // Store as group_size/8 to fit u8 with headroom up to 2040.
    vals_gs_div8: [BITS_CACHE_CAP]u8 = @splat(0),
    vals_mode: [BITS_CACHE_CAP]u8 = @splat(0),

    pub inline fn slot(key: *anyopaque) usize {
        const h: usize = @intFromPtr(key);
        // Golden-ratio multiplier for quick hash on pointer values (high bits).
        return (h *% 0x9E3779B97F4A7C15) >> @as(u6, @intCast(@bitSizeOf(usize) - 10));
    }

    /// Insert params for `key`. Returns false if the probe window saturated
    /// (caller should treat as "fall through to detection" — but realistically
    /// never fires given BITS_CACHE_CAP is 1024 vs ~2k weights max).
    pub fn put(self: *QuantParamsCache, key: *anyopaque, qp: QuantParams) bool {
        const start = slot(key);
        var i: usize = 0;
        while (i < 4) : (i += 1) {
            const idx = (start + i) & (BITS_CACHE_CAP - 1);
            if (self.keys[idx] == null or self.keys[idx] == key) {
                self.keys[idx] = key;
                self.vals_bits[idx] = @intCast(qp.bits);
                self.vals_gs_div8[idx] = @intCast(qp.group_size / 8);
                self.vals_mode[idx] = @backingInt(qp.mode);
                return true;
            }
        }
        return false;
    }
};

// Backwards-compatibility alias — keeps existing field names readable.
pub const BitsCache = QuantParamsCache;

/// In-place: if `*sc` is null-ctx, we treat the matching `*w` as plain bf16.
/// Replace `*w` with its pre-transposed `[in, out]` form and record the new
/// array in `owned` so we can free it on Trunk.deinit.
pub fn maybeTransposeForBf16(
    w: *mlx.mlx_array,
    sc: mlx.mlx_array,
    owned: *std.ArrayList(mlx.mlx_array),
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
) !void {
    if (sc.ctx != null) return; // quantized weight — leave as-is
    if (w.ctx == null) return; // absent weight (e.g. KV-shared layer) — nothing to transpose
    const transposed = try transposeBf16Weight(w.*, s);
    errdefer _ = mlx.mlx_array_free(transposed);
    try owned.append(allocator, transposed);
    w.* = transposed;
}

fn fmtName(buf: []u8, comptime fmt: []const u8, args: anytype) error{NameTooLong}![]const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch error.NameTooLong;
}

/// One quantized-or-dense projection triple by full tensor base name.
pub fn weightTriple(weights: *const Weights, base: []const u8, owned_bf16: *std.ArrayList(mlx.mlx_array), allocator: std.mem.Allocator, s: mlx.mlx_stream) !struct { w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array } {
    var nb: [256]u8 = undefined;
    const w = weights.get(try fmtName(&nb, "{s}.weight", .{base})) orelse {
        log.err("MISSING WEIGHT: {s}.weight\n", .{base});
        return error.MissingWeight;
    };
    const sc = weights.get(try fmtName(&nb, "{s}.scales", .{base})) orelse mlx.mlx_array_new();
    const bi = weights.get(try fmtName(&nb, "{s}.biases", .{base})) orelse mlx.mlx_array_new();
    var wm = w;
    try maybeTransposeForBf16(&wm, sc, owned_bf16, allocator, s);
    return .{ .w = wm, .sc = sc, .bi = bi };
}

/// A grouped-norm weight `[hc*hidden]` viewed as `[hc, hidden]` (owned).
fn groupedNormView(weights: *const Weights, name: []const u8, hc: u32, hidden: u32, owned_bf16: *std.ArrayList(mlx.mlx_array), allocator: std.mem.Allocator, s: mlx.mlx_stream) !mlx.mlx_array {
    const raw = weights.get(name) orelse {
        log.err("MISSING WEIGHT: {s}\n", .{name});
        return error.MissingWeight;
    };
    const shape = [_]c_int{ @intCast(hc), @intCast(hidden) };
    var view = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_reshape(&view, raw, &shape, 2, s));
    try owned_bf16.append(allocator, view);
    return view;
}

/// Load one projection triple and fold scalar `k` into it (scales+biases when quantized, or transposed dense weight).
/// Appends the newly allocated scaled array(s) to `owned_bf16` (evaluated in the caller's batch eval) and drops the
/// consumed source tensor(s) from `weights` immediately. Dropping before batch eval is safe on both engines: MLX lazy
/// nodes keep a refcount on source inputs until batch eval detaches them, and Cooler retires bound stores until sync.
fn loadScaledTriple(
    weights: *Weights,
    base: []const u8,
    k: mlx.mlx_array,
    owned_bf16: *std.ArrayList(mlx.mlx_array),
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
) !struct { w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array } {
    var nb: [256]u8 = undefined;
    const w_raw = weights.get(try fmtName(&nb, "{s}.weight", .{base})) orelse {
        log.err("MISSING WEIGHT: {s}.weight\n", .{base});
        return error.MissingWeight;
    };
    const sc_raw = weights.get(try fmtName(&nb, "{s}.scales", .{base})) orelse mlx.mlx_array_new();
    const bi_raw = weights.get(try fmtName(&nb, "{s}.biases", .{base})) orelse mlx.mlx_array_new();
    var w = w_raw;
    var sc = sc_raw;
    var bi = bi_raw;
    if (sc.ctx != null) {
        const had_bi = bi.ctx != null;
        try scaleTriple(&w, &sc, &bi, k, owned_bf16, allocator, s);
        weights.drop(try fmtName(&nb, "{s}.scales", .{base}));
        if (had_bi) weights.drop(try fmtName(&nb, "{s}.biases", .{base}));
    } else {
        // Transpose locally instead of pinning the dead pre-scale transpose view in `owned_bf16`.
        const transposed = try transposeBf16Weight(w_raw, s);
        defer _ = mlx.mlx_array_free(transposed);
        w = transposed;
        try scaleTriple(&w, &sc, &bi, k, owned_bf16, allocator, s);
        weights.drop(try fmtName(&nb, "{s}.weight", .{base}));
    }
    return .{ .w = w, .sc = sc, .bi = bi };
}

pub fn loadHcWeights(weights: *Weights, config: *const ModelConfig, base: []const u8, with_inject: bool, hc: u32, hidden: u32, owned_bf16: *std.ArrayList(mlx.mlx_array), allocator: std.mem.Allocator, s: mlx.mlx_stream) !HcWeights {
    var nb: [256]u8 = undefined;
    // The reference divides the down and inject projections by hc_count;
    // fold that into the (de)quantization affine or the dense weight.
    const inv_hc = try mlx.newFloat(1.0 / @as(f32, @floatFromInt(hc)));
    defer _ = mlx.mlx_array_free(inv_hc);
    const down = try loadScaledTriple(weights, try fmtName(&nb, "{s}.input_mix_weight_down", .{base}), inv_hc, owned_bf16, allocator, s);
    const up = try weightTriple(weights, try fmtName(&nb, "{s}.input_mix_weight_up", .{base}), owned_bf16, allocator, s);
    var out: HcWeights = .{
        .norm_w = try groupedNormView(weights, try fmtName(&nb, "{s}.hc_norm.weight", .{base}), hc, hidden, owned_bf16, allocator, s),
        .down_w = down.w,
        .down_s = down.sc,
        .down_b = down.bi,
        .up_w = up.w,
        .up_s = up.sc,
        .up_b = up.bi,
    };
    if (with_inject) {
        const inj = try loadScaledTriple(weights, try fmtName(&nb, "{s}.block_inject_weight", .{base}), inv_hc, owned_bf16, allocator, s);
        out.inject = try Linear.bind(config, inj.w, inj.sc, inj.bi);
        if (inj.sc.ctx == null) {
            var flat = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(flat);
            try mlx.check(mlx.mlx_contiguous(&flat, inj.w, false, s));
            try owned_bf16.append(allocator, flat);
            out.inject_flat = flat;
        }
    }
    return out;
}

/// Multiply a projection by a scalar: scales+biases of an affine weight, or
/// the dense weight itself. Replacement arrays are appended to `owned_bf16` and evaluated in the caller's batch eval.
fn scaleTriple(w: *mlx.mlx_array, sc: *mlx.mlx_array, bi: *mlx.mlx_array, k: mlx.mlx_array, owned_bf16: *std.ArrayList(mlx.mlx_array), allocator: std.mem.Allocator, s: mlx.mlx_stream) !void {
    // The scalar must carry the TARGET's dtype: an f32 scalar promotes the
    // bf16 weight/scales, and a widened inject gate then widened the whole
    // residual stream to f32 (1/hc is exact in bf16 for hc <= 8).
    const Scaled = struct {
        fn f(a: mlx.mlx_array, k_raw: mlx.mlx_array, st: mlx.mlx_stream) !mlx.mlx_array {
            var kt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(kt);
            try mlx.check(mlx.mlx_astype(&kt, k_raw, mlx.mlx_array_dtype(a), st));
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_multiply(&out, a, kt, st));
            return out;
        }
    }.f;
    if (sc.ctx != null) {
        const need: usize = if (bi.ctx != null) 2 else 1;
        try owned_bf16.ensureUnusedCapacity(allocator, need);
        const s2 = try Scaled(sc.*, k, s);
        errdefer _ = mlx.mlx_array_free(s2);
        const b2: ?mlx.mlx_array = if (bi.ctx != null) try Scaled(bi.*, k, s) else null;
        owned_bf16.appendAssumeCapacity(s2);
        sc.* = s2;
        if (b2) |b| {
            owned_bf16.appendAssumeCapacity(b);
            bi.* = b;
        }
    } else {
        try owned_bf16.ensureUnusedCapacity(allocator, 1);
        const w2 = try Scaled(w.*, k, s);
        owned_bf16.appendAssumeCapacity(w2);
        w.* = w2;
    }
}

pub fn loadPleWeights(weights: *const Weights, name_buf: *[256]u8, prefix: []const u8, li: u32, hc: u32, hidden: u32, owned_bf16: *std.ArrayList(mlx.mlx_array), allocator: std.mem.Allocator, s: mlx.mlx_stream) !PleWeights {
    var nb: [256]u8 = undefined;
    const key = try weightTriple(weights, try fmtName(&nb, "{s}.layers.{d}.ple.key_proj", .{ prefix, li }), owned_bf16, allocator, s);
    const value = try weightTriple(weights, try fmtName(&nb, "{s}.layers.{d}.ple.value_proj", .{ prefix, li }), owned_bf16, allocator, s);
    return .{
        .key_w = key.w,
        .key_s = key.sc,
        .key_b = key.bi,
        .value_w = value.w,
        .value_s = value.sc,
        .value_b = value.bi,
        .norm_key = try groupedNormView(weights, try fmtName(&nb, "{s}.layers.{d}.ple.norm_key.weight", .{ prefix, li }), hc, hidden, owned_bf16, allocator, s),
        .norm_query = try groupedNormView(weights, try fmtName(&nb, "{s}.layers.{d}.ple.norm_query.weight", .{ prefix, li }), hc, hidden, owned_bf16, allocator, s),
        .norm_conv = try groupedNormView(weights, try fmtName(&nb, "{s}.layers.{d}.ple.norm_conv.weight", .{ prefix, li }), hc, hidden, owned_bf16, allocator, s),
        .conv_w = try getLayerWeight(weights, name_buf, prefix, li, "ple.conv1d.weight"),
    };
}

pub fn shouldStreamExpertBank(config: *const ModelConfig, prefix: []const u8) bool {
    return config.expert_streaming and expert_quant_mod.isExpertStreamingArch(config.model_type) and
        std.mem.eql(u8, prefix, config.weight_prefix);
}

/// Append every non-null array held by a `Linear` projection.
pub fn appendLinearArrays(vec: mlx.mlx_vector_array, lin: *const Linear) void {
    switch (lin.*) {
        .absent => {},
        .dense => |w| if (w.ctx != null) {
            _ = mlx.mlx_vector_array_append_value(vec, w);
        },
        .fp8_block => |f| {
            if (f.w.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, f.w);
            if (f.s.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, f.s);
        },
        .affine => |a| {
            if (a.w.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, a.w);
            if (a.s.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, a.s);
            if (a.b.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, a.b);
        },
        .trellis => |t| {
            if (t.w.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, t.w);
            if (t.suh.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, t.suh);
            if (t.svh.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, t.svh);
        },
    }
}

/// Append every non-null mlx_array (and non-shadowed `Linear`) field of a plain weight struct.
pub fn appendStructArrays(vec: mlx.mlx_vector_array, w: anytype) void {
    const T = @TypeOf(w.*);
    inline for (comptime structFields(T)) |field| {
        if (comptime field.type == mlx.mlx_array) {
            const arr = @field(w, field.name);
            if (arr.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, arr);
        } else if (comptime field.type == ?mlx.mlx_array) {
            if (@field(w, field.name)) |arr| {
                if (arr.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, arr);
            }
        } else if (comptime field.type == Linear and !@hasField(T, field.name ++ "_w")) {
            appendLinearArrays(vec, &@field(w, field.name));
        }
    }
}

/// One layer's weights: its norms, hyper-connection and PLE arrays, MLP and attention.
pub fn appendLayerWeights(vec: mlx.mlx_vector_array, lw: *const MoeLayerWeights) void {
    // qwen4_exp has no per-layer norms (null-ctx); its hyper-connection + PLE arrays follow.
    if (lw.input_norm.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, lw.input_norm);
    if (lw.post_attn_norm.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, lw.post_attn_norm);
    if (lw.hc_attn) |*hw| appendStructArrays(vec, hw);
    if (lw.hc_mlp) |*hw| appendStructArrays(vec, hw);
    if (lw.ple) |*pw| appendStructArrays(vec, pw);
    appendHybridMlpWeights(vec, &lw.mlp);
    switch (lw.attn) {
        .full => |*fa| appendFullAttnWeights(vec, fa),
        .linear => |*la| appendLinearAttnWeights(vec, la),
    }
}

pub fn appendFullAttnWeights(vec: mlx.mlx_vector_array, fa: *const FullAttnWeights) void {
    inline for (comptime structFields(FullAttnWeights)) |field| {
        if (comptime field.type != mlx.mlx_array) continue;
        // Dense bf16 full-attn layers carry null-ctx scales/biases — skip those
        // so null arrays don't poison the eval batch. Mirrors the linear/mlp paths.
        const arr = @field(fa, field.name);
        if (arr.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, arr);
    }
}

pub fn appendLinearAttnWeights(vec: mlx.mlx_vector_array, la: *const LinearAttnWeights) void {
    inline for (comptime structFields(LinearAttnWeights)) |field| {
        if (comptime field.type != mlx.mlx_array) continue;
        {
            const arr = @field(la, field.name);
            // Plain-bf16 layers (Unsloth Dynamic) carry null scales/biases — skip those.
            if (arr.ctx != null) {
                _ = mlx.mlx_vector_array_append_value(vec, arr);
            }
        }
    }
}

pub fn appendHybridMlpWeights(vec: mlx.mlx_vector_array, hw: *const HybridMlpWeights) void {
    // Plain-bf16 layers (Unsloth Dynamic) carry null-ctx scales/biases — skip those
    // so they don't pollute the eval batch. Mirrors `appendLinearAttnWeights`.
    switch (hw.*) {
        .moe => |*mw| {
            if (mw.exl3_ragged) |*rb| {
                for (rb.storage()) |arr| _ = mlx.mlx_vector_array_append_value(vec, arr);
                for (rb.views[0..rb.count]) |bank| {
                    for ([_]sushi_exl3.Proj{ bank.gate, bank.up, bank.down }) |proj| {
                        for ([_]mlx.mlx_array{ proj.trellis, proj.suh, proj.svh }) |arr| _ = mlx.mlx_vector_array_append_value(vec, arr);
                    }
                }
            }
            appendStructArrays(vec, mw);
        },
        .dense => |*dw| appendStructArrays(vec, dw),
    }
}

fn isValidAffineBits(bits: u64) bool {
    return switch (bits) {
        2, 3, 4, 5, 6, 8 => true,
        else => false,
    };
}

fn isValidAffineGroupSize(gs: u64) bool {
    return switch (gs) {
        32, 64, 128 => true,
        else => false,
    };
}

fn invalidQuantParams(comptime fmt: []const u8, args: anytype) error{InvalidQuantParams} {
    log.err("[quant] invalid quantization parameters: " ++ fmt ++ "\n", args);
    return error.InvalidQuantParams;
}

fn validateQuantShapes(w: mlx.mlx_array, sc: mlx.mlx_array) error{InvalidQuantParams}!struct { w_cols: u64, s_cols: u64, packed_bits: u64 } {
    const w_shape = mlx.getShape(w);
    const s_shape = mlx.getShape(sc);
    if (w_shape.len < 2 or s_shape.len < 2) {
        return invalidQuantParams("expected >=2D weight/scales (got w ndim={d}, sc ndim={d})", .{ w_shape.len, s_shape.len });
    }
    if (w_shape.len != s_shape.len or !std.mem.eql(c_int, w_shape[0 .. w_shape.len - 1], s_shape[0 .. s_shape.len - 1])) {
        return invalidQuantParams("weight/scales leading shape mismatch (w ndim={d}, sc ndim={d})", .{ w_shape.len, s_shape.len });
    }
    const w_cols = std.math.cast(u64, w_shape[w_shape.len - 1]) orelse return invalidQuantParams("negative weight columns ({d})", .{w_shape[w_shape.len - 1]});
    const s_cols = std.math.cast(u64, s_shape[s_shape.len - 1]) orelse return invalidQuantParams("negative scales columns ({d})", .{s_shape[s_shape.len - 1]});
    if (w_cols == 0 or s_cols == 0) {
        return invalidQuantParams("zero columns (w_cols={d}, s_cols={d})", .{ w_cols, s_cols });
    }
    const packed_bits = std.math.mul(u64, w_cols, 32) catch return invalidQuantParams("packed bit count overflow (w_cols={d})", .{w_cols});
    return .{ .w_cols = w_cols, .s_cols = s_cols, .packed_bits = packed_bits };
}

/// Detect quantization bits from weight and scales shapes: bits = (w_cols * 32) / (s_cols * group_size).
/// Refuses non-2D+, mismatched rank/leading dims, non-float scales, zero/negative columns, unsupported group sizes,
/// non-divisible geometry, and unsupported bit widths.
pub fn detectQuantBits(w: mlx.mlx_array, sc: mlx.mlx_array, group_size: u32) error{InvalidQuantParams}!u32 {
    if (!isValidAffineGroupSize(group_size)) {
        return invalidQuantParams("unsupported affine group_size={d} (supported: 32, 64, 128)", .{group_size});
    }
    const dims = try validateQuantShapes(w, sc);
    const sc_dtype = mlx.mlx_array_dtype(sc);
    if (!floatDtypeTable(sc_dtype)) {
        return invalidQuantParams("unsupported affine scales dtype={s}", .{@tagName(sc_dtype)});
    }
    const denom = std.math.mul(u64, dims.s_cols, group_size) catch return invalidQuantParams("scale denominator overflow (s_cols={d}, gs={d})", .{ dims.s_cols, group_size });
    if (dims.packed_bits % denom != 0) {
        return invalidQuantParams("w_cols*32 ({d}) not divisible by s_cols*gs ({d}*{d})", .{ dims.packed_bits, dims.s_cols, group_size });
    }
    const bits = dims.packed_bits / denom;
    if (!isValidAffineBits(bits)) {
        return invalidQuantParams("unsupported affine bits={d} (w_cols={d}, s_cols={d}, gs={d})", .{ bits, dims.w_cols, dims.s_cols, group_size });
    }
    return @intCast(bits);
}

/// Solve an unhinted affine weight from `ratio = (w_cols * 32) / s_cols = bits * group_size`.
/// Prefers `preferred_gs` when it yields a valid bit width; otherwise accepts an alternative valid group size in
/// `{32, 64, 128}` only when `ratio` determines a unique valid `(bits, group_size)` pair.
fn solveAffineUnhinted(w_cols: u64, s_cols: u64, preferred_gs: u32) error{InvalidQuantParams}!QuantParams {
    const packed_bits = std.math.mul(u64, w_cols, 32) catch return invalidQuantParams("packed bit count overflow (w_cols={d})", .{w_cols});
    if (packed_bits % s_cols != 0) {
        return invalidQuantParams("w_cols*32 ({d}) not divisible by s_cols ({d})", .{ packed_bits, s_cols });
    }
    const ratio = packed_bits / s_cols;
    if (isValidAffineGroupSize(preferred_gs) and ratio % preferred_gs == 0) {
        const bits = ratio / preferred_gs;
        if (isValidAffineBits(bits)) {
            return .{ .bits = @intCast(bits), .group_size = preferred_gs, .mode = .affine };
        }
    }
    var match: ?QuantParams = null;
    inline for ([_]u32{ 32, 64, 128 }) |gs| {
        if (ratio % gs == 0) {
            const bits = ratio / gs;
            if (isValidAffineBits(bits)) {
                if (match != null) {
                    return invalidQuantParams("ambiguous unhinted affine ratio={d} (w_cols={d}, s_cols={d}, preferred_gs={d})", .{ ratio, w_cols, s_cols, preferred_gs });
                }
                match = .{ .bits = @intCast(bits), .group_size = gs, .mode = .affine };
            }
        }
    }
    return match orelse invalidQuantParams("no valid affine (bits, gs) for ratio={d} (w_cols={d}, s_cols={d}, preferred_gs={d})", .{ ratio, w_cols, s_cols, preferred_gs });
}

/// True when an embedding/lm_head TABLE is stored dense (float dtype) even
/// though the config declares global quantization. Mixed checkpoints quantize
/// per-tensor — a 2-bit pack can ship a bf16 embed_tokens beside 2-bit experts —
/// so scales-presence must be decided by the WEIGHT's dtype, never the
/// config's bits (a packed uint32 table missing scales still crashes
/// honestly at the mandatory fetch).
pub fn floatDtypeTable(dtype: mlx.mlx_dtype) bool {
    return dtype == .bfloat16 or dtype == .float16 or dtype == .float32;
}

/// Solve an affine weight's exact (bits, group_size) from packed-column
/// geometry when the input dimension is known:
///   bits = w_cols * 32 / in_dim,  group_size = in_dim / s_cols
/// Returns null unless both divide EXACTLY and land on values MLX's affine
/// packing supports.
pub fn affineParamsFromGeometry(w: mlx.mlx_array, sc: mlx.mlx_array, in_dim: u32) ?QuantParams {
    if (sc.ctx == null) return null;
    const w_shape = mlx.getShape(w);
    const s_shape = mlx.getShape(sc);
    if (w_shape.len < 2 or s_shape.len < 2) return null;
    const w_cols = std.math.cast(u64, w_shape[w_shape.len - 1]) orelse return null;
    const s_cols = std.math.cast(u64, s_shape[s_shape.len - 1]) orelse return null;
    const geom = expert_quant_mod.affineGeomFromShapes(w_cols, s_cols, in_dim) orelse return null;
    return .{ .bits = geom.bits, .group_size = geom.group_size, .mode = .affine };
}

/// The fp mode a solved (bits, group_size) pair belongs to. Each format
/// DEFINES its block size — MXFP8/MXFP4 are 32 — so the pair
/// names exactly one of them. Anything else is a layout we don't serve.
fn fpQuantModeFor(bits: u64, group_size: u64) ?QuantMode {
    if (bits == 8 and group_size == 32) return .mxfp8;
    if (bits == 4 and group_size == 32) return .mxfp4;
    return null;
}

/// Detect and strictly validate a quantized weight's `(bits, group_size, mode)` from its scales tensor,
/// packed geometry, optional input-dimension hint, and model config.
///
/// - uint8 scales → fp8-family (`mxfp4` / `mxfp8`). With `in_dim`, exact packed geometry resolves per-tensor
///   fp overrides (e.g. an mxfp8 embed under an mxfp4 config) and rejects non-divisible/unsupported shapes.
///   Without `in_dim`, validates exact ratio divisibility and valid fp parameters.
/// - float scales → `affine`. With `in_dim`, solves exact `(bits, group_size)` against `in_dim` (handling
///   off-config sidecars and affine overrides inside mxfp models) and refuses invalid/corrupt geometry.
///   Without `in_dim`, resolves via `solveAffineUnhinted` against the config's group size (or 64 for affine
///   overrides inside non-affine models) and refuses non-divisible or unsupported `(bits, group_size)`.
pub fn computeQuantParams(config: *const ModelConfig, w: mlx.mlx_array, sc: mlx.mlx_array, in_dim: ?u32) error{InvalidQuantParams}!QuantParams {
    const dims = try validateQuantShapes(w, sc);
    const w_cols = dims.w_cols;
    const s_cols = dims.s_cols;
    const packed_bits = dims.packed_bits;
    const sc_dtype = mlx.mlx_array_dtype(sc);

    if (sc_dtype == .uint8) {
        if (in_dim) |in| {
            if (in == 0) return invalidQuantParams("zero in_dim for fp weight (w_cols={d}, s_cols={d})", .{ w_cols, s_cols });
            if (packed_bits % in != 0 or in % s_cols != 0) {
                return invalidQuantParams("fp geometry mismatch (w_cols={d}, s_cols={d}, in_dim={d})", .{ w_cols, s_cols, in });
            }
            const bits = packed_bits / in;
            const gs = in / s_cols;
            const mode = fpQuantModeFor(bits, gs) orelse {
                return invalidQuantParams("unsupported fp quant (bits={d}, gs={d}, w_cols={d}, s_cols={d}, in_dim={d})", .{ bits, gs, w_cols, s_cols, in });
            };
            if (config.quant_mode != .affine and bits == config.quant_bits and gs == config.quant_group_size) {
                return .{ .bits = config.quant_bits, .group_size = config.quant_group_size, .mode = config.quant_mode };
            }
            return .{ .bits = @intCast(bits), .group_size = @intCast(gs), .mode = mode };
        }
        if (packed_bits % s_cols != 0) {
            return invalidQuantParams("fp w_cols*32 ({d}) not divisible by s_cols ({d})", .{ packed_bits, s_cols });
        }
        const ratio = packed_bits / s_cols;
        if (config.quant_mode != .affine and fpQuantModeFor(config.quant_bits, config.quant_group_size) != config.quant_mode) {
            return invalidQuantParams("invalid config fp quant (mode={s}, bits={d}, gs={d})", .{ @tagName(config.quant_mode), config.quant_bits, config.quant_group_size });
        }
        // Unhinted fp tensor: ratio uniquely identifies mxfp4 (4*32) or mxfp8 (8*32) regardless of config default.
        if (ratio == 4 * 32) return .{ .bits = 4, .group_size = 32, .mode = .mxfp4 };
        if (ratio == 8 * 32) return .{ .bits = 8, .group_size = 32, .mode = .mxfp8 };
        return invalidQuantParams("invalid fp ratio={d} (w_cols={d}, s_cols={d})", .{ ratio, w_cols, s_cols });
    }

    if (!floatDtypeTable(sc_dtype)) {
        return invalidQuantParams("unsupported scales dtype={s} (w_cols={d}, s_cols={d})", .{ @tagName(sc_dtype), w_cols, s_cols });
    }

    // Float scales → affine quantization.
    if (in_dim) |in| {
        if (in == 0) return invalidQuantParams("zero in_dim for affine weight (w_cols={d}, s_cols={d})", .{ w_cols, s_cols });
        const geom = expert_quant_mod.affineGeomFromShapes(w_cols, s_cols, in) orelse {
            return invalidQuantParams("invalid affine geometry (w_cols={d}, s_cols={d}, in_dim={d})", .{ w_cols, s_cols, in });
        };
        return .{ .bits = geom.bits, .group_size = geom.group_size, .mode = .affine };
    }

    if (config.quant_mode == .affine) {
        return solveAffineUnhinted(w_cols, s_cols, config.quant_group_size);
    }

    // Affine override inside a non-affine (mxfp4/mxfp8) model, unhinted: prefer mlx-lm's override gs=64.
    return solveAffineUnhinted(w_cols, s_cols, 64);
}

pub fn getWeightFmt(weights: *const Weights, buf: *[256]u8, comptime fmt: []const u8, prefix: []const u8) error{ MissingWeight, NameTooLong }!mlx.mlx_array {
    const name = try fmtName(buf, fmt, .{prefix});
    return weights.get(name) orelse {
        log.err("MISSING WEIGHT: {s}\n", .{name});
        return error.MissingWeight;
    };
}

/// The 4-expert 128x128 pack the synthetic switch_mlp binds answer to.
fn exl3SwitchBankConfig(rate: expert_exl3.Rate) ModelConfig {
    return .{
        .expert_layout = .exl3_k4,
        .expert_quant_rate = rate,
        .num_experts = 4,
        .hidden_size = 128,
        .moe_intermediate_size = 128,
    };
}

/// Bind an EXL3 switch_mlp bank whose three trellises carry `trellis`, against
/// a config that names `rate`.
fn bindExl3SwitchBank(st: mlx.mlx_stream, trellis: []const c_int, rate: expert_exl3.Rate) !SwitchMlpBank {
    var w = Weights.init(std.testing.allocator);
    defer w.deinit();
    const scales = [_]c_int{ 4, 128 };
    for ([_][]const u8{ "gate", "up", "down" }) |proj| {
        for ([_]struct { leaf: []const u8, dtype: mlx.mlx_dtype, shape: []const c_int }{
            .{ .leaf = "trellis", .dtype = .uint16, .shape = trellis },
            .{ .leaf = "suh", .dtype = .float16, .shape = &scales },
            .{ .leaf = "svh", .dtype = .float16, .shape = &scales },
        }) |part| {
            var tbuf: [96]u8 = undefined;
            const key = try std.fmt.bufPrint(&tbuf, "language_model.mtp.layers.0.mlp.switch_mlp.{s}_proj.{s}", .{ proj, part.leaf });
            var arr = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&arr, part.shape.ptr, @intCast(part.shape.len), part.dtype, st));
            try w.map.put(try w.allocator.dupe(u8, key), arr);
        }
    }
    var buf: [256]u8 = undefined;
    const config = exl3SwitchBankConfig(rate);
    return loadSwitchMlpBank(&w, &buf, "language_model.mtp", 0, true, &config, mlx.gpuStream());
}

/// `{prefix}.{base}.{suffix}` with a RUNTIME base — the embedding table's name
/// is the checkpoint's (embed_tokens / word_embeddings / embed / embeddings)
/// and its three lookups must agree, which a comptime format can't express
/// without repeating the arch chain per suffix.
pub fn getNamedWeight(weights: *const Weights, buf: *[256]u8, prefix: []const u8, base: []const u8, suffix: []const u8) ?mlx.mlx_array {
    const name = std.fmt.bufPrint(buf, "{s}.{s}.{s}", .{ prefix, base, suffix }) catch return null;
    return weights.get(name);
}

pub fn getWeightFmtOpt(weights: *const Weights, buf: *[256]u8, comptime fmt: []const u8, prefix: []const u8) ?mlx.mlx_array {
    const name = std.fmt.bufPrint(buf, fmt, .{prefix}) catch return null;
    return weights.get(name);
}

pub fn getLayerWeightOpt(weights: *const Weights, buf: *[256]u8, prefix: []const u8, layer: u32, suffix: []const u8) ?mlx.mlx_array {
    const name = std.fmt.bufPrint(buf, "{s}.layers.{d}.{s}", .{ prefix, layer, suffix }) catch return null;
    return weights.get(name);
}

pub fn getLayerWeight(weights: *const Weights, buf: *[256]u8, prefix: []const u8, layer: u32, suffix: []const u8) error{ MissingWeight, NameTooLong }!mlx.mlx_array {
    const name = try fmtName(buf, "{s}.layers.{d}.{s}", .{ prefix, layer, suffix });
    return weights.get(name) orelse {
        log.err("MISSING WEIGHT: {s}\n", .{name});
        return error.MissingWeight;
    };
}

/// How a projection's `.scales` and `.biases` are read when the pack stores it affine.
pub const ScalePolicy = enum {
    /// The weight is required; scales and biases are optional (a dense bf16 weight has neither).
    optional,
    /// Scales and biases follow the model's quantization (`quant_bits`, `quant_mode`).
    by_config,
    /// The whole projection may be absent (a shared expert a checkpoint dropped).
    absent_ok,
};

/// The trellis projections a layer set holds, and how many of them ride a stacked launch.
pub const TrunkCounts = struct {
    banks: usize = 0,
    stacks: usize = 0,

    fn add(self: *TrunkCounts, w: anytype) void {
        const T = @TypeOf(w.*);
        inline for (comptime structFields(T)) |field| {
            if (comptime field.type == Linear and !@hasField(T, field.name ++ "_w")) {
                if (trunk_stq.isStq(@field(w, field.name).weight())) self.banks += 1;
            } else if (comptime field.type == mlx.mlx_array and std.mem.endsWith(u8, field.name, "_w") and !std.mem.startsWith(u8, field.name, "switch_")) {
                // `switch_*_w` are the routed experts' banks, not trunk projections.
                if (trunk_stq.isStq(@field(w, field.name))) self.banks += 1;
            } else if (comptime field.type == ?trunk_stq.Shared) {
                if (@field(w, field.name) != null) self.stacks += 1;
            }
        }
    }

    pub fn of(layers: []const MoeLayerWeights) TrunkCounts {
        var c: TrunkCounts = .{};
        for (layers) |*lw| {
            switch (lw.attn) {
                inline else => |*w| c.add(w),
            }
            switch (lw.mlp) {
                inline else => |*w| c.add(w),
            }
        }
        return c;
    }
};

/// Stacks the trellis projections `parts` (loaded from layer `layer`'s `bases`) that read one input, and drops the stored
/// banks from `weights`; null, with nothing changed, when the pack stores any of them another way.
pub fn stackProjs(
    weights: *Weights,
    config: *const ModelConfig,
    layer: u32,
    comptime bases: []const []const u8,
    parts: []const *trunk_stq.Triple,
    owned_bf16: *std.ArrayList(mlx.mlx_array),
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
) !?trunk_stq.Shared {
    var name: [256]u8 = undefined;
    inline for (bases) |base| {
        _ = try fmtName(&name, "{s}.layers.{d}." ++ base, .{ config.weight_prefix, layer });
    }
    const stack = (try trunk_stq.fuse(parts, owned_bf16, allocator, s)) orelse return null;
    inline for (bases) |base| {
        trunk_stq.drop(weights, try fmtName(&name, "{s}.layers.{d}." ++ base, .{ config.weight_prefix, layer }));
    }
    return stack;
}

/// One layer projection `<layer>.<base>`: the trellis bank a pack stores as `<base>.{trellis,suh,svh}` under `trunk_quant`
/// (`trunk_stq`), else its affine or dense triple `<base>.{weight,scales,biases}`.
pub fn layerProj(
    weights: *const Weights,
    buf: *[256]u8,
    config: *const ModelConfig,
    layer: u32,
    comptime base: []const u8,
    comptime policy: ScalePolicy,
    owned_bf16: *std.ArrayList(mlx.mlx_array),
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
) !trunk_stq.Triple {
    const prefix = config.weight_prefix;
    var name: [256]u8 = undefined;
    const full = try fmtName(&name, "{s}.layers.{d}." ++ base, .{ prefix, layer });
    if (try trunk_stq.load(weights, full, config.trunk_quant, owned_bf16, allocator, s)) |bank| return bank;
    return switch (policy) {
        .optional => .{
            .w = try getLayerWeight(weights, buf, prefix, layer, base ++ ".weight"),
            .s = getLayerWeightOpt(weights, buf, prefix, layer, base ++ ".scales") orelse mlx.mlx_array_new(),
            .b = getLayerWeightOpt(weights, buf, prefix, layer, base ++ ".biases") orelse mlx.mlx_array_new(),
        },
        .by_config => blk: {
            const w = try getLayerWeight(weights, buf, prefix, layer, base ++ ".weight");
            const dt = mlx.mlx_array_dtype(w);
            if (dt == .bfloat16 or dt == .float16 or dt == .float32) {
                break :blk .{ .w = w, .s = mlx.mlx_array_new(), .b = mlx.mlx_array_new() };
            }
            break :blk .{
                .w = w,
                .s = try getLayerScaleOrEmpty(weights, buf, prefix, layer, base ++ ".scales", config.quant_bits),
                .b = try getLayerBias(weights, buf, prefix, layer, base ++ ".biases", config),
            };
        },
        .absent_ok => .{
            .w = getLayerWeightOpt(weights, buf, prefix, layer, base ++ ".weight") orelse mlx.mlx_array_new(),
            .s = getLayerWeightOpt(weights, buf, prefix, layer, base ++ ".scales") orelse mlx.mlx_array_new(),
            .b = getLayerWeightOpt(weights, buf, prefix, layer, base ++ ".biases") orelse mlx.mlx_array_new(),
        },
    };
}

pub const SwitchMlpBank = struct {
    ragged: ?sushi_exl3.Ragged = null,
    gate_w: mlx.mlx_array,
    gate_s: mlx.mlx_array,
    gate_b: mlx.mlx_array,
    up_w: mlx.mlx_array,
    up_s: mlx.mlx_array,
    up_b: mlx.mlx_array,
    down_w: mlx.mlx_array,
    down_s: mlx.mlx_array,
    down_b: mlx.mlx_array,
};

/// Single O(T) layer-bucketed index of `{prefix}.layers.{L}.mlp.switch_mlp.{suffix}` tensors in `weights.map`.
/// Eliminates repeated O(L * T) full map scans across MoE layers in `loadSwitchMlpBankIndexed`.
pub const Exl3LayerIndex = struct {
    pub const EntryRef = struct {
        key: []const u8,
        suffix: []const u8,
    };

    allocator: std.mem.Allocator,
    buckets: std.AutoHashMapUnmanaged(u32, std.ArrayList(EntryRef)) = .empty,

    pub fn build(allocator: std.mem.Allocator, weights: *const Weights, prefix: []const u8) !Exl3LayerIndex {
        var self: Exl3LayerIndex = .{ .allocator = allocator };
        errdefer self.deinit();
        const layers_mid = ".layers.";
        const switch_mid = ".mlp.switch_mlp.";
        var it = weights.map.keyIterator();
        while (it.next()) |key_ptr| {
            const key = key_ptr.*;
            if (!std.mem.startsWith(u8, key, prefix)) continue;
            const after_prefix = key[prefix.len..];
            if (!std.mem.startsWith(u8, after_prefix, layers_mid)) continue;
            const after_layers = after_prefix[layers_mid.len..];
            const dot = std.mem.indexOfScalar(u8, after_layers, '.') orelse continue;
            const num_str = after_layers[0..dot];
            // Match exact canonical `{d}` formatting (no leading sign, no leading zeros unless "0").
            if (num_str.len == 0 or num_str[0] < '0' or num_str[0] > '9' or (num_str.len > 1 and num_str[0] == '0')) continue;
            const rest = after_layers[dot..];
            if (!std.mem.startsWith(u8, rest, switch_mid)) continue;
            const layer = std.fmt.parseInt(u32, num_str, 10) catch continue;
            const suffix = rest[switch_mid.len..];
            const gop = try self.buckets.getOrPut(allocator, layer);
            if (!gop.found_existing) gop.value_ptr.* = .empty;
            try gop.value_ptr.append(allocator, .{ .key = key, .suffix = suffix });
        }
        return self;
    }

    pub fn deinit(self: *Exl3LayerIndex) void {
        var it = self.buckets.valueIterator();
        while (it.next()) |list| list.deinit(self.allocator);
        self.buckets.deinit(self.allocator);
    }

    pub fn layerEntries(self: *const Exl3LayerIndex, layer: u32) []const EntryRef {
        const list = self.buckets.get(layer) orelse return &.{};
        return list.items;
    }
};

fn addExl3SwitchEntry(
    plan: *sushi_exl3.GroupLayout,
    groups: *[sushi_exl3.group_layout.max_groups]sushi_exl3.Bank,
    matched_ptrs: *[sushi_exl3.group_layout.max_groups][3][3]?*mlx.mlx_array,
    suffix: []const u8,
    value_ptr: *mlx.mlx_array,
) !void {
    const arr = value_ptr.*;
    const shape = mlx.getShape(arr);
    if (shape.len > 4) return error.Exl3TrellisGeometry;
    var dims: [4]u64 = undefined;
    for (shape, 0..) |d, i| {
        if (d <= 0) return error.Exl3TrellisGeometry;
        dims[i] = @intCast(d);
    }
    const name = plan.add(suffix, dims[0..shape.len], switch (mlx.mlx_array_dtype(arr)) {
        .uint16 => .u16,
        .float16 => .f16,
        else => .other,
    }) catch |err| {
        if (err == error.Exl3GroupGeometry) return error.Exl3TrellisGeometry;
        return err;
    };
    const bank = &groups[name.group];
    const proj = switch (name.projection) {
        0 => &bank.gate,
        1 => &bank.up,
        else => &bank.down,
    };
    switch (name.part) {
        0 => proj.trellis = arr,
        1 => proj.suh = arr,
        else => proj.svh = arr,
    }
    matched_ptrs[name.group][name.projection][name.part] = value_ptr;
}

/// A trellis the EXL3 kernels can decode AND the memory plan can price:
/// `[E, in/16, out/16, n]` at a rate the CONFIG's bill covers. Decode reads n
/// off the tensor and a layer may carry fewer bits than the pack's widest — a
/// wider one under-bills, and an under-bill here is an uncatchable Metal OOM.
pub fn loadSwitchMlpBank(weights: *const Weights, buf: *[256]u8, prefix: []const u8, layer: u32, exl3: bool, config: *const ModelConfig, s: mlx.mlx_stream) !SwitchMlpBank {
    return loadSwitchMlpBankIndexed(weights, buf, prefix, layer, exl3, config, s, null);
}

/// Like `loadSwitchMlpBank`, using a prebuilt `Exl3LayerIndex` (when non-null) to avoid scanning
/// all of `weights.map` per layer, and updating grouped views directly from captured value pointers.
pub fn loadSwitchMlpBankIndexed(weights: *const Weights, buf: *[256]u8, prefix: []const u8, layer: u32, exl3: bool, config: *const ModelConfig, s: mlx.mlx_stream, exl3_index: ?*const Exl3LayerIndex) !SwitchMlpBank {
    if (exl3) {
        // The experts' own width (`expertGeometry`): Hy4-Flash's run in a latent narrower than the model.
        var plan = sushi_exl3.GroupLayout.init(config.expertGeometry().hidden, config.moe_intermediate_size, config.expert_quant_rate);
        plan.rates = config.expert_quant_rates;
        var groups: [sushi_exl3.group_layout.max_groups]sushi_exl3.Bank = undefined;
        var matched_ptrs: [sushi_exl3.group_layout.max_groups][3][3]?*mlx.mlx_array = @splat(@splat(@splat(null)));
        if (exl3_index) |idx| {
            for (idx.layerEntries(layer)) |ref| {
                const val_ptr = weights.map.getPtr(ref.key) orelse continue;
                try addExl3SwitchEntry(&plan, &groups, &matched_ptrs, ref.suffix, val_ptr);
            }
        } else {
            var start_buf: [256]u8 = undefined;
            const start = try std.fmt.bufPrint(&start_buf, "{s}.layers.{d}.mlp.switch_mlp.", .{ prefix, layer });
            var it = weights.map.iterator();
            while (it.next()) |entry| {
                if (!std.mem.startsWith(u8, entry.key_ptr.*, start)) continue;
                try addExl3SwitchEntry(&plan, &groups, &matched_ptrs, entry.key_ptr.*[start.len..], entry.value_ptr);
            }
        }
        const router = getLayerWeightOpt(weights, buf, prefix, layer, "mlp.gate.weight");
        var experts = config.num_experts;
        if (router) |r| {
            const sh = mlx.getShape(r);
            if (sh.len != 2 or sh[0] <= 0) return error.Exl3RouterWidthMismatch;
            experts = @intCast(sh[0]);
        }
        try plan.finish(experts, config.num_experts_per_tok, config.expert_streaming, config.num_experts);
        if (config.moe_n_group > 1 and (plan.grouped.? or experts != config.num_experts)) return error.Exl3RouterGroupsUnsupported;
        var ragged: ?sushi_exl3.Ragged = null;
        if (plan.grouped.?) {
            // A Cooler load's storage is owned regions, never an op's result in the engine's pool.
            const cooler = mlx.engine.isStream(s);
            const Sources = @TypeOf(matched_ptrs);
            const Drop = struct {
                fn group(ctx: ?*anyopaque, g: usize) void {
                    const sources: *Sources = @ptrCast(@alignCast(ctx.?));
                    for (sources[g]) |proj| for (proj) |ptr| {
                        const value = ptr orelse continue;
                        _ = mlx.mlx_array_free(value.*);
                        // Keep the map valid through partial failure and later view installation.
                        value.* = .{ .ctx = null };
                    };
                }
            };
            ragged = if (cooler)
                try @import("owned_weights.zig").raggedOwned(s, groups[0..plan.count], config.expert_tile_order, .{
                    .ctx = &matched_ptrs,
                    .run = Drop.group,
                })
            else
                try sushi_exl3.Ragged.init(s, groups[0..plan.count]);
            errdefer ragged.?.deinit();
            if (cooler and layer % 4 == 3) {
                @import("metal.zig").commitResident();
                model_weights.scheduleAsyncPin();
            }
            // Preserve each key as a view of its group in the combined bank.
            for (0..plan.count) |g_idx| {
                const bank = ragged.?.views[g_idx];
                const projs = [3]@TypeOf(bank.gate){ bank.gate, bank.up, bank.down };
                for (projs, 0..) |proj, p_idx| {
                    const parts = [3]mlx.mlx_array{ proj.trellis, proj.suh, proj.svh };
                    for (parts, 0..) |part, part_idx| {
                        const val_ptr = matched_ptrs[g_idx][p_idx][part_idx] orelse continue;
                        var view = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(view);
                        try mlx.check(mlx.mlx_array_set(&view, part));
                        _ = mlx.mlx_array_free(val_ptr.*);
                        val_ptr.* = view;
                    }
                }
            }
        }
        const g = if (ragged) |rb| rb.views[0] else groups[0];
        return .{
            .gate_w = g.gate.trellis,
            .gate_s = g.gate.suh,
            .gate_b = g.gate.svh,
            .up_w = g.up.trellis,
            .up_s = g.up.suh,
            .up_b = g.up.svh,
            .down_w = g.down.trellis,
            .down_s = g.down.suh,
            .down_b = g.down.svh,
            .ragged = ragged,
        };
    }
    return .{
        .gate_w = try getLayerWeight(weights, buf, prefix, layer, "mlp.switch_mlp.gate_proj.weight"),
        .gate_s = getLayerWeightOpt(weights, buf, prefix, layer, "mlp.switch_mlp.gate_proj.scales") orelse mlx.mlx_array_new(),
        .gate_b = getLayerWeightOpt(weights, buf, prefix, layer, "mlp.switch_mlp.gate_proj.biases") orelse mlx.mlx_array_new(),
        .up_w = try getLayerWeight(weights, buf, prefix, layer, "mlp.switch_mlp.up_proj.weight"),
        .up_s = getLayerWeightOpt(weights, buf, prefix, layer, "mlp.switch_mlp.up_proj.scales") orelse mlx.mlx_array_new(),
        .up_b = getLayerWeightOpt(weights, buf, prefix, layer, "mlp.switch_mlp.up_proj.biases") orelse mlx.mlx_array_new(),
        .down_w = try getLayerWeight(weights, buf, prefix, layer, "mlp.switch_mlp.down_proj.weight"),
        .down_s = getLayerWeightOpt(weights, buf, prefix, layer, "mlp.switch_mlp.down_proj.scales") orelse mlx.mlx_array_new(),
        .down_b = getLayerWeightOpt(weights, buf, prefix, layer, "mlp.switch_mlp.down_proj.biases") orelse mlx.mlx_array_new(),
    };
}

/// Fetch a quantization scale/bias tensor, tolerant of dense bf16 models.
/// quant_bits == 0 ⇒ dense bf16 (no .scales/.biases exist anywhere) ⇒ return a
/// null-ctx array, which downstream code (qmatmulBits, gatherExpertMm, append
/// guards) reads as "this weight is plain bf16". quant_bits > 0 ⇒ a genuinely
/// quantized model, so fetch mandatorily — a missing scale stays a clear
/// MISSING WEIGHT error rather than silently degrading to a dense path.
pub fn getLayerScaleOrEmpty(weights: *const Weights, buf: *[256]u8, prefix: []const u8, layer: u32, suffix: []const u8, quant_bits: u32) error{ MissingWeight, NameTooLong }!mlx.mlx_array {
    if (quant_bits == 0) return mlx.mlx_array_new();
    return try getLayerWeight(weights, buf, prefix, layer, suffix);
}

/// Split a native fused QKV projection whose value width is independent of its
/// key width. MiMo's `[q | k | v]` rows are `[nq*hd | nkv*hd | nkv*vhd]`;
/// `splitFusedQkvRows` remains the symmetric compatibility wrapper.
pub fn splitFusedQkvAsymRows(
    arr: mlx.mlx_array,
    q_rows: u32,
    k_rows: u32,
    v_rows: u32,
    transpose: bool,
    owned: *std.ArrayList(mlx.mlx_array),
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
) ![3]mlx.mlx_array {
    if (arr.ctx == null) return .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    const shape = mlx.getShape(arr);
    const total_rows = std.math.add(u32, q_rows, std.math.add(u32, k_rows, v_rows) catch return error.BadFusedQkvShape) catch return error.BadFusedQkvShape;
    if (shape.len != 2 or shape[0] != @as(c_int, @intCast(total_rows))) return error.BadFusedQkvShape;
    const bounds = [_]c_int{ 0, @intCast(q_rows), @intCast(q_rows + k_rows), shape[0] };
    var out: [3]mlx.mlx_array = undefined;
    for (0..3) |i| {
        const start = [_]c_int{ bounds[i], 0 };
        const stop = [_]c_int{ bounds[i + 1], shape[1] };
        const strides = [_]c_int{ 1, 1 };
        var view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_slice(&view, arr, &start, 2, &stop, 2, &strides, 2, s));
        var part = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(part);
        if (transpose) {
            part = try transposeBf16Weight(view, s);
        } else {
            try mlx.check(mlx.mlx_contiguous(&part, view, false, s));
        }
        try owned.append(allocator, part);
        out[i] = part;
    }
    return out;
}

pub fn getLayerBias(weights: *const Weights, buf: *[256]u8, prefix: []const u8, layer: u32, suffix: []const u8, config: *const ModelConfig) error{ MissingWeight, NameTooLong }!mlx.mlx_array {
    if (config.quant_bits == 0) return mlx.mlx_array_new();
    if (config.quant_mode.hasBiases()) return try getLayerWeight(weights, buf, prefix, layer, suffix);
    return getLayerWeightOpt(weights, buf, prefix, layer, suffix) orelse mlx.mlx_array_new();
}

test "initHost names its arch from birth without GPU scalar allocations or cells" {
    try mlx.requireGpu();
    const registry = @import("arch/registry.zig");
    const tag = registry.ofModelType("deepseek_v41") orelse return error.SkipZigTest;
    var shell = try Trunk.initHost(std.testing.allocator, .{ .model_type = "deepseek_v41" }, mlx.gpuStream());
    defer shell.deinit();
    try std.testing.expectEqual(tag, std.meta.activeTag(registry.handleOf(&shell)));
    try std.testing.expect(shell.scalars.half.ctx == null);
    try std.testing.expect(shell.scalars.one.ctx == null);
    try std.testing.expect(shell.cells.bits_cache == null);
    try std.testing.expect(shell.cells.consts == null);
}

/// [E, out, in] affine-4/g64 expert bank — the stand-in for a streamed MXFP4
/// slab, which reaches the same quantized arms through the routing override.
fn imxQuantBank(s: mlx.mlx_stream, alloc: std.mem.Allocator, rnd: std.Random, e: c_int, out_dim: c_int, in_dim: c_int, owned: *std.ArrayList(mlx.mlx_array)) ![3]mlx.mlx_array {
    const buf = try alloc.alloc(f32, @intCast(e * out_dim * in_dim));
    defer alloc.free(buf);
    for (buf) |*v| v.* = (rnd.float(f32) - 0.5) * 0.4;
    const a32 = try mlx.newData(buf.ptr, &[_]c_int{ e, out_dim, in_dim }, .float32);
    defer _ = mlx.mlx_array_free(a32);
    var bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bf);
    try mlx.check(mlx.mlx_astype(&bf, a32, .bfloat16, s));
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(&triple, bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
    var out: [3]mlx.mlx_array = undefined;
    for (&out, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, triple, i));
        try owned.append(alloc, a.*);
    }
    return out;
}

test "floatDtypeTable: float tables are dense, packed/quantized ones are not" {
    try std.testing.expect(floatDtypeTable(.bfloat16));
    try std.testing.expect(floatDtypeTable(.float16));
    try std.testing.expect(floatDtypeTable(.float32));
    try std.testing.expect(!floatDtypeTable(.uint32)); // packed affine quant
    try std.testing.expect(!floatDtypeTable(.uint8)); // fp8-encoded scales/modes
    try std.testing.expect(!floatDtypeTable(.int32));
}

test "a missing weight is a load ERROR, not a process exit (issue #217)" {
    var w = model_weights.Weights.init(std.testing.allocator);
    defer w.deinit();
    var buf: [256]u8 = undefined;
    try std.testing.expectError(error.MissingWeight, getLayerWeight(&w, &buf, "model", 0, "mlp.w1.weight"));
    try std.testing.expectError(error.MissingWeight, getWeightFmt(&w, &buf, "{s}.norm.weight", "model"));
}

test "layer_weights: oversized weight names return NameTooLong or null instead of panicking" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const alloc = testing.allocator;
    var w = model_weights.Weights.init(alloc);
    defer w.deinit();
    var owned: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (owned.items) |a| _ = mlx.mlx_array_free(a);
        owned.deinit(alloc);
    }

    const long_prefix_arr: [300]u8 = @splat('a');
    const long_prefix: []const u8 = &long_prefix_arr;
    var buf: [256]u8 = undefined;

    try testing.expectError(error.NameTooLong, getLayerWeight(&w, &buf, long_prefix, 0, "mlp.w1.weight"));
    try testing.expectError(error.NameTooLong, getWeightFmt(&w, &buf, "{s}.norm.weight", long_prefix));
    try testing.expect(getLayerWeightOpt(&w, &buf, long_prefix, 0, "mlp.w1.weight") == null);
    try testing.expect(getWeightFmtOpt(&w, &buf, "{s}.norm.weight", long_prefix) == null);
    try testing.expect(getNamedWeight(&w, &buf, long_prefix, "embed_tokens", "weight") == null);
    try testing.expectError(error.NameTooLong, weightTriple(&w, long_prefix, &owned, alloc, s));

    const cfg: ModelConfig = .{ .weight_prefix = long_prefix };
    try testing.expectError(error.NameTooLong, loadHcWeights(&w, &cfg, long_prefix, true, 4, 16, &owned, alloc, s));
    try testing.expectError(error.NameTooLong, loadPleWeights(&w, &buf, long_prefix, 0, 4, 16, &owned, alloc, s));
    try testing.expectError(error.NameTooLong, layerProj(&w, &buf, &cfg, 0, "self_attn.q_proj", .optional, &owned, alloc, s));
    try testing.expectError(error.NameTooLong, stackProjs(&w, &cfg, 0, &.{"self_attn.q_proj"}, &.{}, &owned, alloc, s));
}

test "exl3 MTP switch_mlp binds restacked trellis/suh/svh under the head prefix" {
    const t = std.testing;
    const s = mlx.gpuStream();
    const put = struct {
        fn add(w: *Weights, name: []const u8, dtype: mlx.mlx_dtype, shape: []const c_int, st: mlx.mlx_stream) !void {
            var arr = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&arr, shape.ptr, @intCast(shape.len), dtype, st));
            try w.map.put(try w.allocator.dupe(u8, name), arr);
        }
    }.add;
    var w = Weights.init(t.allocator);
    defer w.deinit();
    const trellis = [_]c_int{ 4, 8, 8, 64 };
    const suh = [_]c_int{ 4, 128 };
    const svh = [_]c_int{ 4, 128 };
    for ([_][]const u8{ "gate", "up", "down" }) |proj| {
        var tbuf: [96]u8 = undefined;
        const tk = try std.fmt.bufPrint(&tbuf, "language_model.mtp.layers.0.mlp.switch_mlp.{s}_proj.trellis", .{proj});
        try put(&w, tk, .uint16, &trellis, s);
        const sk = try std.fmt.bufPrint(&tbuf, "language_model.mtp.layers.0.mlp.switch_mlp.{s}_proj.suh", .{proj});
        try put(&w, sk, .float16, &suh, s);
        const vk = try std.fmt.bufPrint(&tbuf, "language_model.mtp.layers.0.mlp.switch_mlp.{s}_proj.svh", .{proj});
        try put(&w, vk, .float16, &svh, s);
    }
    var buf: [256]u8 = undefined;
    const config = exl3SwitchBankConfig(.{ .n = 64 });
    const bank = try loadSwitchMlpBank(&w, &buf, "language_model.mtp", 0, true, &config, mlx.gpuStream());
    try t.expectEqual(@as(usize, 4), mlx.getShape(bank.gate_w).len);
    try t.expectEqual(@as(c_int, 4), mlx.getShape(bank.gate_w)[0]);
    try t.expectEqual(mlx.mlx_dtype.uint16, mlx.mlx_array_dtype(bank.gate_w));
    try t.expectEqual(mlx.mlx_dtype.float16, mlx.mlx_array_dtype(bank.gate_s));
    try t.expectEqual(mlx.mlx_dtype.float16, mlx.mlx_array_dtype(bank.gate_b));
    try t.expectEqualSlices(c_int, mlx.getShape(bank.gate_w), mlx.getShape(bank.up_w));
    try t.expectEqualSlices(c_int, mlx.getShape(bank.down_s), mlx.getShape(bank.gate_s));
}

test "exl3 MTP switch_mlp refuses a missing restacked tensor by MissingWeight" {
    const t = std.testing;
    const s = mlx.gpuStream();
    const put = struct {
        fn add(w: *Weights, name: []const u8, dtype: mlx.mlx_dtype, shape: []const c_int, st: mlx.mlx_stream) !void {
            var arr = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&arr, shape.ptr, @intCast(shape.len), dtype, st));
            try w.map.put(try w.allocator.dupe(u8, name), arr);
        }
    }.add;
    var w = Weights.init(t.allocator);
    defer w.deinit();
    const trellis = [_]c_int{ 4, 8, 8, 64 };
    const svh = [_]c_int{ 4, 128 };
    for ([_][]const u8{ "gate", "up", "down" }) |proj| {
        var tbuf: [96]u8 = undefined;
        const tk = try std.fmt.bufPrint(&tbuf, "language_model.mtp.layers.0.mlp.switch_mlp.{s}_proj.trellis", .{proj});
        try put(&w, tk, .uint16, &trellis, s);
        const vk = try std.fmt.bufPrint(&tbuf, "language_model.mtp.layers.0.mlp.switch_mlp.{s}_proj.svh", .{proj});
        try put(&w, vk, .float16, &svh, s);
    }
    var buf: [256]u8 = undefined;
    const config = exl3SwitchBankConfig(.{ .n = 64 });
    try t.expectError(error.MissingWeight, loadSwitchMlpBank(&w, &buf, "language_model.mtp", 0, true, &config, mlx.gpuStream()));
}

test "exl3 a trellis the kernels cannot decode refuses at load" {
    const t = std.testing;
    const s = mlx.gpuStream();
    _ = try bindExl3SwitchBank(s, &[_]c_int{ 4, 8, 8, 48 }, .{ .n = 48 });
    _ = try bindExl3SwitchBank(s, &[_]c_int{ 4, 8, 8, 40 }, .{ .n = 40 });
    _ = try bindExl3SwitchBank(s, &[_]c_int{ 4, 8, 8, 44 }, .{ .n = 44 });
    try t.expectError(error.Exl3TrellisGeometry, bindExl3SwitchBank(s, &[_]c_int{ 4, 8, 8, 130 }, .{ .n = 130 }));
    try t.expectError(error.Exl3TrellisGeometry, bindExl3SwitchBank(s, &[_]c_int{ 4, 8, 8, 14 }, .{ .n = 14 }));
    try t.expectError(error.Exl3TrellisGeometry, bindExl3SwitchBank(s, &[_]c_int{ 4, 8, 8, 41 }, .{ .n = 41 }));
    try t.expectError(error.Exl3TrellisGeometry, bindExl3SwitchBank(s, &[_]c_int{ 4, 8, 64 }, .{ .n = 64 }));
}

test "exl3 a trellis the config's rate or expert geometry does not name refuses at load" {
    const t = std.testing;
    const s = mlx.gpuStream();
    // The streaming bill prices n from the config, so a shard WIDER than the
    // config names must never load; a narrower one is over-billed, not wrong.
    try t.expectError(error.Exl3TrellisGeometry, bindExl3SwitchBank(s, &[_]c_int{ 4, 8, 8, 48 }, .{ .n = 40 }));
    _ = try bindExl3SwitchBank(s, &[_]c_int{ 4, 8, 8, 40 }, .{ .n = 48 });
    try t.expectError(error.Exl3TrellisGeometry, bindExl3SwitchBank(s, &[_]c_int{ 8, 8, 8, 64 }, .{ .n = 64 }));
    try t.expectError(error.Exl3TrellisGeometry, bindExl3SwitchBank(s, &[_]c_int{ 4, 4, 8, 64 }, .{ .n = 64 }));
    try t.expectError(error.Exl3TrellisGeometry, bindExl3SwitchBank(s, &[_]c_int{ 4, 8, 16, 64 }, .{ .n = 64 }));
    _ = try bindExl3SwitchBank(s, &[_]c_int{ 4, 8, 8, 64 }, .{ .n = 64 });
}

test "affineParamsFromGeometry: exact per-weight solve for off-config sidecar quants" {
    // Real geometries from the stamsam 35B-A3B MTP sidecar over a 4-bit/gs-64
    // affine trunk: q_proj 5-bit/gs-128, v_proj 6-bit/gs-128, shared expert
    // 8-bit/gs-128, switch experts 4-bit/gs-64. The old config-gs detection
    // (detectQuantBits with gs 64) returns garbage for the gs-128 tensors.
    const s = mlx.gpuStream();
    const H = 2048; // sidecar hidden

    const mk = struct {
        fn arr(shape: []const c_int, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            var a = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(a);
            try mlx.check(mlx.mlx_zeros(&a, shape.ptr, shape.len, dt, st));
            return a;
        }
    };

    // q_proj: w [8192, 320] u32, scales [8192, 16] bf16 → 5-bit / gs 128.
    const wq = try mk.arr(&.{ 8192, 320 }, .uint32, s);
    defer _ = mlx.mlx_array_free(wq);
    const sq = try mk.arr(&.{ 8192, 16 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(sq);
    const qp_q = affineParamsFromGeometry(wq, sq, H) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u32, 5), qp_q.bits);
    try testing.expectEqual(@as(u32, 128), qp_q.group_size);

    // v_proj: w [512, 384] u32, scales [512, 16] bf16 → 6-bit / gs 128.
    const wv = try mk.arr(&.{ 512, 384 }, .uint32, s);
    defer _ = mlx.mlx_array_free(wv);
    const sv = try mk.arr(&.{ 512, 16 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(sv);
    const qp_v = affineParamsFromGeometry(wv, sv, H) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u32, 6), qp_v.bits);
    try testing.expectEqual(@as(u32, 128), qp_v.group_size);

    // Switch experts (3D): w [256, 512, 256] u32, scales [256, 512, 32] bf16
    // → 4-bit / gs 64 (trunk-standard — must still solve).
    const we = try mk.arr(&.{ 256, 512, 256 }, .uint32, s);
    defer _ = mlx.mlx_array_free(we);
    const se = try mk.arr(&.{ 256, 512, 32 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(se);
    const qp_e = affineParamsFromGeometry(we, se, H) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u32, 4), qp_e.bits);
    try testing.expectEqual(@as(u32, 64), qp_e.group_size);

    // Degenerate: bits wouldn't divide exactly → null (caller falls back).
    const qp_bad = affineParamsFromGeometry(wq, sq, 3000);
    try testing.expect(qp_bad == null);

    // And through computeQuantParams on an AFFINE gs-64 config: the hinted
    // exact solve must WIN over the config group size (pre-fix this returned
    // bits 10 / gs 64 for the q_proj geometry).
    var cfg = ModelConfig{};
    cfg.quant_bits = 4;
    cfg.quant_group_size = 64;
    cfg.quant_mode = .affine;
    const qp_via = try computeQuantParams(&cfg, wq, sq, H);
    try testing.expectEqual(@as(u32, 5), qp_via.bits);
    try testing.expectEqual(@as(u32, 128), qp_via.group_size);
}

test "computeQuantParams resolves an fp override INSIDE the fp family (mxfp8 embed under mxfp4)" {
    // A checkpoint can declare a model-wide mxfp4/gs32 AND a
    // per-tensor override: `"model.embed_tokens": {bits 8, group_size 32,
    // mode "mxfp8"}`. Both modes carry uint8 (E8M0) scales, so the
    // scales-dtype rule cannot tell them apart and the embedding resolved at
    // the model-wide 4 bits — `mlx_dequantize` then rejected the shapes
    // ("matrix of shape (1,512) and scales of shape (1,64)"), and an MLX error
    // is not a Zig error: the first request killed the server.
    //
    // The packed geometry states the answer exactly, the same way the affine
    // path already solves off-config sidecar quants.
    const s = mlx.gpuStream();
    const H = 2048; // hidden

    const mk = struct {
        fn arr(shape: []const c_int, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            var a = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(a);
            try mlx.check(mlx.mlx_zeros(&a, shape.ptr, shape.len, dt, st));
            return a;
        }
    };

    var cfg = ModelConfig{};
    cfg.quant_bits = 4;
    cfg.quant_group_size = 32;
    cfg.quant_mode = .mxfp4;

    // embed_tokens: w [V, 512] u32 + scales [V, 64] u8 → 2048 values/row at
    // 8 bits, gs 32. (Real shapes; V shrunk — only the last axis is read.)
    const we = try mk.arr(&.{ 1024, 512 }, .uint32, s);
    defer _ = mlx.mlx_array_free(we);
    const se = try mk.arr(&.{ 1024, 64 }, .uint8, s);
    defer _ = mlx.mlx_array_free(se);
    const qp_e = try computeQuantParams(&cfg, we, se, H);
    try testing.expectEqual(QuantMode.mxfp8, qp_e.mode);
    try testing.expectEqual(@as(u32, 8), qp_e.bits);
    try testing.expectEqual(@as(u32, 32), qp_e.group_size);

    // An ordinary mxfp4 linear in the SAME model: w [2048, 256] + [2048, 64].
    // Unchanged — the config already describes it.
    const wl = try mk.arr(&.{ 2048, 256 }, .uint32, s);
    defer _ = mlx.mlx_array_free(wl);
    const sl = try mk.arr(&.{ 2048, 64 }, .uint8, s);
    defer _ = mlx.mlx_array_free(sl);
    const qp_l = try computeQuantParams(&cfg, wl, sl, H);
    try testing.expectEqual(QuantMode.mxfp4, qp_l.mode);
    try testing.expectEqual(@as(u32, 4), qp_l.bits);
    try testing.expectEqual(@as(u32, 32), qp_l.group_size);

    // A geometry that maps to no fp format we serve is refused loudly instead of silently falling back.
    const s_odd = try mk.arr(&.{ 2048, 21 }, .uint8, s);
    defer _ = mlx.mlx_array_free(s_odd);
    try testing.expectError(error.InvalidQuantParams, computeQuantParams(&cfg, wl, s_odd, H));

    // No inner-dim hint ⇒ ratio uniquely identifies mxfp8 (256) vs mxfp4 (128) even under an mxfp4/mxfp8 config.
    const qp_nohint_e = try computeQuantParams(&cfg, we, se, null);
    try testing.expectEqual(QuantMode.mxfp8, qp_nohint_e.mode);
    try testing.expectEqual(@as(u32, 8), qp_nohint_e.bits);
    try testing.expectEqual(@as(u32, 32), qp_nohint_e.group_size);

    const qp_nohint_l = try computeQuantParams(&cfg, wl, sl, null);
    try testing.expectEqual(QuantMode.mxfp4, qp_nohint_l.mode);
    try testing.expectEqual(@as(u32, 4), qp_nohint_l.bits);
    try testing.expectEqual(@as(u32, 32), qp_nohint_l.group_size);

    const cfg_mxfp8 = ModelConfig{ .quant_bits = 8, .quant_group_size = 32, .quant_mode = .mxfp8 };
    const qp_nohint_rev = try computeQuantParams(&cfg_mxfp8, wl, sl, null);
    try testing.expectEqual(QuantMode.mxfp4, qp_nohint_rev.mode);
    try testing.expectEqual(@as(u32, 4), qp_nohint_rev.bits);
    try testing.expectEqual(@as(u32, 32), qp_nohint_rev.group_size);
}

test "computeQuantParams resolves mixed mxfp4 + affine-override weights" {
    // Mixed shape: most tensors mxfp4 (uint8 fp8 scales, gs 32) with an
    // affine override on one linear
    // 8-bit/gs64 (bf16 scales + biases). Detection key: scales dtype, then
    // the activation inner dim to pin (bits, group_size) for the override.
    const s = mlx.gpuStream();
    const IN = 2560;
    const OUT = 8;

    var cfg = ModelConfig{};
    cfg.quant_bits = 4;
    cfg.quant_group_size = 32;
    cfg.quant_mode = .mxfp4;

    // mxfp4 tensor: w [OUT, IN*4/32] u32, scales [OUT, IN/32] u8.
    var w_nv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_nv);
    var sc_nv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_nv);
    const w_nv_sh = [_]c_int{ OUT, IN * 4 / 32 };
    const sc_nv_sh = [_]c_int{ OUT, IN / 32 };
    try mlx.check(mlx.mlx_zeros(&w_nv, &w_nv_sh, 2, .uint32, s));
    try mlx.check(mlx.mlx_zeros(&sc_nv, &sc_nv_sh, 2, .uint8, s));
    const qp_nv = try computeQuantParams(&cfg, w_nv, sc_nv, null);
    try testing.expectEqual(QuantMode.mxfp4, qp_nv.mode);
    try testing.expectEqual(@as(u32, 4), qp_nv.bits);
    try testing.expectEqual(@as(u32, 32), qp_nv.group_size);

    // Affine 8-bit/gs64 override: w [OUT, IN*8/32] u32, scales [OUT, IN/64] bf16.
    var w_af = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_af);
    var sc_af = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_af);
    const w_af_sh = [_]c_int{ OUT, IN * 8 / 32 };
    const sc_af_sh = [_]c_int{ OUT, IN / 64 };
    try mlx.check(mlx.mlx_zeros(&w_af, &w_af_sh, 2, .uint32, s));
    try mlx.check(mlx.mlx_zeros(&sc_af, &sc_af_sh, 2, .bfloat16, s));

    // With the activation inner-dim hint: exact.
    const qp_af = try computeQuantParams(&cfg, w_af, sc_af, IN);
    try testing.expectEqual(QuantMode.affine, qp_af.mode);
    try testing.expectEqual(@as(u32, 8), qp_af.bits);
    try testing.expectEqual(@as(u32, 64), qp_af.group_size);

    // Without a hint: resolves against mlx-lm's override gs=64.
    const qp_af_nohint = try computeQuantParams(&cfg, w_af, sc_af, null);
    try testing.expectEqual(QuantMode.affine, qp_af_nohint.mode);
    try testing.expectEqual(@as(u32, 8), qp_af_nohint.bits);
    try testing.expectEqual(@as(u32, 64), qp_af_nohint.group_size);

    // Plain affine model (config mode affine, bf16 scales): unchanged
    // detect-against-config-gs behavior.
    var cfg_affine = ModelConfig{};
    cfg_affine.quant_bits = 4;
    cfg_affine.quant_group_size = 64;
    cfg_affine.quant_mode = .affine;
    const qp_plain = try computeQuantParams(&cfg_affine, w_af, sc_af, null);
    try testing.expectEqual(QuantMode.affine, qp_plain.mode);
    try testing.expectEqual(@as(u32, 8), qp_plain.bits);
    try testing.expectEqual(@as(u32, 64), qp_plain.group_size);
}

test "QuantParamsCache put/lookup round-trip" {
    var cache: BitsCache = .{};
    const s = mlx.gpuStream();

    // Three real arrays with distinct ctx pointers — the cache keys.
    var a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a);
    var b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b);
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    const shape = [_]c_int{8};
    try mlx.check(mlx.mlx_zeros(&a, &shape, 1, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&b, &shape, 1, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&c, &shape, 1, .bfloat16, s));

    try testing.expect(cache.put(a.ctx.?, .{ .bits = 4, .group_size = 32, .mode = .affine }));
    try testing.expect(cache.put(b.ctx.?, .{ .bits = 4, .group_size = 64, .mode = .mxfp4 }));
    try testing.expect(cache.put(c.ctx.?, .{ .bits = 8, .group_size = 128, .mode = .affine }));

    // Build a Trunk-like view over the cache via quantParamsFor — we
    // need a real Trunk to call the method, so verify by direct slot
    // lookup instead. (The forward path goes through quantParamsFor, which is
    // exercised by integration tests; this test pins the data structure.)
    {
        const idx = BitsCache.slot(a.ctx.?);
        var found = false;
        for (0..4) |i| {
            const j = (idx + i) & (BITS_CACHE_CAP - 1);
            if (cache.keys[j] == a.ctx) {
                try testing.expectEqual(@as(u8, 4), cache.vals_bits[j]);
                try testing.expectEqual(@as(u8, 32 / 8), cache.vals_gs_div8[j]);
                try testing.expectEqual(@backingInt(QuantMode.affine), cache.vals_mode[j]);
                found = true;
                break;
            }
        }
        try testing.expect(found);
    }
    {
        const idx = BitsCache.slot(c.ctx.?);
        var found = false;
        for (0..4) |i| {
            const j = (idx + i) & (BITS_CACHE_CAP - 1);
            if (cache.keys[j] == c.ctx) {
                try testing.expectEqual(@as(u8, 8), cache.vals_bits[j]);
                try testing.expectEqual(@as(u8, 128 / 8), cache.vals_gs_div8[j]);
                try testing.expectEqual(@backingInt(QuantMode.affine), cache.vals_mode[j]);
                found = true;
                break;
            }
        }
        try testing.expect(found);
    }
}

test "qwen4 expert streaming targets only the trunk bank" {
    try test_note.needArchs(&.{"qwen4"});
    var config = ModelConfig{ .model_type = "qwen4_exp", .weight_prefix = "language_model.model", .expert_streaming = true };
    try std.testing.expect(shouldStreamExpertBank(&config, "language_model.model"));
    try std.testing.expect(!shouldStreamExpertBank(&config, "language_model.mtp"));
    config.expert_streaming = false;
    try std.testing.expect(!shouldStreamExpertBank(&config, "language_model.model"));
    var moe = ModelConfig{ .model_type = "not_a_served_arch", .weight_prefix = "language_model.model", .expert_streaming = true };
    try std.testing.expect(!shouldStreamExpertBank(&moe, "language_model.model"));
}

test "appendLinearAttnWeights skips fields with null ctx (plain bf16 layers)" {
    const s = mlx.gpuStream();
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);

    // Real arrays for the 9 non-scale/bias fields so they have non-null ctx.
    const sh = [_]c_int{1};
    var arrs: [9]mlx.mlx_array = undefined;
    for (&arrs) |*a| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(a, &sh, 1, .bfloat16, s));
    }
    defer for (arrs) |a| {
        _ = mlx.mlx_array_free(a);
    };

    // Simulate the UD layout: weights set, scales/biases null.
    const la: LinearAttnWeights = .{
        .qkv_w = arrs[0],
        .qkv_s = mlx.mlx_array{ .ctx = null },
        .qkv_b = mlx.mlx_array{ .ctx = null },
        .z_w = arrs[1],
        .z_s = mlx.mlx_array{ .ctx = null },
        .z_b = mlx.mlx_array{ .ctx = null },
        .a_w = arrs[2],
        .a_s = mlx.mlx_array{ .ctx = null },
        .a_b = mlx.mlx_array{ .ctx = null },
        .b_w = arrs[3],
        .b_s = mlx.mlx_array{ .ctx = null },
        .b_b = mlx.mlx_array{ .ctx = null },
        .conv1d_w = arrs[4],
        .A_log = arrs[5],
        .dt_bias = arrs[6],
        .norm_w = arrs[7],
        .out_w = arrs[8],
        .out_s = mlx.mlx_array{ .ctx = null },
        .out_b = mlx.mlx_array{ .ctx = null },
    };

    appendLinearAttnWeights(vec, &la);

    // Of 19 mlx_array fields: 5 weights (qkv/z/a/b/out) + 4 SSM bits
    // (conv1d/A_log/dt_bias/norm_w) = 9 expected. The 10 null-ctx scales/biases
    // are skipped — confirms the optional-bf16 path doesn't poison the eval batch.
    try testing.expectEqual(@as(usize, 9), mlx.mlx_vector_array_size(vec));
}

test "appendHybridMlpWeights skips MoE fields with null ctx (UD MoE bf16 router/SEG)" {
    const s = mlx.gpuStream();
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);

    // Real arrays for every weight (`*_w`) — non-null ctx. Quantized projections
    // also have real scales/biases. UD bf16 layers (router, shared_expert_gate)
    // get null-ctx scales/biases.
    const sh = [_]c_int{1};
    var arrs: [16]mlx.mlx_array = undefined;
    for (&arrs) |*a| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(a, &sh, 1, .bfloat16, s));
    }
    defer for (arrs) |a| {
        _ = mlx.mlx_array_free(a);
    };

    // Unsloth-dynamic MoE layout: router + shared_expert_gate are bf16 (dense Linear);
    // routed experts (switch_*) and shared_expert (shared_*) stay quantized.
    const mw: MoeMlpWeights = .{
        .router = .{ .dense = arrs[0] },
        .switch_gate_w = arrs[1],
        .switch_gate_s = arrs[2],
        .switch_gate_b = arrs[3],
        .switch_up_w = arrs[4],
        .switch_up_s = arrs[5],
        .switch_up_b = arrs[6],
        .switch_down_w = arrs[7],
        .switch_down_s = arrs[8],
        .switch_down_b = arrs[9],
        .shared_gate_w = arrs[10],
        .shared_gate_s = arrs[11],
        .shared_gate_b = arrs[12],
        .shared_up_w = arrs[13],
        .shared_up_s = arrs[14],
        .shared_up_b = arrs[15],
        .shared_down_w = arrs[0], // reuse — only ctx-null check matters here
        .shared_down_s = arrs[1],
        .shared_down_b = arrs[2],
        .shared_expert_gate = .{ .dense = arrs[3] },
    };
    const hw: HybridMlpWeights = .{ .moe = mw };

    appendHybridMlpWeights(vec, &hw);

    // 18 live switch/shared mlx_array fields + 2 dense Linears (router, shared_expert_gate) = 20.
    try testing.expectEqual(@as(usize, 20), mlx.mlx_vector_array_size(vec));
}

test "appendHybridMlpWeights skips dense fields with null ctx (UD dense bf16)" {
    const s = mlx.gpuStream();
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);

    const sh = [_]c_int{1};
    var arrs: [3]mlx.mlx_array = undefined;
    for (&arrs) |*a| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(a, &sh, 1, .bfloat16, s));
    }
    defer for (arrs) |a| {
        _ = mlx.mlx_array_free(a);
    };

    // All-bf16 dense MLP: three dense Linears.
    const dw: DenseMlpWeights = .{
        .gate = .{ .dense = arrs[0] },
        .up = .{ .dense = arrs[1] },
        .down = .{ .dense = arrs[2] },
    };
    const hw: HybridMlpWeights = .{ .dense = dw };

    appendHybridMlpWeights(vec, &hw);

    // 3 dense Linears → 3 live arrays appended.
    try testing.expectEqual(@as(usize, 3), mlx.mlx_vector_array_size(vec));
}

test "imatrix capture on the streamed QUANTIZED MoE path keys the routing's global ids" {
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const hidden: c_int = 128;
    const inter: c_int = 64;
    const u: c_int = 4; // experts the slab holds; global id = slot + u
    const experts: c_int = 8;
    const topk: c_int = 2;
    var prng = std.Random.DefaultPrng.init(0x515A);
    const rnd = prng.random();

    var owned: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (owned.items) |a| _ = mlx.mlx_array_free(a);
        owned.deinit(alloc);
    }
    const gate = try imxQuantBank(s, alloc, rnd, u, inter, hidden, &owned);
    const up = try imxQuantBank(s, alloc, rnd, u, inter, hidden, &owned);
    const down = try imxQuantBank(s, alloc, rnd, u, hidden, inter, &owned);
    const none = mlx.mlx_array{ .ctx = null };
    const one = mlx.mlx_array_new_float(1.0);
    try owned.append(alloc, one);
    const mw = MoeMlpWeights{
        .switch_gate_w = gate[0],
        .switch_gate_s = gate[1],
        .switch_gate_b = gate[2],
        .switch_up_w = up[0],
        .switch_up_s = up[1],
        .switch_up_b = up[2],
        .switch_down_w = down[0],
        .switch_down_s = down[1],
        .switch_down_b = down[2],
        .shared_gate_w = none,
        .shared_gate_s = none,
        .shared_gate_b = none,
        .shared_up_w = none,
        .shared_up_s = none,
        .shared_up_b = none,
        .shared_down_w = none,
        .shared_down_s = none,
        .shared_down_b = none,
    };

    const col = try imatrix_capture.Collector.init(alloc, s, "/dev/null", 2, experts, .{ .layer_prefix = "model.layers." });
    defer col.deinit();
    var xfm: Trunk = undefined;
    xfm.s = s;
    xfm.config = .{
        .model_type = "mimo_v2",
        .num_experts = @intCast(experts),
        .num_experts_per_tok = @intCast(topk),
        .hidden_size = hidden,
        .moe_intermediate_size = inter,
        .quant_bits = 4,
        .quant_group_size = 64,
        .quant_mode = .affine,
        .hidden_act = .silu,
    };
    xfm.scalars = .{ .one = one };
    xfm.cells = .{};
    xfm.arch_state = .{};
    xfm.closures = .{};
    xfm.spec = .{};
    xfm.imatrix = col;

    // Slots DESCEND, so the sorted arm's row order is not the routing's: a
    // statistic folded in sorted order lands on the wrong expert. Token 0 is
    // all zeros, so the experts it routes to (and only those) owe zero mass.
    for ([_]c_int{ 2, 1 }) |rows| {
        const layer: u16 = if (rows == 2) 1 else 0;
        const x_host = try alloc.alloc(u16, @intCast(rows * hidden));
        defer alloc.free(x_host);
        seFillBf16(rnd, x_host);
        if (rows == 2) @memset(x_host[0..@intCast(hidden)], 0);
        const x = mlx.mlx_array_new_data(x_host.ptr, &[_]c_int{ 1, rows, hidden }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(x);
        const slots_host = try alloc.alloc(i32, @intCast(rows * topk));
        defer alloc.free(slots_host);
        const globals_host = try alloc.alloc(i32, slots_host.len);
        defer alloc.free(globals_host);
        for (slots_host, 0..) |*slot, i| {
            slot.* = @intCast(u - 1 - @as(i32, @intCast(i)));
            globals_host[i] = slot.* + u;
        }
        const slab_inds = mlx.mlx_array_new_data(slots_host.ptr, &[_]c_int{ 1, rows, topk }, 3, .int32);
        defer _ = mlx.mlx_array_free(slab_inds);
        const globals = mlx.mlx_array_new_data(globals_host.ptr, &[_]c_int{ rows, topk }, 2, .int32);
        defer _ = mlx.mlx_array_free(globals);
        const w_host = try alloc.alloc(u16, @intCast(rows * topk));
        defer alloc.free(w_host);
        seFillBf16(rnd, w_host);
        const scores = mlx.mlx_array_new_data(w_host.ptr, &[_]c_int{ 1, rows, topk }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(scores);

        const out = try xfm.moeMLP2WithRouter(x, x, &mw, null, false, null, .{
            .inds = slab_inds,
            .norm_scores = scores,
            .imatrix = .{ .collector = col, .layer = layer, .global_ids = globals },
        });
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));

        const slot = &col.layers[layer];
        try std.testing.expectEqual(@as(u64, @intCast(rows)), slot.tokens);
        try std.testing.expect(slot.gu.ctx != null and slot.down.ctx != null and slot.rows.ctx != null);
        try std.testing.expectEqualSlices(c_int, &[_]c_int{ experts, hidden }, mlx.getShape(slot.gu));
        try std.testing.expectEqualSlices(c_int, &[_]c_int{ experts, inter }, mlx.getShape(slot.down));
        try mlx.check(mlx.mlx_array_eval(slot.rows));
        try mlx.check(mlx.mlx_array_eval(slot.gu));
        try mlx.check(mlx.mlx_array_eval(slot.down));
        const routed = mlx.mlx_array_data_float32(slot.rows).?;
        const gu_acc = mlx.mlx_array_data_float32(slot.gu).?;
        const dn_acc = mlx.mlx_array_data_float32(slot.down).?;
        // Nothing lands on a slab SLOT id, everything on the global id.
        for (0..@intCast(u)) |e| try std.testing.expectEqual(@as(f32, 0), routed[e]);
        for (0..@intCast(u * hidden)) |i| try std.testing.expectEqual(@as(f32, 0), gu_acc[i]);
        for (0..@intCast(u * inter)) |i| try std.testing.expectEqual(@as(f32, 0), dn_acc[i]);
        var high: f32 = 0;
        for (@intCast(u)..@intCast(experts)) |e| high += routed[e];
        try std.testing.expectEqual(@as(f32, @floatFromInt(rows * topk)), high);
        // Row order: token 0's experts (the two HIGHEST global ids, slots
        // descend) carry the zero row, every other routed expert real mass.
        for (@intCast(u)..@intCast(experts)) |e| {
            if (routed[e] == 0) continue;
            var mass: f32 = 0;
            for (0..@intCast(inter)) |c| mass += dn_acc[e * @as(usize, @intCast(inter)) + c];
            const zero_row = rows == 2 and e >= @as(usize, @intCast(experts - topk));
            if (zero_row) try std.testing.expectEqual(@as(f32, 0), mass) else try std.testing.expect(mass > 0);
        }
    }
}

test "exl3 shared add releases routed output study3" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var xfm: Trunk = undefined;
    xfm.config = .{};
    xfm.arch_state = .{};
    xfm.cells = .{};
    xfm.closures = .{};
    xfm.spec = .{};
    xfm.spec_capture_ssm = false;
    xfm.expert_stream = null;
    xfm.imatrix = null;
    xfm.allocator = testing.allocator;
    xfm.s = s;
    xfm.config.expert_layout = .exl3_k4;
    xfm.config.hidden_act = .silu;
    xfm.config.quant_bits = 4;
    xfm.config.quant_group_size = 64;
    xfm.config.moe_intermediate_size = 128;
    var rng = std.Random.DefaultPrng.init(1103);
    const x = try attn256RandBf16(rng.random(), &.{ 1, 64, 128 }, s);
    defer _ = mlx.mlx_array_free(x);
    const shared = try attn256RandBf16(rng.random(), &.{ 128, 128 }, s);
    defer _ = mlx.mlx_array_free(shared);
    const gate = try attn256RandBf16(rng.random(), &.{ 128, 1 }, s);
    defer _ = mlx.mlx_array_free(gate);
    const trh: [8 * 8 * 64]u16 = @splat(1234);
    const tr = mlx.mlx_array_new_data(&trh, &.{ 1, 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr);
    const sh: [128]u16 = @splat(0x3c00);
    const scale = mlx.mlx_array_new_data(&sh, &.{ 1, 128 }, 2, .float16);
    defer _ = mlx.mlx_array_free(scale);
    const ih: [64]u32 = @splat(0);
    const inds = mlx.mlx_array_new_data(&ih, &.{ 1, 64, 1 }, 3, .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const sc: [64]u16 = @splat(0x3f80);
    const scores = mlx.mlx_array_new_data(&sc, &.{ 1, 64, 1 }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(scores);
    var mw = std.mem.zeroInit(MoeMlpWeights, .{});
    mw.switch_gate_w = tr;
    mw.switch_up_w = tr;
    mw.switch_down_w = tr;
    mw.switch_gate_s = scale;
    mw.switch_up_s = scale;
    mw.switch_down_s = scale;
    mw.switch_gate_b = scale;
    mw.switch_up_b = scale;
    mw.switch_down_b = scale;
    mw.shared_gate_w = shared;
    mw.shared_up_w = shared;
    mw.shared_down_w = shared;
    mw.shared_expert_gate = .{ .dense = gate };
    try bindLinears(&mw, &xfm.config);
    var before: usize = 0;
    var after: usize = 0;
    for (0..5) |rep| {
        const out = try xfm.moeMLP2WithRouter(x, x, &mw, null, false, null, .{ .inds = inds, .norm_scores = scores });
        try mlx.check(mlx.mlx_array_eval(out));
        _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_synchronize(s));
        _ = mlx.mlx_clear_cache();
        if (rep == 0) try mlx.check(mlx.mlx_get_active_memory(&before));
    }
    try mlx.check(mlx.mlx_get_active_memory(&after));
    if (after > before + 4096) {
        std.debug.print("[study3 ownership] before={d} after={d} retained={d}\n", .{ before, after, after -| before });
        return error.TestUnexpectedResult;
    }
}

test "mimo v2 fused qkv split keeps asymmetric value rows" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const allocator = testing.allocator;
    const q_rows: usize = 4 * 3;
    const k_rows: usize = 2 * 3;
    const v_rows: usize = 2 * 2;
    const in_dim: usize = 5;
    var raw_data: [((q_rows + k_rows + v_rows) * in_dim)]f32 = undefined;
    for (&raw_data, 0..) |*v, i| v.* = @floatFromInt(i);
    const raw = mlx.mlx_array_new_data(
        raw_data[0..].ptr,
        &[_]c_int{ @intCast(q_rows + k_rows + v_rows), @intCast(in_dim) },
        2,
        .float32,
    );
    defer _ = mlx.mlx_array_free(raw);
    var owned: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (owned.items) |arr| _ = mlx.mlx_array_free(arr);
        owned.deinit(allocator);
    }

    const parts = try splitFusedQkvAsymRows(
        raw,
        @intCast(q_rows),
        @intCast(k_rows),
        @intCast(v_rows),
        false,
        &owned,
        allocator,
        s,
    );
    try testing.expectEqualSlices(c_int, &[_]c_int{ @intCast(q_rows), @intCast(in_dim) }, mlx.getShape(parts[0]));
    try testing.expectEqualSlices(c_int, &[_]c_int{ @intCast(k_rows), @intCast(in_dim) }, mlx.getShape(parts[1]));
    try testing.expectEqualSlices(c_int, &[_]c_int{ @intCast(v_rows), @intCast(in_dim) }, mlx.getShape(parts[2]));
}

test "sushi coder uniform qwen4 and mimo banks preserve stored handles" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    for ([_][]const u8{ "language_model.model", "model", "language_model.mtp" }) |prefix| {
        var w = Weights.init(t.allocator);
        defer w.deinit();
        var buf: [256]u8 = undefined;
        for ([_][]const u8{ "gate", "up", "down" }) |proj| {
            for ([_][]const u8{ "trellis", "suh", "svh" }) |part| {
                const shape: []const c_int = if (std.mem.eql(u8, part, "trellis")) &.{ 4, 8, 8, 48 } else &.{ 4, 128 };
                var arr = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_zeros(&arr, shape.ptr, @intCast(shape.len), if (shape.len == 4) .uint16 else .float16, s));
                const key = try std.fmt.allocPrint(t.allocator, "{s}.layers.0.mlp.switch_mlp.{s}_proj.{s}", .{ prefix, proj, part });
                try w.map.put(key, arr);
            }
        }
        const cfg = exl3SwitchBankConfig(.{ .n = 48 });
        const bank = try loadSwitchMlpBank(&w, &buf, prefix, 0, true, &cfg, mlx.gpuStream());
        const key = try std.fmt.bufPrint(&buf, "{s}.layers.0.mlp.switch_mlp.gate_proj.trellis", .{prefix});
        try t.expectEqual(w.get(key).?.ctx, bank.gate_w.ctx);
        try t.expectEqualSlices(c_int, &.{ 4, 8, 8, 48 }, mlx.getShape(bank.gate_w));
    }
}

test "sushi coder GPU grouped binders cover qwen mimo and MTP" {
    const t = std.testing;
    const s = mlx.gpuStream();
    for ([_][]const u8{ "language_model.model", "model", "language_model.mtp" }) |prefix| {
        var w = Weights.init(t.allocator);
        defer w.deinit();
        var buf: [256]u8 = undefined;
        var router = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&router, &[_]c_int{ 3, 128 }, 2, .bfloat16, s));
        try w.map.put(try std.fmt.allocPrint(t.allocator, "{s}.layers.0.mlp.gate.weight", .{prefix}), router);
        for (0..2) |group| {
            const e: c_int = @intCast(group + 1);
            for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, p| {
                const n: c_int = @intCast(32 + 16 * ((group + p) % 3));
                for ([_][]const u8{ "trellis", "suh", "svh" }, 0..) |part, i| {
                    const shape: []const c_int = if (i == 0) &.{ e, 8, 8, n } else &.{ e, 128 };
                    var arr = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_zeros(&arr, shape.ptr, @intCast(shape.len), if (i == 0) .uint16 else .float16, s));
                    try w.map.put(try std.fmt.allocPrint(t.allocator, "{s}.layers.0.mlp.switch_mlp.{s}_proj.g{d}.{s}", .{ prefix, proj, group, part }), arr);
                }
            }
        }
        var cfg = exl3SwitchBankConfig(.{ .n = 64 });
        cfg.num_experts = 512;
        cfg.num_experts_per_tok = 2;
        var bank = try loadSwitchMlpBank(&w, &buf, prefix, 0, true, &cfg, mlx.gpuStream());
        defer bank.ragged.?.deinit();
        try t.expectEqual(@as(usize, 2), bank.ragged.?.count);
        try t.expectEqual(@as(c_int, 2), mlx.getShape(bank.ragged.?.views[1].up.trellis)[0]);
        try t.expectEqual(@as(c_int, 64), mlx.getShape(bank.ragged.?.views[1].up.trellis)[3]);
        // The pack's tensors now share the ragged storage.
        const key = try std.fmt.bufPrint(&buf, "{s}.layers.0.mlp.switch_mlp.down_proj.g1.trellis", .{prefix});
        try t.expectEqualSlices(c_int, &.{ 2, 8, 8, 32 }, mlx.getShape(w.get(key).?));
        cfg.num_experts_per_tok = 4;
        try t.expectError(error.Exl3TopKExceedsExperts, loadSwitchMlpBank(&w, &buf, prefix, 0, true, &cfg, mlx.gpuStream()));
    }
}

test "sushi coder GPU a loaded grouped layer keeps its stored bytes resident once" {
    const t = std.testing;
    const s = mlx.gpuStream();
    const prefix = "language_model.model";
    var w = Weights.init(t.allocator);
    defer w.deinit();
    var buf: [256]u8 = undefined;
    // A cached buffer up to two pages larger can serve an allocation, which would count its slack as resident;
    // with no cache every buffer is fresh and the count is exact.
    var cache_limit: usize = 0;
    try mlx.check(mlx.mlx_set_cache_limit(&cache_limit, 0));
    defer {
        var unused: usize = 0;
        _ = mlx.mlx_set_cache_limit(&unused, cache_limit);
    }
    try mlx.check(mlx.mlx_clear_cache());
    var before: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&before));
    var stored: usize = 0;
    for (0..2) |group| {
        for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, p| {
            const n: c_int = if ((group + p) % 2 == 0) 24 else 48;
            for ([_][]const u8{ "trellis", "suh", "svh" }, 0..) |part, i| {
                const shape: []const c_int = if (i == 0) &.{ 64, 16, 16, n } else &.{ 64, 256 };
                var arr = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_ones(&arr, shape.ptr, shape.len, if (i == 0) .uint16 else .float16, s));
                try mlx.check(mlx.mlx_array_eval(arr));
                stored += mlx.mlx_array_size(arr) * mlx.mlx_array_itemsize(arr);
                try w.map.put(try std.fmt.allocPrint(t.allocator, "{s}.layers.0.mlp.switch_mlp.{s}_proj.g{d}.{s}", .{ prefix, proj, group, part }), arr);
            }
        }
    }
    var cfg = exl3SwitchBankConfig(.{ .n = 64 });
    cfg.hidden_size = 256;
    cfg.moe_intermediate_size = 256;
    cfg.num_experts = 128;
    cfg.num_experts_per_tok = 8;
    var bank = try loadSwitchMlpBank(&w, &buf, prefix, 0, true, &cfg, mlx.gpuStream());
    defer bank.ragged.?.deinit();
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    var hw: HybridMlpWeights = .{ .moe = std.mem.zeroInit(MoeMlpWeights, .{ .exl3_ragged = bank.ragged }) };
    appendHybridMlpWeights(vec, &hw);
    try mlx.check(mlx.mlx_eval(vec));
    try mlx.check(mlx.mlx_synchronize(s));
    var after: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&after));
    // The stored bytes once, plus the per-expert table; the loaded originals are gone.
    try t.expectEqual(stored + 128 * sushi_exl3.rate_groups.META_WORDS * 4, after - before);
}

fn liveArrays(comptime n: usize, s: mlx.mlx_stream) ![n]mlx.mlx_array {
    var arrs: [n]mlx.mlx_array = undefined;
    for (&arrs) |*a| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(a, &[_]c_int{1}, 1, .bfloat16, s));
    }
    return arrs;
}

fn freeAll(arrs: []const mlx.mlx_array) void {
    for (arrs) |a| _ = mlx.mlx_array_free(a);
}

test "the eval batch of a full-attention layer holds each live array of it once and no other field" {
    const s = mlx.gpuStream();
    const a = try liveArrays(16, s);
    defer freeAll(&a);
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    const none = mlx.mlx_array{ .ctx = null };
    var fa: FullAttnWeights = .{
        .q_w = a[0],
        .q_s = a[1],
        .q_b = a[2],
        .k_w = a[3],
        .k_s = a[4],
        .k_b = a[5],
        .v_w = a[6],
        .v_s = a[7],
        .v_b = a[8],
        .o_w = a[9],
        .o_s = none,
        .o_b = none,
        .q_norm = a[10],
        .k_norm = a[11],
    };
    appendFullAttnWeights(vec, &fa);
    // Twelve live handles; the dense `o` carries no scales or biases and the optional ones are unset.
    try testing.expectEqual(@as(usize, 12), mlx.mlx_vector_array_size(vec));
    fa.idx_qk_w = a[12];
    fa.idx_qk_s = a[13];
    fa.idx_qk_b = a[14];
    fa.idx_q_norm = a[15];
    fa.sinks = a[0];
    const vec2 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec2);
    appendFullAttnWeights(vec2, &fa);
    try testing.expectEqual(@as(usize, 17), mlx.mlx_vector_array_size(vec2));
}

test "the eval batch of a hyper-connection and a PLE holds each live array of them" {
    const s = mlx.gpuStream();
    const a = try liveArrays(11, s);
    defer freeAll(&a);
    const none = mlx.mlx_array{ .ctx = null };
    const hc: HcWeights = .{
        .norm_w = a[0],
        .down_w = a[1],
        .down_s = a[2],
        .down_b = a[3],
        .up_w = a[4],
        .up_s = none,
        .up_b = none,
        .inject = .{ .affine = .{ .w = a[5], .s = a[6], .b = a[7], .solved = undefined } },
        .inject_flat = a[8],
    };
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    appendStructArrays(vec, &hc);
    try testing.expectEqual(@as(usize, 9), mlx.mlx_vector_array_size(vec));
    const ple: PleWeights = .{
        .key_w = a[0],
        .key_s = a[1],
        .key_b = a[2],
        .value_w = a[3],
        .value_s = none,
        .value_b = none,
        .norm_key = a[4],
        .norm_query = a[5],
        .norm_conv = a[6],
        .conv_w = a[7],
    };
    const vec2 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec2);
    appendStructArrays(vec2, &ple);
    try testing.expectEqual(@as(usize, 8), mlx.mlx_vector_array_size(vec2));
}

test "the trellis count of a layer set is its banks outside the routed experts and the stacks it holds" {
    const s = mlx.gpuStream();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x7c01);
    const bank = try trunk_stq.TestBank.init(arena.allocator(), prng.random(), 128, 128, 48);
    const stq = try bank.triple(s);
    defer freeAll(&.{ stq.w, stq.s, stq.b });
    const dense = try liveArrays(1, s);
    defer freeAll(&dense);
    const none = mlx.mlx_array{ .ctx = null };
    const dense_triple = .{ dense[0], none, none };
    const stack: trunk_stq.Shared = .{ .p = .{ .trellis = stq.w, .suh = stq.s, .svh = stq.b }, .cols = @splat(0), .count = 2 };
    var layers: [2]MoeLayerWeights = undefined;
    layers[0] = .{
        .input_norm = none,
        .post_attn_norm = none,
        .is_linear = false,
        .attn = .{ .full = .{
            .q_w = stq.w,
            .q_s = stq.s,
            .q_b = stq.b,
            .k_w = stq.w,
            .k_s = stq.s,
            .k_b = stq.b,
            .v_w = dense_triple[0],
            .v_s = none,
            .v_b = none,
            .o_w = dense_triple[0],
            .o_s = none,
            .o_b = none,
            .q_norm = none,
            .k_norm = none,
            .qkv_stack = stack,
        } },
        .mlp = .{ .dense = .{
            .gate = .{ .trellis = .{ .w = stq.w, .suh = stq.s, .svh = stq.b, .dec = undefined, .geo = undefined } },
            .up = .{ .dense = dense_triple[0] },
            .down = .{ .dense = dense_triple[0] },
            .gate_up_stack = stack,
        } },
    };
    layers[1] = layers[0];
    layers[1].attn.full.qkv_stack = null;
    layers[1].mlp.dense.gate_up_stack = null;
    const counts = TrunkCounts.of(&layers);
    try testing.expectEqual(@as(usize, 6), counts.banks);
    try testing.expectEqual(@as(usize, 2), counts.stacks);
}

fn quantizedExperts(s: mlx.mlx_stream, rnd: std.Random, experts: c_int, out_dim: c_int, in_dim: c_int, bits: u32, group: u32) ![3]mlx.mlx_array {
    const dense = try attn256RandBf16(rnd, &.{ experts, out_dim, in_dim }, s);
    defer _ = mlx.mlx_array_free(dense);
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_quantize(&parts, dense, .{ .value = @intCast(group), .has_value = true }, .{ .value = @intCast(bits), .has_value = true }, "affine", .{ .ctx = null }, s));
    var out: [3]mlx.mlx_array = undefined;
    for (&out, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, parts, i));
        try mlx.check(mlx.mlx_array_eval(a.*));
    }
    return out;
}

fn routedParamsCase(bits: u32, group: u32, rows: c_int) !void {
    const s = mlx.gpuStream();
    const hidden: c_int = 256;
    const inter: c_int = 128;
    const experts: c_int = 4;
    var rng = std.Random.DefaultPrng.init(0x5017 + bits * 31 + @as(u64, @intCast(rows)));
    const rnd = rng.random();
    var xfm: Trunk = undefined;
    xfm.config = .{ .hidden_size = hidden, .moe_intermediate_size = inter, .quant_bits = 4, .quant_group_size = 64, .hidden_act = .silu, .num_experts = experts, .num_experts_per_tok = 2 };
    xfm.arch_state = .{};
    xfm.cells = .{};
    xfm.closures = .{};
    xfm.allocator = testing.allocator;
    xfm.s = s;
    xfm.expert_stream = null;
    xfm.imatrix = null;
    xfm.spec = .{};
    xfm.spec_capture_ssm = false;
    const gate = try quantizedExperts(s, rnd, experts, inter, hidden, bits, group);
    const up = try quantizedExperts(s, rnd, experts, inter, hidden, bits, group);
    const down = try quantizedExperts(s, rnd, experts, hidden, inter, bits, group);
    defer for ([_][3]mlx.mlx_array{ gate, up, down }) |t| for (t) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const none = mlx.mlx_array{ .ctx = null };
    var mw = std.mem.zeroInit(MoeMlpWeights, .{});
    mw.switch_gate_w, mw.switch_gate_s, mw.switch_gate_b = gate;
    mw.switch_up_w, mw.switch_up_s, mw.switch_up_b = up;
    mw.switch_down_w, mw.switch_down_s, mw.switch_down_b = down;
    inline for (.{ "shared_gate", "shared_up", "shared_down" }) |p| inline for (.{ "_w", "_s", "_b" }) |k| {
        @field(mw, p ++ k) = none;
    };
    try bindLinears(&mw, &xfm.config);
    const x = try attn256RandBf16(rnd, &.{ 1, rows, hidden }, s);
    defer _ = mlx.mlx_array_free(x);
    var ids: [16]u32 = undefined;
    var probs: [16]u16 = undefined;
    for (0..@intCast(rows)) |r| {
        ids[2 * r] = @intCast(r % 4);
        ids[2 * r + 1] = @intCast((r + 2) % 4);
        probs[2 * r] = 0x3f00;
        probs[2 * r + 1] = 0x3e80;
    }
    const inds = try mlx.newData(&ids, &.{ 1, rows, 2 }, .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const scores = try mlx.newData(&probs, &.{ 1, rows, 2 }, .bfloat16);
    defer _ = mlx.mlx_array_free(scores);

    const probed = try xfm.moeMLP2WithRouter(x, x, &mw, null, false, null, .{ .inds = inds, .norm_scores = scores });
    defer _ = mlx.mlx_array_free(probed);
    try bindSwitchParams(&mw, &xfm.config);
    const qps = mw.switch_qp.?;
    for (qps) |qp| try testing.expectEqual(QuantParams{ .bits = bits, .group_size = group, .mode = .affine }, qp);
    const bound = try xfm.moeMLP2WithRouter(x, x, &mw, null, false, null, .{ .inds = inds, .norm_scores = scores });
    defer _ = mlx.mlx_array_free(bound);
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, probed, bound, false, s));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    try testing.expect(same);
}

test "routed bank parameters solved at load give the bytes of the per-call solve, and the same parameters" {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    for ([_][2]u32{ .{ 4, 64 }, .{ 8, 64 }, .{ 4, 32 } }) |p| for ([_]c_int{ 1, 3, 8 }) |rows| try routedParamsCase(p[0], p[1], rows);
}

test "a streamed layer holds no routed bank, so it has no routed shape and raises no MLX error" {
    mlx.installErrorHandler();
    var buf: [512]u8 = undefined;
    _ = mlx.takeError(&buf);
    var mw = std.mem.zeroInit(MoeMlpWeights, .{});
    const empty = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(empty);
    inline for (.{ "switch_gate_w", "switch_gate_s", "switch_gate_b", "switch_up_w", "switch_up_s", "switch_up_b", "switch_down_w", "switch_down_s", "switch_down_b" }) |name| @field(mw, name) = empty;
    var config = std.mem.zeroInit(ModelConfig, .{});
    config.hidden_size = 2560;
    try std.testing.expect(routedShapeOf(&mw, &config) == null);
    const raised = mlx.takeError(&buf);
    try std.testing.expect(raised == null);
}

test "maybeTransposeForBf16 leaves weight untouched and frees transposed array on OOM" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ 2, 2 }, 2, .bfloat16, s));
    const orig_ctx = w.ctx;
    const sc = mlx.mlx_array_new();
    var owned: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (owned.items) |a| _ = mlx.mlx_array_free(a);
        owned.deinit(std.testing.allocator);
    }
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    try std.testing.expectError(error.OutOfMemory, maybeTransposeForBf16(&w, sc, &owned, failing.allocator(), s));
    try std.testing.expectEqual(orig_ctx, w.ctx);
    try std.testing.expectEqual(@as(usize, 0), owned.items.len);
}

test "scaleTriple leaves arrays untouched on OOM and transfers cleanly on success" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const k = try mlx.newFloat(0.25);
    defer _ = mlx.mlx_array_free(k);

    // Quantized path (scales + biases): OOM before allocation leaves sc/bi untouched and leaks nothing.
    {
        var w = mlx.mlx_array_new();
        var sc = mlx.mlx_array_new();
        var bi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        defer _ = mlx.mlx_array_free(sc);
        defer _ = mlx.mlx_array_free(bi);
        try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ 2, 2 }, 2, .uint32, s));
        try mlx.check(mlx.mlx_zeros(&sc, &[_]c_int{ 2, 1 }, 2, .bfloat16, s));
        try mlx.check(mlx.mlx_zeros(&bi, &[_]c_int{ 2, 1 }, 2, .bfloat16, s));
        const sc_ctx = sc.ctx;
        const bi_ctx = bi.ctx;
        var owned: std.ArrayList(mlx.mlx_array) = .empty;
        defer {
            for (owned.items) |a| _ = mlx.mlx_array_free(a);
            owned.deinit(std.testing.allocator);
        }
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
        try std.testing.expectError(error.OutOfMemory, scaleTriple(&w, &sc, &bi, k, &owned, failing.allocator(), s));
        try std.testing.expectEqual(sc_ctx, sc.ctx);
        try std.testing.expectEqual(bi_ctx, bi.ctx);
        try std.testing.expectEqual(@as(usize, 0), owned.items.len);

        // Success path appends both scaled tensors.
        var sc_mut = sc;
        var bi_mut = bi;
        try scaleTriple(&w, &sc_mut, &bi_mut, k, &owned, std.testing.allocator, s);
        try std.testing.expectEqual(@as(usize, 2), owned.items.len);
        try std.testing.expect(sc_mut.ctx != sc_ctx);
        try std.testing.expect(bi_mut.ctx != bi_ctx);
    }

    // Dense path (null scales): OOM leaves w untouched and leaks nothing.
    {
        var w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ 2, 2 }, 2, .bfloat16, s));
        var sc = mlx.mlx_array_new();
        var bi = mlx.mlx_array_new();
        const w_ctx = w.ctx;
        var owned: std.ArrayList(mlx.mlx_array) = .empty;
        defer {
            for (owned.items) |a| _ = mlx.mlx_array_free(a);
            owned.deinit(std.testing.allocator);
        }
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
        try std.testing.expectError(error.OutOfMemory, scaleTriple(&w, &sc, &bi, k, &owned, failing.allocator(), s));
        try std.testing.expectEqual(w_ctx, w.ctx);
        try std.testing.expectEqual(@as(usize, 0), owned.items.len);

        var w_mut = w;
        try scaleTriple(&w_mut, &sc, &bi, k, &owned, std.testing.allocator, s);
        try std.testing.expectEqual(@as(usize, 1), owned.items.len);
        try std.testing.expect(w_mut.ctx != w_ctx);
    }
}

test "splitFusedQkvAsymRows frees current split cleanly on OOM without double-free" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var fused = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fused);
    try mlx.check(mlx.mlx_zeros(&fused, &[_]c_int{ 6, 4 }, 2, .bfloat16, s));

    inline for ([_]bool{ false, true }) |transpose| {
        // OOM on first append (fail_index = 0): zero arrays in owned, part freed by errdefer.
        {
            var owned: std.ArrayList(mlx.mlx_array) = .empty;
            defer {
                for (owned.items) |a| _ = mlx.mlx_array_free(a);
                owned.deinit(std.testing.allocator);
            }
            var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
            try std.testing.expectError(error.OutOfMemory, splitFusedQkvAsymRows(fused, 2, 2, 2, transpose, &owned, failing.allocator(), s));
            try std.testing.expectEqual(@as(usize, 0), owned.items.len);
        }
        // Success path appends all 3 parts cleanly.
        {
            var owned: std.ArrayList(mlx.mlx_array) = .empty;
            defer {
                for (owned.items) |a| _ = mlx.mlx_array_free(a);
                owned.deinit(std.testing.allocator);
            }
            const parts = try splitFusedQkvAsymRows(fused, 2, 2, 2, transpose, &owned, std.testing.allocator, s);
            try std.testing.expectEqual(@as(usize, 3), owned.items.len);
            for (parts, owned.items) |p, o| try std.testing.expectEqual(p.ctx, o.ctx);
        }
    }
}

test "computeQuantParams and detectQuantBits reject corrupt geometry instead of silently guessing" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const mk = struct {
        fn arr(shape: []const c_int, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            var a = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(a);
            try mlx.check(mlx.mlx_zeros(&a, shape.ptr, @intCast(shape.len), dt, st));
            return a;
        }
    };

    var cfg_affine = ModelConfig{ .quant_bits = 4, .quant_group_size = 64, .quant_mode = .affine };
    var cfg_fp = ModelConfig{ .quant_bits = 4, .quant_group_size = 32, .quant_mode = .mxfp4 };

    // 1D weight or scales: refused.
    const w1d = try mk.arr(&.{64}, .uint32, s);
    defer _ = mlx.mlx_array_free(w1d);
    const s2d = try mk.arr(&.{ 4, 8 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(s2d);
    const w2d = try mk.arr(&.{ 4, 64 }, .uint32, s);
    defer _ = mlx.mlx_array_free(w2d);
    const s1d = try mk.arr(&.{8}, .bfloat16, s);
    defer _ = mlx.mlx_array_free(s1d);
    try testing.expectError(error.InvalidQuantParams, computeQuantParams(&cfg_affine, w1d, s2d, 512));
    try testing.expectError(error.InvalidQuantParams, computeQuantParams(&cfg_affine, w2d, s1d, 512));
    try testing.expectError(error.InvalidQuantParams, detectQuantBits(w1d, s2d, 64));

    // Zero w_cols or zero s_cols: refused.
    const w0 = try mk.arr(&.{ 4, 0 }, .uint32, s);
    defer _ = mlx.mlx_array_free(w0);
    const s0 = try mk.arr(&.{ 4, 0 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(s0);
    try testing.expectError(error.InvalidQuantParams, computeQuantParams(&cfg_affine, w0, s2d, 512));
    try testing.expectError(error.InvalidQuantParams, computeQuantParams(&cfg_affine, w2d, s0, 512));
    try testing.expectError(error.InvalidQuantParams, detectQuantBits(w0, s2d, 64));
    try testing.expectError(error.InvalidQuantParams, detectQuantBits(w2d, s0, 64));

    // Zero in_dim hint: refused.
    try testing.expectError(error.InvalidQuantParams, computeQuantParams(&cfg_affine, w2d, s2d, 0));

    // Non-divisible w_cols * 32 % in_dim != 0: refused.
    try testing.expectError(error.InvalidQuantParams, computeQuantParams(&cfg_affine, w2d, s2d, 500));

    // Unsupported bits (7-bit: w_cols=112, s_cols=8, in_dim=512 -> 112*32/512 = 7): refused.
    const w7 = try mk.arr(&.{ 4, 112 }, .uint32, s);
    defer _ = mlx.mlx_array_free(w7);
    try testing.expectError(error.InvalidQuantParams, computeQuantParams(&cfg_affine, w7, s2d, 512));
    try testing.expectError(error.InvalidQuantParams, computeQuantParams(&cfg_affine, w7, s2d, null));
    try testing.expectError(error.InvalidQuantParams, detectQuantBits(w7, s2d, 64));

    // Unsupported group size (gs=48: in_dim=384, s_cols=8, w_cols=48 -> bits=4, gs=48): refused.
    const w_gs48 = try mk.arr(&.{ 4, 48 }, .uint32, s);
    defer _ = mlx.mlx_array_free(w_gs48);
    try testing.expectError(error.InvalidQuantParams, computeQuantParams(&cfg_affine, w_gs48, s2d, 384));
    try testing.expectError(error.InvalidQuantParams, detectQuantBits(w_gs48, s2d, 48));

    // Mismatched in_dim vs s_cols (in_dim=512, s_cols=12 -> 512 % 12 != 0): refused.
    const s_bad = try mk.arr(&.{ 4, 12 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(s_bad);
    try testing.expectError(error.InvalidQuantParams, computeQuantParams(&cfg_affine, w2d, s_bad, 512));

    // Corrupt FP scales geometry (uint8 scales with non-divisible or invalid ratio): refused.
    const sf_bad = try mk.arr(&.{ 4, 7 }, .uint8, s);
    defer _ = mlx.mlx_array_free(sf_bad);
    try testing.expectError(error.InvalidQuantParams, computeQuantParams(&cfg_fp, w2d, sf_bad, 512));
    try testing.expectError(error.InvalidQuantParams, computeQuantParams(&cfg_fp, w2d, sf_bad, null));

    // Unique unhinted affine geometry (8-bit/gs-128: w_cols*32/s_cols = 1024) under a gs-64 config
    // still resolves uniquely to {8, 128} instead of failing or truncating to bits=16.
    const w8_g128 = try mk.arr(&.{ 4, 128 }, .uint32, s);
    defer _ = mlx.mlx_array_free(w8_g128);
    const s8_g128 = try mk.arr(&.{ 4, 4 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(s8_g128);
    const qp_uniq = try computeQuantParams(&cfg_affine, w8_g128, s8_g128, null);
    try testing.expectEqual(@as(u32, 8), qp_uniq.bits);
    try testing.expectEqual(@as(u32, 128), qp_uniq.group_size);
    try testing.expectEqual(QuantMode.affine, qp_uniq.mode);

    // Non-float scales dtype (e.g. int32 / uint16): refused.
    const s_i32 = try mk.arr(&.{ 4, 8 }, .int32, s);
    defer _ = mlx.mlx_array_free(s_i32);
    try testing.expectError(error.InvalidQuantParams, computeQuantParams(&cfg_affine, w2d, s_i32, 512));
    try testing.expectError(error.InvalidQuantParams, computeQuantParams(&cfg_affine, w2d, s_i32, null));
    try testing.expectError(error.InvalidQuantParams, detectQuantBits(w2d, s_i32, 64));

    // Mismatched leading dimensions or rank between weight and scales: refused.
    const s_bad_rows = try mk.arr(&.{ 8, 8 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(s_bad_rows);
    const s_3d = try mk.arr(&.{ 1, 4, 8 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(s_3d);
    try testing.expectError(error.InvalidQuantParams, computeQuantParams(&cfg_affine, w2d, s_bad_rows, 512));
    try testing.expectError(error.InvalidQuantParams, computeQuantParams(&cfg_affine, w2d, s_3d, 512));
    try testing.expectError(error.InvalidQuantParams, detectQuantBits(w2d, s_bad_rows, 64));
    try testing.expectError(error.InvalidQuantParams, detectQuantBits(w2d, s_3d, 64));

    // Unhinted mxfp4 (ratio = 4 * 32 = 128) and mxfp8 (ratio = 8 * 32 = 256) inside an affine config
    // match the hinted branch instead of falsely rejecting mxfp4.
    const sf_mxfp4 = try mk.arr(&.{ 4, 16 }, .uint8, s);
    defer _ = mlx.mlx_array_free(sf_mxfp4);
    const qp_mxfp4_uh = try computeQuantParams(&cfg_affine, w2d, sf_mxfp4, null);
    try testing.expectEqual(QuantMode.mxfp4, qp_mxfp4_uh.mode);
    try testing.expectEqual(@as(u32, 4), qp_mxfp4_uh.bits);
    try testing.expectEqual(@as(u32, 32), qp_mxfp4_uh.group_size);
    const qp_mxfp8_uh = try computeQuantParams(&cfg_affine, w8_g128, sf_mxfp4, null);
    try testing.expectEqual(QuantMode.mxfp8, qp_mxfp8_uh.mode);
    try testing.expectEqual(@as(u32, 8), qp_mxfp8_uh.bits);
    try testing.expectEqual(@as(u32, 32), qp_mxfp8_uh.group_size);

    // bindHcLinears eagerly solves affine `inject` against hc_count * hidden_size, even when its
    // ratio (512 = 8*64 = 4*128) would be ambiguous without an in_dim hint under a gs-32 config.
    const cfg_gs32 = ModelConfig{ .hc_count = 4, .hidden_size = 128, .quant_bits = 4, .quant_group_size = 32, .quant_mode = .affine };
    const w_hc = try mk.arr(&.{ 4, 128 }, .uint32, s); // in_dim=512, 8-bit => 512*8/32 = 128 cols
    defer _ = mlx.mlx_array_free(w_hc);
    const s_hc = try mk.arr(&.{ 4, 8 }, .bfloat16, s); // in_dim=512, gs=64 => 8 cols
    defer _ = mlx.mlx_array_free(s_hc);
    const b_hc = try mk.arr(&.{ 4, 8 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(b_hc);
    const w_up = try mk.arr(&.{ 512, 4 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(w_up);
    var hc_w: HcWeights = .{
        .norm_w = .{},
        .down_w = w_hc,
        .down_s = s_hc,
        .down_b = b_hc,
        .up_w = w_up,
        .up_s = .{},
        .up_b = .{},
        .inject = try Linear.bind(&cfg_gs32, w_hc, s_hc, b_hc),
    };
    try bindHcLinears(&hc_w, &cfg_gs32);
    const inj_qp = hc_w.inject.affine.solvedParams() orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u32, 8), inj_qp.bits);
    try testing.expectEqual(@as(u32, 64), inj_qp.group_size);
    try testing.expectEqual(QuantMode.affine, inj_qp.mode);

    // bindSwitchParams handles hidden_size == 0 by falling back to unhinted solve instead of zero in_dim error.
    const cfg_h0 = ModelConfig{ .hidden_size = 0, .moe_intermediate_size = 0, .quant_bits = 4, .quant_group_size = 64, .quant_mode = .affine };
    var mw_h0 = std.mem.zeroInit(MoeMlpWeights, .{
        .switch_gate_w = w2d,
        .switch_gate_s = s2d,
        .switch_up_w = w2d,
        .switch_up_s = s2d,
        .switch_down_w = w2d,
        .switch_down_s = s2d,
    });
    try bindSwitchParams(&mw_h0, &cfg_h0);
    for (mw_h0.switch_qp.?) |qp| {
        try testing.expectEqual(QuantParams{ .bits = 4, .group_size = 64, .mode = .affine }, qp);
    }
}

test "loadHcWeights drops consumed scaled sources from Weights while preserving aliased weights" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const alloc = testing.allocator;
    const hc: u32 = 4;
    const hidden: u32 = 32;
    const base = "language_model.model.layers.0.attn_hyper_connection";

    var w = Weights.init(alloc);
    defer w.deinit();

    const putOnes = struct {
        fn f(weights: *Weights, name: []const u8, shape: []const c_int, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !void {
            var arr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(arr);
            try mlx.check(mlx.mlx_ones(&arr, shape.ptr, @intCast(shape.len), dt, st));
            try mlx.check(mlx.mlx_array_eval(arr));
            const key = try weights.allocator.dupe(u8, name);
            errdefer weights.allocator.free(key);
            try weights.map.put(key, arr);
        }
    }.f;

    // Dense down & inject (transformed via scaleTriple → sources dropped);
    // dense up & norm (zero-copy views → sources retained in weights.map).
    try putOnes(&w, base ++ ".hc_norm.weight", &.{@intCast(hc * hidden)}, .bfloat16, s);
    try putOnes(&w, base ++ ".input_mix_weight_down.weight", &.{ 8, @intCast(hc * hidden) }, .bfloat16, s);
    try putOnes(&w, base ++ ".input_mix_weight_up.weight", &.{ @intCast(hc * hidden), 8 }, .bfloat16, s);
    try putOnes(&w, base ++ ".block_inject_weight.weight", &.{ @intCast(hc), @intCast(hc * hidden) }, .bfloat16, s);
    try testing.expectEqual(@as(usize, 4), w.map.count());

    var owned: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (owned.items) |a| _ = mlx.mlx_array_free(a);
        owned.deinit(alloc);
    }
    const cfg = ModelConfig{ .quant_bits = 0 };
    const loaded = try loadHcWeights(&w, &cfg, base, true, hc, hidden, &owned, alloc, s);

    // Consumed dense sources evicted; aliased non-transformed sources remain intact.
    try testing.expect(w.get(base ++ ".input_mix_weight_down.weight") == null);
    try testing.expect(w.get(base ++ ".block_inject_weight.weight") == null);
    try testing.expect(w.get(base ++ ".input_mix_weight_up.weight") != null);
    try testing.expect(w.get(base ++ ".hc_norm.weight") != null);
    try testing.expectEqual(@as(usize, 2), w.map.count());

    // Scaled values equal 1 / hc = 0.25 and remain valid after source drop.
    try mlx.check(mlx.mlx_array_eval(loaded.down_w));
    try mlx.check(mlx.mlx_array_eval(loaded.inject.weight()));
    var down_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(down_f32);
    try mlx.check(mlx.mlx_astype(&down_f32, loaded.down_w, .float32, s));
    try mlx.check(mlx.mlx_array_eval(down_f32));
    try testing.expectApproxEqAbs(@as(f32, 0.25), mlx.mlx_array_data_float32(down_f32).?[0], 1e-3);
    var inj_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inj_f32);
    try mlx.check(mlx.mlx_astype(&inj_f32, loaded.inject.weight(), .float32, s));
    try mlx.check(mlx.mlx_array_eval(inj_f32));
    try testing.expectApproxEqAbs(@as(f32, 0.25), mlx.mlx_array_data_float32(inj_f32).?[0], 1e-3);

    // Quantized down: scales + biases are scaled & evicted, packed uint32 weight stays aliased!
    var wq = Weights.init(alloc);
    defer wq.deinit();
    try putOnes(&wq, base ++ ".hc_norm.weight", &.{@intCast(hc * hidden)}, .bfloat16, s);
    try putOnes(&wq, base ++ ".input_mix_weight_down.weight", &.{ 8, 16 }, .uint32, s);
    try putOnes(&wq, base ++ ".input_mix_weight_down.scales", &.{ 8, 2 }, .bfloat16, s);
    try putOnes(&wq, base ++ ".input_mix_weight_down.biases", &.{ 8, 2 }, .bfloat16, s);
    try putOnes(&wq, base ++ ".input_mix_weight_up.weight", &.{ @intCast(hc * hidden), 8 }, .bfloat16, s);
    try testing.expectEqual(@as(usize, 5), wq.map.count());

    var owned_q: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (owned_q.items) |a| _ = mlx.mlx_array_free(a);
        owned_q.deinit(alloc);
    }
    const cfg_q = ModelConfig{ .quant_bits = 4, .quant_group_size = 64, .quant_mode = .affine };
    const loaded_q = try loadHcWeights(&wq, &cfg_q, base, false, hc, hidden, &owned_q, alloc, s);
    try testing.expect(wq.get(base ++ ".input_mix_weight_down.weight") != null);
    try testing.expect(wq.get(base ++ ".input_mix_weight_down.scales") == null);
    try testing.expect(wq.get(base ++ ".input_mix_weight_down.biases") == null);
    try testing.expectEqual(@as(usize, 3), wq.map.count());
    try testing.expectEqual(wq.get(base ++ ".input_mix_weight_down.weight").?.ctx, loaded_q.down_w.ctx);
    // Deferred eval of scaled quantized scales/biases after source drop still produces exact 1 / hc = 0.25.
    var qs_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qs_f32);
    try mlx.check(mlx.mlx_astype(&qs_f32, loaded_q.down_s, .float32, s));
    var qb_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qb_f32);
    try mlx.check(mlx.mlx_astype(&qb_f32, loaded_q.down_b, .float32, s));
    var ev_q = [_]mlx.mlx_array{ qs_f32, qb_f32 };
    const ev_q_vec = mlx.mlx_vector_array_new_data(&ev_q, 2);
    defer _ = mlx.mlx_vector_array_free(ev_q_vec);
    try mlx.check(mlx.mlx_eval(ev_q_vec));
    try testing.expectApproxEqAbs(@as(f32, 0.25), mlx.mlx_array_data_float32(qs_f32).?[0], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 0.25), mlx.mlx_array_data_float32(qb_f32).?[0], 1e-3);
}

test "L7 differential parity: Exl3LayerIndex + loadSwitchMlpBankIndexed matches unindexed loadSwitchMlpBank" {
    const t = std.testing;
    const alloc = t.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var cfg = exl3SwitchBankConfig(.{ .n = 64 });
    cfg.num_experts = 3;
    cfg.num_experts_per_tok = 1;

    const putOnes = struct {
        fn f(weights: *Weights, name: []const u8, shape: []const c_int, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !void {
            var arr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(arr);
            try mlx.check(mlx.mlx_ones(&arr, shape.ptr, @intCast(shape.len), dt, st));
            try mlx.check(mlx.mlx_array_eval(arr));
            const key = try weights.allocator.dupe(u8, name);
            errdefer weights.allocator.free(key);
            try weights.map.put(key, arr);
        }
    }.f;

    const populate = struct {
        fn fill(w: *Weights, stream: mlx.mlx_stream) !void {
            // Distractor tensors + leading-zero edge case that must NOT match layer 0.
            for (0..64) |i| {
                var kbuf: [96]u8 = undefined;
                const k = try std.fmt.bufPrint(&kbuf, "model.layers.{d}.self_attn.q_proj.weight", .{i});
                try putOnes(w, k, &.{ 16, 16 }, .bfloat16, stream);
            }
            try putOnes(w, "model.layers.00.mlp.switch_mlp.gate_proj.trellis", &.{ 3, 8, 8, 64 }, .uint16, stream);

            // Layer 0: single-group EXL3 bank; Layer 3: 2-group ragged EXL3 bank.
            try putOnes(w, "model.layers.0.mlp.gate.weight", &.{ 3, 128 }, .bfloat16, stream);
            for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| {
                var kb: [128]u8 = undefined;
                try putOnes(w, try std.fmt.bufPrint(&kb, "model.layers.0.mlp.switch_mlp.{s}.trellis", .{proj}), &.{ 3, 8, 8, 48 }, .uint16, stream);
                try putOnes(w, try std.fmt.bufPrint(&kb, "model.layers.0.mlp.switch_mlp.{s}.suh", .{proj}), &.{ 3, 128 }, .float16, stream);
                try putOnes(w, try std.fmt.bufPrint(&kb, "model.layers.0.mlp.switch_mlp.{s}.svh", .{proj}), &.{ 3, 128 }, .float16, stream);
            }

            try putOnes(w, "model.layers.3.mlp.gate.weight", &.{ 3, 128 }, .bfloat16, stream);
            for (0..2) |g| {
                const e: c_int = @intCast(g + 1);
                for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |proj, p| {
                    const n_tiles: c_int = @intCast(32 + 16 * ((g + p) % 3));
                    var kb: [128]u8 = undefined;
                    try putOnes(w, try std.fmt.bufPrint(&kb, "model.layers.3.mlp.switch_mlp.{s}.g{d}.trellis", .{ proj, g }), &.{ e, 8, 8, n_tiles }, .uint16, stream);
                    try putOnes(w, try std.fmt.bufPrint(&kb, "model.layers.3.mlp.switch_mlp.{s}.g{d}.suh", .{ proj, g }), &.{ e, 128 }, .float16, stream);
                    try putOnes(w, try std.fmt.bufPrint(&kb, "model.layers.3.mlp.switch_mlp.{s}.g{d}.svh", .{ proj, g }), &.{ e, 128 }, .float16, stream);
                }
            }
        }
    }.fill;

    var w_ref = Weights.init(alloc);
    defer w_ref.deinit();
    try populate(&w_ref, s);

    var w_idx = Weights.init(alloc);
    defer w_idx.deinit();
    try populate(&w_idx, s);

    var exl3_idx = try Exl3LayerIndex.build(alloc, &w_idx, "model");
    defer exl3_idx.deinit();
    try t.expectEqual(@as(usize, 9), exl3_idx.layerEntries(0).len);
    try t.expectEqual(@as(usize, 18), exl3_idx.layerEntries(3).len);
    try t.expectEqual(@as(usize, 0), exl3_idx.layerEntries(1).len);

    var buf: [256]u8 = undefined;
    // Layer 0 (ungrouped)
    var ref0 = try loadSwitchMlpBank(&w_ref, &buf, "model", 0, true, &cfg, s);
    defer if (ref0.ragged) |*rb| rb.deinit();
    var got0 = try loadSwitchMlpBankIndexed(&w_idx, &buf, "model", 0, true, &cfg, s, &exl3_idx);
    defer if (got0.ragged) |*rb| rb.deinit();
    try t.expect(ref0.ragged == null and got0.ragged == null);
    try t.expectEqualSlices(c_int, mlx.getShape(ref0.gate_w), mlx.getShape(got0.gate_w));
    try t.expectEqualSlices(c_int, mlx.getShape(ref0.down_b), mlx.getShape(got0.down_b));

    // Layer 3 (grouped ragged + in-place view replacement in weights.map)
    var ref3 = try loadSwitchMlpBank(&w_ref, &buf, "model", 3, true, &cfg, s);
    defer if (ref3.ragged) |*rb| rb.deinit();
    var got3 = try loadSwitchMlpBankIndexed(&w_idx, &buf, "model", 3, true, &cfg, s, &exl3_idx);
    defer if (got3.ragged) |*rb| rb.deinit();
    try t.expect(ref3.ragged != null and got3.ragged != null);
    try t.expectEqual(ref3.ragged.?.count, got3.ragged.?.count);
    for (0..2) |g| {
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| {
            for ([_][]const u8{ "trellis", "suh", "svh" }) |part| {
                var kb: [128]u8 = undefined;
                const k = try std.fmt.bufPrint(&kb, "model.layers.3.mlp.switch_mlp.{s}.g{d}.{s}", .{ proj, g, part });
                const ra = w_ref.get(k).?;
                const ga = w_idx.get(k).?;
                try t.expectEqual(mlx.mlx_array_dtype(ra), mlx.mlx_array_dtype(ga));
                try t.expectEqualSlices(c_int, mlx.getShape(ra), mlx.getShape(ga));
            }
        }
    }

    // Missing layer returns identical error.
    try t.expectEqual(
        loadSwitchMlpBank(&w_ref, &buf, "model", 1, true, &cfg, s),
        loadSwitchMlpBankIndexed(&w_idx, &buf, "model", 1, true, &cfg, s, &exl3_idx),
    );
}

test "Cooler indexed switch bank drops each copied group and pins the fourth layer" {
    try mlx.requireGpu();
    const metal = @import("metal.zig");
    const pin = @import("wired_pin.zig");
    const enabled = mlx.engine.enabled;
    defer test_support.restoreEngine(enabled);
    mlx.engine.enabled = true;
    const own = mlx.engine.own_weights;
    mlx.engine.own_weights = true;
    defer mlx.engine.own_weights = own;
    const stream = mlx.engine.stream();
    const scope = mlx.engine.enter(stream);
    defer scope.end();
    defer mlx.engine.close();
    const Pins = struct {
        var caller: std.Thread.Id = undefined;
        var async_calls: usize = 0;
        fn lock(_: [*]const u8, _: usize) i32 {
            if (std.Thread.getCurrentId() != caller) async_calls += 1;
            return 0;
        }
        fn unlock(_: [*]const u8, _: usize) void {}
    };
    model_weights.joinAndPinPending();
    Pins.caller = std.Thread.getCurrentId();
    Pins.async_calls = 0;
    const mode = pin.getMode();
    pin.setMode(.auto);
    defer pin.setMode(mode);
    pin.setHooksForTest(Pins.lock, Pins.unlock);
    defer pin.setHooksForTest(null, null);
    const baseline = model_weights.ownedRegionCount();
    var cfg = exl3SwitchBankConfig(.{ .n = 64 });
    cfg.num_experts_per_tok = 1;
    var buf: [256]u8 = undefined;
    for ([_]bool{ true, false }) |fail_second| {
        var weights = Weights.init(testing.allocator);
        defer weights.deinit();
        for (0..2) |g| {
            for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| {
                for ([_][]const u8{ "trellis", "suh", "svh" }, 0..) |part, i| {
                    const key = try std.fmt.allocPrint(testing.allocator, "model.layers.3.mlp.switch_mlp.{s}.g{d}.{s}", .{ proj, g, part });
                    errdefer testing.allocator.free(key);
                    const shape: []const c_int = if (i == 0) &.{ 2, 8, 8, 64 } else &.{ 2, 128 };
                    const len: usize = if (i == 0) 16384 else 512;
                    var region: ?*model_weights.MappedRegion = try model_weights.ownedRegionUnpinned(len);
                    @memset(region.?.ptr[0..len], @intCast(g + 1));
                    const arr = try model_weights.wrapOwned(&region, shape, if (i == 0) .uint16 else .float16);
                    errdefer _ = mlx.mlx_array_free(arr);
                    try weights.map.put(key, arr);
                }
            }
        }
        var index = try Exl3LayerIndex.build(testing.allocator, &weights, "model");
        defer index.deinit();
        try testing.expectEqual(baseline + 18, model_weights.ownedRegionCount());
        if (fail_second) {
            // hostBytes evaluates nine parts per group. Fail on group one's first part.
            mlx.fault.arm(10);
            const result = loadSwitchMlpBankIndexed(&weights, &buf, "model", 3, true, &cfg, stream, &index);
            mlx.fault.disarm();
            try testing.expectError(error.MlxError, result);
            try testing.expect(mlx.fault.didFire());
            try testing.expectEqual(baseline + 9, model_weights.ownedRegionCount());
            for (index.layerEntries(3)) |ref| {
                try testing.expectEqual(std.mem.indexOf(u8, ref.suffix, ".g0.") != null, weights.get(ref.key).?.ctx == null);
            }
            continue;
        }
        try testing.expect(metal.residentDirty());
        var bank = try loadSwitchMlpBankIndexed(&weights, &buf, "model", 3, true, &cfg, stream, &index);
        defer bank.ragged.?.deinit();
        model_weights.joinAndPinPending();
        try testing.expectEqual(@as(usize, 9), Pins.async_calls);
        try testing.expect(!metal.residentDirty());
        try testing.expectEqual(baseline + 9, model_weights.ownedRegionCount());
        for (index.layerEntries(3)) |ref| {
            const view = weights.get(ref.key).?;
            try testing.expect(mlx.engine.isMapped(view));
            const expected: u8 = if (std.mem.indexOf(u8, ref.suffix, ".g0.") != null) 1 else 2;
            try testing.expectEqual(expected, mlx.mlx_array_data_uint8(view).?[0]);
        }
    }
    try testing.expectEqual(baseline, model_weights.ownedRegionCount());
}
