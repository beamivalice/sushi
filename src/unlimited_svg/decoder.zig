//! Native MLX 12-layer MHA + MoE decoder for `baidu/Unlimited-SVG`.
//!
//! Architecture (verified against `modeling_deepseekv2.py` `mha_eager = LlamaAttention`):
//! - Embedding: `model.embed_tokens.weight [129280, 1280]` BF16
//! - 12 Transformer layers:
//!   - RMSNorm (`eps = 1e-6`) -> MHA (`10` Q/KV heads x `128d`, no attn bias, fused QKV `[1280, 3840]`)
//!     -> standard non-interleaved RoPE (`traditional = false`, `base = 10000.0`)
//!     -> `KVCache.update` (supports BF16 + KV8/KV6/KV4 automatically!) -> causal SDPA -> `o_proj`
//!   - RMSNorm (`eps = 1e-6`) ->
//!     - Layer 0: Dense SwiGLU (`gate_up` fused `[1280, 13696]`, `down [6848, 1280]`)
//!     - Layers 1..11: MoE (`64` routed experts stacked & fused into `gate_up [64, 1280, 1792]` +
//!       `down [64, 896, 1280]` dispatched via 2 `mlx_gather_mm` calls; f32 router `softmax` ->
//!       greedy `top-6` with `norm_topk_prob = false`, `routed_scaling_factor = 1.0`; plus fused
//!       2x shared expert SwiGLU `[1280, 3584]` / `[1792, 1280]`)
//! - Final RMSNorm (`eps = 1e-6`) -> `lm_head [129280, 1280]` BF16
const std = @import("std");
const mlx = @import("../mlx.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const model_weights = @import("../model_weights.zig");
const kv_cache = @import("../kv_cache.zig");
const cfg_mod = @import("unlimited_svg_config.zig");

/// Zero-copy fused Metal KV8 decode SDPA (`ensure_row_contiguous = false`, reading live KVCache
/// slices via `*_strides`). Supports `head_dim = 128`, `bits = 8`, `group_size = 64` (2 groups).
/// Uses 8 SIMDgroups (256 threads) per head striding over `T_kv`, followed by a cross-SIMDgroup
/// online softmax merge — zero KV8 dequantization allocation on every decode token!
var kv8_decode_sdpa_kernel: ?mlx.mlx_fast_metal_kernel = null;

const KV8_DECODE_SDPA_SRC: [:0]const u8 =
    \\constexpr uint D = 128;
    \\constexpr uint NSG = 8;
    \\const uint lane = thread_position_in_threadgroup.x; // 0..31 (4 elems/lane = 128)
    \\const uint sg   = thread_position_in_threadgroup.y; // 0..7
    \\const uint head = threadgroup_position_in_grid.z;   // 0..H-1
    \\const uint T_kv = k_q_shape[2];
    \\const uint g    = lane >> 4; // 0 for lanes 0..15, 1 for lanes 16..31 (group_size = 64)
    \\
    \\const uint q_base = head * q_strides[1] + lane * 4;
    \\const float q0 = float(q[q_base + 0]) * 0.08838834764831845f; // 1/sqrt(128)
    \\const float q1 = float(q[q_base + 1]) * 0.08838834764831845f;
    \\const float q2 = float(q[q_base + 2]) * 0.08838834764831845f;
    \\const float q3 = float(q[q_base + 3]) * 0.08838834764831845f;
    \\
    \\const uint kq_h = head * k_q_strides[1];
    \\const uint ks_h = head * k_s_strides[1];
    \\const uint kb_h = head * k_b_strides[1];
    \\const uint vq_h = head * v_q_strides[1];
    \\const uint vs_h = head * v_s_strides[1];
    \\const uint vb_h = head * v_b_strides[1];
    \\
    \\const uint kq_ts = k_q_strides[2];
    \\const uint ks_ts = k_s_strides[2];
    \\const uint kb_ts = k_b_strides[2];
    \\const uint vq_ts = v_q_strides[2];
    \\const uint vs_ts = v_s_strides[2];
    \\const uint vb_ts = v_b_strides[2];
    \\
    \\float m_val = -1e30f;
    \\float l_val = 0.0f;
    \\float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    \\
    \\for (uint t = sg; t < T_kv; t += NSG) {
    \\    const uint32_t kpack = k_q[kq_h + t * kq_ts + lane];
    \\    const float ks = float(k_s[ks_h + t * ks_ts + g]);
    \\    const float kb = float(k_b[kb_h + t * kb_ts + g]);
    \\    const float k0 = float(kpack & 0xFFu) * ks + kb;
    \\    const float k1 = float((kpack >> 8) & 0xFFu) * ks + kb;
    \\    const float k2 = float((kpack >> 16) & 0xFFu) * ks + kb;
    \\    const float k3 = float((kpack >> 24) & 0xFFu) * ks + kb;
    \\    const float score = simd_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
    \\
    \\    const uint32_t vpack = v_q[vq_h + t * vq_ts + lane];
    \\    const float vs = float(v_s[vs_h + t * vs_ts + g]);
    \\    const float vb = float(v_b[vb_h + t * vb_ts + g]);
    \\    const float v0 = float(vpack & 0xFFu) * vs + vb;
    \\    const float v1 = float((vpack >> 8) & 0xFFu) * vs + vb;
    \\    const float v2 = float((vpack >> 16) & 0xFFu) * vs + vb;
    \\    const float v3 = float((vpack >> 24) & 0xFFu) * vs + vb;
    \\
    \\    const float m_new = max(m_val, score);
    \\    const float alpha = metal::fast::exp(m_val - m_new);
    \\    const float p = metal::fast::exp(score - m_new);
    \\    l_val = l_val * alpha + p;
    \\    a0 = a0 * alpha + p * v0;
    \\    a1 = a1 * alpha + p * v1;
    \\    a2 = a2 * alpha + p * v2;
    \\    a3 = a3 * alpha + p * v3;
    \\    m_val = m_new;
    \\}
    \\
    \\threadgroup float sh_m[NSG];
    \\threadgroup float sh_l[NSG];
    \\threadgroup float sh_a[NSG][D];
    \\if (lane == 0) {
    \\    sh_m[sg] = m_val;
    \\    sh_l[sg] = l_val;
    \\}
    \\sh_a[sg][lane * 4 + 0] = a0;
    \\sh_a[sg][lane * 4 + 1] = a1;
    \\sh_a[sg][lane * 4 + 2] = a2;
    \\sh_a[sg][lane * 4 + 3] = a3;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\if (sg == 0) {
    \\    float m_tot = sh_m[0];
    \\    for (uint i = 1; i < NSG; ++i) m_tot = max(m_tot, sh_m[i]);
    \\    float l_tot = 0.0f;
    \\    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    \\    for (uint i = 0; i < NSG; ++i) {
    \\        const float w = (sh_l[i] > 0.0f) ? metal::fast::exp(sh_m[i] - m_tot) : 0.0f;
    \\        l_tot += sh_l[i] * w;
    \\        o0 += sh_a[i][lane * 4 + 0] * w;
    \\        o1 += sh_a[i][lane * 4 + 1] * w;
    \\        o2 += sh_a[i][lane * 4 + 2] * w;
    \\        o3 += sh_a[i][lane * 4 + 3] * w;
    \\    }
    \\    const float inv_l = 1.0f / l_tot;
    \\    const uint o_base = head * D + lane * 4;
    \\    out[o_base + 0] = bfloat(o0 * inv_l);
    \\    out[o_base + 1] = bfloat(o1 * inv_l);
    \\    out[o_base + 2] = bfloat(o2 * inv_l);
    \\    out[o_base + 3] = bfloat(o3 * inv_l);
    \\}
;

fn getKv8DecodeKernel() !mlx.mlx_fast_metal_kernel {
    if (kv8_decode_sdpa_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "q", "k_q", "k_s", "k_b", "v_q", "v_s", "v_b" };
    const outs = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    // ensure_row_contiguous = false so KVCache pre-allocated strided views are read zero-copy!
    const k = mlx.mlx_fast_metal_kernel_new("sushi_usvg_kv8_decode_sdpa", iv, ov, KV8_DECODE_SDPA_SRC, "", false, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    kv8_decode_sdpa_kernel = k;
    return k;
}

fn launchKv8DecodeSdpa(s: mlx.mlx_stream, q: Arr, kv_view: *const kv_cache.DenseKVView, n_heads: c_int) !Arr {
    const k = try getKv8DecodeKernel();
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const out_shape = [_]c_int{ 1, n_heads, 1, 128 };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, out_shape.len, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, 8, n_heads));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 8, 1));
    const ins = [_]Arr{
        q,
        kv_view.k_triple_q,
        kv_view.k_triple_scales,
        kv_view.k_triple_biases,
        kv_view.v_triple_q,
        kv_view.v_triple_scales,
        kv_view.v_triple_biases,
    };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

const Arr = mlx.mlx_array;
const nil = Arr{ .ctx = null };

fn freeArr(a: *Arr) void {
    if (a.ctx != null) {
        _ = mlx.mlx_array_free(a.*);
        a.* = nil;
    }
}

fn retainWeight(weights: *const model_weights.Weights, key: []const u8) !Arr {
    const src = weights.get(key) orelse return error.MissingWeight;
    return Ops.share(src);
}

/// Zero-copy transposed view of a contiguous `[out, in]` weight matrix (`[in, out]` with stride-1 along `in`).
/// Keeping `in` contiguous lets MLX dispatch coalesced row-major `mv` / `gather_mv` kernels on M5 Max
/// instead of strided column-major reads, and avoids copying 6.7 GB of weights at model load.
fn retainLinearT(weights: *const model_weights.Weights, key: []const u8, s: mlx.mlx_stream) !Arr {
    const src = weights.get(key) orelse return error.MissingWeight;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_transpose_axes(&out, src, &[_]c_int{ 1, 0 }, 2, s));
    return out;
}

/// Concatenates `parts` along axis 0 (`[sum(out_i), in]`, contiguous along `in`), evaluates once,
/// and returns a zero-copy `[in, sum(out_i)]` transposed view.
fn fuseLinearT(parts: []const Arr, s: mlx.mlx_stream) !Arr {
    const vec = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cat);
    try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 0, s));
    try mlx.check(mlx.mlx_array_eval(cat));
    var t = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(t);
    try mlx.check(mlx.mlx_transpose_axes(&t, cat, &[_]c_int{ 1, 0 }, 2, s));
    return t;
}

// Compiled fused SwiGLU: `silu(gu[..., :I]) * gu[..., I:]` in one Metal kernel instead of slice+slice+sigmoid+mul+mul.
var swiglu_compiled: ?mlx.mlx_closure = null;

fn swigluBody(res: *mlx.mlx_vector_array, input: mlx.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
    var gate = mlx.mlx_array_new();
    var up = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate);
    defer _ = mlx.mlx_array_free(up);
    if (mlx.mlx_vector_array_get(&gate, input, 0) != 0) return -1;
    if (mlx.mlx_vector_array_get(&up, input, 1) != 0) return -1;
    const s = mlx.gpuStream();
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    if (mlx.mlx_sigmoid(&sig, gate, s) != 0) return -1;
    var sg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sg);
    if (mlx.mlx_multiply(&sg, gate, sig, s) != 0) return -1;
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    if (mlx.mlx_multiply(&out, sg, up, s) != 0) return -1;
    res.* = mlx.mlx_vector_array_new_data(&[_]Arr{out}, 1);
    return 0;
}

fn compiledSwiGlu(o: *Ops, gate: Arr, up: Arr) !Arr {
    if (mlx.streamIsGpu(o.s)) {
        if (swiglu_compiled == null) {
            const raw = mlx.mlx_closure_new_func_payload(&swigluBody, null, null);
            defer _ = mlx.mlx_closure_free(raw);
            var comp = mlx.mlx_closure{ .ctx = null };
            if (mlx.mlx_compile(&comp, raw, true) == 0 and comp.ctx != null) {
                swiglu_compiled = comp;
            }
        }
        if (swiglu_compiled) |c| {
            const iv = mlx.mlx_vector_array_new_data(&[_]Arr{ gate, up }, 2);
            defer _ = mlx.mlx_vector_array_free(iv);
            var ov = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ov);
            if (mlx.mlx_closure_apply(&ov, c, iv) == 0) {
                var out = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(out);
                try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
                return o.own(out);
            }
        }
    }
    return o.binary(.mul, try o.silu(gate), up);
}

const FfnWeights = union(enum) {
    dense: struct {
        gate_up_w: Arr = nil, // [hidden, 2 * inter]
        down_w: Arr = nil, // [inter, hidden]
    },
    moe: struct {
        router_w_f32_t: Arr = nil, // [hidden, n_experts] FP32
        routed_gate_up_w: Arr = nil, // [n_experts, hidden, 2 * moe_inter] BF16
        routed_down_w: Arr = nil, // [n_experts, moe_inter, hidden] BF16
        shared_gate_up_w: Arr = nil, // [hidden, 2 * shared_inter] BF16
        shared_down_w: Arr = nil, // [shared_inter, hidden] BF16
    },

    fn deinit(self: *FfnWeights) void {
        switch (self.*) {
            .dense => |*d| {
                freeArr(&d.gate_up_w);
                freeArr(&d.down_w);
            },
            .moe => |*m| {
                freeArr(&m.router_w_f32_t);
                freeArr(&m.routed_gate_up_w);
                freeArr(&m.routed_down_w);
                freeArr(&m.shared_gate_up_w);
                freeArr(&m.shared_down_w);
            },
        }
    }
};

const LayerWeights = struct {
    in_norm: Arr = nil,
    qkv_w: Arr = nil, // fused [hidden, 3 * hidden]
    o_w: Arr = nil, // [hidden, hidden]
    post_norm: Arr = nil,
    ffn: FfnWeights = .{ .dense = .{} },

    fn deinit(self: *LayerWeights) void {
        freeArr(&self.in_norm);
        freeArr(&self.qkv_w);
        freeArr(&self.o_w);
        freeArr(&self.post_norm);
        self.ffn.deinit();
    }
};

pub const Decoder = struct {
    allocator: std.mem.Allocator,
    cfg: cfg_mod.Config,
    s: mlx.mlx_stream,

    embed_tokens: Arr = nil, // [vocab, hidden] BF16
    layers: []LayerWeights = &.{},
    norm: Arr = nil, // [hidden] BF16
    lm_head_t: Arr = nil, // [hidden, vocab] BF16

    pub fn init(allocator: std.mem.Allocator, cfg: cfg_mod.Config, weights: *const model_weights.Weights, s: mlx.mlx_stream) !Decoder {
        var self = Decoder{
            .allocator = allocator,
            .cfg = cfg,
            .s = s,
        };
        errdefer self.deinit();

        self.embed_tokens = try retainWeight(weights, "model.embed_tokens.weight");
        self.norm = try retainWeight(weights, "model.norm.weight");
        self.lm_head_t = try retainLinearT(weights, "lm_head.weight", s);

        self.layers = try allocator.alloc(LayerWeights, cfg.num_hidden_layers);
        for (self.layers) |*l| l.* = .{};

        var key_buf: [160]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            const l = &self.layers[li];
            l.in_norm = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.layers.{d}.input_layernorm.weight", .{li}) catch unreachable);
            const qw = weights.get(std.fmt.bufPrint(&key_buf, "model.layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable) orelse return error.MissingWeight;
            const kw = weights.get(std.fmt.bufPrint(&key_buf, "model.layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable) orelse return error.MissingWeight;
            const vw = weights.get(std.fmt.bufPrint(&key_buf, "model.layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable) orelse return error.MissingWeight;
            l.qkv_w = try fuseLinearT(&.{ qw, kw, vw }, s);
            l.o_w = try retainLinearT(weights, std.fmt.bufPrint(&key_buf, "model.layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, s);
            l.post_norm = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable);

            if (!cfg.isMoeLayer(@intCast(li))) {
                const gw = weights.get(std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable) orelse return error.MissingWeight;
                const uw = weights.get(std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable) orelse return error.MissingWeight;
                const dw = try retainLinearT(weights, std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, s);
                errdefer _ = mlx.mlx_array_free(dw);
                l.ffn = .{ .dense = .{
                    .gate_up_w = try fuseLinearT(&.{ gw, uw }, s),
                    .down_w = dw,
                } };
            } else {
                const n_exp = cfg.n_routed_experts;
                // Router in FP32 row-major `[n_experts, hidden]` with zero-copy transposed view `[hidden, n_experts]`.
                const raw_gate = weights.get(std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.gate.weight", .{li}) catch unreachable) orelse return error.MissingWeight;
                var gate_f32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(gate_f32);
                try mlx.check(mlx.mlx_astype(&gate_f32, raw_gate, .float32, s));
                try mlx.check(mlx.mlx_array_eval(gate_f32));
                var gate_t = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(gate_t);
                try mlx.check(mlx.mlx_transpose_axes(&gate_t, gate_f32, &[_]c_int{ 1, 0 }, 2, s));

                // Stack 64 routed experts into fused `[E, hidden, 2*moe_inter]` and `[E, moe_inter, hidden]`.
                const gu_list = try allocator.alloc(Arr, n_exp);
                @memset(gu_list, nil);
                defer {
                    for (gu_list) |*a| freeArr(a);
                    allocator.free(gu_list);
                }
                const dn_list = try allocator.alloc(Arr, n_exp);
                @memset(dn_list, nil);
                defer {
                    for (dn_list) |*a| freeArr(a);
                    allocator.free(dn_list);
                }
                for (0..n_exp) |e| {
                    const eg = weights.get(std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.experts.{d}.gate_proj.weight", .{ li, e }) catch unreachable) orelse return error.MissingWeight;
                    const eu = weights.get(std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.experts.{d}.up_proj.weight", .{ li, e }) catch unreachable) orelse return error.MissingWeight;
                    const ed = weights.get(std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.experts.{d}.down_proj.weight", .{ li, e }) catch unreachable) orelse return error.MissingWeight;
                    // Per-expert concat [2*I, H] (transposed in batch after stack!)
                    const v_gu = mlx.mlx_vector_array_new_data(&[_]Arr{ eg, eu }, 2);
                    defer _ = mlx.mlx_vector_array_free(v_gu);
                    var cat = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(cat);
                    try mlx.check(mlx.mlx_concatenate_axis(&cat, v_gu, 0, s));
                    gu_list[e] = cat;
                    dn_list[e] = try Ops.share(ed);
                }

                // Stack row-major `[E, 2I, H]` (contiguous along H) and return zero-copy `[E, H, 2I]` view
                // so `mlx_gather_mm` dispatches coalesced row-major `gather_mv` on M5 Max!
                const gu_bank: Arr = blk: {
                    const vec = mlx.mlx_vector_array_new_data(gu_list.ptr, gu_list.len);
                    defer _ = mlx.mlx_vector_array_free(vec);
                    var stacked = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(stacked);
                    try mlx.check(mlx.mlx_stack_axis(&stacked, vec, 0, s)); // [E, 2I, H] contiguous!
                    try mlx.check(mlx.mlx_array_eval(stacked));
                    var tr = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(tr);
                    try mlx.check(mlx.mlx_transpose_axes(&tr, stacked, &[_]c_int{ 0, 2, 1 }, 3, s)); // zero-copy [E, H, 2I]
                    break :blk tr;
                };
                errdefer _ = mlx.mlx_array_free(gu_bank);

                const dn_bank: Arr = blk: {
                    const vec = mlx.mlx_vector_array_new_data(dn_list.ptr, dn_list.len);
                    defer _ = mlx.mlx_vector_array_free(vec);
                    var stacked = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(stacked);
                    try mlx.check(mlx.mlx_stack_axis(&stacked, vec, 0, s)); // [E, H, I] contiguous!
                    try mlx.check(mlx.mlx_array_eval(stacked));
                    var tr = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(tr);
                    try mlx.check(mlx.mlx_transpose_axes(&tr, stacked, &[_]c_int{ 0, 2, 1 }, 3, s)); // zero-copy [E, I, H]
                    break :blk tr;
                };
                errdefer _ = mlx.mlx_array_free(dn_bank);

                var sh_gu: Arr = nil;
                var sh_dn: Arr = nil;
                errdefer freeArr(&sh_gu);
                errdefer freeArr(&sh_dn);
                if (cfg.n_shared_experts > 0) {
                    const sg = weights.get(std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.shared_experts.gate_proj.weight", .{li}) catch unreachable) orelse return error.MissingWeight;
                    const su = weights.get(std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.shared_experts.up_proj.weight", .{li}) catch unreachable) orelse return error.MissingWeight;
                    sh_gu = try fuseLinearT(&.{ sg, su }, s);
                    sh_dn = try retainLinearT(weights, std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.shared_experts.down_proj.weight", .{li}) catch unreachable, s);
                }

                l.ffn = .{ .moe = .{
                    .router_w_f32_t = gate_t,
                    .routed_gate_up_w = gu_bank,
                    .routed_down_w = dn_bank,
                    .shared_gate_up_w = sh_gu,
                    .shared_down_w = sh_dn,
                } };
            }
        }
        return self;
    }

    pub fn deinit(self: *Decoder) void {
        freeArr(&self.embed_tokens);
        for (self.layers) |*l| l.deinit();
        if (self.layers.len > 0) self.allocator.free(self.layers);
        self.layers = &.{};
        freeArr(&self.norm);
        freeArr(&self.lm_head_t);
    }

    /// Raw token embedding lookup `[B, T] -> [B, T, hidden]` BF16 (caller owns returned array).
    pub fn rawEmbedding(self: *const Decoder, ids: Arr) !Arr {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_take_axis(&out, self.embed_tokens, ids, 0, self.s));
        return out;
    }

    /// Projects final hidden state `[B, T, hidden]` through `lm_head` -> `[B, T, vocab]` BF16.
    pub fn projectHead(self: *const Decoder, x: Arr) !Arr {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_matmul(&out, x, self.lm_head_t, self.s));
        return out;
    }

    /// Forward pass returning last-token logits `[1, 1, vocab]` (or all tokens if `last_only == false`),
    /// updating `cache` in place and advancing `cache.step`.
    pub fn forward(
        self: *const Decoder,
        ids: Arr,
        embedded_override: ?Arr,
        cache: *kv_cache.KVCache,
        last_only: bool,
    ) !Arr {
        const s = self.s;
        const sh = mlx.getShape(ids);
        const seq_len: c_int = sh[1];
        const offset: c_int = @intCast(cache.step);
        const hidden: c_int = @intCast(self.cfg.hidden_size);
        const n_heads: c_int = @intCast(self.cfg.num_attention_heads);
        const head_dim: c_int = @intCast(self.cfg.head_dim);
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const max_seq: u32 = self.cfg.max_position_embeddings;

        var h: Arr = if (embedded_override) |emb| try Ops.share(emb) else try self.rawEmbedding(ids);
        defer freeArr(&h);

        for (self.layers, 0..) |*layer, li| {
            var o: Ops = .{ .s = s };
            defer o.deinit();

            // 1. Pre-attention RMSNorm + Fused QKV
            const x_norm = try o.rms(h, layer.in_norm, self.cfg.rms_norm_eps);
            const qkv = try o.binary(.mm, x_norm, layer.qkv_w); // [1, T, 3*H]
            const q_raw = try o.transpose(try o.reshape(try o.slice(qkv, 2, 0, hidden), &.{ 1, seq_len, n_heads, head_dim }), &.{ 0, 2, 1, 3 });
            const k_raw = try o.transpose(try o.reshape(try o.slice(qkv, 2, hidden, 2 * hidden), &.{ 1, seq_len, n_heads, head_dim }), &.{ 0, 2, 1, 3 });
            const v_new = try o.transpose(try o.reshape(try o.slice(qkv, 2, 2 * hidden, 3 * hidden), &.{ 1, seq_len, n_heads, head_dim }), &.{ 0, 2, 1, 3 });

            // Standard Llama non-interleaved RoPE (`traditional = false`, `base = 10000.0`).
            const q_rope = try o.slot();
            try mlx.check(mlx.mlx_fast_rope(q_rope, q_raw, head_dim, false, mlx.mlx_optional_float.some(self.cfg.rope_theta), 1.0, offset, nil, s));
            const k_rope = try o.slot();
            try mlx.check(mlx.mlx_fast_rope(k_rope, k_raw, head_dim, false, mlx.mlx_optional_float.some(self.cfg.rope_theta), 1.0, offset, nil, s));

            // KV Cache update (packed-first: avoids dequantizing the whole KV8 cache every token!).
            var kv_view = try cache.updatePacked(@intCast(li), k_rope.*, v_new, s, max_seq);
            defer kv_view.deinit();

            const attn_out: Arr = if (seq_len == 1 and kv_view.has_quant_triple and kv_view.bits == 8 and kv_view.group_size == 64 and head_dim == 128 and mlx.streamIsGpu(s))
                try o.own(try launchKv8DecodeSdpa(s, q_rope.*, &kv_view, n_heads))
            else if (seq_len > 1 and offset == 0) blk_pf: {
                // Single-pass prefill at offset 0: attend directly over live BF16 (k_rope, v_new)
                // on NAX FlashAttention without reading back or dequantizing KV8!
                const slot = try o.slot();
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(slot, q_rope.*, k_rope.*, v_new, attn_scale, "causal", nil, nil, false, s));
                break :blk_pf slot.*;
            } else blk_dn: {
                try kv_view.dense(s);
                const mask_mode: [*:0]const u8 = if (seq_len > 1) "causal" else "";
                const slot = try o.slot();
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(slot, q_rope.*, kv_view.k, kv_view.v, attn_scale, mask_mode, nil, nil, false, s));
                break :blk_dn slot.*;
            };
            const attn_flat = try o.reshape(try o.transpose(attn_out, &.{ 0, 2, 1, 3 }), &.{ 1, seq_len, hidden });
            const h1 = try o.binary(.add, h, try o.binary(.mm, attn_flat, layer.o_w));

            // 2. Post-attention RMSNorm + Dense or MoE FFN
            const ffn_in = try o.rms(h1, layer.post_norm, self.cfg.rms_norm_eps);
            const ffn_out: Arr = switch (layer.ffn) {
                .dense => |d| blk: {
                    const inter: c_int = @intCast(self.cfg.intermediate_size);
                    const gu = try o.binary(.mm, ffn_in, d.gate_up_w);
                    const gate = try o.slice(gu, 2, 0, inter);
                    const up = try o.slice(gu, 2, inter, 2 * inter);
                    const act = try compiledSwiGlu(&o, gate, up);
                    break :blk try o.binary(.mm, act, d.down_w);
                },
                .moe => |m| blk: {
                    const n_exp: c_int = @intCast(self.cfg.n_routed_experts);
                    const top_k: c_int = @intCast(self.cfg.num_experts_per_tok);
                    const moe_inter: c_int = @intCast(self.cfg.moe_intermediate_size);

                    // Router in FP32: softmax(-1) -> greedy top-k (`argpartition` at `n_exp - top_k`)
                    const flat_f32 = try o.cast(try o.reshape(ffn_in, &.{ seq_len, hidden }), .float32);
                    const logits_r = try o.binary(.mm, flat_f32, m.router_w_f32_t); // [T, E] f32
                    const scores = try o.softmax(logits_r, -1); // [T, E] f32
                    const part_idx = try o.slot();
                    try mlx.check(mlx.mlx_argpartition_axis(part_idx, scores, n_exp - top_k, -1, s));
                    const topk_idx = try o.slice(part_idx.*, 1, n_exp - top_k, n_exp); // [T, K] uint32
                    const topk_w_raw = try o.slot();
                    try mlx.check(mlx.mlx_take_along_axis(topk_w_raw, scores, topk_idx, -1, s)); // [T, K] f32
                    var topk_w = topk_w_raw.*;
                    if (self.cfg.norm_topk_prob and top_k > 1) {
                        const denom = try o.binary(.add, try o.reduce(topk_w, -1, false, true), try o.scalar(1e-20, .float32));
                        topk_w = try o.binary(.div, topk_w, denom);
                    }
                    if (self.cfg.routed_scaling_factor != 1.0) {
                        topk_w = try o.binary(.mul, topk_w, try o.scalar(self.cfg.routed_scaling_factor, .float32));
                    }

                    // Routed experts via 2 fused `mlx_gather_mm` calls:
                    // On prefill (`seq_len >= 16`), sort by expert ID so `sorted_indices = true`
                    // turns `T*K` scattered GEMVs into coalesced dense per-expert GEMMs!
                    const exp_f32: Arr = if (seq_len >= 16) blk_sort: {
                        const n_pairs: c_int = seq_len * top_k;
                        const flat_idx = try o.reshape(topk_idx, &.{n_pairs});
                        const order = try o.slot();
                        try mlx.check(mlx.mlx_argsort_axis(order, flat_idx, 0, s));
                        const inv_order = try o.slot();
                        try mlx.check(mlx.mlx_argsort_axis(inv_order, order.*, 0, s));
                        const sorted_exp = try o.take(flat_idx, order.*, 0);
                        const k_div = try o.own(try mlx.newInt(top_k));
                        const sorted_tok = try o.slot();
                        try mlx.check(mlx.mlx_floor_divide(sorted_tok, order.*, k_div, s));

                        const x_rows = try o.reshape(ffn_in, &.{ seq_len, 1, hidden });
                        const gu = try o.slot();
                        try mlx.check(mlx.mlx_gather_mm(gu, x_rows, m.routed_gate_up_w, sorted_tok.*, sorted_exp, true, s));
                        const gate = try o.slice(gu.*, 2, 0, moe_inter);
                        const up = try o.slice(gu.*, 2, moe_inter, 2 * moe_inter);
                        const act = try compiledSwiGlu(&o, gate, up);
                        const exp_sorted = try o.slot();
                        try mlx.check(mlx.mlx_gather_mm(exp_sorted, act, m.routed_down_w, nil, sorted_exp, true, s));
                        const unsort = try o.take(try o.reshape(exp_sorted.*, &.{ n_pairs, hidden }), inv_order.*, 0);
                        break :blk_sort try o.cast(try o.reshape(unsort, &.{ seq_len, top_k, hidden }), .float32);
                    } else blk_unsort: {
                        const x_in = try o.reshape(ffn_in, &.{ seq_len, 1, 1, hidden });
                        const gu = try o.slot();
                        try mlx.check(mlx.mlx_gather_mm(gu, x_in, m.routed_gate_up_w, nil, topk_idx, false, s));
                        const gate = try o.slice(gu.*, 3, 0, moe_inter);
                        const up = try o.slice(gu.*, 3, moe_inter, 2 * moe_inter);
                        const act = try compiledSwiGlu(&o, gate, up); // [T, K, 1, moe_inter]
                        const exp_out = try o.slot();
                        try mlx.check(mlx.mlx_gather_mm(exp_out, act, m.routed_down_w, nil, topk_idx, false, s)); // [T, K, 1, H]
                        break :blk_unsort try o.cast(try o.reshape(exp_out.*, &.{ seq_len, top_k, hidden }), .float32);
                    };

                    // Weighted sum in FP32 matching `modeling_deepseekv2.py:697`, cast back to BF16.
                    const w_exp = try o.reshape(topk_w, &.{ seq_len, top_k, 1 });
                    const routed = try o.cast(try o.reshape(try o.reduce(try o.binary(.mul, exp_f32, w_exp), 1, false, false), &.{ 1, seq_len, hidden }), .bfloat16);

                    if (m.shared_gate_up_w.ctx != null) {
                        const sh_inter: c_int = @intCast(self.cfg.moe_intermediate_size * self.cfg.n_shared_experts);
                        const sgu = try o.binary(.mm, ffn_in, m.shared_gate_up_w);
                        const sg = try o.slice(sgu, 2, 0, sh_inter);
                        const su = try o.slice(sgu, 2, sh_inter, 2 * sh_inter);
                        const sact = try compiledSwiGlu(&o, sg, su);
                        const shared = try o.binary(.mm, sact, m.shared_down_w);
                        break :blk try o.binary(.add, routed, shared);
                    }
                    break :blk routed;
                },
            };

            const next_h = try o.result(try o.binary(.add, h1, ffn_out));
            freeArr(&h);
            h = next_h;
        }

        // Note: `KVCache.update` already increments `cache.step` on layer 0.

        // Final RMSNorm + lm_head (slice last token first when `last_only` to save [1063 x 129280] matmul on prefill!)
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const final_h = if (last_only and seq_len > 1) try o.slice(h, 1, seq_len - 1, seq_len) else h;
        const normed = try o.rms(final_h, self.norm, self.cfg.rms_norm_eps);
        const logits = try o.result(try o.binary(.mm, normed, self.lm_head_t));
        errdefer _ = mlx.mlx_array_free(logits);
        return logits;
    }
};
