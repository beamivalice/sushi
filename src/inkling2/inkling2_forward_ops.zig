//! Inkling-2 prefill forward on GPU ops: `inkling2_ref_model.forward` (one sequence, no cache) as a graph of the
//! verified primitives of `inkling2_ops.zig`, in `step`'s layer order: attn_input -> attn -> attn_sconv -> mlp_input
//! -> MoE -> mlp_sconv -> finalize, then output_query, final_norm, lm_head, the logit softcap and the vocab mask.
//! f32 throughout. The MoE is dense here: every expert runs on every row and the router weights combine them (zero
//! for the experts a row did not pick); the STQ experts replace it later (`inkling2_experts.zig`).
//!
//! Ownership: every array `upload` returns belongs to the `Ops` it ran on; `step`/`forward` return
//! their logits as a handle of their own the caller frees; host slices are borrowed.
const std = @import("std");
const mlx = @import("../mlx.zig");
const mlx_ops = @import("../mlx_ops.zig");
const mlx_pages = @import("../mlx_pages.zig");
const ref_model = @import("inkling2_ref_model.zig");
const ref_attn = @import("inkling2_ref_attn.zig");
const prim = @import("inkling2_ops.zig");
const inkling2_experts = @import("inkling2_experts.zig");
const real = @import("inkling2_real.zig");

const Ops = mlx_ops.Ops;
const Arr = mlx.mlx_array;
const Config = ref_model.Config;

/// Cómo combina el MoE de cada capa: `dense` (todos los expertos en cada fila, el actual) o `stq`
/// (los expertos STQ de `inkling2_experts.routed` con los picks/pesos de `prim.route`).
pub const Moe = union(enum) {
    dense,
    stq: *const real.StqExperts,
};

/// `ref_model.Weights` on the GPU, each with its documented shape. Per-layer lists keep their index; `null` where
/// the oracle leaves the slice empty (a global layer's `attn_norm`, a local layer's `k_sconv_proj`, ...).
pub const GpuWeights = struct {
    embed: Arr, // [vocab, hidden]
    embed_norm: Arr, // [hidden]
    final_norm: Arr, // [hidden]
    lm_head: Arr, // [vocab, hidden]
    attn_norm: []?Arr, // [hidden], local layers
    q_input_norm: []?Arr, // [hidden], global layers
    k_input_norm: []?Arr,
    v_input_norm: []?Arr,
    mlp_norm: []?Arr, // [hidden]
    kvqr: []?Arr, // [split_sum, hidden], rows K, V, Q, R, GATE, SINK
    q_l2_scale: []?Arr, // [heads*hd]
    r_l2_scale: []?Arr, // [heads*d_rel]
    rel_proj: []?Arr, // [d_rel, extent_L]
    k_sconv_static: []?Arr, // local [kvhd, K]; global [K, kvhd]
    k_sconv_proj: []?Arr, // global [kv*K, hidden]
    v_sconv_static: []?Arr,
    v_sconv_proj: []?Arr,
    wo: []?Arr, // [hidden, heads*hd]
    attn_sconv: []?Arr, // [hidden, K]
    mlp_sconv: []?Arr,
    gate_w: []?Arr, // [experts, hidden]
    gate_bias: []?Arr, // [experts]
    w13: []?Arr, // [experts, 2*inter, hidden], rows interleaved (gate, up)
    w2: []?Arr, // [experts, hidden, inter]
    attn_queries: Arr, // [(n-1)*3, hidden]: layer L's stream i query at row (L-1)*3+i
    mlp_queries: Arr, // [n, hidden]
    output_query: Arr, // [hidden]
    final_norm_pre: ?Arr = null, // [hidden]
    attn_norm_pre: []?Arr = &.{}, // [hidden], local layers
    q_input_norm_pre: []?Arr = &.{}, // [hidden], global layers
    k_input_norm_pre: []?Arr = &.{},
    v_input_norm_pre: []?Arr = &.{},
    mlp_norm_pre: []?Arr = &.{}, // [hidden]
    loop_queries: ?Arr = null, // [2 * core_len, hidden]
    loop_kv_queries: ?Arr = null, // [2 * core_len, hidden]
    ctrl_down: []?Arr = &.{}, // [4, gate_rank, 2 * hidden] en capas del núcleo
    ctrl_gain: []?Arr = &.{}, // [4, hidden, gate_rank] en capas del núcleo
    ctrl_forget: []?Arr = &.{}, // [4, hidden, gate_rank] en capas del núcleo
    /// Affine-quantized copies of the big trunk projections (real path only; `SUSHI_INKLING2_QTRUNK`): `kvqr`, `wo`
    /// and the LM head. Decode reads every byte of them each visit, so their width is the decode budget.
    kvqr_q: []?QW = &.{},
    wo_q: []?QW = &.{},
    lm_head_q: ?QW = null,

    /// Frees the list containers; the arrays belong to the `Ops` `upload` ran on.
    pub fn deinit(self: GpuWeights, allocator: std.mem.Allocator) void {
        const lists = [_][]?Arr{
            self.attn_norm,        self.q_input_norm,     self.k_input_norm,     self.v_input_norm,
            self.mlp_norm,         self.kvqr,             self.q_l2_scale,       self.r_l2_scale,
            self.rel_proj,         self.k_sconv_static,   self.k_sconv_proj,     self.v_sconv_static,
            self.v_sconv_proj,     self.wo,               self.attn_sconv,       self.mlp_sconv,
            self.gate_w,           self.gate_bias,        self.w13,              self.w2,
            self.attn_norm_pre,    self.q_input_norm_pre, self.k_input_norm_pre, self.v_input_norm_pre,
            self.mlp_norm_pre,     self.ctrl_down,        self.ctrl_gain,        self.ctrl_forget,
        };
        for (lists) |list| {
            if (list.len > 0) allocator.free(list);
        }
        for ([_][]?QW{ self.kvqr_q, self.wo_q }) |list| {
            for (list) |opt| if (opt) |q| q.free();
            if (list.len > 0) allocator.free(list);
        }
        if (self.lm_head_q) |q| q.free();
    }
};

/// An affine-quantized weight `[out, in]` (`mlx_quantize`, group 128): packed values, scales, biases.
pub const QW = struct {
    w: Arr,
    s: Arr,
    b: Arr,
    bits: c_int,

    pub fn free(q: QW) void {
        for ([_]Arr{ q.w, q.s, q.b }) |a| _ = mlx.mlx_array_free(a);
    }

    /// Rows `r0..r1` of the weight (quantization runs along the input axis, so rows cut cleanly).
    fn rows(q: QW, o: *Ops, r0: c_int, r1: c_int) !QW {
        return .{ .w = try o.slice(q.w, 0, r0, r1), .s = try o.slice(q.s, 0, r0, r1), .b = try o.slice(q.b, 0, r0, r1), .bits = q.bits };
    }
};

/// `x @ wᵀ` with a quantized `w` (bf16 activations in, f32 out, like `linear`).
fn qlinear(o: *Ops, x: Arr, q: QW) !Arr {
    const xb = if (mlx.mlx_array_dtype(x) != .bfloat16) try o.cast(x, .bfloat16) else x;
    return o.cast(try o.qmmBits(xb, q.w, q.s, q.b, true, q.bits), .float32);
}

fn optQ(list: []const ?QW, l: usize) ?QW {
    return if (l < list.len) list[l] else null;
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn up(o: *Ops, data: []const f32, shape: []const c_int) !Arr {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    if (data.len != n) return error.ShapeMismatch;
    return o.own(try mlx.newData(data.ptr, shape, .float32));
}

fn upOpt(o: *Ops, data: []const f32, shape: []const c_int) !?Arr {
    return if (data.len == 0) null else try up(o, data, shape);
}

fn upList(o: *Ops, allocator: std.mem.Allocator, list: [][]f32, shape: []const c_int) ![]?Arr {
    const out = try allocator.alloc(?Arr, list.len);
    errdefer allocator.free(out);
    for (list, out) |slice, *dst| dst.* = try upOpt(o, slice, shape);
    return out;
}

fn validateLoop(cfg: Config) !void {
    const lc = cfg.loop_config orelse return;
    if (!(lc.core_start < lc.core_end and lc.core_end <= cfg.n_layers)) return error.ShapeMismatch;
    if (lc.core_start % cfg.n_layers_per_block != 0 or lc.core_end % cfg.n_layers_per_block != 0) return error.ShapeMismatch;
    if (lc.gate_rank == 0) return error.ShapeMismatch;
    const min_passes: u32 = if (lc.is_varloop) 1 else 2;
    if (lc.num_passes < min_passes) return error.ShapeMismatch;
}

/// Uploads every slice of `w` with the shape `ref_model.Weights` documents. On error the lists already built leak
/// their containers only (the arrays stay with `o`); a caller that fails here tears the whole `Ops` down.
pub fn upload(o: *Ops, allocator: std.mem.Allocator, cfg: Config, w: ref_model.Weights) !GpuWeights {
    const H = ci(cfg.hidden);
    const K = ci(cfg.sconv_kernel);
    const kvhd = ci(cfg.kv_heads * cfg.head_dim);
    const qdim = ci(cfg.heads * cfg.head_dim);
    const split_sum = 2 * kvhd + qdim + ci(cfg.heads * cfg.d_rel) + qdim + ci(cfg.heads);
    const n = cfg.n_layers;
    if (n == 0 or cfg.local.len < n or cfg.n_layers_per_block == 0) return error.ShapeMismatch;
    try validateLoop(cfg);
    // rel_proj and the k/v static convs change shape with the layer kind.
    const rel_proj = try allocator.alloc(?Arr, n);
    const k_static = try allocator.alloc(?Arr, n);
    const v_static = try allocator.alloc(?Arr, n);
    for (0..n) |l| {
        const extent = ci(if (cfg.local[l]) cfg.sliding_window else cfg.rel_extent);
        rel_proj[l] = try upOpt(o, w.rel_proj[l], &.{ ci(cfg.d_rel), extent });
        const conv_shape: []const c_int = if (cfg.local[l]) &.{ kvhd, K } else &.{ K, kvhd };
        k_static[l] = try upOpt(o, w.k_sconv_static[l], conv_shape);
        v_static[l] = try upOpt(o, w.v_sconv_static[l], conv_shape);
    }
    const E = ci(cfg.experts);
    const I = ci(cfg.intermediate);
    var loop_queries: ?Arr = null;
    var loop_kv_queries: ?Arr = null;
    var ctrl_down: []?Arr = &.{};
    var ctrl_gain: []?Arr = &.{};
    var ctrl_forget: []?Arr = &.{};
    if (cfg.loop_config) |lc| {
        const core_len: usize = lc.core_end - lc.core_start;
        const rank = ci(lc.gate_rank);
        loop_queries = try up(o, w.loop_queries, &.{ ci(2 * core_len), H });
        loop_kv_queries = try up(o, w.loop_kv_queries, &.{ ci(2 * core_len), H });
        ctrl_down = try upList(o, allocator, w.ctrl_down, &.{ 4, rank, 2 * H });
        ctrl_gain = try upList(o, allocator, w.ctrl_gain, &.{ 4, H, rank });
        ctrl_forget = try upList(o, allocator, w.ctrl_forget, &.{ 4, H, rank });
    }
    return .{
        .embed = try up(o, w.embed, &.{ ci(cfg.vocab), H }),
        .embed_norm = try up(o, w.embed_norm, &.{H}),
        .final_norm = try up(o, w.final_norm, &.{H}),
        .lm_head = try up(o, w.lm_head, &.{ ci(cfg.vocab), H }),
        .attn_norm = try upList(o, allocator, w.attn_norm, &.{H}),
        .q_input_norm = try upList(o, allocator, w.q_input_norm, &.{H}),
        .k_input_norm = try upList(o, allocator, w.k_input_norm, &.{H}),
        .v_input_norm = try upList(o, allocator, w.v_input_norm, &.{H}),
        .mlp_norm = try upList(o, allocator, w.mlp_norm, &.{H}),
        .kvqr = try upList(o, allocator, w.kvqr, &.{ split_sum, H }),
        .q_l2_scale = try upList(o, allocator, w.q_l2_scale, &.{qdim}),
        .r_l2_scale = try upList(o, allocator, w.r_l2_scale, &.{ci(cfg.heads * cfg.d_rel)}),
        .rel_proj = rel_proj,
        .k_sconv_static = k_static,
        .k_sconv_proj = try upList(o, allocator, w.k_sconv_proj, &.{ ci(cfg.kv_heads) * K, H }),
        .v_sconv_static = v_static,
        .v_sconv_proj = try upList(o, allocator, w.v_sconv_proj, &.{ ci(cfg.kv_heads) * K, H }),
        .wo = try upList(o, allocator, w.wo, &.{ H, qdim }),
        .attn_sconv = try upList(o, allocator, w.attn_sconv, &.{ H, K }),
        .mlp_sconv = try upList(o, allocator, w.mlp_sconv, &.{ H, K }),
        .gate_w = try upList(o, allocator, w.gate_w, &.{ E, H }),
        .gate_bias = try upList(o, allocator, w.gate_bias, &.{E}),
        .w13 = try upList(o, allocator, w.w13, &.{ E, 2 * I, H }),
        .w2 = try upList(o, allocator, w.w2, &.{ E, H, I }),
        .attn_queries = try up(o, w.attn_queries, &.{ ci((n - 1) * 3), H }),
        .mlp_queries = try up(o, w.mlp_queries, &.{ ci(n), H }),
        .output_query = try up(o, w.output_query, &.{H}),
        .final_norm_pre = try upOpt(o, w.final_norm_pre, &.{H}),
        .attn_norm_pre = try upList(o, allocator, w.attn_norm_pre, &.{H}),
        .q_input_norm_pre = try upList(o, allocator, w.q_input_norm_pre, &.{H}),
        .k_input_norm_pre = try upList(o, allocator, w.k_input_norm_pre, &.{H}),
        .v_input_norm_pre = try upList(o, allocator, w.v_input_norm_pre, &.{H}),
        .mlp_norm_pre = try upList(o, allocator, w.mlp_norm_pre, &.{H}),
        .loop_queries = loop_queries,
        .loop_kv_queries = loop_kv_queries,
        .ctrl_down = ctrl_down,
        .ctrl_gain = ctrl_gain,
        .ctrl_forget = ctrl_forget,
    };
}

fn raw1(o: *Ops, comptime f: anytype, a: Arr) !Arr {
    const out = try o.slot();
    try mlx.check(f(out, a, o.s));
    return out.*;
}

fn raw2(o: *Ops, comptime f: anytype, a: Arr, b: Arr) !Arr {
    const out = try o.slot();
    try mlx.check(f(out, a, b, o.s));
    return out.*;
}

/// `x [T, in] @ w^T` for `w [out, in]`. Con pesos BF16 (el modelo real) el matmul corre en BF16:
/// `x` se castea al vuelo y la salida vuelve a FP32, evitando promover los pesos a FP32 en cada
/// token; con pesos FP32 (los tests del oráculo diminuto) queda en FP32 exactamente igual.
fn linear(o: *Ops, x: Arr, w: Arr) !Arr {
    if (mlx.mlx_array_dtype(w) == .bfloat16) {
        const xb = if (mlx.mlx_array_dtype(x) != .bfloat16) try o.cast(x, .bfloat16) else x;
        const y = try o.binary(.mm, xb, try o.transpose(w, &.{ 1, 0 }));
        return o.cast(y, .float32);
    }
    return o.binary(.mm, x, try o.transpose(w, &.{ 1, 0 }));
}

/// Row `r` of a `[R, H]` array as `[H]`.
fn row(o: *Ops, a: Arr, r: usize, h: c_int) !Arr {
    return o.reshape(try o.slice(a, 0, ci(r), ci(r + 1)), &.{h});
}

fn need(a: ?Arr) !Arr {
    return a orelse error.ShapeMismatch;
}

fn optLayer(list: []const ?Arr, l: usize) ?Arr {
    return if (l < list.len) list[l] else null;
}

/// RMSNorm con pre_weight opcional (`y = x * pre` si `pre != null`) y gamma.
fn rmsPre(o: *Ops, x: Arr, gamma: Arr, pre: ?Arr, eps: f32) !Arr {
    const y = if (pre) |p| try o.binary(.mul, x, p) else x;
    return o.rms(y, gamma, eps);
}

/// Mezcla un mensaje del `LoopMessageBank` en `n` flujos destino a la vez (idéntico a `ref_model.mixMessage` por flujo,
/// ranuras de controller `m0 .. m0+n` de `cd`/`cg`/`cf`):
///   1. `msg = depthAttend(bank, null, query, normalize_values=true)`
///   2. `both = [plainNorm(dest), plainNorm(msg)]` (RMSNorm sin gamma, eps = 1e-6)
///   3. `st = down_w · both`, `forget = tanh(forget_w · st)`, `gain = tanh(gain_w · st)`
///   4. `out = (1 - forget) * dest + gain * msg`
/// Las proyecciones down, gain y forget corren como un matmul por lotes cada una sobre `[n, T, ·]`.
fn mixMessages(o: *Ops, bank: []const Arr, packed_bank: ?Arr, queries: []const Arr, dests: []const Arr, cd: Arr, cg: Arr, cf: Arr, m0: usize, out: []Arr) !void {
    const n = queries.len;
    var dparts: [4]Arr = undefined;
    var mparts: [4]Arr = undefined;
    for (0..n) |i| {
        const msg = if (packed_bank) |pb| try prim.depthAttendPacked(o, pb, queries[i], true) else try prim.depthAttend(o, bank, null, queries[i], true);
        const sh = mlx.getShape(dests[i]);
        dparts[i] = try o.reshape(dests[i], &.{ 1, sh[0], sh[1] });
        mparts[i] = try o.reshape(msg, &.{ 1, sh[0], sh[1] });
    }
    const D = if (n == 1) dparts[0] else try o.concat(dparts[0..n], 0);
    const M = if (n == 1) mparts[0] else try o.concat(mparts[0..n], 0);
    const both = try o.concat(&.{ try o.rms(D, .{}, 1e-6), try o.rms(M, .{}, 1e-6) }, 2);
    const a: c_int = @intCast(m0);
    const b: c_int = @intCast(m0 + n);
    const st = try bmm(o, both, try o.slice(cd, 0, a, b));
    const gain = try raw1(o, mlx.mlx_tanh, try bmm(o, st, try o.slice(cg, 0, a, b)));
    const forget = try raw1(o, mlx.mlx_tanh, try bmm(o, st, try o.slice(cf, 0, a, b)));
    const keep = try o.binary(.sub, try o.scalar(1.0, .float32), forget);
    const mixed = try o.binary(.add, try o.binary(.mul, keep, D), try o.binary(.mul, gain, M));
    for (0..n) |i| {
        const r: c_int = @intCast(i);
        const sh = mlx.getShape(dests[i]);
        out[i] = try o.reshape(try o.slice(mixed, 0, r, r + 1), &.{ sh[0], sh[1] });
    }
}

/// `x [n, T, in] @ w[n]ᵀ` for `w [n, out, in]`, as `linear` does per slice (bf16 weights take bf16 inputs).
fn bmm(o: *Ops, x: Arr, w: Arr) !Arr {
    const wt = try o.transpose(w, &.{ 0, 2, 1 });
    if (mlx.mlx_array_dtype(w) == .bfloat16) {
        const xb = if (mlx.mlx_array_dtype(x) != .bfloat16) try o.cast(x, .bfloat16) else x;
        return o.cast(try o.binary(.mm, xb, wt), .float32);
    }
    return o.binary(.mm, x, wt);
}

/// Decodificación incremental: por visita (`cfg.numVisits()`), la historia k/v YA convolucionada en un buffer preasignado
/// `[cap, kvhd]` con `len` filas válidas (capacidad que se duplica cuando no alcanza, como el
/// `ensureCap` del oráculo; `null`/0 antes del primer trozo) y las colas de conv `[K-1, D]`
/// (`k_state`, `v_state`, `attn_state`, `mlp_state`; `null` al inicio equivalen a `prev = null`).
/// Los arrays son handles propios (creados con `Ops.share`), ajenos al `Ops` de los pesos:
/// sobreviven entre llamadas y `deinit` los libera. `pos` es la posición absoluta del próximo token.
pub const GpuState = struct {
    pos: u32,
    k_hist: []?Arr, // [cap, kvhd], filas [0, k_len) escritas
    v_hist: []?Arr,
    k_len: []u32,
    v_len: []u32,
    k_state: []?Arr,
    v_state: []?Arr,
    attn_state: []?Arr,
    mlp_state: []?Arr,
    /// Modo especulativo: con `spec` activo, `step` guarda por cada ranura de conv la ventana
    /// `concat(cola_previa, entrada_del_bloque)` = `[K-1+T, D]` en el stash correspondiente y
    /// recuerda `spec_T` (filas del último bloque). `rollback(keep)` reescribe el estado como si
    /// `step` hubiera corrido solo las primeras `keep` filas del bloque.
    spec: bool,
    spec_T: usize,
    stash_k: []?Arr,
    stash_v: []?Arr,
    stash_attn: []?Arr,
    stash_mlp: []?Arr,

    /// Estado vacío listo para el primer trozo: `pos = 0`, historias y colas `null` (las conv
    /// rellenan el inicio con ceros, igual que `prev = null` en el oráculo).
    /// Con bucle (`loop_config != null`) reserva `numVisits()` ranuras.
    pub fn initState(allocator: std.mem.Allocator, cfg: Config) !GpuState {
        const n = cfg.n_layers;
        if (n == 0 or cfg.local.len < n or cfg.n_layers_per_block == 0) return error.ShapeMismatch;
        try validateLoop(cfg);
        const nv = cfg.numVisits();
        var s = GpuState{
            .pos = 0,
            .k_hist = try allocator.alloc(?Arr, nv),
            .v_hist = try allocator.alloc(?Arr, nv),
            .k_len = try allocator.alloc(u32, nv),
            .v_len = try allocator.alloc(u32, nv),
            .k_state = try allocator.alloc(?Arr, nv),
            .v_state = try allocator.alloc(?Arr, nv),
            .attn_state = try allocator.alloc(?Arr, nv),
            .mlp_state = try allocator.alloc(?Arr, nv),
            .spec = false,
            .spec_T = 0,
            .stash_k = try allocator.alloc(?Arr, nv),
            .stash_v = try allocator.alloc(?Arr, nv),
            .stash_attn = try allocator.alloc(?Arr, nv),
            .stash_mlp = try allocator.alloc(?Arr, nv),
        };
        errdefer s.deinit(allocator);
        @memset(s.k_hist, null);
        @memset(s.v_hist, null);
        @memset(s.k_len, 0);
        @memset(s.v_len, 0);
        @memset(s.k_state, null);
        @memset(s.v_state, null);
        @memset(s.attn_state, null);
        @memset(s.mlp_state, null);
        @memset(s.stash_k, null);
        @memset(s.stash_v, null);
        @memset(s.stash_attn, null);
        @memset(s.stash_mlp, null);
        return s;
    }

    pub fn deinit(self: *GpuState, allocator: std.mem.Allocator) void {
        const lists = [_][]?Arr{ self.k_hist, self.v_hist, self.k_state, self.v_state, self.attn_state, self.mlp_state, self.stash_k, self.stash_v, self.stash_attn, self.stash_mlp };
        allocator.free(self.k_len);
        allocator.free(self.v_len);
        for (lists) |list| {
            for (list) |opt| {
                if (opt) |a| {
                    _ = mlx.mlx_array_free(a);
                }
            }
            allocator.free(list);
        }
    }

    /// Rollback del bloque especulativo: deja el estado EXACTAMENTE como si `step` hubiera
    /// corrido solo las primeras `keep` filas (1 ≤ keep ≤ T) del último bloque. Cada cola de
    /// conv pasa a ser las filas `[keep, keep+K-1)` de su ventana guardada `[K-1+T, D]` (los
    /// ceros del inicio cuando no hubo cola previa quedan como hoy); `k_len`/`v_len`/`pos`
    /// bajan `T-keep`; el stash se limpia. `keep == T` no altera nada. Sin ventana guardada
    /// (spec apagado o sin bloque desde el último rollback): `error.SpecRollbackUnavailable`.
    pub fn rollback(self: *GpuState, allocator: std.mem.Allocator, keep: usize) !void {
        _ = allocator;
        const T = self.spec_T;
        if (!self.spec or T == 0 or keep == 0 or keep > T) return error.SpecRollbackUnavailable;
        const s = mlx.gpuStream();
        defer _ = mlx.mlx_stream_free(s);
        var o = Ops{ .s = s };
        defer o.deinit();
        const pairs = [_]struct { stash: []?Arr, slot: []?Arr }{
            .{ .stash = self.stash_k, .slot = self.k_state },
            .{ .stash = self.stash_v, .slot = self.v_state },
            .{ .stash = self.stash_attn, .slot = self.attn_state },
            .{ .stash = self.stash_mlp, .slot = self.mlp_state },
        };
        for (pairs) |p| {
            for (p.stash, p.slot) |opt_win, *slot| {
                const win = opt_win orelse return error.SpecRollbackUnavailable;
                const rows = mlx.getShape(win)[0];
                // Cola nueva = filas [keep, keep+K-1) de la ventana; K-1 = rows - T.
                const keep_c: c_int = @intCast(keep);
                const km1: c_int = @intCast(@as(usize, @intCast(rows)) - T);
                const tail = try o.slice(win, 0, keep_c, keep_c + km1);
                try putState(slot, tail);
            }
        }
        const drop: u32 = @intCast(T - keep);
        for (self.k_len) |*l| l.* -= drop;
        for (self.v_len) |*l| l.* -= drop;
        self.pos -= drop;
        for (pairs) |p| {
            for (p.stash) |*opt| {
                if (opt.*) |a| {
                    _ = mlx.mlx_array_free(a);
                    opt.* = null;
                }
            }
        }
        self.spec_T = 0;
    }
};

/// Guarda `x` como nueva cola del slot, liberando la anterior. `x` pertenece al `Ops` que lo creó;
/// el slot queda con un handle propio.
fn putState(slot: *?Arr, x: Arr) !void {
    if (slot.*) |old| _ = mlx.mlx_array_free(old);
    slot.* = try Ops.share(x);
}

/// Spec: guarda en `slot` la ventana `concat(cola_previa, x)` = `[K-1+T, D]` que la conv ya arma
/// (ceros cuando no hubo cola previa), como handle propio del estado.
fn stashWindow(slot: *?Arr, o: *Ops, prev: ?Arr, x: Arr, k: c_int) !void {
    const d = mlx.getShape(x)[1];
    const left: Arr = if (prev) |p| p else try o.zeros(&.{ k - 1, d }, .float32);
    try putState(slot, try o.concat(&.{ left, x }, 0));
}

/// Escribe el trozo `x [T, kvhd]` en las filas `[len, len+T)` del buffer preasignado `buf
/// [cap, kvhd]`, duplicando la capacidad cuando no alcanza (como el `ensureCap` del oráculo) con
/// `mlx_pages.InPlace.write`; `buf` queda con el handle dueño del buffer nuevo (libera el
/// anterior). Sin concatenaciones de historia completa por paso.
fn appendHistCap(o: *Ops, buf: *?Arr, len: *u32, x_in: Arr, dtype: mlx.mlx_dtype) !void {
    const x = if (mlx.mlx_array_dtype(x_in) == dtype) x_in else try o.contiguous(try o.cast(x_in, dtype));
    const sh = mlx.getShape(x);
    if (sh.len != 2) return error.ShapeMismatch;
    const T = sh[0];
    const kvhd = sh[1];
    const end_u: usize = @as(usize, len.*) + @as(usize, @intCast(T));
    const end: c_int = @intCast(end_u);
    const cap: c_int = if (buf.*) |b| mlx.getShape(b)[0] else 0;
    if (end > cap) {
        var grown: c_int = if (cap == 0) T else cap;
        while (grown < end) grown *= 2;
        const shape = [_]c_int{ grown, kvhd };
        var ip = try mlx_pages.ringBuffer(&shape, dtype, o.s);
        if (buf.*) |old| {
            const start = [_]c_int{ 0, 0 };
            const stop = [_]c_int{ cap, kvhd };
            var dst = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(dst);
            const next = try ip.write(&dst, old, &start, &stop, o.s);
            _ = mlx.mlx_array_free(ip.array);
            ip = next;
            try ip.landed(o.s);
        }
        if (buf.*) |old| _ = mlx.mlx_array_free(old);
        buf.* = ip.array;
    }
    const cur = buf.* orelse return error.ShapeMismatch;
    const ip = mlx_pages.InPlace.adopt(cur, .ring);
    const start = [_]c_int{ @intCast(len.*), 0 };
    const stop = [_]c_int{ end, kvhd };
    var dst = mlx.mlx_array_new();
    const next = ip.write(&dst, x, &start, &stop, o.s) catch |e| {
        _ = mlx.mlx_array_free(dst);
        return e;
    };
    _ = mlx.mlx_array_free(cur);
    buf.* = next.array;
    try next.landed(o.s);
    len.* = @intCast(end);
}

/// The dense MoE of `step` (route, each picked expert's softcapped SwiGLU, weighted sum) as ops: every expert runs on
/// every row and a `[T, E]` weight matrix (the router's weights at the picked experts, zero elsewhere) combines them.
fn moeDense(outer: *Ops, cfg: Config, gw: GpuWeights, l: usize, x: Arr) !Arr {
    var scratch = Ops{ .s = outer.s };
    defer scratch.deinit();
    const o = &scratch;
    const t = mlx.getShape(x)[0];
    const H = ci(cfg.hidden);
    const E = ci(cfg.experts);
    const I = ci(cfg.intermediate);
    const k = ci(cfg.top_k);
    const r = try prim.route(o, x, try need(gw.gate_w[l]), try need(gw.gate_bias[l]), k, cfg.route_scale);
    var ids_host: [256]u32 = undefined;
    if (cfg.experts > ids_host.len) return error.ShapeMismatch;
    for (0..cfg.experts) |e| ids_host[e] = @intCast(e);
    const ids = try o.own(try mlx.newData(&ids_host, &.{ 1, 1, E }, .uint32));
    const hit = try o.cast(try raw2(o, mlx.mlx_equal, try o.reshape(r.picks, &.{ t, k, 1 }), ids), .float32);
    const dense_w = try o.reduce(try o.binary(.mul, hit, try o.reshape(r.weights, &.{ t, k, 1 })), 1, false, false);
    var out = try o.zeros(&.{ t, H }, .float32);
    const w13 = try need(gw.w13[l]);
    const w2 = try need(gw.w2[l]);
    for (0..cfg.experts) |e| {
        const w13e = try o.reshape(try o.slice(w13, 0, ci(e), ci(e + 1)), &.{ 2 * I, H });
        // Rows interleaved (gate, up): output column 2i is gate i, 2i+1 is up i.
        const gu = try o.reshape(try linear(o, x, w13e), &.{ t, I, 2 });
        const gate = try o.reshape(try o.slice(gu, 2, 0, 1), &.{ t, I });
        const upv = try o.reshape(try o.slice(gu, 2, 1, 2), &.{ t, I });
        const act = try prim.softcapSwiGLU(o, gate, upv, cfg.gate_softcap, cfg.up_softcap);
        const w2e = try o.reshape(try o.slice(w2, 0, ci(e), ci(e + 1)), &.{ H, I });
        const y = try linear(o, act, w2e);
        const we = try o.slice(dense_w, 1, ci(e), ci(e + 1));
        out = try o.binary(.add, out, try o.binary(.mul, y, we));
    }
    return outer.own(try Ops.share(out));
}

/// The STQ MoE: `prim.route` sobre el gate de la capa. Cuando toda la capa cabe residente
/// (`experts.isResident(cfg.experts)`), los picks van directo en GPU a `inkling2_experts.routedDec`
/// con el `Ragged` residente de la capa sin sincronizar con el host ni remapear; si no, usa
/// `StqExperts.resolve` (LRU de slabs GPU por capa) y remapea los picks al slot local.
fn moeStq(outer: *Ops, cfg: Config, gw: GpuWeights, l: usize, x: Arr, experts: *const real.StqExperts) !Arr {
    var scratch = Ops{ .s = outer.s };
    defer scratch.deinit();
    const o = &scratch;
    const k = ci(cfg.top_k);
    real.profile.gap(); // wo/attn_sconv + mlp depthAttend/norm de esta capa: van al `resto`
    const r = try prim.route(o, x, try need(gw.gate_w[l]), try need(gw.gate_bias[l]), k, cfg.route_scale);
    if (experts.isResident(cfg.experts)) {
        try real.profile.lap(3, r.picks);
        const rb = try experts.residentLayer(outer.s, l);
        try real.profile.lap(4, null);
        const out = try inkling2_experts.routedDec(outer.s, rb, x, r.picks, r.weights, experts.dec);
        try real.profile.lap(5, out);
        return outer.own(out);
    }
    try mlx.check(mlx.mlx_array_eval(r.picks));
    const t: usize = @intCast(mlx.getShape(r.picks)[0]);
    const picks = (mlx.mlx_array_data_uint32(r.picks) orelse return error.HostRead)[0 .. t * @as(usize, @intCast(k))];
    try real.profile.lap(3, null); // fase 3: route + eval de picks + lectura en el host
    const n_e: usize = cfg.experts;
    const pa = std.heap.page_allocator;
    const local = try pa.alloc(u32, n_e);
    defer pa.free(local);
    @memset(local, std.math.maxInt(u32));
    const uniq = try pa.alloc(u32, @min(picks.len, n_e));
    defer pa.free(uniq);
    var n_uniq: usize = 0;
    for (picks) |p| {
        if (p >= n_e) return error.ShapeMismatch;
        if (local[p] == std.math.maxInt(u32)) {
            local[p] = @intCast(n_uniq);
            uniq[n_uniq] = p;
            n_uniq += 1;
        }
    }
    const slot_of_uniq = try pa.alloc(u32, n_uniq);
    defer pa.free(slot_of_uniq);
    const res = try experts.resolve(outer.s, l, uniq[0..n_uniq], slot_of_uniq[0..n_uniq]);
    try real.profile.lap(4, null); // fase 4: resolver el Ragged de la capa (pread de los que faltan)
    const picks_loc = try pa.alloc(u32, picks.len);
    defer pa.free(picks_loc);
    for (picks, picks_loc) |p, *dst| dst.* = slot_of_uniq[local[p]];
    const p_arr = try o.own(mlx.mlx_array_new_data(picks_loc.ptr, &.{ @intCast(t), k }, 2, .uint32));
    const out = try inkling2_experts.routedDec(outer.s, res.rb, x, p_arr, r.weights, experts.dec);
    // Sin barrera por capa: cada capa `l` se visita una sola vez por token, así que ningún slot de
    // la capa se desaloja antes de que el token actual evalúe `logits` (y `moeStq` ya evalúa
    // `r.picks` al inicio de la capa). Con bucle una misma capa se visita `num_passes` veces, así
    // que sincronizamos también entonces, además de spill o profiler.
    if (res.used_spill or cfg.loop_config != null or (real.profile.on and real.profile.active)) try mlx.check(mlx.mlx_array_eval(out));
    try real.profile.lap(5, null); // fase 5: routed (kernels STQ)
    return outer.own(out);
}

fn attnLayer(cfg: Config, l: usize) ref_attn.Layer {
    const is_local = cfg.local[l];
    return .{
        .heads = @intCast(cfg.heads),
        .kv_heads = @intCast(cfg.kv_heads),
        .head_dim = @intCast(cfg.head_dim),
        .d_rel = @intCast(cfg.d_rel),
        .extent = @intCast(if (is_local) cfg.sliding_window else cfg.rel_extent),
        .qk_threshold = cfg.qk_l2_threshold,
        .rel_threshold = cfg.rel_l2_threshold,
        .window = if (is_local) @intCast(cfg.sliding_window) else null,
        .n_floor = if (!is_local and cfg.log_scaling_n_floor > 0) cfg.log_scaling_n_floor else null,
        .alpha = cfg.log_scaling_alpha,
        .v_norm_eps = cfg.rms_norm_eps,
    };
}

/// Logits `[T, vocab]` desde `hidden [T, H]`: lm_head, softcap y máscara de vocabulario (-inf en
/// `>= unpadded_vocab`) armada en GPU: se recorta el rango válido y se concatena con un pad
/// `-inf` casteado/broadcasteado, sin alojar ni subir `cfg.vocab` floats desde el host. El
/// resultado es un handle propio del `Ops`: lo libera su `deinit`.
fn logitHead(o: *Ops, cfg: Config, gw: GpuWeights, hidden: Arr) !Arr {
    const c = cfg.logit_softcap;
    const raw = if (gw.lm_head_q) |q| try qlinear(o, hidden, q) else try linear(o, hidden, gw.lm_head);
    const capped = try o.binary(.mul, try o.scalar(c, .float32), try raw1(o, mlx.mlx_tanh, try o.binary(.mul, raw, try o.scalar(1.0 / c, .float32))));
    if (cfg.unpadded_vocab >= cfg.vocab) return capped;
    const t = mlx.getShape(capped)[0];
    const valid = try o.slice(capped, 1, 0, ci(cfg.unpadded_vocab));
    const neg = try o.scalar(-std.math.inf(f32), .float32);
    const pad = try o.broadcast(neg, &.{ t, ci(cfg.vocab - cfg.unpadded_vocab) });
    return o.concat(&.{ valid, pad }, 1);
}

const StepCtx = struct {
    so: *Ops,
    allocator: std.mem.Allocator,
    cfg: Config,
    gw: GpuWeights,
    state: *GpuState,
    moe: Moe,
    q_pos: []const u32,
    kv_pos: []const u32,
    base: usize,
    total: usize,
    T: c_int,
    cap: ?Cap = null,
    pos: *PosCache,
    /// The loop's message bank of the current pass, packed once (`prim.packSources`) for every visit's mixes.
    bank_packed: *?Arr,
};

/// Attention's position-only arrays (`prim.posPrep`), built once per step for each layer kind and window start.
const PosCache = struct {
    const Entry = struct { window: ?u32, n_floor: ?u32, win_start: usize, pp: prim.PosPrep };
    entries: [4]?Entry = @splat(null),

    fn get(c: *PosCache, so: *Ops, layer: ref_attn.Layer, win_start: usize, q_pos: []const u32, kv_pos: []const u32) !prim.PosPrep {
        for (&c.entries) |*e| {
            if (e.*) |x| {
                if (x.window == layer.window and x.n_floor == layer.n_floor and x.win_start == win_start) return x.pp;
            } else {
                const pp = try prim.posPrep(so, layer, q_pos, kv_pos);
                e.* = .{ .window = layer.window, .n_floor = layer.n_floor, .win_start = win_start, .pp = pp };
                return pp;
            }
        }
        return prim.posPrep(so, layer, q_pos, kv_pos);
    }
};

/// Captura de tomas del drafter MTP: un slot por id de `cfg.target_layer_ids`. El slot del id
/// `numVisits()` se llena con la salida final ya normada; el resto, con el residual que ENTRA a
/// esa visita (`conv_layer_id`). Los slots son handles propios (`Ops.share`); los libera `step`.
const Cap = struct {
    ids: []const u32,
    slots: []?Arr,
};

fn captureVisit(cap: Cap, visit: usize, x: Arr) !void {
    const v: u32 = @intCast(visit);
    for (cap.ids, cap.slots) |id, *slot| {
        if (slot.* == null and id == v) slot.* = try Ops.share(x);
    }
}

fn runLayer(
    ctx: StepCtx,
    l: usize,
    pass_idx: usize,
    bank: ?[]const Arr,
    partial: *Arr,
    blocks: *std.ArrayList(Arr),
    srcs: *std.ArrayList(Arr),
) !void {
    const allocator = ctx.allocator;
    const cfg = ctx.cfg;
    const gw = ctx.gw;
    const state = ctx.state;
    const T = ctx.T;
    const H = ci(cfg.hidden);
    const K = ci(cfg.sconv_kernel);
    const kvhd = ci(cfg.kv_heads * cfg.head_dim);
    const qdim = ci(cfg.heads * cfg.head_dim);
    const rdim = ci(cfg.heads * cfg.d_rel);
    const split_sum = 2 * kvhd + qdim + rdim + qdim + ci(cfg.heads);
    const eps = cfg.rms_norm_eps;
    const visit = cfg.convLayerId(l, pass_idx);
    // Tomas del drafter MTP: el residual que ENTRA a esta visita (antes de attn_input). Sus
    // `target_layer_ids` cuentan visitas en orden de ejecución (preludio, cada pasada del núcleo,
    // cola), no por las ranuras de estado de `convLayerId` (toda la pasada 0 primero).
    if (ctx.cap) |c| {
        const exec_visit: usize = blk: {
            const lc = cfg.loop_config orelse break :blk l;
            const cs: usize = lc.core_start;
            const ce: usize = lc.core_end;
            if (l < cs) break :blk l;
            if (l < ce) break :blk cs + pass_idx * (ce - cs) + (l - cs);
            break :blk cs + @as(usize, lc.num_passes) * (ce - cs) + (l - ce);
        };
        try captureVisit(c, exec_visit, partial.*);
    }

    // Wo/attn_sconv/mlp depthAttend/finalize de la capa anterior (y el embed del paso) no
    // tienen fase propia: van al `resto`.
    real.profile.gap();
    // Un grafo scratch por visita (un `Ops` guarda un número acotado de arrays); lo que la
    // siguiente capa lee (`partial`, los blocks cerrados) pasa a `so`.
    var lo = Ops{ .s = ctx.so.s };
    defer lo.deinit();
    const is_local = cfg.local[l];
    const raw_n: usize = if (is_local) 1 else 3;
    var streams: [3]Arr = undefined;
    for (0..raw_n) |i| {
        if (blocks.items.len == 0) {
            streams[i] = partial.*;
        } else {
            srcs.clearRetainingCapacity();
            try srcs.appendSlice(allocator, blocks.items);
            try srcs.append(allocator, partial.*);
            streams[i] = try prim.depthAttend(&lo, srcs.items, null, try row(&lo, gw.attn_queries, (l - 1) * 3 + i, H), cfg.normalize_values);
        }
    }
    var n_streams: usize = raw_n;
    if (bank) |msg_bank| {
        // Pasadas > 0: mezcla un mensaje distinto en Q, K y V (una capa local parte su flujo en 3).
        const lc = cfg.loop_config.?;
        const c = l - @as(usize, lc.core_start);
        const rank = ci(lc.gate_rank);
        const lq = try need(gw.loop_queries);
        const lkvq = try need(gw.loop_kv_queries);
        const queries = [3]Arr{
            try row(&lo, lq, 2 * c, H),
            try row(&lo, lkvq, 2 * c, H),
            try row(&lo, lkvq, 2 * c + 1, H),
        };
        const cd = try need(optLayer(gw.ctrl_down, l));
        const cg = try need(optLayer(gw.ctrl_gain, l));
        const cf = try need(optLayer(gw.ctrl_forget, l));
        _ = rank;
        var dests: [3]Arr = undefined;
        for (0..3) |m| dests[m] = if (is_local) streams[0] else streams[m];
        var mixed: [3]Arr = undefined;
        try mixMessages(&lo, msg_bank, ctx.bank_packed.*, &queries, &dests, cd, cg, cf, 0, &mixed);
        streams = mixed;
        n_streams = 3;
    }
    if (is_local) {
        const norm = try need(gw.attn_norm[l]);
        const pre = optLayer(gw.attn_norm_pre, l);
        for (0..n_streams) |i| streams[i] = try rmsPre(&lo, streams[i], norm, pre, eps);
    } else {
        streams[0] = try rmsPre(&lo, streams[0], try need(gw.q_input_norm[l]), optLayer(gw.q_input_norm_pre, l), eps);
        streams[1] = try rmsPre(&lo, streams[1], try need(gw.k_input_norm[l]), optLayer(gw.k_input_norm_pre, l), eps);
        streams[2] = try rmsPre(&lo, streams[2], try need(gw.v_input_norm[l]), optLayer(gw.v_input_norm_pre, l), eps);
    }
    if (real.profile.on and real.profile.active) {
        for (0..n_streams) |i| try mlx.check(mlx.mlx_array_eval(streams[i]));
    }
    try real.profile.lap(0, null); // fase 0: depth attention + normas

    // kvqr: una fuente -> una proyección; tres -> k de sources.k, v de sources.v, el resto de
    // sources.q. Con 3 fuentes se recorta `kvqr` en el eje 0 ANTES del matmul.
    const kvqr = try need(gw.kvqr[l]);
    var kc: Arr = undefined;
    var vc: Arr = undefined;
    var pq: Arr = undefined;
    if (optQ(gw.kvqr_q, l)) |kq| {
        if (n_streams == 1) {
            pq = try qlinear(&lo, streams[0], kq);
            kc = try lo.slice(pq, 1, 0, kvhd);
            vc = try lo.slice(pq, 1, kvhd, 2 * kvhd);
        } else {
            kc = try qlinear(&lo, streams[1], try kq.rows(&lo, 0, kvhd));
            vc = try qlinear(&lo, streams[2], try kq.rows(&lo, kvhd, 2 * kvhd));
            pq = try qlinear(&lo, streams[0], try kq.rows(&lo, 2 * kvhd, split_sum));
        }
    } else if (n_streams == 1) {
        pq = try linear(&lo, streams[0], kvqr);
        kc = try lo.slice(pq, 1, 0, kvhd);
        vc = try lo.slice(pq, 1, kvhd, 2 * kvhd);
    } else {
        kc = try linear(&lo, streams[1], try lo.slice(kvqr, 0, 0, kvhd));
        vc = try linear(&lo, streams[2], try lo.slice(kvqr, 0, kvhd, 2 * kvhd));
        pq = try linear(&lo, streams[0], try lo.slice(kvqr, 0, 2 * kvhd, split_sum));
    }
    const qb: c_int = if (n_streams == 1) 2 * kvhd else 0;
    const q = try lo.slice(pq, 1, qb, qb + qdim);
    const r = try lo.slice(pq, 1, qb + qdim, qb + qdim + rdim);
    const gate = try lo.slice(pq, 1, qb + qdim + rdim, qb + qdim + rdim + qdim);
    const sinks = try lo.slice(pq, 1, qb + 2 * qdim + rdim, qb + 2 * qdim + rdim + ci(cfg.heads));

    // k/v convs con la cola guardada de esta visita como `prev`; la cola nueva vive en `state`.
    var k_conv: Arr = undefined;
    var v_conv: Arr = undefined;
    if (is_local) {
        const ko = try prim.shortConv(&lo, kc, try need(gw.k_sconv_static[l]), state.k_state[visit]);
        k_conv = ko.out;
        if (state.spec) try stashWindow(&state.stash_k[visit], &lo, state.k_state[visit], kc, K);
        try putState(&state.k_state[visit], ko.tail);
        const vo = try prim.shortConv(&lo, vc, try need(gw.v_sconv_static[l]), state.v_state[visit]);
        v_conv = vo.out;
        if (state.spec) try stashWindow(&state.stash_v[visit], &lo, state.v_state[visit], vc, K);
        try putState(&state.v_state[visit], vo.tail);
    } else {
        const kvh = ci(cfg.kv_heads);
        const taps_k = try lo.reshape(try linear(&lo, streams[1], try need(gw.k_sconv_proj[l])), &.{ T, kvh, K });
        const taps_v = try lo.reshape(try linear(&lo, streams[2], try need(gw.v_sconv_proj[l])), &.{ T, kvh, K });
        const ko = try prim.dynamicConv(&lo, kc, kvh, taps_k, try need(gw.k_sconv_static[l]), state.k_state[visit]);
        k_conv = ko.out;
        if (state.spec) try stashWindow(&state.stash_k[visit], &lo, state.k_state[visit], kc, K);
        try putState(&state.k_state[visit], ko.tail);
        const vo = try prim.dynamicConv(&lo, vc, kvh, taps_v, try need(gw.v_sconv_static[l]), state.v_state[visit]);
        v_conv = vo.out;
        if (state.spec) try stashWindow(&state.stash_v[visit], &lo, state.v_state[visit], vc, K);
        try putState(&state.v_state[visit], vo.tail);
    }
    // Los T tokens nuevos entran a la historia ya clippeados/normalizados (`attentionPrepped`
    // no recalcula l2Clip(k)/rms(v) sobre toda la historia en cada paso de decode).
    const kvh = ci(cfg.kv_heads);
    const hd = ci(cfg.head_dim);
    const k_prep = try lo.reshape(try prim.l2Clip(&lo, try lo.reshape(k_conv, &.{ T, kvh, hd }), null, cfg.qk_l2_threshold, null), &.{ T, kvhd });
    const v_prep = try lo.reshape(try lo.rms(try lo.reshape(v_conv, &.{ T, kvh, hd }), .{}, eps), &.{ T, kvhd });
    const kv_dt: mlx.mlx_dtype = if (cfg.kv_bf16) .bfloat16 else .float32;
    try appendHistCap(&lo, &state.k_hist[visit], &state.k_len[visit], k_prep, kv_dt);
    try appendHistCap(&lo, &state.v_hist[visit], &state.v_len[visit], v_prep, kv_dt);
    // La historia vive en el buffer `[cap, kvhd]`; las capas locales solo ven la ventana que
    // este chunk puede atender (`[win_start, total)`), las globales ven `[0, total)`.
    const win_start: usize = if (is_local and ctx.base >= cfg.sliding_window) ctx.base - cfg.sliding_window + 1 else 0;
    const k_view = try lo.slice(try need(state.k_hist[visit]), 0, ci(win_start), @intCast(ctx.total));
    const v_view = try lo.slice(try need(state.v_hist[visit]), 0, ci(win_start), @intCast(ctx.total));
    try real.profile.lap(1, k_view); // fase 1: proyección kvqr + convs (evalua la historia)
    try real.profile.lap(1, v_view);

    const scales: prim.Scales = .{ .q = gw.q_l2_scale[l], .k = null, .r = gw.r_l2_scale[l] };
    const alayer = attnLayer(cfg, l);
    const pp = try ctx.pos.get(ctx.so, alayer, win_start, ctx.q_pos, ctx.kv_pos[win_start..ctx.total]);
    const attn_out = try prim.attentionPreppedPos(&lo, alayer, q, k_view, v_view, r, gate, sinks, scales, try need(gw.rel_proj[l]), ctx.q_pos, ctx.kv_pos[win_start..ctx.total], pp);
    try real.profile.lap(2, attn_out); // fase 2: atención
    const attn_in = if (optQ(gw.wo_q, l)) |woq| try qlinear(&lo, attn_out, woq) else try linear(&lo, attn_out, try need(gw.wo[l]));
    const aco = try prim.shortConv(&lo, attn_in, try need(gw.attn_sconv[l]), state.attn_state[visit]);
    if (state.spec) try stashWindow(&state.stash_attn[visit], &lo, state.attn_state[visit], attn_in, K);
    try putState(&state.attn_state[visit], aco.tail);
    const attention = aco.out;

    // mlp_input + mensaje de bucle (si pasada > 0) + mlp_norm.
    const boundary = l % cfg.n_layers_per_block == 0;
    srcs.clearRetainingCapacity();
    try srcs.appendSlice(allocator, blocks.items);
    try srcs.append(allocator, partial.*);
    if (boundary) try srcs.append(allocator, attention);
    var mlp_raw = try prim.depthAttend(&lo, srcs.items, if (boundary) null else attention, try row(&lo, gw.mlp_queries, l, H), cfg.normalize_values);
    if (bank) |msg_bank| {
        const lc = cfg.loop_config.?;
        const c = l - @as(usize, lc.core_start);
        const rank = ci(lc.gate_rank);
        const q_mlp = try row(&lo, try need(gw.loop_queries), 2 * c + 1, H);
        _ = rank;
        var one_out: [1]Arr = undefined;
        try mixMessages(&lo, msg_bank, ctx.bank_packed.*, &.{q_mlp}, &.{mlp_raw}, try need(optLayer(gw.ctrl_down, l)), try need(optLayer(gw.ctrl_gain, l)), try need(optLayer(gw.ctrl_forget, l)), 3, &one_out);
        mlp_raw = one_out[0];
    }
    const mlp_in = try rmsPre(&lo, mlp_raw, try need(gw.mlp_norm[l]), optLayer(gw.mlp_norm_pre, l), eps);
    // Sincroniza wo/attn_sconv + mlp depthAttend/norm ANTES de la fase 3, para que su GPU no
    // se cobre en el route: el `gap` de `moeStq` los pasa al `resto`.
    if (real.profile.on and real.profile.active) try mlx.check(mlx.mlx_array_eval(mlp_in));
    const mlp_out_moe = switch (ctx.moe) {
        .dense => try moeDense(&lo, cfg, gw, l, mlp_in),
        .stq => |ex| try moeStq(&lo, cfg, gw, l, mlp_in, ex),
    };
    const mco = try prim.shortConv(&lo, mlp_out_moe, try need(gw.mlp_sconv[l]), state.mlp_state[visit]);
    if (state.spec) try stashWindow(&state.stash_mlp[visit], &lo, state.mlp_state[visit], mlp_out_moe, K);
    try putState(&state.mlp_state[visit], mco.tail);
    const mlp_out = mco.out;

    // finalize_layer.
    const sum = try lo.binary(.add, attention, mlp_out);
    if (boundary) {
        try blocks.append(allocator, partial.*);
        partial.* = try ctx.so.own(try Ops.share(sum));
    } else {
        partial.* = try ctx.so.own(try Ops.share(try lo.binary(.add, partial.*, sum)));
    }
    // Igual arriba: el mlp_sconv + finalize de esta capa se fuerzan aquí para que el `gap` del
    // siguiente trozo (al `resto`) no cargue su GPU en la fase 0 de la capa siguiente.
    if (real.profile.on and real.profile.active) try mlx.check(mlx.mlx_array_eval(partial.*));
}

/// Decode incremental, igual que `ref_model.step`: procesa `ids` a continuación de `state.pos`.
/// q usa las posiciones absolutas `pos..pos+T-1`, kv `0..pos+T-1`; las convs de k/v reciben la
/// cola guardada como `prev` y guardan la nueva, y `attention` ve las k/v de TODA la historia.
/// Devuelve logits `[T, vocab]` como handle propio del llamador (`Ops.share`: lo libera el
/// llamador con `mlx_array_free`); no deja ningún handle en `o` entre llamadas. `state` queda
/// listo para el siguiente trozo; si falla a mitad, `state` puede quedar parcialmente
/// actualizado: no reutilizar.
pub fn step(o: *Ops, allocator: std.mem.Allocator, cfg: Config, gw: GpuWeights, state: *GpuState, ids: []const u32, moe: Moe) !Arr {
    return stepImpl(o, allocator, cfg, gw, state, ids, moe, null);
}

/// Como `step`, pero pide las tomas del drafter MTP: exige `cfg.target_layer_ids` no vacío y
/// devuelve en `taps.*` un handle propio `[T, ids.len, hidden]` (f32, lo libera el llamador con
/// `mlx_array_free`): la fila t, columna i es el residual que ENTRA a la visita
/// `target_layer_ids[i]`, salvo el id `numVisits()`, que es la salida final ya normada (post
/// final_norm, pre lm_head). La captura no altera los logits.
pub fn stepTaps(o: *Ops, allocator: std.mem.Allocator, cfg: Config, gw: GpuWeights, state: *GpuState, ids: []const u32, moe: Moe, taps: *Arr) !Arr {
    return stepImpl(o, allocator, cfg, gw, state, ids, moe, taps);
}

fn stepImpl(o: *Ops, allocator: std.mem.Allocator, cfg: Config, gw: GpuWeights, state: *GpuState, ids: []const u32, moe: Moe, taps: ?*Arr) !Arr {
    var so = Ops{ .s = o.s };
    defer so.deinit();
    const T = ci(ids.len);
    const eps = cfg.rms_norm_eps;
    if (ids.len == 0) return error.ShapeMismatch;
    try validateLoop(cfg);
    var cap_slots: []?Arr = &.{};
    var cap: ?Cap = null;
    if (taps != null) {
        const tids = cfg.target_layer_ids;
        if (tids.len == 0) return error.ShapeMismatch;
        for (tids) |id| {
            if (id > cfg.numVisits()) return error.ShapeMismatch;
        }
        cap_slots = try allocator.alloc(?Arr, tids.len);
        errdefer {
            for (cap_slots) |s| {
                if (s) |h| _ = mlx.mlx_array_free(h);
            }
            if (cap_slots.len > 0) allocator.free(cap_slots);
        }
        @memset(cap_slots, null);
        cap = .{ .ids = tids, .slots = cap_slots };
    }
    if (real.profile.on and ids.len == 1) real.profile.arm();
    const base: usize = state.pos;
    const total = base + ids.len;
    if (state.spec) state.spec_T = ids.len;

    const q_pos = try allocator.alloc(u32, ids.len);
    defer allocator.free(q_pos);
    for (q_pos, 0..) |*p, i| p.* = @intCast(base + i);
    const kv_pos = try allocator.alloc(u32, total);
    defer allocator.free(kv_pos);
    for (kv_pos, 0..) |*p, i| p.* = @intCast(i);

    const id_arr = try so.own(try mlx.newData(ids.ptr, &.{T}, .uint32));
    var partial = try so.rms(try so.take(gw.embed, id_arr, 0), gw.embed_norm, eps);
    var blocks: std.ArrayList(Arr) = .empty;
    defer blocks.deinit(allocator);
    var srcs: std.ArrayList(Arr) = .empty;
    defer srcs.deinit(allocator);

    var pos_cache: PosCache = .{};
    var bank_packed: ?Arr = null;
    const ctx = StepCtx{
        .pos = &pos_cache,
        .bank_packed = &bank_packed,
        .so = &so,
        .allocator = allocator,
        .cfg = cfg,
        .gw = gw,
        .state = state,
        .moe = moe,
        .q_pos = q_pos,
        .kv_pos = kv_pos,
        .base = base,
        .total = total,
        .T = T,
        .cap = cap,
    };

    if (cfg.loop_config) |lc| {
        for (0..lc.core_start) |l| try runLayer(ctx, l, 0, null, &partial, &blocks, &srcs);
        const prelude_partial = partial;
        const prelude_blocks = try allocator.dupe(Arr, blocks.items);
        defer allocator.free(prelude_blocks);
        var bank_buf: std.ArrayList(Arr) = .empty;
        defer bank_buf.deinit(allocator);
        var bank: ?[]const Arr = null;
        for (0..lc.num_passes) |pass_idx| {
            if (pass_idx > 0) {
                const closed = blocks.items[prelude_blocks.len + 1 ..];
                bank_buf.clearRetainingCapacity();
                try bank_buf.appendSlice(allocator, closed);
                try bank_buf.append(allocator, partial);
                bank = bank_buf.items;
                bank_packed = if (T <= 16) try prim.packSources(&so, bank_buf.items) else null;
                blocks.clearRetainingCapacity();
                try blocks.appendSlice(allocator, prelude_blocks);
                partial = prelude_partial;
            }
            for (lc.core_start..lc.core_end) |l| try runLayer(ctx, l, pass_idx, bank, &partial, &blocks, &srcs);
        }
        for (lc.core_end..cfg.n_layers) |l| try runLayer(ctx, l, 0, null, &partial, &blocks, &srcs);
    } else {
        for (0..cfg.n_layers) |l| try runLayer(ctx, l, 0, null, &partial, &blocks, &srcs);
    }

    state.pos = @intCast(total);

    // compute_output + final norm + lm_head + softcap + la máscara de vocabulario.
    real.profile.gap(); // mlp_sconv + finalize de la última capa: van al `resto`
    srcs.clearRetainingCapacity();
    try srcs.appendSlice(allocator, blocks.items);
    try srcs.append(allocator, partial);
    const hidden = try rmsPre(&so, try prim.depthAttend(&so, srcs.items, null, gw.output_query, cfg.normalize_values), gw.final_norm, gw.final_norm_pre, eps);
    if (cap) |c| try captureVisit(c, cfg.numVisits(), hidden);
    const logits = try logitHead(&so, cfg, gw, hidden);
    try real.profile.lap(6, logits); // fase 6: salida (output query, lm_head, softcap)
    if (taps) |t| {
        const parts = try allocator.alloc(Arr, cap_slots.len);
        defer allocator.free(parts);
        const H = ci(cfg.hidden);
        for (cap_slots, parts) |s, *p| {
            const h = s orelse return error.ShapeMismatch;
            p.* = try so.reshape(h, &.{ T, 1, H });
        }
        t.* = try Ops.share(try so.concat(parts, 1));
        for (cap_slots) |*s| {
            if (s.*) |h| {
                _ = mlx.mlx_array_free(h);
                s.* = null;
            }
        }
        if (cap_slots.len > 0) {
            allocator.free(cap_slots);
            cap_slots = &.{};
        }
    }
    return try Ops.share(logits);
}

/// `ref_model.forward` on the GPU: logits `[T, vocab]` f32 (the softcap applied, ids `>= unpadded_vocab` at -inf),
/// positions `0..T-1`, no cache. One path: `GpuState.initState` + a single `step`, like the oracle. The logits are
/// the caller's own handle: free them with `mlx_array_free`.
pub fn forward(o: *Ops, allocator: std.mem.Allocator, cfg: Config, gw: GpuWeights, ids: []const u32, moe: Moe) !Arr {
    var state = try GpuState.initState(allocator, cfg);
    defer state.deinit(allocator);
    return step(o, allocator, cfg, gw, &state, ids, moe);
}

// ---------------------------------------------------------------------------------------------
// Tests: the GPU forward against `ref_model.forward` on the oracle's tiny config.
// ---------------------------------------------------------------------------------------------

const testing = std.testing;

fn checkAgainstOracleCfg(cfg: Config, seed: u64, ids: []const u32) !void {
    return checkAgainstOracleTol(cfg, seed, ids, 1e-3);
}

fn checkAgainstOracleTol(cfg: Config, seed: u64, ids: []const u32, tol: f32) !void {
    try mlx.requireGpu();
    const a = testing.allocator;
    const w = try ref_model.randomWeights(a, cfg, seed);
    defer w.deinit(a);
    const want = try a.alloc(f32, ids.len * cfg.vocab);
    defer a.free(want);
    try ref_model.forward(a, cfg, w, ids, want);

    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var o = Ops{ .s = s };
    defer o.deinit();
    const gw = try upload(&o, a, cfg, w);
    defer gw.deinit(a);
    const logits = try forward(&o, a, cfg, gw, ids, .dense);
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_array_eval(logits));
    const got = (mlx.mlx_array_data_float32(logits) orelse return error.HostRead)[0..want.len];

    var max_err: f32 = 0;
    for (want, got, 0..) |wv, gv, i| {
        if (i % cfg.vocab >= cfg.unpadded_vocab) {
            try testing.expect(std.math.isNegativeInf(wv) and std.math.isNegativeInf(gv));
            continue;
        }
        max_err = @max(max_err, @abs(wv - gv));
    }
    if (max_err >= tol) std.debug.print("inkling2 forward_ops: {d} tokens, seed {d}, max |logit err| {d}\n", .{ ids.len, seed, max_err });
    try testing.expect(max_err < tol);
}

fn checkAgainstOracle(ids: []const u32) !void {
    return checkAgainstOracleCfg(ref_model.tiny, 1, ids);
}

test "inkling2_forward_ops: 6 tokens match ref_model.forward" {
    try checkAgainstOracle(&.{ 3, 17, 5, 29, 0, 11 });
}

test "inkling2_forward_ops: 10 tokens, past the sliding window and the rel extent, match ref_model.forward" {
    try checkAgainstOracle(&.{ 1, 4, 9, 16, 25, 2, 7, 14, 21, 28 });
}

/// Decodifica `ids` en trozos de `chunks` (la suma debe dar `ids.len`) con `step` y compara cada
/// trozo contra las filas correspondientes de `ref_model.forward` de toda la secuencia (1e-3).
fn checkDecodeAgainstOracleCfg(cfg: Config, seed: u64, ids: []const u32, chunks: []const usize) !void {
    try mlx.requireGpu();
    const a = testing.allocator;
    var total: usize = 0;
    for (chunks) |c| total += c;
    if (total != ids.len) return error.ShapeMismatch;

    const w = try ref_model.randomWeights(a, cfg, seed);
    defer w.deinit(a);
    const want = try a.alloc(f32, ids.len * cfg.vocab);
    defer a.free(want);
    try ref_model.forward(a, cfg, w, ids, want);

    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var o = Ops{ .s = s };
    defer o.deinit();
    const gw = try upload(&o, a, cfg, w);
    defer gw.deinit(a);

    var state = try GpuState.initState(a, cfg);
    defer state.deinit(a);
    var off: usize = 0;
    for (chunks) |c| {
        const chunk = ids[off..][0..c];
        const logits = try step(&o, a, cfg, gw, &state, chunk, .dense);
        defer _ = mlx.mlx_array_free(logits);
        try mlx.check(mlx.mlx_array_eval(logits));
        const got = (mlx.mlx_array_data_float32(logits) orelse return error.HostRead)[0 .. c * cfg.vocab];
        var max_err: f32 = 0;
        for (want[off * cfg.vocab ..][0 .. c * cfg.vocab], got, 0..) |wv, gv, i| {
            if (i % cfg.vocab >= cfg.unpadded_vocab) {
                try testing.expect(std.math.isNegativeInf(wv) and std.math.isNegativeInf(gv));
                continue;
            }
            max_err = @max(max_err, @abs(wv - gv));
        }
        // A looped config visits each core layer several times with unscaled random weights, and the decode kernels
        // round differently from the oracle by about 1e-3 there; a real error is of order one.
        const tol: f32 = if (cfg.loop_config != null) 3e-3 else 1e-3;
        if (max_err >= tol) std.debug.print("inkling2 forward_ops decode: chunk {d} @ {d}, max |logit err| {d}\n", .{ c, off, max_err });
        try testing.expect(max_err < tol);
        off += c;
    }
    try testing.expectEqual(@as(u32, @intCast(ids.len)), state.pos);
}

fn checkDecodeAgainstOracle(ids: []const u32, chunks: []const usize) !void {
    return checkDecodeAgainstOracleCfg(ref_model.tiny, 1, ids, chunks);
}

test "inkling2_forward_ops: decode de 1 en 1 sobre 6 tokens == ref_model.forward" {
    try checkDecodeAgainstOracle(&.{ 3, 17, 5, 29, 0, 11 }, &.{ 1, 1, 1, 1, 1, 1 });
}

test "inkling2_forward_ops: decode de trozos 2, 1, 3 sobre 6 tokens == ref_model.forward" {
    try checkDecodeAgainstOracle(&.{ 3, 17, 5, 29, 0, 11 }, &.{ 2, 1, 3 });
}

test "inkling2_forward_ops: decode de 1 en 1 sobre 10 tokens (ventana local y rel_extent) == ref_model.forward" {
    try checkDecodeAgainstOracle(&.{ 1, 4, 9, 16, 25, 2, 7, 14, 21, 28 }, &.{ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 });
}

test "inkling2_forward_ops: decode de 1 en 1 sobre 40 tokens (varios crecimientos de capacidad) == ref_model.forward" {
    var ids: [40]u32 = undefined;
    for (&ids, 0..) |*p, i| p.* = @intCast((i * 11 + 5) % 30);
    var chunks: [40]usize = undefined;
    @memset(&chunks, 1);
    try checkDecodeAgainstOracle(&ids, &chunks);
}

test "inkling2_forward_ops loop: 6 tokens match ref_model.forward" {
    try checkAgainstOracleCfg(ref_model.tiny_loop, 13, &.{ 3, 17, 5, 29, 0, 11 });
}

test "inkling2_forward_ops loop: 10 tokens match ref_model.forward" {
    try checkAgainstOracleCfg(ref_model.tiny_loop, 13, &.{ 1, 4, 9, 16, 25, 2, 7, 14, 21, 28 });
}

test "inkling2_forward_ops loop: decode de 1 en 1 sobre 6 tokens == ref_model.forward" {
    try checkDecodeAgainstOracleCfg(ref_model.tiny_loop, 13, &.{ 3, 17, 5, 29, 0, 11 }, &.{ 1, 1, 1, 1, 1, 1 });
}

test "inkling2_forward_ops loop: decode de trozos 2, 1, 3 sobre 6 tokens == ref_model.forward" {
    try checkDecodeAgainstOracleCfg(ref_model.tiny_loop, 13, &.{ 3, 17, 5, 29, 0, 11 }, &.{ 2, 1, 3 });
}

test "inkling2_forward_ops loop: decode de 1 en 1 sobre 10 tokens == ref_model.forward" {
    try checkDecodeAgainstOracleCfg(ref_model.tiny_loop, 13, &.{ 1, 4, 9, 16, 25, 2, 7, 14, 21, 28 }, &.{ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 });
}

// Unscaled N(0,1) weights through ten looped visits drift by a few 1e-3 between the Metal GEMM (T > 1) and the
// oracle's dot products on some seeds; a real error in the loop is of order one. Every seed must hold 5e-3.
test "inkling2_forward_ops loop: prefill matches the oracle on several seeds" {
    for ([_]u64{ 1, 11, 13, 17, 23 }) |seed| {
        try checkAgainstOracleTol(ref_model.tiny_loop, seed, &.{ 3, 17, 5, 29, 0, 11 }, 5e-3);
    }
}

// ---------------------------------------------------------------------------------------------
// Tests: tomas del drafter MTP (`step` con `taps` + `cfg.target_layer_ids`).
// ---------------------------------------------------------------------------------------------

/// Con captura, los logits son bitwise idénticos a los de sin captura, y `taps` tiene forma
/// `[T, tids.len, hidden]` con una columna por id de `target_layer_ids` (en ese orden).
fn checkTapsDoNotChangeLogits(cfg_in: Config, seed: u64, ids: []const u32, tids: []const u32) !void {
    try mlx.requireGpu();
    const a = testing.allocator;
    var cfg = cfg_in;
    cfg.target_layer_ids = tids;
    const w = try ref_model.randomWeights(a, cfg, seed);
    defer w.deinit(a);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var o = Ops{ .s = s };
    defer o.deinit();
    const gw = try upload(&o, a, cfg, w);
    defer gw.deinit(a);

    var st1 = try GpuState.initState(a, cfg);
    defer st1.deinit(a);
    const l1 = try step(&o, a, cfg, gw, &st1, ids, .dense);
    defer _ = mlx.mlx_array_free(l1);

    var st2 = try GpuState.initState(a, cfg);
    defer st2.deinit(a);
    var taps: Arr = undefined;
    const l2 = try stepTaps(&o, a, cfg, gw, &st2, ids, .dense, &taps);
    defer _ = mlx.mlx_array_free(l2);
    defer _ = mlx.mlx_array_free(taps);

    try mlx.check(mlx.mlx_array_eval(l1));
    try mlx.check(mlx.mlx_array_eval(l2));
    const n = ids.len * cfg.vocab;
    const d1 = (mlx.mlx_array_data_float32(l1) orelse return error.HostRead)[0..n];
    const d2 = (mlx.mlx_array_data_float32(l2) orelse return error.HostRead)[0..n];
    try testing.expectEqualSlices(f32, d1, d2);

    const shape = mlx.getShape(taps);
    try testing.expectEqual(@as(usize, 3), shape.len);
    try testing.expectEqual(@as(c_int, @intCast(ids.len)), shape[0]);
    try testing.expectEqual(@as(c_int, @intCast(tids.len)), shape[1]);
    try testing.expectEqual(@as(c_int, @intCast(cfg.hidden)), shape[2]);
}

/// La toma del id `numVisits()` (salida final ya normada) multiplicada por el lm_head y el
/// softcap reproduce los logits de `step` (< 1e-4 en las columnas unpadded; el padding es -inf).
fn checkFinalTap(cfg_in: Config, seed: u64, ids: []const u32) !void {
    try mlx.requireGpu();
    const a = testing.allocator;
    var cfg = cfg_in;
    const nv: u32 = @intCast(cfg.numVisits());
    cfg.target_layer_ids = &.{nv};
    const w = try ref_model.randomWeights(a, cfg, seed);
    defer w.deinit(a);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var o = Ops{ .s = s };
    defer o.deinit();
    const gw = try upload(&o, a, cfg, w);
    defer gw.deinit(a);
    var st = try GpuState.initState(a, cfg);
    defer st.deinit(a);
    var taps: Arr = undefined;
    const logits = try stepTaps(&o, a, cfg, gw, &st, ids, .dense, &taps);
    defer _ = mlx.mlx_array_free(logits);
    defer _ = mlx.mlx_array_free(taps);
    try mlx.check(mlx.mlx_array_eval(logits));
    try mlx.check(mlx.mlx_array_eval(taps));

    const T: c_int = @intCast(ids.len);
    const H: c_int = @intCast(cfg.hidden);
    const tap = try o.reshape(taps, &.{ T, H });
    const c = cfg.logit_softcap;
    const raw = try linear(&o, tap, gw.lm_head);
    const capped = try o.binary(
        .mul,
        try raw1(&o, mlx.mlx_tanh, try o.binary(.mul, raw, try o.scalar(1.0 / c, .float32))),
        try o.scalar(c, .float32),
    );
    try mlx.check(mlx.mlx_array_eval(capped));
    const got = (mlx.mlx_array_data_float32(capped) orelse return error.HostRead)[0 .. ids.len * cfg.vocab];
    const want = (mlx.mlx_array_data_float32(logits) orelse return error.HostRead)[0 .. ids.len * cfg.vocab];
    for (want, got, 0..) |wv, gv, i| {
        if (i % cfg.vocab >= cfg.unpadded_vocab) {
            try testing.expect(std.math.isNegativeInf(wv));
            continue;
        }
        try testing.expectApproxEqAbs(wv, gv, 1e-4);
    }
}

/// La toma de la visita 0 es el residual que ENTRA a esa visita: `embed_norm(embed(ids))`,
/// calculado aparte desde los pesos del oráculo (el oráculo no expone los hidden por visita).
fn checkVisitZeroTap(cfg_in: Config, seed: u64, ids: []const u32) !void {
    try mlx.requireGpu();
    const a = testing.allocator;
    var cfg = cfg_in;
    cfg.target_layer_ids = &.{0};
    const w = try ref_model.randomWeights(a, cfg, seed);
    defer w.deinit(a);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var o = Ops{ .s = s };
    defer o.deinit();
    const gw = try upload(&o, a, cfg, w);
    defer gw.deinit(a);
    var st = try GpuState.initState(a, cfg);
    defer st.deinit(a);
    var taps: Arr = undefined;
    const logits = try stepTaps(&o, a, cfg, gw, &st, ids, .dense, &taps);
    defer _ = mlx.mlx_array_free(logits);
    defer _ = mlx.mlx_array_free(taps);
    try mlx.check(mlx.mlx_array_eval(taps));

    const H = cfg.hidden;
    const got = (mlx.mlx_array_data_float32(taps) orelse return error.HostRead)[0 .. ids.len * H];
    const emb = try a.alloc(f32, H);
    defer a.free(emb);
    for (ids, 0..) |id, t| {
        @memcpy(emb, w.embed[@as(usize, id) * H ..][0..H]);
        var ss: f32 = 0;
        for (emb) |x| ss += x * x;
        const r = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(H)) + cfg.rms_norm_eps);
        for (emb, w.embed_norm) |*x, g| x.* = x.* * r * g;
        for (emb, 0..) |xv, h| try testing.expectApproxEqAbs(xv, got[t * H + h], 1e-4);
    }
}

/// El orden de las columnas de `taps` sigue `target_layer_ids`, no el orden de las visitas:
/// con `&.{ numVisits, 0 }`, la columna 0 es la toma final (reproduce los logits por lm_head +
/// softcap) y la columna 1 es la de la visita 0 (`embed_norm(embed(ids))`).
fn checkTapsOrder(cfg_in: Config, seed: u64, ids: []const u32) !void {
    try mlx.requireGpu();
    const a = testing.allocator;
    var cfg = cfg_in;
    const nv: u32 = @intCast(cfg.numVisits());
    const tids = [_]u32{ nv, 0 };
    cfg.target_layer_ids = &tids;
    const w = try ref_model.randomWeights(a, cfg, seed);
    defer w.deinit(a);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var o = Ops{ .s = s };
    defer o.deinit();
    const gw = try upload(&o, a, cfg, w);
    defer gw.deinit(a);
    var st = try GpuState.initState(a, cfg);
    defer st.deinit(a);
    var taps: Arr = undefined;
    const logits = try stepTaps(&o, a, cfg, gw, &st, ids, .dense, &taps);
    defer _ = mlx.mlx_array_free(logits);
    defer _ = mlx.mlx_array_free(taps);
    try mlx.check(mlx.mlx_array_eval(logits));
    try mlx.check(mlx.mlx_array_eval(taps));

    const T: c_int = @intCast(ids.len);
    const H: c_int = @intCast(cfg.hidden);
    const got = (mlx.mlx_array_data_float32(taps) orelse return error.HostRead)[0 .. ids.len * 2 * cfg.hidden];
    // Columna 1: visita 0 == embed_norm(embed(ids)).
    const emb = try a.alloc(f32, cfg.hidden);
    defer a.free(emb);
    for (ids, 0..) |id, t| {
        @memcpy(emb, w.embed[@as(usize, id) * cfg.hidden ..][0..cfg.hidden]);
        var ss: f32 = 0;
        for (emb) |x| ss += x * x;
        const r = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(cfg.hidden)) + cfg.rms_norm_eps);
        for (emb, w.embed_norm) |*x, g| x.* = x.* * r * g;
        for (emb, 0..) |xv, h| try testing.expectApproxEqAbs(xv, got[t * 2 * cfg.hidden + cfg.hidden + h], 1e-4);
    }
    // Columna 0: toma final -> lm_head + softcap == logits.
    const tap0 = try o.reshape(try o.slice(taps, 1, 0, 1), &.{ T, H });
    const c = cfg.logit_softcap;
    const raw = try linear(&o, tap0, gw.lm_head);
    const capped = try o.binary(
        .mul,
        try raw1(&o, mlx.mlx_tanh, try o.binary(.mul, raw, try o.scalar(1.0 / c, .float32))),
        try o.scalar(c, .float32),
    );
    try mlx.check(mlx.mlx_array_eval(capped));
    const capped_d = (mlx.mlx_array_data_float32(capped) orelse return error.HostRead)[0 .. ids.len * cfg.vocab];
    const want = (mlx.mlx_array_data_float32(logits) orelse return error.HostRead)[0 .. ids.len * cfg.vocab];
    for (want, capped_d, 0..) |wv, gv, i| {
        if (i % cfg.vocab >= cfg.unpadded_vocab) continue;
        try testing.expectApproxEqAbs(wv, gv, 1e-4);
    }
}

test "inkling2_forward_ops taps: con captura los logits no cambian (tiny)" {
    const nv: u32 = @intCast(ref_model.tiny.numVisits());
    try checkTapsDoNotChangeLogits(ref_model.tiny, 1, &.{ 3, 17, 5, 29, 0, 11 }, &.{ 0, 2, nv });
}

test "inkling2_forward_ops taps: con captura los logits no cambian (tiny_loop)" {
    const nv: u32 = @intCast(ref_model.tiny_loop.numVisits());
    try checkTapsDoNotChangeLogits(ref_model.tiny_loop, 13, &.{ 3, 17, 5, 29, 0, 11 }, &.{ 1, 5, 9, nv });
}

test "inkling2_forward_ops taps: la toma final × lm_head + softcap == logits (tiny)" {
    try checkFinalTap(ref_model.tiny, 1, &.{ 3, 17, 5, 29, 0, 11 });
}

test "inkling2_forward_ops taps: la toma final × lm_head + softcap == logits (tiny_loop)" {
    try checkFinalTap(ref_model.tiny_loop, 13, &.{ 3, 17, 5, 29, 0, 11 });
}

test "inkling2_forward_ops taps: la toma de la visita 0 == embed_norm(embed(ids)) (tiny)" {
    try checkVisitZeroTap(ref_model.tiny, 1, &.{ 3, 17, 5, 29, 0, 11 });
}

test "inkling2_forward_ops taps: la toma de la visita 0 == embed_norm(embed(ids)) (tiny_loop)" {
    try checkVisitZeroTap(ref_model.tiny_loop, 13, &.{ 3, 17, 5, 29, 0, 11 });
}

test "inkling2_forward_ops taps: el orden de las columnas sigue target_layer_ids" {
    try checkTapsOrder(ref_model.tiny, 1, &.{ 3, 17, 5, 29, 0, 11 });
}

test "inkling2_forward_ops taps: id fuera de rango y lista vacía se rechazan" {
    try mlx.requireGpu();
    const a = testing.allocator;
    var cfg = ref_model.tiny;
    const w = try ref_model.randomWeights(a, cfg, 1);
    defer w.deinit(a);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var o = Ops{ .s = s };
    defer o.deinit();
    const gw = try upload(&o, a, cfg, w);
    defer gw.deinit(a);
    var st = try GpuState.initState(a, cfg);
    defer st.deinit(a);
    var taps: Arr = undefined;
    const ids = [_]u32{ 1, 2 };
    cfg.target_layer_ids = &.{@intCast(cfg.numVisits() + 1)};
    try testing.expectError(error.ShapeMismatch, stepTaps(&o, a, cfg, gw, &st, &ids, .dense, &taps));
    cfg.target_layer_ids = &.{};
    try testing.expectError(error.ShapeMismatch, stepTaps(&o, a, cfg, gw, &st, &ids, .dense, &taps));
}

test "inkling2_forward_ops loop: pre_affine (pre_norm + final_norm) prefill y decode == ref_model.forward" {
    var cfg = ref_model.tiny_loop;
    cfg.pre_norm_pre_affine = true;
    cfg.final_norm_pre_affine = true;
    const ids = [_]u32{ 2, 7, 11, 4, 19, 1 };
    try checkAgainstOracleCfg(cfg, 17, &ids);
    try checkDecodeAgainstOracleCfg(cfg, 17, &ids, &.{ 2, 1, 3 });
}

test "inkling2_forward_ops: linear con x f32 y w bf16 devuelve f32 y coincide con la multiplicación directa en bf16" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var o = Ops{ .s = s };
    defer o.deinit();
    const t: usize = 3;
    const n: usize = 5;
    const out: usize = 4;
    var prng = std.Random.DefaultPrng.init(41);
    var xb: [t * n]f32 = undefined;
    var wb: [out * n]f32 = undefined;
    for (&xb) |*v| v.* = @floatCast(prng.random().floatNorm(f64));
    for (&wb) |*v| v.* = @floatCast(prng.random().floatNorm(f64));
    const x = try o.own(try mlx.newData(&xb, &.{ @intCast(t), @intCast(n) }, .float32));
    const wf = try o.own(try mlx.newData(&wb, &.{ @intCast(out), @intCast(n) }, .float32));
    const w = try o.cast(wf, .bfloat16);
    const y = try linear(&o, x, w);
    try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(y));
    try mlx.check(mlx.mlx_array_eval(y));
    // Referencia: el mismo matmul hecho directo en bf16 (x casteado, mm en bf16, salida a f32).
    const xb16 = try o.cast(x, .bfloat16);
    const y_ref = try o.cast(try o.binary(.mm, xb16, try o.transpose(w, &.{ 1, 0 })), .float32);
    try mlx.check(mlx.mlx_array_eval(y_ref));
    const got = (mlx.mlx_array_data_float32(y) orelse return error.HostRead)[0 .. t * out];
    const want = (mlx.mlx_array_data_float32(y_ref) orelse return error.HostRead)[0 .. t * out];
    for (want, got) |wv, gv| try testing.expectApproxEqAbs(wv, gv, 1e-2);
}

test "inkling2_forward_ops: moeStq residente coincide con el camino de subconjunto sobre Mini capa 0" {
    const mini_pack = "/Users/chainmakers/models/Inkling-2-Mini-Sushi-STQ-6bpw-expertos";
    const layer0_z = mini_pack ++ "/layer-0.experts.stq.safetensors";
    if (std.c.access(layer0_z.ptr, std.c.F_OK) != 0) return error.SkipZigTest;
    try mlx.requireGpu();

    const a = testing.allocator;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var o = Ops{ .s = s };
    defer o.deinit();

    const n_e: usize = 128;
    const hidden: usize = 2304;

    const experts_res = try real.StqExperts.init(a, mini_pack);
    defer experts_res.deinit();
    experts_res.box.cache_slots = @intCast(n_e);
    try testing.expect(experts_res.isResident(n_e));

    const experts_sub = try real.StqExperts.init(a, mini_pack);
    defer experts_sub.deinit();
    experts_sub.box.cache_slots = 16;
    try testing.expect(!experts_sub.isResident(n_e));

    var prng = std.Random.DefaultPrng.init(77);
    const gw_buf = try a.alloc(f32, n_e * hidden);
    defer a.free(gw_buf);
    for (gw_buf) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.05);
    const gb_buf = try a.alloc(f32, n_e);
    defer a.free(gb_buf);
    for (gb_buf) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.1);

    const gate_w0 = try up(&o, gw_buf, &.{ ci(n_e), ci(hidden) });
    const gate_b0 = try up(&o, gb_buf, &.{ci(n_e)});
    var gate_w_list = [_]?Arr{gate_w0};
    var gate_b_list = [_]?Arr{gate_b0};

    var cfg = ref_model.tiny;
    cfg.hidden = hidden;
    cfg.experts = n_e;
    cfg.top_k = 8;
    cfg.route_scale = 8.0;

    const gw: GpuWeights = .{
        .embed = .{},
        .embed_norm = .{},
        .final_norm = .{},
        .lm_head = .{},
        .attn_norm = &.{},
        .q_input_norm = &.{},
        .k_input_norm = &.{},
        .v_input_norm = &.{},
        .mlp_norm = &.{},
        .kvqr = &.{},
        .q_l2_scale = &.{},
        .r_l2_scale = &.{},
        .rel_proj = &.{},
        .k_sconv_static = &.{},
        .k_sconv_proj = &.{},
        .v_sconv_static = &.{},
        .v_sconv_proj = &.{},
        .wo = &.{},
        .attn_sconv = &.{},
        .mlp_sconv = &.{},
        .gate_w = &gate_w_list,
        .gate_bias = &gate_b_list,
        .w13 = &.{},
        .w2 = &.{},
        .attn_queries = .{},
        .mlp_queries = .{},
        .output_query = .{},
    };

    for ([_]usize{ 1, 4 }) |t| {
        const x_buf = try a.alloc(f32, t * hidden);
        defer a.free(x_buf);
        for (x_buf) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.5);
        const x = try up(&o, x_buf, &.{ ci(t), ci(hidden) });

        const y_res = try moeStq(&o, cfg, gw, 0, x, experts_res);
        const y_sub = try moeStq(&o, cfg, gw, 0, x, experts_sub);
        try mlx.check(mlx.mlx_array_eval(y_res));
        try mlx.check(mlx.mlx_array_eval(y_sub));

        const got = (mlx.mlx_array_data_float32(y_res) orelse return error.HostRead)[0 .. t * hidden];
        const want = (mlx.mlx_array_data_float32(y_sub) orelse return error.HostRead)[0 .. t * hidden];
        var max_err: f32 = 0;
        for (want, got) |wv, gv| {
            try testing.expect(std.math.isFinite(wv) and std.math.isFinite(gv));
            max_err = @max(max_err, @abs(wv - gv));
        }
        try testing.expect(max_err < 1e-5);
    }
}

// ---------------------------------------------------------------------------------------------
// Tests: rollback del bloque especulativo — `step(bloque T) + rollback(keep)` debe dejar el
// estado EXACTAMENTE como `step(bloque[0..keep])`.
// ---------------------------------------------------------------------------------------------

/// Última fila de logits de `logits [T, vocab]`, prestada (vive mientras viva `logits`).
fn lastLogitsRow(logits: Arr, T: c_int, vocab: usize) ![]const f32 {
    try mlx.check(mlx.mlx_array_eval(logits));
    const data = (mlx.mlx_array_data_float32(logits) orelse return error.HostRead);
    return data[@as(usize, @intCast(T - 1)) * vocab ..][0..vocab];
}

fn checkSpecRollback(cfg_in: Config, seed: u64, T: usize) !void {
    try mlx.requireGpu();
    const a = testing.allocator;
    const w = try ref_model.randomWeights(a, cfg_in, seed);
    defer w.deinit(a);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var o = Ops{ .s = s };
    defer o.deinit();
    const gw = try upload(&o, a, cfg_in, w);
    defer gw.deinit(a);

    const prompt = [_]u32{ 3, 17, 5, 29 };
    var block: [8]u32 = undefined;
    for (&block, 0..) |*p, i| p.* = @intCast((i * 7 + 11) % 30);
    const next = [_]u32{ 0, 11 };

    for (1..T + 1) |keep| {
        // Estado A: prompt -> spec on -> bloque T -> rollback(keep) -> siguiente token.
        var stA = try GpuState.initState(a, cfg_in);
        defer stA.deinit(a);
        var lg = try step(&o, a, cfg_in, gw, &stA, &prompt, .dense);
        _ = mlx.mlx_array_free(lg);
        stA.spec = true;
        lg = try step(&o, a, cfg_in, gw, &stA, block[0..T], .dense);
        _ = mlx.mlx_array_free(lg);
        try stA.rollback(a, keep);
        const lgA = try step(&o, a, cfg_in, gw, &stA, &next, .dense);
        defer _ = mlx.mlx_array_free(lgA);
        const rowA = try lastLogitsRow(lgA, @intCast(next.len), cfg_in.vocab);

        // Estado B: prompt -> bloque[0..keep] -> siguiente token (misma ruta sin spec).
        var stB = try GpuState.initState(a, cfg_in);
        defer stB.deinit(a);
        lg = try step(&o, a, cfg_in, gw, &stB, &prompt, .dense);
        _ = mlx.mlx_array_free(lg);
        lg = try step(&o, a, cfg_in, gw, &stB, block[0..keep], .dense);
        _ = mlx.mlx_array_free(lg);
        const lgB = try step(&o, a, cfg_in, gw, &stB, &next, .dense);
        defer _ = mlx.mlx_array_free(lgB);
        const rowB = try lastLogitsRow(lgB, @intCast(next.len), cfg_in.vocab);

        for (rowA, rowB, 0..) |av, bv, v| {
            if (v >= cfg_in.unpadded_vocab) {
                try testing.expect(std.math.isNegativeInf(av) and std.math.isNegativeInf(bv));
                continue;
            }
            if (@abs(av - bv) >= 1e-4) {
                std.debug.print("spec rollback T={d} keep={d} v={d}: A={d} B={d}\n", .{ T, keep, v, av, bv });
            }
            try testing.expectApproxEqAbs(av, bv, 1e-4);
        }
        try testing.expectEqual(stB.pos, stA.pos);
    }
}

fn checkSpecRollbackFullT(cfg_in: Config, seed: u64, T: usize) !void {
    try mlx.requireGpu();
    const a = testing.allocator;
    const w = try ref_model.randomWeights(a, cfg_in, seed);
    defer w.deinit(a);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var o = Ops{ .s = s };
    defer o.deinit();
    const gw = try upload(&o, a, cfg_in, w);
    defer gw.deinit(a);

    const prompt = [_]u32{ 3, 17, 5, 29 };
    var block: [8]u32 = undefined;
    for (&block, 0..) |*p, i| p.* = @intCast((i * 7 + 11) % 30);

    // Con rollback(spec off) y con spec on + rollback(T): mismo estado, mismas logits.
    var stOff = try GpuState.initState(a, cfg_in);
    defer stOff.deinit(a);
    var stOn = try GpuState.initState(a, cfg_in);
    defer stOn.deinit(a);
    var lg = try step(&o, a, cfg_in, gw, &stOff, &prompt, .dense);
    _ = mlx.mlx_array_free(lg);
    lg = try step(&o, a, cfg_in, gw, &stOn, &prompt, .dense);
    _ = mlx.mlx_array_free(lg);
    stOn.spec = true;
    lg = try step(&o, a, cfg_in, gw, &stOff, block[0..T], .dense);
    _ = mlx.mlx_array_free(lg);
    lg = try step(&o, a, cfg_in, gw, &stOn, block[0..T], .dense);
    _ = mlx.mlx_array_free(lg);
    try stOn.rollback(a, T);
    try testing.expectEqualSlices(u32, stOff.k_len, stOn.k_len);
    try testing.expectEqualSlices(u32, stOff.v_len, stOn.v_len);
    try testing.expectEqual(stOff.pos, stOn.pos);

    const lgOff = try step(&o, a, cfg_in, gw, &stOff, &.{7}, .dense);
    defer _ = mlx.mlx_array_free(lgOff);
    const lgOn = try step(&o, a, cfg_in, gw, &stOn, &.{7}, .dense);
    defer _ = mlx.mlx_array_free(lgOn);
    const rowOff = try lastLogitsRow(lgOff, 1, cfg_in.vocab);
    const rowOn = try lastLogitsRow(lgOn, 1, cfg_in.vocab);
    for (rowOn, rowOff, 0..) |av, bv, v| {
        if (v >= cfg_in.unpadded_vocab) continue;
        try testing.expectApproxEqAbs(av, bv, 1e-4);
    }
    try testing.expectEqual(stOff.pos, stOn.pos);
}

fn checkSpecRollbackUnavailable(cfg_in: Config) !void {
    try mlx.requireGpu();
    const a = testing.allocator;
    var st = try GpuState.initState(a, cfg_in);
    defer st.deinit(a);
    // Spec apagado, y también encendido pero sin bloque corrido todavía.
    try testing.expectError(error.SpecRollbackUnavailable, st.rollback(a, 1));
    st.spec = true;
    try testing.expectError(error.SpecRollbackUnavailable, st.rollback(a, 1));
}

test "inkling2_forward_ops spec: rollback(keep) == step(bloque[0..keep]) (tiny, T=4 y 8)" {
    try checkSpecRollback(ref_model.tiny, 1, 4);
    try checkSpecRollback(ref_model.tiny, 1, 8);
}

test "inkling2_forward_ops spec loop: rollback(keep) == step(bloque[0..keep]) (tiny_loop, T=4 y 8)" {
    try checkSpecRollback(ref_model.tiny_loop, 13, 4);
    try checkSpecRollback(ref_model.tiny_loop, 13, 8);
}

test "inkling2_forward_ops spec: rollback(keep==T) no altera nada" {
    try checkSpecRollbackFullT(ref_model.tiny, 1, 4);
    try checkSpecRollbackFullT(ref_model.tiny_loop, 13, 4);
}

test "inkling2_forward_ops spec: rollback sin ventana guardada da SpecRollbackUnavailable" {
    try checkSpecRollbackUnavailable(ref_model.tiny);
    try checkSpecRollbackUnavailable(ref_model.tiny_loop);
}
