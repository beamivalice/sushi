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

    /// Frees the list containers; the arrays belong to the `Ops` `upload` ran on.
    pub fn deinit(self: GpuWeights, allocator: std.mem.Allocator) void {
        const lists = [_][]?Arr{
            self.attn_norm,    self.q_input_norm,   self.k_input_norm, self.v_input_norm,
            self.mlp_norm,     self.kvqr,           self.q_l2_scale,   self.r_l2_scale,
            self.rel_proj,     self.k_sconv_static, self.k_sconv_proj, self.v_sconv_static,
            self.v_sconv_proj, self.wo,             self.attn_sconv,   self.mlp_sconv,
            self.gate_w,       self.gate_bias,      self.w13,          self.w2,
        };
        for (lists) |list| allocator.free(list);
    }
};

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

/// Decodificación incremental: por capa, la historia k/v YA convolucionada en un buffer preasignado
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

    /// Estado vacío listo para el primer trozo: `pos = 0`, historias y colas `null` (las conv
    /// rellenan el inicio con ceros, igual que `prev = null` en el oráculo).
    pub fn initState(allocator: std.mem.Allocator, cfg: Config) !GpuState {
        const n = cfg.n_layers;
        if (n == 0 or cfg.local.len < n or cfg.n_layers_per_block == 0) return error.ShapeMismatch;
        var s = GpuState{
            .pos = 0,
            .k_hist = try allocator.alloc(?Arr, n),
            .v_hist = try allocator.alloc(?Arr, n),
            .k_len = try allocator.alloc(u32, n),
            .v_len = try allocator.alloc(u32, n),
            .k_state = try allocator.alloc(?Arr, n),
            .v_state = try allocator.alloc(?Arr, n),
            .attn_state = try allocator.alloc(?Arr, n),
            .mlp_state = try allocator.alloc(?Arr, n),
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
        return s;
    }

    pub fn deinit(self: *GpuState, allocator: std.mem.Allocator) void {
        const lists = [_][]?Arr{ self.k_hist, self.v_hist, self.k_state, self.v_state, self.attn_state, self.mlp_state };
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
};

/// Guarda `x` como nueva cola del slot, liberando la anterior. `x` pertenece al `Ops` que lo creó;
/// el slot queda con un handle propio.
fn putState(slot: *?Arr, x: Arr) !void {
    if (slot.*) |old| _ = mlx.mlx_array_free(old);
    slot.* = try Ops.share(x);
}

/// Escribe el trozo `x [T, kvhd]` en las filas `[len, len+T)` del buffer preasignado `buf
/// [cap, kvhd]`, duplicando la capacidad cuando no alcanza (como el `ensureCap` del oráculo) con
/// `mlx_pages.InPlace.write`; `buf` queda con el handle dueño del buffer nuevo (libera el
/// anterior). Sin concatenaciones de historia completa por paso.
fn appendHistCap(o: *Ops, buf: *?Arr, len: *u32, x: Arr) !void {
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
        var ip = try mlx_pages.ringBuffer(&shape, .float32, o.s);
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

/// The STQ MoE: `prim.route` sobre el gate de la capa, los expertos únicos de la capa en el host,
/// `StqExperts.resolve` (LRU de slabs GPU por capa: solo los expertos que faltan hacen `pread`),
/// picks remapeados al slot de cada experto y `inkling2_experts.routed` con ese `Ragged`.
fn moeStq(outer: *Ops, cfg: Config, gw: GpuWeights, l: usize, x: Arr, experts: *const real.StqExperts) !Arr {
    var scratch = Ops{ .s = outer.s };
    defer scratch.deinit();
    const o = &scratch;
    const k = ci(cfg.top_k);
    real.profile.gap(); // wo/attn_sconv + mlp depthAttend/norm de esta capa: van al `resto`
    const r = try prim.route(o, x, try need(gw.gate_w[l]), try need(gw.gate_bias[l]), k, cfg.route_scale);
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
    const out = try inkling2_experts.routed(outer.s, res.rb, x, p_arr, r.weights);
    // Sin barrera por capa: cada capa `l` se visita una sola vez por token, así que ningún slot de
    // la capa se desaloja antes de que el token actual evalúe `logits` (y `moeStq` ya evalúa
    // `r.picks` al inicio de la capa). Solo hace falta evaluar aquí cuando el `Ragged` viene del
    // único buffer `box.spill` (el próximo spill lo reutiliza) o cuando el profiler necesita la
    // frontera GPU para sus tiempos por fase.
    if (res.used_spill or (real.profile.on and real.profile.active)) try mlx.check(mlx.mlx_array_eval(out));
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
    const raw = try linear(o, hidden, gw.lm_head);
    const capped = try o.binary(.mul, try o.scalar(c, .float32), try raw1(o, mlx.mlx_tanh, try o.binary(.mul, raw, try o.scalar(1.0 / c, .float32))));
    if (cfg.unpadded_vocab >= cfg.vocab) return capped;
    const t = mlx.getShape(capped)[0];
    const valid = try o.slice(capped, 1, 0, ci(cfg.unpadded_vocab));
    const neg = try o.scalar(-std.math.inf(f32), .float32);
    const pad = try o.broadcast(neg, &.{ t, ci(cfg.vocab - cfg.unpadded_vocab) });
    return o.concat(&.{ valid, pad }, 1);
}

/// Decode incremental, igual que `ref_model.step`: procesa `ids` a continuación de `state.pos`.
/// q usa las posiciones absolutas `pos..pos+T-1`, kv `0..pos+T-1`; las convs de k/v reciben la
/// cola guardada como `prev` y guardan la nueva, y `attention` ve las k/v de TODA la historia.
/// Devuelve logits `[T, vocab]` como handle propio del llamador (`Ops.share`: lo libera el
/// llamador con `mlx_array_free`); no deja ningún handle en `o` entre llamadas. `state` queda
/// listo para el siguiente trozo; si falla a mitad, `state` puede quedar parcialmente
/// actualizado: no reutilizar.
pub fn step(o: *Ops, allocator: std.mem.Allocator, cfg: Config, gw: GpuWeights, state: *GpuState, ids: []const u32, moe: Moe) !Arr {
    var so = Ops{ .s = o.s };
    defer so.deinit();
    const T = ci(ids.len);
    const H = ci(cfg.hidden);
    const K = ci(cfg.sconv_kernel);
    const kvhd = ci(cfg.kv_heads * cfg.head_dim);
    const qdim = ci(cfg.heads * cfg.head_dim);
    const rdim = ci(cfg.heads * cfg.d_rel);
    const split_sum = 2 * kvhd + qdim + rdim + qdim + ci(cfg.heads);
    const eps = cfg.rms_norm_eps;
    if (ids.len == 0) return error.ShapeMismatch;
    if (real.profile.on and ids.len == 1) real.profile.arm();
    const base: usize = state.pos;
    const total = base + ids.len;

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

    for (0..cfg.n_layers) |l| {
        // Wo/attn_sconv/mlp depthAttend/finalize de la capa anterior (y el embed del paso) no
        // tienen fase propia: van al `resto`.
        real.profile.gap();
        // Un grafo scratch por capa (un `Ops` guarda un número acotado de arrays); lo que la
        // siguiente capa lee (`partial`, los blocks cerrados) pasa a `o`.
        var lo = Ops{ .s = so.s };
        defer lo.deinit();
        const is_local = cfg.local[l];
        const n_streams: usize = if (is_local) 1 else 3;
        var streams: [3]Arr = undefined;
        for (0..n_streams) |i| {
            if (blocks.items.len == 0) {
                streams[i] = partial;
            } else {
                srcs.clearRetainingCapacity();
                try srcs.appendSlice(allocator, blocks.items);
                try srcs.append(allocator, partial);
                streams[i] = try prim.depthAttend(&lo, srcs.items, null, try row(&lo, gw.attn_queries, (l - 1) * 3 + i, H), cfg.normalize_values);
            }
        }
        if (is_local) {
            streams[0] = try lo.rms(streams[0], try need(gw.attn_norm[l]), eps);
        } else {
            streams[0] = try lo.rms(streams[0], try need(gw.q_input_norm[l]), eps);
            streams[1] = try lo.rms(streams[1], try need(gw.k_input_norm[l]), eps);
            streams[2] = try lo.rms(streams[2], try need(gw.v_input_norm[l]), eps);
        }
        if (real.profile.on and real.profile.active) {
            for (0..n_streams) |i| try mlx.check(mlx.mlx_array_eval(streams[i]));
        }
        try real.profile.lap(0, null); // fase 0: depth attention + normas

        // kvqr: una fuente -> una proyección; tres -> k de sources.k, v de sources.v, el resto de
        // sources.q. En las globales se recorta `kvqr` en el eje 0 ANTES del matmul (las filas de
        // K/V se multiplican aparte) en vez de tirar después el 93% de las filas del producto.
        const kvqr = try need(gw.kvqr[l]);
        var kc: Arr = undefined;
        var vc: Arr = undefined;
        var pq: Arr = undefined;
        if (is_local) {
            pq = try linear(&lo, streams[0], kvqr);
            kc = try lo.slice(pq, 1, 0, kvhd);
            vc = try lo.slice(pq, 1, kvhd, 2 * kvhd);
        } else {
            kc = try linear(&lo, streams[1], try lo.slice(kvqr, 0, 0, kvhd));
            vc = try linear(&lo, streams[2], try lo.slice(kvqr, 0, kvhd, 2 * kvhd));
            pq = try linear(&lo, streams[0], try lo.slice(kvqr, 0, 2 * kvhd, split_sum));
        }
        const qb: c_int = if (is_local) 2 * kvhd else 0;
        const q = try lo.slice(pq, 1, qb, qb + qdim);
        const r = try lo.slice(pq, 1, qb + qdim, qb + qdim + rdim);
        const gate = try lo.slice(pq, 1, qb + qdim + rdim, qb + qdim + rdim + qdim);
        const sinks = try lo.slice(pq, 1, qb + 2 * qdim + rdim, qb + 2 * qdim + rdim + ci(cfg.heads));

        // k/v convs con la cola guardada como `prev`; la cola nueva vive en `state`.
        var k_conv: Arr = undefined;
        var v_conv: Arr = undefined;
        if (is_local) {
            const ko = try prim.shortConv(&lo, kc, try need(gw.k_sconv_static[l]), state.k_state[l]);
            k_conv = ko.out;
            try putState(&state.k_state[l], ko.tail);
            const vo = try prim.shortConv(&lo, vc, try need(gw.v_sconv_static[l]), state.v_state[l]);
            v_conv = vo.out;
            try putState(&state.v_state[l], vo.tail);
        } else {
            const kvh = ci(cfg.kv_heads);
            const taps_k = try lo.reshape(try linear(&lo, streams[1], try need(gw.k_sconv_proj[l])), &.{ T, kvh, K });
            const taps_v = try lo.reshape(try linear(&lo, streams[2], try need(gw.v_sconv_proj[l])), &.{ T, kvh, K });
            const ko = try prim.dynamicConv(&lo, kc, kvh, taps_k, try need(gw.k_sconv_static[l]), state.k_state[l]);
            k_conv = ko.out;
            try putState(&state.k_state[l], ko.tail);
            const vo = try prim.dynamicConv(&lo, vc, kvh, taps_v, try need(gw.v_sconv_static[l]), state.v_state[l]);
            v_conv = vo.out;
            try putState(&state.v_state[l], vo.tail);
        }
        // Los T tokens nuevos entran a la historia ya clippeados/normalizados (`attentionPrepped`
        // no recalcula l2Clip(k)/rms(v) sobre toda la historia en cada paso de decode).
        const kvh = ci(cfg.kv_heads);
        const hd = ci(cfg.head_dim);
        const k_prep = try lo.reshape(try prim.l2Clip(&lo, try lo.reshape(k_conv, &.{ T, kvh, hd }), null, cfg.qk_l2_threshold, null), &.{ T, kvhd });
        const v_prep = try lo.reshape(try lo.rms(try lo.reshape(v_conv, &.{ T, kvh, hd }), .{}, eps), &.{ T, kvhd });
        try appendHistCap(&lo, &state.k_hist[l], &state.k_len[l], k_prep);
        try appendHistCap(&lo, &state.v_hist[l], &state.v_len[l], v_prep);
        // La historia vive en el buffer `[cap, kvhd]`; las capas locales solo ven la ventana que
        // este chunk puede atender (`[win_start, total)`), las globales ven `[0, total)`.
        const win_start: usize = if (is_local and base >= cfg.sliding_window) base - cfg.sliding_window + 1 else 0;
        const k_view = try lo.slice(try need(state.k_hist[l]), 0, ci(win_start), @intCast(total));
        const v_view = try lo.slice(try need(state.v_hist[l]), 0, ci(win_start), @intCast(total));
        try real.profile.lap(1, k_view); // fase 1: proyección kvqr + convs (evalua la historia)
        try real.profile.lap(1, v_view);

        const scales: prim.Scales = .{ .q = gw.q_l2_scale[l], .k = null, .r = gw.r_l2_scale[l] };
        const attn_out = try prim.attentionPrepped(&lo, attnLayer(cfg, l), q, k_view, v_view, r, gate, sinks, scales, try need(gw.rel_proj[l]), q_pos, kv_pos[win_start..total]);
        try real.profile.lap(2, attn_out); // fase 2: atención
        const aco = try prim.shortConv(&lo, try linear(&lo, attn_out, try need(gw.wo[l])), try need(gw.attn_sconv[l]), state.attn_state[l]);
        try putState(&state.attn_state[l], aco.tail);
        const attention = aco.out;

        // mlp_input + mlp_norm.
        const boundary = l % cfg.n_layers_per_block == 0;
        srcs.clearRetainingCapacity();
        try srcs.appendSlice(allocator, blocks.items);
        try srcs.append(allocator, partial);
        if (boundary) try srcs.append(allocator, attention);
        const mlp_raw = try prim.depthAttend(&lo, srcs.items, if (boundary) null else attention, try row(&lo, gw.mlp_queries, l, H), cfg.normalize_values);
        const mlp_in = try lo.rms(mlp_raw, try need(gw.mlp_norm[l]), eps);
        // Sincroniza wo/attn_sconv + mlp depthAttend/norm ANTES de la fase 3, para que su GPU no
        // se cobre en el route: el `gap` de `moeStq` los pasa al `resto`.
        if (real.profile.on and real.profile.active) try mlx.check(mlx.mlx_array_eval(mlp_in));
        const mlp_out_moe = switch (moe) {
            .dense => try moeDense(&lo, cfg, gw, l, mlp_in),
            .stq => |ex| try moeStq(&lo, cfg, gw, l, mlp_in, ex),
        };
        const mco = try prim.shortConv(&lo, mlp_out_moe, try need(gw.mlp_sconv[l]), state.mlp_state[l]);
        try putState(&state.mlp_state[l], mco.tail);
        const mlp_out = mco.out;

        // finalize_layer.
        const sum = try lo.binary(.add, attention, mlp_out);
        if (boundary) {
            try blocks.append(allocator, partial);
            partial = try so.own(try Ops.share(sum));
        } else {
            partial = try so.own(try Ops.share(try lo.binary(.add, partial, sum)));
        }
        // Igual arriba: el mlp_sconv + finalize de esta capa se fuerzan aquí para que el `gap` del
        // siguiente trozo (al `resto`) no cargue su GPU en la fase 0 de la capa siguiente.
        if (real.profile.on and real.profile.active) try mlx.check(mlx.mlx_array_eval(partial));
    }

    state.pos = @intCast(total);

    // compute_output + final norm + lm_head + softcap + la máscara de vocabulario.
    real.profile.gap(); // mlp_sconv + finalize de la última capa: van al `resto`
    srcs.clearRetainingCapacity();
    try srcs.appendSlice(allocator, blocks.items);
    try srcs.append(allocator, partial);
    const hidden = try so.rms(try prim.depthAttend(&so, srcs.items, null, gw.output_query, cfg.normalize_values), gw.final_norm, eps);
    const logits = try logitHead(&so, cfg, gw, hidden);
    try real.profile.lap(6, logits); // fase 6: salida (output query, lm_head, softcap)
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

fn checkAgainstOracle(ids: []const u32) !void {
    try mlx.requireGpu();
    const a = testing.allocator;
    const cfg = ref_model.tiny;
    const w = try ref_model.randomWeights(a, cfg, 1);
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
    if (max_err >= 1e-3) std.debug.print("inkling2 forward_ops: {d} tokens, max |logit err| {d}\n", .{ ids.len, max_err });
    try testing.expect(max_err < 1e-3);
}

test "inkling2_forward_ops: 6 tokens match ref_model.forward" {
    try checkAgainstOracle(&.{ 3, 17, 5, 29, 0, 11 });
}

test "inkling2_forward_ops: 10 tokens, past the sliding window and the rel extent, match ref_model.forward" {
    try checkAgainstOracle(&.{ 1, 4, 9, 16, 25, 2, 7, 14, 21, 28 });
}

/// Decodifica `ids` en trozos de `chunks` (la suma debe dar `ids.len`) con `step` y compara cada
/// trozo contra las filas correspondientes de `ref_model.forward` de toda la secuencia (1e-3).
fn checkDecodeAgainstOracle(ids: []const u32, chunks: []const usize) !void {
    try mlx.requireGpu();
    const a = testing.allocator;
    const cfg = ref_model.tiny;
    var total: usize = 0;
    for (chunks) |c| total += c;
    if (total != ids.len) return error.ShapeMismatch;

    const w = try ref_model.randomWeights(a, cfg, 1);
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
        if (max_err >= 1e-3) std.debug.print("inkling2 forward_ops decode: chunk {d} @ {d}, max |logit err| {d}\n", .{ c, off, max_err });
        try testing.expect(max_err < 1e-3);
        off += c;
    }
    try testing.expectEqual(@as(u32, @intCast(ids.len)), state.pos);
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
