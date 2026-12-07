//! Inkling-2 forward completo en CPU f32 — el oráculo del motor Metal: una secuencia, prefill, pesos
//! densos sin cuantización. Encadena `inkling2_ref_ops.zig` y `inkling2_ref_attn.zig` (verificados contra
//! SGLang). Rutas citadas relativas a /Users/siu/testing/inkling2-small-ref/sglang/.
//!
//! Orden de la capa (`inkling2.py` `_forward` :295-361), por capa L:
//!   1. attn_input (`inkling2.py`:302 -> `inkling_common/inkling2_attn_res.py`:136 `attention_input`):
//!      sin bloques cerrados, `(partial,)` × 1 si la capa es local, × 3 si es global (:138-140); si no,
//!      `block_attn_res(blocks ++ [partial], attn_query(L))` (:141), `attn_query(L) = attn_queries[L-1]`
//!      (:115-117), con forma `[hidden]` en local y `[3, hidden]` en global (:71-75). Queries multiplicadas
//!      por hidden^-0.5 (:96-98; `ref_ops.depthAttend` lo hace interno). Luego las normas: local
//!      `attn_norm` (`inkling2.py`:163-164), global `q_input_norm`/`k_input_norm`/`v_input_norm` una por
//!      flujo (:166-180).
//!   2. attn (`inkling2.py`:305, `inkling_common/inkling2_attn.py`): la proyección `kvqr` parte en
//!      K, V, Q, R, GATE, SINK en ese orden (:221-228 `split_sizes`, :543-545 `_split_qkvr`). Una fuente
//!      (local): todo de UNA proyección (:672-680, las tres fuentes son el mismo tensor). Tres fuentes
//!      (global con bloques): q de sources.q, k de sources.k, v de sources.v; r/gate/sinks salen de la
//!      proyección de sources.q (:665-680). Conv de k y v ANTES del clip y con el flujo de entrada de la
//!      atención como entrada dinámica (k de sources.k :396-401, v de sources.v :402-407; los taps se
//!      proyectan con `weight_proj [kv*K, hidden]`, `inkling2_sconv.py`:45-52,:94-97). El resto del
//!      prologue (tau, clips l2, v_norm sin gamma) vive en `ref_attn.attend` (:408-425). Extent por capa:
//!      `sliding_window` si local, `rel_extent` si global (:218). Ventana local: `ref_attn` recibe
//!      `window = sliding_window` (distancias atendidas [0, sliding_window), :325 con la convención del
//!      header de `inkling2_ref_attn.zig`). Escala hd^-0.5 (:217). `wo_ud [hidden, heads*head_dim]`
//!      (:243-249) aplicado a la salida (:872).
//!   3. attn_sconv: conv corta estática `[hidden, 1, K]` sobre la salida de wo (`inkling2.py`:306).
//!   4. mlp_input (`inkling2.py`:328 -> `inkling2_attn_res.py`:149-174): en frontera (L % n_per_block == 0,
//!      :111-112) `depthAttend(blocks ++ [partial] ++ [attn_out], mlp_query[L])`; si no,
//!      `depthAttend(blocks ++ [partial], addend = attn_out, mlp_query[L])`. `mlp_queries` n × `[hidden]`
//!      (:82-87). Luego `mlp_norm` (`inkling2.py`:336).
//!   5. MoE (`inkling2.py`:337, `inkling_common/inkling2_moe.py`): router `weight [E, hidden]` (:122-125)
//!      + `bias [E]` (:126-133, `use_gate_bias`), sigmoid-renorm × `route_scale`
//!      (`inkling_common/moe.py`:239 `renorm_topk_logits_scaled`); por experto `w13 [E, 2*inter, hidden]`
//!      con filas INTERLEAVED (gate, up) (:87-97 `_capped_swiglu` `unflatten(-1, (-1, 2))`), cap tanh de
//!      gate y up, sigmoid del gate SIN capar (:93-97); `w2 [E, hidden, inter]` (:194-199). Sin expertos
//!      compartidos. Los pesos de routing multiplican la activación por fila (:731-732) y el down va con
//!      pesos 1 (:737) — equivalente al oráculo denso de aquí.
//!   6. mlp_sconv: conv corta estática sobre la salida MLP (`inkling2.py`:360).
//!   7. finalize_layer (`inkling2.py`:361 -> `inkling2_attn_res.py`:176-187): frontera ->
//!      `blocks.append(partial)`, `partial = attn + mlp`; si no `partial += attn + mlp`.
//!
//! Salida (`inkling2.py`): `embed_norm(embed[ids])` (:485, :440), RMSNorm con gamma eps rms_norm_eps;
//! `hidden = norm(compute_output())` (:538) con `compute_output = block_attn_res(blocks, partial,
//! output_query)` (`inkling2_attn_res.py`:120-131, `output_query` :88); logits = lm_head · hidden con
//! softcap `c * tanh(z/c)` y después los ids `>= unpadded_vocab_size` a -inf (`Inkling2LogitsProcessor`
//! :376, máscara :424 `logits[..., config.vocab_size:]`; en `configs/inkling.py`:128-140 `vocab_size` es el
//! unpadded y `padded_vocab_size` el ancho de lm_head, así que la máscara corta en `unpadded_vocab_size`).
//!
//! Decode incremental: `State`/`initState`/`step` guardan por capa k/v YA convolucionadas y los cortes
//! de cada conv corta; `forward` es `initState` + un `step` con toda la secuencia (una sola ruta).
const std = @import("std");
const ref_ops = @import("inkling2_ref_ops.zig");
const ref_attn = @import("inkling2_ref_attn.zig");

pub const Error = error{ ShapeMismatch, OutOfMemory };

/// Geometría del modelo. `local[i]` dice si la capa i es local (sliding); una geometría de atención única
/// para local y global (el Small real usa la misma; ver DUDAS).
pub const Config = struct {
    hidden: usize,
    n_layers: usize,
    local: []const bool,
    n_layers_per_block: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    d_rel: usize,
    rel_extent: usize,
    sliding_window: usize,
    sconv_kernel: usize,
    experts: usize,
    top_k: usize,
    intermediate: usize,
    /// Vocabulario con padding: ancho de embed y lm_head.
    vocab: usize,
    /// Ids >= esto van a -inf en los logits.
    unpadded_vocab: usize,
    rms_norm_eps: f32,
    qk_l2_threshold: f32,
    rel_l2_threshold: f32,
    logit_softcap: f32,
    gate_softcap: f32,
    up_softcap: f32,
    route_scale: f32,
    /// 0 = sin log scaling (tau).
    log_scaling_n_floor: u32,
    log_scaling_alpha: f32,
    normalize_values: bool = true,
};

/// Todos los pesos densos f32. Los `[][..]` son por capa (índice L); las capas locales dejan vacías las
/// listas que solo usan las globales y viceversa. Formas (fila-major):
///   embed [vocab, hidden]; embed_norm/final_norm [hidden]; lm_head [vocab, hidden].
///   attn_norm[L] [hidden] (local); q/k/v_input_norm[L] [hidden] (global).
///   kvqr[L] [split_sum, hidden] con split_sum = 2*kv*hd + heads*hd + heads*d_rel + heads*hd + heads,
///     filas en orden K, V, Q, R, GATE, SINK.
///   q_l2_scale[L] [heads*hd]; r_l2_scale[L] [heads*d_rel]; k sin escala (config real).
///   rel_proj[L] [d_rel * extent_L], extent_L = sliding_window si local, rel_extent si global.
///   k/v_sconv_static[L]: local [kv*hd * K] (peso [ch, K]); global [K, kv*hd] (`static_w`).
///   k/v_sconv_proj[L]: global [kv*K, hidden]; local vacío.
///   wo[L] [hidden, heads*hd]; attn_sconv[L]/mlp_sconv[L] [hidden * K].
///   gate_w[L] [experts, hidden]; gate_bias[L] [experts]; w13[L] [experts, 2*inter, hidden];
///   w2[L] [experts, hidden, inter].
///   attn_queries [(n_layers-1) * 3 * hidden]: cada query al stride 3*hidden; las locales usan solo las
///     primeras `hidden` (el checkpoint las guarda [hidden] o [3, hidden] según la capa).
///   mlp_queries [n_layers, hidden]; output_query [hidden].
pub const Weights = struct {
    embed: []f32,
    embed_norm: []f32,
    final_norm: []f32,
    lm_head: []f32,
    attn_norm: [][]f32,
    q_input_norm: [][]f32,
    k_input_norm: [][]f32,
    v_input_norm: [][]f32,
    mlp_norm: [][]f32,
    kvqr: [][]f32,
    q_l2_scale: [][]f32,
    r_l2_scale: [][]f32,
    rel_proj: [][]f32,
    k_sconv_static: [][]f32,
    k_sconv_proj: [][]f32,
    v_sconv_static: [][]f32,
    v_sconv_proj: [][]f32,
    wo: [][]f32,
    attn_sconv: [][]f32,
    mlp_sconv: [][]f32,
    gate_w: [][]f32,
    gate_bias: [][]f32,
    w13: [][]f32,
    w2: [][]f32,
    attn_queries: []f32,
    mlp_queries: []f32,
    output_query: []f32,

    pub fn deinit(self: Weights, allocator: std.mem.Allocator) void {
        const lists = [_][][]f32{
            self.attn_norm,    self.q_input_norm,   self.k_input_norm, self.v_input_norm,
            self.mlp_norm,     self.kvqr,           self.q_l2_scale,   self.r_l2_scale,
            self.rel_proj,     self.k_sconv_static, self.k_sconv_proj, self.v_sconv_static,
            self.v_sconv_proj, self.wo,             self.attn_sconv,   self.mlp_sconv,
            self.gate_w,       self.gate_bias,      self.w13,          self.w2,
        };
        for (lists) |list| {
            for (list) |slice| allocator.free(slice);
            allocator.free(list);
        }
        allocator.free(self.embed);
        allocator.free(self.embed_norm);
        allocator.free(self.final_norm);
        allocator.free(self.lm_head);
        allocator.free(self.attn_queries);
        allocator.free(self.mlp_queries);
        allocator.free(self.output_query);
    }
};

fn mkList(allocator: std.mem.Allocator, count: usize, len: usize, r: std.Random) ![][]f32 {
    const list = try allocator.alloc([]f32, count);
    errdefer allocator.free(list);
    for (list) |*slice| {
        slice.* = try allocator.alloc(f32, len);
        fillRandom(slice.*, r);
    }
    return list;
}

fn mkEmpty(allocator: std.mem.Allocator, count: usize) ![][]f32 {
    const list = try allocator.alloc([]f32, count);
    @memset(list, &[_]f32{});
    return list;
}

fn fillRandom(slice: []f32, r: std.Random) void {
    for (slice) |*v| v.* = r.floatNorm(f32);
}

/// Pesos aleatorios densos `floatNorm(f32)` con semilla fija — para el oráculo de prueba contra el motor.
pub fn randomWeights(allocator: std.mem.Allocator, cfg: Config, seed: u64) !Weights {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const n = cfg.n_layers;
    const kvhd = cfg.kv_heads * cfg.head_dim;
    const split_sum = 2 * kvhd + cfg.heads * cfg.head_dim + cfg.heads * cfg.d_rel + cfg.heads * cfg.head_dim + cfg.heads;

    var w = Weights{
        .embed = try allocator.alloc(f32, cfg.vocab * cfg.hidden),
        .embed_norm = try allocator.alloc(f32, cfg.hidden),
        .final_norm = try allocator.alloc(f32, cfg.hidden),
        .lm_head = try allocator.alloc(f32, cfg.vocab * cfg.hidden),
        .attn_norm = try mkEmpty(allocator, n),
        .q_input_norm = try mkEmpty(allocator, n),
        .k_input_norm = try mkEmpty(allocator, n),
        .v_input_norm = try mkEmpty(allocator, n),
        .mlp_norm = try mkList(allocator, n, cfg.hidden, rnd),
        .kvqr = try mkList(allocator, n, split_sum * cfg.hidden, rnd),
        .q_l2_scale = try mkList(allocator, n, cfg.heads * cfg.head_dim, rnd),
        .r_l2_scale = try mkList(allocator, n, cfg.heads * cfg.d_rel, rnd),
        .rel_proj = try allocator.alloc([]f32, n),
        .k_sconv_static = try allocator.alloc([]f32, n),
        .k_sconv_proj = try mkEmpty(allocator, n),
        .v_sconv_static = try allocator.alloc([]f32, n),
        .v_sconv_proj = try mkEmpty(allocator, n),
        .wo = try mkList(allocator, n, cfg.hidden * cfg.heads * cfg.head_dim, rnd),
        .attn_sconv = try mkList(allocator, n, cfg.hidden * cfg.sconv_kernel, rnd),
        .mlp_sconv = try mkList(allocator, n, cfg.hidden * cfg.sconv_kernel, rnd),
        .gate_w = try mkList(allocator, n, cfg.experts * cfg.hidden, rnd),
        .gate_bias = try mkList(allocator, n, cfg.experts, rnd),
        .w13 = try mkList(allocator, n, cfg.experts * 2 * cfg.intermediate * cfg.hidden, rnd),
        .w2 = try mkList(allocator, n, cfg.experts * cfg.hidden * cfg.intermediate, rnd),
        .attn_queries = try allocator.alloc(f32, (if (n > 0) n - 1 else 0) * 3 * cfg.hidden),
        .mlp_queries = try allocator.alloc(f32, n * cfg.hidden),
        .output_query = try allocator.alloc(f32, cfg.hidden),
    };
    errdefer w.deinit(allocator);
    fillRandom(w.embed, rnd);
    fillRandom(w.embed_norm, rnd);
    fillRandom(w.final_norm, rnd);
    fillRandom(w.lm_head, rnd);
    fillRandom(w.attn_queries, rnd);
    fillRandom(w.mlp_queries, rnd);
    fillRandom(w.output_query, rnd);
    for (0..n) |l| {
        if (cfg.local[l]) {
            w.attn_norm[l] = try allocator.alloc(f32, cfg.hidden);
            fillRandom(w.attn_norm[l], rnd);
            w.k_sconv_static[l] = try allocator.alloc(f32, kvhd * cfg.sconv_kernel);
            fillRandom(w.k_sconv_static[l], rnd);
            w.v_sconv_static[l] = try allocator.alloc(f32, kvhd * cfg.sconv_kernel);
            fillRandom(w.v_sconv_static[l], rnd);
        } else {
            w.q_input_norm[l] = try allocator.alloc(f32, cfg.hidden);
            fillRandom(w.q_input_norm[l], rnd);
            w.k_input_norm[l] = try allocator.alloc(f32, cfg.hidden);
            fillRandom(w.k_input_norm[l], rnd);
            w.v_input_norm[l] = try allocator.alloc(f32, cfg.hidden);
            fillRandom(w.v_input_norm[l], rnd);
            w.k_sconv_static[l] = try allocator.alloc(f32, cfg.sconv_kernel * kvhd);
            fillRandom(w.k_sconv_static[l], rnd);
            w.v_sconv_static[l] = try allocator.alloc(f32, cfg.sconv_kernel * kvhd);
            fillRandom(w.v_sconv_static[l], rnd);
            w.k_sconv_proj[l] = try allocator.alloc(f32, cfg.kv_heads * cfg.sconv_kernel * cfg.hidden);
            fillRandom(w.k_sconv_proj[l], rnd);
            w.v_sconv_proj[l] = try allocator.alloc(f32, cfg.kv_heads * cfg.sconv_kernel * cfg.hidden);
            fillRandom(w.v_sconv_proj[l], rnd);
        }
        w.rel_proj[l] = try allocator.alloc(f32, cfg.d_rel * extentOf(cfg, l));
        fillRandom(w.rel_proj[l], rnd);
    }
    return w;
}

/// RMSNorm con gamma sobre una fila: x * rsqrt(mean(x^2) + eps) * gamma.
fn rmsNormGamma(row: []f32, gamma: []const f32, eps: f32) void {
    var ss: f32 = 0;
    for (row) |x| ss += x * x;
    const r = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(row.len)) + eps);
    for (row, gamma) |*x, g| x.* = x.* * r * g;
}

/// RMSNorm con gamma fila por fila sobre `[tokens, hidden]`.
fn rmsNormRows(buf: []f32, tokens: usize, hidden: usize, gamma: []const f32, eps: f32) void {
    for (0..tokens) |t| rmsNormGamma(buf[t * hidden ..][0..hidden], gamma, eps);
}

/// `out[t, o] = sum_i wt[o, i] * x[t, i]` — `wt [out_cols, in_dim]`, `x [tokens, in_dim]`.
fn linear(x: []const f32, wt: []const f32, tokens: usize, out_cols: usize, in_dim: usize, out: []f32) Error!void {
    if (wt.len != out_cols * in_dim or x.len != tokens * in_dim or out.len != tokens * out_cols) return error.ShapeMismatch;
    for (0..tokens) |t| {
        for (0..out_cols) |o| {
            var acc: f32 = 0;
            for (0..in_dim) |i| acc += wt[o * in_dim + i] * x[t * in_dim + i];
            out[t * out_cols + o] = acc;
        }
    }
}

/// Copia la columna `off..off+width` de cada fila de `src [tokens, stride]` a `out [tokens, width]`.
fn gatherCols(src: []const f32, tokens: usize, stride: usize, off: usize, width: usize, out: []f32) void {
    for (0..tokens) |t| @memcpy(out[t * width ..][0..width], src[t * stride + off ..][0..width]);
}

/// `extent` de la capa L: sliding_window si local, rel_extent si global (inkling2_attn.py:218).
fn extentOf(cfg: Config, l: usize) usize {
    return if (cfg.local[l]) cfg.sliding_window else cfg.rel_extent;
}

/// Estado del decode incremental: lo que hay que guardar por capa para procesar token a token.
/// Formas (fila-major), con `n` = n_layers, `kvhd` = kv_heads * head_dim, `H` = hidden, `K` = kernel:
///   k_hist[l] / v_hist[l]: [cap * kvhd] k y v YA convolucionadas (lo que recibe `ref_attn`) de las
///     `pos` posiciones anteriores; la fila i es la posición absoluta i. Siempre `cap >= pos`.
///   k_state[l] / v_state[l]: [(K - 1) * kvhd] últimas K - 1 entradas de la conv de k/v (lo que
///     `shortConv`/`dynamicConv` devuelven en `state_out`); en ceros al inicio de la secuencia.
///   attn_state[l] / mlp_state[l]: [(K - 1) * H] igual, para `attn_sconv` y `mlp_sconv`.
///   pos: tokens ya procesados; la próxima posición absoluta es `pos`.
/// La atención en profundidad (`depthAttend`) mezcla capas del MISMO token, así que no necesita
/// historia: solo lo de arriba, más la posición absoluta para tau (capas globales) y el sesgo
/// relativo / ventana de `ref_attn`.
pub const State = struct {
    pos: u32,
    cap: usize,
    kvhd: usize,
    k_hist: [][]f32,
    v_hist: [][]f32,
    k_state: [][]f32,
    v_state: [][]f32,
    attn_state: [][]f32,
    mlp_state: [][]f32,

    pub fn deinit(self: State, allocator: std.mem.Allocator) void {
        const lists = [_][][]f32{ self.k_hist, self.v_hist, self.k_state, self.v_state, self.attn_state, self.mlp_state };
        for (lists) |list| {
            for (list) |slice| allocator.free(slice);
            allocator.free(list);
        }
    }
};

fn mkZeros(allocator: std.mem.Allocator, count: usize, len: usize) ![][]f32 {
    const list = try allocator.alloc([]f32, count);
    errdefer allocator.free(list);
    for (list) |*slice| {
        slice.* = try allocator.alloc(f32, len);
        @memset(slice.*, 0);
    }
    return list;
}

/// Estado vacío listo para el primer trozo: `pos = 0`, historias de capacidad 0 y cortes de conv en
/// ceros (equivalen a `prev = null` en las convs: el inicio de la secuencia se rellena con ceros).
pub fn initState(allocator: std.mem.Allocator, cfg: Config) Error!State {
    const n = cfg.n_layers;
    if (n == 0 or cfg.local.len < n or cfg.n_layers_per_block == 0 or cfg.sconv_kernel == 0) return error.ShapeMismatch;
    const kvhd = cfg.kv_heads * cfg.head_dim;
    const tail = cfg.sconv_kernel - 1;
    var s = State{
        .pos = 0,
        .cap = 0,
        .kvhd = kvhd,
        .k_hist = try mkZeros(allocator, n, 0),
        .v_hist = try mkZeros(allocator, n, 0),
        .k_state = try mkZeros(allocator, n, tail * kvhd),
        .v_state = try mkZeros(allocator, n, tail * kvhd),
        .attn_state = try mkZeros(allocator, n, tail * cfg.hidden),
        .mlp_state = try mkZeros(allocator, n, tail * cfg.hidden),
    };
    errdefer s.deinit(allocator);
    return s;
}

/// Copia `old` (cada fila `[cap_old * rowlen]`, las primeras `used` en uso) a capacidad `newcap` y
/// libera lo viejo. Si algo falla a mitad, las nuevas entradas parciales se liberan y `old` queda
/// intacto.
fn growList(allocator: std.mem.Allocator, old: [][]f32, rowlen: usize, used: usize, newcap: usize) Error![][]f32 {
    const fresh = try allocator.alloc([]f32, old.len);
    var done: usize = 0;
    errdefer {
        for (fresh[0..done]) |s| allocator.free(s);
        allocator.free(fresh);
    }
    for (old, 0..) |o, l| {
        fresh[l] = try allocator.alloc(f32, newcap * rowlen);
        done = l + 1;
        @memcpy(fresh[l][0..used], o[0..used]);
    }
    for (old) |o| allocator.free(o);
    allocator.free(old);
    return fresh;
}

/// Duplica la capacidad de `k_hist`/`v_hist` hasta tener `need` filas por capa. `cap` solo crece
/// cuando ambas historias crecen; si la segunda falla, la primera queda sobredimensionada pero el
/// estado sigue siendo válido (`cap` viejo <= tamaño real).
fn ensureCap(allocator: std.mem.Allocator, state: *State, need: usize) Error!void {
    if (need <= state.cap) return;
    var newcap = if (state.cap == 0) need else state.cap;
    while (newcap < need) newcap *= 2;
    const used = @as(usize, state.pos) * state.kvhd;
    state.k_hist = try growList(allocator, state.k_hist, state.kvhd, used, newcap);
    state.v_hist = try growList(allocator, state.v_hist, state.kvhd, used, newcap);
    state.cap = newcap;
}

/// Decode incremental: procesa `ids` (1 o más tokens) a continuación de lo que ya hay en `state`,
/// escribe los logits `[ids.len, cfg.vocab]` en `logits_out` (ids >= unpadded a -inf, softcap antes)
/// y deja `state` listo para el siguiente trozo. La posición absoluta del primer id es `state.pos`.
/// Si devuelve error a mitad, `state` puede quedar parcialmente actualizado: no reutilizar.
/// `forward` es `initState` + un `step` con toda la secuencia (una sola ruta de código).
pub fn step(allocator: std.mem.Allocator, cfg: Config, w: Weights, state: *State, ids: []const u32, logits_out: []f32) Error!void {
    const tokens = ids.len;
    if (tokens == 0) return;
    const base: usize = state.pos;
    const H = cfg.hidden;
    const n = cfg.n_layers;
    const K = cfg.sconv_kernel;
    const kvhd = cfg.kv_heads * cfg.head_dim;
    const qdim = cfg.heads * cfg.head_dim;
    const split_sum = 2 * kvhd + qdim + cfg.heads * cfg.d_rel + qdim + cfg.heads;
    if (logits_out.len < tokens * cfg.vocab) return error.ShapeMismatch;
    if (n == 0 or cfg.local.len < n or cfg.n_layers_per_block == 0) return error.ShapeMismatch;

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const positions = try a.alloc(u32, tokens);
    for (positions, 0..) |*p, t| p.* = @intCast(base + t);
    const total = base + tokens;
    const kv_positions = try a.alloc(u32, total);
    for (kv_positions, 0..) |*p, i| p.* = @intCast(i);
    try ensureCap(allocator, state, total);

    // embed_norm(embed[ids]) — inkling2.py:485.
    var partial = try a.alloc(f32, tokens * H);
    for (0..tokens) |t| @memcpy(partial[t * H ..][0..H], w.embed[ids[t] * H ..][0..H]);
    for (0..tokens) |t| rmsNormGamma(partial[t * H ..][0..H], w.embed_norm, cfg.rms_norm_eps);

    var blocks = std.ArrayList([]f32).empty;
    var srcs = std.ArrayList([]const f32).empty;

    for (0..n) |l| {
        const is_local = cfg.local[l];
        // 1. attn_input: (partial,) x (1|3) sin bloques, o depthAttend con attn_query(L).
        var streams: [3][]f32 = undefined;
        const n_streams: usize = if (is_local) 1 else 3;
        if (blocks.items.len == 0) {
            for (0..n_streams) |i| {
                streams[i] = try a.alloc(f32, tokens * H);
                @memcpy(streams[i], partial);
            }
        } else {
            const qbase = w.attn_queries[(l - 1) * 3 * H ..];
            for (0..n_streams) |i| {
                srcs.clearRetainingCapacity();
                for (blocks.items) |b| try srcs.append(a, b);
                try srcs.append(a, partial);
                streams[i] = try a.alloc(f32, tokens * H);
                try ref_ops.depthAttend(srcs.items, null, qbase[i * H ..][0..H], tokens, H, cfg.normalize_values, streams[i]);
            }
        }
        if (is_local) {
            rmsNormRows(streams[0], tokens, H, w.attn_norm[l], cfg.rms_norm_eps);
        } else {
            rmsNormRows(streams[0], tokens, H, w.q_input_norm[l], cfg.rms_norm_eps);
            rmsNormRows(streams[1], tokens, H, w.k_input_norm[l], cfg.rms_norm_eps);
            rmsNormRows(streams[2], tokens, H, w.v_input_norm[l], cfg.rms_norm_eps);
        }

        // 2. Proyección kvqr: una fuente -> UNA proyección; tres -> k de sources.k, v de sources.v,
        //    q/r/gate/sinks de sources.q (inkling2_attn.py:665-680).
        const projected = try a.alloc(f32, tokens * split_sum);
        if (n_streams == 1) {
            try linear(streams[0], w.kvqr[l], tokens, split_sum, H, projected);
        } else {
            var pq = try a.alloc(f32, tokens * split_sum);
            var pk = try a.alloc(f32, tokens * split_sum);
            var pv = try a.alloc(f32, tokens * split_sum);
            try linear(streams[0], w.kvqr[l], tokens, split_sum, H, pq);
            try linear(streams[1], w.kvqr[l], tokens, split_sum, H, pk);
            try linear(streams[2], w.kvqr[l], tokens, split_sum, H, pv);
            for (0..tokens) |t| {
                const src = t * split_sum;
                const dst = t * split_sum;
                @memcpy(projected[dst..][0..kvhd], pk[src..][0..kvhd]);
                @memcpy(projected[dst + kvhd ..][0..kvhd], pv[src + kvhd ..][0..kvhd]);
                @memcpy(projected[dst + 2 * kvhd ..][0 .. split_sum - 2 * kvhd], pq[src + 2 * kvhd ..][0 .. split_sum - 2 * kvhd]);
            }
        }
        const q_buf = try a.alloc(f32, tokens * qdim);
        const r_buf = try a.alloc(f32, tokens * cfg.heads * cfg.d_rel);
        const gate_buf = try a.alloc(f32, tokens * qdim);
        const sinks_buf = try a.alloc(f32, tokens * cfg.heads);
        const kc = try a.alloc(f32, tokens * kvhd);
        const vc = try a.alloc(f32, tokens * kvhd);
        gatherCols(projected, tokens, split_sum, 2 * kvhd, qdim, q_buf);
        gatherCols(projected, tokens, split_sum, 2 * kvhd + qdim, cfg.heads * cfg.d_rel, r_buf);
        gatherCols(projected, tokens, split_sum, 2 * kvhd + qdim + cfg.heads * cfg.d_rel, qdim, gate_buf);
        gatherCols(projected, tokens, split_sum, split_sum - cfg.heads, cfg.heads, sinks_buf);
        gatherCols(projected, tokens, split_sum, 0, kvhd, kc);
        gatherCols(projected, tokens, split_sum, kvhd, kvhd, vc);

        // Conv de k y v: local estática; global dinámica con taps = weight_proj · stream de entrada.
        // `prev` son las últimas K-1 entradas de la conv del trozo anterior (estado de `State`);
        // el `state_out` nuevo se copia de vuelta a `State` con un scratch aparte.
        const k_conv = try a.alloc(f32, tokens * kvhd);
        const v_conv = try a.alloc(f32, tokens * kvhd);
        const k_tail = try a.alloc(f32, (K - 1) * kvhd);
        const v_tail = try a.alloc(f32, (K - 1) * kvhd);
        if (is_local) {
            try ref_ops.shortConv(kc, tokens, kvhd, w.k_sconv_static[l], K, state.k_state[l], k_conv, k_tail);
            try ref_ops.shortConv(vc, tokens, kvhd, w.v_sconv_static[l], K, state.v_state[l], v_conv, v_tail);
        } else {
            const taps_k = try a.alloc(f32, tokens * cfg.kv_heads * K);
            const taps_v = try a.alloc(f32, tokens * cfg.kv_heads * K);
            try linear(streams[1], w.k_sconv_proj[l], tokens, cfg.kv_heads * K, H, taps_k);
            try linear(streams[2], w.v_sconv_proj[l], tokens, cfg.kv_heads * K, H, taps_v);
            try ref_ops.dynamicConv(kc, tokens, kvhd, cfg.kv_heads, taps_k, w.k_sconv_static[l], K, state.k_state[l], k_conv, k_tail);
            try ref_ops.dynamicConv(vc, tokens, kvhd, cfg.kv_heads, taps_v, w.v_sconv_static[l], K, state.v_state[l], v_conv, v_tail);
        }
        @memcpy(state.k_state[l], k_tail);
        @memcpy(state.v_state[l], v_tail);
        @memcpy(state.k_hist[l][base * kvhd ..][0 .. tokens * kvhd], k_conv);
        @memcpy(state.v_hist[l][base * kvhd ..][0 .. tokens * kvhd], v_conv);

        // attend: prologue (tau, clips, v_norm) + softmax con sink + gate, dentro de ref_attn.
        const layer = ref_attn.Layer{
            .heads = @intCast(cfg.heads),
            .kv_heads = @intCast(cfg.kv_heads),
            .head_dim = @intCast(cfg.head_dim),
            .d_rel = @intCast(cfg.d_rel),
            .extent = @intCast(extentOf(cfg, l)),
            .qk_threshold = cfg.qk_l2_threshold,
            .rel_threshold = cfg.rel_l2_threshold,
            .window = if (is_local) @intCast(cfg.sliding_window) else null,
            .n_floor = if (!is_local and cfg.log_scaling_n_floor > 0) cfg.log_scaling_n_floor else null,
            .alpha = cfg.log_scaling_alpha,
            .v_norm_eps = cfg.rms_norm_eps,
        };
        const attn_out = try a.alloc(f32, tokens * qdim);
        // q/r/gate/sinks del trozo nuevo; k/v de TODA la historia (posiciones absolutas 0..total-1).
        // El prologue (tau, clips, v_norm) lo aplica `attendRows` fila por fila, igual que en prefill.
        try ref_attn.attendRows(a, layer, q_buf, state.k_hist[l][0 .. total * kvhd], state.v_hist[l][0 .. total * kvhd], r_buf, gate_buf, sinks_buf, w.q_l2_scale[l], null, w.r_l2_scale[l], w.rel_proj[l], positions, kv_positions, attn_out);

        // wo_ud + attn_sconv.
        const attn_o = try a.alloc(f32, tokens * H);
        try linear(attn_out, w.wo[l], tokens, H, qdim, attn_o);
        const attention = try a.alloc(f32, tokens * H);
        const attn_tail = try a.alloc(f32, (K - 1) * H);
        try ref_ops.shortConv(attn_o, tokens, H, w.attn_sconv[l], K, state.attn_state[l], attention, attn_tail);
        @memcpy(state.attn_state[l], attn_tail);

        // 4. mlp_input + mlp_norm.
        const boundary = l % cfg.n_layers_per_block == 0;
        srcs.clearRetainingCapacity();
        for (blocks.items) |b| try srcs.append(a, b);
        try srcs.append(a, partial);
        const mlp_addend: ?[]const f32 = if (boundary) null else attention;
        if (boundary) try srcs.append(a, attention);
        var mlp_in = try a.alloc(f32, tokens * H);
        try ref_ops.depthAttend(srcs.items, mlp_addend, w.mlp_queries[l * H ..][0..H], tokens, H, cfg.normalize_values, mlp_in);
        rmsNormRows(mlp_in, tokens, H, w.mlp_norm[l], cfg.rms_norm_eps);

        // 5. MoE denso: route por token, expertos escogidos, suma ponderada.
        const inter = cfg.intermediate;
        var mlp_out = try a.alloc(f32, tokens * H);
        @memset(mlp_out, 0);
        const idx_buf = try a.alloc(u32, cfg.top_k);
        const wts_buf = try a.alloc(f32, cfg.top_k);
        const g_up = try a.alloc(f32, 2 * inter);
        const gg = try a.alloc(f32, inter);
        const uu = try a.alloc(f32, inter);
        const act = try a.alloc(f32, inter);
        for (0..tokens) |t| {
            const x = mlp_in[t * H ..][0..H];
            try ref_ops.route(x, w.gate_w[l], w.gate_bias[l], cfg.top_k, cfg.route_scale, idx_buf, wts_buf);
            for (0..cfg.top_k) |ki| {
                const e = idx_buf[ki];
                const wt = wts_buf[ki];
                const w13e = w.w13[l][e * 2 * inter * H ..][0 .. 2 * inter * H];
                // w13 con filas interleaved (gate, up): la fila 2i es gate_i, la 2i+1 es up_i.
                for (0..inter) |i| {
                    var g: f32 = 0;
                    var u: f32 = 0;
                    for (0..H) |j| {
                        g += w13e[(2 * i) * H + j] * x[j];
                        u += w13e[(2 * i + 1) * H + j] * x[j];
                    }
                    g_up[2 * i] = g;
                    g_up[2 * i + 1] = u;
                }
                for (0..inter) |i| {
                    gg[i] = g_up[2 * i];
                    uu[i] = g_up[2 * i + 1];
                }
                try ref_ops.softcapSwiGLU(gg, uu, cfg.gate_softcap, cfg.up_softcap, act);
                const w2e = w.w2[l][e * H * inter ..][0 .. H * inter];
                for (0..H) |h| {
                    var acc: f32 = 0;
                    for (0..inter) |i| acc += w2e[h * inter + i] * act[i];
                    mlp_out[t * H + h] += wt * acc;
                }
            }
        }

        // 6. mlp_sconv.
        const mlp_o = try a.alloc(f32, tokens * H);
        const mlp_tail = try a.alloc(f32, (K - 1) * H);
        try ref_ops.shortConv(mlp_out, tokens, H, w.mlp_sconv[l], K, state.mlp_state[l], mlp_o, mlp_tail);
        @memcpy(state.mlp_state[l], mlp_tail);

        // 7. finalize_layer.
        if (boundary) {
            try blocks.append(a, partial);
            partial = try a.alloc(f32, tokens * H);
            for (0..tokens * H) |i| partial[i] = attention[i] + mlp_o[i];
        } else {
            for (0..tokens * H) |i| partial[i] += attention[i] + mlp_o[i];
        }
    }

    // Salida: compute_output + norm final + lm_head + softcap + máscara (inkling2.py:538, :424).
    srcs.clearRetainingCapacity();
    for (blocks.items) |b| try srcs.append(a, b);
    try srcs.append(a, partial);
    var hidden = try a.alloc(f32, tokens * H);
    try ref_ops.depthAttend(srcs.items, null, w.output_query, tokens, H, cfg.normalize_values, hidden);
    for (0..tokens) |t| rmsNormGamma(hidden[t * H ..][0..H], w.final_norm, cfg.rms_norm_eps);

    const raw = try a.alloc(f32, tokens * cfg.vocab);
    try linear(hidden, w.lm_head, tokens, cfg.vocab, H, raw);
    const c = cfg.logit_softcap;
    const out = logits_out[0 .. tokens * cfg.vocab];
    for (0..tokens) |t| {
        for (0..cfg.vocab) |v| {
            const z = raw[t * cfg.vocab + v];
            out[t * cfg.vocab + v] = if (v >= cfg.unpadded_vocab) -std.math.inf(f32) else c * std.math.tanh(z / c);
        }
    }
    state.pos = @intCast(total);
}

/// Forward de prefill: `initState` + un `step` con todos los ids. Logits `[tokens, cfg.vocab]`
/// (ids >= unpadded a -inf, softcap aplicado antes); posiciones 0..tokens-1.
pub fn forward(allocator: std.mem.Allocator, cfg: Config, w: Weights, ids: []const u32, logits_out: []f32) Error!void {
    var state = try initState(allocator, cfg);
    defer state.deinit(allocator);
    return step(allocator, cfg, w, &state, ids, logits_out);
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

const testing = std.testing;

pub const tiny = Config{
    .hidden = 16,
    .n_layers = 4,
    .local = &[_]bool{ true, true, false, true },
    .n_layers_per_block = 2,
    .heads = 2,
    .kv_heads = 1,
    .head_dim = 8,
    .d_rel = 2,
    .rel_extent = 8,
    .sliding_window = 4,
    .sconv_kernel = 3,
    .experts = 4,
    .top_k = 2,
    .intermediate = 8,
    .vocab = 32,
    .unpadded_vocab = 30,
    .rms_norm_eps = 1e-6,
    // Umbrales bajos y n_floor 2 para que el clip l2 y el tau de las globales actúen en 6 tokens.
    .qk_l2_threshold = 2.0,
    .rel_l2_threshold = 1.0,
    .logit_softcap = 30.0,
    .gate_softcap = 4.0,
    .up_softcap = 25.0,
    .route_scale = 8.0,
    .log_scaling_n_floor = 2,
    .log_scaling_alpha = 0.1,
};

fn runTiny(ids: []const u32, logits: []f32) !void {
    const w = try randomWeights(testing.allocator, tiny, 1);
    defer w.deinit(testing.allocator);
    try forward(testing.allocator, tiny, w, ids, logits);
}

test "logits finitos, ids >= unpadded a -inf, |logit| <= softcap" {
    const ids = [_]u32{ 0, 5, 17, 29, 3, 28 };
    const logits = try testing.allocator.alloc(f32, ids.len * tiny.vocab);
    defer testing.allocator.free(logits);
    try runTiny(&ids, logits);
    for (0..ids.len) |t| {
        for (0..tiny.vocab) |v| {
            const z = logits[t * tiny.vocab + v];
            if (v >= tiny.unpadded_vocab) {
                try testing.expect(z == -std.math.inf(f32));
            } else {
                try testing.expect(std.math.isFinite(z));
                try testing.expect(@abs(z) <= tiny.logit_softcap + 1e-6);
            }
        }
    }
}

test "causalidad: cambiar el token 5 no mueve los logits 0..4" {
    const base = [_]u32{ 0, 5, 17, 29, 3, 28 };
    var other = base;
    other[5] = 11;
    const a = try testing.allocator.alloc(f32, base.len * tiny.vocab);
    defer testing.allocator.free(a);
    const b = try testing.allocator.alloc(f32, base.len * tiny.vocab);
    defer testing.allocator.free(b);
    try runTiny(&base, a);
    try runTiny(&other, b);
    const prefix = 5 * tiny.vocab;
    try testing.expectEqualSlices(f32, a[0..prefix], b[0..prefix]);
}

test "determinismo: la misma semilla da bytes idénticos" {
    const ids = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const a = try testing.allocator.alloc(f32, ids.len * tiny.vocab);
    defer testing.allocator.free(a);
    const b = try testing.allocator.alloc(f32, ids.len * tiny.vocab);
    defer testing.allocator.free(b);
    try runTiny(&ids, a);
    try runTiny(&ids, b);
    try testing.expectEqualSlices(f32, a, b);
}

test "prefijo: forward(6) en 0..3 == forward(4)" {
    const six = [_]u32{ 0, 5, 17, 29, 3, 28 };
    var full = try testing.allocator.alloc(f32, six.len * tiny.vocab);
    defer testing.allocator.free(full);
    const four = try testing.allocator.alloc(f32, 4 * tiny.vocab);
    defer testing.allocator.free(four);
    try runTiny(&six, full);
    try runTiny(six[0..4], four);
    try testing.expectEqualSlices(f32, four, full[0 .. 4 * tiny.vocab]);
}

/// Corre `forward` sobre `ids` con pesos semilla `seed` y devuelve los logits (el llamador libera).
fn prefill(seed: u64, ids: []const u32) ![]f32 {
    const out = try testing.allocator.alloc(f32, ids.len * tiny.vocab);
    errdefer testing.allocator.free(out);
    const w = try randomWeights(testing.allocator, tiny, seed);
    defer w.deinit(testing.allocator);
    try forward(testing.allocator, tiny, w, ids, out);
    return out;
}

/// Corre `step` trozo a trozo sobre los tamaños de `chunks` (la suma debe ser ids.len) y devuelve
/// los logits concatenados `[ids.len, vocab]` (el llamador libera).
fn decode(seed: u64, ids: []const u32, chunks: []const usize) ![]f32 {
    var total: usize = 0;
    for (chunks) |c| total += c;
    if (total != ids.len) return error.ShapeMismatch;
    const out = try testing.allocator.alloc(f32, ids.len * tiny.vocab);
    errdefer testing.allocator.free(out);
    const w = try randomWeights(testing.allocator, tiny, seed);
    defer w.deinit(testing.allocator);
    var state = try initState(testing.allocator, tiny);
    defer state.deinit(testing.allocator);
    var off: usize = 0;
    for (chunks) |c| {
        try step(testing.allocator, tiny, w, &state, ids[off .. off + c], out[off * tiny.vocab ..][0 .. c * tiny.vocab]);
        off += c;
    }
    return out;
}

/// Máximo error absoluto entre dos buffers de logits; las posiciones >= unpadded son -inf en ambos
/// (se exigen iguales, no se mide error ahí).
fn maxLogitErr(a: []const f32, b: []const f32) !f32 {
    if (a.len != b.len) return error.ShapeMismatch;
    var m: f32 = 0;
    for (a, b) |x, y| {
        if (x == -std.math.inf(f32) or y == -std.math.inf(f32)) {
            if (x != y) return error.ShapeMismatch;
            continue;
        }
        m = @max(m, @abs(x - y));
    }
    return m;
}

test "decode = prefill: step de 1 en 1 sobre 6 tokens" {
    const ids = [_]u32{ 0, 5, 17, 29, 3, 28 };
    const chunks = [_]usize{ 1, 1, 1, 1, 1, 1 };
    const a = try prefill(1, &ids);
    defer testing.allocator.free(a);
    const b = try decode(1, &ids, &chunks);
    defer testing.allocator.free(b);
    // Máximo error observado: 0 (bit a bit idénticos); tolerancia 1e-4 de todas formas.
    try testing.expectEqual(@as(f32, 0), try maxLogitErr(a, b));
}

test "trozos mixtos: step de 2, 1 y 3 == forward de los 6" {
    const ids = [_]u32{ 0, 5, 17, 29, 3, 28 };
    const chunks = [_]usize{ 2, 1, 3 };
    const a = try prefill(1, &ids);
    defer testing.allocator.free(a);
    const b = try decode(1, &ids, &chunks);
    defer testing.allocator.free(b);
    try testing.expectEqual(@as(f32, 0), try maxLogitErr(a, b));
}

test "ventana local: 10 tokens (> sliding_window 4 y > rel_extent 8) decode == prefill" {
    // Ejercita la ventana deslizante de las capas locales y el sesgo relativo fuera de extent en
    // las globales, en los dos modos.
    const ids = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3 };
    const chunks = [_]usize{ 3, 4, 3 };
    const a = try prefill(7, &ids);
    defer testing.allocator.free(a);
    const b = try decode(7, &ids, &chunks);
    defer testing.allocator.free(b);
    try testing.expectEqual(@as(f32, 0), try maxLogitErr(a, b));
}

test "deinit sin fugas: initState + steps + deinit con el allocator de testing" {
    const ids = [_]u32{ 0, 5, 17, 29, 3, 28 };
    const w = try randomWeights(testing.allocator, tiny, 1);
    defer w.deinit(testing.allocator);
    var state = try initState(testing.allocator, tiny);
    // El allocator de testing falla el test si algo queda sin liberar al terminar.
    var logits = try testing.allocator.alloc(f32, ids.len * tiny.vocab);
    defer testing.allocator.free(logits);
    var off: usize = 0;
    for (ids, 0..) |_, i| {
        try step(testing.allocator, tiny, w, &state, ids[i .. i + 1], logits[off * tiny.vocab ..][0..tiny.vocab]);
        off += 1;
    }
    try testing.expectEqual(@as(u32, 6), state.pos);
    state.deinit(testing.allocator);
}
