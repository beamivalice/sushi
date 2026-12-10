//! Inkling-2-Small REAL: la config real (`inkling2_config.Config`) y los pesos del tronco
//! (`inkling2_load.TrunkArrays`) servidos al forward GPU de `inkling2_forward_ops.zig`, con los
//! expertos STQ (`inkling2_experts.zig`) cargados una capa a la vez.
const std = @import("std");
const mlx = @import("../mlx.zig");
const mlx_ops = @import("../mlx_ops.zig");
const inkling2_config = @import("inkling2_config.zig");
const inkling2_load = @import("inkling2_load.zig");
const inkling2_experts = @import("inkling2_experts.zig");
const ref_model = @import("inkling2_ref_model.zig");
const forward_ops = @import("inkling2_forward_ops.zig");
const tokenizer = @import("../text/tokenizer.zig");
const exl3 = @import("sushi_exl3");

const Ops = mlx_ops.Ops;
const Arr = mlx.mlx_array;
const GpuWeights = forward_ops.GpuWeights;

/// Los expertos STQ de una capa, cargados CUANDO se piden y liberando la capa anterior (todas no
/// caben en RAM). `pack_dir` contiene `layer-{L}.experts.stq.safetensors` por capa.
pub const StqExperts = struct {
    gpa: std.mem.Allocator,
    pack_dir: []const u8,
    box: *Box,
    /// The pack's codec (pair1/w16/k2 for Small, spec1/w16/k6 for Mini), read once from layer 0.
    dec: exl3.format.Decode = .{ .codebook = .pair1, .window = .w16 },

    /// El estado mutable de la carga: una capa en RAM cada vez.
    pub const Box = struct {
        cur: ?exl3.Ragged = null,
        cur_layer: u32 = std.math.maxInt(u32),
        /// Los expertos del subconjunto en cache (orden del `Ragged` actual), o `null` si `cur` es la
        /// capa entera.
        cur_experts: ?[]const u32 = null,
        /// Cache LRU multi-capa (`LayerSlabCache`), inicializada perezosamente en el primer acceso a
        /// cada capa para que los tests de 1 capa no alojen las 48.
        caches: [inkling2_config.max_layers]?inkling2_experts.LayerSlabCache = @splat(null),
        /// Capas residentes completas (cuando `cache_slots >= n_experts`): cada capa se carga una
        /// sola vez con `loadLayerExperts` y permanece en GPU sin LRU ni copia de picks al host.
        resident: [inkling2_config.max_layers]?exl3.Ragged = @splat(null),
        /// Fallback de prefill cuando `uniq.len > cache.slots`; liberado antes del siguiente spill y en
        /// `deinit`.
        spill: ?exl3.Ragged = null,
        /// Slabs por capa (`SUSHI_INKLING2_CACHE_SLOTS`, default 192).
        cache_slots: u32 = 192,
    };

    /// Slabs por capa del `LayerSlabCache`: `SUSHI_INKLING2_CACHE_SLOTS` si es un entero valido >= 8,
    /// si no 192 (default, ~50% de los 384 expertos residentes por capa).
    fn cacheSlotsFromEnv() u32 {
        const raw = std.c.getenv("SUSHI_INKLING2_CACHE_SLOTS") orelse return 192;
        const n = std.fmt.parseInt(u32, std.mem.span(raw), 10) catch return 192;
        return if (n >= 8) n else 192;
    }

    pub fn init(gpa: std.mem.Allocator, pack: []const u8) !*StqExperts {
        const self = try gpa.create(StqExperts);
        errdefer gpa.destroy(self);
        const box = try gpa.create(Box);
        errdefer gpa.destroy(box);
        box.* = .{};
        box.cache_slots = cacheSlotsFromEnv();
        self.* = .{ .gpa = gpa, .pack_dir = pack, .box = box, .dec = try inkling2_experts.packDecode(pack, 0) };
        return self;
    }

    pub fn deinit(self: *StqExperts) void {
        if (self.box.cur) |*rb| rb.deinit();
        if (self.box.cur_experts) |e| self.gpa.free(e);
        if (self.box.spill) |*rb| rb.deinit();
        for (&self.box.caches) |*c| {
            if (c.*) |*cache| cache.deinit();
        }
        for (&self.box.resident) |*r| {
            if (r.*) |*rb| rb.deinit();
        }
        self.gpa.destroy(self.box);
        self.gpa.destroy(self);
    }

    /// `true` cuando todos los expertos de una capa caben en `cache_slots` y conviene mantener la
    /// capa entera residente en GPU sin LRU ni copia de picks al host.
    pub fn isResident(self: *const StqExperts, n_experts: usize) bool {
        return self.box.cache_slots >= n_experts;
    }

    /// Carga la capa `l` completa una sola vez (`loadLayerExperts`) y la deja residente en GPU.
    /// El `Ragged` devuelto pertenece al `StqExperts` hasta `deinit`.
    pub fn residentLayer(self: *const StqExperts, s: mlx.mlx_stream, l: usize) !*const exl3.Ragged {
        if (self.box.resident[l] == null) {
            self.box.resident[l] = try inkling2_experts.loadLayerExperts(self.gpa, s, self.pack_dir, @intCast(l));
        }
        return &self.box.resident[l].?;
    }

    /// El pack de expertos de la capa `l`: lo carga si no está ya cargado y libera el de la capa
    /// anterior. El `Ragged` devuelto pertenece al `StqExperts`.
    pub fn ragged(self: *const StqExperts, s: mlx.mlx_stream, l: usize) !*const exl3.Ragged {
        const ul: u32 = @intCast(l);
        if (self.box.cur_layer == ul) return &self.box.cur.?;
        if (self.box.cur) |*rb| rb.deinit();
        if (self.box.cur_experts) |e| self.gpa.free(e);
        self.box.cur_experts = null;
        const rb = try inkling2_experts.loadLayerExperts(self.gpa, s, self.pack_dir, ul);
        self.box.cur = rb;
        self.box.cur_layer = ul;
        return &self.box.cur.?;
    }

    /// El subconjunto de la capa `l` con solo los expertos pedidos (únicos), en ese orden: solo se
    /// cargan sus filas del pack. Si ya está en cache (misma capa y misma lista) no vuelve a leer.
    /// El `Ragged` devuelto pertenece al `StqExperts`.
    pub fn subset(self: *const StqExperts, s: mlx.mlx_stream, l: usize, experts: []const u32) !*const exl3.Ragged {
        const ul: u32 = @intCast(l);
        if (self.box.cur_layer == ul) {
            if (self.box.cur_experts) |cur| {
                if (std.mem.eql(u32, cur, experts)) return &self.box.cur.?;
            }
        }
        if (self.box.cur) |*rb| rb.deinit();
        self.box.cur = null;
        const copy = try self.gpa.dupe(u32, experts);
        errdefer self.gpa.free(copy);
        const rb = try inkling2_experts.loadLayerExpertsSubset(self.gpa, s, self.pack_dir, ul, copy);
        // Solo al terminar se descarta el estado anterior: si la carga falla, `box` queda como estaba.
        if (self.box.cur_experts) |old| self.gpa.free(old);
        self.box.cur = rb;
        self.box.cur_layer = ul;
        self.box.cur_experts = copy;
        return &self.box.cur.?;
    }

    /// El resultado de `resolve`: el `Ragged` de la capa y si vino del buffer de spill (en cuyo
    /// caso el llamador DEBE evaluar su salida antes del siguiente `resolve` de la misma capa,
    /// porque el próximo spill reutiliza `box.spill`).
    pub const Resolved = struct { rb: *const exl3.Ragged, used_spill: bool };

    /// Los expertos únicos de la capa `l` servidos por el `LayerSlabCache` de la capa: cero copias
    /// por token cuando `uniq.len <= cache.slots` (solo los expertos que faltan hacen `pread`,
    /// directo al slab GPU); si hay más únicos que slots, un `loadSubsetDirect` de tamaño exacto
    /// (reutilizando el fd del cache) que queda en `box.spill`. `out_slots` (len `uniq.len`)
    /// recibe el slot de cada experto para remapear los picks a índices locales del `Ragged`.
    pub fn resolve(self: *const StqExperts, s: mlx.mlx_stream, l: usize, uniq: []const u32, out_slots: []u32) !Resolved {
        if (self.box.caches[l] == null) {
            self.box.caches[l] = try inkling2_experts.LayerSlabCache.init(self.gpa, s, self.pack_dir, @intCast(l), self.box.cache_slots);
        }
        const cache = &self.box.caches[l].?;
        if (uniq.len <= cache.slots) return .{ .rb = try cache.resolve(uniq, out_slots), .used_spill = false };
        if (self.box.spill) |*old| old.deinit();
        const rb = try cache.loadSubsetDirect(self.gpa, s, uniq);
        for (out_slots, 0..) |*o, i| o.* = @intCast(i);
        self.box.spill = rb;
        return .{ .rb = &self.box.spill.?, .used_spill = true };
    }
};

/// Mapea la config real (`inkling2_config.Config`) a la del forward (`ref_model.Config`). El
/// buffer de `local` lo pide el llamador: `a.free(rcfg.local)` cuando termine con él.
pub fn refConfig(c: inkling2_config.Config, a: std.mem.Allocator) !ref_model.Config {
    const n: usize = c.num_hidden_layers;
    if (n == 0 or n > inkling2_config.max_layers) return error.ShapeMismatch;
    const local = try a.alloc(bool, n);
    errdefer a.free(local);
    for (0..n) |l| local[l] = c.kind(@intCast(l)) == .sliding;
    return .{
        .hidden = c.hidden_size,
        .n_layers = n,
        .local = local,
        .n_layers_per_block = c.n_layers_per_attn_res_block,
        .heads = c.num_attention_heads,
        .kv_heads = c.num_key_value_heads,
        .head_dim = c.head_dim,
        .d_rel = c.d_rel,
        .rel_extent = c.rel_extent,
        .sliding_window = c.sliding_window_size,
        .sconv_kernel = c.sconv_kernel_size,
        .experts = c.n_routed_experts,
        .top_k = c.num_experts_per_tok,
        .intermediate = c.intermediate_size,
        .vocab = c.vocab_size,
        .unpadded_vocab = c.unpadded_vocab_size,
        .rms_norm_eps = c.rms_norm_eps,
        .qk_l2_threshold = c.qk_l2_clip_threshold,
        .rel_l2_threshold = c.rel_l2_clip_threshold,
        .logit_softcap = c.final_logit_softcapping,
        .kv_bf16 = if (std.c.getenv("SUSHI_INKLING2_KV_BF16")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true,
        .gate_softcap = c.mlp_gate_softcap,
        .up_softcap = c.mlp_up_softcap,
        .route_scale = c.route_scale,
        .log_scaling_n_floor = c.log_scaling_n_floor,
        .log_scaling_alpha = c.log_scaling_alpha,
        .normalize_values = true, // el switch `attn_res_normalize_values` lo fija el parse
        .pre_norm_pre_affine = c.pre_norm_pre_affine,
        .final_norm_pre_affine = c.final_norm_pre_affine,
        .loop_config = c.loop_config,
    };
}

fn optList(a: std.mem.Allocator, src: []const Arr) ![]?Arr {
    const out = try a.alloc(?Arr, src.len);
    for (src, out) |x, *dst| dst.* = if (x.ctx != null) x else null;
    return out;
}

/// The loader stacks a core layer's four controllers along rows (`down` [4*rank, 2*hidden], `gain`/`forget`
/// [4*hidden, rank]); the forward reads them as [4, rank, 2*hidden] / [4, hidden, rank]. Each reshaped view gets its
/// own handle (`Ops.share`), so it outlives the scratch `Ops`.
fn ctrlList(a: std.mem.Allocator, so: *Ops, src: []const Arr, cfg: inkling2_config.Config, comptime kind: enum { down, gain, forget }) ![]?Arr {
    // The loader indexes the core relative to `core_start`; the forward reads by absolute layer.
    const out = try a.alloc(?Arr, cfg.num_hidden_layers);
    @memset(out, null);
    const lc = cfg.loop_config orelse return out;
    const rank: c_int = @intCast(lc.gate_rank);
    const h: c_int = @intCast(cfg.hidden_size);
    for (src, 0..) |x, i| {
        if (x.ctx == null) continue;
        const dst = &out[lc.core_start + i];
        const shape: []const c_int = switch (kind) {
            .down => &.{ 4, rank, 2 * h },
            .gain, .forget => &.{ 4, h, rank },
        };
        dst.* = try Ops.share(try so.reshape(x, shape));
    }
    return out;
}

fn nullList(a: std.mem.Allocator, n: usize) ![]?Arr {
    const out = try a.alloc(?Arr, n);
    @memset(out, null);
    return out;
}

/// Los pesos del tronco como `GpuWeights` del forward: los mismos arrays del tronco (el dtype del
/// checkpoint vale; las ops promueven a f32) con las formas que espera `GpuWeights`. Lo único que
/// cambia de forma es `attn_queries`: el tronco lo guarda `[n-1, 3, h]`, el forward quiere
/// `[(n-1)*3, h]`. `w13`/`w2` quedan `null` por capa: el MoE del modelo real es STQ. El handle de
/// `attn_queries` es propio del llamador (`mlx_array_free`); las listas las libera
/// `GpuWeights.deinit`, los arrays siguen siendo del tronco.
/// Quantizes `w` `[out, in]` (affine, group 128, `bits`) on `s` and evaluates it.
fn quantize(s: mlx.mlx_stream, w: Arr, bits: c_int) !forward_ops.QW {
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(&triple, w, mlx.mlx_optional_int.some(128), mlx.mlx_optional_int.some(bits), "affine", .{}, s));
    var q: forward_ops.QW = .{ .w = mlx.mlx_array_new(), .s = mlx.mlx_array_new(), .b = mlx.mlx_array_new(), .bits = bits };
    errdefer q.free();
    try mlx.check(mlx.mlx_vector_array_get(&q.w, triple, 0));
    try mlx.check(mlx.mlx_vector_array_get(&q.s, triple, 1));
    try mlx.check(mlx.mlx_vector_array_get(&q.b, triple, 2));
    for ([_]Arr{ q.w, q.s, q.b }) |a| try mlx.check(mlx.mlx_array_eval(a));
    return q;
}

/// Bits for the trunk's big projections (`SUSHI_INKLING2_QTRUNK`: 0 keeps bf16; default 8).
fn qtrunkBits() c_int {
    const raw = std.c.getenv("SUSHI_INKLING2_QTRUNK") orelse return 8;
    const v = std.fmt.parseInt(c_int, std.mem.span(raw), 10) catch return 8;
    return switch (v) {
        0, 4, 5, 6, 8 => v,
        else => 8,
    };
}

/// Adds affine-quantized copies of `kvqr`, `wo` and the LM head to `gw` (see `GpuWeights.kvqr_q`).
pub fn quantizeTrunk(allocator: std.mem.Allocator, gw: *GpuWeights) !void {
    const bits = qtrunkBits();
    if (bits == 0) return;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const n = gw.kvqr.len;
    const kq = try allocator.alloc(?forward_ops.QW, n);
    @memset(kq, null);
    gw.kvqr_q = kq;
    const wq = try allocator.alloc(?forward_ops.QW, n);
    @memset(wq, null);
    gw.wo_q = wq;
    for (0..n) |l| {
        if (gw.kvqr[l]) |w| kq[l] = try quantize(s, w, bits);
        if (gw.wo[l]) |w| wq[l] = try quantize(s, w, bits);
    }
    gw.lm_head_q = try quantize(s, gw.lm_head, bits);
}

/// `SUSHI_INKLING2_QKLD=1`: the prompt through the bf16 trunk projections and through the quantized ones (bits from
/// `SUSHI_INKLING2_QTRUNK`), each from a fresh state; prints the mean KL(bf16 || quantized) per position and how often
/// both pick the same top token. A gauge for the trunk's bit width.
fn quantKld(a: std.mem.Allocator, s: mlx.mlx_stream, rcfg: ref_model.Config, gw: GpuWeights, experts: *StqExperts, ids: []const u32) !void {
    var plain = gw;
    plain.kvqr_q = &.{};
    plain.wo_q = &.{};
    plain.lm_head_q = null;
    var lg: [2]Arr = undefined;
    for ([_]GpuWeights{ plain, gw }, 0..) |w, i| {
        var st = try forward_ops.GpuState.initState(a, rcfg);
        defer st.deinit(a);
        var o = Ops{ .s = s };
        defer o.deinit();
        var off: usize = 0;
        var parts: [64]Arr = undefined;
        var np: usize = 0;
        while (off < ids.len) : (np += 1) {
            const end = @min(ids.len, off + 256);
            const l = try forward_ops.step(&o, a, rcfg, w, &st, ids[off..end], .{ .stq = experts });
            try mlx.check(mlx.mlx_array_eval(l));
            parts[np] = try o.own(l);
            off = end;
        }
        lg[i] = try Ops.share(if (np == 1) parts[0] else try o.concat(parts[0..np], 0));
        try mlx.check(mlx.mlx_array_eval(lg[i]));
    }
    defer for (lg) |x| {
        _ = mlx.mlx_array_free(x);
    };
    var o = Ops{ .s = s };
    defer o.deinit();
    const vocab: c_int = @intCast(rcfg.unpadded_vocab);
    const p_log = try logSoftmax(&o, try o.slice(lg[0], 1, 0, vocab));
    const q_log = try logSoftmax(&o, try o.slice(lg[1], 1, 0, vocab));
    const kl_rows = try o.reduce(try o.binary(.mul, try o.unary(.exp, p_log), try o.binary(.sub, p_log, q_log)), 1, false, false);
    const kl = try o.reduce(kl_rows, 0, true, false);
    const am0 = try o.slot();
    try mlx.check(mlx.mlx_argmax_axis(am0, p_log, 1, false, s));
    const am1 = try o.slot();
    try mlx.check(mlx.mlx_argmax_axis(am1, q_log, 1, false, s));
    const agree = try o.reduce(try o.cast(try o.binary(.le, try o.binary(.max, try o.binary(.sub, am0.*, am1.*), try o.binary(.sub, am1.*, am0.*)), try o.scalar(0, .uint32)), .float32), 0, true, false);
    try mlx.check(mlx.mlx_array_eval(kl));
    try mlx.check(mlx.mlx_array_eval(agree));
    const klv = (mlx.mlx_array_data_float32(kl) orelse return error.HostRead)[0];
    const agv = (mlx.mlx_array_data_float32(agree) orelse return error.HostRead)[0];
    std.debug.print("inkling2 qkld: {d} posiciones, KL media {d:.5} nats, top-1 igual {d:.2}%\n", .{ ids.len, klv, agv * 100 });
}

fn logSoftmax(o: *Ops, x: Arr) !Arr {
    const lse = try o.slot();
    try mlx.check(mlx.mlx_logsumexp_axis(lse, x, 1, true, o.s));
    return o.binary(.sub, x, lse.*);
}

pub fn gpuWeightsFromTrunk(allocator: std.mem.Allocator, t: *const inkling2_load.TrunkArrays, cfg: inkling2_config.Config) !GpuWeights {
    const n: usize = cfg.num_hidden_layers;
    if (n == 0) return error.ShapeMismatch;
    const h: usize = cfg.hidden_size;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var so = Ops{ .s = s };
    defer so.deinit();
    const aq = try so.reshape(t.attn_queries, &.{ @intCast((n - 1) * 3), @intCast(h) });
    const attn_queries = try Ops.share(aq);
    errdefer _ = mlx.mlx_array_free(attn_queries);
    return .{
        .embed = t.embed,
        .embed_norm = t.embed_norm,
        .final_norm = t.final_norm,
        .lm_head = t.lm_head,
        .attn_norm = try optList(allocator, t.attn_norm),
        .q_input_norm = try optList(allocator, t.q_input_norm),
        .k_input_norm = try optList(allocator, t.k_input_norm),
        .v_input_norm = try optList(allocator, t.v_input_norm),
        .mlp_norm = try optList(allocator, t.mlp_norm),
        .kvqr = try optList(allocator, t.kvqr),
        .q_l2_scale = try optList(allocator, t.q_l2_scale),
        .r_l2_scale = try optList(allocator, t.r_l2_scale),
        .rel_proj = try optList(allocator, t.rel_proj),
        .k_sconv_static = try optList(allocator, t.k_sconv_static),
        .k_sconv_proj = try optList(allocator, t.k_sconv_proj),
        .v_sconv_static = try optList(allocator, t.v_sconv_static),
        .v_sconv_proj = try optList(allocator, t.v_sconv_proj),
        .wo = try optList(allocator, t.wo),
        .attn_sconv = try optList(allocator, t.attn_sconv),
        .mlp_sconv = try optList(allocator, t.mlp_sconv),
        .gate_w = try optList(allocator, t.gate_w),
        .gate_bias = try optList(allocator, t.gate_bias),
        .w13 = try nullList(allocator, n),
        .w2 = try nullList(allocator, n),
        .attn_queries = attn_queries,
        .mlp_queries = t.mlp_queries,
        .output_query = t.output_query,
        .loop_queries = if (t.loop_queries.ctx != null) t.loop_queries else null,
        .loop_kv_queries = if (t.loop_kv_queries.ctx != null) t.loop_kv_queries else null,
        .ctrl_down = try ctrlList(allocator, &so, t.ctrl_down, cfg, .down),
        .ctrl_gain = try ctrlList(allocator, &so, t.ctrl_gain, cfg, .gain),
        .ctrl_forget = try ctrlList(allocator, &so, t.ctrl_forget, cfg, .forget),
        .final_norm_pre = if (t.final_norm_pre.ctx != null) t.final_norm_pre else null,
        .attn_norm_pre = try optList(allocator, t.attn_norm_pre),
        .q_input_norm_pre = try optList(allocator, t.q_input_norm_pre),
        .k_input_norm_pre = try optList(allocator, t.k_input_norm_pre),
        .v_input_norm_pre = try optList(allocator, t.v_input_norm_pre),
        .mlp_norm_pre = try optList(allocator, t.mlp_norm_pre),
    };
}

const load_clock = @import("../load_clock.zig");

/// Fases cronometradas del decode cuando `SUSHI_INKLING2_PROFILE=1`: solo medir, no optimizar. Cada
/// frontera evalua su array (sincroniza la GPU) antes del reloj; lo que ninguna fase cobró va al
/// índice `resto`. Se acumula solo en pasos de decode (`ids.len == 1`).
pub const Profile = struct {
    pub const resto: usize = 7;
    on: bool = false,
    active: bool = false,
    start: u64 = 0,
    last: u64 = 0,
    ns: [8]u64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    steps: u64 = 0,
    total_ns: u64 = 0,

    pub fn arm(self: *Profile) void {
        self.active = true;
        self.start = load_clock.now();
        self.last = self.start;
        self.steps += 1;
    }

    /// Cierra la fase `p`: evalua `arr` si se le pasó (frontera de GPU) y acumula desde la última.
    pub fn lap(self: *Profile, p: usize, arr: ?Arr) !void {
        if (!self.on or !self.active) return;
        if (arr) |a| try mlx.check(mlx.mlx_array_eval(a));
        const t = load_clock.now();
        self.ns[p] += t - self.last;
        self.last = t;
    }

    /// Cierra el tramo transcurrido sin abrir fase: va directo a `resto` (lo que ninguna fase cobró).
    pub fn gap(self: *Profile) void {
        if (!self.on or !self.active) return;
        const t = load_clock.now();
        self.ns[resto] += t - self.last;
        self.last = t;
    }

    /// Lo que ninguna fase cobró del paso (desde la última frontera hasta después del argmax).
    pub fn finish(self: *Profile) void {
        if (!self.on or !self.active) return;
        const t = load_clock.now();
        self.ns[resto] += t - self.last;
        self.total_ns += t - self.start;
        self.active = false;
    }
};

pub var profile: Profile = .{};

const model_dir = "/Volumes/Modelos/Inkling-2-Small";
const pack_dir = "/Users/chainmakers/models/Inkling-2-Small-Sushi-STQ-2.0bpw-expertos-v2";
const pack_dir_v2 = "/Users/chainmakers/models/Inkling-2-Small-Sushi-STQ-2.0bpw-expertos-v2";
const eos_token = "<|content_model_end_sampling|>";
const inkling2_mtp_load = @import("inkling2_mtp_load.zig");
const inkling2_drafter = @import("inkling2_drafter.zig");

fn argmaxRows(logits: Arr, out: []u32) !void {
    try mlx.check(mlx.mlx_array_eval(logits));
    const sh = mlx.getShape(logits);
    const vocab: usize = @intCast(sh[1]);
    const data = mlx.mlx_array_data_float32(logits) orelse return error.HostRead;
    for (out, 0..) |*o, r| {
        const row = data[r * vocab .. (r + 1) * vocab];
        var best: usize = 0;
        for (row, 0..) |v, i| {
            if (v > row[best]) best = i;
        }
        o.* = @intCast(best);
    }
}

/// Greedy speculative decode with Inkling-2's bundled MTP drafter (`SUSHI_INKLING2_MTP=1`): the drafter proposes
/// `block - 1` tokens after the committed one, the trunk verifies the block in one step, the longest agreeing prefix
/// plus the trunk's own next token are committed. Rejected rows are undone by `GpuState.rollback`.
fn generateSpec(
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    dir: []const u8,
    cfg: *const inkling2_config.Config,
    rcfg_in: ref_model.Config,
    gw: GpuWeights,
    state: *forward_ops.GpuState,
    experts: *StqExperts,
    tok: anytype,
    ids: []const u32,
    eos: ?u32,
    max_new: u32,
) ![]u8 {
    var rcfg = rcfg_in;
    const tids = [_]u32{ 5, 23, 41, 48 }; // Mini's mtp_config.target_layer_ids
    rcfg.target_layer_ids = &tids;
    var mtp = try inkling2_mtp_load.loadMtp(a, s, dir, cfg);
    defer mtp.deinit(a);
    const local = [_]bool{ true, false, true }; // mtp_config.local_layer_ids [0, 2]
    const hd: u32 = @intCast(mlx.getShape(mtp.layers[0].q_norm)[0]);
    const geo: inkling2_drafter.Geometry = .{
        .hidden = cfg.hidden_size,
        .heads = @as(u32, @intCast(mlx.getShape(mtp.layers[0].q_proj)[0])) / hd,
        .kv_heads = @as(u32, @intCast(mlx.getShape(mtp.layers[0].k_proj)[0])) / hd,
        .head_dim = hd,
        .rank = mtp.rank,
        .vocab = cfg.unpadded_vocab_size,
        .local = &local,
    };
    var drafter = try inkling2_drafter.Drafter.init(s, &mtp, geo, gw.lm_head, gw.embed, gw.embed_norm);
    drafter.lm_head_q = gw.lm_head_q;
    defer drafter.deinit();
    const block: usize = geo.block;

    var out_ids: std.ArrayList(u32) = .empty;
    defer out_ids.deinit(a);
    var ctxc = try inkling2_drafter.ContextCache.init(a, mtp.layers.len);
    defer ctxc.deinit();
    // Prefill with taps.
    var t1: u32 = 0;
    {
        var o = Ops{ .s = s };
        defer o.deinit();
        var taps: Arr = undefined;
        const lg = try forward_ops.stepTaps(&o, a, rcfg, gw, state, ids, .{ .stq = experts }, &taps);
        defer _ = mlx.mlx_array_free(lg);
        const n = mlx.getShape(lg)[0];
        var best: [1]u32 = undefined;
        try argmaxRows(try o.slice(lg, 0, n - 1, n), &best);
        t1 = best[0];
        defer _ = mlx.mlx_array_free(taps);
        try drafter.appendContext(&o, &ctxc, taps, 0);
    }
    try out_ids.append(a, t1);
    var rounds: u64 = 0;
    var accepted_total: u64 = 0;
    const t_start = load_clock.now();
    var draft_ns: u64 = 0;
    var verify_ns: u64 = 0;
    var undo_ns: u64 = 0;
    while (out_ids.items.len < max_new) {
        if (eos) |e| if (t1 == e) break;
        var o = Ops{ .s = s };
        defer o.deinit();
        const td = load_clock.now();
        const dr = try drafter.draftCached(&o, &ctxc, t1);
        try mlx.check(mlx.mlx_array_eval(dr));
        const dd = (mlx.mlx_array_data_int32(dr) orelse return error.HostRead)[0 .. block - 1];
        var blk: [16]u32 = undefined;
        blk[0] = t1;
        for (dd, 0..) |v, i| blk[i + 1] = @intCast(v);
        draft_ns += load_clock.now() - td;

        const tv = load_clock.now();
        state.spec = true;
        var btaps: Arr = undefined;
        const lg = try forward_ops.stepTaps(&o, a, rcfg, gw, state, blk[0..block], .{ .stq = experts }, &btaps);
        defer _ = mlx.mlx_array_free(lg);
        defer _ = mlx.mlx_array_free(btaps);
        var g: [16]u32 = undefined;
        try argmaxRows(lg, g[0..block]);
        verify_ns += load_clock.now() - tv;
        var k: usize = 0;
        while (k < block - 1 and blk[k + 1] == g[k]) k += 1;
        rounds += 1;
        accepted_total += k;
        const keep = k + 1; // rows the trunk keeps: t1 and the k accepted drafts

        const tu = load_clock.now();
        try state.rollback(a, keep);
        undo_ns += load_clock.now() - tu;
        try drafter.appendContext(&o, &ctxc, try o.slice(btaps, 0, 0, @intCast(keep)), ctxc.len);

        for (blk[1 .. k + 1]) |v| try out_ids.append(a, v);
        t1 = g[k];
        try out_ids.append(a, t1);
    }
    const secs = @as(f64, @floatFromInt(load_clock.now() - t_start)) / 1e9;
    const gen: f64 = @floatFromInt(out_ids.items.len - 1);
    std.debug.print("inkling2 mtp: {d} rondas, {d:.2} borradores aceptados/ronda, {d:.1} tokens/s (decode)\n", .{ rounds, @as(f64, @floatFromInt(accepted_total)) / @as(f64, @floatFromInt(@max(rounds, 1))), gen / secs });
    std.debug.print("inkling2 mtp: draft {d:.1} ms, verify {d:.1} ms, undo {d:.1} ms por ronda\n", .{
        @as(f64, @floatFromInt(draft_ns)) / 1e6 / @as(f64, @floatFromInt(@max(rounds, 1))),
        @as(f64, @floatFromInt(verify_ns)) / 1e6 / @as(f64, @floatFromInt(@max(rounds, 1))),
        @as(f64, @floatFromInt(undo_ns)) / 1e6 / @as(f64, @floatFromInt(@max(rounds, 1))),
    });
    return tok.decode(a, out_ids.items);
}

fn zpath(a: std.mem.Allocator, p: []const u8) ![:0]const u8 {
    return std.fmt.allocPrintSentinel(a, "{s}", .{p}, 0);
}

fn dirExists(p: []const u8) bool {
    var buf: [512:0]u8 = undefined;
    if (p.len >= buf.len) return false;
    @memcpy(buf[0..p.len], p);
    buf[p.len] = 0;
    return std.c.access(&buf, std.c.F_OK) == 0;
}

fn readWholeFile(p: []const u8, a: std.mem.Allocator) ![]u8 {
    const path_z = try zpath(a, p);
    defer a.free(path_z);
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(a);
    var buf: [64 * 1024]u8 = undefined;
    while (true) {
        const n = std.c.read(fd, &buf, buf.len);
        if (n < 0) return error.ReadFailed;
        if (n == 0) break;
        try list.appendSlice(a, buf[0..@intCast(n)]);
    }
    return list.toOwnedSlice(a);
}

/// Greedy generate on the REAL Inkling-2-Small: tokenize `prompt` as raw text (no chat template),
/// prefill a fresh `GpuState` with one `step`, then decode one token at a time taking the argmax
/// of the last logits row, until `max_new` tokens or the EOS `<|content_model_end_sampling|>`.
/// Returns only the newly generated text (caller frees). Times prefill and per token on stderr.
pub fn generate(
    allocator: std.mem.Allocator,
    dir: []const u8,
    pack: []const u8,
    prompt: []const u8,
    max_new: u32,
) ![]u8 {
    const a = allocator;
    profile = .{ .on = std.c.getenv("SUSHI_INKLING2_PROFILE") != null };
    const cfg_path = try std.fmt.allocPrint(a, "{s}/config.json", .{dir});
    defer a.free(cfg_path);
    const json = try readWholeFile(cfg_path, a);
    defer a.free(json);
    const cfg = try inkling2_config.parseSlice(a, json);

    const io = std.Io.Threaded.global_single_threaded.io();
    var tok = try tokenizer.loadTokenizer(io, a, dir);
    defer tok.deinit();
    const ids = try tok.encode(a, prompt);
    defer a.free(ids);
    if (ids.len == 0) return error.EmptyPrompt;
    const eos = tok.specialTokenId(eos_token); // null -> solo el tope de `max_new` corta

    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var trunk = try inkling2_load.loadTrunk(a, s, dir, &cfg, null);
    defer trunk.deinit(a);
    const rcfg = try refConfig(cfg, a);
    defer a.free(rcfg.local);
    var gw = try gpuWeightsFromTrunk(a, &trunk, cfg);
    try quantizeTrunk(a, &gw);
    defer gw.deinit(a);
    defer _ = mlx.mlx_array_free(gw.attn_queries);
    var state = try forward_ops.GpuState.initState(a, rcfg);
    defer state.deinit(a);
    const experts = try StqExperts.init(a, pack);
    defer experts.deinit();
    if (std.c.getenv("SUSHI_INKLING2_QKLD") != null) {
        try quantKld(a, s, rcfg, gw, experts, ids);
        return a.dupe(u8, "");
    }
    if (std.c.getenv("SUSHI_INKLING2_MTP") != null)
        return generateSpec(a, s, dir, &cfg, rcfg, gw, &state, experts, &tok, ids, eos, max_new);

    var out_ids: std.ArrayList(u32) = .empty;
    defer out_ids.deinit(a);
    var last: u32 = 0;
    var n: u32 = 0;
    var decode_ns: u64 = 0;
    while (n < max_new) : (n += 1) {
        // `step` devuelve los logits como handle propio del llamador: se liberan tras el argmax.
        var o = Ops{ .s = s };
        defer o.deinit();
        const chunk = if (n == 0) ids else out_ids.items[out_ids.items.len - 1 ..];
        const t0 = load_clock.now();
        const slots0 = Ops.slots_made;
        const logits = try forward_ops.step(&o, a, rcfg, gw, &state, chunk, .{ .stq = experts });
        defer _ = mlx.mlx_array_free(logits);
        if (n == 5) std.debug.print("inkling2 generate: {d} ops MLX en un token de decode\n", .{Ops.slots_made - slots0});
        try mlx.check(mlx.mlx_array_eval(logits));
        const shape = mlx.getShape(logits);
        const vocab: usize = @intCast(shape[1]);
        const t_rows: usize = @intCast(shape[0]);
        const data = (mlx.mlx_array_data_float32(logits) orelse return error.HostRead)[
            (t_rows - 1) * vocab .. t_rows * vocab
        ];
        var best: usize = 0;
        for (data, 0..) |v, i| {
            if (v > data[best]) best = i;
        }
        last = @intCast(best);
        const step_ns = load_clock.now() - t0;
        const ms = step_ns / std.time.ns_per_ms;
        if (n == 0) {
            std.debug.print("inkling2 generate: prefill de {d} ids en {d} ms\n", .{ ids.len, ms });
        } else {
            std.debug.print("inkling2 generate: token {d} en {d} ms\n", .{ n, ms });
            decode_ns += step_ns;
        }
        profile.finish();
        if (eos) |e| {
            if (last == e) break;
        }
        try out_ids.append(a, last);
    }
    // SUSHI_INKLING2_VERIFY_BENCH=1: cost of one step over T rows (a speculative verify), T = 1, 2, 4, 8, 16.
    if (std.c.getenv("SUSHI_INKLING2_VERIFY_BENCH") != null and out_ids.items.len >= 16) {
        for ([_]usize{ 1, 2, 4, 8, 16, 1 }) |t| {
            var best_ns: u64 = std.math.maxInt(u64);
            var rep: usize = 0;
            while (rep < 6) : (rep += 1) {
                var o = Ops{ .s = s };
                defer o.deinit();
                const t0 = load_clock.now();
                const lg = try forward_ops.step(&o, a, rcfg, gw, &state, out_ids.items[0..t], .{ .stq = experts });
                defer _ = mlx.mlx_array_free(lg);
                try mlx.check(mlx.mlx_array_eval(lg));
                best_ns = @min(best_ns, load_clock.now() - t0);
            }
            std.debug.print("inkling2 verify-bench: T={d} mejor {d:.2} ms\n", .{ t, @as(f64, @floatFromInt(best_ns)) / 1e6 });
        }
    }
    if (decode_ns > 0 and out_ids.items.len > 1) {
        const tps: f64 = @as(f64, @floatFromInt(out_ids.items.len - 1)) /
            (@as(f64, @floatFromInt(decode_ns)) / 1e9);
        std.debug.print("inkling2 generate: {d} tokens/s (decode)\n", .{tps});
    }
    if (profile.on and profile.steps > 0) {
        const names = [_][]const u8{
            "1 depth attention + normas",
            "2 proyeccion kvqr + convs",
            "3 atencion",
            "4 route + picks + host",
            "5 Ragged subconjunto (pread+GPU)",
            "6 routed (kernels STQ)",
            "7 salida (output query/lm_head/softcap)",
            "8 resto (wo+convs+mlp depthAttn+argmax)",
        };
        var sum: u64 = 0;
        for (profile.ns) |v| sum += v;
        std.debug.print("inkling2 perfil: decode de {d} tokens\n", .{profile.steps});
        for (names, 0..) |name, p| {
            const ns = profile.ns[p];
            const per = @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(profile.steps));
            const pct = if (sum != 0) 100.0 * @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(sum)) else 0.0;
            std.debug.print("  {s:<42} {d:8.3} ms/token {d:5.1}%\n", .{ name, per / 1e6, pct });
        }
        const tot = @as(f64, @floatFromInt(profile.total_ns)) / @as(f64, @floatFromInt(profile.steps));
        std.debug.print("  {s:<42} {d:8.3} ms/token\n", .{ "total", tot / 1e6 });
    }
    if (profile.on) {
        var hits: u64 = 0;
        var misses: u64 = 0;
        for (&experts.box.caches) |c| {
            if (c) |*cache| {
                hits += cache.hits;
                misses += cache.misses;
            }
        }
        const total = hits + misses;
        const pct = if (total != 0) 100.0 * @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(total)) else 0.0;
        std.debug.print("inkling2 cache LRU: hits={d} misses={d} hit_rate={d:.1}%\n", .{ hits, misses, pct });
    }
    return tok.decode(a, out_ids.items);
}

/// ¿Están los 48 `layer-N.ok` del pack (marcadores de capas emparejadas gate/up)?
fn packComplete(p: []const u8, layers: usize) bool {
    for (0..layers) |l| {
        const path = std.fmt.allocPrint(std.heap.page_allocator, "{s}/layer-{d}.ok", .{ p, l }) catch return false;
        defer std.heap.page_allocator.free(path);
        if (!dirExists(path)) return false;
    }
    return true;
}

// Prefill real del Inkling-2-Small (4 ids fijos, estado vacío) en la GPU con el MoE STQ: carga el
// tronco completo, pide los expertos por capa y exige logits finitos en `[0, unpadded_vocab)` y
// -inf en el resto. Se salta si el modelo o el pack no están en el disco.
// Opt-in: it reads 16 GB of trunk and 137 GB of experts (~4 min). `SUSHI_INKLING2_REAL=1` runs it.
test "inkling2_real: prefill de 4 ids con expertos STQ" {
    if (std.c.getenv("SUSHI_INKLING2_REAL") == null) return error.SkipZigTest;
    if (!dirExists(model_dir) or !dirExists(pack_dir)) return error.SkipZigTest;
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const cfg_path = try std.fmt.allocPrint(a, "{s}/config.json", .{model_dir});
    defer a.free(cfg_path);
    const json = try readWholeFile(cfg_path, a);
    defer a.free(json);
    const cfg = try inkling2_config.parseSlice(a, json);

    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var trunk = try inkling2_load.loadTrunk(a, s, model_dir, &cfg, null);
    defer trunk.deinit(a);
    const rcfg = try refConfig(cfg, a);
    defer a.free(rcfg.local);
    const gw = try gpuWeightsFromTrunk(a, &trunk, cfg);
    defer gw.deinit(a);
    defer _ = mlx.mlx_array_free(gw.attn_queries);
    var o = Ops{ .s = s };
    defer o.deinit();
    const experts = try StqExperts.init(a, pack_dir);
    defer experts.deinit();

    const ids = [_]u32{ 1, 1576, 3743, 2645 };
    const t0 = load_clock.now();
    const logits = try forward_ops.forward(&o, a, rcfg, gw, &ids, .{ .stq = experts });
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_array_eval(logits));
    const ms = (load_clock.now() - t0) / std.time.ns_per_ms;

    const vocab: usize = @intCast(mlx.getShape(logits)[1]);
    const data = (mlx.mlx_array_data_float32(logits) orelse return error.HostRead)[0 .. ids.len * vocab];
    for (data, 0..) |v, i| {
        if (i % vocab < rcfg.unpadded_vocab) {
            try std.testing.expect(std.math.isFinite(v));
        } else {
            try std.testing.expect(std.math.isNegativeInf(v));
        }
    }
    std.debug.print("inkling2_real: prefill de {d} ids en {d} ms\n", .{ ids.len, ms });
}

// Generación greedy real: texto crudo, 8 tokens nuevos. Usa el pack v2 solo si tiene los
// `layer-N.ok` de todas sus capas; si no, el pack viejo (gate/up mal emparejados: texto raro,
// aceptable). Exige únicamente: no falla y genera >=1 token. Opt-in: `SUSHI_INKLING2_REAL=1`.
test "inkling2_real: generacion greedy de 8 tokens" {
    if (std.c.getenv("SUSHI_INKLING2_REAL") == null) return error.SkipZigTest;
    if (!dirExists(model_dir)) return error.SkipZigTest;
    try mlx.requireGpu();
    const a = std.testing.allocator;

    // El pack v2 solo si están sus marcadores `layer-N.ok`.
    var pack: []const u8 = pack_dir;
    var pack_name: []const u8 = "expertos";
    if (dirExists(pack_dir_v2)) {
        const cfg_path = try std.fmt.allocPrint(a, "{s}/config.json", .{model_dir});
        defer a.free(cfg_path);
        const json = try readWholeFile(cfg_path, a);
        defer a.free(json);
        const cfg = try inkling2_config.parseSlice(a, json);
        if (packComplete(pack_dir_v2, cfg.num_hidden_layers)) {
            pack = pack_dir_v2;
            pack_name = "expertos-v2";
        }
    }
    if (!dirExists(pack)) return error.SkipZigTest;

    const t0 = load_clock.now();
    const text = try generate(a, model_dir, pack, "The capital of France is", 8);
    defer a.free(text);
    const ms = (load_clock.now() - t0) / std.time.ns_per_ms;
    try std.testing.expect(text.len > 0);

    std.debug.print(
        \\inkling2_real: generado {d} ms total, pack={s}
        \\inkling2_real: texto: {s}
        \\
    , .{ ms, pack_name, text });
}
