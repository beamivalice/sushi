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

    /// El estado mutable de la carga: una capa en RAM cada vez.
    pub const Box = struct {
        cur: ?exl3.Ragged = null,
        cur_layer: u32 = std.math.maxInt(u32),
        /// Los expertos del subconjunto en cache (orden del `Ragged` actual), o `null` si `cur` es la
        /// capa entera.
        cur_experts: ?[]const u32 = null,
    };

    pub fn init(gpa: std.mem.Allocator, pack: []const u8) !*StqExperts {
        const self = try gpa.create(StqExperts);
        errdefer gpa.destroy(self);
        const box = try gpa.create(Box);
        errdefer gpa.destroy(box);
        box.* = .{};
        self.* = .{ .gpa = gpa, .pack_dir = pack, .box = box };
        return self;
    }

    pub fn deinit(self: *StqExperts) void {
        if (self.box.cur) |*rb| rb.deinit();
        if (self.box.cur_experts) |e| self.gpa.free(e);
        self.gpa.destroy(self.box);
        self.gpa.destroy(self);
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
        .gate_softcap = c.mlp_gate_softcap,
        .up_softcap = c.mlp_up_softcap,
        .route_scale = c.route_scale,
        .log_scaling_n_floor = c.log_scaling_n_floor,
        .log_scaling_alpha = c.log_scaling_alpha,
        .normalize_values = true, // el switch `attn_res_normalize_values` lo fija el parse
    };
}

fn optList(a: std.mem.Allocator, src: []const Arr) ![]?Arr {
    const out = try a.alloc(?Arr, src.len);
    for (src, out) |x, *dst| dst.* = if (x.ctx != null) x else null;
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
    };
}

const load_clock = @import("../load_clock.zig");

const model_dir = "/Volumes/Modelos/Inkling-2-Small";
const pack_dir = "/Volumes/Modelos/Inkling-2-Small-Sushi-STQ-2.0bpw-expertos";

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
