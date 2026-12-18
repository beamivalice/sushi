//! Mistral 5 PAIR1 tuning. Checkpoint wide inputs and the Metal routed sum for block replay.
const std = @import("std");
const types = @import("tune_types.zig");
const m5 = @import("tune_m5_ops.zig");
const tune = @import("tune_ops.zig");
const metal = @import("metal_ctx.zig");
const wire = @import("mlx_host").mistral5_pack;
const optim = @import("tune_optim.zig");
const pack = @import("pack.zig");
const A = std.mem.Allocator;
const Arena = std.heap.ArenaAllocator;
const Bytes = []const u8;
const Buf = types.ParamBuf;
const fmt = std.fmt.allocPrint;
const testing = std.testing;

fn eq(x: Bytes, y: Bytes) bool {
    return std.mem.eql(u8, x, y);
}

fn fl(i: usize) f32 {
    return @floatFromInt(i);
}

fn zeros(a: A, n: usize) ![]f32 {
    const x = try a.alloc(f32, n);
    @memset(x, 0);
    return x;
}

fn roundB(x: f32) f32 {
    return wire.fromBf(wire.bf(x));
}

fn store(dst: []u8, dt: Bytes, i: usize, x: f32) void {
    if (eq(dt, "F32")) {
        std.mem.writeInt(u32, dst[i * 4 ..][0..4], @bitCast(x), .little);
    } else {
        const bits: u16 = if (eq(dt, "BF16")) wire.bf(x) else @bitCast(@as(f16, @floatCast(x)));
        std.mem.writeInt(u16, dst[i * 2 ..][0..2], bits, .little);
    }
}

const Config = struct {
    dim: usize,
    n_layers: usize,
    hidden_dim: usize,
    vocab_size: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    norm_eps: f32,
    hybrid_layer_pattern: Bytes,
    squared_relu_tanh_clamp_scale: f32,
    residual: struct { wide_residual: struct { num_residuals: usize, retention: struct { max_forget: f32 } } },
    gdp: struct { n_qk_heads: usize, n_v_heads: usize, qk_head_dim: usize, v_head_dim: usize, conv_kernel_size: usize, num_householder: usize, decay: ?struct { lower_bound: ?f32 = null } = null },
    dsa: struct { topk: usize, n_heads: usize, head_dim: usize, norm_eps: f32, fp8_indexer: bool, fp8_kv_cache: bool },
    moe: struct { num_experts: usize, num_experts_per_tok: usize, expert_latent_dim: usize, expert_hidden_dim: usize, num_shared_experts: usize, routed_scale: f32, router_bias_space: enum { score, logit } },
    sushi_mistral5_pack: ?struct { expert_format: Bytes, trunk_codec: Bytes, output_codec: Bytes, embedding_codec: Bytes, codebook: Bytes = "pair1", codebook_table: Bytes = "pair1-w16-v1", window: usize = 16, tile_order: Bytes = "pair_major" } = null,
    fn check(c: Config) !void {
        if (c.n_layers != c.hybrid_layer_pattern.len) return error.InvalidHybridPattern;
        for ([_]f32{ c.moe.routed_scale, c.dsa.norm_eps, c.norm_eps }) |value| {
            if (!(value > 0) or !std.math.isFinite(value)) return error.InvalidGeometry;
        }
        if (c.moe.expert_latent_dim > 2048 or
            c.moe.expert_hidden_dim > 7168 or
            c.moe.num_experts_per_tok > 16) return error.InvalidGeometry;
        if (c.gdp.decay) |decay| if (decay.lower_bound) |bound| if (bound > 0 or !std.math.isFinite(bound)) return error.InvalidGeometry;
        if (c.sushi_mistral5_pack) |p| if (!eq(p.expert_format, "pair1") or
            !eq(p.trunk_codec, "fast6_g1") or !eq(p.output_codec, "fast6_g1") or !eq(p.embedding_codec, "fast6_g1") or
            !eq(p.codebook, "pair1") or
            !eq(p.codebook_table, "pair1-w16-v1") or
            p.window != 16 or
            !eq(p.tile_order, "pair_major")) return error.InvalidMistral5Pack;
        if (c.hybrid_layer_pattern.len == 0 or
            c.hybrid_layer_pattern.len > 256 or
            c.n_kv_heads != 1 or
            c.residual.wide_residual.num_residuals != 3 or
            c.gdp.n_qk_heads != c.gdp.n_v_heads or
            c.moe.num_experts_per_tok > c.moe.num_experts or
            c.moe.num_experts > 512 or
            c.squared_relu_tanh_clamp_scale != 16 or
            c.gdp.conv_kernel_size != 4 or c.gdp.qk_head_dim > 128 or c.gdp.num_householder > 3 or
            (c.dsa.fp8_kv_cache and c.head_dim % 128 != 0) or
            !(c.residual.wide_residual.retention.max_forget >= 0 and c.residual.wide_residual.retention.max_forget <= 1)) return error.InvalidGeometry;
        for ([_]usize{
            c.dim,
            c.hidden_dim,
            c.vocab_size,
            c.n_heads,
            c.head_dim,
            c.gdp.n_v_heads,
            c.gdp.qk_head_dim,
            c.gdp.v_head_dim,
            c.gdp.conv_kernel_size,
            c.gdp.num_householder,
            c.dsa.topk,
            c.dsa.n_heads,
            c.dsa.head_dim,
            c.moe.num_experts_per_tok,
            c.moe.expert_latent_dim,
            c.moe.expert_hidden_dim,
            c.moe.num_shared_experts,
        }) |d| if (d == 0 or
            d > 1 << 20) return error.InvalidGeometry;
    }
};

const Tensor = struct {
    name: Bytes,
    dt: Bytes,
    shape: []const usize,
    raw: Bytes,
    fn at(w: Tensor, i: usize) f32 {
        if (eq(w.dt, "F32")) return @bitCast(std.mem.readInt(u32, w.raw[i * 4 ..][0..4], .little));
        const v = std.mem.readInt(u16, w.raw[i * 2 ..][0..2], .little);
        return if (eq(w.dt, "BF16")) wire.fromBf(v) else @as(f16, @bitCast(v));
    }
};

const Weight = struct {
    tensor: Tensor,
    idx: ?usize = null,
    scalar: ?usize = null,
    first: ?usize = null,
    add: bool = false,
    fn count(w: Weight) usize {
        return w.tensor.raw.len / @as(usize, if (eq(w.tensor.dt, "F32")) 4 else 2);
    }
    fn keep(w: Weight, m: *Model, i: usize) f32 {
        return if (w.first) |base| m.keep[base + i / w.tensor.shape[1]] else 1;
    }
    fn value(w: Weight, m: *Model, p: []const Buf, i: usize) f32 {
        const base = w.tensor.at(i);
        const d = if (w.idx) |j| p[j].data[i] else 0;
        const s = if (w.scalar) |j| p[j].data[0] else 1;
        const x = if (w.add) base + d else base * (1 + w.keep(m, i) * ((1 + d) * s - 1));
        if (eq(w.tensor.dt, "BF16")) return roundB(x);
        if (eq(w.tensor.dt, "F16")) return @floatCast(@as(f16, @floatCast(x)));
        return x;
    }
};

const Linear = struct { codes: Tensor, sc: Weight, k: usize, n: usize };
const Conn = struct { read: Weight, write: Weight, ret: Weight, norm: Weight };
const Mlp = struct { up: Linear, down: Linear };
const Pair = struct { codes: Tensor, u: Weight, v: Weight };
const Group = struct { start: usize, count: usize, up: Pair, down: Pair };
const Moe = struct { reader: Weight, pre: Weight, gate: Weight, bias: Weight, down: Linear, up: Linear, norm: Weight, groups: []Group };
const GDP = struct { gate: Linear, decay: Linear, beta: Linear, a: Weight, bias: Weight, norm: Weight, conv: [3]Tensor };
const Indexer = struct { q: Linear, k: Weight, w: Weight, qn: Weight, qb: Weight, kn: Weight, kb: Weight };
const Ffn = struct { conn: Conn, mlp: Mlp, moe: ?Moe };
const Layer = struct { conn: Conn, q: Linear, k: Linear, v: Linear, o: Linear, mixer: union(enum) { gdp: GDP, dsa: Indexer }, ffn: ?Ffn = null };
const Mapping = struct { data: []align(std.heap.page_size_min) const u8, tuned: bool = false };
const Model = struct {
    a: A,
    arena: Arena,
    io: std.Io,
    src: wire.Source,
    mask: types.GroupMask,
    c: Config,
    files: std.AutoHashMapUnmanaged(std.Io.File.Handle, Mapping) = .empty,
    specs: std.ArrayList(types.ParamSpec) = .empty,
    weights: std.ArrayList(Weight) = .empty,
    layers: []Layer = undefined,
    keep: []f32 = undefined,
    embed: Linear = undefined,
    head: Linear = undefined,
    readout: Weight = undefined,
    norm: Weight = undefined,
    sha: [32]u8 = undefined,
    ctx: ?metal.Ctx = null,
    layer: metal.UnifiedArena = undefined,
    scratch: metal.UnifiedArena = undefined,
    ops: tune.Ops = undefined,
    kernels: m5.Ops = undefined,
    fn alloc(m: *Model) A {
        return m.arena.allocator();
    }
    fn layerAllocator(m: *Model, tmp: *Arena) A {
        if (m.ctx == null) return tmp.allocator();
        m.layer.reset();
        return m.layer.allocator();
    }
    fn destroy(m: *Model) void {
        if (m.ctx) |*ctx| {
            m.scratch.deinit();
            m.layer.deinit();
            ctx.deinit();
        }
        var it = m.files.valueIterator();
        while (it.next()) |v| std.posix.munmap(v.data);
        m.src.close();
        m.arena.deinit();
        m.a.destroy(m);
    }
    fn tensor(m: *Model, key: Bytes, dt: Bytes, shape: ?[]const usize) !Tensor {
        const e = m.src.entries.get(key) orelse return error.MissingWeight;
        if (shape) |s| if (!std.mem.eql(usize, s, e.desc.shape)) return error.ShapeMismatch;
        if (!eq(dt, e.desc.dtype) and !(eq(dt, "wide") and (eq(e.desc.dtype, "BF16") or eq(e.desc.dtype, "F32")))) return error.DtypeMismatch;
        const file = m.files.get(e.file.handle).?;
        return .{ .name = key, .dt = e.desc.dtype, .shape = e.desc.shape, .raw = file.data[e.pos..][0..try e.desc.size()] };
    }
    fn spec(m: *Model, l: usize, key: Bytes, group: types.ParamGroup, kind: types.ParamKind, shape: []const usize) !usize {
        var s = types.ParamSpec{
            .unit_idx = @intCast(l),
            .key = key,
            .tensor_name = key,
            .group = group,
            .kind = kind,
            .ndim = @intCast(shape.len),
            .numel = 1,
        };
        @memcpy(s.shape[0..shape.len], shape);
        for (shape) |d| s.numel *= d;
        try m.specs.append(m.alloc(), s);
        return m.specs.items.len - 1;
    }
};

const Reader = struct {
    m: *Model,
    l: usize,
    p: Bytes,
    fn name(r: Reader, s: Bytes) !Bytes {
        return std.mem.concat(r.m.alloc(), u8, &.{ r.p, s });
    }
    fn weight(r: Reader, s: Bytes, dt: Bytes, shape: []const usize, group: ?types.ParamGroup) !Weight {
        return r.bind(s, dt, shape, group, null, null);
    }
    fn bind(r: Reader, s: Bytes, dt: Bytes, shape: []const usize, group: ?types.ParamGroup, first: ?usize, scalar: ?usize) !Weight {
        const m = r.m;
        const t = try m.tensor(try r.name(s), dt, shape);
        var w = Weight{ .tensor = t, .first = first, .scalar = scalar, .add = group == .router or group == .hc };
        if (group) |g| if (m.mask.includes(g)) {
            const kind: types.ParamKind = if (w.add) if (eq(t.dt, "BF16")) .add_bf16_router else .add_f32_router else if (eq(t.dt, "BF16")) .rel_bf16_norm else if (eq(t.dt, "F16")) .rel_f16_scale else .rel_f32;
            w.idx = try m.spec(r.l, t.name, g, kind, shape);
        };
        if (w.idx != null or scalar != null) {
            try m.weights.append(m.alloc(), w);
            m.files.getPtr(m.src.entries.get(t.name).?.file.handle).?.tuned = true;
        }
        return w;
    }
    fn lin(r: Reader, comptime s: Bytes, n: usize, k: usize) !Linear {
        if (k % 128 != 0) return error.InvalidGeometry;
        return .{
            .codes = try r.m.tensor(try r.name(s ++ ".weight"), "I32", &.{ n, m5.Fast6.wordsForK(k) }),
            .sc = try r.weight(s ++ ".scales", "F32", &.{ 1, n }, if (r.p.len == 0) null else .banks),
            .k = k,
            .n = n,
        };
    }
    fn norm(r: Reader, comptime s: Bytes, n: usize) !Weight {
        return r.weight(s ++ ".weight", "BF16", &.{n}, .norms);
    }
    fn hc(r: Reader, s: Bytes, n: usize) !Weight {
        return r.weight(s, "wide", &.{n}, .hc);
    }
    fn conn(r: Reader, comptime s: Bytes) !Conn {
        return .{
            .read = try r.hc(s ++ "_connection.reader.read_logit", 3),
            .write = try r.hc(s ++ "_connection.writer.write_logit", 3),
            .ret = try r.hc(s ++ "_connection.writer.discount.retention_logit", 3),
            .norm = try r.norm(s ++ "_norm", r.m.c.dim),
        };
    }
    fn mlp(r: Reader, comptime s: Bytes, h: usize) !Mlp {
        const d = r.m.c.dim;
        return .{ .up = try r.lin(s ++ ".w1", h, d), .down = try r.lin(s ++ ".w2", d, h) };
    }
    fn pair(r: Reader, comptime s: Bytes, n: usize, k: usize, rate: usize, start: usize, count: usize, scalar: ?usize) !Pair {
        if (std.mem.indexOfScalar(usize, &.{ 24, 28, 32, 36, 40, 44, 48, 56, 64 }, rate) == null) return error.InvalidRate;
        const first = r.l * r.m.c.moe.num_experts + start;
        return .{
            .codes = try r.m.tensor(try r.name(s ++ ".trellis_pm"), "U16", &.{ count, n / 32, k / 16, 2, rate }),
            .u = try r.bind(s ++ ".suh", "F16", &.{ count, k }, .experts, first, null),
            .v = try r.bind(s ++ ".svh", "F16", &.{ count, n }, .experts, first, scalar),
        };
    }
    fn moe(r: Reader) !Moe {
        const m = r.m;
        const c = m.c.moe;
        const d = m.c.dim;
        const e = c.num_experts;
        const z = c.expert_latent_dim;
        const meta = try m.tensor(try r.name("experts.pair1_meta"), "U32", null);
        if (meta.shape.len != 2 or meta.shape[0] > e or (meta.shape[1] != 3 and meta.shape[1] != 4) or z % 128 != 0) return error.InvalidMetadata;
        const groups = try m.alloc().alloc(Group, meta.shape[0]);
        const data = std.mem.bytesAsSlice(u32, meta.raw);
        var start: usize = 0;
        for (groups, 0..) |*g, i| {
            const meta_row = data[i * meta.shape[1] ..][0..meta.shape[1]];
            const count = meta_row[0];
            const h = meta_row[1];
            if (count == 0 or count > e - start or h == 0 or h % 128 != 0 or h > std.mem.alignForward(usize, c.expert_hidden_dim, 128)) return error.InvalidMetadata;
            const gr = Reader{ .m = m, .l = r.l, .p = try fmt(m.alloc(), "{s}experts.g{d}.", .{ r.p, i }) };
            const scalar = if (m.mask.group_scales) try m.spec(r.l, try gr.name("scale"), .group_scales, .abs_f32_group_scale, &.{1}) else null;
            g.* = .{
                .start = start,
                .count = count,
                .up = try gr.pair("w1", h, z, meta_row[2], start, count, scalar),
                .down = try gr.pair("w2", z, h, meta_row[meta_row.len - 1], start, count, scalar),
            };
            start += count;
        }
        if (start != e) return error.InvalidMetadata;
        return .{
            .reader = try r.hc("shortcut_moe_reader.read_logit", 3),
            .pre = try r.norm("shortcut_moe_pre_norm", d),
            .gate = try r.weight("gate.weight", "BF16", &.{ e, d }, .router),
            .bias = try r.weight("router_biases", "F32", &.{e}, .router),
            .down = try r.lin("routed_expert_down_proj", z, d),
            .up = try r.lin("routed_expert_up_proj", d, z),
            .norm = try r.norm("routed_expert_norm", z),
            .groups = groups,
        };
    }
    fn layer(r: Reader, is_gdp: bool) !Layer {
        const c = r.m.c;
        const d = c.dim;
        const g = c.gdp;
        const h = g.n_v_heads;
        const q = if (is_gdp) h * g.qk_head_dim else c.n_heads * c.head_dim;
        const k = if (is_gdp) q * g.num_householder else c.head_dim;
        const v = if (is_gdp) h * g.v_head_dim * g.num_householder else c.head_dim;
        const o = if (is_gdp) h * g.v_head_dim else q;
        var l = Layer{
            .conn = try r.conn("attention"),
            .q = try r.lin("attention.wq", q, d),
            .k = try r.lin("attention.wk", k, d),
            .v = try r.lin("attention.wv", v, d),
            .o = try r.lin("attention.wo", d, o),
            .mixer = undefined,
        };
        if (is_gdp) {
            var conv: [3]Tensor = undefined;
            for ([_]Bytes{
                "attention.q_conv1d.weight",
                "attention.k_conv1d.weight",
                "attention.v_conv1d.weight",
            }, [_]usize{ q, k, v }, &conv) |s, n, *t| t.* = try r.m.tensor(try r.name(s), "BF16", &.{
                n,
                g.conv_kernel_size,
            });
            l.mixer = .{
                .gdp = .{
                    .conv = conv,
                    .gate = try r.lin("attention.wo_gate", o, d),
                    .decay = try r.lin("attention.w_decay", h, d),
                    .beta = try r.lin("attention.w_beta", h * g.num_householder, d),
                    .a = try r.hc("attention.decay.A_log", h),
                    .bias = try r.hc("attention.decay.dt_bias", h),
                    .norm = try r.norm("attention.o_norm", o),
                },
            };
        } else {
            const j = c.dsa;
            const b = "attention.indexer.";
            l.mixer = .{
                .dsa = .{
                    .q = try r.lin(b ++ "wq_b", j.n_heads * j.head_dim, d),
                    .k = try r.weight(b ++ "wk.weight", "BF16", &.{ j.head_dim, d }, null),
                    .w = try r.weight(b ++ "weights_proj.weight", "BF16", &.{ j.n_heads, d }, null),
                    .qn = try r.weight(b ++ "q_input_norm.weight", "BF16", &.{d}, null),
                    .qb = try r.weight(b ++ "q_input_norm.bias", "BF16", &.{d}, null),
                    .kn = try r.weight(b ++ "k_norm.weight", "BF16", &.{j.head_dim}, null),
                    .kb = try r.weight(b ++ "k_norm.bias", "BF16", &.{j.head_dim}, null),
                },
            };
        }
        return l;
    }
};

pub fn open(a: A, io: std.Io, cfg: *const types.TuneConfig) !types.ArchAdapter {
    var dir = try std.Io.Dir.cwd().openDir(io, cfg.pack_dir, .{});
    defer dir.close(io);
    const m = try a.create(Model);
    m.* = .{ .a = a, .io = io, .arena = Arena.init(a), .mask = cfg.groups, .src = .{ .io = io }, .c = undefined };
    errdefer m.destroy();
    const al = m.alloc();
    m.c = try wire.jsonFile(Config, al, io, dir, "params.json");
    const c = m.c;
    try c.check();
    m.src = try wire.Source.open(al, io, dir);
    for (m.src.files.values()) |f| {
        try m.files.ensureUnusedCapacity(al, 1);
        const view = try std.posix.mmap(null, try f.length(io), .{ .READ = true }, .{ .TYPE = .PRIVATE }, f.handle, 0);
        m.files.putAssumeCapacity(f.handle, .{ .data = view });
    }
    if (cfg.trunk_lr == 0) m.mask.banks = false;
    var layers: std.ArrayList(Layer) = .empty;
    const pattern = c.hybrid_layer_pattern;
    var i: usize = 0;
    while (i < pattern.len) {
        const ch = pattern[i];
        if (ch != 'M' and ch != '*') return error.InvalidHybridPattern;
        var r = Reader{ .m = m, .l = layers.items.len, .p = try fmt(al, "layers.{d}.", .{i}) };
        var layer = try r.layer(ch == 'M');
        i += 1;
        if (i < pattern.len and (pattern[i] == '-' or pattern[i] == 'E')) {
            const routed = pattern[i] == 'E';
            // Dense FFNs own a sublayer. Shortcut MoE weights live on the mixer.
            if (!routed) r.p = try fmt(al, "layers.{d}.", .{i});
            layer.ffn = .{
                .conn = try r.conn("ffn"),
                .mlp = if (routed) try r.mlp("shared_experts", c.moe.num_shared_experts * c.moe.expert_hidden_dim) else try r.mlp("ffn.ffn", c.hidden_dim),
                .moe = if (routed) try r.moe() else null,
            };
            i += 1;
        }
        try layers.append(al, layer);
    }
    m.layers = layers.items;
    m.keep = try al.alloc(f32, m.layers.len * c.moe.num_experts);
    @memset(m.keep, 1);
    const r = Reader{ .m = m, .l = m.layers.len, .p = "" };
    m.embed = try r.lin("tok_embeddings", c.vocab_size, c.dim);
    m.head = try r.lin("output", c.vocab_size, c.dim);
    m.norm = try r.norm("norm", c.dim);
    m.readout = try r.hc("wide_residual_readout.read_logit", 3);
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    hash.update(m.head.codes.raw);
    hash.update(m.head.sc.tensor.raw);
    hash.final(&m.sha);
    const cpu = cfg.force_cpu or cfg.mode == .write or cfg.mode == .preflight;
    if (!cpu) {
        m.ctx = try metal.Ctx.init(a);
        m.layer = metal.UnifiedArena.init(&m.ctx.?, 64 << 20);
        m.scratch = metal.UnifiedArena.init(&m.ctx.?, 64 << 20);
    }
    const ctx = if (m.ctx) |*context| context else null;
    m.ops = try tune.Ops.init(a, ctx);
    m.kernels = .{ .allocator = a, .force_cpu = cpu, .ctx = ctx };
    if (!cpu) {
        m.ops.registerArena(&m.layer);
        m.kernels.layer = &m.layer;
        m.kernels.scratch = &m.scratch;
    }
    return .{ .ptr = m, .vtable = &vtable };
}

fn model(ptr: *anyopaque) *Model {
    return @ptrCast(@alignCast(ptr));
}

fn deinit(ptr: *anyopaque) void {
    model(ptr).ops.deinit();
    model(ptr).destroy();
}

fn hiddenDim(ptr: *anyopaque) usize {
    return model(ptr).c.dim;
}

fn numLayers(ptr: *anyopaque) usize {
    return model(ptr).layers.len;
}

fn numExperts(ptr: *anyopaque) usize {
    return model(ptr).c.moe.num_experts;
}

fn numUnits(ptr: *anyopaque) usize {
    return numLayers(ptr) + 1;
}

fn paramSpecs(ptr: *anyopaque) []const types.ParamSpec {
    return model(ptr).specs.items;
}

fn teacherHeadSha256(ptr: *anyopaque) [32]u8 {
    return model(ptr).sha;
}

fn initParams(ptr: *anyopaque, a: A) ![]Buf {
    const specs = paramSpecs(ptr);
    const p = try a.alloc(Buf, specs.len);
    var n: usize = 0;
    errdefer {
        for (p[0..n]) |v| a.free(v.data);
        a.free(p);
    }
    for (p, specs) |*v, s| {
        v.data = try a.alloc(f32, s.numel);
        @memset(v.data, if (s.kind == .abs_f32_group_scale) 1 else 0);
        n += 1;
    }
    return p;
}

fn setCoverageWeights(ptr: *anyopaque, weights: []const f32) !void {
    const m = model(ptr);
    if (weights.len != m.keep.len) return error.ShapeMismatch;
    for (weights) |v| if (!(v >= 0 and v <= 1)) return error.InvalidCoverage;
    @memcpy(m.keep, weights);
}

fn evaluate(m: *Model, p: []const Buf, plan: types.PlanRef, idx: []const usize, chunk: usize, counts: ?[]u64, result: *types.EvalResult) !void {
    var batch = try plan.loadBatch(plan.ptr, m.a, idx);
    defer batch.deinit(m.a);
    const step = try runBatch(m, p, batch.view, chunk, 0, null, counts);
    result.kl_sum += step.mean_kl * @as(f64, @floatFromInt(step.n_tokens));
    result.n_tokens += step.n_tokens;
}

fn coveragePass(ptr: *anyopaque, plan: types.PlanRef, idx: []const usize, limit: usize, chunk: usize) !types.CoverageResult {
    const m = model(ptr);
    const p = try initParams(ptr, m.a);
    defer types.freeParamBufs(m.a, p);
    const counts = try m.a.alloc(u64, m.keep.len);
    errdefer m.a.free(counts);
    @memset(counts, 0);
    var result = types.EvalResult{ .kl_sum = 0, .n_tokens = 0 };
    var i: usize = 0;
    while (i < idx.len) {
        if (idx[i] >= plan.windowCount(plan.ptr)) return error.InvalidWindow;
        const n = plan.windowTokens(plan.ptr, idx[i]);
        if (n == 0) return error.InvalidWindow;
        var end = i + 1;
        while (end < idx.len and end - i < limit / n and idx[end] < plan.windowCount(plan.ptr) and plan.windowTokens(plan.ptr, idx[end]) == n) end += 1;
        try evaluate(m, p, plan, idx[i..end], chunk, counts, &result);
        i = end;
    }
    return .{
        .counts = counts,
        .n_layers = m.layers.len,
        .n_experts = m.c.moe.num_experts,
        .train_kl = result.mean(),
        .tokens_evaluated = result.n_tokens,
    };
}

fn evalLoss(ptr: *anyopaque, p: []const Buf, plan: types.PlanRef, batches: []const []const usize, chunk: usize) !types.EvalResult {
    var result = types.EvalResult{ .kl_sum = 0, .n_tokens = 0 };
    for (batches) |idx| try evaluate(model(ptr), p, plan, idx, chunk, null, &result);
    return result;
}

fn forwardLossAndGrads(ptr: *anyopaque, p: []const Buf, batch: types.BatchView, chunk: usize, target: f32, g: []Buf) !types.GradStepResult {
    return runBatch(model(ptr), p, batch, chunk, target, g, null);
}

fn preflight(ptr: *anyopaque, _: A, plan: types.PlanRef, val: usize) !types.PreflightInfo {
    const m = model(ptr);
    const n = plan.windowCount(plan.ptr);
    if (n <= val) return error.InvalidSplit;
    for (0..n) |i| if (plan.windowTokens(plan.ptr, i) == 0) return error.InvalidWindow;
    var bytes: u64 = 0;
    var it = m.files.valueIterator();
    while (it.next()) |s| if (s.tuned) {
        bytes += s.data.len;
    };
    return .{ .n_layers = m.layers.len, .hidden_dim = m.c.dim, .tuned_tensors_in_pack = m.weights.items.len, .shards_rewritten_bytes = bytes };
}

const vtable = types.ArchVTable{
    .deinit = deinit,
    .hiddenDim = hiddenDim,
    .numLayers = numLayers,
    .numExperts = numExperts,
    .numUnits = numUnits,
    .paramSpecs = paramSpecs,
    .initParams = initParams,
    .setCoverageWeights = setCoverageWeights,
    .coveragePass = coveragePass,
    .evalLoss = evalLoss,
    .forwardLossAndGrads = forwardLossAndGrads,
    .buildStoredPatches = buildStoredPatches,
    .preflight = preflight,
    .teacherHeadSha256 = teacherHeadSha256,
};

fn validate(m: *Model, p: []const Buf) !void {
    if (p.len != m.specs.items.len) return error.ShapeMismatch;
    for (p, m.specs.items) |v, s| if (v.data.len != s.numel) return error.ShapeMismatch;
}
const V = struct {
    x: []f32 = &.{},
    g: []f32 = &.{},
    fn sub(v: V, start: usize, n: usize) V {
        return .{ .x = v.x[start..][0..n], .g = if (v.g.len == 0) &.{} else v.g[start..][0..n] };
    }
    fn row(v: V, i: usize, d: usize) V {
        return v.sub(i * d, d);
    }
    fn make(a: A, n: usize, grad: bool) !V {
        return .{ .x = try zeros(a, n), .g = if (grad) try zeros(a, n) else &.{} };
    }
};

fn axpy(y: []f32, x: []const f32, s: f32) void {
    for (y, x) |*v, u| v.* += u * s;
}

fn dot(x: []const f32, y: []const f32) f32 {
    var sum: f32 = 0;
    for (x, y) |v, u| sum += v * u;
    return sum;
}

fn scale(x: []f32, s: f32) void {
    for (x) |*v| v.* *= s;
}

fn sigmoid(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}

// Each replay owns one short-lived tape.
const Pull = struct { ctx: *anyopaque, run: *const fn (*anyopaque, *Tape) anyerror!void };
const Tape = struct {
    a: A,
    m: *Model,
    p: []const Buf,
    grads: ?[]Buf = null,
    divisor: f64 = 1,
    routed_sum: ?[]f32 = null,
    pulls: std.ArrayList(Pull) = .empty,
    temp_grad: []f32 = &.{},
    fn tempGrad(t: *Tape, n: usize) ![]f32 {
        if (t.m.ctx == null) return t.m.a.alloc(f32, n);
        if (t.temp_grad.len < n) t.temp_grad = try t.a.alloc(f32, n);
        return t.temp_grad[0..n];
    }
    fn record(t: *Tape, op: anytype) !void {
        if (t.grads == null) return;
        const T = @TypeOf(op);
        const ctx = try t.a.create(T);
        ctx.* = op;
        try t.pulls.append(t.a, .{ .ctx = ctx, .run = struct {
            fn run(ptr: *anyopaque, tape: *Tape) !void {
                const data: *T = @ptrCast(@alignCast(ptr));
                try data.back(tape);
            }
        }.run });
    }
    fn reverse(t: *Tape) !void {
        while (t.pulls.pop()) |p| try p.run(p.ctx, t);
    }
};

fn buildStoredPatches(ptr: *anyopaque, a: A, p: []const Buf) ![]types.OwnedPatch {
    const m = model(ptr);
    try validate(m, p);
    for (p) |param| for (param.data) |x| {
        if (!std.math.isFinite(x)) return error.NonFiniteParameter;
    };
    const out = try a.alloc(types.OwnedPatch, m.weights.items.len);
    var done: usize = 0;
    errdefer {
        for (out[0..done]) |*patch| patch.deinit(a);
        a.free(out);
    }
    for (m.weights.items, out) |w, *patch| {
        const t = w.tensor;
        const bytes = try a.alloc(u8, t.raw.len);
        errdefer a.free(bytes);
        for (0..w.count()) |i| {
            const x = w.value(m, p, i);
            if (!std.math.isFinite(x)) return error.NonFiniteParameter;
            if (w.first != null) try tune.Ops.checkFold(&.{t.at(i)}, &.{x});
            store(bytes, t.dt, i, x);
        }
        patch.* = .{
            .tensor_name = try a.dupe(u8, t.name),
            .bytes = bytes,
            .dtype = if (eq(t.dt, "F16")) "F16" else if (eq(t.dt, "BF16")) "BF16" else "F32",
            .ndim = @intCast(t.shape.len),
            .shape = @splat(0),
        };
        @memcpy(patch.shape[0..t.shape.len], t.shape);
        done += 1;
    }
    return out;
}

// Operations with a shared CPU/Metal implementation use the synchronous Ops context.
fn make(t: *Tape, n: usize) !V {
    // Metal producers overwrite their output. The routed sum is the exception.
    if (t.m.ctx != null) return .{ .x = try t.a.alloc(f32, n), .g = if (t.grads != null) try zeros(t.a, n) else &.{} };
    return V.make(t.a, n, t.grads != null);
}

const Leaf = struct {
    w: Weight,
    y: V,
    start: usize,
    fn back(o: Leaf, t: *Tape) !void {
        const w = o.w;
        const g = t.grads.?;
        // Unscale before accumulation because each independent window has its own cotangent history.
        const s = if (w.scalar) |j| t.p[j].data[0] else 1;
        for (o.y.g, o.start..) |dy, i| {
            const z: f32 = @floatCast(@as(f64, if (w.add) dy else dy * w.tensor.at(i) * w.keep(t.m, i)) / t.divisor);
            if (w.idx) |j| g[j].data[i] += z * s;
            if (w.scalar) |j| g[j].data[0] += z * (1 + if (w.idx) |k| t.p[k].data[i] else 0);
        }
    }
};

fn slice(t: *Tape, w: Weight, start: usize, n: usize) !V {
    const y = try make(t, n);
    for (y.x, start..) |*v, i| v.* = w.value(t.m, t.p, i);
    if (w.idx != null or w.scalar != null) try t.record(Leaf{ .w = w, .y = y, .start = start });
    return y;
}

fn read(t: *Tape, w: Weight) !V {
    return slice(t, w, 0, w.count());
}

fn row(x: []f32, i: usize, d: usize) []f32 {
    return x[i * d ..][0..d];
}

fn fast(w: Linear, scales: []const f32) m5.Fast6 {
    return .{ .words = std.mem.bytesAsSlice(i32, w.codes.raw), .scales = scales, .dim = w.k };
}

fn frozen(a: A, w: Linear) !m5.Fast6 {
    const scales = try a.alloc(f32, w.n);
    for (scales, 0..) |*v, i| v.* = w.sc.tensor.at(i);
    return fast(w, scales);
}

fn gather(ops: m5.Ops, w: m5.Fast6, ids: []const u32, y: []f32) !void {
    for (ids) |id| if (id >= w.scales.len) return error.InvalidToken;
    try ops.fast6G1EmbedFwd(w, ids, y, true);
}

const Dense = struct {
    x: V,
    y: V,
    w: m5.Fast6,
    ds: ?[]f32,
    fn back(o: Dense, t: *Tape) !void {
        // Several projections share each normalized input. Ops overwrites dx.
        const dx = try t.tempGrad(o.x.x.len);
        defer if (t.m.ctx == null) t.m.a.free(dx);
        try t.m.kernels.fast6G1LinearBwd(o.w, o.x.x, o.y.g, dx, o.ds);
        axpy(o.x.g, dx, 1);
    }
};

fn linear(t: *Tape, x: V, w: Linear) !V {
    const sc = try read(t, w.sc);
    const y = try make(t, x.x.len / w.k * w.n);
    const op = Dense{ .x = x, .y = y, .w = fast(w, sc.x), .ds = if (w.sc.idx != null) sc.g else null };
    try t.m.kernels.fast6G1LinearFwd(op.w, x.x, y.x);
    try t.m.ops.roundBf16(y.x);
    try t.record(op);
    return y;
}

const Mat = struct {
    x: V,
    y: V,
    w: V,
    fn back(o: Mat, t: *Tape) !void {
        const n = o.x.x.len / t.m.c.dim;
        const d = o.x.x.len / n;
        const h = o.y.x.len / n;
        try t.m.ops.gemmF32(o.y.g, o.w.x, o.x.g, n, d, h, false, false, true);
        try t.m.ops.gemmF32(o.y.g, o.x.x, o.w.g, h, d, n, true, false, true);
    }
};

fn exact(t: *Tape, x: V, w: Weight) !V {
    const weight = try read(t, w);
    const n = x.x.len / w.tensor.shape[1];
    const y = try make(t, n * w.tensor.shape[0]);
    try t.m.ops.gemmF32(x.x, weight.x, y.x, n, w.tensor.shape[0], w.tensor.shape[1], false, true, false);
    try t.record(Mat{ .x = x, .y = y, .w = weight });
    return y;
}

const Norm = struct {
    x: V,
    w: V,
    y: V,
    inv: []f32,
    fn back(o: Norm, t: *Tape) !void {
        try t.m.ops.rmsNormBwdOpt(o.x.x, o.w.x, o.inv, o.y.g, o.x.g, o.w.g, o.inv.len, o.w.x.len, true);
    }
};

fn norm(t: *Tape, x: V, w: Weight) !V {
    const v = try read(t, w);
    const inv = try t.a.alloc(f32, x.x.len / v.x.len);
    const y = try make(t, x.x.len);
    try t.m.ops.rmsNormFwdOpt(x.x, v.x, y.x, inv, inv.len, v.x.len, t.m.c.norm_eps, true);
    try t.record(Norm{ .x = x, .w = v, .y = y, .inv = inv });
    return y;
}

const Mix = struct {
    x: V,
    y: V,
    l: V,
    w: V,
    args: m5.Read,
    fn back(o: Mix, t: *Tape) !void {
        const dx = try t.tempGrad(o.x.x.len);
        defer if (t.m.ctx == null) t.m.a.free(dx);
        try t.m.kernels.wideReadBwd(o.args, o.y.g, dx, o.l.g, o.w.g);
        axpy(o.x.g, dx, 1);
    }
};

fn collapse(t: *Tape, x: V, reader: Weight, rms: Weight) !V {
    const l = try read(t, reader);
    const w = try read(t, rms);
    const y = try make(t, x.x.len / l.x.len);
    const args = m5.Read{ .x = x.x, .logits = l.x, .weight = w.x, .eps = t.m.c.norm_eps };
    try t.m.kernels.wideReadFwd(args, y.x);
    try t.record(Mix{ .args = args, .x = x, .y = y, .l = l, .w = w });
    return y;
}

const Write = struct {
    x: V,
    w: V,
    r: V,
    u: V,
    extra: ?V,
    y: V,
    args: m5.Write,
    fn back(o: Write, t: *Tape) !void {
        const dx = try t.tempGrad(o.x.x.len);
        defer if (t.m.ctx == null) t.m.a.free(dx);
        try t.m.kernels.wideWriteBwd(o.args, o.y.g, dx, o.u.g, o.w.g, o.r.g);
        axpy(o.x.g, dx, 1);
        if (o.extra) |e| @memcpy(e.g, o.u.g);
    }
};

fn write(t: *Tape, x: V, c: Conn, u: V, extra: ?V) !V {
    const w = try read(t, c.write);
    const r = try read(t, c.ret);
    const y = try make(t, x.x.len);
    if (extra) |e| axpy(u.x, e.x, 1);
    const args = m5.Write{ .x = x.x, .y = u.x, .dim = t.m.c.dim, .write = w.x, .retention = r.x, .max_forget = t.m.c.residual.wide_residual.retention.max_forget };
    try t.m.kernels.wideWriteFwd(args, y.x);
    try t.record(Write{ .args = args, .x = x, .y = y, .w = w, .r = r, .u = u, .extra = extra });
    return y;
}

const Act = struct {
    x: V,
    y: V,
    mode: m5.Ops.Cap,
    fn back(o: Act, t: *Tape) !void {
        try t.m.kernels.activation(o.x.x, o.x.g, o.y.g, o.mode);
    }
};

fn activate(t: *Tape, x: V, routed: bool) !V {
    const op = Act{ .x = x, .y = try make(t, x.x.len), .mode = if (routed) .routed else .dense };
    try t.m.kernels.activation(x.x, op.y.x, null, op.mode);
    try t.record(op);
    return op.y;
}

const Conv = struct {
    x: V,
    y: V,
    w: []f32,
    fn back(o: Conv, t: *Tape) !void {
        try t.m.kernels.gdpConvBwd(o.x.x, o.w, o.y.g, o.x.g, try t.a.alloc(f32, o.w.len));
    }
};

fn convolve(t: *Tape, x: V, w: Tensor) !V {
    const weights = try t.a.alloc(f32, w.raw.len / 2);
    for (weights, 0..) |*v, i| v.* = w.at(i);
    const y = try make(t, x.x.len);
    try t.m.kernels.gdpConvFwd(x.x, weights, y.x);
    try t.record(Conv{ .x = x, .y = y, .w = weights });
    return y;
}

const Delta = struct {
    args: m5.Gdp,
    grad: m5.GdpGrad,
    state: []f32,
    gate: m5.NormGate,
    raw: V,
    y: V,
    dg: []f32,
    dw: []f32,
    fn back(o: Delta, t: *Tape) !void {
        try t.m.kernels.gdpNormGateBwd(o.gate, o.y.g, o.raw.g, o.dg, o.dw);
        try t.m.kernels.gdpRecurrenceBwd(o.args, o.state, o.raw.g, o.grad);
    }
};

fn gdp(t: *Tape, x: V, q: V, k: V, v: V, w: GDP) !V {
    const c = t.m.c.gdp;
    const gate = try linear(t, x, w.gate);
    const qc = try convolve(t, q, w.conv[0]);
    const kc = try convolve(t, k, w.conv[1]);
    const vc = try convolve(t, v, w.conv[2]);
    const decay = try linear(t, x, w.decay);
    const beta = try linear(t, x, w.beta);
    const a = try read(t, w.a);
    const bias = try read(t, w.bias);
    const gain = try read(t, w.norm);
    const args = m5.Gdp{ .q = qc.x, .k = kc.x, .v = vc.x, .decay = decay.x, .beta = beta.x, .a_log = a.x, .dt_bias = bias.x, .dk = c.qk_head_dim, .dv = c.v_head_dim, .rank = c.num_householder, .lower_bound = (if (c.decay) |d| d.lower_bound else null) orelse -std.math.inf(f32) };
    const raw = try make(t, gate.x.len);
    const y = try make(t, gate.x.len);
    const state = try t.a.alloc(f32, args.tapeLen());
    try t.m.kernels.gdpRecurrenceFwd(args, raw.x, state);
    const ng = m5.NormGate{ .x = raw.x, .gate = gate.x, .weight = gain.x, .dim = c.v_head_dim, .eps = t.m.c.norm_eps };
    try t.m.kernels.gdpNormGateFwd(ng, y.x);
    try t.m.ops.roundBf16(y.x);
    try t.record(Delta{ .args = args, .state = state, .raw = raw, .y = y, .gate = ng, .dg = gate.g, .dw = gain.g, .grad = .{ .q = qc.g, .k = kc.g, .v = vc.g, .decay = decay.g, .beta = beta.g, .a_log = a.g, .dt_bias = bias.g } });
    return y;
}

const Rank = struct {
    id: usize,
    score: f32,
    fn before(_: void, a: Rank, b: Rank) bool {
        return a.score > b.score or (a.score == b.score and a.id < b.id);
    }
};

fn layerNorm(x: []f32, w: Weight, b: Weight, eps: f32) void {
    const d = w.count();
    for (0..x.len / d) |i| {
        const r = row(x, i, d);
        var mean: f32 = 0;
        for (r) |v| mean += roundB(v);
        for (r) |*v| v.* = roundB(v.*) - mean / fl(d);
        const inv = 1 / @sqrt(dot(r, r) / fl(d) + eps);
        for (r, 0..) |*v, j| v.* = roundB(v.* * inv * w.tensor.at(j) + b.tensor.at(j));
    }
}

fn picks(t: *Tape, x: V, w: Indexer) ![]u32 {
    const c = t.m.c.dsa;
    const len = x.x.len / t.m.c.dim;
    const top = @min(len, c.topk);
    const ids = try t.a.alloc(u32, len * top);
    if (len <= top) {
        for (ids, 0..) |*id, i| id.* = @intCast(i % top);
        return ids;
    }
    var tmp = Arena.init(t.m.a);
    defer tmp.deinit();
    // The hard shortlist has no derivative. Never retain its projection tape.
    var s = Tape{ .a = tmp.allocator(), .m = t.m, .p = t.p };
    const xn = try s.a.dupe(f32, x.x);
    layerNorm(xn, w.qn, w.qb, c.norm_eps);
    const q = try linear(&s, .{ .x = xn }, w.q);
    const k = try exact(&s, x, w.k);
    layerNorm(k.x, w.kn, w.kb, c.norm_eps);
    const weights = try exact(&s, x, w.w);
    try t.m.ops.roundBf16(weights.x);
    try t.m.kernels.dsaIndexerTopKFwd(.{ .q = q.x, .k = k.x, .weights = weights.x, .dim = c.head_dim, .top_k = top, .fp8 = c.fp8_indexer }, ids);
    return ids;
}

const Attention = struct {
    args: m5.Mqa,
    y: V,
    dq: []f32,
    dk: []f32,
    dv: []f32,
    fn back(o: Attention, t: *Tape) !void {
        try t.m.kernels.dsaSparseMqaBwd(o.args, o.y.g, o.dq, o.dk, o.dv);
    }
};

fn attention(t: *Tape, x: V, q: V, k: V, v: V, w: Indexer) !V {
    const c = t.m.c;
    const args = m5.Mqa{ .q = q.x, .k = k.x, .v = v.x, .dim = c.head_dim, .storage = if (c.dsa.fp8_kv_cache) .fp8_kv else .bf16, .indices = try picks(t, x, w), .top_k = @min(x.x.len / c.dim, c.dsa.topk) };
    const y = try make(t, q.x.len);
    try t.m.kernels.dsaSparseMqaFwd(args, y.x);
    try t.record(Attention{ .args = args, .y = y, .dq = q.g, .dk = k.g, .dv = v.g });
    return y;
}

const Expert = struct {
    x: V,
    y: V,
    w: m5.Pair1,
    du: []f32,
    dv: []f32,
    fn back(o: Expert, t: *Tape) !void {
        try t.m.kernels.pair1LinearBwd(o.w, o.x.x, o.y.g, o.x.g, o.dv, o.du);
    }
};

fn half(a: A, x: []const f32) ![]f16 {
    const y = try a.alloc(f16, x.len);
    for (y, x) |*dst, src| dst.* = @floatCast(src);
    return y;
}

fn projection(t: *Tape, w: Pair, id: usize) !m5.Projection {
    const k = w.u.tensor.shape[1];
    const n = w.v.tensor.shape[1];
    const u = try slice(t, w.u, id * k, k);
    const v = try slice(t, w.v, id * n, n);
    const rate = w.codes.shape[4];
    const size = k / 16 * (n / 16) * rate;
    const raw = w.codes.raw[id * size * 2 ..][0 .. size * 2];
    const words = if (@intFromPtr(raw.ptr) % 2 == 0) std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(raw))) else blk: {
        const buf = try t.a.alloc(u16, size);
        @memcpy(std.mem.sliceAsBytes(buf), raw);
        break :blk buf;
    };
    const codes = m5.Pair1{ .trellis_pm = words, .suh = try half(t.a, u.x), .svh = try half(t.a, v.x), .n = @intCast(rate) };
    return .{ .w = codes, .du = u.g, .dv = v.g };
}

fn project(t: *Tape, x: V, w: Pair, id: usize, round: bool) !V {
    const p = try projection(t, w, id);
    const y = try make(t, x.x.len / p.w.suh.len * p.w.svh.len);
    try t.m.kernels.pair1LinearFwd(p.w, x.x, y.x);
    if (round) try t.m.ops.roundBf16(y.x);
    try t.record(Expert{ .x = x, .y = y, .w = p.w, .du = p.du, .dv = p.dv });
    return y;
}

const Route = struct {
    x: V,
    y: V,
    logits: V,
    ids: []usize,
    weights: []f32,
    groups: []Group,
    fn gpu(o: Route, t: *Tape, starts: []const usize, slots: []const usize, dw: []f32, comptime backward: bool) !void {
        const c = t.m.c.moe;
        const d = c.expert_latent_dim;
        const k = c.num_experts_per_tok;
        // This tape contains only the sign leaves. Consume their gradients
        // after all experts finish, before the layer arena is rewound.
        var s = Tape{ .a = t.a, .m = t.m, .p = t.p, .grads = if (backward) t.grads else null, .divisor = t.divisor };
        const jobs = try t.a.alloc(m5.Routed, c.num_experts);
        const input = try t.a.alloc(f32, slots.len * d);
        const out = try t.a.alloc(f32, input.len);
        const dx = if (backward) try t.a.alloc(f32, input.len) else &.{};
        const dy = if (backward) try t.a.alloc(f32, input.len) else &.{};
        for (slots, 0..) |slot, i| {
            @memcpy(row(input, i, d), o.x.row(slot / k, d).x);
            if (backward) for (row(dy, i, d), o.y.row(slot / k, d).g) |*v, g| {
                v.* = g * o.weights[slot];
            };
        }
        var count: usize = 0;
        for (o.groups) |group| for (0..group.count) |j| {
            const id = group.start + j;
            const n = starts[id + 1] - starts[id];
            if (n == 0) continue;
            jobs[count] = .{ .up = try projection(&s, group.up, j), .down = try projection(&s, group.down, j), .count = n };
            count += 1;
        };
        try m5.routedGpu(t.m.kernels, jobs[0..count], input, out, dy, dx);
        for (slots, 0..) |slot, i| {
            const dst = o.y.row(slot / k, d);
            if (backward) {
                dw[slot] = dot(dst.g, row(out, i, d));
                axpy(o.x.row(slot / k, d).g, row(dx, i, d), 1);
            } else axpy(dst.x, row(out, i, d), o.weights[slot]);
        }
        try s.reverse();
    }
    fn apply(o: Route, t: *Tape, comptime backward: bool) !void {
        const c = t.m.c.moe;
        const d = c.expert_latent_dim;
        const k = c.num_experts_per_tok;
        const len = o.x.x.len / d;
        const starts = try t.a.alloc(usize, c.num_experts + 1);
        @memset(starts, 0);
        for (o.ids) |id| starts[id + 1] += 1;
        for (1..starts.len) |i| starts[i] += starts[i - 1];
        const slots = try t.a.alloc(usize, o.ids.len);
        const next = try t.a.dupe(usize, starts);
        for (o.ids, 0..) |id, i| {
            slots[next[id]] = i;
            next[id] += 1;
        }
        const dw = if (backward) try zeros(t.a, o.ids.len) else &.{};
        if (!t.m.kernels.force_cpu) {
            try o.gpu(t, starts, slots, dw, backward);
        } else for (o.groups) |group| for (0..group.count) |j| {
            const id = group.start + j;
            const indices = slots[starts[id]..starts[id + 1]];
            if (indices.len == 0) continue;
            var tmp = Arena.init(t.m.a);
            defer tmp.deinit();
            var s = Tape{ .a = tmp.allocator(), .m = t.m, .p = t.p, .grads = if (backward) t.grads else null, .divisor = t.divisor };
            const input = try make(&s, indices.len * d);
            for (indices, 0..) |slot, i| @memcpy(input.row(i, d).x, o.x.row(slot / k, d).x);
            const up = try project(&s, input, group.up, j, true);
            const out = try project(&s, try activate(&s, up, true), group.down, j, false);
            for (indices, 0..) |slot, i| {
                const dst = o.y.row(slot / k, d);
                const val = out.row(i, d);
                if (backward) {
                    dw[slot] = dot(dst.g, val.x);
                    axpy(val.g, dst.g, o.weights[slot]);
                } else axpy(dst.x, val.x, o.weights[slot]);
            }
            if (backward) {
                try s.reverse();
                for (indices, 0..) |slot, i| axpy(o.x.row(slot / k, d).g, input.row(i, d).g, 1);
            }
        };
        if (backward) for (0..len) |i| {
            const avg = dot(row(dw, i, k), row(o.weights, i, k)) / c.routed_scale;
            for (i * k..i * k + k) |slot| {
                const idx = i * c.num_experts + o.ids[slot];
                o.logits.g[idx] += (dw[slot] - avg) * o.weights[slot] * (1 - sigmoid(o.logits.x[idx]));
            }
        };
    }
    fn back(o: Route, t: *Tape) !void {
        try o.apply(t, true);
    }
};

fn routeExperts(t: *Tape, x: V, w: Moe, counts: ?[]u64) !V {
    const c = t.m.c.moe;
    const logits = try exact(t, x, w.gate);
    const latent = try linear(t, x, w.down);
    const bias = try read(t, w.bias);
    const len = x.x.len / t.m.c.dim;
    const k = c.num_experts_per_tok;
    const ranks = try t.a.alloc(Rank, c.num_experts);
    const op = Route{
        .x = latent,
        .y = try V.make(t.a, latent.x.len, t.grads != null),
        .logits = logits,
        .ids = try t.a.alloc(usize, len * k),
        .weights = try zeros(t.a, len * k),
        .groups = w.groups,
    };
    for (0..len) |i| {
        const scores = logits.row(i, c.num_experts).x;
        // Bias changes only the discrete selection. Mixing uses unbiased sigmoids.
        for (ranks, scores, bias.x, 0..) |*r, v, b, j| {
            if (!std.math.isFinite(v) or !std.math.isFinite(b)) return error.InvalidRouter;
            r.* = .{ .id = j, .score = (if (c.router_bias_space == .score) sigmoid(v) else v) + b };
        }
        if (t.m.kernels.force_cpu) {
            std.sort.pdq(Rank, ranks, {}, Rank.before);
        } else {
            // Keep the same tie order without sorting hundreds of discarded scores.
            std.sort.insertion(Rank, ranks[0..k], {}, Rank.before);
            for (ranks[k..]) |r| {
                if (!Rank.before({}, r, ranks[k - 1])) continue;
                var j = k - 1;
                while (j > 0 and Rank.before({}, r, ranks[j - 1])) : (j -= 1) ranks[j] = ranks[j - 1];
                ranks[j] = r;
            }
        }
        var sum: f32 = 0;
        for (ranks[0..k], 0..) |r, j| {
            op.ids[i * k + j] = r.id;
            op.weights[i * k + j] = sigmoid(scores[r.id]);
            sum += op.weights[i * k + j];
            if (counts) |cnt| cnt[r.id] += 1;
        }
        if (!(sum > 0) or !std.math.isFinite(sum)) return error.InvalidRouter;
        scale(row(op.weights, i, k), c.routed_scale / sum);
    }
    // Reverse already reconstructs every active expert to obtain sign gradients.
    // Save the small latent sum to avoid a third expert pass during replay.
    if (t.grads != null and t.routed_sum != null) {
        @memcpy(op.y.x, t.routed_sum.?);
    } else {
        try op.apply(t, false);
        if (t.routed_sum) |sum| @memcpy(sum, op.y.x);
    }
    try t.record(op);
    try t.m.ops.roundBf16(op.y.x);
    return linear(t, try norm(t, op.y, w.norm), w.up);
}

fn block(t: *Tape, l: Layer, x: V, counts: ?[]u64) !V {
    const a = try collapse(t, x, l.conn.read, l.conn.norm);
    const q = try linear(t, a, l.q);
    const k = try linear(t, a, l.k);
    const v = try linear(t, a, l.v);
    const mixed = switch (l.mixer) {
        .gdp => |g| try gdp(t, a, q, k, v, g),
        .dsa => |w| try attention(t, a, q, k, v, w),
    };
    const mid = try write(t, x, l.conn, try linear(t, mixed, l.o), null);
    const f = l.ffn orelse return mid;
    const b = try collapse(t, mid, f.conn.read, f.conn.norm);
    const up = try linear(t, b, f.mlp.up);
    const shared = try linear(t, try activate(t, up, false), f.mlp.down);
    // The shortcut reads the pre-attention streams, shared experts read mid.
    const extra = if (f.moe) |w| try routeExperts(t, try collapse(t, x, w.reader, w.pre), w, counts) else null;
    return write(t, mid, f.conn, shared, extra);
}

fn headLoss(t: *Tape, x: V, teacher: []const u16, chunk: usize) !f64 {
    const m = t.m;
    const h = try collapse(t, x, m.readout, m.norm);
    const ref = try t.a.alloc(f32, teacher.len);
    try m.ops.bf16Unpack(teacher, ref);
    const loss = try m.kernels.fast6G1ChunkedKlFwdBwd(try frozen(t.a, m.head), h.x, ref, chunk, h.g);
    if (!std.math.isFinite(loss.kl_sum)) return error.NonfiniteTrainingLoss;
    try t.reverse();
    return loss.kl_sum;
}

fn elapsed(io: std.Io, ts: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(ts.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) * 1e-9;
}

fn runBatch(m: *Model, p: []const Buf, batch: types.BatchView, chunk: usize, target: f32, grads: ?[]Buf, counts: ?[]u64) !types.GradStepResult {
    try validate(m, p);
    const d = m.c.dim;
    const n = batch.tokens.len;
    const len = batch.seq_len;
    const e = m.c.moe.num_experts;
    if (n == 0 or chunk == 0 or d != batch.hidden_dim or n != try std.math.mul(usize, len, batch.batch_size) or batch.teacher_top_bf16.len != try std.math.mul(usize, n, d)) return error.ShapeMismatch;
    if (grads) |g| {
        try validate(m, g);
        for (g) |v| @memset(v.data, 0);
    }
    const denom: f64 = @floatFromInt(n);
    var total: f64 = 0;
    var times: types.StageTimes = .{};
    // Windows are independent. Replay each before advancing to the next one.
    for (0..batch.batch_size) |b| {
        var ts = std.Io.Timestamp.now(m.io, .awake);
        var arena = Arena.init(m.a);
        defer arena.deinit();
        const a = arena.allocator();
        const size = len * 3 * d;
        const saved = try a.alloc([]f32, if (grads != null) m.layers.len + 1 else 1);
        for (saved) |*v| v.* = try a.alloc(f32, size);
        const routed = try a.alloc(?[]f32, m.layers.len);
        for (m.layers, routed) |l, *sum| {
            sum.* = if (grads != null and m.ctx != null and l.ffn != null and l.ffn.?.moe != null)
                try a.alloc(f32, len * m.c.moe.expert_latent_dim)
            else
                null;
        }
        var x = saved[0];
        const embeds = try a.alloc(f32, len * d);
        try gather(m.kernels, try frozen(a, m.embed), batch.tokens[b * len ..][0..len], embeds);
        for (0..len) |i| {
            const emb = row(embeds, i, d);
            @memcpy(row(x, i * 3, d), emb);
            @memcpy(row(x, i * 3 + 1, d), emb);
            @memcpy(row(x, i * 3 + 2, d), emb);
        }
        for (m.layers, 0..) |l, i| {
            var tmp = Arena.init(m.a);
            defer tmp.deinit();
            var t = Tape{ .a = m.layerAllocator(&tmp), .m = m, .p = p, .routed_sum = routed[i] };
            const y = try block(&t, l, .{ .x = x }, if (counts) |cnt| cnt[i * e ..][0..e] else null);
            x = if (grads != null) saved[i + 1] else saved[0];
            @memcpy(x, y.x);
        }
        times.forward_s += elapsed(m.io, ts);
        ts = std.Io.Timestamp.now(m.io, .awake);
        const dy: []f32 = if (grads != null) try zeros(a, size) else &.{};
        {
            var tmp = Arena.init(m.a);
            defer tmp.deinit();
            var t = Tape{ .a = m.layerAllocator(&tmp), .m = m, .p = p, .grads = grads, .divisor = denom };
            total += try headLoss(&t, .{ .x = x, .g = dy }, batch.teacher_top_bf16[b * len * d ..][0 .. len * d], chunk);
        }
        times.head_s += elapsed(m.io, ts);
        if (grads == null) continue;
        ts = std.Io.Timestamp.now(m.io, .awake);
        var divisor = denom;
        var i = m.layers.len;
        while (i != 0) {
            i -= 1;
            var tmp = Arena.init(m.a);
            defer tmp.deinit();
            divisor *= m.ops.rescaledCotangent(dy, target);
            var t = Tape{ .a = m.layerAllocator(&tmp), .m = m, .p = p, .grads = grads, .divisor = divisor, .routed_sum = routed[i] };
            const input = V{ .x = saved[i], .g = try zeros(t.a, size) };
            const y = try block(&t, m.layers[i], input, null);
            @memcpy(y.g, dy);
            try t.reverse();
            @memcpy(dy, input.g);
        }
        times.backward_s += elapsed(m.io, ts);
    }

    return .{ .mean_kl = total / @as(f64, @floatFromInt(n)), .n_tokens = n, .stage = times };
}

const Window = struct {
    fn load(ptr: *const anyopaque, a: A, ids: []const usize) !types.OwnedBatch {
        const b: *const types.BatchView = @ptrCast(@alignCast(ptr));
        if (ids.len != 1 or ids[0] != 0) return error.InvalidWindow;
        const tokens = try a.dupe(u32, b.tokens);
        errdefer a.free(tokens);
        const top = try a.dupe(u16, b.teacher_top_bf16);
        var view = b.*;
        view.tokens = tokens;
        view.teacher_top_bf16 = top;
        return .{ .tokens_owned = tokens, .top_owned = top, .view = view };
    }
    fn count(_: *const anyopaque) usize {
        return 1;
    }
    fn length(ptr: *const anyopaque, _: usize) usize {
        const b: *const types.BatchView = @ptrCast(@alignCast(ptr));
        return b.seq_len;
    }
};

const Tiny = struct {
    a: A,
    sb: pack.ShardBuilder,
    rng: std.Random.DefaultPrng = .init(51),
    map: std.json.ArrayHashMap(Bytes) = .{},
    fn add(t: *Tiny, key: Bytes, dt: Bytes, shape: []const usize, value: f32) !void {
        var n: usize = 1;
        for (shape) |d| n *= d;
        const bytes = try t.a.alloc(u8, n * @as(usize, if (eq(dt, "F32") or eq(dt, "I32") or eq(dt, "U32")) 4 else 2));
        if (eq(dt, "U32")) @memcpy(bytes, std.mem.asBytes(&[4]u32{ 3, 128, 36, 28 })) else if (eq(dt, "U16") or eq(dt, "I32")) t.rng.random().bytes(bytes) else for (0..n) |i| {
            const v = if (value == 0) (t.rng.random().float(f32) - 0.5) * 0.25 else value;
            store(bytes, dt, i, v);
        }
        try t.sb.add(key, dt, shape, bytes);
        try t.map.map.put(t.a, key, "tiny.safetensors");
    }
    fn dense(t: *Tiny, key: Bytes, n: usize) !void {
        try t.add(try fmt(t.a, "{s}.weight", .{key}), "I32", &.{ n, 26 }, 0);
        try t.add(try fmt(t.a, "{s}.scales", .{key}), "F32", &.{ 1, n }, 0.003);
    }
    fn write(t: *Tiny, dir: std.Io.Dir) !void {
        const json =
            \\{"sushi_mistral5_pack":{"expert_format":"pair1","trunk_codec":"fast6_g1","output_codec":"fast6_g1","embedding_codec":"fast6_g1"},"dim":128,"n_layers":4,"vocab_size":16,"n_heads":1,"n_kv_heads":1,"head_dim":128,"hidden_dim":128,"norm_eps":0.00001,"hybrid_layer_pattern":"M-*E","squared_relu_tanh_clamp_scale":16,
            \\"residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}},
            \\"gdp":{"n_qk_heads":1,"n_v_heads":1,"qk_head_dim":128,"v_head_dim":128,"conv_kernel_size":4,"num_householder":2},
            \\"dsa":{"n_heads":1,"head_dim":128,"topk":2,"norm_eps":0.000001,"fp8_indexer":true,"fp8_kv_cache":true},
            \\"moe":{"num_experts":3,"num_experts_per_tok":2,"expert_latent_dim":128,"routed_scale":1.5,"expert_hidden_dim":128,"num_shared_experts":1,"router_bias_space":"score"}}
        ;
        try dir.writeFile(testing.io, .{ .sub_path = "params.json", .data = json });
        try t.dense("tok_embeddings", 16);
        try t.dense("output", 16);
        try t.add("norm.weight", "BF16", &.{128}, 1);
        try t.add("wide_residual_readout.read_logit", "F32", &.{3}, 0);
        for ([_]Bytes{ "layers.0.attention", "layers.1.ffn", "layers.2.attention", "layers.2.ffn" }) |p| {
            try t.add(try fmt(t.a, "{s}_norm.weight", .{p}), "BF16", &.{128}, 1);
            for ([_]Bytes{ "reader.read_logit", "writer.write_logit", "writer.discount.retention_logit" }) |s| try t.add(try fmt(t.a, "{s}_connection.{s}", .{ p, s }), "BF16", &.{3}, 0);
        }
        for ([_]Bytes{
            "wq",
            "wk",
            "wv",
            "wo_gate",
            "w_decay",
            "w_beta",
            "wo",
        }, [_]usize{
            128,
            256,
            256,
            128,
            1,
            2,
            128,
        }) |s, n| try t.dense(try fmt(t.a, "layers.0.attention.{s}", .{s}), n);
        for ([_]Bytes{ "q", "k", "v" }, [_]usize{ 128, 256, 256 }) |s, n| try t.add(try fmt(t.a, "layers.0.attention.{s}_conv1d.weight", .{s}), "BF16", &.{ n, 4 }, 0.4);
        for ([_]Bytes{ "A_log", "dt_bias" }) |s| try t.add(try fmt(t.a, "layers.0.attention.decay.{s}", .{s}), "F32", &.{1}, 0);
        for ([_]Bytes{
            "0.attention.o_norm",
            "2.shortcut_moe_pre_norm",
            "2.routed_expert_norm",
            "2.attention.indexer.k_norm",
            "2.attention.indexer.q_input_norm",
        }) |s| try t.add(try fmt(t.a, "layers.{s}.weight", .{s}), "BF16", &.{128}, 1);
        for ([_]Bytes{
            "1.ffn.ffn.w1",
            "1.ffn.ffn.w2",
            "2.attention.wq",
            "2.attention.wk",
            "2.attention.wv",
            "2.attention.wo",
            "2.attention.indexer.wq_b",
            "2.routed_expert_down_proj",
            "2.routed_expert_up_proj",
            "2.shared_experts.w1",
            "2.shared_experts.w2",
        }) |s| try t.dense(try fmt(t.a, "layers.{s}", .{s}), 128);
        for ([_]Bytes{ "k_norm", "q_input_norm" }) |s| try t.add(try fmt(t.a, "layers.2.attention.indexer.{s}.bias", .{s}), "BF16", &.{128}, 0);
        try t.add("layers.2.attention.indexer.wk.weight", "BF16", &.{ 128, 128 }, 0);
        try t.add("layers.2.attention.indexer.weights_proj.weight", "BF16", &.{ 1, 128 }, 0);
        try t.add("layers.2.shortcut_moe_reader.read_logit", "F32", &.{3}, 0);
        try t.add("layers.2.gate.weight", "BF16", &.{ 3, 128 }, 0);
        try t.add("layers.2.router_biases", "F32", &.{3}, 0);
        try t.add("layers.2.experts.pair1_meta", "U32", &.{ 1, 4 }, 0);
        for ([_]usize{ 36, 28 }, 1..) |rate, j| {
            try t.add(try fmt(t.a, "layers.2.experts.g0.w{d}.trellis_pm", .{j}), "U16", &.{ 3, 4, 8, 2, rate }, 0);
            for ([_]Bytes{ "suh", "svh" }, [_]f32{ 1, 0.1 }) |s, v| try t.add(try fmt(t.a, "layers.2.experts.g0.w{d}.{s}", .{ j, s }), "F16", &.{ 3, 128 }, v);
        }
        try t.sb.flush(testing.io, dir, "tiny.safetensors", &.{});
        try dir.writeFile(testing.io, .{ .sub_path = "consolidated.safetensors.index.json", .data = try std.json.Stringify.valueAlloc(t.a, .{ .weight_map = t.map }, .{}) });
    }
};

test "tune_gpu: M5 checkpointed PAIR1 gradient parity" {
    try metal.requireGpu();
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    {
        var arena = Arena.init(a);
        defer arena.deinit();
        var t = Tiny{ .a = arena.allocator(), .sb = pack.ShardBuilder.init(arena.allocator()) };
        try t.write(td.dir);
    }
    var path: [1024]u8 = undefined;
    const cfg = types.TuneConfig{
        .pack_dir = path[0..try td.dir.realPath(testing.io, &path)],
        .force_cpu = true,
        .groups = try types.GroupMask.parse("ebnhgr"),
        .head_chunk = 2,
        .min_expert_tokens = 1,
        .norm_lr = 0.005,
        .trunk_lr = 0.001,
    };
    const batch = types.BatchView{
        .tokens = &.{ 1, 3, 7 },
        .teacher_top_bf16 = &@as([384]u16, @splat(0x3e80)),
        .batch_size = 1,
        .seq_len = 3,
        .hidden_dim = 128,
    };
    const ref = try open(a, testing.io, &cfg);
    defer ref.deinit();
    var gpu_cfg = cfg;
    gpu_cfg.force_cpu = false;
    const gpu = try open(a, testing.io, &gpu_cfg);
    defer gpu.deinit();
    const p = try ref.initParams(a);
    defer types.freeParamBufs(a, p);
    const expected = try ref.initParams(a);
    defer types.freeParamBufs(a, expected);
    const actual = try gpu.initParams(a);
    defer types.freeParamBufs(a, actual);
    const cpu_loss = try ref.forwardLossAndGrads(p, batch, 2, 64, expected);
    const gpu_loss = try gpu.forwardLossAndGrads(p, batch, 2, 64, actual);
    try testing.expectApproxEqRel(cpu_loss.mean_kl, gpu_loss.mean_kl, 1e-3);
    for (expected, actual, 0..) |x, y, i| {
        var delta: f64 = 0;
        var norm2: f64 = 0;
        for (x.data, y.data) |u, v| {
            const diff = @as(f64, u) - v;
            delta += diff * diff;
            norm2 += @as(f64, u) * u;
        }
        if (!(delta <= 1e-6 * norm2)) {
            std.debug.print("M5 parameter {d} relative L2 {d}\n", .{ i, @sqrt(delta / norm2) });
            return error.GradientMismatch;
        }
    }
}

test "tune_host: M5 GDP dense and sparse PAIR1 checkpointed KL" {
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    {
        var arena = Arena.init(a);
        defer arena.deinit();
        var t = Tiny{ .a = arena.allocator(), .sb = pack.ShardBuilder.init(arena.allocator()) };
        try t.write(td.dir);
    }
    var path: [1024]u8 = undefined;
    const cfg = types.TuneConfig{
        .pack_dir = path[0..try td.dir.realPath(testing.io, &path)],
        .force_cpu = true,
        .groups = try types.GroupMask.parse("ebnhgr"),
        .head_chunk = 2,
        .min_expert_tokens = 1,
        .norm_lr = 0.005,
        .trunk_lr = 0.001,
    };
    {
        var only = cfg;
        only.groups = try types.GroupMask.parse("gb");
        only.trunk_lr = 0;
        const group = try open(a, testing.io, &only);
        defer group.deinit();
        try testing.expectEqual(1, group.paramSpecs().len);
        try testing.expectEqual(types.ParamGroup.group_scales, group.paramSpecs()[0].group);
        const params = try group.initParams(a);
        defer types.freeParamBufs(a, params);
        try testing.expectEqual(1, params[0].data[0]);
        params[0].data[0] = 1.5;
        const weights = try optim.coverageWeights(a, &.{ 0, 0, 0, 0, 2, 6 }, 1, 2);
        defer a.free(weights);
        try group.setCoverageWeights(weights);
        const folded = try group.buildStoredPatches(a, params);
        defer types.freeOwnedPatches(a, folded);
        try testing.expectEqual(2, folded.len);
        for (folded) |patch| {
            try testing.expect(std.mem.endsWith(u8, patch.tensor_name, ".svh"));
            const values = std.mem.bytesAsSlice(f16, patch.bytes);
            try testing.expectEqual(@as(f16, 0.1), values[0]);
            try testing.expectEqual(@as(f16, @floatCast(@as(f32, @as(f16, 0.1)) * 1.25)), values[128]);
        }
    }
    const ad = for (@import("tune_trainer.zig").arch_registry) |entry| {
        if (entry.arch == .mistral5) break try entry.open(a, testing.io, &cfg);
    } else return error.MissingAdapter;
    defer ad.deinit();
    try testing.expectEqual(2, ad.numLayers());
    const p = try ad.initParams(a);
    defer types.freeParamBufs(a, p);
    const g = try ad.initParams(a);
    defer types.freeParamBufs(a, g);
    const batch = types.BatchView{
        .tokens = &.{ 1, 3, 7 },
        .teacher_top_bf16 = &@as([384]u16, @splat(0x3e80)),
        .batch_size = 1,
        .seq_len = 3,
        .hidden_dim = 128,
    };
    const plan = types.PlanRef{ .ptr = &batch, .loadBatch = Window.load, .windowCount = Window.count, .windowTokens = Window.length };
    var cov = try ad.coveragePass(plan, &.{0}, 3, 1);
    defer cov.deinit(a);
    try testing.expectEqualSlices(u64, &.{ 0, 0, 0 }, cov.counts[0..3]);
    try testing.expectEqual(6, cov.counts[3] + cov.counts[4] + cov.counts[5]);
    try testing.expectError(error.InvalidCoverage, ad.setCoverageWeights(&.{ 0, 0, 0, 1, std.math.nan(f32), 1 }));
    const keep = try optim.coverageWeights(a, cov.counts, cfg.min_expert_tokens, cfg.soft_coverage_tau);
    defer a.free(keep);
    try ad.setCoverageWeights(keep);
    var opt = try optim.Optimizer.init(a, ad.paramSpecs(), 0);
    defer opt.deinit();
    var checked = false;
    var prev = std.math.inf(f64);
    for (0..2) |step| {
        const loss = (try ad.forwardLossAndGrads(p, batch, 2, 64, g)).mean_kl;
        try testing.expect(loss > 0 and loss < prev);
        if (step == 0) try testing.expectApproxEqAbs(cov.train_kl, loss, 1e-6);
        prev = loss;
        var seen: [6]bool = @splat(false);
        for (g, ad.paramSpecs(), 0..) |grad, s, i| {
            var best: usize = 0;
            for (grad.data, 0..) |v, j| {
                try testing.expect(std.math.isFinite(v));
                if (@abs(v) > @abs(grad.data[best])) best = j;
            }
            if (grad.data[best] != 0) seen[@backingInt(s.group)] = true;
            if (step == 0 and eq(s.key, "norm.weight")) {
                checked = true;
                const v = &p[i].data[best];
                v.* = 0.125;
                const hi = (try runBatch(model(ad.ptr), p, batch, 2, 0, null, null)).mean_kl;
                v.* = -0.125;
                const lo = (try runBatch(model(ad.ptr), p, batch, 2, 0, null, null)).mean_kl;
                v.* = 0;
                try testing.expectApproxEqRel(@as(f64, grad.data[best]), (hi - lo) / 0.25, 0.04);
            }
        }
        for (seen) |ok| try testing.expect(ok);
        try testing.expect(opt.applyStep(p, g, &cfg, 1).applied);
    }
    try testing.expect(checked);
    const final = try ad.evalLoss(p, plan, &.{&.{0}}, cfg.head_chunk);
    try testing.expect(final.mean() < prev);
    try testing.expectEqual(3, final.n_tokens);
    var pair = batch;
    pair.batch_size = 2;
    pair.tokens = &.{ 1, 3, 7, 1, 3, 7 };
    pair.teacher_top_bf16 = &@as([768]u16, @splat(0x3e80));
    const scaled = try ad.initParams(a);
    defer types.freeParamBufs(a, scaled);
    _ = try ad.forwardLossAndGrads(p, batch, 3, 64, scaled);
    const doubled = try ad.forwardLossAndGrads(p, pair, 3, 0, g);
    for (g, scaled) |twice, once| {
        for (twice.data, once.data) |v, expected| try testing.expectApproxEqAbs(expected, v, 1e-6 * @max(1, @abs(expected)));
    }
    try testing.expectApproxEqAbs(final.mean(), doubled.mean_kl, 1e-6);
    var scalar: ?usize = null;
    for (ad.paramSpecs(), 0..) |spec, i| {
        if (spec.group == .group_scales) {
            scalar = i;
            p[i].data[0] = 1.25;
        }
        if (spec.group == .experts) @memset(p[i].data, 0.125);
    }
    try ad.setCoverageWeights(&.{ 0, 0, 0, 0, 1, 1 });
    const patches = try ad.buildStoredPatches(a, p);
    defer types.freeOwnedPatches(a, patches);
    var folded: usize = 0;
    for (patches) |patch| {
        try testing.expect(!std.mem.endsWith(u8, patch.tensor_name, ".trellis_pm"));
        const entry = model(ad.ptr).src.entries.get(patch.tensor_name).?;
        try testing.expect(!eq(entry.desc.dtype, "I32"));
        try testing.expectEqual(try entry.desc.size(), patch.bytes.len);
        if (std.mem.endsWith(u8, patch.tensor_name, ".svh")) {
            const values = std.mem.bytesAsSlice(f16, patch.bytes);
            try testing.expectEqual(@as(f16, 0.1), values[0]);
            try testing.expectEqual(@as(f16, @floatCast(@as(f32, @as(f16, 0.1)) * 1.25 * 1.125)), values[128]);
            folded += 1;
        }
    }
    try testing.expectEqual(2, folded);
    p[scalar.?].data[0] = std.math.nan(f32);
    try testing.expectError(error.NonFiniteParameter, ad.buildStoredPatches(a, p));
    p[scalar.?].data[0] = -1;
    try testing.expectError(error.FoldSignOrZeroCorrupt, ad.buildStoredPatches(a, p));
}

test "tune_host: M5 FAST6 gather reverses the global signed rotation" {
    var rng = std.Random.DefaultPrng.init(16);
    var x: [256]f32 = undefined;
    for (&x) |*v| v.* = rng.random().floatNorm(f32);
    var codes: [m5.Fast6.wordsForK(256)]u32 = undefined;
    var scratch: [2][128]f32 = undefined;
    const sc = try wire.encodeFast6G1(&x, &codes, &scratch);
    const w = Linear{
        .n = 1,
        .k = 256,
        .codes = .{ .name = "w", .dt = "I32", .raw = std.mem.asBytes(&codes), .shape = &.{ 1, codes.len } },
        .sc = .{ .tensor = .{ .name = "s", .dt = "F32", .raw = std.mem.asBytes(&sc), .shape = &.{ 1, 1 } } },
    };
    var y: [256]f32 = undefined;
    const ops = m5.Ops{ .allocator = testing.allocator, .force_cpu = true };
    const weights = fast(w, &.{sc});
    try gather(ops, weights, &.{0}, &y);
    axpy(&y, &x, -1);
    try testing.expect(dot(&y, &y) < 0.001 * dot(&x, &x));
    try testing.expectError(error.InvalidToken, gather(ops, weights, &.{1}, &y));
}

test "tune_host: M5 Nano and Flash checkpoint geometry" {
    const fixtures = @import("mlx_host").mistral5_fixtures;
    for ([_]Bytes{ fixtures.config, fixtures.flash_config }, [_]usize{ 40, 52 }, [_]usize{ 768, 1536 }) |json, blocks, latent| {
        const parsed = try std.json.parseFromSlice(Config, testing.allocator, json, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        var c = parsed.value;
        try c.check();
        const pattern = c.hybrid_layer_pattern;
        try testing.expectEqual(blocks, std.mem.countScalar(u8, pattern, 'M') + std.mem.countScalar(u8, pattern, '*'));
        try testing.expectEqual(latent, c.moe.expert_latent_dim);
        c.n_layers = blocks;
        try testing.expectError(error.InvalidHybridPattern, c.check());
    }
}
