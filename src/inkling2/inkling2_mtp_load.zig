//! Inkling-2 MTP head weight loader: reads the 84 BF16 tensors of `<model_dir>/mtp.safetensors`
//! (DFlash-2 + Markov drafter of Inkling-2-Small) into MLX arrays, with the same clean pattern as
//! `inkling2_load.zig`: `safetensors.readHeaderFd` + `safetensors.makeArrayFilled` + strict
//! name/dtype/shape validation. Nothing else is loaded, and no tensor is invented.
//!
//! Checkpoint tensor -> MtpArrays field:
//!   fuse_weight                             -> fuse_weight              BF16 [mtp_layers + 1, n_blocks]
//!   mask_embed                              -> mask_embed               BF16 [hidden]
//!   norm.weight                             -> norm                     BF16 [hidden]
//!   markov_head.dflare_norm.weight          -> markov_dflare_norm       BF16 [hidden]
//!   markov_head.hidden_out.bias             -> markov_hidden_out_bias   BF16 [hidden]
//!   markov_head.hidden_out.weight           -> markov_hidden_out_weight BF16 [hidden, rank]
//!   markov_head.markov_w1.weight            -> markov_w1                BF16 [vocab, rank]
//!   markov_head.rnn_proj.bias               -> markov_rnn_proj_bias     BF16 [3 * rank]
//!   markov_head.rnn_proj.weight             -> markov_rnn_proj_weight   BF16 [3 * rank, 2 * hidden + 2 * rank]
//!   layers.{L}.dflare_norm.weight           -> layers[L].dflare_norm            BF16 [hidden]
//!   layers.{L}.input_layernorm.weight       -> layers[L].input_layernorm       BF16 [hidden]
//!   layers.{L}.post_attention_layernorm.weight -> layers[L].post_attention_layernorm BF16 [hidden]
//!   layers.{L}.mlp.gate_proj.weight         -> layers[L].gate_proj     BF16 [inter, hidden]
//!   layers.{L}.mlp.up_proj.weight           -> layers[L].up_proj       BF16 [inter, hidden]
//!   layers.{L}.mlp.down_proj.weight         -> layers[L].down_proj     BF16 [hidden, inter]
//!   layers.{L}.self_attn.q_proj.weight      -> layers[L].q_proj        BF16 [heads * head_dim, hidden]
//!   layers.{L}.self_attn.k_proj.weight      -> layers[L].k_proj        BF16 [kv * head_dim, hidden]
//!   layers.{L}.self_attn.v_proj.weight      -> layers[L].v_proj        BF16 [kv * head_dim, hidden]
//!   layers.{L}.self_attn.k_proj_ctx.weight  -> layers[L].k_proj_ctx    BF16 [kv * head_dim, hidden]
//!   layers.{L}.self_attn.v_proj_ctx.weight  -> layers[L].v_proj_ctx    BF16 [kv * head_dim, hidden]
//!   layers.{L}.self_attn.o_proj.weight      -> layers[L].o_proj        BF16 [hidden, heads * head_dim]
//!   layers.{L}.self_attn.q_norm.weight      -> layers[L].q_norm        BF16 [head_dim]
//!   layers.{L}.self_attn.k_norm.weight      -> layers[L].k_norm        BF16 [head_dim]
//!   layers.{L}.self_attn.k_norm_ctx.weight  -> layers[L].k_norm_ctx    BF16 [head_dim]
//!
//! `rank` is read from `markov_head.hidden_out.weight` dim 1 and demanded consistently on
//! `markov_w1` and `rnn_proj`; `inter` is read from `layers.0.mlp.gate_proj.weight` dim 0 and
//! demanded consistently on every layer and on `up_proj` / `down_proj`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const safetensors = @import("../safetensors.zig");
const inkling2_config = @import("inkling2_config.zig");

const Arr = mlx.mlx_array;
pub const Error = error{
    MtpMissingTensor,
    MtpUnexpectedTensor,
    MtpShapeMismatch,
    MtpDtypeMismatch,
    MtpDisabled,
};

pub const MtpLayer = struct {
    dflare_norm: Arr = .{},
    input_layernorm: Arr = .{},
    post_attention_layernorm: Arr = .{},
    gate_proj: Arr = .{},
    up_proj: Arr = .{},
    down_proj: Arr = .{},
    q_proj: Arr = .{},
    k_proj: Arr = .{},
    v_proj: Arr = .{},
    k_proj_ctx: Arr = .{},
    v_proj_ctx: Arr = .{},
    o_proj: Arr = .{},
    q_norm: Arr = .{},
    k_norm: Arr = .{},
    k_norm_ctx: Arr = .{},
};

pub const MtpArrays = struct {
    fuse_weight: Arr = .{},
    mask_embed: Arr = .{},
    norm: Arr = .{},
    markov_dflare_norm: Arr = .{},
    markov_hidden_out_bias: Arr = .{},
    markov_hidden_out_weight: Arr = .{},
    markov_w1: Arr = .{},
    markov_rnn_proj_bias: Arr = .{},
    markov_rnn_proj_weight: Arr = .{},
    layers: []MtpLayer = &.{},
    rank: u32 = 0,
    intermediate: u32 = 0,
    total_bytes: u64 = 0,

    pub fn deinit(self: *MtpArrays, gpa: std.mem.Allocator) void {
        for ([_]Arr{
            self.fuse_weight,            self.mask_embed,
            self.norm,                   self.markov_dflare_norm,
            self.markov_hidden_out_bias, self.markov_hidden_out_weight,
            self.markov_w1,              self.markov_rnn_proj_bias,
            self.markov_rnn_proj_weight,
        }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (self.layers) |*l| {
            for ([_]Arr{
                l.dflare_norm, l.input_layernorm, l.post_attention_layernorm,
                l.gate_proj,   l.up_proj,         l.down_proj,
                l.q_proj,      l.k_proj,          l.v_proj,
                l.k_proj_ctx,  l.v_proj_ctx,      l.o_proj,
                l.q_norm,      l.k_norm,          l.k_norm_ctx,
            }) |a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a);
            };
        }
        if (self.layers.len > 0) gpa.free(self.layers);
        self.* = .{};
    }
};

/// Geometry derived from `Config` plus the two dims read from the file itself (`rank`, `inter`).
const Dims = struct {
    h: c_int,
    v: c_int,
    qkv: c_int,
    kvd: c_int,
    hd: c_int,
    fuse_rows: c_int,
    fuse_cols: c_int,
};

const Kind = enum {
    fuse,
    mask_embed,
    norm,
    markov_dflare_norm,
    markov_hidden_out_bias,
    markov_hidden_out_weight,
    markov_w1,
    markov_rnn_proj_bias,
    markov_rnn_proj_weight,
    dflare_norm,
    input_layernorm,
    post_attention_layernorm,
    gate_proj,
    up_proj,
    down_proj,
    q_proj,
    k_proj,
    v_proj,
    k_proj_ctx,
    v_proj_ctx,
    o_proj,
    q_norm,
    k_norm,
    k_norm_ctx,
};

const Spec = struct {
    name: []const u8,
    kind: Kind,
    layer: u32,
};

const top_table = [_]struct { []const u8, Kind }{
    .{ "fuse_weight", .fuse },
    .{ "mask_embed", .mask_embed },
    .{ "norm.weight", .norm },
    .{ "markov_head.dflare_norm.weight", .markov_dflare_norm },
    .{ "markov_head.hidden_out.bias", .markov_hidden_out_bias },
    .{ "markov_head.hidden_out.weight", .markov_hidden_out_weight },
    .{ "markov_head.markov_w1.weight", .markov_w1 },
    .{ "markov_head.rnn_proj.bias", .markov_rnn_proj_bias },
    .{ "markov_head.rnn_proj.weight", .markov_rnn_proj_weight },
};

const layer_table = [_]struct { []const u8, Kind }{
    .{ "dflare_norm.weight", .dflare_norm },
    .{ "input_layernorm.weight", .input_layernorm },
    .{ "post_attention_layernorm.weight", .post_attention_layernorm },
    .{ "mlp.gate_proj.weight", .gate_proj },
    .{ "mlp.up_proj.weight", .up_proj },
    .{ "mlp.down_proj.weight", .down_proj },
    .{ "self_attn.q_proj.weight", .q_proj },
    .{ "self_attn.k_proj.weight", .k_proj },
    .{ "self_attn.v_proj.weight", .v_proj },
    .{ "self_attn.k_proj_ctx.weight", .k_proj_ctx },
    .{ "self_attn.v_proj_ctx.weight", .v_proj_ctx },
    .{ "self_attn.o_proj.weight", .o_proj },
    .{ "self_attn.q_norm.weight", .q_norm },
    .{ "self_attn.k_norm.weight", .k_norm },
    .{ "self_attn.k_norm_ctx.weight", .k_norm_ctx },
};

fn buildSpecs(aa: std.mem.Allocator, mtp_layers: u32) ![]Spec {
    var out: std.ArrayList(Spec) = .empty;
    for (top_table) |t| try out.append(aa, .{ .name = t[0], .kind = t[1], .layer = 0 });
    for (0..mtp_layers) |l| {
        for (layer_table) |t| {
            const name = try std.fmt.allocPrint(aa, "layers.{d}.{s}", .{ l, t[0] });
            try out.append(aa, .{ .name = name, .kind = t[1], .layer = @intCast(l) });
        }
    }
    return out.items;
}

/// The shape tensor `kind` must have; returns its rank. `r` and `i` come from the file.
fn wantShape(kind: Kind, d: Dims, r: c_int, i: c_int, out: *[2]c_int) u8 {
    switch (kind) {
        .fuse => {
            out[0] = d.fuse_rows;
            out[1] = d.fuse_cols;
            return 2;
        },
        .mask_embed,
        .norm,
        .markov_dflare_norm,
        .markov_hidden_out_bias,
        .dflare_norm,
        .input_layernorm,
        .post_attention_layernorm,
        => {
            out[0] = d.h;
            return 1;
        },
        .markov_hidden_out_weight => {
            out[0] = d.h;
            out[1] = r;
            return 2;
        },
        .markov_w1 => {
            out[0] = d.v;
            out[1] = r;
            return 2;
        },
        .markov_rnn_proj_bias => {
            out[0] = 3 * r;
            return 1;
        },
        .markov_rnn_proj_weight => {
            out[0] = 3 * r;
            out[1] = 2 * d.h + 2 * r;
            return 2;
        },
        .gate_proj, .up_proj => {
            out[0] = i;
            out[1] = d.h;
            return 2;
        },
        .down_proj => {
            out[0] = d.h;
            out[1] = i;
            return 2;
        },
        .q_proj => {
            out[0] = d.qkv;
            out[1] = d.h;
            return 2;
        },
        .k_proj, .v_proj, .k_proj_ctx, .v_proj_ctx => {
            out[0] = d.kvd;
            out[1] = d.h;
            return 2;
        },
        .o_proj => {
            out[0] = d.h;
            out[1] = d.qkv;
            return 2;
        },
        .q_norm, .k_norm, .k_norm_ctx => {
            out[0] = d.hd;
            return 1;
        },
    }
}

const Validated = struct {
    dims: Dims,
    rank: u32,
    intermediate: u32,
    total_bytes: u64,
};

/// Validates every entry of `hdr` against the exact tensor list: no missing, no extra, all
/// `.bfloat16`, shapes consistent. `rank` is read from `markov_head.hidden_out.weight` dim 1 and
/// `intermediate` from `layers.0.mlp.gate_proj.weight` dim 0; both are then demanded everywhere.
fn validate(aa: std.mem.Allocator, hdr: *const safetensors.ParsedHeader, cfg: *const inkling2_config.Config) !Validated {
    if (!cfg.has_mtp or cfg.mtp_layers == 0) return error.MtpDisabled;
    if (cfg.n_layers_per_attn_res_block == 0 or cfg.num_hidden_layers % cfg.n_layers_per_attn_res_block != 0)
        return error.MtpDisabled;

    const specs = try buildSpecs(aa, cfg.mtp_layers);
    if (hdr.entries.len != specs.len) {
        log.err("inkling2_mtp_load: {d} tensors in file, expected {d}\n", .{ hdr.entries.len, specs.len });
        return if (hdr.entries.len < specs.len) error.MtpMissingTensor else error.MtpUnexpectedTensor;
    }

    var seen = try aa.alloc(bool, specs.len);
    @memset(seen, false);
    for (hdr.entries) |*e| {
        var matched = false;
        for (specs, 0..) |s, si| {
            if (!std.mem.eql(u8, s.name, e.key)) continue;
            if (seen[si]) {
                log.err("inkling2_mtp_load: duplicate tensor {s}\n", .{e.key});
                return error.MtpUnexpectedTensor;
            }
            seen[si] = true;
            matched = true;
        }
        if (!matched) {
            log.err("inkling2_mtp_load: unexpected tensor {s}\n", .{e.key});
            return error.MtpUnexpectedTensor;
        }
    }

    const dims = Dims{
        .h = @intCast(cfg.hidden_size),
        .v = @intCast(cfg.vocab_size),
        .qkv = @intCast(cfg.num_attention_heads * cfg.head_dim),
        .kvd = @intCast(cfg.num_key_value_heads * cfg.head_dim),
        .hd = @intCast(cfg.head_dim),
        .fuse_rows = @intCast(cfg.mtp_layers + 1),
        .fuse_cols = @intCast(cfg.num_hidden_layers / cfg.n_layers_per_attn_res_block),
    };

    // The two dims the file itself dictates, validated before everything that depends on them.
    const ho = hdr.find("markov_head.hidden_out.weight").?;
    if (ho.dtype != .bfloat16) return error.MtpDtypeMismatch;
    if (ho.shape.len != 2 or ho.shape[0] != dims.h or ho.shape[1] <= 0) return error.MtpShapeMismatch;
    const gate = hdr.find("layers.0.mlp.gate_proj.weight").?;
    if (gate.dtype != .bfloat16) return error.MtpDtypeMismatch;
    if (gate.shape.len != 2 or gate.shape[1] != dims.h or gate.shape[0] <= 0) return error.MtpShapeMismatch;
    const rank = ho.shape[1];
    const inter = gate.shape[0];

    var total: u64 = 0;
    for (hdr.entries) |*e| {
        if (e.dtype != .bfloat16) {
            log.err("inkling2_mtp_load: {s}: dtype {s}, want BF16\n", .{ e.key, @tagName(e.dtype) });
            return error.MtpDtypeMismatch;
        }
        var want: [2]c_int = undefined;
        var ndim: u8 = 0;
        for (specs) |s| if (std.mem.eql(u8, s.name, e.key)) {
            ndim = wantShape(s.kind, dims, rank, inter, &want);
        };
        if (e.shape.len != ndim) {
            log.err("inkling2_mtp_load: {s}: got shape {any}, want rank {d}\n", .{ e.key, e.shape, ndim });
            return error.MtpShapeMismatch;
        }
        for (e.shape[0..ndim], want[0..ndim]) |g, w| if (g != w) {
            log.err("inkling2_mtp_load: {s}: got shape {any}, want {any}\n", .{ e.key, e.shape[0..ndim], want[0..ndim] });
            return error.MtpShapeMismatch;
        };
        total += e.nbytes;
    }
    return .{
        .dims = dims,
        .rank = @intCast(rank),
        .intermediate = @intCast(inter),
        .total_bytes = total,
    };
}

fn preadAll(fd: std.c.fd_t, dst: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const off: std.c.off_t = std.math.cast(std.c.off_t, offset + done) orelse return error.SafetensorsCorrupt;
        const n = std.c.pread(fd, dst[done..].ptr, dst.len - done, off);
        if (n <= 0) return error.SafetensorsCorrupt;
        done += @intCast(n);
    }
}

fn loadFromFd(
    allocator: std.mem.Allocator,
    fd: std.c.fd_t,
    data_start: usize,
    entry: *const safetensors.HeaderEntry,
    s: mlx.mlx_stream,
) !Arr {
    const Ctx = struct {
        fd: std.c.fd_t,
        pos: u64,
        fn fill(ctx: @This(), dst: []u8) anyerror!void {
            try preadAll(ctx.fd, dst, ctx.pos);
        }
    };
    return safetensors.makeArrayFilled(allocator, entry.dtype, entry.shape, entry.nbytes, s, Ctx{
        .fd = fd,
        .pos = data_start + entry.offset,
    }, Ctx.fill);
}

fn store(out: *MtpArrays, kind: Kind, layer: u32, arr: Arr) void {
    switch (kind) {
        .fuse => out.fuse_weight = arr,
        .mask_embed => out.mask_embed = arr,
        .norm => out.norm = arr,
        .markov_dflare_norm => out.markov_dflare_norm = arr,
        .markov_hidden_out_bias => out.markov_hidden_out_bias = arr,
        .markov_hidden_out_weight => out.markov_hidden_out_weight = arr,
        .markov_w1 => out.markov_w1 = arr,
        .markov_rnn_proj_bias => out.markov_rnn_proj_bias = arr,
        .markov_rnn_proj_weight => out.markov_rnn_proj_weight = arr,
        .dflare_norm => out.layers[layer].dflare_norm = arr,
        .input_layernorm => out.layers[layer].input_layernorm = arr,
        .post_attention_layernorm => out.layers[layer].post_attention_layernorm = arr,
        .gate_proj => out.layers[layer].gate_proj = arr,
        .up_proj => out.layers[layer].up_proj = arr,
        .down_proj => out.layers[layer].down_proj = arr,
        .q_proj => out.layers[layer].q_proj = arr,
        .k_proj => out.layers[layer].k_proj = arr,
        .v_proj => out.layers[layer].v_proj = arr,
        .k_proj_ctx => out.layers[layer].k_proj_ctx = arr,
        .v_proj_ctx => out.layers[layer].v_proj_ctx = arr,
        .o_proj => out.layers[layer].o_proj = arr,
        .q_norm => out.layers[layer].q_norm = arr,
        .k_norm => out.layers[layer].k_norm = arr,
        .k_norm_ctx => out.layers[layer].k_norm_ctx = arr,
    }
}

/// Validates the header of the safetensors file at `path` without touching GPU memory.
pub fn inspectHeader(
    gpa: std.mem.Allocator,
    path: []const u8,
    cfg: *const inkling2_config.Config,
) !struct { tensor_count: usize, rank: u32, intermediate: u32, total_bytes: u64 } {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();

    const path_z = try std.fmt.allocPrintSentinel(aa, "{s}", .{path}, 0);
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);

    const hdr = try safetensors.readHeaderFd(aa, fd);
    const v = try validate(aa, &hdr, cfg);
    return .{
        .tensor_count = hdr.entries.len,
        .rank = v.rank,
        .intermediate = v.intermediate,
        .total_bytes = v.total_bytes,
    };
}

/// Validates and loads `<model_dir>/mtp.safetensors` into MLX arrays on `s`.
pub fn loadMtp(
    gpa: std.mem.Allocator,
    s: mlx.mlx_stream,
    model_dir: []const u8,
    cfg: *const inkling2_config.Config,
) !MtpArrays {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();

    const path_z = try std.fmt.allocPrintSentinel(aa, "{s}/mtp.safetensors", .{model_dir}, 0);
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);

    const hdr = try safetensors.readHeaderFd(aa, fd);
    const v = try validate(aa, &hdr, cfg);
    const specs = try buildSpecs(aa, cfg.mtp_layers);

    var out: MtpArrays = .{};
    errdefer out.deinit(gpa);
    out.layers = try gpa.alloc(MtpLayer, cfg.mtp_layers);
    @memset(out.layers, .{});

    for (hdr.entries) |*e| {
        for (specs) |sp| if (std.mem.eql(u8, sp.name, e.key)) {
            const arr = try loadFromFd(gpa, fd, hdr.data_start, e, s);
            store(&out, sp.kind, sp.layer, arr);
        };
    }
    out.rank = v.rank;
    out.intermediate = v.intermediate;
    out.total_bytes = v.total_bytes;
    return out;
}

// ── Tests ──

const testing = std.testing;

/// Tiny geometry: H=8, V=32, heads=2, kv=1, hd=4 (qkv=8, kvd=4), R=4, I=16, mtp_layers=2,
/// 8 trunk layers of 4 => fuse [3, 2]. 9 + 15*2 = 39 tensors.
const H: c_int = 8;
const V: c_int = 32;
const RANK: c_int = 4;
const INTER: c_int = 16;

fn smallCfg() inkling2_config.Config {
    return .{
        .vocab_size = @intCast(V),
        .hidden_size = @intCast(H),
        .num_hidden_layers = 8,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 4,
        .n_layers_per_attn_res_block = 4,
        .has_mtp = true,
        .mtp_layers = 2,
    };
}

const SynthT = struct { name: []const u8, dtype: []const u8, shape: []const c_int, data: []const u8 };

fn bf16Bytes(vals: []const u16) []const u8 {
    return std.mem.sliceAsBytes(vals);
}

fn zeros(aa: std.mem.Allocator, n: usize) ![]const u8 {
    const b = try aa.alloc(u8, n);
    @memset(b, 0);
    return b;
}

fn synthTensors(aa: std.mem.Allocator, fuse_vals: []const u16, qn_vals: []const u16) ![]SynthT {
    var out = std.ArrayList(SynthT).empty;
    try out.append(aa, .{ .name = "fuse_weight", .dtype = "BF16", .shape = &.{ 3, 2 }, .data = bf16Bytes(fuse_vals) });
    try out.append(aa, .{ .name = "mask_embed", .dtype = "BF16", .shape = &.{H}, .data = try zeros(aa, @intCast(H * 2)) });
    try out.append(aa, .{ .name = "norm.weight", .dtype = "BF16", .shape = &.{H}, .data = try zeros(aa, @intCast(H * 2)) });
    try out.append(aa, .{ .name = "markov_head.dflare_norm.weight", .dtype = "BF16", .shape = &.{H}, .data = try zeros(aa, @intCast(H * 2)) });
    try out.append(aa, .{ .name = "markov_head.hidden_out.bias", .dtype = "BF16", .shape = &.{H}, .data = try zeros(aa, @intCast(H * 2)) });
    try out.append(aa, .{ .name = "markov_head.hidden_out.weight", .dtype = "BF16", .shape = &.{ H, RANK }, .data = try zeros(aa, @intCast(H * RANK * 2)) });
    try out.append(aa, .{ .name = "markov_head.markov_w1.weight", .dtype = "BF16", .shape = &.{ V, RANK }, .data = try zeros(aa, @intCast(V * RANK * 2)) });
    try out.append(aa, .{ .name = "markov_head.rnn_proj.bias", .dtype = "BF16", .shape = &.{3 * RANK}, .data = try zeros(aa, @intCast(3 * RANK * 2)) });
    try out.append(aa, .{ .name = "markov_head.rnn_proj.weight", .dtype = "BF16", .shape = &.{ 3 * RANK, 2 * H + 2 * RANK }, .data = try zeros(aa, @intCast(3 * RANK * (2 * H + 2 * RANK) * 2)) });
    for (0..2) |l| {
        const p = try std.fmt.allocPrint(aa, "layers.{d}.", .{l});
        try out.append(aa, .{ .name = try std.fmt.allocPrint(aa, "{s}" ++ "dflare_norm.weight", .{p}), .dtype = "BF16", .shape = &.{H}, .data = try zeros(aa, @intCast(H * 2)) });
        try out.append(aa, .{ .name = try std.fmt.allocPrint(aa, "{s}" ++ "input_layernorm.weight", .{p}), .dtype = "BF16", .shape = &.{H}, .data = try zeros(aa, @intCast(H * 2)) });
        try out.append(aa, .{ .name = try std.fmt.allocPrint(aa, "{s}" ++ "post_attention_layernorm.weight", .{p}), .dtype = "BF16", .shape = &.{H}, .data = try zeros(aa, @intCast(H * 2)) });
        try out.append(aa, .{ .name = try std.fmt.allocPrint(aa, "{s}" ++ "mlp.gate_proj.weight", .{p}), .dtype = "BF16", .shape = &.{ INTER, H }, .data = try zeros(aa, @intCast(INTER * H * 2)) });
        try out.append(aa, .{ .name = try std.fmt.allocPrint(aa, "{s}" ++ "mlp.up_proj.weight", .{p}), .dtype = "BF16", .shape = &.{ INTER, H }, .data = try zeros(aa, @intCast(INTER * H * 2)) });
        try out.append(aa, .{ .name = try std.fmt.allocPrint(aa, "{s}" ++ "mlp.down_proj.weight", .{p}), .dtype = "BF16", .shape = &.{ H, INTER }, .data = try zeros(aa, @intCast(H * INTER * 2)) });
        try out.append(aa, .{ .name = try std.fmt.allocPrint(aa, "{s}" ++ "self_attn.q_proj.weight", .{p}), .dtype = "BF16", .shape = &.{ 8, H }, .data = try zeros(aa, @intCast(8 * H * 2)) });
        try out.append(aa, .{ .name = try std.fmt.allocPrint(aa, "{s}" ++ "self_attn.k_proj.weight", .{p}), .dtype = "BF16", .shape = &.{ 4, H }, .data = try zeros(aa, @intCast(4 * H * 2)) });
        try out.append(aa, .{ .name = try std.fmt.allocPrint(aa, "{s}" ++ "self_attn.v_proj.weight", .{p}), .dtype = "BF16", .shape = &.{ 4, H }, .data = try zeros(aa, @intCast(4 * H * 2)) });
        try out.append(aa, .{ .name = try std.fmt.allocPrint(aa, "{s}" ++ "self_attn.k_proj_ctx.weight", .{p}), .dtype = "BF16", .shape = &.{ 4, H }, .data = try zeros(aa, @intCast(4 * H * 2)) });
        try out.append(aa, .{ .name = try std.fmt.allocPrint(aa, "{s}" ++ "self_attn.v_proj_ctx.weight", .{p}), .dtype = "BF16", .shape = &.{ 4, H }, .data = try zeros(aa, @intCast(4 * H * 2)) });
        try out.append(aa, .{ .name = try std.fmt.allocPrint(aa, "{s}" ++ "self_attn.o_proj.weight", .{p}), .dtype = "BF16", .shape = &.{ H, 8 }, .data = try zeros(aa, @intCast(H * 8 * 2)) });
        try out.append(aa, .{ .name = try std.fmt.allocPrint(aa, "{s}" ++ "self_attn.q_norm.weight", .{p}), .dtype = "BF16", .shape = &.{4}, .data = if (l == 0) bf16Bytes(qn_vals) else try zeros(aa, 8) });
        try out.append(aa, .{ .name = try std.fmt.allocPrint(aa, "{s}" ++ "self_attn.k_norm.weight", .{p}), .dtype = "BF16", .shape = &.{4}, .data = try zeros(aa, 8) });
        try out.append(aa, .{ .name = try std.fmt.allocPrint(aa, "{s}" ++ "self_attn.k_norm_ctx.weight", .{p}), .dtype = "BF16", .shape = &.{4}, .data = try zeros(aa, 8) });
    }
    return out.items;
}

/// Writes `tensors` as a real safetensors file at `path_z` (8-byte length prefix + JSON header + payload).
fn writeSynth(aa: std.mem.Allocator, path_z: [:0]const u8, tensors: []const SynthT) !void {
    var json: std.ArrayList(u8) = .empty;
    var off: u64 = 0;
    try json.append(aa, '{');
    for (tensors, 0..) |t, i| {
        if (i != 0) try json.append(aa, ',');
        try json.append(aa, '"');
        try json.appendSlice(aa, t.name);
        try json.appendSlice(aa, "\":{\"dtype\":\"");
        try json.appendSlice(aa, t.dtype);
        try json.appendSlice(aa, "\",\"shape\":[");
        for (t.shape, 0..) |d, j| {
            if (j != 0) try json.append(aa, ',');
            try json.appendSlice(aa, try std.fmt.allocPrint(aa, "{d}", .{d}));
        }
        const nb = t.data.len;
        try json.appendSlice(aa, try std.fmt.allocPrint(aa, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + nb }));
        off += nb;
    }
    try json.append(aa, '}');

    const f = std.c.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (f < 0) return error.FileNotFound;
    defer _ = std.c.close(f);
    var head: [8]u8 = undefined;
    std.mem.writeInt(u64, &head, json.items.len, .little);
    const buf: [64 * 1024]u8 = undefined;
    const wr = struct {
        fn all(fd: std.c.fd_t, bytes: []const u8) !void {
            var done: usize = 0;
            while (done < bytes.len) {
                const n = std.c.write(fd, bytes[done..].ptr, bytes.len - done);
                if (n <= 0) return error.WriteFailed;
                done += @intCast(n);
            }
        }
    }.all;
    try wr(f, &head);
    var src = json.items;
    while (src.len > 0) {
        const n = @min(src.len, buf.len);
        try wr(f, src[0..n]);
        src = src[n..];
    }
    for (tensors) |t| try wr(f, t.data);
}

test "inkling2_mtp_load: synthetic 39-tensor file loads with exact shapes, dtypes and values" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(testing.io, &pbuf)];
    const path_z = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/mtp.safetensors", .{root}, 0);
    defer testing.allocator.free(path_z);

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const fuse_vals = [_]u16{ 0x3F80, 0x4000, 0xBF80, 0x3E80, 0xC000, 0x4100 };
    const qn_vals = [_]u16{ 0x3F00, 0x4040, 0xBE80, 0x3DCC };
    const tensors = try synthTensors(aa, &fuse_vals, &qn_vals);
    try writeSynth(aa, path_z, tensors);

    var cfg = smallCfg();
    var mtp = try loadMtp(testing.allocator, s, root, &cfg);
    defer mtp.deinit(testing.allocator);

    try testing.expectEqual(@as(u32, @intCast(RANK)), mtp.rank);
    try testing.expectEqual(@as(u32, @intCast(INTER)), mtp.intermediate);
    try testing.expectEqual(@as(usize, 2), mtp.layers.len);
    var total: u64 = 0;
    for (tensors) |t| total += t.data.len;
    try testing.expectEqual(total, mtp.total_bytes);

    try testing.expectEqualSlices(c_int, &.{ 3, 2 }, mlx.getShape(mtp.fuse_weight));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&fuse_vals), safetensors.bytesOf(mtp.fuse_weight).?);
    try testing.expectEqualSlices(c_int, &.{H}, mlx.getShape(mtp.mask_embed));
    try testing.expectEqualSlices(c_int, &.{H}, mlx.getShape(mtp.norm));
    try testing.expectEqualSlices(c_int, &.{ H, RANK }, mlx.getShape(mtp.markov_hidden_out_weight));
    try testing.expectEqualSlices(c_int, &.{ V, RANK }, mlx.getShape(mtp.markov_w1));
    try testing.expectEqualSlices(c_int, &.{3 * RANK}, mlx.getShape(mtp.markov_rnn_proj_bias));
    try testing.expectEqualSlices(c_int, &.{ 3 * RANK, 2 * H + 2 * RANK }, mlx.getShape(mtp.markov_rnn_proj_weight));
    for (mtp.layers) |*l| {
        try testing.expectEqualSlices(c_int, &.{H}, mlx.getShape(l.dflare_norm));
        try testing.expectEqualSlices(c_int, &.{H}, mlx.getShape(l.input_layernorm));
        try testing.expectEqualSlices(c_int, &.{H}, mlx.getShape(l.post_attention_layernorm));
        try testing.expectEqualSlices(c_int, &.{ INTER, H }, mlx.getShape(l.gate_proj));
        try testing.expectEqualSlices(c_int, &.{ INTER, H }, mlx.getShape(l.up_proj));
        try testing.expectEqualSlices(c_int, &.{ H, INTER }, mlx.getShape(l.down_proj));
        try testing.expectEqualSlices(c_int, &.{ 8, H }, mlx.getShape(l.q_proj));
        try testing.expectEqualSlices(c_int, &.{ 4, H }, mlx.getShape(l.k_proj));
        try testing.expectEqualSlices(c_int, &.{ 4, H }, mlx.getShape(l.v_proj));
        try testing.expectEqualSlices(c_int, &.{ 4, H }, mlx.getShape(l.k_proj_ctx));
        try testing.expectEqualSlices(c_int, &.{ 4, H }, mlx.getShape(l.v_proj_ctx));
        try testing.expectEqualSlices(c_int, &.{ H, 8 }, mlx.getShape(l.o_proj));
        try testing.expectEqualSlices(c_int, &.{4}, mlx.getShape(l.q_norm));
        try testing.expectEqualSlices(c_int, &.{4}, mlx.getShape(l.k_norm));
        try testing.expectEqualSlices(c_int, &.{4}, mlx.getShape(l.k_norm_ctx));
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(l.q_proj));
    }
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(mtp.fuse_weight));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&qn_vals), safetensors.bytesOf(mtp.layers[0].q_norm).?);
}

test "inkling2_mtp_load: a missing tensor, an extra tensor and an F32 tensor are each refused" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(testing.io, &pbuf)];

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const fuse_vals = [_]u16{ 0x3F80, 0x4000, 0xBF80, 0x3E80, 0xC000, 0x4100 };
    const qn_vals = [_]u16{ 0x3F00, 0x4040, 0xBE80, 0x3DCC };
    var cfg = smallCfg();

    // Missing: drop `mask_embed` from an otherwise valid file.
    {
        const base = try synthTensors(aa, &fuse_vals, &qn_vals);
        var dropped = std.ArrayList(SynthT).empty;
        for (base) |t| if (!std.mem.eql(u8, t.name, "mask_embed")) try dropped.append(aa, t);
        const path_z = try std.fmt.allocPrintSentinel(aa, "{s}/missing.safetensors", .{root}, 0);
        try writeSynth(aa, path_z, dropped.items);
        try testing.expectError(error.MtpMissingTensor, inspectHeader(testing.allocator, path_z, &cfg));
    }
    // Extra: add an unknown tensor.
    {
        const base = try synthTensors(aa, &fuse_vals, &qn_vals);
        var extra = std.ArrayList(SynthT).empty;
        try extra.appendSlice(aa, base);
        try extra.append(aa, .{ .name = "surprise.weight", .dtype = "BF16", .shape = &.{H}, .data = try zeros(aa, @intCast(H * 2)) });
        const path_z = try std.fmt.allocPrintSentinel(aa, "{s}/extra.safetensors", .{root}, 0);
        try writeSynth(aa, path_z, extra.items);
        try testing.expectError(error.MtpUnexpectedTensor, inspectHeader(testing.allocator, path_z, &cfg));
    }
    // Wrong dtype: `mask_embed` as F32 (payload resized to match).
    {
        const base = try synthTensors(aa, &fuse_vals, &qn_vals);
        var mutated = std.ArrayList(SynthT).empty;
        for (base) |t| {
            if (std.mem.eql(u8, t.name, "mask_embed")) {
                try mutated.append(aa, .{ .name = t.name, .dtype = "F32", .shape = t.shape, .data = try zeros(aa, @intCast(H * 4)) });
            } else try mutated.append(aa, t);
        }
        const path_z = try std.fmt.allocPrintSentinel(aa, "{s}/f32.safetensors", .{root}, 0);
        try writeSynth(aa, path_z, mutated.items);
        try testing.expectError(error.MtpDtypeMismatch, inspectHeader(testing.allocator, path_z, &cfg));
    }
}

test "inkling2_mtp_load: the real mtp.safetensors header has 84 tensors, rank 256, intermediate 18432" {
    const path = "/Volumes/Modelos/Inkling-2-Small/mtp.safetensors";
    const probe = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (probe < 0) return error.SkipZigTest;
    _ = std.c.close(probe);

    const cfg = try inkling2_config.parseText(@import("inkling2_fixtures.zig").config);
    const info = try inspectHeader(testing.allocator, path, &cfg);
    try testing.expectEqual(@as(usize, 84), info.tensor_count);
    try testing.expectEqual(@as(u32, 256), info.rank);
    try testing.expectEqual(@as(u32, 18432), info.intermediate);
}
