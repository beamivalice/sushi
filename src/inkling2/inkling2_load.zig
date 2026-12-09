//! Inkling-2-Small trunk weight loader: reads non-expert `model.llm.*` tensors from safetensors
//! shards into MLX arrays on their on-disk dtype (BF16 / F32), shaped for `inkling2_ref_model.Weights`.
//!
//! Checkpoint tensor -> TrunkArrays field (and reshape/concat):
//!   model.llm.embed.weight                      -> embed           BF16 [vocab, hidden]
//!   model.llm.embed_norm.weight                 -> embed_norm      BF16 [hidden]
//!   model.llm.norm.weight                       -> final_norm      BF16 [hidden]
//!   model.llm.unembed.weight                    -> lm_head         BF16 [vocab, hidden]
//!   model.llm.layers.{L}.attn_norm.weight       -> attn_norm[L]    BF16 [hidden] (sliding only)
//!   model.llm.layers.{L}.q_input_norm.weight    -> q_input_norm[L] BF16 [hidden] (global only)
//!   model.llm.layers.{L}.k_input_norm.weight    -> k_input_norm[L] BF16 [hidden] (global only)
//!   model.llm.layers.{L}.v_input_norm.weight    -> v_input_norm[L] BF16 [hidden] (global only)
//!   model.llm.layers.{L}.mlp_norm.weight        -> mlp_norm[L]     BF16 [hidden]
//!   model.llm.layers.{L}.attn.wk_dv.weight      -> kvqr[L] rows [0 .. kv*hd)
//!   model.llm.layers.{L}.attn.wv_dv.weight      -> kvqr[L] rows [kv*hd .. 2*kv*hd)
//!   model.llm.layers.{L}.attn.wq_du.weight      -> kvqr[L] rows [2*kv*hd .. +heads*hd)
//!   model.llm.layers.{L}.attn.wr_du.weight      -> kvqr[L] rows [.. +heads*d_rel)
//!   model.llm.layers.{L}.attn.gate_attn.weight  -> kvqr[L] rows [.. +heads*hd)
//!   model.llm.layers.{L}.attn.attn_sink_proj.weight -> kvqr[L] rows [.. +heads)  (BF16 [split_sum, hidden])
//!   model.llm.layers.{L}.attn.q_l2_clip.scale   -> q_l2_scale[L]   BF16 [heads, hd] -> [heads*hd]
//!   model.llm.layers.{L}.attn.rel_l2_clip.scale -> r_l2_scale[L]   BF16 [heads, d_rel] -> [heads*d_rel]
//!   model.llm.layers.{L}.attn.rel_logits_proj.proj -> rel_proj[L]  BF16 [d_rel, extent_L]
//!   model.llm.layers.{L}.attn.k_sconv.weight    -> k_sconv_static[L] BF16 [kv*hd, 1, K] -> [kv*hd, K] (sliding)
//!   model.llm.layers.{L}.attn.v_sconv.weight    -> v_sconv_static[L] BF16 [kv*hd, 1, K] -> [kv*hd, K] (sliding)
//!   model.llm.layers.{L}.attn.k_sconv.static_w  -> k_sconv_static[L] BF16 [K, kv*hd] (global)
//!   model.llm.layers.{L}.attn.v_sconv.static_w  -> v_sconv_static[L] BF16 [K, kv*hd] (global)
//!   model.llm.layers.{L}.attn.k_sconv.weight_proj -> k_sconv_proj[L] BF16 [kv*K, hidden] (global)
//!   model.llm.layers.{L}.attn.v_sconv.weight_proj -> v_sconv_proj[L] BF16 [kv*K, hidden] (global)
//!   model.llm.layers.{L}.attn.wo_ud.weight      -> wo[L]           BF16 [hidden, heads*hd]
//!   model.llm.layers.{L}.attn_sconv.weight      -> attn_sconv[L]   BF16 [hidden, 1, K] -> [hidden, K]
//!   model.llm.layers.{L}.mlp_sconv.weight       -> mlp_sconv[L]    BF16 [hidden, 1, K] -> [hidden, K]
//!   model.llm.layers.{L}.mlp.gate.weight        -> gate_w[L]       BF16 [experts, hidden]
//!   model.llm.layers.{L}.mlp.gate.bias          -> gate_bias[L]    F32  [experts]
//!   model.llm.attn_res.attn_queries.{0..N-2}    -> attn_queries    F32  [N-1, 3, hidden] (sliding [hidden] zero-padded to [3, hidden])
//!   model.llm.attn_res.mlp_queries.{0..N-1}     -> mlp_queries     F32  [N, hidden]
//!   model.llm.attn_res.output_query             -> output_query    F32  [hidden]
//! Looped core (Mini, `loop_config` set):
//!   model.llm.middle_cycle_cross_pass_queries    -> loop_queries     F32  [2*core_len, hidden]
//!   model.llm.middle_cycle_cross_pass_kv_queries -> loop_kv_queries  F32  [2*core_len, hidden]
//!   model.llm.layers.{core_start..core_end-1}.controllers.{attn,k,v,mlp}.down_weight   -> ctrl_down[L]  BF16 [rank, 2*hidden]
//!   model.llm.layers.{core_start..core_end-1}.controllers.{attn,k,v,mlp}.gain_weight   -> ctrl_gain[L]  BF16 [hidden, rank]
//!   model.llm.layers.{core_start..core_end-1}.controllers.{attn,k,v,mlp}.forget_weight -> ctrl_forget[L] BF16 [hidden, rank]
//! stacked over kinds (attn, k, v, mlp): ctrl_down[L] [4, rank, 2*hidden], ctrl_gain/forget[L] [4, hidden, rank].
const std = @import("std");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const safetensors = @import("../safetensors.zig");
const inkling2_config = @import("inkling2_config.zig");
const census = @import("inkling2_census.zig");

const Arr = mlx.mlx_array;
pub const Error = error{ Inkling2TrunkShape, Inkling2TrunkMissing, Inkling2IndexInvalid };

pub const TrunkArrays = struct {
    embed: Arr = .{},
    embed_norm: Arr = .{},
    final_norm: Arr = .{},
    lm_head: Arr = .{},
    attn_norm: []Arr = &.{},
    q_input_norm: []Arr = &.{},
    k_input_norm: []Arr = &.{},
    v_input_norm: []Arr = &.{},
    mlp_norm: []Arr = &.{},
    kvqr: []Arr = &.{},
    q_l2_scale: []Arr = &.{},
    r_l2_scale: []Arr = &.{},
    rel_proj: []Arr = &.{},
    k_sconv_static: []Arr = &.{},
    k_sconv_proj: []Arr = &.{},
    v_sconv_static: []Arr = &.{},
    v_sconv_proj: []Arr = &.{},
    wo: []Arr = &.{},
    attn_sconv: []Arr = &.{},
    mlp_sconv: []Arr = &.{},
    gate_w: []Arr = &.{},
    gate_bias: []Arr = &.{},
    attn_queries: Arr = .{},
    mlp_queries: Arr = .{},
    output_query: Arr = .{},
    /// Looped core (Mini): `middle_cycle_cross_pass_queries` / `..._kv_queries`, F32 [2*core_len, hidden].
    loop_queries: Arr = .{},
    loop_kv_queries: Arr = .{},
    /// Stacked loop controllers per core layer: [4, gate_rank, 2*hidden] / [4, hidden, gate_rank].
    ctrl_down: []Arr = &.{},
    ctrl_gain: []Arr = &.{},
    ctrl_forget: []Arr = &.{},
    /// Pre-affine norms, only when the config asks for them; empty otherwise.
    final_norm_pre: Arr = .{},
    attn_norm_pre: []Arr = &.{},
    q_input_norm_pre: []Arr = &.{},
    k_input_norm_pre: []Arr = &.{},
    v_input_norm_pre: []Arr = &.{},
    mlp_norm_pre: []Arr = &.{},

    pub fn deinit(self: *TrunkArrays, allocator: std.mem.Allocator) void {
        const lists = [_][]Arr{
            self.attn_norm,      self.q_input_norm,   self.k_input_norm, self.v_input_norm,
            self.mlp_norm,       self.kvqr,           self.q_l2_scale,   self.r_l2_scale,
            self.rel_proj,       self.k_sconv_static, self.k_sconv_proj, self.v_sconv_static,
            self.v_sconv_proj,   self.wo,             self.attn_sconv,   self.mlp_sconv,
            self.gate_w,         self.gate_bias,
            self.ctrl_down,      self.ctrl_gain,      self.ctrl_forget,
            self.attn_norm_pre,  self.q_input_norm_pre, self.k_input_norm_pre,
            self.v_input_norm_pre, self.mlp_norm_pre,
        };
        for (lists) |list| {
            for (list) |a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a);
            };
            if (list.len > 0) allocator.free(list);
        }
        for ([_]Arr{
            self.embed,          self.embed_norm,     self.final_norm,       self.lm_head,
            self.attn_queries,   self.mlp_queries,    self.output_query,
            self.loop_queries,   self.loop_kv_queries, self.final_norm_pre,
        }) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
        self.* = .{};
    }
};

fn preadAll(fd: std.c.fd_t, dst: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const off: std.c.off_t = std.math.cast(std.c.off_t, offset + done) orelse return error.SafetensorsCorrupt;
        const n = std.c.pread(fd, dst[done..].ptr, dst.len - done, off);
        if (n <= 0) return error.SafetensorsCorrupt;
        done += @intCast(n);
    }
}

fn readFileZ(allocator: std.mem.Allocator, path_z: [:0]const u8, max_bytes: usize) ![]u8 {
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(allocator);
    var buf: [64 * 1024]u8 = undefined;
    while (true) {
        const n = std.c.read(fd, &buf, buf.len);
        if (n < 0) return error.ReadFailed;
        if (n == 0) break;
        const got: usize = @intCast(n);
        if (list.items.len + got > max_bytes) return error.StreamTooLong;
        try list.appendSlice(allocator, buf[0..got]);
    }
    return list.toOwnedSlice(allocator);
}

fn parseIndex(aa: std.mem.Allocator, model_dir: []const u8) !std.StringHashMapUnmanaged([]const u8) {
    const idx_path = try std.fmt.allocPrintSentinel(aa, "{s}/model.safetensors.index.json", .{model_dir}, 0);
    const raw = try readFileZ(aa, idx_path, 64 << 20);
    const parsed = std.json.parseFromSlice(std.json.Value, aa, raw, .{}) catch return error.Inkling2IndexInvalid;
    if (parsed.value != .object) return error.Inkling2IndexInvalid;
    const wm = parsed.value.object.get("weight_map") orelse return error.Inkling2IndexInvalid;
    if (wm != .object) return error.Inkling2IndexInvalid;
    var map: std.StringHashMapUnmanaged([]const u8) = .empty;
    try map.ensureTotalCapacity(aa, @intCast(wm.object.count()));
    var it = wm.object.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* != .string) return error.Inkling2IndexInvalid;
        map.putAssumeCapacityNoClobber(e.key_ptr.*, e.value_ptr.string);
    }
    return map;
}

fn checkShapeDtype(name: []const u8, entry: *const safetensors.HeaderEntry, want_dtype: mlx.mlx_dtype, want_shape: []const c_int) Error!void {
    if (entry.dtype != want_dtype or entry.shape.len != want_shape.len) {
        log.err("inkling2_load: {s}: got dtype={} shape={any}, want dtype={} shape={any}\n", .{ name, entry.dtype, entry.shape, want_dtype, want_shape });
        return error.Inkling2TrunkShape;
    }
    for (entry.shape, want_shape) |g, w| if (g != w) {
        log.err("inkling2_load: {s}: got shape={any}, want shape={any}\n", .{ name, entry.shape, want_shape });
        return error.Inkling2TrunkShape;
    };
}

fn loadFromFd(
    allocator: std.mem.Allocator,
    fd: std.c.fd_t,
    data_start: usize,
    entry: *const safetensors.HeaderEntry,
    out_shape: []const c_int,
    s: mlx.mlx_stream,
) !Arr {
    const Ctx = struct {
        fd: std.c.fd_t,
        pos: u64,
        fn fill(ctx: @This(), dst: []u8) anyerror!void {
            try preadAll(ctx.fd, dst, ctx.pos);
        }
    };
    return safetensors.makeArrayFilled(allocator, entry.dtype, out_shape, entry.nbytes, s, Ctx{
        .fd = fd,
        .pos = data_start + entry.offset,
    }, Ctx.fill);
}

fn initEmpty(allocator: std.mem.Allocator, n_layers: usize) !TrunkArrays {
    var t: TrunkArrays = .{};
    errdefer t.deinit(allocator);
    const fields = .{
        &t.attn_norm,      &t.q_input_norm,   &t.k_input_norm, &t.v_input_norm,
        &t.mlp_norm,       &t.kvqr,           &t.q_l2_scale,   &t.r_l2_scale,
        &t.rel_proj,       &t.k_sconv_static, &t.k_sconv_proj, &t.v_sconv_static,
        &t.v_sconv_proj,   &t.wo,             &t.attn_sconv,   &t.mlp_sconv,
        &t.gate_w,         &t.gate_bias,
    };
    inline for (fields) |f| {
        f.* = try allocator.alloc(Arr, n_layers);
        @memset(f.*, .{});
    }
    return t;
}

const Target = enum {
    embed, embed_norm, final_norm, lm_head, output_query,
    attn_query, mlp_query,
    attn_norm, q_input_norm, k_input_norm, v_input_norm, mlp_norm,
    kv_k, kv_v, kv_q, kv_r, kv_gate, kv_sink,
    q_l2_scale, r_l2_scale, rel_proj,
    k_sconv_static, v_sconv_static, k_sconv_proj, v_sconv_proj,
    wo, attn_sconv, mlp_sconv, gate_w, gate_bias,
    loop_q, loop_kvq,
    ctrl_down, ctrl_gain, ctrl_forget,
    final_norm_pre, attn_norm_pre, q_input_norm_pre, k_input_norm_pre, v_input_norm_pre, mlp_norm_pre,
};

const Req = struct {
    name: []const u8,
    shard: []const u8,
    target: Target,
    layer: u32,
    /// Controller kind inside a stack (0=attn, 1=k, 2=v, 3=mlp); 0 elsewhere.
    sub: u8 = 0,
    want_dtype: mlx.mlx_dtype,
    want_shape: [3]c_int,
    want_ndim: u8,
    out_shape: [3]c_int,
    out_ndim: u8,
};

/// Los 4 controladores (attn, k, v, mlp) de una capa del núcleo, antes de apilarlos.
const CtrlParts = struct {
    down: [4]Arr = @splat(.{}),
    gain: [4]Arr = @splat(.{}),
    forget: [4]Arr = @splat(.{}),
};

fn isLoopTarget(target: Target) bool {
    return switch (target) {
        .loop_q, .loop_kvq, .ctrl_down, .ctrl_gain, .ctrl_forget => true,
        else => false,
    };
}

fn addReq(
    aa: std.mem.Allocator,
    reqs: *std.ArrayList(Req),
    wm: *const std.StringHashMapUnmanaged([]const u8),
    name: []const u8,
    target: Target,
    layer: u32,
    want_dtype: mlx.mlx_dtype,
    want_shape: []const c_int,
    out_shape: []const c_int,
) !void {
    const shard = wm.get(name) orelse {
        log.err("inkling2_load: missing tensor in index: {s}\n", .{name});
        return error.Inkling2TrunkMissing;
    };
    var ws: [3]c_int = @splat(0);
    var os: [3]c_int = @splat(0);
    @memcpy(ws[0..want_shape.len], want_shape);
    @memcpy(os[0..out_shape.len], out_shape);
    try reqs.append(aa, .{
        .name = name,
        .shard = shard,
        .target = target,
        .layer = layer,
        .want_dtype = want_dtype,
        .want_shape = ws,
        .want_ndim = @intCast(want_shape.len),
        .out_shape = os,
        .out_ndim = @intCast(out_shape.len),
    });
}

fn wantLayer(layers: ?[]const u32, l: u32) bool {
    const ls = layers orelse return true;
    for (ls) |x| if (x == l) return true;
    return false;
}

fn buildRequests(aa: std.mem.Allocator, wm: *const std.StringHashMapUnmanaged([]const u8), cfg: *const inkling2_config.Config, layers: ?[]const u32) ![]Req {
    var reqs: std.ArrayList(Req) = .empty;
    const h: c_int = @intCast(cfg.hidden_size);
    const v: c_int = @intCast(cfg.vocab_size);
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const kv: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const d_rel: c_int = @intCast(cfg.d_rel);
    const k_sc: c_int = @intCast(cfg.sconv_kernel_size);
    const exp: c_int = @intCast(cfg.n_routed_experts);

    try addReq(aa, &reqs, wm, "model.llm.embed.weight", .embed, 0, .bfloat16, &.{ v, h }, &.{ v, h });
    try addReq(aa, &reqs, wm, "model.llm.embed_norm.weight", .embed_norm, 0, .bfloat16, &.{h}, &.{h});
    try addReq(aa, &reqs, wm, "model.llm.norm.weight", .final_norm, 0, .bfloat16, &.{h}, &.{h});
    try addReq(aa, &reqs, wm, "model.llm.unembed.weight", .lm_head, 0, .bfloat16, &.{ v, h }, &.{ v, h });
    try addReq(aa, &reqs, wm, "model.llm.attn_res.output_query", .output_query, 0, .float32, &.{h}, &.{h});

    for (0..cfg.num_hidden_layers - 1) |i| {
        const name = try std.fmt.allocPrint(aa, "model.llm.attn_res.attn_queries.{d}", .{i});
        const sh: []const c_int = if (cfg.kind(@intCast(i + 1)) == .global) &.{ 3, h } else &.{h};
        try addReq(aa, &reqs, wm, name, .attn_query, @intCast(i), .float32, sh, sh);
    }
    for (0..cfg.num_hidden_layers) |i| {
        const name = try std.fmt.allocPrint(aa, "model.llm.attn_res.mlp_queries.{d}", .{i});
        try addReq(aa, &reqs, wm, name, .mlp_query, @intCast(i), .float32, &.{h}, &.{h});
    }

    for (0..cfg.num_hidden_layers) |li| {
        const l: u32 = @intCast(li);
        if (!wantLayer(layers, l)) continue;
        const p = try std.fmt.allocPrint(aa, "model.llm.layers.{d}", .{l});
        const is_global = cfg.kind(l) == .global;
        const extent: c_int = @intCast(if (is_global) cfg.rel_extent else cfg.sliding_window_size);
        const common = [_]struct { []const u8, Target, mlx.mlx_dtype, []const c_int, []const c_int }{
            .{ "mlp_norm.weight", .mlp_norm, .bfloat16, &.{h}, &.{h} },
            .{ "attn.wk_dv.weight", .kv_k, .bfloat16, &.{ kv * hd, h }, &.{ kv * hd, h } },
            .{ "attn.wv_dv.weight", .kv_v, .bfloat16, &.{ kv * hd, h }, &.{ kv * hd, h } },
            .{ "attn.wq_du.weight", .kv_q, .bfloat16, &.{ heads * hd, h }, &.{ heads * hd, h } },
            .{ "attn.wr_du.weight", .kv_r, .bfloat16, &.{ heads * d_rel, h }, &.{ heads * d_rel, h } },
            .{ "attn.gate_attn.weight", .kv_gate, .bfloat16, &.{ heads * hd, h }, &.{ heads * hd, h } },
            .{ "attn.attn_sink_proj.weight", .kv_sink, .bfloat16, &.{ heads, h }, &.{ heads, h } },
            .{ "attn.q_l2_clip.scale", .q_l2_scale, .bfloat16, &.{ heads, hd }, &.{heads * hd} },
            .{ "attn.rel_l2_clip.scale", .r_l2_scale, .bfloat16, &.{ heads, d_rel }, &.{heads * d_rel} },
            .{ "attn.rel_logits_proj.proj", .rel_proj, .bfloat16, &.{ d_rel, extent }, &.{ d_rel, extent } },
            .{ "attn.wo_ud.weight", .wo, .bfloat16, &.{ h, heads * hd }, &.{ h, heads * hd } },
            .{ "attn_sconv.weight", .attn_sconv, .bfloat16, &.{ h, 1, k_sc }, &.{ h, k_sc } },
            .{ "mlp_sconv.weight", .mlp_sconv, .bfloat16, &.{ h, 1, k_sc }, &.{ h, k_sc } },
            .{ "mlp.gate.weight", .gate_w, .bfloat16, &.{ exp, h }, &.{ exp, h } },
            .{ "mlp.gate.bias", .gate_bias, .float32, &.{exp}, &.{exp} },
        };
        for (common) |c| {
            const name = try std.fmt.allocPrint(aa, "{s}.{s}", .{ p, c[0] });
            try addReq(aa, &reqs, wm, name, c[1], l, c[2], c[3], c[4]);
        }
        if (is_global) {
            const gl = [_]struct { []const u8, Target, []const c_int }{
                .{ "q_input_norm.weight", .q_input_norm, &.{h} },
                .{ "k_input_norm.weight", .k_input_norm, &.{h} },
                .{ "v_input_norm.weight", .v_input_norm, &.{h} },
                .{ "attn.k_sconv.static_w", .k_sconv_static, &.{ k_sc, kv * hd } },
                .{ "attn.v_sconv.static_w", .v_sconv_static, &.{ k_sc, kv * hd } },
                .{ "attn.k_sconv.weight_proj", .k_sconv_proj, &.{ kv * k_sc, h } },
                .{ "attn.v_sconv.weight_proj", .v_sconv_proj, &.{ kv * k_sc, h } },
            };
            for (gl) |g| try addReq(aa, &reqs, wm, try std.fmt.allocPrint(aa, "{s}.{s}", .{ p, g[0] }), g[1], l, .bfloat16, g[2], g[2]);
        } else {
            const sl = [_]struct { []const u8, Target, []const c_int, []const c_int }{
                .{ "attn_norm.weight", .attn_norm, &.{h}, &.{h} },
                .{ "attn.k_sconv.weight", .k_sconv_static, &.{ kv * hd, 1, k_sc }, &.{ kv * hd, k_sc } },
                .{ "attn.v_sconv.weight", .v_sconv_static, &.{ kv * hd, 1, k_sc }, &.{ kv * hd, k_sc } },
            };
            for (sl) |sl_item| try addReq(aa, &reqs, wm, try std.fmt.allocPrint(aa, "{s}.{s}", .{ p, sl_item[0] }), sl_item[1], l, .bfloat16, sl_item[2], sl_item[3]);
        }
    }
    if (cfg.loop_config) |lc| {
        const core_len: c_int = @intCast(lc.core_end - lc.core_start);
        const rank: c_int = @intCast(lc.gate_rank);
        const two_h: c_int = 2 * h;
        try addReq(aa, &reqs, wm, "model.llm.middle_cycle_cross_pass_queries", .loop_q, 0, .float32, &.{ 2 * core_len, h }, &.{ 2 * core_len, h });
        try addReq(aa, &reqs, wm, "model.llm.middle_cycle_cross_pass_kv_queries", .loop_kvq, 0, .float32, &.{ 2 * core_len, h }, &.{ 2 * core_len, h });
        const kinds = [_][]const u8{ "attn", "k", "v", "mlp" };
        for (lc.core_start..lc.core_end) |li0| {
            const l: u32 = @intCast(li0);
            if (!wantLayer(layers, l)) continue;
            for (kinds, 0..) |kind, ki| {
                const sub: u8 = @intCast(ki);
                const base = try std.fmt.allocPrint(aa, "model.llm.layers.{d}.controllers.{s}", .{ l, kind });
                for ([_]struct { []const u8, Target, []const c_int }{
                    .{ "down_weight", .ctrl_down, &.{ rank, two_h } },
                    .{ "gain_weight", .ctrl_gain, &.{ h, rank } },
                    .{ "forget_weight", .ctrl_forget, &.{ h, rank } },
                }) |c| {
                    try addReq(aa, &reqs, wm, try std.fmt.allocPrint(aa, "{s}.{s}", .{ base, c[0] }), c[1], l, .bfloat16, c[2], c[2]);
                    reqs.items[reqs.items.len - 1].sub = sub;
                }
            }
        }
    }
    return reqs.items;
}

fn storeArr(
    t: *TrunkArrays,
    kv_parts: [][6]Arr,
    ctrl_parts: []CtrlParts,
    attn_q_buf: []u8,
    mlp_q_buf: []u8,
    hidden: usize,
    fd: std.c.fd_t,
    data_start: usize,
    entry: *const safetensors.HeaderEntry,
    req: Req,
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
) !void {
    switch (req.target) {
        .attn_query => {
            const dst = attn_q_buf[req.layer * 3 * hidden * 4 ..][0..entry.nbytes];
            try preadAll(fd, dst, data_start + entry.offset);
            return;
        },
        .mlp_query => {
            const dst = mlp_q_buf[req.layer * hidden * 4 ..][0..entry.nbytes];
            try preadAll(fd, dst, data_start + entry.offset);
            return;
        },
        else => {},
    }
    const arr = try loadFromFd(allocator, fd, data_start, entry, req.out_shape[0..req.out_ndim], s);
    const l = req.layer;
    switch (req.target) {
        .embed => t.embed = arr,
        .embed_norm => t.embed_norm = arr,
        .final_norm => t.final_norm = arr,
        .lm_head => t.lm_head = arr,
        .output_query => t.output_query = arr,
        .attn_norm => t.attn_norm[l] = arr,
        .q_input_norm => t.q_input_norm[l] = arr,
        .k_input_norm => t.k_input_norm[l] = arr,
        .v_input_norm => t.v_input_norm[l] = arr,
        .mlp_norm => t.mlp_norm[l] = arr,
        .kv_k => kv_parts[l][0] = arr,
        .kv_v => kv_parts[l][1] = arr,
        .kv_q => kv_parts[l][2] = arr,
        .kv_r => kv_parts[l][3] = arr,
        .kv_gate => kv_parts[l][4] = arr,
        .kv_sink => kv_parts[l][5] = arr,
        .q_l2_scale => t.q_l2_scale[l] = arr,
        .r_l2_scale => t.r_l2_scale[l] = arr,
        .rel_proj => t.rel_proj[l] = arr,
        .k_sconv_static => t.k_sconv_static[l] = arr,
        .v_sconv_static => t.v_sconv_static[l] = arr,
        .k_sconv_proj => t.k_sconv_proj[l] = arr,
        .v_sconv_proj => t.v_sconv_proj[l] = arr,
        .wo => t.wo[l] = arr,
        .attn_sconv => t.attn_sconv[l] = arr,
        .mlp_sconv => t.mlp_sconv[l] = arr,
        .gate_w => t.gate_w[l] = arr,
        .gate_bias => t.gate_bias[l] = arr,
        .loop_q => t.loop_queries = arr,
        .loop_kvq => t.loop_kv_queries = arr,
        .ctrl_down => ctrl_parts[l].down[req.sub] = arr,
        .ctrl_gain => ctrl_parts[l].gain[req.sub] = arr,
        .ctrl_forget => ctrl_parts[l].forget[req.sub] = arr,
        .attn_query, .mlp_query,
        .final_norm_pre, .attn_norm_pre, .q_input_norm_pre, .k_input_norm_pre, .v_input_norm_pre, .mlp_norm_pre,
            => unreachable, // los `*_pre` no se piden: la config Mini no los activa
    }
}

pub fn loadTrunk(
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
    model_dir: []const u8,
    cfg: *const inkling2_config.Config,
    layers: ?[]const u32,
) !TrunkArrays {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const wm = try parseIndex(aa, model_dir);
    const reqs = try buildRequests(aa, &wm, cfg, layers);
    for (reqs) |r| {
        if (isLoopTarget(r.target)) continue; // el census aún no conoce los pesos del bucle
        _ = try census.roleOf(cfg, r.name);
    }

    var by_shard: std.StringArrayHashMapUnmanaged(std.ArrayList(Req)) = .empty;
    for (reqs) |r| {
        const gop = try by_shard.getOrPut(aa, r.shard);
        if (!gop.found_existing) gop.value_ptr.* = .empty;
        try gop.value_ptr.append(aa, r);
    }

    var out = try initEmpty(allocator, cfg.num_hidden_layers);
    errdefer out.deinit(allocator);

    const kv_parts = try aa.alloc([6]Arr, cfg.num_hidden_layers);
    for (kv_parts) |*p| p.* = @splat(.{});
    defer for (kv_parts) |p| for (p) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };

    const h: usize = cfg.hidden_size;
    const n_l: usize = cfg.num_hidden_layers;
    const attn_q_buf = try aa.alloc(u8, (n_l - 1) * 3 * h * 4);
    @memset(attn_q_buf, 0);
    const mlp_q_buf = try aa.alloc(u8, n_l * h * 4);
    @memset(mlp_q_buf, 0);

    const ctrl_parts = try aa.alloc(CtrlParts, n_l);
    @memset(ctrl_parts, .{});
    defer for (ctrl_parts) |*cp| {
        const lists = [_][4]Arr{ cp.down, cp.gain, cp.forget };
        for (lists) |list| {
            for (list) |a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a);
            };
        }
    };

    var it = by_shard.iterator();
    while (it.next()) |e| {
        const shard_z = try std.fmt.allocPrintSentinel(aa, "{s}/{s}", .{ model_dir, e.key_ptr.* }, 0);
        const fd = std.c.open(shard_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileNotFound;
        defer _ = std.c.close(fd);
        const hdr = try safetensors.readHeaderFd(aa, fd);
        for (e.value_ptr.items) |req| {
            const entry = hdr.find(req.name) orelse {
                log.err("inkling2_load: {s} missing in shard {s}\n", .{ req.name, e.key_ptr.* });
                return error.Inkling2TrunkMissing;
            };
            try checkShapeDtype(req.name, entry, req.want_dtype, req.want_shape[0..req.want_ndim]);
            try storeArr(&out, kv_parts, ctrl_parts, attn_q_buf, mlp_q_buf, h, fd, hdr.data_start, entry, req, allocator, s);
        }
    }

    const SliceFill = struct {
        src: []const u8,
        fn fill(ctx: @This(), dst: []u8) anyerror!void {
            @memcpy(dst, ctx.src);
        }
    };
    out.attn_queries = try safetensors.makeArrayFilled(allocator, .float32, &.{ @intCast(n_l - 1), 3, @intCast(h) }, attn_q_buf.len, s, SliceFill{ .src = attn_q_buf }, SliceFill.fill);
    out.mlp_queries = try safetensors.makeArrayFilled(allocator, .float32, &.{ @intCast(n_l), @intCast(h) }, mlp_q_buf.len, s, SliceFill{ .src = mlp_q_buf }, SliceFill.fill);

    for (0..n_l) |li| {
        if (!wantLayer(layers, @intCast(li))) continue;
        const vec = mlx.mlx_vector_array_new_data(&kv_parts[li], 6);
        defer _ = mlx.mlx_vector_array_free(vec);
        var cat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 0, s));
        try mlx.check(mlx.mlx_array_eval(cat));
        out.kvqr[li] = cat;
    }
    if (cfg.loop_config) |lc| {
        const n_core: usize = lc.core_end - lc.core_start;
        out.ctrl_down = try allocator.alloc(Arr, n_core);
        out.ctrl_gain = try allocator.alloc(Arr, n_core);
        out.ctrl_forget = try allocator.alloc(Arr, n_core);
        @memset(out.ctrl_down, .{});
        @memset(out.ctrl_gain, .{});
        @memset(out.ctrl_forget, .{});
        for (lc.core_start..lc.core_end) |li0| {
            if (!wantLayer(layers, @intCast(li0))) continue;
            const li: usize = li0 - lc.core_start;
            const cp = &ctrl_parts[li0];
            for ([_]struct { *const [4]Arr, *Arr }{
                .{ &cp.down, &out.ctrl_down[li] },
                .{ &cp.gain, &out.ctrl_gain[li] },
                .{ &cp.forget, &out.ctrl_forget[li] },
            }) |pair| {
                const vec = mlx.mlx_vector_array_new_data(pair[0], 4);
                defer _ = mlx.mlx_vector_array_free(vec);
                var cat = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(cat);
                try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 0, s));
                try mlx.check(mlx.mlx_array_eval(cat));
                pair[1].* = cat;
            }
        }
    }
    return out;
}

test "inkling2_load: TrunkArrays empty deinit" {
    var t: TrunkArrays = .{};
    t.deinit(std.testing.allocator);
}

fn readRawFromShard(aa: std.mem.Allocator, model_dir: []const u8, name: []const u8) ![]u8 {
    const wm = try parseIndex(aa, model_dir);
    const shard = wm.get(name) orelse return error.Inkling2TrunkMissing;
    const shard_z = try std.fmt.allocPrintSentinel(aa, "{s}/{s}", .{ model_dir, shard }, 0);
    const fd = std.c.open(shard_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    const hdr = try safetensors.readHeaderFd(aa, fd);
    const e = hdr.find(name) orelse return error.Inkling2TrunkMissing;
    const buf = try aa.alloc(u8, e.nbytes);
    try preadAll(fd, buf, hdr.data_start + e.offset);
    return buf;
}

test "inkling2_load: real checkpoint layers {0, 5} shapes and byte-exact slices" {
    const testing = std.testing;
    const model_dir = "/Volumes/Modelos/Inkling-2-Small";
    const probe_fd = std.c.open(model_dir ++ "/model.safetensors.index.json", .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (probe_fd < 0) return error.SkipZigTest;
    _ = std.c.close(probe_fd);

    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const cfg = try inkling2_config.parseText(@import("inkling2_fixtures.zig").config);
    var trunk = try loadTrunk(testing.allocator, s, model_dir, &cfg, &.{ 0, 5 });
    defer trunk.deinit(testing.allocator);

    const h: c_int = @intCast(cfg.hidden_size);
    const v: c_int = @intCast(cfg.vocab_size);
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const kv: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const d_rel: c_int = @intCast(cfg.d_rel);
    const k_sc: c_int = @intCast(cfg.sconv_kernel_size);
    const exp: c_int = @intCast(cfg.n_routed_experts);
    const split_sum: c_int = 2 * kv * hd + heads * hd + heads * d_rel + heads * hd + heads;

    try testing.expectEqualSlices(c_int, &.{ v, h }, mlx.getShape(trunk.embed));
    try testing.expectEqualSlices(c_int, &.{h}, mlx.getShape(trunk.embed_norm));
    try testing.expectEqualSlices(c_int, &.{h}, mlx.getShape(trunk.final_norm));
    try testing.expectEqualSlices(c_int, &.{ v, h }, mlx.getShape(trunk.lm_head));
    try testing.expectEqualSlices(c_int, &.{ @intCast(cfg.num_hidden_layers - 1), 3, h }, mlx.getShape(trunk.attn_queries));
    try testing.expectEqualSlices(c_int, &.{ @intCast(cfg.num_hidden_layers), h }, mlx.getShape(trunk.mlp_queries));
    try testing.expectEqualSlices(c_int, &.{h}, mlx.getShape(trunk.output_query));

    // Layer 0 (sliding) and layer 5 (global)
    try testing.expectEqualSlices(c_int, &.{ split_sum, h }, mlx.getShape(trunk.kvqr[0]));
    try testing.expectEqualSlices(c_int, &.{ split_sum, h }, mlx.getShape(trunk.kvqr[5]));
    try testing.expectEqualSlices(c_int, &.{h}, mlx.getShape(trunk.attn_norm[0]));
    try testing.expect(trunk.q_input_norm[0].ctx == null and trunk.k_sconv_proj[0].ctx == null);
    try testing.expectEqualSlices(c_int, &.{ kv * hd, k_sc }, mlx.getShape(trunk.k_sconv_static[0]));
    try testing.expectEqualSlices(c_int, &.{h}, mlx.getShape(trunk.q_input_norm[5]));
    try testing.expectEqualSlices(c_int, &.{ k_sc, kv * hd }, mlx.getShape(trunk.k_sconv_static[5]));
    try testing.expectEqualSlices(c_int, &.{ kv * k_sc, h }, mlx.getShape(trunk.k_sconv_proj[5]));
    try testing.expect(trunk.attn_norm[5].ctx == null and trunk.kvqr[1].ctx == null);
    try testing.expectEqualSlices(c_int, &.{heads * hd}, mlx.getShape(trunk.q_l2_scale[5]));
    try testing.expectEqualSlices(c_int, &.{heads * d_rel}, mlx.getShape(trunk.r_l2_scale[5]));
    try testing.expectEqualSlices(c_int, &.{ d_rel, @intCast(cfg.rel_extent) }, mlx.getShape(trunk.rel_proj[5]));
    try testing.expectEqualSlices(c_int, &.{ h, heads * hd }, mlx.getShape(trunk.wo[5]));
    try testing.expectEqualSlices(c_int, &.{ h, k_sc }, mlx.getShape(trunk.attn_sconv[5]));
    try testing.expectEqualSlices(c_int, &.{ exp, h }, mlx.getShape(trunk.gate_w[5]));
    try testing.expectEqualSlices(c_int, &.{exp}, mlx.getShape(trunk.gate_bias[5]));

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const row_bytes: usize = @intCast(h * 2);
    const kvqr5_bytes = safetensors.bytesOf(trunk.kvqr[5]).?;
    const q_off: usize = @intCast(2 * kv * hd);
    const q_len: usize = @intCast(heads * hd);
    const raw_q = try readRawFromShard(aa, model_dir, "model.llm.layers.5.attn.wq_du.weight");
    try testing.expectEqualSlices(u8, raw_q, kvqr5_bytes[q_off * row_bytes ..][0 .. q_len * row_bytes]);

    const sink_off: usize = @intCast(2 * kv * hd + heads * hd + heads * d_rel + heads * hd);
    const sink_len: usize = @intCast(heads);
    const raw_sink = try readRawFromShard(aa, model_dir, "model.llm.layers.5.attn.attn_sink_proj.weight");
    try testing.expectEqualSlices(u8, raw_sink, kvqr5_bytes[sink_off * row_bytes ..][0 .. sink_len * row_bytes]);

    const raw_bias = try readRawFromShard(aa, model_dir, "model.llm.layers.5.mlp.gate.bias");
    try testing.expectEqualSlices(u8, raw_bias, safetensors.bytesOf(trunk.gate_bias[5]).?);
}

test "inkling2_load: real Mini checkpoint layers {0, 6} shapes and loop weights" {
    const testing = std.testing;
    const model_dir = "/Users/chainmakers/models/Inkling-2-Mini";
    const probe_fd = std.c.open(model_dir ++ "/model.safetensors.index.json", .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (probe_fd < 0) return error.SkipZigTest;
    _ = std.c.close(probe_fd);

    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const cfg = try inkling2_config.parseText(@import("inkling2_fixtures.zig").config_mini);
    const lc = cfg.loop_config.?;
    try testing.expectEqual(@as(u32, 6), lc.core_start);
    try testing.expectEqual(@as(u32, 18), lc.core_end);

    var trunk = try loadTrunk(testing.allocator, s, model_dir, &cfg, &.{ 0, 6 });
    defer trunk.deinit(testing.allocator);

    const h: c_int = @intCast(cfg.hidden_size);
    const v: c_int = @intCast(cfg.vocab_size);
    const core_len: c_int = @intCast(lc.core_end - lc.core_start);
    const rank: c_int = @intCast(lc.gate_rank);

    try testing.expectEqualSlices(c_int, &.{ v, h }, mlx.getShape(trunk.embed));
    try testing.expectEqualSlices(c_int, &.{h}, mlx.getShape(trunk.embed_norm));
    try testing.expectEqualSlices(c_int, &.{ v, h }, mlx.getShape(trunk.lm_head));
    try testing.expectEqualSlices(c_int, &.{ @intCast(cfg.num_hidden_layers - 1), 3, h }, mlx.getShape(trunk.attn_queries));
    try testing.expectEqualSlices(c_int, &.{ @intCast(cfg.num_hidden_layers), h }, mlx.getShape(trunk.mlp_queries));

    // Pesos del bucle: [2*core_len, hidden] F32.
    try testing.expectEqualSlices(c_int, &.{ 2 * core_len, h }, mlx.getShape(trunk.loop_queries));
    try testing.expectEqualSlices(c_int, &.{ 2 * core_len, h }, mlx.getShape(trunk.loop_kv_queries));
    try testing.expectEqual(mlx.mlx_array_dtype(trunk.loop_queries), .float32);

    // Controllers de la capa 6 (primera capa del núcleo => índice 0): apilados [4*rank, 2*h] / [4*h, rank].
    try testing.expectEqual(trunk.ctrl_down.len, @as(usize, @intCast(core_len)));
    try testing.expectEqualSlices(c_int, &.{ 4 * rank, 2 * h }, mlx.getShape(trunk.ctrl_down[0]));
    try testing.expectEqualSlices(c_int, &.{ 4 * h, rank }, mlx.getShape(trunk.ctrl_gain[0]));
    try testing.expectEqualSlices(c_int, &.{ 4 * h, rank }, mlx.getShape(trunk.ctrl_forget[0]));
    try testing.expect(trunk.ctrl_down[1].ctx == null); // capa 1 del núcleo no pedida

    // Capa 6 (sliding): kvqr y sconv como en el Small.
    const kv: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const k_sc: c_int = @intCast(cfg.sconv_kernel_size);
    try testing.expect(trunk.kvqr[6].ctx != null);
    try testing.expectEqualSlices(c_int, &.{ kv * hd, k_sc }, mlx.getShape(trunk.k_sconv_static[6]));
    try testing.expect(trunk.kvqr[0].ctx != null);

    // Byte-exacto: el primer bloque de ctrl_down[0] es `controllers.attn.down_weight` tal cual.
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const rank_u: usize = @intCast(rank);
    const row_bytes: usize = @intCast(2 * h * 2);
    const down0 = safetensors.bytesOf(trunk.ctrl_down[0]).?;
    const raw_attn_down = try readRawFromShard(aa, model_dir, "model.llm.layers.6.controllers.attn.down_weight");
    try testing.expectEqualSlices(u8, raw_attn_down, down0[0 .. rank_u * row_bytes]);
    const raw_mlp_forget = try readRawFromShard(aa, model_dir, "model.llm.layers.6.controllers.mlp.forget_weight");
    const forget0 = safetensors.bytesOf(trunk.ctrl_forget[0]).?;
    const frow_bytes: usize = @intCast(h * 2);
    try testing.expectEqualSlices(u8, raw_mlp_forget, forget0[3 * rank_u * frow_bytes ..][0 .. rank_u * frow_bytes]);
}
